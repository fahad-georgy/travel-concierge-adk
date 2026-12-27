"""Structured JSON logging, OpenTelemetry tracing, and ADK observability plugin for WanderWise.

Implements Pillar 4 (Observability & Tracing) without bare ``stdout`` debug calls:
1. ``JsonLogFormatter`` & ``get_structured_logger``: Single-line Cloud Logging-compatible
   JSON logs with automatic ``PIIRedactor`` scrubbing across messages, extra fields, and
   exception tracebacks, plus automatic OpenTelemetry ``trace_id`` / ``span_id`` correlation.
2. ``configure_tracing`` & ``get_tracer``: OpenTelemetry SDK ``TracerProvider`` setup
   supporting ``InMemorySpanExporter`` in tests and Cloud Trace / OTLP exporters in
   production.
3. ``WanderWiseObservabilityPlugin``: Google ADK ``BasePlugin`` capturing BOTH
   ``phase="intent"`` before execution and ``phase="outcome"`` (with ``latency_ms``)
   after execution inside linked parent/child OpenTelemetry spans across Coordinator,
   Specialist agents, LLM calls, and tool executions.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import sys
import time
from typing import Any, TextIO

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types
from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanProcessor,
)
from opentelemetry.trace import Span, Status, StatusCode

from travel_concierge.pii import DEFAULT_PII_REDACTOR, PIIRedactor

DEFAULT_LOGGER_NAME: str = "wanderwise.observability"
DEFAULT_SERVICE_NAME: str = "wanderwise-travel-concierge"
DEFAULT_TRACER_NAME: str = "travel_concierge.observability"
_DEFAULT_INVOCATION_KEY: str = "__default_invocation__"

# Standard Python LogRecord attribute names excluded when extracting structured extra fields.
_RESERVED_LOG_RECORD_ATTRS: frozenset[str] = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "taskName",
        "thread",
        "threadName",
    }
)

_ACTIVE_TRACER_PROVIDER: TracerProvider | None = None


def _format_trace_id(trace_id: int) -> str:
    """Format a 128-bit OpenTelemetry trace ID as a 32-char lowercase hex string."""
    return f"{trace_id:032x}"


def _format_span_id(span_id: int) -> str:
    """Format a 64-bit OpenTelemetry span ID as a 16-char lowercase hex string."""
    return f"{span_id:016x}"


class JsonLogFormatter(logging.Formatter):
    """Structured JSON formatter scrubbing PII from messages, extras, and tracebacks."""

    def __init__(
        self,
        *,
        redactor: PIIRedactor | None = None,
    ) -> None:
        """Initialize the JSON formatter.

        Args:
            redactor: Optional ``PIIRedactor`` instance; defaults to
                ``DEFAULT_PII_REDACTOR``.
        """
        super().__init__()
        self.redactor: PIIRedactor = redactor or DEFAULT_PII_REDACTOR

    def format(self, record: logging.LogRecord) -> str:
        """Serialize ``record`` into a single-line PII-scrubbed JSON object."""
        timestamp = datetime.fromtimestamp(
            record.created, tz=timezone.utc
        ).isoformat()
        raw_message = record.getMessage()
        scrubbed_message = self.redactor.redact_text(raw_message)

        payload: dict[str, Any] = {
            "timestamp": timestamp,
            "severity": record.levelname,
            "level": record.levelname,
            "logger": record.name,
            "message": scrubbed_message,
        }

        # Attach active OpenTelemetry trace/span correlation when present.
        current_span = trace.get_current_span()
        span_ctx = current_span.get_span_context() if current_span is not None else None
        if span_ctx is not None and span_ctx.is_valid:
            payload["trace_id"] = _format_trace_id(span_ctx.trace_id)
            payload["span_id"] = _format_span_id(span_ctx.span_id)

        # Merge and recursively scrub structured extra fields attached to the record.
        for key, raw_val in record.__dict__.items():
            if key in _RESERVED_LOG_RECORD_ATTRS or key.startswith("_"):
                continue
            payload[key] = self.redactor.redact_value(raw_val)

        if record.exc_info:
            formatted_exc = self.formatException(record.exc_info)
            payload["exception"] = self.redactor.redact_text(formatted_exc)

        if record.stack_info:
            payload["stack_info"] = self.redactor.redact_text(
                self.formatStack(record.stack_info)
            )

        return json.dumps(payload, default=str, ensure_ascii=False)


def get_structured_logger(
    name: str = DEFAULT_LOGGER_NAME,
    *,
    level: int = logging.INFO,
    stream: TextIO | None = None,
    redactor: PIIRedactor | None = None,
    propagate: bool = False,
) -> logging.Logger:
    """Return a structured JSON logger with automatic PII redaction.

    Reuses an existing managed ``JsonLogFormatter`` handler when ``stream`` and
    ``redactor`` are unchanged so repeated calls never attach duplicate handlers.
    When an explicit ``stream`` (such as ``io.StringIO`` in unit tests) or custom
    ``redactor`` is supplied, updates the managed handler cleanly.

    Args:
        name: Logger name. Defaults to ``"wanderwise.observability"``.
        level: Minimum logging threshold. Defaults to ``logging.INFO``.
        stream: Optional text stream destination; defaults to ``sys.stderr``.
        redactor: Optional custom ``PIIRedactor`` instance.
        propagate: Whether records propagate to ancestor loggers. Defaults to ``False``.

    Returns:
        logging.Logger: Configured structured JSON logger.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = propagate

    managed_handlers = [
        h
        for h in logger.handlers
        if getattr(h, "_wanderwise_managed_json_handler", False)
    ]

    if stream is not None or redactor is not None or not managed_handlers:
        for existing in managed_handlers:
            logger.removeHandler(existing)
        handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
        handler.setLevel(level)
        handler.setFormatter(JsonLogFormatter(redactor=redactor))
        setattr(handler, "_wanderwise_managed_json_handler", True)
        logger.addHandler(handler)
    else:
        for existing in managed_handlers:
            existing.setLevel(level)

    return logger


def configure_tracing(
    service_name: str = DEFAULT_SERVICE_NAME,
    *,
    span_exporter: SpanExporter | None = None,
    span_processors: Sequence[SpanProcessor] | None = None,
    use_batch_processor: bool = False,
    set_global: bool = True,
) -> TracerProvider:
    """Configure OpenTelemetry distributed tracing for WanderWise.

    In local/CI environments, pass an ``InMemorySpanExporter`` (paired automatically with
    ``SimpleSpanProcessor`` for deterministic synchronous flushing). In production on
    Google Cloud, pass ``CloudTraceSpanExporter`` from
    ``opentelemetry-exporter-gcp-trace`` or an OTLP ``OTLPSpanExporter`` with
    ``use_batch_processor=True``.

    Args:
        service_name: OpenTelemetry ``service.name`` resource attribute. Defaults to
            ``"wanderwise-travel-concierge"``.
        span_exporter: Optional ``SpanExporter`` (e.g., ``InMemorySpanExporter()``).
        span_processors: Optional additional ``SpanProcessor`` instances.
        use_batch_processor: When ``True``, wraps ``span_exporter`` in a
            ``BatchSpanProcessor`` instead of ``SimpleSpanProcessor``.
        set_global: Registers the provider globally with ``trace.set_tracer_provider``
            when no global ``TracerProvider`` has been set yet.

    Returns:
        TracerProvider: Newly configured OpenTelemetry ``TracerProvider`` (also set as
        the active WanderWise provider returned by ``get_tracer``).
    """
    global _ACTIVE_TRACER_PROVIDER

    resource = Resource.create(
        {
            "service.name": service_name,
            "service.namespace": "wanderwise",
        }
    )
    provider = TracerProvider(resource=resource)

    if span_exporter is not None:
        processor: SpanProcessor = (
            BatchSpanProcessor(span_exporter)
            if use_batch_processor
            else SimpleSpanProcessor(span_exporter)
        )
        provider.add_span_processor(processor)

    if span_processors:
        for extra_proc in span_processors:
            provider.add_span_processor(extra_proc)

    _ACTIVE_TRACER_PROVIDER = provider

    if set_global and not isinstance(trace.get_tracer_provider(), TracerProvider):
        trace.set_tracer_provider(provider)

    return provider


def get_tracer(
    instrumenting_module_name: str = DEFAULT_TRACER_NAME,
    *,
    tracer_provider: TracerProvider | None = None,
) -> trace.Tracer:
    """Return an OpenTelemetry ``Tracer`` bound to the active WanderWise provider.

    Args:
        instrumenting_module_name: Instrumentation scope name.
        tracer_provider: Optional explicit ``TracerProvider`` override.

    Returns:
        trace.Tracer: OpenTelemetry tracer instance.
    """
    if tracer_provider is not None:
        return tracer_provider.get_tracer(instrumenting_module_name)
    if _ACTIVE_TRACER_PROVIDER is None:
        configure_tracing()
    assert _ACTIVE_TRACER_PROVIDER is not None
    return _ACTIVE_TRACER_PROVIDER.get_tracer(instrumenting_module_name)


@dataclass
class _ActiveSpanEntry:
    """Bookkeeping entry for an in-flight agent, model, or tool OpenTelemetry span."""

    kind: str
    name: str
    invocation_key: str
    span: Span
    parent_span_id: str | None
    token: otel_context.Token[otel_context.Context]
    start_perf: float


def _safe_serialize_attribute(value: Any) -> str | bool | int | float:
    """Convert arbitrary redacted Python data into an OpenTelemetry-valid attribute value."""
    if isinstance(value, (bool, int, float, str)):
        return value
    return json.dumps(value, default=str, ensure_ascii=False)


def _extract_context_metadata(ctx: Any) -> dict[str, str]:
    """Extract invocation_id, session_id, user_id, and agent_name from an ADK context."""
    meta: dict[str, str] = {}
    if ctx is None:
        return meta

    inv_id = getattr(ctx, "invocation_id", None)
    if isinstance(inv_id, str) and inv_id:
        meta["invocation_id"] = inv_id

    agent_name = getattr(ctx, "agent_name", None)
    if isinstance(agent_name, str) and agent_name:
        meta["agent_name"] = agent_name

    session = getattr(ctx, "session", None)
    user_id = getattr(ctx, "user_id", None) or getattr(session, "user_id", None)
    if isinstance(user_id, str) and user_id:
        meta["user_id"] = user_id

    session_id = getattr(session, "id", None) or getattr(ctx, "session_id", None)
    if isinstance(session_id, str) and session_id:
        meta["session_id"] = session_id

    func_call_id = getattr(ctx, "function_call_id", None)
    if isinstance(func_call_id, str) and func_call_id:
        meta["function_call_id"] = func_call_id

    return meta


def _summarize_llm_request(llm_request: LlmRequest | None) -> dict[str, Any]:
    """Extract compact, non-verbose metadata from an ``LlmRequest`` for intent logging."""
    if llm_request is None:
        return {}
    summary: dict[str, Any] = {}
    model = getattr(llm_request, "model", None)
    if isinstance(model, str) and model:
        summary["model"] = model
    contents = getattr(llm_request, "contents", None) or []
    summary["content_turns"] = len(contents)
    # Capture trailing user utterance text (if any) so intent is inspectable & PII-scrubbed.
    for content in reversed(contents):
        if getattr(content, "role", None) == "user":
            texts = [
                p.text
                for p in (getattr(content, "parts", None) or [])
                if isinstance(getattr(p, "text", None), str) and p.text.strip()
            ]
            if texts:
                summary["latest_user_prompt"] = " ".join(texts)
                break
    return summary


def _summarize_llm_response(llm_response: LlmResponse | None) -> dict[str, Any]:
    """Extract compact outcome metadata (text preview / function calls) from ``LlmResponse``."""
    if llm_response is None:
        return {}
    summary: dict[str, Any] = {}
    content = getattr(llm_response, "content", None)
    parts = getattr(content, "parts", None) if content is not None else None
    if parts:
        texts: list[str] = []
        tool_calls: list[str] = []
        for part in parts:
            text = getattr(part, "text", None)
            if isinstance(text, str) and text.strip():
                texts.append(text.strip())
            fn_call = getattr(part, "function_call", None)
            fn_name = getattr(fn_call, "name", None) if fn_call is not None else None
            if isinstance(fn_name, str) and fn_name:
                tool_calls.append(fn_name)
        if texts:
            summary["response_text"] = " ".join(texts)
        if tool_calls:
            summary["requested_tool_calls"] = tool_calls
    usage = getattr(llm_response, "usage_metadata", None)
    if usage is not None:
        prompt_tokens = getattr(usage, "prompt_token_count", None)
        cand_tokens = getattr(usage, "candidates_token_count", None)
        if isinstance(prompt_tokens, int):
            summary["prompt_tokens"] = prompt_tokens
        if isinstance(cand_tokens, int):
            summary["completion_tokens"] = cand_tokens
    return summary


class WanderWiseObservabilityPlugin(BasePlugin):
    """ADK ``BasePlugin`` recording Intent vs. Outcome JSON logs and linked OTel spans.

    Captures structured ``phase="intent"`` telemetry prior to execution and
    ``phase="outcome"`` telemetry (including wall-clock ``latency_ms``) upon completion
    or error across ADK agent, model, and tool callbacks. Automatically links child
    specialist-agent, model, and tool spans beneath their parent agent span so end-to-end
    Coordinator -> Specialist -> Tool traces form a single connected span tree.
    """

    def __init__(
        self,
        *,
        name: str = "wanderwise_observability",
        logger: logging.Logger | None = None,
        tracer: trace.Tracer | None = None,
        tracer_provider: TracerProvider | None = None,
        redactor: PIIRedactor | None = None,
        trace_model_calls: bool = True,
    ) -> None:
        """Initialize the WanderWise observability plugin.

        Args:
            name: Unique ADK plugin name. Defaults to ``"wanderwise_observability"``.
            logger: Optional structured logger override; defaults to
                ``get_structured_logger(redactor=...)``.
            tracer: Optional explicit OpenTelemetry ``Tracer`` override.
            tracer_provider: Optional explicit OpenTelemetry ``TracerProvider``.
            redactor: Optional ``PIIRedactor`` used to scrub all logged/traced payloads.
            trace_model_calls: Whether ``before_model_callback`` / ``after_model_callback``
                also emit linked child spans and intent/outcome logs. Defaults to ``True``.
        """
        super().__init__(name=name)
        self.redactor: PIIRedactor = redactor or DEFAULT_PII_REDACTOR
        self.logger: logging.Logger = logger or get_structured_logger(
            redactor=self.redactor
        )
        self._custom_tracer: trace.Tracer | None = tracer
        self._tracer_provider: TracerProvider | None = tracer_provider
        self.trace_model_calls: bool = trace_model_calls
        self._span_stacks: dict[str, list[_ActiveSpanEntry]] = {}

    def _resolve_tracer(self) -> trace.Tracer:
        """Return the configured OpenTelemetry tracer (supporting dynamic test re-init)."""
        if self._custom_tracer is not None:
            return self._custom_tracer
        return get_tracer(DEFAULT_TRACER_NAME, tracer_provider=self._tracer_provider)

    def _invocation_key(self, ctx_meta: Mapping[str, str]) -> str:
        """Determine the span-stack correlation key for an ADK callback invocation."""
        return (
            ctx_meta.get("invocation_id")
            or ctx_meta.get("session_id")
            or _DEFAULT_INVOCATION_KEY
        )

    def _resolve_parent_span(self, inv_key: str) -> Span | None:
        """Find the active parent span for ``inv_key`` (or ambient active span)."""
        stack = self._span_stacks.get(inv_key)
        if stack:
            return stack[-1].span

        # Fallback 1: ambient OpenTelemetry contextvar span (e.g., external parent or stub).
        ambient = trace.get_current_span()
        if ambient is not None and ambient.get_span_context().is_valid:
            return ambient

        # Fallback 2: if a caller passed a minimal mock ToolContext lacking invocation_id
        # while a single active agent span exists on another stack, link to that open span.
        if inv_key == _DEFAULT_INVOCATION_KEY:
            for other_stack in reversed(list(self._span_stacks.values())):
                if other_stack:
                    return other_stack[-1].span

        return None

    def _start_linked_span(
        self,
        *,
        kind: str,
        target_name: str,
        ctx_meta: Mapping[str, str],
        initial_attributes: Mapping[str, Any],
    ) -> _ActiveSpanEntry:
        """Start a new OpenTelemetry span linked to any active parent span and push it."""
        inv_key = self._invocation_key(ctx_meta)
        parent_span = self._resolve_parent_span(inv_key)
        parent_ctx = (
            trace.set_span_in_context(parent_span)
            if parent_span is not None
            else None
        )
        parent_span_id = (
            _format_span_id(parent_span.get_span_context().span_id)
            if parent_span is not None and parent_span.get_span_context().is_valid
            else None
        )

        scrubbed_attrs = self.redactor.redact_value(dict(initial_attributes))
        otel_attrs: dict[str, Any] = {
            "wanderwise.event_type": kind,
            "wanderwise.target": target_name,
            "wanderwise.phase": "intent",
        }
        for key, val in ctx_meta.items():
            otel_attrs[f"wanderwise.{key}"] = self.redactor.redact_text(val)
        for key, val in scrubbed_attrs.items():
            if val is not None:
                otel_attrs[f"wanderwise.{key}"] = _safe_serialize_attribute(val)

        tracer = self._resolve_tracer()
        span = tracer.start_span(
            name=f"{kind}.{target_name}",
            context=parent_ctx,
            attributes=otel_attrs,
        )
        span.add_event(
            "intent",
            attributes={
                "phase": "intent",
                "event_type": kind,
                "target": target_name,
            },
        )
        token = otel_context.attach(trace.set_span_in_context(span))
        entry = _ActiveSpanEntry(
            kind=kind,
            name=target_name,
            invocation_key=inv_key,
            span=span,
            parent_span_id=parent_span_id,
            token=token,
            start_perf=time.perf_counter(),
        )
        self._span_stacks.setdefault(inv_key, []).append(entry)
        return entry

    def _pop_matching_span(
        self,
        *,
        kind: str,
        target_name: str | None,
        ctx_meta: Mapping[str, str],
    ) -> _ActiveSpanEntry | None:
        """Pop the most recent matching ``_ActiveSpanEntry`` from the active stack."""
        inv_key = self._invocation_key(ctx_meta)
        candidate_keys = [inv_key]
        for existing_key in reversed(list(self._span_stacks.keys())):
            if existing_key not in candidate_keys:
                candidate_keys.append(existing_key)

        for key in candidate_keys:
            stack = self._span_stacks.get(key)
            if not stack:
                continue
            for idx in range(len(stack) - 1, -1, -1):
                item = stack[idx]
                if item.kind == kind and (
                    target_name is None or item.name == target_name
                ):
                    # If popping an agent span while unclosed child spans sit above it,
                    # end those child spans cleanly first to preserve valid span lifetimes.
                    while len(stack) - 1 > idx:
                        dangling = stack.pop()
                        self._detach_and_end(dangling)
                    popped = stack.pop(idx)
                    if not stack:
                        self._span_stacks.pop(key, None)
                    return popped
        return None

    @staticmethod
    def _detach_and_end(entry: _ActiveSpanEntry) -> None:
        """Detach ``entry.token`` safely across async generator boundaries and end span."""
        try:
            otel_context.detach(entry.token)
        except ValueError:
            # Async generator frame switches in Python may unwind contextvars in another frame.
            pass
        entry.span.end()

    def _emit_intent_log(
        self,
        *,
        entry: _ActiveSpanEntry,
        message: str,
        ctx_meta: Mapping[str, str],
        extra_fields: Mapping[str, Any],
    ) -> None:
        """Emit a structured JSON log record for ``phase='intent'``."""
        span_ctx = entry.span.get_span_context()
        log_extra: dict[str, Any] = {
            "phase": "intent",
            "event_type": entry.kind,
            "trace_id": _format_trace_id(span_ctx.trace_id),
            "span_id": _format_span_id(span_ctx.span_id),
            "parent_span_id": entry.parent_span_id,
            **ctx_meta,
            **self.redactor.redact_value(dict(extra_fields)),
        }
        self.logger.info(self.redactor.redact_text(message), extra=log_extra)

    def _finish_span_and_emit_outcome_log(
        self,
        *,
        entry: _ActiveSpanEntry | None,
        kind: str,
        target_name: str,
        message: str,
        outcome_status: str,
        ctx_meta: Mapping[str, str],
        extra_fields: Mapping[str, Any],
        error: Exception | None = None,
    ) -> float:
        """Compute latency, finalize the OpenTelemetry span, and log ``phase='outcome'``."""
        latency_ms = (
            round(max(0.0, (time.perf_counter() - entry.start_perf) * 1000.0), 3)
            if entry is not None
            else 0.0
        )
        scrubbed_extra = self.redactor.redact_value(dict(extra_fields))

        trace_id: str | None = None
        span_id: str | None = None
        parent_span_id: str | None = None

        if entry is not None:
            span = entry.span
            span_ctx = span.get_span_context()
            trace_id = _format_trace_id(span_ctx.trace_id)
            span_id = _format_span_id(span_ctx.span_id)
            parent_span_id = entry.parent_span_id

            span.set_attribute("wanderwise.phase", "outcome")
            span.set_attribute("wanderwise.outcome.status", outcome_status)
            span.set_attribute("wanderwise.latency_ms", latency_ms)
            span.set_attribute("latency_ms", latency_ms)
            for key, val in scrubbed_extra.items():
                if val is not None:
                    span.set_attribute(
                        f"wanderwise.{key}", _safe_serialize_attribute(val)
                    )

            span.add_event(
                "outcome",
                attributes={
                    "phase": "outcome",
                    "event_type": kind,
                    "target": target_name,
                    "status": outcome_status,
                    "latency_ms": latency_ms,
                },
            )
            if error is not None or outcome_status == "error":
                err_desc = (
                    self.redactor.redact_text(str(error))
                    if error is not None
                    else str(scrubbed_extra.get("error_code") or "tool_error_result")
                )
                if error is not None:
                    span.record_exception(Exception(err_desc))
                span.set_status(Status(StatusCode.ERROR, err_desc))
            else:
                span.set_status(Status(StatusCode.OK))

        log_extra: dict[str, Any] = {
            "phase": "outcome",
            "event_type": kind,
            "outcome_status": outcome_status,
            "latency_ms": latency_ms,
            **ctx_meta,
            **scrubbed_extra,
        }
        if trace_id is not None:
            log_extra["trace_id"] = trace_id
        if span_id is not None:
            log_extra["span_id"] = span_id
        log_extra["parent_span_id"] = parent_span_id

        log_fn = self.logger.error if error is not None else self.logger.info
        log_fn(self.redactor.redact_text(message), extra=log_extra)

        if entry is not None:
            self._detach_and_end(entry)

        return latency_ms

    # -------------------------------------------------------------------------
    # Agent lifecycle callbacks
    # -------------------------------------------------------------------------

    async def before_agent_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
    ) -> types.Content | None:
        """Start an agent span and log ``phase='intent'`` before agent execution."""
        agent_name = getattr(agent, "name", None) or "unknown_agent"
        agent_model = getattr(agent, "model", None)
        ctx_meta = _extract_context_metadata(callback_context)
        ctx_meta["agent_name"] = agent_name

        intent_fields: dict[str, Any] = {"agent_name": agent_name}
        if isinstance(agent_model, str) and agent_model:
            intent_fields["model"] = agent_model

        entry = self._start_linked_span(
            kind="agent",
            target_name=agent_name,
            ctx_meta=ctx_meta,
            initial_attributes=intent_fields,
        )
        self._emit_intent_log(
            entry=entry,
            message=f"Agent '{agent_name}' starting execution (intent).",
            ctx_meta=ctx_meta,
            extra_fields=intent_fields,
        )
        return None

    async def after_agent_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
    ) -> types.Content | None:
        """Finalize the agent span and log ``phase='outcome'`` with ``latency_ms``."""
        agent_name = getattr(agent, "name", None) or "unknown_agent"
        ctx_meta = _extract_context_metadata(callback_context)
        ctx_meta["agent_name"] = agent_name

        entry = self._pop_matching_span(
            kind="agent",
            target_name=agent_name,
            ctx_meta=ctx_meta,
        )
        self._finish_span_and_emit_outcome_log(
            entry=entry,
            kind="agent",
            target_name=agent_name,
            message=f"Agent '{agent_name}' completed execution (outcome).",
            outcome_status="success",
            ctx_meta=ctx_meta,
            extra_fields={"agent_name": agent_name},
        )
        return None

    async def on_agent_error_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
        error: Exception,
    ) -> None:
        """Record error outcome and ``latency_ms`` when an agent raises an exception."""
        agent_name = getattr(agent, "name", None) or "unknown_agent"
        ctx_meta = _extract_context_metadata(callback_context)
        ctx_meta["agent_name"] = agent_name

        entry = self._pop_matching_span(
            kind="agent",
            target_name=agent_name,
            ctx_meta=ctx_meta,
        )
        self._finish_span_and_emit_outcome_log(
            entry=entry,
            kind="agent",
            target_name=agent_name,
            message=f"Agent '{agent_name}' failed with exception: {error}",
            outcome_status="error",
            ctx_meta=ctx_meta,
            extra_fields={
                "agent_name": agent_name,
                "error_type": type(error).__name__,
                "error_message": str(error),
            },
            error=error,
        )

    # -------------------------------------------------------------------------
    # Model lifecycle callbacks
    # -------------------------------------------------------------------------

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        """Start a child model span and log ``phase='intent'`` before LLM generation."""
        if not self.trace_model_calls:
            return None

        req_summary = _summarize_llm_request(llm_request)
        model_name = str(req_summary.get("model") or "gemini")
        ctx_meta = _extract_context_metadata(callback_context)

        entry = self._start_linked_span(
            kind="model",
            target_name=model_name,
            ctx_meta=ctx_meta,
            initial_attributes=req_summary,
        )
        self._emit_intent_log(
            entry=entry,
            message=f"Invoking LLM '{model_name}' (intent).",
            ctx_meta=ctx_meta,
            extra_fields={"model_name": model_name, **req_summary},
        )
        return None

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        """Finalize the child model span and log ``phase='outcome'`` with ``latency_ms``."""
        if not self.trace_model_calls:
            return None

        ctx_meta = _extract_context_metadata(callback_context)
        entry = self._pop_matching_span(
            kind="model",
            target_name=None,
            ctx_meta=ctx_meta,
        )
        model_name = entry.name if entry is not None else "gemini"
        resp_summary = _summarize_llm_response(llm_response)

        self._finish_span_and_emit_outcome_log(
            entry=entry,
            kind="model",
            target_name=model_name,
            message=f"Completed LLM '{model_name}' call (outcome).",
            outcome_status="success",
            ctx_meta=ctx_meta,
            extra_fields={"model_name": model_name, **resp_summary},
        )
        return None

    async def on_model_error_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
        error: Exception,
    ) -> LlmResponse | None:
        """Finalize the child model span on LLM error and log ``phase='outcome'``."""
        if not self.trace_model_calls:
            return None

        ctx_meta = _extract_context_metadata(callback_context)
        entry = self._pop_matching_span(
            kind="model",
            target_name=None,
            ctx_meta=ctx_meta,
        )
        req_summary = _summarize_llm_request(llm_request)
        model_name = (
            entry.name
            if entry is not None
            else str(req_summary.get("model") or "gemini")
        )
        self._finish_span_and_emit_outcome_log(
            entry=entry,
            kind="model",
            target_name=model_name,
            message=f"LLM '{model_name}' raised exception: {error}",
            outcome_status="error",
            ctx_meta=ctx_meta,
            extra_fields={
                "model_name": model_name,
                "error_type": type(error).__name__,
                "error_message": str(error),
            },
            error=error,
        )
        return None

    # -------------------------------------------------------------------------
    # Tool lifecycle callbacks
    # -------------------------------------------------------------------------

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Start a child tool span and log ``phase='intent'`` with scrubbed ``tool_args``."""
        tool_name = getattr(tool, "name", None) or "unknown_tool"
        ctx_meta = _extract_context_metadata(tool_context)
        redacted_args = self.redactor.redact_value(dict(tool_args))

        intent_fields: dict[str, Any] = {
            "tool_name": tool_name,
            "tool_args": redacted_args,
        }
        entry = self._start_linked_span(
            kind="tool",
            target_name=tool_name,
            ctx_meta=ctx_meta,
            initial_attributes=intent_fields,
        )
        self._emit_intent_log(
            entry=entry,
            message=f"Executing tool '{tool_name}' (intent).",
            ctx_meta=ctx_meta,
            extra_fields=intent_fields,
        )
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Finalize the child tool span and log ``phase='outcome'`` with ``latency_ms``."""
        tool_name = getattr(tool, "name", None) or "unknown_tool"
        ctx_meta = _extract_context_metadata(tool_context)
        entry = self._pop_matching_span(
            kind="tool",
            target_name=tool_name,
            ctx_meta=ctx_meta,
        )

        redacted_args = self.redactor.redact_value(dict(tool_args))
        redacted_result = self.redactor.redact_value(result)
        outcome_status = (
            str(result.get("status", "success"))
            if isinstance(result, Mapping)
            else "success"
        )
        outcome_fields: dict[str, Any] = {
            "tool_name": tool_name,
            "tool_args": redacted_args,
            "tool_result": redacted_result,
        }
        if isinstance(result, Mapping) and "error_code" in result:
            outcome_fields["error_code"] = result["error_code"]

        self._finish_span_and_emit_outcome_log(
            entry=entry,
            kind="tool",
            target_name=tool_name,
            message=f"Completed tool '{tool_name}' with status='{outcome_status}' (outcome).",
            outcome_status=outcome_status,
            ctx_meta=ctx_meta,
            extra_fields=outcome_fields,
        )
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, Any] | None:
        """Finalize the child tool span on tool exception and log ``phase='outcome'``."""
        tool_name = getattr(tool, "name", None) or "unknown_tool"
        ctx_meta = _extract_context_metadata(tool_context)
        entry = self._pop_matching_span(
            kind="tool",
            target_name=tool_name,
            ctx_meta=ctx_meta,
        )
        redacted_args = self.redactor.redact_value(dict(tool_args))
        self._finish_span_and_emit_outcome_log(
            entry=entry,
            kind="tool",
            target_name=tool_name,
            message=f"Tool '{tool_name}' raised exception: {error}",
            outcome_status="error",
            ctx_meta=ctx_meta,
            extra_fields={
                "tool_name": tool_name,
                "tool_args": redacted_args,
                "error_type": type(error).__name__,
                "error_message": str(error),
            },
            error=error,
        )
        return None
