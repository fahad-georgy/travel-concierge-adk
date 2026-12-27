"""Unit and integration tests for Milestone 4 (Observability, Tracing, & PII Redaction)."""

from __future__ import annotations

import ast
import asyncio
from dataclasses import dataclass, field
import io
import json
from pathlib import Path
from typing import Any

import aiosqlite
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.apps.app import App, EventsCompactionConfig, ResumabilityConfig
from google.adk.events import Event
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.sessions import InMemorySessionService, Session
from google.adk.tools import FunctionTool, ToolContext
from google.genai import types
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
import pytest

from travel_concierge.agent import (
    app as default_app,
    root_agent,
    search_specialist_agent,
)
from travel_concierge.app_config import (
    DEFAULT_COMPACTION_INTERVAL,
    DEFAULT_OVERLAP_SIZE,
    create_wanderwise_app,
)
from travel_concierge.guardrails import WanderWiseGuardrailPlugin
from travel_concierge.memory import (
    AsyncTravelerMemoryStore,
    configure_default_memory_store,
    retrieve_traveler_preferences,
    save_traveler_preference,
    schedule_async_memory_consolidation,
    wait_for_memory_tasks,
)
from travel_concierge.observability import (
    JsonLogFormatter,
    WanderWiseObservabilityPlugin,
    configure_tracing,
    get_structured_logger,
    get_tracer,
)
from travel_concierge.pii import (
    REDACTED_CREDIT_CARD,
    REDACTED_EMAIL,
    REDACTED_PASSPORT,
    REDACTED_PHONE,
    REDACTED_SECRET,
    REDACTED_SSN,
    GoogleCloudDLPStub,
    PIIRedactor,
)
from travel_concierge.schemas import FlightSearchInput
from travel_concierge.tools import search_synthetic_flights


@dataclass
class _StubToolContext:
    """Lightweight context stub for preference tool tests."""

    user_id: str
    state: dict[str, Any] = field(default_factory=dict)


def _make_adk_contexts(
    *,
    invocation_id: str = "inv-obs-001",
    user_id: str = "traveler_obs",
    session_id: str = "sess-obs-001",
) -> tuple[CallbackContext, CallbackContext, ToolContext]:
    """Create linked Coordinator CallbackContext, Specialist CallbackContext, and ToolContext."""
    session = Session(
        id=session_id,
        app_name="wanderwise_concierge",
        user_id=user_id,
    )
    session_service = InMemorySessionService()
    coord_inv = InvocationContext(
        session_service=session_service,
        invocation_id=invocation_id,
        agent=root_agent,
        session=session,
    )
    spec_inv = InvocationContext(
        session_service=session_service,
        invocation_id=invocation_id,
        agent=search_specialist_agent,
        session=session,
    )
    coord_cb_ctx = CallbackContext(coord_inv)
    spec_cb_ctx = CallbackContext(spec_inv)
    tool_ctx = ToolContext(spec_inv, function_call_id="fc-search-001")
    return coord_cb_ctx, spec_cb_ctx, tool_ctx


class TestPIIRedactorAndCloudDLPHook:
    """Verify PIIRedactor scrubs all 6 PII/secret categories and supports recursive traversal."""

    def test_redacts_all_six_sensitive_categories_while_preserving_synthetic_ids(
        self,
    ) -> None:
        redactor = PIIRedactor(dlp_hook=GoogleCloudDLPStub())
        fake_sk_token = "sk-" + "proj-SuperSecretKey123456789"
        raw = (
            "Contact jane.doe+vip@wanderwise.io or +1-415-555-0199 / (212) 555-8675; "
            "card 4111 2222 3333 4444, SSN 123-45-6789, Passport #C01X99887 and A12345678, "
            "auth Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload.sig and "
            f"api_key={fake_sk_token} for flight WW-102 + HTL-TYO2 "
            "departing 2027-05-15 with SYNTHETIC-TEST-CARD."
        )

        scrubbed = redactor.redact_text(raw)

        # Sensitive substrings must be completely removed.
        for leaked in (
            "jane.doe+vip@wanderwise.io",
            "415-555-0199",
            "(212) 555-8675",
            "4111 2222 3333 4444",
            "123-45-6789",
            "C01X99887",
            "A12345678",
            "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9",
            fake_sk_token,
        ):
            assert leaked not in scrubbed

        # Expected [REDACTED_*] tokens must all appear.
        assert REDACTED_EMAIL in scrubbed
        assert REDACTED_PHONE in scrubbed
        assert REDACTED_CREDIT_CARD in scrubbed
        assert REDACTED_SSN in scrubbed
        assert REDACTED_PASSPORT in scrubbed
        assert REDACTED_SECRET in scrubbed

        # Domain-safe dates, catalog IDs, and synthetic tokens must remain intact.
        assert "WW-102" in scrubbed
        assert "HTL-TYO2" in scrubbed
        assert "2027-05-15" in scrubbed
        assert "SYNTHETIC-TEST-CARD" in scrubbed

    def test_recursive_redact_value_across_nested_containers_and_models(self) -> None:
        class _CustomDLPHook:
            def deidentify_text(self, text: str) -> str:
                return text.replace("CUSTOM-DLP-TOKEN", "[REDACTED_DLP]")

        redactor = PIIRedactor(dlp_hook=_CustomDLPHook())
        model_input = FlightSearchInput(
            origin="JFK",
            destination="NRT",
            departure_date="2027-05-15",
            max_budget_usd=950.0,
            cabin_class="economy",
        )
        nested_payload: dict[str, Any] = {
            "traveler": {
                "notes": [
                    "Email bob@example.org",
                    ("Phone +44 20 7946 0958", "CUSTOM-DLP-TOKEN"),
                ],
                "authorization": "short_raw_secret",
                "passport_number": "Z9988776",
                "payment_token": "SYNTHETIC-CORP-ACCT",
            },
            "tags": {"ssn: 987-65-4321", "aisle_seat"},
            "search": model_input,
            "count": 2,
            "approved": True,
            "empty": None,
        }

        sanitized = redactor.redact_value(nested_payload)

        assert sanitized["traveler"]["notes"][0] == f"Email {REDACTED_EMAIL}"
        assert sanitized["traveler"]["notes"][1] == (
            f"Phone {REDACTED_PHONE}",
            "[REDACTED_DLP]",
        )
        assert sanitized["traveler"]["authorization"] == REDACTED_SECRET
        assert sanitized["traveler"]["passport_number"] == REDACTED_PASSPORT
        assert sanitized["traveler"]["payment_token"] == "SYNTHETIC-CORP-ACCT"
        assert f"ssn: {REDACTED_SSN}" in sanitized["tags"]
        assert "aisle_seat" in sanitized["tags"]
        assert sanitized["search"]["origin"] == "JFK"
        assert sanitized["count"] == 2
        assert sanitized["approved"] is True
        assert sanitized["empty"] is None


class TestStructuredJsonLoggingAndRedaction:
    """Verify JsonLogFormatter + get_structured_logger emit PII-scrubbed JSON with trace IDs."""

    def test_json_logger_formats_valid_json_and_scrubs_messages_extras_and_exceptions(
        self,
    ) -> None:
        stream = io.StringIO()
        logger = get_structured_logger(
            "wanderwise.test.json",
            stream=stream,
        )
        assert any(isinstance(h.formatter, JsonLogFormatter) for h in logger.handlers)

        fake_gcp_key = "AIza" + "SyFakeGoogleApiKeyValue1234567890"
        try:
            raise RuntimeError("Upstream failed forBearer token: Bearer secretJwtToken987654321")
        except RuntimeError:
            logger.error(
                "Booking alert for user alice@example.com with card 4111-2222-3333-4444",
                extra={
                    "phase": "outcome",
                    "traveler_phone": "+1-555-867-5309",
                    "nested": {
                        "ssn": "123-45-6789",
                        "passport": "P87654321",
                        "api_key": fake_gcp_key,
                    },
                },
                exc_info=True,
            )

        raw_output = stream.getvalue().strip()
        assert "\n" not in raw_output

        for forbidden in (
            "alice@example.com",
            "4111-2222-3333-4444",
            "555-867-5309",
            "123-45-6789",
            "P87654321",
            fake_gcp_key,
            "secretJwtToken987654321",
        ):
            assert forbidden not in raw_output

        parsed = json.loads(raw_output)
        assert parsed["severity"] == "ERROR"
        assert parsed["level"] == "ERROR"
        assert parsed["logger"] == "wanderwise.test.json"
        assert parsed["phase"] == "outcome"
        assert REDACTED_EMAIL in parsed["message"]
        assert REDACTED_CREDIT_CARD in parsed["message"]
        assert parsed["traveler_phone"] == REDACTED_PHONE
        assert parsed["nested"]["ssn"] == REDACTED_SSN
        assert parsed["nested"]["passport"] == REDACTED_PASSPORT
        assert parsed["nested"]["api_key"] == REDACTED_SECRET
        assert REDACTED_SECRET in parsed["exception"]

    def test_json_logger_injects_active_opentelemetry_trace_and_span_ids(self) -> None:
        exporter = InMemorySpanExporter()
        configure_tracing(span_exporter=exporter)
        tracer = get_tracer("wanderwise.test.trace_log")
        stream = io.StringIO()
        logger = get_structured_logger("wanderwise.test.correlated", stream=stream)

        with tracer.start_as_current_span("test_parent_operation") as span:
            expected_trace_id = f"{span.get_span_context().trace_id:032x}"
            expected_span_id = f"{span.get_span_context().span_id:016x}"
            logger.info("Executing inside active span", extra={"phase": "intent"})

        record = json.loads(stream.getvalue().strip())
        assert record["trace_id"] == expected_trace_id
        assert record["span_id"] == expected_span_id


class TestMemoryPIIScrubbingBeforeSQLite:
    """Verify PIIRedactor actively scrubs sensitive data before SQLite persistence."""

    async def test_memory_store_and_tools_scrub_pii_before_sqlite_write(
        self, tmp_path: Path
    ) -> None:
        db_file = tmp_path / "pii_scrubbed_memory.db"
        store = AsyncTravelerMemoryStore(db_path=db_file)
        configure_default_memory_store(store)
        try:
            ctx = _StubToolContext(user_id="traveler_pii_test", state={})

            # 1. Explicit tool call containing email, phone, SSN, passport, and Bearer token.
            res = save_traveler_preference(
                category="general_notes",
                value=(
                    "Prefer quiet room; contact sam@example.com or 415-555-0144, "
                    "SSN 123-45-6789, Passport #B9876543, Bearer mySecretToken12345"
                ),
                tool_context=ctx,  # type: ignore[arg-type]
            )
            assert res["status"] == "success"
            await wait_for_memory_tasks()

            # 2. Direct store upsert containing credit card + email.
            await store.upsert_preference(
                "traveler_pii_test",
                "accessibility",
                "Step-free entry; backup card 4111 2222 3333 4444 and vip@example.net",
            )

            fake_live_secret = "sk-" + "live-SecretKey999999999"
            # 3. Async background consolidation with PII in session_state and user events.
            task = schedule_async_memory_consolidation(
                user_id="traveler_pii_test",
                session_state={
                    "user:pref:loyalty_tier": f"Gold (api_key={fake_live_secret})"
                },
                events=[
                    Event(
                        invocation_id="inv-mem-pii",
                        author="user",
                        content=types.Content(
                            role="user",
                            parts=[
                                types.Part(
                                    text=(
                                        "I always book a window seat and vegan meals; "
                                        "my number is +1-212-555-0188 and card 4111-1111-1111-1111."
                                    )
                                )
                            ],
                        ),
                    )
                ],
                memory_store=store,
            )
            await asyncio.wait_for(task, timeout=3.0)
            await wait_for_memory_tasks()

            recalled = await retrieve_traveler_preferences(
                category="all",
                tool_context=ctx,  # type: ignore[arg-type]
            )
            prefs = recalled["preferences"]
            assert prefs["seat_preference"] == "window seat"
            assert prefs["dietary_needs"] == "vegan"
            assert REDACTED_EMAIL in prefs["general_notes"]
            assert REDACTED_PHONE in prefs["general_notes"]
            assert REDACTED_SSN in prefs["general_notes"]
            assert REDACTED_PASSPORT in prefs["general_notes"]
            assert REDACTED_SECRET in prefs["general_notes"]
            assert REDACTED_CREDIT_CARD in prefs["accessibility"]
            assert REDACTED_SECRET in prefs["loyalty_tier"]

            # Inspect raw SQLite rows directly to guarantee zero unredacted PII hit disk.
            async with aiosqlite.connect(db_file) as db:
                cursor = await db.execute(
                    "SELECT category, value FROM traveler_preferences WHERE user_id = ?",
                    ("traveler_pii_test",),
                )
                raw_rows = await cursor.fetchall()

            serialized_db = json.dumps(raw_rows)
            for raw_secret in (
                "sam@example.com",
                "vip@example.net",
                "415-555-0144",
                "212-555-0188",
                "123-45-6789",
                "B9876543",
                "mySecretToken12345",
                "4111 2222 3333 4444",
                "4111-1111-1111-1111",
                fake_live_secret,
            ):
                assert raw_secret not in serialized_db
        finally:
            configure_default_memory_store(None)


class TestIntentOutcomeAndLinkedOpenTelemetrySpans:
    """Verify WanderWiseObservabilityPlugin captures Intent vs. Outcome and linked spans."""

    async def test_linked_parent_child_spans_and_intent_outcome_logs(self) -> None:
        exporter = InMemorySpanExporter()
        provider = configure_tracing(
            service_name="wanderwise-test-suite",
            span_exporter=exporter,
        )
        log_stream = io.StringIO()
        obs_logger = get_structured_logger(
            "wanderwise.test.plugin",
            stream=log_stream,
        )
        plugin = WanderWiseObservabilityPlugin(
            logger=obs_logger,
            tracer_provider=provider,
        )
        assert isinstance(plugin, BasePlugin)

        coord_ctx, spec_ctx, tool_ctx = _make_adk_contexts()
        flight_tool = FunctionTool(search_synthetic_flights)
        tool_args = {
            "origin": "JFK",
            "destination": "NRT",
            "departure_date": "2027-05-15",
            "max_budget_usd": 1000.0,
            "cabin_class": "economy",
            "traveler_contact": "leak_me@example.com",
        }

        # Simulate Coordinator -> LLM -> Search Specialist -> Flight Tool execution.
        await plugin.before_agent_callback(
            agent=root_agent,
            callback_context=coord_ctx,
        )
        await plugin.before_model_callback(
            callback_context=coord_ctx,
            llm_request=LlmRequest(
                model="gemini-2.5-pro",
                contents=[
                    types.Content(
                        role="user",
                        parts=[
                            types.Part(
                                text="Find Tokyo flights; email me at leak_me@example.com"
                            )
                        ],
                    )
                ],
            ),
        )
        await plugin.after_model_callback(
            callback_context=coord_ctx,
            llm_response=LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[types.Part(text="Delegating to search_specialist_agent.")],
                )
            ),
        )
        await plugin.before_agent_callback(
            agent=search_specialist_agent,
            callback_context=spec_ctx,
        )
        await plugin.before_tool_callback(
            tool=flight_tool,
            tool_args=tool_args,
            tool_context=tool_ctx,
        )
        tool_result = search_synthetic_flights(
            origin="JFK",
            destination="NRT",
            departure_date="2027-05-15",
            max_budget_usd=1000.0,
            cabin_class="economy",
        )
        await plugin.after_tool_callback(
            tool=flight_tool,
            tool_args=tool_args,
            tool_context=tool_ctx,
            result=tool_result,
        )
        await plugin.after_agent_callback(
            agent=search_specialist_agent,
            callback_context=spec_ctx,
        )
        await plugin.after_agent_callback(
            agent=root_agent,
            callback_context=coord_ctx,
        )

        # 1. Verify OpenTelemetry parent/child span hierarchy in InMemorySpanExporter.
        spans = exporter.get_finished_spans()
        spans_by_name = {span.name: span for span in spans}
        assert {
            "agent.wanderwise_coordinator",
            "model.gemini-2.5-pro",
            "agent.search_specialist_agent",
            "tool.search_synthetic_flights",
        }.issubset(spans_by_name.keys())

        coord_span = spans_by_name["agent.wanderwise_coordinator"]
        model_span = spans_by_name["model.gemini-2.5-pro"]
        spec_span = spans_by_name["agent.search_specialist_agent"]
        tool_span = spans_by_name["tool.search_synthetic_flights"]

        # All spans belong to one distributed trace with linked parent->child IDs.
        root_trace_id = coord_span.context.trace_id
        assert coord_span.parent is None
        assert model_span.context.trace_id == root_trace_id
        assert model_span.parent is not None
        assert model_span.parent.span_id == coord_span.context.span_id

        assert spec_span.context.trace_id == root_trace_id
        assert spec_span.parent is not None
        assert spec_span.parent.span_id == coord_span.context.span_id

        assert tool_span.context.trace_id == root_trace_id
        assert tool_span.parent is not None
        assert tool_span.parent.span_id == spec_span.context.span_id

        # Every span records intent + outcome events, latency_ms >= 0, StatusCode.OK, and zero raw PII.
        for sp in (coord_span, model_span, spec_span, tool_span):
            assert sp.status.status_code == StatusCode.OK
            assert float(sp.attributes["latency_ms"]) >= 0.0
            event_names = [ev.name for ev in sp.events]
            assert "intent" in event_names
            assert "outcome" in event_names
            assert "leak_me@example.com" not in json.dumps(dict(sp.attributes))

        # 2. Verify structured JSON logs contain BOTH phase="intent" and phase="outcome" with latency_ms.
        raw_lines = [
            line for line in log_stream.getvalue().splitlines() if line.strip()
        ]
        assert len(raw_lines) == 8
        assert "leak_me@example.com" not in log_stream.getvalue()

        log_records = [json.loads(line) for line in raw_lines]
        phases_by_target: dict[str, list[dict[str, Any]]] = {}
        for rec in log_records:
            target = (
                rec.get("tool_name")
                or rec.get("model_name")
                or rec.get("agent_name")
                or "unknown"
            )
            phases_by_target.setdefault(target, []).append(rec)

        for target in (
            "wanderwise_coordinator",
            "gemini-2.5-pro",
            "search_specialist_agent",
            "search_synthetic_flights",
        ):
            entries = phases_by_target[target]
            assert [e["phase"] for e in entries] == ["intent", "outcome"]
            outcome_entry = entries[1]
            assert isinstance(outcome_entry["latency_ms"], (int, float))
            assert outcome_entry["latency_ms"] >= 0.0
            assert entries[0]["span_id"] == outcome_entry["span_id"]
            assert entries[0]["trace_id"] == f"{root_trace_id:032x}"

        # Tool log child-to-parent correlation matches specialist agent span_id.
        tool_intent_log = phases_by_target["search_synthetic_flights"][0]
        assert tool_intent_log["parent_span_id"] == f"{spec_span.context.span_id:016x}"
        assert tool_intent_log["tool_args"]["traveler_contact"] == REDACTED_EMAIL

    async def test_tool_error_callback_marks_span_error_and_logs_outcome_latency(
        self,
    ) -> None:
        exporter = InMemorySpanExporter()
        provider = configure_tracing(span_exporter=exporter)
        log_stream = io.StringIO()
        plugin = WanderWiseObservabilityPlugin(
            logger=get_structured_logger("wanderwise.test.errors", stream=log_stream),
            tracer_provider=provider,
        )
        _, _, tool_ctx = _make_adk_contexts(invocation_id="inv-err-001")
        flight_tool = FunctionTool(search_synthetic_flights)

        await plugin.before_tool_callback(
            tool=flight_tool,
            tool_args={"origin": "JFK"},
            tool_context=tool_ctx,
        )
        await plugin.on_tool_error_callback(
            tool=flight_tool,
            tool_args={"origin": "JFK"},
            tool_context=tool_ctx,
            error=ValueError("Simulated timeout with SSN 123-45-6789"),
        )

        spans = exporter.get_finished_spans()
        assert len(spans) == 1
        err_span = spans[0]
        assert err_span.name == "tool.search_synthetic_flights"
        assert err_span.status.status_code == StatusCode.ERROR
        assert "123-45-6789" not in (err_span.status.description or "")

        logs = [json.loads(line) for line in log_stream.getvalue().splitlines()]
        assert [entry["phase"] for entry in logs] == ["intent", "outcome"]
        assert logs[1]["outcome_status"] == "error"
        assert logs[1]["latency_ms"] >= 0.0
        assert "123-45-6789" not in log_stream.getvalue()


class TestZeroBarePrintCallsInPackage:
    """Enforce zero bare print() calls across every module in travel_concierge/."""

    def test_no_bare_print_calls_in_travel_concierge_sources(self) -> None:
        package_dir = Path(__file__).resolve().parent.parent / "travel_concierge"
        py_files = sorted(package_dir.rglob("*.py"))
        assert py_files, "Expected Python modules in travel_concierge/"

        offending_calls: list[str] = []
        for py_file in py_files:
            source = py_file.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(py_file))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "print"
                ):
                    offending_calls.append(f"{py_file.name}:{node.lineno}")
            assert "print(" not in source, (
                f"Found bare 'print(' token in {py_file.name}"
            )

        assert offending_calls == []


class TestCreateWanderWiseAppFullWiring:
    """Verify create_wanderwise_app registers Guardrails + Observability + Compaction + HITL."""

    def test_create_wanderwise_app_and_default_app_wire_all_milestones(self) -> None:
        for candidate_app in (create_wanderwise_app(), default_app):
            assert isinstance(candidate_app, App)
            assert candidate_app.root_agent is root_agent

            assert isinstance(
                candidate_app.events_compaction_config, EventsCompactionConfig
            )
            assert (
                candidate_app.events_compaction_config.compaction_interval
                == DEFAULT_COMPACTION_INTERVAL
            )
            assert (
                candidate_app.events_compaction_config.overlap_size
                == DEFAULT_OVERLAP_SIZE
            )

            assert isinstance(candidate_app.resumability_config, ResumabilityConfig)
            assert candidate_app.resumability_config.is_resumable is True

            plugin_types = [type(plugin) for plugin in candidate_app.plugins]
            assert WanderWiseGuardrailPlugin in plugin_types
            assert WanderWiseObservabilityPlugin in plugin_types
