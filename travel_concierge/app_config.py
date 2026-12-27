"""ADK App configuration helpers for compaction, HITL resumability, guardrails, and observability."""

from __future__ import annotations

from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps.app import App, EventsCompactionConfig, ResumabilityConfig
from google.adk.apps.base_events_summarizer import BaseEventsSummarizer
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.workflow import BaseNode

from travel_concierge.guardrails import (
    MAX_SINGLE_BOOKING_USD,
    ModelArmorSanitizerHook,
    WanderWiseGuardrailPlugin,
)
from travel_concierge.observability import WanderWiseObservabilityPlugin

DEFAULT_APP_NAME: str = "wanderwise_concierge"
DEFAULT_COMPACTION_INTERVAL: int = 4
DEFAULT_OVERLAP_SIZE: int = 1


def create_compacting_app(
    root_agent: BaseNode,
    *,
    app_name: str = DEFAULT_APP_NAME,
    compaction_interval: int | None = DEFAULT_COMPACTION_INTERVAL,
    overlap_size: int | None = DEFAULT_OVERLAP_SIZE,
    token_threshold: int | None = None,
    event_retention_size: int | None = None,
    summarizer: BaseEventsSummarizer | None = None,
    plugins: list[BasePlugin] | None = None,
    context_cache_config: ContextCacheConfig | None = None,
    resumability_config: ResumabilityConfig | None = None,
) -> App:
    """Wrap a WanderWise root agent in an ADK ``App`` with automatic history compaction.

    Configures ``EventsCompactionConfig`` (defaulting to a sliding window of
    ``compaction_interval=4`` user invocations with ``overlap_size=1``) so multi-turn
    itinerary planning conversations stay concise and avoid context-window bloat.

    Args:
        root_agent: Root ADK ``BaseAgent`` / ``LlmAgent`` / ``BaseNode`` serving as the
            application entry point.
        app_name: Validated ADK application identifier (letters, digits, underscores,
            and hyphens, starting with a letter). Defaults to ``"wanderwise_concierge"``.
        compaction_interval: Number of completed user invocations before triggering
            sliding-window event compaction. Defaults to ``4``.
        overlap_size: Number of trailing invocations retained across consecutive
            compacted windows to preserve conversational continuity. Defaults to ``1``.
        token_threshold: Optional prompt-token count trigger for post-invocation
            compaction (must be paired with ``event_retention_size`` when set).
        event_retention_size: Optional number of raw events retained un-compacted when
            ``token_threshold`` triggers.
        summarizer: Optional custom ``BaseEventsSummarizer`` implementation.
        plugins: Optional list of ADK ``BasePlugin`` instances attached to the app.
        context_cache_config: Optional ``ContextCacheConfig`` for prompt caching.
        resumability_config: Optional ``ResumabilityConfig`` for long-running workflows.

    Returns:
        App: Configured Google ADK ``App`` instance with ``events_compaction_config``
        attached.
    """
    compaction_config = EventsCompactionConfig(
        summarizer=summarizer,
        compaction_interval=compaction_interval,
        overlap_size=overlap_size,
        token_threshold=token_threshold,
        event_retention_size=event_retention_size,
    )
    return App(
        name=app_name,
        root_agent=root_agent,
        plugins=list(plugins) if plugins else [],
        events_compaction_config=compaction_config,
        context_cache_config=context_cache_config,
        resumability_config=resumability_config,
    )


def create_wanderwise_app(
    root_agent: BaseNode | None = None,
    *,
    app_name: str = DEFAULT_APP_NAME,
    compaction_interval: int | None = DEFAULT_COMPACTION_INTERVAL,
    overlap_size: int | None = DEFAULT_OVERLAP_SIZE,
    token_threshold: int | None = None,
    event_retention_size: int | None = None,
    summarizer: BaseEventsSummarizer | None = None,
    is_resumable: bool = True,
    max_single_booking_usd: float = MAX_SINGLE_BOOKING_USD,
    model_armor_hook: ModelArmorSanitizerHook | None = None,
    observability_plugin: WanderWiseObservabilityPlugin | None = None,
    extra_plugins: list[BasePlugin] | None = None,
    context_cache_config: ContextCacheConfig | None = None,
) -> App:
    """Create the production-ready WanderWise ADK ``App`` with full Pillar 2, 3, & 4 wiring.

    Combines:
    - ``root_agent`` (Coordinator ``LlmAgent`` + Search & Booking specialists).
    - ``EventsCompactionConfig`` for automatic sliding-window context compaction.
    - ``ResumabilityConfig(is_resumable=True)`` enabling Human-in-the-Loop pause/resume
      workflows when bookings exceed ``$500.00`` USD.
    - ``WanderWiseGuardrailPlugin`` enforcing prompt-injection blocking, deterministic
      ``$10,000.00`` booking ceilings, and output PII/false-charge self-evaluation.
    - ``WanderWiseObservabilityPlugin`` emitting PII-scrubbed structured JSON logs
      (``phase="intent"`` & ``phase="outcome"`` with ``latency_ms``) and linked
      parent/child OpenTelemetry spans.

    Args:
        root_agent: Optional root ``BaseNode`` override; defaults to
            ``travel_concierge.agent.root_agent``.
        app_name: ADK application name. Defaults to ``"wanderwise_concierge"``.
        compaction_interval: Invocations between sliding-window compactions. Defaults to ``4``.
        overlap_size: Overlap invocations preserved across compactions. Defaults to ``1``.
        token_threshold: Optional token-based compaction trigger.
        event_retention_size: Optional retained raw event count when ``token_threshold`` is set.
        summarizer: Optional custom ``BaseEventsSummarizer``.
        is_resumable: Enables ADK invocation pause/resume for HITL confirmations.
            Defaults to ``True``.
        max_single_booking_usd: Hard policy cap enforced by ``WanderWiseGuardrailPlugin``.
            Defaults to ``10000.0`` USD.
        model_armor_hook: Optional Google Cloud Model Armor sanitizer hook.
        observability_plugin: Optional custom ``WanderWiseObservabilityPlugin`` instance;
            defaults to a fresh ``WanderWiseObservabilityPlugin()``.
        extra_plugins: Additional ``BasePlugin`` instances appended after the built-in plugins.
        context_cache_config: Optional ``ContextCacheConfig`` applied across agents.

    Returns:
        App: Fully wired WanderWise ADK ``App``.
    """
    resolved_root = root_agent
    if resolved_root is None:
        from travel_concierge.agent import root_agent as default_root_agent

        resolved_root = default_root_agent

    guardrail_plugin = WanderWiseGuardrailPlugin(
        max_single_booking_usd=max_single_booking_usd,
        model_armor_hook=model_armor_hook,
    )
    active_observability_plugin = (
        observability_plugin
        if observability_plugin is not None
        else WanderWiseObservabilityPlugin()
    )
    plugins: list[BasePlugin] = [guardrail_plugin, active_observability_plugin]
    if extra_plugins:
        plugins.extend(extra_plugins)

    return create_compacting_app(
        resolved_root,
        app_name=app_name,
        compaction_interval=compaction_interval,
        overlap_size=overlap_size,
        token_threshold=token_threshold,
        event_retention_size=event_retention_size,
        summarizer=summarizer,
        plugins=plugins,
        context_cache_config=context_cache_config,
        resumability_config=ResumabilityConfig(is_resumable=is_resumable),
    )
