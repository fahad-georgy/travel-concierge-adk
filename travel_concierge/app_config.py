"""ADK App configuration helper with automatic session event compaction."""

from __future__ import annotations

from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps.app import App, EventsCompactionConfig, ResumabilityConfig
from google.adk.apps.base_events_summarizer import BaseEventsSummarizer
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.workflow import BaseNode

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
