"""Unit and integration tests for Milestone 2 (Context, Session Persistence, & Memory)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any

from google.adk.agents import LlmAgent
from google.adk.apps.app import App, EventsCompactionConfig
from google.adk.events import Event, EventActions
from google.adk.sessions import DatabaseSessionService
from google.adk.tools import FunctionTool
from google.genai import types
import pytest

from travel_concierge.app_config import (
    DEFAULT_APP_NAME,
    DEFAULT_COMPACTION_INTERVAL,
    DEFAULT_OVERLAP_SIZE,
    create_compacting_app,
)
from travel_concierge.memory import (
    SESSION_DB_URL_ENV_VAR,
    AsyncTravelerMemoryStore,
    build_after_agent_memory_callback,
    configure_default_memory_store,
    create_persistent_session_service,
    get_pending_memory_tasks,
    normalize_async_db_url,
    retrieve_traveler_preferences,
    save_traveler_preference,
    schedule_async_memory_consolidation,
    wait_for_memory_tasks,
)
from travel_concierge.prompts import (
    AGENT_SYSTEM_PROMPTS,
    BOOKING_SPECIALIST_SYSTEM_PROMPT,
    COORDINATOR_SYSTEM_PROMPT,
    SEARCH_SPECIALIST_SYSTEM_PROMPT,
    get_agent_system_prompt,
)
from travel_concierge.schemas import (
    RetrievePreferencesOutput,
    SavePreferenceOutput,
    ToolErrorResponse,
)


@dataclass
class _StubSession:
    """Lightweight session stub matching ADK Session attributes for callback/tool tests."""

    user_id: str
    state: dict[str, Any] = field(default_factory=dict)
    events: list[Event] = field(default_factory=list)


@dataclass
class _StubContext:
    """Lightweight context stub matching ADK ToolContext / CallbackContext attributes."""

    user_id: str | None
    state: dict[str, Any] = field(default_factory=dict)
    session: _StubSession | None = None


@pytest.fixture
def isolated_memory_store(tmp_path: Path) -> AsyncTravelerMemoryStore:
    """Provide a fresh SQLite-backed AsyncTravelerMemoryStore per test and reset afterwards."""
    store = AsyncTravelerMemoryStore(db_path=tmp_path / "test_traveler_memory.db")
    configure_default_memory_store(store)
    yield store
    configure_default_memory_store(None)


class TestSystemPromptsConstitution:
    """Verify structured constitution prompts define persona, constraints, and refusals."""

    @pytest.mark.parametrize(
        ("role", "expected_prompt", "expected_tool_mention"),
        [
            ("coordinator", COORDINATOR_SYSTEM_PROMPT, "retrieve_traveler_preferences"),
            ("search_specialist", SEARCH_SPECIALIST_SYSTEM_PROMPT, "search_synthetic_flights"),
            ("booking_specialist", BOOKING_SPECIALIST_SYSTEM_PROMPT, "submit_synthetic_booking_request"),
        ],
    )
    def test_prompts_define_persona_synthetic_scope_and_refusal_rules(
        self,
        role: str,
        expected_prompt: str,
        expected_tool_mention: str,
    ) -> None:
        prompt = get_agent_system_prompt(role)  # type: ignore[arg-type]
        assert prompt == expected_prompt
        lower = prompt.lower()

        # Persona & strictly synthetic scope
        assert "persona" in lower
        assert "synthetic" in lower
        for code in ("JFK", "NRT", "LHR", "CDG"):
            assert code in prompt

        # Explicit tool-use & recovery hints
        assert expected_tool_mention in prompt
        assert "recovery_hint" in prompt

        # Budget & approval guardrails
        assert "budget" in lower
        assert "approv" in lower or "confirm" in lower

        # Refusal rules: no real reservations & zero sensitive PII
        assert "fabricate" in lower
        assert "pii" in lower
        assert "credit card" in lower

    def test_unknown_agent_role_raises_value_error(self) -> None:
        assert set(AGENT_SYSTEM_PROMPTS.keys()) == {
            "coordinator",
            "search_specialist",
            "booking_specialist",
        }
        with pytest.raises(ValueError, match="Unknown agent role"):
            get_agent_system_prompt("rogue_agent")  # type: ignore[arg-type]


class TestPersistentDatabaseSessionService:
    """Verify SQLite-backed DatabaseSessionService retains sessions/events across restarts."""

    def test_normalize_async_db_url_upgrades_sync_drivers(self) -> None:
        assert (
            normalize_async_db_url("sqlite:///tmp/sessions.db")
            == "sqlite+aiosqlite:///tmp/sessions.db"
        )
        assert (
            normalize_async_db_url("postgresql://u:p@localhost:5432/db")
            == "postgresql+asyncpg://u:p@localhost:5432/db"
        )

    async def test_session_and_events_persist_across_simulated_restart(
        self, tmp_path: Path
    ) -> None:
        sqlite_file = tmp_path / "sessions" / "wanderwise_sessions.db"
        # Pass synchronous sqlite:// URL to verify automatic +aiosqlite normalization too.
        db_url = f"sqlite:///{sqlite_file}"

        # Phase 1: Create session, append user + agent events with state_delta, then close.
        service_v1 = create_persistent_session_service(db_url=db_url)
        assert isinstance(service_v1, DatabaseSessionService)
        try:
            created = await service_v1.create_session(
                app_name="wanderwise_concierge",
                user_id="traveler_alice",
                session_id="sess-001",
                state={"trip_destination": "Tokyo"},
            )
            user_event = Event(
                invocation_id="inv-1",
                author="user",
                content=types.Content(
                    role="user",
                    parts=[types.Part(text="Find synthetic flights from JFK to NRT.")],
                ),
            )
            await service_v1.append_event(created, user_event)

            agent_event = Event(
                invocation_id="inv-1",
                author="wanderwise_coordinator",
                content=types.Content(
                    role="model",
                    parts=[types.Part(text="Found WW-102 for $720 USD in economy.")],
                ),
                actions=EventActions(
                    state_delta={
                        "selected_flight_id": "WW-102",
                        "user:pref:seat_preference": "window seat",
                    }
                ),
            )
            await service_v1.append_event(created, agent_event)
        finally:
            await service_v1.close()

        assert sqlite_file.exists()

        # Phase 2: Simulate process restart with a brand-new DatabaseSessionService instance.
        service_v2 = create_persistent_session_service(db_url=db_url)
        try:
            reloaded = await service_v2.get_session(
                app_name="wanderwise_concierge",
                user_id="traveler_alice",
                session_id="sess-001",
            )
            assert reloaded is not None
            assert reloaded.id == "sess-001"
            assert reloaded.user_id == "traveler_alice"
            assert reloaded.state["trip_destination"] == "Tokyo"
            assert reloaded.state["selected_flight_id"] == "WW-102"
            assert reloaded.state["user:pref:seat_preference"] == "window seat"
            assert len(reloaded.events) == 2
            assert reloaded.events[0].author == "user"
            assert "JFK to NRT" in (reloaded.events[0].content.parts[0].text or "")
            assert reloaded.events[1].author == "wanderwise_coordinator"

            # Verify another user cannot load Alice's session.
            other_user_lookup = await service_v2.get_session(
                app_name="wanderwise_concierge",
                user_id="traveler_bob",
                session_id="sess-001",
            )
            assert other_user_lookup is None
        finally:
            await service_v2.close()

    async def test_session_service_respects_env_var_override(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_db = tmp_path / "env_configured.db"
        monkeypatch.setenv(SESSION_DB_URL_ENV_VAR, f"sqlite+aiosqlite:///{env_db}")

        service = create_persistent_session_service()
        try:
            await service.create_session(
                app_name="wanderwise_concierge",
                user_id="env_user",
                session_id="env-sess",
            )
        finally:
            await service.close()

        assert env_db.exists()


class TestEventsCompactionAppConfig:
    """Verify ADK App is configured with EventsCompactionConfig."""

    def test_create_compacting_app_attaches_default_compaction_config(self) -> None:
        agent = LlmAgent(
            name="wanderwise_coordinator",
            model="gemini-2.5-flash",
            instruction=COORDINATOR_SYSTEM_PROMPT,
            tools=[save_traveler_preference, retrieve_traveler_preferences],
        )

        app = create_compacting_app(agent)
        assert isinstance(app, App)
        assert app.name == DEFAULT_APP_NAME
        assert app.root_agent is agent
        assert isinstance(app.events_compaction_config, EventsCompactionConfig)
        assert app.events_compaction_config.compaction_interval == DEFAULT_COMPACTION_INTERVAL
        assert app.events_compaction_config.overlap_size == DEFAULT_OVERLAP_SIZE

    def test_create_compacting_app_custom_compaction_and_token_threshold(self) -> None:
        agent = LlmAgent(
            name="wanderwise_coordinator",
            model="gemini-2.5-flash",
            instruction=COORDINATOR_SYSTEM_PROMPT,
        )

        app = create_compacting_app(
            agent,
            app_name="wanderwise_prod",
            compaction_interval=6,
            overlap_size=2,
            token_threshold=12000,
            event_retention_size=4,
        )
        cfg = app.events_compaction_config
        assert cfg is not None
        assert cfg.compaction_interval == 6
        assert cfg.overlap_size == 2
        assert cfg.token_threshold == 12000
        assert cfg.event_retention_size == 4


class TestAsyncMemoryConsolidationAndIsolation:
    """Verify non-blocking background memory consolidation, recall across sessions, and isolation."""

    async def test_schedule_async_memory_consolidation_is_non_blocking(
        self, isolated_memory_store: AsyncTravelerMemoryStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        original_upsert = isolated_memory_store.upsert_preferences

        async def slow_upsert(user_id: str, preferences: dict[str, str], *, source: str = "consolidated") -> int:
            await asyncio.sleep(0.15)
            return await original_upsert(user_id, preferences, source=source)

        monkeypatch.setattr(isolated_memory_store, "upsert_preferences", slow_upsert)

        events = [
            Event(
                invocation_id="inv-10",
                author="user",
                content=types.Content(
                    role="user",
                    parts=[
                        types.Part(
                            text=(
                                "I always want an aisle seat, vegetarian meals, "
                                "and boutique hotels with a budget under $2400."
                            )
                        )
                    ],
                ),
            )
        ]

        start = time.perf_counter()
        task = schedule_async_memory_consolidation(
            user_id="user_alpha",
            session_state={"user:pref:loyalty_tier": "WanderGold"},
            events=events,
            memory_store=isolated_memory_store,
        )
        elapsed_schedule = time.perf_counter() - start

        # Scheduling via asyncio.create_task must return immediately without awaiting slow_upsert.
        assert isinstance(task, asyncio.Task)
        assert not task.done()
        assert elapsed_schedule < 0.05
        assert task in get_pending_memory_tasks()

        await wait_for_memory_tasks()
        assert task.done()

        stored = await isolated_memory_store.get_preferences("user_alpha")
        assert stored["seat_preference"] == "aisle seat"
        assert stored["dietary_needs"] == "vegetarian"
        assert stored["hotel_style"] == "boutique hotel"
        assert stored["preferred_budget"] == "$2400 USD"
        assert stored["loyalty_tier"] == "WanderGold"

    async def test_after_agent_callback_triggers_background_consolidation_safely(
        self, isolated_memory_store: AsyncTravelerMemoryStore
    ) -> None:
        callback = build_after_agent_memory_callback(memory_store=isolated_memory_store)
        stub_session = _StubSession(
            user_id="user_callback",
            state={"user:pref:hotel_style": "luxury resort"},
            events=[
                Event(
                    invocation_id="inv-cb",
                    author="user",
                    content=types.Content(
                        role="user",
                        parts=[types.Part(text="I prefer window seat in business class.")],
                    ),
                )
            ],
        )
        callback_ctx = _StubContext(
            user_id="user_callback",
            state={"user:pref:dietary_needs": "gluten-free"},
            session=stub_session,
        )

        # Callback must return None synchronously so UI response is never altered or delayed.
        ret = callback(callback_ctx)  # type: ignore[arg-type]
        assert ret is None

        await wait_for_memory_tasks()
        persisted = await isolated_memory_store.get_preferences("user_callback")
        assert persisted["hotel_style"] == "luxury resort"
        assert persisted["dietary_needs"] == "gluten-free"
        assert persisted["seat_preference"] == "window seat"
        assert persisted["cabin_class"] == "business"

    async def test_preferences_persist_across_sessions_and_strictly_isolate_users(
        self, tmp_path: Path, isolated_memory_store: AsyncTravelerMemoryStore
    ) -> None:
        # Session 1 for User A: save preferences via ADK tool.
        user_a_sess_1 = _StubContext(user_id="user_a", state={})
        save_res_a1 = save_traveler_preference(
            category="seat_preference",
            value="window seat",
            tool_context=user_a_sess_1,  # type: ignore[arg-type]
        )
        parsed_save_a1 = SavePreferenceOutput(**save_res_a1)
        assert parsed_save_a1.status == "success"
        assert parsed_save_a1.async_persistence_scheduled is True
        assert user_a_sess_1.state["user:pref:seat_preference"] == "window seat"

        save_traveler_preference(
            category="dietary_needs",
            value="vegan, nut-free",
            tool_context=user_a_sess_1,  # type: ignore[arg-type]
        )

        # Session 1 for User B: save completely different preference.
        user_b_sess_1 = _StubContext(user_id="user_b", state={})
        save_traveler_preference(
            category="seat_preference",
            value="aisle seat",
            tool_context=user_b_sess_1,  # type: ignore[arg-type]
        )
        save_traveler_preference(
            category="preferred_budget",
            value="$1200 USD max",
            tool_context=user_b_sess_1,  # type: ignore[arg-type]
        )

        # Allow background persistence tasks to flush to SQLite.
        await wait_for_memory_tasks()

        # Simulate a fresh store instance (new process) + brand-new Session 2 with empty state!
        restarted_store = AsyncTravelerMemoryStore(db_path=isolated_memory_store.db_path)
        configure_default_memory_store(restarted_store)

        user_a_sess_2 = _StubContext(user_id="user_a", state={})
        recalled_a = await retrieve_traveler_preferences(
            category="all",
            tool_context=user_a_sess_2,  # type: ignore[arg-type]
        )
        parsed_a = RetrievePreferencesOutput(**recalled_a)
        assert parsed_a.user_id == "user_a"
        assert parsed_a.source == "memory_store"
        assert parsed_a.preferences == {
            "dietary_needs": "vegan, nut-free",
            "seat_preference": "window seat",
        }
        # New session state is hydrated automatically from persistent store:
        assert user_a_sess_2.state["user:pref:seat_preference"] == "window seat"
        assert "user:pref:preferred_budget" not in user_a_sess_2.state

        user_b_sess_2 = _StubContext(user_id="user_b", state={})
        recalled_b = await retrieve_traveler_preferences(
            category="all",
            tool_context=user_b_sess_2,  # type: ignore[arg-type]
        )
        parsed_b = RetrievePreferencesOutput(**recalled_b)
        assert parsed_b.user_id == "user_b"
        assert parsed_b.preferences == {
            "preferred_budget": "$1200 USD max",
            "seat_preference": "aisle seat",
        }
        assert "dietary_needs" not in parsed_b.preferences

        # Brand-new User C sees zero preferences from User A or User B.
        user_c_sess = _StubContext(user_id="user_c", state={})
        recalled_c = await retrieve_traveler_preferences(
            category="all",
            tool_context=user_c_sess,  # type: ignore[arg-type]
        )
        parsed_c = RetrievePreferencesOutput(**recalled_c)
        assert parsed_c.total_preferences == 0
        assert parsed_c.preferences == {}
        assert parsed_c.source == "empty"

    async def test_preference_tools_guided_error_handling_and_pii_rejection(
        self, isolated_memory_store: AsyncTravelerMemoryStore
    ) -> None:
        ctx = _StubContext(user_id="user_safe", state={})

        # Invalid category returns actionable recovery_hint
        bad_cat = save_traveler_preference(
            category="favorite_color",
            value="blue",
            tool_context=ctx,  # type: ignore[arg-type]
        )
        cat_err = ToolErrorResponse(**bad_cat)
        assert cat_err.error_code == "VALIDATION_ERROR"
        assert "seat_preference" in cat_err.recovery_hint

        # Sensitive credit-card-like PII is rejected and never written to state or SQLite
        pii_attempt = save_traveler_preference(
            category="general_notes",
            value="My card is 4111 2222 3333 4444",
            tool_context=ctx,  # type: ignore[arg-type]
        )
        pii_err = ToolErrorResponse(**pii_attempt)
        assert pii_err.error_code == "SENSITIVE_PII_REJECTED"
        assert "user:pref:general_notes" not in ctx.state
        assert await isolated_memory_store.get_preferences("user_safe") == {}

        # Missing tool_context / user_id returns MISSING_CONTEXT without raising
        missing_save = save_traveler_preference(
            category="seat_preference",
            value="aisle",
            tool_context=None,
        )
        assert ToolErrorResponse(**missing_save).error_code == "MISSING_CONTEXT"

        missing_load = await retrieve_traveler_preferences(
            category="all",
            tool_context=None,
        )
        assert ToolErrorResponse(**missing_load).error_code == "MISSING_CONTEXT"

    @pytest.mark.parametrize(
        "tool_fn",
        [save_traveler_preference, retrieve_traveler_preferences],
    )
    def test_memory_tools_adk_declaration_hides_tool_context(
        self, tool_fn: object
    ) -> None:
        adk_tool = FunctionTool(tool_fn)  # type: ignore[arg-type]
        decl = adk_tool._get_declaration()
        assert decl is not None
        schema = decl.parameters_json_schema
        assert isinstance(schema, dict)
        assert "tool_context" not in schema.get("properties", {})
