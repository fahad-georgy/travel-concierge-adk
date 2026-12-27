"""Persistent session management, user-isolated long-term memory, and async consolidation.

Implements Pillar 2 (Context & Memory) for WanderWise:
1. ``create_persistent_session_service``: ADK ``DatabaseSessionService`` factory backed by
   SQLite+aiosqlite by default and configurable via ``WANDERWISE_SESSION_DB_URL``.
2. ``AsyncTravelerMemoryStore``: SQLite-backed long-term traveler preference store with
   strict ``user_id`` isolation.
3. ``schedule_async_memory_consolidation`` & ``after_agent_memory_consolidation_callback``:
   non-blocking ``asyncio.create_task`` background memory extraction and persistence.
4. ``save_traveler_preference`` & ``retrieve_traveler_preferences``: richly documented ADK
   tools with Pydantic v2 validation and guided error recovery.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import re
from typing import Any

import aiosqlite
from google.adk.agents.callback_context import CallbackContext
from google.adk.sessions import DatabaseSessionService, State
from google.adk.tools import ToolContext
from google.genai import types
from pydantic import ValidationError

from travel_concierge.observability import get_structured_logger
from travel_concierge.pii import DEFAULT_PII_REDACTOR, PIIRedactor
from travel_concierge.schemas import (
    PreferenceCategory,
    RetrievePreferencesInput,
    RetrievePreferencesOutput,
    SavePreferenceInput,
    SavePreferenceOutput,
    ToolErrorCode,
    ToolErrorResponse,
)

logger = get_structured_logger("travel_concierge.memory")

SESSION_DB_URL_ENV_VAR: str = "WANDERWISE_SESSION_DB_URL"
MEMORY_DB_PATH_ENV_VAR: str = "WANDERWISE_MEMORY_DB_PATH"
DEFAULT_SESSION_SQLITE_URL: str = "sqlite+aiosqlite:///./wanderwise_sessions.db"
DEFAULT_MEMORY_DB_PATH: str = "./wanderwise_memory.db"
USER_PREF_STATE_PREFIX: str = f"{State.USER_PREFIX}pref:"

VALID_PREFERENCE_CATEGORIES: tuple[PreferenceCategory, ...] = (
    "seat_preference",
    "dietary_needs",
    "hotel_style",
    "preferred_budget",
    "cabin_class",
    "loyalty_tier",
    "accessibility",
    "general_notes",
)

_CREDIT_CARD_RE = re.compile(r"(?:\d[ -]*?){13,19}")
_SEAT_RE = re.compile(r"\b(aisle|window|middle)\s+seat", re.IGNORECASE)
_DIETARY_RE = re.compile(
    r"\b(vegetarian|vegan|gluten[- ]free|halal|kosher|dairy[- ]free|nut[- ]free|pescatarian)\b",
    re.IGNORECASE,
)
_HOTEL_STYLE_RE = re.compile(
    r"\b(boutique|luxury|budget|resort|minimalist|business|5-star|4-star|3-star)\s+(?:hotel|hotels|stay|stays|property|properties)\b",
    re.IGNORECASE,
)
_CABIN_RE = re.compile(
    r"\b(business\s+class|premium\s+economy|economy\s+class)\b",
    re.IGNORECASE,
)
_BUDGET_RE = re.compile(
    r"(?:budget|under|up\s+to|max(?:imum)?)\s*(?:of\s*|is\s*)?\$\s*(\d{3,5}(?:\.\d{1,2})?)",
    re.IGNORECASE,
)

# Registry of active background consolidation/persistence tasks to prevent premature GC
# and allow clean awaiting in tests or application shutdown hooks.
_BACKGROUND_MEMORY_TASKS: set[asyncio.Task[Any]] = set()
_DEFAULT_MEMORY_STORE: AsyncTravelerMemoryStore | None = None


def normalize_async_db_url(db_url: str) -> str:
    """Normalize standard SQLite/PostgreSQL URLs to use async SQLAlchemy drivers.

    ADK's ``DatabaseSessionService`` requires an asynchronous SQLAlchemy driver
    (such as ``sqlite+aiosqlite://`` or ``postgresql+asyncpg://``).

    Args:
        db_url: Raw SQLAlchemy connection URL string.

    Returns:
        str: Connection URL guaranteed to specify an async driver for SQLite/PostgreSQL.
    """
    cleaned = db_url.strip()
    if cleaned.startswith("sqlite://"):
        return "sqlite+aiosqlite://" + cleaned[len("sqlite://") :]
    if cleaned.startswith("postgresql://"):
        return "postgresql+asyncpg://" + cleaned[len("postgresql://") :]
    if cleaned.startswith("postgres://"):
        return "postgresql+asyncpg://" + cleaned[len("postgres://") :]
    return cleaned


def _ensure_sqlite_parent_dir(db_url: str) -> None:
    """Create the parent directory for a file-backed SQLite URL if needed."""
    prefix = "sqlite+aiosqlite:///"
    if not db_url.startswith(prefix):
        return
    raw_path = db_url[len(prefix) :].split("?", 1)[0]
    if not raw_path or raw_path == ":memory:":
        return
    db_file = Path(raw_path)
    if db_file.parent and str(db_file.parent) not in ("", "."):
        db_file.parent.mkdir(parents=True, exist_ok=True)


def create_persistent_session_service(
    db_url: str | None = None,
    **engine_kwargs: Any,
) -> DatabaseSessionService:
    """Create a persistent ADK ``DatabaseSessionService`` backed by SQLite by default.

    Resolves the database URL from ``db_url``, falling back to the
    ``WANDERWISE_SESSION_DB_URL`` environment variable (so production deployments can
    point to Cloud SQL / PostgreSQL) and finally to a local SQLite database file.

    Args:
        db_url: Optional SQLAlchemy database URL (e.g.,
            ``"sqlite+aiosqlite:///./wanderwise_sessions.db"`` or
            ``"postgresql+asyncpg://user:pass@host/db"``).
        **engine_kwargs: Optional keyword arguments forwarded to SQLAlchemy's
            ``create_async_engine``.

    Returns:
        DatabaseSessionService: Configured persistent ADK session service.
    """
    raw_url = db_url or os.environ.get(SESSION_DB_URL_ENV_VAR) or DEFAULT_SESSION_SQLITE_URL
    resolved_url = normalize_async_db_url(raw_url)
    _ensure_sqlite_parent_dir(resolved_url)
    return DatabaseSessionService(db_url=resolved_url, **engine_kwargs)


def _validate_user_id(user_id: str) -> str:
    """Ensure user_id is a non-empty string to guarantee tenant isolation."""
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("user_id must be a non-empty string for cross-user memory isolation.")
    return user_id.strip()


class AsyncTravelerMemoryStore:
    """Persistent SQLite-backed long-term traveler preference store isolated by ``user_id``.

    Stores durable traveler preferences (such as seat preference, dietary needs, hotel
    style, cabin class, and preferred budget) in a lightweight SQLite database accessed
    asynchronously via ``aiosqlite``. Every query enforces strict ``WHERE user_id = ?``
    filtering so preferences can never leak across users.
    """

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        redactor: PIIRedactor | None = None,
    ) -> None:
        """Initialize the store pointing at a persistent SQLite file.

        Args:
            db_path: Path to the SQLite database file. Defaults to the
                ``WANDERWISE_MEMORY_DB_PATH`` environment variable or
                ``./wanderwise_memory.db``.
            redactor: Optional ``PIIRedactor`` used to scrub preference values before
                persisting them to SQLite. Defaults to ``DEFAULT_PII_REDACTOR``.
        """
        resolved = db_path or os.environ.get(MEMORY_DB_PATH_ENV_VAR) or DEFAULT_MEMORY_DB_PATH
        self.db_path = Path(resolved)
        self.redactor: PIIRedactor = redactor or DEFAULT_PII_REDACTOR
        self._init_lock = asyncio.Lock()
        self._initialized = False

    async def initialize(self) -> None:
        """Create the ``traveler_preferences`` table and user index if they do not exist."""
        if self._initialized and self.db_path.exists():
            return
        async with self._init_lock:
            if self._initialized and self.db_path.exists():
                return
            if self.db_path.parent and str(self.db_path.parent) not in ("", "."):
                self.db_path.parent.mkdir(parents=True, exist_ok=True)
            async with aiosqlite.connect(self.db_path) as db:
                await db.execute("PRAGMA journal_mode=WAL;")
                await db.execute(
                    """
                    CREATE TABLE IF NOT EXISTS traveler_preferences (
                        user_id TEXT NOT NULL,
                        category TEXT NOT NULL,
                        value TEXT NOT NULL,
                        source TEXT NOT NULL DEFAULT 'explicit',
                        updated_at TEXT NOT NULL,
                        PRIMARY KEY (user_id, category)
                    )
                    """
                )
                await db.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_traveler_preferences_user
                    ON traveler_preferences (user_id)
                    """
                )
                await db.commit()
            self._initialized = True

    async def upsert_preference(
        self,
        user_id: str,
        category: str,
        value: str,
        *,
        source: str = "explicit",
    ) -> None:
        """Insert or update a single preference for ``user_id``.

        Args:
            user_id: Unique owner identifier for strict cross-user isolation.
            category: Validated preference category name.
            value: Preference value string (sensitive PII rejected).
            source: Provenance tag (e.g., ``"explicit"`` or ``"consolidated"``).
        """
        clean_user = _validate_user_id(user_id)
        scrubbed_value = self.redactor.redact_text(str(value))
        validated = SavePreferenceInput(
            category=category,  # type: ignore[arg-type]
            value=scrubbed_value,
        )
        await self.initialize()
        now_iso = datetime.now(timezone.utc).isoformat()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO traveler_preferences (user_id, category, value, source, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(user_id, category) DO UPDATE SET
                    value = excluded.value,
                    source = excluded.source,
                    updated_at = excluded.updated_at
                """,
                (clean_user, validated.category, validated.value, source, now_iso),
            )
            await db.commit()

    async def upsert_preferences(
        self,
        user_id: str,
        preferences: Mapping[str, str],
        *,
        source: str = "consolidated",
    ) -> int:
        """Insert or update multiple preferences atomically for ``user_id``.

        Invalid categories or values containing sensitive PII are skipped safely.

        Args:
            user_id: Unique owner identifier for strict cross-user isolation.
            preferences: Mapping of preference categories to values.
            source: Provenance tag recorded with each row.

        Returns:
            int: Number of valid preferences persisted.
        """
        clean_user = _validate_user_id(user_id)
        rows: list[tuple[str, str, str, str, str]] = []
        now_iso = datetime.now(timezone.utc).isoformat()
        for raw_category, raw_value in preferences.items():
            try:
                scrubbed_value = self.redactor.redact_text(str(raw_value))
                validated = SavePreferenceInput(
                    category=raw_category,  # type: ignore[arg-type]
                    value=scrubbed_value,
                )
            except ValidationError:
                logger.warning(
                    "Skipping invalid consolidated preference category=%r for user_id=%r",
                    raw_category,
                    clean_user,
                )
                continue
            rows.append(
                (clean_user, validated.category, validated.value, source, now_iso)
            )

        if not rows:
            return 0

        await self.initialize()
        async with aiosqlite.connect(self.db_path) as db:
            await db.executemany(
                """
                INSERT INTO traveler_preferences (user_id, category, value, source, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(user_id, category) DO UPDATE SET
                    value = excluded.value,
                    source = excluded.source,
                    updated_at = excluded.updated_at
                """,
                rows,
            )
            await db.commit()
        return len(rows)

    async def get_preferences(
        self,
        user_id: str,
        category: str | None = None,
    ) -> dict[str, str]:
        """Retrieve stored preferences strictly scoped to ``user_id``.

        Args:
            user_id: Unique owner identifier to query.
            category: Optional single category filter; returns all categories when
                ``None`` or ``"all"``.

        Returns:
            dict[str, str]: Mapping of ``category -> value`` for ``user_id``.
        """
        clean_user = _validate_user_id(user_id)
        await self.initialize()
        async with aiosqlite.connect(self.db_path) as db:
            if category and category != "all":
                cursor = await db.execute(
                    """
                    SELECT category, value
                    FROM traveler_preferences
                    WHERE user_id = ? AND category = ?
                    ORDER BY category ASC
                    """,
                    (clean_user, category),
                )
            else:
                cursor = await db.execute(
                    """
                    SELECT category, value
                    FROM traveler_preferences
                    WHERE user_id = ?
                    ORDER BY category ASC
                    """,
                    (clean_user,),
                )
            rows = await cursor.fetchall()
        return {str(cat): str(val) for cat, val in rows}

    async def delete_user_preferences(self, user_id: str) -> int:
        """Delete all preferences belonging to ``user_id`` without affecting other users.

        Args:
            user_id: Unique owner identifier whose preferences should be removed.

        Returns:
            int: Number of deleted preference rows.
        """
        clean_user = _validate_user_id(user_id)
        await self.initialize()
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                "DELETE FROM traveler_preferences WHERE user_id = ?",
                (clean_user,),
            )
            await db.commit()
            return cursor.rowcount or 0


def get_default_memory_store() -> AsyncTravelerMemoryStore:
    """Return the process-wide default ``AsyncTravelerMemoryStore`` instance."""
    global _DEFAULT_MEMORY_STORE
    if _DEFAULT_MEMORY_STORE is None:
        _DEFAULT_MEMORY_STORE = AsyncTravelerMemoryStore()
    return _DEFAULT_MEMORY_STORE


def configure_default_memory_store(store: AsyncTravelerMemoryStore | None) -> None:
    """Configure or reset the default ``AsyncTravelerMemoryStore`` used by ADK tools.

    Args:
        store: Custom ``AsyncTravelerMemoryStore`` instance (e.g., backed by a test
            temporary directory), or ``None`` to reset to lazy default creation.
    """
    global _DEFAULT_MEMORY_STORE
    _DEFAULT_MEMORY_STORE = store


def _extract_texts_from_events(events: Sequence[Any] | None) -> list[str]:
    """Extract plain-text utterances from ADK ``Event`` objects or raw strings."""
    if not events:
        return []
    texts: list[str] = []
    for event in events:
        if isinstance(event, str):
            texts.append(event)
            continue
        author = getattr(event, "author", None)
        # Prioritize user turns and state-bearing turns to avoid echoing boilerplate
        if author not in (None, "user"):
            continue
        content = getattr(event, "content", None)
        parts = getattr(content, "parts", None) if content is not None else None
        if not parts:
            continue
        for part in parts:
            text = getattr(part, "text", None)
            if isinstance(text, str) and text.strip():
                texts.append(text.strip())
    return texts


def extract_preferences_from_context(
    *,
    session_state: Mapping[str, Any] | None = None,
    events: Sequence[Any] | None = None,
    redactor: PIIRedactor | None = None,
) -> dict[str, str]:
    """Extract durable traveler preferences from session state and user utterances.

    Combines explicit ``user:pref:<category>`` session state entries with lightweight
    pattern extraction over user utterances while actively scrubbing PII via
    ``PIIRedactor`` prior to consolidation.

    Args:
        session_state: Optional session state mapping containing ``user:pref:*`` keys.
        events: Optional sequence of ADK ``Event`` objects or user message strings.
        redactor: Optional ``PIIRedactor`` override; defaults to ``DEFAULT_PII_REDACTOR``.

    Returns:
        dict[str, str]: Extracted, PII-scrubbed ``category -> value`` pairs ready for
        consolidation.
    """
    active_redactor = redactor or DEFAULT_PII_REDACTOR
    extracted: dict[str, str] = {}

    for raw_text in _extract_texts_from_events(events):
        text = active_redactor.redact_text(raw_text)
        seat_match = _SEAT_RE.search(text)
        if seat_match:
            extracted["seat_preference"] = f"{seat_match.group(1).lower()} seat"

        dietary_matches = _DIETARY_RE.findall(text)
        if dietary_matches:
            unique_diets = list(dict.fromkeys(m.lower().replace(" ", "-") for m in dietary_matches))
            extracted["dietary_needs"] = ", ".join(unique_diets)

        hotel_match = _HOTEL_STYLE_RE.search(text)
        if hotel_match:
            extracted["hotel_style"] = f"{hotel_match.group(1).lower()} hotel"

        cabin_match = _CABIN_RE.search(text)
        if cabin_match:
            normalized_cabin = cabin_match.group(1).lower().replace(" class", "").replace(" ", "_")
            extracted["cabin_class"] = normalized_cabin

        budget_match = _BUDGET_RE.search(text)
        if budget_match:
            extracted["preferred_budget"] = f"${budget_match.group(1)} USD"

    # Explicit user:pref:<category> session state entries take precedence over heuristics.
    if session_state:
        for key, raw_val in session_state.items():
            if not isinstance(raw_val, (str, int, float)) or isinstance(raw_val, bool):
                continue
            val_str = active_redactor.redact_text(str(raw_val).strip())
            if not val_str:
                continue
            if key.startswith(USER_PREF_STATE_PREFIX):
                category = key[len(USER_PREF_STATE_PREFIX) :]
                if category in VALID_PREFERENCE_CATEGORIES:
                    extracted[category] = val_str
            elif key.startswith(State.USER_PREFIX):
                category = key[len(State.USER_PREFIX) :]
                if category in VALID_PREFERENCE_CATEGORIES:
                    extracted[category] = val_str

    return extracted


def _track_background_task(task: asyncio.Task[Any]) -> asyncio.Task[Any]:
    """Register a background task for lifecycle tracking and safe exception logging."""
    _BACKGROUND_MEMORY_TASKS.add(task)

    def _on_done(completed: asyncio.Task[Any]) -> None:
        _BACKGROUND_MEMORY_TASKS.discard(completed)
        if completed.cancelled():
            return
        exc = completed.exception()
        if exc is not None:
            logger.error(
                "Background traveler memory task %r failed without blocking caller: %s",
                completed.get_name(),
                exc,
                exc_info=exc,
            )

    task.add_done_callback(_on_done)
    return task


def get_pending_memory_tasks() -> set[asyncio.Task[Any]]:
    """Return a snapshot of currently running background memory tasks."""
    return set(_BACKGROUND_MEMORY_TASKS)


async def wait_for_memory_tasks(timeout: float = 5.0) -> None:
    """Await all currently scheduled background memory tasks (useful in tests/shutdown).

    Args:
        timeout: Maximum seconds to wait for pending background tasks.
    """
    while _BACKGROUND_MEMORY_TASKS:
        pending = list(_BACKGROUND_MEMORY_TASKS)
        await asyncio.wait(pending, timeout=timeout)
        if _BACKGROUND_MEMORY_TASKS >= set(pending):
            break


def schedule_async_memory_consolidation(
    user_id: str,
    *,
    session_state: Mapping[str, Any] | None = None,
    events: Sequence[Any] | None = None,
    memory_store: AsyncTravelerMemoryStore | None = None,
) -> asyncio.Task[dict[str, str]]:
    """Schedule non-blocking background extraction and SQLite persistence of memories.

    Snapshots ``session_state`` and ``events`` synchronously, then spawns an
    ``asyncio.create_task`` coroutine so UI/agent turn latency is never blocked by
    memory extraction or disk I/O. Any error inside the task is caught and logged.

    Args:
        user_id: Isolated user identifier owning the session.
        session_state: Optional mapping of current ADK session state.
        events: Optional sequence of ADK session ``Event`` objects or message strings.
        memory_store: Target ``AsyncTravelerMemoryStore``; defaults to the configured
            process store.

    Returns:
        asyncio.Task[dict[str, str]]: Non-blocking task resolving to the dictionary of
        consolidated preferences written for ``user_id``.
    """
    clean_user = _validate_user_id(user_id)
    state_snapshot = dict(session_state) if session_state is not None else {}
    events_snapshot = list(events) if events is not None else []
    target_store = memory_store or get_default_memory_store()

    async def _run_consolidation() -> dict[str, str]:
        try:
            extracted = extract_preferences_from_context(
                session_state=state_snapshot,
                events=events_snapshot,
                redactor=target_store.redactor,
            )
            if extracted:
                await target_store.upsert_preferences(
                    clean_user,
                    extracted,
                    source="consolidated",
                )
            return extracted
        except Exception as exc:
            logger.error(
                "Error consolidating traveler memories for user_id=%r: %s",
                clean_user,
                exc,
                exc_info=True,
            )
            return {}

    loop = asyncio.get_running_loop()
    task = loop.create_task(
        _run_consolidation(),
        name=f"wanderwise-memory-consolidation-{clean_user}",
    )
    return _track_background_task(task)


def _snapshot_state(state_obj: Any) -> dict[str, Any]:
    """Convert an ADK ``State`` object or plain mapping into a shallow dictionary."""
    if state_obj is None:
        return {}
    if hasattr(state_obj, "to_dict") and callable(state_obj.to_dict):
        return dict(state_obj.to_dict())
    if isinstance(state_obj, Mapping):
        return dict(state_obj)
    return {}


def build_after_agent_memory_callback(
    memory_store: AsyncTravelerMemoryStore | None = None,
) -> Callable[[CallbackContext], types.Content | None]:
    """Build an ADK ``after_agent_callback`` that triggers non-blocking memory consolidation.

    Args:
        memory_store: Optional ``AsyncTravelerMemoryStore`` override; uses the default
            store when omitted.

    Returns:
        Callable[[CallbackContext], types.Content | None]: Callback compatible with
        ``LlmAgent(after_agent_callback=...)`` that schedules background consolidation
        and immediately returns ``None``.
    """

    def _callback(callback_context: CallbackContext) -> types.Content | None:
        try:
            session = getattr(callback_context, "session", None)
            user_id = getattr(callback_context, "user_id", None) or getattr(
                session, "user_id", None
            )
            if not user_id:
                logger.warning(
                    "Skipping memory consolidation callback: no user_id on callback_context."
                )
                return None

            merged_state = _snapshot_state(getattr(session, "state", None))
            merged_state.update(_snapshot_state(getattr(callback_context, "state", None)))
            events = getattr(session, "events", None)

            schedule_async_memory_consolidation(
                user_id=user_id,
                session_state=merged_state,
                events=events,
                memory_store=memory_store,
            )
        except Exception as exc:
            logger.error(
                "Failed to schedule async memory consolidation in after_agent_callback: %s",
                exc,
                exc_info=True,
            )
        return None

    return _callback


after_agent_memory_consolidation_callback: Callable[
    [CallbackContext], types.Content | None
] = build_after_agent_memory_callback()


def _memory_error_dict(
    error_code: ToolErrorCode,
    message: str,
    recovery_hint: str,
) -> dict[str, Any]:
    """Return a JSON-serializable ToolErrorResponse dictionary."""
    return ToolErrorResponse(
        error_code=error_code,
        message=message,
        recovery_hint=recovery_hint,
    ).model_dump()


def _resolve_tool_user_and_state(
    tool_context: ToolContext | None,
) -> tuple[str | None, Any]:
    """Extract (user_id, state_mapping) from an ADK ToolContext or compatible mock."""
    if tool_context is None:
        return None, None
    session = getattr(tool_context, "session", None)
    user_id = getattr(tool_context, "user_id", None) or getattr(session, "user_id", None)
    state = getattr(tool_context, "state", None)
    if state is None and session is not None:
        state = getattr(session, "state", None)
    return user_id, state


def save_traveler_preference(
    category: str,
    value: str,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Save a durable traveler preference to ``user:`` session state and async long-term memory.

    Validates ``category`` and ``value`` using ``SavePreferenceInput``, rejects sensitive
    payment PII, writes immediately to ``tool_context.state["user:pref:<category>"]`` so
    the preference is active in the current session, and schedules non-blocking
    background persistence to ``AsyncTravelerMemoryStore`` via ``asyncio.create_task``.

    Args:
        category: Preference category to store. Must be one of ``"seat_preference"``,
            ``"dietary_needs"``, ``"hotel_style"``, ``"preferred_budget"``,
            ``"cabin_class"``, ``"loyalty_tier"``, ``"accessibility"``, or
            ``"general_notes"``.
        value: Concise description of the traveler's preference (1 to 250 characters,
            containing no real credit card or sensitive PII numbers).
        tool_context: Automatically injected Google ADK ``ToolContext`` providing
            ``user_id`` and session ``state`` access.

    Returns:
        dict[str, Any]: On success, a dictionary matching ``SavePreferenceOutput`` with
        ``status="success"``, ``state_key``, and ``async_persistence_scheduled``. On
        validation or context error, a ``ToolErrorResponse`` dictionary with an
        actionable ``recovery_hint``.

    Example:
        >>> # Within an ADK agent tool invocation:
        >>> result = save_traveler_preference(
        ...     category="seat_preference",
        ...     value="aisle seat near front",
        ...     tool_context=ctx,
        ... )
        >>> result["status"]
        'success'
        >>> result["state_key"]
        'user:pref:seat_preference'
    """
    try:
        try:
            validated = SavePreferenceInput(
                category=category,  # type: ignore[arg-type]
                value=value,
            )
        except ValidationError as exc:
            details = "; ".join(
                f"{'.'.join(str(x) for x in err.get('loc', ()))}: {err.get('msg', '')}"
                for err in exc.errors()
            )
            if "Sensitive payment/card numbers" in details:
                return _memory_error_dict(
                    error_code="SENSITIVE_PII_REJECTED",
                    message=f"Rejected preference containing sensitive payment PII: {details}",
                    recovery_hint=(
                        "Never store credit card or sensitive ID numbers in preferences. "
                        "Save only non-sensitive travel preferences (e.g., 'aisle seat')."
                    ),
                )
            return _memory_error_dict(
                error_code="VALIDATION_ERROR",
                message=f"Invalid traveler preference input: {details}",
                recovery_hint=(
                    f"Set category to one of {list(VALID_PREFERENCE_CATEGORIES)} and "
                    "provide a non-empty value (1-250 chars) without sensitive PII."
                ),
            )

        user_id, state = _resolve_tool_user_and_state(tool_context)
        if not user_id or not str(user_id).strip():
            return _memory_error_dict(
                error_code="MISSING_CONTEXT",
                message="Cannot save traveler preference without an active user_id in tool_context.",
                recovery_hint=(
                    "Invoke save_traveler_preference within an authenticated ADK session "
                    "where tool_context.user_id is populated."
                ),
            )
        clean_user = str(user_id).strip()

        state_key = f"{USER_PREF_STATE_PREFIX}{validated.category}"
        store = get_default_memory_store()
        scrubbed_value = store.redactor.redact_text(validated.value)
        if state is not None:
            state[state_key] = scrubbed_value

        scheduled_async = False
        try:
            loop = asyncio.get_running_loop()
            task = loop.create_task(
                store.upsert_preference(
                    clean_user,
                    validated.category,
                    scrubbed_value,
                    source="explicit_tool",
                ),
                name=f"wanderwise-save-pref-{clean_user}-{validated.category}",
            )
            _track_background_task(task)
            scheduled_async = True
        except RuntimeError:
            # No running event loop (e.g., synchronous caller): persist cleanly via asyncio.run.
            asyncio.run(
                store.upsert_preference(
                    clean_user,
                    validated.category,
                    scrubbed_value,
                    source="explicit_tool",
                )
            )

        return SavePreferenceOutput(
            user_id=clean_user,
            category=validated.category,
            value=scrubbed_value,
            state_key=state_key,
            async_persistence_scheduled=scheduled_async,
        ).model_dump()
    except Exception as exc:  # pragma: no cover - defensive safety net
        return _memory_error_dict(
            error_code="INTERNAL_TOOL_ERROR",
            message=f"Unexpected error in save_traveler_preference: {exc}",
            recovery_hint=(
                f"Pass a valid category in {list(VALID_PREFERENCE_CATEGORIES)} and a "
                "concise string value, then retry."
            ),
        )


async def retrieve_traveler_preferences(
    category: str = "all",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Retrieve stored traveler preferences from ``user:`` session state and SQLite memory.

    Merges persistent preferences for ``tool_context.user_id`` from
    ``AsyncTravelerMemoryStore`` with any in-flight ``user:pref:*`` entries in
    ``tool_context.state``, hydrating session state with recalled long-term preferences
    while strictly isolating each ``user_id``.

    Args:
        category: Specific preference category to fetch (one of ``"seat_preference"``,
            ``"dietary_needs"``, ``"hotel_style"``, ``"preferred_budget"``,
            ``"cabin_class"``, ``"loyalty_tier"``, ``"accessibility"``,
            ``"general_notes"``), or ``"all"`` to retrieve every saved preference.
            Defaults to ``"all"``.
        tool_context: Automatically injected Google ADK ``ToolContext`` providing
            ``user_id`` and session ``state`` access.

    Returns:
        dict[str, Any]: On success, a dictionary matching ``RetrievePreferencesOutput``
        with ``status="success"``, ``preferences``, ``total_preferences``, and
        ``source``. On validation or context failure, a ``ToolErrorResponse`` dictionary
        with an actionable ``recovery_hint``.

    Example:
        >>> # Within an async ADK agent tool invocation:
        >>> prefs = await retrieve_traveler_preferences(category="all", tool_context=ctx)
        >>> prefs["status"]
        'success'
        >>> prefs["preferences"].get("seat_preference")
        'aisle seat near front'
    """
    try:
        try:
            validated = RetrievePreferencesInput(
                category=category,  # type: ignore[arg-type]
            )
        except ValidationError as exc:
            details = "; ".join(
                f"{'.'.join(str(x) for x in err.get('loc', ()))}: {err.get('msg', '')}"
                for err in exc.errors()
            )
            return _memory_error_dict(
                error_code="VALIDATION_ERROR",
                message=f"Invalid preference lookup category: {details}",
                recovery_hint=(
                    f"Use category='all' or choose one of {list(VALID_PREFERENCE_CATEGORIES)}."
                ),
            )

        user_id, state = _resolve_tool_user_and_state(tool_context)
        if not user_id or not str(user_id).strip():
            return _memory_error_dict(
                error_code="MISSING_CONTEXT",
                message="Cannot retrieve traveler preferences without an active user_id in tool_context.",
                recovery_hint=(
                    "Invoke retrieve_traveler_preferences within an authenticated ADK "
                    "session where tool_context.user_id is populated."
                ),
            )
        clean_user = str(user_id).strip()

        store = get_default_memory_store()
        store_prefs = await store.get_preferences(
            clean_user,
            category=None if validated.category == "all" else validated.category,
        )

        state_prefs: dict[str, str] = {}
        state_snapshot = _snapshot_state(state)
        for key, raw_val in state_snapshot.items():
            if not key.startswith(USER_PREF_STATE_PREFIX):
                continue
            cat = key[len(USER_PREF_STATE_PREFIX) :]
            if cat not in VALID_PREFERENCE_CATEGORIES:
                continue
            if validated.category != "all" and cat != validated.category:
                continue
            if isinstance(raw_val, str) and raw_val.strip():
                state_prefs[cat] = raw_val.strip()

        # Hydrate session state with persistent preferences not yet loaded in this session.
        if state is not None:
            for cat, val in store_prefs.items():
                state_key = f"{USER_PREF_STATE_PREFIX}{cat}"
                if state_key not in state_snapshot:
                    state[state_key] = val

        merged = dict(store_prefs)
        merged.update(state_prefs)

        if store_prefs and state_prefs:
            source = "merged"
        elif state_prefs:
            source = "session_state"
        elif store_prefs:
            source = "memory_store"
        else:
            source = "empty"

        return RetrievePreferencesOutput(
            user_id=clean_user,
            preferences=merged,
            total_preferences=len(merged),
            source=source,  # type: ignore[arg-type]
        ).model_dump()
    except Exception as exc:  # pragma: no cover - defensive safety net
        return _memory_error_dict(
            error_code="INTERNAL_TOOL_ERROR",
            message=f"Unexpected error in retrieve_traveler_preferences: {exc}",
            recovery_hint="Retry retrieve_traveler_preferences with category='all'.",
        )
