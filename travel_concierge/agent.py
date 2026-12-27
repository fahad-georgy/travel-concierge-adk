"""Multi-agent Coordinator + Specialist hierarchy for the WanderWise Travel Concierge.

Implements Pillar 3 orchestration with strict least-privilege tool scoping and strategic
model routing:
- ``wanderwise_coordinator`` (``root_agent``) on ``PLANNING_MODEL`` (``gemini-2.5-pro``):
  manages traveler preference memory, synthesizes multi-step trip plans, and delegates
  search/budgeting and booking execution to specialized sub-agents.
- ``search_specialist_agent`` on ``EXECUTION_MODEL`` (``gemini-2.5-flash``):
  read-only flight search, hotel search, and itemized budget estimation.
- ``booking_specialist_agent`` on ``EXECUTION_MODEL`` (``gemini-2.5-flash``):
  verified synthetic reservation submission with HITL confirmation above $500 USD.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from google.adk.agents import LlmAgent
from google.adk.agents.callback_context import CallbackContext
from google.genai import types

from travel_concierge.app_config import create_wanderwise_app
from travel_concierge.memory import (
    after_agent_memory_consolidation_callback,
    retrieve_traveler_preferences,
    save_traveler_preference,
)
from travel_concierge.prompts import (
    BOOKING_SPECIALIST_SYSTEM_PROMPT,
    COORDINATOR_SYSTEM_PROMPT,
    SEARCH_SPECIALIST_SYSTEM_PROMPT,
)
from travel_concierge.routing import (
    EXECUTION_MODEL,
    PLANNING_MODEL,
)
from travel_concierge.tools import (
    calculate_trip_budget_estimate,
    search_synthetic_flights,
    search_synthetic_hotels,
    submit_synthetic_booking_request,
)


def build_search_specialist_agent(
    *,
    model: str = EXECUTION_MODEL,
) -> LlmAgent:
    """Construct the read-only Search & Budget Specialist ``LlmAgent`` (Flash tier)."""
    return LlmAgent(
        name="search_specialist_agent",
        model=model,
        description=(
            "Read-only synthetic travel research specialist that searches flights, "
            "searches hotels, and calculates itemized trip budget estimates across "
            "New York (JFK), Tokyo (NRT), London (LHR), and Paris (CDG)."
        ),
        instruction=SEARCH_SPECIALIST_SYSTEM_PROMPT,
        tools=[
            search_synthetic_flights,
            search_synthetic_hotels,
            calculate_trip_budget_estimate,
        ],
    )


def build_booking_specialist_agent(
    *,
    model: str = EXECUTION_MODEL,
) -> LlmAgent:
    """Construct the Synthetic Booking Specialist ``LlmAgent`` (Flash tier)."""
    return LlmAgent(
        name="booking_specialist_agent",
        model=model,
        description=(
            "Synthetic reservation specialist that validates flight/hotel alignment and "
            "submits approved synthetic bookings with Human-in-the-Loop confirmation "
            "for totals exceeding $500.00 USD."
        ),
        instruction=BOOKING_SPECIALIST_SYSTEM_PROMPT,
        tools=[
            submit_synthetic_booking_request,
        ],
    )


def build_coordinator_agent(
    *,
    planning_model: str = PLANNING_MODEL,
    execution_model: str = EXECUTION_MODEL,
    sub_agents: list[LlmAgent] | None = None,
    after_agent_callback: Callable[[CallbackContext], types.Content | None]
    | None = after_agent_memory_consolidation_callback,
) -> LlmAgent:
    """Construct the root WanderWise Coordinator ``LlmAgent`` (Pro planning tier)."""
    resolved_sub_agents: list[Any] = (
        list(sub_agents)
        if sub_agents is not None
        else [
            build_search_specialist_agent(model=execution_model),
            build_booking_specialist_agent(model=execution_model),
        ]
    )
    return LlmAgent(
        name="wanderwise_coordinator",
        model=planning_model,
        description=(
            "Lead WanderWise Smart Travel Concierge coordinating traveler preference "
            "memory, itinerary discovery, budget checks, and verified synthetic bookings."
        ),
        instruction=COORDINATOR_SYSTEM_PROMPT,
        tools=[
            retrieve_traveler_preferences,
            save_traveler_preference,
        ],
        sub_agents=resolved_sub_agents,
        after_agent_callback=after_agent_callback,
    )


search_specialist_agent: LlmAgent = build_search_specialist_agent()
booking_specialist_agent: LlmAgent = build_booking_specialist_agent()
root_agent: LlmAgent = build_coordinator_agent(
    sub_agents=[search_specialist_agent, booking_specialist_agent],
)
wanderwise_coordinator: LlmAgent = root_agent

# Default ADK App entrypoint combining Coordinator, Compaction, Resumability, & Guardrails.
app = create_wanderwise_app(root_agent)
