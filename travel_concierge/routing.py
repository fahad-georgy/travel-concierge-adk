"""Strategic model routing for WanderWise multi-agent FinOps and latency optimization.

Routes high-ambiguity planning/orchestration turns to a frontier reasoning model tier
(default ``gemini-2.5-pro``) while offloading deterministic, schema-constrained tool
execution and sliding-window summarization to a fast, cost-efficient tier (default
``gemini-2.5-flash``).
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Literal

TaskType = Literal["planning", "execution", "summarization"]

PLANNING_MODEL_ENV_VAR: str = "WANDERWISE_PLANNING_MODEL"
EXECUTION_MODEL_ENV_VAR: str = "WANDERWISE_EXECUTION_MODEL"
SUMMARIZATION_MODEL_ENV_VAR: str = "WANDERWISE_SUMMARIZATION_MODEL"

DEFAULT_PLANNING_MODEL: str = "gemini-2.5-pro"
DEFAULT_EXECUTION_MODEL: str = "gemini-2.5-flash"
DEFAULT_SUMMARIZATION_MODEL: str = "gemini-2.5-flash"

# Module-level defaults resolved at import time (and dynamically inspectable via ModelRouter).
PLANNING_MODEL: str = os.environ.get(PLANNING_MODEL_ENV_VAR, DEFAULT_PLANNING_MODEL)
EXECUTION_MODEL: str = os.environ.get(EXECUTION_MODEL_ENV_VAR, DEFAULT_EXECUTION_MODEL)
SUMMARIZATION_MODEL: str = os.environ.get(
    SUMMARIZATION_MODEL_ENV_VAR, DEFAULT_SUMMARIZATION_MODEL
)

ROUTING_RATIONALE: dict[TaskType, str] = {
    "planning": (
        "Coordinator orchestration requires multi-constraint reasoning, preference "
        "synthesis, ambiguity resolution, and specialist delegation; using the Pro tier "
        "concentrates reasoning spend on top-level planning decisions."
    ),
    "execution": (
        "Search and Booking specialists execute bounded, Pydantic-validated tool calls "
        "(flight/hotel lookups, budget arithmetic, and HITL reservation submission); "
        "routing to Flash lowers tool-loop P95 latency and reduces token cost by ~75-85%."
    ),
    "summarization": (
        "Context compaction and routine history summarization are high-volume background "
        "operations well suited to Flash's low cost and high throughput."
    ),
}


@dataclass(frozen=True)
class ModelRouter:
    """Configurable model selector mapping agent task types to Gemini model identifiers.

    Attributes:
        planning_model: High-reasoning model used by the root Coordinator agent.
        execution_model: Fast, cost-efficient model used by specialist sub-agents.
        summarization_model: Lightweight model used for history compaction/summarization.
    """

    planning_model: str = DEFAULT_PLANNING_MODEL
    execution_model: str = DEFAULT_EXECUTION_MODEL
    summarization_model: str = DEFAULT_SUMMARIZATION_MODEL

    @classmethod
    def from_env(cls) -> ModelRouter:
        """Construct a ``ModelRouter`` reading current environment overrides."""
        return cls(
            planning_model=os.environ.get(
                PLANNING_MODEL_ENV_VAR, DEFAULT_PLANNING_MODEL
            ),
            execution_model=os.environ.get(
                EXECUTION_MODEL_ENV_VAR, DEFAULT_EXECUTION_MODEL
            ),
            summarization_model=os.environ.get(
                SUMMARIZATION_MODEL_ENV_VAR, DEFAULT_SUMMARIZATION_MODEL
            ),
        )

    def select_model(self, task_type: TaskType) -> str:
        """Select the target Gemini model name for ``task_type``.

        Args:
            task_type: Workload classification (``"planning"``, ``"execution"``, or
                ``"summarization"``).

        Returns:
            str: Configured Gemini model identifier for that tier.

        Raises:
            ValueError: If ``task_type`` is not a recognized workload tier.
        """
        if task_type == "planning":
            return self.planning_model
        if task_type == "execution":
            return self.execution_model
        if task_type == "summarization":
            return self.summarization_model
        raise ValueError(
            f"Unsupported task_type '{task_type}'. Expected 'planning', 'execution', or 'summarization'."
        )


def select_model_for_task(
    task_type: TaskType,
    *,
    router: ModelRouter | None = None,
) -> str:
    """Return the strategic Gemini model tier for a WanderWise workload.

    FinOps & Latency Rationale:
    - ``"planning"`` -> ``gemini-2.5-pro`` (or ``WANDERWISE_PLANNING_MODEL``):
      Reserved for the Coordinator agent handling multi-turn itinerary reasoning,
      traveler memory integration, and sub-agent delegation.
    - ``"execution"`` -> ``gemini-2.5-flash`` (or ``WANDERWISE_EXECUTION_MODEL``):
      Assigned to Search and Booking specialists performing structured tool invocations,
      minimizing multi-step tool latency and per-invocation token spend.
    - ``"summarization"`` -> ``gemini-2.5-flash`` (or ``WANDERWISE_SUMMARIZATION_MODEL``):
      Used for sliding-window event compaction and low-cost background summarization.

    Args:
        task_type: Workload category (``"planning"``, ``"execution"``, or
            ``"summarization"``).
        router: Optional explicit ``ModelRouter`` instance; defaults to
            ``ModelRouter.from_env()``.

    Returns:
        str: Selected Gemini model identifier.
    """
    active_router = router or ModelRouter.from_env()
    return active_router.select_model(task_type)
