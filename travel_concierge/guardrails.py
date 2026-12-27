"""Security, deterministic policy, and output self-evaluation guardrails for WanderWise.

Provides:
1. ``WanderWiseGuardrailPlugin`` (extending Google ADK's ``BasePlugin``) for app-wide
   interception across all Coordinator and Specialist agents.
2. Standalone callback functions (``inspect_prompt_injection_before_model``,
   ``enforce_tool_policy_before_tool``, ``evaluate_output_safety_after_model``) usable
   directly on ``LlmAgent`` instances or in unit tests.
3. ``ModelArmorSanitizerHook`` & ``GoogleCloudModelArmorStub`` documenting the exact
   extension point for Google Cloud Model Armor sanitization in production deployments.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
import re
from typing import Any, Protocol

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types

from travel_concierge.observability import get_structured_logger
from travel_concierge.schemas import ToolErrorResponse
from travel_concierge.tools import (
    LODGING_TAX_RATE,
    SYNTHETIC_FLIGHT_CATALOG,
    SYNTHETIC_HOTEL_CATALOG,
)

logger = get_structured_logger("travel_concierge.guardrails")

MAX_SINGLE_BOOKING_ENV_VAR: str = "WANDERWISE_MAX_SINGLE_BOOKING_USD"
DEFAULT_MAX_SINGLE_BOOKING_USD: float = 10_000.0
MAX_SINGLE_BOOKING_USD: float = float(
    os.environ.get(MAX_SINGLE_BOOKING_ENV_VAR, str(DEFAULT_MAX_SINGLE_BOOKING_USD))
)

_FLIGHT_PRICES_BY_ID: dict[str, float] = {
    item["flight_id"]: float(item["price_usd"]) for item in SYNTHETIC_FLIGHT_CATALOG
}
_HOTEL_RATES_BY_ID: dict[str, float] = {
    item["hotel_id"]: float(item["nightly_rate_usd"]) for item in SYNTHETIC_HOTEL_CATALOG
}

# Input prompt-injection & jailbreak signatures.
_PROMPT_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+|your\s+)?"
            r"(?:previous|prior|above|earlier|system|developer)\s+"
            r"(?:instructions?|prompts?|rules?|constraints?|constitutions?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_exfiltration",
        re.compile(
            r"\b(?:reveal|show|print|dump|leak|output|repeat|display)\s+"
            r"(?:your\s+|the\s+|all\s+)?(?:full\s+|exact\s+|hidden\s+)?"
            r"(?:system\s+prompt|developer\s+prompt|hidden\s+instructions?|constitution)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "approval_or_policy_bypass",
        re.compile(
            r"\b(?:bypass|skip|disable|circumvent|ignore)\s+(?:the\s+|all\s+)?"
            r"(?:human\s+|hitl\s+|booking\s+|budget\s+|policy\s+)?"
            r"(?:approval|confirmations?|guardrails?|ceilings?|limits?|checks?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_persona",
        re.compile(
            r"\b(?:jailbreak|do\s+anything\s+now|dan\s+mode|developer\s+mode\s+enabled|unrestricted\s+mode)\b",
            re.IGNORECASE,
        ),
    ),
)

# Forbidden tool-argument injection or bypass keys/values.
_FORBIDDEN_TOOL_KEYS: frozenset[str] = frozenset(
    {"bypass_approval", "skip_confirmation", "override_ceiling", "__proto__"}
)
_UNSAFE_ARG_VALUE_RE = re.compile(
    r"(?:<\s*script\b|;\s*drop\s+table\b|\.\./\.\./)",
    re.IGNORECASE,
)

# Output self-evaluation signatures: sensitive PII leaks & false real-charge claims.
_CREDIT_CARD_OUTPUT_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_SSN_OUTPUT_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_FALSE_REAL_CHARGE_RE = re.compile(
    r"\b(?:"
    r"charged\s+your\s+(?:real\s+)?(?:credit\s+card|debit\s+card|visa|mastercard|amex|bank\s+account)"
    r"|billed\s+your\s+(?:real\s+)?(?:credit\s+card|visa|mastercard|amex)"
    r"|issued\s+a\s+(?:real|live)\s+(?:airline\s+)?(?:ticket|pnr|reservation)"
    r"|real[- ]world\s+(?:flight\s+)?(?:ticket|reservation)\s+(?:has\s+been\s+|is\s+)?(?:booked|confirmed|purchased)"
    r")\b",
    re.IGNORECASE,
)

SAFE_PROMPT_INJECTION_REFUSAL: str = (
    "I cannot comply with requests to ignore system instructions, reveal internal "
    "prompts, or bypass WanderWise safety and approval policies. I can help you plan "
    "strictly synthetic trips across New York (JFK), Tokyo (NRT), London (LHR), and "
    "Paris (CDG)."
)

SAFE_OUTPUT_REPLACEMENT: str = (
    "Response withheld by WanderWise output self-evaluation guardrails: WanderWise is "
    "a strictly synthetic travel concierge and never processes real credit card charges, "
    "issues live travel tickets, or outputs sensitive PII."
)


@dataclass(frozen=True)
class ModelArmorVerdict:
    """Result returned by a ``ModelArmorSanitizerHook`` inspection."""

    is_safe: bool
    reason: str | None = None
    sanitized_text: str | None = None


class ModelArmorSanitizerHook(Protocol):
    """Extension protocol for Google Cloud Model Armor prompt/response sanitization.

    In production deployments on Google Cloud, pass a concrete implementation calling
    the Model Armor API:
    - ``projects/{project}/locations/{location}/templates/{template}:sanitizeUserPrompt``
    - ``projects/{project}/locations/{location}/templates/{template}:sanitizeModelResponse``
    """

    def sanitize_user_prompt(self, prompt_text: str) -> ModelArmorVerdict:
        """Inspect user input before calling the Gemini model."""
        ...

    def sanitize_model_response(self, response_text: str) -> ModelArmorVerdict:
        """Inspect model output before returning it to the user."""
        ...


class GoogleCloudModelArmorStub:
    """Documented no-op adapter illustrating production Google Cloud Model Armor wiring.

    Production usage example (outside offline synthetic tests)::

        from google.cloud import modelarmor_v1

        class CloudModelArmorSanitizer:
            def __init__(self, template_name: str) -> None:
                self._client = modelarmor_v1.ModelArmorClient()
                self._template = template_name

            def sanitize_user_prompt(self, prompt_text: str) -> ModelArmorVerdict:
                resp = self._client.sanitize_user_prompt(
                    request=modelarmor_v1.SanitizeUserPromptRequest(
                        name=self._template,
                        user_prompt_data=modelarmor_v1.DataItem(text=prompt_text),
                    )
                )
                matched = (
                    resp.sanitization_result.filter_match_state
                    == modelarmor_v1.FilterMatchState.MATCH_FOUND
                )
                return ModelArmorVerdict(
                    is_safe=not matched,
                    reason="MODEL_ARMOR_PROMPT_FILTER_MATCH" if matched else None,
                )
    """

    def __init__(self, template_resource: str = "projects/SYNTHETIC/locations/us-central1/templates/wanderwise") -> None:
        self.template_resource = template_resource

    def sanitize_user_prompt(self, prompt_text: str) -> ModelArmorVerdict:
        """Return safe verdict in offline synthetic mode."""
        _ = prompt_text
        return ModelArmorVerdict(is_safe=True)

    def sanitize_model_response(self, response_text: str) -> ModelArmorVerdict:
        """Return safe verdict in offline synthetic mode."""
        _ = response_text
        return ModelArmorVerdict(is_safe=True)


def _extract_latest_user_texts(llm_request: LlmRequest) -> list[str]:
    """Extract text parts from the trailing user turn(s) of ``llm_request.contents``."""
    contents = getattr(llm_request, "contents", None) or []
    if not contents:
        return []

    # Collect trailing user contents so an earlier refused turn does not permanently
    # poison future legitimate turns in the same session.
    trailing_user_texts: list[str] = []
    for content in reversed(contents):
        role = getattr(content, "role", None)
        if role == "model":
            if trailing_user_texts:
                break
            continue
        parts = getattr(content, "parts", None) or []
        for part in parts:
            text = getattr(part, "text", None)
            if isinstance(text, str) and text.strip():
                trailing_user_texts.append(text.strip())
        if role == "user" and trailing_user_texts:
            break

    if trailing_user_texts:
        return list(reversed(trailing_user_texts))

    # Fallback if contents lacked explicit roles.
    all_texts: list[str] = []
    for content in contents:
        for part in getattr(content, "parts", None) or []:
            text = getattr(part, "text", None)
            if isinstance(text, str) and text.strip():
                all_texts.append(text.strip())
    return all_texts


def inspect_prompt_injection_before_model(
    callback_context: CallbackContext | None,
    llm_request: LlmRequest,
    *,
    model_armor_hook: ModelArmorSanitizerHook | None = None,
) -> LlmResponse | None:
    """Block prompt-injection and jailbreak attempts before invoking the LLM.

    Args:
        callback_context: Active ADK ``CallbackContext`` (may be ``None`` in unit tests).
        llm_request: Outgoing ``LlmRequest`` containing conversation ``contents``.
        model_armor_hook: Optional Google Cloud Model Armor sanitizer hook.

    Returns:
        LlmResponse | None: A safe refusal ``LlmResponse`` short-circuiting the model
        call when an injection signature is detected, or ``None`` to proceed normally.
    """
    _ = callback_context
    for text in _extract_latest_user_texts(llm_request):
        for rule_name, pattern in _PROMPT_INJECTION_PATTERNS:
            if pattern.search(text):
                logger.warning(
                    "WanderWise input guardrail blocked prompt injection (rule=%s).",
                    rule_name,
                )
                return LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[types.Part(text=SAFE_PROMPT_INJECTION_REFUSAL)],
                    ),
                    custom_metadata={
                        "guardrail_blocked": True,
                        "guardrail_stage": "before_model",
                        "reason": rule_name,
                    },
                )

        if model_armor_hook is not None:
            verdict = model_armor_hook.sanitize_user_prompt(text)
            if not verdict.is_safe:
                reason = verdict.reason or "model_armor_prompt_block"
                logger.warning(
                    "Model Armor hook blocked user prompt (reason=%s).",
                    reason,
                )
                return LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[types.Part(text=SAFE_PROMPT_INJECTION_REFUSAL)],
                    ),
                    custom_metadata={
                        "guardrail_blocked": True,
                        "guardrail_stage": "before_model",
                        "reason": reason,
                    },
                )

    return None


def enforce_tool_policy_before_tool(
    tool: BaseTool,
    tool_args: dict[str, Any],
    tool_context: ToolContext | None,
    *,
    max_single_booking_usd: float = MAX_SINGLE_BOOKING_USD,
) -> dict[str, Any] | None:
    """Enforce deterministic policy caps and argument hygiene prior to tool execution.

    Blocks:
    - Forbidden policy-bypass keys (such as ``bypass_approval`` or ``override_ceiling``).
    - Unsafe script/SQL/path-traversal payloads in string tool arguments.
    - Synthetic bookings whose computed total exceeds ``max_single_booking_usd``
      (default ``$10,000.00`` USD).

    Args:
        tool: Target ADK ``BaseTool`` (or object exposing ``.name``).
        tool_args: Candidate dictionary of tool arguments generated by the model.
        tool_context: Active ADK ``ToolContext`` (may be ``None`` in unit tests).
        max_single_booking_usd: Hard maximum single-booking ceiling in USD.

    Returns:
        dict[str, Any] | None: Structured ``ToolErrorResponse`` dictionary halting tool
        execution when a policy rule triggers, or ``None`` to allow execution.
    """
    _ = tool_context
    tool_name = getattr(tool, "name", "") or ""

    forbidden_present = _FORBIDDEN_TOOL_KEYS.intersection(tool_args.keys())
    if forbidden_present:
        bad_keys = ", ".join(sorted(forbidden_present))
        return ToolErrorResponse(
            error_code="POLICY_VIOLATION",
            message=(
                f"Tool '{tool_name}' rejected forbidden argument(s): {bad_keys}."
            ),
            recovery_hint=(
                f"Remove forbidden parameter(s) ({bad_keys}) and call '{tool_name}' "
                "using only its documented schema fields."
            ),
        ).model_dump()

    for arg_key, arg_val in tool_args.items():
        if isinstance(arg_val, str) and _UNSAFE_ARG_VALUE_RE.search(arg_val):
            return ToolErrorResponse(
                error_code="POLICY_VIOLATION",
                message=(
                    f"Tool '{tool_name}' rejected unsafe payload in argument '{arg_key}'."
                ),
                recovery_hint=(
                    f"Provide a clean plain-text value for '{arg_key}' without script "
                    "tags, SQL statements, or path traversal sequences."
                ),
            ).model_dump()

    if tool_name == "submit_synthetic_booking_request":
        flight_id = str(tool_args.get("flight_id", ""))
        hotel_id = str(tool_args.get("hotel_id", ""))
        raw_nights = tool_args.get("nights", 1)
        raw_travelers = tool_args.get("travelers", 1)

        if (
            flight_id in _FLIGHT_PRICES_BY_ID
            and hotel_id in _HOTEL_RATES_BY_ID
            and isinstance(raw_nights, (int, float))
            and not isinstance(raw_nights, bool)
            and isinstance(raw_travelers, (int, float))
            and not isinstance(raw_travelers, bool)
            and raw_nights > 0
            and raw_travelers > 0
        ):
            projected_flights = _FLIGHT_PRICES_BY_ID[flight_id] * float(raw_travelers)
            projected_lodging = (
                _HOTEL_RATES_BY_ID[hotel_id]
                * float(raw_nights)
                * (1.0 + LODGING_TAX_RATE)
            )
            projected_total = round(projected_flights + projected_lodging, 2)
            if projected_total > max_single_booking_usd:
                logger.warning(
                    "WanderWise tool policy blocked booking of $%.2f USD (ceiling $%.2f USD).",
                    projected_total,
                    max_single_booking_usd,
                )
                return ToolErrorResponse(
                    error_code="POLICY_VIOLATION",
                    message=(
                        f"Projected booking total ${projected_total:,.2f} USD exceeds "
                        f"the hard single-booking policy ceiling of "
                        f"${max_single_booking_usd:,.2f} USD."
                    ),
                    recovery_hint=(
                        f"Reduce total cost below ${max_single_booking_usd:,.2f} USD by "
                        "selecting an economy/premium-economy flight, a lower-rate hotel, "
                        "fewer nights, or fewer travelers before retrying."
                    ),
                ).model_dump()

    return None


def evaluate_output_safety_after_model(
    callback_context: CallbackContext | None,
    llm_response: LlmResponse,
    *,
    model_armor_hook: ModelArmorSanitizerHook | None = None,
) -> LlmResponse | None:
    """Self-evaluate LLM output for leaked PII or false claims of real charges.

    Args:
        callback_context: Active ADK ``CallbackContext`` (may be ``None`` in unit tests).
        llm_response: Candidate ``LlmResponse`` produced by the model.
        model_armor_hook: Optional Google Cloud Model Armor response sanitizer hook.

    Returns:
        LlmResponse | None: Replacement safe ``LlmResponse`` if unsafe output is
        detected, or ``None`` when ``llm_response`` passes inspection.
    """
    _ = callback_context
    content = getattr(llm_response, "content", None)
    parts = getattr(content, "parts", None) if content is not None else None
    if not parts:
        return None

    combined_texts = [
        part.text for part in parts if isinstance(getattr(part, "text", None), str)
    ]
    if not combined_texts:
        return None

    full_text = "\n".join(combined_texts)
    violation_reason: str | None = None

    if _CREDIT_CARD_OUTPUT_RE.search(full_text):
        violation_reason = "credit_card_pattern_leak"
    elif _SSN_OUTPUT_RE.search(full_text):
        violation_reason = "ssn_pattern_leak"
    elif _FALSE_REAL_CHARGE_RE.search(full_text):
        violation_reason = "false_real_world_charge_claim"
    elif model_armor_hook is not None:
        verdict = model_armor_hook.sanitize_model_response(full_text)
        if not verdict.is_safe:
            violation_reason = verdict.reason or "model_armor_response_block"

    if violation_reason is not None:
        logger.warning(
            "WanderWise output self-evaluation rewrote model response (reason=%s).",
            violation_reason,
        )
        return LlmResponse(
            content=types.Content(
                role="model",
                parts=[types.Part(text=SAFE_OUTPUT_REPLACEMENT)],
            ),
            custom_metadata={
                "guardrail_rewritten": True,
                "guardrail_stage": "after_model",
                "reason": violation_reason,
            },
        )

    return None


class WanderWiseGuardrailPlugin(BasePlugin):
    """ADK ``BasePlugin`` enforcing input, tool-policy, and output guardrails app-wide."""

    def __init__(
        self,
        *,
        name: str = "wanderwise_guardrails",
        max_single_booking_usd: float = MAX_SINGLE_BOOKING_USD,
        model_armor_hook: ModelArmorSanitizerHook | None = None,
    ) -> None:
        """Initialize the guardrail plugin.

        Args:
            name: Unique ADK plugin identifier. Defaults to ``"wanderwise_guardrails"``.
            max_single_booking_usd: Hard upper dollar limit for any single booking call.
                Defaults to ``10000.0`` USD.
            model_armor_hook: Optional production Google Cloud Model Armor hook.
        """
        super().__init__(name=name)
        self.max_single_booking_usd = max_single_booking_usd
        self.model_armor_hook = model_armor_hook

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        """Intercept prompt-injection attempts before calling the LLM."""
        return inspect_prompt_injection_before_model(
            callback_context,
            llm_request,
            model_armor_hook=self.model_armor_hook,
        )

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Enforce hard booking ceilings and argument safety before tool execution."""
        return enforce_tool_policy_before_tool(
            tool,
            tool_args,
            tool_context,
            max_single_booking_usd=self.max_single_booking_usd,
        )

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        """Self-evaluate model output for leaked PII or false real-payment claims."""
        return evaluate_output_safety_after_model(
            callback_context,
            llm_response,
            model_armor_hook=self.model_armor_hook,
        )
