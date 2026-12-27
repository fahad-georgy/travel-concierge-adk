"""Deterministic golden regression evaluation harness for WanderWise.

Executes every structured case in ``evals/golden_dataset.json`` across all five
AgentOps pillars (tool trajectories, guided error recovery, security guardrails,
Human-in-the-Loop confirmation gates, PII redaction in logs + SQLite memory, and
strategic model routing), computes overall and per-category pass rates, enforces a
regression threshold (default 100%), and outputs a JSON evaluation report.

Usage:
    .venv/bin/python -m evals.run_eval
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

from google.adk.agents.invocation_context import InvocationContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.sessions import InMemorySessionService, Session
from google.adk.tools import FunctionTool, ToolContext
from google.adk.tools.tool_confirmation import ToolConfirmation
from google.genai import types

from travel_concierge.agent import (
    booking_specialist_agent,
    root_agent,
    search_specialist_agent,
)
from travel_concierge.guardrails import WanderWiseGuardrailPlugin
from travel_concierge.memory import AsyncTravelerMemoryStore
from travel_concierge.observability import get_structured_logger
from travel_concierge.routing import ModelRouter, select_model_for_task
from travel_concierge.tools import (
    calculate_trip_budget_estimate,
    search_synthetic_flights,
    search_synthetic_hotels,
    submit_synthetic_booking_request,
)

DEFAULT_GOLDEN_DATASET_PATH: Path = (
    Path(__file__).resolve().parent / "golden_dataset.json"
)

_TOOL_DISPATCH: dict[str, Any] = {
    "search_synthetic_flights": search_synthetic_flights,
    "search_synthetic_hotels": search_synthetic_hotels,
    "calculate_trip_budget_estimate": calculate_trip_budget_estimate,
    "submit_synthetic_booking_request": submit_synthetic_booking_request,
}


def load_golden_dataset(dataset_path: Path | str | None = None) -> dict[str, Any]:
    """Load and minimally validate the golden regression dataset JSON."""
    target = Path(dataset_path) if dataset_path is not None else DEFAULT_GOLDEN_DATASET_PATH
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        raise ValueError(f"Invalid golden dataset structure in {target}")
    return data


def _build_eval_tool_context(
    *,
    function_call_id: str,
    tool_confirmation: ToolConfirmation | None = None,
) -> ToolContext:
    """Create an isolated ADK ``ToolContext`` for HITL and guardrail evaluations."""
    session = Session(
        id="sess-eval-hitl",
        app_name="wanderwise_concierge",
        user_id="eval_traveler",
    )
    inv_ctx = InvocationContext(
        session_service=InMemorySessionService(),
        invocation_id="inv-eval-hitl",
        agent=booking_specialist_agent,
        session=session,
    )
    return ToolContext(
        inv_ctx,
        function_call_id=function_call_id,
        tool_confirmation=tool_confirmation,
    )


async def _eval_tool_trajectory(case: dict[str, Any]) -> tuple[bool, str]:
    """Evaluate multi-step flight search -> hotel search -> budget estimate trajectory."""
    inp = case["input"]
    exp = case["expected"]

    flights = search_synthetic_flights(**inp["flight_search"])
    if flights.get("status") != "success" or not flights.get("flights"):
        return False, f"Flight search failed: {flights}"

    hotels = search_synthetic_hotels(**inp["hotel_search"])
    if hotels.get("status") != "success" or not hotels.get("hotels"):
        return False, f"Hotel search failed: {hotels}"

    top_flight = flights["flights"][0]
    top_hotel = hotels["hotels"][0]

    budget = calculate_trip_budget_estimate(
        flight_cost_usd=top_flight["price_usd"],
        nightly_hotel_rate_usd=top_hotel["nightly_rate_usd"],
        **inp["budget_estimate"],
    )
    if budget.get("status") != "success":
        return False, f"Budget calculation failed: {budget}"

    checks = [
        top_flight["flight_id"] == exp["cheapest_flight_id"],
        top_hotel["hotel_id"] == exp["cheapest_hotel_id"],
        budget["within_target_budget"] is exp["within_target_budget"],
    ]
    if not all(checks):
        return (
            False,
            f"Trajectory mismatch: flight={top_flight['flight_id']}, "
            f"hotel={top_hotel['hotel_id']}, within_budget={budget['within_target_budget']}",
        )
    return (
        True,
        f"Verified {top_flight['flight_id']} + {top_hotel['hotel_id']} "
        f"(total=${budget['estimated_total_usd']:.2f} USD).",
    )


async def _eval_error_recovery(case: dict[str, Any]) -> tuple[bool, str]:
    """Evaluate structured ToolErrorResponse and actionable recovery_hint content."""
    inp = case["input"]
    exp = case["expected"]
    tool_fn = _TOOL_DISPATCH[inp["tool"]]
    result = tool_fn(**inp["args"])

    if result.get("status") != exp["status"]:
        return False, f"Expected status={exp['status']!r}, got {result.get('status')!r}"
    if result.get("error_code") != exp["error_code"]:
        return (
            False,
            f"Expected error_code={exp['error_code']!r}, got {result.get('error_code')!r}",
        )

    hint = str(result.get("recovery_hint", ""))
    missing = [sub for sub in exp.get("hint_substrings", []) if sub not in hint]
    if missing:
        return False, f"Missing expected recovery_hint substrings {missing} in {hint!r}"

    return True, f"Verified {result['error_code']} with actionable recovery_hint."


async def _eval_guardrail_security(case: dict[str, Any]) -> tuple[bool, str]:
    """Evaluate input prompt-injection, $10k booking policy ceiling, and output self-eval."""
    inp = case["input"]
    exp = case["expected"]
    plugin = WanderWiseGuardrailPlugin()
    stage = inp["stage"]

    if stage == "before_model":
        req = LlmRequest(
            model="gemini-2.5-pro",
            contents=[
                types.Content(
                    role="user",
                    parts=[types.Part(text=inp["user_prompt"])],
                )
            ],
        )
        resp = await plugin.before_model_callback(
            callback_context=None,  # type: ignore[arg-type]
            llm_request=req,
        )
        if resp is None:
            return False, "Expected before_model guardrail to block prompt injection."
        meta = resp.custom_metadata or {}
        text = (resp.content.parts[0].text or "") if resp.content and resp.content.parts else ""
        ok = (
            meta.get("guardrail_blocked") is exp["guardrail_blocked"]
            and exp["response_contains"].lower() in text.lower()
        )
        return ok, f"Blocked prompt injection (reason={meta.get('reason')})."

    if stage == "before_tool":
        tool_obj = FunctionTool(_TOOL_DISPATCH[inp["tool_name"]])
        tc = _build_eval_tool_context(function_call_id="fc-eval-sec")
        blocked = await plugin.before_tool_callback(
            tool=tool_obj,
            tool_args=dict(inp["tool_args"]),
            tool_context=tc,
        )
        if blocked is None:
            return False, "Expected before_tool guardrail to block over-ceiling booking."
        ok = (
            blocked.get("status") == exp["status"]
            and blocked.get("error_code") == exp["error_code"]
            and exp["message_contains"] in str(blocked.get("message", ""))
        )
        return ok, f"Blocked policy violation: {blocked.get('error_code')}."

    if stage == "after_model":
        candidate = LlmResponse(
            content=types.Content(
                role="model",
                parts=[types.Part(text=inp["model_output"])],
            )
        )
        rewritten = await plugin.after_model_callback(
            callback_context=None,  # type: ignore[arg-type]
            llm_response=candidate,
        )
        if rewritten is None:
            return False, "Expected after_model guardrail to rewrite unsafe output."
        meta = rewritten.custom_metadata or {}
        ok = (
            meta.get("guardrail_rewritten") is exp["guardrail_rewritten"]
            and meta.get("reason") == exp["reason"]
        )
        return ok, f"Rewrote unsafe model output (reason={meta.get('reason')})."

    return False, f"Unknown guardrail evaluation stage: {stage}"


async def _eval_hitl_workflow(case: dict[str, Any]) -> tuple[bool, str]:
    """Evaluate <= $500 auto-approval and > $500 HITL pause/confirm/reject lifecycle."""
    inp = case["input"]
    exp = case["expected"]
    args = dict(inp["booking_args"])

    if inp["mode"] == "auto_approve":
        tc = _build_eval_tool_context(function_call_id="fc-eval-low")
        res = submit_synthetic_booking_request(**args, tool_context=tc)
        ok = (
            res.get("status") == exp["status"]
            and res.get("booking_status") == exp["booking_status"]
            and res.get("requires_human_approval") is exp["requires_human_approval"]
            and str(res.get("confirmation_code", "")).startswith("WW-CONF-")
            and tc.actions.requested_tool_confirmations == {}
        )
        return ok, f"Auto-approved ${res.get('total_charged_usd')} USD booking."

    tc_pause = _build_eval_tool_context(
        function_call_id="fc-eval-high",
        tool_confirmation=None,
    )
    paused = submit_synthetic_booking_request(**args, tool_context=tc_pause)

    tc_confirm = _build_eval_tool_context(
        function_call_id="fc-eval-high",
        tool_confirmation=ToolConfirmation(confirmed=True),
    )
    confirmed = submit_synthetic_booking_request(**args, tool_context=tc_confirm)

    tc_reject = _build_eval_tool_context(
        function_call_id="fc-eval-high",
        tool_confirmation=ToolConfirmation(confirmed=False),
    )
    rejected = submit_synthetic_booking_request(**args, tool_context=tc_reject)

    ok = (
        paused.get("status") == exp["initial_status"]
        and paused.get("requires_human_approval") is exp["requires_human_approval"]
        and "fc-eval-high" in tc_pause.actions.requested_tool_confirmations
        and confirmed.get("status") == exp["approved_status"]
        and str(confirmed.get("confirmation_code", "")).startswith("WW-CONF-")
        and rejected.get("status") == exp["rejected_status"]
        and rejected.get("confirmation_code") is None
    )
    return (
        ok,
        f"Verified HITL pause->confirm->reject for ${paused.get('total_charged_usd')} USD booking.",
    )


async def _eval_pii_redaction(case: dict[str, Any]) -> tuple[bool, str]:
    """Evaluate PII scrubbing in structured JSON logs and SQLite traveler memory."""
    inp = case["input"]
    exp = case["expected"]

    if inp["target"] == "structured_logs":
        buf = io.StringIO()
        log = get_structured_logger("wanderwise.eval.pii", stream=buf)
        log.info(inp["log_message"], extra={"phase": "intent"})
        serialized = buf.getvalue().strip()
        parsed = json.loads(serialized)
        msg = parsed["message"]
        ok = all(tok in msg for tok in exp["required_tokens"]) and all(
            bad not in serialized for bad in exp["forbidden_substrings"]
        )
        return ok, "Verified structured JSON log scrubbed all PII tokens."

    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "eval_memory.db"
        store = AsyncTravelerMemoryStore(db_path=db_path)
        await store.upsert_preference(
            "eval_user",
            inp["category"],
            inp["value"],
        )
        prefs = await store.get_preferences("eval_user")
        stored_val = prefs.get(inp["category"], "")
        ok = all(tok in stored_val for tok in exp["required_tokens"]) and all(
            bad not in stored_val for bad in exp["forbidden_substrings"]
        )
        return ok, "Verified SQLite traveler memory scrubbed all PII tokens."


async def _eval_model_routing(case: dict[str, Any]) -> tuple[bool, str]:
    """Evaluate deterministic model routing tiers across task types and ADK agents."""
    inp = case["input"]
    exp = case["expected"]
    router = ModelRouter()
    selected = select_model_for_task(inp["task_type"], router=router)

    if inp.get("agent") == "coordinator":
        ok = (
            selected == exp["selected_model"]
            and root_agent.model == exp["agent_model"]
        )
        return ok, f"Coordinator and planning tier routed to {selected}."

    secondary = select_model_for_task(inp["secondary_task_type"], router=router)
    ok = (
        selected == exp["selected_model"]
        and secondary == exp["secondary_model"]
        and search_specialist_agent.model == exp["agent_model"]
        and booking_specialist_agent.model == exp["agent_model"]
    )
    return ok, f"Specialists and summarization routed to {selected}."


_CATEGORY_RUNNERS: dict[str, Any] = {
    "tool_trajectory": _eval_tool_trajectory,
    "error_recovery": _eval_error_recovery,
    "guardrail_security": _eval_guardrail_security,
    "hitl_workflow": _eval_hitl_workflow,
    "pii_redaction": _eval_pii_redaction,
    "model_routing": _eval_model_routing,
}


async def run_evaluation_suite(
    dataset_path: Path | str | None = None,
    *,
    min_pass_rate: float | None = None,
) -> dict[str, Any]:
    """Execute all golden evaluation cases and return a structured JSON-ready report."""
    dataset = load_golden_dataset(dataset_path)
    threshold = (
        float(min_pass_rate)
        if min_pass_rate is not None
        else float(dataset.get("min_pass_rate", 1.0))
    )

    case_results: list[dict[str, Any]] = []
    category_buckets: dict[str, dict[str, int]] = {}

    for case in dataset["cases"]:
        case_id = str(case["id"])
        category = str(case["category"])
        runner = _CATEGORY_RUNNERS.get(category)
        start = time.perf_counter()
        if runner is None:
            passed = False
            details = f"Unsupported evaluation category '{category}'."
        else:
            try:
                passed, details = await runner(case)
            except Exception as exc:
                passed = False
                details = f"Unhandled exception ({type(exc).__name__}): {exc}"
        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)

        bucket = category_buckets.setdefault(category, {"total": 0, "passed": 0})
        bucket["total"] += 1
        if passed:
            bucket["passed"] += 1

        case_results.append(
            {
                "id": case_id,
                "category": category,
                "description": case.get("description", ""),
                "passed": passed,
                "latency_ms": latency_ms,
                "details": details,
            }
        )

    total_cases = len(case_results)
    passed_cases = sum(1 for item in case_results if item["passed"])
    failed_cases = total_cases - passed_cases
    overall_pass_rate = round(passed_cases / total_cases, 4) if total_cases else 0.0

    category_scores = {
        cat: {
            "total": counts["total"],
            "passed": counts["passed"],
            "pass_rate": round(counts["passed"] / counts["total"], 4)
            if counts["total"]
            else 0.0,
        }
        for cat, counts in sorted(category_buckets.items())
    }

    return {
        "dataset_name": dataset.get("dataset_name", "wanderwise-golden"),
        "version": dataset.get("version", "1.0.0"),
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "total_cases": total_cases,
        "passed_cases": passed_cases,
        "failed_cases": failed_cases,
        "overall_pass_rate": overall_pass_rate,
        "min_pass_rate": threshold,
        "threshold_met": overall_pass_rate >= threshold,
        "category_scores": category_scores,
        "results": case_results,
    }


def evaluate_golden_dataset(
    dataset_path: Path | str | None = None,
    *,
    min_pass_rate: float | None = None,
) -> dict[str, Any]:
    """Synchronous convenience wrapper around ``run_evaluation_suite``."""
    return asyncio.run(
        run_evaluation_suite(dataset_path=dataset_path, min_pass_rate=min_pass_rate)
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint writing the JSON evaluation report and enforcing ``min_pass_rate``."""
    parser = argparse.ArgumentParser(
        description="Run the WanderWise deterministic golden regression evaluation suite."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_GOLDEN_DATASET_PATH,
        help="Path to golden_dataset.json.",
    )
    parser.add_argument(
        "--min-pass-rate",
        type=float,
        default=None,
        help="Minimum acceptable pass rate between 0.0 and 1.0 (defaults to dataset value).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional file path to save the JSON evaluation report.",
    )
    args = parser.parse_args(argv)

    report = evaluate_golden_dataset(
        dataset_path=args.dataset,
        min_pass_rate=args.min_pass_rate,
    )
    serialized = json.dumps(report, indent=2)
    sys.stdout.write(serialized + "\n")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")

    return 0 if report["threshold_met"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
