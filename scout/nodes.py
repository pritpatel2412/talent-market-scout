"""LangGraph node implementations (skeleton stubs wired in Commit 5)."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from scout import adzuna, config, llm, prompts
from scout.schemas import ClarifyDecision
from scout.state import ScoutState

logger = logging.getLogger(__name__)


def intake(state: ScoutState) -> dict[str, Any]:
    """Validate incoming request parameters and reset per-run Adzuna budget."""
    adzuna.reset_run_state()
    req = dict(state.get("request", {}))
    role = str(req.get("role") or "").strip()
    location = str(req.get("location") or "").strip()
    seniority_raw = req.get("seniority")
    seniority = str(seniority_raw).strip() if seniority_raw else None
    currency_raw = req.get("currency")
    currency = str(currency_raw).strip().upper() if currency_raw else None
    target = max(1, min(int(req.get("target") or config.TARGET), config.MAX_TARGET))

    normalized_req = {
        "role": role,
        "location": location,
        "seniority": seniority,
        "remote": bool(req.get("remote", False)),
        "currency": currency,
        "target": target,
    }
    return {
        "request": normalized_req,
        "clarify_rounds": int(state.get("clarify_rounds", 0)),
        "retries": int(state.get("retries", 0)),
    }


def _build_assess_user_prompt(
    req: dict[str, Any],
    qa: list[dict[str, str]],
    clarify_rounds: int,
) -> str:
    lines = [
        f"Role: {req.get('role') or '(empty)'}",
        f"Location: {req.get('location') or '(empty)'}",
        f"Seniority: {req.get('seniority') or '(not specified)'}",
        f"Remote: {bool(req.get('remote', False))}",
        f"Requested currency: {req.get('currency') or '(local default)'}",
        f"Clarification round: {clarify_rounds} of {config.MAX_CLARIFY}",
    ]
    if qa:
        lines.append("Previous clarification Q&A:")
        for item in qa:
            lines.append(f"- Q: {item.get('question', '')} | A: {item.get('answer', '')}")
    if clarify_rounds >= config.MAX_CLARIFY:
        lines.append(
            "Maximum clarification rounds reached. Set needs_clarification=false, questions=[], "
            "pick the most common interpretation for role and location (or country_code='unsupported' "
            "if unresolvable), and record every assumption in assumptions."
        )
    return "\n".join(lines)


def _apply_assess_guards(
    raw_decision: dict[str, Any],
    req: dict[str, Any],
    qa: list[dict[str, str]],
    clarify_rounds: int,
) -> dict[str, Any]:
    """Enforce generic-role guard, clarification cap, and country_code validation."""
    role = str(raw_decision.get("role") or req.get("role") or "").strip()
    location = str(raw_decision.get("location") or req.get("location") or "").strip()
    country_code = str(raw_decision.get("country_code") or "unsupported").strip().lower()
    if country_code not in config.SUPPORTED_COUNTRIES:
        country_code = "unsupported"

    needs_clarification = bool(raw_decision.get("needs_clarification", False))
    questions = [str(q).strip() for q in (raw_decision.get("questions") or []) if str(q).strip()][:3]
    assumptions = [str(a).strip() for a in (raw_decision.get("assumptions") or []) if str(a).strip()]
    seniority = raw_decision.get("seniority")
    if seniority is None:
        seniority = req.get("seniority")

    raw_role_vague = str(req.get("role") or "").strip().casefold() in config.VAGUE_ROLES
    curr_role_vague = role.casefold() in config.VAGUE_ROLES

    if clarify_rounds < config.MAX_CLARIFY:
        if curr_role_vague or (raw_role_vague and not qa):
            needs_clarification = True
            has_role_q = any(
                kw in q.lower() for q in questions for kw in ("role", "discipline", "type", "special")
            )
            if not has_role_q:
                label = role or str(req.get("role") or "role").strip() or "role"
                questions.insert(0, f"What specific discipline or specialty of {label} are you hiring for?")
        if not location:
            needs_clarification = True
            if not any("location" in q.lower() or "city" in q.lower() or "where" in q.lower() for q in questions):
                questions.append("Which city, region, or country should the search target?")
        if needs_clarification and not questions:
            questions = ["Could you clarify the specific job discipline and target city or country?"]
        questions = questions[:3]
    else:
        needs_clarification = False
        questions = []
        if not location:
            country_code = "unsupported"
        if not role:
            role = str(req.get("role") or "General Role").strip() or "General Role"
        if curr_role_vague and not assumptions:
            assumptions.append(
                f"Proceeding with broad role '{role}' after {config.MAX_CLARIFY} clarification rounds."
            )
        elif qa and not assumptions:
            assumptions.append(
                f"Applied most common market reading for '{role}' in '{location}' after {config.MAX_CLARIFY} clarification rounds."
            )

    return {
        "needs_clarification": needs_clarification,
        "questions": questions,
        "role": role,
        "location": location,
        "country_code": country_code,
        "seniority": seniority,
        "assumptions": assumptions,
    }


def assess_request(state: ScoutState) -> dict[str, Any]:
    """Assess clarity of role/location with P1 and enforce Python clarification guards."""
    req = state.get("request", {})
    qa = list(state.get("qa", []))
    clarify_rounds = int(state.get("clarify_rounds", 0))
    warnings: list[str] = []

    try:
        chain = llm.structured(ClarifyDecision, config.MODEL_FAST, config.MODEL_SMART)
        result: ClarifyDecision = chain.invoke(
            [
                SystemMessage(content=prompts.P1_ASSESS_REQUEST),
                HumanMessage(content=_build_assess_user_prompt(req, qa, clarify_rounds)),
            ]
        )
        raw_decision = result.model_dump()
    except Exception as exc:
        logger.warning("assess_request LLM call failed; falling back to Python guard: %s", exc)
        warnings.append(f"Request assessment LLM failed ({type(exc).__name__}); using Python fallback.")
        raw_decision = {
            "needs_clarification": False,
            "questions": [],
            "role": str(req.get("role") or "").strip(),
            "location": str(req.get("location") or "").strip(),
            "country_code": "us" if str(req.get("location") or "").strip() else "unsupported",
            "seniority": req.get("seniority"),
            "assumptions": ["Assessment fallback applied due to LLM error."],
        }

    decision = _apply_assess_guards(raw_decision, req, qa, clarify_rounds)
    update: dict[str, Any] = {"decision": decision}

    will_continue = not decision["needs_clarification"] or clarify_rounds >= config.MAX_CLARIFY
    if will_continue and decision["assumptions"]:
        update["assumptions"] = list(decision["assumptions"])

    if will_continue and decision["country_code"] == "unsupported":
        supported = ", ".join(config.SUPPORTED_COUNTRIES)
        msg = (
            f"Cannot run market search: '{decision['location'] or '(empty location)'}' "
            f"is not in an Adzuna-supported country ({supported})."
        )
        warnings.append(msg)
        update["brief"] = {
            "role": decision["role"],
            "location": decision["location"],
            "country_code": "unsupported",
            "summary": msg,
        }
        update["brief_markdown"] = f"# Market Search Unavailable\n\n{msg}\n"

    if warnings:
        update["warnings"] = warnings
    return update


def ask_user(state: ScoutState) -> dict[str, Any]:
    """Interrupt-only clarification node (no LLM or API calls)."""
    questions = list(state.get("decision", {}).get("questions", []))
    answers = interrupt({"type": "clarify", "questions": questions})
    answer_list = list(answers) if isinstance(answers, (list, tuple)) else [str(answers)]
    qa_pairs = [{"question": q, "answer": str(a)} for q, a in zip(questions, answer_list)]
    return {
        "qa": qa_pairs,
        "clarify_rounds": state.get("clarify_rounds", 0) + 1,
    }


def plan_search(state: ScoutState) -> dict[str, Any]:
    """Stub search planner node."""
    return {"planned_calls": []}


def approve_plan(state: ScoutState) -> dict[str, Any]:
    """Stub plan approval node (interrupt added in Commit 14)."""
    return {}


def fetch_postings(state: ScoutState) -> dict[str, Any]:
    """Stub posting fetcher node."""
    return {
        "postings": [],
        "total_matches": 0,
        "duplicates_removed": 0,
        "reposts": 0,
    }


def screen_relevance(state: ScoutState) -> dict[str, Any]:
    """Stub relevance screener node."""
    return {"relevant": list(state.get("postings", []))}


def broaden(state: ScoutState) -> dict[str, Any]:
    """Advance broaden retry counter and set next-step broadening hint."""
    next_retry = state.get("retries", 0) + 1
    if next_retry == 1:
        hint = "Broaden step 1: expand max_days_old to 90 and drop seniority words from what."
    else:
        hint = "Broaden step 2: use title synonyms and widen location or use distance=50 km."
    return {"retries": next_retry, "broaden_hint": hint}


def analyse_batch(state: dict[str, Any]) -> dict[str, Any]:
    """Stub parallel batch worker node."""
    return {"batch_results": [], "failed_postings": 0}


def merge_analysis(state: ScoutState) -> dict[str, Any]:
    """Stub deterministic analytics merge node."""
    return {"stats": {"postings_analysed": len(state.get("relevant", []))}}


def write_brief(state: ScoutState) -> dict[str, Any]:
    """Stub brief writer node."""
    decision = state.get("decision", {})
    req = state.get("request", {})
    role = str(decision.get("role") or req.get("role", ""))
    location = str(decision.get("location") or req.get("location", ""))
    summary = f"Skeleton brief for {role} in {location} (stub run)."
    return {
        "brief": {
            "role": role,
            "location": location,
            "summary": summary,
            "stats": state.get("stats", {}),
        },
        "brief_markdown": f"# Talent Market Brief: {role} ({location})\n\n{summary}\n",
    }
