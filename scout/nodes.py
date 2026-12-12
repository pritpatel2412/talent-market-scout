"""LangGraph node implementations (skeleton stubs wired in Commit 5)."""

from __future__ import annotations

import logging
from typing import Any

from langgraph.types import interrupt

from scout import adzuna, config
from scout.state import ScoutState

logger = logging.getLogger(__name__)


def intake(state: ScoutState) -> dict[str, Any]:
    """Validate incoming request parameters and reset per-run Adzuna budget."""
    adzuna.reset_run_state()
    req = dict(state.get("request", {}))
    req.setdefault("role", "")
    req.setdefault("location", "")
    req.setdefault("seniority", None)
    req.setdefault("remote", False)
    req.setdefault("currency", None)
    req["target"] = max(1, min(int(req.get("target") or config.TARGET), config.MAX_TARGET))
    return {"request": req}


def assess_request(state: ScoutState) -> dict[str, Any]:
    """Stub assessment node: marks request clear so skeleton graph runs end-to-end."""
    req = state.get("request", {})
    role = str(req.get("role", "")).strip()
    location = str(req.get("location", "")).strip()
    return {
        "decision": {
            "needs_clarification": False,
            "questions": [],
            "role": role,
            "location": location,
            "country_code": "us",
            "seniority": req.get("seniority"),
            "assumptions": [],
        }
    }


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
