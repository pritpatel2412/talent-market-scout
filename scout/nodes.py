"""LangGraph node implementations (skeleton stubs wired in Commit 5)."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.store.base import BaseStore
from langgraph.types import interrupt

from scout import adzuna, analytics, config, llm, prompts, render
from scout.schemas import BatchAnalysis, BriefNarrative, ClarifyDecision, RelevanceScreen
from scout.state import ScoutState

logger = logging.getLogger(__name__)


def intake(state: ScoutState, *, store: BaseStore = None) -> dict[str, Any]:  # type: ignore[assignment]
    """Validate incoming request parameters, reset Adzuna budget, and load/save currency pref."""
    adzuna.reset_run_state()
    req = dict(state.get("request", {}))
    role = str(req.get("role") or "").strip()
    location = str(req.get("location") or "").strip()
    seniority_raw = req.get("seniority")
    seniority = str(seniority_raw).strip() if seniority_raw else None
    currency_raw = req.get("currency")
    currency = str(currency_raw).strip().upper() if currency_raw else None
    target = max(1, min(int(req.get("target") or config.TARGET), config.MAX_TARGET))
    assumptions: list[str] = []

    if store is not None:
        try:
            if currency and currency in config.FX_PER_USD:
                store.put(("prefs", "default"), "currency", {"currency": currency})
            elif not currency:
                item = store.get(("prefs", "default"), "currency")
                if item and isinstance(item.value, dict):
                    saved = str(item.value.get("currency") or "").strip().upper()
                    if saved and saved in config.FX_PER_USD:
                        currency = saved
                        assumptions.append(f"Applied saved currency preference '{saved}' from store.")
        except Exception as exc:
            logger.warning("Preferences store access failed: %s", exc)

    normalized_req = {
        "role": role,
        "location": location,
        "seniority": seniority,
        "remote": bool(req.get("remote", False)),
        "currency": currency,
        "target": target,
    }
    update: dict[str, Any] = {
        "request": normalized_req,
        "clarify_rounds": int(state.get("clarify_rounds", 0)),
        "retries": int(state.get("retries", 0)),
    }
    if assumptions:
        update["assumptions"] = assumptions
    return update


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


_SENIORITY_RE = re.compile(
    r"\b(senior|sr\.?|lead|principal|staff|junior|jr\.?|mid[- ]level|entry[- ]level|associate)\b",
    re.IGNORECASE,
)


def _search_signature(args: dict[str, Any]) -> tuple[str, str, int, int]:
    return (
        str(args.get("what") or "").casefold().strip(),
        str(args.get("where") or "").casefold().strip(),
        int(args.get("max_days_old") or config.ADZUNA_DEFAULT_MAX_DAYS_OLD),
        int(args.get("distance") or 0),
    )


def _strip_seniority(title: str) -> str:
    cleaned = _SENIORITY_RE.sub("", title)
    return re.sub(r"\s+", " ", cleaned).strip() or title.strip()


def _widen_location(location: str) -> str:
    if "," in location:
        parts = [part.strip() for part in location.split(",") if part.strip()]
        if len(parts) > 1:
            return ", ".join(parts[1:])
    return location.strip()


def _sanitize_search_args(
    raw_args: dict[str, Any],
    *,
    role: str,
    location: str,
    country: str,
    target: int,
    retries: int,
) -> dict[str, Any]:
    default_days = (
        config.ADZUNA_BROADEN_MAX_DAYS_OLD if retries >= 1 else config.ADZUNA_DEFAULT_MAX_DAYS_OLD
    )
    default_pages = 2 if target > 50 else 1

    what = str(raw_args.get("what") or role).strip() or role
    if retries >= 1:
        what = _strip_seniority(what)
    where = str(raw_args.get("where") or location).strip() or location
    max_days = max(
        1,
        min(int(raw_args.get("max_days_old") or default_days), config.ADZUNA_BROADEN_MAX_DAYS_OLD),
    )
    if retries >= 1:
        max_days = config.ADZUNA_BROADEN_MAX_DAYS_OLD
    pages = max(1, min(int(raw_args.get("pages") or default_pages), config.ADZUNA_MAX_PAGES))

    args: dict[str, Any] = {
        "what": what,
        "where": where,
        "country": country,
        "max_days_old": max_days,
        "pages": pages,
    }
    raw_distance = raw_args.get("distance")
    if retries >= 2:
        dist_val = int(raw_distance) if raw_distance else config.ADZUNA_BROADEN_DISTANCE_KM
        args["distance"] = max(1, dist_val)
    elif raw_distance and int(raw_distance) > 0 and retries >= 1:
        args["distance"] = int(raw_distance)
    return args


def _fallback_search_plan(
    *,
    role: str,
    location: str,
    country: str,
    seniority: str | None,
    target: int,
    retries: int,
    seen_sigs: set[tuple[str, str, int, int]],
) -> list[dict[str, Any]]:
    """Deterministic search plan honoring the broaden ladder without repeating queries."""
    pages = 2 if target > 50 else 1
    candidates: list[dict[str, Any]] = []

    if retries == 0:
        base_what = f"{seniority} {role}".strip() if seniority and seniority.lower() not in role.lower() else role
        candidates.append(
            {"what": base_what, "where": location, "country": country, "max_days_old": config.ADZUNA_DEFAULT_MAX_DAYS_OLD, "pages": pages}
        )
        if base_what != role:
            candidates.append(
                {"what": role, "where": location, "country": country, "max_days_old": config.ADZUNA_DEFAULT_MAX_DAYS_OLD, "pages": pages}
            )
    elif retries == 1:
        stripped = _strip_seniority(role)
        candidates.append(
            {"what": stripped, "where": location, "country": country, "max_days_old": config.ADZUNA_BROADEN_MAX_DAYS_OLD, "pages": pages}
        )
        if stripped != role:
            candidates.append(
                {"what": role, "where": location, "country": country, "max_days_old": config.ADZUNA_BROADEN_MAX_DAYS_OLD, "pages": pages}
            )
        candidates.append(
            {
                "what": stripped,
                "where": location,
                "country": country,
                "max_days_old": config.ADZUNA_BROADEN_MAX_DAYS_OLD,
                "pages": pages,
                "distance": config.ADZUNA_BROADEN_DISTANCE_KM,
            }
        )
    else:
        stripped = _strip_seniority(role)
        widened_loc = _widen_location(location)
        candidates.append(
            {
                "what": stripped,
                "where": widened_loc,
                "country": country,
                "max_days_old": config.ADZUNA_BROADEN_MAX_DAYS_OLD,
                "pages": pages,
                "distance": config.ADZUNA_BROADEN_DISTANCE_KM,
            }
        )
        words = stripped.split()
        if len(words) > 1:
            candidates.append(
                {
                    "what": words[-1],
                    "where": widened_loc,
                    "country": country,
                    "max_days_old": config.ADZUNA_BROADEN_MAX_DAYS_OLD,
                    "pages": pages,
                    "distance": config.ADZUNA_BROADEN_DISTANCE_KM,
                }
            )

    planned: list[dict[str, Any]] = []
    for idx, args in enumerate(candidates, 1):
        sig = _search_signature(args)
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        planned.append(
            {
                "id": f"fallback_{retries}_{idx}",
                "name": "search_jobs",
                "type": "tool_call",
                "args": args,
            }
        )
    return planned[:3]


def plan_search(state: ScoutState) -> dict[str, Any]:
    """Plan 1-3 search_jobs tool calls via MODEL_FAST, falling back deterministically."""
    decision = state.get("decision", {})
    req = state.get("request", {})
    role = str(decision.get("role") or req.get("role") or "").strip()
    location = str(decision.get("location") or req.get("location") or "").strip()
    country = str(decision.get("country_code") or "us").strip().lower()
    seniority = decision.get("seniority") or req.get("seniority")
    remote = bool(req.get("remote", False))
    target = int(req.get("target") or config.TARGET)
    retries = int(state.get("retries", 0))
    broaden_hint = str(state.get("broaden_hint") or "")
    searches_run = list(state.get("searches_run", []))

    seen_sigs = {_search_signature(entry) for entry in searches_run}
    planned_calls: list[dict[str, Any]] = []
    warnings: list[str] = []
    source = "model"

    sys_prompt = prompts.P2_PLAN_SEARCH.format(
        target=target,
        broaden_hint=broaden_hint or "Initial pass: use standard recent window (max_days_old=60).",
        searches_run=json.dumps(
            [
                {k: s[k] for k in ("what", "where", "max_days_old", "distance") if k in s}
                for s in searches_run
            ]
        ),
    )
    user_lines = [
        f"Role: {role}",
        f"Location: {location}",
        f"Country code: {country}",
        f"Seniority: {seniority or '(not specified)'}",
        f"Remote preferred: {remote}",
        f"Broaden retry: {retries}",
    ]

    raw_tool_calls: list[dict[str, Any]] = []
    llm_failed = False
    try:
        model = llm.tool_llm([adzuna.search_jobs], model=config.MODEL_FAST)
        ai_msg = model.invoke([SystemMessage(content=sys_prompt), HumanMessage(content="\n".join(user_lines))])
        raw_tool_calls = list(getattr(ai_msg, "tool_calls", []) or [])
    except Exception as exc:
        llm_failed = True
        logger.warning("plan_search tool-bound LLM failed; using Python fallback: %s", exc)
        warnings.append(f"Search planner LLM failed ({type(exc).__name__}); using Python fallback plan.")

    repeated_count = 0
    for idx, tc in enumerate(raw_tool_calls, 1):
        if not isinstance(tc, dict) or tc.get("name") != "search_jobs":
            continue
        raw_args = tc.get("args")
        if not isinstance(raw_args, dict):
            continue
        args = _sanitize_search_args(
            raw_args,
            role=role,
            location=location,
            country=country,
            target=target,
            retries=retries,
        )
        sig = _search_signature(args)
        if sig in seen_sigs:
            repeated_count += 1
            continue
        seen_sigs.add(sig)
        planned_calls.append(
            {
                "id": str(tc.get("id") or f"call_{retries}_{idx}"),
                "name": "search_jobs",
                "type": "tool_call",
                "args": args,
            }
        )
        if len(planned_calls) >= 3:
            break

    if not planned_calls:
        source = "fallback"
        if not llm_failed:
            if repeated_count > 0:
                warnings.append("Search planner repeated previous queries; Python broaden ladder applied.")
            else:
                warnings.append("Search planner emitted no usable tool calls; using Python fallback plan.")
        planned_calls = _fallback_search_plan(
            role=role,
            location=location,
            country=country,
            seniority=seniority,
            target=target,
            retries=retries,
            seen_sigs=seen_sigs,
        )

    logger.info("Planned search_jobs calls (source=%s): %s", source, [c["args"] for c in planned_calls])
    update: dict[str, Any] = {"planned_calls": planned_calls}
    if warnings:
        update["warnings"] = warnings
    return update


def approve_plan(state: ScoutState) -> dict[str, Any]:
    """Interrupt-only search-plan approval node (skipped when auto_approve is true)."""
    planned_calls = list(state.get("planned_calls", []))
    searches = [dict(tc.get("args") or {}) for tc in planned_calls]
    response = interrupt({"type": "approve_plan", "searches": searches})

    if not isinstance(response, dict) or response.get("action") != "edit":
        return {}

    edited_raw = response.get("searches")
    if not isinstance(edited_raw, list) or not edited_raw:
        return {"warnings": ["Empty or invalid edited search plan ignored; kept planned searches."]}

    decision = state.get("decision", {})
    req = state.get("request", {})
    role = str(decision.get("role") or req.get("role") or "").strip()
    location = str(decision.get("location") or req.get("location") or "").strip()
    country = str(decision.get("country_code") or "us").strip().lower()
    target = int(req.get("target") or config.TARGET)
    retries = int(state.get("retries", 0))

    edited_calls: list[dict[str, Any]] = []
    for idx, item in enumerate(edited_raw[:3], 1):
        if not isinstance(item, dict):
            continue
        args = _sanitize_search_args(
            item,
            role=role,
            location=location,
            country=country,
            target=target,
            retries=retries,
        )
        if item.get("distance") is not None:
            dist = int(item["distance"])
            if dist > 0:
                args["distance"] = dist
        edited_calls.append(
            {
                "id": f"edited_{idx}",
                "name": "search_jobs",
                "type": "tool_call",
                "args": args,
            }
        )

    if not edited_calls:
        return {"warnings": ["No valid search objects in edited plan; kept planned searches."]}

    logger.info("User edited planned search_jobs calls: %s", [c["args"] for c in edited_calls])
    return {
        "planned_calls": edited_calls,
        "assumptions": ["User edited the planned search queries prior to execution."],
    }


def fetch_postings(state: ScoutState) -> dict[str, Any]:
    """Execute planned search_jobs calls, merge with prior postings, and dedupe."""
    planned_calls = list(state.get("planned_calls", []))
    decision = state.get("decision", {})
    req = state.get("request", {})
    assessed_country = str(decision.get("country_code") or "").strip().lower()
    fallback_where = str(decision.get("location") or req.get("location") or "").strip()

    newly_fetched: list[dict[str, Any]] = []
    searches_run_entries: list[dict[str, Any]] = []
    warnings: list[str] = []

    existing_total = state.get("total_matches")
    first_total: int | None = int(existing_total) if existing_total else None

    for idx, tc in enumerate(planned_calls, 1):
        args = dict(tc.get("args") or {})
        if assessed_country in config.SUPPORTED_COUNTRIES:
            args["country"] = assessed_country
        if not str(args.get("where") or "").strip() and fallback_where:
            args["where"] = fallback_where

        tool_call = {
            "id": str(tc.get("id") or f"exec_{idx}"),
            "name": "search_jobs",
            "type": "tool_call",
            "args": args,
        }
        msg = adzuna.search_jobs.invoke(tool_call)
        artifact = getattr(msg, "artifact", None) or {}
        postings = list(artifact.get("postings") or [])
        total = int(artifact.get("total") or 0)
        note = str(artifact.get("note") or "")

        if first_total is None:
            first_total = total
        elif first_total == 0 and total > 0:
            first_total = total

        searches_run_entries.append(
            {
                **args,
                "returned": len(postings),
                "total": total,
                "note": note,
            }
        )
        if note and note != "live" and not note.startswith("cache hits:"):
            is_auth_err = note.startswith("Adzuna authentication failed") or note.startswith("Missing ADZUNA_APP_ID")
            if is_auth_err:
                warnings.append(note)
                newly_fetched.extend(postings)
                break
            warnings.append(f"Adzuna ({args.get('what', '')} / {args.get('where', '')}): {note}")

        newly_fetched.extend(postings)

    combined = list(state.get("postings", [])) + newly_fetched
    deduped, dups_this_pass, reposts_this_pass = analytics.dedupe(combined)
    duplicates_removed = int(state.get("duplicates_removed", 0)) + dups_this_pass
    reposts = int(state.get("reposts", 0)) + reposts_this_pass

    logger.info(
        "Fetched %d postings -> %d deduped (duplicates_removed=%d, reposts=%d)",
        len(newly_fetched),
        len(deduped),
        duplicates_removed,
        reposts,
    )

    update: dict[str, Any] = {
        "postings": deduped,
        "total_matches": first_total or 0,
        "duplicates_removed": duplicates_removed,
        "reposts": reposts,
        "searches_run": searches_run_entries,
    }
    if warnings:
        update["warnings"] = warnings
    return update


_TITLE_SCREEN_CHUNK = 100


def screen_relevance(state: ScoutState) -> dict[str, Any]:
    """Screen unique job titles for role relevance using P3; drop unknown refs."""
    postings = list(state.get("postings", []))
    if not postings:
        return {"relevant": []}

    decision = state.get("decision", {})
    req = state.get("request", {})
    role = str(decision.get("role") or req.get("role") or "").strip()

    unique_titles: dict[str, str] = {}
    for p in postings:
        raw_title = str(p.get("title") or "").strip()
        key = raw_title.casefold()
        if key and key not in unique_titles:
            unique_titles[key] = re.sub(r"\s+", " ", raw_title)[:120]

    items = list(unique_titles.items())
    irrelevant_keys: set[str] = set()
    warnings: list[str] = []

    try:
        chain = llm.structured(RelevanceScreen, config.MODEL_FAST, config.MODEL_SMART)
    except Exception as exc:
        logger.warning("screen_relevance setup failed; keeping all postings: %s", exc)
        return {
            "relevant": postings,
            "warnings": [f"Relevance screen LLM setup failed ({type(exc).__name__}); kept all postings."],
        }

    sys_prompt = prompts.P3_SCREEN_RELEVANCE.format(role=role)
    for start in range(0, len(items), _TITLE_SCREEN_CHUNK):
        chunk = items[start : start + _TITLE_SCREEN_CHUNK]
        ref_to_key = {idx: key for idx, (key, _display) in enumerate(chunk, 1)}
        lines = [f"{idx}. {display}" for idx, (_key, display) in enumerate(chunk, 1)]
        user_msg = "<titles>\n" + "\n".join(lines) + "\n</titles>"
        try:
            res: RelevanceScreen = chain.invoke(
                [SystemMessage(content=sys_prompt), HumanMessage(content=user_msg)]
            )
            for ref in res.irrelevant_refs:
                if ref in ref_to_key:
                    irrelevant_keys.add(ref_to_key[ref])
        except Exception as exc:
            logger.warning("screen_relevance chunk failed; keeping chunk titles: %s", exc)
            warnings.append(f"Relevance screen failed ({type(exc).__name__}); kept unscreened postings.")

    relevant = [
        p
        for p in postings
        if str(p.get("title") or "").strip().casefold() not in irrelevant_keys
    ]
    logger.info(
        "Screened %d postings (%d unique titles) -> %d relevant (%d filtered)",
        len(postings),
        len(unique_titles),
        len(relevant),
        len(postings) - len(relevant),
    )

    update: dict[str, Any] = {"relevant": relevant}
    if warnings:
        update["warnings"] = warnings
    return update


def broaden(state: ScoutState) -> dict[str, Any]:
    """Advance broaden retry counter and set next-step broadening hint."""
    next_retry = int(state.get("retries", 0)) + 1
    if next_retry == 1:
        hint = (
            f"Broaden step 1: expand max_days_old from {config.ADZUNA_DEFAULT_MAX_DAYS_OLD} "
            f"to {config.ADZUNA_BROADEN_MAX_DAYS_OLD} and drop seniority words from the query."
        )
    else:
        hint = (
            f"Broaden step 2: add job title synonyms and widen the location "
            f"(city -> region) or set distance={config.ADZUNA_BROADEN_DISTANCE_KM} km."
        )
    logger.info("Broadening search (retry=%d/%d): %s", next_retry, config.MAX_RETRIES, hint)
    return {"retries": next_retry, "broaden_hint": hint}


def _invoke_skill_chunk(
    chunk: list[dict[str, Any]],
    batch_idx: int,
    primary: str,
    backup: str | None,
) -> tuple[list[dict[str, Any]], int, list[str]]:
    """Extract skills for one posting chunk; split on 413 or record failed_postings."""
    lines: list[str] = []
    for ref, posting in enumerate(chunk, 1):
        title = re.sub(r"\s+", " ", str(posting.get("title") or "")).strip()[:120]
        desc = re.sub(r"\s+", " ", str(posting.get("description") or "")).strip()[
            : config.SNIPPET_MAX_CHARS
        ]
        lines.append(f"[{ref}] Title: {title}\nText: {desc}")
    user_msg = "<postings>\n" + "\n\n".join(lines) + "\n</postings>"

    try:
        chain = llm.structured(
            BatchAnalysis,
            primary,
            backup,
            max_tokens=min(config.LLM_MAX_TOKENS, 1500),
        )
        res: BatchAnalysis = chain.invoke(
            [SystemMessage(content=prompts.P4_ANALYSE_BATCH), HumanMessage(content=user_msg)]
        )
    except Exception as exc:
        msg_lower = str(exc).lower()
        if len(chunk) > 1 and ("413" in msg_lower or "too large" in msg_lower):
            mid = len(chunk) // 2
            left_res, left_fail, left_warn = _invoke_skill_chunk(chunk[:mid], batch_idx, primary, backup)
            right_res, right_fail, right_warn = _invoke_skill_chunk(chunk[mid:], batch_idx, primary, backup)
            return left_res + right_res, left_fail + right_fail, left_warn + right_warn
        logger.warning("analyse_batch %d failed (%s): %s", batch_idx, primary, exc)
        return (
            [],
            len(chunk),
            [f"Skill extraction batch {batch_idx} failed ({type(exc).__name__}); {len(chunk)} postings skipped."],
        )

    skills_by_ref: dict[int, list[str]] = {}
    for item in res.items:
        if 1 <= item.ref <= len(chunk) and item.ref not in skills_by_ref:
            skills_by_ref[item.ref] = [s.strip() for s in item.skills if s.strip()]

    extracted = [
        {
            "posting_id": str(posting.get("id") or ""),
            "batch_idx": batch_idx,
            "ref": ref,
            "skills": skills_by_ref.get(ref, []),
        }
        for ref, posting in enumerate(chunk, 1)
    ]
    return extracted, 0, []


def analyse_batch(state: dict[str, Any]) -> dict[str, Any]:
    """Extract skills for one Send batch using POOL rotation and fallback."""
    batch = list(state.get("batch", []))
    idx = int(state.get("idx", 0))
    if not batch:
        return {"batch_results": [], "failed_postings": 0}

    pool = config.MODEL_POOL or (config.MODEL_SMART,)
    primary = pool[idx % len(pool)]
    backup = pool[(idx + 1) % len(pool)] if len(pool) > 1 else None

    results, failed, warnings = _invoke_skill_chunk(batch, idx, primary, backup)
    update: dict[str, Any] = {
        "batch_results": results,
        "failed_postings": failed,
    }
    if warnings:
        update["warnings"] = warnings
    return update


def merge_analysis(state: ScoutState) -> dict[str, Any]:
    """Combine parallel batch skill extractions with deterministic market analytics."""
    relevant = list(state.get("relevant", []))
    postings = list(state.get("postings", []))
    batch_results = list(state.get("batch_results", []))
    failed_postings = int(state.get("failed_postings", 0))
    total_matches = int(state.get("total_matches", 0))
    reposts = int(state.get("reposts", 0))
    retries = int(state.get("retries", 0))

    decision = state.get("decision", {})
    req = state.get("request", {})
    country_code = str(decision.get("country_code") or "us").strip().lower()
    target_currency = req.get("currency")
    role_text = " ".join(
        part
        for part in (
            str(decision.get("role") or req.get("role") or "").strip(),
            str(decision.get("seniority") or req.get("seniority") or "").strip(),
        )
        if part
    )

    postings_analysed = len(batch_results)
    broadened = retries > 0

    demand_stats = analytics.demand(relevant, total_matches)
    salary_stats = analytics.salary(relevant, country_code, target_currency=target_currency)
    skills_stats = analytics.skills(batch_results, postings_analysed)
    conf = analytics.confidence(
        n_analysed=postings_analysed,
        n_disclosed=int(salary_stats["n_disclosed"]),
        disclosure_share=float(salary_stats["disclosure_share"]),
        broadened=broadened,
    )
    outlook_stats = analytics.outlook(
        total_matches=total_matches,
        share_older_30d=float(demand_stats["share_older_30d"]),
        reposts=reposts,
        postings_count=len(postings) or len(relevant),
        role=role_text,
        relevant_count=len(relevant),
    )
    insights = analytics.build_insights(
        demand_stats,
        salary_stats,
        skills_stats,
        conf,
        relevant,
        batch_results,
    )

    demand_stats["confidence"] = conf["demand"]
    salary_stats["confidence"] = conf["compensation"]
    skills_stats["confidence"] = conf["skills"]

    stats = {
        "demand": demand_stats,
        "compensation": salary_stats,
        "skills": skills_stats,
        "confidence": conf,
        "outlook": outlook_stats,
        "insights": insights,
        "postings_analysed": postings_analysed,
        "failed_postings": failed_postings,
        "broadened": broadened,
    }

    update: dict[str, Any] = {"stats": stats}
    salary_assumptions = list(salary_stats.get("assumptions") or [])
    salary_warnings = list(salary_stats.get("warnings") or [])
    if salary_assumptions:
        update["assumptions"] = salary_assumptions
    if salary_warnings:
        update["warnings"] = salary_warnings
    return update


def write_brief(state: ScoutState) -> dict[str, Any]:
    """Generate narrative with P5 + number_guard (skipped when 0 relevant postings) and render brief."""
    decision = state.get("decision", {})
    req = state.get("request", {})
    role = str(decision.get("role") or req.get("role") or "").strip()
    location = str(decision.get("location") or req.get("location") or "").strip()
    relevant = list(state.get("relevant", []))
    stats = dict(state.get("stats", {}))

    titles = render.common_titles(relevant, role)
    fallback = render.fallback_narrative(role, location, stats, titles)
    warnings: list[str] = []

    if not relevant:
        narrative = fallback
    else:
        facts = render.build_facts_text(role, location, stats, titles)
        outlook_label = str(stats.get("outlook", {}).get("label") or "Competitive")
        try:
            chain = llm.structured(BriefNarrative, config.MODEL_SMART, config.MODEL_FAST)
            llm_out: BriefNarrative = chain.invoke(
                [
                    SystemMessage(content=prompts.P5_WRITE_BRIEF.format(label=outlook_label)),
                    HumanMessage(content=facts),
                ]
            )
            checked: dict[str, str] = {}
            for field_name in ("summary", "suggested_job_title", "outlook_reason"):
                raw_val = str(getattr(llm_out, field_name) or "").strip()
                ok, bad_nums = analytics.number_guard(raw_val, facts)
                if not ok or not raw_val:
                    if not ok:
                        warnings.append(
                            f"number_guard replaced brief.{field_name} (unverified numbers: {', '.join(bad_nums)})."
                        )
                    checked[field_name] = str(getattr(fallback, field_name))
                else:
                    checked[field_name] = raw_val
            narrative = BriefNarrative(**checked)
        except Exception as exc:
            logger.warning("write_brief LLM failed; using Python fallback narrative: %s", exc)
            warnings.append(f"Brief narrative LLM failed ({type(exc).__name__}); using Python template.")
            narrative = fallback

    brief = render.build_market_brief(state, narrative, extra_warnings=warnings)
    brief_markdown = render.render_markdown(brief)
    update: dict[str, Any] = {
        "brief": brief.model_dump(),
        "brief_markdown": brief_markdown,
    }
    if warnings:
        update["warnings"] = warnings
    return update
