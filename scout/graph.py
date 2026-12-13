"""LangGraph StateGraph topology, routing functions, and checkpointer assembly."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.sqlite import SqliteStore
from langgraph.types import RetryPolicy, Send

from scout import config, nodes
from scout.state import ScoutState


def _chunks(items: list[dict[str, Any]], size: int) -> list[list[dict[str, Any]]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def route_after_assess(state: ScoutState) -> str:
    """Route to clarification, unsupported-country exit, or search planning."""
    decision = state.get("decision", {})
    if decision.get("needs_clarification") and state.get("clarify_rounds", 0) < config.MAX_CLARIFY:
        return "ask_user"
    if decision.get("country_code") == "unsupported":
        return END
    return "plan_search"


def route_after_plan(state: ScoutState) -> str:
    """Pause for plan approval only on the first pass unless auto_approve is set."""
    if state.get("retries", 0) > 0 or state.get("auto_approve", False):
        return "fetch_postings"
    return "approve_plan"


def route_after_screen(state: ScoutState) -> str | list[Send]:
    """Broaden if too few relevant postings remain, else fan out batches or skip to merge."""
    relevant = state.get("relevant", [])
    auth_failed = any(
        "authentication failed" in w.lower() or "missing adzuna_app_id" in w.lower()
        for w in state.get("warnings", [])
    )
    if not auth_failed and len(relevant) < config.MIN_RELEVANT and state.get("retries", 0) < config.MAX_RETRIES:
        return "broaden"
    if not relevant:
        return "merge_analysis"
    return [
        Send("analyse_batch", {"batch": batch, "idx": idx})
        for idx, batch in enumerate(_chunks(relevant, config.BATCH_SIZE))
    ]


def open_prefs_store(db_path: Path | str | None = None) -> SqliteStore:
    """Open and initialise the persistent SQLite preferences store."""
    path = Path(db_path) if db_path is not None else config.PREFS_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
    store = SqliteStore(conn)
    store.setup()
    return store


def build_graph(
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    store: BaseStore | None = None,
    prefs_db_path: Path | str | None = None,
):
    """Compile the Talent Market Scout StateGraph with MemorySaver and SqliteStore."""
    builder = StateGraph(ScoutState)

    builder.add_node("intake", nodes.intake)
    builder.add_node("assess_request", nodes.assess_request)
    builder.add_node("ask_user", nodes.ask_user)
    builder.add_node("plan_search", nodes.plan_search)
    builder.add_node("approve_plan", nodes.approve_plan)
    builder.add_node("fetch_postings", nodes.fetch_postings)
    builder.add_node("screen_relevance", nodes.screen_relevance)
    builder.add_node("broaden", nodes.broaden)
    builder.add_node("analyse_batch", nodes.analyse_batch, retry_policy=RetryPolicy(max_attempts=2))
    builder.add_node("merge_analysis", nodes.merge_analysis)
    builder.add_node("write_brief", nodes.write_brief)

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "assess_request")
    builder.add_conditional_edges(
        "assess_request",
        route_after_assess,
        {"ask_user": "ask_user", "plan_search": "plan_search", END: END},
    )
    builder.add_edge("ask_user", "assess_request")
    builder.add_conditional_edges(
        "plan_search",
        route_after_plan,
        ["approve_plan", "fetch_postings"],
    )
    builder.add_edge("approve_plan", "fetch_postings")
    builder.add_edge("fetch_postings", "screen_relevance")
    builder.add_conditional_edges(
        "screen_relevance",
        route_after_screen,
        ["broaden", "analyse_batch", "merge_analysis"],
    )
    builder.add_edge("broaden", "plan_search")
    builder.add_edge("analyse_batch", "merge_analysis")
    builder.add_edge("merge_analysis", "write_brief")
    builder.add_edge("write_brief", END)

    active_store = store if store is not None else open_prefs_store(prefs_db_path)
    return builder.compile(checkpointer=checkpointer or MemorySaver(), store=active_store)
