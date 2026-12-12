"""Typed LangGraph state definition for Talent Market Scout."""

from __future__ import annotations

from operator import add
from typing import Annotated, Any, TypedDict


class ScoutState(TypedDict, total=False):
    """JSON-serialisable graph state shared across Talent Market Scout nodes."""

    # Raw user inputs: role, location, seniority, remote, currency, target
    request: dict[str, Any]
    auto_approve: bool

    # Clarification loop (cap MAX_CLARIFY = 2)
    decision: dict[str, Any]
    qa: Annotated[list[dict[str, str]], add]
    clarify_rounds: int

    # Search planning and execution (broaden cap MAX_RETRIES = 2)
    planned_calls: list[dict[str, Any]]
    searches_run: Annotated[list[dict[str, Any]], add]
    retries: int
    broaden_hint: str
    total_matches: int

    # Postings pipeline (postings/relevant overwrite per pass; batch outputs reduce)
    postings: list[dict[str, Any]]
    duplicates_removed: int
    reposts: int
    relevant: list[dict[str, Any]]
    batch_results: Annotated[list[dict[str, Any]], add]
    failed_postings: Annotated[int, add]

    # Computed analytics and rendered brief outputs
    stats: dict[str, Any]
    brief: dict[str, Any]
    brief_markdown: str

    # Run-notes audit trail
    assumptions: Annotated[list[str], add]
    warnings: Annotated[list[str], add]
