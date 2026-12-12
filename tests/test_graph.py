"""Tests for graph state definition, strict schemas, and LangGraph flow."""

from __future__ import annotations

from operator import add
from typing import Annotated, get_args, get_origin, get_type_hints

import pytest
from pydantic import ValidationError

from scout.schemas import (
    BatchAnalysis,
    BriefNarrative,
    ClarifyDecision,
    Insight,
    MarketBrief,
    Outlook,
    PostingSkills,
    Recommendations,
    RelevanceScreen,
    RunNotes,
    SalaryBand,
)
from scout.state import ScoutState

ALL_SCHEMAS = [
    ClarifyDecision,
    RelevanceScreen,
    PostingSkills,
    BatchAnalysis,
    BriefNarrative,
    Insight,
    SalaryBand,
    Recommendations,
    Outlook,
    RunNotes,
    MarketBrief,
]


def test_schemas_strict_no_defaults() -> None:
    for model in ALL_SCHEMAS:
        schema = model.model_json_schema()
        assert schema.get("additionalProperties") is False, model.__name__
        for sub_name, sub_schema in schema.get("$defs", {}).items():
            if sub_schema.get("type") == "object":
                assert sub_schema.get("additionalProperties") is False, sub_name
        for name, field in model.model_fields.items():
            assert field.is_required(), f"{model.__name__}.{name} must not have a default"


def test_insight_evidence_urls_cap() -> None:
    with pytest.raises(ValidationError):
        Insight(
            dimension="demand",
            finding="Test",
            confidence="Low",
            n_postings=1,
            evidence_urls=["u1", "u2", "u3", "u4", "u5", "u6"],
        )


def test_state_reducers_and_fields() -> None:
    hints = get_type_hints(ScoutState, include_extras=True)
    expected_keys = {
        "request",
        "auto_approve",
        "decision",
        "qa",
        "clarify_rounds",
        "planned_calls",
        "searches_run",
        "retries",
        "broaden_hint",
        "total_matches",
        "postings",
        "duplicates_removed",
        "reposts",
        "relevant",
        "batch_results",
        "failed_postings",
        "stats",
        "brief",
        "brief_markdown",
        "assumptions",
        "warnings",
    }
    assert expected_keys.issubset(hints.keys())
    for reducer_key in ("qa", "searches_run", "batch_results", "failed_postings", "assumptions", "warnings"):
        hint = hints[reducer_key]
        assert get_origin(hint) is Annotated, reducer_key
        assert add in get_args(hint), reducer_key
