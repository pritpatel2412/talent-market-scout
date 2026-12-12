"""Tests for graph state definition, strict schemas, and LangGraph flow."""

from __future__ import annotations

import json
from operator import add
from pathlib import Path
from typing import Annotated, get_args, get_origin, get_type_hints

import httpx
import pytest
from langgraph.types import Command
from pydantic import ValidationError

from scout import adzuna, cli, config, graph, llm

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


def _sample_adzuna_payload(count: int = 2, n_items: int = 2) -> dict:
    return {
        "count": count,
        "results": [
            {
                "id": str(100 + i),
                "title": f"Data Analyst {i}",
                "description": "SQL Python dashboarding role.",
                "created": "2026-12-10T10:00:00Z",
                "company": {"display_name": "Acme Corp"},
                "location": {"display_name": "Bangalore"},
                "salary_min": 1000000,
                "salary_max": 1400000,
                "salary_is_predicted": "0",
                "redirect_url": f"https://example.com/job/{100 + i}",
            }
            for i in range(n_items)
        ],
    }


def _configure_adzuna_env(monkeypatch: pytest.MonkeyPatch) -> None:
    adzuna.reset_run_state()
    monkeypatch.setattr(config, "ADZUNA_APP_ID", "test-app-id")
    monkeypatch.setattr(config, "ADZUNA_APP_KEY", "secret-app-key-9999")


def test_adzuna_429_retry_after_and_recovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _configure_adzuna_env(monkeypatch)
    calls = 0
    sleeps: list[float] = []
    clock = [10.0]

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "5"})
        return httpx.Response(200, json=_sample_adzuna_payload(count=2, n_items=2))

    def fake_sleep(sec: float) -> None:
        sleeps.append(sec)
        clock[0] += sec

    postings, total, note = adzuna.search(
        "in",
        "Data Analyst",
        "Bangalore",
        pages=1,
        transport=httpx.MockTransport(handler),
        cache_dir=tmp_path,
        sleep_fn=fake_sleep,
        now_fn=lambda: clock[0],
    )
    assert calls == 2
    assert len(postings) == 2
    assert total == 2
    assert note == "live"
    assert sleeps[0] == 5.0


def test_adzuna_timeout_exhausts_retries_gracefully(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _configure_adzuna_env(monkeypatch)
    calls = 0
    sleeps: list[float] = []
    clock = [10.0]

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("timed out", request=request)

    def fake_sleep(sec: float) -> None:
        sleeps.append(sec)
        clock[0] += sec

    postings, total, note = adzuna.search(
        "us",
        "Software Engineer",
        "Texas",
        pages=1,
        transport=httpx.MockTransport(handler),
        cache_dir=tmp_path,
        sleep_fn=fake_sleep,
        now_fn=lambda: clock[0],
    )
    assert calls == 4
    assert postings == []
    assert total == 0
    assert "timed out" in note.lower()
    assert "Retries exhausted" in note
    # Retry 1 backs off 2s, then throttle tops up 0.5s to keep >= 2.5s between HTTP calls
    assert sleeps == [2.0, 0.5, 4.0, 8.0]


def test_adzuna_401_fails_fast_without_retries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    _configure_adzuna_env(monkeypatch)
    calls = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(401)

    postings, total, note = adzuna.search(
        "us",
        "Data Analyst",
        "Austin",
        pages=2,
        transport=httpx.MockTransport(handler),
        cache_dir=tmp_path,
        sleep_fn=lambda s: sleeps.append(s),
        now_fn=lambda: 10.0,
    )
    assert calls == 1
    assert sleeps == []
    assert postings == []
    assert total == 0
    assert "401" in note
    assert "secret-app-key-9999" not in caplog.text
    assert "secret-app-key-9999" not in note


def test_adzuna_cache_hit_ttl_and_throttle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _configure_adzuna_env(monkeypatch)
    calls = 0
    sleeps: list[float] = []
    clock = [100.0]
    wall = [1000.0]

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        page = request.url.path.rsplit("/", 1)[-1]
        if page == "1":
            return httpx.Response(200, json=_sample_adzuna_payload(count=60, n_items=50))
        return httpx.Response(200, json=_sample_adzuna_payload(count=60, n_items=10))

    def fake_sleep(sec: float) -> None:
        sleeps.append(sec)
        clock[0] += sec

    transport = httpx.MockTransport(handler)
    postings1, total1, note1 = adzuna.search(
        "us",
        "Data Analyst",
        "Austin",
        pages=2,
        transport=transport,
        cache_dir=tmp_path,
        sleep_fn=fake_sleep,
        now_fn=lambda: clock[0],
        wall_time_fn=lambda: wall[0],
    )
    assert calls == 2
    assert len(postings1) == 60
    assert total1 == 60
    assert note1 == "live"
    assert sleeps == [config.ADZUNA_MIN_INTERVAL_S]

    # Cache hit within 24h TTL makes 0 HTTP requests
    postings2, total2, note2 = adzuna.search(
        "us",
        "Data Analyst",
        "Austin",
        pages=2,
        transport=transport,
        cache_dir=tmp_path,
        sleep_fn=fake_sleep,
        now_fn=lambda: clock[0],
        wall_time_fn=lambda: wall[0] + 100.0,
    )
    assert calls == 2
    assert len(postings2) == 60
    assert total2 == 60
    assert "cache hits: 2" in note2

    # Ensure cache files never contain API keys
    cache_files = list(tmp_path.glob("*.json"))
    assert len(cache_files) == 2
    for cf in cache_files:
        raw_text = cf.read_text(encoding="utf-8")
        assert "secret-app-key-9999" not in raw_text
        assert "test-app-id" not in raw_text

    # Cache expires after 24h TTL
    wall[0] += config.CACHE_TTL_S + 1
    postings3, _, _ = adzuna.search(
        "us",
        "Data Analyst",
        "Austin",
        pages=2,
        transport=transport,
        cache_dir=tmp_path,
        sleep_fn=fake_sleep,
        now_fn=lambda: clock[0],
        wall_time_fn=lambda: wall[0],
    )
    assert calls == 4
    assert len(postings3) == 60


def test_adzuna_max_api_calls_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _configure_adzuna_env(monkeypatch)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_sample_adzuna_payload(count=500, n_items=50))

    adzuna._api_calls_used = config.MAX_API_CALLS - 1
    postings, total, note = adzuna.search(
        "us",
        "Software Engineer",
        "Austin",
        pages=3,
        transport=httpx.MockTransport(handler),
        cache_dir=tmp_path,
        sleep_fn=lambda s: None,
        now_fn=lambda: 100.0,
    )
    assert calls == 1
    assert len(postings) == 50
    assert total == 500
    assert "budget" in note.lower()


def test_search_jobs_tool_returns_short_content_and_artifact(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_postings = _sample_adzuna_payload(count=42, n_items=3)["results"]
    recorded: dict[str, object] = {}

    def fake_search(country: str, what: str, where: str, max_days_old: int, pages: int, distance: int | None = None):
        recorded.update(
            country=country,
            what=what,
            where=where,
            max_days_old=max_days_old,
            pages=pages,
            distance=distance,
        )
        return fake_postings, 42, "x" * 260

    monkeypatch.setattr(adzuna, "search", fake_search)

    msg = adzuna.search_jobs.invoke(
        {
            "name": "search_jobs",
            "args": {
                "what": "Data Analyst",
                "where": "Bangalore",
                "country": "in",
                "max_days_old": 120,
                "pages": 10,
                "distance": 50,
            },
            "id": "call_1",
            "type": "tool_call",
        }
    )
    assert msg.type == "tool"
    assert isinstance(msg.content, str)
    assert len(msg.content) < 200
    assert "3 postings, 42 total matches." in msg.content
    assert msg.artifact["total"] == 42
    assert len(msg.artifact["postings"]) == 3
    assert recorded["max_days_old"] == config.ADZUNA_BROADEN_MAX_DAYS_OLD
    assert recorded["pages"] == config.ADZUNA_MAX_PAGES
    assert recorded["distance"] == 50


def test_graph_topology_matches_spec() -> None:
    app = graph.build_graph()
    mermaid = app.get_graph().draw_mermaid()
    for node_name in (
        "intake",
        "assess_request",
        "ask_user",
        "plan_search",
        "approve_plan",
        "fetch_postings",
        "screen_relevance",
        "broaden",
        "analyse_batch",
        "merge_analysis",
        "write_brief",
    ):
        assert node_name in mermaid
    assert "assess_request -.-> ask_user" in mermaid
    assert "assess_request -.-> plan_search" in mermaid
    assert "assess_request -.-> __end__" in mermaid
    assert "plan_search -.-> approve_plan" in mermaid
    assert "plan_search -.-> fetch_postings" in mermaid
    assert "screen_relevance -.-> broaden" in mermaid
    assert "screen_relevance -.-> analyse_batch" in mermaid
    assert "screen_relevance -.-> merge_analysis" in mermaid


def _fake_structured_factory(responses: list[object]):
    idx = {"n": 0}

    class _FakeChain:
        def invoke(self, _messages: object) -> object:
            item = responses[min(idx["n"], len(responses) - 1)]
            idx["n"] += 1
            return item

    return lambda schema, primary, backup=None, max_tokens=2000: _FakeChain()


def test_cli_skeleton_runs_end_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        llm,
        "structured",
        _fake_structured_factory(
            [
                ClarifyDecision(
                    needs_clarification=False,
                    questions=[],
                    role="x",
                    location="y",
                    country_code="us",
                    seniority=None,
                    assumptions=[],
                )
            ]
        ),
    )
    result = cli.run_cli("x", "y")
    assert result["retries"] == config.MAX_RETRIES
    assert result["brief"]["role"] == "x"
    assert result["brief"]["location"] == "y"
    assert "Skeleton brief for x in y" in result["brief_markdown"]


def test_hitl_clear_request_does_not_pause(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        llm,
        "structured",
        _fake_structured_factory(
            [
                ClarifyDecision(
                    needs_clarification=False,
                    questions=[],
                    role="Data Analyst",
                    location="Bangalore",
                    country_code="in",
                    seniority=None,
                    assumptions=[],
                )
            ]
        ),
    )
    app = graph.build_graph()
    cfg = {"configurable": {"thread_id": "t-clear"}, "max_concurrency": config.MAX_CONCURRENCY}
    result = app.invoke(
        {"request": {"role": "Data Analyst", "location": "Bangalore"}, "auto_approve": True},
        cfg,
    )
    assert "__interrupt__" not in result
    assert result["clarify_rounds"] == 0
    assert result["decision"]["country_code"] == "in"


def test_hitl_vague_request_pauses_and_resumes_same_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        llm,
        "structured",
        _fake_structured_factory(
            [
                # Even if model neglects to ask on round 0, VAGUE_ROLES guard must force a question
                ClarifyDecision(
                    needs_clarification=False,
                    questions=[],
                    role="Engineer",
                    location="Texas",
                    country_code="us",
                    seniority=None,
                    assumptions=[],
                ),
                ClarifyDecision(
                    needs_clarification=False,
                    questions=[],
                    role="Software Engineer",
                    location="Austin, Texas",
                    country_code="us",
                    seniority=None,
                    assumptions=[],
                ),
            ]
        ),
    )
    app = graph.build_graph()
    cfg = {"configurable": {"thread_id": "t-vague-1"}, "max_concurrency": config.MAX_CONCURRENCY}
    paused = app.invoke(
        {"request": {"role": "Engineer", "location": "Texas"}, "auto_approve": True},
        cfg,
    )
    assert "__interrupt__" in paused
    payload = paused["__interrupt__"][0].value
    assert payload["type"] == "clarify"
    assert 1 <= len(payload["questions"]) <= 3

    resumed = app.invoke(Command(resume=["Software Engineer, Austin"]), cfg)
    assert "__interrupt__" not in resumed
    assert resumed["clarify_rounds"] == 1
    assert resumed["decision"]["role"] == "Software Engineer"
    assert resumed["decision"]["location"] == "Austin, Texas"
    assert len(resumed["qa"]) == 1


def test_hitl_vague_answers_twice_continues_with_assumption(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        llm,
        "structured",
        _fake_structured_factory(
            [
                ClarifyDecision(
                    needs_clarification=True,
                    questions=["What kind of engineer?", "Whole Texas or a city?"],
                    role="Engineer",
                    location="Texas",
                    country_code="us",
                    seniority=None,
                    assumptions=[],
                ),
                ClarifyDecision(
                    needs_clarification=True,
                    questions=["Any specialty preference (e.g. Software, Data)?"],
                    role="Engineer",
                    location="Texas",
                    country_code="us",
                    seniority=None,
                    assumptions=[],
                ),
                ClarifyDecision(
                    needs_clarification=True,
                    questions=["Should not be asked after round 2"],
                    role="Software Engineer",
                    location="Texas",
                    country_code="us",
                    seniority=None,
                    assumptions=["Assumed Software Engineer statewide in Texas after vague answers."],
                ),
            ]
        ),
    )
    app = graph.build_graph()
    cfg = {"configurable": {"thread_id": "t-notsure-2"}, "max_concurrency": config.MAX_CONCURRENCY}

    step1 = app.invoke({"request": {"role": "Engineer", "location": "Texas"}, "auto_approve": True}, cfg)
    assert "__interrupt__" in step1
    step2 = app.invoke(Command(resume=["not sure", "not sure"]), cfg)
    assert "__interrupt__" in step2
    step3 = app.invoke(Command(resume=["not sure"]), cfg)
    assert "__interrupt__" not in step3
    assert step3["clarify_rounds"] == config.MAX_CLARIFY
    assert step3["decision"]["needs_clarification"] is False
    assert step3["assumptions"]
    assert "Assumed Software Engineer" in step3["assumptions"][0]


def test_hitl_unsupported_country_ends_with_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        llm,
        "structured",
        _fake_structured_factory(
            [
                ClarifyDecision(
                    needs_clarification=False,
                    questions=[],
                    role="Data Analyst",
                    location="Tokyo, Japan",
                    country_code="unsupported",
                    seniority=None,
                    assumptions=[],
                )
            ]
        ),
    )
    result = cli.run_cli("Data Analyst", "Tokyo, Japan", auto_approve=True)
    assert result["decision"]["country_code"] == "unsupported"
    assert "not in an Adzuna-supported country" in result["brief_markdown"]
    assert result["warnings"]


def test_hitl_empty_location_asks_then_exits_unsupported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        llm,
        "structured",
        _fake_structured_factory(
            [
                ClarifyDecision(
                    needs_clarification=False,
                    questions=[],
                    role="Data Analyst",
                    location="",
                    country_code="unsupported",
                    seniority=None,
                    assumptions=[],
                ),
                ClarifyDecision(
                    needs_clarification=True,
                    questions=["Which city and country should we search?"],
                    role="Data Analyst",
                    location="",
                    country_code="unsupported",
                    seniority=None,
                    assumptions=[],
                ),
                ClarifyDecision(
                    needs_clarification=False,
                    questions=[],
                    role="Data Analyst",
                    location="",
                    country_code="unsupported",
                    seniority=None,
                    assumptions=["No valid location supplied after 2 rounds."],
                ),
            ]
        ),
    )
    answers = iter([["???"], ["???"]])
    result = cli.run_cli("Data Analyst", "", auto_approve=True, input_fn=lambda _p: next(answers))
    assert result["clarify_rounds"] == 2
    assert result["decision"]["country_code"] == "unsupported"
    assert "not in an Adzuna-supported country" in result["brief_markdown"]


def test_llm_factory_builds_structured_and_tool_llms(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "GROQ_API_KEY", "dummy-groq-key")

    fast_model = llm.chat("openai/gpt-oss-20b")
    qwen_model = llm.chat("qwen/qwen3.8-27b")
    assert fast_model.reasoning_effort == "low"
    assert qwen_model.reasoning_effort is None

    structured_runnable = llm.structured(ClarifyDecision, "openai/gpt-oss-20b", "openai/gpt-oss-120b")
    assert hasattr(structured_runnable, "fallbacks")
    assert len(structured_runnable.fallbacks) == 1

    bound = llm.tool_llm()
    assert bound is not None

