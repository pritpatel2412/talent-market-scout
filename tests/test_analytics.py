"""Unit tests for deterministic job-market analytics."""

from __future__ import annotations

import statistics
from datetime import datetime, timezone

import pytest

from scout import config
from scout.analytics import dedupe, demand, salary


def test_dedupe_by_id_and_repost_tuple() -> None:
    postings = [
        {"id": "1", "title": "Data Analyst", "company": "Acme Corp.", "location": "Bangalore"},
        # Exact same ID -> duplicate only, not a repost
        {"id": "1", "title": "Data Analyst", "company": "Acme Corp.", "location": "Bangalore"},
        # Different ID, normalised same (title, company, location) -> duplicate AND repost
        {"id": "2", "title": "data  analyst", "company": "Acme Corp", "location": "bangalore"},
        # Different company -> keep
        {"id": "3", "title": "Data Analyst", "company": "Beta Ltd", "location": "Bangalore"},
        # Blank ID, same normalised tuple -> duplicate AND repost
        {"id": "", "title": "Data Analyst", "company": "Beta Ltd", "location": "Bangalore"},
    ]

    deduped, duplicates_removed, reposts = dedupe(postings)
    assert [p["id"] for p in deduped] == ["1", "3"]
    assert duplicates_removed == 3
    assert reposts == 2


def test_demand_counts_recency_and_top_employers() -> None:
    ref_now = datetime(2026, 12, 12, 0, 0, tzinfo=timezone.utc)
    relevant = [
        {"company": "Acme", "created": "2026-12-10T00:00:00Z"},  # 2d
        {"company": "Acme", "created": "2026-12-06T00:00:00Z"},  # 6d
        {"company": "Beta", "created": "2026-11-22T00:00:00Z"},  # 20d
        {"company": "Gamma", "created": "2026-10-28T00:00:00Z"},  # 45d
        {"company": "", "created": "2026-12-01T00:00:00Z"},  # 11d, blank company skipped
        {"company": "Delta", "created": "2026-12-11T00:00:00Z"},  # 1d
        {"company": "Epsilon", "created": "2026-12-09T00:00:00Z"},  # 3d
        {"company": "Zeta", "created": "2026-12-08T00:00:00Z"},  # 4d
    ]

    stats = demand(relevant, total_matches=293, now=ref_now)
    assert stats["relevant_count"] == 8
    assert stats["total_matches"] == 293
    assert stats["share_7d"] == round(5 / 8, 4)
    assert stats["share_30d"] == round(7 / 8, 4)
    assert stats["share_older_30d"] == round(1 / 8, 4)
    assert stats["median_age_days"] == 5.0
    assert len(stats["top_employers"]) == 5
    assert stats["top_employers"][0] == {"name": "Acme", "count": 2}
    assert all(emp["name"] != "" for emp in stats["top_employers"])


def test_demand_empty_postings() -> None:
    stats = demand([], total_matches=0)
    assert stats["relevant_count"] == 0
    assert stats["total_matches"] == 0
    assert stats["median_age_days"] is None
    assert stats["top_employers"] == []


def test_salary_hourly_monthly_and_daily_annualisation() -> None:
    postings = [
        {
            "title": "Data Analyst",
            "description": "Contract role at $50 per hour.",
            "salary_min": 45,
            "salary_max": 55,
            "salary_is_predicted": "0",
        },  # midpoint 50 * 2080 = 104_000
        {
            "title": "Data Analyst",
            "description": "Pays /hr competitive rate.",
            "salary_min": 40,
            "salary_max": None,
            "salary_is_predicted": "0",
        },  # 40 * 2080 = 83_200
        {
            "title": "Data Analyst",
            "description": "Salary paid per month.",
            "salary_min": 8000,
            "salary_max": 10000,
            "salary_is_predicted": "0",
        },  # 9000 * 12 = 108_000
        {
            "title": "Data Analyst",
            "description": "Contract compensation without period text.",
            "salary_min": 400,
            "salary_max": 500,
            "salary_is_predicted": "0",
        },  # 450 * 260 = 117_000 (heuristic)
        {
            "title": "Data Analyst",
            "description": "Lead daily standups and monthly reporting.",
            "salary_min": 100000,
            "salary_max": 120000,
            "salary_is_predicted": "0",
        },  # annual 110_000 (not fooled by 'daily standups' / 'monthly reporting')
    ]

    res = salary(postings, "us")
    expected_vals = [104_000.0, 83_200.0, 108_000.0, 117_000.0, 110_000.0]
    q1, q2, q3 = statistics.quantiles(expected_vals, n=4, method="inclusive")
    assert res["n_disclosed"] == 5
    assert res["disclosure_share"] == 1.0
    assert res["annualised_count"] == 4
    assert res["band"] == {
        "currency": "USD",
        "period": "year",
        "p25": round(q1, 2),
        "median": round(q2, 2),
        "p75": round(q3, 2),
    }
    assert any("Annualised 4" in a for a in res["assumptions"])
    assert any("heuristic" in a for a in res["assumptions"])


def test_salary_lpa_india_raw_and_preexpanded() -> None:
    postings = [
        {
            "title": "Data Analyst",
            "description": "CTC 10-14 LPA in Bangalore.",
            "salary_min": 10,
            "salary_max": 14,
            "salary_is_predicted": "0",
        },  # 12 * 100_000 = 1_200_000
        {
            "title": "Senior Data Analyst",
            "description": "Package up to 10 LPA.",
            "salary_min": 1_000_000,
            "salary_max": 1_000_000,
            "salary_is_predicted": "0",
        },  # already 1_000_000 INR
    ]
    res = salary(postings, "in")
    assert res["currency"] == "INR"
    assert res["n_disclosed"] == 2
    assert res["outliers_dropped"] == 0
    assert res["band"] == {
        "currency": "INR",
        "period": "year",
        "p25": None,
        "median": 1_100_000.0,
        "p75": None,
    }


def test_salary_excludes_predicted_and_handles_n0_n2_and_outliers() -> None:
    # Predicted excluded + n=0
    predicted_only = [
        {"title": "DA", "description": "", "salary_min": 90000, "salary_max": 110000, "salary_is_predicted": "1"},
        {"title": "DA", "description": "", "salary_min": None, "salary_max": None, "salary_is_predicted": "0"},
    ]
    res0 = salary(predicted_only, "us")
    assert res0["n_disclosed"] == 0
    assert res0["disclosure_share"] == 0.0
    assert res0["band"] is None
    assert res0["note"] == "not enough disclosed pay"

    # n=2 valid + 1 predicted + 1 low outlier + 1 high outlier -> median only, p25/p75 None
    mixed = [
        {"title": "DA", "description": "", "salary_min": 80000, "salary_max": 100000, "salary_is_predicted": "0"},  # 90k
        {"title": "DA", "description": "", "salary_min": 100000, "salary_max": 120000, "salary_is_predicted": "0"},  # 110k
        {"title": "DA", "description": "", "salary_min": 200000, "salary_max": 220000, "salary_is_predicted": "1"},  # predicted
        {"title": "DA", "description": "per year", "salary_min": 5000, "salary_max": 5000, "salary_is_predicted": "0"},  # below USD floor 15k
        {"title": "DA", "description": "per year", "salary_min": 2_000_000, "salary_max": 2_000_000, "salary_is_predicted": "0"},  # above USD ceiling 800k
    ]
    res2 = salary(mixed, "us")
    assert res2["n_disclosed"] == 2
    assert res2["outliers_dropped"] == 2
    assert res2["disclosure_share"] == round(2 / 5, 4)
    assert res2["band"] == {
        "currency": "USD",
        "period": "year",
        "p25": None,
        "median": 100_000.0,
        "p75": None,
    }


def test_salary_fx_conversion_and_unknown_currency_warning() -> None:
    postings = [
        {"title": "DA", "description": "", "salary_min": 848_000, "salary_max": 848_000, "salary_is_predicted": "0"},
        {"title": "DA", "description": "", "salary_min": 1_696_000, "salary_max": 1_696_000, "salary_is_predicted": "0"},
    ]
    converted = salary(postings, "in", target_currency="USD")
    assert converted["currency"] == "USD"
    assert converted["fx_date"] == config.FX_DATE
    assert converted["fx_rate"] == round(1.0 / config.FX_PER_USD["INR"], 6)
    assert converted["band"]["median"] == pytest.approx(15_000.0, rel=1e-4)
    assert any("static FX rate" in a for a in converted["assumptions"])

    unknown = salary(postings, "in", target_currency="XYZ")
    assert unknown["currency"] == "INR"
    assert unknown["warnings"]
    assert "Unknown target currency 'XYZ'" in unknown["warnings"][0]
