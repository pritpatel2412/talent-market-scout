"""Unit tests for deterministic job-market analytics."""

from __future__ import annotations

from scout.analytics import dedupe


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
