"""Deterministic job-market analytics computed in Python."""

from __future__ import annotations

import re
from typing import Any


def _norm_key_text(value: Any) -> str:
    text = str(value or "").casefold()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def dedupe(postings: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int, int]:
    """Deduplicate postings by id first, then by normalised (title, company, location).

    Returns (deduped_postings, duplicates_removed, reposts).
    """
    deduped: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_keys: set[tuple[str, str, str]] = set()
    duplicates_removed = 0
    reposts = 0

    for posting in postings:
        pid = str(posting.get("id") or "").strip()
        if pid and pid in seen_ids:
            duplicates_removed += 1
            continue

        key = (
            _norm_key_text(posting.get("title")),
            _norm_key_text(posting.get("company")),
            _norm_key_text(posting.get("location")),
        )
        if key[0] and key in seen_keys:
            duplicates_removed += 1
            reposts += 1
            if pid:
                seen_ids.add(pid)
            continue

        if pid:
            seen_ids.add(pid)
        if key[0]:
            seen_keys.add(key)
        deduped.append(posting)

    return deduped, duplicates_removed, reposts
