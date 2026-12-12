"""Adzuna Jobs API client with disk cache, throttling, retries, and graceful fallback."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable

import httpx
from langchain_core.tools import tool

from scout import config

logger = logging.getLogger(__name__)
# Prevent httpx/httpcore from logging query strings containing app_id/app_key.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

_last_call_ts: float = 0.0
_api_calls_used: int = 0


def reset_run_state() -> None:
    """Reset per-run Adzuna API call counter and throttle timestamp."""
    global _api_calls_used, _last_call_ts
    _api_calls_used = 0
    _last_call_ts = 0.0


def get_api_calls_used() -> int:
    """Return how many Adzuna HTTP requests have been issued in the current run."""
    return _api_calls_used


def _cache_key(params_no_keys: dict[str, Any]) -> str:
    canonical = json.dumps(params_no_keys, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _read_cache(cache_file: Path, ttl_s: int, wall_time_fn: Callable[[], float]) -> tuple[int, list[dict[str, Any]]] | None:
    if not cache_file.exists():
        return None
    try:
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
        cached_at = float(payload["cached_at"])
        if wall_time_fn() - cached_at >= ttl_s:
            return None
        count = int(payload.get("count", 0))
        results = payload.get("results", [])
        if isinstance(results, list):
            return count, results
    except (OSError, ValueError, KeyError, TypeError):
        logger.debug("Ignoring invalid cache entry: %s", cache_file.name)
    return None


def _write_cache(cache_file: Path, count: int, results: list[dict[str, Any]], wall_time_fn: Callable[[], float]) -> None:
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        payload = {"cached_at": wall_time_fn(), "count": count, "results": results}
        cache_file.write_text(json.dumps(payload), encoding="utf-8")
    except OSError as exc:
        logger.warning("Failed to write Adzuna cache file %s: %s", cache_file.name, exc)


def _normalise_posting(raw: dict[str, Any]) -> dict[str, Any]:
    company = raw.get("company")
    location = raw.get("location")
    return {
        "id": str(raw.get("id", "")),
        "title": str(raw.get("title", "")).strip(),
        "description": str(raw.get("description", "")).strip(),
        "created": str(raw.get("created", "")),
        "company": str(company.get("display_name", "") if isinstance(company, dict) else "").strip(),
        "location": str(location.get("display_name", "") if isinstance(location, dict) else "").strip(),
        "salary_min": raw.get("salary_min"),
        "salary_max": raw.get("salary_max"),
        "salary_is_predicted": str(raw.get("salary_is_predicted", "0")),
        "redirect_url": str(raw.get("redirect_url", "")),
    }


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    text = header_value.strip()
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(text)
        return max(0.0, dt.timestamp() - time.time())
    except (TypeError, ValueError):
        return None


def _throttle(sleep_fn: Callable[[float], None], now_fn: Callable[[], float]) -> None:
    global _last_call_ts
    if _last_call_ts > 0.0:
        elapsed = now_fn() - _last_call_ts
        wait_s = config.ADZUNA_MIN_INTERVAL_S - elapsed
        if wait_s > 0.0:
            sleep_fn(wait_s)


def _fetch_page(
    client: httpx.Client,
    country: str,
    page: int,
    params_no_keys: dict[str, Any],
    sleep_fn: Callable[[float], None],
    now_fn: Callable[[], float],
) -> tuple[int, list[dict[str, Any]], str | None, bool]:
    """Fetch one Adzuna page with retries. Returns (count, results, error_note, stop_run)."""
    global _last_call_ts, _api_calls_used

    url = f"{config.ADZUNA_BASE_URL}/{country}/search/{page}"
    request_params: dict[str, Any] = {
        "app_id": config.ADZUNA_APP_ID,
        "app_key": config.ADZUNA_APP_KEY,
        "what": params_no_keys["what"],
        "where": params_no_keys["where"],
        "results_per_page": params_no_keys["results_per_page"],
        "max_days_old": params_no_keys["max_days_old"],
        "sort_by": params_no_keys["sort_by"],
        "content-type": "application/json",
    }
    if "distance" in params_no_keys:
        request_params["distance"] = params_no_keys["distance"]

    delays = config.ADZUNA_RETRY_DELAYS
    last_error = ""

    for attempt in range(len(delays) + 1):
        if _api_calls_used >= config.MAX_API_CALLS:
            return 0, [], f"Adzuna API call budget ({config.MAX_API_CALLS}) reached; partial results returned.", True

        _throttle(sleep_fn, now_fn)
        _api_calls_used += 1
        _last_call_ts = now_fn()

        try:
            response = client.get(url, params=request_params)
        except httpx.TimeoutException:
            last_error = f"Adzuna request timed out ({country} page {page})."
            logger.warning("%s attempt=%d", last_error, attempt + 1)
        except httpx.HTTPError as exc:
            # Never log str(exc), which can contain the query string with app_key.
            last_error = f"Adzuna network error ({type(exc).__name__}) on {country} page {page}."
            logger.warning("%s attempt=%d", last_error, attempt + 1)
        else:
            status = response.status_code
            if status == 200:
                try:
                    data = response.json()
                    count = int(data.get("count", 0))
                    raw_results = data.get("results", [])
                    results = [_normalise_posting(item) for item in raw_results if isinstance(item, dict)]
                    return count, results, None, False
                except (ValueError, TypeError):
                    return 0, [], f"Adzuna returned invalid JSON ({country} page {page}).", True

            if status in (401, 403):
                msg = f"Adzuna authentication failed (HTTP {status}); check ADZUNA_APP_ID and ADZUNA_APP_KEY."
                logger.error(msg)
                return 0, [], msg, True

            if status == 429 or status >= 500:
                last_error = f"Adzuna HTTP {status} ({country} page {page})."
                logger.warning("%s attempt=%d", last_error, attempt + 1)
                if attempt < len(delays):
                    retry_after = _parse_retry_after(response.headers.get("Retry-After"))
                    delay = max(delays[attempt], retry_after) if retry_after is not None else delays[attempt]
                    sleep_fn(delay)
                    continue
                return 0, [], f"{last_error} Retries exhausted.", True

            msg = f"Adzuna HTTP {status} ({country} page {page})."
            logger.warning(msg)
            return 0, [], msg, True

        if attempt < len(delays):
            sleep_fn(delays[attempt])

    return 0, [], f"{last_error} Retries exhausted.", True


def search(
    country: str,
    what: str,
    where: str,
    max_days_old: int = config.ADZUNA_DEFAULT_MAX_DAYS_OLD,
    pages: int = 2,
    distance: int | None = None,
    *,
    transport: httpx.BaseTransport | None = None,
    cache_dir: Path | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    now_fn: Callable[[], float] = time.monotonic,
    wall_time_fn: Callable[[], float] = time.time,
) -> tuple[list[dict[str, Any]], int, str]:
    """Search Adzuna job postings. Never raises; returns (postings, total_count, note)."""
    country_norm = country.strip().lower()
    what_norm = what.strip()
    where_norm = where.strip()

    if country_norm not in config.SUPPORTED_COUNTRIES:
        return [], 0, f"Unsupported Adzuna country: {country_norm or '(empty)'}."
    if not where_norm:
        return [], 0, "Location (where) cannot be empty."
    if not what_norm:
        return [], 0, "Job query (what) cannot be empty."
    if not config.ADZUNA_APP_ID or not config.ADZUNA_APP_KEY:
        return [], 0, "Missing ADZUNA_APP_ID or ADZUNA_APP_KEY."

    clamped_days = max(1, min(int(max_days_old), config.ADZUNA_BROADEN_MAX_DAYS_OLD))
    clamped_pages = max(1, min(int(pages), config.ADZUNA_MAX_PAGES))
    active_cache_dir = cache_dir if cache_dir is not None else config.CACHE_DIR

    collected: list[dict[str, Any]] = []
    total_count = 0
    notes: list[str] = []
    cache_hits = 0

    client_kwargs: dict[str, Any] = {"timeout": config.ADZUNA_TIMEOUT_S}
    if transport is not None:
        client_kwargs["transport"] = transport

    with httpx.Client(**client_kwargs) as client:
        for page in range(1, clamped_pages + 1):
            params_no_keys: dict[str, Any] = {
                "country": country_norm,
                "page": page,
                "what": what_norm,
                "where": where_norm,
                "results_per_page": config.ADZUNA_RESULTS_PER_PAGE,
                "max_days_old": clamped_days,
                "sort_by": "date",
            }
            if distance is not None and distance > 0:
                params_no_keys["distance"] = int(distance)

            cache_file = active_cache_dir / f"{_cache_key(params_no_keys)}.json"
            cached = _read_cache(cache_file, config.CACHE_TTL_S, wall_time_fn)
            if cached is not None:
                page_count, page_results = cached
                cache_hits += 1
            else:
                page_count, page_results, err_note, stop_run = _fetch_page(
                    client,
                    country_norm,
                    page,
                    params_no_keys,
                    sleep_fn,
                    now_fn,
                )
                if err_note:
                    notes.append(err_note)
                if stop_run:
                    break
                _write_cache(cache_file, page_count, page_results, wall_time_fn)

            if page == 1:
                total_count = page_count
            collected.extend(page_results)

            if len(page_results) < config.ADZUNA_RESULTS_PER_PAGE or (total_count and len(collected) >= total_count):
                break

    if cache_hits:
        notes.append(f"cache hits: {cache_hits}")
    note = "; ".join(notes) if notes else "live"
    return collected, total_count, note


@tool(response_format="content_and_artifact")
def search_jobs(
    what: str,
    where: str,
    country: str,
    max_days_old: int = config.ADZUNA_DEFAULT_MAX_DAYS_OLD,
    pages: int = 2,
    distance: int | None = None,
) -> tuple[str, dict[str, Any]]:
    """Search real job postings. what: job title keywords only. where: city or region."""
    postings, total, note = search(
        country=country,
        what=what,
        where=where,
        max_days_old=min(max_days_old, config.ADZUNA_BROADEN_MAX_DAYS_OLD),
        pages=min(pages, config.ADZUNA_MAX_PAGES),
        distance=distance,
    )
    summary = f"{len(postings)} postings, {total} total matches. {note}"
    if len(summary) >= 200:
        summary = summary[:196] + "..."
    return summary, {"postings": postings, "total": total, "note": note}
