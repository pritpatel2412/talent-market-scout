"""Deterministic job-market analytics computed in Python."""

from __future__ import annotations

import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from scout import config
from scout.schemas import SalaryBand

_HOURLY_RE = re.compile(
    r"(?:\bper\s*hour\b|/hr\b|\ban\s*hour\b|\bhourly\s*(?:rate|pay|wage)\b|\bp\.?h\.?\b)",
    re.IGNORECASE,
)
_DAILY_RE = re.compile(
    r"(?:\bper\s*day\b|/day\b|\ba\s*day\b|\b(?:day|daily)\s*(?:rate|pay)\b|\bp\.?d\.?\b)",
    re.IGNORECASE,
)
_MONTHLY_RE = re.compile(
    r"(?:\bper\s*month\b|/mo(?:nth)?\b|\ba\s*month\b|\bmonthly\s*(?:salary|pay|stipend|rate)\b|\bp\.?m\.?\b)",
    re.IGNORECASE,
)
_LPA_RE = re.compile(r"(?:\blpa\b|\blakhs?\s*(?:per\s*annum|p\.?a\.?)\b|\blacs?\s*(?:per\s*annum|p\.?a\.?)\b)", re.IGNORECASE)
_ANNUAL_RE = re.compile(r"(?:\bper\s*year\b|/yr\b|\bper\s*annum\b|\bp\.?a\.?\b|\bannually\b|\byearly\b)", re.IGNORECASE)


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


def _parse_created_dt(raw: Any) -> datetime | None:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def demand(
    relevant: list[dict[str, Any]],
    total_matches: int,
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Compute deterministic demand metrics over screened relevant postings."""
    ref_now = now if now is not None else datetime.now(timezone.utc)
    ages: list[float] = []
    employers: Counter[str] = Counter()

    for posting in relevant:
        dt = _parse_created_dt(posting.get("created"))
        if dt is not None:
            ages.append(max(0.0, (ref_now - dt).total_seconds() / 86_400.0))

        company = str(posting.get("company") or "").strip()
        if company:
            employers[company] += 1

    n_ages = len(ages)
    share_7d = round(sum(1 for a in ages if a <= config.OUTLOOK_RECENT_DAYS) / n_ages, 4) if n_ages else 0.0
    share_30d = round(sum(1 for a in ages if a <= config.OUTLOOK_OLD_DAYS) / n_ages, 4) if n_ages else 0.0
    share_older_30d = round(sum(1 for a in ages if a > config.OUTLOOK_OLD_DAYS) / n_ages, 4) if n_ages else 0.0
    median_age_days = round(statistics.median(ages), 1) if n_ages else None

    top_employers = [
        {"name": name, "count": count}
        for name, count in sorted(employers.items(), key=lambda kv: (-kv[1], kv[0].casefold()))[
            : config.TOP_EMPLOYERS_LIMIT
        ]
    ]

    return {
        "relevant_count": len(relevant),
        "total_matches": int(total_matches or 0),
        "share_7d": share_7d,
        "share_30d": share_30d,
        "share_older_30d": share_older_30d,
        "median_age_days": median_age_days,
        "top_employers": top_employers,
        "employer_note": "Top employers may include staffing agencies or aggregators.",
    }


def _to_pos_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if num > 0.0 else None


def _annualise_salary(raw_val: float, text: str, currency: str) -> tuple[float, str, bool]:
    """Convert raw salary midpoint to annual pay using text hints first, then magnitude."""
    if _LPA_RE.search(text):
        # Some feeds store 10 LPA as 10 while others pre-expand it to 1_000_000.
        if raw_val < 500.0:
            return raw_val * 100_000.0, "lpa", True
        return raw_val, "annual", False
    if _HOURLY_RE.search(text):
        return raw_val * config.HOURS_PER_YEAR, "hourly", True
    if _DAILY_RE.search(text):
        return raw_val * config.WORKDAYS_PER_YEAR, "daily", True
    if _MONTHLY_RE.search(text):
        return raw_val * config.MONTHS_PER_YEAR, "monthly", True
    if _ANNUAL_RE.search(text):
        return raw_val, "annual", False

    hourly_max, daily_max, monthly_max = config.SALARY_PERIOD_THRESHOLDS.get(
        currency, config.SALARY_PERIOD_THRESHOLDS["USD"]
    )
    if raw_val < hourly_max:
        return raw_val * config.HOURS_PER_YEAR, "hourly_heuristic", True
    if raw_val < daily_max:
        return raw_val * config.WORKDAYS_PER_YEAR, "daily_heuristic", True
    if raw_val < monthly_max:
        return raw_val * config.MONTHS_PER_YEAR, "monthly_heuristic", True
    return raw_val, "annual", False


def salary(
    relevant: list[dict[str, Any]],
    country_code: str,
    target_currency: str | None = None,
) -> dict[str, Any]:
    """Compute annualised compensation statistics in one currency, excluding predicted pay."""
    local_currency = config.COUNTRY_CURRENCY.get(country_code.strip().lower(), "USD")
    req_currency = target_currency.strip().upper() if target_currency else ""

    annual_values: list[float] = []
    outliers_dropped = 0
    annualised_count = 0
    period_counts: dict[str, int] = {}
    used_heuristic = False

    floor, ceiling = config.SALARY_BOUNDS.get(local_currency, config.SALARY_BOUNDS["USD"])

    for posting in relevant:
        if str(posting.get("salary_is_predicted", "0")).strip() != "0":
            continue
        smin = _to_pos_float(posting.get("salary_min"))
        smax = _to_pos_float(posting.get("salary_max"))
        if smin is None and smax is None:
            continue

        midpoint = (smin + smax) / 2.0 if (smin is not None and smax is not None) else (smin or smax or 0.0)
        text = f"{posting.get('title') or ''} {posting.get('description') or ''}"
        annual, period_kind, was_annualised = _annualise_salary(midpoint, text, local_currency)

        if annual < floor or annual > ceiling:
            outliers_dropped += 1
            continue

        annual_values.append(annual)
        period_counts[period_kind] = period_counts.get(period_kind, 0) + 1
        if was_annualised:
            annualised_count += 1
        if period_kind.endswith("_heuristic"):
            used_heuristic = True

    assumptions: list[str] = []
    warnings: list[str] = []

    if annualised_count > 0:
        assumptions.append(
            f"Annualised {annualised_count} non-annual salary disclosures "
            f"({config.HOURS_PER_YEAR}h/yr, {config.WORKDAYS_PER_YEAR}d/yr, {config.MONTHS_PER_YEAR}m/yr)."
        )
    if used_heuristic:
        h_max, d_max, m_max = config.SALARY_PERIOD_THRESHOLDS.get(
            local_currency, config.SALARY_PERIOD_THRESHOLDS["USD"]
        )
        assumptions.append(
            f"Magnitude pay-period heuristic applied for {local_currency} "
            f"(<{h_max:g} hourly, <{d_max:g} daily, <{m_max:g} monthly)."
        )

    output_currency = local_currency
    fx_rate: float | None = None
    fx_date: str | None = None

    if req_currency and req_currency != local_currency:
        if req_currency in config.FX_PER_USD and local_currency in config.FX_PER_USD:
            rate = config.FX_PER_USD[req_currency] / config.FX_PER_USD[local_currency]
            annual_values = [round(v * rate, 2) for v in annual_values]
            output_currency = req_currency
            fx_rate = round(rate, 6)
            fx_date = config.FX_DATE
            assumptions.append(
                f"Converted {local_currency} salaries to {output_currency} via static FX rate "
                f"{fx_rate} (dated {config.FX_DATE})."
            )
        else:
            warnings.append(
                f"Unknown target currency '{req_currency}'; kept compensation in {local_currency}."
            )

    n = len(annual_values)
    disclosure_share = round(n / len(relevant), 4) if relevant else 0.0

    if n == 0:
        band = None
        note = "not enough disclosed pay"
    elif n < 4:
        med = round(statistics.median(annual_values), 2)
        band = SalaryBand(
            currency=output_currency,
            period="year",
            p25=None,
            median=med,
            p75=None,
        ).model_dump()
        note = f"median only (n={n} disclosed; quartiles require n>=4)"
    else:
        q1, q2, q3 = statistics.quantiles(annual_values, n=4, method="inclusive")
        band = SalaryBand(
            currency=output_currency,
            period="year",
            p25=round(q1, 2),
            median=round(q2, 2),
            p75=round(q3, 2),
        ).model_dump()
        note = "ok"

    return {
        "band": band,
        "currency": output_currency,
        "local_currency": local_currency,
        "n_disclosed": n,
        "disclosure_share": disclosure_share,
        "outliers_dropped": outliers_dropped,
        "annualised_count": annualised_count,
        "period_counts": period_counts,
        "fx_rate": fx_rate,
        "fx_date": fx_date,
        "note": note,
        "assumptions": assumptions,
        "warnings": warnings,
    }
