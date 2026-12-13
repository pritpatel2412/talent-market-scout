"""Deterministic job-market analytics computed in Python."""

from __future__ import annotations

import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from scout import config
from scout.schemas import Insight, Outlook, SalaryBand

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


def normalise_skill(raw: str) -> str:
    """Normalise a raw skill string using casefolding, punctuation stripping, and SKILL_ALIASES."""
    cleaned = re.sub(r"\s+", " ", str(raw or "")).strip()
    if not cleaned:
        return ""
    lower = cleaned.casefold()
    compact = re.sub(r"[\s._-]+", "", lower)
    alnum = re.sub(r"[^\w\s]", "", lower).replace(" ", "")

    for key in (lower, compact, alnum):
        if key in config.SKILL_ALIASES:
            return config.SKILL_ALIASES[key]
    return cleaned


def skills(
    batch_results: list[dict[str, Any]],
    postings_analysed: int | None = None,
) -> dict[str, Any]:
    """Count each canonical skill at most once per posting and keep top 10."""
    n_analysed = len(batch_results) if postings_analysed is None else int(postings_analysed)
    counts: Counter[str] = Counter()
    display_names: dict[str, str] = {}

    for item in batch_results:
        per_posting: set[str] = set()
        for raw_skill in item.get("skills") or []:
            canon = normalise_skill(str(raw_skill))
            if not canon:
                continue
            group_key = canon.casefold()
            if group_key not in display_names or (
                display_names[group_key].islower() and not canon.islower()
            ):
                display_names[group_key] = canon
            per_posting.add(group_key)
        for group_key in per_posting:
            counts[group_key] += 1

    top_skills = [
        {
            "name": display_names[group_key],
            "count": count,
            "share": round(count / n_analysed, 4) if n_analysed > 0 else 0.0,
        }
        for group_key, count in sorted(
            counts.items(),
            key=lambda kv: (-kv[1], display_names[kv[0]].casefold()),
        )[: config.TOP_SKILLS_LIMIT]
    ]

    return {
        "postings_analysed": n_analysed,
        "top_skills": top_skills,
        "unique_skills_found": len(counts),
        "snippet_caveat": "Skills are extracted from 500-char Adzuna snippets and likely under-count posting requirements.",
    }


def _downgrade_confidence(level: str) -> str:
    if level == "High":
        return "Medium"
    if level == "Medium":
        return "Low"
    return "Low"


def confidence(
    n_analysed: int,
    n_disclosed: int,
    disclosure_share: float,
    broadened: bool,
) -> dict[str, str]:
    """Compute deterministic confidence tags for demand, compensation, and skills."""
    if n_analysed >= config.CONF_HIGH_N:
        demand_conf = "High"
    elif n_analysed >= config.CONF_MED_N:
        demand_conf = "Medium"
    else:
        demand_conf = "Low"

    # Skills are capped at Medium because Adzuna descriptions are 500-char snippets.
    skills_conf = "Medium" if demand_conf == "High" else demand_conf

    if n_disclosed >= config.CONF_PAY_HIGH_N and disclosure_share >= config.CONF_PAY_HIGH_SHARE:
        pay_conf = "High"
    elif n_disclosed >= config.CONF_PAY_MED_N:
        pay_conf = "Medium"
    else:
        pay_conf = "Low"

    if broadened:
        demand_conf = _downgrade_confidence(demand_conf)
        skills_conf = _downgrade_confidence(skills_conf)
        pay_conf = _downgrade_confidence(pay_conf)

    return {
        "demand": demand_conf,
        "compensation": pay_conf,
        "skills": skills_conf,
    }


def outlook(
    total_matches: int,
    share_older_30d: float,
    reposts: int,
    postings_count: int,
    role: str,
    relevant_count: int,
) -> dict[str, Any]:
    """Compute demand-side hiring outlook label and score breakdown."""
    if relevant_count <= 0:
        model = Outlook(
            label="Hard to fill",
            reason=(
                "Data is insufficient: 0 relevant postings remained after broaden retries "
                "(demand-side proxy only; no talent-supply data)."
            ),
        )
        return {**model.model_dump(), "score": None, "factors": ["insufficient_data"]}

    score = 0
    factors: list[str] = []

    if total_matches > config.OUTLOOK_TOTAL_HIGH:
        score += 2
        factors.append(f"high total matches ({total_matches} > {config.OUTLOOK_TOTAL_HIGH}): +2")
    elif total_matches >= config.OUTLOOK_TOTAL_MED:
        score += 1
        factors.append(f"moderate total matches ({total_matches} >= {config.OUTLOOK_TOTAL_MED}): +1")

    if share_older_30d >= config.OUTLOOK_OLD_SHARE:
        score += 1
        factors.append(f"aging postings >= 40% older than 30d ({share_older_30d * 100:.0f}%): +1")

    repost_share = (reposts / postings_count) if postings_count > 0 else 0.0
    if repost_share >= config.OUTLOOK_REPOST_SHARE:
        score += 1
        factors.append(f"high repost ratio ({repost_share * 100:.0f}% >= 15%): +1")

    senior_pattern = r"\b(?:" + "|".join(re.escape(k) for k in config.SENIORITY_KEYWORDS) + r")\b"
    if re.search(senior_pattern, role or "", re.IGNORECASE):
        score += 1
        factors.append("senior/lead/principal role seniority: +1")

    if score >= config.OUTLOOK_HARD_SCORE:
        label = "Hard to fill"
    elif score >= config.OUTLOOK_COMP_SCORE:
        label = "Competitive"
    else:
        label = "Favourable"

    factor_text = "; ".join(factors) if factors else "low volume, fresh postings, low reposts"
    reason = f"Demand-side proxy score {score}: {factor_text} (no talent-supply data)."
    model = Outlook(label=label, reason=reason)
    return {**model.model_dump(), "score": score, "factors": factors}


def _collect_urls(postings: list[dict[str, Any]]) -> list[str]:
    urls: list[str] = []
    seen: set[str] = set()
    for p in postings:
        url = str(p.get("redirect_url") or "").strip()
        if url and url not in seen:
            seen.add(url)
            urls.append(url)
            if len(urls) >= config.MAX_EVIDENCE_URLS:
                break
    return urls


def build_insights(
    demand_stats: dict[str, Any],
    salary_stats: dict[str, Any],
    skills_stats: dict[str, Any],
    conf: dict[str, str],
    relevant: list[dict[str, Any]],
    batch_results: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Build deterministic Insight records with up to 5 evidence redirect_urls each."""
    rel_count = int(demand_stats.get("relevant_count", 0))
    total_matches = int(demand_stats.get("total_matches", 0))
    share_30d = float(demand_stats.get("share_30d", 0.0))
    median_age = demand_stats.get("median_age_days")

    if rel_count == 0:
        demand_finding = (
            f"0 relevant postings found after broaden retries (Adzuna reported {total_matches} raw matches)."
        )
    else:
        age_part = f"median age {median_age} days" if median_age is not None else "posting ages unavailable"
        demand_finding = (
            f"{rel_count} relevant postings screened (from {total_matches} Adzuna query matches); "
            f"{share_30d * 100:.0f}% posted within 30 days ({age_part})."
        )
    demand_urls = _collect_urls(relevant)

    n_disclosed = int(salary_stats.get("n_disclosed", 0))
    disclosure_share = float(salary_stats.get("disclosure_share", 0.0))
    band = salary_stats.get("band")
    if not band:
        pay_finding = (
            f"Not enough disclosed pay data ({n_disclosed} of {rel_count} relevant postings disclosed "
            "non-predicted salary; predicted pay excluded)."
        )
    elif band.get("p25") is None:
        pay_finding = (
            f"Median disclosed annual pay is {band['median']:,.0f} {band['currency']}/year across "
            f"{n_disclosed} postings ({disclosure_share * 100:.0f}% disclosure; quartiles require >=4 disclosures)."
        )
    else:
        pay_finding = (
            f"Disclosed annual pay spans {band['p25']:,.0f}-{band['p75']:,.0f} {band['currency']}/year "
            f"(median {band['median']:,.0f}) across {n_disclosed} postings "
            f"({disclosure_share * 100:.0f}% disclosure; predicted pay excluded)."
        )
    disclosed_postings = [
        p
        for p in relevant
        if str(p.get("salary_is_predicted", "0")).strip() == "0"
        and (_to_pos_float(p.get("salary_min")) is not None or _to_pos_float(p.get("salary_max")) is not None)
    ]
    pay_urls = _collect_urls(disclosed_postings)

    n_analysed = int(skills_stats.get("postings_analysed", 0))
    top_skills = list(skills_stats.get("top_skills") or [])
    if not top_skills:
        skills_finding = (
            f"No explicit skills extracted across {n_analysed} analysed postings (500-char snippets)."
        )
    else:
        top_str = ", ".join(
            f"{s['name']} ({s['count']}/{n_analysed}, {s['share'] * 100:.0f}%)"
            for s in top_skills[:5]
        )
        skills_finding = (
            f"Top requested skills across {n_analysed} analysed postings (500-char snippets): {top_str}."
        )

    matched_ids = {
        str(item.get("posting_id") or "")
        for item in (batch_results or [])
        if item.get("skills")
    }
    skill_postings = [p for p in relevant if str(p.get("id") or "") in matched_ids] or relevant
    skill_urls = _collect_urls(skill_postings)

    return [
        Insight(
            dimension="demand",
            finding=demand_finding,
            confidence=conf["demand"],
            n_postings=n_analysed if n_analysed > 0 else rel_count,
            evidence_urls=demand_urls,
        ).model_dump(),
        Insight(
            dimension="compensation",
            finding=pay_finding,
            confidence=conf["compensation"],
            n_postings=n_disclosed,
            evidence_urls=pay_urls,
        ).model_dump(),
        Insight(
            dimension="skills",
            finding=skills_finding,
            confidence=conf["skills"],
            n_postings=n_analysed,
            evidence_urls=skill_urls,
        ).model_dump(),
    ]


_NUM_TOKEN_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _normalise_num_token(token: str) -> str:
    cleaned = token.replace(",", "")
    if "." in cleaned:
        cleaned = cleaned.rstrip("0").rstrip(".")
    return cleaned


def number_guard(llm_text: str, facts: str) -> tuple[bool, list[str]]:
    """Verify every numeric token in LLM prose appears in the facts string."""
    allowed = {_normalise_num_token(tok) for tok in _NUM_TOKEN_RE.findall(facts or "")}
    bad = [tok for tok in _NUM_TOKEN_RE.findall(llm_text or "") if _normalise_num_token(tok) not in allowed]
    return len(bad) == 0, bad
