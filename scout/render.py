"""Structured brief assembly, Python fallback templates, and Markdown rendering."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from typing import Any

from scout.schemas import (
    BriefNarrative,
    Insight,
    MarketBrief,
    Outlook,
    Recommendations,
    RunNotes,
    SalaryBand,
)
from scout.state import ScoutState

ADZUNA_ATTRIBUTION = "Jobs by Adzuna (https://www.adzuna.com)"


def _fmt_num(value: float | None) -> str:
    if value is None:
        return "N/A"
    if abs(value - round(value)) < 1e-6:
        return f"{round(value):,}"
    return f"{value:,.2f}"


def common_titles(relevant: list[dict[str, Any]], fallback_role: str) -> list[str]:
    """Return up to 5 most frequent real posting titles, or [fallback_role] if empty."""
    counts: Counter[str] = Counter()
    display: dict[str, str] = {}
    for posting in relevant:
        raw = str(posting.get("title") or "").strip()
        if not raw:
            continue
        key = raw.casefold()
        if key not in display:
            display[key] = raw
        counts[key] += 1
    if not counts:
        return [fallback_role] if fallback_role else ["Target Role"]
    return [
        display[k]
        for k, _ in sorted(counts.items(), key=lambda kv: (-kv[1], display[kv[0]].casefold()))[:5]
    ]


def build_facts_text(
    role: str,
    location: str,
    stats: dict[str, Any],
    titles: list[str],
) -> str:
    """Build deterministic facts string for P5 and number_guard verification."""
    demand = stats.get("demand", {})
    comp = stats.get("compensation", {})
    skills_stats = stats.get("skills", {})
    conf = stats.get("confidence", {})
    outlook = stats.get("outlook", {})

    rel_count = int(demand.get("relevant_count", 0))
    total_matches = int(demand.get("total_matches", 0))
    share_7d_pct = round(float(demand.get("share_7d", 0.0)) * 100.0, 1)
    share_30d_pct = round(float(demand.get("share_30d", 0.0)) * 100.0, 1)
    median_age = demand.get("median_age_days")
    employers = [f"{e['name']} ({e['count']})" for e in demand.get("top_employers", [])]

    band = comp.get("band")
    n_disclosed = int(comp.get("n_disclosed", 0))
    disc_pct = round(float(comp.get("disclosure_share", 0.0)) * 100.0, 1)
    if band:
        if band.get("p25") is not None:
            pay_line = (
                f"Annual pay ({band['currency']}): P25 {_fmt_num(band['p25'])}, "
                f"median {_fmt_num(band['median'])}, P75 {_fmt_num(band['p75'])} "
                f"({n_disclosed} of {rel_count} disclosed, {disc_pct}% disclosure; confidence={conf.get('compensation', 'Low')})."
            )
        else:
            pay_line = (
                f"Annual pay ({band['currency']}): median {_fmt_num(band['median'])} "
                f"({n_disclosed} of {rel_count} disclosed, {disc_pct}% disclosure; quartiles need >=4; confidence={conf.get('compensation', 'Low')})."
            )
    else:
        pay_line = (
            f"Annual pay: not enough disclosed pay ({n_disclosed} of {rel_count} disclosed, "
            f"{disc_pct}% disclosure; confidence={conf.get('compensation', 'Low')})."
        )

    top_skills = [
        f"{s['name']} ({s['count']}/{skills_stats.get('postings_analysed', 0)}, {round(s['share'] * 100.0, 1)}%)"
        for s in skills_stats.get("top_skills", [])[:10]
    ]

    lines = [
        f"Role: {role}",
        f"Location: {location}",
        f"Relevant postings: {rel_count}; Adzuna query matches: {total_matches}; postings analysed: {stats.get('postings_analysed', 0)}.",
        f"Recency: {share_7d_pct}% <= 7 days, {share_30d_pct}% <= 30 days, median age {median_age if median_age is not None else 'N/A'} days (demand confidence={conf.get('demand', 'Low')}).",
        f"Top employers: {', '.join(employers) if employers else 'None listed'}.",
        pay_line,
        f"Top skills (500-char snippets; skills confidence={conf.get('skills', 'Low')}): {', '.join(top_skills) if top_skills else 'None extracted'}.",
        f"Common job titles observed: {', '.join(titles)}.",
        f"Outlook label: {outlook.get('label', 'Competitive')}. Outlook basis: {outlook.get('reason', '')}",
    ]
    return "\n".join(lines)


def fallback_narrative(
    role: str,
    location: str,
    stats: dict[str, Any],
    titles: list[str],
) -> BriefNarrative:
    """Deterministic Python fallback narrative when skipping LLM or replacing invalid numbers."""
    demand = stats.get("demand", {})
    comp = stats.get("compensation", {})
    conf = stats.get("confidence", {})
    outlook = stats.get("outlook", {})

    rel_count = int(demand.get("relevant_count", 0))
    total_matches = int(demand.get("total_matches", 0))
    if rel_count == 0:
        summary = (
            f"Insufficient market data for {role} in {location}: 0 relevant postings were found "
            f"across {total_matches} Adzuna matches after broaden retries. "
            "No compensation band or skill breakdown could be reliably produced from this search."
        )
    else:
        band = comp.get("band")
        if band:
            pay_phrase = (
                f"Disclosed annual pay has a median of {_fmt_num(band['median'])} {band['currency']} "
                f"across {comp.get('n_disclosed', 0)} disclosed postings ({conf.get('compensation', 'Low')} confidence)."
            )
        else:
            pay_phrase = (
                f"Disclosed non-predicted pay was insufficient ({comp.get('n_disclosed', 0)} of {rel_count} postings)."
            )
        summary = (
            f"Screened {rel_count} relevant postings for {role} in {location} "
            f"(from {total_matches} Adzuna matches; {conf.get('demand', 'Low')} demand confidence). "
            f"{pay_phrase} Overall demand-side outlook is {outlook.get('label', 'Competitive')}."
        )

    return BriefNarrative(
        summary=summary,
        suggested_job_title=titles[0] if titles else role,
        outlook_reason=str(outlook.get("reason") or f"Demand-side proxy rated {outlook.get('label', 'Competitive')}."),
    )


def build_market_brief(
    state: ScoutState,
    narrative: BriefNarrative,
    *,
    extra_warnings: list[str] | None = None,
) -> MarketBrief:
    """Assemble the complete validated MarketBrief Pydantic model."""
    decision = state.get("decision", {})
    req = state.get("request", {})
    role = str(decision.get("role") or req.get("role") or "").strip()
    location = str(decision.get("location") or req.get("location") or "").strip()

    stats = dict(state.get("stats", {}))
    demand = dict(stats.get("demand", {}))
    comp = dict(stats.get("compensation", {}))
    skills_stats = dict(stats.get("skills", {}))
    outlook_stats = dict(stats.get("outlook", {}))

    searches_run = list(state.get("searches_run", []))
    postings_fetched = sum(int(s.get("returned") or 0) for s in searches_run)
    relevant_postings = len(state.get("relevant", []))
    postings_analysed = int(stats.get("postings_analysed", 0))

    raw_insights = list(stats.get("insights", []))
    insights = [Insight(**item) for item in raw_insights]

    band_dict = comp.get("band")
    salary_band = SalaryBand(**band_dict) if isinstance(band_dict, dict) else None
    lead_skills = [str(s["name"]) for s in skills_stats.get("top_skills", [])[:5]]

    recommendations = Recommendations(
        job_title=narrative.suggested_job_title.strip() or role,
        salary_band=salary_band,
        lead_skills=lead_skills,
    )
    outlook = Outlook(
        label=outlook_stats.get("label", "Competitive"),
        reason=narrative.outlook_reason.strip() or str(outlook_stats.get("reason") or ""),
    )
    raw_warnings = list(state.get("warnings", [])) + list(extra_warnings or [])
    run_notes = RunNotes(
        qa=list(state.get("qa", [])),
        searches_run=searches_run,
        broaden_retries=int(state.get("retries", 0)),
        postings_fetched=postings_fetched,
        duplicates_removed=int(state.get("duplicates_removed", 0)),
        relevant_postings=relevant_postings,
        postings_analysed=postings_analysed,
        assumptions=list(dict.fromkeys(str(a) for a in state.get("assumptions", []) if str(a).strip())),
        warnings=list(dict.fromkeys(str(w) for w in raw_warnings if str(w).strip())),
    )

    return MarketBrief(
        role=role,
        location=location,
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        summary=narrative.summary.strip(),
        demand=demand,
        compensation=comp,
        skills=skills_stats,
        insights=insights,
        recommendations=recommendations,
        outlook=outlook,
        run_notes=run_notes,
        attribution=ADZUNA_ATTRIBUTION,
    )


def render_markdown(brief: MarketBrief) -> str:
    """Render a MarketBrief into a client-ready Markdown report."""
    d = brief.demand
    c = brief.compensation
    sk = brief.skills
    rn = brief.run_notes

    lines: list[str] = [
        f"# Talent Market Brief: {brief.role} - {brief.location}",
        f"_Generated {brief.generated_at} UTC_",
        "",
        "## Executive Summary",
        brief.summary,
        "",
        "## Hiring Outlook",
        f"**{brief.outlook.label}** - {brief.outlook.reason}",
        "_Note: Outlook is a demand-side proxy derived from job postings; no candidate supply data is available._",
        "",
        "## Key Insights",
    ]

    for ins in brief.insights:
        links = ", ".join(f"[Posting {i}]({url})" for i, url in enumerate(ins.evidence_urls, 1))
        evidence_part = f" | Evidence: {links}" if links else ""
        lines.append(
            f"- **{ins.dimension.title()}** (`{ins.confidence}` confidence, `n={ins.n_postings}`): "
            f"{ins.finding}{evidence_part}"
        )

    lines.extend(
        [
            "",
            "## Demand Snapshot",
            f"- **Relevant postings**: {d.get('relevant_count', 0)} (Confidence: `{d.get('confidence', 'Low')}`)",
            f"- **Adzuna query matches (first query)**: {d.get('total_matches', 0)}",
            f"- **Freshness**: {round(float(d.get('share_7d', 0.0)) * 100.0, 1)}% posted <= 7 days; "
            f"{round(float(d.get('share_30d', 0.0)) * 100.0, 1)}% posted <= 30 days",
            f"- **Median posting age**: {d.get('median_age_days') if d.get('median_age_days') is not None else 'N/A'} days",
        ]
    )

    top_employers = d.get("top_employers") or []
    if top_employers:
        lines.append("- **Top employers** _(note: staffing agencies/aggregators may appear)_:")
        for emp in top_employers:
            lines.append(f"  - {emp['name']}: {emp['count']}")

    lines.extend(["", "## Compensation (Annualised, Predicted Excluded)"])
    band = brief.recommendations.salary_band
    disc_pct = round(float(c.get("disclosure_share", 0.0)) * 100.0, 1)
    lines.append(
        f"- **Disclosed postings**: {c.get('n_disclosed', 0)} of {d.get('relevant_count', 0)} "
        f"({disc_pct}%; Confidence: `{c.get('confidence', 'Low')}`)"
    )
    if band:
        if band.p25 is not None:
            lines.append(
                f"- **Annual pay band ({band.currency})**: P25 `{_fmt_num(band.p25)}` | "
                f"Median `{_fmt_num(band.median)}` | P75 `{_fmt_num(band.p75)}`"
            )
        else:
            lines.append(
                f"- **Annual median ({band.currency})**: `{_fmt_num(band.median)}` "
                "(quartiles require >= 4 disclosed postings)"
            )
    else:
        lines.append("- **Annual pay band**: Not enough disclosed pay")
    if c.get("outliers_dropped"):
        lines.append(f"- **Outliers dropped**: {c['outliers_dropped']}")

    lines.extend(["", "## Top Skills"])
    top_skills = sk.get("top_skills") or []
    lines.append(
        f"_Analysed {sk.get('postings_analysed', 0)} postings from 500-char snippets "
        f"(Confidence: `{sk.get('confidence', 'Low')}`; snippet text under-counts full requirements)._"
    )
    if top_skills:
        lines.append("")
        lines.append("| Skill | Postings | Share |")
        lines.append("|---|---:|---:|")
        for s in top_skills:
            lines.append(f"| {s['name']} | {s['count']} | {round(float(s['share']) * 100.0, 1)}% |")
    else:
        lines.append("No explicit skills extracted.")

    lines.extend(
        [
            "",
            "## Recommendations",
            f"- **Suggested job title**: {brief.recommendations.job_title}",
            (
                f"- **Target salary band**: {band.currency} {_fmt_num(band.p25)} - {_fmt_num(band.p75)} (median {_fmt_num(band.median)})"
                if band and band.p25 is not None
                else (
                    f"- **Target salary median**: {band.currency} {_fmt_num(band.median)}"
                    if band
                    else "- **Target salary band**: Insufficient disclosed pay data"
                )
            ),
            f"- **Lead skills to screen for**: {', '.join(brief.recommendations.lead_skills) if brief.recommendations.lead_skills else 'None'}",
            "",
            "## Run Notes",
            f"- **Postings pipeline**: fetched `{rn.postings_fetched}`, duplicates removed `{rn.duplicates_removed}`, "
            f"relevant `{rn.relevant_postings}`, analysed `{rn.postings_analysed}`, broaden retries `{rn.broaden_retries}`",
        ]
    )

    if rn.qa:
        lines.append("- **Clarifications**:")
        for item in rn.qa:
            lines.append(f"  - Q: {item.get('question', '')} | A: {item.get('answer', '')}")
    if rn.searches_run:
        lines.append("- **Searches run**:")
        for s in rn.searches_run:
            lines.append(
                f"  - `what={s.get('what', '')}` `where={s.get('where', '')}` "
                f"`days={s.get('max_days_old', '')}` -> {s.get('returned', 0)} returned / {s.get('total', 0)} total ({s.get('note', '')})"
            )
    if rn.assumptions:
        lines.append("- **Assumptions**:")
        for a in rn.assumptions:
            lines.append(f"  - {a}")
    if rn.warnings:
        lines.append("- **Warnings**:")
        for w in rn.warnings:
            lines.append(f"  - {w}")

    lines.extend(
        [
            "",
            "---",
            "Data: [Jobs by Adzuna](https://www.adzuna.com) - for personal/research evaluation only; commercial use requires written agreement with Adzuna.",
            "",
        ]
    )
    return "\n".join(lines)
