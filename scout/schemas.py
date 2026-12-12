"""Pydantic schemas for LLM structured outputs and Python-assembled briefs."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

CountryCode = Literal[
    "at",
    "au",
    "be",
    "br",
    "ca",
    "ch",
    "de",
    "es",
    "fr",
    "gb",
    "in",
    "it",
    "mx",
    "nl",
    "nz",
    "pl",
    "sg",
    "us",
    "za",
    "unsupported",
]
ConfidenceLevel = Literal["High", "Medium", "Low"]
OutlookLabel = Literal["Favourable", "Competitive", "Hard to fill"]


class StrictModel(BaseModel):
    """Base schema forbidding unknown fields for Groq strict JSON schema mode."""

    model_config = ConfigDict(extra="forbid")


# --- LLM-facing schemas (strict mode: extra="forbid", no field defaults) ---


class ClarifyDecision(StrictModel):
    """Assessment of whether the hiring request needs user clarification."""

    needs_clarification: bool
    questions: list[str]
    role: str
    location: str
    country_code: CountryCode
    seniority: str | None
    assumptions: list[str]


class RelevanceScreen(StrictModel):
    """Indices of unique job titles judged irrelevant to the target role."""

    irrelevant_refs: list[int]


class PostingSkills(StrictModel):
    """Skills extracted from a single posting referenced by its batch index."""

    ref: int
    skills: list[str]


class BatchAnalysis(StrictModel):
    """Skill extraction results for one batch of postings."""

    items: list[PostingSkills]


class BriefNarrative(StrictModel):
    """Short client-ready narrative fields generated from computed facts."""

    summary: str
    suggested_job_title: str
    outlook_reason: str


# --- Python-built output schemas ---


class Insight(StrictModel):
    """Single deterministic market finding backed by posting evidence URLs."""

    dimension: Literal["demand", "compensation", "skills"]
    finding: str
    confidence: ConfidenceLevel
    n_postings: int
    evidence_urls: list[str] = Field(max_length=5)


class SalaryBand(StrictModel):
    """Annualised compensation quartiles in one target currency."""

    currency: str
    period: Literal["year"]
    p25: float | None
    median: float | None
    p75: float | None


class Recommendations(StrictModel):
    """Actionable recruiting recommendation derived from market statistics."""

    job_title: str
    salary_band: SalaryBand | None
    lead_skills: list[str]


class Outlook(StrictModel):
    """Demand-side hiring difficulty label with supporting reason."""

    label: OutlookLabel
    reason: str


class RunNotes(StrictModel):
    """Audit trail of clarifications, searches, filters, and fallback warnings."""

    qa: list[dict[str, str]]
    searches_run: list[dict[str, Any]]
    broaden_retries: int
    postings_fetched: int
    duplicates_removed: int
    relevant_postings: int
    postings_analysed: int
    assumptions: list[str]
    warnings: list[str]


class MarketBrief(StrictModel):
    """Complete structured hiring market brief."""

    role: str
    location: str
    generated_at: str
    summary: str
    demand: dict[str, Any]
    compensation: dict[str, Any]
    skills: dict[str, Any]
    insights: list[Insight]
    recommendations: Recommendations
    outlook: Outlook
    run_notes: RunNotes
    attribution: str
