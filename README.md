# Talent Market Scout

An agentic hiring-market scout built with LangGraph, Groq, and Adzuna that turns a role + location query into a grounded, client-ready brief (`brief.json` and `brief.md`).
Ambiguous requests and planned Adzuna queries pause for human-in-the-loop clarification or edits via `interrupt()`/`Command(resume=...)` backed by `MemorySaver`.
Python deterministically computes every count, salary band, skill share, confidence tag, and hiring outlook while the LLM only classifies, extracts, and writes short guarded prose.

## Graph

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	intake(intake)
	assess_request(assess_request)
	ask_user(ask_user)
	plan_search(plan_search)
	approve_plan(approve_plan)
	fetch_postings(fetch_postings)
	screen_relevance(screen_relevance)
	broaden(broaden)
	analyse_batch(analyse_batch)
	merge_analysis(merge_analysis)
	write_brief(write_brief)
	__end__([<p>__end__</p>]):::last
	__start__ --> intake;
	analyse_batch --> merge_analysis;
	approve_plan --> fetch_postings;
	ask_user --> assess_request;
	assess_request -.-> __end__;
	assess_request -.-> ask_user;
	assess_request -.-> plan_search;
	broaden --> plan_search;
	fetch_postings --> screen_relevance;
	intake --> assess_request;
	merge_analysis --> write_brief;
	plan_search -.-> approve_plan;
	plan_search -.-> fetch_postings;
	screen_relevance -.-> analyse_batch;
	screen_relevance -.-> broaden;
	screen_relevance -.-> merge_analysis;
	write_brief --> __end__;
	classDef default fill:#f2f0ff,color:#111827,stroke:#6366f1,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc,color:#111827,stroke:#6366f1
```

Key routing & resilience behaviors:
- **Clarification loop (`ask_user`)**: Pauses up to 2 rounds when role discipline (e.g., `"Engineer"`) or location is ambiguous; continues with stated assumptions after 2 rounds or exits cleanly for Adzuna-unsupported countries.
- **Plan approval (`approve_plan`)**: Pauses on the first pass so the user can approve or edit the `search_jobs` parameters (skipped with `--auto-approve` or on broaden retries).
- **Broaden loop (`broaden`)**: Retries up to 2 times when `< 30` relevant postings remain (Step 1: `max_days_old` `60 -> 90` and drop seniority words; Step 2: title synonyms + widen location / `50 km` radius).
- **Parallel extraction (`Send`)**: Fans out batches of 20 postings (`500`-char snippets inside `<postings>` tags) across `MODEL_POOL` at `max_concurrency=3`, isolating batch failures into `failed_postings`.

## Setup

Requires Python 3.11+, a [Groq API key](https://console.groq.com/), and [Adzuna API credentials](https://developer.adzuna.com/).

```powershell
git clone https://github.com/pritpatel2412/talent-market-scout.git
cd talent-market-scout
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Fill in `.env`:

```ini
GROQ_API_KEY=
ADZUNA_APP_ID=
ADZUNA_APP_KEY=
MODEL_FAST=openai/gpt-oss-20b
MODEL_SMART=openai/gpt-oss-120b
MODEL_POOL=openai/gpt-oss-120b,openai/gpt-oss-20b,qwen/qwen3.8-27b
```

## Run

### CLI

```powershell
# Clear request (skips clarification and plan pause)
python -m scout.cli --role "Data Analyst" --location "Bangalore" --auto-approve --out samples/clear_data_analyst_bangalore

# Ambiguous request (pauses for clarification Q&A and search-plan approval)
python -m scout.cli --role "Engineer" --location "Texas" --out samples/ambiguous_engineer_texas
```

Optional flags: `--seniority <level>`, `--remote`, `--currency <ISO>`, `--target <1-300>`, `--auto-approve`, `--out <dir>`.

### Streamlit UI

```powershell
streamlit run app.py
```

Supports both `clarify` and `approve_plan` interrupts in `st.form`, preserves `thread_id` and `MemorySaver` state across reruns, streams node updates via `stream_mode="updates"`, and provides download buttons for `brief.md`, `brief.json`, and `questions.json`.

### Real Sample Runs

Unedited outputs from real CLI runs are checked in under `samples/`:
- [samples/clear_data_analyst_bangalore/](samples/clear_data_analyst_bangalore/brief.md) — clear request (`questions.json` is `[]`); 19 relevant of 293 matches after 2 broaden retries, 1/19 pay disclosed (`1,450,000 INR`), `number_guard` active on summary.
- [samples/ambiguous_engineer_texas/](samples/ambiguous_engineer_texas/brief.md) — ambiguous request (`questions.json` records 3 Q&A pairs resolving to `Software Engineer` in `Austin, Texas`); 18 relevant of 1,579 matches after 2 broaden retries, 9/18 pay disclosed (`146,250–190,350 USD`).

## How Numbers Are Computed

All calculations live deterministically in [`scout/analytics.py`](scout/analytics.py) and constants in [`scout/config.py`](scout/config.py):

- **Deduplication**: Removes exact `id` duplicates first, then normalised `(title, company, location)` duplicates (incrementing `reposts`).
- **Salary**:
  - Keeps only `salary_is_predicted == "0"` with positive `min` or `max`, taking the midpoint.
  - Annualises explicit periods (`per hour`, `/hr`, `per day`, `per month`, `LPA`) or falls back to per-currency magnitude thresholds (`x2080` hourly, `x260` daily, `x12` monthly), recording heuristics in `assumptions`.
  - Drops values outside per-currency annual bounds (`SALARY_BOUNDS`), reports outlier counts, and computes `statistics.quantiles(..., n=4, method="inclusive")` for `n >= 4` (median only for `n = 1..3`; `"not enough disclosed pay"` for `n = 0`).
  - Converts currencies using static dated `FX_PER_USD` (`2026-12-12`) when `--currency` differs from local currency (warns and keeps local on unknown codes).
- **Skills**: Canonicalises variants via `SKILL_ALIASES`, counts each skill once per posting, divides by `postings_analysed`, and keeps top 10.
- **Confidence**:
  - Demand & skills: `High` (`n >= 50`), `Medium` (`20–49`), `Low` (`< 20`); skills are capped at `Medium` because descriptions are 500-char snippets.
  - Compensation: `High` (`n_disclosed >= 30` and disclosure share `>= 25%`), `Medium` (`n_disclosed >= 10`), else `Low`.
  - Broadened searches (`retries > 0`) drop every confidence tag by one level (floor `Low`).
- **Hiring Outlook** (demand-side proxy only):
  - `score = (total_matches > 1000: +2, >= 200: +1) + (share >30d >= 40%: +1) + (reposts/postings >= 15%: +1) + (senior|lead|principal: +1)`.
  - `>= 3`: `Hard to fill`; `1–2`: `Competitive`; `0`: `Favourable`; `0` relevant postings: `Hard to fill` with insufficient-data reason.
- **Prose verification**: `number_guard()` checks every numeric token in `write_brief` LLM output against computed facts and swaps in a Python template plus a warning on mismatch.

## Tests

All unit, graph, edge-case, and Streamlit `AppTest` tests run offline with fake LLMs and `httpx.MockTransport`:

```powershell
pytest -q
```

## Known Limitations

- **Snippet truncation under-counts skills**: Adzuna returns 500-character snippets, which often miss requirements listed further down (e.g., 0 skills extracted in the Austin sample vs. 10 in Bangalore).
- **Low pay disclosure in some markets**: Disclosed non-predicted pay can be sparse (5.3% in the Bangalore sample); predicted pay stays excluded rather than fabricated.
- **Demand-side-only outlook**: `Outlook` measures posting volume, age, reposts, and seniority—no candidate supply or application volume data is available.
- **Single aggregator bias**: Adzuna mixes direct employers with staffing agencies and aggregators (e.g., `Actalent` appears in the Austin top employers), and reposts can skew employer shares.
- **Static heuristics & FX**: Magnitude-based pay-period detection is heuristic when text omits units, and currency conversion uses static dated rates (`2026-12-12`) rather than a live FX API.
- **Free-tier rate limits**: Groq free-tier TPM/RPM limits (`8,000 TPM`, `30 RPM` per model) and Adzuna limits (`25/min`, `250/day`) constrain batch size and run latency.

## Data & Attribution

Job posting data powered by [Jobs by Adzuna](https://www.adzuna.com).
Provided for personal and research evaluation use; any commercial use requires a written agreement with Adzuna.
