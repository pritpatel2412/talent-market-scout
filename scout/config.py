"""Configuration constants for Talent Market Scout."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# API credentials (never log or commit)
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
ADZUNA_APP_ID: str = os.getenv("ADZUNA_APP_ID", "")
ADZUNA_APP_KEY: str = os.getenv("ADZUNA_APP_KEY", "")

# Groq models
MODEL_FAST: str = os.getenv("MODEL_FAST", "openai/gpt-oss-20b")
MODEL_SMART: str = os.getenv("MODEL_SMART", "openai/gpt-oss-120b")
_DEFAULT_POOL = "openai/gpt-oss-120b,openai/gpt-oss-20b,qwen/qwen3.8-27b"
MODEL_POOL: tuple[str, ...] = tuple(
    m.strip() for m in os.getenv("MODEL_POOL", _DEFAULT_POOL).split(",") if m.strip()
)

# Graph & pipeline limits
TARGET: int = 100
MAX_TARGET: int = 300
MIN_RELEVANT: int = 30
MAX_RETRIES: int = 2
MAX_CLARIFY: int = 2
BATCH_SIZE: int = 20
MAX_API_CALLS: int = 15
MAX_CONCURRENCY: int = 3

# Role guard: single generic words that require discipline clarification
VAGUE_ROLES: frozenset[str] = frozenset(
    {
        "engineer",
        "manager",
        "consultant",
        "specialist",
        "associate",
        "executive",
        "lead",
        "analyst",
    }
)

# Adzuna API & disk cache
ADZUNA_BASE_URL: str = "https://api.adzuna.com/v1/api/jobs"
ADZUNA_RESULTS_PER_PAGE: int = 50
ADZUNA_MAX_PAGES: int = 3
ADZUNA_DEFAULT_MAX_DAYS_OLD: int = 60
ADZUNA_BROADEN_MAX_DAYS_OLD: int = 90
ADZUNA_BROADEN_DISTANCE_KM: int = 50
ADZUNA_TIMEOUT_S: float = 15.0
ADZUNA_RETRY_DELAYS: tuple[float, ...] = (2.0, 4.0, 8.0)
ADZUNA_MIN_INTERVAL_S: float = 2.5
CACHE_DIR: Path = Path(".cache")
CACHE_TTL_S: int = 86_400

SUPPORTED_COUNTRIES: tuple[str, ...] = (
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
)

# Groq LLM call settings
LLM_TIMEOUT_S: float = 60.0
LLM_MAX_RETRIES: int = 4
LLM_MAX_TOKENS: int = 2000
LLM_TEMPERATURE: float = 0.0
SNIPPET_MAX_CHARS: int = 500

# Currency & salary normalisation
COUNTRY_CURRENCY: dict[str, str] = {
    "at": "EUR",
    "au": "AUD",
    "be": "EUR",
    "br": "BRL",
    "ca": "CAD",
    "ch": "CHF",
    "de": "EUR",
    "es": "EUR",
    "fr": "EUR",
    "gb": "GBP",
    "in": "INR",
    "it": "EUR",
    "mx": "MXN",
    "nl": "EUR",
    "nz": "NZD",
    "pl": "PLN",
    "sg": "SGD",
    "us": "USD",
    "za": "ZAR",
}

HOURS_PER_YEAR: int = 2080
WORKDAYS_PER_YEAR: int = 260
MONTHS_PER_YEAR: int = 12

# Magnitude thresholds (hourly_max, daily_max, monthly_max) when text gives no period
_WESTERN_SALARY_THRESHOLDS: tuple[float, float, float] = (200.0, 1_500.0, 12_000.0)
SALARY_PERIOD_THRESHOLDS: dict[str, tuple[float, float, float]] = {
    "USD": _WESTERN_SALARY_THRESHOLDS,
    "GBP": _WESTERN_SALARY_THRESHOLDS,
    "EUR": _WESTERN_SALARY_THRESHOLDS,
    "CAD": _WESTERN_SALARY_THRESHOLDS,
    "AUD": _WESTERN_SALARY_THRESHOLDS,
    "SGD": _WESTERN_SALARY_THRESHOLDS,
    "CHF": _WESTERN_SALARY_THRESHOLDS,
    "NZD": _WESTERN_SALARY_THRESHOLDS,
    "INR": (2_000.0, 10_000.0, 150_000.0),
    "BRL": (500.0, 3_000.0, 30_000.0),
    "MXN": (1_500.0, 8_000.0, 120_000.0),
    "PLN": (500.0, 3_000.0, 40_000.0),
    "ZAR": (1_000.0, 6_000.0, 100_000.0),
}

# Annual outlier floor/ceiling per currency
SALARY_BOUNDS: dict[str, tuple[float, float]] = {
    "USD": (15_000.0, 800_000.0),
    "GBP": (12_000.0, 650_000.0),
    "EUR": (12_000.0, 650_000.0),
    "CAD": (20_000.0, 900_000.0),
    "AUD": (25_000.0, 950_000.0),
    "SGD": (18_000.0, 800_000.0),
    "CHF": (25_000.0, 800_000.0),
    "NZD": (25_000.0, 800_000.0),
    "INR": (100_000.0, 30_000_000.0),
    "BRL": (18_000.0, 1_500_000.0),
    "MXN": (60_000.0, 5_000_000.0),
    "PLN": (36_000.0, 1_500_000.0),
    "ZAR": (60_000.0, 5_000_000.0),
}

# Static dated FX rates (units per 1 USD; no live FX API per spec)
FX_DATE: str = "2026-12-12"
FX_PER_USD: dict[str, float] = {
    "USD": 1.0,
    "EUR": 0.95,
    "GBP": 0.79,
    "CAD": 1.41,
    "AUD": 1.56,
    "SGD": 1.34,
    "CHF": 0.89,
    "NZD": 1.72,
    "INR": 84.8,
    "BRL": 6.0,
    "MXN": 20.2,
    "PLN": 4.05,
    "ZAR": 18.1,
}

# Analytics & brief limits
TOP_EMPLOYERS_LIMIT: int = 5
TOP_SKILLS_LIMIT: int = 10
MAX_EVIDENCE_URLS: int = 5

# Confidence thresholds
CONF_HIGH_N: int = 50
CONF_MED_N: int = 20
CONF_PAY_HIGH_N: int = 30
CONF_PAY_HIGH_SHARE: float = 0.25
CONF_PAY_MED_N: int = 10

# Outlook scoring thresholds
OUTLOOK_TOTAL_HIGH: int = 1000
OUTLOOK_TOTAL_MED: int = 200
OUTLOOK_RECENT_DAYS: int = 7
OUTLOOK_OLD_DAYS: int = 30
OUTLOOK_OLD_SHARE: float = 0.40
OUTLOOK_REPOST_SHARE: float = 0.15
OUTLOOK_HARD_SCORE: int = 3
OUTLOOK_COMP_SCORE: int = 1
SENIORITY_KEYWORDS: tuple[str, ...] = ("senior", "lead", "principal")

# Canonical skill aliases (lookup keys are lowercased / stripped of punctuation & spaces)
SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "mysql": "MySQL",
    "sql": "SQL",
    "nosql": "NoSQL",
    "mongodb": "MongoDB",
    "mongo": "MongoDB",
    "redis": "Redis",
    "snowflake": "Snowflake",
    "bigquery": "BigQuery",
    "redshift": "Redshift",
    "databricks": "Databricks",
    "spark": "Apache Spark",
    "pyspark": "PySpark",
    "kafka": "Apache Kafka",
    "airflow": "Apache Airflow",
    "dbt": "dbt",
    "etl": "ETL",
    "python": "Python",
    "py": "Python",
    "r": "R",
    "java": "Java",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "react": "React",
    "reactjs": "React",
    "node": "Node.js",
    "nodejs": "Node.js",
    "nextjs": "Next.js",
    "go": "Go",
    "golang": "Go",
    "cpp": "C++",
    "c++": "C++",
    "csharp": "C#",
    "c#": "C#",
    "aws": "AWS",
    "amazonwebservices": "AWS",
    "gcp": "GCP",
    "googlecloud": "GCP",
    "googlecloudplatform": "GCP",
    "azure": "Azure",
    "docker": "Docker",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "terraform": "Terraform",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "git": "Git",
    "linux": "Linux",
    "powerbi": "Power BI",
    "tableau": "Tableau",
    "looker": "Looker",
    "excel": "Excel",
    "msexcel": "Excel",
    "microsoftexcel": "Excel",
    "ml": "Machine Learning",
    "machinelearning": "Machine Learning",
    "ai": "AI",
    "llm": "LLMs",
    "llms": "LLMs",
    "nlp": "NLP",
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "scikitlearn": "scikit-learn",
    "sklearn": "scikit-learn",
    "pandas": "pandas",
    "numpy": "NumPy",
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "restapi": "REST APIs",
    "graphql": "GraphQL",
    "jira": "Jira",
    "salesforce": "Salesforce",
    "sap": "SAP",
}

# Cross-thread persistence (optional Commit 18)
PREFS_DB_PATH: Path = Path(".data/prefs.db")
