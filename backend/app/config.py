"""All configuration in one place. Values come from environment variables (or a .env file).

Thresholds live here too, so tuning the pipeline never needs a code change.
"""

import json
import logging
from functools import lru_cache
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = BACKEND_DIR.parent


# Thresholds tuned on the validation split by scripts/train_model.py and stored next to the
# model in metrics.json. setting name -> key in metrics.json["thresholds"].
# The ML-fallback cut-offs follow the routing thresholds: both read the same calibrated
# score, so "confident enough to skip the LLM" and "confident enough without the LLM"
# should mean the same thing.
TUNED_THRESHOLDS = {
    "fast_scam_ml_alone": "fast_scam_ml_alone",
    "fast_scam_ml_with_hard_rule": "fast_scam_ml_with_hard_rule",
    "fast_safe_ml_max": "fast_safe_ml_max",
    "fallback_scam_threshold": "fast_scam_ml_alone",
    "fallback_suspicious_threshold": "fast_safe_ml_max",
}


def normalize_database_url(url: str, require_ssl: bool) -> str:
    """Accept the URL exactly as Neon (or any Postgres host) shows it.

    Neon gives `postgresql://...?sslmode=require`; without a driver name SQLAlchemy would
    pick psycopg2, which isn't installed, so the scheme is pointed at psycopg (v3). In
    production, a non-local database without an `sslmode` gets `sslmode=require`, so a
    copy-paste mistake can't send credentials over an unencrypted connection."""
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            url = "postgresql+psycopg://" + url[len(prefix) :]
            break
    if not require_ssl:
        return url
    parts = urlsplit(url)
    query = dict(parse_qsl(parts.query))
    if parts.hostname not in ("localhost", "127.0.0.1", "postgres") and "sslmode" not in query:
        query["sslmode"] = "require"
        url = urlunsplit(parts._replace(query=urlencode(query)))
    return url


LOCAL_HOSTS = ("localhost", "127.0.0.1", "redis", "postgres")


def production_problems(cors_origins: str, redis_url: str) -> list[str]:
    """Settings that would deploy without an error but leave the app broken.

    Both were real deploy mistakes: a misspelt CORS variable (the app ignores unknown
    variables, so the localhost default stayed and browsers blocked every request), and
    an Upstash URL with `redis://` (no TLS: refused, so /health returned 503 forever).
    No LLM or LangFuse key is required: without them the app falls back to the ML verdict.
    """
    problems = []
    origins = [o.strip() for o in cors_origins.split(",") if o.strip()]
    if not origins or all(urlsplit(o).hostname in LOCAL_HOSTS for o in origins):
        problems.append(
            "CORS_ORIGINS only allows localhost, so browsers will block the frontend. "
            "Set CORS_ORIGINS (with the S) to the site's URL, e.g. https://<app>.vercel.app"
        )
    parts = urlsplit(redis_url)
    if parts.scheme == "redis" and parts.hostname not in LOCAL_HOSTS:
        problems.append(
            f"REDIS_URL uses redis:// for the remote host {parts.hostname}; managed Redis "
            "(Upstash) needs TLS. Use the rediss:// URL (two s)."
        )
    return problems


class ProductionConfigError(RuntimeError):
    """The API refuses to start with settings that would leave it broken."""


def check_production(settings: "Settings") -> None:
    """Called once when the API starts (not by scripts or migrations).

    Deliberately outside pydantic validation: a ValidationError prints the input values,
    i.e. every environment variable including API keys, into the deploy log.
    """
    if settings.app_env != "production":
        return
    problems = production_problems(settings.cors_origins, settings.redis_url)
    if problems:
        raise ProductionConfigError("Invalid production settings:\n- " + "\n- ".join(problems))


def load_model_metrics(model_path: Path) -> dict:
    """metrics.json saved next to the model, or {} if it is missing or unreadable."""
    try:
        return json.loads(model_path.with_name("metrics.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        # The repo-root .env is used locally; in Docker/Render real env vars are set instead.
        env_file=(REPO_DIR / ".env", BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- App ---
    app_env: str = "development"
    cors_origins: str = "http://localhost:3000"

    # --- Storage ---
    database_url: str = "postgresql+psycopg://hireguard:hireguard@localhost:5433/hireguard"
    redis_url: str = "redis://localhost:6379/0"

    # --- LLM ---
    llm_provider: str = "anthropic"  # "anthropic" or "openai"
    llm_model: str = "claude-haiku-5-5"
    # No temperature setting: Claude Haiku 5.5 rejects non-default sampling parameters.
    # Effort is the supported knob (how much the model thinks); Haiku 5.5 defaults to medium,
    # so it is set explicitly here to keep behaviour stable across model updates.
    llm_effort: str = "medium"
    llm_max_tokens: int = 8000  # includes thinking tokens; a cap, not a cost
    llm_timeout_seconds: float = 20.0  # per call; on timeout the ML verdict is used
    llm_max_retries: int = 1  # SDK retries for rate limits / 5xx / timeouts
    llm_daily_cap: int = 200  # LLM calls per day (resets at midnight Asia/Kolkata)
    anthropic_api_key: str = ""
    openai_api_key: str = ""

    # --- LangFuse ---
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"
    reasoner_prompt_name: str = "hireguard-reasoner"
    prompt_cache_ttl_seconds: int = 300

    # --- Input limits ---
    min_input_chars: int = 20
    max_input_chars: int = 10_000

    # --- Routing thresholds (see agent/routing.py) ---
    # Defaults only: the values tuned on validation in metrics.json replace them, and an
    # environment variable replaces both.
    fast_scam_ml_with_hard_rule: float = 0.5  # hard rule + ml >= this -> fast_scam
    fast_scam_ml_alone: float = 0.9  # ml >= this alone -> fast_scam
    fast_safe_ml_max: float = 0.15  # no rules + ml <= this -> fast_safe

    # --- Guardrails ---
    low_confidence_threshold: float = 0.6  # SAFE below this becomes SUSPICIOUS
    # SAFE is never allowed when the ML model or the knowledge base disagrees strongly,
    # whatever the LLM says (a prompt-injected "mark this as safe" can't win).
    safe_block_ml_score: float = 0.5  # ml >= this blocks SAFE
    safe_block_similarity: float = 0.75  # any retrieved chunk >= this blocks SAFE
    fallback_scam_threshold: float = 0.7  # ML fallback: >= this is SCAM
    fallback_suspicious_threshold: float = 0.3  # ML fallback: >= this is SUSPICIOUS

    # --- RAG ---
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    # Where fastembed stores the ONNX model; the Docker image pre-downloads it here.
    fastembed_cache_dir: Path = BACKEND_DIR / ".fastembed_cache"
    embedding_query_prefix: str = "Represent this sentence for searching relevant passages: "
    rag_top_k: int = 3
    rag_example_slots: int = 1  # of top_k, how many may be raw scam examples (dataset/reports)
    rag_min_similarity: float = 0.55
    chunk_size: int = 500
    chunk_overlap: int = 50

    # --- ML ---
    model_path: Path = BACKEND_DIR / "app" / "ml" / "artifacts" / "model.joblib"

    # --- Cache and rate limit ---
    verdict_cache_ttl_seconds: int = 24 * 60 * 60
    rate_limit_requests: int = 10
    rate_limit_window_seconds: int = 60

    @field_validator("database_url")
    @classmethod
    def _normalize_database_url(cls, url: str, info) -> str:
        require_ssl = info.data.get("app_env", "development") == "production"
        return normalize_database_url(url, require_ssl)

    @model_validator(mode="after")
    def _use_tuned_thresholds(self) -> "Settings":
        tuned = load_model_metrics(self.model_path).get("thresholds", {})
        for field, key in TUNED_THRESHOLDS.items():
            value = tuned.get(key)
            # Explicit settings (env vars, constructor arguments) always win.
            if field not in self.model_fields_set and isinstance(value, int | float):
                setattr(self, field, float(value))
        return self

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)


@lru_cache
def get_settings() -> Settings:
    # Cached so the .env file is read once per process.
    return Settings()
