"""Shared pytest fixtures.

Tests use a separate `hireguard_test` database on the same server as DATABASE_URL, so
running tests never wipes local dev data. The env var is set *before* any `app.db`
import, because the engine is created at import time.
"""

import os

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from app.config import Settings, get_settings

# Tests must never call a paid API or send data to LangFuse, even when a developer's .env
# holds real keys: real environment variables override .env, so blank them here.
for _key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
    os.environ[_key] = ""

_base_url = make_url(Settings().database_url)
TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL") or _base_url.set(
    database="hireguard_test"
).render_as_string(hide_password=False)
os.environ["DATABASE_URL"] = TEST_DATABASE_URL
get_settings.cache_clear()

TABLES = "verdicts, user_reports, kb_chunks"


def _ensure_test_database() -> None:
    """Create the test database if missing (needs a connection to the server's admin DB)."""
    target = make_url(TEST_DATABASE_URL)
    admin = create_engine(target.set(database="postgres"), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": target.database}
            ).scalar()
            if not exists:
                conn.execute(text(f'CREATE DATABASE "{target.database}"'))
    finally:
        admin.dispose()


@pytest.fixture(scope="session")
def migrated_db() -> str:
    """Create + migrate the test DB once per run. Skips DB tests if Postgres is down."""
    try:
        _ensure_test_database()
    except Exception as exc:  # any connection problem means "skip" ...
        if os.environ.get("REQUIRE_DB"):  # ... except in CI, where it must fail loudly
            raise
        pytest.skip(f"Postgres not reachable: {exc.__class__.__name__}")

    from alembic import command
    from alembic.config import Config

    cfg = Config("alembic.ini")
    cfg.attributes["database_url"] = TEST_DATABASE_URL
    command.upgrade(cfg, "head")
    return TEST_DATABASE_URL


@pytest.fixture
def db_session(migrated_db):
    """A session on the test DB; tables are emptied after each test."""
    from app.db.session import SessionLocal, engine

    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
        with engine.begin() as conn:
            conn.execute(text(f"TRUNCATE {TABLES} CASCADE"))


@pytest.fixture
def set_env(monkeypatch):
    """Override settings for one test: set_env(LLM_PROVIDER="openai", ...)."""
    from app.observability.tracing import get_langfuse

    def apply(**values: str) -> None:
        for key, value in values.items():
            monkeypatch.setenv(key, value)
        get_settings.cache_clear()
        get_langfuse.cache_clear()

    yield apply
    monkeypatch.undo()
    get_settings.cache_clear()
    get_langfuse.cache_clear()


# The routing thresholds the graph/API tests were written against. Production loads the
# values tuned on validation from metrics.json (tested in tests/unit/test_config.py); these
# tests pin round numbers so they describe behaviour, not the latest training run.
PINNED_THRESHOLDS = {
    "FAST_SCAM_ML_ALONE": "0.9",
    "FAST_SCAM_ML_WITH_HARD_RULE": "0.5",
    "FAST_SAFE_ML_MAX": "0.15",
    "FALLBACK_SCAM_THRESHOLD": "0.7",
    "FALLBACK_SUSPICIOUS_THRESHOLD": "0.3",
}


@pytest.fixture
def pinned_thresholds(set_env):
    set_env(**PINNED_THRESHOLDS)
