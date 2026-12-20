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
    except Exception as exc:  # any connection problem means "skip"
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
