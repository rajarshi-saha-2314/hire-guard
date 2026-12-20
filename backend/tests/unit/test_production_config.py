"""Production connection settings: Neon (Postgres over TLS) and Upstash (rediss://)."""

import redis
from redis.asyncio import Redis as AsyncRedis

from app.config import Settings, normalize_database_url
from app.db.session import engine

NEON = "postgresql://user:pw@ep-cool-name-123.ap-southeast-1.aws.neon.tech/hireguard"


def test_neon_url_is_pointed_at_psycopg_and_keeps_sslmode():
    url = normalize_database_url(f"{NEON}?sslmode=require&channel_binding=require", True)
    assert url.startswith("postgresql+psycopg://user:pw@ep-cool-name-123")
    assert "sslmode=require" in url and "channel_binding=require" in url


def test_production_adds_sslmode_require_when_missing():
    url = normalize_database_url(NEON, require_ssl=True)
    assert url.endswith("?sslmode=require")


def test_explicit_sslmode_is_respected():
    url = normalize_database_url(f"{NEON}?sslmode=verify-full", require_ssl=True)
    assert "sslmode=verify-full" in url and "sslmode=require" not in url


def test_local_and_development_urls_are_left_alone():
    local = "postgresql+psycopg://hireguard:hireguard@localhost:5433/hireguard"
    assert normalize_database_url(local, require_ssl=True) == local
    assert normalize_database_url(NEON, require_ssl=False) == NEON.replace(
        "postgresql://", "postgresql+psycopg://"
    )
    assert normalize_database_url("postgres://u:p@h/db", False) == "postgresql+psycopg://u:p@h/db"


def test_settings_apply_it_in_production():
    s = Settings(app_env="production", database_url=NEON)
    assert s.database_url.startswith("postgresql+psycopg://")
    assert "sslmode=require" in s.database_url


def test_engine_pings_connections_before_use():
    assert engine.pool._pre_ping is True


def test_upstash_rediss_url_uses_tls_for_both_clients():
    url = "rediss://default:secret@eu1-example-12345.upstash.io:6379"
    for client in (AsyncRedis.from_url(url), redis.Redis.from_url(url)):
        assert "SSL" in client.connection_pool.connection_class.__name__
