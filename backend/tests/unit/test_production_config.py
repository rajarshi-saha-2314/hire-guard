"""Production connection settings: Neon (Postgres over TLS) and Upstash (rediss://)."""

import pytest
import redis
from redis.asyncio import Redis as AsyncRedis

from app.config import (
    ProductionConfigError,
    Settings,
    check_production,
    normalize_database_url,
    production_problems,
)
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
    s = Settings(**PRODUCTION, database_url=NEON)
    assert s.database_url.startswith("postgresql+psycopg://")
    assert "sslmode=require" in s.database_url


# --- startup checks: mistakes that deploy fine but leave the app broken ------------------

UPSTASH = "rediss://default:secret@apn1-example-12345.upstash.io:6379"
PRODUCTION = {
    "app_env": "production",
    "cors_origins": "https://hire-guard-0235.vercel.app",
    "redis_url": UPSTASH,
}


def test_valid_production_settings_start_without_any_llm_key():
    s = Settings(**PRODUCTION, anthropic_api_key="", langfuse_public_key="")
    check_production(s)  # no LLM or LangFuse key needed: the app falls back to ML
    assert s.cors_origin_list == ["https://hire-guard-0235.vercel.app"]


def test_production_refuses_the_localhost_cors_default():
    # e.g. CORS_ORIGIN (no S) was set: unknown variables are ignored, the default stays.
    settings = Settings(**{k: v for k, v in PRODUCTION.items() if k != "cors_origins"})
    with pytest.raises(ProductionConfigError, match="CORS_ORIGINS only allows localhost"):
        check_production(settings)
    for local_only in ("", "http://localhost:3000, http://127.0.0.1:3000"):
        with pytest.raises(ProductionConfigError, match="CORS_ORIGINS"):
            check_production(Settings(**{**PRODUCTION, "cors_origins": local_only}))


def test_production_refuses_plain_redis_to_a_remote_host_without_leaking_secrets():
    plain = UPSTASH.replace("rediss://", "redis://")
    settings = Settings(**{**PRODUCTION, "redis_url": plain}, anthropic_api_key="sk-ant-xyz")
    with pytest.raises(ProductionConfigError, match="rediss://") as error:
        check_production(settings)
    message = str(error.value)
    assert "apn1-example-12345.upstash.io" in message  # names the host...
    assert "secret" not in message and "sk-ant" not in message  # ...never a password or key


def test_both_problems_are_reported_together():
    problems = production_problems("http://localhost:3000", "redis://x.upstash.io:6379")
    assert len(problems) == 2


def test_development_and_local_redis_are_not_checked():
    check_production(Settings(app_env="development", redis_url="redis://x.upstash.io:6379"))
    assert production_problems("https://a.vercel.app", "redis://redis:6379/0") == []
    assert production_problems("https://a.vercel.app", "redis://localhost:6379/0") == []


def test_engine_pings_connections_before_use():
    assert engine.pool._pre_ping is True


def test_upstash_rediss_url_uses_tls_for_both_clients():
    url = "rediss://default:secret@eu1-example-12345.upstash.io:6379"
    for client in (AsyncRedis.from_url(url), redis.Redis.from_url(url)):
        assert "SSL" in client.connection_pool.connection_class.__name__
