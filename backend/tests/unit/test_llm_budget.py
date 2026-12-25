"""Cost and latency guardrails: daily LLM cap (Redis) and per-call timeout."""

import time
from datetime import UTC, datetime, timedelta

import anthropic
import fakeredis
import httpx
import pytest

from app.cache import llm_budget
from app.cache.redis_client import set_sync_redis
from tests.unit.test_graph import VAGUE_TEXT, llm_answer, run

pytestmark = pytest.mark.usefixtures("pinned_thresholds")

# 19:00 UTC on 20 Dec = 00:30 IST on 21 Dec: the Indian day has already rolled over.
LATE_UTC = datetime(2026, 12, 20, 19, 0, tzinfo=UTC)


def upcoming(hour: int) -> datetime:
    """`hour`:00 UTC tomorrow. Tests that write counters use the coming days: the counter
    expires at a fixed instant (EXPIREAT), and a date in the past expires it at once."""
    day = datetime.now(UTC).date() + timedelta(days=1)
    return datetime(day.year, day.month, day.day, hour, 0, tzinfo=UTC)


@pytest.fixture
def redis():
    client = fakeredis.FakeRedis(decode_responses=True)
    set_sync_redis(client)
    yield client
    set_sync_redis(None)


def test_key_and_expiry_follow_india_time():
    assert llm_budget.budget_key(LATE_UTC) == "llm_calls:2026-12-21"
    midnight = llm_budget.next_midnight_ist(LATE_UTC)
    assert midnight.isoformat() == "2026-12-22T00:00:00+05:30"
    noon_utc = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)  # 17:30 IST, same day
    assert llm_budget.budget_key(noon_utc) == "llm_calls:2026-12-20"


def test_cap_allows_exactly_n_calls_per_day(redis, set_env):
    set_env(LLM_DAILY_CAP="3")
    late = upcoming(19)  # already the next day in India
    results = [llm_budget.try_consume_llm_call(late) for _ in range(5)]
    assert results == [True, True, True, False, False]
    # The counter expires at the next midnight in India, not UTC.
    # (TTL counts from the real clock, so compare absolute times.)
    expires_at = time.time() + redis.ttl(llm_budget.budget_key(late))
    assert abs(expires_at - llm_budget.next_midnight_ist(late).timestamp()) <= 2


def test_new_day_starts_a_new_budget(redis, set_env):
    set_env(LLM_DAILY_CAP="1")
    assert llm_budget.try_consume_llm_call(upcoming(12))
    assert not llm_budget.try_consume_llm_call(upcoming(18))  # same day in India
    assert llm_budget.try_consume_llm_call(upcoming(19))  # after midnight IST


def test_redis_down_refuses_the_call():
    class Down:
        def pipeline(self):
            raise ConnectionError("redis down")

    set_sync_redis(Down())
    try:
        assert llm_budget.try_consume_llm_call() is False
    finally:
        set_sync_redis(None)


def test_cap_reached_falls_back_to_ml_without_calling_the_llm():
    state, model = run(VAGUE_TEXT, ml=0.5, llm=[llm_answer()], budget=lambda: False)
    assert model.calls == []
    assert state["path"] == "llm" and state["llm_used"] is False
    assert state["verdict"] == "SUSPICIOUS"  # ML fallback band
    assert any("Daily AI review limit" in n for n in state["guardrail_notes"])


def test_cap_reached_before_the_schema_retry_stops_retrying():
    allowed = iter([True, False])
    state, model = run(
        VAGUE_TEXT, ml=0.5, llm=["not json", llm_answer()], budget=lambda: next(allowed)
    )
    assert len(model.calls) == 1
    assert state["llm_used"] is False
    assert any("failed schema validation" in n for n in state["guardrail_notes"])


def test_llm_timeout_falls_back_to_ml():
    class SlowModel:
        def invoke(self, _messages):
            raise anthropic.APITimeoutError(request=httpx.Request("POST", "https://api"))

    state, _ = run(VAGUE_TEXT, ml=0.8, reasoner=lambda: SlowModel())
    assert state["llm_used"] is False
    assert state["verdict"] == "SCAM"  # ML fallback: 0.8 >= 0.7
    assert any("timed out after 20 s" in n for n in state["guardrail_notes"])


def test_missing_key_does_not_use_budget():
    from app.llm.client import LLMNotConfiguredError

    used = []

    def no_key():
        raise LLMNotConfiguredError("ANTHROPIC_API_KEY is not set")

    run(VAGUE_TEXT, ml=0.5, reasoner=no_key, budget=lambda: used.append(1) or True)
    assert used == []
