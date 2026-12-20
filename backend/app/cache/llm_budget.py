"""Daily cap on LLM calls, counted in Redis.

The per-IP rate limit can be dodged (many IPs, or forged X-Forwarded-For), so this global
cap is what actually bounds the LLM bill. The counter key is per calendar day in India
(the users' timezone) and expires at the next midnight Asia/Kolkata, so the budget resets
then.

India has no daylight saving time, so a fixed UTC+05:30 offset is exact and avoids
depending on the tz database inside slim containers.

If Redis can't be reached the call is refused (fail closed): the request still gets an
ML-based verdict, but an outage can't turn into an unbounded LLM bill.
"""

import logging
from datetime import UTC, datetime, timedelta, timezone

from app.cache.redis_client import get_sync_redis
from app.config import get_settings

logger = logging.getLogger(__name__)

IST = timezone(timedelta(hours=5, minutes=30), "IST")


def _ist(now: datetime | None) -> datetime:
    return (now or datetime.now(UTC)).astimezone(IST)


def budget_key(now: datetime | None = None) -> str:
    return f"llm_calls:{_ist(now):%Y-%m-%d}"


def next_midnight_ist(now: datetime | None = None) -> datetime:
    tomorrow = _ist(now) + timedelta(days=1)
    return tomorrow.replace(hour=0, minute=0, second=0, microsecond=0)


def try_consume_llm_call(now: datetime | None = None) -> bool:
    """Count one LLM call. True if it is within today's cap (the call may go ahead)."""
    key = budget_key(now)
    try:
        pipe = get_sync_redis().pipeline()
        pipe.incr(key)
        # Setting the same absolute expiry every time is idempotent and can't be missed.
        pipe.expireat(key, int(next_midnight_ist(now).timestamp()))
        count, _ = pipe.execute()
    except Exception:
        logger.warning("Redis unavailable; LLM call refused (daily cap can't be checked)")
        return False
    allowed = int(count) <= get_settings().llm_daily_cap
    if not allowed:
        logger.warning("Daily LLM cap reached (%s calls)", count)
    return allowed
