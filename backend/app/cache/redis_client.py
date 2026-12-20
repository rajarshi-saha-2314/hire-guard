"""Shared Redis clients (each manages its own connection pool).

The API uses the async client. The LangGraph pipeline runs in a worker thread with no
event loop, so the LLM budget counter inside it uses a small sync client.
"""

import redis
from redis.asyncio import Redis

from app.config import get_settings

_client: Redis | None = None
_sync_client: redis.Redis | None = None


def get_sync_redis() -> redis.Redis:
    global _sync_client
    if _sync_client is None:
        _sync_client = redis.Redis.from_url(
            get_settings().redis_url, decode_responses=True, socket_timeout=2
        )
    return _sync_client


def set_sync_redis(client: redis.Redis | None) -> None:
    """Swap the sync client (tests inject fakeredis here)."""
    global _sync_client
    _sync_client = client


def get_redis() -> Redis:
    global _client
    if _client is None:
        _client = Redis.from_url(get_settings().redis_url, decode_responses=True)
    return _client


def set_redis(client: Redis | None) -> None:
    """Swap the client (tests inject fakeredis here)."""
    global _client
    _client = client


async def check_redis() -> bool:
    try:
        return bool(await get_redis().ping())
    except Exception:
        return False


async def close_redis() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None
