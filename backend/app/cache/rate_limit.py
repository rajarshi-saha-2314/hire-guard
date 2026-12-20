"""Fixed-window rate limit: at most N requests per IP per window (default 10 per minute).

Each (ip, minute) pair gets a Redis counter that expires with the window. Fixed windows can
let a burst of 2N through around a window boundary; that is acceptable here and the code
stays a few lines long. The point is to protect the paid LLM from abuse.
"""

import logging
import time

from fastapi import HTTPException, Request, status

from app.cache.redis_client import get_redis
from app.config import get_settings

logger = logging.getLogger(__name__)


def client_ip(request: Request) -> str:
    # uvicorn runs with --proxy-headers, so behind Render's proxy this is the real client IP.
    return request.client.host if request.client else "unknown"


async def enforce_rate_limit(request: Request) -> None:
    """FastAPI dependency. Raises 429 when the caller is over the limit."""
    settings = get_settings()
    window = settings.rate_limit_window_seconds
    window_start = int(time.time()) // window * window
    key = f"ratelimit:{request.url.path}:{client_ip(request)}:{window_start}"

    try:
        redis = get_redis()
        count = await redis.incr(key)
        if count == 1:
            await redis.expire(key, window)
    except Exception:
        # Fail open: a Redis outage should not take the whole API down.
        logger.warning("Redis unavailable; rate limit not enforced")
        return

    if count > settings.rate_limit_requests:
        retry_after = window_start + window - int(time.time())
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many requests. Please wait a minute and try again.",
            headers={"Retry-After": str(max(retry_after, 1))},
        )
