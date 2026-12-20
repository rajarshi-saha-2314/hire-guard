"""Fixed-window rate limit: at most N requests per IP per window (default 10 per minute).

Each (ip, minute) pair gets a Redis counter that expires with the window. Fixed windows can
let a burst of 2N through around a window boundary; that is acceptable here and the code
stays a few lines long. The point is to protect the paid LLM from abuse.
"""

import ipaddress
import logging
import time

from fastapi import HTTPException, Request, status

from app.cache.redis_client import get_redis
from app.config import get_settings

logger = logging.getLogger(__name__)


def client_ip(request: Request) -> str:
    """The caller's IP. Behind Render's proxy every connection comes from the proxy, so the
    real client is the first entry of X-Forwarded-For (uvicorn's --proxy-headers does the
    same; reading the header here keeps it explicit and testable without uvicorn).

    Anything that isn't a valid IP address is ignored, so a forged header can't create
    arbitrary Redis keys. Clients can still put a fake IP first to dodge the per-IP limit;
    the daily LLM cap is what bounds the cost of that (see docs/DECISIONS.md)."""
    forwarded = request.headers.get("x-forwarded-for", "")
    first = forwarded.split(",", 1)[0].strip()
    if first:
        try:
            return str(ipaddress.ip_address(first))
        except ValueError:
            logger.warning("Ignoring malformed X-Forwarded-For header")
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
