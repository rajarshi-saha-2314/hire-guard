"""Cache full analysis results in Redis for 24 hours.

Scam messages are forwarded to many people word for word, so the same text is analysed
again and again. A cache hit skips the ML model, retrieval and (most importantly) the LLM.

Redis problems are treated as a cache miss: caching is an optimisation, never a reason
to fail a request.
"""

import hashlib
import logging

from app.cache.redis_client import get_redis
from app.config import get_settings
from app.schemas.analyze import AnalyzeResponse

logger = logging.getLogger(__name__)

# Model, prompt and rule changes invalidate the cache automatically (they are part of the
# key). Bump this for changes they don't capture: the response schema or the policies.
CACHE_VERSION = "v2"


def normalize(text: str) -> str:
    # Extra spaces, line breaks and capitals don't change the meaning of a forwarded message.
    return " ".join(text.split()).lower()


def text_hash(text: str) -> str:
    """Hash of the normalised text alone (stored on the verdict row)."""
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()


def cache_digest(
    text: str, model_version: str, prompt_version: str, rules_version: str = ""
) -> str:
    """sha256(normalised text + model version + prompt version + rules version): a new
    model, prompt or rule set never serves an answer produced by the old one."""
    material = "\n".join((normalize(text), model_version, prompt_version, rules_version))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _key(digest: str) -> str:
    return f"verdict:{CACHE_VERSION}:{digest}"


async def get_cached(digest: str) -> AnalyzeResponse | None:
    try:
        raw = await get_redis().get(_key(digest))
    except Exception:
        logger.warning("Redis unavailable; skipping cache lookup")
        return None
    return AnalyzeResponse.model_validate_json(raw) if raw else None


async def store(digest: str, response: AnalyzeResponse) -> None:
    try:
        await get_redis().set(
            _key(digest),
            response.model_dump_json(),
            ex=get_settings().verdict_cache_ttl_seconds,
        )
    except Exception:
        logger.warning("Redis unavailable; result not cached")
