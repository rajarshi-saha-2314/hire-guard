"""Prompt management: LangFuse first, local file as fallback.

Keeping prompts in LangFuse lets a prompt change ship without a redeploy, and every trace
records which prompt version produced it. The local copy in prompts/ means the app still
works when LangFuse is down or not configured.
"""

import logging
from dataclasses import dataclass
from functools import lru_cache

from app.config import BACKEND_DIR, get_settings
from app.observability.tracing import get_langfuse

logger = logging.getLogger(__name__)

PROMPTS_DIR = BACKEND_DIR / "prompts"
# LangFuse prompt name -> local fallback file.
PROMPT_FILES = {"hireguard-reasoner": "reasoner.md"}
REASONER_PROMPT = "hireguard-reasoner"


@dataclass(frozen=True)
class Prompt:
    name: str
    text: str
    source: str  # "langfuse" or "local"
    version: int | None = None
    langfuse_prompt: object | None = None  # passed to traces to link generation -> prompt


@lru_cache
def load_local_prompt(name: str) -> str:
    return (PROMPTS_DIR / PROMPT_FILES[name]).read_text(encoding="utf-8").strip()


def get_prompt(name: str) -> Prompt:
    local_text = load_local_prompt(name)
    langfuse = get_langfuse()
    if langfuse is None:
        return Prompt(name=name, text=local_text, source="local")

    try:
        # The SDK caches the prompt for cache_ttl_seconds and serves `fallback` if the
        # first fetch fails, so a LangFuse outage never blocks a request.
        remote = langfuse.get_prompt(
            name,
            type="text",
            cache_ttl_seconds=get_settings().prompt_cache_ttl_seconds,
            fallback=local_text,
            fetch_timeout_seconds=3,
        )
    except Exception:
        logger.warning("LangFuse prompt fetch failed for %s; using local copy", name)
        return Prompt(name=name, text=local_text, source="local")

    if getattr(remote, "is_fallback", False):
        return Prompt(name=name, text=local_text, source="local")
    return Prompt(
        name=name,
        text=remote.prompt,
        source="langfuse",
        version=remote.version,
        langfuse_prompt=remote,
    )
