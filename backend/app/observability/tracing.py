"""LangFuse integration. Everything here is a no-op when LangFuse keys are missing,
so the app works the same with or without observability configured."""

import logging
from functools import lru_cache

from langfuse import Langfuse

from app.config import get_settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_langfuse() -> Langfuse | None:
    settings = get_settings()
    if not settings.langfuse_enabled:
        return None
    return Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_host,
        environment=settings.app_env,
    )
