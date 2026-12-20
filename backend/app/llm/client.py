"""Provider-agnostic chat model factory. LLM_PROVIDER picks Anthropic (default) or OpenAI.

The rest of the app only sees LangChain's `BaseChatModel`, so switching provider is a
config change, not a code change.
"""

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from app.config import get_settings


class LLMNotConfiguredError(RuntimeError):
    """Raised when the selected provider has no API key; callers fall back to the ML verdict."""


class LLMBudgetExceededError(RuntimeError):
    """Raised when today's LLM call cap is used up; callers fall back to the ML verdict."""


def is_timeout(exc: BaseException) -> bool:
    """True for provider SDK / httpx timeouts (e.g. anthropic.APITimeoutError)."""
    while exc is not None:
        if isinstance(exc, TimeoutError) or "Timeout" in type(exc).__name__:
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def get_chat_model() -> BaseChatModel:
    settings = get_settings()
    provider = settings.llm_provider.lower()

    if provider == "anthropic":
        if not settings.anthropic_api_key:
            raise LLMNotConfiguredError("ANTHROPIC_API_KEY is not set")
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=settings.llm_model,
            api_key=settings.anthropic_api_key,
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,  # rate limits / 5xx, with backoff
            effort=settings.llm_effort,
        )

    if provider == "openai":
        if not settings.openai_api_key:
            raise LLMNotConfiguredError("OPENAI_API_KEY is not set")
        if settings.llm_model.startswith("claude"):
            raise LLMNotConfiguredError("LLM_PROVIDER=openai needs an OpenAI model in LLM_MODEL")
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.llm_model,
            api_key=settings.openai_api_key,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )

    raise LLMNotConfiguredError(f"Unknown LLM_PROVIDER {settings.llm_provider!r}")


def get_structured_model(schema: type[BaseModel]) -> Runnable:
    """Chat model that must answer in `schema`.

    method="json_schema" uses the provider's native structured outputs (the response is
    constrained to the schema) rather than a forced tool call. include_raw=True returns
    {"raw", "parsed", "parsing_error"} instead of raising, so the guardrail can retry once
    with the error message and still read token usage from the raw message.
    """
    return get_chat_model().with_structured_output(schema, method="json_schema", include_raw=True)
