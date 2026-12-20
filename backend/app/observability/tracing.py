"""LangFuse integration. Everything here is a no-op when LangFuse keys are missing,
so the app works the same with or without observability configured.

Each analysis becomes one trace: a root "analyze" span, the LangGraph node spans under it
(via the LangChain callback handler, which also records LLM tokens and cost), and one
event per guardrail override.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from langfuse import Langfuse, propagate_attributes

from app.config import get_settings
from app.guardrails.pii import redact_pii

logger = logging.getLogger(__name__)


def mask_pii(*, data: Any, **kwargs: Any) -> Any:
    """Applied by LangFuse to every input/output before it leaves the server.

    The analyzer redacts the message before the graph runs, so this is a second line of
    defence: anything that slips through (e.g. PII the LLM repeats) is masked too."""
    if isinstance(data, str):
        return redact_pii(data)
    if isinstance(data, dict):
        return {k: mask_pii(data=v) for k, v in data.items()}
    if isinstance(data, list | tuple):
        return [mask_pii(data=v) for v in data]
    return data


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
        mask=mask_pii,
    )


@dataclass
class AnalysisTrace:
    callbacks: list  # pass to graph.invoke(config={"callbacks": ...})
    trace_id: str | None = None
    span: Any = None

    def record_result(self, state: dict) -> None:
        if self.span is None:
            return
        notes = state.get("guardrail_notes", [])
        for note in notes:
            self.span.create_event(name="guardrail_override", metadata={"note": note})
        self.span.update(
            output={"verdict": state.get("verdict"), "confidence": state.get("confidence")},
            metadata={
                "path": state.get("path"),
                "llm_used": state.get("llm_used"),
                "ml_score": state.get("ml_score"),
                "top_similarity": state.get("top_similarity"),
                "rule_hits": [h.id for h in state.get("rule_hits", [])],
                "guardrail_notes": notes,
                "llm_usage": state.get("llm_usage"),
            },
        )


@contextmanager
def trace_analysis() -> Iterator[AnalysisTrace]:
    langfuse = get_langfuse()
    if langfuse is None:
        yield AnalysisTrace(callbacks=[])
        return

    from langfuse.langchain import CallbackHandler

    with (
        langfuse.start_as_current_observation(name="analyze", as_type="chain") as span,
        propagate_attributes(trace_name="hireguard-analyze", tags=["hireguard"]),
    ):
        yield AnalysisTrace(
            callbacks=[CallbackHandler()],
            trace_id=langfuse.get_current_trace_id(),
            span=span,
        )


def flush() -> None:
    langfuse = get_langfuse()
    if langfuse is not None:
        langfuse.flush()
