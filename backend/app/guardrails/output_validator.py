"""Guardrail 1: the LLM's answer must parse into LLMReasoning.

On a parse/validation failure we retry ONCE with the error appended to the prompt (models
usually fix a schema mistake when told what it was). If that fails too, the caller falls
back to a verdict from the ML score, so a bad LLM answer can never break a request.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.runnables import Runnable

from app.config import Settings, get_settings
from app.llm.client import LLMBudgetExceededError
from app.schemas.llm import LLMReasoning, VerdictLabel

MAX_ATTEMPTS = 2  # first try + one retry
MAX_RED_FLAGS = 8
MAX_FLAG_CHARS = 200
MAX_EXPLANATION_CHARS = 1200


@dataclass
class ReasonerOutcome:
    reasoning: LLMReasoning | None
    attempts: int = 0
    errors: list[str] = field(default_factory=list)
    usage: dict = field(default_factory=lambda: {"input_tokens": 0, "output_tokens": 0})


def _add_usage(usage: dict, raw: object) -> None:
    metadata = getattr(raw, "usage_metadata", None) or {}
    usage["input_tokens"] += metadata.get("input_tokens", 0)
    usage["output_tokens"] += metadata.get("output_tokens", 0)


def _with_error_feedback(messages: list[BaseMessage], error: str) -> list[BaseMessage]:
    *history, last = messages
    feedback = (
        f"{last.content}\n\nYour previous answer was rejected because it did not match the "
        f"required schema: {error}\nAnswer again and follow the schema exactly."
    )
    return [*history, HumanMessage(feedback)]


def invoke_with_retry(
    model: Runnable,
    messages: list[BaseMessage],
    before_call: Callable[[], bool] = lambda: True,
) -> ReasonerOutcome:
    """`model` is a structured-output runnable returning {"raw", "parsed", "parsing_error"}.

    `before_call` is asked before every API call (the daily cap counts calls, retries
    included). If it refuses the first call, LLMBudgetExceededError is raised; if it refuses
    the retry, the outcome is returned without a valid answer."""
    outcome = ReasonerOutcome(reasoning=None)
    for attempt in range(MAX_ATTEMPTS):
        if not before_call():
            if attempt == 0:
                raise LLMBudgetExceededError("daily LLM call cap reached")
            outcome.errors.append("retry skipped: daily LLM call cap reached")
            break
        outcome.attempts += 1
        result = model.invoke(messages)
        _add_usage(outcome.usage, result.get("raw"))
        parsed, error = result.get("parsed"), result.get("parsing_error")
        if parsed is not None and error is None:
            outcome.reasoning = sanitize(parsed)
            return outcome
        message = str(error or "no structured output returned")[:500]
        outcome.errors.append(message)
        messages = _with_error_feedback(messages, message)
    return outcome


def sanitize(reasoning: LLMReasoning) -> LLMReasoning:
    """Trim overly long fields so one verbose answer can't flood the UI or the database."""
    flags = [f.strip()[:MAX_FLAG_CHARS] for f in reasoning.red_flags if f.strip()]
    return reasoning.model_copy(
        update={
            "red_flags": flags[:MAX_RED_FLAGS],
            "explanation": reasoning.explanation.strip()[:MAX_EXPLANATION_CHARS],
        }
    )


def ml_fallback_verdict(
    ml_score: float, settings: Settings | None = None
) -> tuple[VerdictLabel, float]:
    """Verdict from the ML score alone. The cut-offs follow the calibrated routing
    thresholds from metrics.json (defaults: >= 0.7 SCAM, 0.3-0.7 SUSPICIOUS, < 0.3 SAFE)."""
    s = settings or get_settings()
    if ml_score >= s.fallback_scam_threshold:
        return "SCAM", round(ml_score, 2)
    if ml_score >= s.fallback_suspicious_threshold:
        return "SUSPICIOUS", 0.5  # the model itself is unsure in this band
    return "SAFE", round(1 - ml_score, 2)
