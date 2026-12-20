"""Decide whether a case is clear enough to answer without the LLM.

The LLM is the slowest and most expensive step, so it only runs when the cheap layers
(rules + ML + retrieval) disagree or are unsure.

Clearing a message as SAFE without the LLM needs all three layers to agree, because the
ML model was trained on long US job postings and real inputs are often short Indian
WhatsApp-style messages it has never seen (domain shift): a low ML score alone is not
enough when the message looks like a known scam pattern.
"""

from app.config import Settings, get_settings
from app.rules.engine import RuleHit, has_hard_hit
from app.schemas.analyze import Path


def decide_path(
    rule_hits: list[RuleHit],
    ml_score: float,
    top_similarity: float | None,
    settings: Settings | None = None,
) -> Path:
    """`top_similarity` is the best knowledge-base match, or None if retrieval failed
    (unknown is treated as "might match")."""
    s = settings or get_settings()
    # A hard rule (asking for money/secrets) that the model agrees with, or a model that is
    # very sure on its own, is a clear scam.
    if (has_hard_hit(rule_hits) and ml_score >= s.fast_scam_ml_with_hard_rule) or (
        ml_score >= s.fast_scam_ml_alone
    ):
        return "fast_scam"
    # Clearly fine only if no rule fired, the model is confident, AND the message doesn't
    # resemble anything in the scam knowledge base.
    if (
        not rule_hits
        and ml_score <= s.fast_safe_ml_max
        and top_similarity is not None
        and top_similarity < s.rag_min_similarity
    ):
        return "fast_safe"
    return "llm"
