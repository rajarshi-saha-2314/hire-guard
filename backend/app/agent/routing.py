"""Decide whether a case is clear enough to answer without the LLM.

The LLM is the slowest and most expensive step, so it only runs when the cheap layers
(rules + ML) disagree or are unsure.
"""

from app.config import Settings, get_settings
from app.rules.engine import RuleHit, has_hard_hit
from app.schemas.analyze import Path


def decide_path(
    rule_hits: list[RuleHit], ml_score: float, settings: Settings | None = None
) -> Path:
    s = settings or get_settings()
    # A hard rule (asking for money/secrets) that the model agrees with, or a model that is
    # very sure on its own, is a clear scam.
    if (has_hard_hit(rule_hits) and ml_score >= s.fast_scam_ml_with_hard_rule) or (
        ml_score >= s.fast_scam_ml_alone
    ):
        return "fast_scam"
    # Nothing suspicious at all and a confident model: clearly fine.
    if not rule_hits and ml_score <= s.fast_safe_ml_max:
        return "fast_safe"
    return "llm"
