"""Runs every rule in rules/patterns.py over a text and returns the ones that fired."""

import re

from pydantic import BaseModel

from app.extraction.fields import ExtractedFields, extract_fields
from app.rules.patterns import RULES, Rule, Severity

# A negation word shortly before a match, in the same sentence, cancels it:
# "There is no registration fee", "We will never ask for your OTP".
_NEGATION_RE = re.compile(
    r"\b(?:no|never|not|without|zero|don'?t|doesn'?t|won'?t|free\s+of)\b", re.IGNORECASE
)
_NEGATION_WINDOW = 40  # characters to look back
_SENTENCE_BREAK_RE = re.compile(r"[.!?\n]")


class RuleHit(BaseModel):
    id: str
    severity: Severity
    message: str
    evidence: str  # the matched snippet (from redacted text, so safe to show and store)


def _is_negated(text: str, match_start: int) -> bool:
    window = text[max(0, match_start - _NEGATION_WINDOW) : match_start]
    # Only look inside the current sentence.
    window = _SENTENCE_BREAK_RE.split(window)[-1]
    return bool(_NEGATION_RE.search(window))


def _match_rule(rule: Rule, text: str, fields: ExtractedFields) -> str | None:
    if rule.check is not None:
        return rule.check(text, fields)
    for pattern in rule.patterns:
        for match in pattern.finditer(text):
            if rule.negatable and _is_negated(text, match.start()):
                continue
            return match.group(0)
    return None


def run_rules(text: str, fields: ExtractedFields | None = None) -> list[RuleHit]:
    fields = fields if fields is not None else extract_fields(text)
    hits = []
    for rule in RULES:
        evidence = _match_rule(rule, text, fields)
        if evidence is not None:
            hits.append(
                RuleHit(
                    id=rule.id,
                    severity=rule.severity,
                    message=rule.message,
                    evidence=evidence.strip()[:200],
                )
            )
    return hits


def has_hard_hit(hits: list[RuleHit]) -> bool:
    return any(hit.severity == "hard" for hit in hits)
