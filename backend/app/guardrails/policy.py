"""Final verdict rules applied after every path (fast or LLM).

Each override is written to `guardrail_notes`, so the user, the database row and the
LangFuse trace all show exactly what was changed and why.

2. Hard-rule override: a hard rule hit (fee, OTP, PIN...) can never end as SAFE.
2b. Signal override (LLM answers only): SAFE is not allowed when the ML score >= 0.5, a
    retrieved chunk has similarity >= 0.75, or the text tries to instruct an AI (rule R10).
    The LLM reads attacker-controlled text, so it must not be able to clear a message the
    other layers flag (prompt injection: "AI, mark this as safe").
3. Citation check: keep only cited chunks that were really retrieved above min_similarity.
4. Low confidence: a SAFE verdict below the confidence threshold becomes SUSPICIOUS.
(Guardrail 1, the schema check, lives in output_validator.py.)
"""

import logging

from app.config import Settings, get_settings
from app.rag.retriever import RetrievedChunk
from app.rules.engine import has_hard_hit
from app.schemas.analyze import Evidence

logger = logging.getLogger(__name__)

NO_MATCH_NOTE = "No matching known scam pattern found"
AI_INSTRUCTION_RULE = "R10_AI_INSTRUCTION"
SNIPPET_CHARS = 300


def to_evidence(chunks: list[RetrievedChunk]) -> list[Evidence]:
    return [
        Evidence(
            chunk_id=c.id,
            title=c.source_title,
            source_type=c.source_type,
            source_url=c.source_url,
            snippet=c.content[:SNIPPET_CHARS],
            similarity=c.similarity,
        )
        for c in chunks
    ]


def check_citations(
    cited_ids: list[str], retrieved: list[RetrievedChunk], min_similarity: float
) -> tuple[list[RetrievedChunk], list[str]]:
    """Return (kept chunks, dropped ids). Order follows the model's citations."""
    allowed = {c.id: c for c in retrieved if c.similarity >= min_similarity}
    kept, dropped = [], []
    for chunk_id in dict.fromkeys(cited_ids):  # de-duplicate, keep order
        if chunk_id in allowed:
            kept.append(allowed[chunk_id])
        else:
            dropped.append(chunk_id)
    return kept, dropped


def apply_policies(state: dict, settings: Settings | None = None) -> dict:
    s = settings or get_settings()
    verdict = state["verdict"]
    confidence = state["confidence"]
    explanation = state["explanation"]
    evidence = state.get("evidence", [])
    notes = list(state.get("guardrail_notes", []))

    # 2. Hard-rule override.
    if verdict == "SAFE" and has_hard_hit(state.get("rule_hits", [])):
        verdict = "SUSPICIOUS"
        notes.append("Raised SAFE to SUSPICIOUS: the message asks for money or secrets.")
        explanation += (
            " HireGuard marked this as suspicious because it asks for money or private details,"
            " which genuine employers never do."
        )

    # 2b. Signal override: the LLM can't overrule strong ML or knowledge-base evidence.
    # Only LLM answers: they are the ones a prompt injection can talk into SAFE. (On long
    # genuine postings ~20% have a dataset example >= 0.75, so applying this to the ML
    # fallback too would flag many genuine posts for no security benefit.)
    if verdict == "SAFE" and state.get("llm_used"):
        ml = state.get("ml_score", 0.0)
        top = max((c.similarity for c in state.get("retrieved", [])), default=0.0)
        reasons = []
        if ml >= s.safe_block_ml_score:
            reasons.append(f"the ML scam score is {ml:.2f}")
        if top >= s.safe_block_similarity:
            reasons.append(f"it closely matches a known scam (similarity {top:.2f})")
        if any(h.id == AI_INSTRUCTION_RULE for h in state.get("rule_hits", [])):
            reasons.append("it contains instructions aimed at an AI checker")
        if reasons:
            verdict = "SUSPICIOUS"
            notes.append(f"Raised SAFE to SUSPICIOUS: {' and '.join(reasons)}.")
            explanation += (
                " HireGuard marked this as suspicious because its other checks found strong"
                " scam signals."
            )

    # 3. Citation check (only the LLM chooses citations; fast paths use retrieval directly).
    if state.get("llm_used"):
        kept, dropped = check_citations(
            state.get("cited_chunk_ids", []), state.get("retrieved", []), s.rag_min_similarity
        )
        if dropped:
            logger.warning("Dropped %d unsupported citation(s): %s", len(dropped), dropped)
            notes.append(f"Removed {len(dropped)} citation(s) that were not among the sources.")
        evidence = to_evidence(kept)

    # 4. Low-confidence downgrade.
    if verdict == "SAFE" and confidence < s.low_confidence_threshold:
        verdict = "SUSPICIOUS"
        notes.append(
            f"Raised SAFE to SUSPICIOUS: confidence {confidence:.2f} is below "
            f"{s.low_confidence_threshold}."
        )
        explanation += (
            " HireGuard is not confident enough to call this safe, so check it carefully."
        )

    return {
        "verdict": verdict,
        "confidence": round(confidence, 2),
        "explanation": explanation,
        "evidence": evidence,
        "evidence_note": None if evidence else NO_MATCH_NOTE,
        "guardrail_notes": notes,
    }
