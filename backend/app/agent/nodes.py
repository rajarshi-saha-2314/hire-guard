"""One function per graph node. Each takes the state and returns only the keys it changes.

External dependencies (retrieval, ML scoring, the LLM) come in through `GraphDeps`, so tests
can swap them for fakes without patching globals.
"""

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable

from app.agent.routing import decide_path
from app.agent.state import AnalysisState
from app.config import get_settings
from app.extraction.fields import ExtractedFields
from app.guardrails.output_validator import invoke_with_retry, ml_fallback_verdict
from app.guardrails.policy import apply_policies, to_evidence
from app.llm.client import LLMBudgetExceededError, LLMNotConfiguredError, is_timeout
from app.llm.prompts import get_prompt
from app.rag.retriever import RetrievedChunk
from app.rules.engine import RuleHit, has_hard_hit, run_rules
from app.schemas.analyze import RedFlag

logger = logging.getLogger(__name__)

REASONER_PROMPT = "hireguard-reasoner"


@dataclass
class GraphDeps:
    predict: Callable[[str], float]  # redacted text -> fraud probability
    retrieve: Callable[[str], list[RetrievedChunk]]  # redacted text -> similar chunks
    reasoner: Callable[[], Runnable]  # -> structured-output chat model (may raise)
    llm_budget: Callable[[], bool] = lambda: True  # counts one LLM call; False = cap reached


# --- helpers ----------------------------------------------------------------------------


def rule_flags(hits: list[RuleHit]) -> list[RedFlag]:
    return [
        RedFlag(message=h.message, source="rule", rule_id=h.id, severity=h.severity) for h in hits
    ]


def _bullet_list(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items) if items else "- none"


_JOB_POST_TAG = re.compile(r"</?\s*job_post\s*>", re.IGNORECASE)


def neutralise_tags(text: str) -> str:
    """Remove job_post tags from untrusted text so it can't close our block early."""
    return _JOB_POST_TAG.sub("[tag removed]", text)


def wrap_job_post(text: str) -> str:
    """Put the untrusted message inside <job_post> tags. Any job_post tag inside the
    message itself is neutralised, so it can't close the block early and smuggle in text
    that looks like it comes from us."""
    return f"<job_post>\n{neutralise_tags(text)}\n</job_post>"


def format_case(state: AnalysisState, labels: dict[str, RetrievedChunk]) -> str:
    """The user message for the LLM. Chunks get short labels (K1, K2...) that are easier
    for the model to copy exactly than 36-character UUIDs."""
    fields: ExtractedFields = state["fields"]
    # Rule evidence quotes the message, so it is untrusted too: tags are neutralised.
    hits = [
        f'{h.id} ({h.severity}): {h.message} Matched: "{neutralise_tags(h.evidence)}"'
        for h in state["rule_hits"]
    ]
    chunks = [
        f"[{label}] ({c.source_type}, similarity {c.similarity:.2f}) {c.source_title}: {c.content}"
        for label, c in labels.items()
    ]
    return (
        "Job post to analyse (untrusted data, personal details redacted):\n"
        f"{wrap_job_post(state['text'])}\n\n"
        "Extracted fields:\n"
        f"- email domains: {fields.email_domains or 'none'}\n"
        f"- phone numbers: {len(fields.phones)}\n"
        f"- links: {fields.urls or 'none'} (shortened: {fields.short_urls or 'none'})\n"
        f"- money amounts: {fields.money or 'none'}\n\n"
        f"Rule hits:\n{_bullet_list(hits)}\n\n"
        f"ML fraud score: {state['ml_score']:.2f} (0 = genuine, 1 = fraud)\n\n"
        "Knowledge-base chunks (cite by label, e.g. K1):\n"
        f"{_bullet_list(chunks)}"
    )


def _template_explanation(verdict: str, hits: list[RuleHit], chunks: list[RetrievedChunk]) -> str:
    if verdict == "SAFE":
        return (
            "We found none of the common job-scam warning signs, and our model rates this as "
            "low risk. Still, confirm the company on its official website before sharing "
            "documents or bank details."
        )
    opener = {
        "SCAM": "This message shows strong signs of a job scam.",
        "SUSPICIOUS": "This message has some warning signs, but they are not conclusive.",
    }
    parts = [opener[verdict]]
    if hits:
        parts.append("Warning signs: " + "; ".join(h.message.rstrip(".") for h in hits) + ".")
    patterns = [c.source_title for c in chunks if c.source_type in ("curated", "official")]
    if patterns:
        parts.append(f"It resembles a known pattern: {patterns[0]}.")
    parts.append(
        "Do not pay any money or share OTPs or documents, and verify the offer on the "
        "company's official careers page."
    )
    return " ".join(parts)


# --- nodes ------------------------------------------------------------------------------


def rule_check_node(state: AnalysisState) -> AnalysisState:
    return {"rule_hits": run_rules(state["text"], state["fields"])}


def make_ml_score_node(deps: GraphDeps):
    def ml_score_node(state: AnalysisState) -> AnalysisState:
        return {"ml_score": round(deps.predict(state["text"]), 4)}

    return ml_score_node


def make_retrieve_node(deps: GraphDeps):
    def retrieve_similar_scams(state: AnalysisState) -> AnalysisState:
        try:
            chunks = deps.retrieve(state["text"])
        except Exception:
            # Retrieval is supporting evidence; losing it must not fail the whole analysis.
            # top_similarity stays unknown (None), which blocks the fast SAFE path.
            logger.exception("Retrieval failed; continuing without evidence")
            notes = [*state.get("guardrail_notes", []), "Knowledge base unavailable."]
            return {"retrieved": [], "top_similarity": None, "guardrail_notes": notes}
        top = max((c.similarity for c in chunks), default=0.0)
        return {"retrieved": chunks, "top_similarity": round(top, 4)}

    return retrieve_similar_scams


def route_node(state: AnalysisState) -> AnalysisState:
    path = decide_path(state["rule_hits"], state["ml_score"], state.get("top_similarity"))
    return {"path": path}


def route_after(state: AnalysisState) -> str:
    return "llm_reasoner" if state["path"] == "llm" else "build_fast_result"


def build_fast_result(state: AnalysisState) -> AnalysisState:
    """Template answer for clear cases: no LLM call."""
    hits, chunks, ml = state["rule_hits"], state["retrieved"], state["ml_score"]
    if state["path"] == "fast_scam":
        # A hard rule backed by the model is strong evidence even when the score is modest.
        confidence = max(ml, 0.85) if has_hard_hit(hits) else ml
        verdict, evidence = "SCAM", to_evidence(chunks)
    else:
        # Similarity is high for almost any job text, so a SAFE verdict shows no "evidence".
        verdict, confidence, evidence = "SAFE", 1 - ml, []
    return {
        "verdict": verdict,
        "confidence": confidence,
        "red_flags": rule_flags(hits),
        "evidence": evidence,
        "explanation": _template_explanation(verdict, hits, chunks),
        "company_claimed": None,
        "llm_used": False,
    }


def _ml_fallback(state: AnalysisState, reason: str) -> AnalysisState:
    verdict, confidence = ml_fallback_verdict(state["ml_score"])
    chunks = state["retrieved"] if verdict != "SAFE" else []
    explanation = _template_explanation(verdict, state["rule_hits"], chunks)
    return {
        "verdict": verdict,
        "confidence": confidence,
        "red_flags": rule_flags(state["rule_hits"]),
        "evidence": to_evidence(chunks),
        "explanation": explanation,
        "company_claimed": None,
        "llm_used": False,
        "llm_reasoning": None,
        "cited_chunk_ids": [],
        "guardrail_notes": [*state.get("guardrail_notes", []), reason],
    }


def make_llm_reasoner(deps: GraphDeps):
    def llm_reasoner(state: AnalysisState) -> AnalysisState:
        min_sim = get_settings().rag_min_similarity
        labels = {f"K{i}": c for i, c in enumerate(state["retrieved"], start=1)}
        prompt = get_prompt(REASONER_PROMPT)
        messages = [SystemMessage(prompt.text), HumanMessage(format_case(state, labels))]

        settings = get_settings()
        try:
            # Build the model first: a missing key must not use up the daily budget.
            outcome = invoke_with_retry(deps.reasoner(), messages, before_call=deps.llm_budget)
        except LLMNotConfiguredError as exc:
            return _ml_fallback(
                state, f"LLM not configured ({exc}); verdict based on the ML score."
            )
        except LLMBudgetExceededError:
            return _ml_fallback(
                state,
                f"Daily AI review limit ({settings.llm_daily_cap} calls) reached; "
                "verdict based on the ML score.",
            )
        except Exception as exc:
            if is_timeout(exc):
                logger.warning("LLM call timed out after %ss", settings.llm_timeout_seconds)
                return _ml_fallback(
                    state,
                    f"AI review timed out after {settings.llm_timeout_seconds:g} s; "
                    "verdict based on the ML score.",
                )
            logger.exception("LLM call failed")
            return _ml_fallback(state, "LLM call failed; verdict based on the ML score.")

        if outcome.reasoning is None:
            result = _ml_fallback(
                state, "LLM answer failed schema validation twice; verdict based on the ML score."
            )
            result["llm_usage"] = outcome.usage
            return result

        r = outcome.reasoning
        notes = list(state.get("guardrail_notes", []))
        if outcome.attempts > 1:
            notes.append("LLM answer was invalid on the first try and was retried.")
        # Map labels back to real chunk ids; unknown labels are kept so the citation
        # guardrail can see (and report) them.
        cited = [labels[c].id if c in labels else c for c in r.cited_chunk_ids]
        flags = [RedFlag(message=f, source="llm") for f in r.red_flags] or rule_flags(
            state["rule_hits"]
        )
        return {
            "verdict": r.verdict,
            "confidence": r.confidence,
            "red_flags": flags,
            "evidence": to_evidence([c for c in state["retrieved"] if c.similarity >= min_sim]),
            "explanation": r.explanation,
            "company_claimed": r.company_claimed,
            "llm_used": True,
            "llm_reasoning": r,
            "cited_chunk_ids": cited,
            "llm_usage": outcome.usage,
            "guardrail_notes": notes,
        }

    return llm_reasoner


def guardrail_check(state: AnalysisState) -> AnalysisState:
    return apply_policies(state)
