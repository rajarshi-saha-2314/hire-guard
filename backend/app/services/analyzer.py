"""The request flow for /api/analyze: redact -> cache lookup -> graph -> persist -> cache.

Personal data is removed first, before anything else sees the message: the cache key, the
graph's input (which the LangFuse callback records), the database row and the trace all
only ever hold the redacted text.

The graph, ML model, embedder and database driver are synchronous and partly CPU-bound,
so they run in a worker thread; the event loop stays free for other requests.
"""

import logging
import uuid

from fastapi.concurrency import run_in_threadpool

from app.agent.graph import get_graph
from app.agent.state import AnalysisState
from app.cache import verdict_cache
from app.db.models import Verdict
from app.db.session import SessionLocal
from app.extraction.fields import extract_fields
from app.guardrails.pii import redact_pii
from app.observability.tracing import trace_analysis
from app.schemas.analyze import AnalyzeResponse
from app.services.versions import current_versions

logger = logging.getLogger(__name__)


def prepare_input(raw_text: str) -> AnalysisState:
    """The graph's input: redacted text plus the fields extracted from it. The raw text
    never goes further than this function."""
    text = redact_pii(raw_text)
    return {"text": text, "fields": extract_fields(text), "guardrail_notes": []}


def build_response(state: dict, trace_id: str | None) -> AnalyzeResponse:
    return AnalyzeResponse(
        verdict=state["verdict"],
        confidence=state["confidence"],
        red_flags=state["red_flags"],
        evidence=state["evidence"],
        evidence_note=state.get("evidence_note"),
        explanation=state["explanation"],
        path=state["path"],
        llm_used=state["llm_used"],
        ml_score=state["ml_score"],
        guardrail_notes=state.get("guardrail_notes", []),
        company_claimed=state.get("company_claimed"),
        trace_id=trace_id,
    )


def persist(state: dict, response: AnalyzeResponse, digest: str) -> uuid.UUID:
    row = Verdict(
        text_hash=digest,
        input_redacted=state["text"],  # redacted in prepare_input before the graph ran
        verdict=response.verdict,
        confidence=response.confidence,
        rule_hits=[hit.model_dump() for hit in state["rule_hits"]],
        ml_score=response.ml_score,
        path=response.path,
        red_flags=[flag.model_dump() for flag in response.red_flags],
        evidence=[item.model_dump() for item in response.evidence],
        explanation=response.explanation,
        llm_used=response.llm_used,
        guardrail_notes=response.guardrail_notes,
        company_claimed=response.company_claimed,
        trace_id=response.trace_id,
    )
    with SessionLocal() as db:
        db.add(row)
        db.commit()
        return row.id


def run_pipeline(graph_input: AnalysisState, digest: str) -> AnalyzeResponse:
    with trace_analysis() as trace:
        state = get_graph().invoke(graph_input, config={"callbacks": trace.callbacks})
        trace.record_result(state)
    response = build_response(state, trace.trace_id)
    response.verdict_id = persist(state, response, digest)
    return response


def is_cacheable(response: AnalyzeResponse) -> bool:
    """A stand-in verdict is not cached.

    When the LLM path is taken but the LLM did not answer (no key, no credit, timeout, daily
    cap, invalid output), the ML fallback is served for this request only. Caching it would
    keep serving the weaker verdict for the whole TTL after the LLM is back.
    """
    return not (response.path == "llm" and not response.llm_used)


async def analyze(raw_text: str) -> AnalyzeResponse:
    graph_input = prepare_input(raw_text)
    text = graph_input["text"]
    versions = await run_in_threadpool(current_versions)  # may read LangFuse's prompt cache
    key = verdict_cache.cache_digest(text, versions.model, versions.prompt, versions.rules)

    cached = await verdict_cache.get_cached(key)
    if cached is not None:
        return cached.model_copy(update={"cached": True})

    response = await run_in_threadpool(run_pipeline, graph_input, verdict_cache.text_hash(text))
    if is_cacheable(response):
        await verdict_cache.store(key, response)
    return response


def verdict_to_response(row: Verdict) -> AnalyzeResponse:
    return AnalyzeResponse(
        verdict_id=row.id,
        verdict=row.verdict,
        confidence=row.confidence,
        red_flags=row.red_flags,
        evidence=row.evidence,
        evidence_note=None if row.evidence else "No matching known scam pattern found",
        explanation=row.explanation,
        path=row.path,
        llm_used=row.llm_used,
        ml_score=row.ml_score,
        guardrail_notes=row.guardrail_notes,
        company_claimed=row.company_claimed,
        trace_id=row.trace_id,
    )
