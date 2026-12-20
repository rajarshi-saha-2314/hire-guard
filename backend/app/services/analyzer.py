"""The request flow for /api/analyze: cache lookup -> graph -> persist -> cache store.

The graph, ML model, embedder and database driver are synchronous and partly CPU-bound,
so they run in a worker thread; the event loop stays free for other requests.
"""

import logging
import uuid

from fastapi.concurrency import run_in_threadpool

from app.agent.graph import get_graph
from app.cache import verdict_cache
from app.db.models import Verdict
from app.db.session import SessionLocal
from app.observability.tracing import trace_analysis
from app.schemas.analyze import AnalyzeResponse

logger = logging.getLogger(__name__)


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
        input_redacted=state["text"],  # the graph replaced the raw text in its first node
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


def run_pipeline(text: str, digest: str) -> AnalyzeResponse:
    with trace_analysis() as trace:
        state = get_graph().invoke({"text": text}, config={"callbacks": trace.callbacks})
        trace.record_result(state)
    response = build_response(state, trace.trace_id)
    response.verdict_id = persist(state, response, digest)
    return response


async def analyze(text: str) -> AnalyzeResponse:
    digest = verdict_cache.text_hash(text)

    cached = await verdict_cache.get_cached(digest)
    if cached is not None:
        return cached.model_copy(update={"cached": True})

    response = await run_in_threadpool(run_pipeline, text, digest)
    await verdict_cache.store(digest, response)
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
