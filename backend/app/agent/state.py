"""The state that flows through the LangGraph pipeline.

Each node reads what it needs and returns only the keys it changes; LangGraph merges them.
`text` holds the RAW input only until the first node replaces it with the redacted text,
so no later node, trace span or graph output ever sees personal data.
"""

from typing import TypedDict

from app.extraction.fields import ExtractedFields
from app.rag.retriever import RetrievedChunk
from app.rules.engine import RuleHit
from app.schemas.analyze import Evidence, Path, RedFlag
from app.schemas.llm import LLMReasoning, VerdictLabel


class AnalysisState(TypedDict, total=False):
    # inputs / signals
    text: str
    fields: ExtractedFields
    rule_hits: list[RuleHit]
    ml_score: float
    retrieved: list[RetrievedChunk]
    path: Path

    # result
    verdict: VerdictLabel
    confidence: float
    red_flags: list[RedFlag]
    evidence: list[Evidence]
    evidence_note: str | None
    explanation: str
    company_claimed: str | None
    llm_used: bool
    llm_reasoning: LLMReasoning | None  # the model's answer before guardrails
    cited_chunk_ids: list[str]  # real chunk ids the LLM cited (before the citation check)
    llm_usage: dict | None  # token counts of the LLM call(s)
    guardrail_notes: list[str]
