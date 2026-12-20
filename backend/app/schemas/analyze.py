"""Public API schemas for /api/analyze (mirrored in frontend/lib/types.ts)."""

import uuid
from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.llm import VerdictLabel

Path = Literal["fast_scam", "fast_safe", "llm"]


class AnalyzeRequest(BaseModel):
    text: str = Field(min_length=20, max_length=10_000, description="Job post or offer message")


class RedFlag(BaseModel):
    message: str
    source: Literal["rule", "llm"]
    rule_id: str | None = None
    severity: Literal["hard", "soft"] | None = None


class Evidence(BaseModel):
    chunk_id: str
    title: str
    source_type: str  # curated | dataset | official | user_report
    source_url: str | None = None  # only real, stored URLs; never generated
    snippet: str
    similarity: float


class AnalyzeResponse(BaseModel):
    verdict_id: uuid.UUID | None = None
    verdict: VerdictLabel
    confidence: float
    red_flags: list[RedFlag]
    evidence: list[Evidence]
    evidence_note: str | None = None  # shown when no known pattern supports the verdict
    explanation: str
    path: Path
    llm_used: bool
    ml_score: float
    guardrail_notes: list[str] = Field(default_factory=list)
    company_claimed: str | None = None
    cached: bool = False
    trace_id: str | None = None
