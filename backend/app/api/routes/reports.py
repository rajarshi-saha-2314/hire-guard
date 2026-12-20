"""User feedback: "report this as a scam" (or "this is legit"), and fetching past verdicts."""

import uuid
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.api.deps import db_session
from app.cache.rate_limit import enforce_rate_limit
from app.db.models import UserReport, Verdict
from app.guardrails.pii import redact_pii
from app.schemas.analyze import AnalyzeResponse
from app.services.analyzer import verdict_to_response

router = APIRouter(prefix="/api", tags=["reports"])


class ReportRequest(BaseModel):
    text: str = Field(min_length=20, max_length=10_000)
    user_label: Literal["scam", "legit"]
    verdict_id: uuid.UUID | None = None


class ReportResponse(BaseModel):
    id: uuid.UUID
    # Reports are reviewed by a human before they can influence future verdicts.
    review_status: Literal["pending"] = "pending"


def save_report(db: Session, body: ReportRequest) -> ReportResponse:
    if body.verdict_id is not None and db.get(Verdict, body.verdict_id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "verdict_id not found")

    report = UserReport(
        text_redacted=redact_pii(body.text),  # never store the raw message
        user_label=body.user_label,
        verdict_id=body.verdict_id,
        reviewed=False,  # stays out of the knowledge base until approved
        review_status="pending",
    )
    db.add(report)
    db.commit()
    return ReportResponse(id=report.id)


@router.post(
    "/reports",
    response_model=ReportResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(enforce_rate_limit)],
)
async def create_report(body: ReportRequest, db: Session = Depends(db_session)) -> ReportResponse:
    return await run_in_threadpool(save_report, db, body)


@router.get("/verdicts/{verdict_id}", response_model=AnalyzeResponse)
async def get_verdict(verdict_id: uuid.UUID, db: Session = Depends(db_session)) -> AnalyzeResponse:
    row = await run_in_threadpool(db.get, Verdict, verdict_id)
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Verdict not found")
    return verdict_to_response(row)
