"""User reports: store them for review, and approve or reject them later.

A report never touches the knowledge base when it is submitted. Only an approved scam
report is embedded (as a `user_report` example), so retrieval can't be poisoned by
someone submitting fake "scam" reports in bulk.
"""

import uuid
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import UserReport
from app.rag.store import KBDocument, delete_documents, replace_documents

REPORT_TITLE = "Scam message reported by a HireGuard user"


class ReportNotFoundError(LookupError):
    pass


def report_doc_id(report_id: uuid.UUID) -> str:
    return f"user_report:{report_id}"


def list_reports(db: Session, *, include_reviewed: bool = False) -> list[UserReport]:
    query = select(UserReport).order_by(UserReport.created_at)
    if not include_reviewed:
        query = query.where(UserReport.reviewed.is_(False))
    return list(db.scalars(query))


def _get(db: Session, report_id: uuid.UUID) -> UserReport:
    report = db.get(UserReport, report_id)
    if report is None:
        raise ReportNotFoundError(str(report_id))
    return report


def _mark(report: UserReport, status: str) -> None:
    report.reviewed = True
    report.review_status = status
    report.reviewed_at = datetime.now(UTC)


def approve_report(db: Session, report_id: uuid.UUID) -> int:
    """Approve a report. Scam reports are embedded into the knowledge base; approved
    "legit" reports are kept as labelled feedback only. Returns the chunks written."""
    report = _get(db, report_id)
    _mark(report, "approved")
    written = 0
    if report.user_label == "scam":
        doc = KBDocument(
            doc_id=report_doc_id(report.id),
            source_type="user_report",
            source_title=REPORT_TITLE,
            content=report.text_redacted,
        )
        written = replace_documents(db, [doc])
    db.commit()
    return written


def reject_report(db: Session, report_id: uuid.UUID) -> None:
    """Reject a report and remove it from the knowledge base if it was approved before."""
    report = _get(db, report_id)
    _mark(report, "rejected")
    delete_documents(db, [report_doc_id(report.id)])
    db.commit()
