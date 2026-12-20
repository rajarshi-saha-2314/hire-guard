"""Report moderation: only approved scam reports are embedded and retrievable."""

import uuid

import pytest
from sqlalchemy import select

from app.db.models import KBChunk, UserReport
from app.rag.retriever import search
from app.services.reports import (
    ReportNotFoundError,
    approve_report,
    list_reports,
    reject_report,
    report_doc_id,
)

REPORTED = (
    "Earn Rs 3000 daily by liking YouTube videos. Join our Telegram task group, "
    "first pay Rs 500 to unlock premium tasks. Contact <PHONE>."
)


def add_report(db, label="scam") -> UserReport:
    report = UserReport(text_redacted=REPORTED, user_label=label)
    db.add(report)
    db.commit()
    return report


def user_report_hits(db) -> list:
    return [c for c in search(db, REPORTED, min_similarity=0.0) if c.source_type == "user_report"]


def test_new_reports_are_pending_and_not_retrievable(db_session):
    report = add_report(db_session)
    assert report.reviewed is False and report.review_status == "pending"
    assert [r.id for r in list_reports(db_session)] == [report.id]
    assert user_report_hits(db_session) == []


def test_approved_scam_report_is_embedded_and_retrievable(db_session):
    report = add_report(db_session)
    assert approve_report(db_session, report.id) >= 1

    db_session.refresh(report)
    assert report.reviewed is True and report.review_status == "approved"
    assert report.reviewed_at is not None
    assert list_reports(db_session) == []  # no longer waiting for review
    assert [r.id for r in list_reports(db_session, include_reviewed=True)] == [report.id]
    hits = user_report_hits(db_session)
    assert hits and hits[0].doc_id == report_doc_id(report.id)


def test_rejecting_removes_a_previously_approved_report(db_session):
    report = add_report(db_session)
    approve_report(db_session, report.id)
    reject_report(db_session, report.id)

    db_session.refresh(report)
    assert report.review_status == "rejected" and report.reviewed is True
    assert db_session.scalars(select(KBChunk)).all() == []
    assert user_report_hits(db_session) == []


def test_approved_legit_report_is_not_embedded(db_session):
    report = add_report(db_session, label="legit")
    assert approve_report(db_session, report.id) == 0
    assert db_session.scalars(select(KBChunk)).all() == []


def test_unknown_report_id(db_session):
    with pytest.raises(ReportNotFoundError):
        approve_report(db_session, uuid.uuid4())
