"""Retriever + ingestion against real pgvector (skipped if Postgres is unreachable)."""

from sqlalchemy import func, select

from app.db.models import KBChunk
from app.rag.retriever import search
from app.rag.store import KBDocument, existing_chunks, replace_documents
from scripts.ingest_kb import sync_source

PATTERNS = [
    KBDocument(
        doc_id="curated:fee",
        pattern_id="fee",
        source_type="curated",
        source_title="Registration fee for an internship",
        content="Registration fee for an internship. You must pay a fee to confirm the offer.",
    ),
    KBDocument(
        doc_id="curated:otp",
        pattern_id="otp",
        source_type="curated",
        source_title="OTP asked for salary account",
        content="OTP asked for salary account. The recruiter asks for your OTP and UPI PIN.",
    ),
]
EXAMPLES = [
    KBDocument(
        doc_id=f"dataset:{i}",
        source_type="dataset",
        source_title=f"Fraud example {i}",
        content=f"Pay the registration fee of {i}000 rupees to confirm your internship offer.",
    )
    for i in range(1, 6)
]


def _count(db) -> int:
    return db.scalar(select(func.count()).select_from(KBChunk))


def test_search_reserves_one_slot_for_examples(db_session):
    replace_documents(db_session, PATTERNS + EXAMPLES)
    db_session.commit()

    results = search(db_session, "pay internship registration fee", top_k=3, min_similarity=0.0)

    assert len(results) == 3
    sources = [r.source_type for r in results]
    # Five near-identical examples exist, but they can't crowd the patterns out.
    assert sources.count("dataset") == 1
    assert results[0].similarity >= results[-1].similarity
    assert "fee" in {r.pattern_id for r in results}


def test_search_applies_min_similarity(db_session):
    replace_documents(db_session, PATTERNS)
    db_session.commit()
    assert search(db_session, "pay internship fee", top_k=3, min_similarity=0.99) == []


def test_search_fills_slots_when_no_examples(db_session):
    replace_documents(db_session, PATTERNS)
    db_session.commit()
    results = search(db_session, "share otp for salary", top_k=3, min_similarity=0.0)
    assert [r.source_type for r in results] == ["curated", "curated"]
    assert results[0].pattern_id == "otp"


def test_ingestion_is_idempotent_and_removes_stale_docs(db_session):
    sync_source(db_session, "curated", PATTERNS)
    sync_source(db_session, "curated", PATTERNS)  # second run: no duplicates
    assert _count(db_session) == 2

    sync_source(db_session, "curated", PATTERNS[:1])  # one doc deleted from disk
    assert set(existing_chunks(db_session, "curated")) == {"curated:fee"}


def test_changed_document_is_replaced(db_session):
    sync_source(db_session, "curated", PATTERNS)
    edited = KBDocument(**{**PATTERNS[0].__dict__, "content": "Edited text about fees."})
    sync_source(db_session, "curated", [edited, PATTERNS[1]])
    assert existing_chunks(db_session, "curated")["curated:fee"] == ["Edited text about fees."]
    assert _count(db_session) == 2
