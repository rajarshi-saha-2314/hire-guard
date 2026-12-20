"""Integration tests against the real Postgres + pgvector (skipped if not reachable)."""

import fakeredis
from fastapi.testclient import TestClient
from sqlalchemy import select, text

from app.cache.redis_client import set_redis
from app.db.models import KBChunk, UserReport, Verdict


def _verdict(**overrides) -> Verdict:
    data = dict(
        text_hash="a" * 64,
        input_redacted="Pay a registration fee. Contact <EMAIL@gmail.com>",
        verdict="SCAM",
        confidence=0.93,
        rule_hits=[{"id": "R1_FEE_REQUEST", "severity": "hard"}],
        ml_score=0.88,
        path="fast_scam",
        red_flags=["Asks for a registration fee"],
        evidence=[],
        explanation="This offer asks you to pay money.",
        llm_used=False,
    )
    data.update(overrides)
    return Verdict(**data)


def test_vector_extension_and_hnsw_index_exist(db_session):
    ext = db_session.execute(text("SELECT 1 FROM pg_extension WHERE extname = 'vector'")).scalar()
    assert ext == 1
    indexdef = db_session.execute(
        text("SELECT indexdef FROM pg_indexes WHERE indexname = 'ix_kb_chunks_embedding_hnsw'")
    ).scalar()
    assert "hnsw" in indexdef and "vector_cosine_ops" in indexdef


def test_verdict_and_report_round_trip(db_session):
    verdict = _verdict()
    db_session.add(verdict)
    db_session.flush()
    db_session.add(UserReport(text_redacted="same text", user_label="scam", verdict_id=verdict.id))
    db_session.commit()

    loaded = db_session.get(Verdict, verdict.id)
    assert loaded.rule_hits[0]["id"] == "R1_FEE_REQUEST"  # JSONB round-trips as Python data
    assert loaded.created_at is not None
    report = db_session.scalars(select(UserReport)).one()
    assert report.verdict_id == verdict.id


def test_cosine_search_orders_by_similarity(db_session):
    def vec(first: float, second: float) -> list[float]:
        return [first, second] + [0.0] * 382

    for doc_id, embedding in [("near", vec(1.0, 0.1)), ("far", vec(0.0, 1.0))]:
        db_session.add(
            KBChunk(
                doc_id=doc_id,
                source_type="curated",
                source_title=doc_id,
                content=doc_id,
                embedding=embedding,
            )
        )
    db_session.commit()

    query = vec(1.0, 0.0)
    rows = db_session.execute(
        select(KBChunk.doc_id, 1 - KBChunk.embedding.cosine_distance(query)).order_by(
            KBChunk.embedding.cosine_distance(query)
        )
    ).all()
    assert [r[0] for r in rows] == ["near", "far"]
    assert rows[0][1] > 0.99 and rows[1][1] < 0.01


def test_health_reports_real_db(db_session):
    from app.main import app

    set_redis(fakeredis.FakeAsyncRedis(decode_responses=True))
    try:
        body = TestClient(app).get("/health").json()
    finally:
        set_redis(None)
    assert body["db"] is True
    assert body["redis"] is True
