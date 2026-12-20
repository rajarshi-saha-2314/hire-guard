"""Database tables. Only redacted text is ever stored, never the raw user input."""

import uuid
from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, String, Text, func, text
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.db.session import Base

EMBEDDING_DIM = 384  # BAAI/bge-small-en-v1.5


class Verdict(Base):
    __tablename__ = "verdicts"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    text_hash: Mapped[str] = mapped_column(String(64), index=True)
    input_redacted: Mapped[str] = mapped_column(Text)
    verdict: Mapped[str] = mapped_column(String(16))  # SAFE | SUSPICIOUS | SCAM
    confidence: Mapped[float] = mapped_column(Float)
    rule_hits: Mapped[list] = mapped_column(JSONB, default=list)
    ml_score: Mapped[float] = mapped_column(Float)
    path: Mapped[str] = mapped_column(String(16))  # fast_scam | fast_safe | llm
    red_flags: Mapped[list] = mapped_column(JSONB, default=list)
    evidence: Mapped[list] = mapped_column(JSONB, default=list)
    explanation: Mapped[str] = mapped_column(Text)
    llm_used: Mapped[bool] = mapped_column(Boolean, default=False)
    guardrail_notes: Mapped[list] = mapped_column(
        JSONB, default=list, server_default=text("'[]'::jsonb")
    )
    company_claimed: Mapped[str | None] = mapped_column(String(255), nullable=True)
    trace_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class UserReport(Base):
    __tablename__ = "user_reports"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    text_redacted: Mapped[str] = mapped_column(Text)
    user_label: Mapped[str] = mapped_column(String(8))  # scam | legit
    verdict_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("verdicts.id", ondelete="SET NULL"), nullable=True
    )
    # Moderation: reports reach the knowledge base only after a human approves them
    # (scripts/review_reports.py), so nobody can poison retrieval by spamming reports.
    reviewed: Mapped[bool] = mapped_column(
        Boolean, default=False, server_default=text("false"), index=True
    )
    review_status: Mapped[str] = mapped_column(
        String(10), default="pending", server_default="pending"
    )  # pending | approved | rejected
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class KBChunk(Base):
    __tablename__ = "kb_chunks"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    # doc_id groups the chunks of one source document; re-ingestion replaces by doc_id.
    doc_id: Mapped[str] = mapped_column(String(128), index=True)
    pattern_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    source_type: Mapped[str] = mapped_column(String(16))  # curated|dataset|official|user_report
    source_title: Mapped[str] = mapped_column(String(255))
    source_url: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    content: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (
        # HNSW gives fast approximate nearest-neighbour search; cosine ops match how
        # the retriever measures similarity (normalised sentence embeddings).
        Index(
            "ix_kb_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )
