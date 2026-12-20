"""Write documents into kb_chunks. Shared by scripts/ingest_kb.py and the reports API.

A "document" is replaced as a whole by doc_id (delete old chunks, insert new ones), which
makes ingestion idempotent: running it twice never creates duplicates.
"""

from dataclasses import dataclass

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import KBChunk
from app.rag.chunker import chunk_text
from app.rag.embedder import embed_texts


@dataclass
class KBDocument:
    doc_id: str
    source_type: str  # curated | dataset | official | user_report
    source_title: str
    content: str
    pattern_id: str | None = None
    source_url: str | None = None

    def chunks(self) -> list[str]:
        s = get_settings()
        return chunk_text(self.content, size=s.chunk_size, overlap=s.chunk_overlap)


def existing_chunks(db: Session, source_type: str) -> dict[str, list[str]]:
    """doc_id -> chunk contents currently stored, used to skip unchanged documents."""
    rows = db.execute(
        select(KBChunk.doc_id, KBChunk.content)
        .where(KBChunk.source_type == source_type)
        .order_by(KBChunk.doc_id, KBChunk.created_at, KBChunk.content)
    ).all()
    stored: dict[str, list[str]] = {}
    for doc_id, content in rows:
        stored.setdefault(doc_id, []).append(content)
    return stored


def replace_documents(db: Session, docs: list[KBDocument]) -> int:
    """Embed and (re)write the given documents. Returns the number of chunks written."""
    pending = [(doc, chunk) for doc in docs for chunk in doc.chunks()]
    if not pending:
        return 0
    # One embedding call for all chunks: fastembed batches internally, much faster than 1-by-1.
    vectors = embed_texts([chunk for _, chunk in pending])

    db.execute(delete(KBChunk).where(KBChunk.doc_id.in_([d.doc_id for d in docs])))
    db.add_all(
        KBChunk(
            doc_id=doc.doc_id,
            pattern_id=doc.pattern_id,
            source_type=doc.source_type,
            source_title=doc.source_title,
            source_url=doc.source_url,
            content=chunk,
            embedding=vector,
        )
        for (doc, chunk), vector in zip(pending, vectors, strict=True)
    )
    return len(pending)


def delete_documents(db: Session, doc_ids: list[str]) -> None:
    if doc_ids:
        db.execute(delete(KBChunk).where(KBChunk.doc_id.in_(doc_ids)))
