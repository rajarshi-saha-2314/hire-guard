"""pgvector cosine search over kb_chunks.

The KB has two kinds of evidence:
- patterns (curated + official): short docs that explain *why* something is a scam
- examples (dataset + user_report): real scam posts that show what it looks like

There are ~3,300 example chunks and only ~50 pattern docs, so a plain top-3 search was
almost always filled by examples (recall@3 0.54). Searching the two groups separately and
giving examples a fixed number of slots keeps an explanation in the results.
"""

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy import text as sql
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import KBChunk
from app.rag.embedder import embed_query

PATTERN_SOURCES = ("curated", "official")
EXAMPLE_SOURCES = ("dataset", "user_report")


class RetrievedChunk(BaseModel):
    id: str
    doc_id: str
    pattern_id: str | None
    source_type: str
    source_title: str
    source_url: str | None
    content: str
    similarity: float


def _nearest(
    db: Session, vector: list[float], sources: tuple[str, ...], limit: int
) -> list[RetrievedChunk]:
    distance = KBChunk.embedding.cosine_distance(vector)
    rows = db.execute(
        select(KBChunk, (1 - distance).label("similarity"))
        .where(KBChunk.source_type.in_(sources))
        # Ordering by the distance expression lets Postgres use the HNSW index.
        .order_by(distance)
        .limit(limit)
    ).all()
    return [
        RetrievedChunk(
            id=str(chunk.id),
            doc_id=chunk.doc_id,
            pattern_id=chunk.pattern_id,
            source_type=chunk.source_type,
            source_title=chunk.source_title,
            source_url=chunk.source_url,
            content=chunk.content,
            similarity=round(float(similarity), 4),
        )
        for chunk, similarity in rows
    ]


def search(
    db: Session,
    text: str,
    top_k: int | None = None,
    min_similarity: float | None = None,
) -> list[RetrievedChunk]:
    """Up to top_k chunks with cosine similarity >= min_similarity, best first."""
    settings = get_settings()
    top_k = top_k if top_k is not None else settings.rag_top_k
    min_similarity = min_similarity if min_similarity is not None else settings.rag_min_similarity

    # HNSW filters *after* the index scan: with a WHERE on a rare source type it can return
    # fewer than `limit` rows. Iterative scan (pgvector >= 0.8) keeps scanning until enough
    # rows pass the filter. SET LOCAL only lasts for the current transaction.
    db.execute(sql("SET LOCAL hnsw.iterative_scan = strict_order"))

    vector = embed_query(text)

    def above_threshold(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        return [c for c in chunks if c.similarity >= min_similarity]

    patterns = above_threshold(_nearest(db, vector, PATTERN_SOURCES, top_k))
    examples = above_threshold(_nearest(db, vector, EXAMPLE_SOURCES, top_k))

    # Reserve a few slots for examples; patterns get the rest. Unused slots go to the other group.
    example_slots = min(settings.rag_example_slots, len(examples))
    chosen = patterns[: top_k - example_slots]
    chosen += examples[: top_k - len(chosen)]
    return sorted(chosen, key=lambda c: c.similarity, reverse=True)
