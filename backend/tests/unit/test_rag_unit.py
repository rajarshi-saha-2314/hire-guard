import json
import math

import pytest

from app.config import BACKEND_DIR
from app.rag.chunker import chunk_text
from scripts import ingest_kb

# --- chunker ----------------------------------------------------------------------------


def test_short_text_is_one_chunk():
    assert chunk_text("  Pay a   fee now. ") == ["Pay a fee now."]


def test_empty_text_has_no_chunks():
    assert chunk_text("   ") == []


def test_long_text_chunks_respect_size_and_overlap():
    words = [f"word{i}" for i in range(400)]
    text = " ".join(words)
    chunks = chunk_text(text, size=500, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 500 for c in chunks)
    # No word is cut in half.
    assert all(set(c.split()) <= set(words) for c in chunks)
    # Consecutive chunks overlap, so nothing falls between them.
    for first, second in zip(chunks, chunks[1:], strict=False):
        assert first.split()[-1] in second.split()[:15]
    # Every word survives chunking.
    assert set(" ".join(chunks).split()) == set(words)


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_text("abc", size=10, overlap=10)


# --- knowledge base files ---------------------------------------------------------------


def test_front_matter_parsing():
    meta, body = ingest_kb.parse_front_matter("---\npattern_id: x\ntitle: A: B\n---\n\nBody")
    assert meta == {"pattern_id": "x", "title": "A: B"}
    assert body == "Body"


def test_pattern_docs_are_complete_and_unique():
    docs = ingest_kb.load_markdown_docs("patterns", "curated")
    assert 40 <= len(docs) <= 60
    ids = [d.pattern_id for d in docs]
    assert len(set(ids)) == len(ids) and None not in ids
    for doc in docs:
        assert doc.source_type == "curated"
        assert doc.source_url is None
        # Curated docs are written in our own words: no invented links.
        assert "http" not in doc.content and "www." not in doc.content
        assert len(doc.chunks()) == 1  # short enough to be one chunk


def test_official_docs_require_source_url(tmp_path, monkeypatch):
    (tmp_path / "official").mkdir()
    (tmp_path / "official" / "advisory.md").write_text(
        "---\ntitle: Advisory\nsource_type: official\n---\nBody", encoding="utf-8"
    )
    monkeypatch.setattr(ingest_kb, "KB_DIR", tmp_path)
    with pytest.raises(ValueError, match="source_url"):
        ingest_kb.load_markdown_docs("official", "official")


def test_official_readme_is_skipped():
    assert ingest_kb.load_markdown_docs("official", "official") == []


def test_rag_queries_reference_existing_patterns():
    pattern_ids = {d.pattern_id for d in ingest_kb.load_markdown_docs("patterns", "curated")}
    lines = (BACKEND_DIR / "data" / "eval" / "rag_queries.jsonl").read_text(encoding="utf-8")
    queries = [json.loads(line) for line in lines.splitlines() if line.strip()]
    assert len(queries) == 50
    for q in queries:
        assert q["expected_pattern_ids"]
        assert set(q["expected_pattern_ids"]) <= pattern_ids, q


# --- embedder ---------------------------------------------------------------------------


def test_embedder_returns_normalised_384_dim_vectors():
    from app.rag.embedder import embed_query, embed_texts

    vectors = embed_texts(["pay registration fee", "software engineer job"])
    assert len(vectors) == 2 and all(len(v) == 384 for v in vectors)
    assert math.isclose(sum(x * x for x in vectors[0]), 1.0, rel_tol=1e-3)
    assert embed_query("pay registration fee") != vectors[0]  # query prefix changes it
