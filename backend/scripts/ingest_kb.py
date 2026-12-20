"""Load the knowledge base into pgvector.

Usage (from backend/):  uv run python -m scripts.ingest_kb

Sources:
- kb/patterns/*.md   curated scam patterns written for this project  (source_type=curated)
- kb/official/*.md   real advisories, must have a source_url         (source_type=official)
- fraudulent rows of the TRAINING split only                         (source_type=dataset)
  The test split is never ingested: retrieving test posts would leak answers into evals.

Idempotent: unchanged documents are skipped, changed ones are replaced, deleted ones removed.
"""

import argparse

import pandas as pd

from app.config import BACKEND_DIR
from app.db.session import SessionLocal
from app.rag.store import KBDocument, delete_documents, existing_chunks, replace_documents

KB_DIR = BACKEND_DIR / "kb"
TRAIN_CSV = BACKEND_DIR / "data" / "processed" / "train.csv"


def parse_front_matter(raw: str) -> tuple[dict[str, str], str]:
    """Tiny parser for `---\\nkey: value\\n---\\nbody` (no YAML dependency needed)."""
    if not raw.startswith("---"):
        return {}, raw.strip()
    _, header, body = raw.split("---", 2)
    meta = {}
    for line in header.strip().splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    return meta, body.strip()


def load_markdown_docs(folder: str, source_type: str) -> list[KBDocument]:
    docs = []
    for path in sorted((KB_DIR / folder).glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
        if source_type == "official" and not meta.get("source_url"):
            raise ValueError(f"{path.name}: official docs must have a real source_url")
        title = meta.get("title", path.stem)
        pattern_id = meta.get("pattern_id") or None
        docs.append(
            KBDocument(
                doc_id=f"{source_type}:{pattern_id or path.stem}",
                source_type=source_type,
                source_title=title,
                # The title is embedded with the body: it is the most information-dense line.
                content=f"{title}. {body}",
                pattern_id=pattern_id,
                source_url=meta.get("source_url") or None,
            )
        )
    return docs


def load_dataset_docs() -> list[KBDocument] | None:
    if not TRAIN_CSV.exists():
        return None
    train = pd.read_csv(TRAIN_CSV)
    frauds = train[train["fraudulent"] == 1]
    return [
        KBDocument(
            doc_id=f"dataset:{row.job_id}",
            source_type="dataset",
            source_title=f"Reported fraudulent posting: {row.title}",
            content=str(row.text),
        )
        for row in frauds.itertuples()
        if isinstance(row.text, str) and row.text.strip()
    ]


def sync_source(db, source_type: str, docs: list[KBDocument]) -> None:
    stored = existing_chunks(db, source_type)
    changed = [d for d in docs if sorted(d.chunks()) != sorted(stored.get(d.doc_id, []))]
    removed = sorted(set(stored) - {d.doc_id for d in docs})

    written = replace_documents(db, changed)
    delete_documents(db, removed)
    db.commit()
    print(
        f"{source_type:9} docs={len(docs):4}  updated={len(changed):4}  "
        f"chunks_written={written:5}  removed={len(removed)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed knowledge-base documents into pgvector.")
    parser.add_argument(
        "--patterns-only",
        action="store_true",
        help="only the committed docs in kb/ (curated patterns, official advisories); never "
        "reads data/processed/. Used in CI, where the Kaggle dataset doesn't exist.",
    )
    args = parser.parse_args()

    with SessionLocal() as db:
        sync_source(db, "curated", load_markdown_docs("patterns", "curated"))
        sync_source(db, "official", load_markdown_docs("official", "official"))

        if args.patterns_only:
            print("dataset   skipped: --patterns-only")
            return
        dataset_docs = load_dataset_docs()
        if dataset_docs is None:
            print("dataset   skipped: data/processed/train.csv not found (run `make train`)")
        else:
            sync_source(db, "dataset", dataset_docs)


if __name__ == "__main__":
    main()
