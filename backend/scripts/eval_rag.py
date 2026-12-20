"""Retrieval eval: recall@3 on data/eval/rag_queries.jsonl.

recall@3 = share of queries where at least one expected pattern_id is in the top 3 results
(after the min_similarity filter, exactly as the app retrieves).

Usage (from backend/):
    uv run python -m scripts.eval_rag                    # print + append to EVAL_RESULTS.md
    uv run python -m scripts.eval_rag --min-recall 0.8   # also exit 1 below the gate (CI)
"""

import argparse
import json
import sys

from sqlalchemy import func, select

from app.config import BACKEND_DIR, get_settings
from app.db.models import KBChunk
from app.db.session import SessionLocal
from app.guardrails.pii import redact_pii
from app.rag.retriever import search
from scripts.report import append_section, markdown_table

QUERIES = BACKEND_DIR / "data" / "eval" / "rag_queries.jsonl"


def load_queries() -> list[dict]:
    lines = QUERIES.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-recall", type=float, default=None, help="fail below this value")
    parser.add_argument("--no-report", action="store_true", help="don't write EVAL_RESULTS.md")
    args = parser.parse_args()

    settings = get_settings()
    queries = load_queries()
    hits, reciprocal_ranks, top1_sims, misses = 0, [], [], []

    with SessionLocal() as db:
        rows = db.execute(select(KBChunk.source_type, func.count()).group_by(KBChunk.source_type))
        kb_counts = {source_type: count for source_type, count in rows}
        for q in queries:
            # Same path as the app: redact first, then retrieve.
            results = search(db, redact_pii(q["query"]), top_k=3)
            found = [r.pattern_id for r in results]
            expected = set(q["expected_pattern_ids"])
            rank = next((i + 1 for i, pid in enumerate(found) if pid in expected), None)
            if rank:
                hits += 1
            else:
                misses.append((q["query"][:70], sorted(expected), found))
            reciprocal_ranks.append(1 / rank if rank else 0.0)
            if results:
                top1_sims.append(results[0].similarity)

    recall = hits / len(queries)
    mrr = sum(reciprocal_ranks) / len(queries)
    mean_top1 = sum(top1_sims) / len(top1_sims) if top1_sims else 0.0

    print(f"KB chunks by source: {kb_counts}")
    print(f"recall@3 = {recall:.3f} ({hits}/{len(queries)})   MRR = {mrr:.3f}")
    for query, expected, found in misses:
        print(f"  MISS: {query!r}\n        expected={expected} got={found}")

    if not args.no_report:
        append_section(
            "RAG retrieval: recall@3",
            markdown_table(
                ["Queries", "recall@3", "MRR", "Mean top-1 similarity", "min_similarity"],
                [
                    [
                        len(queries),
                        f"{recall:.3f}",
                        f"{mrr:.3f}",
                        f"{mean_top1:.3f}",
                        settings.rag_min_similarity,
                    ]
                ],
            )
            + f"\n\nKnowledge base chunks by source: {kb_counts}. Misses: {len(misses)}.",
        )

    if args.min_recall is not None and recall < args.min_recall:
        print(f"FAIL: recall@3 {recall:.3f} < gate {args.min_recall}")
        sys.exit(1)


if __name__ == "__main__":
    main()
