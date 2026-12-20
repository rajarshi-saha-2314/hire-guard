"""Compare rules-only, ML-only and the full pipeline on labelled data.

Usage (from backend/):
    uv run python -m scripts.eval_pipeline --no-llm          # free: LLM path uses ML fallback
    uv run python -m scripts.eval_pipeline --sample 200      # live LLM (costs money)
    uv run python -m scripts.eval_pipeline --dataset smoke   # only the short-message set

Datasets:
- kaggle: the held-out Kaggle test split (data/processed/test.csv; long US job postings).
  Local only: it is built from the gitignored dataset by `make train`.
- smoke: data/eval/ml_smoke.jsonl, 40 hand-written short WhatsApp-style messages (20 scam,
  20 legit). Committed, so it runs anywhere.

Reported for each: precision / recall / F1 of the scam class for
- rules-only: flagged if any hard rule fires, or two or more soft rules fire
- ML-only: flagged if the calibrated ML score >= 0.5
- pipeline: the real graph (rules + ML + retrieval + routing + LLM/guardrails), counted
  two ways: "flagged" = SCAM or SUSPICIOUS (what a user is warned about), and
  "SCAM only" = the strict verdict
plus the share of cases routed to the LLM. Results are appended to docs/EVAL_RESULTS.md.

Needs a running Postgres with the knowledge base ingested (`make ingest`). The daily LLM
cap is not applied here: an explicit eval run is a deliberate spend.
"""

import argparse
import json
import time
from collections import Counter
from dataclasses import dataclass

import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from app.agent.graph import _retrieve, build_graph
from app.agent.nodes import GraphDeps
from app.config import BACKEND_DIR, get_settings
from app.llm.client import LLMNotConfiguredError, get_structured_model
from app.ml.predict import predict_proba
from app.rules.engine import has_hard_hit
from app.schemas.llm import LLMReasoning
from app.services.analyzer import prepare_input
from scripts.report import append_section, markdown_table

TEST_CSV = BACKEND_DIR / "data" / "processed" / "test.csv"
SMOKE_JSONL = BACKEND_DIR / "data" / "eval" / "ml_smoke.jsonl"
SEED = 42
ML_THRESHOLD = 0.5


@dataclass
class Example:
    text: str
    label: int


def load_kaggle(sample: int | None) -> list[Example]:
    if not TEST_CSV.exists():
        raise SystemExit(f"{TEST_CSV} not found: run `make train` first (needs the dataset).")
    df = pd.read_csv(TEST_CSV)
    if sample and sample < len(df):
        # Stratified: keep the real scam ratio (~5%) so precision means what it would in use.
        df = df.groupby("fraudulent", group_keys=False).sample(
            frac=sample / len(df), random_state=SEED
        )
    return [Example(str(t), int(y)) for t, y in zip(df["text"], df["fraudulent"], strict=True)]


def load_smoke() -> list[Example]:
    rows = [json.loads(line) for line in SMOKE_JSONL.read_text(encoding="utf-8").splitlines()]
    return [Example(r["text"], int(r["label"])) for r in rows if r]


def no_llm():
    raise LLMNotConfiguredError("eval run with --no-llm")


def make_graph(use_llm: bool):
    reasoner = (lambda: get_structured_model(LLMReasoning)) if use_llm else no_llm
    return build_graph(GraphDeps(predict=predict_proba, retrieve=_retrieve, reasoner=reasoner))


def rules_flag(hits) -> bool:
    return has_hard_hit(hits) or sum(h.severity == "soft" for h in hits) >= 2


def scores(y_true: list[int], y_pred: list[bool]) -> list[float]:
    return [
        round(float(precision_score(y_true, y_pred, zero_division=0)), 3),
        round(float(recall_score(y_true, y_pred, zero_division=0)), 3),
        round(float(f1_score(y_true, y_pred, zero_division=0)), 3),
    ]


def evaluate(examples: list[Example], graph) -> dict:
    y, rules, ml, flagged, scam_only = [], [], [], [], []
    paths, llm_used, fallback = Counter(), 0, 0
    started = time.perf_counter()
    for i, ex in enumerate(examples, 1):
        state = graph.invoke(prepare_input(ex.text))
        y.append(ex.label)
        rules.append(rules_flag(state["rule_hits"]))
        ml.append(state["ml_score"] >= ML_THRESHOLD)
        flagged.append(state["verdict"] in ("SCAM", "SUSPICIOUS"))
        scam_only.append(state["verdict"] == "SCAM")
        paths[state["path"]] += 1
        llm_used += bool(state["llm_used"])
        fallback += state["path"] == "llm" and not state["llm_used"]
        if i % 250 == 0:
            print(f"  {i}/{len(examples)}")
    n = len(examples)
    return {
        "rows": n,
        "scams": sum(y),
        "seconds": round(time.perf_counter() - started, 1),
        "systems": {
            "Rules only": scores(y, rules),
            f"ML only (score >= {ML_THRESHOLD})": scores(y, ml),
            "Pipeline: flagged (SCAM or SUSPICIOUS)": scores(y, flagged),
            "Pipeline: SCAM only": scores(y, scam_only),
        },
        "routing": {p: round(paths[p] / n, 3) for p in ("fast_scam", "fast_safe", "llm")},
        "llm_used": llm_used,
        "ml_fallback": fallback,
    }


def report(results: dict[str, dict], use_llm: bool) -> str:
    settings = get_settings()
    mode = (
        f"live LLM ({settings.llm_provider} / {settings.llm_model})"
        if use_llm
        else "no LLM (uncertain cases get the ML fallback verdict)"
    )
    parts = [
        f"Mode: **{mode}**. Thresholds: fast_scam_ml_alone={settings.fast_scam_ml_alone}, "
        f"fast_safe_ml_max={settings.fast_safe_ml_max}, rag_min_similarity="
        f"{settings.rag_min_similarity}."
    ]
    for name, r in results.items():
        rows = [[system, *vals] for system, vals in r["systems"].items()]
        table = markdown_table(["System", "Precision", "Recall", "F1"], rows)
        route = r["routing"]
        parts.append(
            f"**{name}** ({r['rows']} messages, {r['scams']} scams):\n\n{table}\n\n"
            f"Routing: fast_scam {route['fast_scam']:.1%}, fast_safe {route['fast_safe']:.1%}, "
            f"LLM path {route['llm']:.1%} (LLM answered {r['llm_used']}, ML fallback "
            f"{r['ml_fallback']}). Time: {r['seconds']} s."
        )
    return "\n\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate rules vs ML vs full pipeline.")
    parser.add_argument("--no-llm", action="store_true", help="never call the LLM (free)")
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="stratified sample of the Kaggle test split (default: 200 with the LLM, "
        "all rows without)",
    )
    parser.add_argument("--dataset", choices=["kaggle", "smoke", "both"], default="both")
    parser.add_argument("--no-report", action="store_true", help="don't write EVAL_RESULTS.md")
    args = parser.parse_args()

    use_llm = not args.no_llm
    if use_llm:
        get_structured_model(LLMReasoning)  # fail fast if no key is configured
    sample = args.sample if args.sample is not None else (200 if use_llm else None)
    graph = make_graph(use_llm)

    datasets = {}
    if args.dataset in ("smoke", "both"):
        datasets["Short messages (data/eval/ml_smoke.jsonl)"] = load_smoke()
    if args.dataset in ("kaggle", "both"):
        label = "Kaggle test split" + (f" (stratified sample of {sample})" if sample else "")
        datasets[label] = load_kaggle(sample)

    results = {}
    for name, examples in datasets.items():
        print(f"Evaluating {name}: {len(examples)} messages")
        results[name] = evaluate(examples, graph)
        print(json.dumps(results[name], indent=2))

    body = report(results, use_llm)
    print(body)
    if not args.no_report:
        title = "Pipeline comparison" + (" (live LLM)" if use_llm else " (no LLM)")
        append_section(title, body)


if __name__ == "__main__":
    main()
