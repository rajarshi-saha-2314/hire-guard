"""CI smoke gate for the committed model, on hand-written short messages (no Kaggle data).

Usage (from backend/):
    uv run python -m scripts.eval_ml_smoke                 # print the numbers
    uv run python -m scripts.eval_ml_smoke --gate          # exit 1 if a gate fails (CI)

Scores data/eval/ml_smoke.jsonl (40 short WhatsApp-style messages, 20 scam / 20 legit,
written for this project) with the committed model.joblib and the rule engine. Needs no
database, no network and no dataset, so it runs anywhere.

Gates (see docs/DECISIONS.md, Phase 12, for why the gate is not ML-only F1):
- pre-LLM layers (rules OR ML score >= 0.5): scam-class F1 >= --min-f1 (default 0.8)
- ML model alone: ROC-AUC >= --min-auc (default 0.7), i.e. the artifact still ranks
  scams above genuine messages (catches a broken or mismatched model file)
ML-only F1 at 0.5 is printed for transparency: it is low, because the model was trained
on long US job postings (domain shift).
"""

import argparse
import json
import sys

from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from app.config import BACKEND_DIR
from app.ml.predict import predict_proba
from app.rules.engine import has_hard_hit, run_rules
from app.services.analyzer import prepare_input

SMOKE = BACKEND_DIR / "data" / "eval" / "ml_smoke.jsonl"
ML_THRESHOLD = 0.5


def rules_flag(hits) -> bool:
    return has_hard_hit(hits) or sum(h.severity == "soft" for h in hits) >= 2


def evaluate() -> dict:
    rows = [json.loads(line) for line in SMOKE.read_text(encoding="utf-8").splitlines() if line]
    y, ml, rules = [], [], []
    for row in rows:
        graph_input = prepare_input(row["text"])
        y.append(int(row["label"]))
        ml.append(predict_proba(graph_input["text"]))
        rules.append(rules_flag(run_rules(graph_input["text"], graph_input["fields"])))
    ml_flag = [s >= ML_THRESHOLD for s in ml]
    combined = [r or m for r, m in zip(rules, ml_flag, strict=True)]

    def prf(pred):
        return {
            "precision": round(float(precision_score(y, pred, zero_division=0)), 3),
            "recall": round(float(recall_score(y, pred, zero_division=0)), 3),
            "f1": round(float(f1_score(y, pred, zero_division=0)), 3),
        }

    return {
        "rows": len(y),
        "scams": sum(y),
        "ml_roc_auc": round(float(roc_auc_score(y, ml)), 3),
        "ml_only": prf(ml_flag),
        "rules_only": prf(rules),
        "rules_or_ml": prf(combined),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test the committed model.")
    parser.add_argument("--gate", action="store_true", help="exit 1 if a gate fails")
    parser.add_argument("--min-f1", type=float, default=0.8)
    parser.add_argument("--min-auc", type=float, default=0.7)
    args = parser.parse_args()

    result = evaluate()
    print(json.dumps(result, indent=2))
    failures = []
    if result["rules_or_ml"]["f1"] < args.min_f1:
        failures.append(f"rules+ML scam F1 {result['rules_or_ml']['f1']} < {args.min_f1}")
    if result["ml_roc_auc"] < args.min_auc:
        failures.append(f"ML ROC-AUC {result['ml_roc_auc']} < {args.min_auc}")
    if failures:
        print("SMOKE GATE FAILED: " + "; ".join(failures))
        if args.gate:
            sys.exit(1)
    else:
        print("Smoke gate passed.")


if __name__ == "__main__":
    main()
