"""Train the TF-IDF + Logistic Regression scam classifier.

Usage (from backend/):  uv run python -m scripts.train_model

Steps:
1. load the Kaggle CSV -> stratified 70/15/15 train/validation/test split (seed 42) ->
   save the three splits to data/processed/
2. fit TF-IDF + Logistic Regression on train
3. calibrate the probabilities on validation (sigmoid / Platt scaling)
4. choose the routing thresholds on validation (fast_scam precision >= 0.95,
   fast_safe loses <= 2% of scams)
5. report final numbers on test only (it is never used for any choice above)
6. save model.joblib + metrics.json (thresholds included; app.config loads them) and
   append the metrics to docs/EVAL_RESULTS.md
"""

import hashlib
import json
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from app.config import BACKEND_DIR, get_settings
from app.extraction.fields import extract_fields
from app.ml.preprocess import build_text_series
from app.ml.thresholds import (
    route_metrics,
    safe_threshold_for_recall_loss,
    scam_threshold_for_precision,
)
from app.rules.engine import has_hard_hit, run_rules
from scripts.report import append_section, markdown_table

RAW_CSV = BACKEND_DIR / "data" / "raw" / "fake_job_postings.csv"
PROCESSED_DIR = BACKEND_DIR / "data" / "processed"
TRAIN_CSV = PROCESSED_DIR / "train.csv"
VAL_CSV = PROCESSED_DIR / "val.csv"
TEST_CSV = PROCESSED_DIR / "test.csv"
LABEL = "fraudulent"
SEED = 42
THRESHOLD = 0.5  # classification metrics are reported at the default decision threshold

FAST_SCAM_TARGET_PRECISION = 0.95
FAST_SAFE_MAX_RECALL_LOSS = 0.02


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2), min_df=2, max_features=50_000, sublinear_tf=True
                ),
            ),
            # class_weight="balanced": only ~5% of posts are fraud, so without it the
            # model can score 95% accuracy by never predicting fraud.
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
        ]
    )


def calibrate(pipeline: Pipeline, val: pd.DataFrame) -> CalibratedClassifierCV:
    """Platt-scale the fitted pipeline on validation data.

    class_weight="balanced" pushes raw scores up for a 5% class, so "0.6" did not mean
    "60% likely". FrozenEstimator is the current form of cv="prefit" (removed from
    scikit-learn): the pipeline is not refitted, only the sigmoid on top of it."""
    calibrated = CalibratedClassifierCV(FrozenEstimator(pipeline), method="sigmoid")
    return calibrated.fit(val["text"], val[LABEL])


def strip_for_saving(model: Pipeline) -> Pipeline:
    """Drop data the model doesn't need at prediction time.

    Older scikit-learn versions keep every term cut by min_df/max_features in
    `stop_words_` (hundreds of thousands of n-grams here), which can be most of the
    pickle. It is only for introspection, so it is cleared before saving. sklearn 1.9
    no longer stores it; the check keeps the artifact small if that ever changes."""
    tfidf = model.named_steps["tfidf"]
    if getattr(tfidf, "stop_words_", None) is not None:
        tfidf.stop_words_ = None
    return model


def split_dataset() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(RAW_CSV)
    df["text"] = build_text_series(df)
    train, rest = train_test_split(df, test_size=0.30, stratify=df[LABEL], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest[LABEL], random_state=SEED)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for frame, path in ((train, TRAIN_CSV), (val, VAL_CSV), (test, TEST_CSV)):
        frame.to_csv(path, index=False)
    return train, val, test


def classification_metrics(y_true: np.ndarray, proba: np.ndarray) -> dict:
    y_pred = (proba >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "precision_fraud": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall_fraud": round(float(recall_score(y_true, y_pred)), 4),
        "f1_fraud": round(float(f1_score(y_true, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "brier": round(float(brier_score_loss(y_true, proba)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def hard_rule_mask(texts: pd.Series) -> np.ndarray:
    return np.array([has_hard_hit(run_rules(t, extract_fields(t))) for t in texts], dtype=bool)


def choose_thresholds(val: pd.DataFrame, proba: np.ndarray) -> dict:
    defaults = get_settings()
    y = val[LABEL].to_numpy()
    fast_scam = scam_threshold_for_precision(y, proba, FAST_SCAM_TARGET_PRECISION)
    fast_safe = safe_threshold_for_recall_loss(y, proba, FAST_SAFE_MAX_RECALL_LOSS)
    # Hard rule + ML: the same precision target, among posts where a hard rule fired.
    # Rules rarely fire on the Kaggle posts (contacts are masked), so with too few cases
    # to measure, the configured default is kept.
    hard = hard_rule_mask(val["text"])
    with_rule = scam_threshold_for_precision(y[hard], proba[hard], FAST_SCAM_TARGET_PRECISION)
    thresholds = {
        "fast_scam_ml_alone": round(fast_scam, 4) if fast_scam is not None else None,
        "fast_safe_ml_max": round(fast_safe, 4),
        "fast_scam_ml_with_hard_rule": round(with_rule, 4) if with_rule is not None else None,
    }
    sources = {name: "validation" for name in thresholds}
    fallback = {
        "fast_scam_ml_alone": defaults.fast_scam_ml_alone,
        "fast_scam_ml_with_hard_rule": defaults.fast_scam_ml_with_hard_rule,
    }
    for name, value in fallback.items():
        if thresholds[name] is None:
            thresholds[name] = value
            sources[name] = "config default (too few validation cases)"
    if thresholds["fast_safe_ml_max"] >= thresholds["fast_scam_ml_alone"]:
        raise ValueError(f"Thresholds overlap: {thresholds}")
    return {
        **thresholds,
        "source": sources,
        "criteria": {
            "fast_scam_precision_min": FAST_SCAM_TARGET_PRECISION,
            "fast_safe_max_scam_recall_loss": FAST_SAFE_MAX_RECALL_LOSS,
        },
        "hard_rule_rows_in_validation": int(hard.sum()),
    }


def file_version(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def main() -> None:
    train, val, test = split_dataset()
    for name, frame in (("train", train), ("val", val), ("test", test)):
        print(f"{name}={len(frame)} (fraud={frame[LABEL].sum()})")

    pipeline = build_pipeline().fit(train["text"], train[LABEL])
    y_val = val[LABEL].to_numpy()
    raw_val = pipeline.predict_proba(val["text"])[:, 1]
    model = calibrate(strip_for_saving(pipeline), val)

    val_proba = model.predict_proba(val["text"])[:, 1]
    thresholds = choose_thresholds(val, val_proba)
    t_scam, t_safe = thresholds["fast_scam_ml_alone"], thresholds["fast_safe_ml_max"]

    # Final report: test split only, with everything fixed beforehand.
    y_test = test[LABEL].to_numpy()
    test_proba = model.predict_proba(test["text"])[:, 1]
    metrics = classification_metrics(y_test, test_proba)

    model_path = get_settings().model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    # compress=3 keeps the artifact small enough to commit to git.
    joblib.dump(model, model_path, compress=3)
    size_mb = model_path.stat().st_size / 1_000_000

    metrics.update(
        {
            "threshold": THRESHOLD,
            "model_version": file_version(model_path),
            "calibration": {"method": "sigmoid", "fitted_on": "validation"},
            "thresholds": thresholds,
            "validation": {
                "brier_uncalibrated": round(float(brier_score_loss(y_val, raw_val)), 4),
                "brier_calibrated": round(float(brier_score_loss(y_val, val_proba)), 4),
                "routing": route_metrics(y_val, val_proba, t_scam, t_safe),
            },
            "test_routing": route_metrics(y_test, test_proba, t_scam, t_safe),
            "split": {"train": 0.70, "validation": 0.15, "test": 0.15, "seed": SEED},
            "train_rows": len(train),
            "val_rows": len(val),
            "test_rows": len(test),
            "test_fraud_rows": int(test[LABEL].sum()),
            "vocabulary_size": len(pipeline.named_steps["tfidf"].vocabulary_),
            "model_size_mb": round(size_mb, 2),
            "sklearn_version": sklearn.__version__,
            "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
    )
    metrics_path = model_path.with_name("metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    report(metrics)


def report(metrics: dict) -> None:
    cm, th = metrics["confusion_matrix"], metrics["thresholds"]
    classification = markdown_table(
        ["Precision (fraud)", "Recall (fraud)", "F1 (fraud)", "ROC-AUC", "Brier"],
        [
            [
                metrics["precision_fraud"],
                metrics["recall_fraud"],
                metrics["f1_fraud"],
                metrics["roc_auc"],
                metrics["brier"],
            ]
        ],
    )
    splits = (
        ("validation (tuning)", metrics["validation"]["routing"]),
        ("test (report)", metrics["test_routing"]),
    )
    routing = markdown_table(
        [
            "Split",
            "fast_scam precision",
            "fast_scam share",
            "fast_safe scam-recall loss",
            "fast_safe share",
            "uncertain share",
        ],
        [
            [
                name,
                r["fast_scam_precision"],
                r["fast_scam_share"],
                r["fast_safe_scam_recall_loss"],
                r["fast_safe_share"],
                r["uncertain_share"],
            ]
            for name, r in splits
        ],
    )
    append_section(
        "ML model: calibrated TF-IDF + Logistic Regression (70/15/15 split)",
        "Split 70/15/15 (train/validation/test, stratified, seed 42). Probabilities are "
        "calibrated with a sigmoid on validation; routing thresholds are chosen on "
        "validation; the test split is used only for the numbers below.\n\n"
        f"**Test split, threshold {metrics['threshold']}:**\n\n{classification}\n\n"
        f"Confusion matrix: TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}, TP={cm['tp']}. "
        f"Test rows: {metrics['test_rows']} ({metrics['test_fraud_rows']} fraud). "
        f"Validation Brier score {metrics['validation']['brier_uncalibrated']} before "
        f"calibration, {metrics['validation']['brier_calibrated']} after.\n\n"
        "**Routing thresholds (chosen on validation):** "
        f"fast_scam_ml_alone = {th['fast_scam_ml_alone']} "
        f"(precision >= {th['criteria']['fast_scam_precision_min']}), "
        f"fast_safe_ml_max = {th['fast_safe_ml_max']} "
        f"(scam-recall loss <= {th['criteria']['fast_safe_max_scam_recall_loss']}), "
        f"fast_scam_ml_with_hard_rule = {th['fast_scam_ml_with_hard_rule']} "
        f"({th['source']['fast_scam_ml_with_hard_rule']}).\n\n"
        f"ML-only routing (rules and retrieval not included):\n\n{routing}\n\n"
        f"Model version {metrics['model_version']}, {metrics['model_size_mb']} MB.",
    )


if __name__ == "__main__":
    main()
