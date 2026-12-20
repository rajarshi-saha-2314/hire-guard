"""Train the TF-IDF + Logistic Regression scam classifier.

Usage (from backend/):  uv run python -m scripts.train_model

Steps: load the Kaggle CSV -> stratified 80/20 split (seed 42) -> save the splits ->
fit the pipeline on train -> score on test -> save model.joblib + metrics.json ->
append the metrics to docs/EVAL_RESULTS.md.
"""

import json
from datetime import UTC, datetime

import joblib
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from app.config import BACKEND_DIR, get_settings
from app.ml.preprocess import build_text_series
from scripts.report import append_section, markdown_table

RAW_CSV = BACKEND_DIR / "data" / "raw" / "fake_job_postings.csv"
PROCESSED_DIR = BACKEND_DIR / "data" / "processed"
TRAIN_CSV = PROCESSED_DIR / "train.csv"
TEST_CSV = PROCESSED_DIR / "test.csv"
LABEL = "fraudulent"
SEED = 42
THRESHOLD = 0.5  # metrics are reported at the default decision threshold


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


def split_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(RAW_CSV)
    df["text"] = build_text_series(df)
    train, test = train_test_split(df, test_size=0.2, stratify=df[LABEL], random_state=SEED)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(TRAIN_CSV, index=False)
    test.to_csv(TEST_CSV, index=False)
    return train, test


def evaluate(model: Pipeline, test: pd.DataFrame) -> dict:
    y_true = test[LABEL].to_numpy()
    proba = model.predict_proba(test["text"])[:, 1]
    y_pred = (proba >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "precision_fraud": round(float(precision_score(y_true, y_pred)), 4),
        "recall_fraud": round(float(recall_score(y_true, y_pred)), 4),
        "f1_fraud": round(float(f1_score(y_true, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def main() -> None:
    train, test = split_dataset()
    print(f"train={len(train)} (fraud={train[LABEL].sum()})")
    print(f"test={len(test)} (fraud={test[LABEL].sum()})")

    model = build_pipeline()
    model.fit(train["text"], train[LABEL])
    metrics = evaluate(model, test)

    model_path = get_settings().model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    # compress=3 keeps the artifact small enough to commit to git.
    joblib.dump(strip_for_saving(model), model_path, compress=3)
    size_mb = model_path.stat().st_size / 1_000_000

    metrics.update(
        {
            "threshold": THRESHOLD,
            "train_rows": len(train),
            "test_rows": len(test),
            "test_fraud_rows": int(test[LABEL].sum()),
            "vocabulary_size": len(model.named_steps["tfidf"].vocabulary_),
            "model_size_mb": round(size_mb, 2),
            "sklearn_version": sklearn.__version__,
            "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
    )
    metrics_path = model_path.with_name("metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))

    cm = metrics["confusion_matrix"]
    append_section(
        "ML model: TF-IDF + Logistic Regression (test split)",
        markdown_table(
            ["Precision (fraud)", "Recall (fraud)", "F1 (fraud)", "ROC-AUC"],
            [
                [
                    metrics["precision_fraud"],
                    metrics["recall_fraud"],
                    metrics["f1_fraud"],
                    metrics["roc_auc"],
                ]
            ],
        )
        + f"\n\nConfusion matrix at threshold {THRESHOLD}: TN={cm['tn']}, FP={cm['fp']}, "
        f"FN={cm['fn']}, TP={cm['tp']}. Test rows: {len(test)} ({metrics['test_fraud_rows']} "
        f"fraud). Model size: {metrics['model_size_mb']} MB.",
    )


if __name__ == "__main__":
    main()
