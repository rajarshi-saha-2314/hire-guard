import json
import math

import joblib
import pandas as pd

from app.config import get_settings
from app.ml import predict
from app.ml.preprocess import TEXT_FIELDS, build_text, build_text_series, normalize_text

# --- preprocessing ----------------------------------------------------------------------


def test_build_text_joins_fields_in_order_and_skips_missing():
    record = {
        "title": "Data Entry",
        "company_profile": float("nan"),  # pandas empty cell
        "description": "Work from home",
        "requirements": None,
        "benefits": "Weekly pay",
        "location": "ignored",
    }
    assert build_text(record) == "Data Entry Work from home Weekly pay"


def test_dataset_masks_and_api_placeholders_map_to_same_tokens():
    dataset_style = normalize_text("Mail #EMAIL_0a1b2c# or visit #URL_ff00aa# / #PHONE_12ab#")
    api_style = normalize_text("Mail <EMAIL@gmail.com> or visit https://x.co/form / <PHONE>")
    assert dataset_style == api_style == "Mail emailtoken or visit urltoken / phonetoken"


def test_raw_contacts_are_normalised_too():
    assert normalize_text("hr@abc.com 9876543210 www.abc.com") == "emailtoken phonetoken urltoken"


def test_series_matches_single_record_function():
    df = pd.DataFrame([{f: f"{f} text" for f in TEXT_FIELDS}, {"title": "Only title"}])
    series = build_text_series(df)
    assert series.tolist() == [build_text(r) for r in df.to_dict("records")]


# --- prediction -------------------------------------------------------------------------


def test_predict_returns_probability():
    score = predict.predict_proba("Earn Rs 5000 daily from home, pay registration fee now")
    assert 0.0 <= score <= 1.0 and not math.isnan(score)


def test_scam_scores_higher_than_legit():
    scam = predict.predict_proba(
        "Data entry typing job, work from home, weekly payment, students and housewives apply"
    )
    legit = predict.predict_proba(
        "Backend engineer in Bengaluru. 3+ years Python and SQL. Two technical interviews."
    )
    assert scam > legit


def test_artifact_loads_only_once(monkeypatch):
    calls = []
    real_load = joblib.load

    def counting_load(path):
        calls.append(path)
        return real_load(path)

    predict.load_model.cache_clear()
    monkeypatch.setattr(predict.joblib, "load", counting_load)
    assert not predict.is_model_loaded()

    for text in ["first message to score", "second message to score", "third one"]:
        predict.predict_proba(text)

    assert len(calls) == 1
    assert predict.is_model_loaded()


MAX_ARTIFACT_BYTES = 20 * 1024 * 1024


def test_artifact_is_small_enough_to_commit_and_deploy():
    # GitHub warns above 50 MB and the free Render instance has 512 MB of RAM.
    assert get_settings().model_path.stat().st_size < MAX_ARTIFACT_BYTES


def test_artifact_carries_no_stop_words_payload():
    tfidf = predict.base_pipeline(predict.load_model()).named_steps["tfidf"]
    assert getattr(tfidf, "stop_words_", None) is None


def test_strip_for_saving_clears_stop_words():
    from scripts.train_model import build_pipeline, strip_for_saving

    model = build_pipeline()
    model.named_steps["tfidf"].stop_words_ = {f"term{i}" for i in range(1000)}
    assert strip_for_saving(model).named_steps["tfidf"].stop_words_ is None


def test_committed_metrics_are_reasonable():
    metrics_path = get_settings().model_path.with_name("metrics.json")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["f1_fraud"] > 0.7
    assert metrics["roc_auc"] > 0.9
    assert metrics["model_size_mb"] < 20
