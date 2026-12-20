"""Settings: routing thresholds come from metrics.json unless an env var overrides them."""

import json

from app.config import Settings, get_settings, load_model_metrics


def write_artifacts(tmp_path, thresholds: dict | None):
    model = tmp_path / "model.joblib"
    model.write_bytes(b"")
    if thresholds is not None:
        (tmp_path / "metrics.json").write_text(json.dumps({"thresholds": thresholds}))
    return model


def test_tuned_thresholds_replace_defaults(tmp_path):
    model = write_artifacts(
        tmp_path,
        {"fast_scam_ml_alone": 0.61, "fast_safe_ml_max": 0.02, "fast_scam_ml_with_hard_rule": 0.4},
    )
    s = Settings(model_path=model)
    assert (s.fast_scam_ml_alone, s.fast_safe_ml_max, s.fast_scam_ml_with_hard_rule) == (
        0.61,
        0.02,
        0.4,
    )
    # The ML fallback uses the same calibrated cut-offs.
    assert (s.fallback_scam_threshold, s.fallback_suspicious_threshold) == (0.61, 0.02)


def test_env_var_wins_over_tuned_value(tmp_path, set_env):
    model = write_artifacts(tmp_path, {"fast_scam_ml_alone": 0.61, "fast_safe_ml_max": 0.02})
    set_env(MODEL_PATH=str(model), FAST_SAFE_ML_MAX="0.1")
    s = get_settings()
    assert s.fast_safe_ml_max == 0.1
    assert s.fast_scam_ml_alone == 0.61


def test_missing_metrics_keeps_defaults(tmp_path):
    s = Settings(model_path=write_artifacts(tmp_path, None))
    assert (s.fast_scam_ml_alone, s.fast_safe_ml_max) == (0.9, 0.15)


def test_committed_model_ships_validation_thresholds():
    metrics = load_model_metrics(get_settings().model_path)
    th = metrics["thresholds"]
    assert th["source"]["fast_scam_ml_alone"] == "validation"
    assert th["source"]["fast_safe_ml_max"] == "validation"
    assert 0 < th["fast_safe_ml_max"] < th["fast_scam_ml_alone"] < 1
    assert metrics["validation"]["routing"]["fast_scam_precision"] >= 0.95
    assert metrics["validation"]["routing"]["fast_safe_scam_recall_loss"] <= 0.02
    assert metrics["calibration"] == {"method": "sigmoid", "fitted_on": "validation"}
