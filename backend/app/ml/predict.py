"""Loads the trained model once per process and scores text."""

import logging
from functools import lru_cache

import joblib
from sklearn.base import ClassifierMixin
from sklearn.pipeline import Pipeline

from app.config import get_settings
from app.ml.preprocess import build_text

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def load_model() -> ClassifierMixin:
    """The calibrated classifier: TF-IDF + LR pipeline wrapped in a sigmoid calibrator."""
    # Loading takes ~1 s and some memory, so it happens once and is cached for the process.
    path = get_settings().model_path
    logger.info("Loading ML model from %s", path)
    return joblib.load(path)


def base_pipeline(model: ClassifierMixin) -> Pipeline:
    """The TF-IDF + LR pipeline inside the calibrator (or the model itself if it is one)."""
    if isinstance(model, Pipeline):
        return model
    frozen = model.calibrated_classifiers_[0].estimator  # FrozenEstimator
    return frozen.estimator


def is_model_loaded() -> bool:
    return load_model.cache_info().currsize > 0


def predict_proba(text: str) -> float:
    """Probability (0-1) that the text is a fraudulent job post."""
    model = load_model()
    features = build_text({"description": text})
    return float(model.predict_proba([features])[0][1])
