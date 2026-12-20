"""Pick the routing thresholds from the validation split.

The LLM only runs when rules + ML are unsure, so two thresholds decide most of the cost
and most of the risk:

- fast_scam: the lowest ML score at which "SCAM without asking the LLM" is still right at
  least `target_precision` of the time (a false SCAM scares off a genuine employer).
- fast_safe: the highest ML score at which "SAFE without asking the LLM" loses at most
  `max_recall_loss` of the real scams (a false SAFE is the costly mistake).

Both are chosen on validation data only; the test split is never used for tuning.
"""

import numpy as np


def scam_threshold_for_precision(
    y_true: np.ndarray, scores: np.ndarray, target_precision: float = 0.95, min_support: int = 10
) -> float | None:
    """Smallest threshold t where precision of (score >= t) >= target, with at least
    `min_support` cases flagged. None if no threshold qualifies."""
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    for t in np.unique(scores):  # ascending: the first qualifying t flags the most cases
        flagged = scores >= t
        n = int(flagged.sum())
        if n < min_support:
            return None  # higher thresholds only flag fewer cases
        if y_true[flagged].mean() >= target_precision:
            return float(t)
    return None


def safe_threshold_for_recall_loss(
    y_true: np.ndarray, scores: np.ndarray, max_recall_loss: float = 0.02
) -> float:
    """Largest threshold t where (score <= t) contains at most `max_recall_loss` of all
    scams. Returns 0.0 if even the lowest score already loses too many."""
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    n_scam = int(y_true.sum())
    best = 0.0
    for t in np.unique(scores):  # ascending; the loss only grows with t
        lost = int(((scores <= t) & (y_true == 1)).sum())
        if lost / n_scam > max_recall_loss:
            break
        best = float(t)
    return best


def route_metrics(
    y_true: np.ndarray, scores: np.ndarray, fast_scam: float, fast_safe: float
) -> dict:
    """How the ML-only parts of routing behave on a labelled split."""
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    n, n_scam = len(y_true), int(y_true.sum())
    scam_path, safe_path = scores >= fast_scam, scores <= fast_safe
    return {
        "fast_scam_threshold": round(fast_scam, 4),
        "fast_scam_precision": round(float(y_true[scam_path].mean()), 4)
        if scam_path.any()
        else None,
        "fast_scam_share": round(float(scam_path.mean()), 4),
        "fast_safe_threshold": round(fast_safe, 4),
        "fast_safe_scam_recall_loss": round(int((safe_path & (y_true == 1)).sum()) / n_scam, 4),
        "fast_safe_share": round(float(safe_path.mean()), 4),
        "uncertain_share": round(float((~scam_path & ~safe_path).mean()), 4),
        "rows": n,
    }
