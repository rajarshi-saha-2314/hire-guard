"""Threshold selection on a labelled split."""

import numpy as np

from app.ml.thresholds import (
    route_metrics,
    safe_threshold_for_recall_loss,
    scam_threshold_for_precision,
)

# 20 legit (scores 0.00-0.19) and 20 scams (scores 0.15-0.99), with some overlap.
LEGIT = np.round(np.arange(20) * 0.01, 2)
SCAM = np.round(np.concatenate([[0.15, 0.18], np.linspace(0.6, 0.99, 18)]), 4)
Y = np.array([0] * 20 + [1] * 20)
P = np.concatenate([LEGIT, SCAM])


def test_scam_threshold_is_lowest_meeting_precision():
    t = scam_threshold_for_precision(Y, P, target_precision=0.95, min_support=5)
    flagged = t <= P
    assert Y[flagged].mean() >= 0.95
    # One step lower would flag a legit post and break the target or equal it no more.
    assert t == 0.6


def test_scam_threshold_none_without_enough_support():
    assert scam_threshold_for_precision(Y, P, target_precision=1.0, min_support=50) is None


def test_safe_threshold_respects_recall_loss():
    # 2 of 20 scams score <= 0.18; allowing 5% loss means at most 1 scam may be lost.
    t = safe_threshold_for_recall_loss(Y, P, max_recall_loss=0.05)
    lost = ((t >= P) & (Y == 1)).sum() / Y.sum()
    assert lost <= 0.05 and t < 0.18
    assert t == 0.17


def test_route_metrics_shares_add_up():
    r = route_metrics(Y, P, fast_scam=0.6, fast_safe=0.05)
    assert r["fast_scam_precision"] == 1.0
    assert abs(r["fast_scam_share"] + r["fast_safe_share"] + r["uncertain_share"] - 1) < 1e-9
