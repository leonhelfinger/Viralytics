"""Tests for Active Learning, Performance Tracking, and Drift Detection (Phase 6)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.ml.feedback.drift import (
    PredictionDriftMonitor,
    build_psi_baseline,
    check_retraining_trigger,
    compute_psi,
    compute_psi_from_baseline,
)
from src.ml.feedback.tracker import PerformanceTracker, PredictionLogger


def test_prediction_logger_and_tracker_reconciliation(tmp_path):
    logger = PredictionLogger(feedback_dir=tmp_path)
    tracker = PerformanceTracker(feedback_dir=tmp_path)

    # 1. Log prediction
    logger.log_prediction(
        post_id="post_123",
        platform="TT",
        predicted_zscore=1.25,
        predicted_percentile=88.5,
        caption="Try of the year!",
    )

    # 2. Record 24h actual performance
    tracker.record_actuals(
        post_id="post_123",
        platform="TT",
        window_hours=24,
        views=25000,
        likes=2000,
        comments=150,
        shares=100,
    )

    # 3. Reconcile
    reconciled = tracker.reconcile_feedback()
    assert len(reconciled) == 1
    assert "actual_engagement_rate" in reconciled.columns
    assert "residual" in reconciled.columns
    assert "absolute_error" in reconciled.columns


def test_compute_psi_identical_vs_shifted():
    baseline = np.random.normal(loc=0.0, scale=1.0, size=500)
    identical = np.random.normal(loc=0.0, scale=1.0, size=500)
    shifted = np.random.normal(loc=2.5, scale=1.5, size=500)

    psi_id = compute_psi(baseline, identical)
    psi_shift = compute_psi(baseline, shifted)

    assert psi_id < 0.10
    assert psi_shift > 0.25


def test_check_retraining_trigger():
    rng = np.random.default_rng(42)
    baseline_df = pd.DataFrame(
        {
            "hook_motion_score": rng.normal(0.2, 0.05, 200),
            "wpm": rng.normal(150, 15, 200),
        }
    )

    # Non-drifted current
    current_ok = pd.DataFrame(
        {
            "hook_motion_score": rng.normal(0.2, 0.05, 200),
            "wpm": rng.normal(150, 15, 200),
        }
    )
    res_ok = check_retraining_trigger(baseline_df, current_ok)
    assert res_ok["retrain_required"] is False

    # Drifted current
    current_drifted = pd.DataFrame(
        {
            "hook_motion_score": rng.normal(0.9, 0.2, 200),
            "wpm": rng.normal(240, 30, 200),
        }
    )
    res_drift = check_retraining_trigger(baseline_df, current_drifted)
    assert res_drift["retrain_required"] is True


def test_psi_baseline_roundtrip_and_monitor(tmp_path):
    rng = np.random.default_rng(0)
    # A baseline distribution (wpm-like, right-skewed).
    base_vals = rng.normal(135.0, 30.0, 2000)
    base_df = pd.DataFrame({"wpm": base_vals, "char_count": rng.normal(80.0, 25.0, 2000)})

    baseline = build_psi_baseline(base_df, ["wpm", "char_count"])

    # Same distribution -> PSI near zero.
    current_same = rng.normal(135.0, 30.0, 500)
    psi_same = compute_psi_from_baseline(
        current_same, baseline["wpm"]["edges"], baseline["wpm"]["expected"]
    )
    assert psi_same < 0.1

    # Shifted distribution -> PSI clearly positive.
    current_shifted = rng.normal(100.0, 30.0, 500)
    psi_shifted = compute_psi_from_baseline(
        current_shifted, baseline["wpm"]["edges"], baseline["wpm"]["expected"]
    )
    assert psi_shifted > psi_same

    # Monitor round-trip: in-distribution -> no drift; shifted -> drift.
    path = tmp_path / "baseline.json"
    path.write_text(__import__("json").dumps(baseline), encoding="utf-8")
    mon = PredictionDriftMonitor(path, window_size=2000)
    names = mon._feature_names
    for _ in range(500):
        mon.record(names, np.array([rng.normal(135.0, 30.0), rng.normal(80.0, 25.0)]))
    assert mon.status(min_samples=100)["drifted_features_count"] == 0

    for _ in range(500):
        mon.record(names, np.array([rng.normal(80.0, 30.0), rng.normal(80.0, 25.0)]))
    st = mon.status(min_samples=100)
    assert st["drifted_features_count"] > 0
    assert "wpm" in st["drifted_features"]
