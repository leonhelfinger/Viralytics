"""Tests for Target Engineering and Cross-Platform Normalization (Phase 2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ml.targets.metrics import (
    compute_engagement_rate,
    compute_retention_proxy,
)
from src.ml.targets.normalization import (
    apply_target_normalization,
    build_target_dataframe,
    fit_apply_targets,
    fit_target_normalization,
    log_transform_series,
)


def test_compute_engagement_rate():
    views = pd.Series([1000, 2000, 0])
    likes = pd.Series([50, 100, 10])
    comments = pd.Series([10, 20, 0])
    shares = pd.Series([5, 10, 0])

    er = compute_engagement_rate(views, likes, comments, shares)
    assert er.iloc[0] == pytest.approx(0.065)
    assert er.iloc[1] == pytest.approx(0.065)
    assert er.iloc[2] == 0.0


def test_compute_retention_proxy():
    hours = pd.Series([1.0, 2.0])  # 3600s, 7200s
    views = pd.Series([100, 200])
    duration_s = pd.Series([30.0, 30.0])  # expected 3000s, 6000s

    ret = compute_retention_proxy(hours, views, duration_s)
    assert ret.iloc[0] == pytest.approx(1.2)
    assert ret.iloc[1] == pytest.approx(1.2)


def test_log_transform_series():
    s = pd.Series([0, 9, 99])
    res = log_transform_series(s, epsilon=1.0)
    assert res.iloc[0] == pytest.approx(0.0)
    assert res.iloc[1] == pytest.approx(1.0)
    assert res.iloc[2] == pytest.approx(2.0)


def test_build_target_dataframe():
    df = pd.DataFrame(
        {
            "platform": ["TT", "TT", "FB", "FB"],
            "page": ["AB", "AB", "AB", "AB"],
            "views": [10000, 50000, 500, 2000],
            "engagement": [500, 4000, 50, 150],
            "hours": [5.0, 30.0, 0.5, 2.0],
            "duration_s": [30.0, 30.0, 30.0, 30.0],
        }
    )

    out = build_target_dataframe(df)
    assert "engagement_rate" in out.columns
    assert "virality_score" in out.columns
    assert "target_er_zscore" in out.columns
    assert "target_engagement_percentile" in out.columns
    assert "is_top_performer" in out.columns

    # Z-scores within groups should be finite
    assert not out["target_er_zscore"].isna().any()
    assert (out["target_engagement_percentile"] >= 0).all()
    assert (out["target_engagement_percentile"] <= 100).all()


def test_normalization_fits_on_train_without_lookahead():
    """Cross-row target stats must be fitted on train only (no temporal leakage).

    Build a dataset where engagement trends upward over time. A leaky fit that
    uses the full dataset flattens the trend (future rows inform past z-scores);
    a fit-on-train flow preserves it: test rows are z-scored against the train
    distribution, not their own.
    """
    n = 60
    df = pd.DataFrame(
        {
            "platform": ["FB"] * n,
            "page": ["P1"] * n,
            "year": np.repeat([2022, 2023, 2024], 20),
            "views": (1000 * (1 + np.arange(n) * 0.05)).astype(float),
            "engagement": (100 * (1 + np.arange(n) * 0.10)).astype(float),
            "hours": np.full(n, 1.0),
            "duration_s": np.full(n, 30.0),
        }
    )

    # Leaky: fit + apply on the FULL dataset in one shot.
    leaky = build_target_dataframe(df)

    # Leak-free: raw -> chronological split -> fit on train -> apply.
    raw = build_target_dataframe(df, normalize=False)
    raw = raw[raw["is_labeled"] == 1].sort_values("year").reset_index(drop=True)
    n_train = int(len(raw) * 0.8)
    train, test = raw.iloc[:n_train].copy(), raw.iloc[n_train:].copy()
    train, test = fit_apply_targets(train, test)

    # The leak-free test labels must differ from the leaky ones (leak removal
    # actually changes the labels), and the leak-free z-score of test rows is
    # centered on the train distribution, not zero-mean over test itself.
    leaky_test = (
        leaky[leaky["is_labeled"] == 1]
        .sort_values("year")
        .reset_index(drop=True)
        .iloc[n_train:]
        .reset_index(drop=True)
    )
    assert not np.allclose(
        leaky_test["target_er_zscore"].to_numpy(), test["target_er_zscore"].to_numpy(), atol=1e-6
    )

    # Outputs must be finite and percentile bounded.
    assert not test["target_er_zscore"].isna().any()
    assert test["target_engagement_percentile"].between(0.0, 100.0).all()


def test_fit_apply_reference_is_reusable():
    """A fitted reference applies identically to any split (train/val/test)."""
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {
            "platform": rng.choice(["FB", "IG"], 40),
            "page": rng.choice(["P1", "P2"], 40),
            "year": np.repeat([2022, 2023, 2024, 2025], 10),
            "views": rng.uniform(100, 5000, 40),
            "engagement": rng.uniform(10, 400, 40),
            "hours": np.full(40, 1.0),
            "duration_s": np.full(40, 30.0),
        }
    )
    raw = build_target_dataframe(df, normalize=False)
    raw = raw[raw["is_labeled"] == 1].reset_index(drop=True)
    ref = fit_target_normalization(raw)
    applied = apply_target_normalization(raw, ref)
    assert applied["target_er_zscore"].notna().any()
    assert applied["target_engagement_percentile"].between(0.0, 100.0).all()
