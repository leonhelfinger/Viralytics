"""Tests for Evaluation Metrics and Chronological Backtesting (Phase 4)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ml.evaluation.backtesting import chronological_split, generate_backtest_report
from src.ml.evaluation.metrics import (
    evaluate_predictions,
    mae,
    ndcg_at_k,
    rmse,
    spearman_rho,
)


def test_ndcg_at_k_perfect_ranking():
    y_true = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    y_pred = np.array([50.0, 40.0, 30.0, 20.0, 10.0])
    score = ndcg_at_k(y_true, y_pred, k=5)
    assert score == pytest.approx(1.0)


def test_spearman_rho():
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    rho = spearman_rho(y_true, y_pred)
    assert rho == pytest.approx(1.0)

    # Inverted ranking
    y_inv = np.array([50.0, 40.0, 30.0, 20.0, 10.0])
    rho_inv = spearman_rho(y_true, y_inv)
    assert rho_inv == pytest.approx(-1.0)


def test_mae_rmse_r2():
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.5, 2.5, 3.5, 4.5])
    assert mae(y_true, y_pred) == pytest.approx(0.5)
    assert rmse(y_true, y_pred) == pytest.approx(0.5)

    ev = evaluate_predictions(y_true, y_pred)
    assert "ndcg_3" in ev
    assert "spearman_rho" in ev
    assert "mae" in ev
    assert "rmse" in ev


def test_chronological_split():
    df = pd.DataFrame(
        {
            "year": [2022, 2023, 2024, 2025, 2026],
            "value": [10, 20, 30, 40, 50],
        }
    )
    train, test = chronological_split(df, time_col="year", train_ratio=0.6)
    assert len(train) == 3
    assert len(test) == 2
    assert max(train["year"]) <= min(test["year"])


def test_generate_backtest_report():
    results = {
        "train_samples": 80,
        "test_samples": 20,
        "split_ratio": 0.8,
        "overall_metrics": {
            "ndcg_3": 0.85,
            "ndcg_5": 0.88,
            "ndcg_10": 0.90,
            "spearman_rho": 0.55,
            "mae": 0.42,
            "rmse": 0.58,
            "r2": 0.38,
        },
        "feature_importances": [("wpm", 0.35), ("hook_motion_score", 0.28)],
    }
    report = generate_backtest_report(results)
    assert "Viralytics Model Backtesting" in report
    assert "0.8500" in report
    assert "wpm" in report


def test_run_backtest_shuffled_rows_alignment(tmp_path):
    from src.ml.evaluation.backtesting import run_backtest

    # Construct shuffled posts across years 2022 to 2025
    df_posts = pd.DataFrame(
        {
            "post_id": [f"post_{i}" for i in range(12)],
            "url": [f"https://instagram.com/p/{i}" for i in range(12)],
            "platform": ["IG"] * 12,
            "content": [f"Post caption {i} #rugby" for i in range(12)],
            "published_at": ["2023-01-01T00:00:00Z"] * 12,
            "year": [2025, 2022, 2024, 2023, 2025, 2022, 2023, 2024, 2025, 2022, 2023, 2024],
            "views": [1000 * (i + 1) for i in range(12)],
            "likes": [100 * (i + 1) for i in range(12)],
            "comments": [10 * (i + 1) for i in range(12)],
            "shares": [5 * (i + 1) for i in range(12)],
        }
    )

    res = run_backtest(df_posts, split_ratio=0.75, output_dir=tmp_path)
    assert res["train_samples"] > 0
    assert res["test_samples"] > 0
    assert "overall_metrics" in res
    assert "spearman_rho" in res["overall_metrics"]


def test_walk_forward_validation(tmp_path):
    from src.ml.evaluation.walk_forward import run_walk_forward_validation

    df_posts = pd.DataFrame(
        {
            "post_id": [f"post_{i}" for i in range(24)],
            "url": [f"https://instagram.com/p/{i}" for i in range(24)],
            "platform": ["IG", "FB", "TT", "YT"] * 6,
            "content": [f"Post caption {i} #rugby" for i in range(24)],
            "published_at": ["2023-01-01T00:00:00Z"] * 24,
            "year": [2022] * 8 + [2023] * 8 + [2024] * 8,
            "views": [1000 * (i + 1) for i in range(24)],
            "likes": [50 * ((i % 7) + 1) for i in range(24)],
            "comments": [10 * ((i % 3) + 1) for i in range(24)],
            "shares": [5 * ((i % 4) + 1) for i in range(24)],
        }
    )

    wf_results = run_walk_forward_validation(
        df_posts,
        time_decay_weight=True,
        output_dir=tmp_path,
    )
    assert wf_results["num_folds"] == 2
    assert wf_results["num_valid_folds"] == 2
    assert "pooled_metrics" in wf_results
    assert "spearman_rho" in wf_results["pooled_metrics"]
    assert "baseline_mae" in wf_results["folds"][0]
    assert "baseline_r2" in wf_results["folds"][0]
    assert Path(wf_results["report_json"]).is_file()
    assert Path(wf_results["report_md"]).is_file()


def test_walk_forward_degeneracy_filtering(tmp_path):
    """Verify that folds with constant / zero-variance targets are marked degenerate and excluded from pooled metrics."""
    from src.ml.evaluation.walk_forward import run_walk_forward_validation

    # Year 2022 has constant engagement (std=0), while 2023 & 2024 have valid varying engagement
    df_posts = pd.DataFrame(
        {
            "post_id": [f"post_{i}" for i in range(24)],
            "url": [f"https://instagram.com/p/{i}" for i in range(24)],
            "platform": ["TT"] * 8 + ["IG", "FB", "TT", "YT"] * 4,
            "content": [f"Post caption {i} #rugby" for i in range(24)],
            "published_at": ["2023-01-01T00:00:00Z"] * 24,
            "year": [2022] * 8 + [2023] * 8 + [2024] * 8,
            # Constant ER in 2022 (first 8 rows), varying in 2023 & 2024
            "views": [0] * 8 + [1000 * (i + 1) for i in range(8, 24)],
            "engagement": [0] * 8 + [50 * ((i % 5) + 1) for i in range(8, 24)],
        }
    )

    wf_results = run_walk_forward_validation(
        df_posts,
        time_decay_weight=True,
        output_dir=tmp_path,
    )
    assert wf_results["num_folds_total"] == 2
    # Fold 1 (Train 2022 -> Test 2023) has constant train targets -> marked degenerate
    assert wf_results["folds"][0]["degenerate"] is True
    # Fold 2 (Train 2022-2023 -> Test 2024) has non-constant train and test targets -> valid
    assert wf_results["folds"][1]["degenerate"] is False
    assert wf_results["num_valid_folds"] == 1
    assert len(wf_results["degenerate_folds"]) == 1
    assert "spearman_rho" in wf_results["pooled_metrics"]
