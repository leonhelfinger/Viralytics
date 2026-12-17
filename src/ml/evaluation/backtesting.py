"""Time-based chronological backtesting validation engine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.ml.config import EVALUATION_DIR, TRAIN_TEST_SPLIT_RATIO, ensure_ml_directories
from src.ml.evaluation.metrics import evaluate_predictions
from src.ml.features.pipeline import MultimodalFeatureExtractor
from src.ml.targets.normalization import build_target_dataframe, fit_apply_targets


def chronological_split_3way(
    df: pd.DataFrame,
    time_col: str = "year",
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset chronologically into Train (80%), Validation (10%), and Test (10%) sets.

    Ensures zero temporal data leakage across all 3 partitions:
    - Train (oldest 80%): Model learning
    - Validation (middle 10%): Hyperparameter tuning & model selection
    - Test (newest 10%): Final unbiased holdout benchmarking
    """
    if time_col in df.columns:
        sorted_df = df.sort_values(by=[time_col], ascending=True).reset_index(drop=True)
    else:
        sorted_df = df.copy().reset_index(drop=True)

    n = len(sorted_df)
    if n < 6:
        raise ValueError(
            f"chronological_split_3way requires at least 6 rows, got {n}. "
            "Returning the full dataset as train/val/test would silently leak "
            "every row into every partition."
        )

    n_train = max(1, int(n * train_ratio))
    n_val = max(1, int(n * val_ratio))

    train_df = sorted_df.iloc[:n_train].reset_index(drop=True)
    val_df = sorted_df.iloc[n_train : n_train + n_val].reset_index(drop=True)
    test_df = sorted_df.iloc[n_train + n_val :].reset_index(drop=True)

    return train_df, val_df, test_df


def chronological_split(
    df: pd.DataFrame,
    time_col: str = "year",
    train_ratio: float = TRAIN_TEST_SPLIT_RATIO,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split dataset chronologically to prevent temporal data leakage (Train / Test)."""
    if time_col in df.columns:
        sorted_df = df.sort_values(by=[time_col], ascending=True).reset_index(drop=True)
    else:
        sorted_df = df.copy().reset_index(drop=True)

    n = len(sorted_df)
    n_train = max(1, int(n * train_ratio))
    if n < 4:
        raise ValueError(
            f"chronological_split requires at least 4 rows, got {n}. "
            "Returning the full dataset as both train and test would silently "
            "leak every row into both partitions."
        )
    return sorted_df.iloc[:n_train].reset_index(drop=True), sorted_df.iloc[n_train:].reset_index(
        drop=True
    )


def run_backtest(
    posts_df: pd.DataFrame,
    video_dir: Path | str | None = None,
    split_ratio: float = TRAIN_TEST_SPLIT_RATIO,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Execute complete chronological backtesting on historical posts."""
    ensure_ml_directories()
    out_dir = Path(output_dir or EVALUATION_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Target & Feature preparation (row-local targets only)
    df_targets = build_target_dataframe(posts_df, normalize=False)
    extractor = MultimodalFeatureExtractor()
    df_features = extractor.extract_dataframe(df_targets, video_dir=video_dir)

    # 2. Chronological Split (merge df_features and df_targets to preserve strict row alignment)
    feature_cols = [c for c in df_features.columns if c not in ["url", "platform"]]
    raw_target_cols = [
        c
        for c in [
            "year",
            "platform",
            "page",
            "views",
            "is_labeled",
            "target_er_log",
            "target_views_log",
        ]
        if c in df_targets.columns
    ]
    df_merged = pd.concat(
        [
            df_features[feature_cols].reset_index(drop=True),
            df_targets[raw_target_cols].reset_index(drop=True),
        ],
        axis=1,
    )

    # Drop unlabeled rows (missing engagement / non-positive views) before splitting
    df_merged = df_merged[df_merged["target_er_log"].notna()].reset_index(drop=True)

    train_df, test_df = chronological_split(df_merged, time_col="year", train_ratio=split_ratio)

    # Fit cross-row normalization on TRAIN only (no lookahead), then apply.
    train_df, test_df = fit_apply_targets(train_df, test_df)

    X_train = train_df[feature_cols].copy()
    y_train = train_df["target_er_zscore"].copy()

    X_test = test_df[feature_cols].copy()
    y_test = test_df["target_er_zscore"].copy()

    # 3. Train Model
    from src.ml.models.scoring import EngagementScoringModel

    model = EngagementScoringModel()
    model.fit(X_train, y_train, feature_names=feature_cols)

    # 4. Predict & Evaluate
    y_pred = model.predict(X_test)
    overall_metrics = evaluate_predictions(y_test.to_numpy(), y_pred)

    # Per-platform breakdown
    platform_metrics = {}
    for plat in test_df["platform"].unique():
        plat_mask = (test_df["platform"] == plat).to_numpy()
        if np.sum(plat_mask) > 1:
            plat_metrics = evaluate_predictions(
                y_test.to_numpy()[plat_mask],
                y_pred[plat_mask],
            )
            platform_metrics[str(plat)] = plat_metrics

    results = {
        "split_ratio": split_ratio,
        "train_samples": len(train_df),
        "test_samples": len(test_df),
        "overall_metrics": overall_metrics,
        "platform_metrics": platform_metrics,
        "feature_importances": model.feature_importances(top_k=10),
    }

    # Save report
    report_file = out_dir / "backtest_results.json"
    report_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def generate_backtest_report(results: dict[str, Any], output_path: str | Path | None = None) -> str:
    """Generate human-readable Markdown validation & backtesting report."""
    overall = results.get("overall_metrics", {})
    md = [
        "# Viralytics Model Backtesting & Validation Report",
        "",
        f"- **Train Samples:** {results.get('train_samples', 0)}",
        f"- **Test Samples:** {results.get('test_samples', 0)}",
        f"- **Split Strategy:** Strict Time-Based Chronological Split ({int(results.get('split_ratio', 0.8) * 100)}% Train / {round((1 - results.get('split_ratio', 0.8)) * 100)}% Test)",
        "",
        "## Overall Test Metrics",
        "",
        "| Metric | Score | Target Standard |",
        "| --- | --- | --- |",
        f"| **NDCG@3** | `{overall.get('ndcg_3', 0.0):.4f}` | > 0.65 |",
        f"| **NDCG@5** | `{overall.get('ndcg_5', 0.0):.4f}` | > 0.70 |",
        f"| **NDCG@10** | `{overall.get('ndcg_10', 0.0):.4f}` | > 0.75 |",
        f"| **Spearman Rank Corr (\\rho)** | `{overall.get('spearman_rho', 0.0):.4f}` | > 0.30 |",
        f"| **MAE** | `{overall.get('mae', 0.0):.4f}` | < 1.00 Z |",
        f"| **RMSE** | `{overall.get('rmse', 0.0):.4f}` | < 1.20 Z |",
        f"| **$R^2$** | `{overall.get('r2', 0.0):.4f}` | > 0.15 |",
        "",
        "## Top Predictive Feature Drivers",
        "",
    ]

    for rank, (feat, imp) in enumerate(results.get("feature_importances", []), start=1):
        md.append(f"{rank}. **`{feat}`**: {imp:.4f}")

    content = "\n".join(md)
    if output_path:
        Path(output_path).write_text(content, encoding="utf-8")
    return content
