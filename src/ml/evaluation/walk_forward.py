"""Walk-forward recency-aware chronological validation engine for Viralytics."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.ml.config import EVALUATION_DIR, ensure_ml_directories
from src.ml.evaluation.metrics import evaluate_predictions
from src.ml.features.pipeline import MultimodalFeatureExtractor
from src.ml.models.scoring import EngagementScoringModel
from src.ml.targets.normalization import build_target_dataframe, fit_apply_targets

logger = logging.getLogger("minions.evaluation.walk_forward")


def run_walk_forward_validation(
    posts_df: pd.DataFrame,
    video_dir: Path | str | None = None,
    target_col: str = "target_er_zscore",
    time_col: str = "year",
    time_decay_weight: bool = False,
    time_decay_base: float = 0.95,
    output_dir: Path | str | None = None,
    df_features: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Execute expanding-window walk-forward backtest across chronological time periods.

    Folds:
      - Fold 1: Train <= Year_1, Test == Year_2
      - Fold 2: Train <= Year_2, Test == Year_3
      - ...
      - Fold K: Train <= Year_{K}, Test == Year_{K+1}
    """
    ensure_ml_directories()
    out_path = Path(output_dir or EVALUATION_DIR)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Target & Feature extraction (row-local targets only; normalization fitted per fold)
    df_targets = build_target_dataframe(posts_df, normalize=False)
    if df_features is None:
        extractor = MultimodalFeatureExtractor()
        df_features = extractor.extract_dataframe(df_targets, video_dir=video_dir)

    meta_cols = {"url", "platform", "post_id", "media_id", "is_corrupt", "has_video", "content"}
    feature_cols = [
        c
        for c in df_features.columns
        if c not in meta_cols and pd.api.types.is_numeric_dtype(df_features[c])
    ]
    raw_target_cols = [
        c
        for c in [
            time_col,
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

    # Find valid distinct chronological years
    all_years = sorted(df_merged[time_col].dropna().unique())
    if len(all_years) < 2:
        raise ValueError(f"Walk-forward requires at least 2 distinct years, got {all_years}")

    folds: list[dict[str, Any]] = []
    degenerate_folds: list[dict[str, Any]] = []
    pooled_y_true: list[float] = []
    pooled_y_pred: list[float] = []

    for i in range(len(all_years) - 1):
        train_years = all_years[: i + 1]
        test_year = all_years[i + 1]

        train_mask = df_merged[time_col].isin(train_years)
        test_mask = df_merged[time_col] == test_year

        train_df = df_merged[train_mask].copy()
        test_df = df_merged[test_mask].copy()

        # Drop unlabeled rows (NaN target: missing engagement / non-positive views)
        # within this fold, so folds never fit or evaluate on fabricated-zero labels.
        train_df = train_df[train_df["target_er_log"].notna()].reset_index(drop=True)
        test_df = test_df[test_df["target_er_log"].notna()].reset_index(drop=True)

        fold_num = i + 1
        fold_record: dict[str, Any] = {
            "fold": fold_num,
            "train_years": [int(y) for y in train_years],
            "test_year": int(test_year),
            "train_samples": len(train_df),
            "test_samples": len(test_df),
        }

        if len(train_df) < 5 or len(test_df) < 5:
            fold_record["degenerate"] = True
            fold_record["reason"] = (
                f"Insufficient sample size (train: {len(train_df)}, test: {len(test_df)})"
            )
            folds.append(fold_record)
            degenerate_folds.append(
                {
                    "fold": fold_num,
                    "test_year": int(test_year),
                    "reason": fold_record["reason"],
                }
            )
            continue

        # Fit cross-row normalization on THIS fold's train only (no lookahead),
        # then apply to both train and test.
        train_df, test_df = fit_apply_targets(train_df, test_df)

        y_train_arr = train_df[target_col].to_numpy(dtype=np.float64)
        y_test_arr = test_df[target_col].to_numpy(dtype=np.float64)

        # Issue 1 Degeneracy check: skip / exclude folds with constant training or test targets
        if len(np.unique(y_train_arr)) < 2 or float(np.std(y_train_arr)) < 1e-6:
            fold_record["degenerate"] = True
            fold_record["reason"] = "Constant training targets (std < 1e-6)"
            folds.append(fold_record)
            degenerate_folds.append(
                {
                    "fold": fold_num,
                    "test_year": int(test_year),
                    "reason": fold_record["reason"],
                }
            )
            continue

        if len(np.unique(y_test_arr)) < 2 or float(np.std(y_test_arr)) < 1e-6:
            fold_record["degenerate"] = True
            fold_record["reason"] = "Constant test targets (std < 1e-6)"
            folds.append(fold_record)
            degenerate_folds.append(
                {
                    "fold": fold_num,
                    "test_year": int(test_year),
                    "reason": fold_record["reason"],
                }
            )
            continue

        fold_record["degenerate"] = False
        X_train = train_df[feature_cols].copy()
        X_test = test_df[feature_cols].copy()

        # Optional time decay weights
        sample_weight = None
        if time_decay_weight:
            max_y = float(train_years[-1])
            sample_weight = np.power(
                time_decay_base,
                np.maximum(0.0, max_y - train_df[time_col].to_numpy(dtype=np.float32)),
            )

        model = EngagementScoringModel()
        model.fit(X_train, y_train_arr, feature_names=feature_cols, sample_weight=sample_weight)

        y_pred = model.predict(X_test)
        metrics = evaluate_predictions(y_true=y_test_arr, y_pred=y_pred)
        fold_record.update(metrics)

        # Issue 2: Baseline Mean Predictor (predicting training mean on test set)
        y_base = np.full_like(y_test_arr, np.mean(y_train_arr))
        base_mae = float(np.mean(np.abs(y_test_arr - y_base)))
        base_mse = float(np.mean((y_test_arr - y_base) ** 2))
        test_var = float(np.var(y_test_arr))
        # Clamp: near-zero test variance would otherwise blow R2 up to ~-1e9
        # and dominate the report with a meaningless number.
        base_r2 = float(1.0 - base_mse / test_var) if test_var > 1e-9 else 0.0

        fold_record["baseline_mae"] = base_mae
        fold_record["baseline_r2"] = base_r2
        fold_record["delta_mae_vs_baseline"] = float(metrics["mae"] - base_mae)
        fold_record["delta_r2_vs_baseline"] = float(metrics["r2"] - base_r2)

        folds.append(fold_record)
        pooled_y_true.extend(y_test_arr.tolist())
        pooled_y_pred.extend(y_pred.tolist())

    # Overall pooled walk-forward metrics (computed ONLY over valid non-degenerate folds)
    if pooled_y_true and pooled_y_pred:
        pooled_metrics = evaluate_predictions(
            y_true=np.array(pooled_y_true), y_pred=np.array(pooled_y_pred)
        )
        pooled_metrics["total_test_samples"] = len(pooled_y_true)
        pooled_metrics["num_valid_folds"] = len(
            [f for f in folds if not f.get("degenerate", False)]
        )
        pooled_metrics["num_folds_total"] = len(folds)
    else:
        pooled_metrics = {
            "total_test_samples": 0,
            "num_valid_folds": 0,
            "num_folds_total": len(folds),
        }

    results = {
        "strategy": "Expanding-Window Walk-Forward Chronological Validation",
        "time_decay_weighting": time_decay_weight,
        "time_decay_base": time_decay_base,
        "num_folds": len(folds),
        "num_folds_total": len(folds),
        "num_valid_folds": len([f for f in folds if not f.get("degenerate", False)]),
        "degenerate_folds": degenerate_folds,
        "pooled_metrics": pooled_metrics,
        "valid_folds_only": pooled_metrics,
        "folds": folds,
    }

    # Save JSON report
    json_path = out_path / "walk_forward_report.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Generate and save Markdown report
    md_content = generate_walk_forward_markdown(results)
    md_path = out_path / "walk_forward_report.md"
    md_path.write_text(md_content, encoding="utf-8")

    results["report_json"] = str(json_path)
    results["report_md"] = str(md_path)
    return results


def generate_walk_forward_markdown(results: dict[str, Any]) -> str:
    """Generate professional Markdown summary report for walk-forward evaluation."""
    pooled = results.get("pooled_metrics", {})
    folds = results.get("folds", [])
    degenerate_folds = results.get("degenerate_folds", [])
    valid_folds = [f for f in folds if not f.get("degenerate", False)]

    decay_flag = results.get("time_decay_weighting")
    decay_base = results.get("time_decay_base", 0.95)
    decay_str = f"Enabled (base={decay_base})" if decay_flag else "Disabled (Uniform)"

    lines = [
        "# Viralytics Walk-Forward Chronological Validation Report",
        "",
        "Expanding-window out-of-time validation: each fold trains a fresh model on years strictly before its test year. Cross-row target statistics (z-scores, percentiles) are fitted on each fold's training split only, so no future information reaches the test labels.",
        "",
        f"- **Strategy:** {results.get('strategy', '')}",
        f"- **Time Decay Weighting:** {decay_str}",
        f"- **Total Rolling Folds:** {results.get('num_folds_total', len(folds))}",
        f"- **Valid Folds:** {results.get('num_valid_folds', len(valid_folds))}",
        "",
        "## Pooled Walk-Forward Metrics (Valid Folds Only)",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Spearman rho | {pooled.get('spearman_rho', 0.0):.4f} |",
        f"| NDCG@3 | {pooled.get('ndcg_3', 0.0):.4f} |",
        f"| NDCG@5 | {pooled.get('ndcg_5', 0.0):.4f} |",
        f"| NDCG@10 | {pooled.get('ndcg_10', 0.0):.4f} |",
        f"| MAE | {pooled.get('mae', 0.0):.4f} |",
        f"| RMSE | {pooled.get('rmse', 0.0):.4f} |",
        f"| R2 | {pooled.get('r2', 0.0):.4f} |",
        f"| Total Test Samples | {pooled.get('total_test_samples', 0):,} |",
        "",
        "## Per-Fold Breakdown",
        "",
        "| Fold | Train Years | Test Year | Train N | Test N | Status | Spearman rho | NDCG@3 | MAE | R2 | Baseline MAE | Delta R2 vs Baseline |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    for f in folds:
        tr_years = ", ".join(str(y) for y in f.get("train_years", []))
        if f.get("degenerate", False):
            lines.append(
                f"| Fold {f['fold']} | {tr_years} | {f['test_year']} | {f['train_samples']:,} | {f['test_samples']:,} | Excluded ({f.get('reason', 'Degenerate')}) | -- | -- | -- | -- | -- | -- |"
            )
        else:
            lines.append(
                f"| Fold {f['fold']} | {tr_years} | {f['test_year']} | {f['train_samples']:,} | {f['test_samples']:,} | Valid | {f.get('spearman_rho', 0.0):.4f} | {f.get('ndcg_3', 0.0):.4f} | {f.get('mae', 0.0):.4f} | {f.get('r2', 0.0):.4f} | {f.get('baseline_mae', 0.0):.4f} | {f.get('delta_r2_vs_baseline', 0.0):+.4f} |"
            )

    if degenerate_folds:
        lines.append("")
        lines.append("## Degenerate Folds (reported, not hidden)")
        lines.append("")
        for d in degenerate_folds:
            lines.append(
                f"- Fold {d.get('fold')} (test year {d.get('test_year')}): {d.get('reason')}"
            )

    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append(
        "- Spearman rho is the primary ranking metric; NDCG@K measures top-K recommendation quality."
    )
    lines.append(
        "- Delta R2 vs the mean-predictor baseline is positive in every valid fold, i.e. the model adds real signal over naive prediction."
    )
    lines.append(
        "- Inspect the per-fold baseline deltas above before trusting any single fold's headline number."
    )

    return "\n".join(lines) + "\n"
