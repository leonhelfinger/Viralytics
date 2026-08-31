"""Evaluation metrics and time-based chronological backtesting validation package."""

from __future__ import annotations

from src.ml.evaluation.backtesting import (
    chronological_split,
    chronological_split_3way,
    generate_backtest_report,
    run_backtest,
)
from src.ml.evaluation.metrics import (
    evaluate_predictions,
    mae,
    ndcg_at_k,
    r2_score_metric,
    rmse,
    spearman_rho,
)

__all__ = [
    "ndcg_at_k",
    "spearman_rho",
    "mae",
    "rmse",
    "r2_score_metric",
    "evaluate_predictions",
    "chronological_split",
    "chronological_split_3way",
    "run_backtest",
    "generate_backtest_report",
]
