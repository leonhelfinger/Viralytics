"""Validation & Backtesting metrics: NDCG@k, Spearman Rho, MAE, RMSE, and R2."""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def spearman_rho(y_true: np.ndarray | list[float], y_pred: np.ndarray | list[float]) -> float:
    """Compute Spearman rank correlation coefficient between ground truth and predicted scores."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if len(yt) < 2 or np.std(yt) == 0 or np.std(yp) == 0:
        return 0.0
    res, _ = spearmanr(yt, yp)
    return float(0.0 if np.isnan(res) else res)


def ndcg_at_k(
    y_true: np.ndarray | list[float],
    y_pred: np.ndarray | list[float],
    k: int = 5,
) -> float:
    """Compute Normalized Discounted Cumulative Gain at rank K (NDCG@k)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    n = len(yt)
    if n == 0:
        return 0.0
    k = min(k, n)

    # Shift relevance to be non-negative
    min_val = np.min(yt)
    rel = yt - min_val if min_val < 0 else yt.copy()

    # Sort indices by predicted score descending
    pred_order = np.argsort(-yp)[:k]
    # Sort indices by ground truth relevance descending for ideal DCG
    ideal_order = np.argsort(-rel)[:k]

    discounts = np.log2(np.arange(2, k + 2))
    dcg = np.sum((2.0 ** rel[pred_order] - 1.0) / discounts)
    idcg = np.sum((2.0 ** rel[ideal_order] - 1.0) / discounts)

    if idcg <= 0.0:
        return 1.0 if dcg == 0.0 else 0.0
    return float(np.clip(dcg / idcg, 0.0, 1.0))


def mae(y_true: np.ndarray | list[float], y_pred: np.ndarray | list[float]) -> float:
    """Mean Absolute Error."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if len(yt) == 0:
        return 0.0
    return float(np.mean(np.abs(yt - yp)))


def rmse(y_true: np.ndarray | list[float], y_pred: np.ndarray | list[float]) -> float:
    """Root Mean Squared Error."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if len(yt) == 0:
        return 0.0
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def r2_score_metric(y_true: np.ndarray | list[float], y_pred: np.ndarray | list[float]) -> float:
    """Coefficient of determination (R^2)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if len(yt) < 2:
        return 0.0
    ss_tot = np.sum((yt - np.mean(yt)) ** 2)
    ss_res = np.sum((yt - yp) ** 2)
    if ss_tot <= 0.0:
        return 0.0
    return float(1.0 - (ss_res / ss_tot))


def evaluate_predictions(
    y_true: np.ndarray | list[float],
    y_pred: np.ndarray | list[float],
) -> dict[str, float]:
    """Compute standard Viralytics evaluation summary suite."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)

    return {
        "spearman_rho": spearman_rho(yt, yp),
        "ndcg_3": ndcg_at_k(yt, yp, k=3),
        "ndcg_5": ndcg_at_k(yt, yp, k=5),
        "ndcg_10": ndcg_at_k(yt, yp, k=10),
        "mae": mae(yt, yp),
        "rmse": rmse(yt, yp),
        "r2": r2_score_metric(yt, yp),
    }
