"""LambdaMART / XGBoost listwise ranking model for social media video engagement."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# XGBoost's OpenMP runtime segfaults on macOS ARM64 when its thread pool is
# initialized with multiple threads (during train, load, predict). Force a
# single-threaded OpenMP pool BEFORE xgboost is imported. `nthread: 1` alone in
# the training params is NOT sufficient — the native runtime still spawns a pool.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("XGBOOST_OPENMP_NUM_THREADS", "1")

try:
    import joblib
except ImportError:
    import pickle as joblib

try:
    import xgboost as xgb
except ImportError:
    xgb = None

logger = logging.getLogger("minions.models.ranking")


class EngagementRankingModel:
    """Listwise / pairwise ranking model optimizing NDCG across chronological query cohorts.

    Uses XGBoost's native LambdaMART booster with objective='rank:ndcg' (or 'rank:pairwise')
    trained on discrete relevance grades within platform-time cohorts.
    """

    def __init__(
        self,
        n_estimators: int = 200,
        learning_rate: float = 0.03,
        max_depth: int = 5,
        objective: str = "rank:ndcg",
        eval_metric: str = "ndcg@3",
        num_relevance_bins: int = 5,
        subsample: float = 0.85,
        colsample_bytree: float = 0.80,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.objective = objective
        self.eval_metric = eval_metric
        self.num_relevance_bins = num_relevance_bins
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state

        self.feature_names_: list[str] = []
        self._importances: dict[str, float] = {}
        self.is_fitted = False
        self.booster: xgb.Booster | None = None

    def __getstate__(self) -> dict[str, Any]:
        """Pickle everything EXCEPT the native XGBoost booster.

        The booster is persisted as a sidecar file (``<model>.xgb``) via
        ``booster.save_model`` — embedding raw booster bytes in the pickle
        crashes numpy-2.5/joblib unpickling on macOS ARM64 (segfault while
        reconstructing the bytearray). See save()/load().
        """
        state = self.__dict__.copy()
        state["booster"] = None  # restored by load() from the sidecar file
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)

    def _discretize_targets(self, y: np.ndarray) -> np.ndarray:
        """Convert continuous z-scores or percentiles to discrete integer relevance grades 0..K-1."""
        y_clean = np.nan_to_num(y, nan=0.0)
        n_bins = max(2, self.num_relevance_bins)

        if len(np.unique(y_clean)) <= 1:
            return np.zeros(len(y_clean), dtype=np.float32)

        quantiles = np.linspace(0, 1, n_bins + 1)[1:-1]
        thresholds = np.quantile(y_clean, quantiles)
        discrete = np.digitize(y_clean, thresholds)
        return np.clip(discrete, 0, n_bins - 1).astype(np.float32)

    def _prepare_input_matrix(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Align input DataFrame or ndarray with fitted feature dimensions."""
        if isinstance(X, pd.DataFrame):
            if hasattr(self, "feature_names_") and self.feature_names_:
                X_df = X.reindex(columns=self.feature_names_, fill_value=0.0)
                X_arr = X_df.to_numpy(dtype=np.float32)
            else:
                X_arr = X.to_numpy(dtype=np.float32)
        else:
            X_arr = np.asarray(X, dtype=np.float32)

        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)

        if hasattr(self, "feature_names_") and self.feature_names_:
            expected_dim = len(self.feature_names_)
            if X_arr.shape[1] > expected_dim:
                X_arr = X_arr[:, :expected_dim]
            elif X_arr.shape[1] < expected_dim:
                pad_width = expected_dim - X_arr.shape[1]
                X_arr = np.pad(X_arr, ((0, 0), (0, pad_width)))

        X_arr = np.ascontiguousarray(X_arr, dtype=np.float32)
        return np.nan_to_num(X_arr, nan=0.0, posinf=1e6, neginf=-1e6)

    def fit(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray | pd.Series,
        cohort_ids: list[str] | np.ndarray | pd.Series | None = None,
        feature_names: list[str] | None = None,
        sample_weight: np.ndarray | pd.Series | None = None,
    ) -> EngagementRankingModel:
        """Fit the LambdaMART ranking model across sorted contiguous query cohorts."""
        if xgb is None:
            raise ImportError("xgboost is required for EngagementRankingModel.")

        if isinstance(X, pd.DataFrame):
            self.feature_names_ = list(X.columns)
            X_arr = X.to_numpy(dtype=np.float32)
        else:
            X_arr = np.asarray(X, dtype=np.float32)
            self.feature_names_ = feature_names or [f"f_{i}" for i in range(X_arr.shape[1])]

        y_arr = np.asarray(y, dtype=np.float32)
        y_rel = self._discretize_targets(y_arr)
        weight_arr = (
            np.asarray(sample_weight, dtype=np.float32) if sample_weight is not None else None
        )

        # Build contiguous query IDs (qid) for LambdaMART
        if cohort_ids is not None:
            c_series = pd.Series(cohort_ids).astype(str)
            qid_arr = pd.factorize(c_series)[0].astype(np.uint32)
            sort_idx = np.argsort(qid_arr, kind="stable")
            X_sorted = X_arr[sort_idx]
            y_sorted = y_rel[sort_idx]
            qid_sorted = qid_arr[sort_idx]
            weight_sorted = weight_arr[sort_idx] if weight_arr is not None else None
        else:
            X_sorted = X_arr
            y_sorted = y_rel
            qid_sorted = np.zeros(len(X_arr), dtype=np.uint32)
            weight_sorted = weight_arr

        X_sorted = np.ascontiguousarray(X_sorted, dtype=np.float32)
        X_sorted = np.nan_to_num(X_sorted, nan=0.0, posinf=1e6, neginf=-1e6)

        # Build DMatrix with feature names and qid
        dtrain = xgb.DMatrix(
            X_sorted,
            label=y_sorted,
            qid=qid_sorted,
            weight=weight_sorted,
            feature_names=self.feature_names_,
        )

        params: dict[str, Any] = {
            "objective": self.objective,
            "eval_metric": self.eval_metric,
            "max_depth": self.max_depth,
            "eta": self.learning_rate,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "seed": self.random_state,
            "tree_method": "hist",
            "nthread": 1,
        }

        try:
            self.booster = xgb.train(params, dtrain, num_boost_round=self.n_estimators)
        except Exception as exc:
            logger.warning(
                "XGBoost ranker train with %s failed (%s); falling back to rank:pairwise",
                self.objective,
                exc,
            )
            params["objective"] = "rank:pairwise"
            self.booster = xgb.train(params, dtrain, num_boost_round=self.n_estimators)

        # Feature importances (gain)
        score_dict = self.booster.get_score(importance_type="gain")
        total_gain = sum(score_dict.values()) or 1.0
        self._importances = {k: v / total_gain for k, v in score_dict.items()}

        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Predict continuous engagement ranking score (higher score = higher predicted rank)."""
        if not self.is_fitted or self.booster is None:
            raise RuntimeError("Model is not fitted. Call fit() first.")

        X_arr = self._prepare_input_matrix(X)
        dtest = xgb.DMatrix(X_arr, feature_names=self.feature_names_)
        return self.booster.predict(dtest)

    def predict_percentile(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Predict normalized engagement percentile (0.0 to 100.0) from ranking score."""
        scores = self.predict(X)
        scale = float(np.std(scores)) if (len(scores) > 1 and np.std(scores) > 1e-4) else 1.0
        centered = (scores - np.mean(scores)) / scale if len(scores) > 1 else scores
        percentiles = 100.0 / (1.0 + np.exp(-1.702 * centered))
        return np.clip(percentiles, 0.0, 100.0)

    def predict_top_performer_prob(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Predict probability of being a top-performer (top 20% engagement)."""
        return self.predict_percentile(X) / 100.0

    def feature_importances(self, top_k: int = 20) -> list[tuple[str, float]]:
        """Return the top-K most influential features for ranking."""
        if not self.is_fitted:
            return []

        ranked = sorted(self._importances.items(), key=lambda x: x[1], reverse=True)
        if not ranked and self.feature_names_:
            return [(f, 1.0 / len(self.feature_names_)) for f in self.feature_names_[:top_k]]
        return [(name, float(val)) for name, val in ranked[:top_k]]

    def save(self, file_path: str | Path) -> str:
        """Persist ranking model to disk: metadata pickle + native XGBoost booster sidecar.

        The booster is written with XGBoost's own ``save_model`` (UBJSON) so no
        native C++ object ever enters the Python pickle stream.
        """
        p = Path(file_path)
        p.parent.mkdir(parents=True, exist_ok=True)

        booster_file = p.with_suffix(p.suffix + ".ubj")
        if self.booster is not None:
            self.booster.save_model(str(booster_file))

        # Pickle the object with booster=None (see __getstate__)
        joblib.dump(self, str(p))
        return str(p)

    @classmethod
    def load(cls, file_path: str | Path) -> EngagementRankingModel:
        """Load ranking model artifact from disk (pickle + .ubj sidecar)."""
        p = Path(file_path)
        if not p.is_file():
            raise FileNotFoundError(f"Model file not found: {file_path}")

        model = joblib.load(str(p))

        booster_file = p.with_suffix(p.suffix + ".ubj")
        if booster_file.is_file() and xgb is not None:
            model.booster = xgb.Booster()
            model.booster.load_model(str(booster_file))
            model.is_fitted = True
        return model
