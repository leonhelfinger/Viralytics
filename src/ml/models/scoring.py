"""Gradient Boosted Tree scoring and ranking models for social media video engagement."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

try:
    import joblib
except ImportError:
    import pickle as joblib

from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor


class EngagementScoringModel:
    """Optimized Gradient Boosted scoring model predicting engagement Z-score and virality percentile.

    Features regularized histogram boosting, early stopping, and top-performer classification.
    """

    def __init__(
        self,
        n_estimators: int = 250,
        learning_rate: float = 0.03,
        max_leaf_nodes: int = 40,
        min_samples_leaf: int = 25,
        l2_regularization: float = 1.5,
        loss: str = "squared_error",
        early_stopping: bool = True,
        random_state: int = 42,
    ) -> None:
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_leaf_nodes = max_leaf_nodes
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self.loss = loss
        self.early_stopping = early_stopping
        self.feature_names_: list[str] = []
        self._importances: np.ndarray | None = None

        self.regressor = HistGradientBoostingRegressor(
            loss=loss,
            max_iter=n_estimators,
            learning_rate=learning_rate,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_regularization,
            early_stopping=early_stopping,
            n_iter_no_change=20,
            validation_fraction=0.15,
            random_state=random_state,
        )
        self.classifier = HistGradientBoostingClassifier(
            max_iter=n_estimators,
            learning_rate=learning_rate,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_regularization,
            early_stopping=early_stopping,
            n_iter_no_change=20,
            validation_fraction=0.15,
            random_state=random_state,
        )
        self.is_fitted = False
        # Tracks whether the classifier was actually trained. It is skipped when
        # the targets are single-class, and predict_top_performer_prob must then
        # fall back to the percentile heuristic instead of calling an unfitted
        # estimator.
        self.classifier_fitted = False

    def fit(
        self,
        X: np.ndarray | pd.DataFrame,
        y_reg: np.ndarray | pd.Series,
        y_cls: np.ndarray | pd.Series | None = None,
        feature_names: list[str] | None = None,
        sample_weight: np.ndarray | pd.Series | None = None,
    ) -> EngagementScoringModel:
        """Train both the continuous engagement regressor and the top-performer classifier."""
        if isinstance(X, pd.DataFrame):
            self.feature_names_ = list(X.columns)
            X_arr = X.to_numpy(dtype=np.float32)
        else:
            X_arr = np.asarray(X, dtype=np.float32)
            self.feature_names_ = feature_names or [f"f_{i}" for i in range(X_arr.shape[1])]

        y_reg_arr = np.asarray(y_reg, dtype=np.float32)
        if y_cls is None:
            # High engagement threshold = 75th percentile
            threshold = float(np.percentile(y_reg_arr, 75))
            y_cls_arr = (y_reg_arr >= threshold).astype(np.int32)
        else:
            y_cls_arr = np.asarray(y_cls, dtype=np.int32)

        # Impute NaNs if any
        X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=1e6, neginf=-1e6)

        weight_arr = None
        if sample_weight is not None:
            weight_arr = np.asarray(sample_weight, dtype=np.float32)

        # If dataset is small, disable early stopping to prevent split errors
        # (restore the original setting afterwards so the model stays reusable).
        orig_es_reg, orig_es_clf = self.regressor.early_stopping, self.classifier.early_stopping
        if len(X_arr) < 30:
            self.regressor.set_params(early_stopping=False)
            self.classifier.set_params(early_stopping=False)

        try:
            self.regressor.fit(X_arr, y_reg_arr, sample_weight=weight_arr)
            self.classifier_fitted = len(np.unique(y_cls_arr)) > 1
            if self.classifier_fitted:
                self.classifier.fit(X_arr, y_cls_arr, sample_weight=weight_arr)

            # Approximate feature importances via variance of predictions per feature
            try:
                rng = np.random.default_rng(self.random_state)
                sample_sub = X_arr[: min(50, len(X_arr))]
                base_pred = self.regressor.predict(sample_sub)
                importances = []
                for j in range(X_arr.shape[1]):
                    X_mod = sample_sub.copy()
                    rng.shuffle(X_mod[:, j])
                    perm_pred = self.regressor.predict(X_mod)
                    diff = np.mean(np.abs(base_pred - perm_pred))
                    importances.append(float(diff))
                sum_imp = sum(importances) or 1.0
                self._importances = np.array([v / sum_imp for v in importances])
            except Exception:
                self._importances = np.ones(len(self.feature_names_)) / max(
                    1, len(self.feature_names_)
                )

            self.is_fitted = True
            return self
        finally:
            if orig_es_reg != self.regressor.early_stopping:
                self.regressor.set_params(early_stopping=orig_es_reg)
            if orig_es_clf != self.classifier.early_stopping:
                self.classifier.set_params(early_stopping=orig_es_clf)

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

        return np.nan_to_num(X_arr, nan=0.0, posinf=1e6, neginf=-1e6)

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Predict continuous engagement Z-score."""
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")

        X_arr = self._prepare_input_matrix(X)
        return self.regressor.predict(X_arr)

    def predict_percentile(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Predict normalized virality/engagement percentile (0.0 to 100.0) via CDF scaling."""
        z_scores = self.predict(X)
        percentiles = 100.0 / (1.0 + np.exp(-1.702 * z_scores))
        return np.clip(percentiles, 0.0, 100.0)

    def predict_top_performer_prob(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Predict probability of video being a top-performer (> 80th percentile)."""
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted.")

        if not getattr(self, "classifier_fitted", False):
            # Single-class training targets -> classifier was skipped; fall back
            # to the continuous percentile heuristic instead of calling an
            # unfitted estimator. (getattr: older serialized artifacts predate
            # the flag and must default to the safe path.)
            return (self.predict_percentile(X) > 80.0).astype(np.float32)

        X_arr = self._prepare_input_matrix(X)
        probs = self.classifier.predict_proba(X_arr)
        return probs[:, 1] if probs.shape[1] > 1 else probs[:, 0]

    def feature_importances(self, top_k: int = 20) -> list[tuple[str, float]]:
        """Return the top-K most influential features for engagement."""
        if not self.is_fitted or self._importances is None:
            return []

        ranked = sorted(
            zip(self.feature_names_, self._importances, strict=True),
            key=lambda x: x[1],
            reverse=True,
        )
        return [(name, float(val)) for name, val in ranked[:top_k]]

    def save(self, file_path: str | Path) -> str:
        """Persist model artifact to disk."""
        p = Path(file_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, str(p))
        return str(p)

    @classmethod
    def load(cls, file_path: str | Path) -> EngagementScoringModel:
        """Load model artifact from disk."""
        p = Path(file_path)
        if not p.is_file():
            raise FileNotFoundError(f"Model file not found: {file_path}")
        return joblib.load(str(p))
