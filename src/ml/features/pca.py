"""Dimensionality reduction transformer for 1,536-dim CLIP video embeddings."""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.ml.config import MODELS_DIR, ensure_ml_directories

logger = logging.getLogger("minions.features.pca")


class CLIPPCATransformer:
    """PCA transformer to compress 1,536 CLIP dimensions (mean+max+hook) into compact components.

    Prevents the curse of dimensionality and feature drowning when training tree models.
    Fitted once globally on the training set and persisted for runtime inference.
    """

    def __init__(self, n_components: int = 48, random_state: int = 42) -> None:
        self.n_components = n_components
        self.random_state = random_state
        self.pca = PCA(n_components=n_components, random_state=random_state)
        self.is_fitted = False
        self.clip_cols_: list[str] = []
        self.output_cols_: list[str] = [f"clip_pca_{i}" for i in range(n_components)]
        self.explained_variance_ratio_: np.ndarray | None = None
        self.total_explained_variance_: float = 0.0

    def _identify_clip_columns(self, X: pd.DataFrame) -> list[str]:
        """Identify all 1,536 CLIP embedding columns in input DataFrame."""
        clip_prefixes = (
            "visual_embedding_mean_",
            "visual_embedding_max_",
            "hook_visual_embedding_",
        )
        cols = [c for c in X.columns if c.startswith(clip_prefixes)]
        if not cols:
            # Check for alternative naming if any
            cols = [
                c
                for c in X.columns
                if ("visual_embedding" in c or "hook_visual" in c)
                and any(c.endswith(f"_{i}") for i in range(512))
            ]
        return cols

    def fit(self, X: pd.DataFrame, clip_cols: list[str] | None = None) -> CLIPPCATransformer:
        """Fit PCA transformer strictly on training set CLIP embeddings."""
        cols = clip_cols or self._identify_clip_columns(X)
        if not cols:
            logger.warning("No CLIP columns detected in DataFrame for PCA fitting.")
            self.clip_cols_ = []
            self.is_fitted = False
            return self

        if len(X) < 2:
            raise ValueError(
                f"PCA fitting requires at least 2 rows, got {len(X)}. "
                "Refusing to fit on degenerate input."
            )

        self.clip_cols_ = cols
        X_clip = X[cols].fillna(0.0).to_numpy(dtype=np.float32)

        # Adjust n_components if dataset size is smaller than requested components
        max_comps = min(X_clip.shape[0], X_clip.shape[1], self.n_components)
        if max_comps < 1:
            raise ValueError("Cannot fit PCA: no usable CLIP dimensions or rows.")
        if max_comps < self.n_components:
            self.pca = PCA(n_components=max_comps, random_state=self.random_state)
            self.output_cols_ = [f"clip_pca_{i}" for i in range(max_comps)]

        self.pca.fit(X_clip)
        self.is_fitted = True
        self.explained_variance_ratio_ = self.pca.explained_variance_ratio_
        self.total_explained_variance_ = float(np.sum(self.pca.explained_variance_ratio_))
        logger.info(
            "Fitted CLIP PCA (%d -> %d components) explaining %.2f%% variance across %d training rows",
            len(cols),
            len(self.output_cols_),
            self.total_explained_variance_ * 100.0,
            len(X),
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform CLIP embedding columns to PCA components, preserving all other feature columns."""
        if not self.is_fitted or not self.clip_cols_:
            raise ValueError(
                "CLIPPCATransformer must be fitted on CLIP columns before transform can be called."
            )

        # Align missing columns with zeros (reindex is vectorised, unlike
        # per-column insertion).
        X_clip_df = X.reindex(columns=self.clip_cols_, fill_value=0.0)
        X_clip = X_clip_df.fillna(0.0).to_numpy(dtype=np.float32)

        comps = self.pca.transform(X_clip)
        pca_df = pd.DataFrame(comps, columns=self.output_cols_, index=X.index)

        # Non-CLIP feature columns to retain
        non_clip_cols = [c for c in X.columns if c not in set(self.clip_cols_)]
        result = pd.concat([X[non_clip_cols], pca_df], axis=1)
        return result

    def fit_transform(self, X: pd.DataFrame, clip_cols: list[str] | None = None) -> pd.DataFrame:
        """Fit on DataFrame and return PCA-transformed DataFrame."""
        return self.fit(X, clip_cols=clip_cols).transform(X)

    def save(self, path: str | Path | None = None) -> Path:
        """Persist fitted transformer to joblib file."""
        ensure_ml_directories()
        out_path = Path(path or (MODELS_DIR / "minions_pca_clip.joblib"))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out_path)
        logger.info("Saved CLIPPCATransformer checkpoint to %s", out_path)
        return out_path

    @classmethod
    def load(cls, path: str | Path | None = None) -> CLIPPCATransformer:
        """Load persisted CLIPPCATransformer from joblib file."""
        in_path = Path(path or (MODELS_DIR / "minions_pca_clip.joblib"))
        if not in_path.is_file():
            raise FileNotFoundError(f"No PCA checkpoint found at {in_path}")
        return joblib.load(in_path)
