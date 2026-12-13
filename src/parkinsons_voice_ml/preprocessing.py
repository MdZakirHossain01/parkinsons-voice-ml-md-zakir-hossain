"""Training-only transformers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class CorrelationFilter(TransformerMixin, BaseEstimator):
    """Drop the later feature of every pair with |Pearson r| above the threshold.

    Fitted on whatever data `fit` receives, so inside a pipeline it only sees training rows.
    """

    def __init__(self, threshold: float = 0.85):
        self.threshold = threshold

    def fit(self, X, y=None):
        frame = pd.DataFrame(X)
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = frame.shape[1]
        corr = np.nan_to_num(np.abs(frame.corr().to_numpy()))
        keep = np.ones(self.n_features_in_, dtype=bool)
        for j in range(1, self.n_features_in_):
            if (corr[:j, j][keep[:j]] > self.threshold).any():
                keep[j] = False
        self.support_ = keep
        return self

    def get_support(self) -> np.ndarray:
        check_is_fitted(self, "support_")
        return self.support_.copy()

    def transform(self, X):
        check_is_fitted(self, "support_")
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X.shape[1]}")
        if hasattr(X, "iloc"):
            return X.iloc[:, self.support_]
        return np.asarray(X)[:, self.support_]

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        check_is_fitted(self, "support_")
        if input_features is None:
            default = [f"x{i}" for i in range(self.n_features_in_)]
            input_features = getattr(self, "feature_names_in_", default)
        return np.asarray(input_features, dtype=object)[self.support_]
