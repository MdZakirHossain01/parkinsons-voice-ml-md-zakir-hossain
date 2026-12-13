"""Correlation filtering + recursive feature elimination, and the leakage-safe pipeline."""

from __future__ import annotations

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.preprocessing import MinMaxScaler

from .preprocessing import CorrelationFilter

FEATURE_SETS = ("all", "selected")


class BoundedRFE(RFE):
    """RFE that keeps every feature when fewer than `n_features_to_select` survive filtering."""

    def fit(self, X, y, **params):
        requested = self.n_features_to_select
        self.n_features_to_select = min(requested, X.shape[1])
        try:
            return super().fit(X, y, **params)
        finally:
            self.n_features_to_select = requested


def build_pipeline(model: BaseEstimator, seed: int, feature_set: str, *, threshold: float = 0.85,
                   n_features: int = 8, ranker_trees: int = 50, smote: bool = True,
                   memory: str | None = None) -> Pipeline:
    """Every step is fitted on training rows only; SMOTE is skipped at prediction time.

    One random-forest ranker drives RFE for all models, so each model in the `selected`
    set sees the same columns for a given split (SVM, KNN and NB have no native ranking).
    """
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {FEATURE_SETS}")
    steps: list[tuple[str, BaseEstimator]] = []
    if feature_set == "selected":
        ranker = RandomForestClassifier(n_estimators=ranker_trees, random_state=seed)
        steps.append(("correlation", CorrelationFilter(threshold)))
        steps.append(("rfe", BoundedRFE(ranker, n_features_to_select=n_features)))
    steps.append(("scale", MinMaxScaler()))
    if smote:
        steps.append(("smote", SMOTE(random_state=seed)))
    steps.append(("model", clone(model)))
    return Pipeline(steps, memory=memory)


def selected_features(pipeline: Pipeline, feature_names: list[str]) -> list[str]:
    names = list(feature_names)
    if "correlation" in pipeline.named_steps:
        names = list(pipeline.named_steps["correlation"].get_feature_names_out(names))
    if "rfe" in pipeline.named_steps:
        support = pipeline.named_steps["rfe"].get_support()
        names = [name for name, kept in zip(names, support, strict=True) if kept]
    return names
