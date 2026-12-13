"""The ten classifiers named in the paper."""

from __future__ import annotations

from sklearn.base import BaseEstimator
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

try:
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier
except ImportError as error:  # pragma: no cover - environment problem, not a code path
    raise ImportError(
        "LightGBM and XGBoost are required and are never replaced by another model. "
        "Install them with: pip install -r requirements.txt"
    ) from error

DISPLAY_NAMES = {
    "lightgbm": "LightGBM",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "adaboost": "AdaBoost",
    "bagging": "Bagging",
    "decision_tree": "Decision Tree",
    "logistic_regression": "Logistic Regression",
    "svm": "Support Vector Machine",
    "knn": "K-Nearest Neighbor",
    "naive_bayes": "Naive Bayes",
}


def build_models(seed: int, overrides: dict | None = None) -> dict[str, BaseEstimator]:
    params: dict[str, dict] = {
        "lightgbm": {"verbosity": -1, "n_jobs": 1},
        "random_forest": {"n_estimators": 300},
        "xgboost": {"eval_metric": "logloss", "n_jobs": 1},
        "logistic_regression": {"max_iter": 5000},
        "svm": {"probability": True},
    }
    for name, values in (overrides or {}).items():
        if name not in DISPLAY_NAMES:
            raise ValueError(f"Unknown model in configuration: {name}")
        params[name] = {**params.get(name, {}), **(values or {})}
    classes = {
        "lightgbm": LGBMClassifier, "random_forest": RandomForestClassifier, "xgboost": XGBClassifier,
        "adaboost": AdaBoostClassifier, "bagging": BaggingClassifier,
        "decision_tree": DecisionTreeClassifier, "logistic_regression": LogisticRegression,
        "svm": SVC, "knn": KNeighborsClassifier, "naive_bayes": GaussianNB,
    }
    deterministic = {"knn", "naive_bayes"}
    return {
        name: cls(**params.get(name, {}), **({} if name in deterministic else {"random_state": seed}))
        for name, cls in classes.items()
    }
