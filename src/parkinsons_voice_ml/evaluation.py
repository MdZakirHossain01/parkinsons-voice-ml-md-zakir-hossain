"""Metrics, splits and the three evaluation protocols."""

from __future__ import annotations

import math
import shutil
import tempfile
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedGroupKFold,
    StratifiedKFold,
    train_test_split,
)
from sklearn.preprocessing import MinMaxScaler

from .config import Config
from .data import EXPECTED_FEATURES, TARGET, speaker_ids
from .features import FEATURE_SETS, build_pipeline, selected_features
from .models import build_models

METRICS = ("accuracy", "sensitivity", "specificity", "precision", "f1", "roc_auc", "pr_auc")


def specificity(y_true, y_pred) -> float:
    tn, fp, _, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(tn / (tn + fp)) if (tn + fp) else float("nan")


def continuous_scores(model, X) -> np.ndarray:
    """Positive-class probability, else decision score. Never hard labels."""
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X))[:, list(model.classes_).index(1)]
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X))
    raise TypeError(f"{type(model).__name__} exposes neither predict_proba nor decision_function")


def compute_metrics(y_true, y_pred, scores) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    both = len(np.unique(y_true)) == 2
    sensitivity = float("nan")
    if tp + fn:
        sensitivity = float(recall_score(y_true, y_pred, pos_label=1))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "sensitivity": sensitivity,
        "specificity": specificity(y_true, y_pred),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)) if both else float("nan"),
        "pr_auc": float(average_precision_score(y_true, scores)) if both else float("nan"),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def wilson_interval(successes: int, total: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval. Treats recordings as independent, which understates
    uncertainty when several recordings share a speaker."""
    if total == 0:
        return float("nan"), float("nan")
    p = successes / total
    denom = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denom
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == total else min(1.0, centre + half)
    return low, high


@dataclass(frozen=True)
class Split:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    groups_train: pd.Series | None
    method: str
    speaker_overlap: int | None
    n_test_speakers: int | None


def make_split(df: pd.DataFrame, protocol: str, seed: int, test_size: float) -> Split:
    X, y = df[EXPECTED_FEATURES], df[TARGET]
    speakers = speaker_ids(df)
    if protocol == "speaker_aware":
        if speakers is None:
            raise ValueError("Protocol unavailable: the data has no reliable speaker identifier")
        parts = round(1 / test_size)
        folds = StratifiedGroupKFold(n_splits=parts, shuffle=True, random_state=seed)
        train, test = next(folds.split(X, y, groups=speakers))
        method = f"speaker-grouped stratified 1/{parts} hold-out"
    elif protocol in ("row_level", "smote_before_split"):
        method = "row-level stratified hold-out"
        if protocol == "smote_before_split":
            # Deliberately leaky diagnostic: scale and oversample all rows, then split.
            scaled = MinMaxScaler().fit_transform(X)
            values, labels = SMOTE(random_state=seed).fit_resample(scaled, y)
            X, y, speakers = pd.DataFrame(values, columns=EXPECTED_FEATURES), pd.Series(labels), None
            method = "LEAKY: scaling and SMOTE on all rows, then row-level split"
        train, test = train_test_split(
            np.arange(len(y)), test_size=test_size, stratify=y, random_state=seed
        )
    else:
        raise ValueError(f"Unknown protocol: {protocol}")

    overlap = n_test = groups = None
    if speakers is not None:
        overlap = len(set(speakers.iloc[train]) & set(speakers.iloc[test]))
        n_test = int(speakers.iloc[test].nunique())
        groups = speakers.iloc[train]
    if protocol == "speaker_aware" and overlap:
        raise RuntimeError("Speaker leakage between train and test")
    return Split(X.iloc[train], y.iloc[train], X.iloc[test], y.iloc[test], groups,
                 method, overlap, n_test)


def cv_indices(split: Split, protocol: str, seed: int, folds: int):
    """Training-data folds. Grouped folds are capped by the number of minority-class speakers."""
    if protocol == "speaker_aware":
        per_speaker = split.y_train.groupby(split.groups_train).first()
        n = min(folds, int(per_speaker.value_counts().min()))
        splitter = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
        return list(splitter.split(split.X_train, split.y_train, groups=split.groups_train))
    n = min(folds, int(split.y_train.value_counts().min()))
    splitter = StratifiedKFold(n_splits=n, shuffle=True, random_state=seed)
    return list(splitter.split(split.X_train, split.y_train))


def _cv_summary(fold_results: list[dict]) -> dict:
    """Mean and SD per metric, skipping folds where a metric is undefined (one class only)."""
    summary = {}
    for metric in METRICS:
        values = np.array([r[metric] for r in fold_results], dtype=float)
        values = values[~np.isnan(values)]
        summary[f"{metric}_mean"] = float(values.mean()) if values.size else float("nan")
        summary[f"{metric}_std"] = float(values.std(ddof=1)) if values.size > 1 else float("nan")
        summary[f"{metric}_folds"] = int(values.size)
    return summary


def _test_row(split: Split, predictions, scores) -> dict:
    result = compute_metrics(split.y_test, predictions, scores)
    intervals = {
        "accuracy": (result["tp"] + result["tn"], len(split.y_test)),
        "sensitivity": (result["tp"], result["tp"] + result["fn"]),
        "specificity": (result["tn"], result["tn"] + result["fp"]),
    }
    for metric, (k, n) in intervals.items():
        result[f"{metric}_ci_low"], result[f"{metric}_ci_high"] = wilson_interval(k, n)
    counts = split.y_train.value_counts()
    return {
        **result,
        "n_train": len(split.y_train), "n_test": len(split.y_test),
        "train_healthy_before_smote": int(counts.get(0, 0)),
        "train_parkinsons_before_smote": int(counts.get(1, 0)),
        "train_per_class_after_smote": int(counts.max()),
        "test_speakers": split.n_test_speakers,
        "speaker_overlap": split.speaker_overlap,
    }


def evaluate(config: Config, df: pd.DataFrame, protocol: str, seed: int,
             model_names: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """Cross-validate and hold-out test every model on both feature sets."""
    settings = config.evaluation
    split = make_split(df, protocol, seed, settings["test_size"])
    folds = cv_indices(split, protocol, seed, settings["cv_folds"])
    models = build_models(seed, config.models)
    if model_names:
        models = {name: models[name] for name in model_names}
    cache = tempfile.mkdtemp(prefix="pvml_")
    args = {
        "threshold": settings["correlation_threshold"],
        "n_features": settings["rfe_features"],
        "ranker_trees": settings["rfe_ranker_trees"],
        "smote": protocol != "smote_before_split",
        "memory": cache,  # preprocessing is identical across models for a given fold
    }
    rows: dict[str, list] = {"cv": [], "test": [], "selected": [], "scores": []}
    try:
        for feature_set in FEATURE_SETS:
            selection = "correlation+RFE" if feature_set == "selected" else "none"
            for name, model in models.items():
                head = {"protocol": protocol, "seed": seed, "model": name, "feature_set": feature_set,
                        "feature_selection": selection, "split_method": split.method}
                fold_results = []
                with warnings.catch_warnings():
                    # LightGBM is fitted on unnamed scaled arrays; the warning is cosmetic.
                    warnings.filterwarnings("ignore", message="X does not have valid feature names")
                    # SVC(probability=True) is deprecated in scikit-learn 1.9; the version is pinned.
                    warnings.filterwarnings("ignore", message="The `probability` parameter")
                    for train, valid in folds:
                        fitted = build_pipeline(model, seed, feature_set, **args)
                        fitted.fit(split.X_train.iloc[train], split.y_train.iloc[train])
                        X_valid, y_valid = split.X_train.iloc[valid], split.y_train.iloc[valid]
                        fold_results.append(compute_metrics(
                            y_valid, fitted.predict(X_valid), continuous_scores(fitted, X_valid)))
                    final = build_pipeline(model, seed, feature_set, **args)
                    final.fit(split.X_train, split.y_train)
                    predictions = final.predict(split.X_test)
                    scores = continuous_scores(final, split.X_test)

                rows["cv"].append({**head, "folds": len(folds), **_cv_summary(fold_results)})
                rows["test"].append({**head, **_test_row(split, predictions, scores)})
                for feature in selected_features(final, EXPECTED_FEATURES):
                    rows["selected"].append({**head, "feature": feature})
                for index, truth, score in zip(split.y_test.index, split.y_test, scores, strict=True):
                    rows["scores"].append(
                        {**head, "row": int(index), "y_true": int(truth), "score": float(score)})
    finally:
        shutil.rmtree(cache, ignore_errors=True)
    return {key: pd.DataFrame(value) for key, value in rows.items()}
