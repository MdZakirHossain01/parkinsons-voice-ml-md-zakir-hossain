"""Descriptive tables 1-5."""

from __future__ import annotations

from itertools import combinations

import pandas as pd

from .config import Config
from .data import EXPECTED_FEATURES, TARGET, build_manifest, speaker_ids


def provenance_table(manifest: dict) -> pd.DataFrame:
    keys = ["dataset", "source_url", "license", "retrieved_utc", "sha256", "rows", "columns",
            "n_features", "duplicate_rows", "missing_values", "speaker_id_available",
            "speaker_codes", "python"]
    return pd.DataFrame({"item": keys, "value": [manifest.get(key) for key in keys]})


def schema_table(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "column": df.columns,
        "dtype": [str(t) for t in df.dtypes],
        "missing": df.isna().sum().to_numpy(),
        "unique": df.nunique().to_numpy(),
    })


def class_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    speakers = speaker_ids(df)
    for value, label in ((0, "healthy"), (1, "parkinsons")):
        mask = df[TARGET] == value
        rows.append({
            "status": value,
            "label": label,
            "recordings": int(mask.sum()),
            "share": round(float(mask.mean()), 4),
            "speaker_codes": int(speakers[mask].nunique()) if speakers is not None else None,
        })
    return pd.DataFrame(rows)


def descriptive_table(df: pd.DataFrame) -> pd.DataFrame:
    stats = df[EXPECTED_FEATURES].describe().T
    means = df.groupby(TARGET)[EXPECTED_FEATURES].mean().T
    stats["mean_healthy"], stats["mean_parkinsons"] = means[0], means[1]
    return stats.rename_axis("feature").reset_index()


def correlation_table(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Full-data diagnostic only; model pipelines refit the filter on training rows."""
    corr = df[EXPECTED_FEATURES].corr()
    pairs = [
        {"feature_a": a, "feature_b": b, "pearson_r": float(corr.loc[a, b])}
        for a, b in combinations(EXPECTED_FEATURES, 2)
        if abs(corr.loc[a, b]) > threshold
    ]
    table = pd.DataFrame(pairs, columns=["feature_a", "feature_b", "pearson_r"])
    return table.sort_values("pearson_r", key=abs, ascending=False, ignore_index=True)


def write_eda_tables(config: Config, df: pd.DataFrame) -> None:
    threshold = config.evaluation["correlation_threshold"]
    tables = {
        "table_01_dataset_provenance.csv": provenance_table(build_manifest(config, df)),
        "table_02_schema_missingness.csv": schema_table(df),
        "table_03_class_distribution.csv": class_table(df),
        "table_04_feature_descriptives.csv": descriptive_table(df),
        "table_05_correlation_pairs.csv": correlation_table(df, threshold),
    }
    for name, table in tables.items():
        table.to_csv(config.path("tables", name), index=False)
