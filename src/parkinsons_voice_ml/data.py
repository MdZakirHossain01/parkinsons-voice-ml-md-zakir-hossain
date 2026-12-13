"""Acquisition, validation and provenance of the UCI Parkinsons dataset."""

from __future__ import annotations

import hashlib
import io
import json
import platform
import re
import urllib.request
import zipfile
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import pandas as pd

from .config import Config

EXPECTED_FEATURES = [
    "MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)",
    "MDVP:Jitter(%)", "MDVP:Jitter(Abs)", "MDVP:RAP",
    "MDVP:PPQ", "Jitter:DDP", "MDVP:Shimmer", "MDVP:Shimmer(dB)",
    "Shimmer:APQ3", "Shimmer:APQ5", "MDVP:APQ", "Shimmer:DDA",
    "NHR", "HNR", "RPDE", "DFA", "spread1", "spread2", "D2", "PPE",
]
TARGET = "status"
ID_COLUMN = "name"
# e.g. phon_R01_S01_1 -> speaker code S01, recording 1
SPEAKER_PATTERN = r"^phon_R\d+_(S\d+)_\d+$"
PACKAGES = ("numpy", "pandas", "scikit-learn", "imbalanced-learn", "lightgbm", "xgboost", "matplotlib")


def download(config: Config, force: bool = False) -> Path:
    """Fetch the official UCI archive and extract the classification file."""
    target = config.raw_path
    if target.is_file() and not force:
        return target
    url = config.dataset["download_url"]
    if not url.startswith("https://"):
        raise ValueError("dataset.download_url must use https")
    with urllib.request.urlopen(url, timeout=60) as response:
        payload = response.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        content = archive.read(config.dataset["member"])
    pinned = config.dataset.get("sha256")
    actual = hashlib.sha256(content).hexdigest()
    if pinned and pinned != actual:
        raise ValueError(f"Checksum mismatch: expected {pinned}, got {actual}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    return target


def validate_dataset(df: pd.DataFrame) -> None:
    required = set(EXPECTED_FEATURES) | {TARGET}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if df[TARGET].isna().any() or not df[TARGET].isin([0, 1]).all():
        raise ValueError("status must be binary 0/1 with no missing values")
    if df[TARGET].nunique() != 2:
        raise ValueError("status must contain both classes")
    if df[EXPECTED_FEATURES].isna().any().any():
        raise ValueError("Unexpected missing predictor values")


def load(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run: python -m parkinsons_voice_ml.cli download"
        )
    df = pd.read_csv(path)
    validate_dataset(df)
    return df


def speaker_ids(df: pd.DataFrame) -> pd.Series | None:
    """Speaker code parsed from the `name` column, or None if it cannot be trusted.

    Never inferred from row order. Every row must match the documented pattern and every
    speaker must carry a single diagnosis; otherwise the identifier is rejected.
    """
    if ID_COLUMN not in df.columns:
        return None
    codes = df[ID_COLUMN].astype(str).str.extract(re.compile(SPEAKER_PATTERN), expand=False)
    if codes.isna().any():
        return None
    if TARGET in df.columns and df.groupby(codes)[TARGET].nunique().max() > 1:
        return None
    return codes.rename("speaker")


def build_manifest(config: Config, df: pd.DataFrame) -> dict:
    path = config.raw_path
    speakers = speaker_ids(df)
    manifest = {
        "dataset": config.dataset["name"],
        "source_url": config.dataset["url"],
        "download_url": config.dataset["download_url"],
        "license": config.dataset.get("license"),
        "retrieved_utc": datetime.fromtimestamp(path.stat().st_mtime, tz=UTC).isoformat(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "dtypes": {column: str(dtype) for column, dtype in df.dtypes.items()},
        "feature_names": EXPECTED_FEATURES,
        "n_features": len(EXPECTED_FEATURES),
        "class_counts": {str(k): int(v) for k, v in df[TARGET].value_counts().sort_index().items()},
        "positive_class": "status = 1 (Parkinson's disease, per the UCI variable description)",
        "duplicate_rows": int(df.drop(columns=ID_COLUMN, errors="ignore").duplicated().sum()),
        "missing_values": int(df.isna().sum().sum()),
        "speaker_id_available": speakers is not None,
        "seeds": config.evaluation["seeds"],
        "python": platform.python_version(),
        "packages": {name: metadata.version(name) for name in PACKAGES},
        "config": config.project,
    }
    if speakers is not None:
        per_speaker = df.groupby(speakers)[TARGET].first()
        manifest["speaker_codes"] = int(per_speaker.size)
        manifest["speaker_codes_by_class"] = {
            "healthy": int((per_speaker == 0).sum()),
            "parkinsons": int((per_speaker == 1).sum()),
        }
    return manifest


def write_manifest(config: Config, df: pd.DataFrame) -> Path:
    target = config.path("artifacts", "manifests", "data_manifest.json")
    target.write_text(json.dumps(build_manifest(config, df), indent=2) + "\n", encoding="utf-8")
    return target
