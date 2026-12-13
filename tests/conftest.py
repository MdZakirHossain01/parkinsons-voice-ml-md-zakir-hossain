"""Offline synthetic fixture shaped like the UCI file. Values are random and mean nothing."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from parkinsons_voice_ml.config import load_config
from parkinsons_voice_ml.data import EXPECTED_FEATURES

REPO = Path(__file__).resolve().parents[1]


def make_frame(healthy: int = 8, parkinsons: int = 12, recordings: int = 5, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for speaker in range(healthy + parkinsons):
        status = int(speaker >= healthy)
        offset = rng.normal(status * 1.0, 0.5, len(EXPECTED_FEATURES))
        for take in range(recordings):
            values = offset + rng.normal(0, 0.4, len(EXPECTED_FEATURES))
            rows.append({"name": f"phon_R01_S{speaker:02d}_{take + 1}", "status": status,
                         **dict(zip(EXPECTED_FEATURES, values, strict=True))})
    frame = pd.DataFrame(rows)
    # one near-duplicate column so the correlation filter has something to remove
    frame["Jitter:DDP"] = frame["MDVP:RAP"] * 3
    return frame


@pytest.fixture
def frame() -> pd.DataFrame:
    return make_frame()


@pytest.fixture
def config(tmp_path, frame):
    shutil.copytree(REPO / "configs", tmp_path / "configs")
    project = yaml.safe_load((tmp_path / "configs" / "project.yaml").read_text(encoding="utf-8"))
    project["evaluation"].update({"seeds": [7, 17], "cv_folds": 3, "rfe_features": 5, "rfe_ranker_trees": 10})
    project["output"]["dpi"] = 50
    (tmp_path / "configs" / "project.yaml").write_text(yaml.safe_dump(project), encoding="utf-8")
    raw = tmp_path / "data" / "raw" / "parkinsons.data"
    raw.parent.mkdir(parents=True)
    frame.to_csv(raw, index=False)
    return load_config(tmp_path)
