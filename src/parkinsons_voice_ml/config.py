"""Load and validate the YAML configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

PROTOCOLS = ("row_level", "speaker_aware", "smote_before_split")


@dataclass(frozen=True)
class Config:
    root: Path
    project: dict
    models: dict

    @property
    def dataset(self) -> dict:
        return self.project["dataset"]

    @property
    def evaluation(self) -> dict:
        return self.project["evaluation"]

    @property
    def dpi(self) -> int:
        return int(self.project["output"]["dpi"])

    @property
    def raw_path(self) -> Path:
        return self.root / self.dataset["raw_path"]

    def path(self, *parts: str) -> Path:
        target = self.root.joinpath(*parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        return target


def load_config(root: Path | str = ".") -> Config:
    root = Path(root).resolve()
    project_file = root / "configs" / "project.yaml"
    models_file = root / "configs" / "models.yaml"
    for required in (project_file, models_file):
        if not required.is_file():
            raise FileNotFoundError(f"Missing configuration file: {required}")
    project = yaml.safe_load(project_file.read_text(encoding="utf-8"))
    models = yaml.safe_load(models_file.read_text(encoding="utf-8")) or {}
    evaluation = project["evaluation"]
    if not 0.0 < evaluation["test_size"] < 1.0:
        raise ValueError("evaluation.test_size must be between 0 and 1")
    if evaluation["cv_folds"] < 2:
        raise ValueError("evaluation.cv_folds must be at least 2")
    unknown = set(evaluation["protocols"] + evaluation.get("diagnostic_protocols", [])) - set(PROTOCOLS)
    if unknown:
        raise ValueError(f"Unknown protocols: {sorted(unknown)}")
    return Config(root=root, project=project, models=models)
