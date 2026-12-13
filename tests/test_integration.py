import hashlib
import json

import pandas as pd

from parkinsons_voice_ml.cli import main


def test_end_to_end_on_synthetic_data(config, capsys):
    root = ["--root", str(config.root)]
    assert main([*root, "validate"]) == 0
    assert main([*root, "eda"]) == 0
    assert main([*root, "run-all"]) == 0
    tables = sorted(p.name for p in (config.root / "tables").glob("*.csv"))
    assert len(tables) == 10
    figures = sorted((config.root / "figures").glob("*.png"))
    assert len(figures) == 8
    for figure in figures:
        sidecar = json.loads(figure.with_suffix(".json").read_text(encoding="utf-8"))
        assert sidecar["output_sha256"] == hashlib.sha256(figure.read_bytes()).hexdigest()
    test = pd.read_csv(config.root / "tables" / "table_08_held_out_test_metrics.csv")
    assert len(test) == 3 * 2 * 2 * 10  # protocols x seeds x feature sets x models
    assert (test[test.protocol == "speaker_aware"].speaker_overlap == 0).all()
    assert main([*root, "figures"]) == 0


def test_single_protocol_and_errors(config, tmp_path, capsys):
    root = ["--root", str(config.root)]
    assert main([*root, "reproduce", "--protocol", "row_level", "--seed", "7",
                 "--models", "naive_bayes"]) == 0
    config.raw_path.unlink()
    assert main([*root, "validate"]) == 2
    assert "download" in capsys.readouterr().err
    assert main(["--root", str(tmp_path / "nowhere"), "validate"]) == 2
