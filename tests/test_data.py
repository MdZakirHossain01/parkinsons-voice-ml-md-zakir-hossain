import io
import zipfile

import numpy as np
import pytest

from parkinsons_voice_ml import data


def test_fixture_is_read_and_validated(config):
    loaded = data.load(config.raw_path)
    assert len(loaded) == 100
    assert data.build_manifest(config, loaded)["speaker_codes"] == 20


def test_missing_file_explains_how_to_download(tmp_path):
    with pytest.raises(FileNotFoundError, match="cli download"):
        data.load(tmp_path / "absent.data")


@pytest.mark.parametrize("bad", [2, np.nan])
def test_target_must_be_binary(frame, bad):
    broken = frame.assign(status=frame.status.astype(float))
    broken.loc[0, "status"] = bad
    with pytest.raises(ValueError, match="binary"):
        data.validate_dataset(broken)


def test_single_class_is_rejected(frame):
    with pytest.raises(ValueError, match="both classes"):
        data.validate_dataset(frame.assign(status=1))


def test_missing_predictor_value_is_detected(frame):
    frame.loc[3, "HNR"] = np.nan
    with pytest.raises(ValueError, match="missing predictor"):
        data.validate_dataset(frame)


def test_missing_column_is_named(frame):
    with pytest.raises(ValueError, match="PPE"):
        data.validate_dataset(frame.drop(columns="PPE"))


def test_speaker_ids_come_from_the_name_column_only(frame):
    assert data.speaker_ids(frame).nunique() == 20
    assert data.speaker_ids(frame.drop(columns="name")) is None
    assert data.speaker_ids(frame.assign(name="row_1")) is None


def test_speaker_with_two_diagnoses_is_rejected(frame):
    frame.loc[0, "status"] = 1
    assert data.speaker_ids(frame) is None


def test_download_uses_the_archive_and_checks_the_pin(config, monkeypatch):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("parkinsons.data", "a,b\n1,2\n")
    monkeypatch.setattr(data.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(buffer.getvalue()))
    assert data.download(config, force=True).read_text() == "a,b\n1,2\n"
    config.dataset["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Checksum mismatch"):
        data.download(config, force=True)
    config.dataset["download_url"] = "http://example.invalid/x.zip"
    with pytest.raises(ValueError, match="https"):
        data.download(config, force=True)
