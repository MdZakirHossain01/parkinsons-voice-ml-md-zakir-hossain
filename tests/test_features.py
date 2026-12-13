import pytest
from sklearn.naive_bayes import GaussianNB

from parkinsons_voice_ml.data import EXPECTED_FEATURES
from parkinsons_voice_ml.features import build_pipeline, selected_features


def fit(frame, **kwargs):
    pipeline = build_pipeline(GaussianNB(), 7, "selected", ranker_trees=10, **kwargs)
    return pipeline.fit(frame[EXPECTED_FEATURES], frame.status)


def test_rfe_is_reproducible(frame):
    first = selected_features(fit(frame, n_features=5), EXPECTED_FEATURES)
    second = selected_features(fit(frame, n_features=5), EXPECTED_FEATURES)
    assert first == second and len(first) == 5


def test_rfe_keeps_everything_when_fewer_features_survive(frame):
    kept = selected_features(fit(frame, n_features=50), EXPECTED_FEATURES)
    assert len(kept) == len(EXPECTED_FEATURES) - 1


def test_unknown_feature_set_is_rejected():
    with pytest.raises(ValueError):
        build_pipeline(GaussianNB(), 7, "best")
