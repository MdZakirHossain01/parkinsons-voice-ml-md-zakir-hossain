import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from parkinsons_voice_ml import evaluation as ev
from parkinsons_voice_ml.data import speaker_ids
from parkinsons_voice_ml.models import DISPLAY_NAMES, build_models


def test_metrics_against_a_hand_computed_matrix():
    y_true = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    y_pred = [0, 0, 0, 1, 1, 1, 1, 1, 0, 0]
    result = ev.compute_metrics(y_true, y_pred, y_pred)
    assert (result["tn"], result["fp"], result["fn"], result["tp"]) == (3, 1, 2, 4)
    assert result["specificity"] == pytest.approx(0.75)
    assert result["sensitivity"] == pytest.approx(4 / 6)
    assert result["accuracy"] == pytest.approx(0.7)
    assert np.isnan(ev.specificity([1, 1], [1, 1]))


@pytest.mark.parametrize("model", [LogisticRegression(), SVC()])
def test_auc_uses_probabilities_or_decision_scores(model):
    X = np.array([[0.0], [0.1], [0.9], [1.0]])
    y = np.array([0, 0, 1, 1])
    scores = ev.continuous_scores(model.fit(X, y), X)
    assert len(np.unique(scores)) > 2
    assert ev.compute_metrics(y, model.predict(X), scores)["roc_auc"] == 1.0


def test_model_without_scores_is_rejected():
    with pytest.raises(TypeError):
        ev.continuous_scores(object(), [[0]])


def test_wilson_interval_bounds():
    assert ev.wilson_interval(10, 10)[1] == 1.0
    assert ev.wilson_interval(0, 10)[0] == 0.0
    assert all(np.isnan(ev.wilson_interval(0, 0)))


def test_speaker_aware_split_never_shares_a_speaker(frame):
    split = ev.make_split(frame, "speaker_aware", 7, 0.2)
    codes = speaker_ids(frame)
    assert not set(codes.loc[split.X_train.index]) & set(codes.loc[split.X_test.index])
    assert split.speaker_overlap == 0
    for train, valid in ev.cv_indices(split, "speaker_aware", 7, 10):
        assert not set(split.groups_train.iloc[train]) & set(split.groups_train.iloc[valid])


def test_row_level_split_reports_the_speaker_leak(frame):
    assert ev.make_split(frame, "row_level", 7, 0.2).speaker_overlap > 0


def test_speaker_protocol_is_unavailable_without_ids(frame):
    with pytest.raises(ValueError, match="unavailable"):
        ev.make_split(frame.drop(columns="name"), "speaker_aware", 7, 0.2)


def test_leaky_diagnostic_is_labelled(frame):
    assert ev.make_split(frame, "smote_before_split", 7, 0.2).method.startswith("LEAKY")


def test_ten_models_are_built_and_unknown_overrides_fail():
    models = build_models(7, {"random_forest": {"n_estimators": 5}})
    assert list(models) == list(DISPLAY_NAMES)
    assert models["random_forest"].n_estimators == 5
    with pytest.raises(ValueError):
        build_models(7, {"catboost": {}})
