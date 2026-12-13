import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from parkinsons_voice_ml.data import EXPECTED_FEATURES
from parkinsons_voice_ml.features import build_pipeline
from parkinsons_voice_ml.preprocessing import CorrelationFilter


def test_correlation_filter_drops_the_later_duplicate(frame):
    fitted = CorrelationFilter(0.85).fit(frame[EXPECTED_FEATURES])
    kept = list(fitted.get_feature_names_out())
    assert "MDVP:RAP" in kept and "Jitter:DDP" not in kept
    assert fitted.transform(frame[EXPECTED_FEATURES]).shape[1] == fitted.get_support().sum()


def test_scaler_is_fitted_on_training_rows_only(frame):
    X, y = frame[EXPECTED_FEATURES], frame.status
    train = np.arange(0, 100, 2)
    test_rows = X.iloc[1::2] * 1000  # extreme values must not move the fitted range
    pipeline = build_pipeline(KNeighborsClassifier(), 7, "all")
    pipeline.fit(X.iloc[train], y.iloc[train])
    scaler = pipeline.named_steps["scale"]
    np.testing.assert_allclose(scaler.data_max_, X.iloc[train].max().to_numpy())
    pipeline.predict(test_rows)
    np.testing.assert_allclose(scaler.data_max_, X.iloc[train].max().to_numpy())


def test_smote_balances_training_and_never_touches_prediction_rows(frame):
    X, y = frame[EXPECTED_FEATURES], frame.status
    pipeline = build_pipeline(KNeighborsClassifier(), 7, "all")
    pipeline.fit(X, y)
    model = pipeline.named_steps["model"]
    assert model.n_samples_fit_ == 2 * y.value_counts().max()
    assert len(pipeline.predict(X.iloc[:9])) == 9
