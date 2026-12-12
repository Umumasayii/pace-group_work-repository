"""Checks on the saved model artefact. Skipped if the ML dependencies are not installed."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from air_quality.preprocessing import clean_features, clean_training_data

joblib = pytest.importorskip("joblib")
pytest.importorskip("pycaret")

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "air_quality_high_risk_model.pkl"
METRICS_PATH = ROOT / "models" / "model_metrics.json"
RAW_DATA = ROOT / "data" / "raw" / "air_quality_demo.csv"


@pytest.fixture(scope="module")
def model():
    return joblib.load(MODEL_PATH)


def test_metrics_file_has_expected_keys():
    metrics = json.loads(METRICS_PATH.read_text())
    for key in ["model", "cv_auc_mean", "cv_auc_std", "holdout_auc",
                "holdout_accuracy", "holdout_recall", "n_rows", "positive_rate"]:
        assert key in metrics


def test_predicts_probabilities(model):
    X = clean_features(pd.DataFrame([
        {"day": "2025-07-11", "pm25_today": 103.4, "temperature_c": 19.9,
         "humidity_pct": 45.4, "wind_kmh": 11.2, "region": "South"},
        {"day": "2025-03-28", "pm25_today": 12.0, "temperature_c": 32.0,
         "humidity_pct": 37.8, "wind_kmh": 30.0, "region": "North"},
    ]))
    proba = model.predict_proba(X)[:, 1]
    assert proba.shape == (2,)
    assert np.all((proba >= 0) & (proba <= 1))
    assert proba[0] > proba[1], "high PM2.5 / low wind should look riskier"


def test_handles_missing_values(model):
    X = clean_features(pd.DataFrame([
        {"month": 6, "pm25_today": 600, "temperature_c": 25.0,
         "humidity_pct": 145, "wind_kmh": np.nan, "region": np.nan},
    ]))
    proba = model.predict_proba(X)[:, 1]
    assert np.isfinite(proba).all()


def test_model_separates_classes_on_training_data(model):
    """Sanity check, not a performance estimate: the model was refit on this data."""
    from sklearn.metrics import roc_auc_score

    df = clean_training_data(pd.read_csv(RAW_DATA))
    proba = model.predict_proba(df.drop(columns="high_risk_next_day"))[:, 1]
    assert roc_auc_score(df["high_risk_next_day"], proba) > 0.8
