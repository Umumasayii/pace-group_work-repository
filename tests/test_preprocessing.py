import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from air_quality.preprocessing import FEATURES, TARGET, clean_features, clean_training_data

ROOT = Path(__file__).resolve().parent.parent
RAW_DATA = ROOT / "data" / "raw" / "air_quality_demo.csv"
METRICS = ROOT / "models" / "model_metrics.json"


def row(**overrides):
    base = {
        "day": "2025-07-11", "pm25_today": 50.0, "temperature_c": 20.0,
        "humidity_pct": 50.0, "wind_kmh": 10.0, "region": "South", TARGET: 0,
    }
    base.update(overrides)
    return base


def test_returns_features_in_order():
    out = clean_features(pd.DataFrame([row()]))
    assert list(out.columns) == FEATURES


def test_region_labels_are_tidied():
    out = clean_features(pd.DataFrame([row(region=" north "), row(region="SOUTH")]))
    assert out["region"].tolist() == ["North", "South"]


def test_missing_region_stays_missing():
    out = clean_features(pd.DataFrame([row(region=np.nan)]))
    assert out["region"].isna().all()


def test_month_derived_from_day():
    out = clean_features(pd.DataFrame([row(day="2025-03-28")]))
    assert out["month"].iloc[0] == 3


def test_existing_month_column_is_kept():
    data = row(month=11)
    del data["day"]
    out = clean_features(pd.DataFrame([data]))
    assert out["month"].iloc[0] == 11


@pytest.mark.parametrize("value, expected_nan", [(599.9, False), (600, True), (900, True)])
def test_pm25_placeholder_becomes_missing(value, expected_nan):
    out = clean_features(pd.DataFrame([row(pm25_today=value)]))
    assert out["pm25_today"].isna().iloc[0] == expected_nan


@pytest.mark.parametrize("value, expected_nan", [(0, False), (100, False), (145, True), (-5, True)])
def test_impossible_humidity_becomes_missing(value, expected_nan):
    out = clean_features(pd.DataFrame([row(humidity_pct=value)]))
    assert out["humidity_pct"].isna().iloc[0] == expected_nan


def test_non_numeric_values_become_missing():
    out = clean_features(pd.DataFrame([row(wind_kmh="calm")]))
    assert out["wind_kmh"].isna().iloc[0]


def test_missing_column_raises():
    data = row()
    del data["wind_kmh"]
    with pytest.raises(ValueError, match="wind_kmh"):
        clean_features(pd.DataFrame([data]))


def test_input_is_not_modified():
    df = pd.DataFrame([row(region=" north ", pm25_today=600)])
    clean_features(df)
    assert df["region"].iloc[0] == " north "
    assert df["pm25_today"].iloc[0] == 600


def test_training_data_drops_duplicates_and_keeps_target():
    df = pd.DataFrame([row(), row(), row(pm25_today=80.0, **{TARGET: True})])
    out = clean_training_data(df)
    assert len(out) == 2
    assert list(out.columns) == FEATURES + [TARGET]
    assert out[TARGET].tolist() == [0, 1]


def test_training_data_rejects_bad_dates():
    with pytest.raises(ValueError):
        clean_training_data(pd.DataFrame([row(day="11/07/2025")]))


def test_real_dataset_matches_recorded_metrics():
    """Cleaning the raw file must give the row count and positive rate the model was trained on."""
    out = clean_training_data(pd.read_csv(RAW_DATA))
    metrics = json.loads(METRICS.read_text())
    assert len(out) == metrics["n_rows"]
    assert round(out[TARGET].mean(), 4) == metrics["positive_rate"]
    assert sorted(out["region"].dropna().unique()) == metrics["regions"]
    assert out["pm25_today"].max() < 600
    assert out["humidity_pct"].dropna().between(0, 100).all()
