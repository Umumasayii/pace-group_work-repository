"""Tests for the prediction service and the leakage rules of the evaluation splits."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("joblib")
pytest.importorskip("pycaret")

from air_quality.evaluate import GAP_DAYS, chronological_split, load_dataset, walk_forward_folds  # noqa: E402
from air_quality.services import prediction as svc  # noqa: E402

REGIONS = ["Gasabo", "Kicukiro", "Nyarugenge"]
DAY = {"pm25_today": 62.0, "temperature_c": 24.0, "humidity_pct": 55.0, "wind_kmh": 10.0,
       "region": "Gasabo", "month": 7}


@pytest.fixture(scope="module")
def model():
    return svc.load_model()


def test_validation_accepts_a_valid_day():
    assert svc.validate_inputs(DAY, REGIONS) == []


@pytest.mark.parametrize("change", [{"pm25_today": None}, {"humidity_pct": 140.0}, {"wind_kmh": -1.0},
                                    {"region": "Atlantis"}, {"month": 13}])
def test_validation_rejects_bad_inputs(change):
    assert svc.validate_inputs(DAY | change, REGIONS)


def test_predict_matches_predict_proba(model):
    pred = svc.predict(model, DAY, 0.5)
    expected = model.predict_proba(pd.DataFrame([DAY]))[0, 1]
    assert pred.probability == pytest.approx(expected)
    assert pred.is_high_risk == (expected >= 0.5)


def test_higher_pm25_raises_probability(model):
    low = svc.predict(model, DAY | {"pm25_today": 20.0}, 0.5).probability
    high = svc.predict(model, DAY | {"pm25_today": 150.0}, 0.5).probability
    assert high > low


def test_contributions_reproduce_the_log_odds(model):
    """For a linear model, intercept + sum of contributions = log-odds of the predicted probability."""
    contrib = svc.contributions(model, DAY)
    intercept = model.steps[-1][1].intercept_[0]
    p = svc.predict(model, DAY, 0.5).probability
    assert intercept + contrib["contribution"].sum() == pytest.approx(np.log(p / (1 - p)), abs=1e-6)
    assert set(contrib["feature"]) == set(svc.FEATURE_LABELS.values())


def test_batch_cleans_and_scores(model):
    raw = pd.DataFrame([{"day": "2025-07-11", "pm25_today": 103.4, "temperature_c": 19.9, "humidity_pct": 45.4,
                         "wind_kmh": 11.2, "region": " gasabo "},
                        {"day": "2025-03-28", "pm25_today": 600, "temperature_c": 32.0, "humidity_pct": 145,
                         "wind_kmh": 10.9, "region": "Kicukiro"}])
    out = svc.predict_batch(model, raw, 0.5)
    assert out["high_risk_probability"].between(0, 1).all()
    assert set(out["prediction"]) <= {"High risk", "Not high risk"}


def test_batch_reports_missing_columns(model):
    with pytest.raises(ValueError, match="Missing column"):
        svc.predict_batch(model, pd.DataFrame([{"pm25_today": 50}]), 0.5)


def test_threshold_defaults_to_model_default():
    assert svc.model_threshold({}) == svc.DEFAULT_THRESHOLD == 0.5
    assert svc.model_threshold({"threshold": 0.4}) == 0.4


# --------------------------------------------------------------------------- evaluation: no leakage
@pytest.fixture(scope="module")
def data():
    return load_dataset()


def test_chronological_split_has_gap_and_no_overlap(data):
    train, test = chronological_split(data)
    assert train["day"].max() < test["day"].min()
    assert (test["day"].min() - train["day"].max()).days > GAP_DAYS   # the gap day is dropped


def test_split_trains_on_2018_2024_and_tests_on_2025_onwards(data):
    train, test = chronological_split(data)
    assert train["day"].min().year == 2018 and train["day"].max() < pd.Timestamp("2024-12-31")
    assert test["day"].min() == pd.Timestamp("2025-01-01")
    assert set(train["region"]) == set(test["region"]) == set(REGIONS)


def test_dates_in_month_day_year_form_are_accepted():
    from air_quality.data import parse_days
    assert parse_days(pd.Series(["1/31/2018"])).iloc[0] == pd.Timestamp("2018-01-31")


def test_walk_forward_folds_never_train_on_the_future(data):
    train, _ = chronological_split(data)
    for tr, va in walk_forward_folds(train["day"]):
        assert train.loc[tr, "day"].max() < train.loc[va, "day"].min()
        assert (train.loc[va, "day"].min() - train.loc[tr, "day"].max()).days > GAP_DAYS


# --------------------------------------------------------------------------- model comparison
def test_comparison_has_15_models_and_logistic_regression_wins():
    report = svc.load_comparison()
    assert len(report["models"]) == 15
    assert len({m["id"] for m in report["models"]}) == 15
    summary = svc.comparison_summary(report)
    assert summary["winner"]["name"] == "Logistic Regression"
    assert summary["winner_rank"] == 1                      # top on cross-validated AUC, the selection metric
    cv_aucs = [m["cv"]["auc"] for m in summary["rows"]]
    assert cv_aucs == sorted(cv_aucs, reverse=True)


def test_comparison_winner_matches_the_deployed_model_metrics():
    """Same data, split and pipeline as air_quality.train, so the LR row equals the deployed scores."""
    winner = svc.comparison_summary(svc.load_comparison())["winner"]
    metrics = svc.load_metrics()
    assert winner["cv"]["auc"] == pytest.approx(metrics["cv_auc_mean"], abs=1e-3)
    assert winner["test"]["auc"] == pytest.approx(metrics["holdout_auc"], abs=1e-3)
    assert winner["test"]["f1"] == pytest.approx(metrics["holdout_f1"], abs=1e-3)
