"""
Model inference service for AirSense AI.

All machine-learning logic used by the app lives here, separate from the UI:
loading the exported PyCaret pipeline, validating inputs, single and batch
predictions, Logistic Regression feature contributions and evaluation results.

Nothing in this module trains a model; it only reads the artifacts in src/models/.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from air_quality.config import COMPARISON_PATH, EVALUATION_PATH, METRICS_PATH, MODEL_PATH
from air_quality.preprocessing import FEATURES, clean_features

# The exported LogisticRegression classifies with predict(), i.e. probability >= 0.5.
# train.py records this as "threshold" in model_metrics.json; 0.5 is the fallback.
DEFAULT_THRESHOLD = 0.5

# Input specification: the model's feature names, units and valid ranges.
# Ranges follow the cleaning rules in preprocessing.py (PM2.5 >= 600 is a
# placeholder code; humidity must lie in 0-100 %).
INPUT_SPEC = {
    "pm25_today": {"label": "PM2.5 concentration", "unit": "µg/m³", "min": 0.0, "max": 599.0},
    "temperature_c": {"label": "Temperature", "unit": "°C", "min": -50.0, "max": 60.0},
    "humidity_pct": {"label": "Relative humidity", "unit": "%", "min": 0.0, "max": 100.0},
    "wind_kmh": {"label": "Wind speed", "unit": "km/h", "min": 0.0, "max": 150.0},
}
FEATURE_LABELS = {
    "pm25_today": "PM2.5", "temperature_c": "Temperature", "humidity_pct": "Humidity",
    "wind_kmh": "Wind speed", "month": "Month (season)", "region": "District",
}


@dataclass(frozen=True)
class Prediction:
    probability: float          # P(high-risk air quality tomorrow), from predict_proba
    threshold: float            # decision threshold used for the class
    is_high_risk: bool          # probability >= threshold
    inputs: dict


def load_model(path: Path = MODEL_PATH):
    """Load the exported pipeline (median imputation -> one-hot -> scaling -> LogisticRegression)."""
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}. Train it with `python -m air_quality.train`.")
    return joblib.load(path)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def load_metrics(path: Path = METRICS_PATH) -> dict:
    """Metrics written by air_quality.train for the deployed model."""
    return _read_json(path)


def load_evaluation(path: Path = EVALUATION_PATH) -> dict:
    """Extended validation results written by air_quality.evaluate (may be absent)."""
    return _read_json(path)


# Hold-out metrics in the order they are named in the "Why Logistic Regression" explanation.
TEST_METRIC_LABELS = [("AUC", "auc"), ("accuracy", "accuracy"), ("F1", "f1"), ("Kappa", "kappa"), ("MCC", "mcc"),
                      ("average precision", "average_precision"), ("recall", "recall"), ("precision", "precision")]
# PyCaret ids of models that can learn non-linear effects and interactions (trees, boosting, kernels, networks).
NONLINEAR_MODELS = {"rf", "et", "gbc", "ada", "dt", "knn", "mlp", "rbfsvm", "lightgbm", "xgboost", "catboost"}


def load_comparison(path: Path = COMPARISON_PATH) -> dict:
    """15-model PyCaret compare_models() leaderboard written by air_quality.compare (may be absent)."""
    return _read_json(path)


def leaderboard(report: dict) -> list[dict]:
    """Compared models, highest cross-validated ROC-AUC (the selection metric) first."""
    return sorted(report.get("models", []), key=lambda m: m["cv"]["auc"], reverse=True)


def comparison_summary(report: dict) -> dict:
    """Winner, runner-up and best-on-test facts for the comparison dashboard."""
    rows = leaderboard(report)
    winner = next(m for m in rows if m["id"] == report["winner"])
    others = [m for m in rows if m["id"] != winner["id"]]
    # Compared at the 3 decimals shown in the app; on a tie the winner counts as best.
    top = max(round(m["test"]["auc"], 3) for m in rows)
    best_test = winner if round(winner["test"]["auc"], 3) == top else next(
        m for m in rows if round(m["test"]["auc"], 3) == top)
    return {
        "rows": rows,
        "winner": winner,
        "winner_rank": rows.index(winner) + 1,
        "runner_up": others[0] if others else None,
        "best_test": best_test,
        "winner_best_on_test": best_test is winner,
        "dummy": next((m for m in rows if m["id"] == "dummy"), None),
        "winner_leads": [label for label, key in TEST_METRIC_LABELS
                         if round(winner["test"][key], 3) == max(round(m["test"][key], 3) for m in rows)],
        "best_nonlinear": max((m for m in rows if m["id"] in NONLINEAR_MODELS),
                              key=lambda m: m["cv"]["auc"], default=None),
        "ridge": next((m for m in rows if m["id"] == "ridge"), None),
        "lda": next((m for m in rows if m["id"] == "lda"), None),
    }


def model_threshold(metrics: dict) -> float:
    return float(metrics.get("threshold", DEFAULT_THRESHOLD))


def validate_inputs(inputs: dict, regions: list[str]) -> list[str]:
    """Return a list of human-readable validation errors (empty when valid)."""
    errors = []
    for key, spec in INPUT_SPEC.items():
        value = inputs.get(key)
        if value is None or (isinstance(value, float) and np.isnan(value)):
            errors.append(f"{spec['label']} is required ({spec['unit']}).")
        elif not spec["min"] <= float(value) <= spec["max"]:
            errors.append(f"{spec['label']} must be between {spec['min']:g} and {spec['max']:g} {spec['unit']}.")
    if inputs.get("region") not in regions:
        errors.append("Choose a district.")
    if inputs.get("month") not in range(1, 13):
        errors.append("Choose a month.")
    return errors


def _frame(inputs: dict) -> pd.DataFrame:
    return pd.DataFrame([{k: inputs[k] for k in FEATURES}])


def predict(model, inputs: dict, threshold: float) -> Prediction:
    """Probability of a high-risk air-quality day tomorrow, from the trained model."""
    p = float(model.predict_proba(_frame(inputs))[0, 1])
    return Prediction(probability=p, threshold=threshold, is_high_risk=p >= threshold, inputs=dict(inputs))


def predict_batch(model, raw: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Clean an uploaded table exactly like training, then score every row.

    Raises:
        ValueError: if a required column is missing.
    """
    X = clean_features(raw)
    proba = model.predict_proba(X)[:, 1]
    return raw.assign(
        high_risk_probability=proba.round(4),
        prediction=np.where(proba >= threshold, "High risk", "Not high risk"),
    )


def contributions(model, inputs: dict) -> pd.DataFrame:
    """Exact log-odds contribution of each input for the Logistic Regression pipeline.

    For a linear model, log-odds = intercept + sum(coef_j * x_j) on the standardised
    features, so coef_j * x_j is the input's contribution relative to an average
    training day (standardised value 0). Region one-hot columns are summed.
    """
    Xt = model[:-1].transform(_frame(inputs))
    coef = model.steps[-1][1].coef_[0]
    raw = pd.Series(Xt.iloc[0].to_numpy() * coef, index=Xt.columns)
    grouped = raw.groupby(lambda c: "region" if c.startswith("region_") else c).sum()
    out = pd.DataFrame({"feature": [FEATURE_LABELS.get(k, k) for k in grouped.index],
                        "contribution": grouped.to_numpy()})
    out["effect"] = np.where(out["contribution"] >= 0, "Raises risk", "Lowers risk")
    return out.reindex(out["contribution"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def coefficients(model) -> pd.DataFrame:
    Xt_cols = model[:-1].transform(_frame({"pm25_today": 50.0, "temperature_c": 20.0, "humidity_pct": 50.0,
                                           "wind_kmh": 10.0, "region": None, "month": 6})).columns
    coef = model.steps[-1][1].coef_[0]
    df = pd.DataFrame({"term": Xt_cols, "coefficient": coef})
    return df.reindex(df["coefficient"].abs().sort_values(ascending=False).index).reset_index(drop=True)
