"""
Forecast-style evaluation of the baseline and a feature-engineered model.

Writes src/models/evaluation.json, which the app shows under Show more -> Model performance.
It does NOT replace the deployed model (src/models/air_quality_high_risk_model.pkl).

Methodology
-----------
* Chronological 80:20 hold-out by date. A one-day gap is removed between training
  and test: the target of day d is the risk on day d+1, so the last training day's
  label would otherwise come from the test period (target leakage).
* Walk-forward (expanding-window) cross-validation on the training period is the
  primary validation; it is also used for hyperparameter search. Every fold keeps
  the same one-day gap, so no future observation enters a training fold.
* Leave-one-out cross-validation on the training period, reported as supplementary
  only (it ignores time order).
* Baseline = the deployed architecture rebuilt in scikit-learn
  (median imputation -> one-hot region -> standard scaling -> LogisticRegression).
* Engineered = squares + pairwise interactions of the weather/pollution inputs,
  cyclical month encoding (sin/cos), one-hot region, scaling, and a regularised
  LogisticRegression whose C is chosen by walk-forward CV.

Run from the repository root:
    python -m air_quality.evaluate
"""
from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, LeaveOneOut, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, PolynomialFeatures, StandardScaler

from air_quality.config import EVALUATION_PATH, RAW_DATA_PATH
from air_quality.preprocessing import TARGET, clean_features

WEATHER = ["pm25_today", "temperature_c", "humidity_pct", "wind_kmh"]
THRESHOLD = 0.5
TEST_FRACTION = 0.2
GAP_DAYS = 1
N_FOLDS = 5
SEED = 42


# --------------------------------------------------------------------------- data
def load_dataset() -> pd.DataFrame:
    raw = pd.read_csv(RAW_DATA_PATH).drop_duplicates().reset_index(drop=True)
    df = clean_features(raw)
    df["day"] = pd.to_datetime(raw["day"], format="%Y-%m-%d")
    df[TARGET] = raw[TARGET].astype(int)
    return df.sort_values(["day", "region"], kind="stable").reset_index(drop=True)


def chronological_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Last ~20 % of dates -> test; drop GAP_DAYS of training dates before the test start."""
    dates = np.sort(df["day"].unique())
    test_start = dates[int(len(dates) * (1 - TEST_FRACTION))]
    train_end = test_start - np.timedelta64(GAP_DAYS, "D")
    return df[df["day"] < train_end].reset_index(drop=True), df[df["day"] >= test_start].reset_index(drop=True)


def walk_forward_folds(days: pd.Series, n_folds: int = N_FOLDS):
    """Expanding-window folds over unique dates: train on earlier blocks, validate on the next one."""
    dates = np.sort(days.unique())
    blocks = np.array_split(dates, n_folds + 1)
    for k in range(1, n_folds + 1):
        val_dates = blocks[k]
        train_end = val_dates[0] - np.timedelta64(GAP_DAYS, "D")
        train_idx = np.flatnonzero((days < train_end).to_numpy())
        val_idx = np.flatnonzero(days.isin(val_dates).to_numpy())
        yield train_idx, val_idx


# --------------------------------------------------------------------------- models
def _month_cyclical(X):
    m = np.asarray(X, dtype=float)
    return np.hstack([np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)])


def baseline_model() -> Pipeline:
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), WEATHER + ["month"]),
        ("region", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                             ("onehot", OneHotEncoder(handle_unknown="ignore"))]), ["region"]),
    ])
    return Pipeline([("pre", pre), ("scale", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=1000, random_state=SEED))])


def engineered_model() -> Pipeline:
    pre = ColumnTransformer([
        ("poly", Pipeline([("impute", SimpleImputer(strategy="median")),
                           ("poly", PolynomialFeatures(degree=2, include_bias=False))]), WEATHER),
        ("season", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                             ("cyc", FunctionTransformer(_month_cyclical))]), ["month"]),
        ("region", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                             ("onehot", OneHotEncoder(handle_unknown="ignore"))]), ["region"]),
    ])
    return Pipeline([("pre", pre), ("scale", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=5000, random_state=SEED))])


FEATURE_COLS = WEATHER + ["region", "month"]


# --------------------------------------------------------------------------- metrics
def scores(y: np.ndarray, p: np.ndarray) -> dict:
    pred = (p >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(accuracy_score(y, pred), 4),
        "precision": round(precision_score(y, pred, zero_division=0), 4),
        "recall": round(recall_score(y, pred, zero_division=0), 4),
        "f1": round(f1_score(y, pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y, p), 4),
        "average_precision": round(average_precision_score(y, p), 4),
        "brier": round(brier_score_loss(y, p), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "n": int(len(y)),
    }


def walk_forward_scores(model, train: pd.DataFrame) -> dict:
    folds = []
    for tr, va in walk_forward_folds(train["day"]):
        m = clone(model).fit(train.loc[tr, FEATURE_COLS], train.loc[tr, TARGET])
        p = m.predict_proba(train.loc[va, FEATURE_COLS])[:, 1]
        s = scores(train.loc[va, TARGET].to_numpy(), p)
        folds.append({"train_rows": int(len(tr)), "val_rows": int(len(va)),
                      "roc_auc": s["roc_auc"], "f1": s["f1"], "recall": s["recall"], "accuracy": s["accuracy"]})
    summary = {k: {"mean": round(float(np.mean([f[k] for f in folds])), 4),
                   "std": round(float(np.std([f[k] for f in folds])), 4)}
               for k in ("roc_auc", "f1", "recall", "accuracy")}
    return {"folds": folds, "summary": summary}


def loocv_scores(model, train: pd.DataFrame) -> dict:
    p = cross_val_predict(model, train[FEATURE_COLS], train[TARGET], cv=LeaveOneOut(),
                          method="predict_proba", n_jobs=-1)[:, 1]
    s = scores(train[TARGET].to_numpy(), p)
    return {k: s[k] for k in ("accuracy", "roc_auc", "f1", "recall")} | {"n": s["n"]}


def evaluate(name: str, model, train: pd.DataFrame, test: pd.DataFrame, run_loocv: bool = True) -> dict:
    fitted = clone(model).fit(train[FEATURE_COLS], train[TARGET])
    holdout = scores(test[TARGET].to_numpy(), fitted.predict_proba(test[FEATURE_COLS])[:, 1])
    result = {"name": name, "chronological_holdout": holdout, "walk_forward_cv": walk_forward_scores(model, train)}
    if run_loocv:
        result["loocv"] = loocv_scores(model, train)
    return result


def main() -> None:
    df = load_dataset()
    train, test = chronological_split(df)

    # Hyperparameter search for the engineered model, using walk-forward folds on training data only.
    search = GridSearchCV(engineered_model(), {"clf__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]},
                          cv=list(walk_forward_folds(train["day"])), scoring="roc_auc")
    search.fit(train[FEATURE_COLS], train[TARGET])
    best_c = search.best_params_["clf__C"]
    tuned = engineered_model().set_params(clf__C=best_c)

    report = {
        "generated": date.today().isoformat(),
        "threshold": THRESHOLD,
        "split": {
            "method": "chronological",
            "train_period": [str(train["day"].min().date()), str(train["day"].max().date())],
            "test_period": [str(test["day"].min().date()), str(test["day"].max().date())],
            "gap_days": GAP_DAYS,
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "test_positive_rate": round(float(test[TARGET].mean()), 4),
        },
        "walk_forward_folds": N_FOLDS,
        "models": {
            "baseline": evaluate("Baseline · deployed architecture", baseline_model(), train, test),
            "engineered": evaluate("Feature-engineered", tuned, train, test) | {"best_C": best_c},
        },
    }
    EVALUATION_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {EVALUATION_PATH}")
    for key, m in report["models"].items():
        h = m["chronological_holdout"]
        print(f"{key:>10}: hold-out AUC {h['roc_auc']:.3f} · F1 {h['f1']:.3f} · "
              f"walk-forward AUC {m['walk_forward_cv']['summary']['roc_auc']['mean']:.3f} · "
              f"LOOCV AUC {m['loocv']['roc_auc']:.3f}")


if __name__ == "__main__":
    main()
