"""Train the next-day air-quality risk model with temporal (time-ordered) validation.

Compares two scikit-learn Logistic Regression pipelines (baseline vs. engineered
features), tunes each with expanding-window date folds, picks a decision
threshold that reaches the target recall, and evaluates once on a later,
untouched hold-out period.

Run from the repository root (or anywhere):
    python App/train_model.py                 # full run (~1 min)
    python App/train_model.py --skip-loocv    # faster, skips supplementary LOOCV

Outputs (written to --output, default App/):
    air_quality_high_risk_model.pkl   fitted sklearn Pipeline loaded by app.py
    model_metrics.json                validation + hold-out metrics and threshold
    holdout_predictions.csv           per-row hold-out probabilities

Requires pandas, numpy, scikit-learn, joblib. The scikit-learn version used here
must match the one used by the app, otherwise the pickle may not load.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (GridSearchCV, LeaveOneOut, TimeSeriesSplit,
                                     cross_val_predict)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (OneHotEncoder, PolynomialFeatures, SplineTransformer,
                                   StandardScaler)

NUM = ['pm25_today', 'temperature_c', 'humidity_pct', 'wind_kmh']
FEATURES = NUM + ['region', 'month']
TARGET = 'high_risk_next_day'
ROOT = Path(__file__).resolve().parents[1]          # repository root
MIN_RECALL = 0.8                                    # illustrative design target, not a health standard


# --------------------------------------------------------------------------- data
def load_data(path):
    """Read and clean the raw CSV. Same rules as app.py's prepare()."""
    df = pd.read_csv(path)
    df['day'] = pd.to_datetime(df['day'], errors='coerce').dt.normalize()
    df[TARGET] = pd.to_numeric(df[TARGET], errors='coerce')
    df['region'] = df['region'].str.strip().str.title()          # ' north ' -> 'North'
    for c in NUM:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    # Placeholder / physically impossible readings -> missing (imputed inside the pipeline).
    # PM2.5 >= 600 is a repeated sentinel code; verify this with the data provider.
    df.loc[(df.pm25_today < 0) | (df.pm25_today >= 600), 'pm25_today'] = np.nan
    df.loc[~df.humidity_pct.between(0, 100), 'humidity_pct'] = np.nan
    df.loc[df.wind_kmh < 0, 'wind_kmh'] = np.nan
    df = df[df.day.notna() & df[TARGET].isin([0, 1])].drop_duplicates().copy()
    df['month'] = df.day.dt.month
    df[TARGET] = df[TARGET].astype(int)
    return df.sort_values('day').reset_index(drop=True)


# --------------------------------------------------------------------------- model
def pipeline(engineered=False):
    """Preprocessing + Logistic Regression. All imputation/scaling is fit per fold (no leakage).

    baseline   : weather -> median impute -> scale;  month -> scaled number;  region -> one-hot
    engineered : weather -> median impute -> scale -> degree-2 polynomial (squares + pairwise
                 interactions) -> rescale;  month -> periodic cubic spline;  region -> one-hot
    """
    weather = [('impute', SimpleImputer(strategy='median')),
               ('scale_input', StandardScaler())]
    if engineered:
        weather += [('interactions', PolynomialFeatures(degree=2, include_bias=False)),
                    ('scale_derived', StandardScaler())]

    if engineered:
        # Fixed periodic spline basis: December and January are neighbours, and months
        # not yet seen in early training folds can still be transformed.
        month = Pipeline([
            ('impute', SimpleImputer(strategy='most_frequent')),
            ('seasonal_spline', SplineTransformer(knots=np.linspace(1, 13, 5).reshape(-1, 1),
                                                  degree=3, extrapolation='periodic',
                                                  include_bias=False))])
    else:
        month = Pipeline([('impute', SimpleImputer(strategy='median')),
                          ('scale', StandardScaler())])

    region = Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                       ('encode', OneHotEncoder(handle_unknown='ignore'))])

    preprocess = ColumnTransformer([('weather', Pipeline(weather), NUM),
                                    ('region', region, ['region']),
                                    ('season', month, ['month'])])
    return Pipeline([('preprocess', preprocess),
                     ('model', LogisticRegression(max_iter=3000, solver='lbfgs'))])


# --------------------------------------------------------------------------- validation
def chronological_split(df):
    """First ~80 % of dates = train, last ~20 % = hold-out test.

    Each row's label is about the NEXT day, so the day just before the cutoff is
    dropped (a one-day gap) so no training label describes a test-period day.
    """
    dates = pd.DatetimeIndex(df.day.unique()).sort_values()
    if len(dates) < 25:
        raise ValueError('At least 25 distinct dates required for this configuration.')
    cutoff = dates[int(0.8 * len(dates))]
    train = df[df.day < cutoff - pd.Timedelta(days=1)].reset_index(drop=True)
    test = df[df.day >= cutoff].reset_index(drop=True)
    return train, test, cutoff


def date_folds(df, n_splits=5):
    """Expanding-window CV over dates (train on the past, validate on the next block),
    with the same one-day label gap. All rows of one date stay in the same fold."""
    dates = pd.DatetimeIndex(df.day.unique()).sort_values()
    splits = []
    for a, b in TimeSeriesSplit(n_splits=n_splits).split(dates):
        first_val = dates[b[0]]
        past = dates[a][dates[a] < first_val - pd.Timedelta(days=1)]
        tr = np.flatnonzero(df.day.isin(past))
        va = np.flatnonzero(df.day.isin(dates[b]))
        if df.iloc[tr][TARGET].nunique() != 2 or df.iloc[va][TARGET].nunique() != 2:
            raise ValueError('Both classes required in each temporal fold; use fewer/larger folds.')
        splits.append((tr, va))
    return splits


def predict_folds(estimator, X, y, folds):
    """Out-of-fold probabilities (NaN for rows never in a validation block)."""
    probabilities = np.full(len(y), np.nan)
    for tr, va in folds:
        fit = clone(estimator).fit(X.iloc[tr], y.iloc[tr])
        probabilities[va] = fit.predict_proba(X.iloc[va])[:, 1]
    return probabilities


def walk_forward_daily(estimator, train, X, y, min_fraction=0.4):
    """Supplementary check: retrain before every single date and predict just that date."""
    dates = pd.DatetimeIndex(train.day.unique()).sort_values()
    folds = []
    for d in dates[max(1, int(len(dates) * min_fraction)):]:
        tr = np.flatnonzero(train.day < d - pd.Timedelta(days=1))
        va = np.flatnonzero(train.day == d)
        if y.iloc[tr].nunique() == 2:
            folds.append((tr, va))
    return predict_folds(estimator, X, y, folds)


# --------------------------------------------------------------------------- metrics
def scores(y, p, threshold):
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(accuracy=float(accuracy_score(y, pred)),
                precision=float(precision_score(y, pred, zero_division=0)),
                recall=float(recall_score(y, pred, zero_division=0)),
                f1=float(f1_score(y, pred, zero_division=0)),
                auc=float(roc_auc_score(y, p)),
                average_precision=float(average_precision_score(y, p)),
                brier=float(brier_score_loss(y, p)),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def choose_threshold(y, p, min_recall=MIN_RECALL):
    """Highest-precision threshold that still achieves `min_recall` on validation predictions."""
    candidates = [(float(t), recall_score(y, p >= t, zero_division=0),
                   precision_score(y, p >= t, zero_division=0))
                  for t in np.unique(np.r_[0., p, 1.])]
    feasible = [r for r in candidates if r[1] >= min_recall]
    return max(feasible, key=lambda r: (r[2], r[1], r[0]))[0]


# --------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, default=ROOT / 'Data' / 'air_quality_demo.csv')
    parser.add_argument('--output', type=Path, default=ROOT / 'App')
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--skip-loocv', action='store_true')
    parser.add_argument('--skip-daily', action='store_true')
    args = parser.parse_args()

    # 1. Load, clean and split by time.
    df = load_data(args.data)
    train, test, cutoff = chronological_split(df)
    X, y = train[FEATURES], train[TARGET]
    Xt, yt = test[FEATURES], test[TARGET]
    folds = date_folds(train)

    # 2. Tune both candidate pipelines on the temporal folds (ranked by average precision).
    results = {}
    grid = {'model__C': [0.01, 0.1, 1., 10.], 'model__class_weight': [None, 'balanced']}
    for name, engineered in [('baseline', False), ('engineered', True)]:
        search = GridSearchCV(pipeline(engineered), grid, cv=folds,
                              scoring={'ap': 'average_precision', 'auc': 'roc_auc'},
                              refit='ap', n_jobs=args.jobs, error_score='raise')
        search.fit(X, y)
        idx = search.best_index_
        results[name] = (search, dict(cv_ap=float(search.best_score_),
                                      cv_auc_mean=float(search.cv_results_['mean_test_auc'][idx]),
                                      cv_auc_std=float(search.cv_results_['std_test_auc'][idx]),
                                      best_params=search.best_params_))
    winner = max(results, key=lambda k: results[k][1]['cv_ap'])
    search, cv_summary = results[winner]
    model = search.best_estimator_      # refit on all training rows; never sees the test period

    # 3. Pick the decision threshold from out-of-fold validation predictions only.
    p_val = predict_folds(model, X, y, folds)
    valid = np.isfinite(p_val)
    threshold = choose_threshold(y[valid], p_val[valid])

    metrics = dict(model=f'Logistic Regression ({winner})', n_rows=len(train),
                   positive_rate=float(y.mean()), n_total_rows=len(df), n_test_rows=len(test),
                   n_gap_rows=len(df) - len(train) - len(test), cutoff=str(cutoff.date()),
                   validation='5 expanding-window date folds; one-day label gap',
                   threshold=threshold, validation_recall_target=MIN_RECALL,
                   candidates={k: v[1] for k, v in results.items()}, **cv_summary)
    metrics['walk_forward_cv'] = scores(y[valid], p_val[valid], threshold)

    # 4. Supplementary validation views.
    if not args.skip_loocv:
        # NOT a forward-forecast estimate: each fit may train on future rows.
        p_loo = cross_val_predict(clone(model), X, y, cv=LeaveOneOut(),
                                  method='predict_proba', n_jobs=args.jobs)[:, 1]
        metrics['loocv'] = scores(y, p_loo, threshold)
        metrics['loocv']['n_predictions'] = len(y)
    if not args.skip_daily:
        p_daily = walk_forward_daily(model, train, X, y)
        valid_daily = np.isfinite(p_daily)
        metrics['walk_forward_leave_one_day_out'] = scores(y[valid_daily], p_daily[valid_daily], threshold)
        metrics['walk_forward_leave_one_day_out']['n_predictions'] = int(valid_daily.sum())

    # 5. One-time evaluation on the untouched, later hold-out period. No tuning on it.
    p_test = model.predict_proba(Xt)[:, 1]
    metrics.update({f'holdout_{k}': v for k, v in scores(yt, p_test, threshold).items()})
    metrics['holdout_at_0_5'] = scores(yt, p_test, .5)

    # 6. Save artefacts for the app.
    args.output.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output / 'air_quality_high_risk_model.pkl')
    (args.output / 'model_metrics.json').write_text(json.dumps(metrics, indent=2))
    predictions = test[['day', 'region', TARGET]].copy()
    predictions['probability'] = p_test
    predictions['prediction'] = (p_test >= threshold).astype(int)
    predictions.to_csv(args.output / 'holdout_predictions.csv', index=False)
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
