"""
Loading and time-aware splitting of the Kigali air-quality dataset.

Shared by training (air_quality.train), the model comparison (air_quality.compare) and
the forecast evaluation (air_quality.evaluate), so all three use the same rows and split.

Rules (the data are daily time series per district, and the target is the next day):
* Chronological split, never random: train on 2018-2024, test on 2025 onwards.
* One-day gap before the test period: the label of the last training day is the
  first test day's PM2.5, so that day is dropped from training (no target leakage).
* Cross-validation uses walk-forward folds over dates: each fold trains on earlier
  days and validates on the next block of days, with the same one-day gap.
* Region is a feature (one-hot encoded in the model pipeline). No lag features are
  built: the app only asks for today's readings.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from air_quality.config import RAW_DATA_PATH
from air_quality.preprocessing import FEATURES, TARGET, clean_training_data

TEST_START = pd.Timestamp("2025-01-01")   # first day of the test period
GAP_DAYS = 1                              # days dropped between training and validation/test
N_FOLDS = 5                               # walk-forward folds on the training period


def parse_days(days: pd.Series) -> pd.Series:
    """Parse ISO dates (2018-01-01); also accept the month/day/year form spreadsheets save."""
    for fmt in ("%Y-%m-%d", "%m/%d/%Y"):
        try:
            return pd.to_datetime(days, format=fmt)
        except (ValueError, TypeError):
            continue
    raise ValueError("Dates in 'day' must be YYYY-MM-DD (or M/D/YYYY).")


def load_labelled(path=RAW_DATA_PATH) -> pd.DataFrame:
    """Cleaned features + target + day, sorted by date then district."""
    raw = pd.read_csv(path)
    raw["day"] = parse_days(raw["day"])
    raw = raw.drop_duplicates().reset_index(drop=True)
    df = clean_training_data(raw)
    df["day"] = raw["day"]
    return df.sort_values(["day", "region"], kind="stable").reset_index(drop=True)


def split_by_date(df: pd.DataFrame, test_start: pd.Timestamp = TEST_START) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training rows before the gap, test rows from `test_start` on."""
    train_end = test_start - pd.Timedelta(days=GAP_DAYS)
    train = df[df["day"] < train_end].reset_index(drop=True)
    test = df[df["day"] >= test_start].reset_index(drop=True)
    return train, test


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


class WalkForwardSplit:
    """scikit-learn style splitter (usable as PyCaret's fold_strategy) built from the training days.

    The rows passed to split() must be the training rows in the same order as `days`.
    """

    def __init__(self, days: pd.Series, n_folds: int = N_FOLDS):
        self.days = days.reset_index(drop=True)
        self.n_folds = n_folds

    def split(self, X=None, y=None, groups=None):
        if X is not None and len(X) != len(self.days):
            raise ValueError("WalkForwardSplit got rows that do not match the training days.")
        yield from walk_forward_folds(self.days, self.n_folds)

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_folds


def pycaret_setup(train: pd.DataFrame, test: pd.DataFrame):
    """The PyCaret experiment shared by train.py and compare.py: same split, folds and pipeline."""
    from pycaret.classification import setup   # imported here so the app never needs PyCaret at import

    from air_quality.preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES

    cols = FEATURES + [TARGET]
    return setup(data=train[cols], test_data=test[cols], target=TARGET,
                 categorical_features=CATEGORICAL_FEATURES, numeric_features=NUMERIC_FEATURES,
                 numeric_imputation="median", normalize=True,
                 data_split_shuffle=False, fold_strategy=WalkForwardSplit(train["day"]), fold_shuffle=False,
                 index=False, session_id=42, verbose=False)


def period(df: pd.DataFrame) -> list[str]:
    return [str(df["day"].min().date()), str(df["day"].max().date())]
