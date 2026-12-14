"""
Data cleaning shared by training (air_quality.train) and the app (air_quality.app).

Keeping it in one place guarantees that data is cleaned the same way when the
model is trained and when it makes predictions. The reasoning behind each rule
is documented in src/notebooks/air_quality_pycaret.ipynb.
"""
import numpy as np
import pandas as pd

TARGET = "high_risk_next_day"
NUMERIC_FEATURES = ["pm25_today", "temperature_c", "humidity_pct", "wind_kmh", "month"]
CATEGORICAL_FEATURES = ["region"]
FEATURES = ["pm25_today", "temperature_c", "humidity_pct", "wind_kmh", "region", "month"]

PM25_PLACEHOLDER_MIN = 600  # pm25_today >= 600 is a placeholder code, not a real reading
HUMIDITY_RANGE = (0, 100)   # humidity outside 0-100 % is physically impossible


def clean_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw readings and return only the model's feature columns.

    * derives ``month`` from ``day`` (YYYY-MM-DD) when ``month`` is absent
    * tidies ``region`` labels (``' north '`` -> ``'North'``)
    * converts numeric columns, turning unparseable values into NaN
    * turns placeholder PM2.5 and impossible humidity values into NaN

    Remaining NaNs are imputed by the model pipeline (training medians).

    Raises:
        ValueError: if a required column is missing.
    """
    df = df.copy()
    if "month" not in df.columns and "day" in df.columns:
        df["month"] = pd.to_datetime(df["day"], errors="coerce").dt.month

    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing column(s): {', '.join(missing)}")

    region = df["region"]
    df["region"] = region.where(region.isna(), region.astype(str).str.strip().str.title())

    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.loc[df["pm25_today"] >= PM25_PLACEHOLDER_MIN, "pm25_today"] = np.nan
    df.loc[~df["humidity_pct"].between(*HUMIDITY_RANGE), "humidity_pct"] = np.nan
    return df[FEATURES]


def clean_training_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Clean the labelled dataset for training: features + target, duplicates removed.

    Dates must be valid YYYY-MM-DD; a bad date raises instead of being dropped silently.
    """
    df = raw.drop_duplicates().reset_index(drop=True)
    day = df["day"] if pd.api.types.is_datetime64_any_dtype(df["day"]) else pd.to_datetime(df["day"], format="%Y-%m-%d")
    df["month"] = day.dt.month
    out = clean_features(df)
    out[TARGET] = df[TARGET].astype(int)
    return out
