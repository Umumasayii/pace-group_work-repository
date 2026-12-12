"""
Air Quality High-Risk Predictor - Streamlit app.

Uses the scikit-learn pipeline (median imputation -> scaling / one-hot region ->
Logistic Regression) exported by train_model.py to predict whether TOMORROW
will be a high-risk air-quality day.

Run:
    streamlit run App/app.py
"""
import json
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "air_quality_high_risk_model.pkl"
METRICS_PATH = APP_DIR / "model_metrics.json"

FEATURES = ["pm25_today", "temperature_c", "humidity_pct", "wind_kmh", "region", "month"]
REGIONS = ["East", "North", "South"]

st.set_page_config(page_title="Air Quality Risk Predictor", page_icon="🌫️", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    return json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the same cleaning as training so raw files can be scored."""
    df = df.copy()
    if "month" not in df.columns and "day" in df.columns:
        df["month"] = pd.to_datetime(df["day"], errors="coerce").dt.month
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing column(s): {', '.join(missing)}")
    df["region"] = df["region"].astype(str).str.strip().str.title()
    for col in ["pm25_today", "temperature_c", "humidity_pct", "wind_kmh", "month"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # Same rules as train_model.load_data()
    df.loc[(df["pm25_today"] < 0) | (df["pm25_today"] >= 600), "pm25_today"] = np.nan
    df.loc[~df["humidity_pct"].between(0, 100), "humidity_pct"] = np.nan
    df.loc[df["wind_kmh"] < 0, "wind_kmh"] = np.nan
    return df[FEATURES]


def predict(model, X: pd.DataFrame, threshold: float) -> pd.DataFrame:
    proba = model.predict_proba(X)[:, 1]
    return pd.DataFrame({
        "high_risk_probability": proba.round(4),
        "prediction": np.where(proba >= threshold, "High risk", "Not high risk"),
    }, index=X.index)


model = load_model()
metrics = load_metrics()
# Threshold tuned in train_model.py (>= 80 % recall on validation); rounded to the slider step.
default_threshold = min(0.95, max(0.05, round(metrics.get("threshold", 0.5) / 0.05) * 0.05))

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    threshold = st.slider(
        "Decision threshold", 0.05, 0.95, default_threshold, 0.05,
        help="Probability at or above which a day is flagged as HIGH RISK. "
             "Default comes from training (chosen for >= 80 % recall on validation). "
             "Lower it to catch more risky days (higher recall, more false alarms).",
    )
    st.divider()
    st.header("📊 Model")
    st.write(f"**{metrics.get('model', 'Logistic Regression')}** (selected on average precision)")
    if metrics:
        c1, c2 = st.columns(2)
        c1.metric("CV AUC", f"{metrics['cv_auc_mean']:.3f}", help=f"5 time-ordered folds, ± {metrics['cv_auc_std']:.3f}")
        c2.metric("Hold-out AUC", f"{metrics['holdout_auc']:.3f}")
        c1.metric("Accuracy", f"{metrics['holdout_accuracy']:.1%}")
        c2.metric("Recall", f"{metrics['holdout_recall']:.1%}")
        st.caption(f"Trained on {metrics['n_rows']} rows before {metrics.get('cutoff', '?')} · "
                   f"{metrics['positive_rate']:.0%} were high-risk. Hold-out metrics use the "
                   f"trained threshold {metrics.get('threshold', 0.5):.2f}.")

# ---------------------------------------------------------------- header
st.title("🌫️ Air Quality Risk Predictor")
st.write(
    "Enter today's conditions and the model estimates the chance that "
    "**tomorrow will be a high-risk air-quality day**."
)

tab_single, tab_batch = st.tabs(["🔮 Single prediction", "📁 Batch prediction (CSV)"])

# ---------------------------------------------------------------- single
with tab_single:
    with st.form("inputs"):
        c1, c2 = st.columns(2)
        pm25 = c1.number_input("PM2.5 today (µg/m³)", 0.0, 500.0, 60.0, 0.5)
        temp = c2.number_input("Temperature (°C)", -20.0, 55.0, 24.0, 0.5)
        humidity = c1.number_input("Humidity (%)", 0.0, 100.0, 52.0, 0.5)
        wind = c2.number_input("Wind speed (km/h)", 0.0, 150.0, 10.0, 0.5)
        region = c1.selectbox("Region", REGIONS, index=REGIONS.index("South"))
        day = c2.date_input("Date (today)", value=date.today())
        submitted = st.form_submit_button("Predict", type="primary", width="stretch")

    if submitted:
        X = pd.DataFrame([{
            "pm25_today": pm25, "temperature_c": temp, "humidity_pct": humidity,
            "wind_kmh": wind, "region": region, "month": day.month,
        }])
        res = predict(model, X, threshold).iloc[0]
        p = float(res["high_risk_probability"])

        if res["prediction"] == "High risk":
            st.error(f"### ⚠️ HIGH RISK tomorrow\nProbability: **{p:.1%}**")
            st.write("Consider limiting outdoor activity, especially for sensitive groups.")
        else:
            st.success(f"### ✅ Not high risk tomorrow\nProbability of high risk: **{p:.1%}**")
        st.progress(p, text=f"High-risk probability {p:.1%} (threshold {threshold:.0%})")

# ---------------------------------------------------------------- batch
with tab_batch:
    st.write(
        "Upload a CSV with columns `pm25_today`, `temperature_c`, `humidity_pct`, "
        "`wind_kmh`, `region` and either `month` or `day` (YYYY-MM-DD). "
        "Missing values are filled with the training medians."
    )
    file = st.file_uploader("CSV file", type="csv")
    if file is not None:
        raw = pd.read_csv(file)
        try:
            X = prepare(raw)
        except ValueError as e:
            st.error(str(e))
            st.stop()

        unknown = sorted(set(X["region"].dropna()) - set(REGIONS) - {"Nan"})
        if unknown:
            st.warning(f"Unknown region(s) {unknown} - predicted without a region effect.")

        out = pd.concat([raw, predict(model, X, threshold)], axis=1)
        n_high = int((out["prediction"] == "High risk").sum())
        c1, c2 = st.columns(2)
        c1.metric("Rows scored", len(out))
        c2.metric("Flagged high risk", f"{n_high} ({n_high / len(out):.0%})")
        st.dataframe(out, width="stretch", hide_index=True)
        st.download_button(
            "⬇️ Download predictions", out.to_csv(index=False).encode("utf-8"),
            "air_quality_predictions.csv", "text/csv",
        )

st.caption("Model: scikit-learn pipeline - median imputation → standard scaling / one-hot region → Logistic Regression, "
           "validated on time-ordered folds.")
