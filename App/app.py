"""
AirSense AI - air-quality risk forecasting app (Streamlit).

Uses the scikit-learn pipeline exported by train_model.py to estimate the
probability that TOMORROW will be a high-risk air-quality day, and wraps it in
the AirSense AI interface: overview, forecast, explanation, scenario lab,
historical trends, action center and model performance.

Run from the repository root:
    streamlit run App/app.py
"""
import json
from datetime import date
from html import escape
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from train_model import FEATURES, NUM, TARGET, chronological_split, date_folds, load_data

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "air_quality_high_risk_model.pkl"
METRICS_PATH = APP_DIR / "model_metrics.json"
DATA_PATH = APP_DIR.parent / "Data" / "air_quality_demo.csv"
CSS_PATH = APP_DIR / "style.css"

REGIONS = ["East", "North", "South"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
LABELS = {"pm25_today": "PM2.5", "temperature_c": "Temperature",
          "humidity_pct": "Humidity", "wind_kmh": "Wind speed"}
TEAL, AMBER, MUTED, GRID = "#087e80", "#a45a13", "#637882", "#e0e9eb"

PAGES = {
    "overview": "▦   Overview",
    "predict": "◎   Risk forecast",
    "explain": "≋   Explainable AI",
    "scenario": "☷   Scenario lab",
    "history": "⌁   Historical trends",
    "alerts": "◇   Action center",
    "model": "▤   Model performance",
}
GUIDANCE = {
    "General public": "Review official air quality advisories and consider adjusting outdoor activities when advised.",
    "Schools": "Review official guidance before scheduling outdoor sports or prolonged outdoor activities.",
    "Environmental authorities": "Verify monitoring data, review possible pollution hotspots and coordinate public communication.",
    "Health institutions": "Review verified environmental advisories and relevant preparedness procedures.",
}

st.set_page_config(page_title="AirSense AI", page_icon="≋", layout="wide")


# =========================================================================== loading
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    return json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}


@st.cache_data
def load_history():
    return load_data(DATA_PATH) if DATA_PATH.exists() else None


@st.cache_resource
def explainer():
    """Reference point + grouping for per-feature contributions of the logistic model.

    Contribution of a feature = coefficient x (transformed value - mean transformed value
    on the training period). Contributions + reference log-odds = prediction log-odds.
    """
    pre, lr = model[:-1], model[-1]
    names = pre.get_feature_names_out()
    train = chronological_split(history)[0] if history is not None else None
    if train is None:
        return None
    Z = pre.transform(train[FEATURES])
    Z = Z.toarray() if hasattr(Z, "toarray") else np.asarray(Z)
    zbar = Z.mean(axis=0)
    coef = lr.coef_[0]
    return dict(pre=pre, coef=coef, zbar=zbar, names=names,
                groups=[feature_group(n) for n in names],
                base_logit=float(lr.intercept_[0] + coef @ zbar))


@st.cache_data
def fold_layout():
    """Date counts per segment of each temporal CV fold, for the diagram."""
    train = chronological_split(history)[0]
    n_dates = train.day.nunique()
    rows = []
    for tr, va in date_folds(train):
        n_tr, n_va = train.day.iloc[tr].nunique(), train.day.iloc[va].nunique()
        rows.append((n_tr, 1, n_va, max(n_dates - n_tr - 1 - n_va, 0)))
    return rows


def feature_group(name):
    block, feat = name.split("__", 1)
    if block == "region":
        return "Region"
    if block == "season":
        return "Season (month)"
    if " " in feat or "^" in feat:
        return "Weather interactions"
    return LABELS.get(feat, feat)


# =========================================================================== helpers
def html(markup):
    """Render raw HTML (flattened so Markdown never treats indentation as code)."""
    st.markdown(" ".join(line.strip() for line in markup.splitlines() if line.strip()),
                unsafe_allow_html=True)


def go(page):
    st.session_state.page = page


def nav_button(label, page, key, primary=False):
    st.button(label, key=key, on_click=go, args=(page,), type="primary" if primary else "secondary")


def page_title(eyebrow, title, lead):
    html(f'<div class="eyebrow">{eyebrow}</div><div class="as-h1">{title}</div><p class="lead">{lead}</p>')


def predict_proba(inputs):
    X = pd.DataFrame([inputs])[FEATURES]
    return float(model.predict_proba(X)[0, 1])


def contributions(inputs):
    ex = explainer()
    z = ex["pre"].transform(pd.DataFrame([inputs])[FEATURES])
    z = (z.toarray() if hasattr(z, "toarray") else np.asarray(z))[0]
    parts = ex["coef"] * (z - ex["zbar"])
    out = {}
    for g, v in zip(ex["groups"], parts):
        out[g] = out.get(g, 0.0) + float(v)
    return dict(sorted(out.items(), key=lambda kv: -abs(kv[1]))), ex["base_logit"]


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def driver_rows(values):
    """Diverging bars: right/terracotta = raises risk, left/teal = lowers it, signed value label."""
    peak = max((abs(v) for v in values.values()), default=1) or 1
    rows = []
    for name, v in values.items():
        width = abs(v) / peak * 48
        cls = "pos" if v > 0 else "neg"
        rows.append(f'<div class="driver" title="{escape(name)}: {v:+.2f} log-odds"><span>{escape(name)}</span>'
                    f'<div class="track"><span class="{cls}" style="width:{width:.1f}%"></span></div>'
                    f'<span class="dval">{v:+.2f}</span></div>')
    return "".join(rows) + ('<div class="fieldtop small muted"><span>← Lower predicted risk</span>'
                            '<span>Higher predicted risk →</span></div>')


def gauge(p, thr):
    pct = round(p * 100)
    a = np.pi * thr                                    # threshold tick on the arc
    x1, y1 = 110 - 78 * np.cos(a), 105 - 78 * np.sin(a)
    x2, y2 = 110 - 102 * np.cos(a), 105 - 102 * np.sin(a)
    color = AMBER if p >= thr else TEAL
    return f"""<svg class="gauge" viewBox="0 0 220 125" role="img" aria-label="High-risk probability {pct}%">
      <path d="M20 105 A90 90 0 0 1 200 105" stroke="#e6eef0" stroke-width="17" fill="none" stroke-linecap="round"/>
      <path d="M20 105 A90 90 0 0 1 200 105" stroke="{color}" stroke-width="17" fill="none" stroke-linecap="round"
            pathLength="100" stroke-dasharray="{max(pct, 0.5)} 100"/>
      <line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#18333e" stroke-width="2"/>
      <text x="110" y="92" text-anchor="middle" font-size="38" font-weight="750" fill="#18333e">{pct}%</text>
    </svg>"""


def risk_tag(p, thr):
    if p >= thr:
        return '<span class="tag warn">▲ Above decision threshold</span>'
    return '<span class="tag">▼ Below decision threshold</span>'


def threshold_slider(key):
    """Threshold lives in session_state['thr'] so it survives page changes."""
    st.slider("Decision threshold", 5, 95, value=int(round(st.session_state.thr * 100)),
              key=key, format="%d%%",
              on_change=lambda: st.session_state.__setitem__("thr", st.session_state[key] / 100),
              help="Probability at or above which a day is flagged HIGH RISK. The default comes from "
                   "training (chosen for ≥ 80 % recall on validation). Lower = fewer missed risky days, "
                   "more false alarms.")


def style_chart(chart, height=250):
    return (chart.properties(height=height, background="transparent")
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor=GRID, domain=False,
                            tickColor=GRID, labelFont="system-ui", titleFont="system-ui",
                            titleFontWeight="normal", labelFontSize=11)
            .configure_legend(labelColor=MUTED, labelFont="system-ui", orient="top", labelFontSize=12,
                              title=None, symbolSize=70)
            .configure_view(stroke=None))


def pm25_chart(d, mark_risk=False, height=250):
    """Line of daily PM2.5 with crosshair + tooltip; optional markers for high-risk-next-day days."""
    tooltip = [alt.Tooltip("day:T", title="Date", format="%d %b %Y"),
               alt.Tooltip("pm25_today:Q", title="PM2.5 (µg/m³)", format=".1f"),
               alt.Tooltip("temperature_c:Q", title="Temperature (°C)", format=".1f"),
               alt.Tooltip("humidity_pct:Q", title="Humidity (%)", format=".0f"),
               alt.Tooltip("wind_kmh:Q", title="Wind (km/h)", format=".1f"),
               alt.Tooltip("risk_label:N", title="Next day")]
    base = alt.Chart(d).encode(
        x=alt.X("day:T", title=None, axis=alt.Axis(format="%d %b", grid=False, tickCount=6)),
        y=alt.Y("pm25_today:Q", title="PM2.5 (µg/m³)", scale=alt.Scale(zero=True),
                axis=alt.Axis(tickCount=5)))
    hover = alt.selection_point(fields=["day"], nearest=True, on="pointerover",
                                empty=False, clear="pointerout")
    line = base.mark_line(color=TEAL, strokeWidth=2)
    # Invisible, generously sized points catch the pointer (nearest date) and carry the tooltip.
    selectors = base.mark_point(size=500, opacity=0).encode(tooltip=tooltip).add_params(hover)
    rule = alt.Chart(d).mark_rule(color="#9bb1b5").encode(x="day:T", tooltip=tooltip).transform_filter(hover)
    dot = base.mark_circle(size=70, color=TEAL, stroke="white", strokeWidth=2, opacity=1).transform_filter(hover)
    layers = [line, rule, dot, selectors]
    if mark_risk:
        layers.insert(1, base.transform_filter(alt.datum[TARGET] == 1).mark_point(
            shape="triangle-up", size=60, filled=True, stroke="white", strokeWidth=1).encode(
            color=alt.Color("risk_label:N", scale=alt.Scale(domain=["High-risk next day"], range=[AMBER]),
                            legend=alt.Legend(symbolType="triangle-up", symbolFillColor=AMBER,
                                              symbolStrokeColor=AMBER))))
    return style_chart(alt.layer(*layers), height)


def daily(df):
    d = (df.groupby("day", as_index=False)
           .agg(pm25_today=("pm25_today", "mean"), temperature_c=("temperature_c", "mean"),
                humidity_pct=("humidity_pct", "mean"), wind_kmh=("wind_kmh", "mean"),
                **{TARGET: (TARGET, "max")}))
    d["risk_label"] = np.where(d[TARGET] == 1, "High-risk next day", "Not high-risk")
    return d


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the same cleaning as training so raw uploaded files can be scored."""
    df = df.copy()
    if "month" not in df.columns and "day" in df.columns:
        df["month"] = pd.to_datetime(df["day"], errors="coerce").dt.month
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing column(s): {', '.join(missing)}")
    df["region"] = df["region"].astype(str).str.strip().str.title()
    for col in NUM + ["month"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.loc[(df["pm25_today"] < 0) | (df["pm25_today"] >= 600), "pm25_today"] = np.nan
    df.loc[~df["humidity_pct"].between(0, 100), "humidity_pct"] = np.nan
    df.loc[df["wind_kmh"] < 0, "wind_kmh"] = np.nan
    return df[FEATURES]


def default_inputs():
    """Latest observed day for South (the highest-risk region), including its month.

    Using the observation's own month (not today's) keeps the default inside the months the
    model was trained on; picking an unseen month (e.g. December) shows an extrapolation warning.
    """
    row = {"pm25_today": 60.0, "temperature_c": 24.0, "humidity_pct": 52.0, "wind_kmh": 10.0,
           "month": date.today().month}
    if history is not None:
        latest = history[history.region == "South"].sort_values("day").iloc[-1]
        medians = history[NUM].median()
        row = {c: float(latest[c] if pd.notna(latest[c]) else medians[c]) for c in NUM}
        row["month"] = int(latest["month"])
    return {**row, "region": "South"}


# =========================================================================== state
model = load_model()
metrics = load_metrics()
history = load_history()
ss = st.session_state
if "page" not in ss and st.query_params.get("page") in PAGES:      # deep link, e.g. ?page=model
    ss.page = st.query_params["page"]
ss.setdefault("thr", float(metrics.get("threshold", 0.5)))
ss.setdefault("inputs", default_inputs())
p_now = predict_proba(ss.inputs)

css = CSS_PATH.read_text(encoding="utf-8") if CSS_PATH.exists() else ""
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

# =========================================================================== sidebar
with st.sidebar:
    html('<div class="brand"><span class="mark">≋</span> AirSense AI</div>'
         '<div class="brand-sub">Air quality intelligence</div><div class="navlabel">WORKSPACE</div>')
    st.radio("Navigation", list(PAGES), format_func=PAGES.get, key="page", label_visibility="collapsed")
    html(f'<div class="asidefoot">PACE group project<br>{escape(metrics.get("model", "Logistic Regression"))}'
         f'<br>Decision threshold {ss.thr:.0%}</div>')

last_day = history.day.max() if history is not None else None
html(f'<div class="topbar"><div class="eyebrow">Environmental decision support</div>'
     f'<div class="pill">● Demo dataset{f" · observations to {last_day:%d %b %Y}" if last_day is not None else ""}'
     f' · not live data</div></div>')
page = ss.get("page", "overview")

# =========================================================================== overview
if page == "overview":
    page_title("Overview / dashboard", "Know the air. Plan ahead.",
               "Monitor environmental conditions and explore tomorrow’s potential air quality risk.")
    with st.container(key="hero"):
        left, right = st.columns([3, 1], vertical_alignment="center")
        with left:
            html('<div class="eyebrow">Predict · Explain · Prepare</div>'
                 '<div class="as-h1">Cleaner decisions start here.</div>'
                 '<p>Turn environmental observations into understandable forecasts, risk explanations '
                 'and informed action.</p>')
            nav_button("Create a risk forecast →", "predict", "hero_cta", primary=True)
        with right:
            html('<svg class="heroart" viewBox="0 0 200 150" fill="none" stroke="#a3e4d7" stroke-width="2">'
                 '<circle cx="115" cy="70" r="54" opacity=".3"/><circle cx="115" cy="70" r="39" opacity=".5"/>'
                 '<path d="M12 58h110q22 0 22-16t-26-13M4 78h153q26 0 26 19t-29 16M20 98h72q21 0 21 17t-25 13" '
                 'stroke-linecap="round"/><circle cx="115" cy="70" r="68" opacity=".15"/></svg>')

    if history is not None:
        latest = history[history.day == last_day]
        pm_latest, wind_latest = latest.pm25_today.mean(), latest.wind_kmh.mean()
        obs = f'<span class="tag neutral">Observed {last_day:%d %b %Y}</span>'
    else:
        pm_latest = wind_latest = float("nan")
        obs = '<span class="tag neutral">No data file</span>'
    html(f"""<div class="grid four">
      <div class="card"><div class="small muted">Latest PM2.5 (mean of regions)</div>
        <div class="metric">{pm_latest:.0f} <span class="unit">µg/m³</span></div>{obs}</div>
      <div class="card"><div class="small muted">Tomorrow · {escape(ss.inputs['region'])} · model probability</div>
        <div class="metric">{p_now:.0%}</div>{risk_tag(p_now, ss.thr)}</div>
      <div class="card"><div class="small muted">Latest wind speed (mean of regions)</div>
        <div class="metric">{wind_latest:.0f} <span class="unit">km/h</span></div>
        <span class="small muted">Weather input</span></div>
      <div class="card"><div class="small muted">Model status</div>
        <div class="metric" style="font-size:23px">Trained</div>
        <span class="small muted">Hold-out ROC-AUC {metrics.get('holdout_auc', float('nan')):.3f} ·
        recall {metrics.get('holdout_recall', float('nan')):.0%}</span></div>
    </div>""")

    c1, c2 = st.columns([1.5, 1], gap="medium")
    with c1, st.container(key="card_trend"):
        html('<div class="as-h2">PM2.5 over time</div>'
             '<p class="small muted">Daily mean across regions · last 30 observed days</p>')
        if history is not None:
            recent = daily(history[history.day > last_day - pd.Timedelta(days=30)])
            st.altair_chart(pm25_chart(recent, height=230), width="stretch")
        nav_button("Explore historical trends", "history", "ov_hist")
    with c2, st.container(key="card_outlook"):
        html(f'<div class="as-h2">Tomorrow’s outlook</div>{risk_tag(p_now, ss.thr)}'
             f'<p class="small muted" style="margin-top:8px">Current forecast for {escape(ss.inputs["region"])}: '
             f'<b>{p_now:.0%}</b> probability of a high-risk day (threshold {ss.thr:.0%}). '
             'Model output, not an official warning.</p>'
             '<div class="rule"></div><div class="as-h3">Understand the forecast</div>'
             '<p class="small muted">Review model contributions before taking decisions.</p>')
        nav_button("View explanation", "explain", "ov_explain")
        html('<div class="rule"></div><div class="as-h3">Prepare for changing conditions</div>'
             '<p class="small muted">Consult official air quality information for real-world action.</p>')
        nav_button("View action center", "alerts", "ov_alerts")

# =========================================================================== forecast
elif page == "predict":
    page_title("Forecast / single observation", "Predict tomorrow’s risk",
               "Enter today’s environmental conditions. The trained Logistic Regression model estimates "
               "the probability that tomorrow is a high-risk day.")
    c1, c2 = st.columns(2, gap="medium")
    with c1, st.container(key="card_inputs"):
        html('<div class="as-h2">Environmental inputs</div>')
        inp = ss.inputs
        with st.form("forecast", border=False):
            region = st.selectbox("Region", REGIONS, index=REGIONS.index(inp["region"]))
            a, b = st.columns(2)
            pm = a.number_input("PM2.5 (µg/m³)", 0.0, 599.0, round(inp["pm25_today"], 1), 0.1, format="%.1f")
            temp = b.number_input("Temperature (°C)", -50.0, 60.0, round(inp["temperature_c"], 1), 0.1, format="%.1f")
            hum = a.number_input("Humidity (%)", 0.0, 100.0, round(inp["humidity_pct"], 1), 0.5, format="%.1f")
            wind = b.number_input("Wind speed (km/h)", 0.0, 150.0, round(inp["wind_kmh"], 1), 0.1, format="%.1f")
            month = st.selectbox("Month", range(1, 13), index=inp["month"] - 1,
                                 format_func=lambda m: MONTHS[m - 1])
            if st.form_submit_button("Generate forecast →", type="primary"):
                ss.inputs = {"pm25_today": pm, "temperature_c": temp, "humidity_pct": hum,
                             "wind_kmh": wind, "region": region, "month": month}
                st.rerun()
        html('<p class="note">Model features: pm25_today, temperature_c, humidity_pct, wind_kmh, '
             'region, month. Missing values are never needed here; in batch files they are filled '
             'with training medians.</p>')
        if history is not None and ss.inputs["month"] not in set(history.month):
            st.caption(f"⚠ No {MONTHS[ss.inputs['month'] - 1]} days in the training data - "
                       "the seasonal effect is extrapolated.")
    with c2, st.container(key="card_gauge"):
        html(f'<div class="center"><div class="as-h2">Next-day risk probability</div>'
             f'<p class="small muted">{escape(ss.inputs["region"])} · {MONTHS[ss.inputs["month"] - 1]} · '
             f'model output</p>{gauge(p_now, ss.thr)}{risk_tag(p_now, ss.thr)}</div><div class="rule"></div>')
        threshold_slider("thr_predict")
        html('<p class="small muted">This probability describes a binary target (high-risk next day '
             'or not), not an AQI value or a measured pollution concentration. The dark tick on the '
             'gauge marks the threshold.</p>')
        b1, b2 = st.columns(2)
        with b1:
            nav_button("Explain forecast", "explain", "pr_explain")
        with b2:
            nav_button("Compare scenarios", "scenario", "pr_scen")

    with st.container(key="card_batch"):
        html('<div class="as-h2">Batch predictions</div><p class="muted">Upload a CSV with columns '
             '<code>pm25_today</code>, <code>temperature_c</code>, <code>humidity_pct</code>, '
             '<code>wind_kmh</code>, <code>region</code> and either <code>month</code> or '
             '<code>day</code> (YYYY-MM-DD). Training cleaning rules are applied.</p>')
        file = st.file_uploader("CSV file", type="csv", label_visibility="collapsed")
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
            proba = model.predict_proba(X)[:, 1]
            out = raw.assign(high_risk_probability=proba.round(4),
                             prediction=np.where(proba >= ss.thr, "High risk", "Not high risk"))
            n_high = int((proba >= ss.thr).sum())
            html(f'<div class="grid three"><div class="card"><div class="small muted">Rows scored</div>'
                 f'<div class="metric">{len(out)}</div></div><div class="card"><div class="small muted">'
                 f'Flagged high risk</div><div class="metric">{n_high} <span class="unit">'
                 f'({n_high / max(len(out), 1):.0%})</span></div></div><div class="card"><div class="small '
                 f'muted">Threshold used</div><div class="metric">{ss.thr:.0%}</div></div></div>')
            st.dataframe(out, width="stretch", hide_index=True)
            st.download_button("⬇ Download predictions", out.to_csv(index=False).encode("utf-8"),
                               "air_quality_predictions.csv", "text/csv")

# =========================================================================== explain
elif page == "explain":
    page_title("Model interpretability", "Why this forecast?",
               "Each bar shows how much a feature pushes this forecast above or below an average "
               "training day, computed directly from the fitted model.")
    c1, c2 = st.columns([1.5, 1], gap="medium")
    ex = explainer()
    with c1, st.container(key="card_local"):
        html('<div class="as-h2">Local feature contributions</div>')
        if ex is None:
            st.info("Training data not found - contributions need Data/air_quality_demo.csv.")
        else:
            parts, base_logit = contributions(ss.inputs)
            inp = ss.inputs
            if history is not None and inp["month"] not in set(history.month):
                st.caption(f"⚠ {MONTHS[inp['month'] - 1]} is not in the training data, so the "
                           "Season bar is an extrapolation of the month trend - treat it with caution.")
            html(f'<p class="small muted">Forecast: {escape(inp["region"])}, {MONTHS[inp["month"] - 1]}, '
                 f'PM2.5 {inp["pm25_today"]:.1f}, {inp["temperature_c"]:.1f} °C, '
                 f'{inp["humidity_pct"]:.0f} % humidity, wind {inp["wind_kmh"]:.1f} km/h · '
                 f'values in log-odds</p>{driver_rows(parts)}<div class="rule"></div>'
                 f'<p class="small muted">Average training day: <b>{sigmoid(base_logit):.0%}</b> → '
                 f'sum of contributions <b>{sum(parts.values()):+.2f}</b> → this forecast '
                 f'<b>{p_now:.0%}</b>. Because the model is a logistic regression, these contributions '
                 'add up exactly to the prediction (no approximation).</p>')
        nav_button("Change the forecast inputs", "predict", "ex_pred")
    with c2, st.container(key="card_guide"):
        html('<div class="as-h2">Interpretation guide</div>'
             '<div class="item"><div class="as-h3">Pollution level</div><p class="muted small">Today’s PM2.5 '
             'is the strongest driver in this model: higher readings raise tomorrow’s predicted risk.</p></div>'
             '<div class="item"><div class="as-h3">Region and season</div><p class="muted small">South has '
             'the highest historical high-risk rate and East the lowest; month captures seasonal shifts.</p></div>'
             '<div class="item"><div class="as-h3">Important limitation</div><p class="muted small">Model '
             'attribution describes associations in the 2025 demo data, not proven environmental causes.</p></div>')
        nav_button("Explore input sensitivity", "scenario", "ex_scen")

    if ex is not None:
        with st.container(key="card_global"):
            coefs = {}
            for n, c in zip(ex["names"], ex["coef"]):
                block, feat = n.split("__", 1)
                if block == "region":
                    label = "Region: " + feat.split("_", 1)[1]
                elif feat == "month":
                    label = "Month (trend)"
                else:  # one bar per model input, never merged
                    label = LABELS.get(feat, feat.replace("_", " "))
                coefs[label] = coefs.get(label, 0.0) + float(c)
            coefs = dict(sorted(coefs.items(), key=lambda kv: -abs(kv[1])))
            html('<div class="as-h2">What the model learned overall</div><p class="small muted">Coefficients '
                 'of the fitted model. Weather and month are standardised, so each value is the change in '
                 f'log-odds per one standard deviation.</p>{driver_rows(coefs)}')

# =========================================================================== scenario
elif page == "scenario":
    page_title("Decision support / what-if", "Scenario lab",
               "Change environmental inputs to see how sensitive the model’s forecast is.")
    base = ss.inputs
    SLIDERS = [("pm25_today", "PM2.5 (µg/m³)", 0.0, 150.0), ("temperature_c", "Temperature (°C)", 0.0, 45.0),
               ("humidity_pct", "Humidity (%)", 0.0, 100.0), ("wind_kmh", "Wind speed (km/h)", 0.0, 40.0)]

    def reset_scenario():
        for k, *_ in SLIDERS:
            lo, hi = next(s[2:] for s in SLIDERS if s[0] == k)
            ss[f"sc_{k}"] = float(np.clip(round(base[k] * 2) / 2, lo, hi))

    c1, c2 = st.columns(2, gap="medium")
    with c1, st.container(key="card_adjust"):
        html(f'<div class="as-h2">Adjust conditions</div><p class="small muted">Starting point: current '
             f'forecast ({escape(base["region"])}, {MONTHS[base["month"] - 1]}). Region and month are held fixed.</p>')
        alt_inputs = dict(base)
        for k, label, lo, hi in SLIDERS:
            if f"sc_{k}" not in ss:
                ss[f"sc_{k}"] = float(np.clip(round(base[k] * 2) / 2, lo, hi))
            alt_inputs[k] = st.slider(label, lo, hi, step=0.5, key=f"sc_{k}", format="%.1f")
        st.button("Reset scenario", on_click=reset_scenario)
    p_alt = predict_proba(alt_inputs)
    delta = round(p_alt * 100) - round(p_now * 100)
    with c2, st.container(key="card_compare"):
        html(f"""<div class="as-h2">Baseline vs. alternative</div>
          <p class="small muted">Both computed by the trained model</p>
          <div class="item"><div class="fieldtop"><span>Baseline</span><strong>{p_now:.0%}</strong></div>
            <div class="bar"><span style="width:{p_now * 100:.1f}%"></span></div></div>
          <div class="item"><div class="fieldtop"><span>Alternative</span><strong>{p_alt:.0%}</strong></div>
            <div class="bar"><span class="alt" style="width:{p_alt * 100:.1f}%"></span></div></div>
          <div class="metric">{delta:+d} pp</div>
          <p class="muted small">Change in predicted probability (percentage points) ·
            alternative is {"above" if p_alt >= ss.thr else "below"} the {ss.thr:.0%} threshold</p>
          <div class="rule"></div><div class="as-h3">How to interpret this</div>
          <p class="muted small">A changed prediction is not evidence that an intervention causes the same
            change in real pollution. Some inputs (weather) cannot be controlled.</p>""")

# =========================================================================== history
elif page == "history":
    page_title("Explore / historical data", "Environmental trends",
               "Investigate how air quality and weather conditions changed over the observed period.")
    if history is None:
        st.info("Data/air_quality_demo.csv not found.")
    else:
        f1, f2, _ = st.columns([1, 1, 2])
        region = f1.selectbox("Region", REGIONS, index=REGIONS.index(ss.inputs["region"]))
        period = f2.selectbox("Period", ["Last 30 days", "Last 90 days", "All observations"], index=1)
        days = {"Last 30 days": 30, "Last 90 days": 90}.get(period)
        sub = history[history.region == region]
        if days:
            sub = sub[sub.day > last_day - pd.Timedelta(days=days)]
        d = daily(sub)
        with st.container(key="card_history"):
            html(f'<div class="as-h2">PM2.5 observations · {region}</div><p class="small muted">'
                 f'{d.day.min():%d %b %Y} – {d.day.max():%d %b %Y} · ▲ marks days followed by a '
                 'high-risk day · hover for details</p>')
            st.altair_chart(pm25_chart(d, mark_risk=True, height=280), width="stretch")
            with st.expander("Show data table"):
                st.dataframe(sub[["day"] + NUM + [TARGET]].sort_values("day", ascending=False),
                             hide_index=True, width="stretch")
            st.download_button("Download CSV", sub.to_csv(index=False).encode("utf-8"),
                               f"air_quality_{region.lower()}.csv", "text/csv")
        html(f"""<div class="grid four">
          <div class="card"><div class="small muted">Mean PM2.5</div><div class="metric">{sub.pm25_today.mean():.1f}</div></div>
          <div class="card"><div class="small muted">Peak PM2.5</div><div class="metric">{sub.pm25_today.max():.1f}</div></div>
          <div class="card"><div class="small muted">Records</div><div class="metric">{len(sub)}</div></div>
          <div class="card"><div class="small muted">Followed by a high-risk day</div>
            <div class="metric">{sub[TARGET].mean():.0%}</div></div></div>""")

# =========================================================================== alerts
elif page == "alerts":
    page_title("Decision support / guidance", "Action center",
               "Translate verified air quality information into audience-specific preparedness guidance.")
    with st.container(key="card_workflow"):
        above = p_now >= ss.thr
        tag = (f'<span class="tag warn">▲ Current forecast {p_now:.0%} ≥ {ss.thr:.0%} threshold · verify before alerting</span>'
               if above else f'<span class="tag">▼ Current forecast {p_now:.0%} below {ss.thr:.0%} threshold · no alert suggested</span>')
        html(f'<div class="as-h2">Alert workflow</div>{tag}<p style="margin-top:10px">Check forecast confidence, '
             'verify with official monitoring and review appropriate guidance before distributing an alert.</p>')
        a, b = st.columns(2)
        audience = a.selectbox("Audience", list(GUIDANCE))
        b.selectbox("Notification channel (concept)", ["Dashboard", "Email (planned)", "SMS (planned)"])
        html(f'<div class="rule"></div><div class="as-h3">Suggested preparation</div><p>{GUIDANCE[audience]}</p>'
             '<p class="small muted">This app does not issue notifications or provide official health warnings.</p>')
    html('<div class="grid" style="grid-template-columns:repeat(2,minmax(0,1fr))">'
         '<div class="card"><div class="as-h2">Alert history</div><p class="muted">No real alerts issued. '
         'Production alerts should include timestamp, location, source and verification status.</p></div>'
         '<div class="card"><div class="as-h2">Official guidance</div><p class="muted">Link to verified local '
         'environmental and health authorities before public deployment.</p></div></div>')

# =========================================================================== model
elif page == "model":
    page_title("Model laboratory / validation", "Model performance",
               "Forecasting reliability, feature engineering and generalisation on unseen later dates.")
    m = metrics
    html("""<div class="card" style="margin-bottom:16px"><div class="as-h2">Previous baseline · random-split evaluation</div>
      <p class="small muted">PyCaret Logistic Regression from the earlier notebook (random 80/20 split, threshold 0.5).
      Not directly comparable with the chronological results below.</p>
      <div class="grid four" style="margin:0">
        <div><div class="small muted">Accuracy</div><div class="metric">83.3%</div></div>
        <div><div class="small muted">Recall</div><div class="metric">67.7%</div></div>
        <div><div class="small muted">ROC-AUC</div><div class="metric">0.888</div></div>
        <div><div class="small muted">F1 score</div><div class="metric">0.724</div></div></div></div>""")
    if not m:
        st.warning("model_metrics.json not found - run `python App/train_model.py`.")
        st.stop()

    html(f"""<div class="grid four">
      <div class="card"><div class="small muted">Hold-out ROC-AUC</div><div class="metric">{m['holdout_auc']:.3f}</div>
        <span class="tag">Chronological test</span></div>
      <div class="card"><div class="small muted">Hold-out recall</div><div class="metric">{m['holdout_recall']:.1%}</div>
        <span class="small muted">{m['holdout_tp']} of {m['holdout_tp'] + m['holdout_fn']} high-risk days caught</span></div>
      <div class="card"><div class="small muted">Hold-out precision</div><div class="metric">{m['holdout_precision']:.1%}</div>
        <span class="small muted">{m['holdout_fp']} false alarms</span></div>
      <div class="card"><div class="small muted">Decision threshold</div><div class="metric">{m['threshold']:.2f}</div>
        <span class="small muted">≥ {m['validation_recall_target']:.0%} recall on validation</span></div></div>""")

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        folds = "".join(
            f'<div class="fold"><b>Fold {i + 1}</b><span class="tr" style="flex:{t}"></span>'
            f'<span class="gap" style="flex:{g}"></span><span class="va" style="flex:{v}"></span>'
            f'<span style="flex:{u}"></span></div>' for i, (t, g, v, u) in enumerate(fold_layout()))
        n_tr, n_te = m["n_rows"], m["n_test_rows"]
        html(f"""<div class="card"><div class="as-h2">Chronological hold-out</div>
          <div class="split"><span style="flex:{n_tr}">Training · {n_tr} rows</span>
            <span style="flex:{n_te}">Test · {n_te}</span></div>
          <div class="fieldtop small muted"><span>Jan 2025</span><span>cutoff {m['cutoff']}</span><span>Nov 2025</span></div>
          <p class="small muted">Split by date with a one-day target gap ({m['n_gap_rows']} rows dropped).
            The test period was used once, after all tuning.</p><div class="rule"></div>
          <div class="as-h2">Expanding-window cross-validation</div>{folds}
          <p class="small muted">Teal: training · amber: validation · dashed: one-day gap · grey: later dates (unused).
            Widths are proportional to the number of dates.</p></div>""")
    with c2:
        views = [("Walk-forward CV (5 folds)", m.get("walk_forward_cv"), "Main estimate"),
                 ("Walk-forward, one day at a time", m.get("walk_forward_leave_one_day_out"), "Supplementary"),
                 ("Standard LOOCV", m.get("loocv"), "Not a forecast"),
                 ("Chronological hold-out", {k[8:]: v for k, v in m.items() if k.startswith("holdout_")
                                             and not isinstance(v, dict)}, "Final test")]
        rows = "".join(
            f'<tr><td>{name}<br><span class="small muted">{note}</span></td>'
            f'<td class="n">{s["tp"] + s["tn"] + s["fp"] + s["fn"]}</td><td class="n">{s["recall"]:.1%}</td>'
            f'<td class="n">{s["precision"]:.1%}</td><td class="n">{s["auc"]:.3f}</td>'
            f'<td class="n">{s["average_precision"]:.3f}</td></tr>'
            for name, s, note in views if s)
        html(f"""<div class="card"><div class="as-h2">Validation summary</div>
          <p class="small muted">All at threshold {m['threshold']:.2f}. LOOCV may train on future rows, so it is
            shown for comparison only.</p>
          <table class="as-table"><thead><tr><th>Validation</th><th>Rows</th><th>Recall</th><th>Precision</th>
            <th>ROC-AUC</th><th>Avg prec.</th></tr></thead><tbody>{rows}</tbody></table>
          <div class="rule"></div><div class="as-h3">Hold-out confusion matrix</div>
          <table class="as-table"><thead><tr><th></th><th>Predicted not high-risk</th><th>Predicted high-risk</th></tr></thead>
            <tbody><tr><td>Actually not high-risk</td><td class="n">{m['holdout_tn']} (TN)</td><td class="n">{m['holdout_fp']} (FP)</td></tr>
            <tr><td>Actually high-risk</td><td class="n">{m['holdout_fn']} (FN)</td><td class="n">{m['holdout_tp']} (TP)</td></tr></tbody></table></div>""")

    c3, c4 = st.columns(2, gap="medium")
    cand = m.get("candidates", {})
    winner = "engineered" if "engineered" in m.get("model", "") else "baseline"
    with c3:
        html("""<div class="card"><div class="as-h2">Feature engineering</div>
          <div class="step"><span class="num">1</span><div><div class="as-h3">Original inputs</div>
            <div class="small muted">PM2.5, temperature, humidity, wind, region and month; sentinel values
            (PM2.5 = 600, humidity = 145 %) set to missing and median-imputed inside the pipeline</div></div></div>
          <div class="step"><span class="num">2</span><div><div class="as-h3">Polynomial terms and interactions</div>
            <div class="small muted">Squared terms and pairwise weather interactions (engineered candidate)</div></div></div>
          <div class="step"><span class="num">3</span><div><div class="as-h3">Seasonality and region encoding</div>
            <div class="small muted">Periodic month spline (engineered) or scaled month (baseline); one-hot region</div></div></div>
          <div class="step"><span class="num">4</span><div><div class="as-h3">Regularised model fitting</div>
            <div class="small muted">Grid search over C and class weight on the temporal folds, ranked by average precision</div></div></div>
          </div>""")
    with c4:
        def cell(name, key, fmt):
            v = cand.get(name, {}).get(key)
            return "—" if v is None else fmt(v)
        params = lambda name: cand.get(name, {}).get("best_params", {})
        rows = [("CV average precision", "cv_ap", lambda v: f"{v:.3f}"),
                ("CV ROC-AUC (mean)", "cv_auc_mean", lambda v: f"{v:.3f}"),
                ("CV ROC-AUC (std)", "cv_auc_std", lambda v: f"± {v:.3f}")]
        body = "".join(f'<tr><td>{label}</td><td class="n">{cell("baseline", k, f)}</td>'
                       f'<td class="n">{cell("engineered", k, f)}</td></tr>' for label, k, f in rows)
        body += (f'<tr><td>Best C</td><td class="n">{params("baseline").get("model__C", "—")}</td>'
                 f'<td class="n">{params("engineered").get("model__C", "—")}</td></tr>'
                 f'<tr><td>Class weight</td><td>{params("baseline").get("model__class_weight") or "none"}</td>'
                 f'<td>{params("engineered").get("model__class_weight") or "none"}</td></tr>')
        sel = '<span class="tag">selected</span>'
        html(f"""<div class="card"><div class="as-h2">Baseline vs. engineered</div>
          <p class="small muted">Same temporal folds for both candidates. Only the selected model is evaluated
            on the hold-out period.</p>
          <table class="as-table"><thead><tr><th>Metric</th><th>Baseline {sel if winner == 'baseline' else ''}</th>
            <th>Engineered {sel if winner == 'engineered' else ''}</th></tr></thead><tbody>{body}</tbody></table>
          <p class="small muted" style="margin-top:10px">The engineered features did not improve validation scores
            on this dataset, so the simpler baseline is deployed.</p></div>"""
             if winner == "baseline" else
             f"""<div class="card"><div class="as-h2">Baseline vs. engineered</div>
          <table class="as-table"><thead><tr><th>Metric</th><th>Baseline</th><th>Engineered {sel}</th></tr></thead>
          <tbody>{body}</tbody></table></div>""")

html('<div class="as-footer">AirSense AI · PACE group project · Forecasts come from the trained Logistic '
     'Regression model on the 2025 demo dataset. Not an official air-quality warning service.</div>')
