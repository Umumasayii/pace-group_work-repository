"""
AirSense AI - air-quality decision support (Streamlit app).

Uses the PyCaret pipeline (median imputation -> one-hot region -> scaling ->
Logistic Regression) exported by air_quality.train to estimate the probability
that TOMORROW will be a high-risk air-quality day.

Pages: Overview · Risk forecast · Explainable AI · Scenario lab ·
Historical trends · Action center · Model performance.

Run from the repository root (after `pip install -r requirements.txt`):
    streamlit run src/air_quality/app.py
"""
import json
import sys
from pathlib import Path

# Make `air_quality` importable even when the package is not pip-installed
# (e.g. a host that runs the script without `pip install -e .`).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import altair as alt  # noqa: E402
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from air_quality.config import METRICS_PATH, MODEL_PATH, RAW_DATA_PATH  # noqa: E402
from air_quality.preprocessing import FEATURES, TARGET, clean_features  # noqa: E402

st.set_page_config(page_title="AirSense AI", page_icon="🌬️", layout="wide")

# --------------------------------------------------------------------------- constants
PAGES = {
    "overview": "▦  Overview",
    "predict": "◎  Risk forecast",
    "explain": "≋  Explainable AI",
    "scenario": "☷  Scenario lab",
    "history": "⌁  Historical trends",
    "alerts": "◇  Action center",
    "model": "▤  Model performance",
}
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
DEFAULT_REGIONS = ["East", "North", "South"]
DEFAULT_INPUTS = {"pm25_today": 42.0, "temperature_c": 25.0, "humidity_pct": 68.0,
                  "wind_kmh": 8.0, "region": "East", "month": 12}
FEATURE_LABELS = {"pm25_today": "PM2.5 today", "temperature_c": "Temperature",
                  "humidity_pct": "Humidity", "wind_kmh": "Wind speed",
                  "month": "Month (seasonality)", "region": "Region"}
TEAL, AMBER, RED, INK, MUTED, LINE = "#087e80", "#db9b48", "#c36952", "#18333e", "#617782", "#dce7e9"
GUIDANCE = {
    "General public": "Review official air quality advisories and consider adjusting outdoor activities when advised.",
    "Schools": "Review official guidance before scheduling outdoor sports or prolonged outdoor activities.",
    "Environmental authorities": "Verify monitoring data, review possible pollution hotspots and coordinate public communication.",
    "Health institutions": "Review verified environmental advisories and relevant preparedness procedures.",
}

# --------------------------------------------------------------------------- styling
CSS = """
<style>
:root{--navy:#102e3b;--teal:#087e80;--ink:#18333e;--muted:#617782;--line:#dce7e9;--bg:#f3f7f8}
.block-container{padding-top:2rem;max-width:1500px}
h1{font-size:2rem!important;letter-spacing:-1px;color:var(--ink)}
h2,h3{color:var(--ink);letter-spacing:-.4px}
[data-testid="stSidebar"]{background:var(--navy)}
[data-testid="stSidebar"] *{color:#c8dadd}
[data-testid="stSidebar"] [role="radiogroup"] label{padding:10px 10px;border-radius:8px;margin:2px 0;width:100%}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{background:#22515c}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:#22515c;box-shadow:inset 3px 0 #60d6c1}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p{color:#fff;font-weight:600}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child,
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child{display:none}
[class*="st-key-card_"]{background:#fff;border-radius:14px!important;border-color:var(--line)!important;padding:18px 20px!important}
.brand{font-size:24px;font-weight:800;letter-spacing:-1px;display:flex;align-items:center;gap:10px;color:#fff!important}
.brand .mark{font-size:24px;background:#1a595f;border-radius:13px;width:42px;text-align:center}
.sub{font-size:12px;color:#a5c8cd!important;margin:4px 0 22px}
.navlabel{font-size:10px;letter-spacing:2px;color:#9bb9bf!important}
.asidefoot{border-top:1px solid #31525d;padding-top:14px;font-size:12px;color:#b7cfd3!important;margin-top:24px}
.topbar{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid var(--line);padding-bottom:12px;margin-bottom:18px}
.eyebrow{font-size:11px;letter-spacing:1.7px;font-weight:750;color:var(--teal);text-transform:uppercase}
.pill{font-size:12px;border:1px solid #d4ddd6;background:#fff;color:#526a66;border-radius:30px;padding:6px 12px}
.hero{background:#164a53;color:#fff;border-radius:18px;padding:28px 30px;display:flex;align-items:center;justify-content:space-between;gap:20px;margin:8px 0 6px}
.hero h2{color:#fff;font-size:30px;margin:6px 0}
.hero p{color:#c4e0e2;max-width:560px;margin:0}
.hero .eyebrow{color:#a3e4d7}
.hero svg{width:170px;min-width:110px;opacity:.85}
.card{background:#fff;border:1px solid var(--line);border-radius:14px;padding:18px 20px;height:100%}
.card .lbl{font-size:12px;color:var(--muted)}
.card .metric{font-size:30px;font-weight:760;letter-spacing:-1px;margin:6px 0 4px;color:var(--ink)}
.card .metric small{font-size:13px;font-weight:500;color:var(--muted)}
.tag{display:inline-block;padding:3px 9px;border-radius:6px;font-size:12px;font-weight:650;background:#e7f2ef;color:#276d5a}
.tag.warn{background:#fff0de;color:#995014}
.tag.danger{background:#fce7e4;color:#a33b31}
.muted{color:var(--muted)}
.small{font-size:12.5px}
.gauge{width:240px;max-width:100%;display:block;margin:0 auto}
.center{text-align:center}
.split{display:flex;height:34px;gap:4px;margin:12px 0 6px}
.split span{border-radius:5px;background:#128584;color:#fff;display:grid;place-items:center;font-size:12px}
.split span:last-child{background:#d8e6eb;color:#335965}
.fold{display:flex;gap:4px;margin:7px 0;align-items:center}
.fold b{width:52px;font-size:11px;color:var(--muted)}
.fold span{height:15px;flex:1;background:#e8eff1;border-radius:3px}
.fold .tr{background:#128584}.fold .va{background:#e5b55b}.fold .gap{background:#e8eff1;border:1px dashed #9eb0b5}
.step{display:flex;gap:12px;align-items:flex-start;padding:10px 0;border-bottom:1px solid var(--line)}
.step:last-child{border-bottom:0}
.num{background:#e8f4f1;color:var(--teal);width:30px;height:30px;border-radius:9px;display:grid;place-items:center;font-weight:700;flex:none}
.bar{height:9px;background:#e9eff1;border-radius:5px;overflow:hidden;margin:6px 0 14px}
.bar span{display:block;height:100%;border-radius:5px}
.footer{margin-top:28px;border-top:1px solid var(--line);padding-top:12px;font-size:11px;color:var(--muted)}
@media(max-width:900px){.hero svg{display:none}}
</style>
"""
HERO_ART = """<svg viewBox="0 0 200 150" fill="none" stroke="#a3e4d7" stroke-width="2"><circle cx="115" cy="70" r="54" opacity=".3"/><circle cx="115" cy="70" r="39" opacity=".5"/><path d="M12 58h110q22 0 22-16t-26-13M4 78h153q26 0 26 19t-29 16M20 98h72q21 0 21 17t-25 13" stroke-linecap="round"/><circle cx="115" cy="70" r="68" opacity=".15"/></svg>"""


# --------------------------------------------------------------------------- data + model
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics() -> dict:
    return json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}


@st.cache_data
def load_history() -> pd.DataFrame:
    """Cleaned historical readings with their date, or an empty frame if the data is not shipped."""
    if not RAW_DATA_PATH.exists():
        return pd.DataFrame()
    raw = pd.read_csv(RAW_DATA_PATH).drop_duplicates().reset_index(drop=True)
    df = clean_features(raw)
    df["day"] = pd.to_datetime(raw["day"], errors="coerce")
    df[TARGET] = raw[TARGET]
    return df.dropna(subset=["day"]).sort_values("day")


def predict_proba(model, rows: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(rows[FEATURES])[:, 1]


def proba_of(model, inputs: dict) -> float:
    return float(predict_proba(model, pd.DataFrame([inputs]))[0])


def contributions(model, inputs: dict) -> pd.DataFrame:
    """Exact log-odds contributions of each input for the Logistic Regression pipeline.

    contribution = coefficient x standardised value, i.e. the effect of the input
    relative to an average training day. Region one-hot columns are grouped.
    """
    X = pd.DataFrame([inputs])[FEATURES]
    Xt = model[:-1].transform(X)
    coef = model.steps[-1][1].coef_[0]
    raw = pd.Series(Xt.iloc[0].to_numpy() * coef, index=Xt.columns)
    grouped = raw.groupby(lambda c: "region" if c.startswith("region_") else c).sum()
    out = grouped.rename(index=FEATURE_LABELS).rename("contribution").reset_index()
    out.columns = ["feature", "contribution"]
    out["direction"] = np.where(out["contribution"] >= 0, "Raises risk", "Lowers risk")
    return out.reindex(out["contribution"].abs().sort_values(ascending=False).index)


# --------------------------------------------------------------------------- state
def init_state(regions: list[str]) -> None:
    ss = st.session_state
    ss.setdefault("page", "overview")
    ss.setdefault("threshold", 0.50)
    defaults = dict(DEFAULT_INPUTS, region=DEFAULT_INPUTS["region"] if DEFAULT_INPUTS["region"] in regions else regions[0])
    ss.setdefault("inputs", defaults)
    ss.setdefault("baseline", dict(ss.inputs))


def go(page: str) -> None:
    st.session_state.page = page


def nav_button(label: str, page: str, key: str, primary: bool = False) -> None:
    st.button(label, key=key, on_click=go, args=(page,), type="primary" if primary else "secondary")


# --------------------------------------------------------------------------- small UI helpers
def panel():
    """A white, rounded card container (styled through its `st-key-card_*` CSS class)."""
    st.session_state["_panels"] = st.session_state.get("_panels", 0) + 1
    return st.container(border=True, key=f"card_{st.session_state._panels}")


def html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def card(label: str, value: str, foot: str = "") -> str:
    return f'<div class="card"><div class="lbl">{label}</div><div class="metric">{value}</div>{foot}</div>'


def risk_tag(p: float, thr: float) -> str:
    if p >= thr:
        return '<span class="tag danger">Above decision threshold</span>'
    if p >= thr * 0.75:
        return '<span class="tag warn">Close to threshold</span>'
    return '<span class="tag">Below decision threshold</span>'


def gauge(p: float) -> str:
    pct = round(p * 100)
    color = RED if p >= st.session_state.threshold else TEAL
    return (f'<svg class="gauge" viewBox="0 0 220 125">'
            f'<path d="M20 105 A90 90 0 0 1 200 105" stroke="#e6eef0" stroke-width="17" fill="none" stroke-linecap="round"/>'
            f'<path d="M20 105 A90 90 0 0 1 200 105" stroke="{color}" stroke-width="17" fill="none" stroke-linecap="round" '
            f'pathLength="100" stroke-dasharray="{max(pct, 0.5)} 100"/>'
            f'<text x="110" y="92" text-anchor="middle" font-size="38" font-weight="750" fill="{INK}">{pct}%</text></svg>')


def header(eyebrow: str, title: str, intro: str) -> None:
    html(f'<div class="eyebrow">{eyebrow}</div>')
    st.title(title)
    html(f'<p class="muted">{intro}</p>')


def trend_chart(df: pd.DataFrame, height: int = 260) -> alt.Chart:
    base = alt.Chart(df).encode(
        x=alt.X("day:T", title=None, axis=alt.Axis(format="%d %b", grid=False, tickCount=8, labelAngle=0)),
        y=alt.Y("pm25_today:Q", title="PM2.5 (µg/m³)", scale=alt.Scale(zero=True)),
        tooltip=[alt.Tooltip("day:T", format="%Y-%m-%d"), alt.Tooltip("pm25_today:Q", title="PM2.5", format=".1f")],
    )
    area = base.mark_area(color=TEAL, opacity=0.12)
    line = base.mark_line(color=TEAL, strokeWidth=2.5, point=alt.OverlayMarkDef(color=TEAL, size=40, filled=True))
    return (area + line).properties(height=height).configure_view(strokeWidth=0).configure_axis(
        labelColor=MUTED, titleColor=MUTED, gridColor=LINE, domainColor=LINE)


# --------------------------------------------------------------------------- pages
def page_overview(model, metrics, history) -> None:
    ss = st.session_state
    p = proba_of(model, ss.inputs)
    header("Overview / dashboard", "Know the air. Plan ahead.",
           "Monitor environmental conditions and explore tomorrow’s potential air quality risk.")
    html(f'<div class="hero"><div><div class="eyebrow">Predict · Explain · Prepare</div>'
         f'<h2>Cleaner decisions start here.</h2><p>Turn environmental observations into understandable '
         f'forecasts, risk explanations and informed action.</p></div>{HERO_ART}</div>')
    nav_button("Create a risk forecast →", "predict", "hero_go", primary=True)

    i = ss.inputs
    auc = metrics.get("holdout_auc")
    cols = st.columns(4)
    cols[0].markdown(card("PM2.5 today", f'{i["pm25_today"]:.0f} <small>µg/m³</small>',
                          f'<span class="tag">{i["region"]} · current input</span>'), unsafe_allow_html=True)
    cols[1].markdown(card("Tomorrow · high-risk probability", f"{p:.0%}", risk_tag(p, ss.threshold)),
                     unsafe_allow_html=True)
    cols[2].markdown(card("Wind speed", f'{i["wind_kmh"]:.0f} <small>km/h</small>',
                          '<span class="small muted">Weather input</span>'), unsafe_allow_html=True)
    cols[3].markdown(card("Model status", '<span style="font-size:23px">Live</span>',
                          f'<span class="small muted">{metrics.get("model", "Logistic Regression")}'
                          f'{f" · AUC {auc:.3f}" if auc else ""}</span>'), unsafe_allow_html=True)

    left, right = st.columns([1.5, 1], gap="medium")
    with left, panel():
        st.subheader("PM2.5 over time")
        if history.empty:
            st.info("Historical data is not available in this deployment.")
        else:
            last = history[history["region"] == i["region"]].dropna(subset=["pm25_today"]).tail(7)
            html(f'<p class="small muted">Last seven recorded days · {i["region"]} region</p>')
            st.altair_chart(trend_chart(last, 230), width="stretch")
        nav_button("Explore historical trends", "history", "ov_hist")
    with right, panel():
        st.subheader("Tomorrow’s outlook")
        html(f'{risk_tag(p, ss.threshold)} <span class="small muted">Model estimate · not an official warning</span>')
        st.markdown("**Understand the forecast**")
        html('<p class="small muted">Review which inputs pushed the prediction up or down before taking decisions.</p>')
        nav_button("View explanation", "explain", "ov_explain")
        st.divider()
        st.markdown("**Prepare for changing conditions**")
        html('<p class="small muted">Consult official air quality information for real-world action.</p>')
        nav_button("View action center", "alerts", "ov_alerts")


def page_predict(model, regions) -> None:
    ss = st.session_state
    header("Forecast / single observation", "Predict tomorrow’s risk",
           "Enter today’s environmental conditions. The trained classifier estimates the probability "
           "that tomorrow will be a high-risk air-quality day.")
    # Pre-fill form widgets from the last forecast when the page is (re)opened.
    i = ss.inputs
    for key, val in {"f_region": i["region"], "f_pm": i["pm25_today"], "f_temp": i["temperature_c"],
                     "f_hum": i["humidity_pct"], "f_wind": i["wind_kmh"], "f_month": MONTHS[i["month"] - 1]}.items():
        ss.setdefault(key, val)

    left, right = st.columns(2, gap="medium")
    with left, panel():
        st.subheader("Environmental inputs")
        with st.form("forecast_form", border=False):
            st.selectbox("Region", regions, key="f_region")
            a, b = st.columns(2)
            a.number_input("PM2.5 (µg/m³)", 0.0, 599.0, step=0.5, key="f_pm")
            b.number_input("Temperature (°C)", -50.0, 60.0, step=0.5, key="f_temp")
            a.number_input("Humidity (%)", 0.0, 100.0, step=0.5, key="f_hum")
            b.number_input("Wind speed (km/h)", 0.0, 150.0, step=0.5, key="f_wind")
            st.selectbox("Month", MONTHS, key="f_month")
            submitted = st.form_submit_button("Generate forecast →", type="primary", key="predict_btn")
        html('<p class="small muted">Model features: pm25_today, temperature_c, humidity_pct, wind_kmh, '
             'region, month. Missing values are imputed with training medians.</p>')
    if submitted:
        ss.inputs = {"pm25_today": ss.f_pm, "temperature_c": ss.f_temp, "humidity_pct": ss.f_hum,
                     "wind_kmh": ss.f_wind, "region": ss.f_region, "month": MONTHS.index(ss.f_month) + 1}
        ss.baseline = dict(ss.inputs)
        for k in ("s_pm", "s_temp", "s_hum", "s_wind"):   # scenario lab restarts from the new forecast
            ss.pop(k, None)

    p = proba_of(model, ss.inputs)
    with right, panel():
        st.subheader("Next-day risk probability")
        html('<p class="small muted center">Logistic Regression · PyCaret pipeline</p>')
        html(gauge(p))
        verdict = "HIGH RISK tomorrow" if p >= ss.threshold else "Not high risk tomorrow"
        html(f'<div class="center">{risk_tag(p, ss.threshold)}<p><b>{verdict}</b> · '
             f'probability {p:.1%}</p></div>')
        st.divider()
        ss.setdefault("thr_w", int(round(ss.threshold * 100)))
        st.slider("Decision threshold (%)", 5, 95, step=5, key="thr_w",
                  help="Probability at or above which a day is flagged as high risk. Lower it to catch more "
                       "risky days (higher recall, more false alarms).")
        ss.threshold = ss.thr_w / 100
        html('<p class="small muted">This probability describes a binary target (high-risk day or not), '
             'not an AQI value or a measured pollution concentration.</p>')
        c1, c2 = st.columns(2)
        with c1:
            nav_button("Explain forecast", "explain", "pr_explain")
        with c2:
            nav_button("Compare scenarios", "scenario", "pr_scen")

    with panel():
        st.subheader("Batch predictions")
        html('<p class="muted">Upload a CSV with columns <code>pm25_today</code>, <code>temperature_c</code>, '
             '<code>humidity_pct</code>, <code>wind_kmh</code>, <code>region</code> and either <code>month</code> '
             'or <code>day</code> (YYYY-MM-DD). The same cleaning as training is applied.</p>')
        file = st.file_uploader("CSV file", type="csv")
        if file is not None:
            raw = pd.read_csv(file)
            try:
                X = clean_features(raw)
            except ValueError as e:
                st.error(str(e))
                return
            unknown = sorted(set(X["region"].dropna()) - set(regions))
            if unknown:
                st.warning(f"Unknown region(s) {unknown} - predicted without a region effect.")
            proba = predict_proba(model, X)
            out = raw.assign(high_risk_probability=proba.round(4),
                             prediction=np.where(proba >= ss.threshold, "High risk", "Not high risk"))
            n_high = int((out["prediction"] == "High risk").sum())
            c1, c2 = st.columns(2)
            c1.metric("Rows scored", len(out))
            c2.metric("Flagged high risk", f"{n_high} ({n_high / len(out):.0%})")
            st.dataframe(out, width="stretch", hide_index=True)
            st.download_button("⬇️ Download predictions", out.to_csv(index=False).encode("utf-8"),
                               "air_quality_predictions.csv", "text/csv")


def page_explain(model) -> None:
    ss = st.session_state
    p = proba_of(model, ss.inputs)
    header("Model interpretability", "Why this forecast?",
           "Each bar shows how much an input moved the current prediction compared with an average training day.")
    left, right = st.columns([1.5, 1], gap="medium")
    with left, panel():
        st.subheader("Local feature contributions")
        i = ss.inputs
        html(f'<p class="small muted">Current forecast: <b>{p:.0%}</b> · PM2.5 {i["pm25_today"]:g}, '
             f'{i["temperature_c"]:g} °C, {i["humidity_pct"]:g} % humidity, wind {i["wind_kmh"]:g} km/h, '
             f'{i["region"]}, {MONTHS[i["month"] - 1]}</p>')
        contrib = contributions(model, ss.inputs)
        chart = alt.Chart(contrib).mark_bar(cornerRadius=3).encode(
            x=alt.X("contribution:Q", title="← Lower predicted risk     ·     Higher predicted risk → (log-odds)"),
            y=alt.Y("feature:N", sort=None, title=None),
            color=alt.Color("direction:N", scale=alt.Scale(domain=["Raises risk", "Lowers risk"], range=[RED, TEAL]),
                            legend=None),
            tooltip=["feature", alt.Tooltip("contribution:Q", format="+.3f"), "direction"],
        ).properties(height=260)
        rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#9bb1b5").encode(x="x:Q")
        st.altair_chart((chart + rule).configure_view(strokeWidth=0).configure_axis(
            labelColor=INK, titleColor=MUTED, gridColor=LINE, domainColor=LINE), width="stretch")
        html('<p class="small muted">Computed exactly from the fitted pipeline: coefficient × standardised input '
             '(region one-hot terms grouped). Positive values push tomorrow’s risk up.</p>')
    with right, panel():
        st.subheader("Interpretation guide")
        st.markdown("**Pollution level**")
        html('<p class="small muted">Today’s particulate concentration is the strongest driver of next-day risk.</p>')
        st.markdown("**Weather and season**")
        html('<p class="small muted">Temperature, humidity, wind and month shift the risk up or down around the '
             'pollution signal.</p>')
        st.markdown("**Important limitation**")
        html('<p class="small muted">Model attribution describes associations, not proven environmental causes.</p>')
        nav_button("Explore input sensitivity", "scenario", "ex_scen")


SCENARIO_FIELDS = [  # key, label, feature, min, max
    ("s_pm", "PM2.5 (µg/m³)", "pm25_today", 0.0, 200.0),
    ("s_temp", "Temperature (°C)", "temperature_c", -10.0, 45.0),
    ("s_hum", "Humidity (%)", "humidity_pct", 0.0, 100.0),
    ("s_wind", "Wind speed (km/h)", "wind_kmh", 0.0, 40.0),
]


def reset_scenario() -> None:
    for key, _, feat, lo, hi in SCENARIO_FIELDS:
        st.session_state[key] = float(np.clip(st.session_state.baseline[feat], lo, hi))


def page_scenario(model) -> None:
    ss = st.session_state
    header("Decision support / what-if", "Scenario lab",
           "Change environmental inputs to explore how sensitive the forecast is.")
    for key, _, feat, lo, hi in SCENARIO_FIELDS:
        ss.setdefault(key, float(np.clip(ss.baseline[feat], lo, hi)))

    left, right = st.columns(2, gap="medium")
    with left, panel():
        st.subheader("Adjust conditions")
        for key, label, _, lo, hi in SCENARIO_FIELDS:
            st.slider(label, lo, hi, step=0.5, key=key)
        st.button("Reset scenario", on_click=reset_scenario)

    alt_inputs = dict(ss.baseline, **{feat: ss[key] for key, _, feat, _, _ in SCENARIO_FIELDS})
    b, a = proba_of(model, ss.baseline), proba_of(model, alt_inputs)
    delta = round((a - b) * 100)
    with right, panel():
        st.subheader("Baseline vs. alternative")
        html(f'<p class="small muted">Baseline = your last forecast ({ss.baseline["region"]}, '
             f'{MONTHS[ss.baseline["month"] - 1]})</p>')
        html(f'<div style="display:flex;justify-content:space-between"><span>Baseline</span><b>{b:.0%}</b></div>'
             f'<div class="bar"><span style="width:{b * 100:.1f}%;background:#0b8a87"></span></div>'
             f'<div style="display:flex;justify-content:space-between"><span>Alternative</span><b>{a:.0%}</b></div>'
             f'<div class="bar"><span style="width:{a * 100:.1f}%;background:{AMBER}"></span></div>'
             f'<div class="card" style="border:0;padding:0"><div class="metric">{delta:+d} pp</div></div>'
             f'<p class="small muted">Change in predicted probability (percentage points)</p>')
        st.divider()
        st.markdown("**How to interpret this**")
        html('<p class="small muted">A changed prediction is not evidence that an intervention causes the same '
             'change in real pollution. Some inputs (weather) cannot be controlled.</p>')


def page_history(history, regions) -> None:
    header("Explore / historical data", "Environmental trends",
           "Investigate how air quality and weather conditions changed over time in the project dataset.")
    if history.empty:
        st.info("Historical data (`src/data/raw/air_quality_demo.csv`) is not available in this deployment.")
        return
    with panel():
        c1, c2, c3 = st.columns([2, 1, 1])
        c1.subheader("PM2.5 observations")
        region = c2.selectbox("Region", regions, key="h_region")
        window = c3.selectbox("Period", ["Last 7 days", "Last 30 days", "Last 90 days", "All"], index=1, key="h_win")
        df = history[history["region"] == region].dropna(subset=["pm25_today"])
        n = {"Last 7 days": 7, "Last 30 days": 30, "Last 90 days": 90}.get(window)
        if n:
            df = df[df["day"] > df["day"].max() - pd.Timedelta(days=n)]
        st.altair_chart(trend_chart(df, 300), width="stretch")
        export = df[["day", "region", "pm25_today", "temperature_c", "humidity_pct", "wind_kmh", TARGET]]
        st.download_button("Download this data (CSV)", export.to_csv(index=False).encode("utf-8"),
                           f"pm25_{region.lower()}.csv", "text/csv")
    cols = st.columns(4)
    hr = df[TARGET].mean() if len(df) else float("nan")
    cols[0].markdown(card("Mean PM2.5", f'{df["pm25_today"].mean():.1f} <small>µg/m³</small>'), unsafe_allow_html=True)
    cols[1].markdown(card("Peak PM2.5", f'{df["pm25_today"].max():.1f} <small>µg/m³</small>'), unsafe_allow_html=True)
    cols[2].markdown(card("Records", f"{len(df)}"), unsafe_allow_html=True)
    cols[3].markdown(card("Followed by a high-risk day", f"{hr:.0%}"), unsafe_allow_html=True)


def page_alerts(model) -> None:
    ss = st.session_state
    p = proba_of(model, ss.inputs)
    header("Decision support / guidance", "Action center",
           "Translate verified air quality information into audience-specific preparedness guidance.")
    with panel():
        st.subheader("Alert workflow")
        status = ('<span class="tag danger">Forecast above threshold · verify before alerting</span>'
                  if p >= ss.threshold else '<span class="tag">No alert suggested</span>')
        html(f'{status} <span class="small muted">Current forecast {p:.0%} · threshold {ss.threshold:.0%}</span>')
        html('<p>Check forecast confidence, verify with official monitoring and review appropriate guidance '
             'before distributing an alert.</p>')
        c1, c2 = st.columns(2)
        audience = c1.selectbox("Audience", list(GUIDANCE), key="a_aud")
        c2.selectbox("Notification channel (concept)", ["Dashboard", "Email (planned)", "SMS (planned)"], key="a_ch")
        st.divider()
        st.markdown("**Suggested preparation**")
        st.write(GUIDANCE[audience])
        html('<p class="small muted">This app does not issue notifications or provide official health warnings.</p>')
    c1, c2 = st.columns(2, gap="medium")
    with c1, panel():
        st.subheader("Alert history")
        html('<p class="muted">No real alerts issued. Production alerts should include timestamp, location, '
             'source and verification status.</p>')
    with c2, panel():
        st.subheader("Official guidance")
        html('<p class="muted">Link to verified local environmental and health authorities before public '
             'deployment.</p>')


def page_model(model, metrics) -> None:
    header("Model laboratory / validation", "Model performance",
           "Assess forecasting reliability, preprocessing and generalisation.")
    with panel():
        st.subheader(f'{metrics.get("model", "Logistic Regression")} · current evaluation')
        if metrics:
            html(f'<p class="small muted">Stratified random 80/20 split and 5-fold CV · trained on '
                 f'{metrics["n_rows"]} days, {metrics["positive_rate"]:.0%} high-risk. Final model refit on all data.</p>')
            cols = st.columns(5)
            cols[0].metric("Accuracy", f'{metrics["holdout_accuracy"]:.2%}')
            cols[1].metric("Recall", f'{metrics["holdout_recall"]:.2%}')
            cols[2].metric("F1 score", f'{metrics["holdout_f1"]:.2%}')
            cols[3].metric("Hold-out ROC-AUC", f'{metrics["holdout_auc"]:.4f}')
            cols[4].metric("CV ROC-AUC", f'{metrics["cv_auc_mean"]:.3f}', help=f'± {metrics["cv_auc_std"]:.3f}')
        else:
            st.info("`model_metrics.json` not found - run `python -m air_quality.train`.")

    c1, c2 = st.columns(2, gap="medium")
    with c1, panel():
        st.subheader("Chronological hold-out · planned")
        html('<div class="split"><span style="flex:8">Training · ~80%</span><span style="flex:2">Test · ~20%</span></div>'
             '<div style="display:flex;justify-content:space-between" class="small muted"><span>Earlier dates</span>'
             '<span>Later dates</span></div><p class="small muted">Split by date with a one-day target gap, so the '
             'final test reflects real forecasting.</p>')
        st.markdown("**Expanding-window cross-validation**")
        folds = "".join(
            '<div class="fold"><b>Fold ' + str(f + 1) + '</b>' + "".join(
                f'<span class="{"tr" if j < 3 + f else "gap" if j == 3 + f else "va" if j < 6 + f else ""}"></span>'
                for j in range(12)) + "</div>" for f in range(5))
        html(folds + '<p class="small muted">Teal: training · amber: validation · dashed: gap · grey: unused.</p>')
    with c2, panel():
        st.subheader("Model coefficients")
        Xcols = model[:-1].transform(pd.DataFrame([DEFAULT_INPUTS])[FEATURES]).columns
        coef = pd.DataFrame({"term": Xcols, "coefficient": model.steps[-1][1].coef_[0]})
        coef = coef.reindex(coef["coefficient"].abs().sort_values(ascending=False).index)
        st.dataframe(coef.style.format({"coefficient": "{:+.3f}"}), hide_index=True, width="stretch")
        html('<p class="small muted">Coefficients on standardised inputs: larger magnitude = stronger association '
             'with a high-risk next day.</p>')

    with panel():
        st.subheader("Pipeline")
        steps = [("Original inputs", "PM2.5, temperature, humidity, wind, region and month"),
                 ("Cleaning", "Placeholder PM2.5 (≥ 600) and impossible humidity set to missing; region labels tidied"),
                 ("Imputation and encoding", "Median imputation for numbers, one-hot encoding for region"),
                 ("Scaling and model", "Standard scaling, then Logistic Regression (selected on AUC in PyCaret)")]
        html("".join(f'<div class="step"><span class="num">{n}</span><div><b>{t}</b>'
                     f'<div class="small muted">{d}</div></div></div>' for n, (t, d) in enumerate(steps, 1)))


# --------------------------------------------------------------------------- main
def main() -> None:
    html(CSS)
    st.session_state._panels = 0
    if not MODEL_PATH.exists():
        st.error(f"Model file not found: `{MODEL_PATH}`.\n\nTrain it first with `python -m air_quality.train`.")
        st.stop()

    model, metrics, history = load_model(), load_metrics(), load_history()
    regions = metrics.get("regions") or DEFAULT_REGIONS
    init_state(regions)

    with st.sidebar:
        html('<div class="brand"><span class="mark">≋</span> AirSense AI</div>'
             '<div class="sub">Air quality intelligence</div><div class="navlabel">WORKSPACE</div>')
        st.radio("Navigation", list(PAGES), format_func=PAGES.get, key="page", label_visibility="collapsed")
        html('<div class="asidefoot">PACE group project<br>AirSense AI · v1.0</div>')

    html('<div class="topbar"><div class="eyebrow">Environmental decision support</div>'
         '<div class="pill">● Live model · demo dataset</div></div>')

    page = st.session_state.page
    if page == "overview":
        page_overview(model, metrics, history)
    elif page == "predict":
        page_predict(model, regions)
    elif page == "explain":
        page_explain(model)
    elif page == "scenario":
        page_scenario(model)
    elif page == "history":
        page_history(history, regions)
    elif page == "alerts":
        page_alerts(model)
    else:
        page_model(model, metrics)

    html('<div class="footer">AirSense AI · PACE group project. Forecasts come from a Logistic Regression model '
         'trained on a demonstration dataset; they are not official air quality warnings.</div>')


main()
