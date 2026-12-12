"""
AirSense AI — AI-Powered Air Quality Forecasting (Streamlit app).

A single-page, prediction-first interface for the trained high-risk air-quality
classifier. Responsibilities are split as follows:

* app.py (this file)          - page orchestration and Streamlit widgets
* services/prediction.py      - model loading, validation, inference, explanations
* ui/render.py + templates/   - HTML presentation (header, result card, footer...)
* ui/static/css/styles.css    - design tokens and styling

Every input and button is a native Streamlit widget, so each action reaches the
Python model directly; HTML is only used to present results.

Run from the repository root (after `pip install -r requirements.txt`):
    streamlit run src/air_quality/app.py
"""
import sys
from datetime import date
from pathlib import Path

# Make `air_quality` importable even when the package is not pip-installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from air_quality.preprocessing import FEATURES  # noqa: E402
from air_quality.services import prediction as svc  # noqa: E402
from air_quality.ui import render as ui  # noqa: E402

st.set_page_config(page_title="AirSense AI — Air Quality Forecasting", page_icon="🌬️", layout="wide",
                   initial_sidebar_state="collapsed")

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
NUMERIC_FIELDS = [  # session key, feature, icon, step for the +/- buttons
    ("in_pm", "pm25_today", "particles", 1.0),
    ("in_temp", "temperature_c", "thermometer", 0.5),
    ("in_hum", "humidity_pct", "droplets", 1.0),
    ("in_wind", "wind_kmh", "wind", 0.5),
]
DEFAULT_VALUE = 0.0   # every numeric input starts at 0; the forecast for these values is shown on load
# Mid-grey, semi-transparent axis colours read well on both the light and the dark theme.
CHART_CONFIG = dict(labelColor="#8A8F9C", titleColor="#8A8F9C", gridColor="rgba(138, 143, 156, 0.22)",
                    domainColor="rgba(138, 143, 156, 0.35)", labelFont="Inter", titleFont="Inter")


# --------------------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner=False)
def get_model():
    return svc.load_model()


@st.cache_data(show_spinner=False)
def get_metrics() -> dict:
    return svc.load_metrics()


@st.cache_data(show_spinner=False)
def get_evaluation() -> dict:
    return svc.load_evaluation()


@st.cache_data(show_spinner=False)
def get_comparison() -> dict:
    return svc.load_comparison()


def html(markup: str) -> None:
    """Render trusted template markup.

    st.markdown is used rather than st.html because st.html sanitises away <style> and
    inline <svg>. Blank lines are removed so markdown treats the markup as one HTML block.
    """
    st.markdown("\n".join(line for line in markup.splitlines() if line.strip()), unsafe_allow_html=True)


# --------------------------------------------------------------------------- state
def init_state(regions: list[str]) -> None:
    ss = st.session_state
    for key, *_ in NUMERIC_FIELDS:
        ss.setdefault(key, DEFAULT_VALUE)
    ss.setdefault("in_region", regions[0])
    ss.setdefault("in_month", MONTHS[date.today().month - 1])
    ss.setdefault("result", None)          # svc.Prediction of the last successful forecast
    ss.setdefault("form_errors", [])
    ss.setdefault("predict_error", None)
    ss.setdefault("more_open", False)


def reset_form() -> None:
    ss = st.session_state
    for key, *_ in NUMERIC_FIELDS:
        ss[key] = DEFAULT_VALUE
    ss.in_month = MONTHS[date.today().month - 1]
    ss.result, ss.form_errors, ss.predict_error = None, [], None
    clear_scenario()


def toggle_more() -> None:
    st.session_state.more_open = not st.session_state.more_open


def form_inputs() -> dict:
    ss = st.session_state
    values = {feat: ss[key] for key, feat, *_ in NUMERIC_FIELDS}
    return values | {"region": ss.in_region, "month": MONTHS.index(ss.in_month) + 1}


# --------------------------------------------------------------------------- prediction interface
def run_prediction(model, regions: list[str], threshold: float, spinner: bool = True) -> None:
    ss = st.session_state
    inputs = form_inputs()
    ss.form_errors = svc.validate_inputs(inputs, regions)
    ss.predict_error = None
    if ss.form_errors:
        return
    try:
        if spinner:
            with st.spinner("Running the model…"):
                ss.result = svc.predict(model, inputs, threshold)
        else:
            ss.result = svc.predict(model, inputs, threshold)
        clear_scenario()
    except Exception as exc:  # surface any inference failure instead of crashing the page
        ss.predict_error = (f"The model could not produce a forecast ({type(exc).__name__}). "
                            "Check the inputs and try again.")


def input_card(model, regions: list[str], threshold: float) -> None:
    with st.container(key="input_card"):
        html(ui.card_title("Today's conditions", "Enter the latest observations for your region."))
        with st.form("predict_form", border=False, enter_to_submit=False):
            for i, (key, feat, icon_name, step) in enumerate(NUMERIC_FIELDS):
                if i % 2 == 0:   # one row per pair, so fields keep their order when stacked on mobile
                    cols = st.columns(2, gap="small")
                spec = svc.INPUT_SPEC[feat]
                with cols[i % 2]:
                    html(ui.field_label(icon_name, spec["label"], spec["unit"]))
                    st.number_input(f'{spec["label"]} ({spec["unit"]})', min_value=spec["min"],
                                    max_value=spec["max"], step=step, format="%.1f", key=key,
                                    label_visibility="collapsed")
            c1, c2 = st.columns(2, gap="small")
            with c1:
                html(ui.field_label("map_pin", "Region"))
                st.selectbox("Region", regions, key="in_region", label_visibility="collapsed")
            with c2:
                html(ui.field_label("calendar", "Month"))
                st.selectbox("Month", MONTHS, key="in_month", label_visibility="collapsed")

            b1, b2 = st.columns([3, 1], gap="small")
            with b1:
                submitted = st.form_submit_button("Predict Air Quality", type="primary", key="predict_btn",
                                                  width="stretch")
            with b2:
                st.form_submit_button("Reset", key="reset_btn", on_click=reset_form, width="stretch",
                                      help="Clear the inputs and the forecast")
        if submitted:
            run_prediction(model, regions, threshold)
        for err in st.session_state.form_errors:
            st.error(err, icon=":material/error:")


def result_card() -> None:
    ss = st.session_state
    with st.container(key="result_card"):
        if ss.predict_error:
            st.error(ss.predict_error, icon=":material/error:")
            st.caption("Adjust the inputs if needed and select **Predict Air Quality** to retry.")
        if ss.result is None:
            html(ui.result_empty())
            return
        r = ss.result
        html(ui.result(r.probability, r.threshold, r.is_high_risk, r.inputs["region"],
                       MONTHS[r.inputs["month"] - 1]))


# --------------------------------------------------------------------------- show more: tabs
def needs_prediction() -> bool:
    if st.session_state.result is None:
        st.info("Make a prediction first — this section explains and explores your forecast.",
                icon=":material/info:")
        return True
    return False


def tab_insights(model) -> None:
    if needs_prediction():
        return
    r = st.session_state.result
    contrib = svc.contributions(model, r.inputs)
    html('<p class="as-section-title">What influenced this forecast</p>'
         '<p class="as-section-note">Each bar is the input\'s exact contribution to the model\'s log-odds, '
         'compared with an average training day (coefficient × standardised value). '
         'Bars to the right raise the predicted risk, bars to the left lower it.</p>')
    bars = alt.Chart(contrib).mark_bar(cornerRadius=4).encode(
        x=alt.X("contribution:Q", title="Contribution to log-odds"),
        y=alt.Y("feature:N", sort=None, title=None, axis=alt.Axis(labelOverlap=False, labelLimit=160)),
        color=alt.Color("effect:N", scale=alt.Scale(domain=["Raises risk", "Lowers risk"],
                                                    range=["#EF4444", "#22C55E"]),
                        legend=alt.Legend(orient="top", title=None, labelColor="#A1A1AA")),
        tooltip=["feature", alt.Tooltip("contribution:Q", format="+.3f"), "effect"],
    )
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#71717A").encode(x="x:Q")
    chart = (bars + zero).properties(height=alt.Step(36), background="transparent").configure_view(strokeWidth=0)
    st.altair_chart(chart.configure_axis(**CHART_CONFIG), width="stretch")

    up = contrib[contrib["contribution"] > 0]
    down = contrib[contrib["contribution"] < 0]
    lines = []
    if len(up):
        lines.append(f"<strong>{up.iloc[0]['feature']}</strong> pushed the risk up the most.")
    if len(down):
        lines.append(f"<strong>{down.iloc[0]['feature']}</strong> lowered it the most.")
    pct, thr = round(r.probability * 100), round(r.threshold * 100)
    side = "at or above" if r.is_high_risk else "below"
    html(f'<div class="as-prose"><h4>Reading the probability</h4><p>{" ".join(lines)} The resulting probability '
         f'of {pct}% is {side} the {thr}% decision threshold, so the day is classified as '
         f'<strong>{"high risk" if r.is_high_risk else "low risk"}</strong>. A probability describes how likely a '
         f'high-risk day is, not how severe the pollution will be.</p><p>Contributions describe associations '
         f'learned from historical data, not proven environmental causes.</p></div>')


def clear_scenario() -> None:
    for k in ("sc_pm", "sc_temp", "sc_hum", "sc_wind", "sc_region", "sc_month"):
        st.session_state.pop(k, None)


def tab_scenario(model, regions: list[str]) -> None:
    if needs_prediction():
        return
    ss, r = st.session_state, st.session_state.result
    html('<p class="as-section-title">What if conditions change?</p>'
         '<p class="as-section-note">Adjust the inputs to compare an alternative scenario with your forecast. '
         'Both probabilities come from the trained model.</p>')
    sliders = [("sc_pm", "pm25_today", 0.0, 250.0), ("sc_temp", "temperature_c", -10.0, 45.0),
               ("sc_hum", "humidity_pct", 0.0, 100.0), ("sc_wind", "wind_kmh", 0.0, 40.0)]
    cols = st.columns(2, gap="medium")
    for i, (key, feat, lo, hi) in enumerate(sliders):
        val = float(r.inputs[feat])
        ss.setdefault(key, val)
        spec = svc.INPUT_SPEC[feat]
        cols[i % 2].slider(f'{spec["label"]} ({spec["unit"]})', min(lo, val), max(hi, val), step=0.5, key=key)
    ss.setdefault("sc_region", r.inputs["region"])
    ss.setdefault("sc_month", MONTHS[r.inputs["month"] - 1])
    cols[0].selectbox("Region", regions, key="sc_region")
    cols[1].selectbox("Month", MONTHS, key="sc_month")

    alt_inputs = {feat: ss[key] for key, feat, _, _ in sliders} | {
        "region": ss.sc_region, "month": MONTHS.index(ss.sc_month) + 1}
    alt_p = svc.predict(model, alt_inputs, r.threshold).probability
    delta = (alt_p - r.probability) * 100
    trend = " as-delta-up" if delta > 0.5 else " as-delta-down" if delta < -0.5 else ""
    change = ui.metric("Change", f"{delta:+.0f} pp", "percentage points").replace(
        'class="as-metric', f'class="as-metric{trend}', 1)
    html('<div class="as-compare">'
         + ui.metric("Your forecast", f"{r.probability:.0%}", "High risk" if r.is_high_risk else "Low risk")
         + ui.metric("Scenario", f"{alt_p:.0%}", "High risk" if alt_p >= r.threshold else "Low risk")
         + change
         + '</div><p class="as-section-note" style="margin-top:12px">A different prediction is not evidence that '
         'changing a condition would change real pollution; weather cannot be controlled.</p>')
    st.button("Reset scenario", on_click=clear_scenario, key="sc_reset", type="tertiary",
              icon=":material/restart_alt:")


def _fmt(value, pct: bool = True) -> str | None:
    if value is None:
        return None
    return f"{value:.1%}" if pct else f"{value:.3f}"


def _confusion(cm: dict) -> str:
    return ('<div class="as-cm"><span class="h"></span><span class="h">Predicted low</span>'
            '<span class="h">Predicted high</span>'
            f'<span class="h">Actual low</span><span class="v ok">{cm["tn"]}</span><span class="v bad">{cm["fp"]}</span>'
            f'<span class="h">Actual high</span><span class="v bad">{cm["fn"]}</span><span class="v ok">{cm["tp"]}</span>'
            '</div>')


def tab_performance(model, metrics: dict, evaluation: dict) -> None:
    m = metrics
    cv = None if "cv_auc_mean" not in m else f'{m["cv_auc_mean"]:.3f}'
    html('<p class="as-section-title">Deployed model</p>'
         f'<p class="as-section-note">{m.get("model", "Logistic Regression")} · stratified random 80/20 split and '
         f'5-fold cross-validation · {m.get("n_rows", "—")} cleaned daily records · '
         f'decision threshold {svc.model_threshold(m):.0%} (model default).</p>'
         '<div class="as-metric-grid">'
         + ui.metric("Accuracy", _fmt(m.get("holdout_accuracy")), "hold-out")
         + ui.metric("Precision", _fmt(m.get("holdout_precision")), "hold-out")
         + ui.metric("Recall", _fmt(m.get("holdout_recall")), "hold-out")
         + ui.metric("F1 score", _fmt(m.get("holdout_f1")), "hold-out")
         + ui.metric("ROC-AUC", _fmt(m.get("holdout_auc"), pct=False), "hold-out")
         + ui.metric("Average precision", _fmt(m.get("holdout_average_precision"), pct=False), "hold-out")
         + ui.metric("CV ROC-AUC", cv, f'5-fold · ± {m["cv_auc_std"]:.3f}' if cv else "")
         + "</div>")

    html('<p class="as-section-title">Forecast validation</p>')
    if not evaluation:
        html('<div class="as-metric-grid">' + "".join(ui.metric(n, None) for n in (
            "Chronological hold-out", "Walk-forward CV", "LOOCV", "Baseline vs engineered")) + "</div>"
             '<p class="as-section-note">Run <code>python -m air_quality.evaluate</code> to generate these results.</p>')
        return
    sp, models = evaluation["split"], evaluation["models"]
    base, eng = models["baseline"], models["engineered"]
    html(f'<p class="as-section-note">Chronological split: trained on {sp["train_period"][0]} → '
         f'{sp["train_period"][1]} ({sp["train_rows"]} rows), tested on {sp["test_period"][0]} → '
         f'{sp["test_period"][1]} ({sp["test_rows"]} rows), with a {sp["gap_days"]}-day gap so no future '
         f'information leaks into training. Walk-forward CV uses {evaluation["walk_forward_folds"]} '
         f'expanding-window folds on the training period. Generated {evaluation["generated"]}.</p>')

    rows = [("Accuracy", "accuracy", True, True), ("Precision", "precision", True, True),
            ("Recall", "recall", True, True), ("F1 score", "f1", True, True),
            ("ROC-AUC", "roc_auc", False, True), ("Average precision", "average_precision", False, True),
            ("Brier score (lower is better)", "brier", False, False)]
    body = ""
    for label, key, pct, higher in rows:
        b, e = base["chronological_holdout"][key], eng["chronological_holdout"][key]
        best_b = (b > e) if higher else (b < e)
        best_e = (e > b) if higher else (e < b)
        f = _fmt
        body += (f'<tr><td>{label}</td><td class="{"as-best" if best_b else ""}">{f(b, pct)}</td>'
                 f'<td class="{"as-best" if best_e else ""}">{f(e, pct)}</td></tr>')

    def wf(mdl: dict, k: str) -> dict:
        return mdl["walk_forward_cv"]["summary"][k]

    body += (f'<tr><td>Walk-forward ROC-AUC (mean ± sd)</td>'
             f'<td>{wf(base, "roc_auc")["mean"]:.3f} ± {wf(base, "roc_auc")["std"]:.3f}</td>'
             f'<td>{wf(eng, "roc_auc")["mean"]:.3f} ± {wf(eng, "roc_auc")["std"]:.3f}</td></tr>'
             f'<tr><td>Walk-forward F1 (mean ± sd)</td>'
             f'<td>{wf(base, "f1")["mean"]:.1%} ± {wf(base, "f1")["std"]:.1%}</td>'
             f'<td>{wf(eng, "f1")["mean"]:.1%} ± {wf(eng, "f1")["std"]:.1%}</td></tr>')
    for label, key, pct in (("LOOCV accuracy (supplementary)", "accuracy", True),
                            ("LOOCV ROC-AUC (supplementary)", "roc_auc", False)):
        b, e = base.get("loocv", {}).get(key), eng.get("loocv", {}).get(key)
        body += (f'<tr><td>{label}</td><td>{_fmt(b, pct) or "Not evaluated yet"}</td>'
                 f'<td>{_fmt(e, pct) or "Not evaluated yet"}</td></tr>')
    html('<div class="as-table-wrap"><table class="as-table"><thead><tr><th>Chronological hold-out</th>'
         f'<th>Baseline</th><th>Engineered (C={eng.get("best_C", "—")})</th></tr></thead>'
         f'<tbody>{body}</tbody></table></div>'
         '<p class="as-section-note">Baseline = the deployed architecture. Engineered = squares and pairwise '
         'interactions of the weather inputs, cyclical month encoding and a regularised Logistic Regression tuned '
         'with walk-forward CV. Highlighted values are the better of the two. The app uses the deployed model.</p>')

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        html('<p class="as-section-title" style="font-size:15px">Confusion matrix · baseline</p>'
             + _confusion(base["chronological_holdout"]["confusion_matrix"]))
    with c2:
        html('<p class="as-section-title" style="font-size:15px">Confusion matrix · engineered</p>'
             + _confusion(eng["chronological_holdout"]["confusion_matrix"]))

    with st.expander("Model coefficients (standardised inputs)"):
        st.dataframe(svc.coefficients(model).style.format({"coefficient": "{:+.3f}"}), hide_index=True,
                     width="stretch")


def tab_comparison(report: dict) -> None:
    html('<p class="as-section-title">Model comparison</p>')
    if not report:
        html('<div class="as-metric-grid">' + "".join(ui.metric(n, None) for n in (
            "Models compared", "Winner CV AUC", "Winner test AUC")) + "</div>"
             '<p class="as-section-note">Run <code>python -m air_quality.compare</code> to generate the leaderboard.</p>')
        return
    s = svc.comparison_summary(report)
    rows, win, runner, dummy = s["rows"], s["winner"], s["runner_up"], s["dummy"]
    html(f'<p class="as-section-note">{len(rows)} classifiers trained and ranked with PyCaret '
         f'<code>compare_models()</code> on the same cleaned data and pipeline as the deployed model: '
         f'{report["train_rows"]} rows for 5-fold stratified cross-validation, {report["test_rows"]} held-out rows '
         f'for testing. Generated {report["generated"]}.</p>'
         '<div class="as-metric-grid">'
         + ui.metric("Models compared", f"{len(rows)}", "PyCaret compare_models()")
         + ui.metric("Winner CV AUC", f'{win["cv"]["auc"]:.3f}', f'{win["name"]} · rank {s["winner_rank"]}')
         + ui.metric("Winner test AUC", f'{win["test"]["auc"]:.3f}', f'hold-out · {report["test_rows"]} rows')
         + ui.metric("Winner test F1", f'{win["test"]["f1"]:.3f}', "cut-off 0.5")
         + (ui.metric("Runner-up CV AUC", f'{runner["cv"]["auc"]:.3f}', runner["name"]) if runner else "")
         + (ui.metric("Baseline AUC", f'{dummy["cv"]["auc"]:.3f}', "dummy · majority class") if dummy else "")
         + "</div>")

    chart_df = pd.DataFrame([{"Model": m["name"], "CV AUC": m["cv"]["auc"], "Test AUC": m["test"]["auc"],
                              "Role": "Winner" if m["id"] == win["id"] else "Other"} for m in rows])
    order = chart_df["Model"].tolist()
    y = alt.Y("Model:N", sort=order, title=None, axis=alt.Axis(labelLimit=220, labelOverlap=False))
    bars = alt.Chart(chart_df).mark_bar(cornerRadius=4, height=16).encode(
        y=y, x=alt.X("CV AUC:Q", scale=alt.Scale(domain=[0, 1]), title="ROC AUC",
                     axis=alt.Axis(values=[i / 10 for i in range(11)], format=".1f")),
        color=alt.Color("Role:N", scale=alt.Scale(domain=["Winner", "Other"], range=["#6366F1", "#8A8F9C"]),
                        legend=None),
        opacity=alt.condition(alt.datum.Role == "Winner", alt.value(1), alt.value(0.55)),
        tooltip=["Model", alt.Tooltip("CV AUC:Q", format=".3f"), alt.Tooltip("Test AUC:Q", format=".3f")])
    dots = alt.Chart(chart_df).mark_point(filled=True, size=80, color="#06B6D4", opacity=1).encode(
        y=y, x="Test AUC:Q", tooltip=["Model", alt.Tooltip("Test AUC:Q", format=".3f")])
    html('<p class="as-section-title" style="font-size:15px">ROC AUC by model</p>'
         '<p class="as-section-note">Bars: 5-fold cross-validated AUC (the selection metric). '
         'Dots: AUC on the hold-out test set.</p>')
    st.altair_chart((bars + dots).properties(height=alt.Step(26)).configure_axis(**CHART_CONFIG)
                    .configure_view(strokeWidth=0), width="stretch")

    html('<p class="as-section-title" style="font-size:15px">Leaderboard</p>'
         + ui.leaderboard_table(rows, win["id"])
         + '<p class="as-section-note" style="margin-top:8px !important">Sorted by cross-validated ROC AUC (the '
           'selection metric). Highlighted row: the winner, which the app uses. Highlighted values: best in each '
           'column. Test columns use the 0.5 cut-off; AUC and AP use each model\'s scores (decision function for '
           'Ridge and linear SVM). TT = training time in seconds as reported by PyCaret (the first model trained '
           'also carries start-up overhead).</p>')
    best = s["best_test"]
    if s["winner_best_on_test"]:
        verdict = "It also has the highest AUC on the hold-out test set (ties shown at 3 decimals)."
    else:
        verdict = (f'<strong>{best["name"]}</strong> scores higher on the test set '
                   f'({best["test"]["auc"]:.3f}), but the winner is chosen on cross-validated AUC so the test set '
                   "stays an unbiased check.")
    html(ui.callout(f'Winner: <strong>{win["name"]}</strong> (CV AUC {win["cv"]["auc"]:.3f}, '
                    f'test AUC {win["test"]["auc"]:.3f}). {verdict}'))


def tab_batch(model, regions: list[str], threshold: float) -> None:
    html('<p class="as-section-title">Predict many days at once</p>'
         '<p class="as-section-note">Upload a CSV with the columns <code>pm25_today</code>, '
         '<code>temperature_c</code>, <code>humidity_pct</code>, <code>wind_kmh</code>, <code>region</code> and '
         'either <code>month</code> or <code>day</code> (YYYY-MM-DD). Rows are cleaned exactly as in training; '
         'missing values are filled with training medians.</p>')
    file = st.file_uploader("CSV file", type="csv", key="batch_file")
    if file is None:
        return
    try:
        raw = pd.read_csv(file)
    except Exception:
        st.error("The file could not be read as CSV.", icon=":material/error:")
        return
    if raw.empty:
        st.error("The file has no rows.", icon=":material/error:")
        return
    try:
        out = svc.predict_batch(model, raw, threshold)
    except ValueError as exc:
        st.error(f"{exc}. Required: {', '.join(f for f in FEATURES if f != 'month')} and month or day.",
                 icon=":material/error:")
        return
    unknown = sorted(set(raw["region"].dropna().astype(str).str.strip().str.title()) - set(regions))
    if unknown:
        st.warning(f"Unknown region(s) {', '.join(unknown)} — predicted without a region effect.",
                   icon=":material/warning:")
    n_high = int((out["prediction"] == "High risk").sum())
    html('<div class="as-metric-grid">' + ui.metric("Rows scored", f"{len(out)}")
         + ui.metric("Predicted high risk", f"{n_high}", f"{n_high / len(out):.0%} of rows")
         + ui.metric("Threshold", f"{threshold:.0%}", "model default") + "</div>")
    st.dataframe(out.head(200), hide_index=True, width="stretch")
    if len(out) > 200:
        st.caption(f"Showing the first 200 of {len(out)} rows. The download contains all rows.")
    st.download_button("Download predictions (CSV)", out.to_csv(index=False).encode("utf-8"),
                       "airsense_predictions.csv", "text/csv", icon=":material/download:", key="batch_dl")


def tab_about(metrics: dict) -> None:
    html(f"""<div class="as-prose">
<h4>Model</h4><p>A Logistic Regression classifier inside a PyCaret pipeline: median imputation for numeric inputs,
one-hot encoding for region, standard scaling, then Logistic Regression. It had the highest cross-validated ROC-AUC
of the 15 models compared with PyCaret (see <em>Model comparison</em>) and outputs a probability, which the app compares with the
{svc.model_threshold(metrics):.0%} decision threshold.</p>
<h4>Data</h4><p>{metrics.get("n_rows", "—")} cleaned daily records across the {", ".join(metrics.get("regions", []))}
regions in the project's demonstration dataset (<code>src/data/raw/air_quality_demo.csv</code>). Each record holds
the day's PM2.5, temperature, humidity, wind speed, region and date; the target is whether the <em>next</em> day was
high-risk.</p>
<h4>Features and cleaning</h4><p>Inputs: <code>pm25_today</code>, <code>temperature_c</code>, <code>humidity_pct</code>,
<code>wind_kmh</code>, <code>region</code>, <code>month</code>. Placeholder PM2.5 values (≥ 600) and humidity outside
0–100 % are treated as missing; region labels are normalised. The same cleaning runs in training and in the app.</p>
<h4>Validation</h4><p>The deployed model was scored on a stratified random 80/20 split with 5-fold CV. The forecast
validation (chronological hold-out, walk-forward CV and supplementary LOOCV) compares it with a feature-engineered
alternative; see <em>Model performance</em>.</p>
<h4>Limitations</h4><p>The dataset is a demonstration dataset, not live monitoring data. The model learns associations,
not causes, and knows nothing about events such as fires or traffic changes. Performance on other locations or
periods is unknown.</p>
<h4>Intended use</h4><p>Education and decision-support prototyping. It is not an official air quality warning
system; always follow advisories from your local environmental and health authorities.</p>
</div>""")


# --------------------------------------------------------------------------- page
def main() -> None:
    html(f"<style>{ui.stylesheet()}</style>")
    try:
        model = get_model()
    except FileNotFoundError as exc:
        st.error(str(exc), icon=":material/error:")
        st.stop()
    metrics, evaluation, comparison = get_metrics(), get_evaluation(), get_comparison()
    regions = metrics.get("regions") or ["East", "North", "South"]
    threshold = svc.model_threshold(metrics)
    init_state(regions)
    if st.session_state.result is None and not st.session_state.predict_error:
        run_prediction(model, regions, threshold, spinner=False)   # forecast for the current (default) inputs

    html(ui.header(metrics.get("n_rows", "historical")))
    html(ui.hero())

    left, right = st.columns([1, 1.08], gap="large")
    with left:
        input_card(model, regions, threshold)
    with right:
        result_card()

    open_ = st.session_state.more_open
    st.button("Show Less" if open_ else "Show More", key="toggle_more", on_click=toggle_more,
              icon=":material/expand_less:" if open_ else ":material/expand_more:",
              help="Insights, scenarios, model performance, model comparison, batch prediction and model details")
    if open_:
        with st.container(key="more_panel"):
            t1, t2, t3, t4, t5, t6 = st.tabs(["Prediction insights", "Scenario analysis", "Model performance",
                                              "Model comparison", "Batch prediction", "About the model"])
            with t1:
                tab_insights(model)
            with t2:
                tab_scenario(model, regions)
            with t3:
                tab_performance(model, metrics, evaluation)
            with t4:
                tab_comparison(comparison)
            with t5:
                tab_batch(model, regions, threshold)
            with t6:
                tab_about(metrics)

    html(ui.footer())


main()
