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
        html(ui.card_title("Today's conditions", "Enter the latest observations for your district."))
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
                html(ui.field_label("map_pin", "District"))
                st.selectbox("District", regions, key="in_region", label_visibility="collapsed")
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
         '<p class="as-section-note">Each bar shows how much that input pushed tomorrow\'s risk up or down, '
         'compared with an average day. Bars to the right raise the risk, bars to the left lower it.</p>')
    bars = alt.Chart(contrib).mark_bar(cornerRadius=4).encode(
        x=alt.X("contribution:Q", title="Effect on risk"),
        y=alt.Y("feature:N", sort=None, title=None, axis=alt.Axis(labelOverlap=False, labelLimit=160)),
        color=alt.Color("effect:N", scale=alt.Scale(domain=["Raises risk", "Lowers risk"],
                                                    range=["#EF4444", "#22C55E"]),
                        legend=alt.Legend(orient="top", title=None, labelColor="#A1A1AA")),
        tooltip=[alt.Tooltip("feature:N", title="Input"),
                 alt.Tooltip("contribution:Q", format="+.3f", title="Effect on risk"),
                 alt.Tooltip("effect:N", title="Direction")],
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
    cols[0].selectbox("District", regions, key="sc_region")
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
         f'<p class="as-section-note">{m.get("model", "Logistic Regression")} · trained on '
         f'{" to ".join(m.get("train_period", ["2018", "2024"]))}, tested on '
         f'{" to ".join(m.get("test_period", ["2025", "2026"]))} (days it never saw) · walk-forward '
         f'cross-validation · {m.get("n_rows", "—")} daily records · '
         f'decision threshold {svc.model_threshold(m):.0%} (model default).</p>'
         '<div class="as-metric-grid">'
         + ui.metric("Accuracy", _fmt(m.get("holdout_accuracy")), "hold-out")
         + ui.metric("Precision", _fmt(m.get("holdout_precision")), "hold-out")
         + ui.metric("Recall", _fmt(m.get("holdout_recall")), "hold-out")
         + ui.metric("F1 score", _fmt(m.get("holdout_f1")), "hold-out")
         + ui.metric("ROC-AUC", _fmt(m.get("holdout_auc"), pct=False), "hold-out")
         + ui.metric("Average precision", _fmt(m.get("holdout_average_precision"), pct=False), "hold-out")
         + ui.metric("CV ROC-AUC", cv, f'walk-forward · ± {m["cv_auc_std"]:.3f}' if cv else "")
         + "</div>")

    html('<p class="as-section-title">Forecast validation</p>')
    if not evaluation:
        html('<div class="as-metric-grid">' + "".join(ui.metric(n, None) for n in (
            "Chronological hold-out", "Walk-forward CV", "LOOCV", "Baseline vs engineered")) + "</div>"
             '<p class="as-section-note">These results are not available yet.</p>')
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
         f'<th>Baseline</th><th>Engineered</th></tr></thead>'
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

    with st.expander("How strongly each input moves the risk"):
        weights = svc.coefficients(model)
        weights["term"] = weights["term"].map(
            lambda t: f"District: {t.split('_', 1)[1]}" if t.startswith("region_") else svc.FEATURE_LABELS.get(t, t))
        weights = weights.rename(columns={"term": "Input", "coefficient": "Weight"})
        st.dataframe(weights.style.format({"Weight": "{:+.3f}"}), hide_index=True, width="stretch")
        st.caption("Positive weights raise the risk, negative weights lower it. Inputs are on the same scale, "
                   "so larger weights mean a stronger effect.")


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def fitted_model_summary(metrics: dict) -> str:
    """Short description of the deployed model."""
    pos = metrics.get("positive_rate")
    return (f'<div class="as-why as-why--wide"><h4>The model we fitted</h4><p>A <strong>Logistic Regression</strong> '
            'classifier that estimates the probability that <em>tomorrow</em> will be a high-risk air-quality day. '
            "It uses today's PM2.5, temperature, humidity and wind speed, plus the region and month. Missing values "
            "are filled in and all inputs are put on the same scale before the model sees them. "
            f'It learned from {metrics.get("n_rows", "the")} cleaned daily records'
            + (f" ({pos:.0%} of them high-risk days)" if pos is not None else "")
            + f' and flags a day as high risk when the probability is {svc.model_threshold(metrics):.0%} or more.'
            "</p></div>")


def why_section(s: dict, metrics: dict) -> str:
    """Why the winner was chosen and why AUC is the comparison metric, from the saved results."""
    win, runner, dummy, nl = s["winner"], s["runner_up"], s["dummy"], s["best_nonlinear"]
    pos = metrics.get("positive_rate")
    lr = [f'<li><strong>Best on the selection metric.</strong> Highest walk-forward cross-validated AUC of all '
          f'{len(s["rows"])} models ({win["cv"]["auc"]:.3f})'
          + (f', ahead of {runner["name"]} ({runner["cv"]["auc"]:.3f}).' if runner else ".") + "</li>"]
    if s["winner_leads"]:
        lr.append(f'<li><strong>Confirmed on unseen data.</strong> On the hold-out test set it has the highest (or joint-highest) {_join(s["winner_leads"])}.</li>')
    if nl and nl["cv"]["auc"] < win["cv"]["auc"]:
        lr.append(f'<li><strong>More complex models did not help.</strong> The best tree, boosting, kernel or '
                  f'neural-network model ({nl["name"]}, {nl["cv"]["auc"]:.3f}) scores lower, so the inputs affect risk '
                  'in a mostly straight-line way. Extra complexity would add overfitting risk without a gain.</li>')
    alt_notes = []
    if s["ridge"]:
        alt_notes.append(f'Ridge Classifier ({s["ridge"]["cv"]["auc"]:.3f}) gives only a score, not a probability')
    if s["lda"]:
        close = abs(win["cv"]["auc"] - s["lda"]["cv"]["auc"]) < 0.002
        alt_notes.append(f'LDA ({s["lda"]["cv"]["auc"]:.3f}) {"is practically tied but " if close else "scores lower and "}'
                         "makes stronger assumptions (normally distributed inputs with the same spread in both "
                         "classes) that Logistic Regression does not need")
    lr.append('<li><strong>Gives a real probability.</strong> The gauge shows the chance of a high-risk day'
              + (f'. Other linear models fall short here: {"; ".join(alt_notes)}.' if alt_notes else ".") + "</li>")
    lr.append('<li><strong>Explainable.</strong> The effect of each input on the risk can be shown exactly, '
              "which is what <em>Prediction insights</em> shows.</li>")
    lr.append('<li><strong>Light and stable.</strong> Trains in seconds, predicts instantly'
              + (f', and its AUC varies little across folds (± {metrics["cv_auc_std"]:.3f})'
                 if "cv_auc_std" in metrics else "") + ".</li>")

    auc = []
    if pos is not None and dummy:
        auc.append(f'<li><strong>The classes are unbalanced.</strong> Only {pos:.0%} of days are high-risk. A model '
                   f'that always says "low risk" scores {dummy["test"]["accuracy"]:.0%} accuracy but is useless; its '
                   f'AUC is {dummy["test"]["auc"]:.3f}. AUC is not fooled by this.</li>')
    auc += ['<li><strong>It does not depend on a cut-off.</strong> AUC measures how well a model ranks high-risk days '
            'above low-risk days across every possible threshold. Accuracy, recall, precision and F1 all change with '
            "the 50% cut-off, which can be tuned later.</li>",
            "<li><strong>It matches how the app is used.</strong> The app shows a probability, so what matters most is "
            "that a higher probability really means a riskier day.</li>",
            "<li><strong>Easy to read and fair across models.</strong> 0.5 is guessing, 1.0 is perfect, and every model "
            "is scored the same way.</li>",
            "<li><strong>Chosen on cross-validation, checked on the test set.</strong> The walk-forward average over 5 "
            "folds is more stable than one split; the later test years are only used to confirm the choice.</li>"]
    return ('<div class="as-why-grid">'
            f'<div class="as-why"><h4>Why {win["name"]}?</h4><ul>{"".join(lr)}</ul></div>'
            f'<div class="as-why"><h4>Why AUC as the comparison metric?</h4><ul>{"".join(auc)}</ul></div>'
            "</div>")


def comparison_dashboard(report: dict, metrics: dict, title: bool = True) -> None:
    """Leaderboard of the 15 compared models; shown in a tab and in a dialog."""
    if title:
        html('<p class="as-section-title">Model comparison</p>')
    if not report:
        html('<div class="as-metric-grid">' + "".join(ui.metric(n, None) for n in (
            "Models compared", "Winner CV AUC", "Winner test AUC")) + "</div>"
             '<p class="as-section-note">These results are not available yet.</p>')
        return
    s = svc.comparison_summary(report)
    rows, win, runner, dummy = s["rows"], s["winner"], s["runner_up"], s["dummy"]
    html(fitted_model_summary(metrics))
    tp, sp = report.get("train_period"), report.get("test_period")
    period_text = (f' (training years {tp[0][:4]}–{tp[1][:4]}, test years {sp[0][:4]}–{sp[1][:4]})'
                   if tp and sp else "")
    html(f'<p class="as-section-note">We trained {len(rows)} different models on the same cleaned data: '
         f'{report["train_rows"]:,} daily records to train and cross-check them (walk-forward cross-validation) '
         f'and {report["test_rows"]:,} later, unseen records to test them{period_text}. '
         f'Results from {report["generated"]}.</p>'
         '<div class="as-metric-grid">'
         + ui.metric("Models compared", f"{len(rows)}", "same data and test for all")
         + ui.metric("Winner CV AUC", f'{win["cv"]["auc"]:.3f}', f'{win["name"]} · rank {s["winner_rank"]}')
         + ui.metric("Winner test AUC", f'{win["test"]["auc"]:.3f}', f'test years · {report["test_rows"]:,} records')
         + ui.metric("Winner test F1", f'{win["test"]["f1"]:.3f}', "cut-off 0.5")
         + (ui.metric("Runner-up CV AUC", f'{runner["cv"]["auc"]:.3f}', runner["name"]) if runner else "")
         + (ui.metric("Baseline AUC", f'{dummy["cv"]["auc"]:.3f}', "dummy · majority class") if dummy else "")
         + "</div>")

    html('<p class="as-section-title" style="font-size:15px">Leaderboard</p>'
         + ui.leaderboard_table(rows, win["id"])
         + '<p class="as-section-note" style="margin-top:8px !important">Sorted by cross-validated ROC AUC (the '
           'selection metric). Highlighted row: the winner, which the app uses. Highlighted values: best in each '
           'column. Test columns use the 50% cut-off; AUC and AP are calculated from each model\'s risk scores. '
           'TT = training time in seconds (the first model trained also includes start-up time).</p>')
    best = s["best_test"]
    if s["winner_best_on_test"]:
        verdict = "It also has the highest AUC on the hold-out test set (ties shown at 3 decimals)."
    else:
        verdict = (f'<strong>{best["name"]}</strong> scores higher on the test set '
                   f'({best["test"]["auc"]:.3f}), but the winner is chosen on cross-validated AUC so the test set '
                   "stays an unbiased check.")
    html(ui.callout(f'Winner: <strong>{win["name"]}</strong> (CV AUC {win["cv"]["auc"]:.3f}, '
                    f'test AUC {win["test"]["auc"]:.3f}). {verdict}'))
    html(why_section(s, metrics))


@st.dialog("Model comparison", width="large", icon=":material/leaderboard:")
def comparison_dialog(report: dict, metrics: dict) -> None:
    # The dialog is rendered outside Streamlit's app container, so it does not inherit the theme's
    # color-scheme that the light-dark() colour tokens rely on. Pass the active theme explicitly.
    theme = getattr(getattr(st.context, "theme", None), "type", None)
    html(f'<style>[data-testid="stDialog"] {{ color-scheme: {"light" if theme == "light" else "dark"}; }}</style>')
    comparison_dashboard(report, metrics, title=False)


BATCH_TEMPLATE = (  # example rows; the header is what the upload must contain
    "pm25_today,temperature_c,humidity_pct,wind_kmh,region,month\n"
    "14.5,20.4,71,1.7,Gasabo,7\n"
    "32.0,21.3,60,0.9,Nyarugenge,8\n"
)
BATCH_LABELS = {"pm25_today": "PM2.5 (µg/m³)", "temperature_c": "Temperature (°C)", "humidity_pct": "Humidity (%)",
                "wind_kmh": "Wind speed (km/h)", "region": "District", "month": "Month", "day": "Date",
                "high_risk_probability": "Chance of high risk", "prediction": "Prediction"}


def tab_batch(model, regions: list[str], threshold: float) -> None:
    html('<p class="as-section-title">Predict many days at once</p>'
         '<p class="as-section-note">Download the template, fill in one row per day (PM2.5, temperature, humidity, '
         'wind speed, region and month), then upload it. Every day gets its own forecast, which you can download.</p>')
    st.download_button("Download template", BATCH_TEMPLATE.encode("utf-8"), "airsense_template.csv", "text/csv",
                       icon=":material/download:", key="batch_template")
    file = st.file_uploader("Upload your filled-in file", type="csv", key="batch_file")
    if file is None:
        return
    try:
        raw = pd.read_csv(file)
    except Exception:
        st.error("The file could not be read. Please upload the template as a CSV file.", icon=":material/error:")
        return
    if raw.empty:
        st.error("The file has no rows.", icon=":material/error:")
        return
    try:
        out = svc.predict_batch(model, raw, threshold)
    except ValueError:
        st.error("Some columns are missing or renamed. Please start from the template.", icon=":material/error:")
        return
    unknown = sorted(set(raw["region"].dropna().astype(str).str.strip().str.title()) - set(regions))
    if unknown:
        st.warning(f"Unknown region(s) {', '.join(unknown)}; predicted without a region effect.",
                   icon=":material/warning:")
    n_high = int((out["prediction"] == "High risk").sum())
    html('<div class="as-metric-grid">' + ui.metric("Days predicted", f"{len(out)}")
         + ui.metric("Predicted high risk", f"{n_high}", f"{n_high / len(out):.0%} of days")
         + ui.metric("Threshold", f"{threshold:.0%}", "model default") + "</div>")
    shown = out.rename(columns=BATCH_LABELS)
    st.dataframe(shown.head(200), hide_index=True, width="stretch",
                 column_config={"Chance of high risk": st.column_config.NumberColumn(format="percent")})
    if len(out) > 200:
        st.caption(f"Showing the first 200 of {len(out)} days. The download contains all of them.")
    st.download_button("Download predictions", shown.to_csv(index=False).encode("utf-8-sig"),
                       "airsense_predictions.csv", "text/csv", icon=":material/download:", key="batch_dl")


def tab_about(metrics: dict) -> None:
    html(f"""<div class="as-prose">
<h4>Model</h4><p>A Logistic Regression model that gives the probability that tomorrow will be a high-risk air-quality
day. It had the best cross-validated ROC AUC of the 15 models we compared (see <em>Model comparison</em>). A day is
flagged high risk when the probability is {svc.model_threshold(metrics):.0%} or more.</p>
<h4>Data</h4><p>{metrics.get("n_rows", "—")} cleaned daily records from the {", ".join(metrics.get("regions", []))}
districts of Kigali, Rwanda, from 2018 to 2026. PM2.5 comes from NASA's MERRA-2 aerosol data and the weather from
ERA5-Land, both extracted with Google Earth Engine. A day counts as high-risk when the <em>next</em> day's PM2.5 is
15 µg/m³ or more (the WHO 24-hour guideline). {metrics.get("positive_rate", 0):.0%} of days are high-risk.</p>
<h4>Inputs and cleaning</h4><p>Inputs: PM2.5, temperature, humidity, wind speed, region and month. Impossible values
(PM2.5 of 600 or more, humidity outside 0–100%) are treated as missing, and region names are made consistent. The
same cleaning is used for training and in the app.</p>
<h4>Validation</h4><p>Time order is respected: the model is trained on 2018–2024 and tested on 2025–2026, days it
never saw. Cross-validation is walk-forward (train on earlier days, check on later ones), so no future information is
used. <em>Model performance</em> also compares it with a more complex version.</p>
<h4>Limitations</h4><p>The PM2.5 values are satellite/model reanalysis estimates over large grid cells, not ground
monitoring stations, so nearby districts have similar values. The model learns patterns, not
causes, and knows nothing about events such as fires or traffic changes. How well it works in other places or periods
is unknown.</p>
<h4>Intended use</h4><p>Learning and decision support. It is not an official air quality warning system; always
follow advisories from your local environmental and health authorities.</p>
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
    regions = metrics.get("regions") or ["Gasabo", "Kicukiro", "Nyarugenge"]
    threshold = svc.model_threshold(metrics)
    init_state(regions)
    if st.session_state.result is None and not st.session_state.predict_error:
        run_prediction(model, regions, threshold, spinner=False)   # forecast for the current (default) inputs

    html(ui.header(metrics.get("n_rows", "historical")))
    eyebrow, action = st.columns([3, 2], vertical_alignment="center")
    with eyebrow:
        html(ui.eyebrow())
    with action:
        if st.button("See model comparison", key="see_comparison", icon=":material/leaderboard:",
                     help="See how the 15 models we trained compare"):
            comparison_dialog(comparison, metrics)
    html(ui.hero())
    html(ui.guide())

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
                comparison_dashboard(comparison, metrics)
            with t5:
                tab_batch(model, regions, threshold)
            with t6:
                tab_about(metrics)

    html(ui.footer())


main()
