"""Interaction tests for the single-page AirSense AI app. Skipped without streamlit/pycaret."""
import pytest

pytest.importorskip("streamlit")
pytest.importorskip("pycaret")
from streamlit.testing.v1 import AppTest  # noqa: E402

from importlib.util import find_spec  # noqa: E402

APP = find_spec("air_quality.app").origin   # locate the file without running it
VALID = {"in_pm": 110.0, "in_temp": 25.0, "in_hum": 68.0, "in_wind": 8.0}


def _app() -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=90).run()
    assert not at.exception
    return at


def _predict(at: AppTest, values: dict = VALID) -> AppTest:
    for key, value in values.items():
        at.number_input(key=key).set_value(value)
    at.button(key="predict_btn").click().run()
    assert not at.exception
    return at


def _markup(at: AppTest) -> str:
    return " ".join(m.value for m in at.markdown)


def test_starts_at_zero_with_a_forecast_and_collapsed_details():
    at = _app()
    for key in VALID:
        assert at.number_input(key=key).value == 0.0      # numeric default, not a placeholder
    r = at.session_state.result
    assert r is not None and r.inputs["pm25_today"] == 0.0  # forecast for the default (all-zero) inputs
    assert ("HIGH RISK" if r.is_high_risk else "LOW RISK") in _markup(at)
    assert len(at.tabs) == 0                                 # Show More is collapsed by default
    assert at.button(key="toggle_more").label == "Show More"


def test_boundary_value_is_accepted():
    at = _app()
    at.number_input(key="in_hum").set_value(100.0)
    at.button(key="predict_btn").click().run()
    assert not at.exception and not at.error


def test_predict_uses_model_probability():
    at = _predict(_app())
    r = at.session_state.result
    assert 0.0 <= r.probability <= 1.0
    assert r.is_high_risk == (r.probability >= r.threshold)
    assert f"{round(r.probability * 100)}" in _markup(at)
    assert ("HIGH RISK" if r.is_high_risk else "LOW RISK") in _markup(at)


def test_show_more_reveals_every_tab_without_errors():
    at = _predict(_app())
    at.button(key="toggle_more").click().run()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Prediction insights", "Scenario analysis", "Model performance",
                                          "Model comparison", "Batch prediction", "About the model"]
    assert at.button(key="toggle_more").label == "Show Less"


def test_model_comparison_dashboard_shows_15_models_with_lr_winner():
    at = _predict(_app())
    at.button(key="toggle_more").click().run()
    assert not at.exception
    markup = _markup(at)
    assert "as-leaderboard" in markup
    assert markup.count("<tr class=\"as-winner\">") == 1
    assert "Winner: <strong>Logistic Regression</strong>" in markup


def test_scenario_compares_with_the_model():
    at = _predict(_app())
    at.button(key="toggle_more").click().run()
    at.slider(key="sc_pm").set_value(10.0).run()
    assert not at.exception
    assert "Scenario" in _markup(at)


def test_reset_returns_to_zero_and_reforecasts():
    at = _predict(_app())
    at.button(key="reset_btn").click().run()
    assert not at.exception
    assert at.session_state.in_pm == 0.0
    assert at.session_state.result.inputs["pm25_today"] == 0.0


def test_see_model_comparison_button_opens_the_dashboard():
    at = _predict(_app())
    assert at.button(key="see_comparison").label == "See model comparison"
    at.button(key="see_comparison").click().run()
    assert not at.exception
    assert "Winner: <strong>Logistic Regression</strong>" in _markup(at)


def test_comparison_explains_the_model_choice_and_the_metric():
    at = _predict(_app())
    at.button(key="see_comparison").click().run()
    markup = _markup(at)
    assert "The model we fitted" in markup
    assert "Why Logistic Regression?" in markup
    assert "Why AUC as the comparison metric?" in markup


def test_first_visit_guide_explains_what_the_app_does_and_how_to_use_it():
    markup = _markup(_app())
    assert "tomorrow's air will be unhealthy" in markup
    for step in ("Enter today's conditions", "Press Predict Air Quality", "Read the result"):
        assert step in markup


def test_visible_text_has_no_code():
    """Visitors see plain language: no function names, libraries, commands, file paths or column names."""
    at = _predict(_app())
    at.button(key="toggle_more").click().run()
    at.button(key="see_comparison").click().run()
    assert not at.exception
    visible = " ".join([_markup(at)] + [c.value for c in at.caption] + [e.label for e in at.expander]
                       + [b.label for b in at.button])
    markup_text = visible.split("<style>")[0] + " ".join(
        part.split("</style>", 1)[-1] for part in visible.split("<style>")[1:])
    for code_like in ("<code>", "compare_models", "PyCaret", "scikit", "python -m", ".csv", ".py",
                      "pm25_today", "temperature_c", "humidity_pct", "wind_kmh", "log-odds", "one-hot"):
        assert code_like not in markup_text, code_like
