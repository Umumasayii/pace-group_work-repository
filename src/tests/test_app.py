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


def test_starts_with_empty_state_and_collapsed_details():
    at = _app()
    assert at.session_state.result is None
    assert "Your forecast will appear here." in _markup(at)
    assert len(at.tabs) == 0                              # Show More is collapsed by default
    assert at.button(key="toggle_more").label == "Show More"


def test_empty_form_shows_validation_errors():
    at = _app()
    at.button(key="predict_btn").click().run()
    assert at.session_state.result is None
    assert len(at.error) == 4                             # one message per missing numeric input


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
                                          "Batch prediction", "About the model"]
    assert at.button(key="toggle_more").label == "Show Less"


def test_scenario_compares_with_the_model():
    at = _predict(_app())
    at.button(key="toggle_more").click().run()
    at.slider(key="sc_pm").set_value(10.0).run()
    assert not at.exception
    assert "Scenario" in _markup(at)


def test_reset_clears_inputs_and_forecast():
    at = _predict(_app())
    at.button(key="reset_btn").click().run()
    assert at.session_state.result is None
    assert at.session_state.in_pm is None
