"""Smoke tests: the Streamlit app starts, every page renders and a forecast can be made.

Skipped without streamlit/pycaret.
"""
import pytest

pytest.importorskip("streamlit")
pytest.importorskip("pycaret")
from streamlit.testing.v1 import AppTest  # noqa: E402

from importlib.util import find_spec  # noqa: E402

APP = find_spec("air_quality.app").origin   # locate the file without running it
PAGES = ["overview", "predict", "explain", "scenario", "history", "alerts", "model"]


def _app() -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    return at


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders(page):
    at = _app()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception


def test_forecast_updates_prediction():
    at = _app()
    at.sidebar.radio[0].set_value("predict").run()
    at.number_input(key="f_pm").set_value(150.0)
    at.button(key="predict_btn").click().run()
    assert not at.exception
    assert at.session_state.inputs["pm25_today"] == 150.0
    shown = " ".join(m.value for m in at.markdown)
    assert "HIGH RISK tomorrow" in shown
