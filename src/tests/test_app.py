"""Smoke test: the Streamlit app starts and makes a prediction. Skipped without streamlit/pycaret."""
import pytest

pytest.importorskip("streamlit")
pytest.importorskip("pycaret")
from streamlit.testing.v1 import AppTest  # noqa: E402

from importlib.util import find_spec  # noqa: E402

APP = find_spec("air_quality.app").origin   # locate the file without running it


def test_app_starts_and_predicts():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception

    at.button[0].click().run()   # the form's "Predict" button
    assert not at.exception
    shown = [m.value for m in at.error] + [m.value for m in at.success]
    assert any("tomorrow" in text for text in shown)
