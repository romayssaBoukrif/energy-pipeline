from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
TABLE = APP.parents[1] / "data" / "processed" / "energy_hourly.parquet"


@pytest.mark.skipif(not TABLE.exists(), reason="the hourly table has not been built")
def test_app_starts_without_error():
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    assert app.title[0].value.startswith("Electricity")
    assert len(app.tabs) == 4
