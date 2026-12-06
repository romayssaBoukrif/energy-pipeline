import pandas as pd
import pandera.errors
import pytest

from energy_pipeline.validate import validate_hourly


@pytest.fixture
def hourly_table():
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=2, freq="h", tz="UTC"),
            "consumption_mw": [4000.0, 4100.0],
            "solar_mw": [100.0, 150.0],
            "wind_mw": [50.0, 60.0],
            "hydro_mw": [-20.0, 200.0],
            "thermal_mw": [500.0, 550.0],
            "temperature_c": [10.0, 12.0],
            "wind_kmh": [5.0, 6.0],
            "humidity_pct": [65, 70],
        }
    )


def test_validate_hourly_accepts_valid_table(hourly_table):
    result = validate_hourly(hourly_table)
    expected = hourly_table.astype({"humidity_pct": float})
    pd.testing.assert_frame_equal(result, expected)


def test_validate_hourly_rejects_negative_consumption(hourly_table):
    hourly_table.loc[0, "consumption_mw"] = -40.0
    with pytest.raises(pandera.errors.SchemaErrors) as error:
        validate_hourly(hourly_table)
    failures = error.value.failure_cases
    assert -40.0 in failures.loc[failures["column"] == "consumption_mw", "failure_case"].tolist()
