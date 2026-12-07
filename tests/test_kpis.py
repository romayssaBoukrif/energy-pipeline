import pandas as pd
import pytest

from energy_pipeline.kpis import daily_summary, thermosensitivity, weekend_weekday_ratio


def hourly_day(day: str, consumption: list[float], temperature: float = 10.0) -> pd.DataFrame:
    """24 hours of one local (Paris) day, given as 24 consumption values."""
    local = pd.date_range(day, periods=24, freq="1h", tz="Europe/Paris")
    return pd.DataFrame(
        {
            "timestamp": local.tz_convert("UTC"),
            "consumption_mw": consumption,
            "solar_mw": 100.0,
            "wind_mw": 50.0,
            "hydro_mw": 350.0,
            "thermal_mw": 0.0,
            "temperature_c": temperature,
            "wind_kmh": 10.0,
            "humidity_pct": 60.0,
        }
    )


def test_daily_summary_peak_energy_and_share():
    consumption = [2000.0] * 24
    consumption[19] = 4000.0  # peak at 19:00 local time
    daily = daily_summary(hourly_day("2025-01-15", consumption))

    assert len(daily) == 1
    row = daily.iloc[0]
    assert row["peak_mw"] == 4000.0
    assert row["peak_hour"] == 19
    assert row["energy_gwh"] == pytest.approx(50.0)  # 23 * 2000 + 4000 MWh
    assert row["renewable_share"] == pytest.approx(24 * 500 / 50_000)


def test_daily_summary_uses_local_summer_day():
    daily = daily_summary(hourly_day("2025-07-01", [2000.0] * 24))

    assert len(daily) == 1
    row = daily.iloc[0]
    assert row["date"] == pd.Timestamp("2025-07-01").date()
    assert row["hours"] == 24
    assert row["energy_gwh"] == pytest.approx(48.0)


def test_daily_summary_drops_incomplete_day():
    hourly = hourly_day("2025-01-15", [2000.0] * 24).iloc[:5]

    assert daily_summary(hourly).empty


def test_thermosensitivity_uses_only_cold_days():
    daily = pd.DataFrame(
        {
            "mean_temperature_c": [0, 5, 10, 25],
            "mean_mw": [5000, 4500, 4000, 9999],
        }
    )

    # The fourth day is above the 15 C heating threshold and is excluded.
    assert thermosensitivity(daily) == pytest.approx(100.0)


def test_weekend_weekday_ratio_compares_daily_means():
    daily = pd.DataFrame(
        {
            "date": pd.date_range("2025-01-03", periods=5, freq="D").date,
            "mean_mw": [5000.0, 3500.0, 4500.0, 6000.0, 4000.0],
        }
    )

    # Two weekend days average 4000 MW; three weekdays average 5000 MW.
    assert weekend_weekday_ratio(daily) == pytest.approx(0.8)
