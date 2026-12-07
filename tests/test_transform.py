import pandas as pd

from energy_pipeline.transform import clean_consumption, clean_weather


def raw_consumption(rows):
    df = pd.DataFrame(rows, columns=["date_heure", "nature", "consommation"])
    for column in ["thermique", "eolien", "solaire", "hydraulique"]:
        df[column] = 10

    return df


def test_clean_consumption_averages_within_the_hour():
    raw = raw_consumption(
        [
            ("2025-01-01T00:00:00+00:00", "Données définitives", 3000),
            ("2025-01-01T00:30:00+00:00", "Données définitives", 4000),
        ]
    )
    assert clean_consumption(raw).loc[0, "consumption_mw"] == 3500.0


def test_clean_consumption_prefers_consolidated():
    raw = pd.DataFrame(
        {
            "date_heure": ["2025-01-01T10:00:00Z", "2025-01-01T10:00:00Z"],
            "consommation": [9999, 3000],
            "nature": ["Données temps réel", "Données consolidées"],
            "solaire": [100, 100],
            "eolien": [200, 200],
            "hydraulique": [500, 500],
            "thermique": [50, 50],
        }
    )

    result = clean_consumption(raw)

    assert len(result) == 1
    assert result.iloc[0]["consumption_mw"] == 3000


def test_clean_consumption_converts_text_numbers():
    raw = pd.DataFrame(
        {
            "date_heure": ["2025-01-01T10:00:00Z"],
            "consommation": ["3000"],
            "nature": ["Données consolidées"],
            "solaire": [100],
            "eolien": [200],
            "hydraulique": [500],
            "thermique": [50],
        }
    )

    result = clean_consumption(raw)

    assert result.iloc[0]["consumption_mw"] == 3000.0


def test_clean_consumption_dst():
    timestamps = pd.date_range(
        start="2025-03-30T00:00",
        end="2025-03-30T23:30",
        freq="30min",
        tz="UTC",
    )

    raw = pd.DataFrame(
        {
            "date_heure": timestamps,
            "consommation": 3000,
            "nature": "Données consolidées",
            "solaire": 100,
            "eolien": 200,
            "hydraulique": 500,
            "thermique": 50,
        }
    )

    result = clean_consumption(raw)

    assert len(result) == 24
    assert result["timestamp"].nunique() == 24


def test_clean_weather_drops_negative_wind_speeds():
    raw = pd.DataFrame(
        {
            "time": [
                "2025-01-01T00:00:00Z",
                "2025-01-01T00:00:00Z",
                "2025-01-01T01:00:00Z",
                "2025-01-01T02:00:00Z",
                "2025-01-01T03:00:00Z",
            ],
            "temperature_2m": [10, 11, 12, 13, 14],
            "wind_speed_10m": ["-3", "0", "12.5", None, "-1"],
            "relative_humidity_2m": [60, 61, 62, 63, 64],
        }
    )
    expected = pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=3, freq="h", tz="UTC"),
            "temperature_c": [11, 12, 13],
            "wind_kmh": [0.0, 12.5, float("nan")],
            "humidity_pct": [61, 62, 63],
        }
    )

    pd.testing.assert_frame_equal(clean_weather(raw), expected)
