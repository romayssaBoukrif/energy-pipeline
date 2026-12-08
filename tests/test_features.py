import pandas as pd
import pytest

from energy_pipeline.features import build_daily_features, make_target, time_split


@pytest.fixture
def daily_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=30, freq="D").date,
            "mean_mw": [3000.0 + 10 * day for day in range(30)],
            "mean_temperature_c": 10.0,
        }
    )


def test_build_daily_features_uses_past_days(daily_table):
    table = build_daily_features(daily_table.iloc[::-1])
    first = table.iloc[0]

    assert first["date"] == pd.Timestamp("2025-01-08").date()
    assert first["mean_mw_lag1"] == 3060.0
    assert first["mean_mw_lag7"] == 3000.0


def test_time_split_keeps_training_before_test(daily_table):
    table = build_daily_features(daily_table)
    train, test = time_split(table.iloc[::-1], test_days=5)

    assert len(train) == len(table) - 5
    assert len(test) == 5
    assert train["date"].max() < test["date"].min()
    assert test["date"].tolist() == list(pd.date_range("2025-01-26", periods=5, freq="D").date)


def test_make_target_rejects_single_class_test_period(daily_table):
    table = build_daily_features(daily_table)
    train, test = time_split(table, test_days=5)

    with pytest.raises(ValueError, match="test period contains only one class"):
        make_target(train, test)
