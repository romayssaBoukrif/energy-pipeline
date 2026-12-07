"""Key indicators computed from the hourly table. Each KPI is a function with a test."""

import numpy as np
import pandas as pd

LOCAL_TIMEZONE = "Europe/Paris"
RENEWABLE_COLUMNS = ["solar_mw", "wind_mw", "hydro_mw"]
HEATING_THRESHOLD_C = 15.0  # below this daily mean temperature, heating drives consumption
MIN_HOURS_PER_DAY = 20  # a day with fewer hours is incomplete and is left out


def daily_summary(hourly: pd.DataFrame) -> pd.DataFrame:
    """One row per local calendar day.

    Columns: date, hours, mean_mw, peak_mw, peak_hour, energy_gwh, mean_temperature_c,
    renewable_share (regional solar + wind + hydro production divided by consumption).
    """
    df = hourly.copy()
    local = df["timestamp"].dt.tz_convert(LOCAL_TIMEZONE)
    df["date"] = local.dt.date
    df["hour"] = local.dt.hour
    df["renewable_mw"] = df[RENEWABLE_COLUMNS].sum(axis=1)

    grouped = df.groupby("date")
    daily = pd.DataFrame(
        {
            "hours": grouped["consumption_mw"].size(),
            "mean_mw": grouped["consumption_mw"].mean(),
            "peak_mw": grouped["consumption_mw"].max(),
            "peak_hour": df.loc[grouped["consumption_mw"].idxmax(), ["date", "hour"]].set_index(
                "date"
            )["hour"],
            # each row is one hour, so MW summed over hours gives MWh
            "energy_gwh": grouped["consumption_mw"].sum() / 1000,
            "mean_temperature_c": grouped["temperature_c"].mean(),
            "renewable_share": grouped["renewable_mw"].sum() / grouped["consumption_mw"].sum(),
        }
    )
    daily = daily[daily["hours"] >= MIN_HOURS_PER_DAY]
    return daily.reset_index()


def thermosensitivity(daily: pd.DataFrame, threshold_c: float = HEATING_THRESHOLD_C) -> float:
    """Extra mean consumption (MW) for each degree lost below the heating threshold.

    Slope of a straight line fitted on the cold days only, with its sign reversed so that
    the result is positive when cold weather increases consumption.
    """
    cold = daily[daily["mean_temperature_c"] < threshold_c]
    if len(cold) < 2 or cold["mean_temperature_c"].nunique() < 2:
        return float("nan")
    slope, _ = np.polyfit(cold["mean_temperature_c"], cold["mean_mw"], deg=1)
    return float(-slope)


def high_demand_threshold(daily: pd.DataFrame, quantile: float = 0.85) -> float:
    """Daily mean consumption (MW) above which a day counts as a high-demand day."""
    return float(daily["mean_mw"].quantile(quantile))


def weekend_weekday_ratio(daily: pd.DataFrame) -> float:
    """Mean daily consumption on weekends divided by that on weekdays.

    Dates are local calendar dates; weekends are Saturday and Sunday.
    Every retained day has equal weight. The ratio has no unit.
    Return NaN if either group has no mean or the weekday mean is zero.
    """
    day_of_week = pd.to_datetime(daily["date"]).dt.dayofweek
    weekend_mean = daily.loc[day_of_week >= 5, "mean_mw"].mean()
    weekday_mean = daily.loc[day_of_week < 5, "mean_mw"].mean()
    if pd.isna(weekend_mean) or pd.isna(weekday_mean) or weekday_mean == 0:
        return float("nan")
    return float(weekend_mean / weekday_mean)
