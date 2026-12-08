"""Turn the daily and hourly tables into inputs for the models of TP4."""

import pandas as pd

from energy_pipeline.kpis import LOCAL_TIMEZONE

CLASSIFIER_FEATURES = [
    "mean_temperature_c",
    "temperature_lag1",
    "mean_mw_lag1",
    "mean_mw_lag7",
    "day_of_week",
    "month",
    "is_weekend",
]


def build_daily_features(daily: pd.DataFrame) -> pd.DataFrame:
    """One row per day with what is known on the morning of that day, plus mean_mw (the outcome).

    Lagged columns use previous days only. The day's own temperature stands for the weather
    forecast that would be available in real use.
    """
    df = daily.sort_values("date").reset_index(drop=True).copy()
    dates = pd.to_datetime(df["date"])
    df["day_of_week"] = dates.dt.dayofweek
    df["month"] = dates.dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["temperature_lag1"] = df["mean_temperature_c"].shift(1)
    df["mean_mw_lag1"] = df["mean_mw"].shift(1)
    df["mean_mw_lag7"] = df["mean_mw"].shift(7)
    df = df.dropna(subset=CLASSIFIER_FEATURES)
    return df[["date", *CLASSIFIER_FEATURES, "mean_mw"]].reset_index(drop=True)


def time_split(features: pd.DataFrame, test_days: int = 365) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on the past, test on the most recent days. Never shuffle time-ordered data.

    The default test period is a full year, so that it contains every season. A shorter
    period could miss winter entirely and contain no high-demand day at all.
    """
    if not 0 < test_days < len(features):
        raise ValueError(f"test_days must be between 1 and {len(features) - 1}")
    ordered = features.sort_values("date")
    return ordered.iloc[:-test_days], ordered.iloc[-test_days:]


def make_target(
    train: pd.DataFrame, test: pd.DataFrame, quantile: float = 0.85
) -> tuple[pd.Series, pd.Series, float]:
    """Label high-demand days. The threshold comes from the training period only."""
    threshold = float(train["mean_mw"].quantile(quantile))
    if (test["mean_mw"] > threshold).nunique() < 2:
        raise ValueError(
            "The test period contains only one class: no model can be evaluated on it. "
            "Use a longer test period (it must include both high-demand and ordinary days)."
        )
    return (
        (train["mean_mw"] > threshold).astype(int),
        (test["mean_mw"] > threshold).astype(int),
        threshold,
    )


def daily_profiles(hourly: pd.DataFrame) -> pd.DataFrame:
    """One row per local day, 24 columns h00..h23: consumption divided by the day's mean.

    Dividing by the mean keeps the shape of the day and removes its level, so a cold weekday
    and a mild weekday with the same rhythm look alike. Days without exactly 24 local hours
    (clock changes, gaps) are left out.
    """
    df = hourly[["timestamp", "consumption_mw"]].copy()
    local = df["timestamp"].dt.tz_convert(LOCAL_TIMEZONE)
    df["date"] = local.dt.date
    df["hour"] = local.dt.hour
    table = df.pivot_table(index="date", columns="hour", values="consumption_mw", aggfunc="mean")
    counts = df.groupby("date")["hour"].agg(["size", "nunique"])
    complete = counts[(counts["size"] == 24) & (counts["nunique"] == 24)].index
    table = table.loc[table.index.isin(complete)].dropna()
    table = table.div(table.mean(axis=1), axis=0)
    table.columns = [f"h{hour:02d}" for hour in table.columns]
    return table
