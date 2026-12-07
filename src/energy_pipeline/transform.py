"""Clean each source, then join them into one hourly table."""

import pandas as pd

# The same timestamp can be published several times; the most reviewed version wins.
NATURE_PRIORITY = {
    "Données définitives": 0,
    "Données consolidées": 1,
    "Données temps réel": 2,
}

CONSUMPTION_RENAME = {
    "consommation": "consumption_mw",
    "solaire": "solar_mw",
    "eolien": "wind_mw",
    "hydraulique": "hydro_mw",
    "thermique": "thermal_mw",
}
WEATHER_RENAME = {
    "temperature_2m": "temperature_c",
    "wind_speed_10m": "wind_kmh",
    "relative_humidity_2m": "humidity_pct",
}
HOURLY_COLUMNS = ["timestamp", *CONSUMPTION_RENAME.values(), *WEATHER_RENAME.values()]


def clean_consumption(raw: pd.DataFrame) -> pd.DataFrame:
    """Return one row per UTC hour with the mean power (MW) over that hour."""
    df = raw.copy()
    df["timestamp"] = pd.to_datetime(df["date_heure"], utc=True)
    for column in CONSUMPTION_RENAME:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["priority"] = df["nature"].map(NATURE_PRIORITY).fillna(len(NATURE_PRIORITY))
    df = df.sort_values(["timestamp", "priority"]).drop_duplicates("timestamp", keep="first")

    df = df.rename(columns=CONSUMPTION_RENAME)
    hourly = (
        df.set_index("timestamp")[list(CONSUMPTION_RENAME.values())]
        .resample("1h")
        .mean()
        .dropna(subset=["consumption_mw"])
        .reset_index()
    )
    return hourly


def clean_weather(raw: pd.DataFrame) -> pd.DataFrame:
    # not modify raw
    df = raw.copy()

    # create timestamp from the column time, in UTC
    df["timestamp"] = pd.to_datetime(df["time"], utc=True)

    # rename the columns
    df = df.rename(columns=WEATHER_RENAME)

    # with WEATHER_RENAME; convert the three weather columns to numbers;
    for column in WEATHER_RENAME.values():
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # drop rows without a temperature
    df = df.dropna(subset=["temperature_c"])

    # drop rows with a negative wind speed
    df = df.loc[df["wind_kmh"].isna() | df["wind_kmh"].ge(0)]

    #  keep one row per timestamp
    df = df.drop_duplicates("timestamp")

    # return only timestamp and the three weather columns,sorted by time
    return (
        df[["timestamp", *WEATHER_RENAME.values()]].sort_values("timestamp").reset_index(drop=True)
    )


def build_hourly_table(consumption: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Join consumption and weather on the hour. Hours missing on one side are dropped."""

    df = consumption.merge(weather, on="timestamp", how="inner", validate="one_to_one")

    return df[HOURLY_COLUMNS].sort_values("timestamp").reset_index(drop=True)
