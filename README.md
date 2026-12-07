# energy-pipeline

![tests](https://github.com/romayssaBoukrif/energy-pipeline/actions/workflows/tests.yml/badge.svg)

This project cleans and combines electricity data from the PACA region with weather data from Marseille into an hourly dataset.

## Data Sources

- `consumption_paca.csv`: electricity consumption and production data from ODRÉ (éCO2mix).
- `weather_marseille.csv`: hourly weather data from Open-Meteo.

Both files are in the `data/frozen/` directory.

## Installation

Open a terminal at the root of the project.

### Using uv

```bash
uv sync
```

### Using Conda

```bash
conda create -n mlops python=3.12 pip
conda activate mlops
pip install -e . --group dev
```

## Run the Pipeline

```text
ingest -> validate -> transform -> validate -> save
```

Using the frozen data, without an internet connection:

```bash
uv run python -m energy_pipeline.pipeline --source frozen
```

Using the live APIs for the last 10 days:

```bash
uv run python -m energy_pipeline.pipeline --source api --days 10
```

For Conda, activate your environment and omit `uv run`.

The output is saved to `data/processed/energy_hourly.parquet` by default.

The pipeline can be safely re-run: each timestamp appears once, and newly retrieved rows replace existing rows for the same hour.

## Run the Project

Start Python:

```bash
uv run python
```

For Conda, use `python` instead.

Run the following code:

```python
import pandas as pd
from energy_pipeline.config import load_config
from energy_pipeline.transform import (
    clean_consumption,
    clean_weather,
    build_hourly_table,
)

config = load_config()

raw_consumption = pd.read_csv(config.data_dir / "frozen" / "consumption_paca.csv", sep=";")

raw_weather = pd.read_csv(config.data_dir / "frozen" / "weather_marseille.csv")

consumption = clean_consumption(raw_consumption)
weather = clean_weather(raw_weather)

hourly = build_hourly_table(consumption, weather)

print(hourly.head())
print(hourly.shape)
```

Expected result: 18190 rows and 9 columns.

## Run the Tests

Using uv:

```bash
uv run pytest
```

Using Conda:

```bash
python -m pytest
```

## Output Columns

| Column | Meaning |
|---|---|
| timestamp | Date and hour in UTC |
| consumption_mw | Average hourly electricity consumption (MW) |
| solar_mw | Average hourly solar power production (MW) |
| wind_mw | Average hourly wind power production (MW) |
| hydro_mw | Average hourly hydroelectric power production (MW) |
| thermal_mw | Average hourly thermal power production (MW) |
| temperature_c | Temperature (°C) |
| wind_kmh | Wind speed (km/h) |
| humidity_pct | Relative humidity (%) |
