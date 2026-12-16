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

## Application

Run this command from the project root to start the Streamlit dashboard.

```bash
uv run streamlit run app/streamlit_app.py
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

## Automation

- **Checks on every push and pull request:** the [tests workflow](https://github.com/romayssaBoukrif/energy-pipeline/actions/workflows/tests.yml) runs Ruff linting, checks formatting, and executes the pytest test suite.
- **Daily data refresh:** the [refresh data workflow](https://github.com/romayssaBoukrif/energy-pipeline/actions/workflows/refresh.yml) is scheduled every day at **05:17 UTC** (`17 5 * * *`). It retrieves the last 10 days from the APIs and updates `data/processed/energy_hourly.parquet`. If the table or `reports/monitoring.json` changes, `github-actions[bot]` commits the staged files with the message `Refresh data YYYY-MM-DD`. If neither file changes, the log shows `No new data.` and no commit is created.

View results in the repository's [Actions tab](https://github.com/romayssaBoukrif/energy-pipeline/actions). Select `tests` or `refresh data`, open a run, then its job and individual steps to read the logs. Data refresh commits appear in the history of the branch used for the run.

To start a refresh manually, open **Actions > refresh data > Run workflow** and select the branch. Scheduled runs use the default branch and can start later than the configured time.

## Monitoring

The hourly table is monitored for:

- **Freshness:** the latest row must be no more than **72 hours** old.
- **Completeness:** no more than **2%** of the expected hours may be missing from the last **30 days** of the table.
- **Drift:** consumption, temperature, wind, humidity and solar production are compared with the same period one year earlier. The score is a normalised Wasserstein distance; values above **0.1** are flagged for investigation.

Run the monitoring locally from the project root:

```bash
uv run python -m energy_pipeline.monitoring
```

This writes `reports/monitoring.html` and `reports/monitoring.json`. Add `--check` to exit with code 1 if freshness or completeness fails. Drift alone does not fail the check.

The daily refresh workflow runs monitoring after the pipeline. A red run means a step failed: open its logs to see the reason. Monitoring messages starting with `CHECK FAILED` indicate that the data is too old or too many hours are missing.

The full HTML report is available in Actions as the `monitoring-report` artifact for **14 days**. The small JSON summary is saved in the repository and displayed in the application's Monitoring tab. The upload and commit steps use `if: always()` to retain the results even when the monitoring check fails.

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
