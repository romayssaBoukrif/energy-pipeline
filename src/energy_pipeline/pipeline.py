"""Run the whole pipeline with one command:

python -m energy_pipeline.pipeline --source frozen
python -m energy_pipeline.pipeline --source api --days 10
"""

import argparse
import logging
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pandera.errors

from energy_pipeline import ingest, transform, validate
from energy_pipeline.config import load_config

logger = logging.getLogger("energy_pipeline")
OUTPUT_NAME = "energy_hourly.parquet"


def merge_with_existing(new: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    """Merge by timestamp, keeping new rows and returning them sorted."""
    merged = new
    if output_path.exists():
        existing = pd.read_parquet(output_path)
        merged = pd.concat([existing, new], ignore_index=True)
    return (
        merged.drop_duplicates("timestamp", keep="last")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )


def run(source: str, data_dir: Path, days: int = 10) -> Path:
    """Ingest, validate, transform, validate again, save. Returns the path of the output file."""
    data_dir = Path(data_dir)
    config = load_config()
    if source == "frozen":
        raw_consumption, raw_weather = ingest.load_frozen(data_dir)
    elif source == "api":
        today = datetime.now(UTC).date()
        start = today - timedelta(days=days)
        raw_consumption = ingest.fetch_consumption(start, today, config.region_code)
        raw_weather = ingest.fetch_weather(start, today, config.latitude, config.longitude)
    else:
        raise ValueError(f"Unknown source {source!r}: use 'frozen' or 'api'")
    logger.info(
        "ingest: %d consumption rows, %d weather rows (source=%s)",
        len(raw_consumption),
        len(raw_weather),
        source,
    )

    validate.validate_consumption(raw_consumption)
    logger.info("validate: raw consumption is valid")

    consumption = transform.clean_consumption(raw_consumption)
    weather = transform.clean_weather(raw_weather)
    hourly = transform.build_hourly_table(consumption, weather)
    logger.info(
        "transform: %d hourly rows from %s to %s",
        len(hourly),
        hourly["timestamp"].min(),
        hourly["timestamp"].max(),
    )

    output_path = data_dir / "processed" / OUTPUT_NAME
    result = merge_with_existing(hourly, output_path)
    result = validate.validate_hourly(result)
    logger.info("validate: hourly table is valid")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output_path, index=False)
    logger.info("save: %d rows written to %s", len(result), output_path)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the hourly energy table.")
    parser.add_argument("--source", choices=["frozen", "api"], default="frozen")
    parser.add_argument("--days", type=int, default=10, help="days to fetch when --source api")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        run(args.source, load_config().data_dir, days=args.days)
    except pandera.errors.SchemaErrors as error:
        problems = error.failure_cases[["column", "check", "failure_case"]]
        logger.error(
            "validation failed, nothing was saved. %d problem(s), first ones:\n%s",
            len(problems),
            problems.head(10).to_string(index=False),
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
