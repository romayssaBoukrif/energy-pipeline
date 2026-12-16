"""Watch the data: is it fresh, is it complete, has it drifted?

python -m energy_pipeline.monitoring            write reports/monitoring.html and .json
python -m energy_pipeline.monitoring --check    same, and exit with code 1 if a check fails
"""

import argparse
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset, DataSummaryPreset
from sklearn.metrics import precision_score, recall_score

from energy_pipeline import features, kpis
from energy_pipeline.config import PROJECT_ROOT, load_config
from energy_pipeline.pipeline import OUTPUT_NAME

logger = logging.getLogger("energy_pipeline")
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"

MAX_AGE_HOURS = 72  # older than this, the table is called stale
MAX_MISSING_HOURS_SHARE = 0.02  # share of hours absent from the last 30 days
CURRENT_DAYS = 30  # the recent period that is examined
MONITORED_COLUMNS = ["consumption_mw", "temperature_c", "wind_kmh", "humidity_pct", "solar_mw"]
DRIFT_METHOD = "wasserstein"  # a distance between the two distributions: larger = more drift


def freshness(hourly: pd.DataFrame, now: datetime | None = None) -> dict:
    """Age of the most recent row, in hours."""
    now = now or datetime.now(UTC)
    last = hourly["timestamp"].max()
    age_hours = (pd.Timestamp(now) - last).total_seconds() / 3600
    return {
        "last_timestamp": last.isoformat(),
        "age_hours": round(age_hours, 1),
        "ok": age_hours <= MAX_AGE_HOURS,
    }


def completeness(hourly: pd.DataFrame, days: int = CURRENT_DAYS) -> dict:
    """Share of hours missing from the last `days` days of the table."""
    end = hourly["timestamp"].max()
    expected = pd.date_range(end - pd.Timedelta(days=days) + pd.Timedelta(hours=1), end, freq="1h")
    present = hourly.loc[hourly["timestamp"] >= expected[0], "timestamp"].nunique()
    missing_share = 1 - present / len(expected)
    return {
        "expected_hours": len(expected),
        "missing_hours": len(expected) - present,
        "missing_share": round(missing_share, 4),
        "ok": missing_share <= MAX_MISSING_HOURS_SHARE,
    }


def split_reference_current(
    hourly: pd.DataFrame, days: int = CURRENT_DAYS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Current = the last `days` days. Reference = the same calendar days one year earlier.

    Comparing December with July would always "drift": the weather has seasons. Comparing a
    period with the same period of the previous year asks a fairer question.
    """
    end = hourly["timestamp"].max()
    start = end - pd.Timedelta(days=days)
    current = hourly[hourly["timestamp"] > start]
    one_year = pd.Timedelta(days=365)
    reference = hourly[
        (hourly["timestamp"] > start - one_year) & (hourly["timestamp"] <= end - one_year)
    ]
    return reference, current


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, html_path: Path) -> dict:
    """Run Evidently on the monitored columns, save the HTML page, return drift per column."""
    # The method is chosen explicitly. Left alone, Evidently picks a test according to the
    # number of rows, and the meaning of the score changes with it (a p-value is "drift when
    # small", a distance is "drift when large").
    report = Report(
        [DataDriftPreset(columns=MONITORED_COLUMNS, method=DRIFT_METHOD), DataSummaryPreset()]
    )
    snapshot = report.run(current[MONITORED_COLUMNS], reference[MONITORED_COLUMNS])
    html_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(html_path))

    drifted = {}
    for metric in snapshot.dict()["metrics"]:
        config = metric.get("config", {})
        if str(config.get("type", "")).endswith("ValueDrift"):
            value, threshold = float(metric["value"]), float(config["threshold"])
            drifted[config["column"]] = {
                "score": round(value, 4),
                "threshold": threshold,
                "drifted": value > threshold,
            }
    return drifted


def _model_period(hourly: pd.DataFrame, days: int, now: datetime | None):
    if days <= 0 or hourly.empty:
        raise ValueError("A non-empty hourly table and a positive number of days are required.")
    last_day = hourly["timestamp"].max().tz_convert(kpis.LOCAL_TIMEZONE)
    last_day = last_day.tz_localize(None).normalize() + pd.DateOffset(days=1)
    today = pd.Timestamp(now or datetime.now(UTC))
    today = today.tz_convert(kpis.LOCAL_TIMEZONE).tz_localize(None).normalize()
    end = min(last_day, today)
    return end - pd.DateOffset(days=days), end


def _classification_features(hourly: pd.DataFrame) -> pd.DataFrame:
    local = hourly["timestamp"].dt.tz_convert(kpis.LOCAL_TIMEZONE)
    calendar = pd.date_range(local.min().normalize(), local.max().normalize(), freq="D")
    expected = pd.Series(
        [(day + pd.DateOffset(days=1) - day).total_seconds() / 3600 for day in calendar],
        index=calendar.date,
    )
    counts = hourly.groupby(local.dt.date)["timestamp"].agg(["size", "nunique"])
    complete = counts["size"].eq(expected) & counts["nunique"].eq(expected)
    daily = kpis.daily_summary(hourly).set_index("date").reindex(calendar.date)
    daily.index.name = "date"
    daily.loc[~complete, ["mean_mw", "mean_temperature_c"]] = float("nan")
    return features.build_daily_features(daily.reset_index())


def classification_performance(
    hourly: pd.DataFrame,
    models_dir: Path = MODELS_DIR,
    days: int = CURRENT_DAYS,
    now: datetime | None = None,
) -> dict:
    card = json.loads((models_dir / "high-demand-classifier.json").read_text(encoding="utf-8"))
    threshold = float(card["params"]["threshold_mw"])
    start, end = _model_period(hourly, days, now)
    table = _classification_features(hourly)
    dates = pd.to_datetime(table["date"])
    recent = table.loc[(dates >= start) & (dates < end)]
    actual = (recent["mean_mw"] > threshold).astype(int)
    predicted = pd.Series(index=recent.index, dtype=int)
    if not recent.empty:
        classifier = joblib.load(models_dir / "high-demand-classifier.joblib")
        predicted = pd.Series(
            classifier.predict(recent[features.CLASSIFIER_FEATURES]), index=recent.index
        )
    actual_positive_days = int(actual.sum())
    predicted_positive_days = int(predicted.sum())
    precision = (
        float(precision_score(actual, predicted, zero_division=0))
        if predicted_positive_days
        else None
    )
    recall = (
        float(recall_score(actual, predicted, zero_division=0)) if actual_positive_days else None
    )
    scores = {"precision": precision, "recall": recall}
    reference = {name: float(card["metrics"][name]) for name in scores}
    notes = []
    if recent.empty:
        notes.append("No usable completed days in this period.")
    if precision is None:
        notes.append("Precision is unavailable: no days were predicted as high-demand.")
    if recall is None:
        notes.append("Recall is unavailable: no actual high-demand days in this period.")
    return {
        "model_version": card["version"],
        "threshold_mw": threshold,
        "period": [str(start.date()), str((end - pd.DateOffset(days=1)).date())],
        "expected_days": days,
        "evaluated_days": len(recent),
        "excluded_days": days - len(recent),
        "actual_positive_days": actual_positive_days,
        "predicted_positive_days": predicted_positive_days,
        **{name: round(value, 4) if value is not None else None for name, value in scores.items()},
        "model_card_metrics": reference,
        "difference_from_card": {
            name: round(value - reference[name], 4) if value is not None else None
            for name, value in scores.items()
        },
        "notes": notes,
    }


def clustering_distribution(
    hourly: pd.DataFrame,
    models_dir: Path = MODELS_DIR,
    days: int = CURRENT_DAYS,
    now: datetime | None = None,
) -> dict:
    card = json.loads((models_dir / "daily-profile-clusters.json").read_text(encoding="utf-8"))
    model = joblib.load(models_dir / "daily-profile-clusters.joblib")
    n_clusters = int(card["params"]["n_clusters"])
    start, end = _model_period(hourly, days, now)
    profiles = features.daily_profiles(hourly)
    profiles.index = pd.to_datetime(profiles.index)
    periods = {}
    for name, shift in (("current", 0), ("reference", 365)):
        period_start = start - pd.DateOffset(days=shift)
        period_end = end - pd.DateOffset(days=shift)
        sample = profiles.loc[(profiles.index >= period_start) & (profiles.index < period_end)]
        labels = pd.Series(dtype=int)
        if not sample.empty:
            labels = pd.Series(model.predict(sample))
        counts = labels.value_counts().reindex(range(n_clusters), fill_value=0)
        periods[name] = {
            "period": [
                str(period_start.date()),
                str((period_end - pd.DateOffset(days=1)).date()),
            ],
            "expected_days": days,
            "evaluated_days": len(sample),
            "excluded_days": days - len(sample),
            "counts": {str(cluster): int(count) for cluster, count in counts.items()},
            "shares": {
                str(cluster): float(count / len(sample)) if len(sample) else None
                for cluster, count in counts.items()
            },
        }
    return {"model_version": card["version"], "n_clusters": n_clusters, **periods}


def run(reports_dir: Path = REPORTS_DIR, now: datetime | None = None) -> dict:
    """Compute every check, write reports/monitoring.html and reports/monitoring.json."""
    hourly = pd.read_parquet(load_config().data_dir / "processed" / OUTPUT_NAME)
    reference, current = split_reference_current(hourly)
    summary = {
        "generated_at": (now or datetime.now(UTC)).isoformat(timespec="seconds"),
        "rows": len(hourly),
        "freshness": freshness(hourly, now),
        "completeness": completeness(hourly),
        "reference_period": [str(reference["timestamp"].min()), str(reference["timestamp"].max())],
        "current_period": [str(current["timestamp"].min()), str(current["timestamp"].max())],
        "drift": drift_report(reference, current, reports_dir / "monitoring.html"),
        "classification": classification_performance(hourly, now=now),
        "clustering": clustering_distribution(hourly, now=now),
    }
    (reports_dir / "monitoring.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def failed_checks(summary: dict) -> list[str]:
    """The checks that must stop the scheduled workflow. Drift is reported, not blocking."""
    problems = []
    if not summary["freshness"]["ok"]:
        problems.append(f"data is stale: last row is {summary['freshness']['age_hours']} h old")
    if not summary["completeness"]["ok"]:
        problems.append(f"{summary['completeness']['missing_hours']} hours missing in 30 days")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description="Monitor the hourly table.")
    parser.add_argument("--check", action="store_true", help="exit with code 1 if a check fails")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    summary = run()
    logger.info("freshness: %s", summary["freshness"])
    logger.info("completeness: %s", summary["completeness"])
    for column, result in summary["drift"].items():
        logger.info("drift %s: %s", column, result)

    logger.info("classification: %s", summary["classification"])
    logger.info("clustering: %s", summary["clustering"])

    problems = failed_checks(summary)
    for problem in problems:
        logger.error("CHECK FAILED: %s", problem)
    if args.check and problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
