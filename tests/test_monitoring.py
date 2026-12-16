import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from energy_pipeline import monitoring
from energy_pipeline.monitoring import completeness, failed_checks, freshness


def hourly(start: str, hours: int) -> pd.DataFrame:
    return pd.DataFrame({"timestamp": pd.date_range(start, periods=hours, freq="1h", tz="UTC")})


def test_freshness_ok_when_recent():
    table = hourly("2026-01-01", 24)  # last row: 1 January, 23:00
    result = freshness(table, now=datetime(2026, 1, 2, 11, 0, tzinfo=UTC))
    assert result["age_hours"] == 12.0
    assert result["ok"]


def test_freshness_fails_when_nine_days_old():
    table = hourly("2026-01-01", 24)
    result = freshness(table, now=datetime(2026, 1, 10, 23, 0, tzinfo=UTC))

    assert result["age_hours"] == 216.0
    assert not result["ok"]


def test_completeness_reports_two_missing_days():
    table = hourly("2026-01-01", 40 * 24)
    gap_start = pd.Timestamp("2026-02-05", tz="UTC")
    gap_end = pd.Timestamp("2026-02-07", tz="UTC")
    table = table.loc[(table["timestamp"] < gap_start) | (table["timestamp"] >= gap_end)]

    result = completeness(table)

    assert result["expected_hours"] == 720
    assert result["missing_hours"] == 48
    assert result["missing_share"] == 0.0667
    assert not result["ok"]


def test_failed_checks_blocks_staleness_but_not_drift():
    summary = {
        "freshness": {"age_hours": 216.0, "ok": False},
        "completeness": {"missing_hours": 0, "ok": True},
        "drift": {"temperature_c": {"drifted": False}},
    }

    problems = failed_checks(summary)

    assert len(problems) == 1
    assert problems[0].startswith("data is stale:")

    summary["freshness"] = {"age_hours": 12.0, "ok": True}
    summary["drift"]["temperature_c"]["drifted"] = True

    assert failed_checks(summary) == []


class LagClassifier:
    def __init__(self):
        self.seen = None

    def predict(self, table):
        self.seen = table.copy()
        return (table["mean_mw_lag1"] > 5000).astype(int).to_numpy()


class ConstantClassifier:
    def __init__(self, value):
        self.value = value

    def predict(self, table):
        return [self.value] * len(table)


class ProfileClusterer:
    def predict(self, table):
        assert len(table) > 0
        assert table.mean(axis=1).to_numpy() == pytest.approx([1.0] * len(table))
        return (table["h19"] > table["h12"]).astype(int).to_numpy()


@pytest.fixture
def exported_models(tmp_path, monkeypatch):
    cards = {
        "high-demand-classifier": {
            "version": 4,
            "params": {"threshold_mw": "5000.0"},
            "metrics": {"precision": 0.8, "recall": 0.9},
        },
        "daily-profile-clusters": {"version": 2, "params": {"n_clusters": "3"}},
    }
    for name, card in cards.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(card), encoding="utf-8")
    estimators = {
        "high-demand-classifier": LagClassifier(),
        "daily-profile-clusters": ProfileClusterer(),
    }
    monkeypatch.setattr(monitoring.joblib, "load", lambda path: estimators[Path(path).stem])
    return tmp_path, estimators


def hourly_for_models(start="2026-01-01", days=40):
    first = pd.Timestamp(start, tz="Europe/Paris")
    local = pd.date_range(first, first + pd.DateOffset(days=days), freq="1h", inclusive="left")
    offsets = (local.tz_localize(None).normalize() - first.tz_localize(None)).days
    demand = [9000.0 if day < 10 else 5200.0 if day in (12, 13, 16) else 4000.0 for day in offsets]
    return pd.DataFrame(
        {
            "timestamp": local.tz_convert("UTC"),
            "consumption_mw": demand,
            "temperature_c": 10.0,
            "solar_mw": 200.0,
            "wind_mw": 100.0,
            "hydro_mw": 300.0,
            "thermal_mw": 500.0,
            "wind_kmh": 15.0,
            "humidity_pct": 60.0,
        }
    )


def test_classification_uses_exported_threshold_and_full_lag_history(exported_models):
    directory, estimators = exported_models
    result = monitoring.classification_performance(
        hourly_for_models(), models_dir=directory, now=datetime(2026, 2, 10, 12, tzinfo=UTC)
    )

    assert result["period"] == ["2026-01-11", "2026-02-09"]
    assert result["model_version"] == 4
    assert result["threshold_mw"] == 5000.0
    assert result["evaluated_days"] == 30
    assert result["actual_positive_days"] == 3
    assert result["predicted_positive_days"] == 4
    assert result["precision"] == 0.25
    assert result["recall"] == 0.3333
    assert result["model_card_metrics"] == {"precision": 0.8, "recall": 0.9}
    assert result["difference_from_card"] == {"precision": -0.55, "recall": -0.5667}
    seen = estimators["high-demand-classifier"].seen
    assert list(seen.columns) == monitoring.features.CLASSIFIER_FEATURES
    assert seen.iloc[0]["mean_mw_lag1"] == 9000.0
    assert seen.iloc[0]["mean_mw_lag7"] == 9000.0


@pytest.mark.parametrize("missing_hours", [2, 24])
def test_classification_missing_days_do_not_shift_calendar_lags(exported_models, missing_hours):
    directory, _ = exported_models
    table = hourly_for_models()
    start = pd.Timestamp("2026-01-21", tz="Europe/Paris")
    missing = table["timestamp"].between(
        start, start + pd.DateOffset(hours=missing_hours), inclusive="left"
    )
    result = monitoring.classification_performance(
        table.loc[~missing], models_dir=directory, now=datetime(2026, 2, 10, 12, tzinfo=UTC)
    )

    assert result["period"] == ["2026-01-11", "2026-02-09"]
    assert result["evaluated_days"] == 27
    assert result["excluded_days"] == 3


def test_classification_keeps_fixed_window_when_last_past_day_is_incomplete(exported_models):
    directory, _ = exported_models
    table = hourly_for_models().iloc[:-2]
    result = monitoring.classification_performance(
        table, models_dir=directory, now=datetime(2026, 2, 10, 12, tzinfo=UTC)
    )

    assert result["period"] == ["2026-01-11", "2026-02-09"]
    assert result["evaluated_days"] == 29
    assert result["excluded_days"] == 1


def test_classification_excludes_today_even_if_some_measurements_exist(exported_models):
    directory, _ = exported_models
    table = pd.concat(
        [hourly_for_models(), hourly_for_models("2026-02-10", 1).iloc[:6]], ignore_index=True
    )
    result = monitoring.classification_performance(
        table, models_dir=directory, now=datetime(2026, 2, 10, 12, tzinfo=UTC)
    )

    assert result["period"] == ["2026-01-11", "2026-02-09"]
    assert result["evaluated_days"] == 30


@pytest.mark.parametrize(
    ("start", "now"),
    [
        ("2026-03-01", datetime(2026, 4, 10, 12, tzinfo=UTC)),
        ("2026-10-01", datetime(2026, 11, 10, 12, tzinfo=UTC)),
    ],
)
def test_classification_accepts_complete_days_at_clock_changes(exported_models, start, now):
    directory, _ = exported_models
    result = monitoring.classification_performance(
        hourly_for_models(start), models_dir=directory, now=now
    )

    assert result["evaluated_days"] == 30
    assert result["excluded_days"] == 0


@pytest.mark.parametrize(
    ("actual_high_days", "predicted_class", "precision", "recall"),
    [(False, 0, None, None), (False, 1, 0.0, None), (True, 0, None, 0.0)],
)
def test_classification_marks_undefined_metrics_as_unavailable(
    exported_models, actual_high_days, predicted_class, precision, recall
):
    directory, estimators = exported_models
    estimators["high-demand-classifier"] = ConstantClassifier(predicted_class)
    table = hourly_for_models()
    if not actual_high_days:
        table["consumption_mw"] = 4000.0
    result = monitoring.classification_performance(
        table, models_dir=directory, now=datetime(2026, 2, 10, 12, tzinfo=UTC)
    )

    assert result["precision"] == precision
    assert result["recall"] == recall
    assert result["notes"]
    json.dumps(result, allow_nan=False)


def test_classification_handles_a_window_without_usable_features(exported_models):
    directory, _ = exported_models
    result = monitoring.classification_performance(
        hourly_for_models(days=3),
        models_dir=directory,
        now=datetime(2026, 1, 4, 12, tzinfo=UTC),
    )

    assert result["evaluated_days"] == 0
    assert result["excluded_days"] == 30
    assert result["precision"] is None
    assert result["recall"] is None


def clustering_table(start, midday_days):
    table = hourly_for_models(start, 30)
    local = table["timestamp"].dt.tz_convert("Europe/Paris")
    offsets = (local.dt.tz_localize(None).dt.normalize() - pd.Timestamp(start)).dt.days
    midday = offsets < midday_days
    peak = (midday & local.dt.hour.eq(12)) | (~midday & local.dt.hour.eq(19))
    table["consumption_mw"] = 1000.0
    table.loc[peak, "consumption_mw"] = 2000.0
    return table


def test_clustering_compares_period_shares_and_includes_absent_clusters(exported_models):
    directory, _ = exported_models
    table = pd.concat(
        [clustering_table("2025-01-11", 20), clustering_table("2026-01-11", 5)],
        ignore_index=True,
    )
    result = monitoring.clustering_distribution(
        table, models_dir=directory, now=datetime(2026, 2, 10, 12, tzinfo=UTC)
    )

    assert result["model_version"] == 2
    assert result["n_clusters"] == 3
    assert result["current"]["period"] == ["2026-01-11", "2026-02-09"]
    assert result["reference"]["period"] == ["2025-01-11", "2025-02-09"]
    assert result["current"]["evaluated_days"] == result["reference"]["evaluated_days"] == 30
    assert result["current"]["shares"] == pytest.approx({"0": 5 / 30, "1": 25 / 30, "2": 0})
    assert result["reference"]["shares"] == pytest.approx({"0": 20 / 30, "1": 10 / 30, "2": 0})
    assert sum(result["current"]["shares"].values()) == pytest.approx(1.0)


def test_clustering_reports_coverage_and_uses_only_complete_profiles(exported_models):
    directory, _ = exported_models
    table = clustering_table("2026-01-11", 5)
    missing = pd.Timestamp("2026-02-08 10:00", tz="Europe/Paris")
    table = table.loc[table["timestamp"] != missing]
    result = monitoring.clustering_distribution(
        table, models_dir=directory, now=datetime(2026, 2, 10, 12, tzinfo=UTC)
    )

    assert result["current"]["evaluated_days"] == 29
    assert result["current"]["excluded_days"] == 1
    assert result["current"]["shares"] == pytest.approx({"0": 5 / 29, "1": 24 / 29, "2": 0})
    assert result["reference"]["evaluated_days"] == 0
    assert result["reference"]["shares"] == {"0": None, "1": None, "2": None}


def test_run_writes_classification_and_clustering_to_json(tmp_path, monkeypatch):
    table = hourly_for_models()
    classification = {"precision": None, "recall": 0.5}
    clustering = {"current": {"shares": {"0": 0.25, "1": 0.75}}}
    monkeypatch.setattr(monitoring, "load_config", lambda: SimpleNamespace(data_dir=tmp_path))
    monkeypatch.setattr(monitoring.pd, "read_parquet", lambda path: table)
    monkeypatch.setattr(monitoring, "drift_report", lambda *args: {})
    monkeypatch.setattr(
        monitoring, "classification_performance", lambda *args, **kwargs: classification
    )
    monkeypatch.setattr(monitoring, "clustering_distribution", lambda *args, **kwargs: clustering)

    result = monitoring.run(reports_dir=tmp_path, now=datetime(2026, 2, 10, 12, tzinfo=UTC))
    saved = json.loads((tmp_path / "monitoring.json").read_text(encoding="utf-8"))

    assert saved["classification"] == classification
    assert saved["clustering"] == clustering
    assert "freshness" in result and "completeness" in result and "drift" in result
