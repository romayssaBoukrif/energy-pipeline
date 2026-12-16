from datetime import UTC, datetime

import pandas as pd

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
