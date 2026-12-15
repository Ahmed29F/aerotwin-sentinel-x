"""End-to-end tests for the aerotwin CLI commands."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from aerotwin.cli import main
from aerotwin.storage.registry import ExperimentRegistry

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_YAML = REPO_ROOT / "configs" / "default_quadrotor.yaml"


def test_cli_status(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["status"])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "world=NED" in captured.out
    assert "body=FRD" in captured.out
    assert "9.80665" in captured.out


def test_cli_dry_run_records_completed_experiment(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_path = tmp_path / "cli_test.db"
    exit_code = main(
        [
            "dry-run",
            "--config",
            str(DEFAULT_YAML),
            "--seed",
            "77",
            "--duration",
            "0.5",
            "--db",
            str(db_path),
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "Dry-Run Summary" in captured.out

    registry = ExperimentRegistry(db_path=db_path)
    runs = registry.list_runs(limit=5)
    assert len(runs) == 1
    record = runs[0]
    assert record.status == "completed"
    assert record.seed == 77
    metrics = json.loads(record.metrics_json or "{}")
    assert metrics["total_ticks"] == 200
    assert metrics["counts"] == {
        "physics": 200,
        "imu": 100,
        "baro": 25,
        "gps": 5,
        "telemetry": 20,
    }
