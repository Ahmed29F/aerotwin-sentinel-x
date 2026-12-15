"""Tests for SQLite ExperimentRegistry persistence and error handling."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from aerotwin.core.config import ExperimentConfig
from aerotwin.storage.registry import ExperimentRegistry

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_YAML = REPO_ROOT / "configs" / "default_quadrotor.yaml"


def test_registry_lifecycle_and_reopen_persistence(tmp_path: Path) -> None:
    db_path = tmp_path / "runs" / "registry.db"
    cfg = ExperimentConfig.from_yaml(DEFAULT_YAML)

    reg_a = ExperimentRegistry(db_path=db_path)
    run_id = reg_a.start_run(config=cfg, git_commit="abc1234", artifact_path="runs/run1.json")
    running = reg_a.get_run(run_id)
    assert running is not None
    assert running.status == "running"
    assert running.config_sha256 == cfg.sha256()

    reg_a.complete_run(run_id, metrics={"total_ticks": 4000, "rmse_m": 0.0})

    # Re-open from a fresh registry instance to verify on-disk persistence.
    reg_b = ExperimentRegistry(db_path=db_path)
    completed = reg_b.get_run(run_id)
    assert completed is not None
    assert completed.status == "completed"
    assert completed.completed_utc is not None
    assert json.loads(completed.metrics_json or "{}") == {"rmse_m": 0.0, "total_ticks": 4000}

    failed_id = reg_b.start_run(config=cfg, git_commit="abc1234")
    reg_b.fail_run(failed_id, error_message="synthetic divergence")
    failed = reg_b.get_run(failed_id)
    assert failed is not None
    assert failed.status == "failed"
    assert failed.error_message == "synthetic divergence"

    listed = reg_b.list_runs(limit=10)
    assert len(listed) == 2


def test_registry_unknown_run_id_raises_key_error(tmp_path: Path) -> None:
    registry = ExperimentRegistry(db_path=tmp_path / "registry.db")
    assert registry.get_run("missing") is None
    with pytest.raises(KeyError):
        registry.complete_run("missing", {"ok": True})
    with pytest.raises(KeyError):
        registry.fail_run("missing", "error")
