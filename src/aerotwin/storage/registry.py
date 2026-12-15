"""SQLite-backed experiment provenance registry with explicit Windows handle cleanup."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from aerotwin.core.config import ExperimentConfig

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS experiments (
    run_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    created_utc TEXT NOT NULL,
    completed_utc TEXT,
    git_commit TEXT,
    seed INTEGER NOT NULL,
    config_sha256 TEXT NOT NULL,
    config_json TEXT NOT NULL,
    status TEXT NOT NULL,
    metrics_json TEXT,
    artifact_path TEXT,
    error_message TEXT
);
CREATE INDEX IF NOT EXISTS idx_experiments_created_utc ON experiments (created_utc DESC);
"""


@dataclass(frozen=True, slots=True)
class ExperimentRecord:
    """Immutable snapshot of a single tracked simulation experiment."""

    run_id: str
    name: str
    created_utc: str
    completed_utc: str | None
    git_commit: str | None
    seed: int
    config_sha256: str
    config_json: str
    status: str
    metrics_json: str | None
    artifact_path: str | None
    error_message: str | None


class ExperimentRegistry:
    """Local SQLite registry tracking configuration hashes, seeds, and run outcomes."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _initialize(self) -> None:
        with closing(self._connect()) as conn, conn:
            conn.executescript(_SCHEMA_SQL)

    def start_run(
        self,
        config: ExperimentConfig,
        git_commit: str | None = None,
        artifact_path: str | None = None,
    ) -> str:
        """Insert a new running experiment record and return its UUID4 hex run_id."""
        run_id = uuid.uuid4().hex
        created_utc = datetime.now(tz=UTC).isoformat()
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO experiments (
                    run_id, name, created_utc, completed_utc, git_commit,
                    seed, config_sha256, config_json, status,
                    metrics_json, artifact_path, error_message
                ) VALUES (?, ?, ?, NULL, ?, ?, ?, ?, 'running', NULL, ?, NULL)
                """,
                (
                    run_id,
                    config.experiment.name,
                    created_utc,
                    git_commit,
                    config.experiment.seed,
                    config.sha256(),
                    config.to_canonical_json(),
                    artifact_path,
                ),
            )
        return run_id

    def complete_run(self, run_id: str, metrics: dict[str, Any]) -> None:
        """Mark an existing run as completed and store serialized evaluation metrics."""
        completed_utc = datetime.now(tz=UTC).isoformat()
        serialized = json.dumps(metrics, sort_keys=True, ensure_ascii=False)
        with closing(self._connect()) as conn, conn:
            cursor = conn.execute(
                """
                UPDATE experiments
                SET status = 'completed', completed_utc = ?, metrics_json = ?
                WHERE run_id = ?
                """,
                (completed_utc, serialized, run_id),
            )
            if cursor.rowcount == 0:
                raise KeyError(f"Unknown run_id {run_id!r}")

    def fail_run(self, run_id: str, error_message: str) -> None:
        """Mark an existing run as failed with a diagnostic message."""
        completed_utc = datetime.now(tz=UTC).isoformat()
        with closing(self._connect()) as conn, conn:
            cursor = conn.execute(
                """
                UPDATE experiments
                SET status = 'failed', completed_utc = ?, error_message = ?
                WHERE run_id = ?
                """,
                (completed_utc, error_message, run_id),
            )
            if cursor.rowcount == 0:
                raise KeyError(f"Unknown run_id {run_id!r}")

    def get_run(self, run_id: str) -> ExperimentRecord | None:
        """Fetch a single experiment record by run_id, or None if absent."""
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM experiments WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def list_runs(self, limit: int = 20) -> list[ExperimentRecord]:
        """Return up to `limit` most recent experiment records."""
        if limit <= 0:
            raise ValueError(f"limit must be positive, got {limit}")
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM experiments ORDER BY created_utc DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> ExperimentRecord:
        return ExperimentRecord(
            run_id=row["run_id"],
            name=row["name"],
            created_utc=row["created_utc"],
            completed_utc=row["completed_utc"],
            git_commit=row["git_commit"],
            seed=int(row["seed"]),
            config_sha256=row["config_sha256"],
            config_json=row["config_json"],
            status=row["status"],
            metrics_json=row["metrics_json"],
            artifact_path=row["artifact_path"],
            error_message=row["error_message"],
        )
