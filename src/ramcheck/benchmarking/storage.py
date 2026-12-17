"""SQLite persistence for reproducible benchmark experiments and reports."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from ramcheck.benchmarking.schemas import BenchmarkReport
from ramcheck.security.privacy import get_default_data_dir


class BenchmarkStore:
    """Local SQLite repository for measured benchmark reports."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else (get_default_data_dir() / "ramcheck.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS benchmark_runs (
                    run_id TEXT PRIMARY KEY,
                    config_hash TEXT NOT NULL,
                    backend TEXT NOT NULL,
                    model_identifier TEXT NOT NULL,
                    model_catalog_id TEXT,
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    cancelled INTEGER NOT NULL DEFAULT 0,
                    report_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_report(self, report: BenchmarkReport) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO benchmark_runs (
                    run_id, config_hash, backend, model_identifier,
                    model_catalog_id, started_at, finished_at, cancelled, report_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.run_id,
                    report.config_hash,
                    report.config.backend,
                    report.config.model_identifier,
                    report.config.model_catalog_id,
                    report.started_at,
                    report.finished_at,
                    1 if report.cancelled else 0,
                    json.dumps(report.model_dump(mode="json")),
                ),
            )
            conn.commit()

    def list_reports(self, limit: int = 50) -> list[BenchmarkReport]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT report_json FROM benchmark_runs ORDER BY started_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [BenchmarkReport.model_validate_json(row[0]) for row in rows]

    def get_report(self, run_id: str) -> BenchmarkReport | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT report_json FROM benchmark_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        return BenchmarkReport.model_validate_json(row[0])

    def delete_report(self, run_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM benchmark_runs WHERE run_id = ?", (run_id,))
            conn.commit()
            return cur.rowcount > 0
