"""SQLite-backed audit store for runs, labels, judge results, calibrators, reviews, and failures."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import json
import sqlite3
from pathlib import Path
from typing import Any

from verdictlab.domain.models import (
    EvaluationRun,
    FailureRecord,
    HumanLabel,
    JudgeResult,
    ReviewItem,
    ReviewStatus,
    utc_now,
)


class AuditStore:
    """Durable SQLite persistence with WAL mode and append-only audit logging."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS evaluation_runs (
                    id TEXT PRIMARY KEY,
                    system_version TEXT NOT NULL,
                    rubric_version TEXT NOT NULL,
                    rubric_hash TEXT NOT NULL,
                    dataset_version TEXT NOT NULL,
                    dataset_hash TEXT NOT NULL,
                    calibration_version TEXT,
                    calibration_set_hash TEXT,
                    evaluation_set_hash TEXT,
                    data_origin TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    completed_at TEXT,
                    payload_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS human_labels (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    item_id TEXT NOT NULL,
                    annotator_id TEXT NOT NULL,
                    target TEXT NOT NULL,
                    is_human_verified INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_human_item ON human_labels(item_id);

                CREATE TABLE IF NOT EXISTS judge_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    judge_id TEXT NOT NULL,
                    eval_mode TEXT NOT NULL,
                    order_tag TEXT NOT NULL,
                    target TEXT NOT NULL,
                    raw_composite REAL,
                    calibrated_composite REAL,
                    cost_usd REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_jr_run ON judge_results(run_id);
                CREATE INDEX IF NOT EXISTS idx_jr_judge_item ON judge_results(judge_id, item_id);

                CREATE TABLE IF NOT EXISTS calibration_models (
                    id TEXT PRIMARY KEY,
                    version TEXT NOT NULL,
                    judge_id TEXT NOT NULL,
                    method TEXT NOT NULL,
                    training_set_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS review_queue (
                    review_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    status TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    resolved_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_rq_status ON review_queue(status);

                CREATE TABLE IF NOT EXISTS failures (
                    failure_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    failure_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    judge_id TEXT NOT NULL,
                    item_id TEXT,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def log_event(self, event_type: str, actor: str, details: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO audit_logs (event_type, actor, details_json, created_at) VALUES (?, ?, ?, ?)",
                (event_type, actor, json.dumps(details), utc_now().isoformat()),
            )

    def save_run(self, run: EvaluationRun) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO evaluation_runs
                (id, system_version, rubric_version, rubric_hash, dataset_version, dataset_hash,
                 calibration_version, calibration_set_hash, evaluation_set_hash, data_origin,
                 started_at, completed_at, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.id,
                    run.system_version,
                    run.rubric_version,
                    run.rubric_hash,
                    run.dataset_version,
                    run.dataset_hash,
                    run.calibration_version,
                    run.calibration_set_hash,
                    run.evaluation_set_hash,
                    run.data_origin,
                    run.started_at.isoformat(),
                    run.completed_at.isoformat() if run.completed_at else None,
                    run.model_dump_json(),
                ),
            )
        self.log_event("run_saved", "system", {"run_id": run.id, "rubric_hash": run.rubric_hash})

    def get_run(self, run_id: str) -> EvaluationRun | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM evaluation_runs WHERE id = ?", (run_id,)
            ).fetchone()
        return EvaluationRun.model_validate_json(row["payload_json"]) if row else None

    def list_runs(self, limit: int = 50) -> list[EvaluationRun]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM evaluation_runs ORDER BY started_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [EvaluationRun.model_validate_json(r["payload_json"]) for r in rows]

    def save_human_labels(self, labels: list[HumanLabel], replace: bool = False) -> None:
        with self._connect() as conn:
            if replace:
                conn.execute("DELETE FROM human_labels")
            conn.executemany(
                """
                INSERT INTO human_labels
                (item_id, annotator_id, target, is_human_verified, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        lbl.item_id,
                        lbl.annotator_id,
                        lbl.target,
                        1 if lbl.is_human_verified else 0,
                        lbl.model_dump_json(),
                        lbl.created_at.isoformat(),
                    )
                    for lbl in labels
                ],
            )

    def save_judge_results(self, run_id: str, results: list[JudgeResult]) -> None:
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO judge_results
                (run_id, item_id, judge_id, eval_mode, order_tag, target,
                 raw_composite, calibrated_composite, cost_usd, latency_ms, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        run_id,
                        r.item_id,
                        r.judge_id,
                        r.eval_mode.value,
                        r.order_tag,
                        r.target,
                        r.raw_composite,
                        r.calibrated_composite,
                        r.cost_usd,
                        r.latency_ms,
                        r.model_dump_json(),
                        r.created_at.isoformat(),
                    )
                    for r in results
                ],
            )

    def save_calibration_record(self, payload: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO calibration_models
                (id, version, judge_id, method, training_set_hash, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["id"],
                    payload["version"],
                    payload["judge_id"],
                    payload["method"],
                    payload["training_set_hash"],
                    json.dumps(payload),
                    payload["created_at"],
                ),
            )

    def save_review_items(self, items: list[ReviewItem]) -> None:
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO review_queue
                (review_id, run_id, item_id, category, priority, status, confidence,
                 payload_json, created_at, resolved_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        item.review_id,
                        item.run_id,
                        item.item_id,
                        item.category,
                        item.priority,
                        item.status.value,
                        item.confidence,
                        item.model_dump_json(),
                        item.created_at.isoformat(),
                        item.resolved_at.isoformat() if item.resolved_at else None,
                    )
                    for item in items
                ],
            )

    def list_review_items(
        self, status: ReviewStatus | None = None, limit: int = 200
    ) -> list[ReviewItem]:
        query = "SELECT payload_json FROM review_queue"
        params: list[Any] = []
        if status is not None:
            query += " WHERE status = ?"
            params.append(status.value)
        query += " ORDER BY confidence ASC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [ReviewItem.model_validate_json(r["payload_json"]) for r in rows]

    def resolve_review_item(
        self,
        review_id: str,
        *,
        status: ReviewStatus,
        reviewer_id: str,
        reviewer_notes: str = "",
        adjudicated_scores: dict[str, int] | None = None,
        adjudicated_preference: str | None = None,
    ) -> ReviewItem:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM review_queue WHERE review_id = ?", (review_id,)
            ).fetchone()
            if not row:
                raise KeyError(f"Review item '{review_id}' not found.")
            item = ReviewItem.model_validate_json(row["payload_json"])
            item.status = status
            item.reviewer_id = reviewer_id
            item.reviewer_notes = reviewer_notes
            if adjudicated_scores is not None:
                item.adjudicated_scores = adjudicated_scores
            if adjudicated_preference is not None:
                from verdictlab.domain.models import PairwiseChoice

                item.adjudicated_preference = PairwiseChoice(adjudicated_preference)
            item.resolved_at = utc_now()
            conn.execute(
                """
                UPDATE review_queue
                SET status = ?, payload_json = ?, resolved_at = ?
                WHERE review_id = ?
                """,
                (item.status.value, item.model_dump_json(), item.resolved_at.isoformat(), review_id),
            )
        self.log_event(
            "review_resolved",
            reviewer_id,
            {"review_id": review_id, "item_id": item.item_id, "status": status.value},
        )
        return item

    def save_failures(self, run_id: str, failures: list[FailureRecord]) -> None:
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO failures
                (failure_id, run_id, failure_type, severity, judge_id, item_id, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        f.failure_id,
                        run_id,
                        f.failure_type.value,
                        f.severity,
                        f.judge_id,
                        f.item_id,
                        f.model_dump_json(),
                        f.created_at.isoformat(),
                    )
                    for f in failures
                ],
            )

    def list_failures(self, run_id: str | None = None, limit: int = 200) -> list[FailureRecord]:
        query = "SELECT payload_json FROM failures"
        params: list[Any] = []
        if run_id is not None:
            query += " WHERE run_id = ?"
            params.append(run_id)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [FailureRecord.model_validate_json(r["payload_json"]) for r in rows]

    def list_audit_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT event_type, actor, details_json, created_at FROM audit_logs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "event_type": r["event_type"],
                "actor": r["actor"],
                "details": json.loads(r["details_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]
