"""Durable state: runs, metric points and checkpoint manifests.

Nothing about a run lives in process memory. Any replica can answer any
request because the answer is always read from here.
"""

from __future__ import annotations

import math
import time
import uuid
from collections.abc import Iterable
from typing import Any

from .db import Database
from .models import (
    Checkpoint,
    FaultSpec,
    FinetuneConfig,
    MetricPoint,
    Run,
    RunStatus,
    TrainConfig,
    encode_value,
)


class NotFound(LookupError):
    pass


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


def _raw(value: float) -> tuple[float | None, str | None]:
    if math.isfinite(value):
        return value, None
    return None, encode_value(value)  # type: ignore[return-value]


def _value(row: dict[str, Any]) -> float | str | None:
    return row["raw"] if row.get("raw") is not None else row.get("value")


class RunStore:
    def __init__(self, db: Database) -> None:
        self.db = db

    # -- runs ---------------------------------------------------------------

    def create_run(
        self,
        *,
        name: str,
        backend: str,
        config: TrainConfig,
        fault: FaultSpec | None = None,
        parent_run_id: str | None = None,
        resume_checkpoint_id: str | None = None,
        owner: str = "local",
        team: str | None = None,
        resource_class: str = "cpu",
        estimate_usd: float = 0.0,
        max_usd: float = 0.0,
        max_seconds: float | None = None,
        approved_usd: float | None = None,
        finetune: FinetuneConfig | None = None,
        run_id: str | None = None,
    ) -> Run:
        run_id = run_id or new_id("run")
        now = time.time()
        self.db.execute(
            "INSERT INTO runs (id, name, status, backend, config, fault, parent_run_id, resume_checkpoint_id,"
            " created_at, owner, team, resource_class, estimate_usd, max_usd, max_seconds, approved_usd, finetune)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                run_id,
                name,
                RunStatus.QUEUED.value,
                backend,
                config.model_dump_json(),
                fault.model_dump_json() if fault else None,
                parent_run_id,
                resume_checkpoint_id,
                now,
                owner,
                team,
                resource_class,
                estimate_usd,
                max_usd,
                max_seconds,
                approved_usd,
                finetune.model_dump_json() if finetune else None,
            ),
        )
        return self.get_run(run_id)

    def _row_to_run(self, row: dict[str, Any]) -> Run:
        last = self.db.fetchone(
            "SELECT step, value, raw FROM metrics WHERE run_id = ? AND key = 'loss' ORDER BY step DESC LIMIT 1",
            (row["id"],),
        )
        return Run(
            id=row["id"],
            name=row["name"],
            status=RunStatus(row["status"]),
            backend=row["backend"],
            config=TrainConfig.model_validate_json(row["config"]),
            fault=FaultSpec.model_validate_json(row["fault"]) if row["fault"] else None,
            parent_run_id=row["parent_run_id"],
            resume_checkpoint_id=row["resume_checkpoint_id"],
            exit_code=row["exit_code"],
            message=row["message"],
            created_at=row["created_at"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            last_metric_at=row["last_metric_at"],
            last_step=last["step"] if last else None,
            last_loss=_value(last) if last else None,
            owner=row["owner"],
            team=row["team"],
            resource_class=row["resource_class"],
            estimate_usd=row["estimate_usd"],
            max_usd=row["max_usd"],
            max_seconds=row["max_seconds"],
            approved_usd=row["approved_usd"],
            finetune=FinetuneConfig.model_validate_json(row["finetune"]) if row.get("finetune") else None,
        )

    def get_run(self, run_id: str) -> Run:
        row = self.db.fetchone("SELECT * FROM runs WHERE id = ?", (run_id,))
        if row is None:
            raise NotFound(f"no run with id {run_id!r}")
        return self._row_to_run(row)

    def backend_ref(self, run_id: str) -> str | None:
        row = self.db.fetchone("SELECT backend_ref FROM runs WHERE id = ?", (run_id,))
        if row is None:
            raise NotFound(f"no run with id {run_id!r}")
        return row["backend_ref"]

    def list_runs(
        self, *, status: Iterable[RunStatus] | None = None, limit: int = 50, owner: str | None = None
    ) -> list[Run]:
        where: list[str] = []
        params: list[Any] = []
        if status:
            values = [s.value for s in status]
            where.append(f"status IN ({', '.join('?' for _ in values)})")
            params += values
        if owner is not None:
            where.append("owner = ?")
            params.append(owner)
        clause = f"WHERE {' AND '.join(where)} " if where else ""
        rows = self.db.fetchall(f"SELECT * FROM runs {clause}ORDER BY created_at DESC LIMIT ?", (*params, limit))
        return [self._row_to_run(r) for r in rows]

    def mark_started(self, run_id: str, backend_ref: str) -> None:
        self.db.execute(
            "UPDATE runs SET backend_ref = ?, started_at = ? WHERE id = ?", (backend_ref, time.time(), run_id)
        )

    def set_status(
        self,
        run_id: str,
        status: RunStatus,
        *,
        exit_code: int | None = None,
        message: str | None = None,
        only_if_active: bool = True,
    ) -> bool:
        """Move a run to `status`. Terminal states are sticky unless `only_if_active` is False."""
        finished = time.time() if status.terminal else None
        sql = (
            "UPDATE runs SET status = ?, exit_code = COALESCE(?, exit_code), message = COALESCE(?, message),"
            " finished_at = COALESCE(finished_at, ?) WHERE id = ?"
        )
        params: list[Any] = [status.value, exit_code, message, finished, run_id]
        if only_if_active:
            sql += " AND status IN ('queued', 'running')"
        return self.db.execute(sql, params) > 0

    # -- metrics -------------------------------------------------------------

    def add_metrics(self, run_id: str, points: list[tuple[int, str, float]], ts: float | None = None) -> int:
        ts = ts or time.time()
        rows = []
        for step, key, value in points:
            stored, raw = _raw(float(value))
            rows.append((run_id, int(step), key, stored, raw, ts))
        self.db.executemany(
            "INSERT INTO metrics (run_id, step, key, value, raw, ts) VALUES (?, ?, ?, ?, ?, ?)"
            " ON CONFLICT (run_id, key, step) DO UPDATE SET value = excluded.value, raw = excluded.raw,"
            " ts = excluded.ts",
            rows,
        )
        if rows:
            self.db.execute("UPDATE runs SET last_metric_at = ? WHERE id = ?", (ts, run_id))
        return len(rows)

    def metric_keys(self, run_id: str) -> list[str]:
        rows = self.db.fetchall("SELECT DISTINCT key FROM metrics WHERE run_id = ? ORDER BY key", (run_id,))
        return [r["key"] for r in rows]

    def metric_series(
        self, run_id: str, key: str, *, since: int = 0, limit: int = 1000
    ) -> tuple[list[MetricPoint], int | None]:
        """Points with step > `since`, oldest first, plus the cursor for the next page (or None)."""
        rows = self.db.fetchall(
            "SELECT step, value, raw FROM metrics WHERE run_id = ? AND key = ? AND step > ? ORDER BY step LIMIT ?",
            (run_id, key, since, limit + 1),
        )
        more = len(rows) > limit
        rows = rows[:limit]
        points = [MetricPoint(step=r["step"], value=_value(r)) for r in rows if _value(r) is not None]
        next_since = rows[-1]["step"] if more and rows else None
        return points, next_since

    # -- checkpoints ---------------------------------------------------------

    def add_checkpoint(
        self, run_id: str, *, step: int, loss: float | None, uri: str, sha256: str, size_bytes: int
    ) -> Checkpoint:
        ckpt_id = new_id("ckpt")
        stored_loss = None if loss is None or not math.isfinite(loss) else loss
        self.db.execute(
            "INSERT INTO checkpoints (id, run_id, step, loss, uri, sha256, size_bytes, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (run_id, step) DO NOTHING",
            (ckpt_id, run_id, step, stored_loss, uri, sha256, size_bytes, time.time()),
        )
        row = self.db.fetchone("SELECT * FROM checkpoints WHERE run_id = ? AND step = ?", (run_id, step))
        assert row is not None
        return Checkpoint(**row)

    def list_checkpoints(self, run_id: str) -> list[Checkpoint]:
        rows = self.db.fetchall("SELECT * FROM checkpoints WHERE run_id = ? ORDER BY step", (run_id,))
        return [Checkpoint(**r) for r in rows]

    def get_checkpoint(self, checkpoint_id: str) -> Checkpoint:
        row = self.db.fetchone("SELECT * FROM checkpoints WHERE id = ?", (checkpoint_id,))
        if row is None:
            raise NotFound(f"no checkpoint with id {checkpoint_id!r}")
        return Checkpoint(**row)

    def lineage(self, run_id: str) -> list[str]:
        """Ancestors of `run_id`, oldest first, ending with `run_id` itself."""
        chain: list[str] = []
        current: str | None = run_id
        while current is not None and current not in chain:
            row = self.db.fetchone("SELECT id, parent_run_id FROM runs WHERE id = ?", (current,))
            if row is None:
                break
            chain.append(row["id"])
            current = row["parent_run_id"]
        return list(reversed(chain))
