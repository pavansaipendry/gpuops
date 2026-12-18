"""A thin database layer that speaks both SQLite and Postgres.

The SQL is written once with `?` placeholders and portable types. SQLite is the
zero-setup default for local work and tests; Postgres is what you run when more
than one replica shares state.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

SCHEMA = [
    """
    CREATE TABLE IF NOT EXISTS runs (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        status TEXT NOT NULL,
        backend TEXT NOT NULL,
        backend_ref TEXT,
        config TEXT NOT NULL,
        fault TEXT,
        parent_run_id TEXT REFERENCES runs(id),
        resume_checkpoint_id TEXT,
        exit_code INTEGER,
        message TEXT,
        created_at REAL NOT NULL,
        started_at REAL,
        finished_at REAL,
        last_metric_at REAL
    )
    """,
    "CREATE INDEX IF NOT EXISTS runs_status_idx ON runs (status)",
    """
    CREATE TABLE IF NOT EXISTS metrics (
        run_id TEXT NOT NULL REFERENCES runs(id),
        step INTEGER NOT NULL,
        key TEXT NOT NULL,
        value REAL,
        raw TEXT,
        ts REAL NOT NULL,
        PRIMARY KEY (run_id, key, step)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS checkpoints (
        id TEXT PRIMARY KEY,
        run_id TEXT NOT NULL REFERENCES runs(id),
        step INTEGER NOT NULL,
        loss REAL,
        uri TEXT NOT NULL,
        sha256 TEXT NOT NULL,
        size_bytes INTEGER NOT NULL,
        created_at REAL NOT NULL,
        UNIQUE (run_id, step)
    )
    """,
    # Phase 2: who owns a run, what it may cost, and the money ledger behind that.
    """
    CREATE TABLE IF NOT EXISTS budgets (
        subject TEXT PRIMARY KEY,
        limit_usd REAL NOT NULL,
        updated_at REAL NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS ledger (
        run_id TEXT NOT NULL REFERENCES runs(id),
        kind TEXT NOT NULL,
        subject TEXT NOT NULL,
        amount_usd REAL NOT NULL,
        created_at REAL NOT NULL,
        PRIMARY KEY (run_id, kind)
    )
    """,
    "CREATE INDEX IF NOT EXISTS ledger_subject_idx ON ledger (subject)",
    """
    CREATE TABLE IF NOT EXISTS tasks (
        id TEXT PRIMARY KEY,
        subject TEXT NOT NULL,
        tool TEXT NOT NULL,
        run_id TEXT NOT NULL REFERENCES runs(id),
        created_at REAL NOT NULL,
        ttl_ms INTEGER
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS used_approvals (
        digest TEXT PRIMARY KEY,
        created_at REAL NOT NULL
    )
    """,
    # Log lines of runs that train outside gpuops. Runs gpuops launches keep their logs in the backend.
    """
    CREATE TABLE IF NOT EXISTS run_logs (
        run_id TEXT NOT NULL REFERENCES runs(id),
        seq INTEGER NOT NULL,
        line TEXT NOT NULL,
        ts REAL NOT NULL,
        PRIMARY KEY (run_id, seq)
    )
    """,
]

# Columns added after a table first shipped. `migrate` adds whichever are missing, so an
# existing database upgrades in place.
ADDED_COLUMNS = [
    ("runs", "owner", "TEXT NOT NULL DEFAULT 'local'"),
    ("runs", "team", "TEXT"),
    ("runs", "resource_class", "TEXT NOT NULL DEFAULT 'cpu'"),
    ("runs", "estimate_usd", "REAL NOT NULL DEFAULT 0"),
    ("runs", "max_usd", "REAL NOT NULL DEFAULT 0"),
    ("runs", "max_seconds", "REAL"),
    ("runs", "approved_usd", "REAL"),
    # Phase 4: a run that retrains the diagnostician carries its settings here (JSON).
    ("runs", "finetune", "TEXT"),
    # A run that trains outside gpuops carries what it reported about its hyperparameters here (JSON).
    ("runs", "external", "TEXT"),
]


class Database:
    """Owns one connection and serialises access to it.

    Calls are short and synchronous; the MCP layer runs them in a worker thread
    so the event loop never blocks on I/O.
    """

    def __init__(self, url: str) -> None:
        self.url = url
        self._lock = threading.RLock()
        if url.startswith("sqlite://"):
            self.dialect = "sqlite"
            path = url.removeprefix("sqlite:///") if url.startswith("sqlite:///") else ":memory:"
            if path != ":memory:":
                Path(path).parent.mkdir(parents=True, exist_ok=True)
            self._conn: Any = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA foreign_keys = ON")
            if path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL")
        elif url.startswith(("postgres://", "postgresql://")):
            import psycopg
            from psycopg.rows import dict_row

            self.dialect = "postgres"
            self._conn = psycopg.connect(url, autocommit=True, row_factory=dict_row)
        else:
            raise ValueError(f"unsupported database URL: {url!r}")

    def migrate(self) -> None:
        for statement in SCHEMA:
            self.execute(self._types(statement))
        for table, column, decl in ADDED_COLUMNS:
            if column not in self.columns(table):
                self.execute(self._types(f"ALTER TABLE {table} ADD COLUMN {column} {decl}"))
        self.execute("CREATE INDEX IF NOT EXISTS runs_owner_idx ON runs (owner)")

    def _types(self, statement: str) -> str:
        return statement.replace(" REAL", " DOUBLE PRECISION") if self.dialect == "postgres" else statement

    def columns(self, table: str) -> set[str]:
        if self.dialect == "postgres":
            rows = self.fetchall(
                "SELECT column_name AS name FROM information_schema.columns WHERE table_name = ?", (table,)
            )
        else:
            rows = self.fetchall(f"PRAGMA table_info({table})")
        return {r["name"] for r in rows}

    def _sql(self, sql: str) -> str:
        return sql.replace("?", "%s") if self.dialect == "postgres" else sql

    def execute(self, sql: str, params: Sequence[Any] = ()) -> int:
        with self._lock:
            cur = self._conn.execute(self._sql(sql), params)
            return cur.rowcount

    def executemany(self, sql: str, rows: Sequence[Sequence[Any]]) -> None:
        if not rows:
            return
        with self._lock:
            if self.dialect == "postgres":
                with self._conn.cursor() as cur:
                    cur.executemany(self._sql(sql), rows)
            else:
                self._conn.executemany(sql, rows)

    def fetchall(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
        with self._lock:
            cur = self._conn.execute(self._sql(sql), params)
            return [dict(row) for row in cur.fetchall()]

    def fetchone(self, sql: str, params: Sequence[Any] = ()) -> dict[str, Any] | None:
        rows = self.fetchall(sql, params)
        return rows[0] if rows else None

    @contextmanager
    def transaction(self) -> Iterator[None]:
        with self._lock:
            if self.dialect == "postgres":
                with self._conn.transaction():
                    yield
            else:
                self._conn.execute("BEGIN IMMEDIATE")
                try:
                    yield
                except BaseException:
                    self._conn.execute("ROLLBACK")
                    raise
                self._conn.execute("COMMIT")

    def close(self) -> None:
        with self._lock:
            self._conn.close()
