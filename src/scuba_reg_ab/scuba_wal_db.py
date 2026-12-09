"""SQLite WAL storage manager with unwritable-path memory fallback and BEGIN IMMEDIATE locking."""

from __future__ import annotations

import contextlib
import sqlite3
import threading
from pathlib import Path
from typing import Iterator

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS scuba_experiments (
    exp_id TEXT PRIMARY KEY,
    layer_id TEXT NOT NULL,
    salt TEXT NOT NULL,
    exp_start_utc TEXT NOT NULL,
    exp_end_utc TEXT NOT NULL,
    control_arm TEXT NOT NULL,
    treatment_arms_json TEXT NOT NULL,
    arm_allocations_json TEXT NOT NULL,
    traffic_ranges_json TEXT NOT NULL,
    max_freeflow_rate REAL NOT NULL,
    priority INTEGER NOT NULL,
    version INTEGER NOT NULL,
    status TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL,
    updated_by TEXT NOT NULL,
    reason TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS scuba_registry_meta (
    meta_key TEXT PRIMARY KEY,
    meta_value TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS scuba_ledger_entries (
    seq_no INTEGER PRIMARY KEY,
    entry_id TEXT NOT NULL UNIQUE,
    event_type TEXT NOT NULL,
    exp_id TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    entry_hash TEXT NOT NULL,
    created_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS scuba_breaker_events (
    event_id TEXT PRIMARY KEY,
    exp_id TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    freeflow_rate REAL NOT NULL,
    ip_leak_rate REAL NOT NULL,
    rollback_target_arm TEXT NOT NULL,
    reason_codes_json TEXT NOT NULL,
    recorded_at_utc TEXT NOT NULL
);
"""


class ScubaWalStorage:
    """Thread-safe SQLite WAL storage with automatic memory fallback on unwritable paths."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.requested_path = str(db_path)
        self._lock = threading.RLock()
        self.storage_mode = "wal_file"
        self.fallback_reason = ""
        self._conn = self._open_connection(self.requested_path)
        self._init_schema()

    def _open_connection(self, raw_path: str) -> sqlite3.Connection:
        if raw_path == ":memory:":
            self.storage_mode = "memory"
            conn = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
            conn.row_factory = sqlite3.Row
            return conn
        target = Path(raw_path)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(target), check_same_thread=False, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("PRAGMA busy_timeout=5000;")
            self.storage_mode = "wal_file"
            return conn
        except (OSError, sqlite3.Error) as exc:
            self.storage_mode = "memory_fallback"
            self.fallback_reason = f"{type(exc).__name__}: {exc}"
            conn = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
            conn.row_factory = sqlite3.Row
            return conn

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(SCHEMA_SQL)

    @contextlib.contextmanager
    def begin_immediate(self) -> Iterator[sqlite3.Connection]:
        """Acquire a SQLite BEGIN IMMEDIATE write lock and commit or roll back atomically."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    @contextlib.contextmanager
    def read_cursor(self) -> Iterator[sqlite3.Connection]:
        """Thread-safe read access on the underlying SQLite connection."""
        with self._lock:
            yield self._conn

    def close(self) -> None:
        with self._lock:
            self._conn.close()
