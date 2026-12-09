"""SHA-256 hash-chained A/B decision ledger, tamper verification, and atomic export."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scuba_reg_ab.scuba_wal_db import ScubaWalStorage

from .contracts import (
    GENESIS_HASH,
    AtomicExportReceipt,
    ChainVerificationReport,
    LedgerCacheStats,
    LedgerEntry,
    LedgerError,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def compute_entry_hash(
    seq_no: int,
    event_type: str,
    exp_id: str,
    config_hash: str,
    prev_hash: str,
    canonical_payload: str,
) -> str:
    """Compute canonical SHA-256 digest linking seq_no, metadata, prev_hash, and payload."""
    material = f"{seq_no}|{event_type}|{exp_id}|{config_hash}|{prev_hash}|{canonical_payload}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


class DiverAbLedgerService:
    """Persistent SHA-256 hash-chained ledger with tamper detection and atomic JSON export."""

    def __init__(self, storage: ScubaWalStorage, config_hash: str = "seed-v1") -> None:
        self._storage = storage
        self._lock = threading.RLock()
        self._active_config_hash = config_hash
        self._summary_cache: dict[str, dict[str, Any]] = {}
        self._invalidations = 0

    def invalidate_by_config_hash(self, new_config_hash: str) -> int:
        """Invalidate cached ledger summaries when registry transitions config_hash."""
        if not new_config_hash or not new_config_hash.strip():
            raise LedgerError("new_config_hash must be non-empty")
        with self._lock:
            evicted = sum(1 for k in self._summary_cache if k != new_config_hash)
            self._summary_cache = {k: v for k, v in self._summary_cache.items() if k == new_config_hash}
            if new_config_hash != self._active_config_hash:
                self._active_config_hash = new_config_hash
                self._invalidations += 1
            return evicted

    def cache_stats(self) -> LedgerCacheStats:
        with self._lock:
            return LedgerCacheStats(
                active_config_hash=self._active_config_hash,
                cached_summary_valid=self._active_config_hash in self._summary_cache,
                invalidations=self._invalidations,
            )

    def append_entry(
        self,
        event_type: str,
        exp_id: str,
        config_hash: str,
        payload: dict[str, Any],
        entry_id: str | None = None,
        created_at_utc: str | None = None,
    ) -> LedgerEntry:
        """Append a tamper-evident entry chained to the latest ledger hash."""
        if not event_type.strip() or not exp_id.strip() or not config_hash.strip():
            raise LedgerError("event_type, exp_id, and config_hash must be non-empty")
        canonical_payload = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        resolved_id = entry_id or f"ldg-{uuid.uuid4().hex[:16]}"
        resolved_ts = created_at_utc or _utc_now_iso()

        with self._storage.begin_immediate() as conn:
            row = conn.execute(
                "SELECT seq_no, entry_hash FROM scuba_ledger_entries ORDER BY seq_no DESC LIMIT 1"
            ).fetchone()
            if row is None:
                next_seq = 1
                prev_hash = GENESIS_HASH
            else:
                next_seq = int(row["seq_no"]) + 1
                prev_hash = str(row["entry_hash"])

            entry_hash = compute_entry_hash(
                seq_no=next_seq,
                event_type=event_type,
                exp_id=exp_id,
                config_hash=config_hash,
                prev_hash=prev_hash,
                canonical_payload=canonical_payload,
            )
            conn.execute(
                """
                INSERT INTO scuba_ledger_entries (
                    seq_no, entry_id, event_type, exp_id, config_hash,
                    payload_json, prev_hash, entry_hash, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    next_seq,
                    resolved_id,
                    event_type,
                    exp_id,
                    config_hash,
                    canonical_payload,
                    prev_hash,
                    entry_hash,
                    resolved_ts,
                ),
            )

        with self._lock:
            self._summary_cache.clear()
            self._active_config_hash = config_hash

        return LedgerEntry(
            seq_no=next_seq,
            entry_id=resolved_id,
            event_type=event_type,
            exp_id=exp_id,
            config_hash=config_hash,
            payload_json=canonical_payload,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            created_at_utc=resolved_ts,
        )

    def list_entries(self, exp_id: str | None = None) -> list[LedgerEntry]:
        """Return ledger entries in strict ascending sequence order."""
        with self._storage.read_cursor() as conn:
            if exp_id is not None:
                rows = conn.execute(
                    "SELECT * FROM scuba_ledger_entries WHERE exp_id = ? ORDER BY seq_no ASC",
                    (exp_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM scuba_ledger_entries ORDER BY seq_no ASC"
                ).fetchall()
        return [
            LedgerEntry(
                seq_no=int(r["seq_no"]),
                entry_id=str(r["entry_id"]),
                event_type=str(r["event_type"]),
                exp_id=str(r["exp_id"]),
                config_hash=str(r["config_hash"]),
                payload_json=str(r["payload_json"]),
                prev_hash=str(r["prev_hash"]),
                entry_hash=str(r["entry_hash"]),
                created_at_utc=str(r["created_at_utc"]),
            )
            for r in rows
        ]

    def verify_chain(self) -> ChainVerificationReport:
        """Walk all ledger entries and detect any sequence gap, prev_hash break, or hash tampering."""
        entries = self.list_entries()
        if not entries:
            return ChainVerificationReport(
                valid=True,
                total_entries=0,
                broken_seq_nos=(),
                tamper_details=(),
                latest_hash=GENESIS_HASH,
            )

        expected_prev = GENESIS_HASH
        expected_seq = 1
        broken: list[int] = []
        details: list[str] = []

        for entry in entries:
            if entry.seq_no != expected_seq:
                broken.append(entry.seq_no)
                details.append(f"seq_no gap: expected {expected_seq}, got {entry.seq_no}")
            if entry.prev_hash != expected_prev:
                broken.append(entry.seq_no)
                details.append(
                    f"seq {entry.seq_no} prev_hash mismatch: expected {expected_prev[:12]}, got {entry.prev_hash[:12]}"
                )
            recomputed = compute_entry_hash(
                seq_no=entry.seq_no,
                event_type=entry.event_type,
                exp_id=entry.exp_id,
                config_hash=entry.config_hash,
                prev_hash=entry.prev_hash,
                canonical_payload=entry.payload_json,
            )
            if recomputed != entry.entry_hash:
                broken.append(entry.seq_no)
                details.append(
                    f"seq {entry.seq_no} entry_hash tampered: expected {recomputed[:12]}, got {entry.entry_hash[:12]}"
                )
            expected_prev = entry.entry_hash
            expected_seq = entry.seq_no + 1

        unique_broken = tuple(sorted(set(broken)))
        return ChainVerificationReport(
            valid=len(unique_broken) == 0,
            total_entries=len(entries),
            broken_seq_nos=unique_broken,
            tamper_details=tuple(details),
            latest_hash=entries[-1].entry_hash,
        )

    def summarize_by_config_hash(self, config_hash: str) -> dict[str, Any]:
        """Return cached summary of ledger activity for a given config_hash."""
        with self._lock:
            if config_hash in self._summary_cache:
                cached = dict(self._summary_cache[config_hash])
                cached["cache_hit"] = True
                return cached
        entries = self.list_entries()
        matching = [e for e in entries if e.config_hash == config_hash]
        by_event: dict[str, int] = {}
        for entry in matching:
            by_event[entry.event_type] = by_event.get(entry.event_type, 0) + 1
        summary = {
            "config_hash": config_hash,
            "entry_count": len(matching),
            "event_breakdown": by_event,
            "cache_hit": False,
        }
        with self._lock:
            self._active_config_hash = config_hash
            self._summary_cache[config_hash] = dict(summary)
        return summary

    def export_snapshot_atomic(self, target_path: str | Path) -> AtomicExportReceipt:
        """Verify chain integrity and export snapshot atomically using fsync + os.replace."""
        verification = self.verify_chain()
        if not verification.valid:
            raise LedgerError(
                f"LEDGER_TAMPER_DETECTED: refusing export with broken seq_nos {verification.broken_seq_nos}"
            )
        entries = self.list_entries()
        dest = Path(target_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "scuba_ab_ledger.v1",
            "exported_at_utc": _utc_now_iso(),
            "active_config_hash": self._active_config_hash,
            "total_entries": len(entries),
            "chain_head_hash": verification.latest_hash,
            "entries": [
                {
                    "seq_no": e.seq_no,
                    "entry_id": e.entry_id,
                    "event_type": e.event_type,
                    "exp_id": e.exp_id,
                    "config_hash": e.config_hash,
                    "payload": json.loads(e.payload_json),
                    "prev_hash": e.prev_hash,
                    "entry_hash": e.entry_hash,
                    "created_at_utc": e.created_at_utc,
                }
                for e in entries
            ],
        }
        encoded = (json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        file_sha = hashlib.sha256(encoded).hexdigest()

        fd, tmp_name = tempfile.mkstemp(prefix=".scuba_ledger_", suffix=".tmp", dir=str(dest.parent))
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, dest)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

        return AtomicExportReceipt(
            export_path=str(dest),
            entry_count=len(entries),
            config_hash=self._active_config_hash,
            chain_head_hash=verification.latest_hash,
            file_sha256=file_sha,
            byte_size=len(encoded),
        )
