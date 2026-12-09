"""SQLite WAL BEGIN IMMEDIATE optimistic-lock registry with config_hash broadcast."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from typing import Sequence

from scuba_reg_ab.diaphragm_ortho_matrix.service import DiaphragmOrthoMatrixService
from scuba_reg_ab.diver_ab_ledger.service import DiverAbLedgerService
from scuba_reg_ab.freeflow_fault_breaker.service import FreeflowFaultBreakerService
from scuba_reg_ab.scuba_wal_db import ScubaWalStorage

from .contracts import (
    ExperimentRecord,
    ExperimentSpec,
    PublishMutationResult,
    RegistryError,
    StaleVersionConflictError,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class RegExpRegistryService:
    """Manages versioned experiments under BEGIN IMMEDIATE optimistic locks and broadcasts config_hash."""

    def __init__(
        self,
        storage: ScubaWalStorage,
        matrix_service: DiaphragmOrthoMatrixService | None = None,
        breaker_service: FreeflowFaultBreakerService | None = None,
        ledger_service: DiverAbLedgerService | None = None,
    ) -> None:
        self._storage = storage
        self._matrix_service = matrix_service
        self._breaker_service = breaker_service
        self._ledger_service = ledger_service

    @staticmethod
    def _validate_spec(spec: ExperimentSpec) -> None:
        if not spec.exp_id.strip() or not spec.layer_id.strip() or not spec.salt.strip():
            raise RegistryError("exp_id, layer_id, and salt must be non-empty")
        if not spec.control_arm.strip():
            raise RegistryError("control_arm must be non-empty")
        if not (0.0 < spec.max_freeflow_rate <= 1.0):
            raise RegistryError("max_freeflow_rate must be in (0, 1]")
        if not spec.arm_allocations:
            raise RegistryError("arm_allocations cannot be empty")
        if spec.control_arm not in spec.arm_allocations:
            raise RegistryError("control_arm must appear in arm_allocations")

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> ExperimentRecord:
        treatment_arms = tuple(json.loads(str(row["treatment_arms_json"])))
        arm_allocations = {str(k): int(v) for k, v in json.loads(str(row["arm_allocations_json"])).items()}
        traffic_ranges = tuple((int(pair[0]), int(pair[1])) for pair in json.loads(str(row["traffic_ranges_json"])))
        spec = ExperimentSpec(
            exp_id=str(row["exp_id"]),
            layer_id=str(row["layer_id"]),
            salt=str(row["salt"]),
            exp_start_utc=str(row["exp_start_utc"]),
            exp_end_utc=str(row["exp_end_utc"]),
            traffic_ranges=traffic_ranges,
            control_arm=str(row["control_arm"]),
            treatment_arms=treatment_arms,
            arm_allocations=arm_allocations,
            max_freeflow_rate=float(row["max_freeflow_rate"]),
            priority=int(row["priority"]),
        )
        return ExperimentRecord(
            exp_id=str(row["exp_id"]),
            version=int(row["version"]),
            status=str(row["status"]),
            config_hash=str(row["config_hash"]),
            spec=spec,
            updated_at_utc=str(row["updated_at_utc"]),
            updated_by=str(row["updated_by"]),
            reason=str(row["reason"]),
        )

    @staticmethod
    def _compute_global_config_hash(conn: sqlite3.Connection) -> str:
        rows = conn.execute(
            "SELECT exp_id, layer_id, salt, exp_start_utc, exp_end_utc, "
            "arm_allocations_json, traffic_ranges_json, max_freeflow_rate, priority, version, status "
            "FROM scuba_experiments ORDER BY exp_id ASC"
        ).fetchall()
        snapshot = [
            {
                "exp_id": str(r["exp_id"]),
                "layer_id": str(r["layer_id"]),
                "salt": str(r["salt"]),
                "exp_start_utc": str(r["exp_start_utc"]),
                "exp_end_utc": str(r["exp_end_utc"]),
                "arm_allocations": json.loads(str(r["arm_allocations_json"])),
                "traffic_ranges": json.loads(str(r["traffic_ranges_json"])),
                "max_freeflow_rate": float(r["max_freeflow_rate"]),
                "priority": int(r["priority"]),
                "version": int(r["version"]),
                "status": str(r["status"]),
            }
            for r in rows
        ]
        canonical = json.dumps(snapshot, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]

    def _broadcast_invalidation(self, new_config_hash: str) -> tuple[str, ...]:
        invalidated: list[str] = []
        if self._matrix_service is not None:
            self._matrix_service.invalidate_by_config_hash(new_config_hash)
            invalidated.append("diaphragm_ortho_matrix")
        if self._breaker_service is not None:
            self._breaker_service.invalidate_by_config_hash(new_config_hash)
            invalidated.append("freeflow_fault_breaker")
        if self._ledger_service is not None:
            self._ledger_service.invalidate_by_config_hash(new_config_hash)
            invalidated.append("diver_ab_ledger")
        return tuple(invalidated)

    def seed_experiment(
        self,
        spec: ExperimentSpec,
        status: str = "ACTIVE",
        updated_by: str = "seed_loader",
        reason: str = "initial_seed",
    ) -> ExperimentRecord:
        """Insert an experiment at version=1 if it does not yet exist."""
        self._validate_spec(spec)
        now_iso = _utc_now_iso()
        with self._storage.begin_immediate() as conn:
            existing = conn.execute(
                "SELECT * FROM scuba_experiments WHERE exp_id = ?",
                (spec.exp_id,),
            ).fetchone()
            if existing is not None:
                return self._row_to_record(existing)
            conn.execute(
                """
                INSERT INTO scuba_experiments (
                    exp_id, layer_id, salt, exp_start_utc, exp_end_utc,
                    control_arm, treatment_arms_json, arm_allocations_json,
                    traffic_ranges_json, max_freeflow_rate, priority,
                    version, status, config_hash, updated_at_utc, updated_by, reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    spec.exp_id,
                    spec.layer_id,
                    spec.salt,
                    spec.exp_start_utc,
                    spec.exp_end_utc,
                    spec.control_arm,
                    json.dumps(list(spec.treatment_arms), ensure_ascii=False),
                    json.dumps(spec.arm_allocations, sort_keys=True, ensure_ascii=False),
                    json.dumps([list(r) for r in spec.traffic_ranges]),
                    spec.max_freeflow_rate,
                    spec.priority,
                    1,
                    status,
                    "pending",
                    now_iso,
                    updated_by,
                    reason,
                ),
            )
            new_hash = self._compute_global_config_hash(conn)
            conn.execute("UPDATE scuba_experiments SET config_hash = ?", (new_hash,))
            conn.execute(
                """
                INSERT INTO scuba_registry_meta (meta_key, meta_value, updated_at_utc)
                VALUES ('active_config_hash', ?, ?)
                ON CONFLICT(meta_key) DO UPDATE SET
                    meta_value = excluded.meta_value,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (new_hash, now_iso),
            )
            inserted = conn.execute(
                "SELECT * FROM scuba_experiments WHERE exp_id = ?",
                (spec.exp_id,),
            ).fetchone()
        self._broadcast_invalidation(new_hash)
        return self._row_to_record(inserted)

    def get_experiment(self, exp_id: str) -> ExperimentRecord | None:
        with self._storage.read_cursor() as conn:
            row = conn.execute("SELECT * FROM scuba_experiments WHERE exp_id = ?", (exp_id,)).fetchone()
        return self._row_to_record(row) if row is not None else None

    def list_experiments(self) -> list[ExperimentRecord]:
        with self._storage.read_cursor() as conn:
            rows = conn.execute("SELECT * FROM scuba_experiments ORDER BY exp_id ASC").fetchall()
        return [self._row_to_record(r) for r in rows]

    def active_config_hash(self) -> str:
        with self._storage.read_cursor() as conn:
            row = conn.execute(
                "SELECT meta_value FROM scuba_registry_meta WHERE meta_key = 'active_config_hash'"
            ).fetchone()
        return str(row["meta_value"]) if row is not None else "seed-v1"

    def publish_experiment(
        self,
        spec: ExperimentSpec,
        expected_version: int,
        status: str = "ACTIVE",
        updated_by: str = "operator",
        reason: str = "publish_update",
    ) -> PublishMutationResult:
        """Optimistically update an experiment inside BEGIN IMMEDIATE and broadcast config_hash."""
        self._validate_spec(spec)
        if expected_version < 0:
            raise RegistryError("expected_version must be >= 0")
        now_iso = _utc_now_iso()

        with self._storage.begin_immediate() as conn:
            row = conn.execute(
                "SELECT version FROM scuba_experiments WHERE exp_id = ?",
                (spec.exp_id,),
            ).fetchone()
            if row is None:
                if expected_version != 0:
                    raise StaleVersionConflictError(spec.exp_id, expected_version, 0)
                new_version = 1
                conn.execute(
                    """
                    INSERT INTO scuba_experiments (
                        exp_id, layer_id, salt, exp_start_utc, exp_end_utc,
                        control_arm, treatment_arms_json, arm_allocations_json,
                        traffic_ranges_json, max_freeflow_rate, priority,
                        version, status, config_hash, updated_at_utc, updated_by, reason
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        spec.exp_id,
                        spec.layer_id,
                        spec.salt,
                        spec.exp_start_utc,
                        spec.exp_end_utc,
                        spec.control_arm,
                        json.dumps(list(spec.treatment_arms), ensure_ascii=False),
                        json.dumps(spec.arm_allocations, sort_keys=True, ensure_ascii=False),
                        json.dumps([list(r) for r in spec.traffic_ranges]),
                        spec.max_freeflow_rate,
                        spec.priority,
                        new_version,
                        status,
                        "pending",
                        now_iso,
                        updated_by,
                        reason,
                    ),
                )
            else:
                current_version = int(row["version"])
                if current_version != expected_version:
                    raise StaleVersionConflictError(spec.exp_id, expected_version, current_version)
                new_version = current_version + 1
                cursor = conn.execute(
                    """
                    UPDATE scuba_experiments
                    SET layer_id = ?, salt = ?, exp_start_utc = ?, exp_end_utc = ?,
                        control_arm = ?, treatment_arms_json = ?, arm_allocations_json = ?,
                        traffic_ranges_json = ?, max_freeflow_rate = ?, priority = ?,
                        version = ?, status = ?, updated_at_utc = ?, updated_by = ?, reason = ?
                    WHERE exp_id = ? AND version = ?
                    """,
                    (
                        spec.layer_id,
                        spec.salt,
                        spec.exp_start_utc,
                        spec.exp_end_utc,
                        spec.control_arm,
                        json.dumps(list(spec.treatment_arms), ensure_ascii=False),
                        json.dumps(spec.arm_allocations, sort_keys=True, ensure_ascii=False),
                        json.dumps([list(r) for r in spec.traffic_ranges]),
                        spec.max_freeflow_rate,
                        spec.priority,
                        new_version,
                        status,
                        now_iso,
                        updated_by,
                        reason,
                        spec.exp_id,
                        expected_version,
                    ),
                )
                if cursor.rowcount != 1:
                    raise StaleVersionConflictError(spec.exp_id, expected_version, current_version)

            new_hash = self._compute_global_config_hash(conn)
            conn.execute("UPDATE scuba_experiments SET config_hash = ?", (new_hash,))
            conn.execute(
                """
                INSERT INTO scuba_registry_meta (meta_key, meta_value, updated_at_utc)
                VALUES ('active_config_hash', ?, ?)
                ON CONFLICT(meta_key) DO UPDATE SET
                    meta_value = excluded.meta_value,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (new_hash, now_iso),
            )

        invalidated = self._broadcast_invalidation(new_hash)
        return PublishMutationResult(
            exp_id=spec.exp_id,
            previous_version=expected_version,
            new_version=new_version,
            status=status,
            config_hash=new_hash,
            invalidated_modules=invalidated,
            accepted=True,
        )

    def trip_and_rollback(
        self,
        exp_id: str,
        expected_version: int,
        reason: str = "freeflow_guardrail_tripped",
        updated_by: str = "freeflow_fault_breaker",
    ) -> PublishMutationResult:
        """Atomically trip an experiment and roll all slots back to its control arm."""
        if not exp_id.strip():
            raise RegistryError("exp_id must be non-empty")
        now_iso = _utc_now_iso()

        with self._storage.begin_immediate() as conn:
            row = conn.execute(
                "SELECT * FROM scuba_experiments WHERE exp_id = ?",
                (exp_id,),
            ).fetchone()
            if row is None:
                raise RegistryError(f"Experiment {exp_id!r} not found in registry")
            current_version = int(row["version"])
            if current_version != expected_version:
                raise StaleVersionConflictError(exp_id, expected_version, current_version)

            existing = self._row_to_record(row)
            total_slots = sum(hi - lo for lo, hi in existing.spec.traffic_ranges)
            rollback_allocs = {existing.spec.control_arm: total_slots}
            for trt in existing.spec.treatment_arms:
                rollback_allocs[trt] = 0
            new_version = current_version + 1
            cursor = conn.execute(
                """
                UPDATE scuba_experiments
                SET arm_allocations_json = ?, version = ?, status = 'ROLLED_BACK',
                    updated_at_utc = ?, updated_by = ?, reason = ?
                WHERE exp_id = ? AND version = ?
                """,
                (
                    json.dumps(rollback_allocs, sort_keys=True, ensure_ascii=False),
                    new_version,
                    now_iso,
                    updated_by,
                    reason,
                    exp_id,
                    expected_version,
                ),
            )
            if cursor.rowcount != 1:
                raise StaleVersionConflictError(exp_id, expected_version, current_version)

            new_hash = self._compute_global_config_hash(conn)
            conn.execute("UPDATE scuba_experiments SET config_hash = ?", (new_hash,))
            conn.execute(
                """
                INSERT INTO scuba_registry_meta (meta_key, meta_value, updated_at_utc)
                VALUES ('active_config_hash', ?, ?)
                ON CONFLICT(meta_key) DO UPDATE SET
                    meta_value = excluded.meta_value,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (new_hash, now_iso),
            )

        invalidated = self._broadcast_invalidation(new_hash)
        return PublishMutationResult(
            exp_id=exp_id,
            previous_version=expected_version,
            new_version=new_version,
            status="ROLLED_BACK",
            config_hash=new_hash,
            invalidated_modules=invalidated,
            accepted=True,
        )

    def build_experiment_windows(self) -> list[dict[str, object]]:
        """Serialize current registry experiments for router consumption."""
        return [
            {
                "exp_id": rec.exp_id,
                "layer_id": rec.spec.layer_id,
                "salt": rec.spec.salt,
                "exp_start_utc": rec.spec.exp_start_utc,
                "exp_end_utc": rec.spec.exp_end_utc,
                "traffic_ranges": rec.spec.traffic_ranges,
                "arm_allocations": rec.spec.arm_allocations,
                "priority": rec.spec.priority,
                "version": rec.version,
                "status": "ACTIVE" if rec.status in {"ACTIVE", "ROLLED_BACK"} else rec.status,
            }
            for rec in self.list_experiments()
        ]
