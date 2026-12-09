"""Unit tests for reg_exp_registry."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scuba_reg_ab.diaphragm_ortho_matrix import (
    DiaphragmOrthoMatrixService,
    LayerCandidateAssignment,
)
from scuba_reg_ab.diver_ab_ledger import DiverAbLedgerService
from scuba_reg_ab.freeflow_fault_breaker import (
    BreakerPolicy,
    FreeflowFaultBreakerService,
    ReworkTelemetryEvent,
)
from scuba_reg_ab.reg_exp_registry import (
    ExperimentSpec,
    RegExpRegistryService,
    RegistryError,
    StaleVersionConflictError,
)
from scuba_reg_ab.scuba_wal_db import ScubaWalStorage


class TestRegExpRegistry(unittest.TestCase):
    def _spec(self, exp_id: str = "exp_din_v1", alloc_trt: int = 5000) -> ExperimentSpec:
        return ExperimentSpec(
            exp_id=exp_id,
            layer_id="layer_first_stage_din",
            salt="salt-din-1",
            exp_start_utc="2026-01-01T00:00:00Z",
            exp_end_utc="2026-12-31T23:59:59Z",
            traffic_ranges=((0, 10000),),
            control_arm="ctrl_senior_bench",
            treatment_arms=("trt_torque_matcher",),
            arm_allocations={
                "ctrl_senior_bench": 10000 - alloc_trt,
                "trt_torque_matcher": alloc_trt,
            },
            max_freeflow_rate=0.045,
            priority=90,
        )

    def test_seed_and_publish_increments_version(self) -> None:
        storage = ScubaWalStorage(":memory:")
        reg = RegExpRegistryService(storage)
        rec = reg.seed_experiment(self._spec())
        self.assertEqual(rec.version, 1)
        mut = reg.publish_experiment(self._spec(alloc_trt=3000), expected_version=1, reason="ramp_down")
        self.assertEqual(mut.previous_version, 1)
        self.assertEqual(mut.new_version, 2)
        self.assertTrue(mut.accepted)
        updated = reg.get_experiment("exp_din_v1")
        self.assertIsNotNone(updated)
        self.assertEqual(updated.spec.arm_allocations["trt_torque_matcher"], 3000)
        storage.close()

    def test_stale_version_rejected(self) -> None:
        storage = ScubaWalStorage(":memory:")
        reg = RegExpRegistryService(storage)
        reg.seed_experiment(self._spec())
        reg.publish_experiment(self._spec(alloc_trt=4000), expected_version=1)
        with self.assertRaises(StaleVersionConflictError) as ctx:
            reg.publish_experiment(self._spec(alloc_trt=1000), expected_version=1)
        self.assertEqual(ctx.exception.expected_version, 1)
        self.assertEqual(ctx.exception.actual_version, 2)
        cur = reg.get_experiment("exp_din_v1")
        self.assertEqual(cur.spec.arm_allocations["trt_torque_matcher"], 4000)
        storage.close()

    def test_trip_and_rollback_allocates_100pct_to_control(self) -> None:
        storage = ScubaWalStorage(":memory:")
        reg = RegExpRegistryService(storage)
        reg.seed_experiment(self._spec())
        mut = reg.trip_and_rollback("exp_din_v1", expected_version=1, reason="freeflow_spike")
        self.assertEqual(mut.status, "ROLLED_BACK")
        self.assertEqual(mut.new_version, 2)
        rec = reg.get_experiment("exp_din_v1")
        self.assertEqual(rec.spec.arm_allocations["ctrl_senior_bench"], 10000)
        self.assertEqual(rec.spec.arm_allocations["trt_torque_matcher"], 0)
        storage.close()

    def test_config_hash_invalidation_broadcast(self) -> None:
        storage = ScubaWalStorage(":memory:")
        matrix = DiaphragmOrthoMatrixService(config_hash="init")
        breaker = FreeflowFaultBreakerService(config_hash="init")
        ledger = DiverAbLedgerService(storage, config_hash="init")
        reg = RegExpRegistryService(
            storage=storage,
            matrix_service=matrix,
            breaker_service=breaker,
            ledger_service=ledger,
        )
        rec = reg.seed_experiment(self._spec())
        h1 = rec.config_hash

        cands = [LayerCandidateAssignment("layer_first_stage_din", "exp_din_v1", "trt_torque_matcher", 120, 90)]
        v1 = matrix.resolve_matrix("req-1", cands, config_hash_override=h1)
        self.assertFalse(v1.cache_hit)
        pol = BreakerPolicy("exp_din_v1", "layer_first_stage_din", "ctrl_senior_bench", ("trt_torque_matcher",), 0.05, 0.03, 0.45, 10, 0.001, h1)
        ev = [ReworkTelemetryEvent("e1", "exp_din_v1", "trt_torque_matcher", 50, 0, 0, 0.2, "2026-06-15T10:00:00Z")]
        b1 = breaker.evaluate_guardrail(pol, ev)
        self.assertFalse(b1.cache_hit)
        s1 = ledger.summarize_by_config_hash(h1)
        self.assertFalse(s1["cache_hit"])

        mut = reg.trip_and_rollback("exp_din_v1", expected_version=1)
        self.assertNotEqual(mut.config_hash, h1)
        self.assertEqual(
            set(mut.invalidated_modules),
            {"diaphragm_ortho_matrix", "freeflow_fault_breaker", "diver_ab_ledger"},
        )
        self.assertEqual(matrix.cache_stats().active_config_hash, mut.config_hash)
        self.assertEqual(matrix.cache_stats().entry_count, 0)
        self.assertEqual(breaker.cache_stats().active_config_hash, mut.config_hash)
        self.assertEqual(breaker.cache_stats().entry_count, 0)
        self.assertEqual(ledger.cache_stats().active_config_hash, mut.config_hash)
        self.assertFalse(ledger.cache_stats().cached_summary_valid)
        storage.close()

    def test_wal_mode_enabled_on_file_db(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "registry.sqlite"
            storage = ScubaWalStorage(db_file)
            self.assertEqual(storage.storage_mode, "wal_file")
            with storage.read_cursor() as conn:
                mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            self.assertEqual(str(mode).lower(), "wal")
            storage.close()

    def test_missing_experiment_rollback_raises_registry_error(self) -> None:
        storage = ScubaWalStorage(":memory:")
        reg = RegExpRegistryService(storage)
        with self.assertRaises(RegistryError):
            reg.trip_and_rollback("non_existent_exp", expected_version=1)
        storage.close()


if __name__ == "__main__":
    unittest.main()
