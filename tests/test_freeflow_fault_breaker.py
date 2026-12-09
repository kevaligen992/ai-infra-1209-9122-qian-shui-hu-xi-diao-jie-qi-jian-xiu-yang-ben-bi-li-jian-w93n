"""Unit tests for freeflow_fault_breaker."""

from __future__ import annotations

import unittest

from scuba_reg_ab.crackp_srm_watchdog import SrmCheckResult
from scuba_reg_ab.freeflow_fault_breaker import (
    BreakerError,
    BreakerPolicy,
    FreeflowFaultBreakerService,
    ReworkTelemetryEvent,
    wilson_upper_bound,
)


class TestFreeflowFaultBreaker(unittest.TestCase):
    def _policy(self, config_hash: str = "cfg-v1") -> BreakerPolicy:
        return BreakerPolicy(
            exp_id="exp_second_stage_crackp_v1",
            layer_id="layer_second_stage_balanced",
            control_arm="ctrl_manual_gauge",
            treatment_arms=("trt_digital_crackp_rerank", "trt_dual_bench_qa"),
            max_freeflow_rate=0.04,
            max_ip_leak_rate=0.03,
            max_ip_creep_bar=0.45,
            min_samples_to_trip=20,
            srm_p_threshold=0.001,
            config_hash=config_hash,
        )

    def test_healthy_rework_keeps_breaker_closed(self) -> None:
        svc = FreeflowFaultBreakerService("cfg-v1")
        policy = self._policy("cfg-v1")
        events = [
            ReworkTelemetryEvent("ev1", policy.exp_id, "trt_digital_crackp_rerank", 100, 2, 1, 0.22, "2026-06-15T10:00:00Z")
        ]
        res = svc.evaluate_guardrail(policy, events)
        self.assertFalse(res.should_trip)
        self.assertEqual(res.status, "CLOSED")
        self.assertIsNone(res.rollback_target_arm)
        self.assertIn("GUARDRAIL_HEALTHY", res.reason_codes)

    def test_freeflow_spike_trips_and_rolls_back(self) -> None:
        svc = FreeflowFaultBreakerService("cfg-v1")
        policy = self._policy("cfg-v1")
        events = [
            ReworkTelemetryEvent("ev2", policy.exp_id, "trt_digital_crackp_rerank", 120, 12, 2, 0.25, "2026-06-15T11:00:00Z")
        ]
        res = svc.evaluate_guardrail(policy, events)
        self.assertTrue(res.should_trip)
        self.assertEqual(res.status, "ROLLED_BACK")
        self.assertEqual(res.rollback_target_arm, "ctrl_manual_gauge")
        self.assertIn("FREEFLOW_RATE_EXCEEDED", res.reason_codes)
        self.assertIn("BREAKER_TRIPPED_ROLLBACK", res.reason_codes)

    def test_ip_creep_bar_exceeded_trips_breaker(self) -> None:
        svc = FreeflowFaultBreakerService("cfg-v1")
        policy = self._policy("cfg-v1")
        events = [
            ReworkTelemetryEvent("ev3", policy.exp_id, "trt_dual_bench_qa", 50, 0, 0, 0.62, "2026-06-15T11:30:00Z")
        ]
        res = svc.evaluate_guardrail(policy, events)
        self.assertTrue(res.should_trip)
        self.assertIn("IP_CREEP_BAR_EXCEEDED", res.reason_codes)

    def test_min_samples_floor_prevents_premature_trip(self) -> None:
        svc = FreeflowFaultBreakerService("cfg-v1")
        policy = self._policy("cfg-v1")
        events = [
            ReworkTelemetryEvent("ev4", policy.exp_id, "trt_digital_crackp_rerank", 5, 2, 1, 0.20, "2026-06-15T12:00:00Z")
        ]
        res = svc.evaluate_guardrail(policy, events)
        self.assertFalse(res.should_trip)
        self.assertEqual(res.status, "CLOSED")
        self.assertIn("SAMPLE_BELOW_TRIP_FLOOR", res.reason_codes)

    def test_srm_severe_mismatch_triggers_trip(self) -> None:
        svc = FreeflowFaultBreakerService("cfg-v1")
        policy = self._policy("cfg-v1")
        events = [
            ReworkTelemetryEvent("ev5", policy.exp_id, "trt_digital_crackp_rerank", 50, 0, 0, 0.10, "2026-06-15T12:15:00Z")
        ]
        srm_bad = SrmCheckResult(
            exp_id=policy.exp_id,
            total_samples=1000,
            chi_square=52.0,
            degrees_of_freedom=1,
            p_value=1e-12,
            srm_alert=True,
            arm_deviations={"ctrl": 0.12, "trt": -0.12},
            reason_code="SRM_MISMATCH_DETECTED",
        )
        res = svc.evaluate_guardrail(policy, events, srm_result=srm_bad)
        self.assertTrue(res.should_trip)
        self.assertIn("SRM_SEVERE_MISMATCH", res.reason_codes)

    def test_config_hash_invalidation_resets_breaker_cache(self) -> None:
        svc = FreeflowFaultBreakerService("cfg-v1")
        policy_v1 = self._policy("cfg-v1")
        events = [
            ReworkTelemetryEvent("ev6", policy_v1.exp_id, "trt_digital_crackp_rerank", 100, 1, 0, 0.20, "2026-06-15T13:00:00Z")
        ]
        r1 = svc.evaluate_guardrail(policy_v1, events)
        r2 = svc.evaluate_guardrail(policy_v1, events)
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)

        evicted = svc.invalidate_by_config_hash("cfg-v2")
        self.assertEqual(evicted, 1)
        policy_v2 = self._policy("cfg-v2")
        r3 = svc.evaluate_guardrail(policy_v2, events)
        self.assertFalse(r3.cache_hit)
        self.assertGreater(wilson_upper_bound(1, 100), 0.01)
        with self.assertRaises(BreakerError):
            wilson_upper_bound(5, 3)


if __name__ == "__main__":
    unittest.main()
