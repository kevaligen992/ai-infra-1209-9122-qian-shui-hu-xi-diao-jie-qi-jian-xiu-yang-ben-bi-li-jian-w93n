"""Unit tests for crackp_srm_watchdog."""

from __future__ import annotations

import math
import unittest

from scuba_reg_ab.crackp_srm_watchdog import (
    ArmTrafficCount,
    CrackpSrmWatchdogService,
    WatchdogInputError,
    chi_square_upper_tail_p,
    merge_welford_states,
    welford_standardize,
)
from scuba_reg_ab.crackp_srm_watchdog.service import welford_accumulate


class TestCrackpSrmWatchdog(unittest.TestCase):
    def test_chi_square_srm_balanced_vs_mismatch(self) -> None:
        watchdog = CrackpSrmWatchdogService(srm_p_threshold=0.001)
        balanced = watchdog.check_srm(
            "exp_bal",
            [
                ArmTrafficCount("ctrl", 0.5, 502),
                ArmTrafficCount("trt", 0.5, 498),
            ],
        )
        self.assertFalse(balanced.srm_alert)
        self.assertGreater(balanced.p_value, 0.5)

        skewed = watchdog.check_srm(
            "exp_skew",
            [
                ArmTrafficCount("ctrl", 0.5, 620),
                ArmTrafficCount("trt", 0.5, 380),
            ],
        )
        self.assertTrue(skewed.srm_alert)
        self.assertLess(skewed.p_value, 1e-10)
        self.assertEqual(skewed.reason_code, "SRM_MISMATCH_DETECTED")

    def test_chi_square_zero_samples_safe(self) -> None:
        watchdog = CrackpSrmWatchdogService()
        res = watchdog.check_srm(
            "exp_empty",
            [ArmTrafficCount("ctrl", 0.5, 0), ArmTrafficCount("trt", 0.5, 0)],
        )
        self.assertFalse(res.srm_alert)
        self.assertEqual(res.reason_code, "SRM_INSUFFICIENT_SAMPLES")
        self.assertAlmostEqual(chi_square_upper_tail_p(0.0, 2), 1.0)

    def test_welford_large_offset_and_zero_variance(self) -> None:
        watchdog = CrackpSrmWatchdogService(welford_eps=1e-12)
        shifted = [1e5 + 0.0001, 1e5 + 0.0003, 1e5 + 0.0002, 1e5 + 0.0004]
        rep_shifted = watchdog.evaluate_pressure_drift("ip_creep_bar", "trt_a", shifted)
        self.assertGreater(rep_shifted.variance, 0.0)
        self.assertTrue(math.isfinite(rep_shifted.std_dev))
        self.assertTrue(all(math.isfinite(z) for z in rep_shifted.z_scores))
        self.assertFalse(rep_shifted.zero_variance_guarded)

        constant_series = [1.85, 1.85, 1.85, 1.85, 1.85]
        rep_const = watchdog.evaluate_pressure_drift("cracking_pressure_mbar", "ctrl", constant_series)
        self.assertEqual(rep_const.variance, 0.0)
        self.assertTrue(rep_const.zero_variance_guarded)
        self.assertEqual(rep_const.z_scores, (0.0, 0.0, 0.0, 0.0, 0.0))
        self.assertEqual(rep_const.status_code, "ZERO_VARIANCE_STABLE")

    def test_welford_parallel_merge_parity(self) -> None:
        readings = [100000.0 + (i % 5) * 0.002 for i in range(40)]
        full = welford_accumulate(readings)
        left = welford_accumulate(readings[:17])
        right = welford_accumulate(readings[17:])
        merged = merge_welford_states(left, right)
        self.assertEqual(merged.count, full.count)
        self.assertAlmostEqual(merged.mean, full.mean, places=10)
        self.assertAlmostEqual(merged.population_variance(), full.population_variance(), places=12)

    def test_pressure_baseline_shift_alert(self) -> None:
        watchdog = CrackpSrmWatchdogService()
        rep = watchdog.evaluate_pressure_drift(
            metric_name="ip_creep_bar",
            arm_id="trt_b",
            readings=[9.85, 9.86, 9.84, 9.87],
            nominal_baseline=9.20,
            max_mean_shift=0.35,
        )
        self.assertTrue(rep.drift_alert)
        self.assertEqual(rep.status_code, "PRESSURE_DRIFT_ALERT")

    def test_invalid_watchdog_inputs_rejected(self) -> None:
        watchdog = CrackpSrmWatchdogService()
        with self.assertRaises(WatchdogInputError):
            watchdog.check_srm("exp_1", [ArmTrafficCount("only_one", 1.0, 10)])
        with self.assertRaises(WatchdogInputError):
            welford_standardize([1.0, float("nan")])


if __name__ == "__main__":
    unittest.main()
