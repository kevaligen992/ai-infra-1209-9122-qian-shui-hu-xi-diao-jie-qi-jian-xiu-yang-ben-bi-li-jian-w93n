"""Unit tests for scuba_uplift_eval."""

from __future__ import annotations

import math
import unittest

from scuba_reg_ab.scuba_uplift_eval import (
    CupedObservation,
    PropensityBatch,
    ScubaUpliftEvalService,
    UpliftEvalError,
    decimal_softmax_reference,
    shifted_logsumexp,
    shifted_softmax,
)


class TestScubaUpliftEval(unittest.TestCase):
    def test_extreme_logits_decimal_parity(self) -> None:
        svc = ScubaUpliftEvalService(parity_precision=60)
        batch = PropensityBatch(
            arm_ids=("ctrl_a", "trt_b", "trt_c"),
            raw_logits=(
                (500.0, -500.0, 498.5),
                (-500.0, -499.0, -500.0),
                (500.0, 500.0, 500.0),
            ),
            temperature=1.0,
        )
        rep = svc.evaluate_propensities(batch)
        self.assertTrue(rep.overflow_prevented)
        self.assertLess(rep.max_abs_diff_vs_decimal, 1e-6)
        for probs, raw_row in zip(rep.probabilities, batch.raw_logits):
            self.assertTrue(all(math.isfinite(p) for p in probs))
            self.assertAlmostEqual(sum(probs), 1.0, places=9)
            ref = decimal_softmax_reference(raw_row, precision=60)
            for p, r in zip(probs, ref):
                self.assertLess(abs(p - r), 1e-6)

    def test_shifted_logsumexp_invariance_under_shift(self) -> None:
        base = [1.2, -0.8, 3.5]
        shifted = [v + 500.0 for v in base]
        lse_base = shifted_logsumexp(base)
        lse_shifted = shifted_logsumexp(shifted)
        self.assertAlmostEqual(lse_shifted - 500.0, lse_base, places=9)
        self.assertAlmostEqual(
            shifted_softmax(shifted)[0],
            shifted_softmax(base)[0],
            places=12,
        )

    def test_cuped_reduces_estimator_variance(self) -> None:
        svc = ScubaUpliftEvalService()
        obs = [
            CupedObservation("c1", "control", 0.50, 0.50),
            CupedObservation("c2", "control", 0.70, 0.70),
            CupedObservation("c3", "control", 0.90, 0.90),
            CupedObservation("c4", "control", 0.60, 0.60),
            CupedObservation("t1", "treatment", 0.56, 0.51),
            CupedObservation("t2", "treatment", 0.76, 0.71),
            CupedObservation("t3", "treatment", 0.95, 0.90),
            CupedObservation("t4", "treatment", 0.66, 0.61),
        ]
        res = svc.estimate_cuped_uplift(obs)
        self.assertEqual(res.status_code, "CUPED_ESTIMATED")
        self.assertLess(res.cuped_variance, res.raw_variance)
        self.assertGreater(res.variance_reduction_pct, 80.0)
        self.assertGreater(res.cuped_uplift, 0.0)

    def test_cuped_zero_variance_covariate_safe(self) -> None:
        svc = ScubaUpliftEvalService()
        obs = [
            CupedObservation("c1", "control", 0.80, 0.50),
            CupedObservation("c2", "control", 0.84, 0.50),
            CupedObservation("t1", "treatment", 0.90, 0.50),
            CupedObservation("t2", "treatment", 0.94, 0.50),
        ]
        res = svc.estimate_cuped_uplift(obs)
        self.assertEqual(res.cuped_theta, 0.0)
        self.assertAlmostEqual(res.cuped_uplift, res.raw_uplift, places=6)

    def test_cuped_insufficient_samples_status(self) -> None:
        svc = ScubaUpliftEvalService()
        obs = [
            CupedObservation("c1", "control", 0.80, 0.50),
            CupedObservation("t1", "treatment", 0.90, 0.50),
        ]
        res = svc.estimate_cuped_uplift(obs)
        self.assertEqual(res.status_code, "INSUFFICIENT_ARM_SAMPLES")

    def test_invalid_logits_or_temperature_rejected(self) -> None:
        with self.assertRaises(UpliftEvalError):
            shifted_softmax([], temperature=1.0)
        with self.assertRaises(UpliftEvalError):
            shifted_softmax([1.0, 2.0], temperature=0.0)
        with self.assertRaises(UpliftEvalError):
            shifted_logsumexp([1.0, float("inf")])


if __name__ == "__main__":
    unittest.main()
