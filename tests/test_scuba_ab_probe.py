"""Unit tests for scuba_ab_probe."""

from __future__ import annotations

import math
import unittest

from scuba_reg_ab.scuba_ab_probe import (
    ProbeCandidate,
    ProbeError,
    ScubaAbProbeService,
    helmholtz_free_energy,
)


class TestScubaAbProbe(unittest.TestCase):
    def test_helmholtz_ood_rejection_and_calibration(self) -> None:
        probe = ScubaAbProbeService(temperature=1.0, ood_energy_threshold=-1.5)
        # Overconfident uncalibrated logits on mixed validation data
        cal_logits = [
            [4.5, 0.0],
            [4.2, 0.0],
            [0.0, 4.4],
            [3.8, 0.2],
            [3.5, 0.1],
            [0.2, 3.6],
            [2.9, 0.4],
            [0.3, 2.8],
        ]
        cal_labels = [0, 1, 1, 0, 1, 0, 0, 1]
        best_t, before, after = probe.fit_temperature_scaling(cal_logits, cal_labels)
        self.assertGreater(best_t, 1.0)
        self.assertLessEqual(after.ece, before.ece)

        in_dist = probe.check_ood_candidate("in-dist-1", [6.0, 0.1], temperature_override=1.2, energy_threshold_override=-2.0)
        self.assertFalse(in_dist.is_ood)
        self.assertEqual(in_dist.decision, "ACCEPT")

        ood_noise = probe.check_ood_candidate("ood-noise-1", [0.1, 0.1], temperature_override=1.2, energy_threshold_override=-2.0)
        self.assertTrue(ood_noise.is_ood)
        self.assertEqual(ood_noise.decision, "REJECT_OOD")
        self.assertEqual(ood_noise.reason_code, "OOD_FREE_ENERGY_EXCEEDED")

    def test_helmholtz_extreme_logits_finite(self) -> None:
        energy = helmholtz_free_energy([500.0, -500.0], temperature=1.5)
        self.assertTrue(math.isfinite(energy))
        self.assertAlmostEqual(energy, -500.0 - 1.5 * math.log(1.0 + math.exp(-1000.0 / 1.5)), places=5)

    def test_empty_arm_and_zero_positive_safety(self) -> None:
        probe = ScubaAbProbeService()
        cands = [
            ProbeCandidate("s1", "arm_all_neg", (0.2, 2.0), label=0, score=0.20),
            ProbeCandidate("s2", "arm_all_neg", (0.1, 2.5), label=0, score=0.75),
        ]
        empty_rep = probe.evaluate_arm_safety("arm_missing", cands)
        self.assertEqual(empty_rep.status_code, "EMPTY_ARM")
        self.assertEqual(empty_rep.total_count, 0)
        self.assertIsNone(empty_rep.precision)
        self.assertIsNone(empty_rep.recall)
        self.assertIsNone(empty_rep.pr_auc)

        zero_pos_rep = probe.evaluate_arm_safety("arm_all_neg", cands)
        self.assertEqual(zero_pos_rep.status_code, "ZERO_POSITIVES")
        self.assertEqual(zero_pos_rep.positive_count, 0)
        self.assertIsNone(zero_pos_rep.recall)
        self.assertIsNone(zero_pos_rep.pr_auc)

    def test_zero_predicted_positives_safe(self) -> None:
        probe = ScubaAbProbeService(score_threshold=0.9)
        cands = [
            ProbeCandidate("p1", "arm_low_scores", (1.2, 0.4), label=1, score=0.45),
            ProbeCandidate("p2", "arm_low_scores", (0.3, 1.5), label=0, score=0.20),
        ]
        rep = probe.evaluate_arm_safety("arm_low_scores", cands)
        self.assertEqual(rep.status_code, "ZERO_PREDICTED_POSITIVES")
        self.assertEqual(rep.precision, 0.0)
        self.assertEqual(rep.recall, 0.0)
        self.assertEqual(rep.f1, 0.0)
        self.assertIsNotNone(rep.pr_auc)

    def test_healthy_arm_pr_auc_and_f1(self) -> None:
        probe = ScubaAbProbeService(score_threshold=0.5)
        cands = [
            ProbeCandidate("h1", "arm_good", (4.0, 0.2), label=1, score=0.95),
            ProbeCandidate("h2", "arm_good", (3.1, 0.5), label=1, score=0.82),
            ProbeCandidate("h3", "arm_good", (0.2, 3.0), label=0, score=0.15),
        ]
        rep = probe.evaluate_arm_safety("arm_good", cands)
        self.assertEqual(rep.status_code, "EVAL_OK")
        self.assertEqual(rep.precision, 1.0)
        self.assertEqual(rep.recall, 1.0)
        self.assertEqual(rep.f1, 1.0)
        self.assertEqual(rep.pr_auc, 1.0)

    def test_invalid_probe_inputs_rejected(self) -> None:
        probe = ScubaAbProbeService()
        with self.assertRaises(ProbeError):
            helmholtz_free_energy([], temperature=1.0)
        with self.assertRaises(ProbeError):
            probe.evaluate_arm_safety(
                "arm_bad",
                [ProbeCandidate("x", "arm_bad", (1.0, 2.0), label=2, score=0.5)],
            )


if __name__ == "__main__":
    unittest.main()
