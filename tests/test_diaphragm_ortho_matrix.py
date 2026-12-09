"""Unit tests for diaphragm_ortho_matrix."""

from __future__ import annotations

import itertools
import unittest

from scuba_reg_ab.diaphragm_ortho_matrix import (
    DiaphragmOrthoMatrixService,
    ExclusionRule,
    LayerCandidateAssignment,
    LayerDefinition,
    MatrixResolutionError,
)


class TestDiaphragmOrthoMatrix(unittest.TestCase):
    def _build_layers(self) -> list[LayerDefinition]:
        return [
            LayerDefinition(
                layer_id="layer_first_stage_din",
                domain_stage="din_first_stage",
                salt="salt-din",
                mutual_exclusion_group="grp1",
                priority=90,
                default_arm="ctrl_senior_bench",
                allowed_arms=("ctrl_senior_bench", "trt_torque_matcher"),
            ),
            LayerDefinition(
                layer_id="layer_first_stage_yoke",
                domain_stage="yoke_first_stage",
                salt="salt-yoke",
                mutual_exclusion_group="grp1",
                priority=80,
                default_arm="ctrl_standard_yoke",
                allowed_arms=("ctrl_standard_yoke", "trt_acoustic_leak_ranker"),
            ),
            LayerDefinition(
                layer_id="layer_second_stage_balanced",
                domain_stage="balanced_second_stage",
                salt="salt-second",
                mutual_exclusion_group="grp2",
                priority=95,
                default_arm="ctrl_manual_gauge",
                allowed_arms=("ctrl_manual_gauge", "trt_digital_crackp_rerank", "trt_dual_bench_qa"),
            ),
        ]

    def _build_rules(self) -> list[ExclusionRule]:
        return [
            ExclusionRule(
                rule_id="r_low_priority",
                source_layer="layer_first_stage_yoke",
                source_arm="trt_acoustic_leak_ranker",
                blocked_layer="layer_second_stage_balanced",
                blocked_arms=("trt_digital_crackp_rerank",),
                priority=60,
                tie_breaker_key="030_yoke",
                override_arm="trt_dual_bench_qa",
                reason_code="YOKE_ALT_OVERRIDE",
            ),
            ExclusionRule(
                rule_id="r_high_priority",
                source_layer="layer_first_stage_din",
                source_arm="trt_torque_matcher",
                blocked_layer="layer_second_stage_balanced",
                blocked_arms=("trt_digital_crackp_rerank",),
                priority=120,
                tie_breaker_key="010_din",
                override_arm="ctrl_manual_gauge",
                reason_code="DIN_SAFETY_OVERRIDE",
            ),
        ]

    def test_order_invariant_arbitration(self) -> None:
        layers = self._build_layers()
        rules = self._build_rules()
        cands = [
            LayerCandidateAssignment("layer_second_stage_balanced", "exp_s2", "trt_digital_crackp_rerank", 200, 95),
            LayerCandidateAssignment("layer_first_stage_yoke", "exp_yoke", "trt_acoustic_leak_ranker", 300, 80),
            LayerCandidateAssignment("layer_first_stage_din", "exp_din", "trt_torque_matcher", 100, 90),
        ]
        digests = set()
        for rule_perm in itertools.permutations(rules):
            for cand_perm in itertools.permutations(cands):
                svc = DiaphragmOrthoMatrixService(layers, list(rule_perm), config_hash="hash-perm")
                voucher = svc.resolve_matrix("req-perm-1", list(cand_perm), stage_type="din_first_stage")
                digests.add(voucher.voucher_digest)
                sec_dec = [d for d in voucher.layer_decisions if d.layer_id == "layer_second_stage_balanced"][0]
                self.assertEqual(sec_dec.assigned_arm, "ctrl_manual_gauge")
                self.assertEqual(sec_dec.winning_rule_id, "r_high_priority")
                self.assertIn("r_low_priority", sec_dec.suppressed_rules)
        self.assertEqual(len(digests), 1)

    def test_tie_breaker_determinism(self) -> None:
        layers = self._build_layers()
        r_a = ExclusionRule(
            rule_id="rule_b_second",
            source_layer="layer_first_stage_yoke",
            source_arm="trt_acoustic_leak_ranker",
            blocked_layer="layer_second_stage_balanced",
            blocked_arms=("trt_digital_crackp_rerank",),
            priority=100,
            tie_breaker_key="alpha",
            override_arm="ctrl_manual_gauge",
            reason_code="TIE_ALPHA",
        )
        r_b = ExclusionRule(
            rule_id="rule_a_first",
            source_layer="layer_first_stage_din",
            source_arm="trt_torque_matcher",
            blocked_layer="layer_second_stage_balanced",
            blocked_arms=("trt_digital_crackp_rerank",),
            priority=100,
            tie_breaker_key="beta",
            override_arm="trt_dual_bench_qa",
            reason_code="TIE_BETA",
        )
        cands = [
            LayerCandidateAssignment("layer_first_stage_din", "exp_din", "trt_torque_matcher", 10, 90),
            LayerCandidateAssignment("layer_first_stage_yoke", "exp_yoke", "trt_acoustic_leak_ranker", 20, 80),
            LayerCandidateAssignment("layer_second_stage_balanced", "exp_s2", "trt_digital_crackp_rerank", 30, 95),
        ]
        v1 = DiaphragmOrthoMatrixService(layers, [r_a, r_b], "h1").resolve_matrix("req-tie", cands)
        v2 = DiaphragmOrthoMatrixService(layers, [r_b, r_a], "h1").resolve_matrix("req-tie", cands)
        self.assertEqual(v1.voucher_digest, v2.voucher_digest)
        sec1 = [d for d in v1.layer_decisions if d.layer_id == "layer_second_stage_balanced"][0]
        self.assertEqual(sec1.winning_rule_id, "rule_b_second")

    def test_config_hash_cache_hit_and_eviction(self) -> None:
        svc = DiaphragmOrthoMatrixService(self._build_layers(), self._build_rules(), config_hash="hash-v1")
        cands = [
            LayerCandidateAssignment("layer_first_stage_din", "exp_din", "trt_torque_matcher", 10, 90),
            LayerCandidateAssignment("layer_second_stage_balanced", "exp_s2", "trt_digital_crackp_rerank", 30, 95),
        ]
        first = svc.resolve_matrix("req-cache-1", cands)
        second = svc.resolve_matrix("req-cache-1", cands)
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        evicted = svc.invalidate_by_config_hash("hash-v2")
        self.assertEqual(evicted, 1)
        third = svc.resolve_matrix("req-cache-1", cands)
        self.assertFalse(third.cache_hit)
        self.assertEqual(third.config_hash, "hash-v2")
        self.assertEqual(svc.cache_stats().invalidations, 1)

    def test_non_conflicting_layers_pass_through(self) -> None:
        svc = DiaphragmOrthoMatrixService(self._build_layers(), self._build_rules(), config_hash="hash-ok")
        cands = [
            LayerCandidateAssignment("layer_first_stage_din", "exp_din", "ctrl_senior_bench", 10, 90),
            LayerCandidateAssignment("layer_second_stage_balanced", "exp_s2", "trt_digital_crackp_rerank", 30, 95),
        ]
        voucher = svc.resolve_matrix("req-pass", cands)
        self.assertEqual(len(voucher.conflict_records), 0)
        self.assertTrue(all(not d.was_arbitrated for d in voucher.layer_decisions))

    def test_invalid_layer_or_rule_config_rejected(self) -> None:
        layers = self._build_layers()
        bad_rule = ExclusionRule(
            rule_id="self_loop",
            source_layer="layer_first_stage_din",
            source_arm="trt_torque_matcher",
            blocked_layer="layer_first_stage_din",
            blocked_arms=("ctrl_senior_bench",),
            priority=50,
            tie_breaker_key="k",
            override_arm="ctrl_senior_bench",
            reason_code="ERR",
        )
        with self.assertRaises(MatrixResolutionError):
            DiaphragmOrthoMatrixService(layers, [bad_rule], "h-bad")

    def test_stage_primary_bench_strategy_mapping(self) -> None:
        svc = DiaphragmOrthoMatrixService(self._build_layers(), [], config_hash="h-stage")
        cands = [
            LayerCandidateAssignment("layer_first_stage_yoke", "exp_yoke", "trt_acoustic_leak_ranker", 50, 80),
            LayerCandidateAssignment("layer_second_stage_balanced", "exp_s2", "trt_dual_bench_qa", 60, 95),
        ]
        voucher = svc.resolve_matrix("req-yoke", cands, stage_type="yoke_first_stage")
        self.assertEqual(voucher.final_tech_strategy["primary_bench_arm"], "trt_acoustic_leak_ranker")


if __name__ == "__main__":
    unittest.main()
