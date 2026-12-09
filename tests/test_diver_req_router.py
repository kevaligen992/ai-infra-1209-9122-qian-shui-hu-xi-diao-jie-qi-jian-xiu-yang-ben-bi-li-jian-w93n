"""Unit tests for diver_req_router."""

from __future__ import annotations

import unittest

from scuba_reg_ab.diver_req_router import (
    SLOTS_MODULUS,
    DiverDispatchRequest,
    DiverRequestRouterService,
    ExperimentWindow,
    InvalidWindowBoundsError,
    WindowOverlapError,
    compute_bucket_slot,
    detect_window_overlaps,
    parse_utc_timestamp,
    resolve_active_window,
)


class TestDiverReqRouter(unittest.TestCase):
    def _sample_window(
        self,
        exp_id: str = "exp_a",
        start: str = "2026-06-01T00:00:00Z",
        end: str = "2026-06-08T00:00:00Z",
        ranges: tuple[tuple[int, int], ...] = ((0, 10000),),
    ) -> ExperimentWindow:
        total = sum(hi - lo for lo, hi in ranges)
        half = total // 2
        return ExperimentWindow(
            exp_id=exp_id,
            layer_id="layer_first_stage_din",
            salt=f"salt-{exp_id}",
            exp_start_utc=start,
            exp_end_utc=end,
            traffic_ranges=ranges,
            arm_allocations={"ctrl": half, "trt": total - half},
            priority=90,
        )

    def test_deterministic_salted_bucketing_range(self) -> None:
        slot1 = compute_bucket_slot("shop_1:sup_2:din:req_99", "salt-din-a")
        slot2 = compute_bucket_slot("shop_1:sup_2:din:req_99", "salt-din-a")
        slot_other = compute_bucket_slot("shop_1:sup_2:din:req_99", "salt-yoke-b")
        self.assertEqual(slot1, slot2)
        self.assertGreaterEqual(slot1, 0)
        self.assertLess(slot1, SLOTS_MODULUS)
        self.assertNotEqual(slot1, slot_other)

    def test_salt_orthogonality_independence(self) -> None:
        keys = [f"shop_{i % 7}:sup_{i % 5}:req_{i}" for i in range(600)]
        metrics = DiverRequestRouterService.verify_slot_orthogonality(
            keys,
            salt_a="salt-din-2026a",
            salt_b="salt-second-2026c",
            buckets=5,
        )
        self.assertEqual(metrics["sample_count"], 600.0)
        self.assertLess(metrics["cramers_v"], 0.12)

    def test_half_open_window_boundary_semantics(self) -> None:
        win = self._sample_window(
            exp_id="exp_jun_w1",
            start="2026-06-01T00:00:00Z",
            end="2026-06-08T00:00:00Z",
        )
        at_start = resolve_active_window([win], "layer_first_stage_din", "2026-06-01T08:00:00+08:00", 100)
        at_end = resolve_active_window([win], "layer_first_stage_din", "2026-06-08T00:00:00Z", 100)
        self.assertIsNotNone(at_start)
        self.assertEqual(at_start.exp_id, "exp_jun_w1")
        self.assertIsNone(at_end)
        self.assertEqual(
            parse_utc_timestamp("2026-06-01T08:00:00+08:00"),
            parse_utc_timestamp("2026-06-01T00:00:00Z"),
        )

    def test_adjacent_windows_allowed(self) -> None:
        w1 = self._sample_window("exp_w1", "2026-06-01T00:00:00Z", "2026-06-08T00:00:00Z")
        w2 = self._sample_window("exp_w2", "2026-06-08T00:00:00Z", "2026-06-15T00:00:00Z")
        report = detect_window_overlaps([w1, w2])
        self.assertFalse(report.has_conflict)
        matched = resolve_active_window([w1, w2], "layer_first_stage_din", "2026-06-08T00:00:00Z", 500)
        self.assertIsNotNone(matched)
        self.assertEqual(matched.exp_id, "exp_w2")

    def test_overlap_window_rejected(self) -> None:
        w1 = self._sample_window("exp_w1", "2026-06-01T00:00:00Z", "2026-06-10T00:00:00Z", ((0, 5000),))
        w2 = self._sample_window("exp_w2", "2026-06-05T00:00:00Z", "2026-06-12T00:00:00Z", ((4000, 9000),))
        report = detect_window_overlaps([w1, w2])
        self.assertTrue(report.has_conflict)
        self.assertIn(("exp_w1", "exp_w2"), report.overlapping_pairs)
        router = DiverRequestRouterService()
        with self.assertRaises(WindowOverlapError):
            router.register_windows([w1, w2])

    def test_invalid_window_bounds_and_out_of_window_fallback(self) -> None:
        bad = self._sample_window("exp_bad", "2026-06-10T00:00:00Z", "2026-06-10T00:00:00Z")
        with self.assertRaises(InvalidWindowBoundsError):
            detect_window_overlaps([bad])
        good = self._sample_window("exp_good", "2026-06-01T00:00:00Z", "2026-06-08T00:00:00Z")
        router = DiverRequestRouterService(default_arms={"layer_first_stage_din": "ctrl_senior_bench"})
        router.register_windows([good])
        req = DiverDispatchRequest(
            request_id="req-fallback-1",
            shop_id="shop_1",
            supervisor_id="sup_1",
            regulator_brand="Apeks",
            stage_type="din_first_stage",
            requested_at_utc="2026-06-20T00:00:00Z",
        )
        allocs = router.route_request(req)
        self.assertEqual(len(allocs), 1)
        self.assertFalse(allocs[0].in_window)
        self.assertEqual(allocs[0].matched_arm, "ctrl_senior_bench")
        self.assertEqual(allocs[0].reason_code, "OUT_OF_WINDOW_FALLBACK")


if __name__ == "__main__":
    unittest.main()
