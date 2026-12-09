"""Deterministic SHA-256 salted hash-bucketing and UTC half-open window routing."""

from __future__ import annotations

import hashlib
import math
from datetime import datetime, timezone
from typing import Iterable, Sequence

from .contracts import (
    SLOTS_MODULUS,
    DiverDispatchRequest,
    ExperimentWindow,
    InvalidWindowBoundsError,
    RouterInputError,
    SlotAllocation,
    WindowConflictReport,
    WindowOverlapError,
)


def parse_utc_timestamp(raw_ts: str) -> datetime:
    """Parse an ISO-8601 timestamp string and normalize it to UTC."""
    if not isinstance(raw_ts, str) or not raw_ts.strip():
        raise RouterInputError("Timestamp string must be non-empty")
    normalized = raw_ts.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise RouterInputError(f"Invalid ISO-8601 timestamp: {raw_ts!r}") from exc
    if dt.tzinfo is None:
        raise RouterInputError(f"Timestamp missing explicit timezone offset: {raw_ts!r}")
    return dt.astimezone(timezone.utc)


def compute_bucket_slot(entity_key: str, salt: str, modulus: int = SLOTS_MODULUS) -> int:
    """Map an entity key and layer salt deterministically onto [0, modulus)."""
    if not entity_key or not salt:
        raise RouterInputError("Both entity_key and salt must be non-empty")
    if modulus <= 0:
        raise RouterInputError("modulus must be positive")
    material = f"{salt}:{entity_key}".encode("utf-8")
    digest = hashlib.sha256(material).digest()
    raw_int = int.from_bytes(digest[:8], byteorder="big", signed=False)
    return raw_int % modulus


def _validate_window(window: ExperimentWindow) -> tuple[datetime, datetime, list[tuple[int, int]]]:
    start_dt = parse_utc_timestamp(window.exp_start_utc)
    end_dt = parse_utc_timestamp(window.exp_end_utc)
    if start_dt >= end_dt:
        raise InvalidWindowBoundsError(
            f"Window {window.exp_id} has invalid half-open bounds [{window.exp_start_utc}, {window.exp_end_utc})"
        )
    if not window.traffic_ranges:
        raise InvalidWindowBoundsError(f"Window {window.exp_id} requires at least one traffic slot range")
    normalized_ranges: list[tuple[int, int]] = []
    total_slots = 0
    for low, high in window.traffic_ranges:
        if low < 0 or high > SLOTS_MODULUS or low >= high:
            raise InvalidWindowBoundsError(
                f"Window {window.exp_id} slot range [{low}, {high}) is invalid for modulus {SLOTS_MODULUS}"
            )
        normalized_ranges.append((int(low), int(high)))
        total_slots += int(high) - int(low)
    normalized_ranges.sort()
    for idx in range(1, len(normalized_ranges)):
        if normalized_ranges[idx][0] < normalized_ranges[idx - 1][1]:
            raise InvalidWindowBoundsError(f"Window {window.exp_id} contains overlapping internal slot ranges")
    if not window.arm_allocations:
        raise InvalidWindowBoundsError(f"Window {window.exp_id} arm_allocations cannot be empty")
    alloc_sum = sum(window.arm_allocations.values())
    if any(w < 0 for w in window.arm_allocations.values()) or alloc_sum != total_slots:
        raise InvalidWindowBoundsError(
            f"Window {window.exp_id} arm_allocations sum ({alloc_sum}) must equal total slots ({total_slots})"
        )
    return start_dt, end_dt, normalized_ranges


def _ranges_overlap(ranges_a: Sequence[tuple[int, int]], ranges_b: Sequence[tuple[int, int]]) -> bool:
    for lo_a, hi_a in ranges_a:
        for lo_b, hi_b in ranges_b:
            if lo_a < hi_b and lo_b < hi_a:
                return True
    return False


def detect_window_overlaps(windows: Sequence[ExperimentWindow]) -> WindowConflictReport:
    """Detect half-open time and slot overlaps within each layer."""
    parsed: list[tuple[ExperimentWindow, datetime, datetime, list[tuple[int, int]]]] = []
    for win in windows:
        start_dt, end_dt, ranges = _validate_window(win)
        parsed.append((win, start_dt, end_dt, ranges))

    pairs: list[tuple[str, str]] = []
    details: list[dict[str, object]] = []
    for i in range(len(parsed)):
        win_a, start_a, end_a, ranges_a = parsed[i]
        for j in range(i + 1, len(parsed)):
            win_b, start_b, end_b, ranges_b = parsed[j]
            if win_a.layer_id != win_b.layer_id:
                continue
            if win_a.status != "ACTIVE" or win_b.status != "ACTIVE":
                continue
            time_overlap = start_a < end_b and start_b < end_a
            if time_overlap and _ranges_overlap(ranges_a, ranges_b):
                pair = tuple(sorted((win_a.exp_id, win_b.exp_id)))
                pairs.append((pair[0], pair[1]))
                overlap_start = max(start_a, start_b).isoformat()
                overlap_end = min(end_a, end_b).isoformat()
                details.append(
                    {
                        "layer_id": win_a.layer_id,
                        "exp_a": pair[0],
                        "exp_b": pair[1],
                        "overlap_window": [overlap_start, overlap_end],
                    }
                )
    if pairs:
        return WindowConflictReport(
            has_conflict=True,
            overlapping_pairs=tuple(sorted(set(pairs))),
            reason_codes=("WINDOW_OVERLAP_REJECTED",),
            details=tuple(details),
        )
    return WindowConflictReport(
        has_conflict=False,
        overlapping_pairs=(),
        reason_codes=("WINDOW_CHECK_PASSED",),
        details=(),
    )


def resolve_active_window(
    windows: Sequence[ExperimentWindow],
    layer_id: str,
    at_utc: str | datetime,
    bucket_slot: int,
) -> ExperimentWindow | None:
    """Resolve the unique active half-open [start, end) window covering at_utc and bucket_slot."""
    conflict_report = detect_window_overlaps(windows)
    if conflict_report.has_conflict:
        raise WindowOverlapError(
            f"Overlapping experiment windows detected: {conflict_report.overlapping_pairs}",
            overlapping_pairs=list(conflict_report.overlapping_pairs),
        )
    target_dt = parse_utc_timestamp(at_utc) if isinstance(at_utc, str) else at_utc.astimezone(timezone.utc)
    for win in sorted(windows, key=lambda w: (-w.priority, w.exp_id)):
        if win.layer_id != layer_id or win.status != "ACTIVE":
            continue
        start_dt = parse_utc_timestamp(win.exp_start_utc)
        end_dt = parse_utc_timestamp(win.exp_end_utc)
        if not (start_dt <= target_dt < end_dt):
            continue
        if any(lo <= bucket_slot < hi for lo, hi in win.traffic_ranges):
            return win
    return None


def _select_arm_from_slot(window: ExperimentWindow, bucket_slot: int) -> str:
    offset = 0
    matched_local = 0
    for lo, hi in sorted(window.traffic_ranges):
        if lo <= bucket_slot < hi:
            matched_local = offset + (bucket_slot - lo)
            break
        offset += hi - lo
    cursor = 0
    for arm_name in sorted(window.arm_allocations):
        width = window.arm_allocations[arm_name]
        if cursor <= matched_local < cursor + width:
            return arm_name
        cursor += width
    return sorted(window.arm_allocations)[0]


class DiverRequestRouterService:
    """Service managing validated experiment windows and deterministic salted traffic routing."""

    def __init__(self, default_arms: dict[str, str] | None = None) -> None:
        self._default_arms = dict(default_arms or {})
        self._windows: list[ExperimentWindow] = []

    def register_windows(self, windows: Sequence[ExperimentWindow]) -> WindowConflictReport:
        report = detect_window_overlaps(windows)
        if report.has_conflict:
            raise WindowOverlapError(
                f"Cannot register overlapping windows: {report.overlapping_pairs}",
                overlapping_pairs=list(report.overlapping_pairs),
            )
        self._windows = list(windows)
        return report

    def route_request(
        self,
        request: DiverDispatchRequest,
        windows: Sequence[ExperimentWindow] | None = None,
        layer_salts: dict[str, str] | None = None,
    ) -> list[SlotAllocation]:
        if not request.request_id.strip() or not request.shop_id.strip():
            raise RouterInputError("request_id and shop_id must be non-empty")
        active_windows = list(windows if windows is not None else self._windows)
        conflict_report = detect_window_overlaps(active_windows)
        if conflict_report.has_conflict:
            raise WindowOverlapError(
                f"Routing blocked due to window overlap: {conflict_report.overlapping_pairs}",
                overlapping_pairs=list(conflict_report.overlapping_pairs),
            )
        req_dt = parse_utc_timestamp(request.requested_at_utc)
        layer_ids = sorted({w.layer_id for w in active_windows} | set((layer_salts or {}).keys()))
        allocations: list[SlotAllocation] = []
        entity_key = request.routing_entity_key()

        for layer_id in layer_ids:
            layer_wins = [w for w in active_windows if w.layer_id == layer_id]
            salt = (layer_salts or {}).get(layer_id) or (layer_wins[0].salt if layer_wins else f"default-{layer_id}")
            slot = compute_bucket_slot(entity_key, salt, SLOTS_MODULUS)
            matched = resolve_active_window(active_windows, layer_id, req_dt, slot)
            if matched is None:
                fallback_arm = self._default_arms.get(layer_id, "ctrl_default")
                allocations.append(
                    SlotAllocation(
                        request_id=request.request_id,
                        layer_id=layer_id,
                        salt=salt,
                        bucket_slot=slot,
                        matched_exp_id=None,
                        matched_arm=fallback_arm,
                        window_start_utc=None,
                        window_end_utc=None,
                        in_window=False,
                        reason_code="OUT_OF_WINDOW_FALLBACK",
                    )
                )
            else:
                arm = _select_arm_from_slot(matched, slot)
                allocations.append(
                    SlotAllocation(
                        request_id=request.request_id,
                        layer_id=layer_id,
                        salt=matched.salt,
                        bucket_slot=slot,
                        matched_exp_id=matched.exp_id,
                        matched_arm=arm,
                        window_start_utc=matched.exp_start_utc,
                        window_end_utc=matched.exp_end_utc,
                        in_window=True,
                        reason_code="ACTIVE_WINDOW_MATCHED",
                    )
                )
        return allocations

    @staticmethod
    def verify_slot_orthogonality(
        entity_keys: Iterable[str],
        salt_a: str,
        salt_b: str,
        buckets: int = 10,
    ) -> dict[str, float]:
        """Measure joint uniformity across two salts using normalized chi-square statistic."""
        keys = list(entity_keys)
        if not keys or buckets <= 1:
            return {"sample_count": float(len(keys)), "chi_square": 0.0, "cramers_v": 0.0}
        cell_counts: dict[tuple[int, int], int] = {}
        width = SLOTS_MODULUS / buckets
        for key in keys:
            ba = min(buckets - 1, int(compute_bucket_slot(key, salt_a) / width))
            bb = min(buckets - 1, int(compute_bucket_slot(key, salt_b) / width))
            cell_counts[(ba, bb)] = cell_counts.get((ba, bb), 0) + 1
        expected = len(keys) / (buckets * buckets)
        chi_sq = 0.0
        for i in range(buckets):
            for j in range(buckets):
                obs = cell_counts.get((i, j), 0)
                chi_sq += ((obs - expected) ** 2) / expected
        cramers_v = math.sqrt(chi_sq / (len(keys) * (buckets - 1)))
        return {
            "sample_count": float(len(keys)),
            "chi_square": round(chi_sq, 6),
            "cramers_v": round(cramers_v, 6),
        }
