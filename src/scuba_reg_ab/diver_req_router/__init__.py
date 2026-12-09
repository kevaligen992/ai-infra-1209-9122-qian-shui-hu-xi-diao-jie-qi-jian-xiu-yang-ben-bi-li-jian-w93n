"""Deterministic salted request router package."""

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
from .service import (
    DiverRequestRouterService,
    compute_bucket_slot,
    detect_window_overlaps,
    parse_utc_timestamp,
    resolve_active_window,
)

__all__ = [
    "SLOTS_MODULUS",
    "DiverDispatchRequest",
    "ExperimentWindow",
    "InvalidWindowBoundsError",
    "RouterInputError",
    "SlotAllocation",
    "WindowConflictReport",
    "WindowOverlapError",
    "DiverRequestRouterService",
    "compute_bucket_slot",
    "detect_window_overlaps",
    "parse_utc_timestamp",
    "resolve_active_window",
]
