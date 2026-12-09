"""Data contracts for deterministic diver regulator request bucketing and window routing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

SLOTS_MODULUS = 10000


class RouterInputError(ValueError):
    """Raised when dispatch request or timestamp inputs fail schema validation."""


class InvalidWindowBoundsError(ValueError):
    """Raised when an experiment window has inverted bounds or invalid slot ranges."""


class WindowOverlapError(ValueError):
    """Raised when two experiment windows in the same layer overlap in time and slot span."""

    def __init__(self, message: str, overlapping_pairs: list[tuple[str, str]] | None = None) -> None:
        super().__init__(message)
        self.overlapping_pairs = overlapping_pairs or []


@dataclass(frozen=True)
class ExperimentWindow:
    """Half-open [exp_start_utc, exp_end_utc) experiment routing window."""

    exp_id: str
    layer_id: str
    salt: str
    exp_start_utc: str
    exp_end_utc: str
    traffic_ranges: tuple[tuple[int, int], ...]
    arm_allocations: dict[str, int]
    priority: int = 50
    version: int = 1
    status: str = "ACTIVE"


@dataclass(frozen=True)
class DiverDispatchRequest:
    """Equipment supervisor technician recommendation request."""

    request_id: str
    shop_id: str
    supervisor_id: str
    regulator_brand: str
    stage_type: str
    requested_at_utc: str
    urgency_tier: str = "standard"
    features: dict[str, float] = field(default_factory=dict)

    def routing_entity_key(self) -> str:
        return f"{self.shop_id}:{self.supervisor_id}:{self.stage_type}:{self.request_id}"


@dataclass(frozen=True)
class SlotAllocation:
    """Deterministic bucket slot and active window assignment for a single layer."""

    request_id: str
    layer_id: str
    salt: str
    bucket_slot: int
    matched_exp_id: str | None
    matched_arm: str
    window_start_utc: str | None
    window_end_utc: str | None
    in_window: bool
    reason_code: str


@dataclass(frozen=True)
class WindowConflictReport:
    """Summary of half-open interval overlap checks across registered experiment windows."""

    has_conflict: bool
    overlapping_pairs: tuple[tuple[str, str], ...]
    reason_codes: tuple[str, ...]
    details: tuple[dict[str, Any], ...] = ()
