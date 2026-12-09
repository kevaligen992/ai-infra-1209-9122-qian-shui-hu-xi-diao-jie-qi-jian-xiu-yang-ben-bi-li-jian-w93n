"""Contracts for IP-leak and free-flow rework circuit breaker."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

BreakerStatus = Literal["CLOSED", "TRIPPED", "ROLLED_BACK", "COOLDOWN"]


class BreakerError(ValueError):
    """Raised when guardrail breaker policies or telemetry events are invalid."""


@dataclass(frozen=True)
class BreakerPolicy:
    """Safety thresholds governing automatic experiment circuit breaking."""

    exp_id: str
    layer_id: str
    control_arm: str
    treatment_arms: tuple[str, ...]
    max_freeflow_rate: float
    max_ip_leak_rate: float
    max_ip_creep_bar: float
    min_samples_to_trip: int
    srm_p_threshold: float
    config_hash: str


@dataclass(frozen=True)
class ReworkTelemetryEvent:
    """Aggregated bench rework telemetry for a regulator service experiment arm."""

    event_id: str
    exp_id: str
    arm_id: str
    total_serviced: int
    freeflow_faults: int
    ip_leak_faults: int
    mean_ip_creep_bar: float
    recorded_at_utc: str


@dataclass(frozen=True)
class BreakerEvaluation:
    """Circuit-breaker decision and rollback voucher for an experiment."""

    exp_id: str
    config_hash: str
    status: BreakerStatus
    freeflow_rate: float
    ip_leak_rate: float
    wilson_upper_bound: float
    should_trip: bool
    rollback_target_arm: str | None
    cache_hit: bool
    reason_codes: tuple[str, ...]


@dataclass(frozen=True)
class BreakerCacheStats:
    """Cache telemetry for config_hash-keyed breaker decisions."""

    active_config_hash: str
    entry_count: int
    hits: int
    misses: int
    invalidations: int
