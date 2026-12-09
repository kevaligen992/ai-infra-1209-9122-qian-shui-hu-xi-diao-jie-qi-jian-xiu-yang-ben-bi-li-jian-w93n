"""Contracts for SQLite WAL optimistic-lock experiment registry."""

from __future__ import annotations

from dataclasses import dataclass


class RegistryError(ValueError):
    """Raised when experiment registration payloads violate domain invariants."""


class StaleVersionConflictError(RuntimeError):
    """Raised when expected_version does not match current persisted experiment version."""

    def __init__(self, exp_id: str, expected_version: int, actual_version: int) -> None:
        super().__init__(
            f"STALE_VERSION_CONFLICT for {exp_id}: expected v{expected_version}, current v{actual_version}"
        )
        self.exp_id = exp_id
        self.expected_version = expected_version
        self.actual_version = actual_version


@dataclass(frozen=True)
class ExperimentSpec:
    """Canonical experiment specification stored in the registry."""

    exp_id: str
    layer_id: str
    salt: str
    exp_start_utc: str
    exp_end_utc: str
    traffic_ranges: tuple[tuple[int, int], ...]
    control_arm: str
    treatment_arms: tuple[str, ...]
    arm_allocations: dict[str, int]
    max_freeflow_rate: float
    priority: int


@dataclass(frozen=True)
class ExperimentRecord:
    """Persisted versioned experiment snapshot."""

    exp_id: str
    version: int
    status: str
    config_hash: str
    spec: ExperimentSpec
    updated_at_utc: str
    updated_by: str
    reason: str


@dataclass(frozen=True)
class PublishMutationResult:
    """Result of an optimistic-lock registry mutation and cache invalidation broadcast."""

    exp_id: str
    previous_version: int
    new_version: int
    status: str
    config_hash: str
    invalidated_modules: tuple[str, ...]
    accepted: bool
