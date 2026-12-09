"""Contracts for Chi-square SRM probe and Welford pressure drift monitor."""

from __future__ import annotations

from dataclasses import dataclass


class WatchdogInputError(ValueError):
    """Raised when traffic counts or pressure telemetry inputs are malformed."""


@dataclass(frozen=True)
class ArmTrafficCount:
    """Observed vs expected traffic allocation for a single experiment arm."""

    arm_id: str
    expected_ratio: float
    observed_count: int


@dataclass(frozen=True)
class SrmCheckResult:
    """Result of Chi-square goodness-of-fit Sample Ratio Mismatch probe."""

    exp_id: str
    total_samples: int
    chi_square: float
    degrees_of_freedom: int
    p_value: float
    srm_alert: bool
    arm_deviations: dict[str, float]
    reason_code: str


@dataclass(frozen=True)
class WelfordAccumulatorState:
    """Single-pass Chan/Welford running moments state."""

    count: int
    mean: float
    m2: float
    min_val: float
    max_val: float

    def sample_variance(self) -> float:
        if self.count < 2:
            return 0.0
        return max(0.0, self.m2 / (self.count - 1))

    def population_variance(self) -> float:
        if self.count < 1:
            return 0.0
        return max(0.0, self.m2 / self.count)


@dataclass(frozen=True)
class PressureDriftReport:
    """Numerical pressure creep/cracking drift report protected against cancellation and zero variance."""

    metric_name: str
    arm_id: str
    sample_count: int
    mean: float
    variance: float
    std_dev: float
    z_scores: tuple[float, ...]
    zero_variance_guarded: bool
    drift_alert: bool
    status_code: str
