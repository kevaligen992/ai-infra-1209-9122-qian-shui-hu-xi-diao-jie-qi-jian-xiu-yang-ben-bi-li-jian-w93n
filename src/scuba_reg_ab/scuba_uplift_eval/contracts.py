"""Contracts for propensity Softmax stability and CUPED uplift estimation."""

from __future__ import annotations

from dataclasses import dataclass


class UpliftEvalError(ValueError):
    """Raised when propensity logits or CUPED observation batches are invalid."""


@dataclass(frozen=True)
class PropensityBatch:
    """Batch of raw technician propensity logits across candidate arms."""

    arm_ids: tuple[str, ...]
    raw_logits: tuple[tuple[float, ...], ...]
    temperature: float = 1.0

    def arm_count(self) -> int:
        return len(self.arm_ids)

    def row_count(self) -> int:
        return len(self.raw_logits)


@dataclass(frozen=True)
class SoftmaxStabilityReport:
    """Shifted Softmax/LogSumExp outputs and Decimal parity audit."""

    probabilities: tuple[tuple[float, ...], ...]
    log_sum_exp: tuple[float, ...]
    max_abs_diff_vs_decimal: float
    overflow_prevented: bool
    status_code: str

    def passes_decimal_parity(self, atol: float = 1e-6) -> bool:
        return self.max_abs_diff_vs_decimal < atol


@dataclass(frozen=True)
class CupedObservation:
    """Single experiment observation with pre-experiment covariate."""

    request_id: str
    arm: str
    outcome_y: float
    covariate_x: float

    def adjusted_outcome(self, theta: float, pooled_x_mean: float) -> float:
        return self.outcome_y - theta * (self.covariate_x - pooled_x_mean)


@dataclass(frozen=True)
class CupedUpliftResult:
    """CUPED variance-reduced treatment effect estimate and confidence bounds."""

    control_count: int
    treatment_count: int
    raw_uplift: float
    cuped_theta: float
    cuped_uplift: float
    raw_variance: float
    cuped_variance: float
    variance_reduction_pct: float
    ci_low: float
    ci_high: float
    status_code: str

    def is_statistically_positive(self) -> bool:
        return self.status_code == "CUPED_ESTIMATED" and self.ci_low > 0.0
