"""Chi-square SRM probe and Welford variance monitor immune to large offsets and zero variance."""

from __future__ import annotations

import math
from typing import Sequence

from .contracts import (
    ArmTrafficCount,
    PressureDriftReport,
    SrmCheckResult,
    WatchdogInputError,
    WelfordAccumulatorState,
)

DEFAULT_WELFORD_EPS = 1e-12


def _gamma_inc_series(a: float, x: float) -> float:
    """Lower incomplete gamma P(a, x) via power series."""
    gln = math.lgamma(a)
    ap = a
    term = 1.0 / a
    total = term
    for _ in range(250):
        ap += 1.0
        term *= x / ap
        total += term
        if abs(term) <= abs(total) * 1e-14:
            break
    return total * math.exp(-x + a * math.log(x) - gln)


def _gamma_inc_cf(a: float, x: float) -> float:
    """Upper incomplete gamma Q(a, x) via modified Lentz continued fraction."""
    gln = math.lgamma(a)
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b if abs(b) > tiny else 1.0 / tiny
    h = d
    for i in range(1, 250):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return max(0.0, min(1.0, math.exp(-x + a * math.log(x) - gln) * h))


def chi_square_upper_tail_p(chi_sq: float, df: int) -> float:
    """Compute exact upper-tail p-value P(X^2 >= chi_sq) for chi-square distribution."""
    if df <= 0:
        return 1.0
    if chi_sq <= 0.0:
        return 1.0
    if math.isinf(chi_sq):
        return 0.0
    a = 0.5 * df
    x = 0.5 * chi_sq
    if x < a + 1.0:
        return max(0.0, min(1.0, 1.0 - _gamma_inc_series(a, x)))
    return _gamma_inc_cf(a, x)


def welford_accumulate(values: Sequence[float]) -> WelfordAccumulatorState:
    """Compute running mean and M2 via single-pass Welford algorithm without E[x^2]-E[x]^2."""
    if not values:
        raise WatchdogInputError("Pressure telemetry sequence cannot be empty")
    count = 0
    mean = 0.0
    m2 = 0.0
    min_val = math.inf
    max_val = -math.inf
    for raw in values:
        val = float(raw)
        if not math.isfinite(val):
            raise WatchdogInputError(f"Non-finite telemetry reading encountered: {raw!r}")
        count += 1
        delta = val - mean
        mean += delta / count
        delta2 = val - mean
        m2 += delta * delta2
        if val < min_val:
            min_val = val
        if val > max_val:
            max_val = val
    return WelfordAccumulatorState(
        count=count,
        mean=mean,
        m2=max(0.0, m2),
        min_val=min_val,
        max_val=max_val,
    )


def merge_welford_states(
    state_a: WelfordAccumulatorState,
    state_b: WelfordAccumulatorState,
) -> WelfordAccumulatorState:
    """Parallel Chan-Golub-LeVeque merge of two Welford accumulators."""
    if state_a.count == 0:
        return state_b
    if state_b.count == 0:
        return state_a
    total_n = state_a.count + state_b.count
    delta = state_b.mean - state_a.mean
    merged_mean = state_a.mean + delta * (state_b.count / total_n)
    merged_m2 = state_a.m2 + state_b.m2 + (delta * delta) * (state_a.count * state_b.count / total_n)
    return WelfordAccumulatorState(
        count=total_n,
        mean=merged_mean,
        m2=max(0.0, merged_m2),
        min_val=min(state_a.min_val, state_b.min_val),
        max_val=max(state_a.max_val, state_b.max_val),
    )


def welford_standardize(
    values: Sequence[float],
    eps: float = DEFAULT_WELFORD_EPS,
    use_population: bool = True,
) -> tuple[WelfordAccumulatorState, tuple[float, ...], bool]:
    """Standardize telemetry readings using Welford variance with eps inside sqrt(var + eps)."""
    if eps <= 0.0 or not math.isfinite(eps):
        raise WatchdogInputError(f"eps must be positive finite, got {eps!r}")
    state = welford_accumulate(values)
    variance = state.population_variance() if use_population else state.sample_variance()
    zero_var_guarded = variance <= 1e-18
    denom = math.sqrt(variance + eps)
    z_scores = tuple((float(v) - state.mean) / denom for v in values)
    return state, z_scores, zero_var_guarded


class CrackpSrmWatchdogService:
    """Monitors experiment traffic split integrity (SRM) and IP/cracking-pressure drift."""

    def __init__(
        self,
        srm_p_threshold: float = 0.001,
        welford_eps: float = DEFAULT_WELFORD_EPS,
        z_drift_threshold: float = 3.5,
    ) -> None:
        if not (0.0 < srm_p_threshold < 1.0):
            raise WatchdogInputError("srm_p_threshold must lie in (0, 1)")
        if welford_eps <= 0.0:
            raise WatchdogInputError("welford_eps must be positive")
        self.srm_p_threshold = srm_p_threshold
        self.welford_eps = welford_eps
        self.z_drift_threshold = z_drift_threshold

    def check_srm(
        self,
        exp_id: str,
        arm_counts: Sequence[ArmTrafficCount],
    ) -> SrmCheckResult:
        """Run Pearson Chi-square goodness-of-fit SRM probe across arm allocations."""
        if not exp_id.strip():
            raise WatchdogInputError("exp_id must be non-empty")
        if len(arm_counts) < 2:
            raise WatchdogInputError("SRM check requires at least 2 experiment arms")

        ratio_sum = sum(a.expected_ratio for a in arm_counts)
        if ratio_sum <= 0.0 or any(a.expected_ratio <= 0.0 for a in arm_counts):
            raise WatchdogInputError("All expected_ratio values must be positive")
        if any(a.observed_count < 0 for a in arm_counts):
            raise WatchdogInputError("Observed arm counts cannot be negative")

        total_obs = sum(a.observed_count for a in arm_counts)
        if total_obs == 0:
            return SrmCheckResult(
                exp_id=exp_id,
                total_samples=0,
                chi_square=0.0,
                degrees_of_freedom=len(arm_counts) - 1,
                p_value=1.0,
                srm_alert=False,
                arm_deviations={a.arm_id: 0.0 for a in arm_counts},
                reason_code="SRM_INSUFFICIENT_SAMPLES",
            )

        chi_sq = 0.0
        deviations: dict[str, float] = {}
        for item in arm_counts:
            norm_ratio = item.expected_ratio / ratio_sum
            expected = total_obs * norm_ratio
            chi_sq += ((item.observed_count - expected) ** 2) / expected
            obs_share = item.observed_count / total_obs
            deviations[item.arm_id] = round(obs_share - norm_ratio, 6)

        df = len(arm_counts) - 1
        p_val = chi_square_upper_tail_p(chi_sq, df)
        alert = p_val < self.srm_p_threshold
        return SrmCheckResult(
            exp_id=exp_id,
            total_samples=total_obs,
            chi_square=round(chi_sq, 6),
            degrees_of_freedom=df,
            p_value=p_val,
            srm_alert=alert,
            arm_deviations=deviations,
            reason_code="SRM_MISMATCH_DETECTED" if alert else "SRM_BALANCED",
        )

    def evaluate_pressure_drift(
        self,
        metric_name: str,
        arm_id: str,
        readings: Sequence[float],
        nominal_baseline: float | None = None,
        max_mean_shift: float | None = None,
    ) -> PressureDriftReport:
        """Analyze IP-creep or cracking-pressure readings with Welford stability."""
        if not metric_name.strip() or not arm_id.strip():
            raise WatchdogInputError("metric_name and arm_id must be non-empty")
        state, z_scores, zero_var = welford_standardize(
            readings,
            eps=self.welford_eps,
            use_population=True,
        )
        variance = state.population_variance()
        std_dev = math.sqrt(variance)
        max_abs_z = max((abs(z) for z in z_scores), default=0.0)
        baseline_shift_alert = (
            nominal_baseline is not None
            and max_mean_shift is not None
            and abs(state.mean - nominal_baseline) > max_mean_shift
        )
        drift_alert = (max_abs_z > self.z_drift_threshold and not zero_var) or baseline_shift_alert
        if zero_var and not baseline_shift_alert:
            status_code = "ZERO_VARIANCE_STABLE"
        elif drift_alert:
            status_code = "PRESSURE_DRIFT_ALERT"
        else:
            status_code = "PRESSURE_NOMINAL"

        return PressureDriftReport(
            metric_name=metric_name,
            arm_id=arm_id,
            sample_count=state.count,
            mean=state.mean,
            variance=variance,
            std_dev=std_dev,
            z_scores=z_scores,
            zero_variance_guarded=zero_var,
            drift_alert=drift_alert,
            status_code=status_code,
        )
