"""Numerically stable Shifted LogSumExp/Softmax and CUPED uplift estimation."""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from typing import Sequence

from .contracts import (
    CupedObservation,
    CupedUpliftResult,
    PropensityBatch,
    SoftmaxStabilityReport,
    UpliftEvalError,
)


def shifted_logsumexp(logits: Sequence[float]) -> float:
    """Compute log(sum(exp(x))) safely by subtracting max(x) first."""
    if not logits:
        raise UpliftEvalError("logits sequence cannot be empty")
    values = [float(x) for x in logits]
    if any(not math.isfinite(x) for x in values):
        raise UpliftEvalError("logits must contain only finite floats")
    max_val = max(values)
    exp_sum = sum(math.exp(x - max_val) for x in values)
    return max_val + math.log(exp_sum)


def shifted_softmax(logits: Sequence[float], temperature: float = 1.0) -> tuple[float, ...]:
    """Compute overflow/underflow-safe Softmax probabilities via shifted LogSumExp."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise UpliftEvalError(f"temperature must be positive finite, got {temperature!r}")
    if not logits:
        raise UpliftEvalError("logits sequence cannot be empty")
    scaled = [float(x) / temperature for x in logits]
    if any(not math.isfinite(x) for x in scaled):
        raise UpliftEvalError("Scaled logits contain non-finite values")
    lse = shifted_logsumexp(scaled)
    probs = [math.exp(x - lse) for x in scaled]
    total = sum(probs)
    if total <= 0.0 or not math.isfinite(total):
        raise UpliftEvalError("Softmax normalization produced invalid probability sum")
    return tuple(p / total for p in probs)


def decimal_softmax_reference(
    logits: Sequence[float],
    temperature: float = 1.0,
    precision: int = 60,
) -> tuple[float, ...]:
    """High-precision Decimal Softmax oracle (60 digits default) for parity verification."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise UpliftEvalError("temperature must be positive finite")
    if not logits:
        raise UpliftEvalError("logits sequence cannot be empty")
    with localcontext() as ctx:
        ctx.prec = precision
        dec_temp = Decimal(str(temperature))
        scaled = [Decimal(str(float(x))) / dec_temp for x in logits]
        max_dec = max(scaled)
        exps = [(val - max_dec).exp() for val in scaled]
        denom = sum(exps)
        return tuple(float(e / denom) for e in exps)


class ScubaUpliftEvalService:
    """Computes overflow-free propensity Softmax and CUPED variance-reduced uplift."""

    def __init__(self, parity_precision: int = 60) -> None:
        if parity_precision < 30:
            raise UpliftEvalError("parity_precision must be >= 30 digits")
        self.parity_precision = parity_precision

    def evaluate_propensities(self, batch: PropensityBatch) -> SoftmaxStabilityReport:
        """Score propensity logits and verify max absolute error against Decimal oracle."""
        if not batch.arm_ids:
            raise UpliftEvalError("arm_ids cannot be empty")
        if not batch.raw_logits:
            raise UpliftEvalError("raw_logits cannot be empty")
        if batch.temperature <= 0.0 or not math.isfinite(batch.temperature):
            raise UpliftEvalError("temperature must be positive finite")

        num_arms = len(batch.arm_ids)
        prob_rows: list[tuple[float, ...]] = []
        lse_rows: list[float] = []
        max_diff = 0.0
        overflow_prevented = False

        for row in batch.raw_logits:
            if len(row) != num_arms:
                raise UpliftEvalError(
                    f"Logit row length {len(row)} does not match arm count {num_arms}"
                )
            scaled = [float(v) / batch.temperature for v in row]
            if any(abs(v) >= 100.0 for v in scaled):
                overflow_prevented = True
            lse_val = shifted_logsumexp(scaled)
            probs = shifted_softmax(row, temperature=batch.temperature)
            ref_probs = decimal_softmax_reference(
                row,
                temperature=batch.temperature,
                precision=self.parity_precision,
            )
            row_diff = max(abs(a - b) for a, b in zip(probs, ref_probs))
            if row_diff > max_diff:
                max_diff = row_diff
            prob_rows.append(probs)
            lse_rows.append(lse_val)

        return SoftmaxStabilityReport(
            probabilities=tuple(prob_rows),
            log_sum_exp=tuple(lse_rows),
            max_abs_diff_vs_decimal=max_diff,
            overflow_prevented=overflow_prevented,
            status_code="PROPENSITY_STABLE",
        )

    @staticmethod
    def _mean(vals: Sequence[float]) -> float:
        return sum(vals) / len(vals)

    @staticmethod
    def _sample_var_centered(vals: Sequence[float], mean_val: float) -> float:
        if len(vals) < 2:
            return 0.0
        return sum((v - mean_val) ** 2 for v in vals) / (len(vals) - 1)

    def estimate_cuped_uplift(
        self,
        observations: Sequence[CupedObservation],
        control_label: str = "control",
        treatment_label: str = "treatment",
    ) -> CupedUpliftResult:
        """Estimate treatment uplift using CUPED pre-experiment covariate adjustment."""
        if not observations:
            raise UpliftEvalError("CUPED observations cannot be empty")
        ctrl_obs: list[CupedObservation] = []
        trt_obs: list[CupedObservation] = []
        for obs in observations:
            if not math.isfinite(obs.outcome_y) or not math.isfinite(obs.covariate_x):
                raise UpliftEvalError(f"Non-finite value in observation {obs.request_id}")
            if obs.arm == control_label:
                ctrl_obs.append(obs)
            elif obs.arm == treatment_label:
                trt_obs.append(obs)
            else:
                raise UpliftEvalError(f"Unexpected arm label {obs.arm!r} in observation {obs.request_id}")

        if len(ctrl_obs) < 2 or len(trt_obs) < 2:
            return CupedUpliftResult(
                control_count=len(ctrl_obs),
                treatment_count=len(trt_obs),
                raw_uplift=0.0,
                cuped_theta=0.0,
                cuped_uplift=0.0,
                raw_variance=0.0,
                cuped_variance=0.0,
                variance_reduction_pct=0.0,
                ci_low=0.0,
                ci_high=0.0,
                status_code="INSUFFICIENT_ARM_SAMPLES",
            )

        all_obs = ctrl_obs + trt_obs
        pooled_x_mean = self._mean([o.covariate_x for o in all_obs])
        pooled_y_mean = self._mean([o.outcome_y for o in all_obs])
        n_all = len(all_obs)
        var_x = sum((o.covariate_x - pooled_x_mean) ** 2 for o in all_obs) / (n_all - 1)
        cov_xy = sum(
            (o.covariate_x - pooled_x_mean) * (o.outcome_y - pooled_y_mean)
            for o in all_obs
        ) / (n_all - 1)
        theta = (cov_xy / var_x) if var_x > 1e-18 else 0.0

        ctrl_y = [o.outcome_y for o in ctrl_obs]
        trt_y = [o.outcome_y for o in trt_obs]
        raw_uplift = self._mean(trt_y) - self._mean(ctrl_y)

        ctrl_adj = [o.outcome_y - theta * (o.covariate_x - pooled_x_mean) for o in ctrl_obs]
        trt_adj = [o.outcome_y - theta * (o.covariate_x - pooled_x_mean) for o in trt_obs]
        cuped_uplift = self._mean(trt_adj) - self._mean(ctrl_adj)

        raw_var_se2 = (
            self._sample_var_centered(ctrl_y, self._mean(ctrl_y)) / len(ctrl_y)
            + self._sample_var_centered(trt_y, self._mean(trt_y)) / len(trt_y)
        )
        cuped_var_se2 = (
            self._sample_var_centered(ctrl_adj, self._mean(ctrl_adj)) / len(ctrl_adj)
            + self._sample_var_centered(trt_adj, self._mean(trt_adj)) / len(trt_adj)
        )
        if raw_var_se2 > 1e-18:
            var_red_pct = ((raw_var_se2 - cuped_var_se2) / raw_var_se2) * 100.0
        else:
            var_red_pct = 0.0

        se = math.sqrt(max(0.0, cuped_var_se2))
        ci_low = cuped_uplift - 1.96 * se
        ci_high = cuped_uplift + 1.96 * se

        return CupedUpliftResult(
            control_count=len(ctrl_obs),
            treatment_count=len(trt_obs),
            raw_uplift=round(raw_uplift, 6),
            cuped_theta=round(theta, 6),
            cuped_uplift=round(cuped_uplift, 6),
            raw_variance=round(raw_var_se2, 8),
            cuped_variance=round(cuped_var_se2, 8),
            variance_reduction_pct=round(var_red_pct, 4),
            ci_low=round(ci_low, 6),
            ci_high=round(ci_high, 6),
            status_code="CUPED_ESTIMATED",
        )
