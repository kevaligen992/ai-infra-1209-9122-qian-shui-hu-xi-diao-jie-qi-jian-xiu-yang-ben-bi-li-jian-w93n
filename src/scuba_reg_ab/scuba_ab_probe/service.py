"""Helmholtz free-energy OOD rejection, temperature calibration, and degenerate-arm safe metrics."""

from __future__ import annotations

import math
from typing import Sequence

from scuba_reg_ab.scuba_uplift_eval.service import shifted_logsumexp, shifted_softmax

from .contracts import (
    ArmEvalSafetyReport,
    CalibrationMetrics,
    OodRejectionResult,
    ProbeCandidate,
    ProbeError,
)


def helmholtz_free_energy(logits: Sequence[float], temperature: float = 1.0) -> float:
    """Compute Helmholtz free energy E(x; T) = -T * LogSumExp(logits / T) safely."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ProbeError(f"temperature must be positive finite, got {temperature!r}")
    if not logits:
        raise ProbeError("logits sequence cannot be empty")
    scaled = [float(x) / temperature for x in logits]
    if any(not math.isfinite(v) for v in scaled):
        raise ProbeError("logits contain non-finite entries")
    return -temperature * shifted_logsumexp(scaled)


def compute_ece_and_brier(
    probs_list: Sequence[Sequence[float]],
    labels: Sequence[int],
    temperature: float = 1.0,
    num_bins: int = 10,
) -> CalibrationMetrics:
    """Compute Expected Calibration Error (ECE) and multi-class/binary Brier score."""
    if len(probs_list) != len(labels):
        raise ProbeError("probs_list and labels length mismatch")
    if not probs_list:
        raise ProbeError("Cannot compute calibration metrics on empty dataset")
    if num_bins < 2:
        raise ProbeError("num_bins must be >= 2")

    n = len(probs_list)
    bin_counts = [0] * num_bins
    bin_conf_sum = [0.0] * num_bins
    bin_acc_sum = [0.0] * num_bins
    brier_total = 0.0

    for probs, label in zip(probs_list, labels):
        if not probs:
            raise ProbeError("Empty probability vector encountered")
        pred_cls = max(range(len(probs)), key=lambda idx: probs[idx])
        conf = float(probs[pred_cls])
        acc = 1.0 if pred_cls == int(label) else 0.0
        bin_idx = min(num_bins - 1, max(0, int(conf * num_bins)))
        bin_counts[bin_idx] += 1
        bin_conf_sum[bin_idx] += conf
        bin_acc_sum[bin_idx] += acc

        for cls_idx, p in enumerate(probs):
            target = 1.0 if cls_idx == int(label) else 0.0
            brier_total += (float(p) - target) ** 2

    ece = 0.0
    for idx in range(num_bins):
        cnt = bin_counts[idx]
        if cnt > 0:
            avg_conf = bin_conf_sum[idx] / cnt
            avg_acc = bin_acc_sum[idx] / cnt
            ece += (cnt / n) * abs(avg_acc - avg_conf)

    return CalibrationMetrics(
        ece=round(ece, 6),
        brier_score=round(brier_total / n, 6),
        sample_count=n,
        temperature=round(temperature, 6),
    )


class ScubaAbProbeService:
    """Provides temperature scaling calibration, Helmholtz OOD gating, and safe arm evaluation."""

    def __init__(
        self,
        temperature: float = 1.45,
        ood_energy_threshold: float = -1.15,
        score_threshold: float = 0.5,
    ) -> None:
        if temperature <= 0.0 or not math.isfinite(temperature):
            raise ProbeError("temperature must be positive finite")
        if not math.isfinite(ood_energy_threshold):
            raise ProbeError("ood_energy_threshold must be finite")
        if not (0.0 <= score_threshold <= 1.0):
            raise ProbeError("score_threshold must lie in [0, 1]")
        self.temperature = temperature
        self.ood_energy_threshold = ood_energy_threshold
        self.score_threshold = score_threshold

    def fit_temperature_scaling(
        self,
        logits_batch: Sequence[Sequence[float]],
        labels: Sequence[int],
        t_min: float = 0.5,
        t_max: float = 6.0,
        steps: int = 110,
    ) -> tuple[float, CalibrationMetrics, CalibrationMetrics]:
        """Find temperature minimizing NLL on calibration set and return before/after ECE."""
        if len(logits_batch) != len(labels) or not logits_batch:
            raise ProbeError("Calibration logits_batch and labels must be non-empty and aligned")
        if t_min <= 0.0 or t_min >= t_max:
            raise ProbeError("Invalid temperature search bounds")

        uncal_probs = [shifted_softmax(row, temperature=1.0) for row in logits_batch]
        before_metrics = compute_ece_and_brier(uncal_probs, labels, temperature=1.0)

        best_t = 1.0
        best_nll = math.inf
        step_size = (t_max - t_min) / max(1, steps)
        for i in range(steps + 1):
            cand_t = t_min + i * step_size
            nll = 0.0
            for row, lbl in zip(logits_batch, labels):
                probs = shifted_softmax(row, temperature=cand_t)
                idx = int(lbl)
                if idx < 0 or idx >= len(probs):
                    raise ProbeError(f"Label {idx} out of range for {len(probs)} classes")
                nll -= math.log(max(1e-15, probs[idx]))
            if nll < best_nll:
                best_nll = nll
                best_t = cand_t

        self.temperature = best_t
        cal_probs = [shifted_softmax(row, temperature=best_t) for row in logits_batch]
        after_metrics = compute_ece_and_brier(cal_probs, labels, temperature=best_t)
        return best_t, before_metrics, after_metrics

    def check_ood_candidate(
        self,
        sample_id: str,
        logits: Sequence[float],
        temperature_override: float | None = None,
        energy_threshold_override: float | None = None,
    ) -> OodRejectionResult:
        """Evaluate Helmholtz free energy and reject high-energy OOD inputs."""
        if not sample_id.strip():
            raise ProbeError("sample_id must be non-empty")
        temp = temperature_override if temperature_override is not None else self.temperature
        threshold = (
            energy_threshold_override
            if energy_threshold_override is not None
            else self.ood_energy_threshold
        )
        energy = helmholtz_free_energy(logits, temperature=temp)
        probs = shifted_softmax(logits, temperature=temp)
        is_ood = energy > threshold
        return OodRejectionResult(
            sample_id=sample_id,
            free_energy=round(energy, 6),
            calibrated_probs=probs,
            temperature=round(temp, 6),
            is_ood=is_ood,
            decision="REJECT_OOD" if is_ood else "ACCEPT",
            reason_code="OOD_FREE_ENERGY_EXCEEDED" if is_ood else "IN_DISTRIBUTION_CALIBRATED",
        )

    @staticmethod
    def _compute_trapezoidal_pr_auc(candidates: Sequence[ProbeCandidate]) -> float:
        ordered = sorted(candidates, key=lambda c: (-c.score, c.sample_id))
        total_pos = sum(1 for c in ordered if c.label == 1)
        if total_pos == 0:
            return 0.0
        tp = 0
        fp = 0
        prev_recall = 0.0
        prev_precision = 1.0
        area = 0.0
        for cand in ordered:
            if cand.label == 1:
                tp += 1
            else:
                fp += 1
            recall = tp / total_pos
            precision = tp / (tp + fp)
            area += (recall - prev_recall) * 0.5 * (precision + prev_precision)
            prev_recall = recall
            prev_precision = precision
        return max(0.0, min(1.0, area))

    def evaluate_arm_safety(
        self,
        arm_id: str,
        candidates: Sequence[ProbeCandidate],
        score_threshold: float | None = None,
    ) -> ArmEvalSafetyReport:
        """Evaluate precision/recall/F1/PR-AUC safely even for empty or zero-positive arms."""
        if not arm_id.strip():
            raise ProbeError("arm_id must be non-empty")
        thresh = self.score_threshold if score_threshold is None else score_threshold
        arm_cands = [c for c in candidates if c.arm_id == arm_id]
        total = len(arm_cands)

        if total == 0:
            return ArmEvalSafetyReport(
                arm_id=arm_id,
                total_count=0,
                positive_count=0,
                negative_count=0,
                predicted_positive_count=0,
                precision=None,
                recall=None,
                f1=None,
                pr_auc=None,
                status_code="EMPTY_ARM",
                warnings=("EMPTY_ARM_NO_SAMPLES",),
            )

        for cand in arm_cands:
            if cand.label not in (0, 1):
                raise ProbeError(f"Candidate {cand.sample_id} has invalid binary label {cand.label!r}")
            if not math.isfinite(cand.score):
                raise ProbeError(f"Candidate {cand.sample_id} has non-finite score {cand.score!r}")

        pos_count = sum(1 for c in arm_cands if c.label == 1)
        neg_count = total - pos_count
        tp = sum(1 for c in arm_cands if c.label == 1 and c.score >= thresh)
        fp = sum(1 for c in arm_cands if c.label == 0 and c.score >= thresh)
        pred_pos = tp + fp

        if pos_count == 0:
            precision_val: float | None = 0.0 if pred_pos > 0 else None
            return ArmEvalSafetyReport(
                arm_id=arm_id,
                total_count=total,
                positive_count=0,
                negative_count=neg_count,
                predicted_positive_count=pred_pos,
                precision=precision_val,
                recall=None,
                f1=None,
                pr_auc=None,
                status_code="ZERO_POSITIVES",
                warnings=("ALL_NEGATIVE_BUCKET_SKIPPED_RECALL_AND_PRAUC",),
            )

        recall = tp / pos_count
        pr_auc = round(self._compute_trapezoidal_pr_auc(arm_cands), 6)
        if pred_pos == 0:
            return ArmEvalSafetyReport(
                arm_id=arm_id,
                total_count=total,
                positive_count=pos_count,
                negative_count=neg_count,
                predicted_positive_count=0,
                precision=0.0,
                recall=0.0,
                f1=0.0,
                pr_auc=pr_auc,
                status_code="ZERO_PREDICTED_POSITIVES",
                warnings=("NO_CANDIDATE_ABOVE_THRESHOLD",),
            )

        precision = tp / pred_pos
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
        return ArmEvalSafetyReport(
            arm_id=arm_id,
            total_count=total,
            positive_count=pos_count,
            negative_count=neg_count,
            predicted_positive_count=pred_pos,
            precision=round(precision, 6),
            recall=round(recall, 6),
            f1=round(f1, 6),
            pr_auc=pr_auc,
            status_code="EVAL_OK",
            warnings=(),
        )
