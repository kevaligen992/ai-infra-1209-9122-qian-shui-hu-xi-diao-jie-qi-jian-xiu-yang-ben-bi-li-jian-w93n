"""Contracts for Helmholtz free-energy OOD probe and empty/zero-positive safe arm evaluation."""

from __future__ import annotations

from dataclasses import dataclass


class ProbeError(ValueError):
    """Raised when OOD probe inputs or calibration parameters are invalid."""


@dataclass(frozen=True)
class ProbeCandidate:
    """Single scored technician recommendation candidate for safety probing."""

    sample_id: str
    arm_id: str
    logits: tuple[float, ...]
    label: int
    score: float

    def predicted_positive(self, threshold: float = 0.5) -> bool:
        return self.score >= threshold


@dataclass(frozen=True)
class OodRejectionResult:
    """Helmholtz free-energy OOD gate decision for one candidate."""

    sample_id: str
    free_energy: float
    calibrated_probs: tuple[float, ...]
    temperature: float
    is_ood: bool
    decision: str
    reason_code: str

    def max_confidence(self) -> float:
        return max(self.calibrated_probs) if self.calibrated_probs else 0.0


@dataclass(frozen=True)
class CalibrationMetrics:
    """Expected Calibration Error (ECE) and Brier score diagnostics."""

    ece: float
    brier_score: float
    sample_count: int
    temperature: float


@dataclass(frozen=True)
class ArmEvalSafetyReport:
    """Safe evaluation metrics per arm handling empty arms and zero-positive buckets."""

    arm_id: str
    total_count: int
    positive_count: int
    negative_count: int
    predicted_positive_count: int
    precision: float | None
    recall: float | None
    f1: float | None
    pr_auc: float | None
    status_code: str
    warnings: tuple[str, ...]

    def has_degenerate_bucket(self) -> bool:
        return self.status_code in {"EMPTY_ARM", "ZERO_POSITIVES", "ZERO_PREDICTED_POSITIVES"}
