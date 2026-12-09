"""Helmholtz free-energy OOD rejection, temperature calibration, and safe arm evaluation."""

from .contracts import (
    ArmEvalSafetyReport,
    CalibrationMetrics,
    OodRejectionResult,
    ProbeCandidate,
    ProbeError,
)
from .service import (
    ScubaAbProbeService,
    compute_ece_and_brier,
    helmholtz_free_energy,
)

__all__ = [
    "ArmEvalSafetyReport",
    "CalibrationMetrics",
    "OodRejectionResult",
    "ProbeCandidate",
    "ProbeError",
    "ScubaAbProbeService",
    "compute_ece_and_brier",
    "helmholtz_free_energy",
]
