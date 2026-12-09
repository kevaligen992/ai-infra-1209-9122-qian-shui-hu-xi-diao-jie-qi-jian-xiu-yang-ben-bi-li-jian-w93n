"""Shifted LogSumExp/Softmax and CUPED variance-reduced uplift estimator."""

from .contracts import (
    CupedObservation,
    CupedUpliftResult,
    PropensityBatch,
    SoftmaxStabilityReport,
    UpliftEvalError,
)
from .service import (
    ScubaUpliftEvalService,
    decimal_softmax_reference,
    shifted_logsumexp,
    shifted_softmax,
)

__all__ = [
    "CupedObservation",
    "CupedUpliftResult",
    "PropensityBatch",
    "SoftmaxStabilityReport",
    "UpliftEvalError",
    "ScubaUpliftEvalService",
    "decimal_softmax_reference",
    "shifted_logsumexp",
    "shifted_softmax",
]
