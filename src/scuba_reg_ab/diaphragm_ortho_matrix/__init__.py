"""Orthogonal layer matrix and mutual-exclusion arbitration package."""

from .contracts import (
    ConflictRecord,
    ExclusionRule,
    LayerCandidateAssignment,
    LayerDecision,
    LayerDefinition,
    MatrixCacheStats,
    MatrixResolutionError,
    MatrixResolutionVoucher,
)
from .service import DiaphragmOrthoMatrixService

__all__ = [
    "ConflictRecord",
    "ExclusionRule",
    "LayerCandidateAssignment",
    "LayerDecision",
    "LayerDefinition",
    "MatrixCacheStats",
    "MatrixResolutionError",
    "MatrixResolutionVoucher",
    "DiaphragmOrthoMatrixService",
]
