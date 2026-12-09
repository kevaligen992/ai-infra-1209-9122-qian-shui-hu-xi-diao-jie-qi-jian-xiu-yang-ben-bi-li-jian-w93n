"""Contracts for orthogonal layer assignment, priority exclusion arbitration, and config_hash cache."""

from __future__ import annotations

from dataclasses import dataclass, field


class MatrixResolutionError(ValueError):
    """Raised when orthogonal matrix layer definitions or rules are inconsistent."""


@dataclass(frozen=True)
class LayerDefinition:
    """Configuration for a single orthogonal experiment layer."""

    layer_id: str
    domain_stage: str
    salt: str
    mutual_exclusion_group: str
    priority: int
    default_arm: str
    allowed_arms: tuple[str, ...]


@dataclass(frozen=True)
class ExclusionRule:
    """Deterministic mutual-exclusion rule across orthogonal layers."""

    rule_id: str
    source_layer: str
    source_arm: str
    blocked_layer: str
    blocked_arms: tuple[str, ...]
    priority: int
    tie_breaker_key: str
    override_arm: str
    reason_code: str


@dataclass(frozen=True)
class LayerCandidateAssignment:
    """Candidate bucketed assignment entering mutual-exclusion arbitration."""

    layer_id: str
    exp_id: str | None
    candidate_arm: str
    bucket_slot: int
    layer_priority: int


@dataclass(frozen=True)
class ConflictRecord:
    """Audit record documenting an exclusion conflict and arbitration outcome."""

    winning_rule_id: str
    suppressed_rule_ids: tuple[str, ...]
    source_layer: str
    blocked_layer: str
    original_arm: str
    resolved_arm: str
    reason_code: str


@dataclass(frozen=True)
class LayerDecision:
    """Final arbitrated decision for a single orthogonal layer."""

    layer_id: str
    exp_id: str | None
    assigned_arm: str
    bucket_slot: int
    was_arbitrated: bool
    winning_rule_id: str | None
    suppressed_rules: tuple[str, ...] = ()
    reason_code: str = "ORTHO_PASS"


@dataclass(frozen=True)
class MatrixCacheStats:
    """Observability counters for config_hash-keyed matrix decision cache."""

    active_config_hash: str
    entry_count: int
    hits: int
    misses: int
    invalidations: int


@dataclass(frozen=True)
class MatrixResolutionVoucher:
    """Complete deterministic orthogonal layer resolution voucher."""

    request_id: str
    config_hash: str
    cache_hit: bool
    layer_decisions: tuple[LayerDecision, ...]
    conflict_records: tuple[ConflictRecord, ...]
    final_tech_strategy: dict[str, str] = field(default_factory=dict)
    voucher_digest: str = ""
