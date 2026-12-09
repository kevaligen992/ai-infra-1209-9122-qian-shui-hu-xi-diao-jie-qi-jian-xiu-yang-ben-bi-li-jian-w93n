"""Orthogonal layer matrix resolution with order-invariant arbitration and config_hash cache."""

from __future__ import annotations

import hashlib
import json
import threading
from typing import Iterable, Sequence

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


class DiaphragmOrthoMatrixService:
    """Resolves orthogonal experiment layers with priority arbitration and config_hash caching."""

    def __init__(
        self,
        layers: Sequence[LayerDefinition] = (),
        rules: Sequence[ExclusionRule] = (),
        config_hash: str = "seed-v1",
    ) -> None:
        self._lock = threading.RLock()
        self._layers: dict[str, LayerDefinition] = {}
        self._rules: list[ExclusionRule] = []
        self._active_config_hash = config_hash
        self._cache: dict[tuple[str, str], MatrixResolutionVoucher] = {}
        self._hits = 0
        self._misses = 0
        self._invalidations = 0
        if layers or rules:
            self.configure(layers, rules, config_hash)

    def configure(
        self,
        layers: Sequence[LayerDefinition],
        rules: Sequence[ExclusionRule],
        config_hash: str,
    ) -> None:
        """Replace layer topology and exclusion rules under a new config_hash."""
        if not config_hash or not config_hash.strip():
            raise MatrixResolutionError("config_hash must be non-empty")
        layer_map: dict[str, LayerDefinition] = {}
        for layer in layers:
            if not layer.layer_id or layer.layer_id in layer_map:
                raise MatrixResolutionError(f"Duplicate or empty layer_id: {layer.layer_id!r}")
            if layer.default_arm not in layer.allowed_arms:
                raise MatrixResolutionError(
                    f"Layer {layer.layer_id} default_arm {layer.default_arm!r} not in allowed_arms"
                )
            layer_map[layer.layer_id] = layer

        seen_rule_ids: set[str] = set()
        validated_rules: list[ExclusionRule] = []
        for rule in rules:
            if not rule.rule_id or rule.rule_id in seen_rule_ids:
                raise MatrixResolutionError(f"Duplicate or empty rule_id: {rule.rule_id!r}")
            seen_rule_ids.add(rule.rule_id)
            if rule.source_layer == rule.blocked_layer:
                raise MatrixResolutionError(f"Self-blocking rule {rule.rule_id} is prohibited")
            if layer_map:
                if rule.source_layer not in layer_map or rule.blocked_layer not in layer_map:
                    raise MatrixResolutionError(
                        f"Rule {rule.rule_id} references unknown layer {rule.source_layer}->{rule.blocked_layer}"
                    )
                blocked_def = layer_map[rule.blocked_layer]
                if rule.override_arm not in blocked_def.allowed_arms:
                    raise MatrixResolutionError(
                        f"Rule {rule.rule_id} override_arm {rule.override_arm!r} not allowed on {rule.blocked_layer}"
                    )
            validated_rules.append(rule)

        with self._lock:
            self._layers = layer_map
            self._rules = sorted(validated_rules, key=self._rule_sort_key)
            if config_hash != self._active_config_hash:
                self._invalidate_locked(config_hash)
            else:
                self._cache.clear()

    @staticmethod
    def _rule_sort_key(rule: ExclusionRule) -> tuple[int, str, str]:
        return (-rule.priority, rule.tie_breaker_key, rule.rule_id)

    def invalidate_by_config_hash(self, new_config_hash: str) -> int:
        """Purge cached decisions from prior config_hash values and record invalidation."""
        if not new_config_hash or not new_config_hash.strip():
            raise MatrixResolutionError("new_config_hash must be non-empty")
        with self._lock:
            return self._invalidate_locked(new_config_hash)

    def _invalidate_locked(self, new_config_hash: str) -> int:
        evicted = sum(1 for key in self._cache if key[0] != new_config_hash)
        self._cache = {k: v for k, v in self._cache.items() if k[0] == new_config_hash}
        if new_config_hash != self._active_config_hash:
            self._active_config_hash = new_config_hash
            self._invalidations += 1
        return evicted

    def cache_stats(self) -> MatrixCacheStats:
        with self._lock:
            return MatrixCacheStats(
                active_config_hash=self._active_config_hash,
                entry_count=len(self._cache),
                hits=self._hits,
                misses=self._misses,
                invalidations=self._invalidations,
            )

    @staticmethod
    def _build_request_fingerprint(
        request_id: str,
        candidates: Sequence[LayerCandidateAssignment],
        rules: Sequence[ExclusionRule],
        stage_type: str,
    ) -> str:
        canonical_cands = [
            {
                "layer_id": c.layer_id,
                "exp_id": c.exp_id,
                "candidate_arm": c.candidate_arm,
                "bucket_slot": c.bucket_slot,
                "layer_priority": c.layer_priority,
            }
            for c in sorted(candidates, key=lambda item: item.layer_id)
        ]
        canonical_rules = [
            {
                "rule_id": r.rule_id,
                "priority": r.priority,
                "tie_breaker_key": r.tie_breaker_key,
                "source_layer": r.source_layer,
                "source_arm": r.source_arm,
                "blocked_layer": r.blocked_layer,
                "blocked_arms": sorted(r.blocked_arms),
                "override_arm": r.override_arm,
            }
            for r in sorted(rules, key=lambda r: (-r.priority, r.tie_breaker_key, r.rule_id))
        ]
        payload = json.dumps(
            {
                "request_id": request_id,
                "stage_type": stage_type,
                "candidates": canonical_cands,
                "rules": canonical_rules,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _arbitrate_candidates(
        self,
        candidates: Sequence[LayerCandidateAssignment],
        rules: Sequence[ExclusionRule],
    ) -> tuple[dict[str, LayerDecision], list[ConflictRecord]]:
        """Order-invariant mutual-exclusion arbitration across candidate layer assignments."""
        by_layer: dict[str, LayerCandidateAssignment] = {}
        for cand in sorted(candidates, key=lambda c: c.layer_id):
            if cand.layer_id in by_layer:
                raise MatrixResolutionError(f"Duplicate candidate for layer {cand.layer_id}")
            by_layer[cand.layer_id] = cand

        current_arms: dict[str, str] = {lid: cand.candidate_arm for lid, cand in by_layer.items()}
        winning_rule_by_layer: dict[str, ExclusionRule] = {}
        suppressed_by_layer: dict[str, list[str]] = {lid: [] for lid in by_layer}
        conflicts: list[ConflictRecord] = []

        # Canonicalize rule order completely independent of input permutation
        ordered_rules = sorted(rules, key=self._rule_sort_key)

        # Evaluate mutual-exclusion rules in strict descending priority order
        for rule in ordered_rules:
            src_arm = current_arms.get(rule.source_layer)
            tgt_arm = current_arms.get(rule.blocked_layer)
            if src_arm is None or tgt_arm is None:
                continue
            if src_arm != rule.source_arm:
                continue
            if tgt_arm not in rule.blocked_arms:
                continue

            if rule.blocked_layer in winning_rule_by_layer:
                # A strictly higher-priority (or tie-breaker winning) rule already arbitrated this layer
                suppressed_by_layer[rule.blocked_layer].append(rule.rule_id)
                continue

            # Check whether another already-applied rule had higher priority affecting the source
            original_arm = by_layer[rule.blocked_layer].candidate_arm
            current_arms[rule.blocked_layer] = rule.override_arm
            winning_rule_by_layer[rule.blocked_layer] = rule

        # Also record any lower-priority matching rules that would have fired on original candidate arms
        for rule in ordered_rules:
            if rule.blocked_layer not in winning_rule_by_layer:
                continue
            winner = winning_rule_by_layer[rule.blocked_layer]
            if rule.rule_id == winner.rule_id:
                continue
            src_cand = by_layer.get(rule.source_layer)
            tgt_cand = by_layer.get(rule.blocked_layer)
            if src_cand and tgt_cand:
                if (
                    current_arms.get(rule.source_layer) == rule.source_arm
                    and tgt_cand.candidate_arm in rule.blocked_arms
                    and rule.rule_id not in suppressed_by_layer[rule.blocked_layer]
                ):
                    suppressed_by_layer[rule.blocked_layer].append(rule.rule_id)

        decisions: dict[str, LayerDecision] = {}
        for lid in sorted(by_layer):
            cand = by_layer[lid]
            winner = winning_rule_by_layer.get(lid)
            suppressed = tuple(sorted(set(suppressed_by_layer.get(lid, []))))
            if winner is not None:
                decisions[lid] = LayerDecision(
                    layer_id=lid,
                    exp_id=cand.exp_id,
                    assigned_arm=current_arms[lid],
                    bucket_slot=cand.bucket_slot,
                    was_arbitrated=True,
                    winning_rule_id=winner.rule_id,
                    suppressed_rules=suppressed,
                    reason_code=winner.reason_code,
                )
                conflicts.append(
                    ConflictRecord(
                        winning_rule_id=winner.rule_id,
                        suppressed_rule_ids=suppressed,
                        source_layer=winner.source_layer,
                        blocked_layer=winner.blocked_layer,
                        original_arm=cand.candidate_arm,
                        resolved_arm=current_arms[lid],
                        reason_code=winner.reason_code,
                    )
                )
            else:
                decisions[lid] = LayerDecision(
                    layer_id=lid,
                    exp_id=cand.exp_id,
                    assigned_arm=cand.candidate_arm,
                    bucket_slot=cand.bucket_slot,
                    was_arbitrated=False,
                    winning_rule_id=None,
                    suppressed_rules=(),
                    reason_code="ORTHO_PASS",
                )
        return decisions, conflicts

    def resolve_matrix(
        self,
        request_id: str,
        candidates: Sequence[LayerCandidateAssignment],
        stage_type: str = "din_first_stage",
        rules_override: Sequence[ExclusionRule] | None = None,
        config_hash_override: str | None = None,
    ) -> MatrixResolutionVoucher:
        """Resolve orthogonal layer assignments, caching by active config_hash."""
        if not request_id or not request_id.strip():
            raise MatrixResolutionError("request_id must be non-empty")
        if not candidates:
            raise MatrixResolutionError("candidates must be non-empty")

        with self._lock:
            active_hash = config_hash_override or self._active_config_hash
            if active_hash != self._active_config_hash:
                self._invalidate_locked(active_hash)
            effective_rules = list(rules_override) if rules_override is not None else list(self._rules)
            fingerprint = self._build_request_fingerprint(request_id, candidates, effective_rules, stage_type)
            cache_key = (active_hash, fingerprint)

            cached = self._cache.get(cache_key)
            if cached is not None:
                self._hits += 1
                return MatrixResolutionVoucher(
                    request_id=cached.request_id,
                    config_hash=cached.config_hash,
                    cache_hit=True,
                    layer_decisions=cached.layer_decisions,
                    conflict_records=cached.conflict_records,
                    final_tech_strategy=dict(cached.final_tech_strategy),
                    voucher_digest=cached.voucher_digest,
                )

            self._misses += 1
            decisions_map, conflicts = self._arbitrate_candidates(candidates, effective_rules)
            ordered_decisions = tuple(decisions_map[k] for k in sorted(decisions_map))
            ordered_conflicts = tuple(sorted(conflicts, key=lambda c: (c.blocked_layer, c.winning_rule_id)))
            strategy = self._derive_tech_strategy(stage_type, ordered_decisions)
            digest_src = json.dumps(
                {
                    "request_id": request_id,
                    "config_hash": active_hash,
                    "decisions": [(d.layer_id, d.assigned_arm, d.winning_rule_id) for d in ordered_decisions],
                    "strategy": strategy,
                },
                sort_keys=True,
            )
            voucher_digest = hashlib.sha256(digest_src.encode("utf-8")).hexdigest()
            voucher = MatrixResolutionVoucher(
                request_id=request_id,
                config_hash=active_hash,
                cache_hit=False,
                layer_decisions=ordered_decisions,
                conflict_records=ordered_conflicts,
                final_tech_strategy=strategy,
                voucher_digest=voucher_digest,
            )
            self._cache[cache_key] = voucher
            return voucher

    @staticmethod
    def _derive_tech_strategy(stage_type: str, decisions: Iterable[LayerDecision]) -> dict[str, str]:
        strategy: dict[str, str] = {"stage_type": stage_type}
        for dec in decisions:
            strategy[dec.layer_id] = dec.assigned_arm
        if stage_type == "din_first_stage":
            strategy["primary_bench_arm"] = strategy.get("layer_first_stage_din", "ctrl_senior_bench")
        elif stage_type == "yoke_first_stage":
            strategy["primary_bench_arm"] = strategy.get("layer_first_stage_yoke", "ctrl_standard_yoke")
        else:
            strategy["primary_bench_arm"] = strategy.get("layer_second_stage_balanced", "ctrl_manual_gauge")
        return strategy
