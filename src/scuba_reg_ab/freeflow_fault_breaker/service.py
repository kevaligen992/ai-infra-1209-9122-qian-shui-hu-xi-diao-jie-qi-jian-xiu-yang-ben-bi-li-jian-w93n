"""Guardrail circuit-breaker monitoring IP-leak and free-flow rework with config_hash cache."""

from __future__ import annotations

import hashlib
import json
import math
import threading
from typing import Sequence

from scuba_reg_ab.crackp_srm_watchdog.contracts import SrmCheckResult

from .contracts import (
    BreakerCacheStats,
    BreakerError,
    BreakerEvaluation,
    BreakerPolicy,
    BreakerStatus,
    ReworkTelemetryEvent,
)


def wilson_upper_bound(failures: int, total: int, z: float = 1.96) -> float:
    """Compute upper Wilson score interval bound for a failure proportion."""
    if total <= 0:
        return 0.0
    if failures < 0 or failures > total:
        raise BreakerError(f"Invalid failure count {failures} for total {total}")
    p_hat = failures / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = p_hat + z2 / (2.0 * total)
    margin = z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * total)) / total)
    return min(1.0, (center + margin) / denom)


class FreeflowFaultBreakerService:
    """Monitors free-flow and IP-leak rework telemetry and triggers automatic rollback."""

    def __init__(self, config_hash: str = "seed-v1") -> None:
        self._lock = threading.RLock()
        self._active_config_hash = config_hash
        self._policies: dict[str, BreakerPolicy] = {}
        self._states: dict[str, BreakerStatus] = {}
        self._cache: dict[tuple[str, str, str], BreakerEvaluation] = {}
        self._hits = 0
        self._misses = 0
        self._invalidations = 0

    def register_policy(self, policy: BreakerPolicy) -> None:
        self._validate_policy(policy)
        with self._lock:
            if policy.config_hash != self._active_config_hash:
                self._invalidate_locked(policy.config_hash)
            self._policies[policy.exp_id] = policy
            self._states.setdefault(policy.exp_id, "CLOSED")

    @staticmethod
    def _validate_policy(policy: BreakerPolicy) -> None:
        if not policy.exp_id.strip() or not policy.control_arm.strip():
            raise BreakerError("Policy exp_id and control_arm must be non-empty")
        if not (0.0 < policy.max_freeflow_rate <= 1.0):
            raise BreakerError("max_freeflow_rate must be in (0, 1]")
        if not (0.0 < policy.max_ip_leak_rate <= 1.0):
            raise BreakerError("max_ip_leak_rate must be in (0, 1]")
        if policy.max_ip_creep_bar <= 0.0:
            raise BreakerError("max_ip_creep_bar must be positive")
        if policy.min_samples_to_trip < 1:
            raise BreakerError("min_samples_to_trip must be >= 1")
        if not policy.config_hash.strip():
            raise BreakerError("Policy config_hash must be non-empty")

    def invalidate_by_config_hash(self, new_config_hash: str) -> int:
        """Invalidate cached guardrail evaluations when registry rotates config_hash."""
        if not new_config_hash or not new_config_hash.strip():
            raise BreakerError("new_config_hash must be non-empty")
        with self._lock:
            return self._invalidate_locked(new_config_hash)

    def _invalidate_locked(self, new_config_hash: str) -> int:
        evicted = sum(1 for key in self._cache if key[0] != new_config_hash)
        self._cache = {k: v for k, v in self._cache.items() if k[0] == new_config_hash}
        if new_config_hash != self._active_config_hash:
            self._active_config_hash = new_config_hash
            self._invalidations += 1
        return evicted

    def cache_stats(self) -> BreakerCacheStats:
        with self._lock:
            return BreakerCacheStats(
                active_config_hash=self._active_config_hash,
                entry_count=len(self._cache),
                hits=self._hits,
                misses=self._misses,
                invalidations=self._invalidations,
            )

    def current_status(self, exp_id: str) -> BreakerStatus:
        with self._lock:
            return self._states.get(exp_id, "CLOSED")

    def force_rollback_state(self, exp_id: str) -> None:
        with self._lock:
            self._states[exp_id] = "ROLLED_BACK"

    def reset_breaker(self, exp_id: str, new_config_hash: str | None = None) -> None:
        with self._lock:
            self._states[exp_id] = "CLOSED"
            if new_config_hash:
                self._invalidate_locked(new_config_hash)
            else:
                self._cache = {k: v for k, v in self._cache.items() if k[1] != exp_id}

    @staticmethod
    def _telemetry_digest(
        events: Sequence[ReworkTelemetryEvent],
        srm_result: SrmCheckResult | None,
    ) -> str:
        canonical = {
            "events": [
                {
                    "event_id": e.event_id,
                    "arm_id": e.arm_id,
                    "total_serviced": e.total_serviced,
                    "freeflow_faults": e.freeflow_faults,
                    "ip_leak_faults": e.ip_leak_faults,
                    "mean_ip_creep_bar": round(e.mean_ip_creep_bar, 6),
                }
                for e in sorted(events, key=lambda x: (x.arm_id, x.event_id))
            ],
            "srm_alert": bool(srm_result.srm_alert) if srm_result is not None else False,
            "srm_p": round(srm_result.p_value, 8) if srm_result is not None else 1.0,
        }
        return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode("utf-8")).hexdigest()

    def evaluate_guardrail(
        self,
        policy: BreakerPolicy,
        events: Sequence[ReworkTelemetryEvent],
        srm_result: SrmCheckResult | None = None,
    ) -> BreakerEvaluation:
        """Evaluate treatment rework telemetry and trip circuit breaker if unsafe."""
        self._validate_policy(policy)
        with self._lock:
            if policy.config_hash != self._active_config_hash:
                self._invalidate_locked(policy.config_hash)
            self._policies[policy.exp_id] = policy

            t_digest = self._telemetry_digest(events, srm_result)
            cache_key = (policy.config_hash, policy.exp_id, t_digest)
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._hits += 1
                return BreakerEvaluation(
                    exp_id=cached.exp_id,
                    config_hash=cached.config_hash,
                    status=cached.status,
                    freeflow_rate=cached.freeflow_rate,
                    ip_leak_rate=cached.ip_leak_rate,
                    wilson_upper_bound=cached.wilson_upper_bound,
                    should_trip=cached.should_trip,
                    rollback_target_arm=cached.rollback_target_arm,
                    cache_hit=True,
                    reason_codes=cached.reason_codes,
                )

            self._misses += 1
            matching_events = [
                ev
                for ev in events
                if ev.exp_id == policy.exp_id and ev.arm_id in policy.treatment_arms
            ]
            if not matching_events:
                matching_events = [ev for ev in events if ev.exp_id == policy.exp_id]

            total_serviced = 0
            total_freeflow = 0
            total_ip_leak = 0
            max_ip_creep = 0.0
            for ev in matching_events:
                if ev.total_serviced < 0 or ev.freeflow_faults < 0 or ev.ip_leak_faults < 0:
                    raise BreakerError(f"Negative counts in rework event {ev.event_id}")
                if ev.freeflow_faults > ev.total_serviced or ev.ip_leak_faults > ev.total_serviced:
                    raise BreakerError(f"Fault count exceeds total_serviced in {ev.event_id}")
                total_serviced += ev.total_serviced
                total_freeflow += ev.freeflow_faults
                total_ip_leak += ev.ip_leak_faults
                if ev.mean_ip_creep_bar > max_ip_creep:
                    max_ip_creep = ev.mean_ip_creep_bar

            freeflow_rate = (total_freeflow / total_serviced) if total_serviced > 0 else 0.0
            ip_leak_rate = (total_ip_leak / total_serviced) if total_serviced > 0 else 0.0
            wilson_hi = wilson_upper_bound(total_freeflow, total_serviced)

            reasons: list[str] = []
            if total_serviced >= policy.min_samples_to_trip:
                if freeflow_rate > policy.max_freeflow_rate:
                    reasons.append("FREEFLOW_RATE_EXCEEDED")
                if ip_leak_rate > policy.max_ip_leak_rate:
                    reasons.append("IP_LEAK_RATE_EXCEEDED")
                if max_ip_creep > policy.max_ip_creep_bar:
                    reasons.append("IP_CREEP_BAR_EXCEEDED")
            else:
                reasons.append("SAMPLE_BELOW_TRIP_FLOOR")

            if srm_result is not None and srm_result.srm_alert and srm_result.p_value < policy.srm_p_threshold:
                reasons.append("SRM_SEVERE_MISMATCH")

            should_trip = any(
                code in {
                    "FREEFLOW_RATE_EXCEEDED",
                    "IP_LEAK_RATE_EXCEEDED",
                    "IP_CREEP_BAR_EXCEEDED",
                    "SRM_SEVERE_MISMATCH",
                }
                for code in reasons
            )

            prior_status = self._states.get(policy.exp_id, "CLOSED")
            if should_trip:
                new_status: BreakerStatus = "ROLLED_BACK"
                self._states[policy.exp_id] = new_status
                reasons.append("BREAKER_TRIPPED_ROLLBACK")
                rollback_arm: str | None = policy.control_arm
            elif prior_status in {"TRIPPED", "ROLLED_BACK"}:
                new_status = prior_status
                rollback_arm = policy.control_arm
                reasons.append("BREAKER_HELD_ROLLED_BACK")
            else:
                new_status = "CLOSED"
                self._states[policy.exp_id] = new_status
                rollback_arm = None
                if "SAMPLE_BELOW_TRIP_FLOOR" not in reasons:
                    reasons.append("GUARDRAIL_HEALTHY")

            evaluation = BreakerEvaluation(
                exp_id=policy.exp_id,
                config_hash=policy.config_hash,
                status=new_status,
                freeflow_rate=round(freeflow_rate, 6),
                ip_leak_rate=round(ip_leak_rate, 6),
                wilson_upper_bound=round(wilson_hi, 6),
                should_trip=should_trip,
                rollback_target_arm=rollback_arm,
                cache_hit=False,
                reason_codes=tuple(reasons),
            )
            self._cache[cache_key] = evaluation
            return evaluation
