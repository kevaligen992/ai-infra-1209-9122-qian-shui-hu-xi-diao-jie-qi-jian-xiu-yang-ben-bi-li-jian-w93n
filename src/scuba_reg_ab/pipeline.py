"""End-to-end orchestration pipeline wiring all eight scuba_reg_ab subpackages."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from scuba_reg_ab.crackp_srm_watchdog import (
    ArmTrafficCount,
    CrackpSrmWatchdogService,
)
from scuba_reg_ab.diaphragm_ortho_matrix import (
    DiaphragmOrthoMatrixService,
    ExclusionRule,
    LayerCandidateAssignment,
    LayerDefinition,
)
from scuba_reg_ab.diver_ab_ledger import DiverAbLedgerService
from scuba_reg_ab.diver_req_router import (
    DiverDispatchRequest,
    DiverRequestRouterService,
    ExperimentWindow,
)
from scuba_reg_ab.freeflow_fault_breaker import (
    BreakerPolicy,
    FreeflowFaultBreakerService,
    ReworkTelemetryEvent,
)
from scuba_reg_ab.reg_exp_registry import (
    ExperimentSpec,
    RegExpRegistryService,
)
from scuba_reg_ab.scuba_ab_probe import ProbeCandidate, ScubaAbProbeService
from scuba_reg_ab.scuba_uplift_eval import (
    CupedObservation,
    PropensityBatch,
    ScubaUpliftEvalService,
)
from scuba_reg_ab.scuba_wal_db import ScubaWalStorage


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


class RegulatorAbCoordinator:
    """Coordinates orthogonal routing, guardrail breaking, registry locking, and ledger auditing."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        policy_path: str | Path | None = None,
        layers_path: str | Path | None = None,
    ) -> None:
        repo_root = _default_repo_root()
        resolved_policy = Path(
            policy_path or os.environ.get("SCUBA_REG_POLICY_PATH") or repo_root / "configs/regulator_ab_policy.json"
        )
        resolved_layers = Path(
            layers_path or os.environ.get("SCUBA_REG_LAYERS_PATH") or repo_root / "configs/scuba_layers_seed.json"
        )
        self.policy_cfg = json.loads(resolved_policy.read_text(encoding="utf-8"))
        self.layers_cfg = json.loads(resolved_layers.read_text(encoding="utf-8"))

        self.storage = ScubaWalStorage(db_path)
        self.router = DiverRequestRouterService(
            default_arms={
                layer["layer_id"]: layer["default_arm"]
                for layer in self.layers_cfg.get("layers", [])
            }
        )
        self.matrix = DiaphragmOrthoMatrixService()
        self.watchdog = CrackpSrmWatchdogService(
            srm_p_threshold=float(self.policy_cfg.get("srm_p_threshold", 0.001)),
            welford_eps=float(self.policy_cfg.get("welford_eps", 1e-12)),
        )
        self.breaker = FreeflowFaultBreakerService()
        self.uplift = ScubaUpliftEvalService()
        self.ledger = DiverAbLedgerService(self.storage)
        self.probe = ScubaAbProbeService(
            temperature=float(self.policy_cfg.get("ood_temperature", 1.45)),
            ood_energy_threshold=float(self.policy_cfg.get("ood_energy_threshold", -1.15)),
        )
        self.registry = RegExpRegistryService(
            storage=self.storage,
            matrix_service=self.matrix,
            breaker_service=self.breaker,
            ledger_service=self.ledger,
        )
        self._bootstrap_seed_state()

    def _bootstrap_seed_state(self) -> None:
        for exp_raw in self.policy_cfg.get("experiments", []):
            spec = ExperimentSpec(
                exp_id=exp_raw["exp_id"],
                layer_id=exp_raw["layer_id"],
                salt=exp_raw["salt"],
                exp_start_utc=exp_raw["exp_start_utc"],
                exp_end_utc=exp_raw["exp_end_utc"],
                traffic_ranges=tuple((int(r[0]), int(r[1])) for r in exp_raw["traffic_ranges"]),
                control_arm=exp_raw["control_arm"],
                treatment_arms=tuple(exp_raw["treatment_arms"]),
                arm_allocations={str(k): int(v) for k, v in exp_raw["arm_allocations"].items()},
                max_freeflow_rate=float(exp_raw["max_freeflow_rate"]),
                priority=int(exp_raw["priority"]),
            )
            self.registry.seed_experiment(spec, status=exp_raw.get("status", "ACTIVE"))

        active_hash = self.registry.active_config_hash()
        layer_defs = [
            LayerDefinition(
                layer_id=item["layer_id"],
                domain_stage=item["domain_stage"],
                salt=item["salt"],
                mutual_exclusion_group=item["mutual_exclusion_group"],
                priority=int(item["priority"]),
                default_arm=item["default_arm"],
                allowed_arms=tuple(item["allowed_arms"]),
            )
            for item in self.layers_cfg.get("layers", [])
        ]
        rules = [
            ExclusionRule(
                rule_id=item["rule_id"],
                source_layer=item["source_layer"],
                source_arm=item["source_arm"],
                blocked_layer=item["blocked_layer"],
                blocked_arms=tuple(item["blocked_arms"]),
                priority=int(item["priority"]),
                tie_breaker_key=item["tie_breaker_key"],
                override_arm=item["override_arm"],
                reason_code=item["reason_code"],
            )
            for item in self.layers_cfg.get("exclusion_rules", [])
        ]
        self.matrix.configure(layer_defs, rules, config_hash=active_hash)
        self._sync_router_and_breakers(active_hash)

    def _sync_router_and_breakers(self, active_hash: str) -> list[ExperimentWindow]:
        records = self.registry.list_experiments()
        windows: list[ExperimentWindow] = []
        breaker_defaults = self.policy_cfg.get("default_breaker_thresholds", {})
        for rec in records:
            effective_status = "ACTIVE" if rec.status in {"ACTIVE", "ROLLED_BACK"} else rec.status
            windows.append(
                ExperimentWindow(
                    exp_id=rec.exp_id,
                    layer_id=rec.spec.layer_id,
                    salt=rec.spec.salt,
                    exp_start_utc=rec.spec.exp_start_utc,
                    exp_end_utc=rec.spec.exp_end_utc,
                    traffic_ranges=rec.spec.traffic_ranges,
                    arm_allocations=rec.spec.arm_allocations,
                    priority=rec.spec.priority,
                    version=rec.version,
                    status=effective_status,
                )
            )
            self.breaker.register_policy(
                BreakerPolicy(
                    exp_id=rec.exp_id,
                    layer_id=rec.spec.layer_id,
                    control_arm=rec.spec.control_arm,
                    treatment_arms=rec.spec.treatment_arms,
                    max_freeflow_rate=rec.spec.max_freeflow_rate,
                    max_ip_leak_rate=float(breaker_defaults.get("max_ip_leak_rate", 0.03)),
                    max_ip_creep_bar=float(breaker_defaults.get("max_ip_creep_bar", 0.45)),
                    min_samples_to_trip=int(breaker_defaults.get("min_samples_to_trip", 20)),
                    srm_p_threshold=float(self.policy_cfg.get("srm_p_threshold", 0.001)),
                    config_hash=active_hash,
                )
            )
        self.router.register_windows(windows)
        return windows

    def dispatch_request(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Route a supervisor dispatch request through OOD gate, router, matrix, and ledger."""
        req = DiverDispatchRequest(
            request_id=str(payload["request_id"]),
            shop_id=str(payload["shop_id"]),
            supervisor_id=str(payload["supervisor_id"]),
            regulator_brand=str(payload["regulator_brand"]),
            stage_type=str(payload["stage_type"]),
            requested_at_utc=str(payload["requested_at_utc"]),
            urgency_tier=str(payload.get("urgency_tier", "standard")),
            features={str(k): float(v) for k, v in payload.get("features", {}).items()},
        )
        ood_check = None
        if "logit_ctrl" in req.features and "logit_trt" in req.features:
            ood_res = self.probe.check_ood_candidate(
                req.request_id,
                [req.features["logit_ctrl"], req.features["logit_trt"]],
            )
            ood_check = asdict(ood_res)
            if ood_res.is_ood:
                active_hash = self.registry.active_config_hash()
                self.ledger.append_entry(
                    event_type="DISPATCH_VERDICT",
                    exp_id="ood_guardrail_fallback",
                    config_hash=active_hash,
                    payload={"request_id": req.request_id, "decision": "REJECT_OOD", "ood": ood_check},
                )
                return {
                    "request_id": req.request_id,
                    "config_hash": active_hash,
                    "decision": "REJECT_OOD_FALLBACK_CONTROL",
                    "ood_check": ood_check,
                    "voucher": None,
                }

        active_hash = self.registry.active_config_hash()
        windows = self._sync_router_and_breakers(active_hash)
        allocations = self.router.route_request(req, windows=windows)
        win_priority = {w.exp_id: w.priority for w in windows}
        candidates = [
            LayerCandidateAssignment(
                layer_id=alloc.layer_id,
                exp_id=alloc.matched_exp_id,
                candidate_arm=alloc.matched_arm,
                bucket_slot=alloc.bucket_slot,
                layer_priority=win_priority.get(alloc.matched_exp_id or "", 50),
            )
            for alloc in allocations
        ]
        voucher = self.matrix.resolve_matrix(
            request_id=req.request_id,
            candidates=candidates,
            stage_type=req.stage_type,
            config_hash_override=active_hash,
        )
        primary_exp = next((a.matched_exp_id for a in allocations if a.matched_exp_id), "unmatched")
        entry = self.ledger.append_entry(
            event_type="DISPATCH_VERDICT",
            exp_id=primary_exp,
            config_hash=active_hash,
            payload={
                "request_id": req.request_id,
                "voucher_digest": voucher.voucher_digest,
                "strategy": voucher.final_tech_strategy,
            },
        )
        return {
            "request_id": req.request_id,
            "config_hash": active_hash,
            "decision": "DISPATCHED",
            "ood_check": ood_check,
            "allocations": [asdict(a) for a in allocations],
            "voucher": asdict(voucher),
            "ledger_seq_no": entry.seq_no,
            "ledger_entry_hash": entry.entry_hash,
        }

    def evaluate_guardrails(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run SRM + Welford drift + breaker checks and auto-rollback if unsafe."""
        exp_id = str(payload["exp_id"])
        rec = self.registry.get_experiment(exp_id)
        if rec is None:
            raise ValueError(f"Experiment {exp_id!r} not found")

        arm_counts = [
            ArmTrafficCount(
                arm_id=str(item["arm_id"]),
                expected_ratio=float(item["expected_ratio"]),
                observed_count=int(item["observed_count"]),
            )
            for item in payload.get("arm_counts", [])
        ]
        srm_result = self.watchdog.check_srm(exp_id, arm_counts) if arm_counts else None

        drift_reports: list[dict[str, Any]] = []
        if payload.get("ip_creep_readings_bar"):
            ip_rep = self.watchdog.evaluate_pressure_drift(
                "ip_creep_bar",
                exp_id,
                [float(x) for x in payload["ip_creep_readings_bar"]],
            )
            drift_reports.append(asdict(ip_rep))
        if payload.get("cracking_pressure_constant_mbar"):
            cp_rep = self.watchdog.evaluate_pressure_drift(
                "cracking_pressure_mbar",
                exp_id,
                [float(x) for x in payload["cracking_pressure_constant_mbar"]],
            )
            drift_reports.append(asdict(cp_rep))

        events = [
            ReworkTelemetryEvent(
                event_id=str(ev["event_id"]),
                exp_id=str(ev["exp_id"]),
                arm_id=str(ev["arm_id"]),
                total_serviced=int(ev["total_serviced"]),
                freeflow_faults=int(ev["freeflow_faults"]),
                ip_leak_faults=int(ev["ip_leak_faults"]),
                mean_ip_creep_bar=float(ev["mean_ip_creep_bar"]),
                recorded_at_utc=str(ev["recorded_at_utc"]),
            )
            for ev in payload.get("rework_events", [])
        ]

        active_hash = self.registry.active_config_hash()
        breaker_defaults = self.policy_cfg.get("default_breaker_thresholds", {})
        policy = BreakerPolicy(
            exp_id=rec.exp_id,
            layer_id=rec.spec.layer_id,
            control_arm=rec.spec.control_arm,
            treatment_arms=rec.spec.treatment_arms,
            max_freeflow_rate=rec.spec.max_freeflow_rate,
            max_ip_leak_rate=float(breaker_defaults.get("max_ip_leak_rate", 0.03)),
            max_ip_creep_bar=float(breaker_defaults.get("max_ip_creep_bar", 0.45)),
            min_samples_to_trip=int(breaker_defaults.get("min_samples_to_trip", 20)),
            srm_p_threshold=float(self.policy_cfg.get("srm_p_threshold", 0.001)),
            config_hash=active_hash,
        )
        evaluation = self.breaker.evaluate_guardrail(policy, events, srm_result=srm_result)

        rollback_result = None
        if evaluation.should_trip and rec.status != "ROLLED_BACK":
            expected_ver = int(payload.get("expected_version", rec.version))
            mut = self.registry.trip_and_rollback(
                exp_id=exp_id,
                expected_version=expected_ver,
                reason=",".join(evaluation.reason_codes),
            )
            rollback_result = asdict(mut)
            self._sync_router_and_breakers(mut.config_hash)
            self.ledger.append_entry(
                event_type="AUTO_ROLLBACK",
                exp_id=exp_id,
                config_hash=mut.config_hash,
                payload={
                    "previous_version": mut.previous_version,
                    "new_version": mut.new_version,
                    "rollback_target_arm": evaluation.rollback_target_arm,
                    "reason_codes": list(evaluation.reason_codes),
                },
            )

        return {
            "exp_id": exp_id,
            "srm_check": asdict(srm_result) if srm_result is not None else None,
            "pressure_drifts": drift_reports,
            "breaker_evaluation": asdict(evaluation),
            "rollback_mutation": rollback_result,
            "active_config_hash": self.registry.active_config_hash(),
        }

    def evaluate_uplift_and_probes(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run Shifted LogSumExp/Softmax, CUPED uplift, and empty/zero-positive safety probes."""
        prop_raw = payload["propensity_batch"]
        prop_batch = PropensityBatch(
            arm_ids=tuple(prop_raw["arm_ids"]),
            raw_logits=tuple(tuple(float(v) for v in row) for row in prop_raw["raw_logits"]),
            temperature=float(prop_raw.get("temperature", 1.0)),
        )
        prop_report = self.uplift.evaluate_propensities(prop_batch)

        cuped_obs = [
            CupedObservation(
                request_id=str(item["request_id"]),
                arm=str(item["arm"]),
                outcome_y=float(item["outcome_y"]),
                covariate_x=float(item["covariate_x"]),
            )
            for item in payload.get("cuped_observations", [])
        ]
        cuped_report = self.uplift.estimate_cuped_uplift(cuped_obs)

        cands = [
            ProbeCandidate(
                sample_id=str(item["sample_id"]),
                arm_id=str(item["arm_id"]),
                logits=tuple(float(x) for x in item["logits"]),
                label=int(item["label"]),
                score=float(item["score"]),
            )
            for item in payload.get("probe_candidates", [])
        ]
        arm_names = sorted({c.arm_id for c in cands} | {"ctrl_unseen_empty_arm"})
        safety_reports = [asdict(self.probe.evaluate_arm_safety(arm, cands)) for arm in arm_names]
        ood_results = [asdict(self.probe.check_ood_candidate(c.sample_id, c.logits)) for c in cands]

        return {
            "propensity_stability": asdict(prop_report),
            "cuped_uplift": asdict(cuped_report),
            "arm_safety_reports": safety_reports,
            "ood_probe_results": ood_results,
        }

    def close(self) -> None:
        self.storage.close()
