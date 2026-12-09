"""Command-line interface for scuba_reg_ab routing, guardrails, registry, and ledger."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

from scuba_reg_ab.pipeline import RegulatorAbCoordinator
from scuba_reg_ab.reg_exp_registry import ExperimentSpec


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scuba-reg-ab",
        description="Scuba regulator technician A/B orthogonal routing and free-flow breaker CLI",
    )
    parser.add_argument("--db-path", default=":memory:", help="SQLite WAL file path or :memory:")
    parser.add_argument("--policy-path", default=None, help="Override regulator_ab_policy.json path")
    parser.add_argument("--layers-path", default=None, help="Override scuba_layers_seed.json path")

    sub = parser.add_subparsers(dest="command", required=True)

    p_dispatch = sub.add_parser("dispatch", help="Route dispatch request(s) from JSON")
    p_dispatch.add_argument("--input", required=True, help="JSON file with request or requests[]")

    p_guard = sub.add_parser("guardrail", help="Evaluate SRM, pressure drift, and free-flow breaker")
    p_guard.add_argument("--input", required=True, help="Telemetry JSON file")

    p_uplift = sub.add_parser("uplift", help="Run propensity Softmax, CUPED, and safety probes")
    p_uplift.add_argument("--input", required=True, help="Evaluation JSON file")

    p_reg = sub.add_parser("registry", help="Inspect or mutate versioned experiments")
    p_reg.add_argument("action", choices=["list", "publish", "rollback"])
    p_reg.add_argument("--exp-id", default=None)
    p_reg.add_argument("--expected-version", type=int, default=1)
    p_reg.add_argument("--spec-json", default=None, help="JSON file for publish action")
    p_reg.add_argument("--reason", default="cli_operation")

    p_ledger = sub.add_parser("ledger", help="Verify hash chain or export atomic JSON snapshot")
    p_ledger.add_argument("action", choices=["verify", "export"])
    p_ledger.add_argument("--out", default="/tmp/scuba_ledger_export.json")

    p_demo = sub.add_parser("demo", help="Execute full end-to-end sample scenario")
    p_demo.add_argument("--export-out", default="/tmp/scuba_reg_ab_demo_ledger.json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    coord = RegulatorAbCoordinator(
        db_path=args.db_path,
        policy_path=args.policy_path,
        layers_path=args.layers_path,
    )
    try:
        if args.command == "dispatch":
            data = _read_json(args.input)
            reqs = data["requests"] if "requests" in data else [data]
            results = [coord.dispatch_request(item) for item in reqs]
            print(json.dumps({"results": results}, indent=2, ensure_ascii=False))
            return 0

        if args.command == "guardrail":
            data = _read_json(args.input)
            result = coord.evaluate_guardrails(data)
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0

        if args.command == "uplift":
            data = _read_json(args.input)
            result = coord.evaluate_uplift_and_probes(data)
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0

        if args.command == "registry":
            if args.action == "list":
                items = [asdict(rec) for rec in coord.registry.list_experiments()]
                print(json.dumps({"experiments": items}, indent=2, ensure_ascii=False))
                return 0
            if args.action == "publish":
                if not args.spec_json:
                    parser.error("--spec-json is required for registry publish")
                raw = _read_json(args.spec_json)
                spec = ExperimentSpec(
                    exp_id=raw["exp_id"],
                    layer_id=raw["layer_id"],
                    salt=raw["salt"],
                    exp_start_utc=raw["exp_start_utc"],
                    exp_end_utc=raw["exp_end_utc"],
                    traffic_ranges=tuple((int(r[0]), int(r[1])) for r in raw["traffic_ranges"]),
                    control_arm=raw["control_arm"],
                    treatment_arms=tuple(raw["treatment_arms"]),
                    arm_allocations={str(k): int(v) for k, v in raw["arm_allocations"].items()},
                    max_freeflow_rate=float(raw["max_freeflow_rate"]),
                    priority=int(raw["priority"]),
                )
                mut = coord.registry.publish_experiment(
                    spec=spec,
                    expected_version=args.expected_version,
                    reason=args.reason,
                )
                print(json.dumps(asdict(mut), indent=2, ensure_ascii=False))
                return 0
            if not args.exp_id:
                parser.error("--exp-id is required for registry rollback")
            mut = coord.registry.trip_and_rollback(
                exp_id=args.exp_id,
                expected_version=args.expected_version,
                reason=args.reason,
            )
            print(json.dumps(asdict(mut), indent=2, ensure_ascii=False))
            return 0

        if args.command == "ledger":
            if args.action == "verify":
                rep = coord.ledger.verify_chain()
                print(json.dumps(asdict(rep), indent=2, ensure_ascii=False))
                return 0 if rep.valid else 2
            receipt = coord.ledger.export_snapshot_atomic(args.out)
            print(json.dumps(asdict(receipt), indent=2, ensure_ascii=False))
            return 0

        if args.command == "demo":
            sample_dir = Path(__file__).resolve().parents[2] / "sample_data"
            disp_data = _read_json(sample_dir / "reg_dispatch_requests.json")
            guard_data = _read_json(sample_dir / "freeflow_dirty_breaker.json")
            eval_data = _read_json(sample_dir / "scuba_ab_eval.json")

            dispatch_out = [coord.dispatch_request(r) for r in disp_data["requests"]]
            guard_out = coord.evaluate_guardrails(guard_data)
            uplift_out = coord.evaluate_uplift_and_probes(eval_data)
            verify_out = asdict(coord.ledger.verify_chain())
            export_out = asdict(coord.ledger.export_snapshot_atomic(args.export_out))
            print(
                json.dumps(
                    {
                        "storage_mode": coord.storage.storage_mode,
                        "dispatch_count": len(dispatch_out),
                        "guardrail_status": guard_out["breaker_evaluation"]["status"],
                        "rollback_mutation": guard_out["rollback_mutation"],
                        "propensity_max_abs_diff": uplift_out["propensity_stability"]["max_abs_diff_vs_decimal"],
                        "cuped_uplift": uplift_out["cuped_uplift"]["cuped_uplift"],
                        "ledger_verify": verify_out,
                        "ledger_export": export_out,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return 0
    finally:
        coord.close()
    return 1


if __name__ == "__main__":
    sys.exit(main())
