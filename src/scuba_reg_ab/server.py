"""Pure-stdlib ThreadingHTTPServer JSON API for scuba_reg_ab."""

from __future__ import annotations

import argparse
import json
import os
import threading
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Sequence

from scuba_reg_ab.diaphragm_ortho_matrix import LayerCandidateAssignment
from scuba_reg_ab.pipeline import RegulatorAbCoordinator
from scuba_reg_ab.reg_exp_registry import ExperimentSpec, StaleVersionConflictError

ROUTE_CATALOG = [
    {"method": "GET", "path": "/healthz", "summary": "Liveness, storage mode, and active config_hash"},
    {"method": "GET", "path": "/routes", "summary": "List available JSON API endpoints"},
    {"method": "POST", "path": "/api/dispatch", "summary": "Route supervisor recommendation request(s)"},
    {"method": "POST", "path": "/api/layers/resolve", "summary": "Preview orthogonal matrix arbitration"},
    {"method": "POST", "path": "/api/watchdog/srm", "summary": "Check Chi-square SRM and Welford pressure drift"},
    {"method": "POST", "path": "/api/breaker/evaluate", "summary": "Evaluate free-flow guardrail and trigger rollback"},
    {"method": "POST", "path": "/api/uplift/evaluate", "summary": "Evaluate Softmax stability, CUPED, and OOD/arm probes"},
    {"method": "POST", "path": "/api/registry/publish", "summary": "Optimistically publish versioned experiment"},
    {"method": "POST", "path": "/api/registry/rollback", "summary": "Optimistically trip and roll back experiment"},
    {"method": "GET", "path": "/api/ledger/verify", "summary": "Verify SHA-256 hash-chained ledger integrity"},
    {"method": "POST", "path": "/api/ledger/export", "summary": "Atomically export verified ledger JSON snapshot"},
]


def _make_handler(coordinator: RegulatorAbCoordinator) -> type[BaseHTTPRequestHandler]:
    class ScubaAbRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length_hdr = self.headers.get("Content-Length", "0")
            try:
                length = int(length_hdr)
            except ValueError as exc:
                raise ValueError("Invalid Content-Length header") from exc
            if length <= 0:
                return {}
            raw = self.rfile.read(length).decode("utf-8")
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise ValueError("JSON request body must be an object")
            return parsed

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/healthz":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "service": "scuba_reg_ab",
                        "storage_mode": coordinator.storage.storage_mode,
                        "config_hash": coordinator.registry.active_config_hash(),
                    },
                )
                return
            if path == "/routes":
                self._send_json(HTTPStatus.OK, {"routes": ROUTE_CATALOG})
                return
            if path == "/api/ledger/verify":
                report = coordinator.ledger.verify_chain()
                self._send_json(HTTPStatus.OK, asdict(report))
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND", "path": path})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                body = self._read_json_body()
                if path == "/api/dispatch":
                    if "requests" in body:
                        results = [coordinator.dispatch_request(item) for item in body["requests"]]
                        self._send_json(HTTPStatus.OK, {"results": results})
                    else:
                        self._send_json(HTTPStatus.OK, coordinator.dispatch_request(body))
                    return

                if path == "/api/layers/resolve":
                    cands = [
                        LayerCandidateAssignment(
                            layer_id=str(c["layer_id"]),
                            exp_id=c.get("exp_id"),
                            candidate_arm=str(c["candidate_arm"]),
                            bucket_slot=int(c["bucket_slot"]),
                            layer_priority=int(c.get("layer_priority", 50)),
                        )
                        for c in body["candidates"]
                    ]
                    voucher = coordinator.matrix.resolve_matrix(
                        request_id=str(body["request_id"]),
                        candidates=cands,
                        stage_type=str(body.get("stage_type", "din_first_stage")),
                    )
                    self._send_json(HTTPStatus.OK, asdict(voucher))
                    return

                if path == "/api/watchdog/srm":
                    from scuba_reg_ab.crackp_srm_watchdog import ArmTrafficCount

                    exp_id = str(body["exp_id"])
                    counts = [
                        ArmTrafficCount(
                            arm_id=str(c["arm_id"]),
                            expected_ratio=float(c["expected_ratio"]),
                            observed_count=int(c["observed_count"]),
                        )
                        for c in body.get("arm_counts", [])
                    ]
                    srm = coordinator.watchdog.check_srm(exp_id, counts)
                    drift = None
                    if body.get("readings"):
                        drift = asdict(
                            coordinator.watchdog.evaluate_pressure_drift(
                                str(body.get("metric_name", "ip_creep_bar")),
                                exp_id,
                                [float(v) for v in body["readings"]],
                            )
                        )
                    self._send_json(HTTPStatus.OK, {"srm_check": asdict(srm), "pressure_drift": drift})
                    return

                if path == "/api/breaker/evaluate":
                    self._send_json(HTTPStatus.OK, coordinator.evaluate_guardrails(body))
                    return

                if path == "/api/uplift/evaluate":
                    self._send_json(HTTPStatus.OK, coordinator.evaluate_uplift_and_probes(body))
                    return

                if path == "/api/registry/publish":
                    spec = ExperimentSpec(
                        exp_id=str(body["exp_id"]),
                        layer_id=str(body["layer_id"]),
                        salt=str(body["salt"]),
                        exp_start_utc=str(body["exp_start_utc"]),
                        exp_end_utc=str(body["exp_end_utc"]),
                        traffic_ranges=tuple((int(r[0]), int(r[1])) for r in body["traffic_ranges"]),
                        control_arm=str(body["control_arm"]),
                        treatment_arms=tuple(body["treatment_arms"]),
                        arm_allocations={str(k): int(v) for k, v in body["arm_allocations"].items()},
                        max_freeflow_rate=float(body["max_freeflow_rate"]),
                        priority=int(body["priority"]),
                    )
                    mut = coordinator.registry.publish_experiment(
                        spec=spec,
                        expected_version=int(body["expected_version"]),
                        status=str(body.get("status", "ACTIVE")),
                        updated_by=str(body.get("updated_by", "http_api")),
                        reason=str(body.get("reason", "api_publish")),
                    )
                    self._send_json(HTTPStatus.OK, asdict(mut))
                    return

                if path == "/api/registry/rollback":
                    mut = coordinator.registry.trip_and_rollback(
                        exp_id=str(body["exp_id"]),
                        expected_version=int(body["expected_version"]),
                        reason=str(body.get("reason", "api_manual_rollback")),
                        updated_by=str(body.get("updated_by", "http_api")),
                    )
                    self._send_json(HTTPStatus.OK, asdict(mut))
                    return

                if path == "/api/ledger/export":
                    out_path = str(body.get("export_path", "/tmp/scuba_ab_ledger_export.json"))
                    receipt = coordinator.ledger.export_snapshot_atomic(out_path)
                    self._send_json(HTTPStatus.OK, asdict(receipt))
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND", "path": path})
            except StaleVersionConflictError as exc:
                self._send_json(
                    HTTPStatus.CONFLICT,
                    {
                        "error": "STALE_VERSION_CONFLICT",
                        "message": str(exc),
                        "expected_version": exc.expected_version,
                        "actual_version": exc.actual_version,
                    },
                )
            except (KeyError, ValueError, json.JSONDecodeError) as exc:
                self._send_json(
                    HTTPStatus.UNPROCESSABLE_ENTITY,
                    {"error": type(exc).__name__, "message": str(exc)},
                )

    return ScubaAbRequestHandler


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    db_path: str = ":memory:",
    policy_path: str | None = None,
    layers_path: str | None = None,
) -> tuple[ThreadingHTTPServer, RegulatorAbCoordinator]:
    coordinator = RegulatorAbCoordinator(
        db_path=db_path,
        policy_path=policy_path,
        layers_path=layers_path,
    )
    server = ThreadingHTTPServer((host, port), _make_handler(coordinator))
    return server, coordinator


def run_server_in_thread(
    host: str = "127.0.0.1",
    port: int = 0,
    db_path: str = ":memory:",
) -> tuple[ThreadingHTTPServer, threading.Thread, RegulatorAbCoordinator]:
    server, coord = create_http_server(host=host, port=port, db_path=db_path)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, coord


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run scuba_reg_ab HTTP JSON API server")
    parser.add_argument("--host", default=os.environ.get("SCUBA_REG_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("SCUBA_REG_PORT", "8000")))
    parser.add_argument("--db-path", default=os.environ.get("SCUBA_REG_DB_PATH", "/tmp/scuba_reg_ab.sqlite"))
    parser.add_argument("--policy-path", default=os.environ.get("SCUBA_REG_POLICY_PATH"))
    parser.add_argument("--layers-path", default=os.environ.get("SCUBA_REG_LAYERS_PATH"))
    args = parser.parse_args(argv)

    server, coord = create_http_server(
        host=args.host,
        port=args.port,
        db_path=args.db_path,
        policy_path=args.policy_path,
        layers_path=args.layers_path,
    )
    print(f"scuba_reg_ab listening on http://{args.host}:{server.server_address[1]} (storage={coord.storage.storage_mode})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        coord.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
