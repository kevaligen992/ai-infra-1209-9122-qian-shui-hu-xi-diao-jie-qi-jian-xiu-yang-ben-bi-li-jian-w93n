"""End-to-end integration tests for pipeline, CLI, HTTP API, and fallback storage."""

from __future__ import annotations

import json
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from scuba_reg_ab import cli
from scuba_reg_ab.pipeline import RegulatorAbCoordinator
from scuba_reg_ab.server import run_server_in_thread

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestEndToEndScubaRegAb(unittest.TestCase):
    def test_full_dispatch_guardrail_rollback_and_ledger_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "scuba_e2e.sqlite"
            export_path = Path(tmp) / "ledger_export.json"
            coord = RegulatorAbCoordinator(db_path=db_path)
            try:
                disp_data = json.loads((REPO_ROOT / "sample_data/reg_dispatch_requests.json").read_text("utf-8"))
                for req in disp_data["requests"]:
                    out = coord.dispatch_request(req)
                    self.assertEqual(out["decision"], "DISPATCHED")
                    self.assertIsNotNone(out["voucher"])

                guard_data = json.loads((REPO_ROOT / "sample_data/freeflow_dirty_breaker.json").read_text("utf-8"))
                guard_out = coord.evaluate_guardrails(guard_data)
                self.assertTrue(guard_out["breaker_evaluation"]["should_trip"])
                self.assertEqual(guard_out["breaker_evaluation"]["status"], "ROLLED_BACK")
                self.assertIsNotNone(guard_out["rollback_mutation"])
                self.assertEqual(guard_out["rollback_mutation"]["new_version"], 2)

                eval_data = json.loads((REPO_ROOT / "sample_data/scuba_ab_eval.json").read_text("utf-8"))
                uplift_out = coord.evaluate_uplift_and_probes(eval_data)
                self.assertLess(uplift_out["propensity_stability"]["max_abs_diff_vs_decimal"], 1e-6)
                self.assertGreater(uplift_out["cuped_uplift"]["cuped_uplift"], 0.0)

                verify = coord.ledger.verify_chain()
                self.assertTrue(verify.valid)
                self.assertGreaterEqual(verify.total_entries, 4)

                receipt = coord.ledger.export_snapshot_atomic(export_path)
                self.assertEqual(receipt.entry_count, verify.total_entries)
                self.assertTrue(export_path.is_file())
            finally:
                coord.close()

    def test_unwritable_db_path_memory_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            blocker_file = Path(tmp) / "blocker_file"
            blocker_file.write_text("not a directory", encoding="utf-8")
            unwritable_db = blocker_file / "nested.sqlite"
            coord = RegulatorAbCoordinator(db_path=unwritable_db)
            try:
                self.assertEqual(coord.storage.storage_mode, "memory_fallback")
                self.assertTrue(bool(coord.storage.fallback_reason))
                disp_data = json.loads((REPO_ROOT / "sample_data/reg_dispatch_requests.json").read_text("utf-8"))
                out = coord.dispatch_request(disp_data["requests"][0])
                self.assertEqual(out["decision"], "DISPATCHED")
                self.assertTrue(coord.ledger.verify_chain().valid)
            finally:
                coord.close()

    def test_http_api_routes_and_stale_conflict_409(self) -> None:
        server, thread, coord = run_server_in_thread(host="127.0.0.1", port=0, db_path=":memory:")
        base_url = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            with urllib.request.urlopen(f"{base_url}/healthz", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")

            with urllib.request.urlopen(f"{base_url}/routes", timeout=5) as resp:
                routes_doc = json.loads(resp.read().decode("utf-8"))
                paths = {r["path"] for r in routes_doc["routes"]}
                self.assertIn("/api/dispatch", paths)
                self.assertIn("/api/breaker/evaluate", paths)

            disp_payload = json.loads((REPO_ROOT / "sample_data/reg_dispatch_requests.json").read_text("utf-8"))
            req = urllib.request.Request(
                f"{base_url}/api/dispatch",
                data=json.dumps(disp_payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                disp_res = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(len(disp_res["results"]), 3)

            stale_rollback = {
                "exp_id": "exp_din_first_stage_v1",
                "expected_version": 99,
                "reason": "stale_test",
            }
            req_conflict = urllib.request.Request(
                f"{base_url}/api/registry/rollback",
                data=json.dumps(stale_rollback).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as http_err:
                urllib.request.urlopen(req_conflict, timeout=5)
            self.assertEqual(http_err.exception.code, 409)
            err_body = json.loads(http_err.exception.read().decode("utf-8"))
            self.assertEqual(err_body["error"], "STALE_VERSION_CONFLICT")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            coord.close()

    def test_cli_demo_and_subcommands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "cli_demo.sqlite"
            export_path = Path(tmp) / "cli_ledger.json"
            rc_demo = cli.main(["--db-path", str(db_path), "demo", "--export-out", str(export_path)])
            self.assertEqual(rc_demo, 0)
            self.assertTrue(export_path.is_file())

            rc_disp = cli.main([
                "--db-path", str(db_path),
                "dispatch",
                "--input", str(REPO_ROOT / "sample_data/reg_dispatch_requests.json"),
            ])
            self.assertEqual(rc_disp, 0)

            rc_verify = cli.main(["--db-path", str(db_path), "ledger", "verify"])
            self.assertEqual(rc_verify, 0)

    def test_ood_dispatch_rejected_and_logged(self) -> None:
        coord = RegulatorAbCoordinator(db_path=":memory:")
        try:
            ood_req = {
                "request_id": "req-ood-999",
                "shop_id": "shop_x",
                "supervisor_id": "sup_y",
                "regulator_brand": "UnknownProto",
                "stage_type": "din_first_stage",
                "requested_at_utc": "2026-06-15T10:00:00Z",
                "features": {
                    "logit_ctrl": 0.05,
                    "logit_trt": 0.05,
                },
            }
            out = coord.dispatch_request(ood_req)
            self.assertEqual(out["decision"], "REJECT_OOD_FALLBACK_CONTROL")
            self.assertTrue(out["ood_check"]["is_ood"])
            entries = coord.ledger.list_entries()
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0].exp_id, "ood_guardrail_fallback")
        finally:
            coord.close()

    def test_registry_rollback_reverts_subsequent_routing(self) -> None:
        coord = RegulatorAbCoordinator(db_path=":memory:")
        try:
            coord.registry.trip_and_rollback(
                exp_id="exp_din_first_stage_v1",
                expected_version=1,
                reason="manual_safety_stop",
            )
            for idx in range(12):
                out = coord.dispatch_request(
                    {
                        "request_id": f"req-after-rb-{idx}",
                        "shop_id": f"shop_{idx}",
                        "supervisor_id": "sup_1",
                        "regulator_brand": "Apeks",
                        "stage_type": "din_first_stage",
                        "requested_at_utc": "2026-06-15T14:00:00Z",
                    }
                )
                din_alloc = [a for a in out["allocations"] if a["layer_id"] == "layer_first_stage_din"][0]
                self.assertEqual(din_alloc["matched_arm"], "ctrl_senior_bench")
        finally:
            coord.close()


if __name__ == "__main__":
    unittest.main()
