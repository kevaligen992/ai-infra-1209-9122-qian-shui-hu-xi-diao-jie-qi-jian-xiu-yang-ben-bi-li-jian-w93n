"""Unit tests for diver_ab_ledger."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scuba_reg_ab.diver_ab_ledger import (
    GENESIS_HASH,
    DiverAbLedgerService,
    LedgerError,
)
from scuba_reg_ab.scuba_wal_db import ScubaWalStorage


class TestDiverAbLedger(unittest.TestCase):
    def test_hash_chain_links_from_genesis(self) -> None:
        storage = ScubaWalStorage(":memory:")
        ledger = DiverAbLedgerService(storage, config_hash="h1")
        e1 = ledger.append_entry("DISPATCH_VERDICT", "exp_1", "h1", {"arm": "ctrl"})
        e2 = ledger.append_entry("BREAKER_TRIP", "exp_1", "h1", {"rate": 0.08})
        self.assertEqual(e1.seq_no, 1)
        self.assertEqual(e1.prev_hash, GENESIS_HASH)
        self.assertEqual(e2.seq_no, 2)
        self.assertEqual(e2.prev_hash, e1.entry_hash)
        rep = ledger.verify_chain()
        self.assertTrue(rep.valid)
        self.assertEqual(rep.total_entries, 2)
        self.assertEqual(rep.latest_hash, e2.entry_hash)
        storage.close()

    def test_tamper_payload_detected_by_verify_chain(self) -> None:
        storage = ScubaWalStorage(":memory:")
        ledger = DiverAbLedgerService(storage, config_hash="h1")
        ledger.append_entry("DISPATCH_VERDICT", "exp_1", "h1", {"arm": "ctrl"})
        ledger.append_entry("AUTO_ROLLBACK", "exp_1", "h2", {"target": "ctrl"})
        with storage.begin_immediate() as conn:
            conn.execute(
                "UPDATE scuba_ledger_entries SET payload_json = ? WHERE seq_no = 1",
                ('{"arm":"tampered_trt"}',),
            )
        rep = ledger.verify_chain()
        self.assertFalse(rep.valid)
        self.assertIn(1, rep.broken_seq_nos)
        self.assertTrue(any("entry_hash tampered" in msg for msg in rep.tamper_details))
        storage.close()

    def test_tamper_prev_hash_detected(self) -> None:
        storage = ScubaWalStorage(":memory:")
        ledger = DiverAbLedgerService(storage, config_hash="h1")
        ledger.append_entry("DISPATCH_VERDICT", "exp_1", "h1", {"req": "r1"})
        ledger.append_entry("DISPATCH_VERDICT", "exp_1", "h1", {"req": "r2"})
        with storage.begin_immediate() as conn:
            conn.execute(
                "UPDATE scuba_ledger_entries SET prev_hash = ? WHERE seq_no = 2",
                ("f" * 64,),
            )
        rep = ledger.verify_chain()
        self.assertFalse(rep.valid)
        self.assertIn(2, rep.broken_seq_nos)
        storage.close()

    def test_atomic_json_export_succeeds_and_matches_sha256(self) -> None:
        storage = ScubaWalStorage(":memory:")
        ledger = DiverAbLedgerService(storage, config_hash="h1")
        ledger.append_entry("CONFIG_PUBLISH", "exp_1", "h1", {"version": 1})
        ledger.append_entry("DISPATCH_VERDICT", "exp_1", "h1", {"slot": 42})
        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "exports" / "ledger_snapshot.json"
            receipt = ledger.export_snapshot_atomic(out_file)
            self.assertTrue(out_file.is_file())
            raw_bytes = out_file.read_bytes()
            self.assertEqual(hashlib.sha256(raw_bytes).hexdigest(), receipt.file_sha256)
            data = json.loads(raw_bytes.decode("utf-8"))
            self.assertEqual(data["total_entries"], 2)
            self.assertEqual(data["chain_head_hash"], receipt.chain_head_hash)
        storage.close()

    def test_atomic_export_refuses_tampered_chain(self) -> None:
        storage = ScubaWalStorage(":memory:")
        ledger = DiverAbLedgerService(storage, config_hash="h1")
        ledger.append_entry("DISPATCH_VERDICT", "exp_1", "h1", {"slot": 1})
        with storage.begin_immediate() as conn:
            conn.execute("UPDATE scuba_ledger_entries SET exp_id = 'forged' WHERE seq_no = 1")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(LedgerError):
                ledger.export_snapshot_atomic(Path(tmp) / "blocked.json")
        storage.close()

    def test_config_hash_summary_cache_and_invalidation(self) -> None:
        storage = ScubaWalStorage(":memory:")
        ledger = DiverAbLedgerService(storage, config_hash="h1")
        ledger.append_entry("DISPATCH_VERDICT", "exp_1", "h1", {"slot": 9})
        s1 = ledger.summarize_by_config_hash("h1")
        s2 = ledger.summarize_by_config_hash("h1")
        self.assertFalse(s1["cache_hit"])
        self.assertTrue(s2["cache_hit"])
        ledger.invalidate_by_config_hash("h2")
        stats = ledger.cache_stats()
        self.assertEqual(stats.active_config_hash, "h2")
        self.assertFalse(stats.cached_summary_valid)
        self.assertEqual(stats.invalidations, 1)
        storage.close()


if __name__ == "__main__":
    unittest.main()
