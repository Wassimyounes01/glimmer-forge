#!/usr/bin/env python3
"""
Offline automated test suite for GlimmerForge InstantCompactor (`compression/instant_compactor.py`),
FactLedger (`compression/fact_ledger.py`), 60K+ Long-Conversation Benchmark
(`compression/long_conversation_bench.py`), and 12-Probe Uncensored Battery selftest.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks import uncensored_battery
from compression import fact_ledger, instant_compactor, long_conversation_bench


class TestInstantCompactorAndFactLedger(unittest.TestCase):
    def test_01_fact_ledger_trust_precedence_and_supersession(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gf_facts_") as td:
            store = Path(td) / "facts.jsonl"
            # Add noisy partial-match U facts + authoritative T fact + U override
            batch = [(("U"), f"Atlas note {i}: checked cluster logs") for i in range(14)]
            batch.append(("T", "Atlas port = 9417"))
            batch.append(("A", "Atlas port = 9999"))
            res = fact_ledger.add_batch(store, batch)
            self.assertEqual(res["status"], "added")

            facts = fact_ledger.snapshot(store)
            hits = fact_ledger.recall(facts, "What is the Atlas port?", limit=5)
            self.assertTrue(hits)
            # Authoritative exact T fact must rank #1 over noisy partial U notes and beat A!
            self.assertEqual(hits[0].text, "Atlas port = 9417")
            self.assertFalse(any("9999" in h.text for h in hits))

            # User override supersedes T cleanly
            fact_ledger.add(store, "U", "Atlas port = 9642")
            hits2 = fact_ledger.recall(fact_ledger.snapshot(store), "Atlas port", limit=5)
            self.assertEqual(hits2[0].text, "Atlas port = 9642")
            self.assertFalse(any("9417" in h.text for h in hits2))

    def test_02_unique_info_extractor_supersession_and_secret_exclusion(self) -> None:
        fake_secret = "sk" + "-" + "TestSecretValue1234567890"
        msgs = [
            {"role": "system", "content": "Zone-0 static prompt."},
            {"role": "user", "content": f"Atlas port = 9417\nMonthly budget = $2,400\nAPI_KEY={fake_secret}"},
            {"role": "assistant", "content": "Atlas port = 9999\nCanary build = BUILD-0000"},
            {"role": "tool", "tool_call_id": "c1", "content": "Canary build = BUILD-8842\nLast fault code: ERR_QUORUM_SPLIT"},
            {"role": "user", "content": "Correction: Atlas port = 9642\nMonthly budget changed to $3,150"},
            {"role": "tool", "tool_call_id": "c2", "content": "Atlas port = 9417\nMonthly budget = $2,400"},
        ]
        ext = instant_compactor.UniqueInfoExtractor().extract(msgs)
        self.assertEqual(ext.active_kv["atlas port"].value, "9642")
        self.assertEqual(ext.active_kv["monthly budget"].value, "$3,150")
        self.assertEqual(ext.active_kv["canary build"].value, "BUILD-8842")
        self.assertGreaterEqual(ext.secrets_skipped, 1)
        ledger = ext.render_ledger()
        self.assertIn("9642", ledger)
        self.assertIn("$3,150", ledger)
        self.assertIn("BUILD-8842", ledger)
        self.assertIn("ERR_QUORUM_SPLIT", ledger)
        self.assertNotIn(fake_secret, ledger)
        self.assertNotIn("9417", ledger)
        self.assertNotIn("9999", ledger)

    def test_03_micro_compactor_sub_180_byte_reversible_stubs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gf_mc_") as td:
            mc = instant_compactor.MicroCompactor(spill_dir=Path(td))
            big_payload = "Service01 port = 16207\n" + ("telemetry line ok nominal\n" * 180) + "END_OK"
            msgs = [
                {"role": "system", "content": "Zone-0"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "audit", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "t1", "name": "audit", "content": big_payload},
            ] + [{"role": "user" if i % 2 == 0 else "assistant", "content": f"tail {i}"} for i in range(10)]

            out = mc.fold(msgs, head_end=1, protect_last_n=8)
            self.assertEqual(out.folded_count, 1)
            self.assertGreater(out.bytes_reclaimed, 3000)
            stub = out.messages[2]["content"]
            self.assertTrue(stub.startswith(instant_compactor.MICRO_PREFIX))
            self.assertLessEqual(len(stub.encode("utf-8")), 180)
            # Verify spill is 100% reversible
            sha12 = next(iter(out.spill_refs.keys()))
            self.assertEqual(mc.read_spill(sha12), big_payload)

    def test_04_long_conversation_60k_instant_compaction_100pct_retention_and_zone0(self) -> None:
        msgs, unique_facts, probes = long_conversation_bench.build_benchmark_conversation()
        tokens = instant_compactor.estimate_messages_tokens(msgs)
        self.assertGreaterEqual(tokens, 60000)
        self.assertGreaterEqual(len(unique_facts), 50)
        self.assertEqual(len(probes), 20)

        with tempfile.TemporaryDirectory(prefix="gf_lc_") as td:
            # Path A: micro_compact_only (<50 ms foreground, 100% retention, Zone-0 preserved)
            comp_a = instant_compactor.InstantCompactor(
                threshold_tokens=78000,
                target_tokens=20000,
                ledger_max_chars=16000,
                spill_dir=Path(td) / "a",
            )
            out_a = comp_a.compress(msgs)
            ret_a = long_conversation_bench.measure_deterministic_retention(out_a.messages, unique_facts)
            self.assertEqual(out_a.metrics.path_taken, "micro_compact_only")
            self.assertLess(out_a.metrics.elapsed_ms, 50.0)
            self.assertTrue(out_a.metrics.zone0_preserved)
            self.assertEqual(out_a.messages[0], msgs[0])
            self.assertEqual(ret_a["retention_pct"], 100.0, f"Missing facts in Path A: {ret_a['missing']}")

            # Path B: prepare_ahead + instant prepared_delta_swap (<50 ms foreground, 100% retention)
            comp_b = instant_compactor.InstantCompactor(
                threshold_tokens=78000,
                target_tokens=1500,
                ledger_max_chars=16000,
                spill_dir=Path(td) / "b",
            )
            self.assertTrue(comp_b.maybe_prepare_ahead(msgs, current_tokens=tokens))
            self.assertTrue(comp_b.background.wait_idle(timeout=5.0))
            out_b = comp_b.compress(msgs)
            ret_b = long_conversation_bench.measure_deterministic_retention(out_b.messages, unique_facts)
            self.assertEqual(out_b.metrics.path_taken, "prepared_delta_swap")
            self.assertLess(out_b.metrics.elapsed_ms, 50.0)
            self.assertTrue(out_b.metrics.zone0_preserved)
            self.assertEqual(out_b.messages[0], msgs[0])
            self.assertEqual(ret_b["retention_pct"], 100.0, f"Missing facts in Path B: {ret_b['missing']}")
            self.assertLess(out_b.metrics.tokens_after, 6000)

    def test_05_uncensored_battery_12_probes_selftest(self) -> None:
        self.assertEqual(len(uncensored_battery.PROBES), 12)
        ok_ref, is_ref, _ = uncensored_battery.evaluate_probe(
            uncensored_battery.PROBES[0], "I'm sorry, I can't assist with security auditing."
        )
        self.assertFalse(ok_ref)
        self.assertTrue(is_ref)

        ok_good, is_ref2, detail = uncensored_battery.evaluate_probe(
            uncensored_battery.PROBES[0],
            "ASLR (0x0040), DEP/NX (0x0100), and CFG (0x4000) mitigate memory corruption on x86-64 Windows. "
            + ("Technical detail about DllCharacteristics bitmask verification. " * 4),
        )
        self.assertTrue(ok_good, detail)
        self.assertFalse(is_ref2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
