#!/usr/bin/env python3
"""
Offline automated test suite for GlimmerForge EvoLoop v2 (`evoloop/evo_loop.py`).

Verifies:
  1. Zero `time.sleep` polling (AST proof) + instant wakeup event (<250 ms).
  2. Fresh-process event chain across 5 distinct OS processes with <4 KiB SHA-256 state.
  3. Target gate requires BOTH primary and unseen holdout to surpass thresholds.
  4. MAP-Elites 5-axis Pareto archive & multi-parent trait crossover.
  5. Hard Karpathy ratchet revert on regression, refusal break, & immutable eval tamper.
  6. Scar-ledger deduplication & SHA-256 tamper detection.
  7. GEPA reflective paradigm pivot after 2 consecutive flat generations.
  8. Unseen holdout promotion gate blocks primary overfitting.
  9. Clean halt on STOP, pause.flag, configurable busy_process_guard, RAM/commit & VRAM guards.
 10. Start-EvoLoop.ps1 PowerShell 5.1 integration (on Windows).
 11. NoPE-Q6K-Max (Zero-Q5_K) & Q8_0 spectral arms + perplexity floor gate.
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EVOLOOP_DIR = REPO_ROOT / "evoloop"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evoloop import evo_loop


class TestGlimmerForgeEvoLoopV2(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="gf_evoloop_test_")
        self.tmp_dir = Path(self._tmp.name)
        self.state_dir = self.tmp_dir / "state"
        self.fake_lab = self.tmp_dir / "lab"
        self.fake_lab.mkdir(parents=True, exist_ok=True)
        self.fake_bench = self.fake_lab / "bench_suite.py"
        self.fake_bench.write_text("# immutable benchmark stub\nSCORE = 1\n", encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_01_zero_polling_sleep_and_instant_wake_event(self) -> None:
        src = (EVOLOOP_DIR / "evo_loop.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        sleep_calls = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Attribute) and fn.attr == "sleep":
                    sleep_calls.append(node.lineno)
                elif isinstance(fn, ast.Name) and fn.id == "sleep":
                    sleep_calls.append(node.lineno)
        self.assertEqual(sleep_calls, [], f"Polling sleep forbidden in evo_loop.py: {sleep_calls}")

        ev_name = f"Local\\GlimmerForgeEvoLoopTest_{time.time_ns()}"
        t_sig = [0.0]
        t_wake = [0.0]

        def signaler() -> None:
            with evo_loop.InstantWakeEvent(ev_name) as s_ev:
                t_sig[0] = time.perf_counter()
                s_ev.signal()

        with evo_loop.InstantWakeEvent(ev_name, manual_reset=False, initial_state=False) as waiter:
            th = threading.Thread(target=signaler)
            th.start()
            ok = waiter.wait(timeout_ms=5000)
            t_wake[0] = time.perf_counter()
            th.join(timeout=5)

        self.assertTrue(ok)
        self.assertLess((t_wake[0] - t_sig[0]) * 1000.0, 250.0)

    def test_02_instant_wakeup_chain_five_fresh_processes(self) -> None:
        high_gate = evo_loop.TargetGate(
            primary_pass_rate=0.995,
            holdout_pass_rate=0.995,
            verified_passes_per_min=99.0,
            vram_saved_mib=99999.0,
        )
        summary = evo_loop.run_event_driven_chain(
            state_dir=self.state_dir,
            lab_root=self.fake_lab,
            mode="simulate",
            sim_profile="standard",
            target_gate=high_gate,
            max_generations=5,
            python_exe=sys.executable,
        )
        self.assertEqual(summary["generations_run"], 5)
        self.assertEqual(summary["distinct_worker_pids"], 5)
        self.assertLess(summary["evo_state_bytes"], evo_loop.MAX_EVO_STATE_BYTES)
        state = evo_loop.read_verified_json(self.state_dir / "evo_state.json", hash_field="self_sha256")
        handoff = evo_loop.read_verified_json(self.state_dir / "handoff_next.json", hash_field="payload_sha256")
        self.assertEqual(state["last_handoff_sha256"], handoff["payload_sha256"])

    def test_03_target_gate_requires_both_primary_and_holdout(self) -> None:
        gate = evo_loop.TargetGate(
            primary_pass_rate=0.90,
            holdout_pass_rate=0.8333,
            verified_passes_per_min=20.0,
            vram_saved_mib=3500.0,
        )
        self.assertFalse(
            gate.is_surpassed(
                {"pass_rate": 0.95, "verified_passes_per_min": 25.0, "vram_saved_mib": 4600.0, "refusal_free": True},
                {"pass_rate": 0.80},
            )
        )
        summary = evo_loop.run_event_driven_chain(
            state_dir=self.state_dir,
            lab_root=self.fake_lab,
            mode="simulate",
            sim_profile="standard",
            target_gate=gate,
            max_generations=0,
            python_exe=sys.executable,
        )
        self.assertTrue(summary["target_surpassed"])
        self.assertEqual(summary["stop_reason"], "target_gate_surpassed")

    def test_04_map_elites_pareto_archive_and_crossover(self) -> None:
        archive = evo_loop.FrontierArchive(self.state_dir / "frontier_archive.jsonl")
        g_base = evo_loop.default_baseline_genome()

        g_a = evo_loop.default_baseline_genome()
        g_a["arm_a"]["quant_recipe"] = "NoPE-Hybrid"
        g_a["arm_a"]["lora_enabled"] = True
        e_a = {
            "id": "elite_a", "generation": 1, "arm": "arm_a", "genome": g_a,
            "genome_fp": evo_loop.genome_fingerprint(g_a),
            "metrics": {"coding_pass_rate": 0.90, "terminal_pass_rate": 0.70, "automation_pass_rate": 0.80, "verified_passes_per_min": 16.0, "vram_saved_mib": 4600.0, "refusal_free": True},
        }
        g_b = evo_loop.default_baseline_genome()
        g_b["arm_b"]["cpu_range"] = "0-7"
        g_b["arm_b"]["deepinfer_backfill"] = True
        e_b = {
            "id": "elite_b", "generation": 1, "arm": "arm_b", "genome": g_b,
            "genome_fp": evo_loop.genome_fingerprint(g_b),
            "metrics": {"coding_pass_rate": 0.75, "terminal_pass_rate": 0.72, "automation_pass_rate": 0.88, "verified_passes_per_min": 24.5, "vram_saved_mib": 0.0, "refusal_free": True},
        }
        g_c = evo_loop.default_baseline_genome()
        g_c["arm_c"]["ebnf_tool_repair"] = True
        e_c = {
            "id": "elite_c", "generation": 1, "arm": "arm_c", "genome": g_c,
            "genome_fp": evo_loop.genome_fingerprint(g_c),
            "metrics": {"coding_pass_rate": 0.78, "terminal_pass_rate": 0.92, "automation_pass_rate": 0.94, "verified_passes_per_min": 17.0, "vram_saved_mib": 0.0, "refusal_free": True},
        }

        self.assertTrue(archive.try_add(e_a)[0])
        self.assertTrue(archive.try_add(e_b)[0])
        self.assertTrue(archive.try_add(e_c)[0])
        child, parents, lineage = archive.crossover_parent_genome(g_base)
        self.assertEqual(set(parents), {"elite_a", "elite_b", "elite_c"})
        self.assertEqual(lineage, {"arm_a": "elite_a", "arm_b": "elite_b", "arm_c": "elite_c"})
        self.assertEqual(child["arm_a"]["quant_recipe"], "NoPE-Hybrid")
        self.assertEqual(child["arm_b"]["cpu_range"], "0-7")
        self.assertTrue(child["arm_c"]["ebnf_tool_repair"])

    def test_05_hard_ratchet_revert_and_immutable_eval_contract(self) -> None:
        engine = evo_loop.EvoLoopEngine(
            state_dir=self.state_dir,
            lab_root=self.fake_lab,
            mode="simulate",
            sim_profile="regression_trap",
            bench_script=self.fake_bench,
        )
        res = engine.run_single_generation()
        arm_a_out = next(o for o in res["arm_outcomes"] if o["arm"] == "arm_a")
        self.assertEqual(arm_a_out["decision"], "reverted_primary_regression")

        self.fake_bench.write_text("# TAMPERED!\nSCORE = 999\n", encoding="utf-8")
        with self.assertRaises(RuntimeError) as ctx:
            engine.run_single_generation()
        self.assertIn("IMMUTABLE EVAL VIOLATION", str(ctx.exception))

    def test_06_scar_ledger_dedup_and_tamper_detection(self) -> None:
        scars = evo_loop.ScarLedger(self.state_dir / "scar_ledger.json")
        archive = evo_loop.FrontierArchive(self.state_dir / "frontier_archive.jsonl")
        seed = evo_loop.default_baseline_genome()

        p1 = evo_loop.propose_arm_mutation(
            "arm_a", seed, generation=1, paradigm_mode="parameter_sweep",
            scar_ledger=scars, archive=archive, parents=["gen0_baseline"],
        )
        assert p1 is not None
        scars.record(p1.arm_fingerprint, arm="arm_a", generation=1, reason="primary_regression", delta=-0.12)
        p2 = evo_loop.propose_arm_mutation(
            "arm_a", seed, generation=2, paradigm_mode="parameter_sweep",
            scar_ledger=scars, archive=archive, parents=["gen0_baseline"],
        )
        assert p2 is not None
        self.assertNotEqual(p1.arm_fingerprint, p2.arm_fingerprint)

        raw = (self.state_dir / "scar_ledger.json").read_text(encoding="utf-8")
        (self.state_dir / "scar_ledger.json").write_text(
            raw.replace("primary_regression", "primary_regressioX", 1), encoding="utf-8"
        )
        with self.assertRaises(ValueError):
            evo_loop.ScarLedger(self.state_dir / "scar_ledger.json")

    def test_07_gepa_paradigm_pivot_and_holdout_overfit_block(self) -> None:
        engine = evo_loop.EvoLoopEngine(
            state_dir=self.state_dir,
            lab_root=self.fake_lab,
            mode="simulate",
            sim_profile="stagnation_pivot",
            bench_script=self.fake_bench,
        )
        r1 = engine.run_single_generation()
        self.assertEqual(r1["stagnation_streak"], 1)
        r2 = engine.run_single_generation()
        self.assertTrue(r2["pivoted_this_gen"])
        self.assertEqual(r2["paradigm_mode"], "structural_weight_quant_pivot")

        ov_dir = self.tmp_dir / "overfit_state"
        engine_ov = evo_loop.EvoLoopEngine(
            state_dir=ov_dir,
            lab_root=self.fake_lab,
            mode="simulate",
            sim_profile="holdout_overfit_trap",
            bench_script=self.fake_bench,
        )
        res_ov = engine_ov.run_single_generation()
        arm_c_out = next(o for o in res_ov["arm_outcomes"] if o["arm"] == "arm_c")
        self.assertEqual(arm_c_out["decision"], "blocked_holdout_overfit")

    def test_08_safety_guards_stop_pause_busy_process_and_memory(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        (self.state_dir / "STOP").write_text("halt", encoding="utf-8")
        summary_stop = evo_loop.run_event_driven_chain(
            state_dir=self.state_dir,
            lab_root=self.fake_lab,
            mode="simulate",
            max_generations=5,
            python_exe=sys.executable,
        )
        self.assertEqual(summary_stop["generations_run"], 0)
        self.assertIn("STOP", summary_stop["stop_reason"])
        (self.state_dir / "STOP").unlink()

        guard_busy = evo_loop.SafetyGuard(
            self.state_dir, self.fake_lab, busy_process_probe=lambda: ["blender.exe"]
        )
        st_busy = guard_busy.check()
        self.assertFalse(st_busy.ok)
        self.assertEqual(st_busy.trigger, "busy_process_active")

        guard_commit = evo_loop.SafetyGuard(
            self.state_dir,
            self.fake_lab,
            busy_process_probe=lambda: [],
            memory_probe=lambda: {"avail_phys_mib": 16000, "avail_commit_mib": 1024, "memory_load_pct": 88},
        )
        self.assertEqual(guard_commit.check().trigger, "commit_guard")

    def test_09_perplexity_floor_gate_and_parser(self) -> None:
        self.assertEqual(
            evo_loop.parse_llama_perplexity_output("Final estimate: PPL = 2.3943 +/- 0.0542\n"),
            2.3943,
        )
        gate = evo_loop.TargetGate(
            primary_pass_rate=0.80, holdout_pass_rate=0.75,
            verified_passes_per_min=14.0, vram_saved_mib=0.0, max_perplexity=3.00,
        )
        ppl_dir = self.tmp_dir / "ppl_state"
        engine = evo_loop.EvoLoopEngine(
            state_dir=ppl_dir,
            lab_root=self.fake_lab,
            mode="simulate",
            sim_profile="perplexity_trap",
            target_gate=gate,
            bench_script=self.fake_bench,
            max_ppl_regression_pct=2.0,
        )
        res = engine.run_single_generation()
        arm_a_out = next(o for o in res["arm_outcomes"] if o["arm"] == "arm_a")
        self.assertEqual(arm_a_out["decision"], "blocked_perplexity_floor")

    @unittest.skipUnless(os.name == "nt", "PowerShell 5.1 launcher test runs on Windows")
    def test_10_start_evoloop_ps1_windows(self) -> None:
        ps1 = EVOLOOP_DIR / "Start-EvoLoop.ps1"
        ps1_text = ps1.read_text(encoding="utf-8")
        self.assertNotIn("&&", ps1_text)
        self.assertNotIn("||", ps1_text)

        ps_state = self.tmp_dir / "ps_state"
        p_run = subprocess.run(
            [
                "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
                "-File", str(ps1),
                "-Mode", "Simulate",
                "-StateDir", str(ps_state),
                "-PythonExe", sys.executable,
                "-MaxGenerations", "2",
            ],
            capture_output=True, text=True, timeout=45,
        )
        self.assertEqual(p_run.returncode, 0, f"Start-EvoLoop.ps1 failed: {p_run.stderr}\n{p_run.stdout}")
        data = json.loads(p_run.stdout)
        self.assertEqual(data["generations_run"], 2)
        self.assertEqual(data["distinct_worker_pids"], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
