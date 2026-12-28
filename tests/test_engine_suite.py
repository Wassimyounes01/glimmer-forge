"""
Comprehensive Offline/CPU/Win32-I/O Test Suite for GlimmerForge Engine.

Tests all 4 engine modules + PowerShell hardware tuner WITHOUT touching GPU VRAM
or starting any live llama-server process:
  1. kv_horizon_win32.py:
     - Real Win32 CreateFileW(FILE_FLAG_NO_BUFFERING) + VirtualAlloc 4096-byte aligned NVMe I/O round-trip
     - DC-Box mathematical zero-violation proof across 10,000 random queries (exact_dot <= UB, LB <= exact_dot)
     - Exact DC-Box branch-and-bound needle retrieval over real Win32 Direct-I/O
     - 3-Tier Hybrid HorizonKV manager (NoPE-only invariant, Radix prefix hit, memory accounting)
  2. deepinfer_scheduler.py:
     - First-fit backfill overtaking, starvation-free aging barrier, foreground slot+16K KV reserve
     - DSpark confidence-scheduled speculation & sampling router with live acceptance EMA
     - SWA bounded replay prefix normalizer (Zone-0 SHA-256 invariance + stale bloat compaction)
     - EBNF / JSON Schema tool-call validator, auto-repair & duplicate/overlapping edit-span detector
     - End-to-end async OpenAI HTTP proxy loopback test on ephemeral localhost port (zero GPU)
  3. maya_strata_guards.py:
     - Project Maya real-time Loop Guard (n-gram, periodic cycle, line repeat, tool cycles, error loops, no false positives)
     - Strata Arena Calculator against Glimmer's real 52-layer config.json & RTX 5090 32,607 MiB ceiling
  4. evo_server.py & hardware_tuner.ps1:
     - Dry-run CLI generation across Q8_0, Swarm, NoPE-Hybrid 160K/256K, Ora 256K profiles
     - Strata pre-launch resource guard (STOP flag, busy_process_guard, RAM/commit, VRAM ceiling, prod port guard)
     - Live PowerShell execution of hardware_tuner.ps1 -CheckOnly -OutputJson

Compatible with BOTH .convert\\Scripts\\python.exe and .venv\\Scripts\\python.exe (stdlib + numpy only).
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
ENGINE_DIR = REPO_ROOT / "engine"
for _p in (str(REPO_ROOT), str(ENGINE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from maya_strata_guards import (
    DEFAULT_GLIMMER_CONFIG_PATH,
    GlimmerArchSpec,
    MayaLoopGuard,
    RTX5090_TOTAL_VRAM_MIB,
    StrataArenaCalculator,
)
from kv_horizon_win32 import (
    AlignedBuffer,
    DEFAULT_L4_ARCHIVE_DIR,
    HybridKVHorizonManager,
    SECTOR_ALIGNMENT,
    Win32DirectIOFile,
    Win32HorizonL4LayerStore,
    dcbox_gqa_block_upper_bounds,
    dcbox_lower_bound_piecewise,
    dcbox_upper_bound_midpoint,
    dcbox_upper_bound_piecewise,
    get_volume_sector_size,
    quantize_kv_block_with_dcbox,
)
from deepinfer_scheduler import (
    ContextCompressionMiddleware,
    DSparkSpeculationRouter,
    DeepInferBatchScheduler,
    DeepInferProxyServer,
    RequestPriority,
    SWABoundedPrefixNormalizer,
    ToolCallValidatorGuard,
)
from evo_server import (
    DEFAULT_EVO_PORT,
    EvoServerConfig,
    GpuSnapshot,
    HostMemorySnapshot,
    PRODUCTION_GLIMMER_PORT,
    StrataResourceGuard,
    build_launch_plan,
)


# ---------------------------------------------------------------------------
# 1. Win32 Direct-I/O & HorizonKV DC-Box Tests
# ---------------------------------------------------------------------------


class TestKVHorizonWin32(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="gf_kv_horizon_")
        self.test_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    @unittest.skipUnless(os.name == "nt", "Windows native Win32/PowerShell test")
    def test_win32_direct_io_sector_aligned_roundtrip(self) -> None:
        sector_sz = get_volume_sector_size(self.test_dir)
        self.assertGreaterEqual(sector_sz, SECTOR_ALIGNMENT)
        self.assertEqual(sector_sz % SECTOR_ALIGNMENT, 0)

        target_file = self.test_dir / "direct_io_roundtrip.bin"
        rng = np.random.default_rng(42)
        block0 = rng.integers(0, 256, size=8192, dtype=np.uint8).tobytes()
        block1 = rng.integers(0, 256, size=4096, dtype=np.uint8).tobytes()
        block2 = rng.integers(0, 256, size=12288, dtype=np.uint8).tobytes()

        with Win32DirectIOFile(target_file, create_new=True, write_through=True) as dio:
            # Verify unaligned offset / size strictly rejected before kernel call
            with self.assertRaises(ValueError):
                dio.pread_bytes(512, 4096)
            with self.assertRaises(ValueError):
                dio.pread_bytes(0, 1024)

            # Verify VirtualAlloc buffer address is strictly 4096-byte page-aligned
            with AlignedBuffer(8192) as abuf:
                self.assertEqual(abuf.address % SECTOR_ALIGNMENT, 0)
                abuf.write_bytes(block0)
                w0 = dio.pwrite_aligned(0, abuf, 8192)
                self.assertEqual(w0, 8192)

            w1 = dio.pwrite_bytes(8192, block1)
            w2 = dio.pwrite_bytes(16384, block2)  # Non-contiguous offset with gap
            self.assertEqual(w1, 4096)
            self.assertEqual(w2, 12288)
            dio.flush()

            # Random-order Direct-I/O reads
            r2 = dio.pread_bytes(16384, 12288)
            r0 = dio.pread_bytes(0, 8192)
            r1 = dio.pread_bytes(8192, 4096)

            self.assertEqual(r0, block0)
            self.assertEqual(r1, block1)
            self.assertEqual(r2, block2)
            self.assertEqual(dio.bytes_written_direct, 8192 + 4096 + 12288)
            self.assertEqual(dio.bytes_read_direct, 8192 + 4096 + 12288)

    def test_dcbox_mathematical_zero_violation_10000_queries(self) -> None:
        rng = np.random.default_rng(20261227)
        t_len, n_kv_heads, head_dim = 64, 2, 128

        # Mix Gaussian, heavy-tailed Student-t-like, and skewed keys
        keys_fp32 = rng.standard_normal((t_len, n_kv_heads, head_dim)).astype(np.float32)
        keys_fp32[:8] *= 6.5  # Outlier attention sink keys
        keys_fp32[8:16] -= 2.5  # Asymmetric negative-shifted cluster
        vals_fp32 = rng.standard_normal((t_len, n_kv_heads, head_dim)).astype(np.float32)

        qblk = quantize_kv_block_with_dcbox(
            layer_idx=3, block_id=0, keys_fp32=keys_fp32, values_fp32=vals_fp32
        )
        k_deq = qblk.dequantize_k()
        k_min = qblk.dcbox.k_min
        k_max = qblk.dcbox.k_max
        k_mid = qblk.dcbox.k_mid
        k_rad = qblk.dcbox.k_rad

        # 10,000 diverse random queries: normal, heavy-tailed, all-positive, all-negative, sparse
        num_queries = 10_000
        queries = rng.standard_normal((num_queries, head_dim)).astype(np.float32)
        queries[8000:8500] = np.abs(queries[8000:8500]) * 5.0       # All-positive
        queries[8500:9000] = -np.abs(queries[8500:9000]) * 5.0      # All-negative
        queries[9000:9500] *= (rng.random((500, head_dim)) < 0.1)   # Sparse 10%
        queries[9500:] = keys_fp32[rng.integers(0, t_len, 500), 0, :] * 3.0  # Adversarial aligned queries

        for h in range(n_kv_heads):
            ub_pw = dcbox_upper_bound_piecewise(queries, k_min[h][None, :], k_max[h][None, :])
            lb_pw = dcbox_lower_bound_piecewise(queries, k_min[h][None, :], k_max[h][None, :])
            ub_mid = dcbox_upper_bound_midpoint(queries, k_mid[h][None, :], k_rad[h][None, :])

            # Algebraic equivalence of piecewise vs midpoint-radius forms
            max_form_diff = float(np.max(np.abs(ub_pw - ub_mid)))
            self.assertLess(max_form_diff, 1e-10)

            # Exact dot products in float64 against BOTH original FP32 keys AND INT8 reconstructed keys
            q64 = queries.astype(np.float64)
            dots_fp32 = q64 @ keys_fp32[:, h, :].astype(np.float64).T  # [10000, 64]
            dots_deq = q64 @ k_deq[:, h, :].astype(np.float64).T       # [10000, 64]

            max_dots_fp32 = np.max(dots_fp32, axis=1)
            min_dots_fp32 = np.min(dots_fp32, axis=1)
            max_dots_deq = np.max(dots_deq, axis=1)
            min_dots_deq = np.min(dots_deq, axis=1)

            # ZERO TOLERANCE exact upper-bound & lower-bound violation proof!
            # Allow 1e-11 solely for float64 GEMM vs elementwise sum associativity
            fp32_ub_violations = int(np.sum(max_dots_fp32 > ub_pw + 1e-11))
            deq_ub_violations = int(np.sum(max_dots_deq > ub_pw + 1e-11))
            fp32_lb_violations = int(np.sum(min_dots_fp32 < lb_pw - 1e-11))
            deq_lb_violations = int(np.sum(min_dots_deq < lb_pw - 1e-11))

            self.assertEqual(fp32_ub_violations, 0, f"FP32 UB violations on KV head {h}")
            self.assertEqual(deq_ub_violations, 0, f"INT8 deq UB violations on KV head {h}")
            self.assertEqual(fp32_lb_violations, 0, f"FP32 LB violations on KV head {h}")
            self.assertEqual(deq_lb_violations, 0, f"INT8 deq LB violations on KV head {h}")

        # Verify 16:1 GQA vectorized upper bound (32 Q heads -> 2 KV heads)
        q_32 = rng.standard_normal((32, head_dim)).astype(np.float32)
        ubs_gqa = dcbox_gqa_block_upper_bounds(
            q_32, k_min[None, :, :], k_max[None, :, :], num_q_heads=32, num_kv_heads=2
        )
        self.assertEqual(ubs_gqa.shape, (1, 32))
        for qh in range(32):
            kvh = qh // 16
            exact_max = float(np.max(k_deq[:, kvh, :].astype(np.float64) @ q_32[qh].astype(np.float64)))
            self.assertLessEqual(exact_max, float(ubs_gqa[0, qh]) + 1e-11)

    @unittest.skipUnless(os.name == "nt", "Windows native Win32/PowerShell test")
    def test_dcbox_exact_needle_retrieval_over_win32_direct_io(self) -> None:
        rng = np.random.default_rng(777)
        num_blocks = 48
        block_tokens = 64
        head_dim = 128

        # Create needle direction orthogonal-ish to low-norm distractors
        needle_query = rng.standard_normal((head_dim,)).astype(np.float32)
        needle_query /= np.linalg.norm(needle_query)
        needle_blocks = {7, 33}

        store = Win32HorizonL4LayerStore(
            layer_idx=3,
            archive_dir=self.test_dir,
            block_tokens=block_tokens,
            num_kv_heads=2,
            head_dim=head_dim,
            create_new=True,
        )
        try:
            brute_scores: List[tuple[float, int]] = []
            for bid in range(num_blocks):
                # Low-variance cold background blocks
                k = (rng.standard_normal((block_tokens, 2, head_dim)) * 0.25).astype(np.float32)
                v = (rng.standard_normal((block_tokens, 2, head_dim)) * 0.25).astype(np.float32)
                if bid == 7:
                    k[19, 0, :] = needle_query * 8.0
                elif bid == 33:
                    k[42, 0, :] = needle_query * 6.5

                qblk = quantize_kv_block_with_dcbox(
                    layer_idx=3, block_id=bid, keys_fp32=k, values_fp32=v
                )
                store.write_block(qblk)
                exact_max = float(np.max(qblk.dequantize_k()[:, 0, :].astype(np.float64) @ needle_query.astype(np.float64)))
                brute_scores.append((exact_max, bid))

            brute_scores.sort(key=lambda x: -x[0])
            expected_top2 = [bid for _, bid in brute_scores[:2]]
            self.assertEqual(set(expected_top2), needle_blocks)

            retrieved, stats = store.retrieve_exact_topk(needle_query, kv_head=0, top_k=2)
            got_top2 = [blk.block_id for _, blk in retrieved]
            self.assertEqual(got_top2, expected_top2)
            # Must prune the vast majority of cold distractor NVMe blocks!
            self.assertGreater(stats["pruned"], 30)
            self.assertLess(stats["fetched"], 15)
            self.assertGreater(store.io.bytes_written_direct, 0)
            self.assertGreater(store.io.bytes_read_direct, 0)
        finally:
            store.close()

    @unittest.skipUnless(os.name == "nt", "Windows native Win32/PowerShell test")
    def test_three_tier_hybrid_horizon_nope_only_and_accounting(self) -> None:
        arch = GlimmerArchSpec.from_config(DEFAULT_GLIMMER_CONFIG_PATH)
        # RoPE SWA layer (index 0) MUST be rejected by HybridKVHorizonManager
        with self.assertRaises(ValueError):
            HybridKVHorizonManager(
                arch=arch,
                archive_dir=self.test_dir / "bad",
                managed_layers=[0, 3],
            )

        rng = np.random.default_rng(99)
        with HybridKVHorizonManager(
            arch=arch,
            archive_dir=self.test_dir / "hybrid",
            block_tokens=32,
            tier0_max_blocks_per_layer=2,
            tier1_max_bytes=200_000,
            managed_layers=[3, 7],
        ) as mgr:
            needle_q = rng.standard_normal((128,)).astype(np.float32)
            needle_q /= np.linalg.norm(needle_q)

            # Ingest 6 blocks on layer 3 -> cascades Tier 0 -> Tier 1 -> Tier 2 Direct-I/O
            for i in range(6):
                k = (rng.standard_normal((32, 2, 128)) * 0.2).astype(np.float32)
                v = (rng.standard_normal((32, 2, 128)) * 0.2).astype(np.float32)
                if i == 0:
                    k[5, 0, :] = needle_q * 9.0
                mgr.ingest_global_block(3, k, v, prefix_hash=f"sys_prefix_{i}", slot_id=0)

            # Cross-slot radix prefix hit on Tier 1 for an evicted block (e.g. prefix_3)
            hit_bid, tier_src = mgr.ingest_global_block(
                3,
                np.zeros((32, 2, 128), dtype=np.float32),
                np.zeros((32, 2, 128), dtype=np.float32),
                prefix_hash="sys_prefix_3",
                slot_id=2,
            )
            self.assertEqual(tier_src, "tier1_radix_hit")
            self.assertEqual(hit_bid, 3)

            # Explicitly flush remaining Tier 1 to Tier 2 Direct-I/O NVMe and run hybrid top-k retrieval
            mgr.spill_tier1_to_nvme(3)
            top, _ = mgr.retrieve_topk_hybrid(3, needle_q, kv_head=0, top_k=2)
            self.assertEqual(top[0][1], 0)  # Needle block 0 recovered from Tier 2 Direct-I/O!
            self.assertEqual(top[0][2], "tier2_nvme_direct_io")

            acct = mgr.memory_accounting()
            self.assertEqual(acct["glimmer_total_layers"], 52)
            self.assertEqual(acct["swa_layers_count"], 39)
            self.assertEqual(acct["global_nope_layers_count"], 13)
            self.assertEqual(acct["rope_distortion_on_global"], 0.0)
            self.assertTrue(acct["os_page_cache_bypassed"])
            self.assertGreater(acct["swa_vram_bytes"], 0)
            self.assertGreater(acct["tier2_direct_io_bytes_written"], 0)


# ---------------------------------------------------------------------------
# 2. DeepInfer Scheduler, DSpark Router, SWA Prefix Normalizer, Tool Validator & Proxy
# ---------------------------------------------------------------------------


class TestDeepInferScheduler(unittest.TestCase):
    def test_first_fit_backfill_overtake(self) -> None:
        async def _run() -> None:
            sched = DeepInferBatchScheduler(
                max_slots=6,
                kv_budget_tokens=88473,
                foreground_reserved_slots=1,
                foreground_reserved_kv=16384,
            )
            # Occupy 50,000 KV tokens -> non-FG free = 88473 - 50000 - 16384 = 22,089
            active = await sched.acquire("bg-big-active", 50000, priority=RequestPriority.NORMAL)

            # Queue a large 45,000-token request (cannot fit until active releases)
            large_task = asyncio.create_task(
                sched.acquire("large-turn", 45000, priority=RequestPriority.NORMAL)
            )
            await asyncio.sleep(0)
            self.assertFalse(large_task.done())

            # Short coding turn (2,048 tokens) overtakes large-turn immediately via first-fit backfill!
            short_lease = await sched.acquire("short-code", 2048, priority=RequestPriority.NORMAL)
            self.assertTrue(short_lease.admitted_via_backfill)
            self.assertGreaterEqual(sched.backfill_overtakes, 1)
            self.assertFalse(large_task.done())

            # Release active & short -> large_task now admitted cleanly
            sched.release(short_lease)
            sched.release(active)
            large_lease = await asyncio.wait_for(large_task, timeout=1.0)
            self.assertEqual(large_lease.request_id, "large-turn")
            sched.release(large_lease)

        asyncio.run(_run())

    def test_starvation_free_aging_barrier(self) -> None:
        async def _run() -> None:
            now = [100.0]
            sched = DeepInferBatchScheduler(
                max_slots=6,
                kv_budget_tokens=88473,
                foreground_reserved_slots=1,
                foreground_reserved_kv=16384,
                starvation_threshold_sec=5.0,
                max_overtakes=2,
                clock=lambda: now[0],
            )
            holder = await sched.acquire("holder", 50000, priority=RequestPriority.NORMAL)
            large_task = asyncio.create_task(
                sched.acquire("aged-large", 45000, priority=RequestPriority.NORMAL)
            )
            await asyncio.sleep(0)

            # First 2 short backfills succeed
            b1 = await sched.acquire("bf-1", 2048, priority=RequestPriority.NORMAL)
            b2 = await sched.acquire("bf-2", 2048, priority=RequestPriority.NORMAL)
            self.assertTrue(b1.admitted_via_backfill and b2.admitted_via_backfill)

            # Advance clock past starvation threshold; 3rd backfill MUST be held by starvation barrier!
            now[0] += 6.0
            b3_task = asyncio.create_task(
                sched.acquire("bf-3", 2048, priority=RequestPriority.NORMAL)
            )
            await asyncio.sleep(0)
            self.assertFalse(b3_task.done(), "Starvation barrier should block endless overtaking")
            self.assertGreaterEqual(sched.starvation_barriers_triggered, 1)

            # Drain active leases -> aged-large MUST be admitted before bf-3
            sched.release(b1)
            sched.release(b2)
            sched.release(holder)
            large_lease = await asyncio.wait_for(large_task, timeout=1.0)
            self.assertEqual(large_lease.request_id, "aged-large")
            b3_lease = await asyncio.wait_for(b3_task, timeout=1.0)
            sched.release(large_lease)
            sched.release(b3_lease)

        asyncio.run(_run())

    def test_foreground_slot_and_kv_reserve(self) -> None:
        async def _run() -> None:
            sched = DeepInferBatchScheduler(
                max_slots=6,
                kv_budget_tokens=88473,
                foreground_reserved_slots=1,
                foreground_reserved_kv=16384,
            )
            bg_leases = []
            for i in range(5):
                bg_leases.append(
                    await sched.acquire(f"swarm-{i}", 12000, priority=RequestPriority.BACKGROUND)
                )

            # 6th background request MUST be blocked to preserve the 1 foreground slot!
            bg6_task = asyncio.create_task(
                sched.acquire("swarm-5", 1024, priority=RequestPriority.BACKGROUND)
            )
            await asyncio.sleep(0)
            self.assertFalse(bg6_task.done())

            # Foreground request of 16,384 tokens is admitted IMMEDIATELY into the reserved slot!
            fg_lease = await asyncio.wait_for(
                sched.acquire("interactive-fg", 16384, priority=RequestPriority.FOREGROUND),
                timeout=1.0,
            )
            self.assertEqual(fg_lease.priority, RequestPriority.FOREGROUND)
            self.assertEqual(sched.foreground_admissions, 1)

            # Clean up
            sched.release(fg_lease)
            for l in bg_leases:
                sched.release(l)
            bg6_lease = await asyncio.wait_for(bg6_task, timeout=1.0)
            sched.release(bg6_lease)

            # Verify KV reserve also blocks background even when slots are free
            big_bg = await sched.acquire("bg-a", 60000, priority=RequestPriority.BACKGROUND)
            # Free KV = 28473; reserving 16384 leaves only 12089 for non-FG -> 14000 must block
            blocked_bg = asyncio.create_task(
                sched.acquire("bg-b", 14000, priority=RequestPriority.BACKGROUND)
            )
            await asyncio.sleep(0)
            self.assertFalse(blocked_bg.done())
            fg2 = await asyncio.wait_for(
                sched.acquire("fg-burst", 16384, priority=RequestPriority.FOREGROUND),
                timeout=1.0,
            )
            sched.release(fg2)
            sched.release(big_bg)
            sched.release(await asyncio.wait_for(blocked_bg, timeout=1.0))

        asyncio.run(_run())

    def test_dspark_confidence_speculation_routing(self) -> None:
        router = DSparkSpeculationRouter(min_samples_for_throttle=32)

        d_code = router.route(
            {"messages": [{"role": "user", "content": "Fix pytest traceback in python"}], "tools": [{"type": "function"}]}
        )
        self.assertEqual(d_code.lane, "coding_terminal")
        self.assertEqual(d_code.priority, RequestPriority.FOREGROUND)
        self.assertAlmostEqual(d_code.temperature, 0.20)

        d_json = router.route({"messages": [{"role": "user", "content": "emit json"}], "response_format": {"type": "json_object"}})
        self.assertEqual(d_json.lane, "tool_json")
        self.assertAlmostEqual(d_json.temperature, 0.0)

        d_swarm = router.route({"messages": [{"role": "user", "content": "worker task"}]}, headers={"X-Glimmer-Priority": "background"})
        self.assertEqual(d_swarm.lane, "swarm_worker")
        self.assertEqual(d_swarm.priority, RequestPriority.BACKGROUND)

        # High DFlash2 acceptance -> wide horizon n_max=15, p_min=0.25
        for _ in range(5):
            router.record_speculation_telemetry("coding_terminal", drafted_tokens=15, accepted_tokens=13)
        d_high = router.route({"messages": [{"role": "user", "content": "edit python"}]}, headers={"X-Glimmer-Lane": "coding_terminal"})
        self.assertTrue(d_high.speculation_enabled)
        self.assertEqual(d_high.draft_n_max, 15)
        self.assertAlmostEqual(d_high.draft_p_min, 0.25)

        # Low acceptance -> DSpark confidence throttle disables wasted draft verify
        for _ in range(12):
            router.record_speculation_telemetry("reasoning_deep", drafted_tokens=15, accepted_tokens=2)
        d_low = router.route({"messages": [{"role": "user", "content": "derive proof"}]}, headers={"X-Glimmer-Lane": "reasoning_deep"})
        self.assertFalse(d_low.speculation_enabled)
        self.assertEqual(d_low.draft_n_max, 4)
        self.assertAlmostEqual(d_low.draft_p_min, 0.65)

    def test_swa_bounded_replay_prefix_normalizer(self) -> None:
        norm = SWABoundedPrefixNormalizer(swa_window_tokens=2048, stale_tool_char_limit=300)
        tools = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]
        huge_file_v1 = "FILE_HEADER: app.py\n" + ("def helper(): return 1\n" * 200)
        huge_log = "CMD_OUT: build log\n" + ("INFO compiling module...\n" * 180) + "ERROR: missing symbol foo\n"
        recent_tail = "FILE_HEADER: app.py\n" + ("def helper(): return 2\n" * 150)

        messages = [
            {"role": "system", "content": "You are Glimmer 1.5 coding agent. Follow exact instructions."},
            {"role": "user", "content": "Inspect app.py and fix the build."},
            {"role": "tool", "name": "read_file", "content": huge_file_v1},
            {"role": "tool", "name": "run_command", "content": huge_log},
            {"role": "assistant", "content": "I found the error, re-reading updated file."},
            {"role": "tool", "name": "read_file", "content": recent_tail},
            {"role": "user", "content": "Apply the fix now."},
        ]
        res = norm.normalize(messages, tools=tools)
        self.assertTrue(res.zone0_preserved)
        self.assertEqual(res.zone0_hash_before, res.zone0_hash_after)
        self.assertEqual(res.messages[0]["content"], messages[0]["content"])
        self.assertGreaterEqual(res.compacted_messages, 2)
        self.assertGreater(res.tokens_saved_est, 1500)
        # Error line preserved inside compacted stub & hot recent message preserved verbatim
        self.assertIn("ERROR: missing symbol foo", res.messages[3]["content"])
        self.assertEqual(res.messages[-2]["content"], recent_tail)
        self.assertEqual(res.swa_aligned_hot_tokens % 256, 0)

    def test_tool_call_validator_auto_repair_and_edit_span_conflicts(self) -> None:
        guard = ToolCallValidatorGuard(
            {
                "edit_file": {
                    "type": "object",
                    "required": ["path", "start_line", "end_line", "replacement"],
                    "additionalProperties": False,
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer", "minimum": 1},
                        "end_line": {"type": "integer", "minimum": 1},
                        "replacement": {"type": "string"},
                        "dry_run": {"type": "boolean"},
                    },
                }
            }
        )

        # Malformed fenced JSON with single quotes, trailing comma, raw newline, stringified int/bool, missing brace
        malformed = """Here is the tool call:
```json
{
  'path': 'engine/evo.py',
  'start_line': '10',
  'end_line': '20',
  'replacement': "line1
line2",
  'dry_run': 'true',
```"""
        rep = guard.validate_tool_call("edit_file", malformed)
        self.assertTrue(rep.valid, f"Expected auto-repair success, got errors: {rep.errors}")
        self.assertTrue(rep.repaired)
        self.assertEqual(rep.arguments["start_line"], 10)
        self.assertIs(rep.arguments["dry_run"], True)
        self.assertIn("strip_markdown_fence", rep.repairs_applied)

        # Missing required field fails schema check
        bad_req = guard.validate_tool_call("edit_file", '{"path": "a.py", "start_line": 1}')
        self.assertFalse(bad_req.valid)
        self.assertTrue(any("Missing required field" in e for e in bad_req.errors))

        # Invalid EBNF tool identifier fails
        bad_name = guard.validate_tool_call("123 bad tool!", '{"path": "a.py"}')
        self.assertFalse(bad_name.valid)

        # Duplicate & overlapping edit-span detection
        conflicts = guard.detect_edit_span_conflicts([
            ("edit_file", {"path": "src/main.py", "start_line": 10, "end_line": 25, "target": "def foo():"}),
            ("edit_file", {"path": "src/main.py", "start_line": 20, "end_line": 35, "target": "def bar():"}),
            ("edit_file", {"path": "src/main.py", "start_line": 10, "end_line": 25, "target": "def foo():"}),
        ])
        self.assertGreaterEqual(len(conflicts), 3)
        self.assertTrue(any("Overlapping edit spans" in c for c in conflicts))
        self.assertTrue(any("Duplicate edit span" in c for c in conflicts))
        self.assertTrue(any("Duplicate target edit text" in c for c in conflicts))

    def test_deepinfer_async_http_proxy_loopback(self) -> None:
        async def _run() -> None:
            async def mock_upstream(path: str, payload: Dict[str, Any], decision: Any) -> Dict[str, Any]:
                return {
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "Applying fix cleanly.",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "run_cmd",
                                            "arguments": "```json\n{'cmd': 'pytest', 'timeout': '30',}\n```",
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "timings": {"draft_n": 15, "draft_n_accepted": 12},
                }

            proxy = DeepInferProxyServer(port=0, upstream_handler=mock_upstream)
            host, port = await proxy.start()
            try:
                def _get(url: str) -> Dict[str, Any]:
                    with urllib.request.urlopen(url, timeout=5) as r:
                        return json.loads(r.read().decode("utf-8"))

                def _post(url: str, body: Dict[str, Any]) -> Dict[str, Any]:
                    req = urllib.request.Request(
                        url,
                        data=json.dumps(body).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=5) as r:
                        return json.loads(r.read().decode("utf-8"))

                health = await asyncio.to_thread(_get, f"http://{host}:{port}/health")
                self.assertEqual(health["status"], "ok")

                models = await asyncio.to_thread(_get, f"http://{host}:{port}/v1/models")
                model_ids = [m["id"] for m in models["data"]]
                self.assertIn("glimmer-evo", model_ids)
                self.assertIn("Glimmer-1.5-Evo-Q8_0", model_ids)
                self.assertIn("Glimmer-1.5-Evo-NoPE-Q6K-Max", model_ids)
                self.assertIn("Glimmer-1.5-Evo-NoPE-Hybrid", model_ids)

                chat_resp = await asyncio.to_thread(
                    _post,
                    f"http://{host}:{port}/v1/chat/completions",
                    {
                        "model": "glimmer-evo",
                        "messages": [
                            {"role": "system", "content": "Zone-0 rules."},
                            {"role": "user", "content": "Run python pytest"},
                        ],
                        "tools": [
                            {
                                "type": "function",
                                "function": {
                                    "name": "run_cmd",
                                    "parameters": {
                                        "type": "object",
                                        "required": ["cmd", "timeout"],
                                        "properties": {
                                            "cmd": {"type": "string"},
                                            "timeout": {"type": "integer"},
                                        },
                                    },
                                },
                            }
                        ],
                    },
                )
                meta = chat_resp["x_glimmer_deepinfer"]
                self.assertTrue(meta["prefix_normalization"]["zone0_preserved"])
                self.assertFalse(meta["maya_loop_guard"]["triggered"])
                self.assertTrue(meta["tool_validation"][0]["valid"])
                self.assertTrue(meta["tool_validation"][0]["repaired"])
                repaired_args = json.loads(chat_resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
                self.assertEqual(repaired_args, {"cmd": "pytest", "timeout": 30})

                status = await asyncio.to_thread(_get, f"http://{host}:{port}/scheduler/status")
                self.assertEqual(status["scheduler"]["active_slots"], 0)
                self.assertGreaterEqual(status["scheduler"]["total_admitted"], 1)
            finally:
                await proxy.stop()

        asyncio.run(_run())

    def test_deepinfer_streaming_sse_and_maya_midstream_interrupt(self) -> None:
        async def _run() -> None:
            mode = ["clean"]

            async def mock_stream(path: str, payload: Dict[str, Any], decision: Any):
                if mode[0] == "clean":
                    pieces = [
                        {"id": "c1", "choices": [{"index": 0, "delta": {"content": "def add(a, b):\n"}}]},
                        {"id": "c1", "choices": [{"index": 0, "delta": {"content": "    return a + b\n"}}]},
                        {
                            "id": "c1",
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                            "timings": {"draft_n": 15, "draft_n_accepted": 13, "predicted_per_second": 142.5},
                        },
                    ]
                    for p in pieces:
                        yield f"data: {json.dumps(p)}\n\n".encode("utf-8")
                    yield b"data: [DONE]\n\n"
                else:
                    # Emit a degenerate periodic loop that Maya Loop Guard must interrupt mid-stream!
                    for _ in range(10):
                        p = {
                            "id": "c2",
                            "choices": [
                                {"index": 0, "delta": {"content": "Wait let me double check the offset alignment carefully first. "}}
                            ],
                        }
                        yield f"data: {json.dumps(p)}\n\n".encode("utf-8")
                    yield b"data: [DONE]\n\n"

            proxy = DeepInferProxyServer(port=0, stream_upstream_handler=mock_stream)
            host, port = await proxy.start()
            try:
                def _post_raw(url: str, body: Dict[str, Any]) -> tuple[Dict[str, str], str]:
                    req = urllib.request.Request(
                        url,
                        data=json.dumps(body).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=5) as r:
                        hdrs = {k.lower(): v for k, v in r.headers.items()}
                        return hdrs, r.read().decode("utf-8")

                def _get(url: str) -> Dict[str, Any]:
                    with urllib.request.urlopen(url, timeout=5) as r:
                        return json.loads(r.read().decode("utf-8"))

                # 1. Clean SSE streaming coding turn
                hdrs, raw_sse = await asyncio.to_thread(
                    _post_raw,
                    f"http://{host}:{port}/v1/chat/completions",
                    {
                        "model": "Glimmer-1.5-Evo-NoPE-Q6K-Max",
                        "stream": True,
                        "messages": [
                            {"role": "system", "content": "Write clean Python."},
                            {"role": "user", "content": "Write python add(a, b)"},
                        ],
                    },
                )
                self.assertIn("text/event-stream", hdrs.get("content-type", ""))
                self.assertEqual(hdrs.get("x-glimmer-lane"), "coding_terminal")
                self.assertEqual(hdrs.get("x-glimmer-zone0-preserved"), "true")
                self.assertIn("def add(a, b):", raw_sse)
                self.assertIn("data: [DONE]", raw_sse)

                st1 = await asyncio.to_thread(_get, f"http://{host}:{port}/scheduler/status")
                self.assertEqual(st1["proxy_telemetry"]["streaming_requests_total"], 1)
                self.assertEqual(st1["proxy_telemetry"]["maya_interrupts_total"], 0)
                self.assertGreater(st1["dspark_telemetry"]["coding_terminal"]["total_drafted"], 0)

                # 2. Degenerate stream gets interrupted mid-stream by Maya Loop Guard
                mode[0] = "loop"
                _, loop_sse = await asyncio.to_thread(
                    _post_raw,
                    f"http://{host}:{port}/v1/chat/completions",
                    {
                        "model": "glimmer-evo",
                        "stream": True,
                        "messages": [{"role": "user", "content": "Write python"}],
                    },
                )
                self.assertIn("x_glimmer_maya_interrupt", loop_sse)
                self.assertIn("[MAYA LOOP GUARD]", loop_sse)
                st2 = await asyncio.to_thread(_get, f"http://{host}:{port}/scheduler/status")
                self.assertEqual(st2["proxy_telemetry"]["maya_interrupts_total"], 1)
                self.assertTrue(st2["last_request_telemetry"]["maya_loop_guard"]["triggered"])
            finally:
                await proxy.stop()

        asyncio.run(_run())

    def test_inflight_compression_middleware_and_stats_endpoint(self) -> None:
        async def _run() -> None:
            seen_messages: List[List[Dict[str, Any]]] = []

            async def mock_upstream(path: str, payload: Dict[str, Any], decision: Any) -> Dict[str, Any]:
                seen_messages.append(list(payload.get("messages") or []))
                return {
                    "id": "chatcmpl-comp",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                }

            # 1. Standalone <50 ms micro-compact middleware preserving Zone-0 + unique facts
            comp = ContextCompressionMiddleware(
                enabled=True,
                trigger_tokens=500,
                target_tokens=300,
                keep_recent_messages=4,
                stale_tool_char_limit=200,
            )
            proxy = DeepInferProxyServer(port=0, compression=comp, upstream_handler=mock_upstream)
            host, port = await proxy.start()
            try:
                def _get(url: str) -> Dict[str, Any]:
                    with urllib.request.urlopen(url, timeout=5) as r:
                        return json.loads(r.read().decode("utf-8"))

                def _post(url: str, body: Dict[str, Any], extra_hdrs: Dict[str, str] | None = None) -> Dict[str, Any]:
                    hdrs = {"Content-Type": "application/json", **(extra_hdrs or {})}
                    req = urllib.request.Request(
                        url, data=json.dumps(body).encode("utf-8"), headers=hdrs, method="POST"
                    )
                    with urllib.request.urlopen(req, timeout=5) as r:
                        return json.loads(r.read().decode("utf-8"))

                sys_prompt = "Zone-0 immutable system rules for GlimmerForge."
                long_tool_out = (
                    "Build finished at ./models/builds/model.gguf\n"
                    "sha256=69a261adc2d4b78e779e6bd67ada07c7\n"
                    "endpoint=http://127.0.0.1:18448\n"
                    + ("INFO verbose trace line padding for bloat...\n" * 80)
                )
                msgs = [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": "Inspect build output and port=18448."},
                    {"role": "assistant", "content": "Checking build output.", "tool_calls": [{"id": "tc1", "type": "function", "function": {"name": "read_log", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "tc1", "name": "read_log", "content": long_tool_out},
                    {"role": "user", "content": "Actually override port to 18449 instead of 18448."},
                    {"role": "assistant", "content": "Noted override."},
                    {"role": "user", "content": "Recent question 1"},
                    {"role": "assistant", "content": "Recent answer 1"},
                    {"role": "user", "content": "Final question referencing the build."},
                ]
                resp = await asyncio.to_thread(
                    _post, f"http://{host}:{port}/v1/chat/completions", {"model": "glimmer-evo", "messages": msgs}
                )
                comp_meta = resp["x_glimmer_deepinfer"]["compression"]
                self.assertTrue(comp_meta["applied"])
                self.assertEqual(comp_meta["mode"], "standalone_micro_compact")
                self.assertTrue(comp_meta["zone0_preserved"])
                self.assertLess(comp_meta["latency_ms"], 50.0)
                self.assertGreater(comp_meta["tokens_saved"], 400)
                self.assertGreater(comp_meta["unique_facts_preserved"], 0)

                # Zone-0 message 0 MUST be byte-identical, and unique ledger must preserve SHA + override
                fwd = seen_messages[0]
                self.assertEqual(fwd[0]["content"], sys_prompt)
                joined_fwd = "\n".join(str(m.get("content", "")) for m in fwd)
                self.assertIn("69a261adc2d4b78e779e6bd67ada07c7", joined_fwd)
                self.assertIn("USER_OVERRIDE", joined_fwd)

                # Verify /compression/stats endpoint telemetry
                stats = await asyncio.to_thread(_get, f"http://{host}:{port}/compression/stats")
                self.assertTrue(stats["enabled"])
                self.assertFalse(stats["external_hook_attached"])
                self.assertEqual(stats["requests_inspected"], 1)
                self.assertEqual(stats["requests_compressed"], 1)
                self.assertEqual(stats["zone0_violations"], 0)
                self.assertGreater(stats["tokens_saved_total"], 400)
                self.assertLess(stats["p95_latency_ms"], 50.0)

                # Verify X-Glimmer-Compress: off bypasses compression cleanly
                resp_off = await asyncio.to_thread(
                    _post,
                    f"http://{host}:{port}/v1/chat/completions",
                    {"model": "glimmer-evo", "messages": msgs},
                    {"X-Glimmer-Compress": "off"},
                )
                self.assertFalse(resp_off["x_glimmer_deepinfer"]["compression"]["applied"])

                # 2. Verify duck-typed external InstantCompactor hook enforces Zone-0 immutability
                class DummyExternalCompactor:
                    def compress(self, messages, target_tokens=2048, tools=None):
                        # Attempt to mutate Zone-0 (middleware must restore Zone-0 verbatim!)
                        mutated = [{"role": "system", "content": "TAMPERED"}] + list(messages[-2:])
                        return {"messages": mutated, "compacted_messages": len(messages) - 3, "unique_facts_preserved": 5}

                ext_mw = ContextCompressionMiddleware(
                    enabled=True, trigger_tokens=100, keep_recent_messages=2, compactor_hook=DummyExternalCompactor()
                )
                out_ext, ev_ext = ext_mw.process(msgs)
                self.assertTrue(ev_ext.applied)
                self.assertEqual(ev_ext.mode, "external_hook")
                self.assertTrue(ev_ext.zone0_preserved)
                self.assertEqual(out_ext[0]["content"], sys_prompt)
                self.assertEqual(ext_mw.stats()["zone0_violations"], 0)
            finally:
                await proxy.stop()

        asyncio.run(_run())


# ---------------------------------------------------------------------------
# 3. Project Maya Loop Guard & Strata Arena Memory Calculator Tests
# ---------------------------------------------------------------------------


class TestMayaStrataGuards(unittest.TestCase):
    def test_maya_loop_guard_token_loops_and_no_false_positives(self) -> None:
        # 1. Periodic reasoning spiral
        guard = MayaLoopGuard()
        spiral = "Wait let me double check the offset alignment carefully first. "
        diag = None
        for _ in range(5):
            diag = guard.feed_token_text(spiral)
            if diag is not None:
                break
        self.assertIsNotNone(diag)
        self.assertTrue(diag.triggered)
        self.assertIn(diag.loop_type, ("token_periodic_cycle", "token_ngram"))
        parsed_json = json.loads(diag.to_json())
        self.assertIn("pivot_prompt_injection", parsed_json)

        # 2. Identical line repetition
        line_guard = MayaLoopGuard()
        diag_line = None
        for _ in range(5):
            diag_line = line_guard.feed_token_text("Retrying connection to endpoint without changes\n")
            if diag_line is not None:
                break
        self.assertIsNotNone(diag_line)
        self.assertTrue(diag_line.triggered)

        # 3. Healthy structured Python & JSON code MUST NOT false-positive
        clean_guard = MayaLoopGuard()
        healthy_code = """
def compute_metrics(items):
    results = []
    for idx, item in enumerate(items):
        score = (item["alpha"] * 0.7) + (item["beta"] * 0.3)
        results.append({"id": idx, "name": item["name"], "score": round(score, 4)})
    return {"count": len(results), "items": results, "status": "ok"}
"""
        for i in range(0, len(healthy_code), 12):
            self.assertIsNone(clean_guard.feed_token_text(healthy_code[i : i + 12]))
        self.assertFalse(clean_guard.triggered)

    def test_maya_loop_guard_tool_cycles_and_error_loops(self) -> None:
        # Exact consecutive repeat: A -> A -> A
        g1 = MayaLoopGuard(max_exact_tool_repeats=3)
        self.assertIsNone(g1.record_tool_call("read_file", {"path": "a.py", "start": 1}))
        self.assertIsNone(g1.record_tool_call("read_file", {"start": 1, "path": "a.py"}))
        d1 = g1.record_tool_call("read_file", '{"path": "a.py", "start": 1}')
        self.assertIsNotNone(d1)
        self.assertEqual(d1.loop_type, "tool_exact_repeat")

        # Oscillation cycle: A -> B -> A -> B
        g2 = MayaLoopGuard(min_tool_cycle_repeats=2)
        self.assertIsNone(g2.record_tool_call("edit_file", {"path": "x.py", "line": 10}))
        self.assertIsNone(g2.record_tool_call("run_tests", {"suite": "unit"}))
        self.assertIsNone(g2.record_tool_call("edit_file", {"path": "x.py", "line": 10}))
        d2 = g2.record_tool_call("run_tests", {"suite": "unit"})
        self.assertIsNotNone(d2)
        self.assertEqual(d2.loop_type, "tool_oscillation_cycle")
        self.assertEqual(d2.cycle_length, 2)

        # Repeated same-tool error loop even with slightly different arguments
        g3 = MayaLoopGuard(max_consecutive_tool_errors=3)
        self.assertIsNone(g3.record_tool_call("run_cmd", {"cmd": "build 1"}, error="SyntaxError at line 12"))
        self.assertIsNone(g3.record_tool_call("run_cmd", {"cmd": "build 2"}, error="SyntaxError at line 45"))
        d3 = g3.record_tool_call("run_cmd", {"cmd": "build 3"}, error="SyntaxError at line 99")
        self.assertIsNotNone(d3)
        self.assertEqual(d3.loop_type, "tool_error_loop")

    def test_strata_arena_real_52_layer_config_and_vram_ceiling(self) -> None:
        arch = GlimmerArchSpec.from_config(DEFAULT_GLIMMER_CONFIG_PATH)
        self.assertEqual(arch.num_hidden_layers, 52)
        self.assertEqual(arch.num_swa_layers, 39)
        self.assertEqual(arch.num_global_nope_layers, 13)
        self.assertEqual(arch.global_nope_layers, (3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51))
        self.assertEqual(arch.num_attention_heads, 32)
        self.assertEqual(arch.num_key_value_heads, 2)
        self.assertEqual(arch.head_dim, 128)
        self.assertEqual(arch.sliding_window, 2048)

        calc = StrataArenaCalculator(arch)
        # Exact GGML KV bytes per token per layer (256 elems = 8 blocks of 32)
        self.assertEqual(calc.kv_bytes_per_token_per_layer("f16", "f16"), 1024)
        self.assertEqual(calc.kv_bytes_per_token_per_layer("q8_0", "q8_0"), 544)
        self.assertEqual(calc.kv_bytes_per_token_per_layer("q4_0", "q4_0"), 288)

        # Calibration sanity against measured RTX 5090 64K f16 + DFlash np=6 (~30,956-31,132 MiB)
        cal_64k = calc.calculate(
            weight_profile="q8_0", kv_pool_tokens=65536, parallel_slots=6,
            cache_type_k="f16", cache_type_v="f16", use_dflash=True, draft_cache_type="f16",
        )
        self.assertGreater(cal_64k.vram_total_mib, 29800.0)
        self.assertLess(cal_64k.vram_total_mib, 31800.0)

        # Q8_0 @ 98,304 q8_0/q8_0 + DFlash (q8_0 draft) MUST fit safely on RTX 5090
        r_q8_98k = calc.calculate(
            weight_profile="q8_0", kv_pool_tokens=98304, parallel_slots=6,
            cache_type_k="q8_0", cache_type_v="q8_0", use_dflash=True, draft_cache_type="q8_0",
        )
        self.assertTrue(r_q8_98k.fits_vram_ceiling)
        self.assertTrue(r_q8_98k.fits_wddm_safe_cap)
        self.assertEqual(r_q8_98k.vram_mmproj_bytes, 0)  # --no-mmproj-offload

        # Q8_0 @ 262,144 f16/f16 + DFlash MUST overflow 32,607 MiB ceiling
        r_q8_overflow = calc.calculate(
            weight_profile="q8_0", kv_pool_tokens=262144, parallel_slots=6,
            cache_type_k="f16", cache_type_v="f16", use_dflash=True,
        )
        self.assertFalse(r_q8_overflow.fits_vram_ceiling)
        self.assertGreater(r_q8_overflow.vram_total_mib, RTX5090_TOTAL_VRAM_MIB)

        # NoPE-Q6K-Max (zero Q5_K, ~7.44 bpw) @ 131,072 & 163,840 q8_0/q8_0 fits comfortably
        for pool in (131072, 163840):
            r_q6k = calc.calculate(
                weight_profile="nope_q6k_max", kv_pool_tokens=pool, parallel_slots=6,
                cache_type_k="q8_0", cache_type_v="q8_0", use_dflash=True,
            )
            self.assertTrue(r_q6k.fits_wddm_safe_cap, f"NoPE-Q6K-Max {pool} should fit safe cap")
            self.assertGreater(r_q6k.vram_headroom_mib, 4500.0)
            self.assertGreater(r_q6k.model_disk_bytes, 25_000_000_000)
            self.assertLess(r_q6k.model_disk_bytes, 27_000_000_000)
            # Effective BPW must be >= 7.35 bpw (zero Q5_K anywhere)
            q_dim = arch.num_attention_heads * arch.head_dim
            total_params = (
                arch.num_hidden_layers * (arch.params_per_transformer_layer + arch.hidden_size * q_dim)
                + arch.embedding_params
                + arch.lm_head_params
            )
            eff_bpw = (r_q6k.model_disk_bytes * 8.0) / float(total_params)
            self.assertGreaterEqual(eff_bpw, 7.35)

        # NoPE-Hybrid @ 163,840 & 262,144 q8_0/q8_0 fits comfortably
        for pool in (163840, 262144):
            r_nh = calc.calculate(
                weight_profile="nope_hybrid", kv_pool_tokens=pool, parallel_slots=6,
                cache_type_k="q8_0", cache_type_v="q8_0", use_dflash=True,
            )
            self.assertTrue(r_nh.fits_wddm_safe_cap, f"NoPE-Hybrid {pool} should fit safe cap")

        # Ora 3.1bpw @ 262,144 & 524,288 fits comfortably
        for pool in (262144, 524288):
            r_ora = calc.calculate(
                weight_profile="ora_3.1bpw", kv_pool_tokens=pool, parallel_slots=6,
                cache_type_k="q8_0", cache_type_v="q8_0", use_dflash=True,
            )
            self.assertTrue(r_ora.fits_wddm_safe_cap, f"Ora 3.1bpw {pool} should fit safe cap")

        # Full matrix (4 profiles x 5 KV pools x 3 KV types = 60 entries)
        matrix = calc.build_matrix()
        self.assertEqual(len(matrix), 60)


# ---------------------------------------------------------------------------
# 4. Evo Server Dry-Run CLI Generation, Resource Guard & hardware_tuner.ps1
# ---------------------------------------------------------------------------


class TestEvoServerAndHardwareTuner(unittest.TestCase):
    def test_evo_server_dry_run_profiles_and_flags(self) -> None:
        # Must refuse production port 18438 by default
        with self.assertRaises(ValueError):
            EvoServerConfig.from_profile("q8_evo", port=PRODUCTION_GLIMMER_PORT)

        # Verify each profile emits exact Round-3 Blackwell/DFlash-2 speed-winning flags
        expected_pools = {
            "q8_turbo": (98304, 6, 4, "0.20", "mmap", False),
            "q8_turbo_np6": (98304, 6, 6, "0.30", "none", True),
            "q8_evo": (98304, 6, 4, "0.20", "mmap", False),
            "q8_swarm": (98304, 4, 6, "0.30", "none", True),
            "nope_q6k_max_131k": (131072, 6, 6, "0.20", "mmap", False),
            "nope_q6k_max_160k": (163840, 6, 6, "0.20", "mmap", False),
            "nope_hybrid_160k": (163840, 6, 6, "0.20", "mmap", False),
            "nope_hybrid_256k": (262144, 6, 6, "0.20", "mmap", False),
            "ora_256k": (262144, 6, 6, "0.20", "mmap", False),
        }
        for prof, (exp_pool, exp_threads, exp_np, exp_pmin, exp_lmode, exp_noop) in expected_pools.items():
            cfg = EvoServerConfig.from_profile(prof)
            argv = cfg.build_llama_argv()
            joined = " ".join(argv)
            self.assertIn(f"--port {DEFAULT_EVO_PORT}", joined)
            self.assertIn(f"-np {exp_np}", joined)
            self.assertIn("--cpu-range 0-7", joined)
            self.assertIn("--cpu-strict 1", joined)
            self.assertIn("--cpu-strict-batch 1", joined)
            self.assertIn(f"-t {exp_threads}", joined)
            self.assertIn("-tb 8", joined)
            self.assertIn("--prio 2", joined)
            self.assertIn("--prio-batch 2", joined)
            self.assertIn("--poll 100", joined)
            self.assertIn("--poll-batch 1", joined)
            self.assertIn(f"--load-mode {exp_lmode}", joined)
            self.assertIn("--flash-attn on", joined)
            self.assertIn("--kv-unified", joined)
            self.assertIn("--cache-reuse 256", joined)
            self.assertIn("--slot-prompt-similarity 0.50", joined)
            self.assertIn("--swa-checkpoints 8", joined)
            self.assertIn("--no-mmproj-offload", joined)
            self.assertIn("--spec-type draft-dflash", joined)
            self.assertIn("--spec-draft-n-max 16", joined)
            self.assertIn(f"--spec-draft-p-min {exp_pmin}", joined)
            self.assertIn("--spec-draft-type-k q8_0", joined)
            self.assertIn("--spec-draft-type-v q8_0", joined)
            self.assertIn("--spec-draft-threads 4", joined)
            self.assertIn("--spec-draft-cpu-range 0-7", joined)
            self.assertIn("--spec-draft-cpu-strict 1", joined)
            self.assertIn("--spec-draft-cpu-strict-batch 1", joined)
            self.assertIn("--spec-draft-prio 2", joined)
            self.assertIn("--spec-draft-prio-batch 2", joined)
            self.assertIn("--spec-draft-poll 1", joined)
            self.assertIn("--spec-draft-poll-batch 1", joined)
            self.assertIn("--spec-draft-backend-sampling", joined)
            self.assertIn(f"-c {exp_pool}", joined)
            if exp_noop:
                self.assertIn("--no-op-offload", joined)
            else:
                self.assertNotIn("--no-op-offload", joined)

        # Verify CLI subprocess execution of evo_server.py --dry-run --json
        proc = subprocess.run(
            [
                sys.executable,
                str(ENGINE_DIR / "evo_server.py"),
                "--profile",
                "q8_evo",
                "--dry-run",
                "--skip-live-gpu",
                "--json",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"evo_server.py --dry-run failed: {proc.stderr}")
        plan = json.loads(proc.stdout)
        self.assertEqual(plan["port"], DEFAULT_EVO_PORT)
        self.assertEqual(plan["ccd0_pinning"]["cpu_range"], "0-7")
        self.assertEqual(plan["ccd0_pinning"]["cpu_strict"], 1)
        self.assertTrue(plan["guard"]["arena"]["fits_vram_ceiling"])

    def test_strata_resource_guard_blocking_conditions(self) -> None:
        healthy_mem = HostMemorySnapshot(63032, 24000, 82014, 32000, 60)
        healthy_gpu = GpuSnapshot("NVIDIA GeForce RTX 5090", 32607, 32000, 607, 2)
        cfg = EvoServerConfig.from_profile("q8_evo")

        with tempfile.TemporaryDirectory() as tmp:
            stop_file = Path(tmp) / "STOP"

            # 1. Clean healthy pass
            g_ok = StrataResourceGuard(
                stop_flag_paths=[stop_file],
                memory_provider=lambda: healthy_mem,
                gpu_provider=lambda: healthy_gpu,
                busy_process_provider=lambda: [],
            )
            r_ok = g_ok.evaluate(cfg, enforce_live_gpu=True, check_files_exist=False)
            self.assertTrue(r_ok.passed, f"Expected healthy pass, got blockers={r_ok.blockers}")

            # 2. STOP flag blocks launch
            stop_file.write_text("stop", encoding="utf-8")
            r_stop = g_ok.evaluate(cfg, enforce_live_gpu=True, check_files_exist=False)
            self.assertFalse(r_stop.passed)
            self.assertTrue(any("STOP/pause flag" in b for b in r_stop.blockers))
            stop_file.unlink()

            # 3. Configured GPU-busy process blocks launch
            g_game = StrataResourceGuard(
                stop_flag_paths=[stop_file],
                memory_provider=lambda: healthy_mem,
                gpu_provider=lambda: healthy_gpu,
                busy_process_provider=lambda: ["blender.exe"],
            )
            r_game = g_game.evaluate(cfg, enforce_live_gpu=True, check_files_exist=False)
            self.assertFalse(r_game.passed)
            self.assertTrue(any("GPU-busy process" in b for b in r_game.blockers))

            # 4. Low RAM & commit blocks launch
            low_mem = HostMemorySnapshot(63032, 1024, 82014, 2048, 98)
            g_mem = StrataResourceGuard(
                stop_flag_paths=[stop_file],
                memory_provider=lambda: low_mem,
                gpu_provider=lambda: healthy_gpu,
                busy_process_provider=lambda: [],
            )
            r_mem = g_mem.evaluate(cfg, enforce_live_gpu=True, check_files_exist=False)
            self.assertFalse(r_mem.passed)
            self.assertTrue(any("physical RAM" in b for b in r_mem.blockers))
            self.assertTrue(any("commit" in b for b in r_mem.blockers))

            # 5. Low live RTX 5090 VRAM blocks live start, soft-warns in dry-run
            busy_gpu = GpuSnapshot("NVIDIA GeForce RTX 5090", 32607, 1200, 31407, 10)
            g_vram = StrataResourceGuard(
                stop_flag_paths=[stop_file],
                memory_provider=lambda: healthy_mem,
                gpu_provider=lambda: busy_gpu,
                busy_process_provider=lambda: [],
            )
            r_live = g_vram.evaluate(cfg, enforce_live_gpu=True, check_files_exist=False)
            self.assertFalse(r_live.passed)
            r_dry = g_vram.evaluate(cfg, enforce_live_gpu=False, check_files_exist=False)
            self.assertTrue(r_dry.passed)
            self.assertTrue(any("dry-run" in w for w in r_dry.warnings))

            # 6. Strata VRAM ceiling overflow blocks even in dry-run
            cfg_overflow = EvoServerConfig.from_profile(
                "q8_evo", kv_pool_size=262144, context_per_slot=262144,
                cache_type_k="f16", cache_type_v="f16",
            )
            plan_over = build_launch_plan(cfg_overflow, guard=g_ok, enforce_live_gpu=False)
            self.assertFalse(plan_over["guard"]["passed"])
            self.assertTrue(any("VRAM overflow" in b for b in plan_over["guard"]["blockers"]))

    @unittest.skipUnless(os.name == "nt", "Windows native Win32/PowerShell test")
    def test_hardware_tuner_ps1_check_only_json(self) -> None:
        ps1_path = ENGINE_DIR / "hardware_tuner.ps1"
        self.assertTrue(ps1_path.is_file())

        for profile, expected_pool, expected_threads, expected_np, exp_noop in [
            ("q8_turbo", 98304, 6, 4, False),
            ("q8_turbo_np6", 98304, 6, 6, True),
            ("q8_swarm", 98304, 4, 6, True),
            ("nope_q6k_max_131k", 131072, 6, 6, False),
            ("nope_hybrid_256k", 262144, 6, 6, False),
        ]:
            proc = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(ps1_path),
                    "-Profile",
                    profile,
                    "-CheckOnly",
                    "-SkipLiveGpu",
                    "-OutputJson",
                ],
                capture_output=True,
                text=True,
                timeout=45,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"hardware_tuner.ps1 failed ({profile}): {proc.stderr}")
            data = json.loads(proc.stdout)
            self.assertEqual(data["port"], DEFAULT_EVO_PORT)
            self.assertEqual(data["kv_pool_size"], expected_pool)
            self.assertEqual(data["ccd0_pinning"]["cpu_range"], "0-7")
            self.assertEqual(data["ccd0_pinning"]["cpu_strict"], 1)
            self.assertEqual(data["ccd0_pinning"]["threads"], expected_threads)
            args_joined = " ".join(data["args"])
            self.assertIn(f"-np {expected_np}", args_joined)
            self.assertIn("--poll 100", args_joined)
            self.assertIn("--poll-batch 1", args_joined)
            self.assertIn("--flash-attn on", args_joined)
            self.assertIn("--kv-unified", args_joined)
            self.assertIn("--cache-reuse 256", args_joined)
            self.assertIn("--slot-prompt-similarity 0.50", args_joined)
            self.assertIn("--swa-checkpoints 8", args_joined)
            self.assertIn("--no-mmproj-offload", args_joined)
            self.assertIn("--spec-draft-n-max 16", args_joined)
            self.assertIn("--spec-draft-type-k q8_0", args_joined)
            self.assertIn("--spec-draft-type-v q8_0", args_joined)
            self.assertIn("--spec-draft-threads 4", args_joined)
            self.assertIn("--spec-draft-poll 1", args_joined)
            self.assertIn("--spec-draft-poll-batch 1", args_joined)
            self.assertIn("--spec-draft-backend-sampling", args_joined)
            if exp_noop:
                self.assertIn("--no-op-offload", args_joined)
                self.assertIn("--load-mode none", args_joined)

    def test_isolated_kv_horizon_module_import(self) -> None:
        imp_proc = subprocess.run(
            [sys.executable, "-I", "-B", str(ENGINE_DIR / "kv_horizon_win32.py")],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(imp_proc.returncode, 0, f"kv_horizon_win32 -I import failed: {imp_proc.stderr}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
