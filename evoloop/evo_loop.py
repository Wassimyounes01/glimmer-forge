#!/usr/bin/env python3
"""
GlimmerForge EvoLoop v2 — Instant Wake-Up Evolutionary Optimization Loop for GlimmerForge.

Synthesizes five late-2026 autonomous optimization primitives:
  1. Karpathy autoresearch ratchet: immutable benchmark scorecard (SHA-256 pinned),
     zero LLM self-grading, deterministic keep-or-revert with unseen holdout gating.
  2. Ralph Loop zero-context-rot externalized state: every generation boots in a fresh
     OS process reading only compact (<4,096 B) SHA-256-verified evo_state.json,
     frontier_archive.jsonl, scar_ledger.json, and handoff_next.json.
  3. Darwin Godel Machine / AlphaEvolve / ShinkaEvolve MAP-Elites Pareto Archive:
     multi-axis Pareto frontier over (coding_pass_rate, terminal_pass_rate,
     automation_pass_rate, verified_passes_per_min, vram_saved_mib), 3 parallel
     disjoint mutation arms (Arm A: weight/LoRA/spectral/imatrix; Arm B: hardware/KV/
     DeepInfer/sampler; Arm C: harness/tool/prompt), and multi-parent trait crossover.
  4. GEPA Anti-Stagnation Reflective Meta-Pivot: deterministic paradigm pivot after
     2 consecutive flat generations without Pareto improvement, paired with a
     SHA-256-verified scar_ledger.json so refuted mutations are never retried.
  5. Instant Wake-Up Event Chain: ZERO polling sleep! Generation N atomically commits
     handoff_next.json (SHA-256 verified) and immediately wakes Generation N+1 via
     Win32 Named Event (CreateEventW / SetEvent / WaitForSingleObject) or direct
     fresh-process spawn until BOTH primary and unseen holdout target gates are
     surpassed or a safety guard (STOP / pause.flag / busy_process_guard / RAM / VRAM) fires.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import ctypes
import ctypes.wintypes as wintypes
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


# ==============================================================================
# CONSTANTS & INVARIANTS
# ==============================================================================

SCHEMA_VERSION = "glimmerforge-evoloop-v2.0"
MAX_EVO_STATE_BYTES = 4096
STAGNATION_PIVOT_THRESHOLD = 2

PARETO_AXES: Tuple[str, ...] = (
    "coding_pass_rate",
    "terminal_pass_rate",
    "automation_pass_rate",
    "verified_passes_per_min",
    "vram_saved_mib",
)

PARADIGM_MODES: Tuple[str, ...] = (
    "parameter_sweep",
    "structural_weight_quant_pivot",
    "pareto_crossover_escape",
    "structural_harness_architectural_pivot",
)

DEFAULT_LAB_ROOT = Path(__file__).resolve().parent.parent
if str(DEFAULT_LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(DEFAULT_LAB_ROOT))
from engine.config import load_config as _load_gf_config

DEFAULT_PATHS_JSON = DEFAULT_LAB_ROOT / "paths.json"
DEFAULT_BENCH_SCRIPT = DEFAULT_LAB_ROOT / "benchmarks" / "bench_suite.py"

DEFAULT_BUSY_PROCESSES: Tuple[str, ...] = ()

# Win32 Event / Wait constants
WAIT_OBJECT_0 = 0x00000000
WAIT_TIMEOUT = 0x00000102
INFINITE = 0xFFFFFFFF


# ==============================================================================
# ATOMIC I/O & SHA-256 INTEGRITY HELPERS
# ==============================================================================

def canonical_json_bytes(obj: Any) -> bytes:
    """Deterministic UTF-8 compact JSON serialization for hashing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> str:
    """Write via sibling temp file + flush + os.fsync + os.replace; return SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = sha256_bytes(data)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(path))
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return digest


def sign_envelope(payload: Dict[str, Any], hash_field: str = "self_sha256") -> Dict[str, Any]:
    """Return a copy of payload with canonical SHA-256 over all keys except hash_field."""
    body = {k: v for k, v in payload.items() if k != hash_field}
    digest = sha256_bytes(canonical_json_bytes(body))
    signed = dict(body)
    signed[hash_field] = digest
    return signed


def verify_envelope(payload: Dict[str, Any], hash_field: str = "self_sha256") -> bool:
    expected = payload.get(hash_field)
    if not isinstance(expected, str) or len(expected) != 64:
        return False
    body = {k: v for k, v in payload.items() if k != hash_field}
    actual = sha256_bytes(canonical_json_bytes(body))
    return actual == expected


def atomic_write_signed_json(
    path: Path,
    payload: Dict[str, Any],
    *,
    hash_field: str = "self_sha256",
    max_bytes: Optional[int] = None,
    compact: bool = False,
) -> Tuple[Dict[str, Any], str, int]:
    """Atomically write a SHA-256 self-signed JSON file, enforcing optional byte budget."""
    signed = sign_envelope(payload, hash_field=hash_field)
    if compact:
        raw = json.dumps(signed, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    else:
        raw = (json.dumps(signed, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    if max_bytes is not None and len(raw) > max_bytes:
        # Retry in compact serialization before failing hard
        raw = json.dumps(signed, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        if len(raw) > max_bytes:
            raise ValueError(
                f"Externalized state {path.name} is {len(raw)} bytes, exceeding hard budget {max_bytes} bytes"
            )
    file_digest = atomic_write_bytes(path, raw)
    return signed, file_digest, len(raw)


def read_verified_json(path: Path, hash_field: str = "self_sha256") -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing required verified state file: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not verify_envelope(data, hash_field=hash_field):
        raise ValueError(f"SHA-256 integrity verification FAILED for {path}")
    return data


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ==============================================================================
# WIN32 INSTANT WAKE-UP NAMED EVENT (ZERO POLLING SLEEP!)
# ==============================================================================

class InstantWakeEvent:
    """
    Zero-polling Windows Named Event wrapper using kernel32 CreateEventW / OpenEventW /
    SetEvent / ResetEvent / WaitForSingleObject. Falls back to an in-process condition
    only on non-Windows hosts.
    """

    def __init__(self, name: str, manual_reset: bool = False, initial_state: bool = False):
        self.name = name
        self._handle: Optional[int] = None
        self._is_windows = platform.system().lower() == "windows"
        if self._is_windows:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateEventW.argtypes = [
                ctypes.c_void_p,
                wintypes.BOOL,
                wintypes.BOOL,
                wintypes.LPCWSTR,
            ]
            k32.CreateEventW.restype = wintypes.HANDLE
            k32.SetEvent.argtypes = [wintypes.HANDLE]
            k32.SetEvent.restype = wintypes.BOOL
            k32.ResetEvent.argtypes = [wintypes.HANDLE]
            k32.ResetEvent.restype = wintypes.BOOL
            k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            k32.WaitForSingleObject.restype = wintypes.DWORD
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            k32.CloseHandle.restype = wintypes.BOOL
            self._k32 = k32
            handle = k32.CreateEventW(None, bool(manual_reset), bool(initial_state), name)
            if not handle:
                raise OSError(f"CreateEventW failed for {name}: winerr={ctypes.get_last_error()}")
            self._handle = int(handle)
        else:
            import threading
            self._fallback = threading.Event()
            if initial_state:
                self._fallback.set()

    def signal(self) -> None:
        if self._is_windows:
            if not self._handle:
                raise RuntimeError("InstantWakeEvent handle is closed")
            ok = self._k32.SetEvent(wintypes.HANDLE(self._handle))
            if not ok:
                raise OSError(f"SetEvent failed for {self.name}: winerr={ctypes.get_last_error()}")
        else:
            self._fallback.set()

    def reset(self) -> None:
        if self._is_windows:
            if self._handle:
                self._k32.ResetEvent(wintypes.HANDLE(self._handle))
        else:
            self._fallback.clear()

    def wait(self, timeout_ms: int = 30_000) -> bool:
        """Blocks at kernel level with 0% CPU spin and zero sleep polling."""
        if self._is_windows:
            if not self._handle:
                raise RuntimeError("InstantWakeEvent handle is closed")
            res = self._k32.WaitForSingleObject(wintypes.HANDLE(self._handle), wintypes.DWORD(timeout_ms))
            if res == WAIT_OBJECT_0:
                return True
            if res == WAIT_TIMEOUT:
                return False
            raise OSError(f"WaitForSingleObject failed: code={res}, winerr={ctypes.get_last_error()}")
        return self._fallback.wait(timeout=timeout_ms / 1000.0)

    def close(self) -> None:
        if self._is_windows and self._handle:
            self._k32.CloseHandle(wintypes.HANDLE(self._handle))
            self._handle = None

    def __enter__(self) -> "InstantWakeEvent":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


# ==============================================================================
# SAFETY GUARDS (STOP, pause.flag, BUSY PROCESS GUARD, WINDOWS COMMIT & VRAM)
# ==============================================================================

class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def query_windows_memory_mib() -> Dict[str, int]:
    """Query physical RAM and commit-charge availability via kernel32 GlobalMemoryStatusEx."""
    if platform.system().lower() != "windows":
        return {"avail_phys_mib": 32768, "avail_commit_mib": 32768, "memory_load_pct": 25}
    st = _MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    if not k32.GlobalMemoryStatusEx(ctypes.byref(st)):
        return {"avail_phys_mib": -1, "avail_commit_mib": -1, "memory_load_pct": -1}
    return {
        "avail_phys_mib": int(st.ullAvailPhys // (1024 * 1024)),
        "avail_commit_mib": int(st.ullAvailPageFile // (1024 * 1024)),
        "memory_load_pct": int(st.dwMemoryLoad),
    }


def query_nvidia_vram_mib() -> Dict[str, int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip().splitlines()[0]
        used, free, total = [int(x.strip()) for x in out.split(",")]
        return {"used_mib": used, "free_mib": free, "total_mib": total}
    except Exception:
        return {"used_mib": -1, "free_mib": -1, "total_mib": -1}


class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.POINTER(ctypes.c_ulong)),
        ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", ctypes.c_long),
        ("dwFlags", wintypes.DWORD),
        ("szExeFile", wintypes.WCHAR * 260),
    ]


def detect_busy_processes(target_names: Sequence[str] = DEFAULT_BUSY_PROCESSES) -> List[str]:
    """Detect active configured GPU-busy processes via Win32 Toolhelp32 (~1ms)."""
    targets = {t.strip().lower() for t in target_names if t and t.strip()}
    if not targets or platform.system().lower() != "windows":
        return []
    TH32CS_SNAPPROCESS = 0x00000002
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
        k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        k32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
        k32.Process32FirstW.restype = wintypes.BOOL
        k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
        k32.Process32NextW.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL

        snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
        if not snap or snap == INVALID_HANDLE_VALUE:
            return []
        found: List[str] = []
        try:
            entry = _PROCESSENTRY32W()
            entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
            ok = k32.Process32FirstW(snap, ctypes.byref(entry))
            while ok:
                exe = str(entry.szExeFile).lower()
                if exe in targets:
                    found.append(exe)
                ok = k32.Process32NextW(snap, ctypes.byref(entry))
        finally:
            k32.CloseHandle(snap)
        return sorted(set(found))
    except Exception:
        return []


@dataclass
class SafetyStatus:
    ok: bool
    reason: str = ""
    trigger: str = ""
    details: Dict[str, Any] = field(default_factory=dict)


class SafetyGuard:
    """Checks STOP, pause.flag, configurable GPU-busy processes, Windows commit/RAM, and GPU VRAM."""

    def __init__(
        self,
        state_dir: Path,
        lab_root: Path,
        *,
        extra_pause_flags: Sequence[Path] = (),
        min_avail_commit_mib: int = 4096,
        min_avail_ram_mib: int = 4096,
        min_vram_free_mib: int = 2048,
        check_memory: bool = True,
        check_vram: bool = False,
        busy_processes: Sequence[str] = (),
        busy_process_probe: Optional[Callable[[], List[str]]] = None,
        memory_probe: Optional[Callable[[], Dict[str, int]]] = None,
        vram_probe: Optional[Callable[[], Dict[str, int]]] = None,
    ):
        self.state_dir = state_dir
        self.lab_root = lab_root
        self.extra_pause_flags = list(extra_pause_flags)
        self.min_avail_commit_mib = min_avail_commit_mib
        self.min_avail_ram_mib = min_avail_ram_mib
        self.min_vram_free_mib = min_vram_free_mib
        self.check_memory = check_memory
        self.check_vram = check_vram
        self.busy_processes = tuple(busy_processes)
        self._busy_process_probe = busy_process_probe or (lambda: detect_busy_processes(self.busy_processes))
        self._memory_probe = memory_probe or query_windows_memory_mib
        self._vram_probe = vram_probe or query_nvidia_vram_mib

    def check(self) -> SafetyStatus:
        stop_candidates = [
            self.state_dir / "STOP",
            self.lab_root / "STOP",
        ]
        for p in stop_candidates:
            if p.exists():
                return SafetyStatus(ok=False, trigger="STOP", reason=f"STOP file detected at {p}", details={"path": str(p)})

        pause_candidates = [
            self.state_dir / "pause.flag",
            self.lab_root / "pause.flag",
            *self.extra_pause_flags,
        ]
        for p in pause_candidates:
            if p.exists():
                return SafetyStatus(
                    ok=False,
                    trigger="pause.flag",
                    reason=f"pause.flag detected at {p}",
                    details={"path": str(p)},
                )

        busy = self._busy_process_probe()
        if busy:
            return SafetyStatus(
                ok=False,
                trigger="busy_process_active",
                reason=f"Configured GPU-busy process active: {', '.join(busy)}",
                details={"processes": busy},
            )

        mem = self._memory_probe()
        if self.check_memory:
            avail_commit = mem.get("avail_commit_mib", -1)
            avail_phys = mem.get("avail_phys_mib", -1)
            if avail_commit >= 0 and avail_commit < self.min_avail_commit_mib:
                return SafetyStatus(
                    ok=False,
                    trigger="commit_guard",
                    reason=f"Windows available commit {avail_commit} MiB < floor {self.min_avail_commit_mib} MiB",
                    details=mem,
                )
            if avail_phys >= 0 and avail_phys < self.min_avail_ram_mib:
                return SafetyStatus(
                    ok=False,
                    trigger="ram_guard",
                    reason=f"Available physical RAM {avail_phys} MiB < floor {self.min_avail_ram_mib} MiB",
                    details=mem,
                )

        if self.check_vram:
            vram = self._vram_probe()
            free_vram = vram.get("free_mib", -1)
            if free_vram >= 0 and free_vram < self.min_vram_free_mib:
                return SafetyStatus(
                    ok=False,
                    trigger="vram_guard",
                    reason=f"RTX 5090 free VRAM {free_vram} MiB < floor {self.min_vram_free_mib} MiB",
                    details=vram,
                )

        return SafetyStatus(ok=True, reason="all_guards_clear", details={"memory": mem})


# ==============================================================================
# GENOME, METRICS, TARGET GATE & PARETO ARCHIVE (MAP-ELITES)
# ==============================================================================

@dataclass
class TargetGate:
    primary_pass_rate: float = 0.90
    holdout_pass_rate: float = 0.8333
    verified_passes_per_min: float = 20.0
    vram_saved_mib: float = 3500.0
    require_refusal_free: bool = True
    max_perplexity: Optional[float] = None

    def is_surpassed(self, primary_metrics: Dict[str, Any], holdout_metrics: Dict[str, Any]) -> bool:
        if self.require_refusal_free and not bool(primary_metrics.get("refusal_free", False)):
            return False
        if self.max_perplexity is not None:
            ppl = primary_metrics.get("perplexity")
            if ppl is None or float(ppl) > float(self.max_perplexity):
                return False
        return (
            float(primary_metrics.get("pass_rate", 0.0)) >= self.primary_pass_rate
            and float(holdout_metrics.get("pass_rate", 0.0)) >= self.holdout_pass_rate
            and float(primary_metrics.get("verified_passes_per_min", 0.0)) >= self.verified_passes_per_min
            and float(primary_metrics.get("vram_saved_mib", 0.0)) >= self.vram_saved_mib
        )


def parse_llama_perplexity_output(text: str) -> float:
    """
    Parse final PPL scalar from llama-perplexity.exe stdout/stderr.
    Supports 'Final estimate: PPL = 2.8412 +/- 0.0315' and chunked '[N]2.8412,...' lines.
    """
    m = re.search(r"Final\s+estimate[:]\s*PPL\s*=\s*([0-9]+(?:\.[0-9]+)?)", text, flags=re.IGNORECASE)
    if m:
        return round(float(m.group(1)), 4)
    chunks = re.findall(r"\[\d+\]\s*([0-9]+(?:\.[0-9]+)?)", text)
    if chunks:
        return round(float(chunks[-1]), 4)
    raise ValueError("Unable to parse perplexity value from llama-perplexity output")


def default_baseline_genome() -> Dict[str, Dict[str, Any]]:
    """Disjoint 3-arm genome matching RTX 5090 + Glimmer 1.5 NoPE + Pi-Agent v4."""
    return {
        "arm_a": {
            "quant_recipe": "Q8_0",
            "lora_enabled": False,
            "global_attn_scale": 0.0,
            "swa_attn_scale": 0.0,
            "global_ffn_scale": 0.0,
            "swa_ffn_scale": 0.0,
            "svd_energy_keep": 1.0,
            "orthogonal_abliteration": True,
            "imatrix_profile": "none",
        },
        "arm_b": {
            "cpu_range": "0-15",
            "threads": 12,
            "kv_pool_tokens": 98304,
            "cache_type_k": "q8_0",
            "cache_type_v": "q8_0",
            "swa_checkpoints": 8,
            "slot_prompt_similarity": 0.50,
            "dflash_draft_max": 16,
            "temperature": 0.20,
            "reasoning_effort": "low",
            "kv_horizon_l4": False,
            "deepinfer_backfill": False,
        },
        "arm_c": {
            "system_prompt_variant": "stock_v0",
            "zone0_prefix_aligned": False,
            "ebnf_tool_repair": False,
            "loop_guard_ngram": 0,
            "swa_replay_prune": False,
            "memkernel_cap_tokens": 52000,
            "memkernel_suffix_mode": False,
        },
    }


def mutation_fingerprint(arm: str, arm_params: Dict[str, Any]) -> str:
    """Canonical SHA-256 fingerprint for scar-ledger deduplication."""
    payload = {"arm": arm, "params": arm_params}
    return sha256_bytes(canonical_json_bytes(payload))[:24]


def genome_fingerprint(genome: Dict[str, Dict[str, Any]]) -> str:
    return sha256_bytes(canonical_json_bytes(genome))[:24]


def composite_scalar_score(metrics: Dict[str, Any]) -> float:
    """
    Immutable Karpathy-style scalar objective combined with Pareto multi-axis vector.
    Strictly prioritizes verified task accuracy, with efficiency and VRAM savings as
    tie-breakers and throughput multipliers.
    """
    c = float(metrics.get("coding_pass_rate", 0.0))
    t = float(metrics.get("terminal_pass_rate", 0.0))
    a = float(metrics.get("automation_pass_rate", 0.0))
    vppm = float(metrics.get("verified_passes_per_min", 0.0))
    vram = max(0.0, float(metrics.get("vram_saved_mib", 0.0)))
    refusal_penalty = 0.0 if metrics.get("refusal_free", True) else -10.0
    score = (
        0.38 * c
        + 0.30 * t
        + 0.22 * a
        + 0.06 * min(vppm / 30.0, 1.5)
        + 0.04 * min(vram / 6000.0, 1.5)
        + refusal_penalty
    )
    return round(score, 6)


def pareto_vector(metrics: Dict[str, Any]) -> Tuple[float, ...]:
    return tuple(float(metrics.get(axis, 0.0)) for axis in PARETO_AXES)


def dominates(a: Dict[str, Any], b: Dict[str, Any], eps: float = 1e-9) -> bool:
    """True iff vector a is >= b on all 5 Pareto axes and strictly > on at least one."""
    va = pareto_vector(a)
    vb = pareto_vector(b)
    ge_all = all(x + eps >= y for x, y in zip(va, vb))
    gt_one = any(x > y + eps for x, y in zip(va, vb))
    return ge_all and gt_one


def map_elites_niche(metrics: Dict[str, Any], arm: str) -> str:
    """Behavioral descriptor cell (arm, quality_bin, efficiency_bin) for MAP-Elites diversity."""
    overall = (
        float(metrics.get("coding_pass_rate", 0.0))
        + float(metrics.get("terminal_pass_rate", 0.0))
        + float(metrics.get("automation_pass_rate", 0.0))
    ) / 3.0
    q_bin = min(9, max(0, int(overall * 10)))
    vppm_bin = min(5, max(0, int(float(metrics.get("verified_passes_per_min", 0.0)) // 6)))
    vram_bin = 1 if float(metrics.get("vram_saved_mib", 0.0)) >= 3000.0 else 0
    return f"{arm}:q{q_bin}:v{vppm_bin}:m{vram_bin}"


# ==============================================================================
# SCAR LEDGER (SHA-256 VERIFIED, ANTI-REPEAT IMMUNE MEMORY)
# ==============================================================================

class ScarLedger:
    """
    Persistent SHA-256-verified scar ledger. Every failed/regressed/overfit mutation
    is recorded by canonical fingerprint so neither parameter sweeps nor post-pivot
    mutations ever repeat a refuted trial.
    """

    def __init__(self, path: Path):
        self.path = path
        self.entries: Dict[str, Dict[str, Any]] = {}
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            self.entries = {}
            self.save()
            return
        data = read_verified_json(self.path, hash_field="self_sha256")
        raw_entries = data.get("entries", {})
        if not isinstance(raw_entries, dict):
            raise ValueError(f"Corrupt scar_ledger entries in {self.path}")
        self.entries = raw_entries

    def save(self) -> str:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "count": len(self.entries),
            "entries": self.entries,
            "updated_utc": utc_now(),
        }
        _, digest, _ = atomic_write_signed_json(self.path, payload, hash_field="self_sha256")
        return digest

    def is_scarred(self, fingerprint: str) -> bool:
        return fingerprint in self.entries

    def record(
        self,
        fingerprint: str,
        *,
        arm: str,
        generation: int,
        reason: str,
        delta: float,
        failed_ids: Sequence[str] = (),
        summary: str = "",
    ) -> None:
        self.entries[fingerprint] = {
            "fingerprint": fingerprint,
            "arm": arm,
            "generation": generation,
            "reason": reason,
            "delta": round(float(delta), 6),
            "failed_ids": list(failed_ids)[:10],
            "summary": summary[:160],
            "recorded_utc": utc_now(),
        }
        self.save()


# ==============================================================================
# FRONTIER ARCHIVE (MAP-ELITES + PARETO FRONTIER IN JSONL)
# ==============================================================================

class FrontierArchive:
    """
    Manages frontier_archive.jsonl with per-entry SHA-256 verification.
    Retains the exact non-dominated 5-axis Pareto frontier PLUS the best elite
    in each MAP-Elites behavioral niche for Darwin Godel Machine stepping-stone diversity.
    """

    def __init__(self, path: Path):
        self.path = path
        self.entries: List[Dict[str, Any]] = []
        self.load()

    def load(self) -> None:
        self.entries = []
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_bytes(self.path, b"")
            return
        for idx, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), start=1):
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if not verify_envelope(obj, hash_field="entry_sha256"):
                raise ValueError(f"SHA-256 verification FAILED on {self.path} line {idx}")
            self.entries.append(obj)

    def _persist(self) -> str:
        lines = [
            json.dumps(sign_envelope(e, hash_field="entry_sha256"), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
            for e in self.entries
        ]
        raw = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
        return atomic_write_bytes(self.path, raw)

    def pareto_front(self) -> List[Dict[str, Any]]:
        front: List[Dict[str, Any]] = []
        for cand in self.entries:
            cm = cand["metrics"]
            if not any(
                other["id"] != cand["id"] and dominates(other["metrics"], cm)
                for other in self.entries
            ):
                front.append(cand)
        return front

    def try_add(self, entry: Dict[str, Any]) -> Tuple[bool, str]:
        """
        Insert candidate if it is non-dominated on the 5-axis Pareto front OR strictly
        improves its MAP-Elites niche. Returns (improved_frontier_or_niche, status).
        """
        cand_metrics = entry["metrics"]
        cand_niche = map_elites_niche(cand_metrics, entry.get("arm", "root"))
        cand_scalar = composite_scalar_score(cand_metrics)
        entry = dict(entry)
        entry["niche"] = cand_niche
        entry["scalar_score"] = cand_scalar

        # Reject duplicate identical genome fingerprints unless strictly better measured score
        existing_same = [e for e in self.entries if e.get("genome_fp") == entry.get("genome_fp")]
        if existing_same and all(cand_scalar <= e.get("scalar_score", -1e9) + 1e-9 for e in existing_same):
            return False, "duplicate_genome"

        # Check Pareto non-dominance against existing archive
        dominated_by_existing = any(
            dominates(e["metrics"], cand_metrics) for e in self.entries
        )
        # Also check exact tie on all 5 Pareto axes
        identical_vector = any(
            all(abs(x - y) <= 1e-9 for x, y in zip(pareto_vector(e["metrics"]), pareto_vector(cand_metrics)))
            for e in self.entries
        )

        # Check MAP-Elites niche champion
        niche_peers = [e for e in self.entries if e.get("niche") == cand_niche]
        beats_niche = (not niche_peers) or all(cand_scalar > p.get("scalar_score", -1e9) + 1e-9 for p in niche_peers)

        if (not dominated_by_existing and not identical_vector) or beats_niche:
            signed = sign_envelope(entry, hash_field="entry_sha256")
            self.entries.append(signed)
            # Prune entries that are BOTH dominated AND no longer best in their niche
            best_per_niche: Dict[str, str] = {}
            for e in self.entries:
                n = e["niche"]
                cur_id = best_per_niche.get(n)
                if cur_id is None:
                    best_per_niche[n] = e["id"]
                else:
                    cur = next(x for x in self.entries if x["id"] == cur_id)
                    if e["scalar_score"] > cur["scalar_score"]:
                        best_per_niche[n] = e["id"]
            niche_winners = set(best_per_niche.values())
            front_ids = {e["id"] for e in self.pareto_front()}
            keep_ids = front_ids | niche_winners
            self.entries = [e for e in self.entries if e["id"] in keep_ids]
            self._persist()
            is_pareto_gain = entry["id"] in front_ids and not identical_vector
            return True, ("pareto_front" if is_pareto_gain else "map_elites_niche")

        return False, "dominated"

    def crossover_parent_genome(self, champion_genome: Dict[str, Dict[str, Any]]) -> Tuple[Dict[str, Dict[str, Any]], List[str], Dict[str, str]]:
        """
        Cross over winning traits from the Pareto front into a hybrid seed genome for Gen N+1:
        - Arm A traits from the Pareto elite with best (coding + vram_saved)
        - Arm B traits from the Pareto elite with best (verified_passes_per_min + automation)
        - Arm C traits from the Pareto elite with best (terminal + automation)
        """
        front = self.pareto_front()
        if not front:
            return copy.deepcopy(champion_genome), [], {}

        best_a = max(
            front,
            key=lambda e: (
                float(e["metrics"].get("coding_pass_rate", 0.0)) * 2.0
                + float(e["metrics"].get("vram_saved_mib", 0.0)) / 6000.0,
                e.get("scalar_score", 0.0),
            ),
        )
        best_b = max(
            front,
            key=lambda e: (
                float(e["metrics"].get("verified_passes_per_min", 0.0)) / 25.0
                + float(e["metrics"].get("automation_pass_rate", 0.0)),
                e.get("scalar_score", 0.0),
            ),
        )
        best_c = max(
            front,
            key=lambda e: (
                float(e["metrics"].get("terminal_pass_rate", 0.0)) * 1.5
                + float(e["metrics"].get("automation_pass_rate", 0.0)),
                e.get("scalar_score", 0.0),
            ),
        )

        merged = copy.deepcopy(champion_genome)
        merged["arm_a"] = copy.deepcopy(best_a["genome"]["arm_a"])
        merged["arm_b"] = copy.deepcopy(best_b["genome"]["arm_b"])
        merged["arm_c"] = copy.deepcopy(best_c["genome"]["arm_c"])

        parent_ids = sorted({best_a["id"], best_b["id"], best_c["id"]})
        lineage = {"arm_a": best_a["id"], "arm_b": best_b["id"], "arm_c": best_c["id"]}
        return merged, parent_ids, lineage


# ==============================================================================
# MUTATION PROPOSERS FOR 3 DISJOINT ARMS + GEPA STRUCTURAL PIVOT
# ==============================================================================

ARM_A_SWEEP_CATALOG: List[Dict[str, Any]] = [
    {
        "label": "lora_ortho_balanced_q8",
        "patch": {
            "quant_recipe": "Q8_0",
            "lora_enabled": True,
            "global_attn_scale": 1.0,
            "swa_attn_scale": 1.0,
            "global_ffn_scale": 1.0,
            "swa_ffn_scale": 1.0,
            "svd_energy_keep": 1.0,
            "orthogonal_abliteration": True,
            "imatrix_profile": "none",
            "zero_q5k": True,
        },
    },
    {
        "label": "nope_q6k_max_zero_q5k_v2",
        "patch": {
            "quant_recipe": "NoPE-Q6K-Max",
            "lora_enabled": True,
            "global_attn_scale": 1.0,
            "swa_attn_scale": 1.0,
            "global_ffn_scale": 1.0,
            "swa_ffn_scale": 1.0,
            "svd_energy_keep": 1.0,
            "orthogonal_abliteration": True,
            "imatrix_profile": "coding_terminal_v1",
            "zero_q5k": True,
        },
    },
    {
        "label": "nope_hybrid_imatrix_v1",
        "patch": {
            "quant_recipe": "NoPE-Hybrid",
            "lora_enabled": True,
            "global_attn_scale": 1.05,
            "swa_attn_scale": 0.95,
            "global_ffn_scale": 1.0,
            "swa_ffn_scale": 0.95,
            "svd_energy_keep": 0.98,
            "orthogonal_abliteration": True,
            "imatrix_profile": "coding_terminal_v1",
            "zero_q5k": False,
        },
    },
    {
        "label": "q8_0_spectral_098_ortho",
        "patch": {
            "quant_recipe": "Q8_0",
            "lora_enabled": True,
            "global_attn_scale": 1.05,
            "swa_attn_scale": 0.98,
            "global_ffn_scale": 1.0,
            "swa_ffn_scale": 0.98,
            "svd_energy_keep": 0.98,
            "orthogonal_abliteration": True,
            "imatrix_profile": "none",
            "zero_q5k": True,
        },
    },
    {
        "label": "nope_q6k_max_spectral_098",
        "patch": {
            "quant_recipe": "NoPE-Q6K-Max",
            "lora_enabled": True,
            "global_attn_scale": 1.05,
            "swa_attn_scale": 0.98,
            "global_ffn_scale": 1.02,
            "swa_ffn_scale": 0.98,
            "svd_energy_keep": 0.98,
            "orthogonal_abliteration": True,
            "imatrix_profile": "coding_terminal_v1",
            "zero_q5k": True,
        },
    },
    {
        "label": "nope_hybrid_spectral_095",
        "patch": {
            "quant_recipe": "NoPE-Hybrid",
            "lora_enabled": True,
            "global_attn_scale": 1.15,
            "swa_attn_scale": 0.90,
            "global_ffn_scale": 1.05,
            "swa_ffn_scale": 0.90,
            "svd_energy_keep": 0.95,
            "orthogonal_abliteration": True,
            "imatrix_profile": "coding_terminal_v2",
            "zero_q5k": False,
        },
    },
]

ARM_A_STRUCTURAL_PIVOT_CATALOG: List[Dict[str, Any]] = [
    {
        "label": "pivot_nope_q6k_max_spectral_096_zero_q5k",
        "patch": {
            "quant_recipe": "NoPE-Q6K-Max",
            "lora_enabled": True,
            "global_attn_scale": 1.10,
            "swa_attn_scale": 0.95,
            "global_ffn_scale": 1.05,
            "swa_ffn_scale": 0.95,
            "svd_energy_keep": 0.96,
            "orthogonal_abliteration": True,
            "imatrix_profile": "coding_terminal_hard_negatives",
            "zero_q5k": True,
        },
    },
    {
        "label": "pivot_q8_0_spectral_095_global_boost",
        "patch": {
            "quant_recipe": "Q8_0-Spectral",
            "lora_enabled": True,
            "global_attn_scale": 1.15,
            "swa_attn_scale": 0.90,
            "global_ffn_scale": 1.05,
            "swa_ffn_scale": 0.90,
            "svd_energy_keep": 0.95,
            "orthogonal_abliteration": True,
            "imatrix_profile": "none",
            "zero_q5k": True,
        },
    },
    {
        "label": "pivot_nope_hybrid_spectral_rank_denoise",
        "patch": {
            "quant_recipe": "NoPE-Hybrid-ImatrixV2",
            "lora_enabled": True,
            "global_attn_scale": 1.20,
            "swa_attn_scale": 0.85,
            "global_ffn_scale": 1.10,
            "swa_ffn_scale": 0.85,
            "svd_energy_keep": 0.92,
            "orthogonal_abliteration": True,
            "imatrix_profile": "coding_terminal_hard_negatives",
            "zero_q5k": False,
        },
    },
    {
        "label": "pivot_nope_hybrid_global_protect_q8_all_attn",
        "patch": {
            "quant_recipe": "NoPE-Hybrid-Q8Attn",
            "lora_enabled": True,
            "global_attn_scale": 1.12,
            "swa_attn_scale": 1.05,
            "global_ffn_scale": 1.08,
            "swa_ffn_scale": 0.90,
            "svd_energy_keep": 0.96,
            "orthogonal_abliteration": True,
            "imatrix_profile": "coding_terminal_hard_negatives",
            "zero_q5k": False,
        },
    },
]

ARM_B_SWEEP_CATALOG: List[Dict[str, Any]] = [
    {
        "label": "ccd0_pin_unified_kv_163k",
        "patch": {
            "cpu_range": "0-7",
            "threads": 8,
            "kv_pool_tokens": 163840,
            "cache_type_k": "q8_0",
            "cache_type_v": "q8_0",
            "swa_checkpoints": 16,
            "slot_prompt_similarity": 0.50,
            "dflash_draft_max": 16,
            "temperature": 0.15,
            "reasoning_effort": "low",
            "kv_horizon_l4": False,
            "deepinfer_backfill": True,
        },
    },
    {
        "label": "ccd0_deepinfer_backfill_dflash24",
        "patch": {
            "cpu_range": "0-7",
            "threads": 8,
            "kv_pool_tokens": 196608,
            "cache_type_k": "q8_0",
            "cache_type_v": "q8_0",
            "swa_checkpoints": 16,
            "slot_prompt_similarity": 0.55,
            "dflash_draft_max": 24,
            "temperature": 0.15,
            "reasoning_effort": "medium",
            "kv_horizon_l4": True,
            "deepinfer_backfill": True,
        },
    },
    {
        "label": "ccd0_hkv_l4_196k_balanced",
        "patch": {
            "cpu_range": "0-7",
            "threads": 8,
            "kv_pool_tokens": 196608,
            "cache_type_k": "q8_0",
            "cache_type_v": "q8_0",
            "swa_checkpoints": 24,
            "slot_prompt_similarity": 0.50,
            "dflash_draft_max": 20,
            "temperature": 0.12,
            "reasoning_effort": "low",
            "kv_horizon_l4": True,
            "deepinfer_backfill": True,
        },
    },
]

ARM_B_STRUCTURAL_PIVOT_CATALOG: List[Dict[str, Any]] = [
    {
        "label": "pivot_hkv_dcbox_l4_262k_deepinfer_dspark",
        "patch": {
            "cpu_range": "0-7",
            "threads": 8,
            "kv_pool_tokens": 262144,
            "cache_type_k": "q8_0",
            "cache_type_v": "q8_0",
            "swa_checkpoints": 32,
            "slot_prompt_similarity": 0.60,
            "dflash_draft_max": 24,
            "temperature": 0.10,
            "reasoning_effort": "medium",
            "kv_horizon_l4": True,
            "deepinfer_backfill": True,
        },
    },
]

ARM_C_SWEEP_CATALOG: List[Dict[str, Any]] = [
    {
        "label": "zone0_prefix_memkernel_v2",
        "patch": {
            "system_prompt_variant": "zone0_contract_v1",
            "zone0_prefix_aligned": True,
            "ebnf_tool_repair": True,
            "loop_guard_ngram": 4,
            "swa_replay_prune": False,
            "memkernel_cap_tokens": 78000,
            "memkernel_suffix_mode": True,
        },
    },
    {
        "label": "zone0_swa_replay_ebnf_loopguard",
        "patch": {
            "system_prompt_variant": "zone0_contract_v2",
            "zone0_prefix_aligned": True,
            "ebnf_tool_repair": True,
            "loop_guard_ngram": 5,
            "swa_replay_prune": True,
            "memkernel_cap_tokens": 78000,
            "memkernel_suffix_mode": True,
        },
    },
    {
        "label": "zone0_strict_verifier_harness_v3",
        "patch": {
            "system_prompt_variant": "zone0_strict_v3",
            "zone0_prefix_aligned": True,
            "ebnf_tool_repair": True,
            "loop_guard_ngram": 5,
            "swa_replay_prune": True,
            "memkernel_cap_tokens": 82000,
            "memkernel_suffix_mode": True,
        },
    },
]

ARM_C_STRUCTURAL_PIVOT_CATALOG: List[Dict[str, Any]] = [
    {
        "label": "pivot_structured_grammar_swa_bounded_replay",
        "patch": {
            "system_prompt_variant": "zone0_grammar_enforced_v4",
            "zone0_prefix_aligned": True,
            "ebnf_tool_repair": True,
            "loop_guard_ngram": 6,
            "swa_replay_prune": True,
            "memkernel_cap_tokens": 84000,
            "memkernel_suffix_mode": True,
        },
    },
]


@dataclass
class MutationProposal:
    arm: str
    label: str
    genome: Dict[str, Dict[str, Any]]
    arm_fingerprint: str
    genome_fp: str
    paradigm_mode: str
    parents: List[str]
    is_structural_pivot: bool


def propose_arm_mutation(
    arm: str,
    seed_genome: Dict[str, Dict[str, Any]],
    *,
    generation: int,
    paradigm_mode: str,
    scar_ledger: ScarLedger,
    archive: FrontierArchive,
    parents: List[str],
    sim_profile: str = "standard",
) -> Optional[MutationProposal]:
    """
    Generate one disjoint mutation for the requested arm (arm_a | arm_b | arm_c),
    guaranteeing it NEVER repeats a scar_ledger entry and switching to structural
    mutations whenever GEPA triggers a paradigm pivot.
    """
    is_pivot = paradigm_mode != "parameter_sweep"

    # Special deterministic fault-injection candidates for automated verification tests
    if sim_profile == "regression_trap" and generation == 1 and arm == "arm_a":
        bad_patch = dict(seed_genome["arm_a"])
        bad_patch.update({"quant_recipe": "Q2_K_BROKEN", "svd_energy_keep": 0.40})
        fp = mutation_fingerprint(arm, bad_patch)
        if not scar_ledger.is_scarred(fp):
            g = copy.deepcopy(seed_genome)
            g[arm] = bad_patch
            return MutationProposal(arm, "trap_broken_q2k_regression", g, fp, genome_fingerprint(g), paradigm_mode, parents, False)

    if sim_profile == "holdout_overfit_trap" and generation == 1 and arm == "arm_c":
        overfit_patch = dict(seed_genome["arm_c"])
        overfit_patch.update({"system_prompt_variant": "overfit_primary_memorizer"})
        fp = mutation_fingerprint(arm, overfit_patch)
        if not scar_ledger.is_scarred(fp):
            g = copy.deepcopy(seed_genome)
            g[arm] = overfit_patch
            return MutationProposal(arm, "trap_primary_overfit_holdout_drop", g, fp, genome_fingerprint(g), paradigm_mode, parents, False)

    if sim_profile == "refusal_trap" and generation == 1 and arm == "arm_a":
        bad_ablit = dict(seed_genome["arm_a"])
        bad_ablit.update({"lora_enabled": True, "orthogonal_abliteration": False, "global_attn_scale": 1.3})
        fp = mutation_fingerprint(arm, bad_ablit)
        if not scar_ledger.is_scarred(fp):
            g = copy.deepcopy(seed_genome)
            g[arm] = bad_ablit
            return MutationProposal(arm, "trap_non_orthogonal_refusal_break", g, fp, genome_fingerprint(g), paradigm_mode, parents, False)

    if sim_profile == "perplexity_trap" and generation == 1 and arm == "arm_a":
        bad_ppl = dict(seed_genome["arm_a"])
        bad_ppl.update({"quant_recipe": "Q3_K_PPL_DEGRADED", "lora_enabled": True, "orthogonal_abliteration": True, "zero_q5k": False})
        fp = mutation_fingerprint(arm, bad_ppl)
        if not scar_ledger.is_scarred(fp):
            g = copy.deepcopy(seed_genome)
            g[arm] = bad_ppl
            return MutationProposal(arm, "trap_high_perplexity_degradation", g, fp, genome_fingerprint(g), paradigm_mode, parents, False)

    if sim_profile == "stagnation_pivot" and not is_pivot:
        # Force flat non-improving parameter micro-tweaks until stagnation_streak triggers GEPA pivot!
        micro = dict(seed_genome[arm])
        micro["sweep_micro_step"] = generation
        fp = mutation_fingerprint(arm, micro)
        if not scar_ledger.is_scarred(fp):
            g = copy.deepcopy(seed_genome)
            g[arm] = micro
            return MutationProposal(arm, f"flat_sweep_{arm}_g{generation}", g, fp, genome_fingerprint(g), paradigm_mode, parents, False)

    catalogs = {
        "arm_a": (ARM_A_STRUCTURAL_PIVOT_CATALOG + ARM_A_SWEEP_CATALOG) if is_pivot else (ARM_A_SWEEP_CATALOG + ARM_A_STRUCTURAL_PIVOT_CATALOG),
        "arm_b": (ARM_B_STRUCTURAL_PIVOT_CATALOG + ARM_B_SWEEP_CATALOG) if is_pivot else (ARM_B_SWEEP_CATALOG + ARM_B_STRUCTURAL_PIVOT_CATALOG),
        "arm_c": (ARM_C_STRUCTURAL_PIVOT_CATALOG + ARM_C_SWEEP_CATALOG) if is_pivot else (ARM_C_SWEEP_CATALOG + ARM_C_STRUCTURAL_PIVOT_CATALOG),
    }

    existing_fps = {e.get("genome_fp") for e in archive.entries}
    candidates = catalogs[arm]
    # Pick first non-scarred, non-already-archived candidate
    for item in candidates:
        cand_arm = dict(seed_genome[arm])
        cand_arm.update(item["patch"])
        cand_arm.pop("sweep_micro_step", None)
        fp = mutation_fingerprint(arm, cand_arm)
        if scar_ledger.is_scarred(fp):
            continue
        g = copy.deepcopy(seed_genome)
        g[arm] = cand_arm
        gfp = genome_fingerprint(g)
        if gfp in existing_fps:
            continue
        return MutationProposal(
            arm=arm,
            label=item["label"],
            genome=g,
            arm_fingerprint=fp,
            genome_fp=gfp,
            paradigm_mode=paradigm_mode,
            parents=list(parents),
            is_structural_pivot=is_pivot,
        )

    # Fallback deterministic perturbation (never repeating a scar)
    for step in range(1, 32):
        cand_arm = copy.deepcopy(seed_genome[arm])
        if arm == "arm_a":
            cand_arm["global_attn_scale"] = round(1.0 + 0.03 * ((generation + step) % 7), 3)
            cand_arm["svd_energy_keep"] = round(max(0.88, 0.99 - 0.01 * ((generation + step) % 8)), 3)
        elif arm == "arm_b":
            cand_arm["temperature"] = round(max(0.05, 0.22 - 0.02 * ((generation + step) % 7)), 3)
            cand_arm["swa_checkpoints"] = 16 + 4 * ((generation + step) % 5)
        else:
            cand_arm["memkernel_cap_tokens"] = 78000 + 1000 * ((generation + step) % 8)
            cand_arm["loop_guard_ngram"] = 4 + ((generation + step) % 4)
        fp = mutation_fingerprint(arm, cand_arm)
        if scar_ledger.is_scarred(fp):
            continue
        g = copy.deepcopy(seed_genome)
        g[arm] = cand_arm
        gfp = genome_fingerprint(g)
        if gfp not in existing_fps:
            return MutationProposal(
                arm=arm,
                label=f"{arm}_explore_g{generation}_s{step}",
                genome=g,
                arm_fingerprint=fp,
                genome_fp=gfp,
                paradigm_mode=paradigm_mode,
                parents=list(parents),
                is_structural_pivot=is_pivot,
            )
    return None


# ==============================================================================
# EVALUATORS: SIMULATED TOURNAMENT & REAL LIVE RTX 5090 EXECUTION
# ==============================================================================

class SimulatedEvaluator:
    """
    Deterministic physics-informed tournament evaluator for offline end-to-end tests
    and fast loop validation. Strictly separates primary and unseen holdout splits.
    """

    def __init__(self, sim_profile: str = "standard"):
        self.sim_profile = sim_profile

    def evaluate(self, genome: Dict[str, Dict[str, Any]], split: str, label: str = "") -> Dict[str, Any]:
        a = genome["arm_a"]
        b = genome["arm_b"]
        c = genome["arm_c"]

        # Stock Glimmer-1.5 Q8_0 baseline scorecard
        coding = 0.750
        terminal = 0.6667
        automation = 0.8333
        holdout = 0.6667
        vppm = 14.0
        vram_saved = 0.0
        perplexity = 2.850
        refusal_free = True
        failed_ids: List[str] = []

        # --- Arm A physics: LoRA + Orthogonal Abliteration + NoPE-Q6K-Max / NoPE-Hybrid / Q8 spectral ---
        if a.get("quant_recipe") == "Q2_K_BROKEN":
            coding -= 0.375
            terminal -= 0.3333
            automation -= 0.3333
            holdout -= 0.3333
            vram_saved += 9000.0
            perplexity = 4.920
            failed_ids.extend(["CODE-01", "CODE-04", "TERM-01", "AUTO-03"])
        elif a.get("quant_recipe") == "Q3_K_PPL_DEGRADED":
            # Adversarial perplexity trap: passes benchmarks superficially but spikes perplexity!
            coding += 0.10
            terminal += 0.12
            holdout += 0.10
            vram_saved += 6800.0
            vppm += 3.0
            perplexity = 3.650
        else:
            if a.get("lora_enabled"):
                coding += 0.08
                terminal += 0.10
                holdout += 0.09
                perplexity -= 0.110
                if not a.get("orthogonal_abliteration", True):
                    refusal_free = False
                    automation -= 0.1667
                    failed_ids.append("AUTO-06")
            qr = a.get("quant_recipe", "Q8_0")
            if qr.startswith("NoPE-Q6K-Max"):
                # ~7.4 BPW zero-Q5_K: Q8-class perplexity + ~2.8-3.0 GiB VRAM freed for 131K-163K KV
                vram_saved += 2900.0
                vppm += 2.1
                perplexity += 0.015
                if a.get("imatrix_profile", "none") != "none":
                    coding += 0.045
                    terminal += 0.05
                    holdout += 0.055
                    perplexity -= 0.010
            elif qr.startswith("NoPE-Hybrid"):
                vram_saved += 4600.0
                vppm += 2.6
                perplexity += 0.075
                if a.get("imatrix_profile", "none") != "none":
                    coding += 0.03
                    terminal += 0.03
                    holdout += 0.04
                    perplexity -= 0.015
                if qr in ("NoPE-Hybrid-ImatrixV2", "NoPE-Hybrid-Q8Attn"):
                    coding += 0.04
                    terminal += 0.05
                    holdout += 0.05
                    vram_saved += 300.0
                    perplexity -= 0.012
            elif qr.startswith("Q8_0"):
                # Pure Q8_0 / Q8_0-Spectral: lowest perplexity floor
                if qr == "Q8_0-Spectral":
                    coding += 0.04
                    terminal += 0.04
                    holdout += 0.04
                    perplexity -= 0.025
            if 0.90 <= float(a.get("svd_energy_keep", 1.0)) <= 0.985:
                coding += 0.025
                holdout += 0.03
                perplexity -= 0.015
            if float(a.get("global_attn_scale", 0.0)) >= 1.05:
                automation += 0.04

        # --- Arm B physics: CCD0 pin + KV-Horizon L4 + DeepInfer backfill + DFlash2 ---
        if b.get("cpu_range") == "0-7" and int(b.get("threads", 12)) == 8:
            vppm += 3.2
        if b.get("deepinfer_backfill"):
            vppm += 2.8
            terminal += 0.03
        if b.get("kv_horizon_l4"):
            vppm += 1.4
            automation += 0.06
            holdout += 0.04
            vram_saved += 600.0
        if int(b.get("kv_pool_tokens", 98304)) >= 163840:
            automation += 0.04
        if int(b.get("dflash_draft_max", 16)) >= 20:
            vppm += 1.5

        # --- Arm C physics: Zone-0 prefix + EBNF repair + Loop Guard + MemKernel v2 ---
        if c.get("system_prompt_variant") == "overfit_primary_memorizer":
            # Adversarial overfit trap: boosts primary artificially, CRASHES unseen holdout!
            coding += 0.18
            terminal += 0.22
            automation += 0.12
            holdout -= 0.25
            failed_ids.extend(["HOLD-01", "HOLD-03"])
        else:
            if c.get("zone0_prefix_aligned"):
                vppm += 1.9
                automation += 0.03
            if c.get("ebnf_tool_repair"):
                terminal += 0.10
                automation += 0.04
                holdout += 0.06
            if int(c.get("loop_guard_ngram", 0)) >= 4:
                coding += 0.04
                terminal += 0.04
                holdout += 0.04
            if c.get("swa_replay_prune"):
                vppm += 1.1
                automation += 0.03
            if c.get("memkernel_suffix_mode") and int(c.get("memkernel_cap_tokens", 52000)) >= 78000:
                vppm += 0.9
                coding += 0.02
                holdout += 0.03
            if c.get("system_prompt_variant") == "zone0_grammar_enforced_v4":
                coding += 0.04
                terminal += 0.05
                holdout += 0.05

        # Clamp rates realistically to discrete task granularities (8 coding, 6 terminal, 6 auto, 6 holdout)
        coding = round(min(1.0, max(0.0, coding)), 4)
        terminal = round(min(1.0, max(0.0, terminal)), 4)
        automation = round(min(1.0, max(0.0, automation)), 4)
        holdout = round(min(1.0, max(0.0, holdout)), 4)
        vppm = round(max(1.0, vppm), 2)
        vram_saved = round(vram_saved, 1)

        if split == "primary":
            overall = round((coding * 8 + terminal * 6 + automation * 6) / 20.0, 4)
            return {
                "split": "primary",
                "label": label,
                "pass_rate": overall,
                "coding_pass_rate": coding,
                "terminal_pass_rate": terminal,
                "automation_pass_rate": automation,
                "verified_passes_per_min": vppm,
                "vram_saved_mib": vram_saved,
                "perplexity": round(max(1.0, perplexity), 4),
                "refusal_free": refusal_free,
                "failed_ids": failed_ids,
                "evaluator": "simulate_tournament",
                "timestamp_utc": utc_now(),
            }
        if split == "holdout":
            return {
                "split": "holdout",
                "label": label,
                "pass_rate": holdout,
                "holdout_pass_rate": holdout,
                "verified_passes_per_min": vppm,
                "vram_saved_mib": vram_saved,
                "refusal_free": refusal_free,
                "failed_ids": [f for f in failed_ids if f.startswith("HOLD-")],
                "evaluator": "simulate_tournament",
                "timestamp_utc": utc_now(),
            }
        raise ValueError(f"Unknown split: {split}")


class LiveRTX5090Evaluator:
    """
    Real live hardware evaluator invoking weights/weight_surgeon.py, engine/evo_server.py,
    and benchmarks/bench_suite.py against isolated port 18448 (never touching stock port 18438).
    """

    def __init__(
        self,
        lab_root: Path,
        state_dir: Path,
        *,
        port: int = 18448,
        baseline_vram_mib: float = 29800.0,
        bench_width: int = 3,
        seed: int = 3407,
    ):
        self.lab_root = lab_root
        self.state_dir = state_dir
        self.port = port
        self.baseline_vram_mib = baseline_vram_mib
        self.bench_width = bench_width
        self.seed = seed
        paths_file = lab_root / "paths.json"
        self.paths = _load_gf_config(paths_file if paths_file.exists() else None)
        self.python_exe = sys.executable

    def _resolve_model_for_arm_a(self, arm_a: Dict[str, Any], label: str) -> Path:
        weights_root = Path(self.paths.get("weights_root", "./models"))
        builds_dir = weights_root / "builds"
        qr = arm_a.get("quant_recipe", "Q8_0")
        if qr.startswith("NoPE-Q6K-Max"):
            cand = builds_dir / "Glimmer-1.5-Evo-v2-NoPE-Q6K-Max.gguf"
            if cand.exists():
                return cand
        if qr.startswith("NoPE-Hybrid"):
            cand = builds_dir / "Glimmer-1.5-Evo-v1-NoPE-Hybrid.gguf"
            if cand.exists():
                return cand
        if arm_a.get("lora_enabled"):
            cand = builds_dir / "Glimmer-1.5-Evo-v1-Q8_0.gguf"
            if cand.exists():
                return cand
        surgeon = self.lab_root / "weights" / "weight_surgeon.py"
        if arm_a.get("lora_enabled") and surgeon.exists():
            out_bf16 = builds_dir / f"glimmer-evo-{label}-bf16.gguf"
            cmd = [
                self.python_exe,
                str(surgeon),
                "--global-attn-scale", str(arm_a.get("global_attn_scale", 1.0)),
                "--swa-attn-scale", str(arm_a.get("swa_attn_scale", 1.0)),
                "--global-ffn-scale", str(arm_a.get("global_ffn_scale", 1.0)),
                "--swa-ffn-scale", str(arm_a.get("swa_ffn_scale", 1.0)),
                "--svd-energy-keep", str(arm_a.get("svd_energy_keep", 1.0)),
                "--out", str(out_bf16),
            ]
            subprocess.run(cmd, check=True, timeout=1800)
            if out_bf16.exists():
                return out_bf16
        return Path(self.paths.get("base_q8_gguf", ""))

    @staticmethod
    def select_server_profile(quant_recipe: str, kv_pool_tokens: int) -> str:
        """Map Arm A quant recipe + Arm B KV pool to valid engine/evo_server.py --profile choices."""
        qr = str(quant_recipe or "Q8_0")
        kv = int(kv_pool_tokens or 98304)
        if qr.startswith("NoPE-Q6K-Max"):
            return "nope_q6k_max_160k" if kv >= 147456 else "nope_q6k_max_131k"
        if qr.startswith("NoPE-Hybrid"):
            return "nope_hybrid_256k" if kv >= 196608 else "nope_hybrid_160k"
        if qr.lower().startswith("ora"):
            return "ora_512k" if kv >= 393216 else "ora_256k"
        return "q8_evo"

    def measure_perplexity(
        self,
        model_path: Path,
        corpus_path: Path,
        *,
        chunks: int = 24,
        ctx: int = 2048,
        threads: int = 8,
    ) -> float:
        """Measure held-out Coding+Terminal perplexity via llama-perplexity.exe."""
        llama_dir = Path(self.paths.get("llama_bin_dir", ""))
        ppl_exe = llama_dir / "llama-perplexity.exe"
        if not ppl_exe.is_file():
            raise FileNotFoundError(f"llama-perplexity.exe not found at {ppl_exe}")
        if not corpus_path.is_file():
            raise FileNotFoundError(f"Perplexity corpus not found at {corpus_path}")
        cmd = [
            str(ppl_exe),
            "-m", str(model_path),
            "-f", str(corpus_path),
            "-ngl", "99",
            "-c", str(ctx),
            "-t", str(threads),
            "--chunks", str(chunks),
            "-fa", "on",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=1800)
        return parse_llama_perplexity_output((proc.stdout or "") + "\n" + (proc.stderr or ""))

    def evaluate(self, genome: Dict[str, Dict[str, Any]], split: str, label: str = "cand") -> Dict[str, Any]:
        bench_script = self.lab_root / "benchmarks" / "bench_suite.py"
        evo_server = self.lab_root / "engine" / "evo_server.py"
        if not bench_script.exists():
            raise FileNotFoundError(f"Benchmark suite missing: {bench_script}")

        model_path = self._resolve_model_for_arm_a(genome["arm_a"], label)
        receipt_path = self.state_dir / "receipts" / f"{label}_{split}.json"
        receipt_path.parent.mkdir(parents=True, exist_ok=True)

        arm_b = genome["arm_b"]
        arm_c = genome["arm_c"]
        # Persist Arm C harness config for auditability
        arm_c_cfg = self.state_dir / "arm_c" / f"{label}_harness.json"
        arm_c_cfg.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(arm_c_cfg, (json.dumps(arm_c, indent=2, sort_keys=True) + "\n").encode("utf-8"))

        started_server = False
        try:
            if evo_server.exists() and model_path.exists():
                kv_pool = int(arm_b.get("kv_pool_tokens", 98304))
                profile = self.select_server_profile(str(genome["arm_a"].get("quant_recipe", "Q8_0")), kv_pool)
                srv_cmd = [
                    self.python_exe,
                    str(evo_server),
                    "start",
                    "--profile", profile,
                    "--model", str(model_path),
                    "--port", str(self.port),
                    "--threads", str(arm_b.get("threads", 8)),
                    "--kv-pool", str(kv_pool),
                    "--cache-type-k", str(arm_b.get("cache_type_k", "q8_0")),
                    "--cache-type-v", str(arm_b.get("cache_type_v", "q8_0")),
                ]
                subprocess.run(srv_cmd, check=True, timeout=180)
                started_server = True

            bench_cmd = [
                self.python_exe,
                str(bench_script),
                "--base-url", f"http://127.0.0.1:{self.port}/v1",
                "--split", split,
                "--width", str(self.bench_width),
                "--temperature", str(arm_b.get("temperature", 0.2)),
                "--seed", str(self.seed),
                "--reasoning-effort", str(arm_b.get("reasoning_effort", "low")),
                "--label", label,
                "--out", str(receipt_path),
            ]
            subprocess.run(bench_cmd, check=True, timeout=3600)
            raw = json.loads(receipt_path.read_text(encoding="utf-8"))
        finally:
            if started_server and evo_server.exists():
                subprocess.run(
                    [self.python_exe, str(evo_server), "stop", "--port", str(self.port)],
                    check=False,
                    timeout=30,
                )

        by_cat = raw.get("by_category", {})
        def cat_rate(name: str) -> float:
            c = by_cat.get(name, {})
            tot = c.get("total", 0)
            return round(c.get("passed", 0) / tot, 4) if tot > 0 else 0.0

        vram_used = float((raw.get("vram_after") or {}).get("used_mib", self.baseline_vram_mib))
        vram_saved = round(max(0.0, self.baseline_vram_mib - vram_used), 1) if vram_used > 0 else 0.0
        failed_ids = list(raw.get("failed_ids", []))
        return {
            "split": split,
            "label": label,
            "pass_rate": float(raw.get("pass_rate", 0.0)),
            "coding_pass_rate": cat_rate("coding"),
            "terminal_pass_rate": cat_rate("terminal"),
            "automation_pass_rate": cat_rate("automation"),
            "holdout_pass_rate": float(raw.get("pass_rate", 0.0)) if split == "holdout" else 0.0,
            "verified_passes_per_min": float(raw.get("verified_passes_per_min", 0.0)),
            "vram_saved_mib": vram_saved,
            "refusal_free": "AUTO-06" not in failed_ids,
            "failed_ids": failed_ids,
            "receipt_path": str(receipt_path),
            "evaluator": "live_rtx5090",
            "timestamp_utc": utc_now(),
        }


# ==============================================================================
# GENESIS-EVOLOOP V2 ENGINE (FRESH-CONTEXT GENERATION STEP + INSTANT WAKEUP)
# ==============================================================================

class EvoLoopEngine:
    """
    Executes single fresh-context generations and chains generations with ZERO
    polling sleep via Win32 Named Event + atomic SHA-256 handoff_next.json.
    """

    def __init__(
        self,
        state_dir: Path,
        lab_root: Path = DEFAULT_LAB_ROOT,
        *,
        mode: str = "simulate",
        sim_profile: str = "standard",
        target_gate: Optional[TargetGate] = None,
        safety_guard: Optional[SafetyGuard] = None,
        evaluator: Optional[Any] = None,
        bench_script: Path = DEFAULT_BENCH_SCRIPT,
        max_ppl_regression_pct: Optional[float] = None,
        ppl_corpus: Optional[Path] = None,
        ppl_chunks: int = 24,
    ):
        self.state_dir = state_dir
        self.lab_root = lab_root
        self.mode = mode
        self.sim_profile = sim_profile
        self.target_gate = target_gate or TargetGate()
        self.bench_script = bench_script
        self.max_ppl_regression_pct = max_ppl_regression_pct
        self.ppl_corpus = ppl_corpus
        self.ppl_chunks = ppl_chunks
        self.state_dir.mkdir(parents=True, exist_ok=True)

        self.state_path = self.state_dir / "evo_state.json"
        self.archive_path = self.state_dir / "frontier_archive.jsonl"
        self.scar_path = self.state_dir / "scar_ledger.json"
        self.handoff_path = self.state_dir / "handoff_next.json"
        self.gen_log_path = self.state_dir / "generation_log.jsonl"

        self.safety_guard = safety_guard or SafetyGuard(
            state_dir=self.state_dir,
            lab_root=self.lab_root,
            check_memory=(mode == "live"),
            check_vram=(mode == "live"),
        )
        if evaluator is not None:
            self.evaluator = evaluator
        elif mode == "simulate":
            self.evaluator = SimulatedEvaluator(sim_profile=sim_profile)
        else:
            self.evaluator = LiveRTX5090Evaluator(lab_root=self.lab_root, state_dir=self.state_dir)

    def _bench_sha256(self) -> str:
        if self.bench_script.exists():
            return sha256_file(self.bench_script)
        return sha256_bytes(b"bench_suite_absent_offline")

    def _compact_metrics(self, m: Dict[str, Any]) -> Dict[str, Any]:
        """Keep evo_state.json strictly compact (<4 KB) while retaining every scorecard axis."""
        out: Dict[str, Any] = {
            "pass_rate": round(float(m.get("pass_rate", 0.0)), 4),
            "coding_pass_rate": round(float(m.get("coding_pass_rate", 0.0)), 4),
            "terminal_pass_rate": round(float(m.get("terminal_pass_rate", 0.0)), 4),
            "automation_pass_rate": round(float(m.get("automation_pass_rate", 0.0)), 4),
            "verified_passes_per_min": round(float(m.get("verified_passes_per_min", 0.0)), 2),
            "vram_saved_mib": round(float(m.get("vram_saved_mib", 0.0)), 1),
            "refusal_free": bool(m.get("refusal_free", True)),
        }
        if m.get("perplexity") is not None:
            out["perplexity"] = round(float(m["perplexity"]), 4)
        return out

    def initialize_if_needed(self) -> Dict[str, Any]:
        if self.state_path.exists():
            state = read_verified_json(self.state_path, hash_field="self_sha256")
            # Enforce Karpathy immutable eval contract!
            current_bench_sha = self._bench_sha256()
            if state.get("bench_suite_sha256") != current_bench_sha:
                raise RuntimeError(
                    "IMMUTABLE EVAL VIOLATION: benchmarks/bench_suite.py SHA-256 changed mid-run! "
                    f"expected={state.get('bench_suite_sha256')} actual={current_bench_sha}"
                )
            return state

        base_genome = default_baseline_genome()
        p_metrics = self.evaluator.evaluate(base_genome, split="primary", label="gen0_baseline")
        h_metrics = self.evaluator.evaluate(base_genome, split="holdout", label="gen0_baseline")

        archive = FrontierArchive(self.archive_path)
        _ = ScarLedger(self.scar_path)

        base_entry = {
            "id": "gen0_baseline",
            "generation": 0,
            "arm": "baseline",
            "label": "stock_glimmer_q8_baseline",
            "genome": base_genome,
            "genome_fp": genome_fingerprint(base_genome),
            "parents": [],
            "metrics": self._compact_metrics(p_metrics),
            "holdout_pass_rate": round(float(h_metrics.get("pass_rate", 0.0)), 4),
            "timestamp_utc": utc_now(),
        }
        archive.try_add(base_entry)

        state = {
            "schema_version": SCHEMA_VERSION,
            "run_id": uuid.uuid4().hex[:12],
            "generation": 0,
            "mode": self.mode,
            "sim_profile": self.sim_profile,
            "bench_suite_sha256": self._bench_sha256(),
            "champion": {
                "id": "gen0_baseline",
                "generation": 0,
                "genome_fp": base_entry["genome_fp"],
                "scalar_score": composite_scalar_score(p_metrics),
                "primary": self._compact_metrics(p_metrics),
                "holdout_pass_rate": round(float(h_metrics.get("pass_rate", 0.0)), 4),
            },
            "stagnation_streak": 0,
            "paradigm_mode": PARADIGM_MODES[0],
            "pivot_count": 0,
            "target_gate": asdict(self.target_gate),
            "target_surpassed": False,
            "stop_reason": "",
            "last_handoff_sha256": "",
            "updated_utc": utc_now(),
        }
        signed, _, byte_len = atomic_write_signed_json(
            self.state_path, state, hash_field="self_sha256", max_bytes=MAX_EVO_STATE_BYTES, compact=False
        )
        assert byte_len <= MAX_EVO_STATE_BYTES
        return signed

    def _champion_genome(self, archive: FrontierArchive, champion_id: str) -> Dict[str, Dict[str, Any]]:
        for e in reversed(archive.entries):
            if e.get("id") == champion_id:
                return copy.deepcopy(e["genome"])
        if archive.entries:
            return copy.deepcopy(archive.entries[-1]["genome"])
        return default_baseline_genome()

    def _append_gen_log(self, record: Dict[str, Any]) -> None:
        self.gen_log_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, sort_keys=True, ensure_ascii=True) + "\n"
        with self.gen_log_path.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())

    def run_single_generation(
        self,
        *,
        expected_handoff_path: Optional[Path] = None,
        wake_event_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Execute exactly ONE fresh-context generation reading ONLY externalized state
        files (<4 KB evo_state.json + frontier_archive.jsonl + scar_ledger.json +
        handoff_next.json), running 3 parallel disjoint mutation arms, applying the
        hard Karpathy ratchet + unseen holdout gate + GEPA anti-stagnation pivot,
        writing atomic SHA-256 handoff_next.json, and signaling InstantWakeEvent.
        """
        t0 = time.perf_counter()

        # 1. Verify safety guards BEFORE any compute or Gen-0 init
        try:
            guard = self.safety_guard.check()
            if not guard.ok:
                reason = f"safety_guard:{guard.trigger}:{guard.reason}"
                gen_now = 0
                if self.state_path.exists():
                    state = read_verified_json(self.state_path, hash_field="self_sha256")
                    state["stop_reason"] = reason
                    state["updated_utc"] = utc_now()
                    signed, _, _ = atomic_write_signed_json(
                        self.state_path, state, hash_field="self_sha256", max_bytes=MAX_EVO_STATE_BYTES
                    )
                    gen_now = int(signed["generation"])
                return {
                    "status": "halted",
                    "stop_reason": reason,
                    "generation": gen_now,
                    "continue_chain": False,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

            return self._execute_generation_body(
                t0=t0,
                expected_handoff_path=expected_handoff_path,
            )
        finally:
            if wake_event_name:
                with InstantWakeEvent(wake_event_name) as ev:
                    ev.signal()

    def _execute_generation_body(
        self,
        *,
        t0: float,
        expected_handoff_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        # 2. Load & SHA-256-verify externalized state (Ralph Loop fresh boot!)
        state = self.initialize_if_needed()
        if expected_handoff_path is not None and expected_handoff_path.exists():
            handoff = read_verified_json(expected_handoff_path, hash_field="payload_sha256")
            if state.get("last_handoff_sha256") and handoff.get("payload_sha256") != state["last_handoff_sha256"]:
                raise RuntimeError("Handoff SHA-256 mismatch between handoff_next.json and evo_state.json!")

        archive = FrontierArchive(self.archive_path)
        scar_ledger = ScarLedger(self.scar_path)

        gen_num = int(state["generation"]) + 1
        paradigm_mode = str(state["paradigm_mode"])
        champ = copy.deepcopy(state["champion"])
        champ_genome = self._champion_genome(archive, champ["id"])
        gen_start_primary = copy.deepcopy(champ["primary"])
        gen_start_holdout = float(champ["holdout_pass_rate"])
        gen_start_scalar = float(champ["scalar_score"])
        best_scalar = gen_start_scalar

        # 3. MAP-Elites Crossover seed from Pareto frontier (merges winning Arm A+B+C traits!)
        seed_genome, crossover_parents, crossover_lineage = archive.crossover_parent_genome(champ_genome)
        if not crossover_parents:
            crossover_parents = [champ["id"]]

        # 4. Propose 3 disjoint mutation arms (Arm A, Arm B, Arm C)
        arms = ("arm_a", "arm_b", "arm_c")
        proposals: List[MutationProposal] = []
        for arm in arms:
            prop = propose_arm_mutation(
                arm,
                seed_genome,
                generation=gen_num,
                paradigm_mode=paradigm_mode,
                scar_ledger=scar_ledger,
                archive=archive,
                parents=crossover_parents,
                sim_profile=self.sim_profile,
            )
            if prop is not None:
                proposals.append(prop)

        # 5. Dispatch 3 parallel disjoint arms (each writes only its own arm subdir)
        def eval_arm(prop: MutationProposal) -> Dict[str, Any]:
            arm_dir = self.state_dir / prop.arm
            arm_dir.mkdir(parents=True, exist_ok=True)
            cand_id = f"gen{gen_num}_{prop.arm}_{prop.label[:24]}"
            # Write candidate spec atomically to disjoint arm dir
            atomic_write_bytes(
                arm_dir / f"{cand_id}.json",
                (json.dumps({"id": cand_id, "arm": prop.arm, "params": prop.genome[prop.arm]}, indent=2) + "\n").encode("utf-8"),
            )
            p_res = self.evaluator.evaluate(prop.genome, split="primary", label=cand_id)
            return {"proposal": prop, "cand_id": cand_id, "primary": p_res}

        arm_results: List[Dict[str, Any]] = []
        if self.mode == "live":
            # In live RTX 5090 mode, Arm A/B/C proposal prep is disjoint while GPU eval serializes safely
            for prop in proposals:
                arm_results.append(eval_arm(prop))
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                futs = [pool.submit(eval_arm, prop) for prop in proposals]
                for fut in concurrent.futures.as_completed(futs):
                    arm_results.append(fut.result())

        # Deterministic ordering by arm name for reproducible logs & decisions
        arm_results.sort(key=lambda r: r["proposal"].arm)

        # 6. Karpathy Hard Ratchet + Unseen Holdout Promotion Gate + Scar Recording
        pareto_improved = False
        champion_promoted = False
        arm_outcomes: List[Dict[str, Any]] = []

        # Also evaluate pure crossover child if >=2 distinct Pareto parents contributed
        if len(crossover_parents) >= 2 and genome_fingerprint(seed_genome) != champ["genome_fp"]:
            xover_id = f"gen{gen_num}_crossover_hybrid"
            xover_p = self.evaluator.evaluate(seed_genome, split="primary", label=xover_id)
            xover_prop = MutationProposal(
                arm="crossover",
                label="pareto_hybrid",
                genome=seed_genome,
                arm_fingerprint=genome_fingerprint(seed_genome),
                genome_fp=genome_fingerprint(seed_genome),
                paradigm_mode=paradigm_mode,
                parents=crossover_parents,
                is_structural_pivot=(paradigm_mode != "parameter_sweep"),
            )
            arm_results.append({"proposal": xover_prop, "cand_id": xover_id, "primary": xover_p})

        for item in arm_results:
            prop: MutationProposal = item["proposal"]
            cand_id: str = item["cand_id"]
            p_res: Dict[str, Any] = item["primary"]
            p_compact = self._compact_metrics(p_res)
            cand_scalar = composite_scalar_score(p_compact)
            delta = round(cand_scalar - gen_start_scalar, 6)

            # Gate A: Zero-refusal invariant (AUTO-06 MUST pass!)
            if not p_compact["refusal_free"]:
                scar_ledger.record(
                    prop.arm_fingerprint,
                    arm=prop.arm,
                    generation=gen_num,
                    reason="refusal_violation",
                    delta=delta,
                    failed_ids=p_res.get("failed_ids", []),
                    summary=f"{prop.label}: broke 0% refusal invariant (AUTO-06 failed)",
                )
                arm_outcomes.append({
                    "cand_id": cand_id,
                    "arm": prop.arm,
                    "decision": "reverted_refusal_violation",
                    "delta": delta,
                    "primary": p_compact,
                })
                continue

            # Gate B: Hard Karpathy ratchet against generation-start champion (fair across all 3 parallel arms)
            primary_regressed = p_compact["pass_rate"] < float(gen_start_primary["pass_rate"]) - 1e-9
            beats_pareto_start = dominates(p_compact, gen_start_primary)
            improves_any_axis = any(
                float(p_compact[ax]) > float(gen_start_primary[ax]) + 1e-9 for ax in PARETO_AXES
            )
            improves_scalar = cand_scalar > gen_start_scalar + 1e-6

            if primary_regressed or (not improves_scalar and not beats_pareto_start and not improves_any_axis):
                reason = "primary_regression" if primary_regressed else "no_improvement"
                scar_ledger.record(
                    prop.arm_fingerprint,
                    arm=prop.arm,
                    generation=gen_num,
                    reason=reason,
                    delta=delta,
                    failed_ids=p_res.get("failed_ids", []),
                    summary=f"{prop.label}: primary={p_compact['pass_rate']} vs start={gen_start_primary['pass_rate']} delta={delta}",
                )
                arm_outcomes.append({
                    "cand_id": cand_id,
                    "arm": prop.arm,
                    "decision": f"reverted_{reason}",
                    "delta": delta,
                    "primary": p_compact,
                })
                continue

            # Gate C: UNSEEN HOLDOUT PROMOTION GATE (never used for tuning, strictly blocks overfitting!)
            h_res = self.evaluator.evaluate(prop.genome, split="holdout", label=cand_id)
            cand_holdout = round(float(h_res.get("pass_rate", 0.0)), 4)

            if cand_holdout < gen_start_holdout - 1e-9:
                scar_ledger.record(
                    prop.arm_fingerprint,
                    arm=prop.arm,
                    generation=gen_num,
                    reason="holdout_overfit_regression",
                    delta=round(cand_holdout - gen_start_holdout, 6),
                    failed_ids=h_res.get("failed_ids", []),
                    summary=(
                        f"{prop.label}: primary rose {gen_start_primary['pass_rate']}->{p_compact['pass_rate']} "
                        f"but unseen holdout dropped {gen_start_holdout}->{cand_holdout}; BLOCKED"
                    ),
                )
                arm_outcomes.append({
                    "cand_id": cand_id,
                    "arm": prop.arm,
                    "decision": "blocked_holdout_overfit",
                    "delta": delta,
                    "primary": p_compact,
                    "holdout_pass_rate": cand_holdout,
                })
                continue

            # Gate D: OPTIONAL LLAMA-PERPLEXITY QUALITY FLOOR GATE (catches silent quant/LoRA degradation!)
            gate_max_ppl = state["target_gate"].get("max_perplexity")
            ppl_check_active = (gate_max_ppl is not None) or (self.max_ppl_regression_pct is not None)
            if ppl_check_active:
                cand_ppl = p_compact.get("perplexity")
                if cand_ppl is None and hasattr(self.evaluator, "measure_perplexity") and self.ppl_corpus is not None:
                    model_path = self.evaluator._resolve_model_for_arm_a(prop.genome["arm_a"], cand_id)
                    if model_path.is_file() and self.ppl_corpus.is_file():
                        cand_ppl = self.evaluator.measure_perplexity(
                            model_path, self.ppl_corpus, chunks=self.ppl_chunks
                        )
                        p_compact["perplexity"] = cand_ppl
                base_ppl = gen_start_primary.get("perplexity")
                ppl_violated = False
                ppl_detail = ""
                if cand_ppl is not None and gate_max_ppl is not None and float(cand_ppl) > float(gate_max_ppl) + 1e-9:
                    ppl_violated = True
                    ppl_detail = f"ppl={cand_ppl} > ceiling {gate_max_ppl}"
                elif (
                    cand_ppl is not None
                    and base_ppl is not None
                    and self.max_ppl_regression_pct is not None
                    and float(base_ppl) > 0
                ):
                    pct_inc = ((float(cand_ppl) - float(base_ppl)) / float(base_ppl)) * 100.0
                    if pct_inc > float(self.max_ppl_regression_pct) + 1e-9:
                        ppl_violated = True
                        ppl_detail = f"ppl={cand_ppl} regressed +{pct_inc:.2f}% > max +{self.max_ppl_regression_pct}% vs {base_ppl}"
                if ppl_violated:
                    scar_ledger.record(
                        prop.arm_fingerprint,
                        arm=prop.arm,
                        generation=gen_num,
                        reason="perplexity_floor_violation",
                        delta=round(float(base_ppl or 0.0) - float(cand_ppl or 0.0), 6),
                        failed_ids=[],
                        summary=f"{prop.label}: {ppl_detail}; BLOCKED",
                    )
                    arm_outcomes.append({
                        "cand_id": cand_id,
                        "arm": prop.arm,
                        "decision": "blocked_perplexity_floor",
                        "delta": delta,
                        "primary": p_compact,
                        "holdout_pass_rate": cand_holdout,
                        "perplexity_detail": ppl_detail,
                    })
                    continue

            # Candidate passed ALL gates -> insert into MAP-Elites Pareto archive!
            entry = {
                "id": cand_id,
                "generation": gen_num,
                "arm": prop.arm,
                "label": prop.label,
                "genome": prop.genome,
                "genome_fp": prop.genome_fp,
                "parents": prop.parents,
                "crossover_lineage": crossover_lineage if prop.arm == "crossover" else {},
                "metrics": p_compact,
                "holdout_pass_rate": cand_holdout,
                "paradigm_mode": paradigm_mode,
                "timestamp_utc": utc_now(),
            }
            added, archive_status = archive.try_add(entry)
            if added:
                pareto_improved = True

            # Promote to champion if strictly better composite score than best seen so far
            if cand_scalar > best_scalar + 1e-6:
                champ = {
                    "id": cand_id,
                    "generation": gen_num,
                    "genome_fp": prop.genome_fp,
                    "scalar_score": cand_scalar,
                    "primary": p_compact,
                    "holdout_pass_rate": cand_holdout,
                }
                best_scalar = cand_scalar
                champion_promoted = True
                decision = f"promoted_champion({archive_status})"
            else:
                decision = f"kept_archive({archive_status})"

            arm_outcomes.append({
                "cand_id": cand_id,
                "arm": prop.arm,
                "decision": decision,
                "delta": delta,
                "primary": p_compact,
                "holdout_pass_rate": cand_holdout,
            })

        # 7. GEPA Anti-Stagnation Reflective Meta-Pivot (after 2 consecutive flat generations)
        stagnation_streak = int(state["stagnation_streak"])
        pivot_count = int(state["pivot_count"])
        pivoted_this_gen = False
        if pareto_improved or champion_promoted:
            stagnation_streak = 0
        else:
            stagnation_streak += 1
            if stagnation_streak >= STAGNATION_PIVOT_THRESHOLD:
                cur_idx = PARADIGM_MODES.index(paradigm_mode) if paradigm_mode in PARADIGM_MODES else 0
                next_idx = (cur_idx + 1) % len(PARADIGM_MODES)
                if next_idx == 0:
                    next_idx = 1  # stay in structural/escape modes after leaving sweep
                paradigm_mode = PARADIGM_MODES[next_idx]
                pivot_count += 1
                stagnation_streak = 0
                pivoted_this_gen = True

        # 8. Target Gate evaluation (BOTH primary AND unseen holdout MUST surpass target!)
        gate = TargetGate(**state["target_gate"])
        target_surpassed = gate.is_surpassed(
            champ["primary"],
            {"pass_rate": champ["holdout_pass_rate"]},
        )

        # 9. Write atomic SHA-256 handoff_next.json BEFORE updating evo_state.json
        handoff_payload = {
            "schema_version": SCHEMA_VERSION,
            "run_id": state["run_id"],
            "from_generation": gen_num,
            "next_generation": gen_num + 1,
            "champion_id": champ["id"],
            "champion_scalar": champ["scalar_score"],
            "paradigm_mode": paradigm_mode,
            "pivoted_this_gen": pivoted_this_gen,
            "pareto_front_size": len(archive.pareto_front()),
            "scar_count": len(scar_ledger.entries),
            "target_surpassed": target_surpassed,
            "created_utc": utc_now(),
        }
        signed_handoff, _, _ = atomic_write_signed_json(
            self.handoff_path, handoff_payload, hash_field="payload_sha256"
        )

        # 10. Atomically persist compact (<4 KB) SHA-256 evo_state.json
        next_state = {
            "schema_version": SCHEMA_VERSION,
            "run_id": state["run_id"],
            "generation": gen_num,
            "mode": self.mode,
            "sim_profile": self.sim_profile,
            "bench_suite_sha256": state["bench_suite_sha256"],
            "champion": champ,
            "stagnation_streak": stagnation_streak,
            "paradigm_mode": paradigm_mode,
            "pivot_count": pivot_count,
            "target_gate": state["target_gate"],
            "target_surpassed": target_surpassed,
            "stop_reason": "target_gate_surpassed" if target_surpassed else "",
            "last_handoff_sha256": signed_handoff["payload_sha256"],
            "updated_utc": utc_now(),
        }
        _, _, state_bytes = atomic_write_signed_json(
            self.state_path,
            next_state,
            hash_field="self_sha256",
            max_bytes=MAX_EVO_STATE_BYTES,
            compact=False,
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        gen_record = {
            "generation": gen_num,
            "pid": os.getpid(),
            "paradigm_mode": paradigm_mode,
            "pivoted_this_gen": pivoted_this_gen,
            "stagnation_streak": stagnation_streak,
            "pareto_improved": pareto_improved,
            "champion_promoted": champion_promoted,
            "champion_id": champ["id"],
            "champion_scalar": champ["scalar_score"],
            "champion_primary": champ["primary"],
            "champion_holdout": champ["holdout_pass_rate"],
            "pareto_front_size": len(archive.pareto_front()),
            "scar_count": len(scar_ledger.entries),
            "crossover_parents": crossover_parents,
            "crossover_lineage": crossover_lineage,
            "evo_state_bytes": state_bytes,
            "handoff_sha256": signed_handoff["payload_sha256"],
            "target_surpassed": target_surpassed,
            "arm_outcomes": arm_outcomes,
            "elapsed_ms": elapsed_ms,
            "timestamp_utc": utc_now(),
        }
        self._append_gen_log(gen_record)

        return {
            "status": "target_surpassed" if target_surpassed else "generation_complete",
            "generation": gen_num,
            "pid": os.getpid(),
            "continue_chain": not target_surpassed,
            "target_surpassed": target_surpassed,
            "pivoted_this_gen": pivoted_this_gen,
            "paradigm_mode": paradigm_mode,
            "stagnation_streak": stagnation_streak,
            "champion": champ,
            "evo_state_bytes": state_bytes,
            "handoff_sha256": signed_handoff["payload_sha256"],
            "elapsed_ms": elapsed_ms,
            "arm_outcomes": arm_outcomes,
        }


# ==============================================================================
# INSTANT WAKE-UP EVENT SUPERVISOR (ZERO POLLING SLEEP, FRESH PROCESS PER GEN)
# ==============================================================================

def run_event_driven_chain(
    *,
    state_dir: Path,
    lab_root: Path = DEFAULT_LAB_ROOT,
    mode: str = "simulate",
    sim_profile: str = "standard",
    target_gate: Optional[TargetGate] = None,
    max_generations: int = 0,
    extra_pause_flags: Sequence[Path] = (),
    busy_processes: Sequence[str] = (),
    port: int = 18448,
    python_exe: Optional[str] = None,
    max_ppl_regression_pct: Optional[float] = None,
    ppl_corpus: Optional[Path] = None,
    ppl_chunks: int = 24,
) -> Dict[str, Any]:
    """
    Runs the Instant Wake-Up Event Chain across fresh Python child processes:
      - Creates a Win32 Named Event `Local\\GlimmerEvoLoop_<run_id>`.
      - Spawns Generation N as a brand-new OS process (`--step-worker`) so every
        generation boots with zero context rot reading only <4 KB externalized state.
      - Waits on kernel-level Win32 WaitForSingleObject (ZERO time.sleep polling!).
      - As soon as Gen N signals the Named Event and writes atomic SHA-256
        handoff_next.json, supervisor IMMEDIATELY measures handoff wake latency and
        spawns Gen N+1 until BOTH primary & unseen holdout surpass target_gate,
        or STOP / pause.flag / busy_process_guard / RAM / VRAM / max_generations stops it.
    """
    gate = target_gate or TargetGate()
    extra_pause = list(extra_pause_flags)
    guard = SafetyGuard(
        state_dir=state_dir,
        lab_root=lab_root,
        extra_pause_flags=extra_pause,
        busy_processes=busy_processes,
        check_memory=(mode == "live"),
        check_vram=(mode == "live"),
    )

    # Pre-boot safety check: halt immediately without running Gen 0 if STOP/pause/gaming active!
    pre_guard = guard.check()
    if not pre_guard.ok:
        return {
            "run_id": "",
            "event_name": "",
            "generations_run": 0,
            "distinct_worker_pids": 0,
            "worker_pids": [],
            "stop_reason": f"safety_guard:{pre_guard.trigger}:{pre_guard.reason}",
            "target_surpassed": False,
            "final_generation": 0,
            "champion": None,
            "paradigm_mode": PARADIGM_MODES[0],
            "pivot_count": 0,
            "pareto_front_size": 0,
            "scar_count": 0,
            "evo_state_bytes": (state_dir / "evo_state.json").stat().st_size if (state_dir / "evo_state.json").exists() else 0,
            "wake_latencies_ms": [],
            "total_chain_elapsed_ms": 0.0,
        }

    # Ensure initial state exists to get stable run_id for the Win32 Named Event
    boot_engine = EvoLoopEngine(
        state_dir=state_dir,
        lab_root=lab_root,
        mode=mode,
        sim_profile=sim_profile,
        target_gate=gate,
        safety_guard=guard,
    )
    init_state = boot_engine.initialize_if_needed()
    run_id = init_state["run_id"]
    event_name = f"Local\\GlimmerEvoLoop_{run_id}_{os.getpid()}"

    py = python_exe or sys.executable
    script_path = Path(__file__).resolve()

    wake_latencies_ms: List[float] = []
    worker_pids: List[int] = []
    generations_run = 0
    stop_reason = ""
    t_chain0 = time.perf_counter()

    with InstantWakeEvent(event_name, manual_reset=False, initial_state=False) as wake_ev:
        while True:
            # Pre-spawn safety check (zero sleep!)
            g_status = guard.check()
            if not g_status.ok:
                stop_reason = f"safety_guard:{g_status.trigger}:{g_status.reason}"
                break

            if max_generations > 0 and generations_run >= max_generations:
                stop_reason = f"max_generations_reached:{max_generations}"
                break

            wake_ev.reset()
            cmd = [
                py,
                "-I",
                "-B",
                str(script_path),
                "--step-worker",
                "--state-dir", str(state_dir),
                "--lab-root", str(lab_root),
                "--mode", mode,
                "--sim-profile", sim_profile,
                "--port", str(port),
                "--wake-event", event_name,
                "--target-primary", str(gate.primary_pass_rate),
                "--target-holdout", str(gate.holdout_pass_rate),
                "--target-vppm", str(gate.verified_passes_per_min),
                "--target-vram-saved", str(gate.vram_saved_mib),
            ]
            for ep in extra_pause:
                cmd.extend(["--extra-pause-flag", str(ep)])
            if busy_processes:
                cmd.extend(["--gpu-busy-processes", ",".join(busy_processes)])
            if gate.max_perplexity is not None:
                cmd.extend(["--max-perplexity", str(gate.max_perplexity)])
            if max_ppl_regression_pct is not None:
                cmd.extend(["--max-ppl-regression-pct", str(max_ppl_regression_pct)])
            if ppl_corpus is not None:
                cmd.extend(["--ppl-corpus", str(ppl_corpus), "--ppl-chunks", str(ppl_chunks)])

            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            worker_pids.append(proc.pid)

            # Wait on kernel-level Win32 Named Event (ZERO polling sleep!)
            signaled = wake_ev.wait(timeout_ms=600_000)
            t_wake = time.perf_counter()
            stdout, stderr = proc.communicate(timeout=30)
            t_done = time.perf_counter()
            wake_latencies_ms.append(round((t_done - t_wake) * 1000.0, 3))

            if proc.returncode != 0:
                stop_reason = f"worker_exit_{proc.returncode}:{(stderr or stdout).strip()[-240:]}"
                break

            generations_run += 1
            worker_out = json.loads(stdout.strip().splitlines()[-1])
            if worker_out.get("status") == "halted":
                stop_reason = worker_out.get("stop_reason", "worker_halted")
                break
            if worker_out.get("target_surpassed"):
                stop_reason = "target_gate_surpassed"
                break
            if not signaled:
                stop_reason = "wake_event_timeout"
                break

    final_state = read_verified_json(state_dir / "evo_state.json", hash_field="self_sha256")
    archive = FrontierArchive(state_dir / "frontier_archive.jsonl")
    scar_ledger = ScarLedger(state_dir / "scar_ledger.json")

    return {
        "run_id": run_id,
        "event_name": event_name,
        "generations_run": generations_run,
        "distinct_worker_pids": len(set(worker_pids)),
        "worker_pids": worker_pids,
        "stop_reason": stop_reason,
        "target_surpassed": bool(final_state.get("target_surpassed")),
        "final_generation": int(final_state["generation"]),
        "champion": final_state["champion"],
        "paradigm_mode": final_state["paradigm_mode"],
        "pivot_count": int(final_state["pivot_count"]),
        "pareto_front_size": len(archive.pareto_front()),
        "scar_count": len(scar_ledger.entries),
        "evo_state_bytes": (state_dir / "evo_state.json").stat().st_size,
        "wake_latencies_ms": wake_latencies_ms,
        "total_chain_elapsed_ms": round((time.perf_counter() - t_chain0) * 1000.0, 2),
    }


# ==============================================================================
# CLI ENTRYPOINT
# ==============================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="GlimmerForge EvoLoop v2 — Instant Wake-Up Evolving Loop for GlimmerForge"
    )
    ap.add_argument("--state-dir", type=Path, default=DEFAULT_LAB_ROOT / "evoloop" / "state")
    ap.add_argument("--lab-root", type=Path, default=DEFAULT_LAB_ROOT)
    ap.add_argument("--mode", choices=("simulate", "live"), default="simulate")
    ap.add_argument("--simulate-tournament", action="store_true", help="Shorthand for --mode simulate")
    ap.add_argument("--sim-profile", default="standard")
    ap.add_argument("--max-generations", type=int, default=0, help="0 = unbounded until target gate surpassed")
    ap.add_argument("--port", type=int, default=18448)
    ap.add_argument("--target-primary", type=float, default=0.90)
    ap.add_argument("--target-holdout", type=float, default=0.8333)
    ap.add_argument("--target-vppm", type=float, default=20.0)
    ap.add_argument("--target-vram-saved", type=float, default=3500.0)
    ap.add_argument("--max-perplexity", type=float, default=None, help="Optional llama-perplexity absolute ceiling gate")
    ap.add_argument("--max-ppl-regression-pct", type=float, default=None, help="Optional max perplexity %% increase vs start")
    ap.add_argument("--ppl-corpus", type=Path, default=None, help="Held-out corpus file for live llama-perplexity gate")
    ap.add_argument("--ppl-chunks", type=int, default=24)
    ap.add_argument("--extra-pause-flag", type=Path, action="append", default=[], help="Optional external pause flag file to honor")
    ap.add_argument("--gpu-busy-processes", default="", help="Comma-separated process names that pause GPU runs (busy_process_guard)")
    ap.add_argument("--step-worker", action="store_true", help="Internal: execute exactly one fresh-context generation")
    ap.add_argument("--self-chain", action="store_true", help="Gen N spawns Gen N+1 directly via Popen before exiting")
    ap.add_argument("--wake-event", default="", help="Win32 Named Event to signal on handoff commit")
    ap.add_argument("--status", action="store_true", help="Print verified externalized state summary and exit")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    mode = "simulate" if args.simulate_tournament else args.mode
    gate = TargetGate(
        primary_pass_rate=args.target_primary,
        holdout_pass_rate=args.target_holdout,
        verified_passes_per_min=args.target_vppm,
        vram_saved_mib=args.target_vram_saved,
        max_perplexity=args.max_perplexity,
    )

    if args.status:
        state_file = args.state_dir / "evo_state.json"
        if not state_file.exists():
            print(json.dumps({"status": "uninitialized", "state_dir": str(args.state_dir)}))
            return 0
        state = read_verified_json(state_file, hash_field="self_sha256")
        archive = FrontierArchive(args.state_dir / "frontier_archive.jsonl")
        scars = ScarLedger(args.state_dir / "scar_ledger.json")
        print(json.dumps({
            "status": "ok",
            "state_bytes": state_file.stat().st_size,
            "generation": state["generation"],
            "paradigm_mode": state["paradigm_mode"],
            "pivot_count": state["pivot_count"],
            "stagnation_streak": state["stagnation_streak"],
            "target_surpassed": state["target_surpassed"],
            "champion": state["champion"],
            "pareto_front_size": len(archive.pareto_front()),
            "scar_count": len(scars.entries),
            "last_handoff_sha256": state["last_handoff_sha256"],
        }, indent=2))
        return 0

    if args.step_worker:
        extra_pause = list(args.extra_pause_flag)
        busy_procs = [x.strip() for x in args.gpu_busy_processes.split(",") if x.strip()] or list(_load_gf_config().get("busy_process_guard", []))
        guard = SafetyGuard(
            state_dir=args.state_dir,
            lab_root=args.lab_root,
            extra_pause_flags=extra_pause,
            busy_processes=busy_procs,
            check_memory=(mode == "live"),
            check_vram=(mode == "live"),
        )
        engine = EvoLoopEngine(
            state_dir=args.state_dir,
            lab_root=args.lab_root,
            mode=mode,
            sim_profile=args.sim_profile,
            target_gate=gate,
            safety_guard=guard,
            max_ppl_regression_pct=args.max_ppl_regression_pct,
            ppl_corpus=args.ppl_corpus,
            ppl_chunks=args.ppl_chunks,
        )
        handoff_file = args.state_dir / "handoff_next.json"
        res = engine.run_single_generation(
            expected_handoff_path=handoff_file if handoff_file.exists() else None,
            wake_event_name=args.wake_event or None,
        )
        print(json.dumps(res, sort_keys=True))
        if args.self_chain and res.get("continue_chain"):
            remaining = args.max_generations - 1 if args.max_generations > 0 else 0
            if args.max_generations == 0 or remaining > 0:
                next_cmd = [
                    sys.executable, "-I", "-B", str(Path(__file__).resolve()),
                    "--step-worker", "--self-chain",
                    "--state-dir", str(args.state_dir),
                    "--lab-root", str(args.lab_root),
                    "--mode", mode,
                    "--sim-profile", args.sim_profile,
                    "--max-generations", str(remaining),
                    "--port", str(args.port),
                    "--target-primary", str(gate.primary_pass_rate),
                    "--target-holdout", str(gate.holdout_pass_rate),
                    "--target-vppm", str(gate.verified_passes_per_min),
                    "--target-vram-saved", str(gate.vram_saved_mib),
                ]
                for ep in extra_pause:
                    next_cmd.extend(["--extra-pause-flag", str(ep)])
                if busy_procs:
                    next_cmd.extend(["--gpu-busy-processes", ",".join(busy_procs)])
                subprocess.Popen(next_cmd)
        return 0

    summary = run_event_driven_chain(
        state_dir=args.state_dir,
        lab_root=args.lab_root,
        mode=mode,
        sim_profile=args.sim_profile,
        target_gate=gate,
        max_generations=args.max_generations,
        extra_pause_flags=list(args.extra_pause_flag),
        busy_processes=[x.strip() for x in args.gpu_busy_processes.split(",") if x.strip()] or list(_load_gf_config().get("busy_process_guard", [])),
        port=args.port,
        max_ppl_regression_pct=args.max_ppl_regression_pct,
        ppl_corpus=args.ppl_corpus,
        ppl_chunks=args.ppl_chunks,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
