"""
Hardware-Optimized Glimmer 1.5 Server Launcher (RTX 5090 + Ryzen 9 9950X3D).

Features:
  - Isolated evolution port (default 18448; guards against touching production port 18438).
  - Single-CCD CCD0 3D V-Cache pinning on AMD Ryzen 9 9950X3D:
      --cpu-range 0-7 --cpu-strict 1 --cpu-range-batch 0-7 --cpu-strict-batch 1
      -t 8 -tb 8 (or -t 4 -tb 8 for swarm profile) --prio 2 --poll 0
  - Glimmer 1.5 NoPE + SWA optimizations for llama.cpp b13468:
      --flash-attn on --kv-unified --cache-reuse 256 --slot-prompt-similarity 0.50
      --swa-checkpoints 16 --no-mmproj-offload
  - DFlash2 speculative decoding with q8_0 draft KV cache (--spec-draft-type-k/v q8_0).
  - Dynamic KV pool sizing (98304 for Q8_0, 163840-262144 for NoPE-Hybrid, 262144-524288 for Ora).
  - Strata-style pre-launch resource guard (Win32 GlobalMemoryStatusEx physical RAM &
    commit check, RTX 5090 free VRAM check, configurable busy_process_guard check, STOP/pause.flag check,
    and StrataArenaCalculator VRAM ceiling validation).
  - Full --dry-run / --check-only support for deterministic offline testing without touching GPU VRAM.

Dependencies: Python 3.12 stdlib + sibling maya_strata_guards.py only.
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# Ensure sibling imports work whether run as script or module
_ENGINE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _ENGINE_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engine.config import load_config as _load_gf_config
from engine.maya_strata_guards import (
    GlimmerArchSpec,
    RTX5090_TOTAL_VRAM_MIB,
    StrataArenaCalculator,
    StrataArenaReport,
)

LAB_ROOT = _ENGINE_DIR.parent
DEFAULT_PATHS_JSON = LAB_ROOT / "paths.json"
DEFAULT_EVO_PORT = 18448
PRODUCTION_GLIMMER_PORT = 18438

# ---------------------------------------------------------------------------
# Win32 GlobalMemoryStatusEx (Zero-psutil Physical RAM & Commit Telemetry)
# ---------------------------------------------------------------------------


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


@dataclass(frozen=True)
class HostMemorySnapshot:
    total_phys_mib: int
    avail_phys_mib: int
    total_commit_mib: int
    avail_commit_mib: int
    memory_load_pct: int


def get_windows_memory_snapshot() -> HostMemorySnapshot:
    """Query exact Windows physical RAM and commit-charge availability via kernel32."""
    if os.name != "nt":
        return HostMemorySnapshot(65536, 32768, 81920, 40960, 50)
    stat = _MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    ok = kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
    if not ok:
        raise ctypes.WinError(ctypes.get_last_error(), "GlobalMemoryStatusEx failed")
    mib = 1024 * 1024
    return HostMemorySnapshot(
        total_phys_mib=int(stat.ullTotalPhys // mib),
        avail_phys_mib=int(stat.ullAvailPhys // mib),
        total_commit_mib=int(stat.ullTotalPageFile // mib),
        avail_commit_mib=int(stat.ullAvailPageFile // mib),
        memory_load_pct=int(stat.dwMemoryLoad),
    )


@dataclass(frozen=True)
class GpuSnapshot:
    name: str
    total_mib: int
    free_mib: int
    used_mib: int
    utilization_pct: int


def query_rtx5090_snapshot() -> Optional[GpuSnapshot]:
    """Read-only nvidia-smi query (never initializes CUDA or allocates VRAM)."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 5:
            return None
        return GpuSnapshot(
            name=parts[0],
            total_mib=int(float(parts[1])),
            free_mib=int(float(parts[2])),
            used_mib=int(float(parts[3])),
            utilization_pct=int(float(parts[4])),
        )
    except Exception:
        return None


def detect_busy_processes(
    target_names: Sequence[str] = (),
) -> List[str]:
    """Detect active configured GPU-busy processes via Windows tasklist (zero external deps)."""
    targets_lower = {t.strip().lower() for t in target_names if t and t.strip()}
    if not targets_lower or os.name != "nt":
        return []
    found: List[str] = []
    try:
        proc = subprocess.run(
            ["tasklist", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return []
        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line or not line.startswith('"'):
                continue
            img = line.split('"', 2)[1].strip()
            if img.lower() in targets_lower:
                found.append(img)
    except Exception:
        return []
    return found


def load_lab_paths(paths_json: Path = DEFAULT_PATHS_JSON) -> Dict[str, Any]:
    return _load_gf_config(paths_json if paths_json.is_file() else None)


# ---------------------------------------------------------------------------
# Hardware & Workload Profile Presets
# ---------------------------------------------------------------------------

PROFILE_PRESETS: Dict[str, Dict[str, Any]] = {
    # Round-3 #1 Winner: C8_np4_vram_headroom_turbo (49/52 = 94.23%, 24.60/min, 127.02 tok/s med / 181.63 1-stream)
    "q8_turbo": {
        "weight_profile": "q8_0",
        "kv_pool_size": 98304,
        "context_per_slot": 98304,
        "parallel": 4,
        "threads": 6,
        "threads_batch": 8,
        "poll": 100,
        "poll_batch": 1,
        "swa_checkpoints": 8,
        "cache_type_k": "q8_0",
        "cache_type_v": "q8_0",
        "draft_cache_type": "q8_0",
        "draft_n_max": 16,
        "draft_p_min": 0.20,
        "draft_threads": 4,
        "draft_poll": 1,
        "draft_backend_sampling": True,
        "load_mode": "mmap",
        "no_op_offload": False,
        "use_draft": True,
        "spec_type": "draft-dflash",
    },
    # Round-3 Best 6-Slot Parity: C6_load_none_noopoffload_p030 (226.00 tok/s max, 248.89 w3 agg, 10.54s cold load)
    "q8_turbo_np6": {
        "weight_profile": "q8_0",
        "kv_pool_size": 98304,
        "context_per_slot": 98304,
        "parallel": 6,
        "threads": 6,
        "threads_batch": 8,
        "poll": 100,
        "poll_batch": 1,
        "swa_checkpoints": 8,
        "cache_type_k": "q8_0",
        "cache_type_v": "q8_0",
        "draft_cache_type": "q8_0",
        "draft_n_max": 16,
        "draft_p_min": 0.30,
        "draft_threads": 4,
        "draft_poll": 1,
        "draft_backend_sampling": True,
        "load_mode": "none",
        "no_op_offload": True,
        "use_draft": True,
        "spec_type": "draft-dflash",
    },
    "q8_evo": {
        "weight_profile": "q8_0",
        "kv_pool_size": 98304,
        "context_per_slot": 98304,
        "parallel": 4,
        "threads": 6,
        "threads_batch": 8,
        "poll": 100,
        "poll_batch": 1,
        "swa_checkpoints": 8,
        "cache_type_k": "q8_0",
        "cache_type_v": "q8_0",
        "draft_cache_type": "q8_0",
        "draft_n_max": 16,
        "draft_p_min": 0.20,
        "draft_threads": 4,
        "draft_poll": 1,
        "draft_backend_sampling": True,
        "load_mode": "mmap",
        "no_op_offload": False,
        "use_draft": True,
        "spec_type": "draft-dflash",
    },
    "q8_swarm": {
        "weight_profile": "q8_0",
        "kv_pool_size": 98304,
        "context_per_slot": 98304,
        "parallel": 6,
        "threads": 4,
        "threads_batch": 8,
        "poll": 100,
        "poll_batch": 1,
        "swa_checkpoints": 8,
        "cache_type_k": "q8_0",
        "cache_type_v": "q8_0",
        "draft_cache_type": "q8_0",
        "draft_n_max": 16,
        "draft_p_min": 0.30,
        "draft_threads": 4,
        "draft_poll": 1,
        "draft_backend_sampling": True,
        "load_mode": "none",
        "no_op_offload": True,
        "use_draft": True,
        "spec_type": "draft-dflash",
    },
    "nope_q6k_max_131k": {
        "weight_profile": "nope_q6k_max",
        "kv_pool_size": 131072,
        "context_per_slot": 131072,
        "parallel": 6,
        "threads": 6,
        "threads_batch": 8,
        "poll": 100,
        "poll_batch": 1,
        "swa_checkpoints": 8,
        "cache_type_k": "q8_0",
        "cache_type_v": "q8_0",
        "draft_cache_type": "q8_0",
        "draft_n_max": 16,
        "draft_p_min": 0.20,
        "draft_threads": 4,
        "draft_poll": 1,
        "draft_backend_sampling": True,
        "use_draft": True,
        "spec_type": "draft-dflash",
    },
    "nope_q6k_max_160k": {
        "weight_profile": "nope_q6k_max",
        "kv_pool_size": 163840,
        "context_per_slot": 163840,
        "parallel": 6,
        "threads": 6,
        "threads_batch": 8,
        "poll": 100,
        "poll_batch": 1,
        "swa_checkpoints": 8,
        "cache_type_k": "q8_0",
        "cache_type_v": "q8_0",
        "draft_cache_type": "q8_0",
        "draft_n_max": 16,
        "draft_p_min": 0.20,
        "draft_threads": 4,
        "draft_poll": 1,
        "draft_backend_sampling": True,
        "use_draft": True,
        "spec_type": "draft-dflash",
    },
    "nope_hybrid_160k": {
        "weight_profile": "nope_hybrid",
        "kv_pool_size": 163840,
        "context_per_slot": 163840,
        "parallel": 6,
        "threads": 6,
        "threads_batch": 8,
        "poll": 100,
        "poll_batch": 1,
        "swa_checkpoints": 8,
        "cache_type_k": "q8_0",
        "cache_type_v": "q8_0",
        "draft_cache_type": "q8_0",
        "draft_n_max": 16,
        "draft_p_min": 0.20,
        "draft_threads": 4,
        "draft_poll": 1,
        "draft_backend_sampling": True,
        "use_draft": True,
        "spec_type": "draft-dflash",
    },
    "nope_hybrid_256k": {
        "weight_profile": "nope_hybrid",
        "kv_pool_size": 262144,
        "context_per_slot": 262144,
        "parallel": 6,
        "threads": 6,
        "threads_batch": 8,
        "poll": 100,
        "poll_batch": 1,
        "swa_checkpoints": 8,
        "cache_type_k": "q8_0",
        "cache_type_v": "q8_0",
        "draft_cache_type": "q8_0",
        "draft_n_max": 16,
        "draft_p_min": 0.20,
        "draft_threads": 4,
        "draft_poll": 1,
        "draft_backend_sampling": True,
        "use_draft": True,
        "spec_type": "draft-dflash",
    },
    "ora_256k": {
        "weight_profile": "ora_3.1bpw",
        "kv_pool_size": 262144,
        "context_per_slot": 262144,
        "parallel": 6,
        "threads": 6,
        "threads_batch": 8,
        "poll": 100,
        "poll_batch": 1,
        "swa_checkpoints": 8,
        "cache_type_k": "q8_0",
        "cache_type_v": "q8_0",
        "draft_cache_type": "q8_0",
        "draft_n_max": 16,
        "draft_p_min": 0.20,
        "draft_threads": 4,
        "draft_poll": 1,
        "draft_backend_sampling": True,
        "use_draft": True,
        "spec_type": "draft-dflash",
    },
    "ora_512k": {
        "weight_profile": "ora_3.1bpw",
        "kv_pool_size": 524288,
        "context_per_slot": 262144,
        "parallel": 6,
        "threads": 6,
        "threads_batch": 8,
        "poll": 100,
        "poll_batch": 1,
        "swa_checkpoints": 8,
        "cache_type_k": "q8_0",
        "cache_type_v": "q8_0",
        "draft_cache_type": "q8_0",
        "draft_n_max": 16,
        "draft_p_min": 0.20,
        "draft_threads": 4,
        "draft_poll": 1,
        "draft_backend_sampling": True,
        "use_draft": True,
        "spec_type": "draft-dflash",
    },
}


@dataclass
class EvoServerConfig:
    """Validated hardware-tuned configuration for Glimmer 1.5 evo llama-server."""

    profile: str = "q8_evo"
    weight_profile: str = "q8_0"
    host: str = "127.0.0.1"
    port: int = DEFAULT_EVO_PORT
    allow_prod_port: bool = False

    # Paths (populated from paths.json by default)
    llama_server_exe: str = ""
    model_path: str = ""
    mmproj_path: str = ""
    dflash_path: str = ""
    chat_template_path: str = ""
    lora_path: str = ""
    override_tensor: str = ""

    # Ryzen 9 9950X3D single-CCD CCD0 3D V-Cache pinning (cores 0-7) + Round-3 turbo polling
    cpu_range: str = "0-7"
    cpu_strict: int = 1
    threads: int = 6
    threads_batch: int = 8
    prio: int = 2
    poll: int = 100
    poll_batch: int = 1

    # Context, KV & SWA tuning
    kv_pool_size: int = 98304
    context_per_slot: int = 98304
    parallel: int = 4
    gpu_layers: int = 99
    batch_size: int = 1024
    ubatch_size: int = 256
    flash_attn: str = "on"
    kv_unified: bool = True
    cache_type_k: str = "q8_0"
    cache_type_v: str = "q8_0"
    load_mode: str = "mmap"
    no_op_offload: bool = False
    cache_reuse: int = 256
    slot_prompt_similarity: float = 0.50
    swa_checkpoints: int = 8
    swa_full: bool = False
    cache_ram_mib: int = 6144
    cache_idle_slots: bool = True
    offload_mmproj: bool = False

    # DFlash2 speculative decoding with q8_0 draft KV cache + Round-3 turbo CCD0 draft flags
    use_draft: bool = True
    spec_type: str = "draft-dflash"  # draft-dflash | draft-dflash2 | draft-dspark
    draft_cache_type: str = "q8_0"
    draft_n_max: int = 16
    draft_p_min: float = 0.20
    draft_ubatch: int = 128
    draft_threads: int = 4
    draft_poll: int = 1
    draft_backend_sampling: bool = True

    # Reasoning & sampling defaults
    reasoning_effort: str = "low"
    reasoning_format: str = "deepseek"
    temp: float = 1.0
    top_p: float = 0.95
    top_k: int = 64
    min_p: float = 0.0
    alias: str = "glimmer-evo"
    sleep_idle_seconds: int = 1800

    # Resource guard thresholds
    min_avail_phys_ram_mib: int = 4096
    min_avail_commit_mib: int = 6144
    max_gpu_util_pct: int = 65

    @classmethod
    def _resolve_default_model_path(cls, profile: str, paths: Dict[str, str]) -> str:
        builds_dir = Path(paths.get("weights_root", "./models")) / "builds"
        preferred_by_profile = {
            "q8_turbo": "Glimmer-1.5-Evo-v1-Q8_0.gguf",
            "q8_turbo_np6": "Glimmer-1.5-Evo-v1-Q8_0.gguf",
            "q8_evo": "Glimmer-1.5-Evo-v1-Q8_0.gguf",
            "q8_swarm": "Glimmer-1.5-Evo-v1-Q8_0.gguf",
            "nope_q6k_max_131k": "Glimmer-1.5-Evo-v2-NoPE-Q6K-Max.gguf",
            "nope_q6k_max_160k": "Glimmer-1.5-Evo-v2-NoPE-Q6K-Max.gguf",
            "nope_hybrid_160k": "Glimmer-1.5-Evo-v1-NoPE-Hybrid.gguf",
            "nope_hybrid_256k": "Glimmer-1.5-Evo-v1-NoPE-Hybrid.gguf",
        }
        cand_name = preferred_by_profile.get(profile)
        if cand_name:
            cand = builds_dir / cand_name
            if cand.is_file():
                return str(cand)
        return paths["base_q8_gguf"]

    @classmethod
    def from_profile(
        cls,
        profile: str = "q8_evo",
        *,
        paths_json: Path = DEFAULT_PATHS_JSON,
        **overrides: Any,
    ) -> "EvoServerConfig":
        if profile not in PROFILE_PRESETS:
            raise ValueError(f"Unknown profile '{profile}'. Valid: {sorted(PROFILE_PRESETS)}")
        paths = load_lab_paths(paths_json)
        preset = dict(PROFILE_PRESETS[profile])
        llama_exe = str(Path(paths["llama_bin_dir"]) / ("llama-server.exe" if os.name == "nt" else "llama-server"))
        default_model = cls._resolve_default_model_path(profile, paths)
        cfg = cls(
            profile=profile,
            llama_server_exe=llama_exe,
            model_path=default_model,
            mmproj_path=paths["mmproj_gguf"],
            dflash_path=paths["dflash_gguf"],
            chat_template_path=paths["chat_template"],
            **preset,
        )
        for k, v in overrides.items():
            if v is not None:
                if not hasattr(cfg, k):
                    raise ValueError(f"Unknown EvoServerConfig field: {k}")
                setattr(cfg, k, v)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.port == PRODUCTION_GLIMMER_PORT and not self.allow_prod_port:
            raise ValueError(
                f"Refusing to bind production Glimmer port {PRODUCTION_GLIMMER_PORT}. "
                f"Use isolated port {DEFAULT_EVO_PORT} or pass allow_prod_port=True."
            )
        if self.kv_pool_size <= 0 or self.kv_pool_size % 256 != 0:
            raise ValueError(f"kv_pool_size ({self.kv_pool_size}) must be a positive multiple of 256.")
        if self.context_per_slot <= 0 or self.context_per_slot % 256 != 0:
            raise ValueError(f"context_per_slot ({self.context_per_slot}) must be a positive multiple of 256.")
        if self.context_per_slot > self.kv_pool_size:
            raise ValueError(
                f"context_per_slot ({self.context_per_slot}) cannot exceed kv_pool_size ({self.kv_pool_size})."
            )
        if self.ubatch_size > self.batch_size:
            raise ValueError(f"ubatch_size ({self.ubatch_size}) cannot exceed batch_size ({self.batch_size}).")
        if not (0.0 <= self.slot_prompt_similarity <= 1.0):
            raise ValueError(f"slot_prompt_similarity ({self.slot_prompt_similarity}) must be in [0.0, 1.0].")
        if self.spec_type not in ("none", "draft-dflash", "draft-dflash2", "draft-dspark", "draft-simple"):
            raise ValueError(f"Unsupported spec_type '{self.spec_type}'.")
        if self.threads < 1 or self.threads > 16:
            raise ValueError(f"threads ({self.threads}) must be in 1..16 for single-CCD pinning.")

    def build_llama_argv(self) -> List[str]:
        """Build exact verified llama-server.exe b13468 CLI argument vector."""
        self.validate()
        argv: List[str] = [
            self.llama_server_exe,
            "-m", self.model_path,
            "-a", self.alias,
            "--host", self.host,
            "--port", str(self.port),
            "--offline",
            "--no-ui",
            "--cors-origins", "localhost",
            "--no-cors-credentials",
            "--metrics",
            "--slots",
            "--jinja",
            "--chat-template-file", self.chat_template_path,
            "--reasoning-effort", self.reasoning_effort,
            "--reasoning-format", self.reasoning_format,
            "--temp", f"{self.temp:.2f}",
            "--top-p", f"{self.top_p:.2f}",
            "--top-k", str(self.top_k),
            "--min-p", f"{self.min_p:.2f}",
            # Context & GPU layers
            "-c", str(self.kv_pool_size),
            "-np", str(self.parallel),
            "-ngl", str(self.gpu_layers),
            "--fit", "off",
            "--flash-attn", self.flash_attn,
            "--cache-type-k", self.cache_type_k,
            "--cache-type-v", self.cache_type_v,
            "--load-mode", self.load_mode,
            "-b", str(self.batch_size),
            "-ub", str(self.ubatch_size),
            # Single-CCD CCD0 3D V-Cache pinning on Ryzen 9 9950X3D + Round-3 turbo polling
            "-t", str(self.threads),
            "-tb", str(self.threads_batch),
            "--cpu-range", self.cpu_range,
            "--cpu-strict", str(self.cpu_strict),
            "--cpu-range-batch", self.cpu_range,
            "--cpu-strict-batch", str(self.cpu_strict),
            "--prio", str(self.prio),
            "--prio-batch", str(self.prio),
            "--poll", str(self.poll),
            "--poll-batch", str(self.poll_batch),
            # Prefix reuse & SWA checkpoint optimization (Glimmer 13 NoPE + 39 SWA)
            "--cache-reuse", str(self.cache_reuse),
            "--slot-prompt-similarity", f"{self.slot_prompt_similarity:.2f}",
            "--swa-checkpoints", str(self.swa_checkpoints),
            "--cache-ram", str(self.cache_ram_mib),
            "--cache-idle-slots" if self.cache_idle_slots else "--no-cache-idle-slots",
            "--sleep-idle-seconds", str(self.sleep_idle_seconds),
            "--no-warmup",
            "--log-colors", "off",
            "--log-timestamps",
        ]

        if self.no_op_offload:
            argv.append("--no-op-offload")
        if self.kv_unified and self.parallel > 1:
            argv.append("--kv-unified")
        if self.kv_pool_size > self.context_per_slot and self.parallel > 1:
            argv.extend(["--kv-unified-per-slot", str(self.context_per_slot)])
        if self.swa_full:
            argv.append("--swa-full")

        if self.mmproj_path:
            argv.extend(["--mmproj", self.mmproj_path])
            if not self.offload_mmproj:
                argv.append("--no-mmproj-offload")

        if self.use_draft and self.dflash_path and self.spec_type != "none":
            argv.extend([
                "-md", self.dflash_path,
                "--spec-type", self.spec_type,
                "--spec-draft-type-k", self.draft_cache_type,
                "--spec-draft-type-v", self.draft_cache_type,
                "--spec-draft-n-max", str(self.draft_n_max),
                "--spec-draft-p-min", f"{self.draft_p_min:.2f}",
                "--spec-draft-n-ubatch", str(self.draft_ubatch),
                "-ngld", "99",
                "--spec-draft-threads", str(self.draft_threads),
                "--spec-draft-cpu-range", self.cpu_range,
                "--spec-draft-cpu-strict", str(self.cpu_strict),
                "--spec-draft-cpu-strict-batch", str(self.cpu_strict),
                "--spec-draft-prio", str(self.prio),
                "--spec-draft-prio-batch", str(self.prio),
                "--spec-draft-poll", str(self.draft_poll),
                "--spec-draft-poll-batch", str(self.draft_poll),
            ])
            if self.draft_backend_sampling:
                argv.append("--spec-draft-backend-sampling")

        if self.lora_path:
            argv.extend(["--lora", self.lora_path])
        if self.override_tensor:
            argv.extend(["--override-tensor", self.override_tensor])

        return argv


# ---------------------------------------------------------------------------
# Strata-Style Pre-Launch Resource Guard
# ---------------------------------------------------------------------------


@dataclass
class GuardCheckResult:
    passed: bool
    blockers: List[str]
    warnings: List[str]
    memory: HostMemorySnapshot
    gpu: Optional[GpuSnapshot]
    arena: StrataArenaReport
    stop_flags_checked: List[str]
    active_busy_processes: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "blockers": list(self.blockers),
            "warnings": list(self.warnings),
            "memory": asdict(self.memory),
            "gpu": asdict(self.gpu) if self.gpu is not None else None,
            "arena": self.arena.to_dict(),
            "stop_flags_checked": list(self.stop_flags_checked),
            "active_busy_processes": list(self.active_busy_processes),
        }


class StrataResourceGuard:
    """
    Pre-launch hardware & safety guard adopting Strata memory admission rules:
      1. STOP / pause.flag check (lab root, loop/, and optional external flag paths)
      2. Configurable GPU-busy process check (busy_process_guard)
      3. Windows physical RAM & available commit check (GlobalMemoryStatusEx)
      4. Strata Arena Calculator VRAM ceiling check (<= 32,607 MiB RTX 5090)
      5. Live RTX 5090 free VRAM & GPU utilization check (optional in dry-run)
    """

    def __init__(
        self,
        *,
        stop_flag_paths: Optional[Sequence[Path | str]] = None,
        memory_provider: Callable[[], HostMemorySnapshot] = get_windows_memory_snapshot,
        gpu_provider: Callable[[], Optional[GpuSnapshot]] = query_rtx5090_snapshot,
        busy_processes: Sequence[str] = (),
        busy_process_provider: Optional[Callable[[], List[str]]] = None,
        arena_calculator: Optional[StrataArenaCalculator] = None,
    ) -> None:
        self.stop_flag_paths: List[Path] = (
            [Path(p) for p in stop_flag_paths]
            if stop_flag_paths is not None
            else [
                LAB_ROOT / "STOP",
                LAB_ROOT / "pause.flag",
                LAB_ROOT / "evoloop" / "STOP",
                LAB_ROOT / "evoloop" / "pause.flag",
            ]
        )
        self.memory_provider = memory_provider
        self.gpu_provider = gpu_provider
        self.busy_processes = tuple(busy_processes)
        self.busy_process_provider = busy_process_provider or (lambda: detect_busy_processes(self.busy_processes))
        self.arena_calculator = arena_calculator or StrataArenaCalculator(GlimmerArchSpec.from_config())

    def evaluate(
        self,
        config: EvoServerConfig,
        *,
        enforce_live_gpu: bool = True,
        check_files_exist: bool = True,
    ) -> GuardCheckResult:
        blockers: List[str] = []
        warnings: List[str] = []

        # 1. STOP / pause.flag check
        checked_paths = [str(p) for p in self.stop_flag_paths]
        for flag_path in self.stop_flag_paths:
            if flag_path.exists():
                blockers.append(f"STOP/pause flag present: {flag_path}")

        # 2. Configurable GPU-busy process guard
        busy = self.busy_process_provider()
        if busy:
            blockers.append(f"Configured GPU-busy process active: {', '.join(busy)}")

        # 3. Host physical RAM & Windows available commit check
        mem = self.memory_provider()
        if mem.avail_phys_mib < config.min_avail_phys_ram_mib:
            blockers.append(
                f"Insufficient free physical RAM: {mem.avail_phys_mib} MiB < "
                f"{config.min_avail_phys_ram_mib} MiB required"
            )
        if mem.avail_commit_mib < config.min_avail_commit_mib:
            blockers.append(
                f"Insufficient Windows available commit: {mem.avail_commit_mib} MiB < "
                f"{config.min_avail_commit_mib} MiB required"
            )

        # 4. Strata exact VRAM/RAM arena calculation against 32,607 MiB RTX 5090 ceiling
        arena = self.arena_calculator.calculate(
            weight_profile=config.weight_profile,
            kv_pool_tokens=config.kv_pool_size,
            parallel_slots=config.parallel,
            cache_type_k=config.cache_type_k,
            cache_type_v=config.cache_type_v,
            batch_size=config.batch_size,
            ubatch_size=config.ubatch_size,
            use_dflash=config.use_draft,
            draft_cache_type=config.draft_cache_type,
            draft_ubatch=config.draft_ubatch,
            swa_full=config.swa_full,
            swa_checkpoints=config.swa_checkpoints,
            cache_ram_mib=config.cache_ram_mib,
            offload_mmproj=config.offload_mmproj,
        )
        if not arena.fits_vram_ceiling:
            blockers.append(
                f"Strata Arena VRAM overflow: estimated {arena.vram_total_mib:.1f} MiB "
                f"> RTX 5090 ceiling {arena.vram_ceiling_mib} MiB "
                f"(max safe KV={arena.max_safe_kv_pool_tokens})"
            )
        elif not arena.fits_wddm_safe_cap:
            warnings.append(
                f"Tight WDDM VRAM margin: estimated {arena.vram_total_mib:.1f} MiB > "
                f"safe cap {arena.wddm_safe_cap_mib} MiB (headroom={arena.vram_headroom_mib:.1f} MiB)"
            )

        # 5. Required binaries / model files check
        if check_files_exist:
            if not Path(config.llama_server_exe).is_file():
                blockers.append(f"Missing llama-server binary: {config.llama_server_exe}")
            if not Path(config.model_path).is_file():
                blockers.append(f"Missing model GGUF: {config.model_path}")
            if config.use_draft and config.dflash_path and not Path(config.dflash_path).is_file():
                blockers.append(f"Missing DFlash draft GGUF: {config.dflash_path}")
            if config.chat_template_path and not Path(config.chat_template_path).is_file():
                blockers.append(f"Missing chat template: {config.chat_template_path}")

        # 6. Live RTX 5090 VRAM & utilization check
        gpu = self.gpu_provider()
        required_free_vram = int(arena.vram_total_mib)
        if gpu is None:
            if enforce_live_gpu:
                blockers.append("Unable to query RTX 5090 via nvidia-smi")
            else:
                warnings.append("Live GPU telemetry unavailable (dry-run mode)")
        else:
            if gpu.free_mib < required_free_vram:
                msg = (
                    f"RTX 5090 free VRAM ({gpu.free_mib} MiB) < Strata required "
                    f"({required_free_vram} MiB for {config.profile})"
                )
                if enforce_live_gpu:
                    blockers.append(msg)
                else:
                    warnings.append(f"[dry-run soft check] {msg}")
            if gpu.utilization_pct > config.max_gpu_util_pct:
                msg = f"GPU utilization busy ({gpu.utilization_pct}% > {config.max_gpu_util_pct}%)"
                if enforce_live_gpu:
                    blockers.append(msg)
                else:
                    warnings.append(f"[dry-run soft check] {msg}")

        return GuardCheckResult(
            passed=len(blockers) == 0,
            blockers=blockers,
            warnings=warnings,
            memory=mem,
            gpu=gpu,
            arena=arena,
            stop_flags_checked=checked_paths,
            active_busy_processes=busy,
        )


# ---------------------------------------------------------------------------
# Lifecycle Controller (Start / Stop / Status / Dry-Run)
# ---------------------------------------------------------------------------


def _state_file(port: int) -> Path:
    return _ENGINE_DIR / f"evo_server_{port}.json"


def _is_port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex((host, port)) == 0


def build_launch_plan(
    config: EvoServerConfig,
    *,
    guard: Optional[StrataResourceGuard] = None,
    enforce_live_gpu: bool = False,
) -> Dict[str, Any]:
    """Generate complete deterministic dry-run launch plan (zero GPU mutation)."""
    g = guard or StrataResourceGuard()
    argv = config.build_llama_argv()
    guard_result = g.evaluate(config, enforce_live_gpu=enforce_live_gpu, check_files_exist=enforce_live_gpu)
    return {
        "mode": "dry_run" if not enforce_live_gpu else "check_only",
        "profile": config.profile,
        "port": config.port,
        "ccd0_pinning": {
            "cpu_range": config.cpu_range,
            "cpu_strict": config.cpu_strict,
            "threads": config.threads,
            "threads_batch": config.threads_batch,
            "prio": config.prio,
        },
        "argv": argv,
        "command_line": subprocess.list2cmdline(argv),
        "guard": guard_result.to_dict(),
    }


def start_server(config: EvoServerConfig, *, timeout_sec: int = 180) -> Dict[str, Any]:
    guard = StrataResourceGuard()
    check = guard.evaluate(config, enforce_live_gpu=True, check_files_exist=True)
    if not check.passed:
        raise RuntimeError("StrataResourceGuard blocked launch: " + "; ".join(check.blockers))
    if _is_port_open(config.host, config.port):
        raise RuntimeError(f"Port {config.port} is already occupied on {config.host}.")

    argv = config.build_llama_argv()
    logs_dir = _ENGINE_DIR / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_log = logs_dir / f"evo-{config.port}-{stamp}.out.log"
    err_log = logs_dir / f"evo-{config.port}-{stamp}.err.log"

    creationflags = (
        getattr(subprocess, "CREATE_NO_WINDOW", 0)
        | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        | getattr(subprocess, "DETACHED_PROCESS", 0)
    )
    with open(out_log, "wb") as fout, open(err_log, "wb") as ferr:
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=fout,
            stderr=ferr,
            close_fds=True,
            creationflags=creationflags,
        )

    state_data = {
        "pid": proc.pid,
        "port": config.port,
        "profile": config.profile,
        "model_path": config.model_path,
        "started_epoch": time.time(),
        "out_log": str(out_log),
        "err_log": str(err_log),
    }
    _state_file(config.port).write_text(json.dumps(state_data, indent=2), encoding="utf-8")

    health_url = f"http://{config.host}:{config.port}/health"
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"evo llama-server exited early (code={proc.returncode}); check {err_log}")
        try:
            with urllib.request.urlopen(health_url, timeout=2) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                if body.get("status") == "ok":
                    state_data["ready"] = True
                    _state_file(config.port).write_text(json.dumps(state_data, indent=2), encoding="utf-8")
                    return state_data
        except Exception:
            time.sleep(0.8)

    proc.terminate()
    raise TimeoutError(f"evo llama-server failed to become healthy on port {config.port} within {timeout_sec}s")


def stop_server(port: int = DEFAULT_EVO_PORT) -> Dict[str, Any]:
    sf = _state_file(port)
    if not sf.is_file():
        return {"stopped": False, "reason": f"No state file for port {port}"}
    data = json.loads(sf.read_text(encoding="utf-8"))
    pid = int(data["pid"])
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, check=False)
    else:
        os.kill(pid, 15)
    sf.unlink(missing_ok=True)
    return {"stopped": True, "pid": pid, "port": port}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="GlimmerForge Hardware-Tuned Server Launcher (RTX 5090 + 9950X3D CCD0)"
    )
    parser.add_argument("action", nargs="?", default="check", choices=["start", "stop", "status", "check"])
    parser.add_argument("--profile", default="q8_evo", choices=sorted(PROFILE_PRESETS))
    parser.add_argument("--port", type=int, default=DEFAULT_EVO_PORT)
    parser.add_argument("--model", dest="model_path", default=None)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--threads-batch", type=int, default=None)
    parser.add_argument("--poll", type=int, default=None)
    parser.add_argument("--poll-batch", type=int, default=None)
    parser.add_argument("--load-mode", default=None, choices=["auto", "mmap", "none", "mlock"])
    parser.add_argument("--no-op-offload", action="store_true", default=None)
    parser.add_argument("--swa-checkpoints", type=int, default=None)
    parser.add_argument("--draft-n-max", type=int, default=None)
    parser.add_argument("--draft-p-min", type=float, default=None)
    parser.add_argument("--draft-threads", type=int, default=None)
    parser.add_argument("--kv-pool", dest="kv_pool_size", type=int, default=None)
    parser.add_argument("--context", dest="context_per_slot", type=int, default=None)
    parser.add_argument("--parallel", type=int, default=None)
    parser.add_argument("--cache-type-k", default=None, choices=["f16", "q8_0", "q4_0"])
    parser.add_argument("--cache-type-v", default=None, choices=["f16", "q8_0", "q4_0"])
    parser.add_argument("--spec-type", default=None, choices=["none", "draft-dflash", "draft-dflash2", "draft-dspark"])
    parser.add_argument("--lora", dest="lora_path", default=None)
    parser.add_argument("--override-tensor", default=None)
    parser.add_argument("--swa-full", action="store_true", default=False)
    parser.add_argument("--no-draft", action="store_true", default=False)
    parser.add_argument("--dry-run", action="store_true", default=False)
    parser.add_argument("--check-only", action="store_true", default=False)
    parser.add_argument("--skip-live-gpu", action="store_true", default=False)
    parser.add_argument("--gpu-busy-processes", default="", help="Comma-separated process names for busy_process_guard")
    parser.add_argument("--json", dest="as_json", action="store_true", default=False)
    args = parser.parse_args(argv)

    overrides: Dict[str, Any] = {
        "port": args.port,
        "model_path": args.model_path,
        "threads": args.threads,
        "threads_batch": args.threads_batch,
        "poll": args.poll,
        "poll_batch": args.poll_batch,
        "load_mode": args.load_mode,
        "no_op_offload": args.no_op_offload,
        "swa_checkpoints": args.swa_checkpoints,
        "draft_n_max": args.draft_n_max,
        "draft_p_min": args.draft_p_min,
        "draft_threads": args.draft_threads,
        "kv_pool_size": args.kv_pool_size,
        "context_per_slot": args.context_per_slot,
        "parallel": args.parallel,
        "cache_type_k": args.cache_type_k,
        "cache_type_v": args.cache_type_v,
        "spec_type": args.spec_type,
        "lora_path": args.lora_path,
        "override_tensor": args.override_tensor,
        "swa_full": args.swa_full,
        "use_draft": False if args.no_draft else None,
    }
    if args.kv_pool_size is not None and args.context_per_slot is None:
        overrides["context_per_slot"] = args.kv_pool_size

    config = EvoServerConfig.from_profile(args.profile, **overrides)

    if args.dry_run or args.check_only or args.action == "check":
        busy_list = [x.strip() for x in args.gpu_busy_processes.split(",") if x.strip()] or list(_load_gf_config().get("busy_process_guard", []))
        guard = StrataResourceGuard(busy_processes=busy_list, gpu_provider=(lambda: None)) if args.skip_live_gpu else StrataResourceGuard(busy_processes=busy_list)
        plan = build_launch_plan(
            config,
            guard=guard,
            enforce_live_gpu=args.check_only and not args.dry_run and not args.skip_live_gpu,
        )
        if args.as_json:
            print(json.dumps(plan, indent=2))
        else:
            print(f"Profile: {plan['profile']} | Port: {plan['port']}")
            print(f"Command: {plan['command_line']}")
            print(
                f"Strata VRAM: {plan['guard']['arena']['vram_total_mib']:.1f} / "
                f"{RTX5090_TOTAL_VRAM_MIB} MiB (fits={plan['guard']['arena']['fits_vram_ceiling']}, "
                f"max_safe_kv={plan['guard']['arena']['max_safe_kv_pool_tokens']:,})"
            )
            print(f"Guard passed: {plan['guard']['passed']} | Blockers: {plan['guard']['blockers']}")
        return 0 if (args.dry_run or plan["guard"]["passed"]) else 2

    if args.action == "stop":
        res = stop_server(args.port)
        print(json.dumps(res, indent=2))
        return 0

    if args.action == "status":
        sf = _state_file(args.port)
        if not sf.is_file():
            print(json.dumps({"running": False, "port": args.port}))
            return 0
        print(sf.read_text(encoding="utf-8"))
        return 0

    if args.action == "start":
        res = start_server(config)
        print(json.dumps(res, indent=2))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
