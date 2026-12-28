"""
Portable configuration loader for GlimmerForge (`engine/config.py`).

Resolves all runtime paths cleanly from:
  1. Explicit `GLIMMERFORGE_*` environment variables (highest priority)
  2. Local gitignored `paths.json` in repository root (optional)
  3. Portable relative defaults under `./models` and `./workdir` (zero host paths!)

Supported environment variables:
  - GLIMMERFORGE_WORKDIR       : Working directory for state, logs, and L4 archive
  - GLIMMERFORGE_WEIGHTS_ROOT  : Directory containing GGUF builds and adapters
  - GLIMMERFORGE_LLAMA_BIN     : Directory containing llama-server / llama-quantize / llama-perplexity
  - GLIMMERFORGE_MODEL         : Default model GGUF path
  - GLIMMERFORGE_BASE_BF16     : Base BF16 GGUF path for weight surgery
  - GLIMMERFORGE_MMPROJ        : Optional vision projector GGUF path
  - GLIMMERFORGE_DFLASH        : DFlash speculative draft GGUF path
  - GLIMMERFORGE_CHAT_TEMPLATE : Jinja chat template path
  - GLIMMERFORGE_MODEL_CONFIG  : Model config.json path
  - GLIMMERFORGE_ABLITERATION  : Abliteration subspace safetensors path
  - GLIMMERFORGE_ADAPTER_DIR   : LoRA adapter directory path
  - GLIMMERFORGE_KV_HORIZON_DIR: Direct-I/O L4 HorizonKV archive directory
  - GLIMMERFORGE_BUSY_PROCS    : Comma-separated GPU-busy process names for busy_process_guard
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATHS_FILE = REPO_ROOT / "paths.json"


def _resolve_path(raw: str, base_dir: Path) -> str:
    if not raw:
        return ""
    p = Path(os.path.expandvars(raw)).expanduser()
    if not p.is_absolute():
        p = (base_dir / p).resolve()
    return str(p)


def load_config(paths_json: Optional[Path] = None) -> Dict[str, Any]:
    """Load portable GlimmerForge runtime configuration."""
    cfg_file = paths_json if paths_json is not None else DEFAULT_PATHS_FILE
    file_data: Dict[str, Any] = {}
    base_dir = cfg_file.parent if cfg_file.is_file() else REPO_ROOT
    if cfg_file.is_file():
        file_data = json.loads(cfg_file.read_text(encoding="utf-8-sig"))

    def pick_path(env_key: str, json_key: str, default_rel: str) -> str:
        env_val = os.environ.get(env_key, "").strip()
        if env_val:
            return _resolve_path(env_val, Path.cwd())
        raw = str(file_data.get(json_key, "")).strip()
        if raw:
            return _resolve_path(raw, base_dir)
        return _resolve_path(default_rel, REPO_ROOT)

    workdir = pick_path("GLIMMERFORGE_WORKDIR", "workdir", "./workdir")
    weights_root = pick_path("GLIMMERFORGE_WEIGHTS_ROOT", "weights_root", "./models")
    llama_bin_dir = pick_path("GLIMMERFORGE_LLAMA_BIN", "llama_bin_dir", "./llama.cpp/build/bin")

    busy_procs: List[str] = []
    env_busy = os.environ.get("GLIMMERFORGE_BUSY_PROCS", "").strip()
    if env_busy:
        busy_procs = [x.strip() for x in env_busy.split(",") if x.strip()]
    elif isinstance(file_data.get("busy_process_guard"), list):
        busy_procs = [str(x).strip() for x in file_data["busy_process_guard"] if str(x).strip()]

    return {
        "repo_root": str(REPO_ROOT),
        "workdir": workdir,
        "weights_root": weights_root,
        "llama_bin_dir": llama_bin_dir,
        "base_bf16_gguf": pick_path("GLIMMERFORGE_BASE_BF16", "base_bf16_gguf", "./models/glimmer-1.5-bf16.gguf"),
        "base_q8_gguf": pick_path("GLIMMERFORGE_MODEL", "base_q8_gguf", "./models/glimmer-1.5-Q8_0.gguf"),
        "mmproj_gguf": pick_path("GLIMMERFORGE_MMPROJ", "mmproj_gguf", "./models/mmproj-glimmer-1.5-bf16.gguf"),
        "dflash_gguf": pick_path("GLIMMERFORGE_DFLASH", "dflash_gguf", "./models/dflash-glimmer-1.5.gguf"),
        "chat_template": pick_path("GLIMMERFORGE_CHAT_TEMPLATE", "chat_template", "./models/chat_template.jinja"),
        "model_config": pick_path("GLIMMERFORGE_MODEL_CONFIG", "model_config", "./models/config.json"),
        "abliteration_edit": pick_path("GLIMMERFORGE_ABLITERATION", "abliteration_edit", "./models/abliteration_edit.safetensors"),
        "adapter_dir": pick_path("GLIMMERFORGE_ADAPTER_DIR", "adapter_dir", "./models/adapters/pi-agent-v4"),
        "kv_horizon_dir": pick_path("GLIMMERFORGE_KV_HORIZON_DIR", "kv_horizon_dir", "./workdir/kv-horizon-l4"),
        "busy_process_guard": busy_procs,
    }
