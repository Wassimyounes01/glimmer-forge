#!/usr/bin/env python3
"""
Isolated Port Live Benchmark Driver for GlimmerForge (`benchmarks/isolated_eval_driver.py`).

Launches a candidate GGUF on an isolated port (default 18448) with CCD0 single-CCD
affinity, unified KV cache, DFlash speculative decoding, and CPU-offloaded mmproj;
verifies /health and /props; executes `benchmarks/bench_suite.py` across configured
seeds and splits; records VRAM and server telemetry; and cleanly tears down the server.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.config import load_config

BENCH_SUITE = REPO_ROOT / "benchmarks" / "bench_suite.py"


def check_busy_process_guard(target_processes: Sequence[str]) -> None:
    """Fast (<5 ms) native Win32 Toolhelp32 check for configured GPU-busy processes."""
    targets = {p.strip().lower() for p in target_processes if p and p.strip()}
    if not targets or os.name != "nt":
        return

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", ctypes.c_uint32),
            ("cntUsage", ctypes.c_uint32),
            ("th32ProcessID", ctypes.c_uint32),
            ("th32DefaultHeapID", ctypes.c_void_p),
            ("th32ModuleID", ctypes.c_uint32),
            ("cntThreads", ctypes.c_uint32),
            ("th32ParentProcessID", ctypes.c_uint32),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", ctypes.c_uint32),
            ("szExeFile", ctypes.c_wchar * 260),
        ]

    snap = ctypes.windll.kernel32.CreateToolhelp32Snapshot(0x00000002, 0)
    if snap == ctypes.c_void_p(-1).value:
        return
    try:
        pe = PROCESSENTRY32W()
        pe.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        if ctypes.windll.kernel32.Process32FirstW(snap, ctypes.byref(pe)):
            while True:
                if pe.szExeFile.lower() in targets:
                    raise RuntimeError(
                        f"Configured GPU-busy process detected ({pe.szExeFile}). Refusing to launch GPU benchmark."
                    )
                if not ctypes.windll.kernel32.Process32NextW(snap, ctypes.byref(pe)):
                    break
    finally:
        ctypes.windll.kernel32.CloseHandle(snap)


def query_vram() -> Dict[str, int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        used, free, total = [int(x.strip()) for x in out.split(",")]
        return {"used_mib": used, "free_mib": free, "total_mib": total}
    except Exception:
        return {"used_mib": -1, "free_mib": -1, "total_mib": -1}


def http_json(url: str, timeout: float = 5.0) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_for_health(port: int, proc: subprocess.Popen, timeout_s: int = 180) -> Dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    health_url = f"http://127.0.0.1:{port}/health"
    props_url = f"http://127.0.0.1:{port}/props"
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            raise RuntimeError(f"llama-server exited early with code {rc}")
        try:
            h = http_json(health_url, timeout=3.0)
            if h.get("status") == "ok":
                return http_json(props_url, timeout=5.0)
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError(f"llama-server on port {port} did not become healthy within {timeout_s}s")


def _run_splits_for_seeds(args: argparse.Namespace, port: int) -> None:
    seeds = args.seeds if args.seeds else [args.seed]
    multi = args.seeds is not None
    for seed in seeds:
        for split in args.splits:
            suffix = f"_s{seed}_{split}.json" if multi else f"_{split}.json"
            out_json = Path(str(args.out_prefix) + suffix)
            label = f"{args.label}_s{seed}_{split}" if multi else f"{args.label}_{split}"
            bcmd = [
                sys.executable,
                str(BENCH_SUITE),
                "--base-url", f"http://127.0.0.1:{port}/v1",
                "--model", "glimmer",
                "--split", split,
                "--width", str(args.width),
                "--temperature", str(args.temperature),
                "--seed", str(seed),
                "--reasoning-effort", args.reasoning_effort,
                "--label", label,
                "--out", str(out_json),
            ]
            if args.only:
                bcmd += ["--only", *args.only]
            print(f"[driver] Running seed={seed} {split} benchmark -> {out_json}", flush=True)
            rc = subprocess.run(bcmd).returncode
            if rc != 0:
                raise RuntimeError(f"bench_suite.py failed on seed={seed} split={split} with exit {rc}")


def main(argv: Sequence[str] | None = None) -> int:
    cfg = load_config()
    ap = argparse.ArgumentParser(description="GlimmerForge isolated live GPU benchmark driver")
    ap.add_argument("--model-gguf", type=Path, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out-prefix", type=Path, required=True)
    ap.add_argument("--port", type=int, default=18448)
    ap.add_argument("--ctx", type=int, default=98304)
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--width", type=int, default=3)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--existing-port", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--ubatch", type=int, default=256)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--cpu-range", default="0-7")
    ap.add_argument("--poll", type=int, default=0)
    ap.add_argument("--no-draft", action="store_true")
    ap.add_argument("--splits", nargs="+", default=["primary", "holdout"], choices=("primary", "holdout"))
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--gpu-busy-processes", default="", help="Comma-separated process names for busy_process_guard")
    args = ap.parse_args(argv)

    busy_procs = [x.strip() for x in args.gpu_busy_processes.split(",") if x.strip()] or list(
        cfg.get("busy_process_guard", [])
    )
    check_busy_process_guard(busy_procs)

    if args.existing_port is not None:
        props = http_json(f"http://127.0.0.1:{args.existing_port}/props", timeout=5.0)
        meta_path = Path(str(args.out_prefix) + "_server.json")
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(
            json.dumps(
                {
                    "label": args.label,
                    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "port": args.existing_port,
                    "vram_loaded": query_vram(),
                    "props_summary": {
                        "model_ftype": props.get("model_ftype"),
                        "total_slots": props.get("total_slots"),
                        "n_ctx": props.get("default_generation_settings", {}).get("n_ctx"),
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        _run_splits_for_seeds(args, args.existing_port)
        return 0

    if not args.model_gguf.exists():
        raise FileNotFoundError(f"Missing model GGUF: {args.model_gguf}")

    exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    llama_server = Path(cfg["llama_bin_dir"]) / exe_name
    mmproj = Path(cfg["mmproj_gguf"])
    chat_template = Path(cfg["chat_template"])
    dflash = Path(cfg["dflash_gguf"])

    log_dir = Path(cfg["workdir"]) / "server_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_err = log_dir / f"{args.label}_stderr.log"
    log_out = log_dir / f"{args.label}_stdout.log"

    cmd: List[str] = [
        str(llama_server),
        "-m", str(args.model_gguf),
        "-a", "glimmer",
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--offline", "--no-ui",
        "--jinja",
        "--reasoning-effort", args.reasoning_effort,
        "--reasoning-format", "deepseek",
        "--temp", "1.0", "--top-p", "0.95", "--top-k", "64", "--min-p", "0.0",
        "-c", str(args.ctx),
        "-np", str(args.parallel),
        "-ngl", "99",
        "--fit", "off",
        "-fa", "on",
        "--kv-unified",
        "--cache-type-k", "q8_0",
        "--cache-type-v", "q8_0",
        "--cache-reuse", "256",
        "--slot-prompt-similarity", "0.50",
        "--swa-checkpoints", "16",
        "--load-mode", "mmap",
        "-t", str(args.threads), "-tb", str(args.threads),
        "--cpu-range", args.cpu_range,
        "--cpu-range-batch", args.cpu_range,
        "-b", str(args.batch),
        "-ub", str(args.ubatch),
        "--poll", str(args.poll),
        "--no-warmup",
        "--log-colors", "off",
        "--log-timestamps",
    ]
    if chat_template.is_file():
        cmd += ["--chat-template-file", str(chat_template)]
    if mmproj.is_file():
        cmd += ["--mmproj", str(mmproj), "--no-mmproj-offload"]
    if not args.no_draft and dflash.is_file():
        cmd += [
            "-md", str(dflash),
            "--spec-type", "draft-dflash",
            "--spec-draft-n-max", "15",
            "--spec-draft-p-min", "0.35",
            "-ngld", "99",
            "--spec-draft-n-ubatch", "128",
            "--spec-draft-type-k", "q8_0",
            "--spec-draft-type-v", "q8_0",
            "--spec-draft-cpu-range", args.cpu_range,
        ]

    vram_pre = query_vram()
    with open(log_out, "wb") as fout, open(log_err, "wb") as ferr:
        proc = subprocess.Popen(cmd, stdout=fout, stderr=ferr)
        try:
            t0 = time.perf_counter()
            props = wait_for_health(args.port, proc, timeout_s=180)
            load_s = round(time.perf_counter() - t0, 2)
            vram_loaded = query_vram()
            meta_path = Path(str(args.out_prefix) + "_server.json")
            meta_path.parent.mkdir(parents=True, exist_ok=True)
            meta_path.write_text(
                json.dumps(
                    {
                        "label": args.label,
                        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "model_name": args.model_gguf.name,
                        "model_bytes": args.model_gguf.stat().st_size,
                        "port": args.port,
                        "ctx": args.ctx,
                        "parallel": args.parallel,
                        "draft_enabled": not args.no_draft,
                        "load_s": load_s,
                        "vram_pre_load": vram_pre,
                        "vram_loaded": vram_loaded,
                        "props_summary": {
                            "model_ftype": props.get("model_ftype"),
                            "total_slots": props.get("total_slots"),
                            "n_ctx": props.get("default_generation_settings", {}).get("n_ctx"),
                        },
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            _run_splits_for_seeds(args, args.port)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
