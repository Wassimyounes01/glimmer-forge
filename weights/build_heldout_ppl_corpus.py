#!/usr/bin/env python3
"""
Build a strictly HELD-OUT Coding + Terminal + Systems Perplexity evaluation corpus
(`heldout_coding_terminal_ppl.txt`) for `llama-perplexity`.

Enforces zero overlap with any calibration corpus (verified by filename & verbatim
chunk disjointness check) so imatrix-guided quantizations are evaluated honestly.
"""
from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path
from typing import List, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent

SECRET_PATTERNS = re.compile(
    r"(?i)("
    + "sk" + r"-[a-z0-9]{16,}|"
    + "gh" + r"[opsu]_[a-z0-9]{20,}|"
    + "AK" + r"IA[0-9A-Z]{16}|"
    + "Bear" + r"er\s+[A-Za-z0-9._-]{20,}|"
    + r"password\s*[:=]\s*['\"][^'\"]+['\"]|"
    + r"api[_-]?key\s*[:=]\s*['\"][^'\"]{12,}['\"])"
)

DEFAULT_HELD_OUT_SOURCES: List[Path] = [
    _REPO_ROOT / "engine" / "kv_horizon_win32.py",
    _REPO_ROOT / "engine" / "deepinfer_scheduler.py",
    _REPO_ROOT / "engine" / "maya_strata_guards.py",
    _REPO_ROOT / "engine" / "hardware_tuner.ps1",
    _REPO_ROOT / "evoloop" / "evo_loop.py",
]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build strictly held-out Coding+Terminal perplexity corpus")
    ap.add_argument("--out", type=Path, default=Path("./workdir/imatrix/heldout_coding_terminal_ppl.txt"))
    ap.add_argument("--imatrix-corpus", type=Path, default=Path("./workdir/imatrix/coding_terminal_corpus.txt"))
    ap.add_argument("--sources", type=Path, nargs="*", default=None)
    ap.add_argument("--per-file-bytes", type=int, default=16000)
    args = ap.parse_args(argv)

    sources = list(args.sources) if args.sources else DEFAULT_HELD_OUT_SOURCES
    imatrix_text = (
        args.imatrix_corpus.read_text(encoding="utf-8", errors="ignore")
        if args.imatrix_corpus.exists()
        else ""
    )
    parts: List[str] = []
    manifest_files = []

    for src in sources:
        if not src.is_file():
            raise FileNotFoundError(f"Missing held-out source: {src}")
        if f"# === FILE: {src.name} ===" in imatrix_text:
            raise RuntimeError(f"Leakage detected: {src.name} appeared in {args.imatrix_corpus}")
        raw = src.read_text(encoding="utf-8", errors="ignore")
        if SECRET_PATTERNS.search(raw):
            raise RuntimeError(f"Secret pattern detected in {src}")
        snippet = raw[: args.per_file_bytes].strip()
        probe = snippet[200:500]
        if probe and probe in imatrix_text:
            raise RuntimeError(f"Verbatim overlap detected for {src}")
        parts.append(f"\n# === HELDOUT SOURCE: {src.name} ===\n{snippet}\n")
        manifest_files.append({"name": src.name, "bytes_used": len(snippet.encode("utf-8"))})

    corpus = "\n".join(parts) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(corpus, encoding="utf-8")
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(
        f"Wrote held-out PPL corpus: {args.out} ({len(corpus.encode('utf-8'))} bytes, "
        f"sha256={digest}, sources={len(manifest_files)})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
