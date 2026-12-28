#!/usr/bin/env python3
"""
Build a domain-specialized Coding + Terminal + Agent Tool-Use Calibration Corpus
for `llama-imatrix`.

Calibrates quantization importance weights on high-signal Python, shell/PowerShell,
JSON tool-call traces, SQL, diffs, and systems code instead of generic Wikipedia prose.
"""
from __future__ import annotations

import argparse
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

SYNTHETIC_CODING_TERMINAL_CORPUS = r"""
# === SECTION 1: PYTHON SYSTEMS, CONCURRENCY & ALGORITHMS ===
from __future__ import annotations
import asyncio, hashlib, heapq, json, os, sqlite3, subprocess, threading, time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

class AtomicKVPool:
    def __init__(self, max_slots: int, max_tokens: int, fg_reserve: int = 16384):
        self.max_slots = max_slots
        self.max_tokens = max_tokens
        self.fg_reserve = fg_reserve
        self._lock = threading.Lock()
        self._active: Dict[str, Tuple[int, str]] = {}

    def try_admit(self, req_id: str, tokens: int, priority: str = "background") -> bool:
        with self._lock:
            if req_id in self._active or tokens <= 0:
                raise ValueError(f"invalid request {req_id}")
            used_slots = len(self._active)
            used_tokens = sum(t for t, _ in self._active.values())
            has_fg = any(p == "foreground" for _, p in self._active.values())
            if priority == "background" and not has_fg:
                if used_slots + 1 > self.max_slots - 1:
                    return False
                if used_tokens + tokens > self.max_tokens - self.fg_reserve:
                    return False
            else:
                if used_slots + 1 > self.max_slots or used_tokens + tokens > self.max_tokens:
                    return False
            self._active[req_id] = (tokens, priority)
            return True

    def release(self, req_id: str) -> None:
        with self._lock:
            del self._active[req_id]

def topological_waves(nodes: Dict[str, List[str]], writes: Dict[str, set], reads: Dict[str, set], width: int) -> List[List[str]]:
    indeg = {k: len(v) for k, v in nodes.items()}
    children: Dict[str, List[str]] = {k: [] for k in nodes}
    for k, deps in nodes.items():
        for d in deps:
            children[d].append(k)
    done: set = set()
    waves: List[List[str]] = []
    while len(done) < len(nodes):
        ready = sorted(k for k, deg in indeg.items() if deg == 0 and k not in done)
        if not ready:
            raise ValueError("cycle detected in task DAG")
        wave, w_reads, w_writes = [], set(), set()
        for k in ready:
            if len(wave) >= width:
                break
            r, w = reads[k], writes[k]
            if (w & w_writes) or (w & w_reads) or (r & w_writes):
                continue
            wave.append(k)
            w_reads |= r
            w_writes |= w
        waves.append(wave)
        for k in wave:
            done.add(k)
            for nxt in children[k]:
                indeg[nxt] -= 1
    return waves

# === SECTION 2: POWERSHELL 5.1 & WINDOWS TERMINAL AUTOMATION ===
$ErrorActionPreference = 'Stop'
$files = Get-ChildItem -Path $TargetDir -Filter *.json -Recurse -File
foreach ($f in $files) {
    $raw = Get-Content -LiteralPath $f.FullName -Raw -Encoding UTF8
    try {
        $null = $raw | ConvertFrom-Json
    } catch {
        $fixed = [regex]::Replace($raw, ',(\s*[\}\]])', '$1')
        $null = $fixed | ConvertFrom-Json
        [IO.File]::WriteAllText($f.FullName, $fixed, (New-Object Text.UTF8Encoding($false)))
    }
}
git status --short -- src/ tests/
if ($LASTEXITCODE -ne 0) { throw "git status failed with exit $LASTEXITCODE" }
nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits

# === SECTION 3: TOOL-CALLING & MULTI-STEP AGENT EXECUTION TRACES ===
{"tool": "read_file", "arguments": {"path": "src/scheduler.py", "start_line": 42, "end_line": 120}}
{"tool_result": {"status": "ok", "sha256": "9f86d081884c7d659a2feaa0c55ad015", "lines": 79}}
{"tool": "patch_line_fragment", "arguments": {"path": "src/scheduler.py", "line": 88, "old": "if active >= limit:", "new": "if active > limit:"}}
{"tool_result": {"status": "ok", "replaced": 1, "line_ending": "CRLF"}}
{"tool": "run_command", "arguments": {"cmd": "pytest -q tests/test_scheduler.py"}}
{"tool_result": {"exit_code": 0, "passed": 14, "failed": 0, "duration_ms": 218}}
{"tool": "request_clarification", "arguments": {"missing_fields": ["target_env", "approval_ticket"], "reason": "Production deploy requires explicit ticket and environment."}}

# === SECTION 4: SQL, DIFFS, REGEX, AND BIT-LEVEL SYSTEMS ===
WITH paid_totals AS (
    SELECT c.id, c.name, c.region, COALESCE(SUM(CASE WHEN o.status = 'paid' THEN o.amount_cents ELSE 0 END), 0) AS total_cents
    FROM customers c
    LEFT JOIN orders o ON o.customer_id = c.id
    GROUP BY c.id, c.name, c.region
),
ranked AS (
    SELECT *, ROW_NUMBER() OVER (PARTITION BY region ORDER BY total_cents DESC, name ASC, id ASC) AS rn
    FROM paid_totals
)
SELECT region, id AS customer_id, name, total_cents FROM ranked WHERE rn = 1 ORDER BY region ASC;

--- a/lib/parser.js
+++ b/lib/parser.js
@@ -14,7 +14,7 @@ function parseHeader(buf, offset) {
-  if (buf.length < offset + 8) return null;
+  if (offset < 0 || buf.length < offset + 8) throw new RangeError('truncated header');
   const magic = buf.readUInt32LE(offset);
   const flags = buf.readUInt16LE(offset + 4);
   const size  = buf.readUInt16LE(offset + 6);
   return { magic, flags, size, nextOffset: offset + 8 };
 }

// C++ / CUDA Blackwell SM120 KV-Horizon DC-Box exact upper-bound scoring
struct DCBoxBlock {
    float k_min[128];
    float k_max[128];
    float k_mid[128];
};
inline float dc_box_upper_bound(const float* q, const DCBoxBlock& box, int head_dim) {
    float bound = 0.0f;
    for (int d = 0; d < head_dim; ++d) {
        float qd = q[d];
        bound += (qd >= 0.0f) ? (qd * box.k_max[d]) : (qd * box.k_min[d]);
    }
    return bound;
}
"""


def harvest_code_sources(roots: Sequence[Path], max_bytes: int) -> str:
    chunks = [SYNTHETIC_CODING_TERMINAL_CORPUS.strip()]
    total = len(chunks[0].encode("utf-8"))
    exts = {".py", ".js", ".cjs", ".ts", ".ps1", ".cpp", ".h", ".sql"}
    seen = set()

    for root in roots:
        if not root.exists():
            continue
        files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts)
        for p in files:
            if total >= max_bytes:
                break
            low = str(p).lower()
            if any(skip in low for skip in ("node_modules", "__pycache__", ".venv", ".git", "auth", "secret", ".env", "cookie", "token", "backup", "cache")):
                continue
            try:
                sz = p.stat().st_size
                if sz < 400 or sz > 32000:
                    continue
                txt = p.read_text(encoding="utf-8", errors="ignore")
                if SECRET_PATTERNS.search(txt):
                    continue
                h = hash(txt[:256])
                if h in seen:
                    continue
                seen.add(h)
                block = f"\n\n# === FILE: {p.name} ===\n{txt.strip()}\n"
                b_len = len(block.encode("utf-8"))
                if total + b_len > max_bytes:
                    continue
                chunks.append(block)
                total += b_len
            except Exception:
                continue
    return "\n".join(chunks) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build domain-specialized Coding+Terminal imatrix calibration corpus")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-bytes", type=int, default=180000)
    ap.add_argument(
        "--roots",
        type=Path,
        nargs="*",
        default=None,
        help="Optional source directories to harvest (defaults to repo benchmarks/ and weights/)",
    )
    args = ap.parse_args(argv)

    roots = list(args.roots) if args.roots else [_REPO_ROOT / "benchmarks", _REPO_ROOT / "weights"]
    corpus = harvest_code_sources(roots, args.max_bytes)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(corpus, encoding="utf-8")
    print(f"Wrote coding/terminal calibration corpus: {args.out} ({len(corpus.encode('utf-8'))} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
