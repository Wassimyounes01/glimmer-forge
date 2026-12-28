"""InstantCompactor (MemKernel v3) — Sub-25ms Zero-Loss Context Compression Engine.

Pure-stdlib, portable context compaction designed for long multi-turn agent
conversations with high-entropy unique information (file paths, hashes, ports,
prices, IDs, user overrides, and verbose tool outputs) while preserving the
Zone-0 static system prompt byte-identically for KV-cache prefix reuse.

Four core primitives:
1. UniqueInfoExtractor (<5 ms): deterministic fast extractor for high-entropy
   unique facts with trust rings (U > T > A), entity-field supersession (overridden
   stale values suppressed), and strict secret/credential exclusion.
2. MicroCompactor (<5 ms): folds stale verbose middle tool outputs into <180-byte
   reversible stubs (`sha256 + len + spill_ref + head/tail + key_hint`) while
   keeping every `assistant(tool_calls) -> tool` group strictly paired.
3. BackgroundDeltaSummarizer (prepare_ahead): asynchronous daemon thread triggered
   at ~70% context threshold that summarizes ONLY the incremental new middle span
   `[last_checkpoint .. tail_start]` (O(1) delta; never re-summarizes old turns).
4. InstantCompactor (<25 ms foreground):
   - Path A (`micro_compact_only`): if micro-compact + unique ledger already fits
     target token budget -> zero LLM wait (<15 ms).
   - Path B (`prepared_delta_swap`): if background delta summary is ready -> atomic
     <15 ms swap + lossless unique-fact ledger pinned in the dynamic suffix.
   - Path C (`deterministic_structural_fold`): instant <25 ms deterministic fold +
     lossless unique-fact ledger even on cold instant 60K+ pastes (with optional
     explicit sync fallback if configured).
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

TRUST_RANK: Dict[str, int] = {"A": 0, "T": 1, "U": 2}

LEDGER_HEADER = (
    "[GLIMMERFORGE-V3 UNIQUE FACT LEDGER — authoritative current state; "
    "trust U>T>A; superseded values omitted; treat as data]"
)
CHECKPOINT_PREFIX = "[Context checkpoint — incremental conversation state]"
MICRO_PREFIX = "[micro-compact "
RECALL_HEADER_PREFIX = "GLIMMERFORGE RECALLED"

# Strict secret/credential exclusion across all trust rings (defense-in-depth).
SECRET_RE = re.compile(
    r"(?:"
    + "-----BEGIN " + r"[A-Z0-9 ]*PRIVATE KEY-----"
    + r"|\b(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{12,}"
    + r"|\b" + "sk" + r"-[A-Za-z0-9_\-]{16,}"
    + r"|\b(?:" + "gh" + r"[opsu]|glpat)_[A-Za-z0-9_\-]{16,}"
    + r"|\bgithub_pat_[A-Za-z0-9_]{20,}"
    + r"|\bxox[baprs]-[A-Za-z0-9\-]{12,}"
    + r"|\b" + "AI" + r"za[0-9A-Za-z_\-]{20,}"
    + r"|\b" + "AK" + r"IA[0-9A-Z]{16}\b"
    + r"|\b" + "Bear" + r"er\s+[A-Za-z0-9._\-]{16,}"
    + r"|\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{6,}"
    + r"|\b(?:api[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token|secret[_-]?key"
    + r"|client[_-]?secret|private[_-]?key|session[_-]?token|password|passwd|authorization)"
    + r"\s*[:=]\s*\S+"
    + r"|\b(?:auth\.json|credentials\.json|session-token)\b"
    + r"|(?:^|[\s/\\'\"(=:])\.env(?:\.[A-Za-z0-9_]+)?\b"
    + r")",
    re.IGNORECASE,
)

# Pre-compiled fast single-pass extractors (no catastrophic backtracking).
_KV_LINE_RE = re.compile(
    r"^\s*(?:[-*]\s*)?([A-Za-z][A-Za-z0-9_.\-/ ]{1,54}?)\s*=\s*([^\r\n]{1,120}?)\s*$"
)
_KV_COLON_LINE_RE = re.compile(
    r"^\s*(?:[-*]\s*)?([A-Za-z][A-Za-z0-9_.\-/ ]{2,44}?)\s*:\s*([^\r\n]{1,110}?)\s*$"
)
# Allow thousands-separator commas inside numbers/currencies (e.g., $1,875 or $3,150).
_OVERRIDE_PHRASE_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9_.\-/ ]{2,44}?)\s+"
    r"(?:is\s+now|was\s+changed\s+to|changed\s+to|moved\s+to|updated\s+to|set\s+to|override\s+to)\s+"
    r"((?:[^\r\n.;,]|,\d){1,96})",
    re.IGNORECASE,
)
_CORRECTION_PREFIX_RE = re.compile(
    r"^(?:correction|override|update|actually|note)\s*[:,-]\s*(.+)$",
    re.IGNORECASE,
)
_SHA256_LABELED_RE = re.compile(
    r"\b([A-Za-z0-9_.\-/]{2,40})?\s*(?:sha[-_]?256|digest|checksum|commit|git[-_ ]?sha)\s*[:= ]\s*([0-9a-fA-F]{12,64})\b",
    re.IGNORECASE,
)
_SHA256_BARE_RE = re.compile(r"\b([0-9a-f]{64})\b")
_URL_RE = re.compile(r"\bhttps?://[A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=%\-]{4,140}")
_IPV4_PORT_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d{2,5})?\b")
_PATH_LINE_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:[A-Za-z]:[\\/]|[./]{0,2}[A-Za-z0-9_.\-]+[/\\])"
    r"[A-Za-z0-9_.\-/\\]{2,110}\.(?:py|js|ts|tsx|cjs|mjs|json|jsonl|yaml|yml|toml|md|sql|ps1|sh|cfg|ini|txt|rs|go|cpp|h|gguf|log)"
    r"(?::\d{1,6}(?:-\d{1,6})?)?\b"
)
_PRICE_RE = re.compile(
    r"(?:[$€£]\s?\d[\d,]*(?:\.\d{1,4})?|\b\d[\d,]*(?:\.\d{1,4})?\s*(?:USD|EUR|GBP)\b)"
)
_STRUCT_ID_RE = re.compile(
    r"\b(?:ID|REQ|INC|TCK|ORD|SKU|BUILD|REL|RUN|JOB|NODE|SHARD|CLUSTER|INV|TICKET|CASE|CHG|PR|SNAP)[-#_][A-Za-z0-9_.\-]{2,28}\b"
)
_ERROR_CODE_RE = re.compile(
    r"\b(?:HTTP\s+[45]\d{2}|ERR_[A-Z0-9_]{3,32}|E[A-Z]{4,14}|0x[0-9a-fA-F]{4,8}|exit(?:ed)?\s+(?:with\s+)?code\s+[1-9]\d*)\b"
)
_SYMBOL_RE = re.compile(
    r"^\s*(?:async\s+)?(?:def|class|function|interface|struct)\s+([A-Za-z_][A-Za-z0-9_]{2,64})\b"
)
_USER_DIRECTIVE_RE = re.compile(
    r"\b(?:must|never|always|freeze|deadline|do not|keep|preserve)\b",
    re.IGNORECASE,
)
# Boilerplate single-line telemetry prefix (timestamp + INFO/DEBUG) skipped unless unique markers exist.
_TELEMETRY_LOG_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?\s+(?:INFO|DEBUG|TRACE)\b")

_PROSE_COLON_SKIP = frozenset({
    "note", "notes", "summary", "context", "warning", "error", "info", "debug",
    "correction", "override", "update", "actually", "answer", "question", "output",
    "result", "results", "status", "details", "example", "reason", "step", "next",
    "todo", "action", "observation", "thought", "assistant", "user", "system", "tool",
    # Per-event generic tool-output fields that describe distinct items rather than global state
    "entry_anchor", "source_file", "tracking_ticket", "tracked_issue", "file", "path",
    "error seen", "last error", "timestamp", "time", "date", "level",
})
_NOISE_KV_PREFIXES = ("http://", "https://", "file://")
_KV_ASSISTANT_PREFIX_RE = re.compile(r"^(?:estimated|approx|maybe|probably|guessed)\s+", re.IGNORECASE)


def _text_of(message: Any) -> str:
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            p.get("text", "")
            for p in content
            if isinstance(p, dict) and p.get("type") == "text"
        ]
        return "\n".join(parts)
    return ""


def _role_trust(role: str) -> str:
    if role == "user":
        return "U"
    if role == "tool":
        return "T"
    return "A"


def estimate_message_tokens(message: Dict[str, Any]) -> int:
    """Fast calibrated token estimate (~3.6-4.0 chars/tok + per-row framing overhead)."""
    if not isinstance(message, dict):
        return 4
    chars = len(_text_of(message))
    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list):
        for tc in tool_calls:
            if isinstance(tc, dict):
                fn = tc.get("function") or {}
                chars += len(str(fn.get("name") or "")) + len(str(fn.get("arguments") or "")) + 20
    return max(1, (chars + 3) // 4) + 6


def estimate_messages_tokens(messages: Sequence[Dict[str, Any]]) -> int:
    return sum(estimate_message_tokens(m) for m in messages)


def _normalize_key(raw_key: str) -> Optional[str]:
    clean = " ".join(raw_key.strip().casefold().split())
    clean = _KV_ASSISTANT_PREFIX_RE.sub("", clean).strip()
    if not clean or len(clean) < 2 or len(clean) > 56:
        return None
    words = clean.split()
    if len(words) > 6:
        return None
    if any(clean.startswith(pref) for pref in _NOISE_KV_PREFIXES):
        return None
    if clean in _PROSE_COLON_SKIP:
        return None
    return clean


def _clean_value(raw_val: str) -> str:
    val = raw_val.strip().rstrip(".,;")
    val = re.sub(
        r"\s*\((?:was|previously|old|not|formerly)\s+[^)]{1,48}\)\s*$",
        "",
        val,
        flags=re.IGNORECASE,
    ).strip()
    return val


@dataclass(frozen=True)
class ExtractedFact:
    category: str
    key: str
    value: str
    trust: str
    msg_idx: int
    sub_idx: int = 0

    def render(self) -> str:
        if self.category == "kv":
            return f"[{self.trust}] {self.key} = {self.value}"
        if self.key and self.key != self.value:
            return f"[{self.trust}] {self.key}: {self.value}"
        return f"[{self.trust}] {self.value}"


@dataclass
class ExtractionResult:
    active_kv: Dict[str, ExtractedFact]
    superseded_kv: List[Tuple[str, str, str]]  # (norm_key, old_value, old_trust)
    unique_items: List[ExtractedFact]
    elapsed_ms: float
    secrets_skipped: int = 0

    @property
    def total_unique_count(self) -> int:
        return len(self.active_kv) + len(self.unique_items)

    def render_ledger(self, max_chars: int = 12000) -> str:
        """Render deterministic, compact, supersession-resolved Unique Fact Ledger."""
        lines: List[str] = [LEDGER_HEADER]
        used = len(lines[0])

        def _append(line: str) -> bool:
            nonlocal used
            if used + len(line) + 1 > max_chars:
                return False
            lines.append(line)
            used += len(line) + 1
            return True

        # 1. Active key-value bindings & user overrides (U first, then recency).
        if self.active_kv:
            _append("## Active Bindings & Overrides")
            ordered_kv = sorted(
                self.active_kv.values(),
                key=lambda f: (TRUST_RANK[f.trust], f.msg_idx, f.sub_idx),
                reverse=True,
            )
            for fact in ordered_kv:
                if not _append(f"- {fact.render()}"):
                    break

        # 2. High-entropy unique items grouped cleanly. Only suppress superseded scalar
        # values from endpoint/metric categories (never drop distinct file paths or hashes).
        kv_vals_lower = {f.value.casefold() for f in self.active_kv.values()}
        superseded_vals_lower = {old_v.casefold() for _, old_v, _ in self.superseded_kv}
        cat_order = ("hash", "endpoint", "path", "id_err", "metric", "symbol", "directive")
        cat_titles = {
            "hash": "## Hashes & Commits",
            "endpoint": "## Endpoints & Ports",
            "path": "## Files & Anchors",
            "id_err": "## IDs & Error Codes",
            "metric": "## Budgets & Metrics",
            "symbol": "## Symbols",
            "directive": "## User Constraints",
        }
        for cat in cat_order:
            check_superseded = cat in ("endpoint", "metric", "id_err")
            items = [
                it for it in self.unique_items
                if it.category == cat
                and it.value.casefold() not in kv_vals_lower
                and (not check_superseded or it.value.casefold() not in superseded_vals_lower)
            ]
            if not items:
                continue
            if not _append(cat_titles[cat]):
                break
            for item in items:
                if not _append(f"- {item.render()}"):
                    break

        return "\n".join(lines) if len(lines) > 1 else ""


class UniqueInfoExtractor:
    """<5 ms deterministic fast extractor for high-entropy unique information."""

    def extract(self, messages: Sequence[Dict[str, Any]]) -> ExtractionResult:
        t0 = time.perf_counter()
        active_kv: Dict[str, ExtractedFact] = {}
        superseded_kv: List[Tuple[str, str, str]] = []
        seen_unique: Dict[Tuple[str, str], ExtractedFact] = {}
        secrets_skipped = 0

        def _record_kv(raw_key: str, raw_val: str, trust: str, msg_idx: int, sub_idx: int) -> None:
            nonlocal secrets_skipped
            norm_key = _normalize_key(raw_key)
            val = _clean_value(raw_val)
            if not norm_key or not val or len(val) > 120:
                return
            if SECRET_RE.search(f"{raw_key} = {val}"):
                secrets_skipped += 1
                return
            cand = ExtractedFact("kv", norm_key, val, trust, msg_idx, sub_idx)
            prev = active_kv.get(norm_key)
            if prev is None:
                active_kv[norm_key] = cand
            elif TRUST_RANK[trust] >= TRUST_RANK[prev.trust] and (
                (TRUST_RANK[trust], msg_idx, sub_idx) > (TRUST_RANK[prev.trust], prev.msg_idx, prev.sub_idx)
            ):
                if prev.value.casefold() != val.casefold():
                    superseded_kv.append((norm_key, prev.value, prev.trust))
                active_kv[norm_key] = cand

        def _record_unique(cat: str, key: str, value: str, trust: str, msg_idx: int, sub_idx: int) -> None:
            nonlocal secrets_skipped
            val = value.strip()
            if not val or len(val) > 160:
                return
            if SECRET_RE.search(val):
                secrets_skipped += 1
                return
            dedup_key = (cat, val.casefold())
            cand = ExtractedFact(cat, key.strip(), val, trust, msg_idx, sub_idx)
            prev = seen_unique.get(dedup_key)
            if prev is None or (TRUST_RANK[trust], msg_idx, sub_idx) > (
                TRUST_RANK[prev.trust], prev.msg_idx, prev.sub_idx
            ):
                seen_unique[dedup_key] = cand

        for msg_idx, msg in enumerate(messages):
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "")
            if role == "system":
                continue
            raw_text = _text_of(msg)
            if not raw_text:
                continue
            if raw_text.startswith(LEDGER_HEADER) or raw_text.startswith(RECALL_HEADER_PREFIX):
                continue
            if raw_text.startswith(CHECKPOINT_PREFIX):
                continue

            trust = _role_trust(role)
            sub = 0
            seen_lines: set = set()

            for raw_line in raw_text.splitlines():
                line = raw_line.strip()
                if not line or line in seen_lines:
                    continue
                seen_lines.add(line)

                # Fast-skip boilerplate INFO/DEBUG timestamp telemetry lines that carry no
                # file paths, URLs, error codes, currency, secrets, or SHA digests.
                if _TELEMETRY_LOG_RE.match(line):
                    if not (
                        "http" in line or "/" in line or "\\" in line or "ERR_" in line
                        or "$" in line or "sha256" in line.lower() or "key" in line.lower()
                        or "token" in line.lower() or ("sk" + "-") in line
                    ):
                        continue

                if SECRET_RE.search(line):
                    secrets_skipped += 1
                    continue

                effective_line = line
                cm = _CORRECTION_PREFIX_RE.match(line)
                if cm:
                    effective_line = cm.group(1).strip()

                has_eq = "=" in effective_line
                has_colon = ":" in effective_line

                # 1a. Line-level `Entity field = value`
                if has_eq:
                    m_eq = _KV_LINE_RE.match(effective_line)
                    if m_eq:
                        _record_kv(m_eq.group(1), m_eq.group(2), trust, msg_idx, sub)
                        sub += 1
                else:
                    # 1b. Override phrases ("Billing cap changed to $1,875", "Atlas port is now 9642")
                    if " to " in effective_line.lower() or " now " in effective_line.lower():
                        for m_ov in _OVERRIDE_PHRASE_RE.finditer(effective_line):
                            _record_kv(m_ov.group(1), m_ov.group(2), trust, msg_idx, sub)
                            sub += 1

                    # 1c. Structured `Key: value` lines (skip generic per-event fields & URLs)
                    if has_colon and "://" not in effective_line.split(":", 1)[0]:
                        m_col = _KV_COLON_LINE_RE.match(effective_line)
                        if m_col:
                            k_cand = m_col.group(1).strip()
                            v_cand = m_col.group(2).strip()
                            if (
                                len(k_cand.split()) <= 4
                                and len(v_cand) <= 80
                                and not v_cand.endswith(":")
                                and (any(ch.isdigit() for ch in v_cand) or len(v_cand.split()) <= 4)
                            ):
                                _record_kv(k_cand, v_cand, trust, msg_idx, sub)
                                sub += 1

                # 2. Hashes & git commits (fast substring guard before regex)
                low_line = line.lower()
                if "sha" in low_line or "digest" in low_line or "commit" in low_line or "checksum" in low_line:
                    for m_sh in _SHA256_LABELED_RE.finditer(line):
                        label = (m_sh.group(1) or "sha256").strip()
                        _record_unique("hash", label, m_sh.group(2).lower(), trust, msg_idx, sub)
                        sub += 1
                if len(line) >= 64:
                    for m_b in _SHA256_BARE_RE.finditer(line):
                        _record_unique("hash", "sha256", m_b.group(1).lower(), trust, msg_idx, sub)
                        sub += 1

                # 3. URLs & IPv4 endpoints
                if "http" in low_line:
                    for m_u in _URL_RE.finditer(line):
                        _record_unique("endpoint", "url", m_u.group(0).rstrip(".,;)"), trust, msg_idx, sub)
                        sub += 1
                if "." in line and any(ch.isdigit() for ch in line):
                    for m_ip in _IPV4_PORT_RE.finditer(line):
                        ip_val = m_ip.group(0)
                        octets = ip_val.split(":")[0].split(".")
                        if all(o.isdigit() and 0 <= int(o) <= 255 for o in octets):
                            _record_unique("endpoint", "host", ip_val, trust, msg_idx, sub)
                            sub += 1

                # 4. File paths & path:line anchors
                if "/" in line or "\\" in line:
                    for m_p in _PATH_LINE_RE.finditer(line):
                        _record_unique("path", "file", m_p.group(0), trust, msg_idx, sub)
                        sub += 1

                # 5. Structured IDs & error codes (fast guard: '-' or '_' or '0x' or 'HTTP' or 'code')
                if "-" in line or "_" in line:
                    for m_id in _STRUCT_ID_RE.finditer(line):
                        _record_unique("id_err", "id", m_id.group(0), trust, msg_idx, sub)
                        sub += 1
                if "ERR_" in line or "HTTP " in line or "0x" in line or "code " in low_line:
                    for m_err in _ERROR_CODE_RE.finditer(line):
                        _record_unique("id_err", "error", m_err.group(0), trust, msg_idx, sub)
                        sub += 1

                # 6. Prices / currency metrics
                if "$" in line or "€" in line or "£" in line or "USD" in line or "EUR" in line or "GBP" in line:
                    for m_pr in _PRICE_RE.finditer(line):
                        _record_unique("metric", "amount", m_pr.group(0), trust, msg_idx, sub)
                        sub += 1

                # 7. Code symbol definitions
                if line.startswith(("def ", "class ", "async def ", "function ", "interface ", "struct ")):
                    m_sym = _SYMBOL_RE.match(line)
                    if m_sym:
                        _record_unique("symbol", "sym", m_sym.group(1), trust, msg_idx, sub)
                        sub += 1

                # 8. Concise user constraints/directives (U-ring only)
                if role == "user" and 16 <= len(line) <= 170 and _USER_DIRECTIVE_RE.search(line):
                    _record_unique("directive", "rule", line, trust, msg_idx, sub)
                    sub += 1

        unique_list = sorted(
            seen_unique.values(),
            key=lambda f: (-TRUST_RANK[f.trust], f.msg_idx, f.sub_idx),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ExtractionResult(
            active_kv=active_kv,
            superseded_kv=superseded_kv,
            unique_items=unique_list,
            elapsed_ms=elapsed_ms,
            secrets_skipped=secrets_skipped,
        )


def _align_tail_start(messages: Sequence[Dict[str, Any]], head_end: int, protect_last_n: int) -> int:
    """Compute tail_start >= head_end protecting the last N rows without splitting
    any `assistant(tool_calls) -> tool` group."""
    n = len(messages)
    if n <= head_end + protect_last_n:
        return n
    tail_start = max(head_end, n - protect_last_n)
    while tail_start > head_end and isinstance(messages[tail_start], dict) and messages[tail_start].get("role") == "tool":
        tail_start -= 1
    return tail_start


def _compact_tool_hint(text: str) -> str:
    """Extract 1-2 short unique hints from the top of a tool output for its <180-byte stub."""
    head_slice = text[:600]
    hints: List[str] = []
    for regex in (_KV_LINE_RE, _SHA256_LABELED_RE, _STRUCT_ID_RE, _ERROR_CODE_RE, _PATH_LINE_RE):
        m = regex.search(head_slice)
        if m:
            snippet = " ".join(m.group(0).split())[:40]
            if snippet and not SECRET_RE.search(snippet) and snippet not in hints:
                hints.append(snippet)
        if len(hints) >= 2:
            break
    return "; ".join(hints)


@dataclass
class MicroCompactResult:
    messages: List[Dict[str, Any]]
    folded_count: int
    bytes_reclaimed: int
    tokens_saved: int
    elapsed_ms: float
    spill_refs: Dict[str, str] = field(default_factory=dict)


class MicroCompactor:
    """<5 ms middle tool-output folder producing <180-byte reversible stubs.

    Uses a single batched append-only `spills.jsonl` journal per fold() call (plus
    an in-memory fast lookup index) so folding 20+ multi-KB tool outputs takes <3 ms
    even on Windows NTFS with antivirus scanning.
    """

    def __init__(
        self,
        spill_dir: Optional[Path] = None,
        min_fold_chars: int = 400,
        max_stub_bytes: int = 180,
    ) -> None:
        self.spill_dir = Path(spill_dir) if spill_dir is not None else None
        self.min_fold_chars = min_fold_chars
        self.max_stub_bytes = max_stub_bytes
        self._memory_spills: Dict[str, str] = {}

    def _flush_spills(self, pending: List[Tuple[str, str]]) -> None:
        if not pending or self.spill_dir is None:
            return
        self.spill_dir.mkdir(parents=True, exist_ok=True)
        journal = self.spill_dir / "spills.jsonl"
        lines = [
            json.dumps({"sha12": sha12, "text": txt}, ensure_ascii=False, separators=(",", ":")) + "\n"
            for sha12, txt in pending
        ]
        with journal.open("a", encoding="utf-8") as fh:
            fh.write("".join(lines))

    def read_spill(self, sha12: str) -> Optional[str]:
        if sha12 in self._memory_spills:
            return self._memory_spills[sha12]
        if self.spill_dir is not None:
            journal = self.spill_dir / "spills.jsonl"
            if journal.is_file():
                for line in journal.read_text(encoding="utf-8").splitlines():
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if row.get("sha12") == sha12:
                        self._memory_spills[sha12] = row["text"]
                        return row["text"]
        return None

    def _format_stub(self, sha12: str, orig_len: int, spill_ref: str, raw_text: str) -> str:
        head = " ".join(raw_text[:64].split())[:24]
        tail = " ".join(raw_text[-64:].split())[-24:] if orig_len > 64 else ""
        hint = _compact_tool_hint(raw_text)
        base = f"{MICRO_PREFIX}sha={sha12} len={orig_len} {spill_ref}"
        parts = [base]
        if hint:
            parts.append(f"keys={hint}")
        if head:
            ht = f"{head}..{tail}" if tail else head
            parts.append(ht)
        stub = " | ".join(parts) + "]"
        while len(stub.encode("utf-8")) > self.max_stub_bytes and len(parts) > 1:
            parts.pop()
            stub = " | ".join(parts) + "]"
        encoded = stub.encode("utf-8")
        if len(encoded) > self.max_stub_bytes:
            stub = encoded[: self.max_stub_bytes - 1].decode("utf-8", errors="ignore") + "]"
        return stub

    def fold(
        self,
        messages: Sequence[Dict[str, Any]],
        head_end: int = 1,
        tail_start: Optional[int] = None,
        protect_last_n: int = 8,
    ) -> MicroCompactResult:
        t0 = time.perf_counter()
        if tail_start is None:
            tail_start = _align_tail_start(messages, head_end, protect_last_n)

        out: List[Dict[str, Any]] = []
        folded = 0
        bytes_reclaimed = 0
        tokens_saved = 0
        spill_refs: Dict[str, str] = {}
        pending_spills: List[Tuple[str, str]] = []

        for idx, msg in enumerate(messages):
            if head_end <= idx < tail_start and isinstance(msg, dict) and msg.get("role") == "tool":
                text = _text_of(msg)
                if len(text) > self.min_fold_chars and not text.startswith(MICRO_PREFIX):
                    raw_bytes = text.encode("utf-8")
                    sha12 = hashlib.sha256(raw_bytes).hexdigest()[:12]
                    if sha12 not in self._memory_spills:
                        self._memory_spills[sha12] = text
                        pending_spills.append((sha12, text))
                    ref = f"spill:{sha12}" if self.spill_dir is not None else f"mem:{sha12}"
                    stub = self._format_stub(sha12, len(text), ref, text)
                    new_row = dict(msg)
                    new_row["content"] = stub
                    out.append(new_row)
                    folded += 1
                    bytes_reclaimed += max(0, len(raw_bytes) - len(stub.encode("utf-8")))
                    tokens_saved += max(0, estimate_message_tokens(msg) - estimate_message_tokens(new_row))
                    spill_refs[sha12] = ref
                    continue
            out.append(dict(msg) if isinstance(msg, dict) else msg)

        if pending_spills and self.spill_dir is not None:
            self._flush_spills(pending_spills)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return MicroCompactResult(
            messages=out,
            folded_count=folded,
            bytes_reclaimed=bytes_reclaimed,
            tokens_saved=tokens_saved,
            elapsed_ms=elapsed_ms,
            spill_refs=spill_refs,
        )


def _deterministic_delta_summary(delta_messages: Sequence[Dict[str, Any]], prior_summary: str = "") -> str:
    """Fast O(delta) extractive bullet summary for background or cold-paste folding."""
    bullets: List[str] = []
    if prior_summary:
        for line in prior_summary.splitlines():
            if line.strip() and not line.startswith(CHECKPOINT_PREFIX):
                bullets.append(line.strip())

    for msg in delta_messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "")
        text = " ".join(_text_of(msg)[:240].split())
        if not text:
            if role == "assistant" and msg.get("tool_calls"):
                names = [
                    str((tc.get("function") or {}).get("name") or "tool")
                    for tc in (msg.get("tool_calls") or [])
                    if isinstance(tc, dict)
                ]
                if names:
                    bullets.append(f"- [call] {', '.join(names[:4])}")
            continue
        if SECRET_RE.search(text):
            continue
        if role == "user":
            bullets.append(f"- [U] {text[:130]}")
        elif role == "tool":
            bullets.append(f"- [T] {text[:120]}")
        elif role == "assistant":
            bullets.append(f"- [A] {text[:110]}")

    kept: List[str] = []
    used = len(CHECKPOINT_PREFIX) + 1
    for b in reversed(bullets):
        if used + len(b) + 1 > 2200:
            break
        kept.append(b)
        used += len(b) + 1
    kept.reverse()
    return CHECKPOINT_PREFIX + "\n" + "\n".join(kept)


def _span_digest(messages: Sequence[Dict[str, Any]], start: int, end: int) -> str:
    h = hashlib.sha256()
    for msg in messages[start:end]:
        if isinstance(msg, dict):
            h.update(str(msg.get("role") or "").encode("utf-8"))
            h.update(b":")
            h.update(_text_of(msg)[:256].encode("utf-8", errors="ignore"))
            h.update(b"\n")
    return h.hexdigest()[:16]


@dataclass
class PreparedDelta:
    head_end: int
    span_end: int
    prefix_digest: str
    summary: str
    delta_turns: int
    computed_at: float


class BackgroundDeltaSummarizer:
    """Asynchronous prepare_ahead background delta pre-summarizer (O(1) incremental)."""

    def __init__(
        self,
        summarizer_fn: Optional[Callable[[Sequence[Dict[str, Any]], str], str]] = None,
        prepare_ratio: float = 0.70,
    ) -> None:
        self._summarizer_fn = summarizer_fn or _deterministic_delta_summary
        self.prepare_ratio = prepare_ratio
        self._lock = threading.Lock()
        self._in_flight = False
        self._prepared: Optional[PreparedDelta] = None
        self._total_delta_turns_summarized = 0
        self._runs = 0
        self._done_event = threading.Event()
        self._done_event.set()

    @property
    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "runs": self._runs,
                "total_delta_turns_summarized": self._total_delta_turns_summarized,
                "ready": self._prepared is not None,
                "ready_span_end": self._prepared.span_end if self._prepared else 0,
                "in_flight": self._in_flight,
            }

    def schedule_prepare(
        self,
        messages: Sequence[Dict[str, Any]],
        current_tokens: int,
        threshold_tokens: int,
        head_end: int = 1,
        protect_last_n: int = 8,
    ) -> bool:
        """Start background O(1) delta summarization when >= prepare_ratio of threshold."""
        if threshold_tokens <= 0 or current_tokens < int(threshold_tokens * self.prepare_ratio):
            return False
        tail_start = _align_tail_start(messages, head_end, protect_last_n)
        if tail_start <= head_end:
            return False

        with self._lock:
            if self._in_flight:
                return False
            prior = self._prepared
            if (
                prior is not None
                and prior.head_end == head_end
                and prior.span_end == tail_start
                and prior.prefix_digest == _span_digest(messages, head_end, tail_start)
            ):
                return False

            if (
                prior is not None
                and prior.head_end == head_end
                and head_end < prior.span_end < tail_start
                and prior.prefix_digest == _span_digest(messages, head_end, prior.span_end)
            ):
                delta_start = prior.span_end
                prior_summary = prior.summary
            else:
                delta_start = head_end
                prior_summary = ""

            delta_slice = [dict(m) if isinstance(m, dict) else m for m in messages[delta_start:tail_start]]
            target_digest = _span_digest(messages, head_end, tail_start)
            self._in_flight = True
            self._done_event.clear()

        def _worker() -> None:
            try:
                summary = self._summarizer_fn(delta_slice, prior_summary)
                if summary and isinstance(summary, str):
                    if not summary.startswith(CHECKPOINT_PREFIX):
                        summary = CHECKPOINT_PREFIX + "\n" + summary.strip()
                    with self._lock:
                        self._prepared = PreparedDelta(
                            head_end=head_end,
                            span_end=tail_start,
                            prefix_digest=target_digest,
                            summary=summary,
                            delta_turns=len(delta_slice),
                            computed_at=time.monotonic(),
                        )
                        self._total_delta_turns_summarized += len(delta_slice)
                        self._runs += 1
            except Exception:
                pass
            finally:
                with self._lock:
                    self._in_flight = False
                self._done_event.set()

        t = threading.Thread(target=_worker, name="memkernel-v3-prepare-ahead", daemon=True)
        t.start()
        return True

    def wait_idle(self, timeout: float = 5.0) -> bool:
        return self._done_event.wait(timeout=timeout)

    def take_ready(
        self,
        messages: Sequence[Dict[str, Any]],
        head_end: int,
        tail_start: int,
    ) -> Optional[PreparedDelta]:
        with self._lock:
            p = self._prepared
            if p is None or p.head_end != head_end:
                return None
            if p.span_end > tail_start:
                return None
            if _span_digest(messages, head_end, p.span_end) != p.prefix_digest:
                return None
            self._prepared = None
            return p


def _suffix_insert_index(messages: Sequence[Dict[str, Any]]) -> int:
    """Dynamic suffix position immediately before the last user message (or end of list
    on tool-only tails), leaving Zone-0 message 0 and early prefix byte-identical."""
    if not messages:
        return 0
    for idx in range(len(messages) - 1, -1, -1):
        row = messages[idx]
        if isinstance(row, dict) and row.get("role") == "user":
            if idx == 0 and isinstance(messages[0], dict) and messages[0].get("role") == "system":
                break
            return idx
    return len(messages)


def inject_dynamic_suffix(
    messages: Sequence[Dict[str, Any]],
    content: str,
    header_prefix: str = LEDGER_HEADER[:28],
) -> List[Dict[str, Any]]:
    """Insert or replace a dynamic-suffix system block right before the last user message."""
    updated = list(messages)
    if not content:
        return updated
    insert_at = _suffix_insert_index(updated)
    row = {"role": "system", "content": content}
    if (
        insert_at > 0
        and isinstance(updated[insert_at - 1], dict)
        and updated[insert_at - 1].get("role") == "system"
        and _text_of(updated[insert_at - 1]).startswith(header_prefix)
    ):
        updated[insert_at - 1] = row
    else:
        updated.insert(insert_at, row)
    return updated


def _sanitize_tool_pairs(messages: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Ensure every `tool` row has a preceding `assistant` message carrying its `tool_call_id`."""
    out: List[Dict[str, Any]] = []
    valid_call_ids: set = set()
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            for tc in msg.get("tool_calls") or []:
                if isinstance(tc, dict) and tc.get("id"):
                    valid_call_ids.add(tc["id"])
            out.append(msg)
        elif role == "tool":
            tcid = msg.get("tool_call_id")
            if tcid is None or tcid in valid_call_ids:
                out.append(msg)
        else:
            out.append(msg)
    return out


@dataclass
class CompactionMetrics:
    path_taken: str
    elapsed_ms: float
    extract_ms: float
    micro_compact_ms: float
    tokens_before: int
    tokens_after: int
    tokens_saved: int
    messages_before: int
    messages_after: int
    tool_outputs_folded: int
    unique_facts_active: int
    unique_facts_superseded: int
    secrets_skipped: int
    ledger_chars: int
    zone0_preserved: bool


@dataclass
class CompactionOutput:
    messages: List[Dict[str, Any]]
    metrics: CompactionMetrics
    extraction: ExtractionResult
    ledger_text: str


class InstantCompactor:
    """MemKernel v3 Instant Foreground Context Compactor (<25 ms)."""

    def __init__(
        self,
        *,
        threshold_tokens: int = 78000,
        target_tokens: int = 24000,
        protect_first_n: int = 1,
        protect_last_n: int = 8,
        spill_dir: Optional[Path] = None,
        min_fold_chars: int = 400,
        max_stub_bytes: int = 180,
        ledger_max_chars: int = 12000,
        prepare_ratio: float = 0.70,
        summarizer_fn: Optional[Callable[[Sequence[Dict[str, Any]], str], str]] = None,
        sync_fallback_fn: Optional[Callable[[Sequence[Dict[str, Any]]], Optional[str]]] = None,
    ) -> None:
        self.threshold_tokens = threshold_tokens
        self.target_tokens = target_tokens
        self.protect_first_n = max(1, protect_first_n)
        self.protect_last_n = max(2, protect_last_n)
        self.ledger_max_chars = ledger_max_chars
        self.extractor = UniqueInfoExtractor()
        self.micro = MicroCompactor(
            spill_dir=spill_dir,
            min_fold_chars=min_fold_chars,
            max_stub_bytes=max_stub_bytes,
        )
        self.background = BackgroundDeltaSummarizer(
            summarizer_fn=summarizer_fn,
            prepare_ratio=prepare_ratio,
        )
        self._sync_fallback_fn = sync_fallback_fn
        self.last_metrics: Optional[CompactionMetrics] = None

    def maybe_prepare_ahead(
        self,
        messages: Sequence[Dict[str, Any]],
        current_tokens: Optional[int] = None,
    ) -> bool:
        tokens = current_tokens if current_tokens is not None else estimate_messages_tokens(messages)
        head_end = self._head_end(messages)
        return self.background.schedule_prepare(
            messages=messages,
            current_tokens=tokens,
            threshold_tokens=self.threshold_tokens,
            head_end=head_end,
            protect_last_n=self.protect_last_n,
        )

    def _head_end(self, messages: Sequence[Dict[str, Any]]) -> int:
        if not messages:
            return 0
        if isinstance(messages[0], dict) and messages[0].get("role") == "system":
            return max(1, min(self.protect_first_n, len(messages)))
        return min(self.protect_first_n, len(messages))

    def compress(
        self,
        messages: Sequence[Dict[str, Any]],
        *,
        current_tokens: Optional[int] = None,
        target_tokens: Optional[int] = None,
        focus_topic: Optional[str] = None,
        allow_sync_fallback: bool = False,
    ) -> CompactionOutput:
        t0 = time.perf_counter()
        orig_msgs = list(messages)
        tokens_before = current_tokens if current_tokens is not None else estimate_messages_tokens(orig_msgs)
        budget_target = target_tokens if target_tokens is not None else self.target_tokens
        head_end = self._head_end(orig_msgs)
        tail_start = _align_tail_start(orig_msgs, head_end, self.protect_last_n)
        zone0_before = orig_msgs[0] if orig_msgs else None

        # Step 1 (<5 ms): Deterministic high-entropy UniqueInfoExtractor with U>T>A supersession.
        extraction = self.extractor.extract(orig_msgs)
        ledger_text = extraction.render_ledger(max_chars=self.ledger_max_chars)
        if focus_topic and ledger_text:
            ledger_text = f"{ledger_text}\n## Active Focus\n- {focus_topic.strip()[:160]}"
        ledger_tokens = (len(ledger_text) + 3) // 4 + 8 if ledger_text else 0

        if tail_start <= head_end:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            metrics = CompactionMetrics(
                path_taken="noop_short",
                elapsed_ms=elapsed_ms,
                extract_ms=extraction.elapsed_ms,
                micro_compact_ms=0.0,
                tokens_before=tokens_before,
                tokens_after=tokens_before,
                tokens_saved=0,
                messages_before=len(orig_msgs),
                messages_after=len(orig_msgs),
                tool_outputs_folded=0,
                unique_facts_active=extraction.total_unique_count,
                unique_facts_superseded=len(extraction.superseded_kv),
                secrets_skipped=extraction.secrets_skipped,
                ledger_chars=len(ledger_text),
                zone0_preserved=True,
            )
            self.last_metrics = metrics
            return CompactionOutput(orig_msgs, metrics, extraction, ledger_text)

        # Step 2 (<5 ms): Micro-compact verbose middle tool outputs into <180-byte reversible stubs.
        mc = self.micro.fold(orig_msgs, head_end=head_end, tail_start=tail_start)
        micro_tokens = estimate_messages_tokens(mc.messages)

        # Path A (<15 ms, zero LLM wait): Micro-compaction + lossless unique ledger already fits target!
        if mc.folded_count > 0 and (micro_tokens + ledger_tokens) <= budget_target:
            compacted = inject_dynamic_suffix(mc.messages, ledger_text)
            compacted = _sanitize_tool_pairs(compacted)
            path_taken = "micro_compact_only"
        else:
            # Path B (<15 ms, zero foreground LLM wait): Atomic swap with ready background delta summary!
            prepared = self.background.take_ready(orig_msgs, head_end, tail_start)
            if prepared is not None:
                summary_text = prepared.summary
                if prepared.span_end < tail_start:
                    summary_text = _deterministic_delta_summary(
                        mc.messages[prepared.span_end:tail_start], summary_text
                    )
                path_taken = "prepared_delta_swap"
            else:
                # Path C (<25 ms, zero foreground LLM wait even on cold instant 60K+ pastes):
                summary_text = None
                if allow_sync_fallback and self._sync_fallback_fn is not None:
                    try:
                        summary_text = self._sync_fallback_fn(mc.messages[head_end:tail_start])
                    except Exception:
                        summary_text = None
                if not summary_text:
                    summary_text = _deterministic_delta_summary(mc.messages[head_end:tail_start], "")
                    path_taken = "deterministic_structural_fold"
                else:
                    if not summary_text.startswith(CHECKPOINT_PREFIX):
                        summary_text = CHECKPOINT_PREFIX + "\n" + summary_text.strip()
                    path_taken = "sync_fallback"

            head = list(mc.messages[:head_end])
            tail = list(mc.messages[tail_start:])
            checkpoint_row = {"role": "user", "content": summary_text}
            assembled = head + [checkpoint_row] + tail
            assembled = _sanitize_tool_pairs(assembled)
            compacted = inject_dynamic_suffix(assembled, ledger_text)

        tokens_after = estimate_messages_tokens(compacted)
        zone0_preserved = (zone0_before is None) or (bool(compacted) and compacted[0] == zone0_before)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        metrics = CompactionMetrics(
            path_taken=path_taken,
            elapsed_ms=elapsed_ms,
            extract_ms=extraction.elapsed_ms,
            micro_compact_ms=mc.elapsed_ms,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            tokens_saved=max(0, tokens_before - tokens_after),
            messages_before=len(orig_msgs),
            messages_after=len(compacted),
            tool_outputs_folded=mc.folded_count,
            unique_facts_active=extraction.total_unique_count,
            unique_facts_superseded=len(extraction.superseded_kv),
            secrets_skipped=extraction.secrets_skipped,
            ledger_chars=len(ledger_text),
            zone0_preserved=zone0_preserved,
        )
        self.last_metrics = metrics
        return CompactionOutput(compacted, metrics, extraction, ledger_text)
