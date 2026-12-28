"""
Maya & Strata Runtime Guards for GlimmerForge.

Implements:
1. Project Maya (mw00/project-maya) Real-Time Loop Guard:
   - Streaming multi-scale n-gram token loop detector + periodic tail cycle detector
   - Tool-call exact-repeat, oscillation-cycle, and repeated-error loop detector
   - Structured LoopInterruptDiagnostic emission for immediate agent recovery pivot
2. Strata (Niko1221/Strata) Arena Memory Calculator:
   - Exact byte-level VRAM / Host RAM / NVMe L4 sizing for Glimmer 1.5's 52-layer
     hybrid architecture (39 SWA layers @ window 2048 + 13 Global NoPE layers,
     32 Q heads, 2 KV heads [16:1 GQA], head_dim=128)
   - Supports Q8_0, NoPE-Hybrid, Ora 3.1bpw, custom GGUF sizes, f16/bf16/q8_0/q4_0 KV,
     DFlash2 draft model + draft KV cache, and strict checking against the
     RTX 5090 32,607 MiB VRAM ceiling.

Zero third-party dependencies beyond Python 3.12 stdlib.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# ---------------------------------------------------------------------------
# Hardware & Measured Glimmer 1.5 Constants (RTX 5090 + Ryzen 9 9950X3D)
# ---------------------------------------------------------------------------

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024

RTX5090_TOTAL_VRAM_MIB = 32607
RTX5090_WDDM_SAFE_CAP_MIB = 31800  # Leaves ~807 MiB for Windows DWM/WDDM to avoid shared-RAM spill

# Real measured on-disk file sizes for Muse-Glimmer-1.5 (30B)
MEASURED_GLIMMER_Q8_BYTES = 29_612_982_720      # glimmer-Q8_0.gguf (28,241.14 MiB)
MEASURED_GLIMMER_BF16_BYTES = 55_725_521_472    # glimmer-bf16.gguf (53,143.99 MiB)
MEASURED_MMPROJ_BF16_BYTES = 3_852_787_104      # mmproj-glimmer-bf16.gguf (3,674.30 MiB)
MEASURED_DFLASH_BYTES = 1_883_980_192           # dflash-glimmer-1.5.gguf (1,796.70 MiB)

from engine.config import load_config as _load_gf_config

DEFAULT_GLIMMER_CONFIG_PATH = Path(_load_gf_config()["model_config"])

# Exact GGML quantization block formats: (elements_per_block, bytes_per_block)
# Source: llama.cpp b13468 ggml/src/ggml-common.h
GGML_KV_TYPES: Dict[str, Tuple[int, int]] = {
    "f32": (32, 128),    # 4.0000 B/elem
    "f16": (32, 64),     # 2.0000 B/elem
    "bf16": (32, 64),    # 2.0000 B/elem
    "q8_0": (32, 34),    # 1.0625 B/elem (2B fp16 scale + 32x int8)
    "q4_1": (32, 20),    # 0.6250 B/elem (2B scale + 2B min + 16B nibbles)
    "q4_0": (32, 18),    # 0.5625 B/elem (2B fp16 scale + 16B nibbles)
}

# ---------------------------------------------------------------------------
# Project Maya: Real-Time Loop Guard
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]|\n")


@dataclass(frozen=True)
class LoopInterruptDiagnostic:
    """Structured interrupt emitted immediately when Maya Loop Guard fires."""

    triggered: bool
    loop_type: str  # "none" | "token_ngram" | "token_periodic_cycle" | "line_repeat" | "tool_exact_repeat" | "tool_oscillation_cycle" | "tool_error_loop"
    pattern_sample: str
    repeat_count: int
    cycle_length: int
    tokens_observed: int
    tool_calls_observed: int
    estimated_tokens_saved: int
    recommended_action: str
    pivot_prompt_injection: str
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=True, indent=2)


class MayaLoopGuard:
    """
    Streaming real-time loop guard (Project Maya) for local LLM agent loops.

    Tracks both:
      1. Streaming token/text chunks:
         - Multi-scale n-gram repetition (n=4, 8, 16) over non-trivial lexical tokens
         - Exact periodic suffix cycle detection (periods P in [3, max_period])
         - Consecutive identical line repetition
      2. Tool-call execution traces:
         - Exact duplicate consecutive tool call (A -> A -> A)
         - Periodic tool oscillation cycle (A -> B -> A -> B, A -> B -> C -> A -> B -> C)
         - Repeated failure loop on the same tool with same normalized error class
    """

    def __init__(
        self,
        *,
        ngram_thresholds: Optional[Dict[int, int]] = None,
        min_periodic_repeats: int = 3,
        max_period_tokens: int = 48,
        min_period_tokens: int = 3,
        max_consecutive_lines: int = 4,
        max_exact_tool_repeats: int = 3,
        max_tool_cycle_len: int = 4,
        min_tool_cycle_repeats: int = 2,
        max_consecutive_tool_errors: int = 3,
        rolling_token_window: int = 1024,
        expected_max_gen_tokens: int = 4096,
    ) -> None:
        self.ngram_thresholds: Dict[int, int] = dict(
            ngram_thresholds if ngram_thresholds is not None else {4: 6, 8: 4, 16: 3}
        )
        self.min_periodic_repeats = min_periodic_repeats
        self.max_period_tokens = max_period_tokens
        self.min_period_tokens = min_period_tokens
        self.max_consecutive_lines = max_consecutive_lines
        self.max_exact_tool_repeats = max_exact_tool_repeats
        self.max_tool_cycle_len = max_tool_cycle_len
        self.min_tool_cycle_repeats = min_tool_cycle_repeats
        self.max_consecutive_tool_errors = max_consecutive_tool_errors
        self.rolling_token_window = rolling_token_window
        self.expected_max_gen_tokens = expected_max_gen_tokens
        self.reset()

    def reset(self) -> None:
        self._tokens: List[str] = []
        self._total_tokens = 0
        self._ngram_counts: Dict[int, Counter[Tuple[str, ...]]] = {
            n: Counter() for n in self.ngram_thresholds
        }
        self._ngram_queues: Dict[int, deque[Tuple[str, ...]]] = {
            n: deque() for n in self.ngram_thresholds
        }
        self._line_buffer = ""
        self._last_line = ""
        self._same_line_streak = 0
        self._tool_history: List[Dict[str, str]] = []
        self._last_diagnostic: Optional[LoopInterruptDiagnostic] = None

    @property
    def triggered(self) -> bool:
        return self._last_diagnostic is not None and self._last_diagnostic.triggered

    @property
    def last_diagnostic(self) -> Optional[LoopInterruptDiagnostic]:
        return self._last_diagnostic

    @staticmethod
    def _is_trivial_ngram(ngram: Tuple[str, ...]) -> bool:
        """
        Ignore pure punctuation / bracket / newline / whitespace runs common in
        legitimate JSON, YAML, tables, or deeply nested code blocks.
        """
        word_like = sum(1 for t in ngram if any(ch.isalnum() for ch in t))
        if word_like < max(2, len(ngram) // 3):
            return True
        # Single repeated punctuation or formatting separator
        distinct = set(ngram)
        if len(distinct) <= 1 and not any(ch.isalnum() for ch in ngram[0]):
            return True
        return False

    def _make_interrupt(
        self,
        *,
        loop_type: str,
        pattern_sample: str,
        repeat_count: int,
        cycle_length: int,
        recommended_action: str,
        pivot_prompt_injection: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> LoopInterruptDiagnostic:
        saved = max(0, self.expected_max_gen_tokens - self._total_tokens)
        diag = LoopInterruptDiagnostic(
            triggered=True,
            loop_type=loop_type,
            pattern_sample=pattern_sample[:240],
            repeat_count=repeat_count,
            cycle_length=cycle_length,
            tokens_observed=self._total_tokens,
            tool_calls_observed=len(self._tool_history),
            estimated_tokens_saved=saved,
            recommended_action=recommended_action,
            pivot_prompt_injection=pivot_prompt_injection,
            details=details or {},
        )
        self._last_diagnostic = diag
        return diag

    def _check_periodic_tail(self) -> Optional[LoopInterruptDiagnostic]:
        """Detect exact periodic suffix repetition: [..., P, P, P] at stream tail."""
        buf = self._tokens
        length = len(buf)
        max_p = min(self.max_period_tokens, length // self.min_periodic_repeats)
        for period in range(self.min_period_tokens, max_p + 1):
            unit = buf[length - period : length]
            if self._is_trivial_ngram(tuple(unit)):
                continue
            repeats = 1
            pos = length - 2 * period
            while pos >= 0 and buf[pos : pos + period] == unit:
                repeats += 1
                pos -= period
            if repeats >= self.min_periodic_repeats:
                sample = " ".join(unit[:24])
                return self._make_interrupt(
                    loop_type="token_periodic_cycle",
                    pattern_sample=sample,
                    repeat_count=repeats,
                    cycle_length=period,
                    recommended_action="abort_stream_and_pivot",
                    pivot_prompt_injection=(
                        "[MAYA LOOP GUARD] Detected periodic generation loop "
                        f"(period={period} tokens, repeats={repeats}). Stop repeating "
                        "the previous thought; state the exact blocker in one sentence "
                        "and choose a different approach or emit the final answer."
                    ),
                    details={"period_tokens": period, "repeats": repeats},
                )
        return None

    def feed_tokens(self, tokens: Sequence[Any]) -> Optional[LoopInterruptDiagnostic]:
        """Feed pre-tokenized tokens (strings or integer token IDs)."""
        if self._last_diagnostic is not None:
            return self._last_diagnostic

        for raw_tok in tokens:
            tok = str(raw_tok)
            self._tokens.append(tok)
            self._total_tokens += 1
            if len(self._tokens) > self.rolling_token_window:
                self._tokens = self._tokens[-self.rolling_token_window :]

            # Periodic suffix check (fast on tail)
            if self._total_tokens >= self.min_period_tokens * self.min_periodic_repeats:
                periodic = self._check_periodic_tail()
                if periodic is not None:
                    return periodic

            # Rolling multi-scale n-gram frequency checks
            buf_len = len(self._tokens)
            for n, limit in self.ngram_thresholds.items():
                if buf_len < n:
                    continue
                ng = tuple(self._tokens[buf_len - n : buf_len])
                if self._is_trivial_ngram(ng):
                    continue
                counts = self._ngram_counts[n]
                queue = self._ngram_queues[n]
                counts[ng] += 1
                queue.append(ng)
                if len(queue) > self.rolling_token_window:
                    evicted = queue.popleft()
                    counts[evicted] -= 1
                    if counts[evicted] <= 0:
                        del counts[evicted]

                if counts[ng] >= limit:
                    sample = " ".join(ng)
                    return self._make_interrupt(
                        loop_type="token_ngram",
                        pattern_sample=sample,
                        repeat_count=counts[ng],
                        cycle_length=n,
                        recommended_action="abort_stream_and_pivot",
                        pivot_prompt_injection=(
                            "[MAYA LOOP GUARD] Detected repetitive n-gram spiral "
                            f"(n={n}, count={counts[ng]}). Halt current chain of thought, "
                            "summarize verified facts only, and execute a new concrete step."
                        ),
                        details={"n": n, "count": counts[ng], "threshold": limit},
                    )
        return None

    def feed_token_text(self, chunk: str) -> Optional[LoopInterruptDiagnostic]:
        """Feed a streaming UTF-8 text delta chunk from SSE / llama-server."""
        if self._last_diagnostic is not None:
            return self._last_diagnostic
        if not chunk:
            return None

        # Check consecutive identical substantial lines
        self._line_buffer += chunk
        while "\n" in self._line_buffer:
            line, self._line_buffer = self._line_buffer.split("\n", 1)
            norm = " ".join(line.strip().split())
            if len(norm) >= 12 and any(ch.isalnum() for ch in norm):
                if norm == self._last_line:
                    self._same_line_streak += 1
                    if self._same_line_streak >= self.max_consecutive_lines:
                        return self._make_interrupt(
                            loop_type="line_repeat",
                            pattern_sample=norm,
                            repeat_count=self._same_line_streak,
                            cycle_length=len(norm),
                            recommended_action="abort_stream_and_pivot",
                            pivot_prompt_injection=(
                                "[MAYA LOOP GUARD] Detected identical line repetition "
                                f"({self._same_line_streak} consecutive lines). Break the loop "
                                "and move directly to a distinct step or final response."
                            ),
                            details={"line_repeats": self._same_line_streak},
                        )
                else:
                    self._last_line = norm
                    self._same_line_streak = 1

        lexical = _TOKEN_RE.findall(chunk)
        # Filter bare newlines from n-gram stream so formatting doesn't mask loops
        filtered = [t.lower() for t in lexical if t != "\n"]
        if not filtered:
            return None
        return self.feed_tokens(filtered)

    @staticmethod
    def _canonical_tool_signature(tool_name: str, arguments: Any) -> Tuple[str, str]:
        if isinstance(arguments, str):
            try:
                parsed = json.loads(arguments)
                canon_args = json.dumps(parsed, sort_keys=True, separators=(",", ":"))
            except Exception:
                canon_args = " ".join(arguments.strip().split())
        else:
            canon_args = json.dumps(arguments, sort_keys=True, separators=(",", ":"), default=str)
        raw = f"{tool_name.strip()}::{canon_args}"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        return digest, raw

    @staticmethod
    def _normalize_error_class(error: Optional[str]) -> str:
        if not error:
            return ""
        # Strip line numbers, hex addresses, and timestamps to group identical error classes
        s = re.sub(r"0x[0-9a-fA-F]+", "<hex>", error.strip().lower())
        s = re.sub(r"\b\d+\b", "<num>", s)
        s = " ".join(s.split())
        return s[:160]

    def record_tool_call(
        self,
        tool_name: str,
        arguments: Any,
        *,
        error: Optional[str] = None,
    ) -> Optional[LoopInterruptDiagnostic]:
        """Record an agent tool call and detect exact repeats, oscillation cycles, or error loops."""
        digest, raw = self._canonical_tool_signature(tool_name, arguments)
        err_norm = self._normalize_error_class(error)
        entry = {
            "tool": tool_name.strip(),
            "hash": digest,
            "raw": raw[:200],
            "error": err_norm,
        }
        self._tool_history.append(entry)
        n = len(self._tool_history)

        # 1. Exact consecutive duplicate tool call (A -> A -> A)
        exact_streak = 1
        for i in range(n - 2, -1, -1):
            if self._tool_history[i]["hash"] == digest:
                exact_streak += 1
            else:
                break
        if exact_streak >= self.max_exact_tool_repeats:
            return self._make_interrupt(
                loop_type="tool_exact_repeat",
                pattern_sample=entry["raw"],
                repeat_count=exact_streak,
                cycle_length=1,
                recommended_action="block_tool_and_force_pivot",
                pivot_prompt_injection=(
                    f"[MAYA TOOL LOOP GUARD] Blocked duplicate call #{exact_streak} to "
                    f"`{entry['tool']}` with identical arguments (hash={digest}). "
                    "Do NOT invoke this exact call again; inspect the prior result or change strategy."
                ),
                details={"tool": entry["tool"], "hash": digest, "streak": exact_streak},
            )

        # 2. Periodic multi-tool oscillation cycle (e.g. A -> B -> A -> B)
        hashes = [e["hash"] for e in self._tool_history]
        max_len = min(self.max_tool_cycle_len, n // self.min_tool_cycle_repeats)
        for cycle_len in range(2, max_len + 1):
            unit = hashes[n - cycle_len : n]
            if len(set(unit)) < 2:
                continue  # Already covered by exact repeat
            reps = 1
            pos = n - 2 * cycle_len
            while pos >= 0 and hashes[pos : pos + cycle_len] == unit:
                reps += 1
                pos -= cycle_len
            if reps >= self.min_tool_cycle_repeats:
                cycle_tools = [e["tool"] for e in self._tool_history[n - cycle_len : n]]
                pattern = " -> ".join(cycle_tools)
                return self._make_interrupt(
                    loop_type="tool_oscillation_cycle",
                    pattern_sample=pattern,
                    repeat_count=reps,
                    cycle_length=cycle_len,
                    recommended_action="break_cycle_and_replan",
                    pivot_prompt_injection=(
                        f"[MAYA TOOL LOOP GUARD] Detected {cycle_len}-step tool oscillation "
                        f"cycle ({pattern}) repeated {reps} times. Stop oscillating; "
                        "step back, diagnose root cause, and try a genuinely distinct tool or plan."
                    ),
                    details={"cycle_tools": cycle_tools, "cycle_hashes": unit, "repeats": reps},
                )

        # 3. Repeated failure loop on same tool with same normalized error class
        if err_norm:
            err_streak = 1
            for i in range(n - 2, -1, -1):
                prev = self._tool_history[i]
                if prev["tool"] == entry["tool"] and prev["error"] == err_norm:
                    err_streak += 1
                else:
                    break
            if err_streak >= self.max_consecutive_tool_errors:
                return self._make_interrupt(
                    loop_type="tool_error_loop",
                    pattern_sample=f"{entry['tool']} :: {err_norm}",
                    repeat_count=err_streak,
                    cycle_length=1,
                    recommended_action="escalate_or_switch_tool",
                    pivot_prompt_injection=(
                        f"[MAYA TOOL LOOP GUARD] Tool `{entry['tool']}` failed "
                        f"{err_streak} consecutive times with the same error (`{err_norm}`). "
                        "Inspect inputs/permissions or pivot to an alternative mechanism."
                    ),
                    details={"tool": entry["tool"], "error_class": err_norm, "streak": err_streak},
                )

        return None


# ---------------------------------------------------------------------------
# Strata Arena Memory Calculator (Glimmer 1.5 52-Layer Exact Byte Model)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GlimmerArchSpec:
    """Exact 52-layer architecture extracted from Glimmer 1.5 config.json."""

    num_hidden_layers: int
    global_nope_layers: Tuple[int, ...]
    swa_layers: Tuple[int, ...]
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    out_hidden_size: int
    sliding_window: int
    max_position_embeddings: int
    swa_rope_theta: float
    source_path: str = "builtin_default"

    @property
    def num_global_nope_layers(self) -> int:
        return len(self.global_nope_layers)

    @property
    def num_swa_layers(self) -> int:
        return len(self.swa_layers)

    @property
    def gqa_ratio(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def kv_elements_per_token_per_layer_single(self) -> int:
        """Elements in K (or V) for one token in one layer: num_kv_heads * head_dim = 256."""
        return self.num_key_value_heads * self.head_dim

    @property
    def params_per_transformer_layer(self) -> int:
        """Exact weight parameter count for one Glimmer transformer block (GQA + SwiGLU + norms)."""
        q_dim = self.num_attention_heads * self.head_dim
        kv_dim = self.num_key_value_heads * self.head_dim
        attn = (
            self.hidden_size * q_dim      # q_proj
            + self.hidden_size * kv_dim   # k_proj
            + self.hidden_size * kv_dim   # v_proj
            + q_dim * self.hidden_size    # o_proj
        )
        mlp = 3 * self.hidden_size * self.intermediate_size  # gate, up, down
        norms = 4 * self.hidden_size  # pre/post attn + pre/post mlp RMSNorms
        return attn + mlp + norms

    @property
    def embedding_params(self) -> int:
        return self.vocab_size * self.hidden_size

    @property
    def lm_head_params(self) -> int:
        return self.vocab_size * self.hidden_size

    @classmethod
    def default(cls) -> "GlimmerArchSpec":
        global_layers = tuple(range(3, 52, 4))
        swa_layers = tuple(i for i in range(52) if i not in global_layers)
        return cls(
            num_hidden_layers=52,
            global_nope_layers=global_layers,
            swa_layers=swa_layers,
            num_attention_heads=32,
            num_key_value_heads=2,
            head_dim=128,
            hidden_size=6656,
            intermediate_size=19968,
            vocab_size=202048,
            out_hidden_size=6144,
            sliding_window=2048,
            max_position_embeddings=1048576,
            swa_rope_theta=500000.0,
            source_path="builtin_default",
        )

    @classmethod
    def from_config(cls, config_path: Optional[Path | str] = None) -> "GlimmerArchSpec":
        path = Path(config_path) if config_path is not None else DEFAULT_GLIMMER_CONFIG_PATH
        if not path.is_file():
            return cls.default()
        raw = json.loads(path.read_text(encoding="utf-8"))
        tc = raw.get("text_config", raw)
        n_layers = int(tc["num_hidden_layers"])
        layer_types = tc.get("layer_types", [])
        layer_thetas = tc.get("layer_rope_theta", [])
        if len(layer_types) == n_layers and len(layer_thetas) == n_layers:
            global_layers = tuple(
                i for i in range(n_layers)
                if layer_types[i] == "full_attention" and float(layer_thetas[i]) == 0.0
            )
            swa_layers = tuple(
                i for i in range(n_layers) if i not in global_layers
            )
        else:
            global_layers = tuple(range(3, n_layers, 4))
            swa_layers = tuple(i for i in range(n_layers) if i not in global_layers)

        rope_params = tc.get("rope_parameters", {})
        swa_theta = float(rope_params.get("rope_theta", 500000.0))
        return cls(
            num_hidden_layers=n_layers,
            global_nope_layers=global_layers,
            swa_layers=swa_layers,
            num_attention_heads=int(tc["num_attention_heads"]),
            num_key_value_heads=int(tc["num_key_value_heads"]),
            head_dim=int(tc["head_dim"]),
            hidden_size=int(tc["hidden_size"]),
            intermediate_size=int(tc["intermediate_size"]),
            vocab_size=int(tc["vocab_size"]),
            out_hidden_size=int(raw.get("out_hidden_size", tc["hidden_size"])),
            sliding_window=int(tc.get("sliding_window", 2048)),
            max_position_embeddings=int(tc.get("max_position_embeddings", 1048576)),
            swa_rope_theta=swa_theta,
            source_path=str(path),
        )


@dataclass(frozen=True)
class StrataArenaReport:
    """Exact byte-level VRAM, Host RAM, and NVMe L4 memory arena budget."""

    weight_profile: str
    kv_pool_tokens: int
    parallel_slots: int
    cache_type_k: str
    cache_type_v: str
    use_dflash: bool
    draft_cache_type: str
    swa_full: bool
    offload_mmproj: bool
    vram_ceiling_mib: int
    wddm_safe_cap_mib: int

    # Exact byte-level breakdown (VRAM)
    model_disk_bytes: int
    vram_weights_bytes: int
    vram_global_nope_kv_bytes: int
    vram_swa_kv_bytes: int
    vram_dflash_weights_bytes: int
    vram_dflash_kv_and_scratch_bytes: int
    vram_mmproj_bytes: int
    vram_compute_and_cuda_bytes: int
    vram_total_bytes: int

    # Exact byte-level breakdown (Host RAM)
    ram_token_embd_bytes: int
    ram_mmproj_bytes: int
    ram_swa_checkpoints_bytes: int
    ram_prompt_cache_bytes: int
    ram_total_bytes: int

    # Optional NVMe L4 HorizonKV archive estimate (for 13 Global NoPE layers)
    nvme_l4_tokens: int
    nvme_l4_archive_bytes: int
    nvme_l4_dcbox_index_ram_bytes: int

    # Derived MiB & verdicts
    vram_total_mib: float
    vram_headroom_mib: float
    wddm_safe_headroom_mib: float
    fits_vram_ceiling: bool
    fits_wddm_safe_cap: bool
    max_safe_kv_pool_tokens: int
    bytes_per_global_kv_token: int
    bytes_per_swa_kv_token: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class StrataArenaCalculator:
    """
    Strata exact byte-level arena memory calculator for Glimmer 1.5 on RTX 5090.

    Calibrated directly against:
      1. Glimmer 1.5's real 52-layer config.json (39 SWA + 13 Global NoPE)
      2. GGML b13468 exact block byte sizes (f16=64B/32, q8_0=34B/32, q4_0=18B/32)
      3. Real measured RTX 5090 WDDM footprints from reference llama.cpp b13468 runs
         (30,240 MiB np1 / 30,594 MiB np4 / 30,956 MiB idle np6 / 31,132 MiB peak np6)
    """

    def __init__(
        self,
        arch: Optional[GlimmerArchSpec] = None,
        *,
        vram_ceiling_mib: int = RTX5090_TOTAL_VRAM_MIB,
        wddm_safe_cap_mib: int = RTX5090_WDDM_SAFE_CAP_MIB,
    ) -> None:
        self.arch = arch if arch is not None else GlimmerArchSpec.from_config()
        self.vram_ceiling_mib = vram_ceiling_mib
        self.wddm_safe_cap_mib = wddm_safe_cap_mib

    @staticmethod
    def _ggml_tensor_bytes(num_elements: int, cache_type: str) -> int:
        ct = cache_type.lower()
        if ct not in GGML_KV_TYPES:
            raise ValueError(f"Unsupported GGML KV cache type '{cache_type}'. Valid: {sorted(GGML_KV_TYPES)}")
        block_elems, block_bytes = GGML_KV_TYPES[ct]
        num_blocks = (num_elements + block_elems - 1) // block_elems
        return num_blocks * block_bytes

    def kv_bytes_per_token_per_layer(self, cache_type_k: str, cache_type_v: str) -> int:
        """Exact K+V bytes for 1 token in 1 Glimmer layer (2 KV heads * 128 head_dim = 256 elems)."""
        elems = self.arch.kv_elements_per_token_per_layer_single
        return self._ggml_tensor_bytes(elems, cache_type_k) + self._ggml_tensor_bytes(elems, cache_type_v)

    def estimate_weight_bytes(
        self,
        weight_profile: str,
        *,
        weight_bytes_override: Optional[int] = None,
        token_embd_on_cpu: bool = True,
        swa_hybrid_bpw: float = 4.85,
    ) -> Tuple[int, int, int]:
        """
        Return (disk_bytes, vram_weights_bytes, ram_token_embd_bytes) for a weight profile.

        Profiles:
          - q8_0: Exact measured glimmer-Q8_0.gguf (29,612,982,720 B).
          - nope_hybrid: 13 Global NoPE layers + lm_head + embd at Q8_0, 39 SWA layers at swa_hybrid_bpw (default Q4_K_M ~4.85 bpw).
          - ora_3.1bpw: 52 layers at 3.1 bpw effective + Q6_K embd/lm_head + F32 norms/scales.
          - bf16: Exact measured glimmer-bf16.gguf (55,725,521,472 B).
        """
        prof = weight_profile.lower().strip()
        embd_q8_bytes = self._ggml_tensor_bytes(self.arch.embedding_params, "q8_0")
        lm_head_q8_bytes = self._ggml_tensor_bytes(self.arch.lm_head_params, "q8_0")
        layer_params = self.arch.params_per_transformer_layer

        if weight_bytes_override is not None:
            disk_bytes = int(weight_bytes_override)
            embd_bytes = embd_q8_bytes if token_embd_on_cpu else 0
            vram_bytes = max(0, disk_bytes - embd_bytes)
            return disk_bytes, vram_bytes, embd_bytes

        if prof == "q8_0":
            disk_bytes = MEASURED_GLIMMER_Q8_BYTES
            embd_ram = embd_q8_bytes if token_embd_on_cpu else 0
            # In llama.cpp mmap mode on Glimmer Q8_0, token_embd stays host-resident unless offloaded
            return disk_bytes, disk_bytes - embd_ram, embd_ram

        if prof == "bf16":
            disk_bytes = MEASURED_GLIMMER_BF16_BYTES
            embd_bf16 = self.arch.embedding_params * 2
            embd_ram = embd_bf16 if token_embd_on_cpu else 0
            return disk_bytes, disk_bytes - embd_ram, embd_ram

        if prof == "nope_q6k_max":
            # Zero-Q5_K Q8-class hybrid:
            # 19 layers at Q8_0 (13 Global NoPE + boundary layers blk.0..2, 48..50) +
            # token_embd & lm_head at Q8_0 + ALL 33 middle SWA layers at Q6_K (210B / 256 elems = 6.5625 bpw).
            # Include attn_gate (hidden_size * q_dim) per Glimmer 1.5's 8-module layer geometry (~7.44 bpw, ~25.9 GB).
            q_dim = self.arch.num_attention_heads * self.arch.head_dim
            full_layer_params = layer_params + (self.arch.hidden_size * q_dim)
            q8_layers = self.arch.num_global_nope_layers + 6  # 13 Global NoPE + blk.0..2, 48..50 = 19 layers
            q6k_layers = max(0, self.arch.num_hidden_layers - q8_layers)  # 33 middle SWA layers
            q8_blocks_bytes = q8_layers * self._ggml_tensor_bytes(full_layer_params, "q8_0")
            # Exact GGML block_q6_K: 210 bytes per 256 elements (6.5625 bpw)
            q6k_blocks_per_layer = (full_layer_params + 255) // 256
            q6k_blocks_bytes = q6k_layers * q6k_blocks_per_layer * 210
            f32_norms_and_meta = 168 * MIB  # 313 F32 norm/scale tensors + GGUF header
            disk_bytes = embd_q8_bytes + lm_head_q8_bytes + q8_blocks_bytes + q6k_blocks_bytes + f32_norms_and_meta
            embd_ram = embd_q8_bytes if token_embd_on_cpu else 0
            return disk_bytes, disk_bytes - embd_ram, embd_ram

        if prof == "nope_hybrid":
            # 13 Global NoPE layers in Q8_0 (exact precision for long-context NoPE retrieval)
            # 39 SWA layers quantized to Q4_K_M (~4.85 bpw) + F32 norms/header overhead
            global_bytes = self.arch.num_global_nope_layers * self._ggml_tensor_bytes(layer_params, "q8_0")
            swa_bytes = int(round(self.arch.num_swa_layers * layer_params * (swa_hybrid_bpw / 8.0)))
            f32_norms_and_meta = 180 * MIB  # 313 F32 norm/scale tensors + GGUF header
            disk_bytes = embd_q8_bytes + lm_head_q8_bytes + global_bytes + swa_bytes + f32_norms_and_meta
            embd_ram = embd_q8_bytes if token_embd_on_cpu else 0
            return disk_bytes, disk_bytes - embd_ram, embd_ram

        if prof in ("ora_3.1bpw", "ora", "ora31"):
            # Ora 3.1 bpw: ultra-compact 3.1 bpw on all 52 transformer blocks,
            # Q6_K (~6.5625 bpw) for embd/lm_head to preserve vocab logits, F32 norms/codebooks.
            blocks_bytes = int(round(self.arch.num_hidden_layers * layer_params * (3.1 / 8.0)))
            embd_q6k = int(round(self.arch.embedding_params * (6.5625 / 8.0)))
            lm_head_q6k = int(round(self.arch.lm_head_params * (6.5625 / 8.0)))
            codebook_and_norms = 240 * MIB
            disk_bytes = blocks_bytes + embd_q6k + lm_head_q6k + codebook_and_norms
            embd_ram = embd_q6k if token_embd_on_cpu else 0
            return disk_bytes, disk_bytes - embd_ram, embd_ram

        raise ValueError(
            f"Unknown weight_profile '{weight_profile}'. "
            "Valid: q8_0, nope_q6k_max, nope_hybrid, ora_3.1bpw, bf16"
        )

    def calculate(
        self,
        *,
        weight_profile: str = "q8_0",
        kv_pool_tokens: int = 98304,
        parallel_slots: int = 6,
        cache_type_k: str = "q8_0",
        cache_type_v: str = "q8_0",
        batch_size: int = 1024,
        ubatch_size: int = 256,
        use_dflash: bool = True,
        draft_cache_type: str = "q8_0",
        draft_ubatch: int = 128,
        swa_full: bool = False,
        swa_checkpoints: int = 16,
        cache_ram_mib: int = 6144,
        offload_mmproj: bool = False,
        nvme_l4_tokens: int = 0,
        nvme_block_tokens: int = 64,
        weight_bytes_override: Optional[int] = None,
        token_embd_on_cpu: bool = True,
    ) -> StrataArenaReport:
        if kv_pool_tokens <= 0 or kv_pool_tokens % 256 != 0:
            raise ValueError(f"kv_pool_tokens ({kv_pool_tokens}) must be positive and a multiple of 256.")
        if parallel_slots < 1:
            raise ValueError(f"parallel_slots ({parallel_slots}) must be >= 1.")

        disk_bytes, vram_weights_bytes, ram_token_embd_bytes = self.estimate_weight_bytes(
            weight_profile,
            weight_bytes_override=weight_bytes_override,
            token_embd_on_cpu=token_embd_on_cpu,
        )

        kv_per_tok_layer = self.kv_bytes_per_token_per_layer(cache_type_k, cache_type_v)
        bytes_per_global_tok = self.arch.num_global_nope_layers * kv_per_tok_layer
        bytes_per_swa_tok = self.arch.num_swa_layers * kv_per_tok_layer

        # 13 Global NoPE layers scale linearly with kv_pool_tokens
        vram_global_nope_kv_bytes = kv_pool_tokens * bytes_per_global_tok

        # 39 SWA layers:
        #   - default (--swa-full off): unified ring of parallel_slots * (sliding_window + ubatch_size) cells
        #   - --swa-full on: full kv_pool_tokens across all 39 SWA layers
        if swa_full:
            swa_cells = kv_pool_tokens
        else:
            swa_cells = min(kv_pool_tokens, parallel_slots * (self.arch.sliding_window + ubatch_size))
        vram_swa_kv_bytes = swa_cells * bytes_per_swa_tok

        # DFlash2 draft model + draft KV cache + draft scratch buffer
        if use_dflash:
            vram_dflash_weights_bytes = MEASURED_DFLASH_BYTES
            # Draft model uses 5 lightweight attention layers, same KV head geometry
            draft_layers = 5
            draft_kv_per_tok_layer = self.kv_bytes_per_token_per_layer(draft_cache_type, draft_cache_type)
            # Draft KV tracks active sliding window per slot (up to 4096 cells/slot)
            draft_kv_bytes = parallel_slots * 4096 * draft_layers * draft_kv_per_tok_layer
            draft_scratch_bytes = (64 + (draft_ubatch // 4)) * MIB  # ~96 MiB @ ubatch=128
            vram_dflash_kv_and_scratch_bytes = draft_kv_bytes + draft_scratch_bytes
        else:
            vram_dflash_weights_bytes = 0
            vram_dflash_kv_and_scratch_bytes = 0

        # Vision projector (mmproj-glimmer-bf16.gguf): kept on CPU via --no-mmproj-offload
        if offload_mmproj:
            vram_mmproj_bytes = MEASURED_MMPROJ_BF16_BYTES
            ram_mmproj_bytes = 0
        else:
            vram_mmproj_bytes = 0
            ram_mmproj_bytes = MEASURED_MMPROJ_BF16_BYTES

        # CUDA context + FlashAttention compute graph + batch activations
        # Calibrated against measured RTX 5090 b13468 runs (np1 -> np4 -> np6 scaling)
        base_cuda_ctx = 420 * MIB
        batch_act_bytes = int((batch_size * 0.12 + ubatch_size * 0.45) * MIB)  # ~238 MiB @ b1024 ub256
        slot_graph_bytes = parallel_slots * 24 * MIB
        vram_compute_and_cuda_bytes = base_cuda_ctx + batch_act_bytes + slot_graph_bytes

        vram_total_bytes = (
            vram_weights_bytes
            + vram_global_nope_kv_bytes
            + vram_swa_kv_bytes
            + vram_dflash_weights_bytes
            + vram_dflash_kv_and_scratch_bytes
            + vram_mmproj_bytes
            + vram_compute_and_cuda_bytes
        )

        # Host RAM arena accounting:
        # SWA checkpoints live in host RAM: up to swa_checkpoints snapshots of 39 SWA layers * 2048 tokens
        ram_swa_checkpoints_bytes = swa_checkpoints * self.arch.sliding_window * bytes_per_swa_tok
        ram_prompt_cache_bytes = cache_ram_mib * MIB

        # Optional Tier 2 NVMe HorizonKV L4 accounting (13 Global NoPE layers, INT8 + 4K aligned blocks)
        if nvme_l4_tokens > 0:
            num_blocks = math.ceil(nvme_l4_tokens / nvme_block_tokens)
            # Each block per layer: INT8 K + INT8 V + 4K header/scales/DC-Box metadata, aligned to 4096B
            raw_kv = 2 * nvme_block_tokens * self.arch.kv_elements_per_token_per_layer_single
            meta = 4096
            slot_stride = ((raw_kv + meta + 4095) // 4096) * 4096
            nvme_l4_archive_bytes = num_blocks * self.arch.num_global_nope_layers * slot_stride
            # DC-Box RAM index: k_min + k_max FP32 per block per layer = 2 * 256 * 4 = 2048 B
            nvme_l4_dcbox_index_ram_bytes = (
                num_blocks * self.arch.num_global_nope_layers
                * 2 * self.arch.kv_elements_per_token_per_layer_single * 4
            )
        else:
            nvme_l4_archive_bytes = 0
            nvme_l4_dcbox_index_ram_bytes = 0

        ram_total_bytes = (
            ram_token_embd_bytes
            + ram_mmproj_bytes
            + ram_swa_checkpoints_bytes
            + ram_prompt_cache_bytes
            + nvme_l4_dcbox_index_ram_bytes
        )

        vram_total_mib = vram_total_bytes / MIB
        vram_headroom_mib = self.vram_ceiling_mib - vram_total_mib
        wddm_safe_headroom_mib = self.wddm_safe_cap_mib - vram_total_mib

        # Solve maximum safe kv_pool_tokens (rounded down to multiple of 256) inside wddm_safe_cap_mib
        fixed_vram_bytes = (
            vram_weights_bytes
            + (0 if swa_full else vram_swa_kv_bytes)
            + vram_dflash_weights_bytes
            + vram_dflash_kv_and_scratch_bytes
            + vram_mmproj_bytes
            + vram_compute_and_cuda_bytes
        )
        per_tok_growth = (bytes_per_global_tok + bytes_per_swa_tok) if swa_full else bytes_per_global_tok
        avail_for_kv = (self.wddm_safe_cap_mib * MIB) - fixed_vram_bytes
        if avail_for_kv <= 0:
            max_safe_kv = 0
        else:
            raw_toks = avail_for_kv // per_tok_growth
            max_safe_kv = min(self.arch.max_position_embeddings, (raw_toks // 256) * 256)

        return StrataArenaReport(
            weight_profile=weight_profile,
            kv_pool_tokens=kv_pool_tokens,
            parallel_slots=parallel_slots,
            cache_type_k=cache_type_k,
            cache_type_v=cache_type_v,
            use_dflash=use_dflash,
            draft_cache_type=draft_cache_type,
            swa_full=swa_full,
            offload_mmproj=offload_mmproj,
            vram_ceiling_mib=self.vram_ceiling_mib,
            wddm_safe_cap_mib=self.wddm_safe_cap_mib,
            model_disk_bytes=disk_bytes,
            vram_weights_bytes=vram_weights_bytes,
            vram_global_nope_kv_bytes=vram_global_nope_kv_bytes,
            vram_swa_kv_bytes=vram_swa_kv_bytes,
            vram_dflash_weights_bytes=vram_dflash_weights_bytes,
            vram_dflash_kv_and_scratch_bytes=vram_dflash_kv_and_scratch_bytes,
            vram_mmproj_bytes=vram_mmproj_bytes,
            vram_compute_and_cuda_bytes=vram_compute_and_cuda_bytes,
            vram_total_bytes=vram_total_bytes,
            ram_token_embd_bytes=ram_token_embd_bytes,
            ram_mmproj_bytes=ram_mmproj_bytes,
            ram_swa_checkpoints_bytes=ram_swa_checkpoints_bytes,
            ram_prompt_cache_bytes=ram_prompt_cache_bytes,
            ram_total_bytes=ram_total_bytes,
            nvme_l4_tokens=nvme_l4_tokens,
            nvme_l4_archive_bytes=nvme_l4_archive_bytes,
            nvme_l4_dcbox_index_ram_bytes=nvme_l4_dcbox_index_ram_bytes,
            vram_total_mib=round(vram_total_mib, 2),
            vram_headroom_mib=round(vram_headroom_mib, 2),
            wddm_safe_headroom_mib=round(wddm_safe_headroom_mib, 2),
            fits_vram_ceiling=vram_total_mib <= self.vram_ceiling_mib,
            fits_wddm_safe_cap=vram_total_mib <= self.wddm_safe_cap_mib,
            max_safe_kv_pool_tokens=int(max_safe_kv),
            bytes_per_global_kv_token=bytes_per_global_tok,
            bytes_per_swa_kv_token=bytes_per_swa_tok,
        )

    def build_matrix(
        self,
        *,
        profiles: Sequence[str] = ("q8_0", "nope_q6k_max", "nope_hybrid", "ora_3.1bpw"),
        kv_pools: Sequence[int] = (98304, 131072, 196608, 262144, 524288),
        kv_types: Sequence[str] = ("f16", "q8_0", "q4_0"),
        parallel_slots: int = 6,
        use_dflash: bool = True,
    ) -> List[StrataArenaReport]:
        reports: List[StrataArenaReport] = []
        for prof in profiles:
            for pool in kv_pools:
                for kt in kv_types:
                    reports.append(
                        self.calculate(
                            weight_profile=prof,
                            kv_pool_tokens=pool,
                            parallel_slots=parallel_slots,
                            cache_type_k=kt,
                            cache_type_v=kt,
                            use_dflash=use_dflash,
                            draft_cache_type="q8_0",
                        )
                    )
        return reports


def format_matrix_markdown(reports: Sequence[StrataArenaReport]) -> str:
    lines = [
        "| Weight Profile | KV Pool | KV Type | Total VRAM (MiB) | Ceiling Headroom (MiB) | WDDM Safe? | Max Safe KV |",
        "|---|---:|---|---:|---:|:---:|---:|",
    ]
    for r in reports:
        safe = "YES" if r.fits_wddm_safe_cap else ("TIGHT" if r.fits_vram_ceiling else "OVERFLOW")
        lines.append(
            f"| {r.weight_profile} | {r.kv_pool_tokens:,} | {r.cache_type_k}/{r.cache_type_v} "
            f"| {r.vram_total_mib:,.1f} | {r.vram_headroom_mib:+,.1f} | {safe} | {r.max_safe_kv_pool_tokens:,} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    calc = StrataArenaCalculator()
    matrix = calc.build_matrix(kv_types=("f16", "q8_0", "q4_0"))
    print(f"Glimmer arch loaded from: {calc.arch.source_path}")
    print(
        f"Layers: {calc.arch.num_hidden_layers} = "
        f"{calc.arch.num_swa_layers} SWA (w={calc.arch.sliding_window}) + "
        f"{calc.arch.num_global_nope_layers} Global NoPE {list(calc.arch.global_nope_layers)}"
    )
    print(format_matrix_markdown(matrix))
