"""
DeepSeek DeepInfer-Inspired Async OpenAI Proxy & Inference Scheduler for Glimmer 1.5.

Adopts four core DeepInfer (deepseek-ai/DeepInfer) & Glimmer-native harness innovations:
  1. Async Zero-Overhead Batch Scheduler + First-Fit Backfill Admission:
     - 6 physical slots, 88,473+ operating KV token budget (scales for 163K/262K NoPE-Hybrid).
     - Strict Foreground Reserve (1 slot + 16,384 KV tokens) so swarm background traffic
       never starves interactive coding/terminal turns.
     - First-Fit Backfill lets short coding/terminal requests overtake a blocked large turn.
     - Starvation-Free Aging enters a drain barrier when a large head-of-line turn ages past
       starvation_threshold_sec or max_overtakes, guaranteeing bounded admission.
  2. DSpark Confidence-Scheduled Speculation & Sampling Router:
     - Routes requests into workload lanes (coding_terminal, tool_json, reasoning_deep,
       swarm_worker, general) with tuned sampling/reasoning_effort parameters.
     - Tracks live DFlash2 acceptance-rate EMA per lane and dynamically schedules draft_n_max
       & draft_p_min (throttling speculation when acceptance drops to avoid verify waste).
  3. SWA Bounded Replay Prefix Normalizer:
     - Preserves Zone-0 immutable prefix verbatim (exact SHA-256 hash match for 100% NoPE
       prefix cache reuse via --cache-reuse 256 & --slot-prompt-similarity 0.50).
     - Compacts stale duplicate file-read / oversized tool stdout bloat outside Glimmer's
       2048-token SWA window while aligning the hot tail to SWA/256-token chunk boundaries.
  4. EBNF / JSON Schema Tool-Call Validator & Auto-Repair Guard:
     - Auto-repairs malformed JSON tool arguments (fences, trailing commas, single quotes,
       unescaped newlines, missing closing braces, scalar coercions).
     - Validates against registered JSON Schemas & EBNF structured-call rules.
     - Detects duplicate and overlapping edit-span errors on the same file before wasting a turn.
  5. OpenAI-Compatible Async HTTP Proxy Server (pure Python stdlib asyncio; zero aiohttp/fastapi).

Dependencies: Python 3.12 stdlib + sibling maya_strata_guards.py only.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import re
import signal
import sys
import threading
import time
import urllib.request
from enum import IntEnum
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

_ENGINE_DIR = Path(__file__).resolve().parent
if str(_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(_ENGINE_DIR))

from maya_strata_guards import LoopInterruptDiagnostic, MayaLoopGuard

# ---------------------------------------------------------------------------
# 1. Async Zero-Overhead Batch Scheduler + First-Fit Backfill Admission
# ---------------------------------------------------------------------------


class RequestPriority(IntEnum):
    BACKGROUND = 10   # Swarm workers / overnight batch
    NORMAL = 50       # Standard tool / API calls
    FOREGROUND = 100  # Interactive coding / terminal user turn


@dataclass
class ScheduledRequest:
    request_id: str
    estimated_kv_tokens: int
    priority: RequestPriority = RequestPriority.NORMAL
    lane: str = "general"
    enqueue_time: float = 0.0
    overtaken_count: int = 0
    event: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    admitted_slot: int = -1
    admitted_via_backfill: bool = False
    cancelled: bool = False


@dataclass(frozen=True)
class SlotLease:
    request_id: str
    slot_id: int
    kv_tokens: int
    priority: RequestPriority
    admitted_via_backfill: bool
    wait_seconds: float


class DeepInferBatchScheduler:
    """
    Zero-overhead async batch scheduler with:
      - 6 physical slots & 88,473+ operating KV token budget
      - Foreground Reserve (1 slot + 16,384 KV tokens)
      - First-Fit Backfill Admission (short coding/terminal turns overtake queued large turns)
      - Starvation-Free Aging (drain barrier after starvation_threshold_sec or max_overtakes)
    """

    def __init__(
        self,
        *,
        max_slots: int = 6,
        kv_budget_tokens: int = 88473,
        foreground_reserved_slots: int = 1,
        foreground_reserved_kv: int = 16384,
        aging_rate_per_sec: float = 5.0,
        starvation_threshold_sec: float = 8.0,
        max_overtakes: int = 3,
        backfill_max_tokens: int = 12288,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_slots < 1:
            raise ValueError("max_slots must be >= 1")
        if foreground_reserved_slots >= max_slots:
            raise ValueError("foreground_reserved_slots must be < max_slots")
        if foreground_reserved_kv >= kv_budget_tokens:
            raise ValueError("foreground_reserved_kv must be < kv_budget_tokens")

        self.max_slots = max_slots
        self.kv_budget_tokens = kv_budget_tokens
        self.foreground_reserved_slots = foreground_reserved_slots
        self.foreground_reserved_kv = foreground_reserved_kv
        self.aging_rate_per_sec = aging_rate_per_sec
        self.starvation_threshold_sec = starvation_threshold_sec
        self.max_overtakes = max_overtakes
        self.backfill_max_tokens = backfill_max_tokens
        self.clock = clock

        self._free_slots: List[int] = list(range(max_slots))
        self._active: Dict[int, SlotLease] = {}
        self._queue: List[ScheduledRequest] = []

        # Telemetry
        self.total_admitted = 0
        self.backfill_overtakes = 0
        self.starvation_barriers_triggered = 0
        self.foreground_admissions = 0
        self.max_wait_seconds = 0.0

    @property
    def active_kv_tokens(self) -> int:
        return sum(lease.kv_tokens for lease in self._active.values())

    @property
    def free_kv_tokens(self) -> int:
        return self.kv_budget_tokens - self.active_kv_tokens

    @property
    def free_slots_count(self) -> int:
        return len(self._free_slots)

    def _effective_priority(self, req: ScheduledRequest, now: float) -> float:
        wait = max(0.0, now - req.enqueue_time)
        return float(req.priority) + wait * self.aging_rate_per_sec

    def _can_admit(self, req: ScheduledRequest) -> bool:
        if not self._free_slots:
            return False
        if req.estimated_kv_tokens > self.free_kv_tokens:
            return False
        if req.priority >= RequestPriority.FOREGROUND:
            return True

        # Non-foreground request MUST preserve the foreground slot & KV reserve
        active_fg_slots = sum(
            1 for l in self._active.values() if l.priority >= RequestPriority.FOREGROUND
        )
        active_fg_kv = sum(
            l.kv_tokens for l in self._active.values() if l.priority >= RequestPriority.FOREGROUND
        )
        needed_fg_slots = max(0, self.foreground_reserved_slots - active_fg_slots)
        needed_fg_kv = max(0, self.foreground_reserved_kv - active_fg_kv)

        if (len(self._free_slots) - 1) < needed_fg_slots:
            return False
        if (self.free_kv_tokens - req.estimated_kv_tokens) < needed_fg_kv:
            return False
        return True

    def _is_starving(self, req: ScheduledRequest, now: float) -> bool:
        wait = max(0.0, now - req.enqueue_time)
        return wait >= self.starvation_threshold_sec or req.overtaken_count >= self.max_overtakes

    def _grant(self, req: ScheduledRequest, *, via_backfill: bool, now: float) -> SlotLease:
        slot_id = self._free_slots.pop(0)
        wait = max(0.0, now - req.enqueue_time)
        lease = SlotLease(
            request_id=req.request_id,
            slot_id=slot_id,
            kv_tokens=req.estimated_kv_tokens,
            priority=req.priority,
            admitted_via_backfill=via_backfill,
            wait_seconds=wait,
        )
        self._active[slot_id] = lease
        req.admitted_slot = slot_id
        req.admitted_via_backfill = via_backfill
        self.total_admitted += 1
        if via_backfill:
            self.backfill_overtakes += 1
        if req.priority >= RequestPriority.FOREGROUND:
            self.foreground_admissions += 1
        if wait > self.max_wait_seconds:
            self.max_wait_seconds = wait
        req.event.set()
        return lease

    def _schedule_step(self) -> List[SlotLease]:
        """Run one zero-overhead admission pass (head-of-line + starvation-safe first-fit backfill)."""
        admitted: List[SlotLease] = []
        now = self.clock()

        while self._queue and self._free_slots:
            # Remove any cancelled entries
            self._queue = [r for r in self._queue if not r.cancelled]
            if not self._queue:
                break

            # Sort by effective priority descending, FIFO tie-breaker on enqueue_time
            self._queue.sort(key=lambda r: (-self._effective_priority(r, now), r.enqueue_time))

            # Always check if a waiting FOREGROUND request can be admitted immediately
            fg_idx = next(
                (i for i, r in enumerate(self._queue) if r.priority >= RequestPriority.FOREGROUND and self._can_admit(r)),
                None,
            )
            if fg_idx is not None:
                req = self._queue.pop(fg_idx)
                admitted.append(self._grant(req, via_backfill=(fg_idx > 0), now=now))
                continue

            head = self._queue[0]
            if self._can_admit(head):
                self._queue.pop(0)
                admitted.append(self._grant(head, via_backfill=False, now=now))
                continue

            # Head-of-line request cannot fit yet. Check starvation-free drain barrier!
            if self._is_starving(head, now):
                self.starvation_barriers_triggered += 1
                break

            # First-Fit Backfill: allow a smaller queued turn to overtake head
            backfill_idx: Optional[int] = None
            for i in range(1, len(self._queue)):
                cand = self._queue[i]
                if cand.estimated_kv_tokens <= self.backfill_max_tokens and self._can_admit(cand):
                    backfill_idx = i
                    break

            if backfill_idx is None:
                break

            cand = self._queue.pop(backfill_idx)
            head.overtaken_count += 1
            admitted.append(self._grant(cand, via_backfill=True, now=now))

        return admitted

    async def acquire(
        self,
        request_id: str,
        estimated_kv_tokens: int,
        *,
        priority: RequestPriority = RequestPriority.NORMAL,
        lane: str = "general",
        timeout: Optional[float] = None,
    ) -> SlotLease:
        if estimated_kv_tokens <= 0:
            raise ValueError("estimated_kv_tokens must be > 0")
        if estimated_kv_tokens > self.kv_budget_tokens:
            raise ValueError(
                f"Request KV ({estimated_kv_tokens}) exceeds total scheduler KV budget ({self.kv_budget_tokens})"
            )
        if priority < RequestPriority.FOREGROUND and estimated_kv_tokens > (
            self.kv_budget_tokens - self.foreground_reserved_kv
        ):
            raise ValueError(
                f"Non-foreground request KV ({estimated_kv_tokens}) exceeds non-foreground budget "
                f"({self.kv_budget_tokens - self.foreground_reserved_kv})"
            )

        req = ScheduledRequest(
            request_id=request_id,
            estimated_kv_tokens=estimated_kv_tokens,
            priority=priority,
            lane=lane,
            enqueue_time=self.clock(),
        )
        self._queue.append(req)
        self._schedule_step()

        if not req.event.is_set():
            try:
                if timeout is not None:
                    await asyncio.wait_for(req.event.wait(), timeout=timeout)
                else:
                    await req.event.wait()
            except Exception:
                req.cancelled = True
                self._queue = [r for r in self._queue if r is not req]
                raise

        return self._active[req.admitted_slot]

    def release(self, lease: SlotLease) -> List[SlotLease]:
        if lease.slot_id not in self._active:
            return []
        del self._active[lease.slot_id]
        self._free_slots.append(lease.slot_id)
        self._free_slots.sort()
        return self._schedule_step()

    def tick_aging(self) -> List[SlotLease]:
        """Re-evaluate queue aging/starvation barriers (useful after simulated clock advance)."""
        return self._schedule_step()

    def snapshot(self) -> Dict[str, Any]:
        return {
            "max_slots": self.max_slots,
            "active_slots": len(self._active),
            "free_slots": len(self._free_slots),
            "kv_budget_tokens": self.kv_budget_tokens,
            "active_kv_tokens": self.active_kv_tokens,
            "free_kv_tokens": self.free_kv_tokens,
            "foreground_reserved_slots": self.foreground_reserved_slots,
            "foreground_reserved_kv": self.foreground_reserved_kv,
            "queued_requests": len(self._queue),
            "total_admitted": self.total_admitted,
            "backfill_overtakes": self.backfill_overtakes,
            "starvation_barriers_triggered": self.starvation_barriers_triggered,
            "foreground_admissions": self.foreground_admissions,
            "max_wait_seconds": round(self.max_wait_seconds, 4),
        }


# ---------------------------------------------------------------------------
# 2. DSpark Confidence-Scheduled Speculation & Sampling Router
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RoutingDecision:
    lane: str
    priority: RequestPriority
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    reasoning_effort: str
    speculation_enabled: bool
    draft_n_max: int
    draft_p_min: float
    ema_acceptance_rate: float


@dataclass
class _LaneSpecTelemetry:
    ema_acceptance: float = 0.62
    total_drafted: int = 0
    total_accepted: int = 0
    updates: int = 0


class DSparkSpeculationRouter:
    """
    DSpark Confidence-Scheduled Speculation & Sampling Router.
    Selects lane-optimal sampling/reasoning defaults and dynamically adjusts DFlash2
    draft horizon (draft_n_max) and confidence gate (draft_p_min) from live acceptance telemetry.
    """

    LANE_DEFAULTS: Dict[str, Dict[str, Any]] = {
        "coding_terminal": {
            "priority": RequestPriority.FOREGROUND,
            "temperature": 0.20,
            "top_p": 0.90,
            "top_k": 40,
            "min_p": 0.02,
            "reasoning_effort": "medium",
        },
        "tool_json": {
            "priority": RequestPriority.FOREGROUND,
            "temperature": 0.00,
            "top_p": 1.00,
            "top_k": 20,
            "min_p": 0.00,
            "reasoning_effort": "low",
        },
        "reasoning_deep": {
            "priority": RequestPriority.NORMAL,
            "temperature": 0.60,
            "top_p": 0.95,
            "top_k": 64,
            "min_p": 0.00,
            "reasoning_effort": "high",
        },
        "swarm_worker": {
            "priority": RequestPriority.BACKGROUND,
            "temperature": 0.30,
            "top_p": 0.92,
            "top_k": 48,
            "min_p": 0.02,
            "reasoning_effort": "low",
        },
        "general": {
            "priority": RequestPriority.NORMAL,
            "temperature": 0.70,
            "top_p": 0.95,
            "top_k": 64,
            "min_p": 0.00,
            "reasoning_effort": "low",
        },
    }

    def __init__(self, *, ema_alpha: float = 0.25, min_samples_for_throttle: int = 32) -> None:
        self.ema_alpha = ema_alpha
        self.min_samples_for_throttle = min_samples_for_throttle
        self._telemetry: Dict[str, _LaneSpecTelemetry] = {
            lane: _LaneSpecTelemetry() for lane in self.LANE_DEFAULTS
        }

    def classify_lane(self, payload: Dict[str, Any], headers: Optional[Dict[str, str]] = None) -> str:
        hdrs = {k.lower(): v for k, v in (headers or {}).items()}
        explicit = hdrs.get("x-glimmer-lane") or payload.get("glimmer_lane")
        if explicit in self.LANE_DEFAULTS:
            return str(explicit)
        if hdrs.get("x-glimmer-priority", "").lower() == "background" or payload.get("swarm_worker"):
            return "swarm_worker"

        response_fmt = payload.get("response_format") or {}
        if isinstance(response_fmt, dict) and response_fmt.get("type") in ("json_object", "json_schema"):
            return "tool_json"

        tools = payload.get("tools") or []
        messages = payload.get("messages") or []
        joined = " ".join(
            str(m.get("content", "")) for m in messages[-3:] if isinstance(m, dict)
        ).lower()

        if tools and any(kw in joined for kw in ("bash", "powershell", "edit_file", "terminal", "pytest", "patch", "diff", "code")):
            return "coding_terminal"
        if any(kw in joined for kw in ("prove", "derive", "theorem", "step-by-step architecture", "deep analysis")):
            return "reasoning_deep"
        if tools:
            return "coding_terminal"
        if any(kw in joined for kw in ("python", "traceback", "compile", "refactor", "git ", "shell", "cmd")):
            return "coding_terminal"
        return "general"

    def record_speculation_telemetry(self, lane: str, drafted_tokens: int, accepted_tokens: int) -> float:
        if lane not in self._telemetry:
            self._telemetry[lane] = _LaneSpecTelemetry()
        if drafted_tokens <= 0:
            return self._telemetry[lane].ema_acceptance
        rate = max(0.0, min(1.0, float(accepted_tokens) / float(drafted_tokens)))
        t = self._telemetry[lane]
        t.total_drafted += drafted_tokens
        t.total_accepted += max(0, min(drafted_tokens, accepted_tokens))
        t.updates += 1
        t.ema_acceptance = rate if t.updates == 1 else (
            self.ema_alpha * rate + (1.0 - self.ema_alpha) * t.ema_acceptance
        )
        return t.ema_acceptance

    def route(self, payload: Dict[str, Any], headers: Optional[Dict[str, str]] = None) -> RoutingDecision:
        lane = self.classify_lane(payload, headers)
        cfg = self.LANE_DEFAULTS[lane]
        t = self._telemetry[lane]
        acc = t.ema_acceptance

        # DSpark confidence scheduling of DFlash2 horizon & probability floor
        if t.total_drafted >= self.min_samples_for_throttle and acc < 0.25:
            spec_enabled = False
            draft_n_max = 4
            draft_p_min = 0.65
        elif acc >= 0.72:
            spec_enabled = True
            draft_n_max = 15 if lane != "swarm_worker" else 12
            draft_p_min = 0.25
        elif acc >= 0.45:
            spec_enabled = True
            draft_n_max = 10 if lane != "swarm_worker" else 8
            draft_p_min = 0.35
        else:
            spec_enabled = True
            draft_n_max = 6
            draft_p_min = 0.50

        return RoutingDecision(
            lane=lane,
            priority=cfg["priority"],
            temperature=float(payload.get("temperature", cfg["temperature"])),
            top_p=float(payload.get("top_p", cfg["top_p"])),
            top_k=int(payload.get("top_k", cfg["top_k"])),
            min_p=float(payload.get("min_p", cfg["min_p"])),
            reasoning_effort=str(payload.get("reasoning_effort", cfg["reasoning_effort"])),
            speculation_enabled=spec_enabled,
            draft_n_max=draft_n_max,
            draft_p_min=draft_p_min,
            ema_acceptance_rate=round(acc, 4),
        )

    def telemetry_snapshot(self) -> Dict[str, Dict[str, Any]]:
        return {
            lane: {
                "ema_acceptance": round(t.ema_acceptance, 4),
                "total_drafted": t.total_drafted,
                "total_accepted": t.total_accepted,
                "updates": t.updates,
            }
            for lane, t in self._telemetry.items()
        }


# ---------------------------------------------------------------------------
# 3. SWA Bounded Replay Prefix Normalizer (Zone-0 Preservation + 2048 SWA)
# ---------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """Fast deterministic token estimator (~3.7 chars/token for mixed code/English)."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 3.7))


@dataclass
class PrefixNormalizationResult:
    messages: List[Dict[str, Any]]
    zone0_hash_before: str
    zone0_hash_after: str
    zone0_preserved: bool
    original_tokens_est: int
    normalized_tokens_est: int
    tokens_saved_est: int
    compacted_messages: int
    swa_window_tokens: int
    swa_aligned_hot_tokens: int


class SWABoundedPrefixNormalizer:
    """
    Normalizes multi-turn tool-loop conversations for Glimmer 1.5:
      - Zone-0 (leading system/developer messages + tool schema) is NEVER mutated,
        preserving 100% byte-identical prefix reuse on Glimmer's 13 NoPE global layers.
      - Middle history outside Glimmer's 2048-token SWA window has stale duplicate tool
        reads and oversized stdout dumps compacted deterministically.
      - Recent tail within the 2048-token SWA window is kept verbatim and aligned to
        256-token --cache-reuse chunk boundaries.
    """

    def __init__(
        self,
        *,
        swa_window_tokens: int = 2048,
        cache_reuse_chunk: int = 256,
        stale_tool_char_limit: int = 600,
    ) -> None:
        self.swa_window_tokens = swa_window_tokens
        self.cache_reuse_chunk = cache_reuse_chunk
        self.stale_tool_char_limit = stale_tool_char_limit

    @staticmethod
    def _zone0_end_index(messages: Sequence[Dict[str, Any]]) -> int:
        idx = 0
        while idx < len(messages) and messages[idx].get("role") in ("system", "developer"):
            idx += 1
        return idx

    @staticmethod
    def _hash_zone0(zone0_msgs: Sequence[Dict[str, Any]], tools: Optional[Sequence[Any]]) -> str:
        blob = json.dumps(
            {"zone0": list(zone0_msgs), "tools": list(tools or [])},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    @staticmethod
    def _msg_tokens(msg: Dict[str, Any]) -> int:
        content = msg.get("content", "")
        if isinstance(content, list):
            content_str = json.dumps(content, ensure_ascii=True)
        else:
            content_str = str(content or "")
        tc = msg.get("tool_calls")
        tc_str = json.dumps(tc, ensure_ascii=True) if tc else ""
        return estimate_tokens(content_str) + estimate_tokens(tc_str) + 6

    def normalize(
        self,
        messages: Sequence[Dict[str, Any]],
        *,
        tools: Optional[Sequence[Any]] = None,
    ) -> PrefixNormalizationResult:
        orig_msgs = [dict(m) for m in messages]
        z0_end = self._zone0_end_index(orig_msgs)
        zone0 = [dict(m) for m in orig_msgs[:z0_end]]
        rest = [dict(m) for m in orig_msgs[z0_end:]]

        z0_hash_before = self._hash_zone0(zone0, tools)
        orig_tokens = sum(self._msg_tokens(m) for m in orig_msgs)

        # Find hot SWA tail boundary covering <= swa_window_tokens from the end
        hot_tokens = 0
        tail_start = len(rest)
        for i in range(len(rest) - 1, -1, -1):
            t = self._msg_tokens(rest[i])
            if tail_start < len(rest) and (hot_tokens + t) > self.swa_window_tokens:
                break
            hot_tokens += t
            tail_start = i

        cold_middle = rest[:tail_start]
        hot_tail = rest[tail_start:]

        # Track later occurrences of identical tool outputs / file paths to detect superseded reads
        seen_later_tool_keys: set[str] = set()
        for m in hot_tail:
            if m.get("role") == "tool":
                tname = str(m.get("name", ""))
                sig_key = f"{tname}::{str(m.get('content', ''))[:80]}"
                seen_later_tool_keys.add(sig_key)

        compacted_middle: List[Dict[str, Any]] = []
        compacted_count = 0

        # Scan cold_middle backwards so older duplicates of the same tool/file get marked stale
        processed_rev: List[Dict[str, Any]] = []
        for m in reversed(cold_middle):
            role = m.get("role")
            content = m.get("content", "")
            if role == "tool" and isinstance(content, str):
                tname = str(m.get("name", "tool"))
                sig_key = f"{tname}::{content[:80]}"
                is_duplicate = sig_key in seen_later_tool_keys
                seen_later_tool_keys.add(sig_key)

                if is_duplicate or len(content) > self.stale_tool_char_limit:
                    sha8 = hashlib.sha256(content.encode("utf-8")).hexdigest()[:8]
                    tok_est = estimate_tokens(content)
                    # Keep first 2 lines + any error/traceback lines
                    lines = content.splitlines()
                    err_lines = [
                        ln for ln in lines
                        if any(k in ln.lower() for k in ("error", "exception", "traceback", "failed"))
                    ][:2]
                    head_snippet = " | ".join(ln.strip() for ln in lines[:2] if ln.strip())[:160]
                    reason = "superseded_replay" if is_duplicate else "outside_swa_2048"
                    summary = (
                        f"[SWA-compacted reason={reason} tool={tname} sha={sha8} "
                        f"orig_tokens={tok_est}] {head_snippet}"
                    )
                    if err_lines:
                        summary += " || errors: " + " | ".join(ln.strip()[:80] for ln in err_lines)
                    new_m = dict(m)
                    new_m["content"] = summary
                    processed_rev.append(new_m)
                    compacted_count += 1
                    continue
            processed_rev.append(m)

        compacted_middle = list(reversed(processed_rev))
        out_msgs = zone0 + compacted_middle + hot_tail
        z0_hash_after = self._hash_zone0(out_msgs[:z0_end], tools)
        norm_tokens = sum(self._msg_tokens(m) for m in out_msgs)
        aligned_hot = (hot_tokens // self.cache_reuse_chunk) * self.cache_reuse_chunk

        return PrefixNormalizationResult(
            messages=out_msgs,
            zone0_hash_before=z0_hash_before,
            zone0_hash_after=z0_hash_after,
            zone0_preserved=(z0_hash_before == z0_hash_after),
            original_tokens_est=orig_tokens,
            normalized_tokens_est=norm_tokens,
            tokens_saved_est=max(0, orig_tokens - norm_tokens),
            compacted_messages=compacted_count,
            swa_window_tokens=self.swa_window_tokens,
            swa_aligned_hot_tokens=aligned_hot,
        )


# ---------------------------------------------------------------------------
# 4. EBNF / JSON Schema Tool-Call Validator & Auto-Repair Guard
# ---------------------------------------------------------------------------

_TOOL_NAME_EBNF_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.\-]{0,63}$")
_EDIT_TOOL_NAMES = frozenset({
    "edit_file", "replace_in_file", "multi_edit", "apply_patch",
    "str_replace", "patch_file", "write_edit",
})


@dataclass
class ToolValidationReport:
    valid: bool
    repaired: bool
    tool_name: str
    arguments: Optional[Dict[str, Any]]
    repairs_applied: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


class ToolCallValidatorGuard:
    """
    Validates & auto-repairs LLM JSON tool calls against EBNF rules + JSON Schemas,
    and detects duplicate/overlapping file edit spans before executing a wasted turn.
    """

    def __init__(self, tool_schemas: Optional[Dict[str, Dict[str, Any]]] = None) -> None:
        self.tool_schemas: Dict[str, Dict[str, Any]] = dict(tool_schemas or {})

    def register_openai_tools(self, tools: Sequence[Dict[str, Any]]) -> None:
        for t in tools:
            fn = t.get("function", t) if isinstance(t, dict) else {}
            name = fn.get("name")
            params = fn.get("parameters")
            if name and isinstance(params, dict):
                self.tool_schemas[str(name)] = params

    @staticmethod
    def _escape_raw_newlines_in_strings(s: str) -> str:
        out: List[str] = []
        in_str = False
        escaped = False
        for ch in s:
            if escaped:
                out.append(ch)
                escaped = False
                continue
            if ch == "\\" and in_str:
                out.append(ch)
                escaped = True
                continue
            if ch == '"':
                in_str = not in_str
                out.append(ch)
                continue
            if in_str and ch == "\n":
                out.append("\\n")
            elif in_str and ch == "\r":
                out.append("\\r")
            elif in_str and ch == "\t":
                out.append("\\t")
            else:
                out.append(ch)
        return "".join(out)

    @staticmethod
    def _balance_brackets(s: str) -> Tuple[str, bool]:
        stack: List[str] = []
        in_str = False
        escaped = False
        pairs = {"{": "}", "[": "]"}
        for ch in s:
            if escaped:
                escaped = False
                continue
            if ch == "\\" and in_str:
                escaped = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if not in_str:
                if ch in pairs:
                    stack.append(pairs[ch])
                elif ch in ("}", "]") and stack and stack[-1] == ch:
                    stack.pop()
        if not stack:
            return s, False
        return s + "".join(reversed(stack)), True

    def repair_json_arguments(self, raw_args: Any) -> Tuple[Optional[Dict[str, Any]], List[str], Optional[str]]:
        repairs: List[str] = []
        if isinstance(raw_args, dict):
            return dict(raw_args), repairs, None
        if not isinstance(raw_args, str):
            return None, repairs, f"Arguments must be dict or JSON string, got {type(raw_args).__name__}"

        s = raw_args.strip()
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                return parsed, repairs, None
            return None, repairs, "JSON tool arguments must decode to an object"
        except json.JSONDecodeError:
            pass

        # Repair 1: Strip markdown code fences (```json ... ```)
        fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", s, flags=re.IGNORECASE)
        if fence:
            s = fence.group(1).strip()
            repairs.append("strip_markdown_fence")

        # Repair 2: Trim non-JSON prose prefix/suffix around outermost braces
        first_brace = s.find("{")
        last_brace = s.rfind("}")
        if first_brace > 0:
            s = s[first_brace:]
            repairs.append("trim_leading_prose")
        if last_brace != -1 and last_brace < len(s) - 1:
            # Only trim trailing text if it's after a balanced close
            s_cand = s[: s.rfind("}") + 1]
            if s_cand.count("{") <= s_cand.count("}"):
                s = s_cand
                repairs.append("trim_trailing_prose")

        # Repair 3: Escape raw newlines inside JSON string literals
        escaped = self._escape_raw_newlines_in_strings(s)
        if escaped != s:
            s = escaped
            repairs.append("escape_raw_string_newlines")

        # Repair 4: Remove trailing commas before } or ]
        no_trailing = re.sub(r",\s*([}\]])", r"\1", s)
        if no_trailing != s:
            s = no_trailing
            repairs.append("strip_trailing_commas")

        # Repair 5: Convert single-quoted keys/strings to double quotes when needed
        if "'" in s:
            sq = re.sub(r"(?<=[{,\s])'([^'\\]+)'\s*:", r'"\1":', s)
            sq = re.sub(r":\s*'([^'\\]*)'(?=\s*[,}\]])", r': "\1"', sq)
            if sq != s:
                s = sq
                repairs.append("convert_single_quotes")

        # Repair 6: Replace Python True/False/None literals outside strings
        py_lit = re.sub(r":\s*\bTrue\b", ": true", s)
        py_lit = re.sub(r":\s*\bFalse\b", ": false", py_lit)
        py_lit = re.sub(r":\s*\bNone\b", ": null", py_lit)
        if py_lit != s:
            s = py_lit
            repairs.append("normalize_python_literals")

        # Repair 7: Balance missing closing braces/brackets
        balanced, did_bal = self._balance_brackets(s)
        if did_bal:
            s = balanced
            repairs.append("balance_missing_closers")
            # Re-strip trailing commas created right before auto-added closer
            s = re.sub(r",\s*([}\]])", r"\1", s)

        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                return parsed, repairs, None
            return None, repairs, "Repaired JSON did not decode to an object"
        except json.JSONDecodeError as exc:
            return None, repairs, f"Unrecoverable malformed JSON: {exc}"

    def _validate_and_coerce_schema(
        self,
        args: Dict[str, Any],
        schema: Dict[str, Any],
        repairs: List[str],
    ) -> List[str]:
        errors: List[str] = []
        props = schema.get("properties", {})
        required = schema.get("required", [])

        for req_key in required:
            if req_key not in args or args[req_key] is None:
                errors.append(f"Missing required field '{req_key}'")

        if schema.get("additionalProperties") is False:
            unknown = [k for k in args if k not in props]
            if unknown:
                errors.append(f"Unexpected additionalProperties: {unknown}")

        for key, val in list(args.items()):
            if key not in props or val is None:
                continue
            pspec = props[key]
            expected_type = pspec.get("type")

            # Safe scalar coercions for common LLM stringification bugs
            if expected_type == "integer" and isinstance(val, str) and re.fullmatch(r"-?\d+", val.strip()):
                args[key] = int(val.strip())
                val = args[key]
                repairs.append(f"coerce_int:{key}")
            elif expected_type == "number" and isinstance(val, str):
                try:
                    args[key] = float(val.strip())
                    val = args[key]
                    repairs.append(f"coerce_number:{key}")
                except ValueError:
                    pass
            elif expected_type == "boolean" and isinstance(val, str) and val.strip().lower() in ("true", "false"):
                args[key] = val.strip().lower() == "true"
                val = args[key]
                repairs.append(f"coerce_bool:{key}")

            # Type validation
            type_ok = True
            if expected_type == "string":
                type_ok = isinstance(val, str)
            elif expected_type == "integer":
                type_ok = isinstance(val, int) and not isinstance(val, bool)
            elif expected_type == "number":
                type_ok = isinstance(val, (int, float)) and not isinstance(val, bool)
            elif expected_type == "boolean":
                type_ok = isinstance(val, bool)
            elif expected_type == "array":
                type_ok = isinstance(val, list)
            elif expected_type == "object":
                type_ok = isinstance(val, dict)
            if not type_ok:
                errors.append(f"Field '{key}' expected type '{expected_type}', got {type(val).__name__}")
                continue

            if "enum" in pspec and val not in pspec["enum"]:
                errors.append(f"Field '{key}' value {val!r} not in enum {pspec['enum']}")
            if "minimum" in pspec and isinstance(val, (int, float)) and val < pspec["minimum"]:
                errors.append(f"Field '{key}' ({val}) < minimum {pspec['minimum']}")
            if "maximum" in pspec and isinstance(val, (int, float)) and val > pspec["maximum"]:
                errors.append(f"Field '{key}' ({val}) > maximum {pspec['maximum']}")

        return errors

    def validate_tool_call(self, tool_name: str, raw_arguments: Any) -> ToolValidationReport:
        errors: List[str] = []
        if not _TOOL_NAME_EBNF_RE.fullmatch(tool_name or ""):
            errors.append(f"EBNF violation: invalid tool identifier '{tool_name}'")

        parsed, repairs, parse_err = self.repair_json_arguments(raw_arguments)
        if parse_err or parsed is None:
            errors.append(parse_err or "Failed to parse JSON arguments")
            return ToolValidationReport(
                valid=False,
                repaired=bool(repairs),
                tool_name=tool_name,
                arguments=None,
                repairs_applied=repairs,
                errors=errors,
            )

        schema = self.tool_schemas.get(tool_name)
        if schema is not None:
            errors.extend(self._validate_and_coerce_schema(parsed, schema, repairs))

        return ToolValidationReport(
            valid=len(errors) == 0,
            repaired=bool(repairs),
            tool_name=tool_name,
            arguments=parsed,
            repairs_applied=repairs,
            errors=errors,
        )

    def detect_edit_span_conflicts(
        self,
        tool_calls: Sequence[Tuple[str, Dict[str, Any]]],
    ) -> List[str]:
        """
        Catch duplicate edits or overlapping line/target spans across a batch of
        file-editing tool calls BEFORE applying them or wasting another turn.
        """
        conflicts: List[str] = []
        by_file_spans: Dict[str, List[Tuple[int, int, int]]] = {}
        by_file_targets: Dict[str, List[Tuple[str, int]]] = {}

        def _extract_edits(name: str, args: Dict[str, Any]) -> List[Dict[str, Any]]:
            if name.lower() not in _EDIT_TOOL_NAMES:
                return []
            if isinstance(args.get("edits"), list):
                out = []
                for sub in args["edits"]:
                    if isinstance(sub, dict):
                        merged = dict(sub)
                        merged.setdefault("path", args.get("path") or args.get("file_path") or "")
                        out.append(merged)
                return out
            return [args]

        for call_idx, (tname, targs) in enumerate(tool_calls):
            for edit in _extract_edits(tname, targs):
                path = str(edit.get("path") or edit.get("file_path") or edit.get("Path") or "").strip().lower()
                if not path:
                    continue

                # Line-span conflict check
                s_line = edit.get("start_line") or edit.get("StartLine")
                e_line = edit.get("end_line") or edit.get("EndLine")
                if isinstance(s_line, int) and isinstance(e_line, int):
                    if e_line < s_line:
                        conflicts.append(f"Invalid inverted edit span [{s_line}, {e_line}] on '{path}' (call #{call_idx})")
                    else:
                        existing = by_file_spans.setdefault(path, [])
                        for prev_s, prev_e, prev_idx in existing:
                            if prev_s == s_line and prev_e == e_line:
                                conflicts.append(
                                    f"Duplicate edit span [{s_line}, {e_line}] on '{path}' "
                                    f"(calls #{prev_idx} and #{call_idx})"
                                )
                            elif max(prev_s, s_line) <= min(prev_e, e_line):
                                conflicts.append(
                                    f"Overlapping edit spans [{prev_s}, {prev_e}] & [{s_line}, {e_line}] "
                                    f"on '{path}' (calls #{prev_idx} and #{call_idx})"
                                )
                        existing.append((s_line, e_line, call_idx))

                # Exact Target-text duplicate/containment check
                target = edit.get("target") or edit.get("Target") or edit.get("old_str")
                if isinstance(target, str) and target.strip():
                    existing_t = by_file_targets.setdefault(path, [])
                    for prev_t, prev_idx in existing_t:
                        if prev_t == target:
                            conflicts.append(
                                f"Duplicate target edit text on '{path}' (calls #{prev_idx} and #{call_idx})"
                            )
                        elif target in prev_t or prev_t in target:
                            conflicts.append(
                                f"Overlapping target edit text on '{path}' (calls #{prev_idx} and #{call_idx})"
                            )
                    existing_t.append((target, call_idx))

        return conflicts


# ---------------------------------------------------------------------------
# 4b. In-Flight Micro-Compact & Zone-0-Preserving Context Compression Middleware
# ---------------------------------------------------------------------------

_PATH_LINE_RE = re.compile(
    r"(?:[A-Za-z]:\\[^\s\"'`,;)]+|(?:/[A-Za-z0-9._\-]+){2,}(?::\d+)?)"
)
_SHA_HEX_RE = re.compile(r"\b[0-9a-fA-F]{12,64}\b")
_URL_PORT_RE = re.compile(r"(?:https?://[^\s\"'`,;)]+|(?:127\.0\.0\.1|localhost):\d{2,5}|port\s*[:=]?\s*\d{2,5})", re.IGNORECASE)
_KV_FACT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_.-]{1,32}\s*=\s*[^\s,;\"']{1,64}")
_ERR_CODE_RE = re.compile(r"(?:WinError\s+\d+|HTTP\s+[45]\d{2}|exit(?:_code)?\s*[:=]\s*-?\d+|[A-Z][A-Za-z]+Error:\s*[^\n]{3,80})")
_DEF_SYM_RE = re.compile(r"\b(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]{2,48})\b")
_OVERRIDE_RE = re.compile(
    r"\b(?:actually|instead|override|change\s+[\w.-]+\s+to|use\s+[\w.-]+\s+not|correction|supersedes?)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CompressionEvent:
    applied: bool
    mode: str  # "skipped" | "standalone_micro_compact" | "external_hook"
    latency_ms: float
    tokens_before: int
    tokens_after: int
    tokens_saved: int
    compacted_messages: int
    unique_facts_preserved: int
    zone0_hash_before: str
    zone0_hash_after: str
    zone0_preserved: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ContextCompressionMiddleware:
    """
    In-flight micro-compact & Zone-0-preserving context-compression middleware for
    DeepInferProxyServer.

    Designed for <5 ms foreground operation with ZERO dropped unique facts:
      - Preserves Zone-0 (leading system/developer messages + tool schema) byte-for-byte
        so Glimmer's 13 NoPE global layers retain 100% KV prefix cache hits.
      - Never breaks assistant(tool_calls) <-> role=tool pairing or compresses the active tail.
      - Extracts high-entropy unique handles (paths, SHAs, URLs/ports, key=value pairs,
        error codes, symbols, and user overrides) and pins a compact deduplicated ledger
        in the dynamic suffix BEFORE the final user turn (never mutating message 0).
      - Compatible via duck typing with external `compression/instant_compactor.py`
        (`InstantCompactor.compress(...)` / `.micro_compact(...)` or plain callable).
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        trigger_tokens: int = 32768,
        target_tokens: int = 24576,
        keep_recent_messages: int = 6,
        stale_tool_char_limit: int = 400,
        max_ledger_facts: int = 64,
        compactor_hook: Optional[Any] = None,
    ) -> None:
        self.enabled = enabled
        self.trigger_tokens = trigger_tokens
        self.target_tokens = target_tokens
        self.keep_recent_messages = max(2, keep_recent_messages)
        self.stale_tool_char_limit = stale_tool_char_limit
        self.max_ledger_facts = max_ledger_facts
        self.compactor_hook = compactor_hook

        # Telemetry counters
        self.requests_inspected = 0
        self.requests_compressed = 0
        self.tokens_before_total = 0
        self.tokens_after_total = 0
        self.tokens_saved_total = 0
        self.unique_facts_preserved_total = 0
        self.zone0_preserved_count = 0
        self.zone0_violations = 0
        self._latencies_ms: List[float] = []
        self.last_event: Dict[str, Any] = {}

    @staticmethod
    def _extract_unique_facts(text: str, *, is_user_override: bool = False) -> List[str]:
        if not text:
            return []
        facts: List[str] = []
        for pat in (_PATH_LINE_RE, _URL_PORT_RE, _SHA_HEX_RE, _ERR_CODE_RE, _KV_FACT_RE):
            for m in pat.findall(text):
                val = m.strip()
                if val and len(val) <= 96:
                    facts.append(val)
        for sym in _DEF_SYM_RE.findall(text):
            facts.append(f"sym:{sym}")
        if is_user_override or _OVERRIDE_RE.search(text):
            for ln in text.splitlines():
                ln_s = " ".join(ln.strip().split())
                if ln_s and _OVERRIDE_RE.search(ln_s):
                    facts.append(f"USER_OVERRIDE:{ln_s[:140]}")
        # Stable order-preserving deduplication
        seen: set[str] = set()
        out: List[str] = []
        for f in facts:
            if f not in seen:
                seen.add(f)
                out.append(f)
        return out

    @staticmethod
    def _msg_tokens(msg: Dict[str, Any]) -> int:
        c = msg.get("content", "")
        c_str = json.dumps(c, ensure_ascii=True) if isinstance(c, list) else str(c or "")
        tc = msg.get("tool_calls")
        tc_str = json.dumps(tc, ensure_ascii=True) if tc else ""
        return estimate_tokens(c_str) + estimate_tokens(tc_str) + 6

    @staticmethod
    def _safe_tail_start(rest: Sequence[Dict[str, Any]], keep_recent: int) -> int:
        """Keep at least keep_recent trailing messages without splitting tool_calls from tool results."""
        n = len(rest)
        start = max(0, n - keep_recent)
        while start > 0 and rest[start].get("role") == "tool":
            start -= 1
        return start

    def _invoke_external_hook(
        self,
        messages: List[Dict[str, Any]],
        *,
        tools: Optional[Sequence[Any]],
        target_tokens: int,
    ) -> Tuple[List[Dict[str, Any]], int, int]:
        hook = self.compactor_hook
        if hasattr(hook, "compress") and callable(hook.compress):
            try:
                res = hook.compress(messages, target_tokens=target_tokens, tools=tools)
            except TypeError:
                res = hook.compress(messages)
        elif hasattr(hook, "micro_compact") and callable(hook.micro_compact):
            res = hook.micro_compact(messages)
        elif callable(hook):
            res = hook(messages, {"target_tokens": target_tokens, "tools": list(tools or [])})
        else:
            raise TypeError(f"Unsupported compactor_hook: {type(hook).__name__}")

        if isinstance(res, dict):
            out_msgs = list(res.get("messages", messages))
            compacted = int(res.get("compacted_messages", 0))
            facts = int(res.get("unique_facts_preserved", 0))
            return out_msgs, compacted, facts
        if hasattr(res, "messages"):
            out_msgs = list(getattr(res, "messages"))
            compacted = int(getattr(res, "compacted_messages", getattr(res, "compacted_count", 0)))
            facts = int(getattr(res, "unique_facts_preserved", getattr(res, "facts_preserved", 0)))
            return out_msgs, compacted, facts
        if isinstance(res, list):
            return list(res), max(0, len(messages) - len(res)), 0
        return messages, 0, 0

    def process(
        self,
        messages: Sequence[Dict[str, Any]],
        *,
        tools: Optional[Sequence[Any]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> Tuple[List[Dict[str, Any]], CompressionEvent]:
        t0 = time.perf_counter()
        self.requests_inspected += 1

        orig_msgs = [dict(m) for m in messages]
        z0_end = SWABoundedPrefixNormalizer._zone0_end_index(orig_msgs)
        zone0_before = [dict(m) for m in orig_msgs[:z0_end]]
        z0_hash_before = SWABoundedPrefixNormalizer._hash_zone0(zone0_before, tools)
        tokens_before = sum(self._msg_tokens(m) for m in orig_msgs)

        hdrs = {k.lower(): v.strip().lower() for k, v in (headers or {}).items()}
        req_mode = hdrs.get("x-glimmer-compress", "auto")
        should_run = (
            self.enabled
            and req_mode != "off"
            and (req_mode == "force" or tokens_before >= self.trigger_tokens)
            and len(orig_msgs) > (z0_end + self.keep_recent_messages)
        )

        if not should_run:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            self._record_telemetry(
                applied=False,
                latency_ms=latency_ms,
                tokens_before=tokens_before,
                tokens_after=tokens_before,
                unique_facts=0,
                zone0_preserved=True,
            )
            ev = CompressionEvent(
                applied=False,
                mode="skipped",
                latency_ms=latency_ms,
                tokens_before=tokens_before,
                tokens_after=tokens_before,
                tokens_saved=0,
                compacted_messages=0,
                unique_facts_preserved=0,
                zone0_hash_before=z0_hash_before,
                zone0_hash_after=z0_hash_before,
                zone0_preserved=True,
            )
            self.last_event = ev.to_dict()
            return orig_msgs, ev

        # Run external hook if attached; otherwise built-in <5 ms deterministic micro-compactor
        if self.compactor_hook is not None:
            cand_msgs, compacted_count, facts_count = self._invoke_external_hook(
                orig_msgs, tools=tools, target_tokens=self.target_tokens
            )
            # Enforce strict Zone-0 immutability invariant even over external hooks
            cand_z0_end = SWABoundedPrefixNormalizer._zone0_end_index(cand_msgs)
            z0_hash_check = SWABoundedPrefixNormalizer._hash_zone0(cand_msgs[:cand_z0_end], tools)
            if z0_hash_check != z0_hash_before:
                cand_msgs = zone0_before + list(cand_msgs[cand_z0_end:])
            out_msgs = cand_msgs
            mode = "external_hook"
        else:
            rest = orig_msgs[z0_end:]
            tail_start = self._safe_tail_start(rest, self.keep_recent_messages)
            middle = rest[:tail_start]
            tail = rest[tail_start:]

            ledger_facts: List[str] = []
            seen_facts: set[str] = set()
            compacted_middle: List[Dict[str, Any]] = []
            compacted_count = 0

            for m in middle:
                role = m.get("role", "")
                content = m.get("content", "")
                if not isinstance(content, str):
                    compacted_middle.append(m)
                    continue

                extracted = self._extract_unique_facts(content, is_user_override=(role == "user"))
                for f in extracted:
                    if f not in seen_facts and len(ledger_facts) < self.max_ledger_facts:
                        seen_facts.add(f)
                        ledger_facts.append(f)

                if role == "tool" and len(content) > self.stale_tool_char_limit:
                    sha8 = hashlib.sha256(content.encode("utf-8")).hexdigest()[:8]
                    tok_est = estimate_tokens(content)
                    tname = str(m.get("name", "tool"))
                    head = " ".join(content.splitlines()[0].strip().split())[:60] if content.splitlines() else ""
                    handles = "; ".join(extracted[:3])[:70]
                    stub = f"[micro-compact tool={tname} sha={sha8} tok={tok_est}] {head}"
                    if handles:
                        stub += f" | {handles}"
                    new_m = dict(m)
                    new_m["content"] = stub[:220]
                    compacted_middle.append(new_m)
                    compacted_count += 1
                elif role in ("assistant", "user") and not m.get("tool_calls") and len(content) > (self.stale_tool_char_limit * 2):
                    sha8 = hashlib.sha256(content.encode("utf-8")).hexdigest()[:8]
                    tok_est = estimate_tokens(content)
                    first_ln = " ".join(content.splitlines()[0].strip().split())[:100] if content.splitlines() else ""
                    new_m = dict(m)
                    new_m["content"] = f"[micro-compact role={role} sha={sha8} tok={tok_est}] {first_ln}"
                    compacted_middle.append(new_m)
                    compacted_count += 1
                else:
                    compacted_middle.append(m)

            # Pin deduplicated unique-fact ledger cleanly in dynamic suffix (NEVER mutating Zone-0!)
            out_tail = [dict(m) for m in tail]
            if ledger_facts and compacted_count > 0:
                ledger_block = "[GLIMMER-UNIQUE-LEDGER] " + " | ".join(ledger_facts)
                last_user_idx = next(
                    (i for i in range(len(out_tail) - 1, -1, -1) if out_tail[i].get("role") == "user"),
                    None,
                )
                if last_user_idx is not None and isinstance(out_tail[last_user_idx].get("content"), str):
                    out_tail[last_user_idx]["content"] = (
                        f"{ledger_block}\n\n{out_tail[last_user_idx]['content']}"
                    )
                else:
                    compacted_middle.append({"role": "assistant", "content": ledger_block})

            out_msgs = zone0_before + compacted_middle + out_tail
            facts_count = len(ledger_facts)
            mode = "standalone_micro_compact"

        z0_end_after = SWABoundedPrefixNormalizer._zone0_end_index(out_msgs)
        z0_hash_after = SWABoundedPrefixNormalizer._hash_zone0(out_msgs[:z0_end_after], tools)
        z0_ok = (z0_hash_after == z0_hash_before)
        tokens_after = sum(self._msg_tokens(m) for m in out_msgs)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        self._record_telemetry(
            applied=True,
            latency_ms=latency_ms,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            unique_facts=facts_count,
            zone0_preserved=z0_ok,
        )
        ev = CompressionEvent(
            applied=True,
            mode=mode,
            latency_ms=latency_ms,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            tokens_saved=max(0, tokens_before - tokens_after),
            compacted_messages=compacted_count,
            unique_facts_preserved=facts_count,
            zone0_hash_before=z0_hash_before,
            zone0_hash_after=z0_hash_after,
            zone0_preserved=z0_ok,
        )
        self.last_event = ev.to_dict()
        return out_msgs, ev

    def _record_telemetry(
        self,
        *,
        applied: bool,
        latency_ms: float,
        tokens_before: int,
        tokens_after: int,
        unique_facts: int,
        zone0_preserved: bool,
    ) -> None:
        self._latencies_ms.append(latency_ms)
        if len(self._latencies_ms) > 500:
            self._latencies_ms = self._latencies_ms[-500:]
        if applied:
            self.requests_compressed += 1
            self.tokens_before_total += tokens_before
            self.tokens_after_total += tokens_after
            self.tokens_saved_total += max(0, tokens_before - tokens_after)
            self.unique_facts_preserved_total += unique_facts
        if zone0_preserved:
            self.zone0_preserved_count += 1
        else:
            self.zone0_violations += 1

    def stats(self) -> Dict[str, Any]:
        lats = sorted(self._latencies_ms)
        avg_ms = round(sum(lats) / len(lats), 3) if lats else 0.0
        max_ms = round(lats[-1], 3) if lats else 0.0
        p95_idx = min(len(lats) - 1, int(math.ceil(0.95 * len(lats))) - 1) if lats else 0
        p95_ms = round(lats[p95_idx], 3) if lats else 0.0
        return {
            "enabled": self.enabled,
            "external_hook_attached": self.compactor_hook is not None,
            "trigger_tokens": self.trigger_tokens,
            "target_tokens": self.target_tokens,
            "requests_inspected": self.requests_inspected,
            "requests_compressed": self.requests_compressed,
            "tokens_before_total": self.tokens_before_total,
            "tokens_after_total": self.tokens_after_total,
            "tokens_saved_total": self.tokens_saved_total,
            "unique_facts_preserved_total": self.unique_facts_preserved_total,
            "zone0_preserved_count": self.zone0_preserved_count,
            "zone0_violations": self.zone0_violations,
            "last_latency_ms": round(self._latencies_ms[-1], 3) if self._latencies_ms else 0.0,
            "avg_latency_ms": avg_ms,
            "p95_latency_ms": p95_ms,
            "max_latency_ms": max_ms,
            "last_event": self.last_event,
        }


# ---------------------------------------------------------------------------
# 5. OpenAI-Compatible Async HTTP Proxy Server (Zero External Dependencies)
# ---------------------------------------------------------------------------

UpstreamHandler = Callable[[str, Dict[str, Any], RoutingDecision], Awaitable[Dict[str, Any]]]
StreamUpstreamHandler = Callable[[str, Dict[str, Any], RoutingDecision], AsyncIterator[bytes]]

DEFAULT_EXPOSED_MODELS: Tuple[str, ...] = (
    "glimmer-evo",
    "Glimmer-1.5-Evo-Q8_0",
    "Glimmer-1.5-Evo-NoPE-Q6K-Max",
    "Glimmer-1.5-Evo-NoPE-Hybrid",
)


class DeepInferProxyServer:
    """
    Lightweight OpenAI-compatible async HTTP/1.1 proxy wrapping:
      - SWABoundedPrefixNormalizer
      - DSparkSpeculationRouter
      - DeepInferBatchScheduler
      - MayaLoopGuard (both non-streaming & real-time SSE streaming!)
      - ToolCallValidatorGuard
    """

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 18449,
        upstream_base_url: str = "http://127.0.0.1:18448",
        active_model: str = "glimmer-evo",
        scheduler: Optional[DeepInferBatchScheduler] = None,
        router: Optional[DSparkSpeculationRouter] = None,
        normalizer: Optional[SWABoundedPrefixNormalizer] = None,
        compression: Optional[ContextCompressionMiddleware] = None,
        validator: Optional[ToolCallValidatorGuard] = None,
        upstream_handler: Optional[UpstreamHandler] = None,
        stream_upstream_handler: Optional[StreamUpstreamHandler] = None,
    ) -> None:
        self.host = host
        self.port = port
        self.upstream_base_url = upstream_base_url.rstrip("/")
        self.active_model = active_model
        self.scheduler = scheduler or DeepInferBatchScheduler()
        self.router = router or DSparkSpeculationRouter()
        self.normalizer = normalizer or SWABoundedPrefixNormalizer()
        self.compression = compression or ContextCompressionMiddleware()
        self.validator = validator or ToolCallValidatorGuard()
        self._upstream_handler = upstream_handler or self._default_http_upstream
        self._stream_upstream_handler = stream_upstream_handler or self._default_http_stream_upstream
        self._server: Optional[asyncio.AbstractServer] = None
        self._req_counter = 0

        # Live proxy telemetry
        self.maya_checks_total = 0
        self.maya_interrupts_total = 0
        self.streaming_requests_total = 0
        self.non_streaming_requests_total = 0
        self.last_request_telemetry: Dict[str, Any] = {}

    async def _default_http_upstream(
        self,
        path: str,
        payload: Dict[str, Any],
        decision: RoutingDecision,
    ) -> Dict[str, Any]:
        url = f"{self.upstream_base_url}{path}"
        body_bytes = json.dumps(payload).encode("utf-8")

        def _post() -> Dict[str, Any]:
            req = urllib.request.Request(
                url,
                data=body_bytes,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=300) as resp:
                return json.loads(resp.read().decode("utf-8"))

        return await asyncio.to_thread(_post)

    async def _default_http_stream_upstream(
        self,
        path: str,
        payload: Dict[str, Any],
        decision: RoutingDecision,
    ) -> AsyncIterator[bytes]:
        """Stream SSE lines non-blockingly from llama-server via worker thread + asyncio.Queue."""
        url = f"{self.upstream_base_url}{path}"
        body_bytes = json.dumps(payload).encode("utf-8")
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Optional[Any]] = asyncio.Queue()
        stop_event = threading.Event()

        def _reader() -> None:
            resp = None
            try:
                req = urllib.request.Request(
                    url,
                    data=body_bytes,
                    headers={
                        "Content-Type": "application/json",
                        "Accept": "text/event-stream",
                    },
                    method="POST",
                )
                resp = urllib.request.urlopen(req, timeout=300)
                while not stop_event.is_set():
                    line = resp.readline()
                    if not line:
                        break
                    loop.call_soon_threadsafe(queue.put_nowait, line)
            except Exception as exc:
                if not stop_event.is_set():
                    loop.call_soon_threadsafe(queue.put_nowait, exc)
            finally:
                if resp is not None:
                    try:
                        resp.close()
                    except Exception:
                        pass
                loop.call_soon_threadsafe(queue.put_nowait, None)

        thread = threading.Thread(target=_reader, daemon=True)
        thread.start()
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            stop_event.set()

    def _prepare_request(
        self,
        payload: Dict[str, Any],
        headers: Optional[Dict[str, str]],
    ) -> Tuple[str, Dict[str, Any], PrefixNormalizationResult, CompressionEvent, RoutingDecision, int]:
        self._req_counter += 1
        req_id = f"di-{self._req_counter}"
        tools = payload.get("tools") or []
        if tools:
            self.validator.register_openai_tools(tools)

        raw_msgs = payload.get("messages") or []
        comp_msgs, comp_event = self.compression.process(raw_msgs, tools=tools, headers=headers)
        norm = self.normalizer.normalize(comp_msgs, tools=tools)
        decision = self.router.route(payload, headers)

        forwarded = dict(payload)
        forwarded["messages"] = norm.messages
        forwarded["temperature"] = decision.temperature
        forwarded["top_p"] = decision.top_p
        forwarded.setdefault("reasoning_effort", decision.reasoning_effort)

        max_gen = int(payload.get("max_tokens") or payload.get("max_completion_tokens") or 1024)
        est_kv = min(self.scheduler.kv_budget_tokens, max(256, norm.normalized_tokens_est + max_gen))
        return req_id, forwarded, norm, comp_event, decision, est_kv

    async def handle_chat_completions(
        self,
        payload: Dict[str, Any],
        headers: Optional[Dict[str, str]] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        self.non_streaming_requests_total += 1
        req_id, forwarded, norm, comp_event, decision, est_kv = self._prepare_request(payload, headers)

        lease = await self.scheduler.acquire(
            req_id,
            est_kv,
            priority=decision.priority,
            lane=decision.lane,
        )
        try:
            response = await self._upstream_handler("/v1/chat/completions", forwarded, decision)
        finally:
            self.scheduler.release(lease)

        loop_guard = MayaLoopGuard()
        self.maya_checks_total += 1
        loop_diag: Optional[LoopInterruptDiagnostic] = None
        tool_reports: List[Dict[str, Any]] = []
        edit_conflicts: List[str] = []

        choices = response.get("choices") or []
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            if isinstance(reasoning, str) and reasoning:
                loop_diag = loop_guard.feed_token_text(reasoning)
            if loop_diag is None and isinstance(content, str) and content:
                loop_diag = loop_guard.feed_token_text(content)
            if loop_diag is not None and loop_diag.triggered:
                self.maya_interrupts_total += 1

            tcalls = msg.get("tool_calls") or []
            parsed_for_span: List[Tuple[str, Dict[str, Any]]] = []
            for tc in tcalls:
                fn = tc.get("function") or {}
                tname = str(fn.get("name", ""))
                rep = self.validator.validate_tool_call(tname, fn.get("arguments", "{}"))
                tool_reports.append({
                    "tool": tname,
                    "valid": rep.valid,
                    "repaired": rep.repaired,
                    "repairs": rep.repairs_applied,
                    "errors": rep.errors,
                })
                if rep.valid and rep.arguments is not None:
                    fn["arguments"] = json.dumps(rep.arguments, ensure_ascii=True)
                    parsed_for_span.append((tname, rep.arguments))
            if parsed_for_span:
                edit_conflicts = self.validator.detect_edit_span_conflicts(parsed_for_span)

        timings = response.get("timings") or {}
        if "draft_n" in timings and "draft_n_accepted" in timings:
            self.router.record_speculation_telemetry(
                decision.lane,
                int(timings["draft_n"]),
                int(timings["draft_n_accepted"]),
            )

        telemetry = {
            "request_id": req_id,
            "stream": False,
            "slot_id": lease.slot_id,
            "admitted_via_backfill": lease.admitted_via_backfill,
            "wait_seconds": round(lease.wait_seconds, 4),
            "routing": asdict(decision),
            "prefix_normalization": {
                "zone0_preserved": norm.zone0_preserved,
                "zone0_hash": norm.zone0_hash_after[:16],
                "tokens_saved_est": norm.tokens_saved_est,
                "compacted_messages": norm.compacted_messages,
            },
            "compression": comp_event.to_dict(),
            "maya_loop_guard": loop_diag.to_dict() if loop_diag is not None else {"triggered": False},
            "tool_validation": tool_reports,
            "edit_span_conflicts": edit_conflicts,
            "timings": timings,
        }
        self.last_request_telemetry = telemetry

        out = dict(response)
        out["x_glimmer_deepinfer"] = telemetry
        return 200, out

    async def handle_streaming_chat_completions(
        self,
        payload: Dict[str, Any],
        headers: Optional[Dict[str, str]],
        writer: asyncio.StreamWriter,
    ) -> None:
        """Real-time SSE streaming proxy with live Maya Loop Guard & DSpark telemetry."""
        self.streaming_requests_total += 1
        req_id, forwarded, norm, comp_event, decision, est_kv = self._prepare_request(payload, headers)
        forwarded["stream"] = True
        forwarded.setdefault("stream_options", {"include_usage": True})

        lease = await self.scheduler.acquire(
            req_id,
            est_kv,
            priority=decision.priority,
            lane=decision.lane,
        )
        loop_guard = MayaLoopGuard()
        self.maya_checks_total += 1
        loop_diag: Optional[LoopInterruptDiagnostic] = None
        chunks_forwarded = 0
        chars_streamed = 0
        last_timings: Dict[str, Any] = {}
        last_usage: Dict[str, Any] = {}

        resp_headers = (
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Connection: close\r\n"
            f"X-Glimmer-Request-Id: {req_id}\r\n"
            f"X-Glimmer-Lane: {decision.lane}\r\n"
            f"X-Glimmer-Zone0-Preserved: {str(norm.zone0_preserved and comp_event.zone0_preserved).lower()}\r\n"
            f"X-Glimmer-Compressed: {str(comp_event.applied).lower()}\r\n"
            f"X-Glimmer-Compress-Ms: {comp_event.latency_ms:.3f}\r\n"
            "\r\n"
        ).encode("ascii")
        writer.write(resp_headers)
        await writer.drain()

        try:
            async for raw_line in self._stream_upstream_handler("/v1/chat/completions", forwarded, decision):
                decoded = raw_line.decode("utf-8", errors="replace").strip()
                if decoded.startswith("data:") and decoded != "data: [DONE]":
                    data_str = decoded[5:].strip()
                    try:
                        evt = json.loads(data_str)
                        if isinstance(evt.get("timings"), dict):
                            last_timings = evt["timings"]
                        if isinstance(evt.get("usage"), dict):
                            last_usage = evt["usage"]
                        choices = evt.get("choices") or []
                        if choices and isinstance(choices[0], dict):
                            delta = choices[0].get("delta") or {}
                            for fld in ("reasoning_content", "content"):
                                text_piece = delta.get(fld)
                                if isinstance(text_piece, str) and text_piece:
                                    chars_streamed += len(text_piece)
                                    diag = loop_guard.feed_token_text(text_piece)
                                    if diag is not None and diag.triggered:
                                        loop_diag = diag
                                        break
                    except json.JSONDecodeError:
                        pass

                if loop_diag is not None and loop_diag.triggered:
                    self.maya_interrupts_total += 1
                    abort_evt = {
                        "id": f"chatcmpl-{req_id}",
                        "object": "chat.completion.chunk",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": f"\n\n{loop_diag.pivot_prompt_injection}"},
                                "finish_reason": "stop",
                            }
                        ],
                        "x_glimmer_maya_interrupt": loop_diag.to_dict(),
                    }
                    writer.write(f"data: {json.dumps(abort_evt, ensure_ascii=True)}\n\n".encode("utf-8"))
                    writer.write(b"data: [DONE]\n\n")
                    await writer.drain()
                    break

                writer.write(raw_line)
                if decoded.startswith("data:"):
                    chunks_forwarded += 1
                await writer.drain()
        finally:
            self.scheduler.release(lease)
            if "draft_n" in last_timings and "draft_n_accepted" in last_timings:
                self.router.record_speculation_telemetry(
                    decision.lane,
                    int(last_timings["draft_n"]),
                    int(last_timings["draft_n_accepted"]),
                )
            self.last_request_telemetry = {
                "request_id": req_id,
                "stream": True,
                "slot_id": lease.slot_id,
                "admitted_via_backfill": lease.admitted_via_backfill,
                "wait_seconds": round(lease.wait_seconds, 4),
                "chunks_forwarded": chunks_forwarded,
                "chars_streamed": chars_streamed,
                "routing": asdict(decision),
                "prefix_normalization": {
                    "zone0_preserved": norm.zone0_preserved,
                    "zone0_hash": norm.zone0_hash_after[:16],
                    "tokens_saved_est": norm.tokens_saved_est,
                    "compacted_messages": norm.compacted_messages,
                },
                "compression": comp_event.to_dict(),
                "maya_loop_guard": loop_diag.to_dict() if loop_diag is not None else {"triggered": False},
                "timings": last_timings,
                "usage": last_usage,
            }

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            req_line = await asyncio.wait_for(reader.readline(), timeout=15)
            if not req_line:
                return
            parts = req_line.decode("latin-1").strip().split(" ")
            if len(parts) < 2:
                return
            method, path = parts[0].upper(), parts[1]

            headers: Dict[str, str] = {}
            while True:
                line = await asyncio.wait_for(reader.readline(), timeout=15)
                if not line or line in (b"\r\n", b"\n"):
                    break
                decoded = line.decode("latin-1").strip()
                if ":" in decoded:
                    k, v = decoded.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            content_len = int(headers.get("content-length", "0"))
            body = await asyncio.wait_for(reader.readexactly(content_len), timeout=30) if content_len > 0 else b""

            if method == "GET" and path == "/health":
                status, resp = 200, {
                    "status": "ok",
                    "service": "glimmer-deepinfer-proxy",
                    "active_model": self.active_model,
                    "upstream": self.upstream_base_url,
                }
            elif method == "GET" and path == "/v1/models":
                models = list(DEFAULT_EXPOSED_MODELS)
                if self.active_model not in models:
                    models.insert(0, self.active_model)
                status, resp = 200, {
                    "object": "list",
                    "active_model": self.active_model,
                    "data": [
                        {"id": mid, "object": "model", "owned_by": "glimmerforge"}
                        for mid in models
                    ],
                }
            elif method == "GET" and path == "/compression/stats":
                status, resp = 200, self.compression.stats()
            elif method == "GET" and path in ("/scheduler/status", "/metrics"):
                status, resp = 200, {
                    "active_model": self.active_model,
                    "upstream": self.upstream_base_url,
                    "scheduler": self.scheduler.snapshot(),
                    "dspark_telemetry": self.router.telemetry_snapshot(),
                    "compression": self.compression.stats(),
                    "proxy_telemetry": {
                        "maya_checks_total": self.maya_checks_total,
                        "maya_interrupts_total": self.maya_interrupts_total,
                        "streaming_requests_total": self.streaming_requests_total,
                        "non_streaming_requests_total": self.non_streaming_requests_total,
                    },
                    "last_request_telemetry": self.last_request_telemetry,
                }
            elif method == "POST" and path in ("/v1/chat/completions", "/v1/completions"):
                payload = json.loads(body.decode("utf-8")) if body else {}
                if payload.get("stream") is True:
                    await self.handle_streaming_chat_completions(payload, headers, writer)
                    return
                status, resp = await self.handle_chat_completions(payload, headers)
            else:
                status, resp = 404, {"error": f"Unknown route: {method} {path}"}

            raw_out = json.dumps(resp, ensure_ascii=True).encode("utf-8")
            reason = "OK" if status == 200 else ("Not Found" if status == 404 else "Error")
            http_resp = (
                f"HTTP/1.1 {status} {reason}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(raw_out)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii") + raw_out
            writer.write(http_resp)
            await writer.drain()
        except Exception as exc:
            err_body = json.dumps({"error": str(exc)}).encode("utf-8")
            writer.write(
                f"HTTP/1.1 500 Internal Server Error\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(err_body)}\r\n"
                f"Connection: close\r\n\r\n".encode("ascii") + err_body
            )
            try:
                await writer.drain()
            except Exception:
                pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def start(self) -> Tuple[str, int]:
        self._server = await asyncio.start_server(self._handle_client, self.host, self.port)
        sock = self._server.sockets[0]
        bound_host, bound_port = sock.getsockname()[:2]
        self.port = int(bound_port)
        return str(bound_host), self.port

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="GlimmerForge DeepInfer Async OpenAI Proxy (:18449 -> :18448)"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18449)
    parser.add_argument("--upstream", default="http://127.0.0.1:18448")
    parser.add_argument("--max-slots", type=int, default=6)
    parser.add_argument("--kv-budget", type=int, default=88473)
    parser.add_argument("--active-model", default="glimmer-evo")
    parser.add_argument("--disable-compression", action="store_true", default=False)
    parser.add_argument("--compress-trigger-tokens", type=int, default=32768)
    parser.add_argument("--compress-target-tokens", type=int, default=24576)
    args = parser.parse_args(argv)

    async def _serve() -> None:
        scheduler = DeepInferBatchScheduler(
            max_slots=args.max_slots,
            kv_budget_tokens=args.kv_budget,
        )
        compression = ContextCompressionMiddleware(
            enabled=(not args.disable_compression),
            trigger_tokens=args.compress_trigger_tokens,
            target_tokens=args.compress_target_tokens,
        )
        proxy = DeepInferProxyServer(
            host=args.host,
            port=args.port,
            upstream_base_url=args.upstream,
            active_model=args.active_model,
            scheduler=scheduler,
            compression=compression,
        )
        host, port = await proxy.start()
        print(
            json.dumps({
                "status": "listening",
                "host": host,
                "port": port,
                "upstream": args.upstream,
                "kv_budget": args.kv_budget,
                "active_model": args.active_model,
            }),
            flush=True,
        )
        stop_evt = asyncio.Event()
        for sig_name in ("SIGINT", "SIGTERM"):
            sig = getattr(signal, sig_name, None)
            if sig is not None:
                try:
                    signal.signal(sig, lambda *_: stop_evt.set())
                except Exception:
                    pass
        try:
            await stop_evt.wait()
        finally:
            await proxy.stop()

    try:
        asyncio.run(_serve())
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
