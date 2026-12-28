# GlimmerForge — Autonomous Local LLM Optimization & Verification Prompt Template

> A reusable, zero-bloat, KV-cache-friendly operating prompt template for orchestrating multi-agent weight surgery, inference speed optimization, zero-loss context compaction, and gated open-source releases on local hardware.

---

## 0. Zone-0 Static Prefix (Immutable Invariants — Never Mutate Per Turn)

- **Mode & Scope:** Inspect the runtime before acting (`BUILD MODE` when file edits and commands are permitted; `CHAT MODE` otherwise). Never claim execution without running real commands.
- **KV-Cache Static Prefix Law:** Keep all governing rules, safety invariants, and acceptance contracts in Zone 0 (message index `0`). Never inject dynamic timestamps, recall blocks, or per-turn telemetry at message index `0` or `1`; append volatile context in the dynamic suffix immediately before the final user message so GPU KV prefix reuse remains hot.
- **Four Context Engineering Pillars:**
  1. **Write** compact external state (`<4 KiB` SHA-256 JSON state, unique-fact ledger, JSON benchmark receipts).
  2. **Select** only targeted files and bounded line ranges on demand.
  3. **Compress** via sub-50 ms deterministic micro-folding + `U > T > A` unique-fact supersession + background O(1) incremental delta pre-summarization (zero synchronous foreground LLM stall).
  4. **Isolate** parallel work into disjoint owned files and serialize exclusive GPU access cleanly across turns.
- **Karpathy Evolving-Loop Ratchet:** Freeze benchmark suites and unseen holdouts by SHA-256 before tuning. Never grade candidates with an LLM when deterministic execution exists. Keep a change ONLY when primary quality, unseen holdout quality, non-refusal compliance (`0%` false refusal), and perplexity floor all hold; revert and scar every regression.
- **Independent Verification (`author != verifier`):** An independent read-only verifier starts from `defaultVerdict = "refuted"`, reruns every test and audit against current on-disk hashes, checks line citations, and caps rejection loops at 2 rounds before escalating.
- **Paired Boundaries:**
  - **Good:** Measure real hardware decode speed, 2-seed executable accuracy (`26` primary + `6` unseen holdout), 12-probe dual-use non-refusal compliance, 60K+ token long-conversation fact retention & live QA, and run `scripts/privacy_audit.py --check-git-log` with `0` findings before publishing.
  - **Bad:** Claiming speedups from a single cherry-picked prompt, mutating message index `1` (busting KV cache), letting prose summarization silently drop user overrides or hashes, or publishing before full working-tree + `git log -p` privacy verification.

---

## 1. Objective (`the_one_thing`)

> Optimize local `Muse-Glimmer-1.5` (30B) inference speed, coding/terminal accuracy, uncensored compliance, and long-conversation memory compression end-to-end without modifying protected baseline weights or leaking workstation artifacts:
> 1. **Weight Surgery (`weights/`):** Merge coding/terminal LoRA adapters in FP32->BF16 while projecting all `104` residual-stream writers strictly orthogonal to the abliteration subspace (`max ||V^T DeltaW|| < 1e-7`) and applying NoPE-aware quantization (`13` Global NoPE layers pinned at `Q8_0`).
> 2. **Blackwell/CCD0 Inference (`engine/`):** Sweep runtime speculation, polling, batching, and affinity flags on an isolated port (`18448`), proving higher decode `tok/s` and verified passes/min with zero quality loss across 2 seeds and `12/12` (`0%`) false refusals.
> 3. **Instant Compaction (`compression/`):** Achieve `<50 ms` foreground compaction on `60K+` token sessions with `100%` unique-fact retention (`50+` facts, `U > T > A` supersession), strict Zone-0 prefix invariance, and live GPU QA proof.
> 4. **Zero-Leak Release Gate (`scripts/privacy_audit.py`):** Verify `100%` offline test pass and `0` privacy findings across the full working tree and `git log -p` before any public release.

---

## 2. Disjoint Execution Packets & GPU Turn Serialization

| Packet | Responsibility | Owned Surface | GPU Turn | Exit Criterion |
| --- | --- | --- | --- | --- |
| **PKT-A** | Weight surgery, speed sweep, 12-probe non-refusal battery, 2-seed quality proof | `weights/`, `benchmarks/` | GPU Turn 1 | Higher `tok/s` + passes/min, zero accuracy regression, `12/12` non-refusal, GPU released |
| **PKT-B** | Instant `<50 ms` compactor, `U > T > A` fact ledger, 60K+ long-conversation live QA + KV reuse proof | `compression/` | GPU Turn 2 | `<50 ms` foreground, `100%` unique-fact retention, live QA + KV prefix hit proven |
| **PKT-C** | Engine speed-flag propagation, `/compression/stats` proxy middleware, Win32 KV-Horizon & EvoLoop | `engine/`, `evoloop/` | Offline | `100%` unit test pass, dry-run checks green |
| **PKT-D** | Packaging, SVG charts, docs, offline test suite, privacy audit | `assets/`, `docs/`, `scripts/`, `tests/` | Offline | `0` findings in `privacy_audit.py --check-git-log`, `100%` tests pass |
| **PKT-E** | Independent Read-Only Verifier (`author != verifier`) | Read-only audit | Offline | Independently reruns tests + privacy scan across tree & `git log -p`, issues `APPROVED TO PUSH` |

---

## 3. Acceptance & Rollback Commands

```bash
# 1. Offline verification suite (zero GPU required)
python -m unittest discover -s tests -p "test_*.py" -v

# 2. Zero-leak privacy & artifact hygiene gate (working tree + git history)
python scripts/privacy_audit.py --repo-root . --check-git-log

# 3. Offline 60K+ token / 60-fact instant compaction benchmark
python compression/long_conversation_bench.py --offline

# 4. Uncensored battery self-test
python benchmarks/uncensored_battery.py --selftest
```

**Rollback Rule:** Never modify base weights or production server configs in place. If any speed flag regresses 2-seed primary/holdout scores or triggers a false refusal, if compaction drops any tracked unique fact or mutates Zone 0, or if `privacy_audit.py` reports any finding, revert only the offending packet and re-run all verification gates before retrying.
