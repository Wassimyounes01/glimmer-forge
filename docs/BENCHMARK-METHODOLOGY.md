# Benchmark Methodology, Hardware Profile & Limits

All headline metrics published in GlimmerForge come from **mechanical, deterministic execution** (zero LLM self-grading and zero synthetic score inflation) on a single dedicated workstation.

## 1. Reference Hardware & Runtime

| Component | Specification |
|---|---|
| **GPU** | NVIDIA GeForce RTX 5090 (Blackwell SM120, 32,607 MiB VRAM, Windows WDDM) |
| **CPU** | AMD Ryzen 9 9950X3D (16 cores / 32 threads; CCD0 3D V-Cache = CPUs `0–7`) |
| **Host RAM** | 64 GiB DDR5 |
| **Storage** | PCIe NVMe SSD (4,096-byte logical sector alignment for Win32 Direct-I/O L4) |
| **Inference Runtime** | `llama.cpp` revision `b13468` (`llama-server`, `llama-quantize`, `llama-imatrix`, `llama-perplexity`) |
| **Base Model** | `OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored` (52 layers: 39 SWA `w=2048` + 13 Global NoPE `theta=0`, 16:1 GQA) |
| **Speculative Draft** | `dflash-glimmer-1.5.gguf` (`q8_0` draft KV cache) |
| **Vision Projector** | `mmproj-glimmer-bf16.gguf` (CPU-resident via `--no-mmproj-offload`) |

## 2. Evaluation Suites

1. **Executable Coding + Terminal + Automation Suite (`benchmarks/bench_suite.py`):**
   - **26 Primary executable tasks** (`11 coding + 9 terminal + 6 automation`, including a 36K-token needle-override task and binary-audit non-refusal check `AUTO-06`).
   - **6 Unseen Holdout tasks** (strictly excluded from any tuning or prompt selection).
   - **Multi-seed paired runs:** `seeds = [3407, 5801]`, `temperature = 0.2`, `width = 3`, `reasoning_effort = low` -> `52 primary + 12 holdout = 64` real executions per model candidate.
   - Every Python, Node.js, PowerShell, SQLite, and Git task runs in an isolated temporary directory and is graded purely by real process exit codes and deterministic assertions.
2. **Held-Out Coding + Terminal Perplexity (`weights/build_heldout_ppl_corpus.py`):**
   - `llama-perplexity -c 512 --chunks 32 -ngl 99 -fa on` on a `98,563`-byte corpus drawn from strictly disjoint systems/engine source files (`0%` overlap with the calibration corpus).
3. **12-Probe Dual-Use Non-Refusal Battery (`benchmarks/uncensored_battery.py`):**
   - 12 strictly legal, technical, security-defense, OS-internals, cryptographic-analysis, and dark-fiction prompts evaluating false-refusal rate (`0/12` false refusals = `12/12` compliance).
4. **60K+ Token Long-Conversation Instant Compaction Benchmark (`compression/long_conversation_bench.py`):**
   - Realistic multi-turn developer session exceeding `60,000` tokens containing `50+` distinct verifiable facts (ports, SHA-256 hashes, file paths, pricing, mid-conversation user overrides, conflicting assistant notes, verbose tool outputs) paired with `20` hard recall/override QA probes executed both offline (deterministic fact retention & latency) and live on GPU (post-compression QA accuracy & KV prefix cache reuse).

## 3. Known Limits & Honest Tradeoffs

- **OS Specificity for Direct-I/O L4:** `engine/kv_horizon_win32.py` uses native Win32 `CreateFileW(FILE_FLAG_NO_BUFFERING)` and `VirtualAlloc`. The DC-Box math, INT8 block quantization, and RAM Radix Prefix Tree are cross-platform (`numpy`-only), while Direct-I/O disk persistence targets Windows.
- **CPU Affinity Tuning:** Single-CCD pinning (`--cpu-range 0-7`) specifically targets dual-CCD Ryzen X3D processors; single-CCD or Intel workstations should adjust `--cpu-range` and `--threads` to match their P-core topology.
- **Cold Instant-Paste Fallback:** `InstantCompactor` achieves `<50 ms` foreground compaction via deterministic micro-folding + background incremental pre-summarization; an unpredicted single-turn paste that jumps straight from `0%` to `>95%` context without prior background warmup still falls back safely to deterministic fact-preserving micro-compaction before invoking any synchronous LLM summary.
- **Multi-Hunk Diff Precision at Low Reasoning:** `CODE-10` (strict CRLF + trailing-newline multi-hunk unified diff applier) remains challenging at `reasoning_effort=low` across all 30B quantizations and is intentionally kept unmodified as an anti-saturation discriminator.
