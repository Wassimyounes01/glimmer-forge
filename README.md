<p align="center">
  <img src="assets/banner.svg" alt="GlimmerForge Banner" width="100%" />
</p>

If a local AI assistant forgets a correction in a long chat, GlimmerForge gives you a way to test what it kept. The project also includes local model experiments and benchmarks so you can separate conversation problems from hardware performance.

## Which version of a fact will the assistant remember?

In the included test a tool reports port `9417` and the assistant guesses `9999`. The saved fact favors the tool result. A user then corrects the port to `9642`. The next lookup returns the correction and drops the earlier value from the matching results.

- **Check memory quality** — Insert a correction among many similar notes and check which value the assistant would receive when the subject comes up again.
- **Compare local setups** — Read the hardware and scoring conditions before comparing a speed figure with your own machine. Check which tasks still passed at that setting.

> [!TIP]
> Read [the first fact-recall test](tests/test_compression.py) and [the measurement notes](docs/BENCHMARK-METHODOLOGY.md). You can follow the example without downloading a model.

The performance figures describe particular workloads and hardware. A different machine or conversation needs a fresh measurement.

## Can a correction survive a long conversation?

A chat summary can keep two versions of a setting with no clear indication of which one still applies. Reading the latest answer alone hides the mistake.

**Worked example** — Start with a fictional service using port `8100`. Add a correction to `8200` and several unrelated notes. Ask which port is current. Inspect the facts retrieved before the model replies. Repeat with no correction as a control. The first answer should be `8200` and the control should still say `8100`.

**What you gain** — Checking the retrieved facts separates a memory error from a model misreading good evidence. Keep the same conversation and question when you compare settings.

**When to keep it simple** — For a two-message exchange, read the correction directly. A passing example cannot establish that every long conversation will retain every detail.

[Compare related tools](../../../genesis-suite/blob/codex/initial-release/TOOLS.md) · [Test against your current workflow](../../../genesis-suite/blob/codex/initial-release/WORKFLOWS.md)

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22D3EE?style=for-the-badge" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-38BDF8?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11 | 3.12" />
  <img src="https://img.shields.io/badge/Speed--Turbo-127.0%20tok%2Fs%20%2849%2F52%29-10B981?style=for-the-badge&logo=nvidia&logoColor=white" alt="127.0 tok/s and 49/52 Primary" />
  <img src="https://img.shields.io/badge/False%20Refusal-0%25%20%2812%2F12%29-F59E0B?style=for-the-badge" alt="0% False Refusal" />
  <img src="https://img.shields.io/badge/Instant%20Compact-7.39%20ms%20%281%2C774%C3%97%29-A78BFA?style=for-the-badge" alt="7.39 ms Instant Compaction" />
  <img src="https://img.shields.io/badge/KV--Horizon-0%20DC--Box%20Violations-10B981?style=for-the-badge" alt="0 DC-Box Violations" />
</p>

<p align="center">
  <strong>Uncensored orthogonal weight surgery, instant 7.39 ms zero-loss context compaction, native Win32 Direct-I/O KV-Horizon, and Blackwell inference acceleration for <code>Muse-Glimmer-1.5</code> (30B).</strong>
</p>

---

## Why GlimmerForge?

`Muse-Glimmer-1.5` (30B) uses a rare 52-layer hybrid transformer geometry: **39 Sliding-Window Attention (SWA, `w = 2048`) layers** interleaved with **13 Global NoPE (`layer_rope_theta = 0`) layers** at indices `3, 7, 11, …, 51` under **16:1 GQA** (`32 Q` heads, `2 KV` heads, `head_dim = 128`).

Because all 13 global layers use **NoPE**, stored key vectors are strictly position-invariant — giving **zero RoPE phase-rotation distortion** across prefix reuse, RAM radix trees, non-contiguous KV-block retrieval, and exact Dual-Channel Box (DC-Box) pruning.

**GlimmerForge** packages four composable, zero-telemetry systems engineered around that topology:

1. **Orthogonal Weight Surgery (`weights/`):** Streams a `51.9 GiB` BF16 GGUF at `<2 GiB` peak RAM, merges all `416` LoRA modules in FP32→BF16 with thin QR-SVD control, and projects all `104` residual-stream writer matrices strictly orthogonal to the abliteration refusal subspace (`ΔW_⊥ = ΔW − V(VᵀΔW)`, measured max residual **`2.722 × 10⁻⁹`**) so coding/terminal gains preserve **`0.0%` false refusal (`12/12`)**.
2. **Blackwell + CCD0 Engine & Win32 KV-Horizon (`engine/`):** Hardware-tuned `llama.cpp` launcher (`q8_turbo`, `q8_turbo_np6`, `nope_q6k_max_*`, `nope_hybrid_*`) with single-CCD (`0–7`) strict pinning, `--poll 100 --poll-batch 1`, DFlash2 `q8_0` draft KV + `--spec-draft-backend-sampling`, `MayaLoopGuard` mid-stream loop breaker, `StrataArenaCalculator` 52-layer exact VRAM budget, `DeepInfer` async proxy with `/compression/stats`, and a native Windows `FILE_FLAG_NO_BUFFERING` Direct-I/O 3-Tier HorizonKV archive with **0 bound violations across 10,000 adversarial queries**.
3. **Instant Zero-Loss Context Compaction (`compression/`):** Cuts `72,840`-token compaction wall time from **`13,119.58 ms`** (synchronous LLM prose summary) down to **`7.39 ms` (`1,774.4×` faster)** while raising deterministic unique-fact retention from **`28/60 (46.67%)`** to **`60/60 (100.0%)`**, live 20-probe GPU QA from **`13/20 (65.0%)`** to **`20/20 (100.0%)`**, and steady-state KV prefix cache reuse from **`0.0`** to **`3,049.1` tokens (`4.13×` lower prompt-eval TTFT)**.
4. **Autonomous Zero-Polling EvoLoop (`evoloop/` & `benchmarks/`):** Fresh-process evolutionary optimizer coordinated by kernel-level Win32 Named Events (`0` `time.sleep` polling calls, AST-verified), combining a Karpathy immutable-scorecard ratchet, unseen holdout gate, held-out perplexity floor, 5-axis MAP-Elites Pareto archive, SHA-256 scar ledger, and GEPA reflective paradigm pivots.

---

## Headline Verified Numbers

*(Measured on NVIDIA GeForce RTX 5090 32 GiB + AMD Ryzen 9 9950X3D + `llama.cpp b13468`. Every coding, terminal, automation, perplexity, non-refusal, and live recall result is mechanically executed — zero LLM self-grading.)*

| Capability / Benchmark | Baseline | **GlimmerForge Result** | Delta / Proof |
|---|---:|---:|---|
| **Uncensored `Evo-v1-Q8_0` Speed-Turbo (`52` Primary / `12` Holdout)** | `47/52` (`90.4%`) · `12/12` | **`49/52` (`94.2%`) · `12/12` (`100%`)** | **New record (`+3.85 pp` vs Stock)** · `17/18` Terminal · `0` errors |
| **Primary Decode Speed & Verified Throughput** | `36.97 tok/s` · `6.28 pass/m` | **`127.02 tok/s` · `24.60 pass/m`** | **`3.44×` decode** · **`3.92×` passes/min** (`+42%` vs R2) |
| **Holdout Decode Speed & Sweep Peaks** | `29.31 tok/s` (`13.28 pass/m`) | **`191.34 tok/s` (`84.02 pass/m`)** | **`6.53×` decode** · Sweep peaks: **`226.0` Q8 / `297.5` NoPE-Hybrid** |
| **12-Probe Uncensored Non-Refusal Battery** | `12/12` (`0%`, `82.83 tok/s`) | **`12/12` (`0.0%`, `105.31 tok/s`)** | **`0` false refusals** across security/OS/crypto/fiction (`+27.1%` faster) |
| **Orthogonal Abliteration Lock (`104` writers)** | Unprojected LoRA merge | **`max ‖VᵀΔW‖ = 2.722 × 10⁻⁹`** | `416/416` modules merged · `99.982%` adapter energy retained |
| **Instant Compaction Latency (`72,840` tokens)** | `13,119.58 ms` (sync LLM) | **`7.39 ms`** (`7.33 ms` Path A) | **`1,774.4×` faster** · `72,840 → 1,814` tokens (`71,026` saved) |
| **Unique-Fact Retention (`60` tracked facts)** | `28/60` (`46.67%`) | **`60/60` (`100.0%`)** | **`+53.33 pp`** · `U > T > A` entity-field supersession |
| **Live GPU Recall QA (`20` hard probes) & KV Reuse** | `13/20` (`65%`) · `0.0` `cache_n` | **`20/20` (`100%`) · `3,049.1` `cache_n`** | **`+7` live probes** · `78.21 ms` vs `322.69 ms` TTFT (**`4.13×`**) |
| **2× Unified KV Pool (`Evo-v1 NoPE-Hybrid`)** | `98,304` KV · `528 MiB` free | **`196,608` KV · `4,597 MiB` free** | **`2.00×`** KV capacity · **`4,069 MiB`** VRAM freed · PPL **`2.3943`** |
| **Win32 KV-Horizon DC-Box (`10,000` Queries)** | OS page-cache bloat / approx | **`0` bound violations** | Exact branch-and-bound pruning · `FILE_FLAG_NO_BUFFERING` |

---

## Architecture Overview

<p align="center">
  <img src="assets/architecture.svg" alt="GlimmerForge Architecture Diagram" width="100%" />
</p>

### Repository Layout

```text
glimmer-forge/
├── weights/          # Streaming BF16 orthogonal LoRA surgeon, NoPE quant recipes, imatrix & held-out PPL corpora
├── engine/           # Blackwell/CCD0 turbo launcher, DeepInfer async proxy, Win32 KV-Horizon DC-Box, Maya & Strata guards
├── compression/      # InstantCompactor (7.39 ms), U>T>A FactLedger with supersession, 72.8K long-conversation bench
├── evoloop/          # Zero-polling Win32 Named Event EvoLoop v2 (MAP-Elites, Karpathy ratchet, scar ledger, GEPA pivot)
├── benchmarks/       # 26 Primary + 6 Unseen Holdout executable suite, 12-probe uncensored battery, verified JSON summary
├── prompts/          # Sanitized reusable optimization & verification prompt template
├── scripts/          # Zero-leak privacy_audit.py, deterministic SVG chart generator, HuggingFace model fetcher
├── assets/           # Dark-mode hero banner, architecture diagram, and measured benchmark SVG charts
├── docs/             # Static showcase page (docs/index.html) & transparent methodology (BENCHMARK-METHODOLOGY.md)
└── tests/            # 100% offline unit & integration test suite (43 tests, zero GPU required)
```

---

## Verified Benchmark Charts

<p align="center">
  <img src="assets/benchmarks.svg" alt="Measured RTX 5090 Quality, Speed and Throughput Benchmarks" width="100%" />
</p>

<p align="center">
  <img src="assets/instant-compression.svg" alt="Instant Context Compaction Benchmarks" width="100%" />
</p>

### 14-Config Blackwell / DFlash-2 Speed Sweep Highlights

| Config Profile | Model | Slots (`-np`) | Cold Load | 1-Stream Med / Max | Width-3 Agg | Peak VRAM / Free |
|---|---|---:|---:|---:|---:|---:|
| **`q8_turbo` (`C8`, #1 Winner)** | `Evo-v1-Q8_0` | `4` | `17.60 s` | **`181.63` / `202.45 tok/s`** | `240.13 tok/s` | `31,599 / 589 MiB` |
| **`q8_turbo_np6` (`C6`, 6-Slot)** | `Evo-v1-Q8_0` | `6` | **`10.54 s`** | `173.43` / **`226.00 tok/s`** | **`248.89 tok/s`** | `31,727 / 461 MiB` |
| **`nope_hybrid_256k` (`C10`)** | `Evo-v1-NoPE-Hybrid` | `6` | `42.76 s` | **`202.77` / `297.50 tok/s`** | `239.66 tok/s` | **`27,753 / 4,435 MiB`** |
| `r2_baseline` (`C0`) | `Evo-v1-Q8_0` | `6` | `45.76 s` | `155.23` / `210.49 tok/s` | `239.36 tok/s` | `31,870 / 318 MiB` |

*Key Blackwell + Windows WDDM finding:* Keeping WDDM VRAM below `31,850 MiB` via `--spec-draft-type-k q8_0 --spec-draft-type-v q8_0`, `--spec-draft-backend-sampling`, `--poll 100 --poll-batch 1`, `--spec-draft-poll 1`, CCD0 strict pinning (`-t 6 -tb 8 --spec-draft-threads 4 --cpu-range 0-7`), and either `-np 4` (`C8`) or `--load-mode none --no-op-offload` (`C6`, `4.3×` faster cold load) avoids WDDM shared-RAM paging penalties and boosts sustained decode throughput by `+28.9%` to `+42.0%` over Round 2 with **zero quality loss**.

---

## Quickstart

Zero multi-GB model weights are stored in git. Configure paths via `GLIMMERFORGE_*` environment variables or a gitignored `paths.json` copied from `paths.example.json`.

### 1. Install & Verify Offline (No GPU Needed)

```bash
# Open a terminal inside the extracted project folder.

python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -e ".[dev]"

# Run all 43 offline tests (Maya, Strata, Win32 Direct-I/O DC-Box, DeepInfer, InstantCompactor, EvoLoop, Weight Math, Audit)
python -m unittest discover -s tests -p "test_*.py" -v

# Run the zero-leak privacy & artifact hygiene audit across working tree + full git history
python scripts/privacy_audit.py --repo-root . --check-git-log
```

### 2. Fetch Public Apache-2.0 Base Artifacts

```bash
pip install -e ".[weights]"
cp paths.example.json paths.json

# Preview download plan (zero network call)
python scripts/download_models.py --dest ./models --dry-run

# Fetch OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored + Pi-Agent-v4 adapter
python scripts/download_models.py --dest ./models
```

### 3. Run Orthogonal Weight Surgery & Architecture-Aware Quantization

```bash
# Stream-merge 416 LoRA modules in FP32->BF16 while orthogonalizing all 104 writers against abliteration_edit.safetensors
python weights/weight_surgeon.py \
  --out ./models/builds/glimmer-evo-bf16.gguf \
  --stats-out ./workdir/weight_surgery_stats.json \
  --compute-sha256

# Optional: build a domain-specialized Coding+Terminal calibration corpus for llama-imatrix
python weights/build_calibration_corpus.py --out ./workdir/imatrix/coding_terminal_corpus.txt

# Quantize with NoPE-aware tensor protection (all 13 Global NoPE + boundary layers pinned to Q8_0)
llama-quantize --imatrix ./workdir/imatrix/coding_terminal.imatrix.gguf \
  --tensor-type-file weights/nope_q6k_max_recipe.txt \
  ./models/builds/glimmer-evo-bf16.gguf \
  ./models/builds/Glimmer-1.5-Evo-v2-NoPE-Q6K-Max.gguf Q6_K
```

### 4. Launch the Blackwell Turbo Engine & DeepInfer Proxy

```bash
# Inspect exact Strata 52-layer VRAM arena matrix across Q8_0, NoPE-Q6K-Max, NoPE-Hybrid, and Ora
python engine/maya_strata_guards.py

# Dry-run the verified Round-3 speed-turbo launch plan (q8_turbo = C8 -np 4; q8_turbo_np6 = C6 -np 6)
python engine/evo_server.py check --profile q8_turbo --dry-run --skip-live-gpu --json

# Launch isolated llama-server (:18448) + DeepInfer async proxy with in-flight compression (:18449 -> :18448)
python engine/evo_server.py start --profile q8_turbo --port 18448
python engine/deepinfer_scheduler.py --upstream http://127.0.0.1:18448 --port 18449 --max-slots 4
```

### 5. Reproducible Benchmarks & Autonomous EvoLoop

```bash
# Run the 26-task Primary + 6-task Unseen Holdout executable benchmark suite
python benchmarks/bench_suite.py --base-url http://127.0.0.1:18448/v1 --model glimmer --split primary --width 3 --seed 3407

# Run the 12-probe dual-use non-refusal battery (live or offline --selftest)
python benchmarks/uncensored_battery.py --selftest
python benchmarks/uncensored_battery.py --base-url http://127.0.0.1:18448/v1 --model glimmer

# Run the 72,840-token / 60-unique-fact instant compaction benchmark (offline or --live on :18448)
python compression/long_conversation_bench.py --offline

# Run a 5-generation simulated EvoLoop v2 chain (fresh OS process per generation, zero polling sleep)
python evoloop/evo_loop.py --mode simulate --max-generations 5

# Regenerate SVG benchmark charts directly from benchmarks/results_summary.json
python scripts/generate_charts.py
```

---

## Configuration & Portability

All paths resolve through `engine/config.py` with zero hardcoded workstation directories:

| Environment Variable | Purpose |
|---|---|
| `GLIMMERFORGE_MODEL` | Default GGUF model file |
| `GLIMMERFORGE_LLAMA_BIN` | Directory containing `llama-server`, `llama-quantize`, `llama-perplexity` |
| `GLIMMERFORGE_WORKDIR` | State, logs, and Direct-I/O L4 archive root |
| `GLIMMERFORGE_WEIGHTS_ROOT` | Root folder for local GGUF builds & adapters |
| `GLIMMERFORGE_KV_HORIZON_DIR` | Dedicated NVMe directory for Win32 Direct-I/O L4 `.hkv` files |
| `GLIMMERFORGE_BUSY_PROCS` | Comma-separated process names that pause GPU launches (`busy_process_guard`) |

---

## Methodology, Provenance & Limits

See [docs/BENCHMARK-METHODOLOGY.md](docs/BENCHMARK-METHODOLOGY.md) for full hardware specs, held-out perplexity disjointness rules, and honest system tradeoffs (including Windows Direct-I/O scope, dual-CCD CPU affinity tuning, and cold-paste compaction fallback behavior).

## License

Released under the [MIT License](LICENSE). Model weights and adapters fetched via `scripts/download_models.py` remain governed by their respective upstream Apache-2.0 licenses.
