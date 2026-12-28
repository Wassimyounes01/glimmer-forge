# Security Policy

## Scope & Safety Model

GlimmerForge is an open-source local LLM weight-engineering, KV-cache tiering, context-compaction, and inference-scheduling toolkit designed to run 100% offline against user-supplied local weights and local `llama.cpp` servers.

- **Zero Telemetry:** No outbound network calls are performed by the engine, proxy, compactor, or evolutionary loop. The only optional network utility is `scripts/download_models.py`, which explicitly fetches public Apache-2.0 artifacts from HuggingFace when invoked by the user.
- **Localhost-Only Defaults:** Both `engine/evo_server.py` and `engine/deepinfer_scheduler.py` bind to `127.0.0.1` by default and disable CORS credentials.
- **Secret Hygiene:** `compression/fact_ledger.py` and `weights/build_calibration_corpus.py` actively filter credentials, API keys, private keys, and authorization headers so secrets never enter persistent fact memory or quantization calibration corpora.
- **Pre-Publish Privacy Audit:** Every pull request and release runs `scripts/privacy_audit.py` across the working tree and full git commit history to prevent accidental inclusion of host paths, personal emails, tokens, or binary weight files.

## Reporting a Vulnerability

If you discover a security vulnerability (such as command injection in a benchmark harness, path traversal in Direct-I/O archive handling, or secret leakage in context compaction):

1. **Do not** open a public issue with exploit details.
2. Report privately via GitHub Security Advisories or email `security@glimmerforge.dev`.
3. Include minimal reproduction steps, affected module/commit SHA, and impact assessment.

We aim to acknowledge reports within 48 hours and publish a fix promptly.
