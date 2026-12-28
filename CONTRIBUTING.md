# Contributing to GlimmerForge

Thank you for contributing to **GlimmerForge**! Every optimization in this repository follows strict reproducibility, zero-regression verification, and privacy-hygiene standards.

## Engineering Standards

1. **Measured Receipts Over Claims:** Any performance, quantization, speed, or compression improvement must include reproducible benchmark commands and measured numbers (seed, hardware, binary revision, and failure modes).
2. **Offline-First Tests:** Every module must ship unit tests under `tests/` that run 100% offline with zero GPU allocation and zero workstation-specific paths.
3. **Zero Host Paths or Secrets:** Never commit absolute local paths, personal identifiers, credentials, logs, or multi-GB model weights. All paths must resolve through `engine/config.py` (`GLIMMERFORGE_*` environment variables or gitignored `paths.json`).
4. **No Polling Loops in Event Chains:** `evoloop/evo_loop.py` enforces zero `time.sleep()` polling via AST verification; keep event-driven synchronization kernel-native.

## Local Verification Checklist

Before opening a pull request, run both gates from the repository root:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
python scripts/privacy_audit.py --repo-root . --check-git-log
```

Both commands must exit `0` with `0` failures and `0` privacy findings.

## Submitting Changes

1. Fork the repository and create a focused feature branch (`git checkout -b feat/my-improvement`).
2. Keep pull requests scoped to one subsystem (`weights/`, `engine/`, `compression/`, `evoloop/`, `benchmarks/`, or `docs/`).
3. Include before/after metrics for any engine, weight, or compression change.
