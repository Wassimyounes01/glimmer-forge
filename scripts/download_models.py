#!/usr/bin/env python3
"""
Fetch public Apache-2.0 Muse-Glimmer-1.5 base artifacts and optional LoRA / DFlash
draft weights from HuggingFace into a local gitignored directory (`./models` by default).

Zero model binaries are stored in this Git repository.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

DEFAULT_REPOS: Dict[str, Dict[str, object]] = {
    "base-uncensored": {
        "repo_id": "OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored",
        "allow_patterns": [
            "config.json",
            "chat_template.jinja",
            "abliteration_edit.safetensors",
            "*Q8_0*.gguf",
            "*bf16*.gguf",
            "*mmproj*.gguf",
        ],
        "notes": "Uncensored Muse-Glimmer-1.5-30B base weights, config, chat template, and abliteration subspace.",
    },
    "pi-agent-v4": {
        "repo_id": "NousResearch/Muse-Glimmer-1.5-Pi-Agent-v4-LoRA",
        "allow_patterns": ["adapter_model.safetensors", "adapter_config.json"],
        "notes": "Rank-16 coding/terminal/agentic LoRA adapter for orthogonal weight surgery.",
    },
}


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Download public Muse-Glimmer-1.5 model artifacts from HuggingFace")
    ap.add_argument(
        "--dest",
        type=Path,
        default=Path("./models"),
        help="Destination directory (default: ./models, gitignored)",
    )
    ap.add_argument(
        "--target",
        choices=("all", *DEFAULT_REPOS.keys()),
        default="all",
        help="Which artifact bundle to fetch",
    )
    ap.add_argument("--dry-run", action="store_true", help="Print download plan without network calls")
    args = ap.parse_args(argv)

    targets = list(DEFAULT_REPOS.keys()) if args.target == "all" else [args.target]
    if args.dry_run:
        for name in targets:
            spec = DEFAULT_REPOS[name]
            print(f"[dry-run] {name}: repo_id={spec['repo_id']} -> {args.dest / name}")
            print(f"          patterns={spec['allow_patterns']}")
        return 0

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print(
            "huggingface-hub is required for downloads. Install with:\n"
            "  pip install -e \".[weights]\"",
            file=sys.stderr,
        )
        return 2

    args.dest.mkdir(parents=True, exist_ok=True)
    for name in targets:
        spec = DEFAULT_REPOS[name]
        local_dir = args.dest / name
        print(f"[download] Fetching {spec['repo_id']} -> {local_dir} ...", flush=True)
        snapshot_download(
            repo_id=str(spec["repo_id"]),
            local_dir=str(local_dir),
            allow_patterns=list(spec["allow_patterns"]),  # type: ignore[arg-type]
        )
        print(f"[download] Completed {name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
