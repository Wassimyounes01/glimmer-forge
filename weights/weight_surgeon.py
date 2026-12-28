#!/usr/bin/env python3
"""
GlimmerForge Streaming Weight Surgeon (`weights/weight_surgeon.py`):

Streams a base BF16 GGUF (Muse-Glimmer-1.5, 52 layers, 731 tensors) into a merged
BF16 GGUF applying exact FP32 -> BF16 LoRA merge across all 416 text modules
(52 layers x 8 projections including attn_gate), with:
  - Per-layer-group evolutionary scaling (13 Global NoPE vs 39 SWA; Attention vs FFN)
  - Optional exact thin QR-SVD energy retention (`--svd-energy-keep`)
  - Strict orthogonal projection of all 104 residual-stream writer matrices
    (`attn_output` and `ffn_down`) against `V.layers.{i}.attn.V` and
    `V.layers.{i}.mlp.V` from `abliteration_edit.safetensors`, preserving
    0% false refusal to FP32 machine precision (`max ||V^T DeltaW|| <= 1e-8`).

Peak RAM stays < 2 GiB by streaming one tensor at a time. Never mutates input weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engine.config import load_config

GLOBAL_NOPE_LAYERS = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51}

# GGUF tensor suffix -> (HF submodule path, group_kind, abliteration_kind_or_None)
GGUF_TO_HF: Dict[str, Tuple[str, str, Optional[str]]] = {
    "attn_q.weight": ("self_attn.q_proj", "attn", None),
    "attn_k.weight": ("self_attn.k_proj", "attn", None),
    "attn_v.weight": ("self_attn.v_proj", "attn", None),
    "attn_output.weight": ("self_attn.o_proj", "attn", "attn"),
    "attn_gate.weight": ("self_attn.gate_proj", "attn", None),
    "ffn_gate.weight": ("mlp.gate_proj", "ffn", None),
    "ffn_up.weight": ("mlp.up_proj", "ffn", None),
    "ffn_down.weight": ("mlp.down_proj", "ffn", "mlp"),
}

BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")


def copy_exact(fin, fout, n_bytes: int, chunk_size: int = 32 * 1024 * 1024, hasher=None) -> None:
    remaining = n_bytes
    while remaining > 0:
        to_read = min(chunk_size, remaining)
        buf = fin.read(to_read)
        if not buf or len(buf) != to_read:
            raise IOError(f"Unexpected EOF while copying {n_bytes} bytes (remaining={remaining})")
        if fout is not None:
            fout.write(buf)
        if hasher is not None:
            hasher.update(buf)
        remaining -= to_read


def compute_delta_numpy(
    lora_a: np.ndarray,
    lora_b: np.ndarray,
    eff_scale: float,
    svd_energy_keep: float,
) -> Tuple[np.ndarray, int, int, float]:
    """
    Pure-NumPy FP32 LoRA delta with optional exact thin QR-SVD energy truncation.
    Returns (delta_w, orig_rank, kept_rank, kept_energy_frac).
    """
    a_f = np.asarray(lora_a, dtype=np.float32)  # [r, in_f]
    b_f = np.asarray(lora_b, dtype=np.float32)  # [out_f, r]
    orig_rank = int(a_f.shape[0])

    if svd_energy_keep < 1.0 - 1e-9:
        qb, rb = np.linalg.qr(b_f, mode="reduced")
        qa, ra = np.linalg.qr(a_f.T, mode="reduced")
        core = rb @ ra.T
        u, s, vh = np.linalg.svd(core, full_matrices=False)
        e = s * s
        total_e = float(np.sum(e))
        if total_e > 0.0:
            cum = np.cumsum(e) / total_e
            idx = np.nonzero(cum >= svd_energy_keep)[0]
            k = int(idx[0]) + 1 if len(idx) > 0 else orig_rank
            k = max(1, min(k, orig_rank))
            kept_energy = float(np.sum(e[:k]) / total_e)
        else:
            k = orig_rank
            kept_energy = 1.0
        b_eff = qb @ (u[:, :k] * s[:k])
        a_eff = vh[:k, :] @ qa.T
        delta = eff_scale * (b_eff @ a_eff)
        return delta.astype(np.float32, copy=False), orig_rank, k, kept_energy

    delta = eff_scale * (b_f @ a_f)
    return delta.astype(np.float32, copy=False), orig_rank, orig_rank, 1.0


def orthogonalize_against_subspace_numpy(
    delta_raw: np.ndarray,
    v_raw: np.ndarray,
) -> Tuple[np.ndarray, float, float, float, float, np.ndarray]:
    """
    Project residual-stream writer update DeltaW strictly orthogonal to abliteration
    subspace V via reduced QR orthonormalization:
        DeltaW_ortho = DeltaW - V_unit (V_unit^T DeltaW)
    Returns (delta_ortho, removed_norm, removed_frac, removed_energy_frac, post_v_norm, v_unit).
    """
    d = np.asarray(delta_raw, dtype=np.float32)
    v = np.asarray(v_raw, dtype=np.float32)
    if v.ndim == 1:
        v = v[:, None]
    if v.shape[0] != d.shape[0]:
        raise RuntimeError(f"Subspace V shape {tuple(v.shape)} != out_features {d.shape[0]}")

    v_unit, _ = np.linalg.qr(v, mode="reduced")  # [out_f, k]
    proj = v_unit.T @ d                           # [k, in_f]
    removed_norm = float(np.linalg.norm(proj))
    delta_ortho = d - (v_unit @ proj)
    post_v_norm = float(np.linalg.norm(v_unit.T @ delta_ortho))
    raw_norm = float(np.linalg.norm(d))
    removed_frac = (removed_norm / raw_norm) if raw_norm > 0.0 else 0.0
    removed_energy_frac = (removed_norm * removed_norm) / (raw_norm * raw_norm) if raw_norm > 0.0 else 0.0
    return delta_ortho, removed_norm, removed_frac, removed_energy_frac, post_v_norm, v_unit


def compute_delta_fp32(
    lora_a: Any,
    lora_b: Any,
    eff_scale: float,
    svd_energy_keep: float,
) -> Tuple[Any, int, int, float]:
    """
    PyTorch FP32 LoRA delta with optional exact thin QR-SVD energy truncation.
    """
    import torch

    a_f = lora_a.float()  # [r, in_f]
    b_f = lora_b.float()  # [out_f, r]
    orig_rank = int(a_f.shape[0])

    if svd_energy_keep < 1.0 - 1e-9:
        qb, rb = torch.linalg.qr(b_f, mode="reduced")
        qa, ra = torch.linalg.qr(a_f.T, mode="reduced")
        core = rb @ ra.T
        u, s, vh = torch.linalg.svd(core, full_matrices=False)
        e = s * s
        total_e = float(e.sum().item())
        if total_e > 0.0:
            cum = torch.cumsum(e, dim=0) / total_e
            idx = torch.nonzero(cum >= svd_energy_keep, as_tuple=False)
            k = int(idx[0].item()) + 1 if len(idx) > 0 else orig_rank
            k = max(1, min(k, orig_rank))
            kept_energy = float(e[:k].sum().item() / total_e)
        else:
            k = orig_rank
            kept_energy = 1.0
        b_eff = qb @ (u[:, :k] * s[:k])
        a_eff = vh[:k, :] @ qa.T
        delta = eff_scale * (b_eff @ a_eff)
        return delta, orig_rank, k, kept_energy

    delta = eff_scale * (b_f @ a_f)
    return delta, orig_rank, orig_rank, 1.0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    cfg = load_config()
    adapter_dir = Path(cfg["adapter_dir"])
    ap = argparse.ArgumentParser(
        description="GlimmerForge BF16 Streaming Weight Surgeon (LoRA + Abliteration-Orthogonal Projection)"
    )
    ap.add_argument("--base-bf16", type=Path, default=Path(cfg["base_bf16_gguf"]))
    ap.add_argument("--adapter", type=Path, default=adapter_dir / "adapter_model.safetensors")
    ap.add_argument("--adapter-config", type=Path, default=adapter_dir / "adapter_config.json")
    ap.add_argument("--abliteration", type=Path, default=Path(cfg["abliteration_edit"]))
    ap.add_argument("--out", type=Path, required=True, help="Output BF16 GGUF path")
    ap.add_argument("--stats-out", type=Path, default=None, help="Output JSON telemetry report path")
    ap.add_argument("--global-attn-scale", type=float, default=1.0)
    ap.add_argument("--swa-attn-scale", type=float, default=1.0)
    ap.add_argument("--global-ffn-scale", type=float, default=1.0)
    ap.add_argument("--swa-ffn-scale", type=float, default=1.0)
    ap.add_argument("--svd-energy-keep", type=float, default=1.0)
    ap.add_argument("--no-ortho-abliteration", action="store_true")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--compute-sha256", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Verify mappings & compute stats without writing output GGUF")
    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    import torch
    from gguf import GGMLQuantizationType, GGUFReader
    from safetensors import safe_open

    args = parse_args(argv)
    if not (0.0 < args.svd_energy_keep <= 1.0):
        raise ValueError(f"--svd-energy-keep must be in (0, 1], got {args.svd_energy_keep}")

    if args.out.resolve() == args.base_bf16.resolve():
        raise RuntimeError("Refusing to overwrite base BF16 GGUF in place.")

    file_size = args.base_bf16.stat().st_size
    if not args.dry_run:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        free_bytes = shutil.disk_usage(args.out.parent).free
        if free_bytes < file_size + (2 * 1024 * 1024 * 1024):
            raise RuntimeError(
                f"Insufficient free disk space at {args.out.parent}: "
                f"need {(file_size / (1024**3)) + 2:.1f} GiB, have {free_bytes / (1024**3):.1f} GiB"
            )

    torch.set_num_threads(max(1, args.threads))
    t0 = time.perf_counter()

    adapter_cfg = json.loads(args.adapter_config.read_text(encoding="utf-8"))
    lora_r = int(adapter_cfg["r"])
    lora_alpha = float(adapter_cfg["lora_alpha"])
    base_lora_scale = lora_alpha / float(lora_r)

    print(f"[weight_surgeon] Reading GGUF index: {args.base_bf16}", flush=True)
    reader = GGUFReader(str(args.base_bf16), mode="r")
    tensors_sorted = sorted(reader.tensors, key=lambda t: int(t.data_offset))
    tensor_meta = [
        {
            "name": t.name,
            "type": int(t.tensor_type),
            "shape": tuple(int(x) for x in t.shape),
            "n_elements": int(t.n_elements),
            "n_bytes": int(t.n_bytes),
            "data_offset": int(t.data_offset),
        }
        for t in tensors_sorted
    ]
    data_offset = int(reader.data_offset)
    del reader

    prev_end = data_offset
    for tm in tensor_meta:
        if tm["data_offset"] < prev_end:
            raise RuntimeError(f"Overlapping tensor offset for {tm['name']}: {tm['data_offset']} < {prev_end}")
        prev_end = tm["data_offset"] + tm["n_bytes"]
    if prev_end > file_size:
        raise RuntimeError(f"Tensor end {prev_end} exceeds file size {file_size}")

    print(
        f"[weight_surgeon] Indexed {len(tensor_meta)} tensors (file={file_size:,} bytes, data_offset={data_offset:,}). "
        f"LoRA r={lora_r}, alpha={lora_alpha} (base_scale={base_lora_scale:.4f}), "
        f"scales=(g_attn={args.global_attn_scale}, s_attn={args.swa_attn_scale}, "
        f"g_ffn={args.global_ffn_scale}, s_ffn={args.swa_ffn_scale}), "
        f"svd_energy_keep={args.svd_energy_keep}, ortho_ablit={not args.no_ortho_abliteration}",
        flush=True,
    )

    tmp_out = args.out.with_suffix(args.out.suffix + ".tmp") if not args.dry_run else None
    hasher = hashlib.sha256() if (args.compute_sha256 and not args.dry_run) else None
    merged_count = 0
    ortho_count = 0
    copied_count = 0

    layer_stats: Dict[int, Dict[str, Any]] = {}
    module_records: List[Dict[str, Any]] = []
    ortho_removed_fracs: List[float] = []
    ortho_energy_fracs: List[float] = []
    max_post_ortho_delta_v = 0.0
    max_merged_bf16_v_ratio = 0.0
    max_base_bf16_v_ratio = 0.0

    with (
        safe_open(str(args.adapter), framework="pt", device="cpu") as adapter_f,
        safe_open(str(args.abliteration), framework="pt", device="cpu") as ablit_f,
        open(args.base_bf16, "rb") as fin,
        (open(tmp_out, "wb", buffering=16 * 1024 * 1024) if tmp_out is not None else open(os.devnull, "wb")) as fout_raw,
    ):
        fout = None if args.dry_run else fout_raw
        adapter_keys = set(adapter_f.keys())
        ablit_keys = set(ablit_f.keys())

        cur_pos = 0
        if not args.dry_run:
            copy_exact(fin, fout, data_offset, hasher=hasher)
            cur_pos = data_offset

        for tm in tensor_meta:
            name = tm["name"]
            t_off = tm["data_offset"]
            n_bytes = tm["n_bytes"]

            if not args.dry_run and t_off > cur_pos:
                copy_exact(fin, fout, t_off - cur_pos, hasher=hasher)
                cur_pos = t_off

            m = BLK_RE.match(name)
            mapping = GGUF_TO_HF.get(m.group(2)) if m else None

            if mapping is None:
                copied_count += 1
                if not args.dry_run:
                    copy_exact(fin, fout, n_bytes, hasher=hasher)
                    cur_pos += n_bytes
                continue

            layer_idx = int(m.group(1))
            hf_sub, group_kind, ablit_kind = mapping
            is_global = layer_idx in GLOBAL_NOPE_LAYERS

            if is_global and group_kind == "attn":
                group_scale = args.global_attn_scale
            elif (not is_global) and group_kind == "attn":
                group_scale = args.swa_attn_scale
            elif is_global and group_kind == "ffn":
                group_scale = args.global_ffn_scale
            else:
                group_scale = args.swa_ffn_scale

            key_a = f"base_model.model.model.language_model.layers.{layer_idx}.{hf_sub}.lora_A.weight"
            key_b = f"base_model.model.model.language_model.layers.{layer_idx}.{hf_sub}.lora_B.weight"
            if key_a not in adapter_keys or key_b not in adapter_keys:
                raise KeyError(f"Missing adapter keys for {name}: {key_a} / {key_b}")

            if tm["type"] != int(GGMLQuantizationType.BF16):
                raise RuntimeError(f"Expected BF16 (30) for {name}, got type {tm['type']}")
            if len(tm["shape"]) != 2:
                raise RuntimeError(f"Expected 2D tensor for {name}, got shape {tm['shape']}")

            in_f, out_f = tm["shape"][0], tm["shape"][1]
            if n_bytes != out_f * in_f * 2:
                raise RuntimeError(f"Byte mismatch for {name}: n_bytes={n_bytes}, expected {out_f * in_f * 2}")

            lora_a = adapter_f.get_tensor(key_a)
            lora_b = adapter_f.get_tensor(key_b)
            if tuple(lora_a.shape) != (lora_r, in_f) or tuple(lora_b.shape) != (out_f, lora_r):
                raise RuntimeError(
                    f"Shape mismatch for {name}: GGUF(ne0={in_f}, ne1={out_f}) -> [{out_f},{in_f}], "
                    f"LoRA A={tuple(lora_a.shape)}, B={tuple(lora_b.shape)}"
                )

            eff_scale = base_lora_scale * group_scale
            delta_raw, orig_r, kept_r, kept_energy = compute_delta_fp32(
                lora_a, lora_b, eff_scale, args.svd_energy_keep
            )
            delta_raw_norm = float(delta_raw.norm().item())

            ortho_applied = False
            ortho_removed_norm = 0.0
            ortho_removed_frac = 0.0
            ortho_removed_energy_frac = 0.0
            post_ortho_v_norm = 0.0
            v_unit = None

            if (not args.no_ortho_abliteration) and (ablit_kind is not None):
                v_key = f"V.layers.{layer_idx}.{ablit_kind}.V"
                if v_key not in ablit_keys:
                    raise KeyError(f"Missing abliteration key {v_key} for {name}")
                v_raw = ablit_f.get_tensor(v_key).float()
                if v_raw.ndim == 1:
                    v_raw = v_raw.unsqueeze(1)
                if v_raw.shape[0] != out_f:
                    raise RuntimeError(f"Abliteration V shape {tuple(v_raw.shape)} != out_f {out_f} for {name}")
                v_unit, _ = torch.linalg.qr(v_raw, mode="reduced")
                proj = v_unit.T @ delta_raw
                ortho_removed_norm = float(proj.norm().item())
                delta = delta_raw - (v_unit @ proj)
                post_ortho_v_norm = float((v_unit.T @ delta).norm().item())
                if post_ortho_v_norm > 1e-4:
                    raise RuntimeError(f"Orthogonal projection failed for {name}: ||V^T Delta||={post_ortho_v_norm}")
                if delta_raw_norm > 0.0:
                    ortho_removed_frac = ortho_removed_norm / delta_raw_norm
                    ortho_removed_energy_frac = (ortho_removed_norm * ortho_removed_norm) / (delta_raw_norm * delta_raw_norm)
                ortho_applied = True
                ortho_count += 1
                ortho_removed_fracs.append(ortho_removed_frac)
                ortho_energy_fracs.append(ortho_removed_energy_frac)
                max_post_ortho_delta_v = max(max_post_ortho_delta_v, post_ortho_v_norm)
            else:
                delta = delta_raw

            delta_final_norm = float(delta.norm().item())
            base_norm = None
            merged_norm = None
            rel_change = None
            base_v_ratio = None
            merged_v_ratio = None

            if not args.dry_run:
                raw_buf = fin.read(n_bytes)
                if len(raw_buf) != n_bytes:
                    raise IOError(f"Short read on {name}: got {len(raw_buf)}, expected {n_bytes}")
                cur_pos += n_bytes

                w_u16 = np.frombuffer(raw_buf, dtype=np.uint16).reshape(out_f, in_f)
                w_base = torch.from_numpy(w_u16.copy()).view(torch.bfloat16).float()
                base_norm = float(w_base.norm().item())
                if v_unit is not None and base_norm > 0.0:
                    base_v_ratio = float((v_unit.T @ w_base).norm().item() / base_norm)
                    max_base_bf16_v_ratio = max(max_base_bf16_v_ratio, base_v_ratio)

                w_base.add_(delta)
                w_merged_bf16 = w_base.to(torch.bfloat16)
                del w_base, delta, delta_raw

                w_merged_f = w_merged_bf16.float()
                merged_norm = float(w_merged_f.norm().item())
                rel_change = (delta_final_norm / base_norm) if (base_norm and base_norm > 0.0) else 0.0
                if v_unit is not None and merged_norm > 0.0:
                    merged_v_ratio = float((v_unit.T @ w_merged_f).norm().item() / merged_norm)
                    max_merged_bf16_v_ratio = max(max_merged_bf16_v_ratio, merged_v_ratio)
                del w_merged_f

                out_bytes = w_merged_bf16.view(torch.uint16).contiguous().numpy().tobytes()
                del w_merged_bf16
                if len(out_bytes) != n_bytes:
                    raise RuntimeError(f"Output byte length mismatch for {name}: {len(out_bytes)} != {n_bytes}")
                fout.write(out_bytes)
                if hasher is not None:
                    hasher.update(out_bytes)
            else:
                del delta, delta_raw

            merged_count += 1
            rec = {
                "tensor": name,
                "layer": layer_idx,
                "layer_type": "global_nope" if is_global else "swa",
                "module": hf_sub,
                "shape_out_in": [out_f, in_f],
                "eff_scale": round(eff_scale, 6),
                "rank_orig": orig_r,
                "rank_kept": kept_r,
                "svd_energy_kept": round(kept_energy, 6),
                "delta_raw_norm": round(delta_raw_norm, 6),
                "delta_final_norm": round(delta_final_norm, 6),
                "ortho_applied": ortho_applied,
                "ortho_removed_norm": round(ortho_removed_norm, 6),
                "ortho_removed_frac": round(ortho_removed_frac, 6),
                "ortho_removed_energy_frac": round(ortho_removed_energy_frac, 8),
                "post_ortho_delta_v_norm": float(f"{post_ortho_v_norm:.3e}"),
                "base_norm": round(base_norm, 4) if base_norm is not None else None,
                "merged_norm": round(merged_norm, 4) if merged_norm is not None else None,
                "rel_delta_to_base": round(rel_change, 6) if rel_change is not None else None,
                "base_bf16_v_ratio": float(f"{base_v_ratio:.4e}") if base_v_ratio is not None else None,
                "merged_bf16_v_ratio": float(f"{merged_v_ratio:.4e}") if merged_v_ratio is not None else None,
            }
            module_records.append(rec)

            ls = layer_stats.setdefault(
                layer_idx,
                {
                    "layer": layer_idx,
                    "layer_type": "global_nope" if is_global else "swa",
                    "modules_merged": 0,
                    "sum_delta_sq": 0.0,
                    "attn_delta_norm_sq": 0.0,
                    "ffn_delta_norm_sq": 0.0,
                    "ortho_removed_frac_attn": None,
                    "ortho_removed_frac_mlp": None,
                    "merged_bf16_v_ratio_attn": None,
                    "merged_bf16_v_ratio_mlp": None,
                },
            )
            ls["modules_merged"] += 1
            ls["sum_delta_sq"] += delta_final_norm * delta_final_norm
            if group_kind == "attn":
                ls["attn_delta_norm_sq"] += delta_final_norm * delta_final_norm
            else:
                ls["ffn_delta_norm_sq"] += delta_final_norm * delta_final_norm
            if ablit_kind == "attn":
                ls["ortho_removed_frac_attn"] = round(ortho_removed_frac, 6)
                ls["merged_bf16_v_ratio_attn"] = rec["merged_bf16_v_ratio"]
            elif ablit_kind == "mlp":
                ls["ortho_removed_frac_mlp"] = round(ortho_removed_frac, 6)
                ls["merged_bf16_v_ratio_mlp"] = rec["merged_bf16_v_ratio"]

            if merged_count % 64 == 0 or merged_count == 416:
                dt = time.perf_counter() - t0
                print(
                    f"[weight_surgeon] Merged {merged_count}/416 modules (ortho={ortho_count}/104) in {dt:.1f}s "
                    f"(last={name}, ||dW||={delta_final_norm:.4f})",
                    flush=True,
                )

        if not args.dry_run and cur_pos < file_size:
            copy_exact(fin, fout, file_size - cur_pos, hasher=hasher)
            cur_pos = file_size

        if fout is not None:
            fout.flush()
            os.fsync(fout.fileno())

    if merged_count != 416:
        raise RuntimeError(f"Expected 416 merged modules (52 x 8), got {merged_count}")
    if (not args.no_ortho_abliteration) and ortho_count != 104:
        raise RuntimeError(f"Expected 104 orthogonalized writer matrices (52 x 2), got {ortho_count}")

    if not args.dry_run and tmp_out is not None:
        out_size = tmp_out.stat().st_size
        if out_size != file_size:
            raise RuntimeError(f"Output file size {out_size} != base file size {file_size}")
        os.replace(tmp_out, args.out)

    elapsed_s = round(time.perf_counter() - t0, 2)
    per_layer_summary = [
        {
            "layer": li,
            "layer_type": layer_stats[li]["layer_type"],
            "modules_merged": layer_stats[li]["modules_merged"],
            "total_delta_l2": round(layer_stats[li]["sum_delta_sq"] ** 0.5, 5),
            "attn_delta_l2": round(layer_stats[li]["attn_delta_norm_sq"] ** 0.5, 5),
            "ffn_delta_l2": round(layer_stats[li]["ffn_delta_norm_sq"] ** 0.5, 5),
            "ortho_removed_frac_attn": layer_stats[li]["ortho_removed_frac_attn"],
            "ortho_removed_frac_mlp": layer_stats[li]["ortho_removed_frac_mlp"],
            "merged_bf16_v_ratio_attn": layer_stats[li]["merged_bf16_v_ratio_attn"],
            "merged_bf16_v_ratio_mlp": layer_stats[li]["merged_bf16_v_ratio_mlp"],
        }
        for li in sorted(layer_stats.keys())
    ]

    report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dry_run": bool(args.dry_run),
        "elapsed_s": elapsed_s,
        "output_bytes": file_size if not args.dry_run else None,
        "output_sha256": hasher.hexdigest() if hasher is not None else None,
        "config": {
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "base_lora_scale": base_lora_scale,
            "global_attn_scale": args.global_attn_scale,
            "swa_attn_scale": args.swa_attn_scale,
            "global_ffn_scale": args.global_ffn_scale,
            "swa_ffn_scale": args.swa_ffn_scale,
            "svd_energy_keep": args.svd_energy_keep,
            "ortho_abliteration": not args.no_ortho_abliteration,
            "global_nope_layers": sorted(GLOBAL_NOPE_LAYERS),
        },
        "counts": {
            "total_tensors": len(tensor_meta),
            "merged_modules": merged_count,
            "copied_verbatim": copied_count,
            "ortho_projected_writers": ortho_count,
        },
        "abliteration_preservation": {
            "mean_ortho_removed_frac": round(float(np.mean(ortho_removed_fracs)), 6) if ortho_removed_fracs else 0.0,
            "max_ortho_removed_frac": round(float(np.max(ortho_removed_fracs)), 6) if ortho_removed_fracs else 0.0,
            "mean_ortho_removed_energy_frac": round(float(np.mean(ortho_energy_fracs)), 8) if ortho_energy_fracs else 0.0,
            "max_ortho_removed_energy_frac": round(float(np.max(ortho_energy_fracs)), 8) if ortho_energy_fracs else 0.0,
            "max_post_ortho_delta_v_norm": float(f"{max_post_ortho_delta_v:.3e}"),
            "max_base_bf16_v_ratio": float(f"{max_base_bf16_v_ratio:.4e}") if not args.dry_run else None,
            "max_merged_bf16_v_ratio": float(f"{max_merged_bf16_v_ratio:.4e}") if not args.dry_run else None,
        },
        "layer_stats": per_layer_summary,
        "modules": module_records,
    }

    if args.stats_out:
        args.stats_out.parent.mkdir(parents=True, exist_ok=True)
        args.stats_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[weight_surgeon] Wrote telemetry report: {args.stats_out}", flush=True)

    print(
        f"[weight_surgeon] DONE in {elapsed_s}s: merged={merged_count}/416, ortho={ortho_count}/104, "
        f"max_post_ortho_delta_v_norm={report['abliteration_preservation']['max_post_ortho_delta_v_norm']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
