#!/usr/bin/env python3
"""
Offline unit tests for GlimmerForge orthogonal weight surgery math (`weights/weight_surgeon.py`)
and calibration corpus hygiene (`weights/build_calibration_corpus.py`).
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from weights import build_calibration_corpus, weight_surgeon


class TestWeightSurgeonMath(unittest.TestCase):
    def test_01_layer_topology_and_writer_mapping(self) -> None:
        self.assertEqual(len(weight_surgeon.GLOBAL_NOPE_LAYERS), 13)
        self.assertEqual(sorted(weight_surgeon.GLOBAL_NOPE_LAYERS), list(range(3, 52, 4)))
        self.assertEqual(len(weight_surgeon.GGUF_TO_HF), 8)
        writers = [k for k, (_, _, ab) in weight_surgeon.GGUF_TO_HF.items() if ab is not None]
        self.assertEqual(sorted(writers), ["attn_output.weight", "ffn_down.weight"])

    def test_02_orthogonal_projection_zeroes_refusal_subspace_to_fp32_precision(self) -> None:
        rng = np.random.default_rng(3407)
        out_f, in_f, r = 256, 128, 16
        lora_a = rng.standard_normal((r, in_f)).astype(np.float32) * 0.05
        lora_b = rng.standard_normal((out_f, r)).astype(np.float32) * 0.05

        delta_raw, orig_r, kept_r, energy = weight_surgeon.compute_delta_numpy(
            lora_a, lora_b, eff_scale=2.0, svd_energy_keep=1.0
        )
        self.assertEqual((orig_r, kept_r), (16, 16))
        self.assertAlmostEqual(energy, 1.0, places=6)

        # Rank-2 abliteration refusal subspace
        v_raw = rng.standard_normal((out_f, 2)).astype(np.float32)
        delta_ortho, rem_norm, rem_frac, rem_energy, post_v, v_unit = (
            weight_surgeon.orthogonalize_against_subspace_numpy(delta_raw, v_raw)
        )
        self.assertGreater(rem_norm, 0.0)
        self.assertGreater(rem_frac, 0.0)
        self.assertLess(rem_energy, 0.2)
        # Strict FP32 orthogonality proof: ||V^T DeltaW_ortho|| < 1e-5
        self.assertLess(post_v, 1e-5)
        self.assertLess(float(np.linalg.norm(v_unit.T @ delta_ortho)), 1e-5)

        # Energy conservation (Pythagorean theorem): ||DeltaW||^2 == ||DeltaW_ortho||^2 + ||proj||^2
        raw_sq = float(np.sum(delta_raw.astype(np.float64) ** 2))
        ortho_sq = float(np.sum(delta_ortho.astype(np.float64) ** 2))
        proj_sq = rem_norm * rem_norm
        self.assertAlmostEqual(ortho_sq + proj_sq, raw_sq, delta=1e-3)

    def test_03_thin_qr_svd_energy_truncation(self) -> None:
        rng = np.random.default_rng(5801)
        out_f, in_f, r = 192, 96, 16
        # Construct strongly decaying singular spectrum
        u, _ = np.linalg.qr(rng.standard_normal((out_f, r)))
        v, _ = np.linalg.qr(rng.standard_normal((in_f, r)))
        sigmas = np.geomspace(10.0, 0.05, r)
        lora_b = (u * np.sqrt(sigmas)).astype(np.float32)
        lora_a = (np.sqrt(sigmas)[:, None] * v.T).astype(np.float32)

        delta_full, _, _, _ = weight_surgeon.compute_delta_numpy(lora_a, lora_b, 1.0, 1.0)
        delta_trunc, orig_r, kept_r, kept_e = weight_surgeon.compute_delta_numpy(lora_a, lora_b, 1.0, 0.95)
        self.assertEqual(orig_r, 16)
        self.assertLess(kept_r, 16)
        self.assertGreaterEqual(kept_e, 0.95)
        # Rank of truncated delta matches kept_r
        s_trunc = np.linalg.svd(delta_trunc, compute_uv=False)
        self.assertLess(float(s_trunc[kept_r]), 1e-4)
        self.assertEqual(delta_trunc.shape, delta_full.shape)

    def test_04_quant_recipes_protect_all_13_global_nope_layers(self) -> None:
        for fname in ("nope_hybrid_recipe.txt", "nope_q6k_max_recipe.txt"):
            txt = (REPO_ROOT / "weights" / fname).read_text(encoding="utf-8")
            self.assertIn("token_embd", txt)
            self.assertIn("output", txt)
            for layer_idx in sorted(weight_surgeon.GLOBAL_NOPE_LAYERS):
                self.assertRegex(txt, rf"\b{layer_idx}\b")
        q6k_txt = (REPO_ROOT / "weights" / "nope_q6k_max_recipe.txt").read_text(encoding="utf-8")
        self.assertNotIn("q5_k", q6k_txt.lower())

    def test_05_calibration_corpus_builder_filters_secrets(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gf_cal_") as td:
            src_dir = Path(td) / "src"
            src_dir.mkdir()
            (src_dir / "clean_mod.py").write_text("def compute(x):\n    return x * 2\n" * 40, encoding="utf-8")
            fake_tok = "sk" + "-" + "AbCdEfGh1234567890XyZ"
            (src_dir / "dirty_mod.py").write_text(f"API = '{fake_tok}'\n" * 30, encoding="utf-8")
            corpus = build_calibration_corpus.harvest_code_sources([src_dir], max_bytes=64000)
            self.assertIn("clean_mod.py", corpus)
            self.assertNotIn("dirty_mod.py", corpus)
            self.assertNotIn(fake_tok, corpus)


if __name__ == "__main__":
    unittest.main(verbosity=2)
