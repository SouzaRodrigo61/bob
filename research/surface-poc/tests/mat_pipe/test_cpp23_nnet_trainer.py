#!/usr/bin/env python3
"""Onda 6A Verification Suite: Bare-Metal C++23 .nnet Trainer & Legacy .mat.nn Retirement (MIT)."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
SURFACE_POC_DIR = TESTS_DIR.parent.parent
REPO_ROOT = SURFACE_POC_DIR.parent.parent
MAT_NEURAL_DIR = SURFACE_POC_DIR / "mat-neural"
MAT_PIPE_DIR = SURFACE_POC_DIR / "mat_pipe"
CPP_SRC = MAT_NEURAL_DIR / "mat_nnet_train.cpp"
GRANITE_NNET = MAT_NEURAL_DIR / "weights" / "granite_detail.nnet"
GRANITE_RECIPE = MAT_PIPE_DIR / "catalog" / "biomes" / "paredao_basalto_escuro.mat.pipe"

for p in (str(MAT_NEURAL_DIR), str(MAT_PIPE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import mat_nnet_dataset as mnd  # noqa: E402
import mat_pipe  # noqa: E402
import nnet_format as nf  # noqa: E402


class TestCpp23NnetTrainer(unittest.TestCase):
    def test_zero_legacy_mat_nn_and_loc_hygiene(self) -> None:
        self.assertEqual(list(REPO_ROOT.rglob("*.mat.nn")), [], "Legacy .mat.nn files must be removed")
        for dead in ("mat_nn_format.py", "train_mat_detail.py", "mat_neural_residual.slang"):
            self.assertFalse((MAT_NEURAL_DIR / dead).exists(), f"Legacy file must be removed: {dead}")
        self.assertTrue(CPP_SRC.is_file(), f"Missing C++23 trainer: {CPP_SRC}")
        self.assertLessEqual(len(CPP_SRC.read_text(encoding="utf-8").splitlines()), 440)
        for f in (MAT_NEURAL_DIR / "mat_nnet_dataset.py", MAT_PIPE_DIR / "mat_pipe.py", MAT_PIPE_DIR / "mat_cook.py", Path(__file__)):
            self.assertLessEqual(len(f.read_text(encoding="utf-8").splitlines()), 450, f"{f.name} > 450 LOC")
        self.assertEqual(list(MAT_NEURAL_DIR.rglob("*.png")), [])

    def test_cpp23_compile_zero_warnings(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bob-cpp23-build-") as td:
            out_bin = Path(td) / "mat_nnet_train"
            r = subprocess.run(
                ["clang++", "-O3", "-std=c++23", "-Wall", "-Wextra", str(CPP_SRC), "-o", str(out_bin)],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(r.returncode, 0, f"C++23 build failed:\n{r.stderr}")
            self.assertEqual(r.stderr.strip(), "", f"Expected 0 compiler warnings, got:\n{r.stderr}")
            self.assertTrue(out_bin.is_file())

    def test_cpp23_training_speed_rmse_and_binary_valid(self) -> None:
        ref = Path.home() / ".cache" / "bob-refs" / "patterns" / "ref_granite_rock_macro.jpg"
        if not ref.is_file():
            self.skipTest(f"Reference photo not present: {ref}")
        with tempfile.TemporaryDirectory(prefix="bob-cpp23-train-") as td:
            out_nnet = Path(td) / "smoke_granite.nnet"
            info = mnd.train_mat_nnet("granite", ref, out_nnet, grid_n=32, steps=250, lr=4e-3, seed=67, loop_k=3)
            self.assertTrue(out_nnet.is_file())
            self.assertEqual(out_nnet.stat().st_size, nf.BUNDLE_BYTES)
            self.assertEqual(info["bytes"], 2848)
            self.assertEqual(info["nan_count"], 0)
            self.assertLessEqual(info["quant_rmse_vs_fp32"], 0.01)
            self.assertGreater(info["steps_per_sec"], 100.0)
            self.assertLess(info["relief_loss_final"], info["relief_loss_init"])
            self.assertLess(info["optics_loss_final"], info["optics_loss_init"])
            b = nf.load_nnet(out_nnet)
            self.assertEqual(b.loop_k, 3)

    def test_granite_detail_nnet_and_recipe_wired(self) -> None:
        self.assertTrue(GRANITE_NNET.is_file(), f"Missing {GRANITE_NNET}")
        self.assertEqual(GRANITE_NNET.stat().st_size, nf.BUNDLE_BYTES)
        b = nf.load_nnet(GRANITE_NNET)
        self.assertIn(b.loop_k, (2, 3))
        all_f = b.scales + b.b_in + b.b_out + b.optics_weights + [v for row in (b.ln_gamma + b.ln_beta + b.b_loop) for v in row]
        self.assertTrue(all(math.isfinite(v) for v in all_f), "NaN/Inf in granite_detail.nnet")
        r0 = nf.eval_nnet_micro_relief_cpu(b, (0.25, 0.35), 0.1, 0.0, b.mat_id, 0.55, 0.85, 0.45)
        r_mip = nf.eval_nnet_micro_relief_cpu(b, (0.25, 0.35), 0.1, 4.0, b.mat_id, 0.55, 0.85, 0.45)
        r_tile = nf.eval_nnet_micro_relief_cpu(b, (1.25, 1.35), 0.1, 0.0, b.mat_id, 0.55, 0.85, 0.45)
        n0 = sum(abs(v) for v in (*r0["delta_albedo"], *r0["delta_normal_xy"]))
        nm = sum(abs(v) for v in (*r_mip["delta_albedo"], *r_mip["delta_normal_xy"]))
        dt = sum(abs(a - c) for a, c in zip(r0["delta_albedo"], r_tile["delta_albedo"]))
        self.assertGreater(n0, 1e-4)
        self.assertLess(nm, n0 * 0.35)
        self.assertGreater(dt, 1e-5)
        raw = GRANITE_RECIPE.read_bytes()
        self.assertLess(len(raw), 1024, f"{GRANITE_RECIPE.name} exceeds 1 KB")
        contract = mat_pipe.validate_recipe(mat_pipe.parse_mat_pipe(raw.decode("utf-8")))
        self.assertIsNotNone(contract["neural_detail"])
        self.assertEqual(contract["neural_detail"]["weights"], "mat-neural/weights/granite_detail.nnet")
        # Legacy .mat.nn extension must be rejected by mat_pipe
        bad_recipe = raw.decode("utf-8").replace("granite_detail.nnet", "granite_detail.mat.nn")
        with self.assertRaises(ValueError):
            mat_pipe.validate_recipe(mat_pipe.parse_mat_pipe(bad_recipe))


if __name__ == "__main__":
    unittest.main()
