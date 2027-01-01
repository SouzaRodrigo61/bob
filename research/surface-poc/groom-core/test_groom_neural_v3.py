#!/usr/bin/env python3
"""Plumb Neural Groom v3 — Automated Verification & Hygiene Test Suite.

Verifies:
  1. Exact parameter counts & KB budgets (< 180 KB Field, < 120 KB Dynamics, < 80 KB Light, < 380 KB Total).
  2. Training + compact .bin export + CPU reference forward pass (0 NaN/Inf, anti-clipping lift >= 0).
  3. All 3 neural_v3_*.groom.pipe recipes (< 1 KB, neural_v3=True, strict 3-mode separation 0/1/2).
  4. Core shader species-agnostic hygiene (0 species tokens, 0 PNG loads, 0 hardcoded home paths, <= 450 LOC).
  5. Cross-API slangc compilation (Metal + SPIR-V + HLSL, 0 errors).

License: MIT / Apache-2.0.
"""
from __future__ import annotations

import math
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CORE_DIR = Path(__file__).resolve().parent
PLUGINS_DIR = CORE_DIR / "plugins"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from groom_neural_train import (
    DYN_PARAMS,
    FIELD_PARAMS,
    LIGHT_PARAMS,
    NEURAL_V3_MAGIC,
    TOTAL_BYTES,
    TOTAL_FLOATS,
    TOTAL_PARAMS,
    eval_packed_mlp_cpu,
    train_and_export,
)
from groom_plugin_api import (
    MODE_ORDERED_TRACTS,
    MODE_STRAND_CURVES,
    MODE_VOLUMETRIC_SHELLS,
    parse_groom_pipe,
)


class TestNeuralGroomV3BudgetsAndTraining(unittest.TestCase):
    def test_exact_micro_mlp_budgets(self) -> None:
        field_kb = (FIELD_PARAMS * 4) / 1024.0
        dyn_kb = (DYN_PARAMS * 4) / 1024.0
        light_kb = (LIGHT_PARAMS * 4) / 1024.0
        total_kb = TOTAL_BYTES / 1024.0
        self.assertLess(field_kb, 180.0)
        self.assertLess(dyn_kb, 120.0)
        self.assertLess(light_kb, 80.0)
        self.assertLess(total_kb, 380.0)
        self.assertEqual(TOTAL_PARAMS, FIELD_PARAMS + DYN_PARAMS + LIGHT_PARAMS)

    def test_train_export_and_cpu_forward_pass(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bob-nv3-test-") as td:
            manifest = train_and_export(Path(td), steps=20, batch=256, seed=7, device_pref="cpu")
            bin_p = Path(manifest["bin_path"])
            self.assertTrue(bin_p.is_file())
            raw = bin_p.read_bytes()
            self.assertEqual(len(raw), TOTAL_BYTES)
            weights = list(struct.unpack(f"<{TOTAL_FLOATS}f", raw))
            self.assertEqual(weights[0], NEURAL_V3_MAGIC)
            self.assertTrue(all(math.isfinite(v) for v in weights))

            res = eval_packed_mlp_cpu(weights, pos=(0.12, 0.25, -0.08), nrm=(0.2, 0.9, 0.38), zone_id=0.75)
            for key in ("field_raw", "dyn_raw", "light_raw"):
                self.assertTrue(all(math.isfinite(v) for v in res[key]), f"Non-finite in {key}")
            self.assertGreaterEqual(res["anti_clipping_lift"], 0.0)


class TestNeuralGroomV3Recipes(unittest.TestCase):
    def test_three_mode_recipes_under_1kb(self) -> None:
        expected = {
            "neural_v3_shells.groom.pipe": MODE_VOLUMETRIC_SHELLS,
            "neural_v3_tracts.groom.pipe": MODE_ORDERED_TRACTS,
            "neural_v3_strands.groom.pipe": MODE_STRAND_CURVES,
        }
        for fname, exp_mode in expected.items():
            p = PLUGINS_DIR / fname
            self.assertTrue(p.is_file(), f"Missing {fname}")
            self.assertLess(p.stat().st_size, 1024, f"{fname} exceeds 1 KB")
            spec = parse_groom_pipe(p)
            self.assertEqual(spec.mode, exp_mode)
            self.assertTrue(spec.neural_v3)
            self.assertEqual(len(spec.neural_gains), 3)
            self.assertIsNotNone(spec.deformer_pipeline)


class TestNeuralGroomV3HygieneAndSlang(unittest.TestCase):
    def test_species_agnostic_loc_and_zero_png_hygiene(self) -> None:
        forbidden_species = ("rooster", "chick", "chicken", "galo", "galinha", "pintinho", "feather", "avian")
        home_leak = "/" + "Users/"
        for sname in ("groom_neural_v3.slang", "groom_core.slang", "groom_core_abi.slang", "groom_shading_core.slang"):
            p = CORE_DIR / sname
            txt = p.read_text(encoding="utf-8")
            loc = len(txt.splitlines())
            self.assertLessEqual(loc, 450, f"{sname} exceeds 450 LOC ({loc})")
            self.assertNotIn(home_leak, txt, f"Hardcoded home path in {sname}")
            low = txt.lower()
            for tok in forbidden_species:
                self.assertIsNone(re.search(rf"\b{tok}\b", low), f"Species token '{tok}' leaked into {sname}")
            self.assertNotIn(".png", low, f"PNG reference leaked into {sname}")

        for pyname in ("groom_neural_train.py", "groom_bench_neural_v3.py", "test_groom_neural_v3.py"):
            p = CORE_DIR / pyname
            txt = p.read_text(encoding="utf-8")
            self.assertLessEqual(len(txt.splitlines()), 450, f"{pyname} exceeds 450 LOC")
            self.assertNotIn(home_leak, txt, f"Hardcoded home path in {pyname}")

    def test_slangc_cross_api_zero_errors(self) -> None:
        sc = shutil.which("slangc")
        if not sc:
            self.skipTest("slangc not installed on PATH")
        sl = CORE_DIR / "groom_core.slang"
        with tempfile.TemporaryDirectory(prefix="bob-nv3-slang-") as td:
            tdir = Path(td)
            cmds = [
                [sc, str(sl), "-I", str(CORE_DIR), "-target", "metal", "-o", str(tdir / "core.metal")],
                [sc, str(sl), "-I", str(CORE_DIR), "-target", "spirv", "-o", str(tdir / "core.spv")],
                [sc, str(sl), "-I", str(CORE_DIR), "-target", "hlsl", "-entry", "cs_groom_neural_field", "-stage", "compute", "-o", str(tdir / "nf.hlsl")],
                [sc, str(sl), "-I", str(CORE_DIR), "-target", "hlsl", "-entry", "cs_groom_local_dynamics", "-stage", "compute", "-o", str(tdir / "dyn.hlsl")],
            ]
            for cmd in cmds:
                r = subprocess.run(cmd, capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, f"slangc failed: {' '.join(cmd)}\n{r.stderr}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
