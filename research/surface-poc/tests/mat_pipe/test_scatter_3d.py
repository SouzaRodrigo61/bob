#!/usr/bin/env python3
"""Test suite for Plumb Layer 4 — GPU 3D Scatter over Live Layer 1 NTC Forest Soil (100% MIT)."""
from __future__ import annotations

import json
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
SURFACE_POC_DIR = TESTS_DIR.parent.parent
SCATTER_DIR = SURFACE_POC_DIR / "scatter-3d"
MAT_NEURAL_DIR = SURFACE_POC_DIR / "mat-neural"
SLANG_FILE = SCATTER_DIR / "scatter_clutter.slang"
NTC_SLANG = MAT_NEURAL_DIR / "nnet_ntc_v1_decoder.slang"
SHOWCASE_MM = SCATTER_DIR / "scatter_showcase.mm"
MESH_HPP = SCATTER_DIR / "scatter_mesh_gen.hpp"
PIPE_PY = SCATTER_DIR / "scatter_pipe.py"
RECIPE_FILE = SCATTER_DIR / "catalog" / "floresta_outono.scatter.pipe"
PILOT_NNET = MAT_NEURAL_DIR / "weights" / "forest_floor_leaf_litter_ntc.nnet"

if str(SCATTER_DIR) not in sys.path:
    sys.path.insert(0, str(SCATTER_DIR))
import scatter_pipe  # noqa: E402


def _find_slangc() -> str:
    return shutil.which("slangc") or str(Path.home() / ".local" / "bin" / "slangc")


class TestScatter3D(unittest.TestCase):
    def test_zero_if_zero_png_and_code_hygiene(self) -> None:
        src = SLANG_FILE.read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b", src, re.MULTILINE))
        for fpath in (SLANG_FILE, SHOWCASE_MM, MESH_HPP, PIPE_PY, Path(__file__)):
            self.assertLessEqual(len(fpath.read_text(encoding="utf-8").splitlines()), 450, f"{fpath.name} > 450 LOC")
        self.assertEqual(list(SCATTER_DIR.rglob("*.png")), [], "Zero embedded PNGs allowed in scatter-3d/")
        self.assertLessEqual(len(list(SCATTER_DIR.iterdir())), 25)
        self.assertLess(RECIPE_FILE.stat().st_size, 1024, ".scatter.pipe must be < 1 KB")

    def test_scatter_pipe_parse_and_validation(self) -> None:
        data = scatter_pipe.load_scatter_pipe(RECIPE_FILE)
        self.assertEqual(data["name"], "floresta_outono")
        self.assertEqual(data["total_instances"], 734)
        self.assertTrue(Path(data["resolved_ntc_nnet"]).is_file())
        self.assertTrue(Path(data["resolved_mat_pipe"]).is_file())

        # Reject flat 2D sticker leaves (curl < 0.2)
        bad_curl = RECIPE_FILE.read_text(encoding="utf-8").replace("curl=0.68", "curl=0.05")
        with self.assertRaises(ValueError):
            scatter_pipe.validate_scatter_recipe(scatter_pipe.parse_scatter_pipe(bad_curl))

        # Reject straight matchstick twigs (curvature < 0.2)
        bad_twig = RECIPE_FILE.read_text(encoding="utf-8").replace("curvature=0.68", "curvature=0.0")
        with self.assertRaises(ValueError):
            scatter_pipe.validate_scatter_recipe(scatter_pipe.parse_scatter_pipe(bad_twig))

        # Reject deep sink > 5 mm
        bad_sink = RECIPE_FILE.read_text(encoding="utf-8").replace("embed_m=0.0032", "embed_m=0.012")
        with self.assertRaises(ValueError):
            scatter_pipe.validate_scatter_recipe(scatter_pipe.parse_scatter_pipe(bad_sink))

    def test_three_target_slangc_compile_and_metal_air(self) -> None:
        slangc = _find_slangc()
        self.assertTrue(Path(slangc).is_file(), f"slangc not found at {slangc}")
        with tempfile.TemporaryDirectory(prefix="bob-scatter3d-slang-") as td:
            tdir = Path(td)
            # Metal 3.2
            metal_out = tdir / "scatter.metal"
            r = subprocess.run(
                [
                    slangc, str(SLANG_FILE), "-target", "metal", "-capability", "metallib_3_2",
                    "-entry", "vs_scatter_shadow", "-stage", "vertex",
                    "-entry", "ps_scatter_shadow", "-stage", "fragment",
                    "-entry", "vs_scatter_main", "-stage", "vertex",
                    "-entry", "vs_ground_main", "-stage", "vertex",
                    "-entry", "ps_ground_main", "-stage", "fragment",
                    "-entry", "ps_scatter_main", "-stage", "fragment",
                    "-o", str(metal_out),
                ],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(r.returncode, 0, f"Metal 3.2 slangc failed:\n{r.stderr}")
            self.assertGreater(metal_out.stat().st_size, 0)
            if platform.system() == "Darwin":
                air = tdir / "scatter.air"
                ra = subprocess.run(
                    ["xcrun", "-sdk", "macosx", "metal", "-std=metal3.2", "-O2", "-c", str(metal_out), "-o", str(air)],
                    capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(ra.returncode, 0, f"Metal 3.2 AIR failed:\n{ra.stderr}")

            # HLSL SM 6.6
            for entry, stage in (
                ("vs_scatter_main", "vertex"),
                ("ps_scatter_main", "fragment"),
                ("vs_ground_main", "vertex"),
                ("ps_ground_main", "fragment"),
            ):
                hout = tdir / f"{entry}.hlsl"
                rh = subprocess.run(
                    [slangc, str(SLANG_FILE), "-target", "hlsl", "-profile", "sm_6_6", "-entry", entry, "-stage", stage, "-o", str(hout)],
                    capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(rh.returncode, 0, f"HLSL SM 6.6 {entry} failed:\n{rh.stderr}")
                self.assertGreater(hout.stat().st_size, 0)

            # SPIR-V 1.5
            spv_out = tdir / "scatter.spv"
            rs = subprocess.run(
                [
                    slangc, str(SLANG_FILE), "-target", "spirv", "-profile", "spirv_1_5",
                    "-entry", "vs_scatter_main", "-stage", "vertex",
                    "-entry", "ps_scatter_main", "-stage", "fragment",
                    "-o", str(spv_out),
                ],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(rs.returncode, 0, f"SPIR-V 1.5 slangc failed:\n{rs.stderr}")
            self.assertGreater(spv_out.stat().st_size, 0)

    @unittest.skipUnless(platform.system() == "Darwin", "Metal showcase runs on macOS")
    def test_metal_showcase_zero_warnings_contact_and_gpu_budget(self) -> None:
        slangc = _find_slangc()
        with tempfile.TemporaryDirectory(prefix="bob-scatter3d-run-") as td:
            tdir = Path(td)
            # Compile NTC + Scatter metallibs
            subprocess.run(
                [slangc, str(NTC_SLANG), "-target", "metal", "-capability", "metallib_3_2", "-entry", "cs_ntc_decode_tile", "-stage", "compute", "-o", str(tdir / "ntc.metal")],
                check=True, capture_output=True, text=True, timeout=30,
            )
            subprocess.run(["xcrun", "-sdk", "macosx", "metal", "-std=metal3.2", "-O2", "-c", str(tdir / "ntc.metal"), "-o", str(tdir / "ntc.air")], check=True, timeout=30)
            subprocess.run(["xcrun", "-sdk", "macosx", "metallib", str(tdir / "ntc.air"), "-o", str(tdir / "ntc.metallib")], check=True, timeout=30)

            subprocess.run(
                [
                    slangc, str(SLANG_FILE), "-target", "metal", "-capability", "metallib_3_2",
                    "-entry", "vs_scatter_shadow", "-stage", "vertex",
                    "-entry", "ps_scatter_shadow", "-stage", "fragment",
                    "-entry", "vs_scatter_main", "-stage", "vertex",
                    "-entry", "vs_ground_main", "-stage", "vertex",
                    "-entry", "ps_ground_main", "-stage", "fragment",
                    "-entry", "ps_scatter_main", "-stage", "fragment",
                    "-o", str(tdir / "scat.metal"),
                ],
                check=True, capture_output=True, text=True, timeout=30,
            )
            subprocess.run(["xcrun", "-sdk", "macosx", "metal", "-std=metal3.2", "-O2", "-c", str(tdir / "scat.metal"), "-o", str(tdir / "scat.air")], check=True, timeout=30)
            subprocess.run(["xcrun", "-sdk", "macosx", "metallib", str(tdir / "scat.air"), "-o", str(tdir / "scat.metallib")], check=True, timeout=30)

            exe = tdir / "scatter_showcase"
            cb = subprocess.run(
                [
                    "clang++", "-O3", "-std=c++23", "-ObjC++", "-Wall", "-Wextra", "-Werror",
                    str(SHOWCASE_MM),
                    "-framework", "Foundation", "-framework", "Metal",
                    "-framework", "CoreGraphics", "-framework", "ImageIO",
                    "-framework", "UniformTypeIdentifiers",
                    "-o", str(exe),
                ],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(cb.returncode, 0, f"clang++ 0-warning build failed:\n{cb.stderr}")

            run = subprocess.run(
                [
                    str(exe),
                    "--ntc-lib", str(tdir / "ntc.metallib"),
                    "--scatter-lib", str(tdir / "scat.metallib"),
                    "--nnet", str(PILOT_NNET),
                    "--out-dir", str(tdir),
                ],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(run.returncode, 0, f"scatter_showcase failed:\n{run.stderr}")
            m = json.loads(run.stdout.strip())
            self.assertGreaterEqual(m["ground_contact"]["min_y_m"], -0.005)
            self.assertLessEqual(m["ground_contact"]["max_gap_m"], 0.008)
            self.assertLessEqual(m["gpu_ms_p50"], 0.80, f"GPU p50 {m['gpu_ms_p50']} ms exceeded 0.80 ms budget")
            self.assertTrue(Path(m["outputs"]["overview_45deg"]).is_file())
            self.assertTrue(Path(m["outputs"]["macro_grazing"]).is_file())


if __name__ == "__main__":
    unittest.main()
