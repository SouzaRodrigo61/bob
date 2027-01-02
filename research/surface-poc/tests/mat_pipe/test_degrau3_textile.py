#!/usr/bin/env python3
"""Degrau 3B Verification Suite: fabric_weave + leather_grain (.mat.pipe + .nnet + 5-target slangc)."""
from __future__ import annotations

import math
import platform
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
SURFACE_POC_DIR = TESTS_DIR.parent.parent
MAT_PIPE_DIR = SURFACE_POC_DIR / "mat_pipe"
MAT_NEURAL_DIR = SURFACE_POC_DIR / "mat-neural"
CATALOG_DIR = MAT_PIPE_DIR / "catalog"

for p in (str(MAT_PIPE_DIR), str(MAT_NEURAL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import nnet_format as nf  # noqa: E402
import mat_pipe  # noqa: E402

SLANG_TIMEOUT_S = 30
TARGETS = (
    (
        "fabric_weave",
        CATALOG_DIR / "wearables" / "tunica_linho_leve.mat.pipe",
        MAT_NEURAL_DIR / "weights" / "fabric_weave_detail.nnet",
        "mat-neural/weights/fabric_weave_detail.nnet",
    ),
    (
        "leather_grain",
        CATALOG_DIR / "rooms" / "sofa_couro_conhaque.mat.pipe",
        MAT_NEURAL_DIR / "weights" / "leather_grain_detail.nnet",
        "mat-neural/weights/leather_grain_detail.nnet",
    ),
)

HARNESS_TMPL = """\
#include "{wrapper_path}"
struct OutTexel {{ float4 alb_r; float4 h_m_ao_c; }};
[shader("compute")] [numthreads(1, 1, 1)]
void cs_verify_textile(uint3 tid : SV_DispatchThreadID, RWStructuredBuffer<OutTexel> dst) {{
    if (tid.x >= 4u) return;
    float2 uv = float2(float(tid.x) * 0.25f + 0.125f, 0.375f);
    MaterialEcoTraits eco = mk_default_eco_traits(42u);
    MaterialEvalOut m = mk_clamp_pbr(evalMatPipeRecipe(uv, eco));
    OutTexel o = {{ float4(m.albedo, m.roughness), float4(m.height_mm, m.metallic, m.ao, m.cavity) }};
    dst[tid.x] = o;
}}
"""


def _find_slangc() -> str:
    found = shutil.which("slangc") or str(Path.home() / ".local" / "bin" / "slangc")
    if not Path(found).is_file():
        raise RuntimeError(f"slangc not found: {found}")
    return found


class TestDegrau3Textile(unittest.TestCase):
    def test_recipes_valid_under_1kb_and_wired_to_mat_nn(self) -> None:
        for arch, recipe_path, weight_path, rel_weight in TARGETS:
            with self.subTest(archetype=arch):
                self.assertTrue(recipe_path.is_file(), f"Missing recipe: {recipe_path}")
                raw = recipe_path.read_bytes()
                self.assertLess(len(raw), 1024, f"{recipe_path.name} exceeds 1 KB ({len(raw)} B)")
                rec = mat_pipe.parse_mat_pipe(raw.decode("utf-8"))
                contract = mat_pipe.validate_recipe(rec)
                self.assertEqual(rec.base["archetype"], arch)
                self.assertAlmostEqual(float(rec.base["scale"]), 1.0, places=3)
                nd = contract["neural_detail"]
                self.assertIsNotNone(nd, f"{recipe_path.name} must wire neural_detail()")
                self.assertEqual(nd["weights"], rel_weight)
                self.assertGreater(float(nd["strength"]), 0.0)
                self.assertLessEqual(float(nd["strength"]), 1.0)
                self.assertTrue(weight_path.is_file(), f"Missing weight bundle: {weight_path}")

    def test_nnet_weights_crc32_size_and_cpu_eval(self) -> None:
        for arch, _, weight_path, _ in TARGETS:
            with self.subTest(archetype=arch):
                sz = weight_path.stat().st_size
                self.assertEqual(sz, nf.BUNDLE_BYTES)
                self.assertLessEqual(sz, 16384)
                bundle = nf.load_nnet(weight_path)
                self.assertIn(bundle.loop_k, (2, 3))
                all_f = bundle.scales + bundle.b_in + bundle.b_out + bundle.optics_weights + [v for row in (bundle.ln_gamma + bundle.ln_beta + bundle.b_loop) for v in row]
                self.assertTrue(all(math.isfinite(w) for w in all_f))
                # Mip attenuation & non-periodicity check
                r0 = nf.eval_nnet_micro_relief_cpu(bundle, (0.25, 0.35), 0.1, 0.0, bundle.mat_id, 0.55, 0.85, 0.45)
                r_mip = nf.eval_nnet_micro_relief_cpu(bundle, (0.25, 0.35), 0.1, 4.0, bundle.mat_id, 0.55, 0.85, 0.45)
                r_tile = nf.eval_nnet_micro_relief_cpu(bundle, (1.25, 1.35), 0.1, 0.0, bundle.mat_id, 0.55, 0.85, 0.45)
                norm0 = sum(abs(v) for v in (*r0["delta_albedo"], *r0["delta_normal_xy"]))
                norm_mip = sum(abs(v) for v in (*r_mip["delta_albedo"], *r_mip["delta_normal_xy"]))
                diff_tile = sum(abs(a - b) for a, b in zip(r0["delta_albedo"], r_tile["delta_albedo"]))
                self.assertGreater(norm0, 1e-4)
                self.assertLess(norm_mip, norm0 * 0.35)
                self.assertGreater(diff_tile, 1e-5)

    def test_five_target_slangc_compilation(self) -> None:
        slangc = _find_slangc()
        ext = ".dll" if platform.system() == "Windows" else ".dylib"
        with tempfile.TemporaryDirectory(prefix="bob-degrau3-textile-") as td:
            tdir = Path(td)
            for arch, recipe_path, _, _ in TARGETS:
                with self.subTest(archetype=arch):
                    rec = mat_pipe.parse_mat_pipe(recipe_path.read_text(encoding="utf-8"))
                    contract = mat_pipe.validate_recipe(rec)
                    wpath = tdir / f"{arch}_wrapper.slang"
                    wpath.write_text(mat_pipe.emit_slang_wrapper(rec, contract), encoding="utf-8")
                    hpath = tdir / f"{arch}_harness.slang"
                    hpath.write_text(HARNESS_TMPL.format(wrapper_path=str(wpath.resolve())), encoding="utf-8")
                    inc = ["-I", str(SURFACE_POC_DIR), "-I", str(tdir)]
                    builds = [
                        ("metal", [], tdir / f"{arch}.metal"),
                        ("spirv", ["-profile", "spirv_1_5"], tdir / f"{arch}.spv"),
                        ("hlsl", ["-profile", "sm_6_0"], tdir / f"{arch}.hlsl"),
                        ("shader-sharedlib", [], tdir / f"{arch}{ext}"),
                    ]
                    for tgt, extra, outp in builds:
                        r = subprocess.run(
                            [slangc, str(hpath), *inc, "-target", tgt, *extra, "-entry", "cs_verify_textile", "-stage", "compute", "-o", str(outp)],
                            capture_output=True, text=True, timeout=SLANG_TIMEOUT_S,
                        )
                        self.assertEqual(r.returncode, 0, f"{arch} {tgt} failed:\n{r.stderr}")
                        self.assertGreater(outp.stat().st_size, 0)
                    if platform.system() == "Darwin":
                        air = tdir / f"{arch}.air"
                        r = subprocess.run(
                            ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(tdir / f"{arch}.metal"), "-o", str(air)],
                            capture_output=True, text=True, timeout=SLANG_TIMEOUT_S,
                        )
                        self.assertEqual(r.returncode, 0, f"{arch} Metal AIR failed:\n{r.stderr}")
                        self.assertGreater(air.stat().st_size, 0)

    def test_zero_png_and_loc_hygiene(self) -> None:
        self.assertEqual(list(MAT_NEURAL_DIR.rglob("*.png")), [])
        self.assertEqual(list(MAT_PIPE_DIR.rglob("*.png")), [])
        for p in (
            Path(__file__),
            SURFACE_POC_DIR / "materials" / "fabric_weave.slang",
            SURFACE_POC_DIR / "materials" / "leather_grain.slang",
        ):
            self.assertLessEqual(len(p.read_text(encoding="utf-8").splitlines()), 450)


if __name__ == "__main__":
    unittest.main()
