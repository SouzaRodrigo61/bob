#!/usr/bin/env python3
"""Degrau 4B verification suite: fur_layered + organic_skin_pores (.slang + .nnet 2.78 KB + .mat.pipe)."""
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
MATERIALS_DIR = SURFACE_POC_DIR / "materials"
MAT_NEURAL_DIR = SURFACE_POC_DIR / "mat-neural"
MAT_PIPE_DIR = SURFACE_POC_DIR / "mat_pipe"
CATALOG_DIR = MAT_PIPE_DIR / "catalog"

for p in (str(MAT_NEURAL_DIR), str(MAT_PIPE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import mat_pipe  # noqa: E402
import nnet_format as nf  # noqa: E402
import train_mat_detail as tmd  # noqa: E402

SLANG_TIMEOUT_S = 30

DEGRAU4B_TARGETS = [
    {
        "name": "fur_layered",
        "slang": MATERIALS_DIR / "fur_layered.slang",
        "entry": "cs_eval_fur_layered_smoke",
        "wrapper": """\
#include "{slang_path}"
[shader("compute")]
[numthreads(1, 1, 1)]
void cs_eval_fur_layered_smoke(uint3 tid : SV_DispatchThreadID, RWStructuredBuffer<float4> outBuf) {{
    MaterialEcoTraits eco = defaultFurLayeredEcoTraits(409u);
    MaterialEvalOut o = evalFurLayered(float2(0.25f, 0.35f), eco);
    float3 sh = fl_fur_anisotropic_sheen(0.55f, 0.15f, o.roughness, float3(0.2f, 0.18f, 0.16f));
    outBuf[tid.x] = float4(o.albedo + sh, o.roughness);
}}
""",
        "recipe": CATALOG_DIR / "fauna" / "lobo_pelagem_dupla.mat.pipe",
        "weights": MAT_NEURAL_DIR / "weights" / "fur_layered_detail.nnet",
        "ref": Path.home() / ".cache" / "bob-refs" / "patterns" / "ref_mammal_fur_clean.jpg",
    },
    {
        "name": "organic_skin_pores",
        "slang": MATERIALS_DIR / "organic_skin_pores.slang",
        "entry": "cs_eval_organic_skin_pores_smoke",
        "wrapper": """\
#include "{slang_path}"
[shader("compute")]
[numthreads(1, 1, 1)]
void cs_eval_organic_skin_pores_smoke(uint3 tid : SV_DispatchThreadID, RWStructuredBuffer<float4> outBuf) {{
    MaterialEcoTraits eco = defaultOrganicSkinPoresEcoTraits(406u);
    MaterialEvalOut o = evalOrganicSkinPores(float2(0.25f, 0.35f), eco);
    MaterialEvalOut m = evalOrganicSkinPoresMode(float2(0.25f, 0.35f), 0.0f, 406u);
    outBuf[tid.x] = float4(o.albedo * 0.5f + m.albedo * 0.5f, o.roughness);
}}
""",
        "recipe": CATALOG_DIR / "fauna" / "galo_crista_papilas.mat.pipe",
        "weights": MAT_NEURAL_DIR / "weights" / "organic_skin_pores_detail.nnet",
        "ref": Path.home() / ".cache" / "bob-refs" / "patterns" / "ref_rooster_comb_papillae.jpg",
    },
]


def _find_slangc() -> str:
    return shutil.which("slangc") or str(Path.home() / ".local" / "bin" / "slangc")


class TestDegrau4MammalSkin(unittest.TestCase):
    def test_5_target_slangc_compile(self) -> None:
        slangc = _find_slangc()
        self.assertTrue(Path(slangc).is_file(), f"slangc not found: {slangc}")
        ext = ".dll" if platform.system() == "Windows" else ".dylib"
        for spec in DEGRAU4B_TARGETS:
            with self.subTest(material=spec["name"]), tempfile.TemporaryDirectory(prefix=f"bob-d4b-{spec['name']}-") as td:
                tdir = Path(td)
                src = tdir / "wrapper.slang"
                src.write_text(spec["wrapper"].format(slang_path=spec["slang"].as_posix()), encoding="utf-8")
                targets = [
                    ("metal", [], tdir / "out.metal"),
                    ("spirv", ["-profile", "spirv_1_5"], tdir / "out.spv"),
                    ("hlsl", ["-profile", "sm_6_0"], tdir / "out.hlsl"),
                    ("shader-sharedlib", [], tdir / f"out{ext}"),
                ]
                for tgt, extra, outp in targets:
                    r = subprocess.run(
                        [slangc, str(src), "-target", tgt, *extra, "-entry", spec["entry"], "-stage", "compute", "-o", str(outp)],
                        capture_output=True, text=True, timeout=SLANG_TIMEOUT_S,
                    )
                    self.assertEqual(r.returncode, 0, f"{spec['name']} slangc {tgt} failed:\n{r.stderr}")
                    self.assertGreater(outp.stat().st_size, 0)
                if platform.system() == "Darwin":
                    air = tdir / "out.air"
                    r = subprocess.run(
                        ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(tdir / "out.metal"), "-o", str(air)],
                        capture_output=True, text=True, timeout=SLANG_TIMEOUT_S,
                    )
                    self.assertEqual(r.returncode, 0, f"{spec['name']} Metal AIR failed:\n{r.stderr}")
                    self.assertGreater(air.stat().st_size, 0)

    def test_nnet_bundles_valid_block16_int8_and_under_16kb(self) -> None:
        for spec in DEGRAU4B_TARGETS:
            w = spec["weights"]
            with self.subTest(weights=w.name):
                self.assertTrue(w.is_file(), f"Missing .nnet bundle: {w}")
                sz = w.stat().st_size
                self.assertEqual(sz, nf.BUNDLE_BYTES)
                self.assertLessEqual(sz, 16384)
                b = nf.load_nnet(w)
                self.assertEqual(b.version, nf.NNET_VERSION)
                self.assertIn(b.loop_k, (2, 3))
                all_f = b.scales + b.b_in + b.b_out + b.optics_weights + [
                    v for row in (b.ln_gamma + b.ln_beta + b.b_loop) for v in row
                ]
                self.assertTrue(all(math.isfinite(x) for x in all_f), f"NaN/Inf in {w.name}")
                mr = nf.eval_nnet_micro_relief_cpu(b, (0.25, 0.35), 0.1, 0.0, b.mat_id, 0.55, 0.85, 0.45)
                op = nf.eval_nnet_optics_cpu(b, 0.35, 0.65, 0.2, 0.55, 0.35, 0.85)
                self.assertTrue(all(math.isfinite(v) for v in mr["delta_albedo"] + mr["delta_normal_xy"]))
                self.assertTrue(math.isfinite(op["delta_sheen"]))

    def test_catalog_recipes_under_1kb_and_wired(self) -> None:
        for spec in DEGRAU4B_TARGETS:
            rec_path = spec["recipe"]
            with self.subTest(recipe=rec_path.name):
                raw = rec_path.read_text(encoding="utf-8")
                self.assertLess(len(raw.encode("utf-8")), 1024, f"{rec_path.name} exceeds 1 KB")
                c = mat_pipe.validate_recipe(mat_pipe.parse_mat_pipe(raw))
                self.assertEqual(c["base"]["archetype"], spec["name"])
                nd = c["neural_detail"]
                self.assertIsNotNone(nd, f"{rec_path.name} missing neural_detail()")
                self.assertEqual(SURFACE_POC_DIR / nd["weights"], spec["weights"])
                self.assertGreater(nd["strength"], 0.0)

    def test_qat_quant_rmse_under_0_01(self) -> None:
        for spec in DEGRAU4B_TARGETS:
            if not spec["ref"].is_file():
                continue
            with self.subTest(archetype=spec["name"]), tempfile.TemporaryDirectory(prefix="bob-d4b-qat-") as td:
                outp = Path(td) / f"{spec['name']}.nnet"
                info = tmd.train_mat_nnet(
                    spec["name"], spec["ref"], outp, recipe_path=spec["recipe"],
                    grid_n=16, steps=20, seed=17, loop_k=3,
                )
                self.assertEqual(info["bytes"], nf.BUNDLE_BYTES)
                self.assertLessEqual(info["quant_rmse_vs_fp32"], 0.01)

    def test_zero_png_and_loc_hygiene(self) -> None:
        for d in (MATERIALS_DIR, MAT_NEURAL_DIR, CATALOG_DIR):
            self.assertEqual(list(d.rglob("*.png")), [], f"Embedded PNG found in {d}")
        for f in (
            MATERIALS_DIR / "fur_layered.slang",
            MATERIALS_DIR / "organic_skin_pores.slang",
            Path(__file__),
        ):
            loc = len(f.read_text(encoding="utf-8").splitlines())
            self.assertLessEqual(loc, 450, f"{f.name} exceeds 450 LOC ({loc})")


if __name__ == "__main__":
    unittest.main()
