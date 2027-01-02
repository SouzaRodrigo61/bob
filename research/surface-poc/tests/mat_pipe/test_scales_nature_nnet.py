#!/usr/bin/env python3
"""Onda 5B-2 verification suite: scales + nature (.slang + 2.78 KB Block-16 INT8 .nnet + .mat.pipe)."""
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
REFS_DIR = Path.home() / ".cache" / "bob-refs" / "patterns"

for p in (str(MAT_NEURAL_DIR), str(MAT_PIPE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import mat_pipe  # noqa: E402
import nnet_format as nf  # noqa: E402
import mat_nnet_dataset as mnd  # noqa: E402

SLANG_TIMEOUT_S = 30

SCALES_NATURE_TARGETS = [
    {
        "name": "scales_imbricated",
        "slang": MATERIALS_DIR / "scales_imbricated.slang",
        "entry": "cs_eval_scales_imbricated_smoke",
        "wrapper": """\
#include "{slang_path}"
[shader("compute")]
[numthreads(1, 1, 1)]
void cs_eval_scales_imbricated_smoke(uint3 tid : SV_DispatchThreadID, RWStructuredBuffer<float4> outBuf) {{
    MaterialEcoTraits eco = defaultScalesImbricatedEcoTraits(79u);
    MaterialEvalOut o = evalScalesImbricated(float2(0.25f, 0.35f), eco);
    MaterialEvalOut f = evalScalesImbricatedFlow(float2(0.25f, 0.35f), float2(0.0f, 1.0f), 79u, 1u);
    outBuf[tid.x] = float4(o.albedo * 0.5f + f.albedo * 0.5f, o.roughness);
}}
""",
        "recipe": CATALOG_DIR / "fauna" / "reptil_escamas_quilhadas.mat.pipe",
        "weights": MAT_NEURAL_DIR / "weights" / "scales_imbricated_detail.nnet",
        "ref": REFS_DIR / "ref_reptile_keeled_clean.jpg",
        "fallback_ref": REFS_DIR / "ref_reptile_keeled.jpg",
    },
    {
        "name": "fish_scales",
        "slang": MATERIALS_DIR / "fish_scales.slang",
        "entry": "cs_eval_fish_scales_smoke",
        "wrapper": """\
#include "{slang_path}"
[shader("compute")]
[numthreads(1, 1, 1)]
void cs_eval_fish_scales_smoke(uint3 tid : SV_DispatchThreadID, RWStructuredBuffer<float4> outBuf) {{
    MaterialEcoTraits eco = defaultFishScalesEcoTraits(79u);
    MaterialEvalOut o = evalFishScales(float2(0.25f, 0.35f), eco);
    float3 ir = fs_guanine_iridescence(0.75f, 0.3f, 0.82f);
    outBuf[tid.x] = float4(o.albedo * ir, o.roughness);
}}
""",
        "recipe": CATALOG_DIR / "fauna" / "truta_escamas_molhadas.mat.pipe",
        "weights": MAT_NEURAL_DIR / "weights" / "fish_scales_detail.nnet",
        "ref": REFS_DIR / "ref_fish_scales_clean.jpg",
        "fallback_ref": REFS_DIR / "ref_fish_scales.jpg",
    },
    {
        "name": "tree_bark",
        "slang": MATERIALS_DIR / "tree_bark.slang",
        "entry": "evalTreeBarkBatch",
        "wrapper": None,
        "recipe": CATALOG_DIR / "biomes" / "casca_carvalho_musgo.mat.pipe",
        "weights": MAT_NEURAL_DIR / "weights" / "tree_bark_detail.nnet",
        "ref": REFS_DIR / "ref_tree_bark_macro.jpg",
        "fallback_ref": REFS_DIR / "ref_tree_bark_macro.jpg",
    },
    {
        "name": "foliage_veined_leaf",
        "slang": MATERIALS_DIR / "foliage_veined_leaf.slang",
        "entry": "cs_eval_foliage_veined_leaf_smoke",
        "wrapper": """\
#include "{slang_path}"
[shader("compute")]
[numthreads(1, 1, 1)]
void cs_eval_foliage_veined_leaf_smoke(uint3 tid : SV_DispatchThreadID, RWStructuredBuffer<float4> outBuf) {{
    MaterialEcoTraits eco = defaultFoliageVeinedLeafEcoTraits(504u);
    MaterialEvalOut o = evalFoliageVeinedLeaf(float2(0.25f, 0.35f), eco);
    float sss = 0.0f;
    MaterialEvalOut t = evalFoliageVeinedLeafTranslucency(float2(0.25f, 0.35f), 504u, sss);
    outBuf[tid.x] = float4(o.albedo * 0.5f + t.albedo * 0.5f, sss);
}}
""",
        "recipe": CATALOG_DIR / "world" / "folha_floresta_nervurada.mat.pipe",
        "weights": MAT_NEURAL_DIR / "weights" / "foliage_veined_leaf_detail.nnet",
        "ref": REFS_DIR / "ref_veined_leaf.jpg",
        "fallback_ref": REFS_DIR / "ref_veined_leaf.jpg",
    },
]


def _find_slangc() -> str:
    return shutil.which("slangc") or str(Path.home() / ".local" / "bin" / "slangc")


class TestScalesNatureNnet(unittest.TestCase):
    def test_5_target_slangc_compile(self) -> None:
        slangc = _find_slangc()
        self.assertTrue(Path(slangc).is_file(), f"slangc not found: {slangc}")
        ext = ".dll" if platform.system() == "Windows" else ".dylib"
        for spec in SCALES_NATURE_TARGETS:
            with self.subTest(material=spec["name"]), tempfile.TemporaryDirectory(prefix=f"bob-5b2-{spec['name']}-") as td:
                tdir = Path(td)
                if spec["wrapper"] is None:
                    src = spec["slang"]
                else:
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
        for spec in SCALES_NATURE_TARGETS:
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
        for spec in SCALES_NATURE_TARGETS:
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
        for spec in SCALES_NATURE_TARGETS:
            ref = spec["ref"] if spec["ref"].is_file() else spec["fallback_ref"]
            if not ref.is_file():
                continue
            with self.subTest(archetype=spec["name"]), tempfile.TemporaryDirectory(prefix="bob-5b2-qat-") as td:
                outp = Path(td) / f"{spec['name']}.nnet"
                info = mnd.train_mat_nnet(
                    spec["name"], ref, outp, recipe_path=spec["recipe"],
                    grid_n=16, steps=20, seed=17, loop_k=3,
                )
                self.assertEqual(info["bytes"], nf.BUNDLE_BYTES)
                self.assertLessEqual(info["quant_rmse_vs_fp32"], 0.01)

    def test_zero_png_and_loc_hygiene(self) -> None:
        for d in (MATERIALS_DIR, MAT_NEURAL_DIR, CATALOG_DIR):
            self.assertEqual(list(d.rglob("*.png")), [], f"Embedded PNG found in {d}")
        for spec in SCALES_NATURE_TARGETS:
            loc = len(spec["slang"].read_text(encoding="utf-8").splitlines())
            self.assertLessEqual(loc, 450, f"{spec['slang'].name} exceeds 450 LOC ({loc})")
        self.assertLessEqual(len(Path(__file__).read_text(encoding="utf-8").splitlines()), 450)


if __name__ == "__main__":
    unittest.main()
