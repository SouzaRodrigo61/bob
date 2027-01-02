#!/usr/bin/env python3
"""Onda 5B-1 verification suite: avian_hackle_saddle, avian_flight_tail_feather,
avian_beak_horn, down_plumage (.slang + .nnet 2.78 KB + .mat.pipe).
"""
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
CATALOG_DIR = MAT_PIPE_DIR / "catalog" / "fauna"

for p in (str(MAT_NEURAL_DIR), str(MAT_PIPE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import mat_pipe  # noqa: E402
import nnet_format as nf  # noqa: E402
import train_mat_detail as tmd  # noqa: E402

SLANG_TIMEOUT_S = 30

AVIAN_REST_TARGETS = [
    {
        "name": "avian_hackle_saddle",
        "slang": MATERIALS_DIR / "avian" / "avian_hackle_saddle.slang",
        "eval_fn": "evalAvianHackleSaddle",
        "eco_fn": "defaultAvianHackleSaddleEcoTraits",
        "entry": "cs_eval_avian_hackle_saddle_smoke",
        "recipe": CATALOG_DIR / "galo_adulto_hackle.mat.pipe",
        "weights": MAT_NEURAL_DIR / "weights" / "avian_hackle_saddle_detail.nnet",
        "ref_names": ("ref_rooster_hackle.jpg", "ref_avian_flight_feather.jpg"),
        "seed": 401,
    },
    {
        "name": "avian_flight_tail_feather",
        "slang": MATERIALS_DIR / "avian" / "avian_flight_tail_feather.slang",
        "eval_fn": "evalAvianFlightTailFeather",
        "eco_fn": "defaultAvianFlightTailEcoTraits",
        "entry": "cs_eval_avian_flight_tail_smoke",
        "recipe": CATALOG_DIR / "galo_cauda_iridescente.mat.pipe",
        "weights": MAT_NEURAL_DIR / "weights" / "avian_flight_tail_feather_detail.nnet",
        "ref_names": ("ref_avian_flight_feather.jpg",),
        "seed": 402,
    },
    {
        "name": "avian_beak_horn",
        "slang": MATERIALS_DIR / "avian" / "avian_beak_horn.slang",
        "eval_fn": "evalAvianBeakHorn",
        "eco_fn": "defaultAvianBeakHornEcoTraits",
        "entry": "cs_eval_avian_beak_horn_smoke",
        "recipe": CATALOG_DIR / "galo_bico_espora.mat.pipe",
        "weights": MAT_NEURAL_DIR / "weights" / "avian_beak_horn_detail.nnet",
        "ref_names": ("ref_avian_beak_keratin_macro.jpg", "ref_avian_beak_keratin.jpg"),
        "seed": 408,
    },
    {
        "name": "down_plumage",
        "slang": MATERIALS_DIR / "down_plumage.slang",
        "eval_fn": "evalDownPlumage",
        "eco_fn": "defaultDownPlumageEcoTraits",
        "entry": "cs_eval_down_plumage_smoke",
        "recipe": CATALOG_DIR / "pintinho_penugem_natal.mat.pipe",
        "weights": MAT_NEURAL_DIR / "weights" / "down_plumage_detail.nnet",
        "ref_names": ("ref_avian_natal_down_macro.jpg", "ref_avian_natal_down.jpg"),
        "seed": 404,
    },
]

_WRAPPER_SLANG = """\
#include "{slang_path}"
[shader("compute")]
[numthreads(1, 1, 1)]
void {entry}(uint3 tid : SV_DispatchThreadID, RWStructuredBuffer<float4> outBuf) {{
    MaterialEcoTraits eco = {eco_fn}({seed}u);
    MaterialEvalOut o = {eval_fn}(float2(0.25f, 0.35f), eco);
    outBuf[tid.x] = float4(o.albedo, o.roughness);
}}
"""


def _find_slangc() -> str:
    return shutil.which("slangc") or str(Path.home() / ".local" / "bin" / "slangc")


class TestAvianRestNnet(unittest.TestCase):
    def test_5_target_slangc_compile(self) -> None:
        slangc = _find_slangc()
        self.assertTrue(Path(slangc).is_file(), f"slangc not found: {slangc}")
        ext = ".dll" if platform.system() == "Windows" else ".dylib"
        for spec in AVIAN_REST_TARGETS:
            with self.subTest(material=spec["name"]), tempfile.TemporaryDirectory(
                prefix=f"bob-5b1-{spec['name']}-"
            ) as td:
                tdir = Path(td)
                src = tdir / "wrapper.slang"
                src.write_text(
                    _WRAPPER_SLANG.format(
                        slang_path=spec["slang"].as_posix(),
                        entry=spec["entry"],
                        eco_fn=spec["eco_fn"],
                        eval_fn=spec["eval_fn"],
                        seed=spec["seed"],
                    ),
                    encoding="utf-8",
                )
                inc = ["-I", str(SURFACE_POC_DIR), "-I", str(MATERIALS_DIR), "-I", str(MATERIALS_DIR / "avian")]
                targets = [
                    ("metal", [], tdir / "out.metal"),
                    ("spirv", ["-profile", "spirv_1_5"], tdir / "out.spv"),
                    ("hlsl", ["-profile", "sm_6_0"], tdir / "out.hlsl"),
                    ("shader-sharedlib", [], tdir / f"out{ext}"),
                ]
                for tgt, extra, outp in targets:
                    r = subprocess.run(
                        [slangc, str(src), *inc, "-target", tgt, *extra, "-entry", spec["entry"], "-stage", "compute", "-o", str(outp)],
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

    def test_nnet_bundles_valid_278kb_and_finite(self) -> None:
        for spec in AVIAN_REST_TARGETS:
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
                self.assertTrue(all(math.isfinite(v) for v in all_f), f"NaN/Inf in {w.name}")
                mr = nf.eval_nnet_micro_relief_cpu(b, (0.25, 0.35), 0.1, 0.0, b.mat_id, 0.55, 0.85, 0.45)
                op = nf.eval_nnet_optics_cpu(b, 0.35, 0.65, 0.2, 0.55, 0.35, 0.85)
                self.assertTrue(all(math.isfinite(v) for v in (*mr["delta_albedo"], *mr["delta_normal_xy"], mr["delta_roughness"], mr["delta_ao"])))
                self.assertTrue(all(math.isfinite(v) for v in (*op["delta_spec"], op["delta_sheen"])))

    def test_catalog_recipes_under_1kb_and_wired_to_nnet(self) -> None:
        for spec in AVIAN_REST_TARGETS:
            rec_path = spec["recipe"]
            with self.subTest(recipe=rec_path.name):
                raw = rec_path.read_text(encoding="utf-8")
                self.assertLess(len(raw.encode("utf-8")), 1024, f"{rec_path.name} exceeds 1 KB")
                c = mat_pipe.validate_recipe(mat_pipe.parse_mat_pipe(raw))
                self.assertEqual(c["base"]["archetype"], spec["name"])
                nd = c["neural_detail"]
                self.assertIsNotNone(nd, f"{rec_path.name} missing neural_detail()")
                self.assertTrue(nd["weights"].endswith(".nnet"), f"{rec_path.name} must wire .nnet weights")
                self.assertEqual(SURFACE_POC_DIR / nd["weights"], spec["weights"])
                self.assertGreater(nd["strength"], 0.0)

    def test_qat_quantization_rmse_under_001(self) -> None:
        refs_dir = Path.home() / ".cache" / "bob-refs" / "patterns"
        for spec in AVIAN_REST_TARGETS:
            ref = next((refs_dir / rn for rn in spec["ref_names"] if (refs_dir / rn).is_file()), None)
            if ref is None:
                continue
            with self.subTest(archetype=spec["name"]), tempfile.TemporaryDirectory(
                prefix=f"bob-5b1-qat-{spec['name']}-"
            ) as td:
                outp = Path(td) / f"{spec['name']}.nnet"
                info = tmd.train_mat_nnet(spec["name"], ref, outp, grid_n=16, steps=20, seed=spec["seed"], loop_k=3)
                self.assertEqual(info["bytes"], nf.BUNDLE_BYTES)
                self.assertLessEqual(info["quant_rmse_vs_fp32"], 0.01)

    def test_zero_png_and_loc_hygiene(self) -> None:
        for d in (MATERIALS_DIR, MAT_NEURAL_DIR, CATALOG_DIR):
            self.assertEqual(list(d.rglob("*.png")), [], f"Embedded PNG found in {d}")
        for spec in AVIAN_REST_TARGETS:
            f = spec["slang"]
            loc = len(f.read_text(encoding="utf-8").splitlines())
            self.assertLessEqual(loc, 450, f"{f.name} exceeds 450 LOC ({loc})")
        self.assertLessEqual(len(Path(__file__).read_text(encoding="utf-8").splitlines()), 450)


if __name__ == "__main__":
    unittest.main()
