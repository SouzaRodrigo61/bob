#!/usr/bin/env python3
"""Degrau 3A verification suite: cobblestone_flagstone + tile_ceramic (.slang + .nnet + .mat.pipe)."""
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

import nnet_format as nf  # noqa: E402
import mat_pipe  # noqa: E402

SLANG_TIMEOUT_S = 30

ARCH_TARGETS = [
    {
        "name": "cobblestone_flagstone",
        "slang": MATERIALS_DIR / "cobblestone_flagstone.slang",
        "entry": "evalCobblestoneBatch",
        "is_wrapper": False,
        "recipe": CATALOG_DIR / "biomes" / "calcamento_musgo_antigo.mat.pipe",
        "weights": MAT_NEURAL_DIR / "weights" / "cobblestone_flagstone_detail.nnet",
    },
    {
        "name": "tile_ceramic",
        "slang": MATERIALS_DIR / "tile_ceramic.slang",
        "entry": "cs_eval_tile_ceramic_smoke",
        "is_wrapper": True,
        "recipe": CATALOG_DIR / "rooms" / "sala_porcelanato_acetinado.mat.pipe",
        "weights": MAT_NEURAL_DIR / "weights" / "tile_ceramic_detail.nnet",
    },
]

_TILE_WRAPPER_SLANG = """\
#include "{tile_slang}"
[shader("compute")]
[numthreads(1, 1, 1)]
void cs_eval_tile_ceramic_smoke(uint3 tid : SV_DispatchThreadID, RWStructuredBuffer<float4> outBuf) {{
    MaterialEcoTraits eco = defaultTileCeramicEcoTraits(107u);
    MaterialEvalOut o = evalTileCeramic(float2(0.25f, 0.35f), eco);
    outBuf[tid.x] = float4(o.albedo, o.roughness);
}}
"""


def _find_slangc() -> str:
    return shutil.which("slangc") or str(Path.home() / ".local" / "bin" / "slangc")


class TestDegrau3Arch(unittest.TestCase):
    def test_5_target_slangc_compile(self) -> None:
        slangc = _find_slangc()
        self.assertTrue(Path(slangc).is_file(), f"slangc not found: {slangc}")
        ext = ".dll" if platform.system() == "Windows" else ".dylib"
        for spec in ARCH_TARGETS:
            with self.subTest(material=spec["name"]), tempfile.TemporaryDirectory(prefix=f"bob-d3a-{spec['name']}-") as td:
                tdir = Path(td)
                src = spec["slang"]
                if spec["is_wrapper"]:
                    src = tdir / "wrapper.slang"
                    src.write_text(_TILE_WRAPPER_SLANG.format(tile_slang=spec["slang"].as_posix()), encoding="utf-8")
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

    def test_nnet_bundles_valid_and_under_16kb(self) -> None:
        for spec in ARCH_TARGETS:
            w = spec["weights"]
            with self.subTest(weights=w.name):
                self.assertTrue(w.is_file(), f"Missing .nnet bundle: {w}")
                sz = w.stat().st_size
                self.assertEqual(sz, nf.BUNDLE_BYTES)
                self.assertLessEqual(sz, 16384)
                b = nf.load_nnet(w)
                self.assertIn(b.loop_k, (2, 3))
                all_f = b.scales + b.b_in + b.b_out + b.optics_weights + [v for row in (b.ln_gamma + b.ln_beta + b.b_loop) for v in row]
                self.assertTrue(all(math.isfinite(x) for x in all_f))

    def test_catalog_recipes_under_1kb_and_wired(self) -> None:
        for spec in ARCH_TARGETS:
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

    def test_zero_png_and_loc_hygiene(self) -> None:
        for d in (MATERIALS_DIR, MAT_NEURAL_DIR, CATALOG_DIR):
            self.assertEqual(list(d.rglob("*.png")), [], f"Embedded PNG found in {d}")
        for f in (
            MATERIALS_DIR / "cobblestone_flagstone.slang",
            MATERIALS_DIR / "tile_ceramic.slang",
            Path(__file__),
        ):
            loc = len(f.read_text(encoding="utf-8").splitlines())
            self.assertLessEqual(loc, 450, f"{f.name} exceeds 450 LOC ({loc})")


if __name__ == "__main__":
    unittest.main()
