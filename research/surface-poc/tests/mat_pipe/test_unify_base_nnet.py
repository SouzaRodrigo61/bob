#!/usr/bin/env python3
"""Onda 5A verification suite: 5 unified base materials (.nnet 2.78 KB Block-16 INT8+dp4a + .mat.pipe)."""
from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
SURFACE_POC_DIR = TESTS_DIR.parent.parent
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

ONDA5A_TARGETS = [
    {
        "archetype": "metal_weathered",
        "weights": MAT_NEURAL_DIR / "weights" / "metal_weathered_detail.nnet",
        "recipe": CATALOG_DIR / "world" / "ferro_forjado_oxidado.mat.pipe",
        "ref": REFS_DIR / "ref_metal_weathered_macro.jpg",
    },
    {
        "archetype": "cobblestone_flagstone",
        "weights": MAT_NEURAL_DIR / "weights" / "cobblestone_flagstone_detail.nnet",
        "recipe": CATALOG_DIR / "biomes" / "calcamento_musgo_antigo.mat.pipe",
        "ref": REFS_DIR / "ref_cobblestone_macro.jpg",
    },
    {
        "archetype": "tile_ceramic",
        "weights": MAT_NEURAL_DIR / "weights" / "tile_ceramic_detail.nnet",
        "recipe": CATALOG_DIR / "rooms" / "sala_porcelanato_acetinado.mat.pipe",
        "ref": REFS_DIR / "ref_tile_ceramic_macro.jpg",
    },
    {
        "archetype": "fabric_weave",
        "weights": MAT_NEURAL_DIR / "weights" / "fabric_weave_detail.nnet",
        "recipe": CATALOG_DIR / "wearables" / "tunica_linho_leve.mat.pipe",
        "ref": REFS_DIR / "ref_fabric_linen_macro.jpg",
    },
    {
        "archetype": "leather_grain",
        "weights": MAT_NEURAL_DIR / "weights" / "leather_grain_detail.nnet",
        "recipe": CATALOG_DIR / "rooms" / "sofa_couro_conhaque.mat.pipe",
        "ref": REFS_DIR / "ref_leather_grain_macro.jpg",
    },
]


class TestUnifyBaseNnet(unittest.TestCase):
    def test_nnet_bundles_size_crc_and_finite(self) -> None:
        for spec in ONDA5A_TARGETS:
            w = spec["weights"]
            with self.subTest(weights=w.name):
                self.assertTrue(w.is_file(), f"Missing .nnet bundle: {w}")
                sz = w.stat().st_size
                self.assertEqual(sz, nf.BUNDLE_BYTES, f"{w.name} size={sz}, expected {nf.BUNDLE_BYTES}")
                self.assertEqual(sz, 2848)
                b = nf.load_nnet(w)
                self.assertEqual(b.version, nf.NNET_VERSION)
                self.assertIn(b.loop_k, (2, 3))
                all_f = (
                    b.scales
                    + b.b_in
                    + b.b_out
                    + b.optics_weights
                    + [v for row in (b.ln_gamma + b.ln_beta + b.b_loop) for v in row]
                )
                self.assertTrue(all(math.isfinite(x) for x in all_f), f"NaN/Inf in {w.name}")
                mr = nf.eval_nnet_micro_relief_cpu(b, (0.25, 0.35), 0.1, 0.0, b.mat_id, 0.55, 0.85, 0.45)
                op = nf.eval_nnet_optics_cpu(b, 0.35, 0.65, 0.2, 0.55, 0.35, 0.85)
                self.assertTrue(all(math.isfinite(v) for v in mr["delta_albedo"] + mr["delta_normal_xy"]))
                self.assertTrue(math.isfinite(mr["delta_roughness"]) and math.isfinite(mr["delta_ao"]))
                self.assertTrue(all(math.isfinite(v) for v in op["delta_spec"]) and math.isfinite(op["delta_sheen"]))

    def test_catalog_recipes_under_1kb_and_wired_to_nnet(self) -> None:
        for spec in ONDA5A_TARGETS:
            rec_path = spec["recipe"]
            with self.subTest(recipe=rec_path.name):
                raw = rec_path.read_text(encoding="utf-8")
                self.assertLess(len(raw.encode("utf-8")), 1024, f"{rec_path.name} exceeds 1 KB")
                c = mat_pipe.validate_recipe(mat_pipe.parse_mat_pipe(raw))
                self.assertEqual(c["base"]["archetype"], spec["archetype"])
                nd = c["neural_detail"]
                self.assertIsNotNone(nd, f"{rec_path.name} missing neural_detail()")
                self.assertTrue(nd["weights"].endswith(".nnet"), f"{rec_path.name} must point to .nnet")
                self.assertEqual((SURFACE_POC_DIR / nd["weights"]).resolve(), spec["weights"].resolve())
                self.assertGreater(nd["strength"], 0.0)

    def test_qat_quant_rmse_under_0_01(self) -> None:
        for spec in ONDA5A_TARGETS:
            if not spec["ref"].is_file():
                continue
            with self.subTest(archetype=spec["archetype"]), tempfile.TemporaryDirectory(prefix="bob-o5a-qat-") as td:
                outp = Path(td) / f"{spec['archetype']}.nnet"
                info = mnd.train_mat_nnet(
                    spec["archetype"],
                    spec["ref"],
                    outp,
                    recipe_path=spec["recipe"],
                    grid_n=16,
                    steps=20,
                    seed=17,
                    loop_k=3,
                )
                self.assertEqual(info["bytes"], nf.BUNDLE_BYTES)
                self.assertLessEqual(info["quant_rmse_vs_fp32"], 0.01)

    def test_zero_png_and_loc_hygiene(self) -> None:
        for d in (MAT_NEURAL_DIR, CATALOG_DIR):
            self.assertEqual(list(d.rglob("*.png")), [], f"Embedded PNG found in {d}")
        loc = len(Path(__file__).read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(loc, 450, f"{Path(__file__).name} exceeds 450 LOC ({loc})")


if __name__ == "__main__":
    unittest.main()
