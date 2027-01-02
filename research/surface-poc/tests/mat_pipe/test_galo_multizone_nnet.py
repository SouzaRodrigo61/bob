#!/usr/bin/env python3
"""Tests for multi-zone .nnet Block-16 INT8+dp4a auto-resolution & GPU cook on galo_adulto_completo.mat.pipe."""
from __future__ import annotations

import shutil
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
SURFACE_POC_DIR = TESTS_DIR.parent.parent
MAT_PIPE_DIR = SURFACE_POC_DIR / "mat_pipe"
MAT_NEURAL_DIR = SURFACE_POC_DIR / "mat-neural"
GALO_RECIPE = MAT_PIPE_DIR / "catalog" / "fauna" / "galo_adulto_completo.mat.pipe"

for p in (str(MAT_PIPE_DIR), str(MAT_NEURAL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import mat_cook  # noqa: E402
import mat_pipe  # noqa: E402
import nnet_format as nf  # noqa: E402


def _decode_png_bytes(path: Path) -> tuple[int, int, bytes]:
    raw = path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG header: {path}"
    pos, w, h, idat = 8, 0, 0, bytearray()
    while pos < len(raw):
        ln = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        chunk = raw[pos + 8 : pos + 8 + ln]
        pos += 12 + ln
        if ctype == b"IHDR":
            w, h = struct.unpack(">II", chunk[:8])
        elif ctype == b"IDAT":
            idat.extend(chunk)
        elif ctype == b"IEND":
            break
    return w, h, zlib.decompress(bytes(idat))


class TestGaloMultizoneNnet(unittest.TestCase):
    def test_galo_recipe_under_1kb_and_auto_resolves_three_fauna_nnets(self) -> None:
        size_b = GALO_RECIPE.stat().st_size
        self.assertLess(size_b, 1024, f"galo_adulto_completo.mat.pipe must stay < 1 KB, got {size_b} B")
        rec = mat_pipe.parse_mat_pipe(GALO_RECIPE.read_text(encoding="utf-8"))
        contract = mat_pipe.validate_recipe(rec)
        nd = contract["neural_detail"]
        self.assertIsNotNone(nd)
        self.assertEqual(nd["mode"], "auto")
        self.assertAlmostEqual(nd["strength"], 0.35, places=4)
        self.assertAlmostEqual(nd["mip_fade"], 1.0, places=4)
        self.assertEqual(nd["bound_zone_count"], 6)
        self.assertEqual(nd["unique_nnet_count"], 6)
        self.assertEqual(nd["total_nnet_bytes"], 6 * nf.BUNDLE_BYTES)
        self.assertAlmostEqual(nd["total_nnet_kb"], round(6 * nf.BUNDLE_BYTES / 1024.0, 2), places=2)

        by_zone = {b["zone"]: b for b in nd["zone_bindings"]}
        self.assertEqual(by_zone["crista_barbela"]["weights"], "mat-neural/weights/organic_skin_pores_detail.nnet")
        self.assertEqual(by_zone["rosto_penugem"]["weights"], "mat-neural/weights/feather_layered_detail.nnet")
        self.assertEqual(by_zone["bico_corneo"]["weights"], "mat-neural/weights/avian_beak_horn_detail.nnet")
        self.assertEqual(by_zone["bico_corneo"]["bytes"], nf.BUNDLE_BYTES)
        self.assertEqual(by_zone["pescoco_hackles"]["weights"], "mat-neural/weights/avian_hackle_saddle_detail.nnet")
        self.assertEqual(by_zone["corpo_asa_cauda"]["weights"], "mat-neural/weights/avian_flight_tail_feather_detail.nnet")
        self.assertEqual(by_zone["pata_podoteca"]["weights"], "mat-neural/weights/avian_podotheca_detail.nnet")

        for rel in nd["unique_weights"]:
            fp = SURFACE_POC_DIR / rel
            self.assertTrue(fp.is_file(), f"Missing .nnet file: {fp}")
            self.assertEqual(fp.stat().st_size, nf.BUNDLE_BYTES)
            bundle = nf.unpack_nnet(fp.read_bytes())
            self.assertEqual(bundle.version, nf.NNET_VERSION)

    def test_explicit_per_zone_nnet_override_and_validation(self) -> None:
        dsl = (
            'material("z_override") |> base("granite") '
            '|> zones(zone("a", "organic_skin_pores", nnet="none"), '
            'zone("b", "avian_beak_horn", nnet="avian_podotheca_detail.nnet")) '
            '|> neural_detail("auto", strength=0.4, mip_fade=0.8)'
        )
        c = mat_pipe.validate_recipe(mat_pipe.parse_mat_pipe(dsl))
        by_z = {b["zone"]: b for b in c["neural_detail"]["zone_bindings"]}
        self.assertIsNone(by_z["a"]["weights"])
        self.assertEqual(by_z["b"]["weights"], "mat-neural/weights/avian_podotheca_detail.nnet")
        self.assertEqual(c["neural_detail"]["unique_nnet_count"], 1)

        bad_dsl = (
            'material("z_bad") |> base("granite") '
            '|> zones(zone("a", "granite", nnet="invalid.png"), zone("b", "wood"))'
        )
        with self.assertRaises(ValueError):
            mat_pipe.validate_recipe(mat_pipe.parse_mat_pipe(bad_dsl))

    def test_gpu_cook_multizone_nnet_before_vs_after_and_zero_pngs_in_repo(self) -> None:
        self.assertLessEqual(len((MAT_PIPE_DIR / "mat_pipe.py").read_text(encoding="utf-8").splitlines()), 450)
        self.assertLessEqual(len((MAT_PIPE_DIR / "mat_cook.py").read_text(encoding="utf-8").splitlines()), 450)
        self.assertEqual(list(MAT_NEURAL_DIR.rglob("*.png")), [])
        self.assertEqual(list(MAT_PIPE_DIR.rglob("*.png")), [])

        tmp = Path(tempfile.mkdtemp(prefix="bob-galo-nnet-test-"))
        try:
            b_dir, a_dir = tmp / "before", tmp / "after"
            prof_b = mat_cook.cook_recipe(GALO_RECIPE, b_dir, res=512, neural_strength=0.0)
            prof_a = mat_cook.cook_recipe(GALO_RECIPE, a_dir, res=512)

            self.assertEqual(prof_b["timing_ms"]["nnet_ms"], 0.0)
            self.assertGreater(prof_a["timing_ms"]["nnet_ms"], 0.0)
            self.assertEqual(prof_a["neural_detail"]["unique_nnet_count"], 6)
            self.assertEqual(prof_a["neural_detail"]["bound_zone_count"], 6)
            self.assertEqual(prof_a["neural_detail"]["total_nnet_bytes"], 6 * nf.BUNDLE_BYTES)
            self.assertAlmostEqual(prof_a["neural_detail"]["total_nnet_kb"], round(6 * nf.BUNDLE_BYTES / 1024.0, 2), places=2)

            for k in ("albedo", "normal", "orm", "height", "anisotropy"):
                wb, hb, rb = _decode_png_bytes(Path(prof_b["maps"][k]))
                wa, ha, ra = _decode_png_bytes(Path(prof_a["maps"][k]))
                self.assertEqual((wa, ha), (512, 512))
                self.assertEqual((wb, hb), (512, 512))
                self.assertGreater(len(ra), 0)
                if k in ("albedo", "normal"):
                    diff = sum(abs(x - y) for x, y in zip(rb[::17], ra[::17])) / max(len(ra[::17]), 1)
                    self.assertGreater(diff, 0.2, f"Expected live .nnet residual delta in {k}.png, got {diff:.4f}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
