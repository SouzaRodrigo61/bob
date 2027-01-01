#!/usr/bin/env python3
"""Unit & integration tests for Slang bwd_diff .mat.pipe fitter + wood 5-target compile (MIT)."""
from __future__ import annotations

import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

TESTS_SUBDIR = Path(__file__).resolve().parent
SURFACE_POC_DIR = TESTS_SUBDIR.parent.parent
MAT_PIPE_DIR = SURFACE_POC_DIR / "mat_pipe"
WOOD_SLANG = SURFACE_POC_DIR / "materials" / "wood.slang"
AUTODIFF_PY = MAT_PIPE_DIR / "autodiff_fit.py"
OAK_RECIPE = MAT_PIPE_DIR / "catalog" / "rooms" / "quarto_assoalho_carvalho.mat.pipe"

if str(MAT_PIPE_DIR) not in sys.path:
    sys.path.insert(0, str(MAT_PIPE_DIR))
import autodiff_fit  # noqa: E402
import mat_pipe  # noqa: E402


def _write_synthetic_png(path: Path, width: int = 32, height: int = 32) -> None:
    """Write a small valid RGB PNG with warm oak-like grain stripes (zero external deps)."""
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        for x in range(width):
            band = 0.5 + 0.5 * ((y * 3 + (x // 4)) % 5) / 4.0
            r = int(120 + 55 * band)
            g = int(82 + 40 * band)
            b = int(48 + 25 * band)
            raw.extend((r, g, b))

    def chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw))) + chunk(b"IEND", b"")
    path.write_bytes(png)


class TestAutodiffFitAndWood(unittest.TestCase):
    def test_source_hygiene_and_recipe_contract(self) -> None:
        ad_src = AUTODIFF_PY.read_text(encoding="utf-8")
        self.assertLessEqual(len(ad_src.splitlines()), 420, "autodiff_fit.py must be <= 420 LOC")
        self.assertIn("[Differentiable]", ad_src)
        self.assertIn("bwd_diff", ad_src)
        self.assertIn("timeout=SLANG_TIMEOUT_S", ad_src)

        wood_src = WOOD_SLANG.read_text(encoding="utf-8")
        self.assertLessEqual(len(wood_src.splitlines()), 450, "wood.slang must be <= 450 LOC")
        for sym in ("WoodParams", "WoodSample", "defaultWoodParams", "evalWoodHeight", "evalWood", "evalWoodBatch"):
            self.assertIn(sym, wood_src, f"wood.slang missing required export {sym}")

        oak_txt = OAK_RECIPE.read_text(encoding="utf-8")
        self.assertLess(len(oak_txt.encode("utf-8")), 1024, "oak .mat.pipe must be < 1 KB")
        self.assertIn("optics(", oak_txt)
        self.assertIn("physical_tile_cm(", oak_txt)
        rec = mat_pipe.parse_mat_pipe(oak_txt)
        contract = mat_pipe.validate_recipe(rec)
        self.assertEqual(contract["base"]["archetype"], "wood")

    def test_wood_five_target_slangc_compile(self) -> None:
        slangc = shutil.which("slangc") or str(Path.home() / ".local" / "bin" / "slangc")
        self.assertTrue(Path(slangc).is_file(), "slangc not found")
        with tempfile.TemporaryDirectory(prefix="bob_wood_5t_") as td:
            out_dir = Path(td)
            ext = ".dll" if platform.system() == "Windows" else ".dylib"
            targets = [
                ("Metal MSL", [slangc, str(WOOD_SLANG), "-target", "metal", "-entry", "evalWoodBatch", "-stage", "compute", "-o", str(out_dir / "wood.metal")]),
                ("SPIR-V 1.5", [slangc, str(WOOD_SLANG), "-target", "spirv", "-profile", "spirv_1_5", "-entry", "evalWoodBatch", "-stage", "compute", "-o", str(out_dir / "wood.spv")]),
                ("HLSL SM 6.0", [slangc, str(WOOD_SLANG), "-target", "hlsl", "-profile", "sm_6_0", "-entry", "evalWoodBatch", "-stage", "compute", "-o", str(out_dir / "wood.hlsl")]),
                ("CPU sharedlib", [slangc, str(WOOD_SLANG), "-target", "shader-sharedlib", "-entry", "evalWoodBatch", "-stage", "compute", "-o", str(out_dir / f"wood{ext}")]),
            ]
            if platform.system() == "Darwin":
                targets.append(("Metal AIR", ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(out_dir / "wood.metal"), "-o", str(out_dir / "wood.air")]))
            for label, cmd in targets:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
                self.assertEqual(r.returncode, 0, f"{label} failed:\n{r.stderr}\n{r.stdout}")
                self.assertGreater(Path(cmd[-1]).stat().st_size, 128, f"Empty {label} artifact")

    def test_slang_bwd_diff_fit_wood_and_reusable_archetype(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bob_ad_test_") as td:
            tdir = Path(td)
            ref_png = tdir / "ref_oak.png"
            _write_synthetic_png(ref_png)
            for arch in ("wood", "brick"):
                res = autodiff_fit.fit_material_autodiff(
                    archetype=arch, ref_image=ref_png, name=f"test_{arch}_fit",
                    seed=42, grid_n=24, steps=18, lr=0.05, cache_dir=tdir / "cache",
                )
                self.assertGreater(res.grad_norm_step0, 1e-4, f"{arch}: expected non-zero Slang bwd_diff gradient")
                self.assertLessEqual(res.final_loss, res.initial_loss, f"{arch}: loss must not increase")
                self.assertLess(len(res.mat_pipe_text.encode("utf-8")), 1024)
                self.assertIn("optics(", res.mat_pipe_text)
                self.assertIn("physical_tile_cm(", res.mat_pipe_text)
                rec = mat_pipe.parse_mat_pipe(res.mat_pipe_text)
                contract = mat_pipe.validate_recipe(rec)
                self.assertEqual(contract["base"]["archetype"], arch)


if __name__ == "__main__":
    unittest.main()
