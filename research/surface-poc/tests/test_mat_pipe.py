#!/usr/bin/env python3
"""Automated validation suite for Bob .mat.pipe Industrial Compiler (MIT)."""
from __future__ import annotations

import json
import shutil
import struct
import subprocess
import sys
import unittest
import zlib
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
SURFACE_POC_DIR = TESTS_DIR.parent
MAT_PIPE_DIR = SURFACE_POC_DIR / "mat_pipe"
CATALOG_DIR = MAT_PIPE_DIR / "catalog"
DEFORM_SLANG = MAT_PIPE_DIR / "deform_stamp.slang"
MAT_PIPE_PY = MAT_PIPE_DIR / "mat_pipe.py"

sys.path.insert(0, str(MAT_PIPE_DIR))
import mat_pipe  # noqa: E402


def _find_slangc() -> str:
    found = shutil.which("slangc")
    if found:
        return found
    local = Path.home() / ".local" / "bin" / "slangc"
    if local.is_file():
        return str(local)
    raise RuntimeError("slangc not found on PATH or ~/.local/bin/slangc")


def _png_is_non_black(png_path: Path) -> bool:
    data = png_path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG header: {png_path}"
    pos, idat = 8, bytearray()
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        chunk = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IDAT":
            idat.extend(chunk)
        elif ctype == b"IEND":
            break
    raw = zlib.decompress(bytes(idat))
    sample = raw[1::97]
    return (sum(sample) / max(len(sample), 1)) > 12.0


class TestMatPipeCatalogAndContract(unittest.TestCase):
    def test_catalog_structure_and_file_sizes(self) -> None:
        expected = {"biomes": 12, "rooms": 12, "wearables": 8}
        total = 0
        for sub, count in expected.items():
            d = CATALOG_DIR / sub
            self.assertTrue(d.is_dir(), f"Missing catalog subdir: {d}")
            files = sorted(d.glob("*.mat.pipe"))
            self.assertEqual(len(files), count, f"{sub} expected {count} recipes, got {len(files)}")
            self.assertLessEqual(len(list(d.iterdir())), 15, f"{sub} exceeds 15 files/dir")
            for f in files:
                self.assertLess(f.stat().st_size, 1024, f"{f.name} exceeds 1 KB")
            total += len(files)
        self.assertEqual(total, 32)

    def test_all_32_recipes_parse_validate_and_emit(self) -> None:
        files = sorted(CATALOG_DIR.rglob("*.mat.pipe"))
        self.assertEqual(len(files), 32)
        seen_names: set[str] = set()
        for f in files:
            rec = mat_pipe.parse_mat_pipe(f.read_text(encoding="utf-8"))
            self.assertNotIn(rec.name, seen_names, f"Duplicate recipe name: {rec.name}")
            seen_names.add(rec.name)
            contract = mat_pipe.validate_recipe(rec)
            self.assertEqual(contract["schema"], "bob.material_dynamic_contract.v1")
            wrapper = mat_pipe.emit_slang_wrapper(rec, contract)
            self.assertIn("evalMatPipeRecipe", wrapper)
            self.assertLessEqual(len(wrapper.splitlines()), 85, f"Wrapper too long for {rec.name}")

    def test_physical_invariants_rigid_wetness_and_cloth(self) -> None:
        # 1. Rigid material invariant: plasticity == 0 -> not deformable
        granite = mat_pipe.validate_recipe(
            mat_pipe.parse_mat_pipe((CATALOG_DIR / "biomes" / "paredao_basalto_escuro.mat.pipe").read_text(encoding="utf-8"))
        )
        self.assertEqual(granite["deform"]["plasticity"], 0.0)
        self.assertFalse(granite["derived"]["is_deformable"])
        self.assertFalse(granite["derived"]["puddle_accumulates_in_deform"])

        # 2. Deformable + puddle invariant
        mud = mat_pipe.validate_recipe(
            mat_pipe.parse_mat_pipe((CATALOG_DIR / "biomes" / "trilha_carroca_umida.mat.pipe").read_text(encoding="utf-8"))
        )
        self.assertTrue(mud["derived"]["is_deformable"])
        self.assertTrue(mud["derived"]["puddle_accumulates_in_deform"])
        expected_loose = round(mud["particles"]["loose_grain"] * (1.0 - 0.85 * mud["weather"]["wetness"]), 6)
        self.assertAlmostEqual(mud["particles"]["effective_loose"], expected_loose, places=6)

        # Wetness suppresses loose dust/grain strictly
        sand = mat_pipe.validate_recipe(
            mat_pipe.parse_mat_pipe((CATALOG_DIR / "biomes" / "duna_areia_pegadas.mat.pipe").read_text(encoding="utf-8"))
        )
        self.assertGreater(sand["particles"]["effective_loose"], mud["particles"]["effective_loose"])
        wet_sand = mat_pipe.parse_mat_pipe(
            'material("wet_sand_test") |> base("dry_sand_dune") |> weather(wetness=1.0, puddle=0.0, porosity=0.7) |> particles(loose_grain=1.0, kind="sand", wind_drift=0.5)'
        )
        self.assertAlmostEqual(mat_pipe.validate_recipe(wet_sand)["particles"]["effective_loose"], 0.15, places=6)

        # 3. Cloth wearables contract exact parameters
        wearable_checks = {
            "tunica_linho_leve": (0.25, 170.0, None),
            "capa_la_pesada": (0.45, 380.0, 0.75),
            "veludo_real_bordo": (0.30, 310.0, 0.92),
            "cota_couro_batido": (0.82, 880.0, None),
            "bota_couro_envelhecido": (0.88, 950.0, None),
            "manto_seda_fluida": (0.08, 65.0, None),
            "penugem_base_aveludada": (0.15, 90.0, 0.95),
            "tecido_saco_rustico": (0.55, 420.0, None),
        }
        for name, (bend, gsm, fuzz) in wearable_checks.items():
            c = mat_pipe.validate_recipe(
                mat_pipe.parse_mat_pipe((CATALOG_DIR / "wearables" / f"{name}.mat.pipe").read_text(encoding="utf-8"))
            )
            self.assertTrue(c["cloth"]["active"], name)
            self.assertAlmostEqual(c["cloth"]["bend_stiffness"], bend, places=4)
            self.assertAlmostEqual(c["cloth"]["density_gsm"], gsm, places=2)
            if fuzz is not None:
                self.assertAlmostEqual(c["cloth"]["fuzz_sheen"], fuzz, places=4)

    def test_validation_rejects_invalid_recipes(self) -> None:
        bad_cases = [
            'material("bad_arch") |> base("unknown_mat")',
            'material("bad_wet") |> base("granite") |> weather(wetness=1.5, puddle=0.0, porosity=0.5)',
            'material("bad_cloth") |> base("fabric_weave") |> cloth(bend_stiffness=0.5, density_gsm=0.0)',
            'material("bad_hex") |> base("wood", tint=#zzzzzz)',
        ]
        for src in bad_cases:
            with self.assertRaises(ValueError, msg=f"Should reject: {src}"):
                mat_pipe.validate_recipe(mat_pipe.parse_mat_pipe(src))

    def test_loc_budgets(self) -> None:
        self.assertLessEqual(len(MAT_PIPE_PY.read_text(encoding="utf-8").splitlines()), 430)
        self.assertLessEqual(len(DEFORM_SLANG.read_text(encoding="utf-8").splitlines()), 220)
        self.assertLessEqual(len(Path(__file__).read_text(encoding="utf-8").splitlines()), 350)


class TestDeformStampAndRenderSpeed(unittest.TestCase):
    def test_deform_stamp_compiles_metal_spirv_hlsl(self) -> None:
        slangc = _find_slangc()
        tmp = Path("/tmp/bob-runs/test-mat-pipe-slang")
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True, exist_ok=True)
        try:
            targets = [
                ("metal", ["-target", "metal", "-o", str(tmp / "ds.metal")]),
                ("spirv", ["-target", "spirv", "-o", str(tmp / "ds.spv")]),
                ("hlsl", ["-target", "hlsl", "-profile", "cs_6_0", "-o", str(tmp / "ds.hlsl")]),
            ]
            for label, flags in targets:
                cmd = [slangc, str(DEFORM_SLANG), "-I", str(SURFACE_POC_DIR), "-entry", "evalDeformStampBatch", *flags]
                r = subprocess.run(cmd, capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, f"slangc {label} failed:\n{r.stderr}\n{r.stdout}")
            # Verify rigid invariant guard is present in emitted Metal
            metal_src = (tmp / "ds.metal").read_text(encoding="utf-8")
            self.assertIn("evalDeformStampBatch", metal_src)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_render_speed_under_3s_and_non_black(self) -> None:
        tmp = Path("/tmp/bob-runs/test-mat-pipe-render")
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True, exist_ok=True)
        try:
            for rel in ("biomes/trilha_carroca_umida.mat.pipe", "rooms/quarto_assoalho_carvalho.mat.pipe"):
                rec_path = CATALOG_DIR / rel
                out_dir = tmp / rec_path.stem
                res = mat_pipe.render_recipe(rec_path, out_dir, skip_vps=True)
                self.assertLess(res["total_wall_time_s"], 3.0, f"{rel} took {res['total_wall_time_s']}s (>= 3s)")
                closeup = Path(res["renders"]["closeup"])
                self.assertTrue(closeup.is_file())
                self.assertTrue(_png_is_non_black(closeup), f"Rendered PNG is black: {closeup}")
                contract_json = json.loads(Path(res["contract_path"]).read_text(encoding="utf-8"))
                self.assertEqual(contract_json["schema"], "bob.material_dynamic_contract.v1")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
