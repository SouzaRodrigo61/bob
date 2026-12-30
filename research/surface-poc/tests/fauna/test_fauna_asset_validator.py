#!/usr/bin/env python3
"""Automated tests for plumb.fauna_asset.v1 validator & 6 multi-zone fauna .mat.pipe templates (MIT)."""
from __future__ import annotations

import json
import math
import shutil
import struct
import subprocess
import sys
import unittest
import zlib
from pathlib import Path
from typing import Any

TESTS_DIR = Path(__file__).resolve().parent
SURFACE_POC_DIR = TESTS_DIR.parent.parent
MAT_PIPE_DIR = SURFACE_POC_DIR / "mat_pipe"
FAUNA_CATALOG_DIR = MAT_PIPE_DIR / "catalog" / "fauna"
VALIDATOR_PY = MAT_PIPE_DIR / "validate_fauna_asset.py"

sys.path.insert(0, str(MAT_PIPE_DIR))
import mat_pipe  # noqa: E402
import validate_fauna_asset as vfa  # noqa: E402


def _make_tiny_png(rgb: tuple[int, int, int] = (180, 140, 110)) -> bytes:
    """Build a valid 2x2 RGB PNG using pure stdlib zlib/struct."""
    def chunk(ctype: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0)
    row = b"\x00" + bytes(rgb) * 2
    idat = zlib.compress(row * 2)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def _pad4(buf: bytearray, pad_byte: int = 0) -> None:
    if (rem := len(buf) % 4):
        buf.extend(bytes([pad_byte]) * (4 - rem))


def _synthesize_fauna_glb(
    out_glb: Path,
    family: str,
    *,
    y_offset: float = 0.0,
    drop_bone: str | None = None,
    bad_weights: bool = False,
    omit_color: bool = False,
    omit_normal_tex: bool = False,
    nan_vertex: bool = False,
    include_morph: bool = True,
) -> Path:
    """Synthesize a watertight, symmetric, rigged plumb.fauna_asset.v1 GLB."""
    # Closed 8-vertex box: X in [-0.4, 0.4], Y in [y_offset, y_offset + 1.0], Z in [-0.3, 0.3]
    raw_pos = [
        (-0.4, y_offset, -0.3), (0.4, y_offset, -0.3),
        (0.4, y_offset + 1.0, -0.3), (-0.4, y_offset + 1.0, -0.3),
        (-0.4, y_offset, 0.3), (0.4, y_offset, 0.3),
        (0.4, y_offset + 1.0, 0.3), (-0.4, y_offset + 1.0, 0.3),
    ]
    if nan_vertex:
        raw_pos[0] = (math.nan, y_offset, -0.3)
    tris = [
        (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4), (3, 7, 6), (3, 6, 2),
        (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5),
    ]
    vc = len(raw_pos)
    pos_b = b"".join(struct.pack("<3f", *p) for p in raw_pos)
    uv_b = b"".join(struct.pack("<2f", 0.25 if p[0] < 0 else 0.75, 0.1 if p[1] <= y_offset + 0.5 else 0.9) for p in raw_pos)
    col_b = b"".join(struct.pack("<4f", 0.65, 0.25, 0.40, 1.0) for _ in range(vc))
    joints_b = b"".join(struct.pack("<4H", 0, 1, 0, 0) for _ in range(vc))
    w_pair = (0.3, 0.2, 0.0, 0.0) if bad_weights else (0.75, 0.25, 0.0, 0.0)
    weights_b = b"".join(struct.pack("<4f", *w_pair) for _ in range(vc))
    morph_b = b"".join(struct.pack("<3f", 0.0, 0.02, 0.0) for _ in range(vc))
    idx_b = b"".join(struct.pack("<3H", *t) for t in tris)

    bin_buf, views = bytearray(), []

    def add_view(data: bytes, target: int | None = None) -> int:
        _pad4(bin_buf)
        off = len(bin_buf)
        bin_buf.extend(data)
        bv: dict[str, Any] = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target is not None:
            bv["target"] = target
        views.append(bv)
        return len(views) - 1

    bv_pos = add_view(pos_b, 34962)
    bv_uv = add_view(uv_b, 34962)
    bv_col = add_view(col_b, 34962)
    bv_jnt = add_view(joints_b, 34962)
    bv_wgt = add_view(weights_b, 34962)
    bv_mrp = add_view(morph_b, 34962)
    bv_idx = add_view(idx_b, 34963)
    bv_alb = add_view(_make_tiny_png((190, 130, 80)))
    bv_nrm = add_view(_make_tiny_png((128, 128, 255)))
    bv_orm = add_view(_make_tiny_png((255, 160, 0)))
    _pad4(bin_buf)

    bones = [b for b in vfa.FAMILIES[family] if b != drop_bone]
    nodes: list[dict[str, Any]] = [{"name": f"{family}_mesh_node", "mesh": 0, "skin": 0}]
    joint_indices: list[int] = []
    for bname in bones:
        joint_indices.append(len(nodes))
        nodes.append({"name": bname})

    attrs: dict[str, int] = {"POSITION": 0, "TEXCOORD_0": 1, "JOINTS_0": 3, "WEIGHTS_0": 4}
    if not omit_color:
        attrs["COLOR_0"] = 2

    prim: dict[str, Any] = {"attributes": attrs, "indices": 6, "material": 0}
    mesh_extras: dict[str, Any] = {}
    if include_morph:
        prim["targets"] = [{"POSITION": 5}]
        mesh_extras["targetNames"] = ["age_adult_corrective"]

    mat: dict[str, Any] = {
        "name": f"{family}_pbr",
        "pbrMetallicRoughness": {
            "baseColorTexture": {"index": 0},
            "metallicRoughnessTexture": {"index": 2},
            "metallicFactor": 0.0,
            "roughnessFactor": 0.85,
        },
        "extras": {
            "bob_material_physical": {
                "friction": 0.45,
                "density_kg_m3": 320.0,
                "elasticity": 0.52,
                "flammability": 0.35,
                "acoustic": "fur" if family in ("carnivore", "ungulate") else ("feather" if family == "avian" else "scale"),
            }
        },
    }
    if not omit_normal_tex:
        mat["normalTexture"] = {"index": 1, "scale": 1.0}

    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "bob-fauna-test/1.0"},
        "scene": 0,
        "scenes": [{"name": family, "nodes": [0, *joint_indices]}],
        "nodes": nodes,
        "skins": [{
            "name": f"{family}_rig",
            "joints": joint_indices,
            "extras": {
                "plumb_rig_contract": {
                    "version": "1.0",
                    "joint_limits_deg": {b: [-45.0, 45.0] for b in bones},
                }
            },
        }],
        "meshes": [{"name": f"{family}_body", "primitives": [prim], "extras": mesh_extras}],
        "images": [
            {"name": "albedo", "mimeType": "image/png", "bufferView": bv_alb},
            {"name": "normal", "mimeType": "image/png", "bufferView": bv_nrm},
            {"name": "orm", "mimeType": "image/png", "bufferView": bv_orm},
        ],
        "textures": [{"source": 0}, {"source": 1}, {"source": 2}],
        "materials": [mat],
        "accessors": [
            {"bufferView": bv_pos, "componentType": 5126, "count": vc, "type": "VEC3"},
            {"bufferView": bv_uv, "componentType": 5126, "count": vc, "type": "VEC2"},
            {"bufferView": bv_col, "componentType": 5126, "count": vc, "type": "VEC4"},
            {"bufferView": bv_jnt, "componentType": 5123, "count": vc, "type": "VEC4"},
            {"bufferView": bv_wgt, "componentType": 5126, "count": vc, "type": "VEC4"},
            {"bufferView": bv_mrp, "componentType": 5126, "count": vc, "type": "VEC3"},
            {"bufferView": bv_idx, "componentType": 5123, "count": len(tris) * 3, "type": "SCALAR"},
        ],
        "bufferViews": views,
        "buffers": [{"byteLength": len(bin_buf)}],
    }
    jb = bytearray(json.dumps(gltf, separators=(",", ":")).encode("utf-8"))
    _pad4(jb, 0x20)
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    out_glb.write_bytes(
        struct.pack("<4sII", b"glTF", 2, 28 + len(jb) + len(bin_buf))
        + struct.pack("<II", len(jb), 0x4E4F534A) + bytes(jb)
        + struct.pack("<II", len(bin_buf), 0x004E4942) + bytes(bin_buf)
    )
    return out_glb


class TestFaunaAssetValidatorAndTemplates(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path("/tmp/bob-runs/test-fauna-asset-validator")
        shutil.rmtree(self.tmp, ignore_errors=True)
        self.tmp.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_all_six_multizone_fauna_templates_under_1kb_and_valid(self) -> None:
        expected_templates = {
            "galo_adulto_completo.mat.pipe": {"organic_skin_pores", "down_plumage_variants", "avian_beak_horn", "avian_hackle_saddle", "avian_flight_tail_feather", "avian_podotheca"},
            "carnivoro_felino_completo.mat.pipe": {"fur_short_velvet", "organic_skin_pores", "avian_beak_horn"},
            "carnivoro_lobo_completo.mat.pipe": {"fur_layered", "organic_skin_pores", "avian_beak_horn"},
            "ungulado_cavalo_completo.mat.pipe": {"fur_short_velvet", "fur_layered", "avian_beak_horn", "organic_skin_pores"},
            "reptil_completo.mat.pipe": {"scales_imbricated", "avian_beak_horn", "organic_skin_pores"},
            "peixe_completo.mat.pipe": {"fish_scales", "organic_skin_pores"},
        }
        self.assertLessEqual(len(list(FAUNA_CATALOG_DIR.iterdir())), 25)
        for fname, req_arches in expected_templates.items():
            fpath = FAUNA_CATALOG_DIR / fname
            self.assertTrue(fpath.is_file(), f"Missing template: {fname}")
            self.assertLess(fpath.stat().st_size, 1024, f"{fname} exceeds 1 KB")
            rec = mat_pipe.parse_mat_pipe(fpath.read_text(encoding="utf-8"))
            contract = mat_pipe.validate_recipe(rec)
            self.assertIsNotNone(contract["zones"], f"{fname} must define zones()")
            zone_arches = {z["archetype"] for z in contract["zones"]["items"]}
            self.assertTrue(req_arches.issubset(zone_arches), f"{fname} missing archetypes {req_arches - zone_arches}")
            self.assertTrue(zone_arches.issubset(mat_pipe.ARCHETYPES.keys()))
            self.assertIn("acoustic", contract["physical"])

    def test_valid_complete_glb_passes_all_five_families_via_cli(self) -> None:
        family_recipes = {
            "avian": "galo_adulto_completo.mat.pipe",
            "carnivore": "carnivoro_felino_completo.mat.pipe",
            "ungulate": "ungulado_cavalo_completo.mat.pipe",
            "reptile": "reptil_completo.mat.pipe",
            "aquatic": "peixe_completo.mat.pipe",
        }
        for family, rec_name in family_recipes.items():
            glb_path = _synthesize_fauna_glb(self.tmp / f"{family}_ok.glb", family)
            r = subprocess.run(
                [sys.executable, str(VALIDATOR_PY), str(glb_path), "--family", family,
                 "--mat-pipe", str(FAUNA_CATALOG_DIR / rec_name), "--strict", "--json"],
                capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 0, f"{family} failed:\n{r.stdout}\n{r.stderr}")
            verdict = json.loads(r.stdout)
            self.assertTrue(verdict["pass"], verdict)
            self.assertEqual(verdict["family"], family)
            self.assertEqual(verdict["errors"], [])
            self.assertEqual(verdict["warnings"], [])
            self.assertTrue(verdict["metrics"]["geometry"]["is_watertight"])
            self.assertEqual(verdict["metrics"]["soft_tissue"]["morph_target_count"], 1)

    def test_negative_regressions_are_caught(self) -> None:
        cases = [
            ("floating_feet", {"y_offset": 0.25}, "ground_contact"),
            ("missing_bone", {"drop_bone": "wing_l"}, "canonical_bones"),
            ("bad_weights", {"bad_weights": True}, "weights_normalized"),
            ("missing_color", {"omit_color": True}, "color_0_present"),
            ("missing_pbr_tex", {"omit_normal_tex": True}, "pbr_textures_complete"),
            ("nan_vertex", {"nan_vertex": True}, "finite_vertices"),
        ]
        for label, kwargs, expected_check in cases:
            glb_path = _synthesize_fauna_glb(self.tmp / f"bad_{label}.glb", "avian", **kwargs)
            verdict = vfa.validate_fauna_asset(glb_path, "avian")
            self.assertFalse(verdict["pass"], f"Validator should fail for {label}")
            failed_names = {c["name"] for c in verdict["checks"] if c["status"] == "fail"}
            self.assertIn(expected_check, failed_names, f"{label}: expected {expected_check} in {failed_names}")

        # Oversized (> 1024 B) .mat.pipe
        ok_glb = _synthesize_fauna_glb(self.tmp / "ok_for_pipe.glb", "carnivore")
        big_pipe = self.tmp / "oversized.mat.pipe"
        big_pipe.write_text(
            (FAUNA_CATALOG_DIR / "carnivoro_lobo_completo.mat.pipe").read_text(encoding="utf-8") + "\n# " + ("x" * 1024),
            encoding="utf-8",
        )
        v_big = vfa.validate_fauna_asset(ok_glb, "carnivore", mat_pipe_path=big_pipe)
        self.assertFalse(v_big["pass"])
        self.assertIn("size_limit", {c["name"] for c in v_big["checks"] if c["status"] == "fail"})

        # Invalid .mat.pipe (unknown archetype)
        bad_pipe = self.tmp / "invalid.mat.pipe"
        bad_pipe.write_text('material("bad_fauna") |> base("nonexistent_archetype")\n', encoding="utf-8")
        r = subprocess.run(
            [sys.executable, str(VALIDATOR_PY), str(ok_glb), "--family", "carnivore",
             "--mat-pipe", str(bad_pipe), "--json"],
            capture_output=True, text=True,
        )
        self.assertEqual(r.returncode, 1)
        v_bad = json.loads(r.stdout)
        self.assertFalse(v_bad["pass"])
        self.assertIn("parse_validate", {c["name"] for c in v_bad["checks"] if c["status"] == "fail"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
