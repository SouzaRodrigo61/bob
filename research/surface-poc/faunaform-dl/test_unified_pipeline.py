"""Unit tests for FaunaForm-DL + Neural Groom v3 Unified Pipeline.

Verifies:
  1. All .fauna.pipe + .groom.pipe recipes < 1 KB and properly linked via groom_plugin_api.
  2. Chick 3D eye 1.0 mm exclusion spheres computed accurately from chick_base_mesh.
  3. Strict hackle/mantle barycentric anchor mask (0 anchors outside prim_id==0 mantle/hackles).
  4. Direct reuse of groom_neural_train.py (45.12 KB CC0 weights) + GroomUnified binary layout.
License: MIT / Apache-2.0.
"""

from __future__ import annotations

from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
import zlib

import numpy as np

from chick_base_mesh import build_chick_base_mesh
from fauna_pipe import load_all_recipes
from groom_neural_train import TOTAL_BYTES, train_and_export
from run_unified_pipeline import (
    GROOM_UNIFIED_MAGIC,
    build_strict_hackle_mantle_anchors,
    compute_chick_eye_exclusion_spheres,
    write_groom_unified_bin,
)

HERE = Path(__file__).resolve().parent
MAT_CATALOG = HERE.parent / "mat_pipe"


def _synthetic_mother_mesh() -> SimpleNamespace:
    # Build small grid covering hackle/mantle (prim 0) + excluded regions (breast, face, eyes, tail)
    verts, nrms, uvs, pids, idx = [], [], [], [], []
    # Hackle/mantle patch: y in [0.96, 1.22], z in [-0.04, 0.30], prim_id = 0
    rows, cols = 10, 10
    for r in range(rows):
        for c in range(cols):
            u, v = c / (cols - 1), r / (rows - 1)
            x = (u - 0.5) * 0.24
            y = 0.96 + v * 0.26
            z = -0.04 + u * 0.30
            verts.append([x, y, z])
            nrms.append([0.0, 0.85, 0.52])
            uvs.append([u, v])
            pids.append(0)
    for r in range(rows - 1):
        for c in range(cols - 1):
            a = r * cols + c
            idx.extend([a, a + 1, a + cols, a + 1, a + cols + 1, a + cols])

    # Excluded eye triangle (prim_id = 3) and lower breast triangle (y = 0.60, prim_id = 0)
    base = len(verts)
    verts.extend([[0.0, 1.38, 0.50], [0.02, 1.38, 0.50], [0.0, 1.40, 0.50]])
    nrms.extend([[0.0, 0.0, 1.0]] * 3)
    uvs.extend([[0.5, 0.5]] * 3)
    pids.extend([3, 3, 3])
    idx.extend([base, base + 1, base + 2])

    base2 = len(verts)
    verts.extend([[0.0, 0.60, 0.20], [0.05, 0.60, 0.20], [0.0, 0.65, 0.20]])
    nrms.extend([[0.0, 0.0, 1.0]] * 3)
    uvs.extend([[0.5, 0.5]] * 3)
    pids.extend([0, 0, 0])
    idx.extend([base2, base2 + 1, base2 + 2])

    return SimpleNamespace(
        positions=np.array(verts, dtype=np.float32),
        normals=np.array(nrms, dtype=np.float32),
        uvs=np.array(uvs, dtype=np.float32),
        prim_ids=np.array(pids, dtype=np.uint32),
        indices=np.array(idx, dtype=np.uint32),
    )


class TestUnifiedPipeline(unittest.TestCase):
    def test_recipes_link_groom_pipe_under_1kb(self) -> None:
        recipes = load_all_recipes(HERE / "recipes", MAT_CATALOG)
        by_sp = {r.species: r for r in recipes}
        self.assertEqual(set(by_sp.keys()), {"rooster", "hen", "chick", "juvenile"})
        for sp, r in by_sp.items():
            self.assertLess(r.recipe_bytes, 1024, sp)
            self.assertTrue(r.groom_recipe.endswith(".groom.pipe"), sp)
            self.assertGreater(r.groom_recipe_bytes, 0, sp)
            self.assertLess(r.groom_recipe_bytes, 1024, sp)
            self.assertIsNotNone(r.groom_spec, sp)
            assert r.groom_spec is not None
            self.assertTrue(r.groom_spec.neural_v3, sp)
        self.assertEqual(by_sp["chick"].groom_spec.shell_count, 20)  # type: ignore[union-attr]
        self.assertEqual(by_sp["rooster"].groom_spec.mode, 1)        # type: ignore[union-attr]

    def test_chick_1mm_eye_exclusion_spheres(self) -> None:
        cm = build_chick_base_mesh(scale=1.0)
        el, er = compute_chick_eye_exclusion_spheres(cm, clearance_m=0.001)
        self.assertLess(el[0], 0.0)
        self.assertGreater(er[0], 0.0)
        self.assertAlmostEqual(el[0], -er[0], places=4)
        self.assertAlmostEqual(el[1], er[1], places=4)
        self.assertAlmostEqual(el[3], 0.0088 + 0.001, places=3)

    def test_strict_hackle_mantle_mask_and_binary_pack(self) -> None:
        mesh = _synthetic_mother_mesh()
        anchors = build_strict_hackle_mantle_anchors(mesh, r_min=0.03, max_samples=64, seed=29)
        self.assertGreater(len(anchors), 8)
        for k in range(len(anchors)):
            i0, i1, i2, _ = anchors["tri_verts_layer"][k]
            self.assertEqual(mesh.prim_ids[i0], 0)
            self.assertEqual(mesh.prim_ids[i1], 0)
            self.assertEqual(mesh.prim_ids[i2], 0)
            b = anchors["bary_bury"][k][:3]
            self.assertAlmostEqual(float(b.sum()), 1.0, places=4)
            y = float(anchors["canon_u"][k][1])
            self.assertGreaterEqual(y, 0.94)
            self.assertLessEqual(y, 1.24)

        recipes = load_all_recipes(HERE / "recipes", MAT_CATALOG)
        by_sp = {r.species: r for r in recipes}
        cm = build_chick_base_mesh(scale=1.0)
        el, er = compute_chick_eye_exclusion_spheres(cm, clearance_m=0.001)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            man = train_and_export(td_p / "w", steps=20, batch=128, seed=7)
            self.assertEqual(man["total_bytes"], TOTAL_BYTES)
            w_bytes = Path(man["bin_path"]).read_bytes()
            gbin = td_p / "groom_unified.bin"
            write_groom_unified_bin(w_bytes, anchors, el, er, by_sp["chick"], by_sp["rooster"], gbin)
            raw = gbin.read_bytes()
            magic, ver, nw, nt, sc = struct.unpack_from("<5I", raw, 0)
            self.assertEqual(magic, GROOM_UNIFIED_MAGIC)
            self.assertEqual(ver, 1)
            self.assertEqual(nw, TOTAL_BYTES // 4)
            self.assertEqual(nt, len(anchors))
            self.assertEqual(sc, 20)

    def test_pr137_nnet_zone_resolution_and_crc32_validation(self) -> None:
        recipes = load_all_recipes(HERE / "recipes", MAT_CATALOG)
        rooster = {r.species: r for r in recipes}["rooster"]
        nn = rooster.mat_nnet
        self.assertIsNotNone(nn)
        assert nn is not None
        self.assertAlmostEqual(nn.strength, 0.35, places=4)
        self.assertAlmostEqual(nn.mip_fade, 1.0, places=4)
        self.assertEqual(nn.total_bytes, 3 * 2848)
        self.assertEqual(len(nn.unique_weights), 3)
        self.assertEqual(nn.zone_weights["crista_barbela"], "mat-neural/weights/organic_skin_pores_detail.nnet")
        self.assertEqual(nn.zone_weights["pescoco_hackles"], "mat-neural/weights/feather_layered_detail.nnet")
        self.assertEqual(nn.zone_weights["corpo_asa_cauda"], "mat-neural/weights/feather_layered_detail.nnet")
        self.assertEqual(nn.zone_weights["pata_podoteca"], "mat-neural/weights/avian_podotheca_detail.nnet")
        self.assertIsNone(nn.zone_weights["bico_corneo"])

        for p_str in (nn.skin_pores_path, nn.feather_layered_path, nn.avian_podotheca_path):
            raw = Path(p_str).read_bytes()
            self.assertEqual(len(raw), 2848)
            magic, ver, _flags, crc = struct.unpack_from("<4I", raw, 0)
            self.assertEqual(magic, 0x54454E4E)
            self.assertEqual(ver, 1)
            self.assertEqual(crc, zlib.crc32(raw[16:]) & 0xFFFFFFFF)
            d_in, d_h, d_out, loop_k, nblk, opt_o, aux_o, tot_w = struct.unpack_from("<8I", raw, 16)
            self.assertEqual((d_in, d_h, d_out, nblk, opt_o, aux_o, tot_w), (16, 32, 8, 112, 684, 520, 712))
            self.assertIn(loop_k, (2, 3))

        for sl in ("faunaform_slang_render.slang", "faunaform_unified_groom.slang"):
            txt = (HERE / sl).read_text(encoding="utf-8")
            self.assertNotIn("#if", txt, f"Forbidden #if directive found in {sl}")


if __name__ == "__main__":
    unittest.main()
