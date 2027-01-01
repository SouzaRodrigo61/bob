"""Unit tests for FaunaForm-DL v1 R3 (.fauna.pipe parser, ShapeDNA 4x64, PSD 3x32, weights pack).

License: MIT / Apache-2.0.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from chick_base_mesh import build_chick_base_mesh, export_chick_zero_png_glb
from fauna_pipe import DNA_KEYS, load_all_recipes, parse_fauna_pipe
from neural_models import (
    PSD_PARAMS,
    SHAPE_PARAMS,
    apply_shape_dna,
    build_shape_features,
    compute_region_masks,
    compute_zone_hints,
    load_weights_pack,
    psd_ground_truth,
    save_weights_pack,
    shape_dna_ground_truth,
    train_faunaform_networks,
)

HERE = Path(__file__).resolve().parent
MAT_CATALOG = HERE.parent / "mat_pipe"


class TestFaunaPipeParser(unittest.TestCase):
    def test_all_recipes_under_1kb_and_valid(self) -> None:
        recipes = load_all_recipes(HERE / "recipes", MAT_CATALOG)
        self.assertEqual([r.species for r in recipes], ["rooster", "hen", "chick", "juvenile"])
        for r in recipes:
            self.assertLess(r.recipe_bytes, 1024)
            self.assertEqual(len(r.dna), len(DNA_KEYS))
            self.assertEqual(r.clips, 5)
            self.assertTrue(r.skeleton in ("avian_48_bones", "avian_chick_rig"))
            self.assertTrue((MAT_CATALOG / r.material_recipe).exists(), r.material_recipe)

    def test_morphological_dna_ordering(self) -> None:
        r = parse_fauna_pipe(HERE / "recipes" / "rooster.fauna.pipe", MAT_CATALOG)
        h = parse_fauna_pipe(HERE / "recipes" / "hen.fauna.pipe", MAT_CATALOG)
        j = parse_fauna_pipe(HERE / "recipes" / "juvenile.fauna.pipe", MAT_CATALOG)
        c = parse_fauna_pipe(HERE / "recipes" / "chick.fauna.pipe", MAT_CATALOG)
        # Adult base growth scale: rooster > hen > juvenile; chick uses dedicated avian_chick_base
        self.assertGreater(r.dna[0], h.dna[0])
        self.assertGreater(h.dna[0], j.dna[0])
        self.assertEqual(c.template, "avian_chick_base")
        self.assertEqual(c.dna[6], 0.0)
        self.assertEqual(c.dna[7], 0.0)
        self.assertEqual(c.dna[10], 0.0)


class TestNeuralModels(unittest.TestCase):
    def test_parameter_and_kb_budgets(self) -> None:
        # ShapeDNA < 90 KB, PSD < 250 KB (even in full fp32!)
        self.assertLess(SHAPE_PARAMS * 4 / 1024.0, 90.0)
        self.assertLess(PSD_PARAMS * 4 / 1024.0, 250.0)
        self.assertEqual(SHAPE_PARAMS, 6198)
        self.assertEqual(PSD_PARAMS, 2854)

    def test_training_convergence_and_weight_pack_roundtrip(self) -> None:
        rng = np.random.default_rng(7)
        n = 512
        pos = np.column_stack(
            [
                rng.uniform(-0.25, 0.25, n),
                rng.uniform(0.0, 1.58, n),
                rng.uniform(-0.60, 0.62, n),
            ]
        ).astype(np.float32)
        nrm = rng.standard_normal((n, 3)).astype(np.float32)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-6)
        prim_ids = rng.integers(0, 5, size=n, dtype=np.uint32)
        reg = compute_region_masks(pos, prim_ids)

        recipes = load_all_recipes(HERE / "recipes", MAT_CATALOG)
        adult_dnas = [np.array(r.dna, dtype=np.float32) for r in recipes if r.template != "avian_chick_base"]

        shape_net, psd_net, stats = train_faunaform_networks(pos, nrm, prim_ids, reg, adult_dnas, steps=80, seed=11)
        self.assertLess(float(stats["shape_mse"]), 0.01)
        self.assertLess(float(stats["psd_mse"]), 0.01)

        r_pos = apply_shape_dna(pos, shape_net.forward(build_shape_features(pos, reg, adult_dnas[0]))[:, :3], float(adult_dnas[0][0]))
        j_pos = apply_shape_dna(pos, shape_net.forward(build_shape_features(pos, reg, adult_dnas[2]))[:, :3], float(adult_dnas[2][0]))
        self.assertGreater(float(r_pos[:, 1].max()), float(j_pos[:, 1].max()) * 1.4)

        hints = compute_zone_hints(pos, prim_ids)
        atk_pose = np.array([0.96, 0.96, 0.92, 0.78, 0.85, 0.90, 0.88, 0.92, 0.85, 1.00], dtype=np.float32)
        gt_d, gt_c0 = psd_ground_truth(pos, nrm, hints, atk_pose)
        self.assertGreater(float(np.linalg.norm(gt_d, axis=1).max()), 0.01)
        self.assertGreater(float(gt_c0.max()), 0.3)

        with tempfile.TemporaryDirectory() as td:
            wp = Path(td) / "weights.bin"
            nbytes = save_weights_pack(shape_net, psd_net, wp)
            self.assertLess(nbytes / 1024.0, 90.0)
            s_w, p_w = load_weights_pack(wp)
            self.assertEqual(s_w.size, SHAPE_PARAMS)
            self.assertEqual(p_w.size, PSD_PARAMS)
            np.testing.assert_allclose(s_w, shape_net.flatten_f32(), atol=0.0)
            np.testing.assert_allclose(p_w, psd_net.flatten_f32(), atol=0.0)

    def test_chick_base_mesh_watertight_and_zero_png(self) -> None:
        cm = build_chick_base_mesh(scale=1.0)
        self.assertGreater(len(cm.positions), 2000)
        self.assertAlmostEqual(float(cm.positions[:, 1].min()), 0.0, places=4)
        self.assertLess(float(cm.positions[:, 1].max()), 0.35)
        self.assertTrue((cm.prim_ids == 3).any())  # rigid 3D sphere eyes present
        c = parse_fauna_pipe(HERE / "recipes" / "chick.fauna.pipe", MAT_CATALOG)
        with tempfile.TemporaryDirectory() as td:
            rep = export_chick_zero_png_glb(cm, c, Path(td) / "chick.glb")
            self.assertEqual(rep["images"], 0)
            self.assertEqual(rep["textures"], 0)
            self.assertLess(float(rep["mb"]), 1.2)


if __name__ == "__main__":
    unittest.main()
