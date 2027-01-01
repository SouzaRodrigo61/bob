"""Unit tests for species-agnostic UniRig skinning cleaner (R2).

License: MIT / Apache-2.0.
"""

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from unirig_skin_cleaner import (
    build_bone_tree_distances,
    classify_bone_topology,
    compute_soft_tissue_color0,
    geodesic_capsule_fallback_weights,
    isolate_and_smooth_weights,
    parse_args,
    validate_skin_weights,
)

HERE = Path(__file__).resolve().parent


def _quadruped_parents() -> list[int]:
    """Synthetic 14-bone quadruped tree (pelvis, spine, chest, neck/head, 4 legs)."""
    return [-1, 0, 1, 2, 3, 2, 5, 6, 2, 8, 9, 0, 11, 0]


class TestUniRigSkinCleaner(unittest.TestCase):
    def test_bone_tree_distances_and_topology(self) -> None:
        parents = _quadruped_parents()
        dist = build_bone_tree_distances(parents)
        self.assertEqual(dist.shape, (14, 14))
        self.assertEqual(dist[0, 2], 2)
        self.assertEqual(dist[1, 7], 4)
        self.assertEqual(dist[7, 10], 6)

        is_trunk, limb_depth, branch_id = classify_bone_topology(parents)
        self.assertTrue(all(is_trunk[i] for i in (0, 1, 2)))
        self.assertFalse(any(is_trunk[i] for i in range(3, 14)))
        self.assertEqual(limb_depth[5], 1)
        self.assertEqual(limb_depth[6], 2)
        self.assertEqual(limb_depth[7], 3)
        self.assertNotEqual(branch_id[5], branch_id[8])

    def test_geodesic_capsule_fallback_weights(self) -> None:
        verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float32)
        heads = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float32)
        tails = np.array([[0.5, 0.0, 0.0], [1.5, 0.0, 0.0], [2.5, 0.0, 0.0]], dtype=np.float32)
        w = geodesic_capsule_fallback_weights(verts, heads, tails)
        self.assertEqual(w.shape, (3, 3))
        np.testing.assert_allclose(np.sum(w, axis=1), 1.0, atol=1e-5)
        self.assertEqual(list(np.argmax(w, axis=1)), [0, 1, 2])

    def test_isolation_smoothing_and_color0_contract(self) -> None:
        parents = _quadruped_parents()
        n_verts = 20
        edges = np.array([[i, i + 1] for i in range(n_verts - 1)], dtype=np.int32)
        raw = np.zeros((n_verts, 14), dtype=np.float32)
        for i in range(10):
            raw[i, 1] = 0.62
            raw[i, 2] = 0.12 if i % 2 == 0 else 0.02
            raw[i, 7] = 0.18
            raw[i, 10] = 0.08
        for i in range(10, 20):
            raw[i, 5] = 0.55 if i < 15 else 0.15
            raw[i, 6] = 0.30 if i < 15 else 0.65
            raw[i, 9] = 0.15

        clean = isolate_and_smooth_weights(raw, edges, parents, smooth_iters=16, smooth_factor=0.55)
        metrics = validate_skin_weights(clean, edges, parents)
        self.assertEqual(metrics["bad_weights"], 0)
        self.assertEqual(metrics["distal_bleed_verts"], 0)
        self.assertEqual(metrics["over4"], 0)
        raw_norm = raw / np.sum(raw, axis=1, keepdims=True)
        self.assertLess(metrics["edge_l1_mean"], validate_skin_weights(raw_norm, edges, parents)["edge_l1_mean"])

        nrms = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n_verts, 1))
        col0 = compute_soft_tissue_color0(clean, nrms, edges, parents)
        self.assertEqual(col0.shape, (n_verts, 4))
        self.assertTrue(np.all(col0 >= 0.0) and np.all(col0 <= 1.0))
        np.testing.assert_allclose(col0[:, 3], 1.0, atol=1e-6)

    def test_cli_hygiene_and_loc_budgets(self) -> None:
        args = parse_args(["--input", "in.glb", "--output", "out.glb", "--target-tris", "30000"])
        self.assertEqual(args.target_tris, 30000)
        forbidden = "/" + "Users/"
        for fname in ("unirig_skin_cleaner.py", "unirig_skin_compare.py", "test_unirig_skin_cleaner.py"):
            text = (HERE / fname).read_text(encoding="utf-8")
            self.assertNotIn(forbidden, text, fname)
            self.assertLessEqual(len(text.splitlines()), 450, fname)


if __name__ == "__main__":
    unittest.main()
