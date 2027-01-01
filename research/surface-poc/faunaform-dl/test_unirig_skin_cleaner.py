"""Unit tests for species-agnostic UniRig skinning cleaner.

License: MIT / Apache-2.0.
"""

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from unirig_skin_cleaner import (
    build_bone_tree_distances,
    classify_bone_topology,
    geodesic_capsule_fallback_weights,
    isolate_and_smooth_weights,
    parse_args,
    validate_skin_weights,
)

HERE = Path(__file__).resolve().parent


def _quadruped_parents() -> list[int]:
    """Synthetic 14-bone quadruped tree (pelvis, spine, chest, neck/head, 4 legs)."""
    # 0=pelvis, 1=spine, 2=chest, 3=neck, 4=head,
    # 5=FL_upper, 6=FL_mid, 7=FL_hoof, 8=FR_upper, 9=FR_mid, 10=FR_hoof,
    # 11=HL_upper, 12=HL_mid, 13=tail
    return [-1, 0, 1, 2, 3, 2, 5, 6, 2, 8, 9, 0, 11, 0]


class TestUniRigSkinCleaner(unittest.TestCase):
    def test_bone_tree_distances_and_topology(self) -> None:
        parents = _quadruped_parents()
        dist = build_bone_tree_distances(parents)
        self.assertEqual(dist.shape, (14, 14))
        self.assertEqual(dist[0, 2], 2)
        self.assertEqual(dist[1, 7], 4)  # spine -> chest -> FL_upper -> FL_mid -> FL_hoof
        self.assertEqual(dist[7, 10], 6)  # FL_hoof <-> FR_hoof

        is_trunk, limb_depth, branch_id = classify_bone_topology(parents)
        # Pelvis (0), spine (1), chest (2) are trunk; limbs start at depth 1
        self.assertTrue(all(is_trunk[i] for i in (0, 1, 2)))
        self.assertFalse(any(is_trunk[i] for i in range(3, 14)))
        self.assertEqual(limb_depth[5], 1)
        self.assertEqual(limb_depth[6], 2)
        self.assertEqual(limb_depth[7], 3)
        self.assertNotEqual(branch_id[5], branch_id[8])  # FL != FR

    def test_geodesic_capsule_fallback_weights(self) -> None:
        verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float32)
        heads = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float32)
        tails = np.array([[0.5, 0.0, 0.0], [1.5, 0.0, 0.0], [2.5, 0.0, 0.0]], dtype=np.float32)
        w = geodesic_capsule_fallback_weights(verts, heads, tails)
        self.assertEqual(w.shape, (3, 3))
        np.testing.assert_allclose(np.sum(w, axis=1), 1.0, atol=1e-5)
        self.assertEqual(list(np.argmax(w, axis=1)), [0, 1, 2])

    def test_isolation_smoothing_and_top4_norm(self) -> None:
        parents = _quadruped_parents()
        # 20-vertex strip mesh: verts 0..9 on belly (spine=1) with noisy hoof bleed (7, 10)
        # verts 10..19 on FL leg (5, 6, 7) with noisy FR bleed (9, 10)
        n_verts = 20
        edges = np.array([[i, i + 1] for i in range(n_verts - 1)], dtype=np.int32)
        raw = np.zeros((n_verts, 14), dtype=np.float32)
        for i in range(10):
            raw[i, 1] = 0.62
            raw[i, 2] = 0.12 if i % 2 == 0 else 0.02
            raw[i, 7] = 0.18  # illegal distal FL hoof bleed on belly
            raw[i, 10] = 0.08  # illegal distal FR hoof bleed on belly
        for i in range(10, 20):
            raw[i, 5] = 0.55 if i < 15 else 0.15
            raw[i, 6] = 0.30 if i < 15 else 0.65
            raw[i, 9] = 0.15  # illegal cross-leg bleed from FR onto FL

        clean = isolate_and_smooth_weights(raw, edges, parents, smooth_iters=8, smooth_factor=0.5)
        metrics = validate_skin_weights(clean, edges, parents)
        self.assertEqual(metrics["bad_weights"], 0)
        self.assertEqual(metrics["distal_bleed_verts"], 0)
        self.assertEqual(metrics["over4"], 0)
        # Smoothing must strictly reduce edge L1 weight discontinuity
        raw_norm = raw / np.sum(raw, axis=1, keepdims=True)
        raw_metrics = validate_skin_weights(raw_norm, edges, parents)
        self.assertLess(metrics["edge_l1_mean"], raw_metrics["edge_l1_mean"])

    def test_cli_hygiene_and_loc_budget(self) -> None:
        args = parse_args(["--input", "in.glb", "--output", "out.glb", "--target-tris", "22000"])
        self.assertEqual(args.target_tris, 22000)
        src_path = HERE / "unirig_skin_cleaner.py"
        text = src_path.read_text(encoding="utf-8")
        self.assertNotIn("/Users/", text)
        self.assertLessEqual(len(text.splitlines()), 450)


if __name__ == "__main__":
    unittest.main()
