"""Unit tests for species-agnostic UniRig skinning cleaner & canonical mapper (R3).

License: MIT / Apache-2.0.
"""

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from unirig_canonical_map import (
    build_plumb_rig_contract,
    compute_soft_tissue_color0,
    map_quadruped_canonical_bones,
    parse_mat_pipe_physical,
)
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

    def test_canonical_quadruped_auto_mapper(self) -> None:
        # 30-bone synthetic ungulate matching UniRig topology
        parents = [
            -1, 0, 1, 2,                          # 0..3 pelvis + 3 spine
            3, 4, 5,                              # 4..6 neck + cranium
            3, 7, 8, 9, 10,                       # 7..11 front_leg_l (5)
            3, 12, 13, 14, 15,                    # 12..16 front_leg_r (5)
            0, 17, 18,                            # 17..19 tail (3)
            0, 20, 21, 22, 23,                    # 20..24 back_leg_l (5)
            0, 25, 26, 27, 28,                    # 25..29 back_leg_r (5)
        ]
        heads = np.array([
            [-0.5, 0.0, 0.2], [-0.1, 0.0, 0.2], [0.2, 0.0, 0.2], [0.45, 0.0, 0.25],
            [0.5, 0.0, 0.35], [0.7, 0.0, 0.55], [0.9, 0.0, 0.45],
            [0.4, 0.2, 0.1], [0.4, 0.2, -0.1], [0.4, 0.2, -0.35], [0.4, 0.2, -0.6], [0.4, 0.2, -0.75],
            [0.4, -0.2, 0.1], [0.4, -0.2, -0.1], [0.4, -0.2, -0.35], [0.4, -0.2, -0.6], [0.4, -0.2, -0.75],
            [-0.7, 0.0, 0.25], [-0.8, 0.0, 0.05], [-0.85, 0.0, -0.2],
            [-0.5, 0.2, 0.1], [-0.5, 0.2, -0.1], [-0.5, 0.2, -0.35], [-0.5, 0.2, -0.6], [-0.5, 0.2, -0.75],
            [-0.5, -0.2, 0.1], [-0.5, -0.2, -0.1], [-0.5, -0.2, -0.35], [-0.5, -0.2, -0.6], [-0.5, -0.2, -0.75],
        ], dtype=np.float32)
        tails = heads + np.array([
            [0.0, 0.0, 0.1], [0.3, 0.0, 0.0], [0.25, 0.0, 0.05], [0.1, 0.0, 0.05],
            [0.2, 0.0, 0.2], [0.2, 0.0, -0.1], [0.15, 0.0, -0.15],
            *([[0.0, 0.0, -0.15]] * 10),
            [-0.1, 0.0, -0.2], [-0.05, 0.0, -0.25], [-0.05, 0.0, -0.25],
            *([[0.0, 0.0, -0.15]] * 10),
        ], dtype=np.float32)
        names, fwd = map_quadruped_canonical_bones(parents, heads, tails)
        self.assertGreater(fwd[0], 0.99)
        expected = {
            0: "root_pelvis", 1: "spine_01_lumbar", 2: "spine_02_thoracic", 3: "spine_03_withers",
            4: "neck_01_cervical_base", 5: "neck_02_cervical_mid", 6: "head_cranium",
            7: "front_leg_l_scapula", 8: "front_leg_l_humerus", 9: "front_leg_l_radius",
            10: "front_leg_l_metacarpus", 11: "front_leg_l_hoof",
            12: "front_leg_r_scapula", 13: "front_leg_r_humerus", 14: "front_leg_r_radius",
            15: "front_leg_r_metacarpus", 16: "front_leg_r_hoof",
            17: "tail_01_dock", 18: "tail_02_mid", 19: "tail_03_tip",
            20: "back_leg_l_femur", 21: "back_leg_l_tibia", 22: "back_leg_l_metatarsus",
            23: "back_leg_l_pastern", 24: "back_leg_l_hoof",
            25: "back_leg_r_femur", 26: "back_leg_r_tibia", 27: "back_leg_r_metatarsus",
            28: "back_leg_r_pastern", 29: "back_leg_r_hoof",
        }
        for idx, ename in expected.items():
            self.assertEqual(names[idx], ename)

        contract = build_plumb_rig_contract(names)
        self.assertEqual(contract["schema_version"], "plumb.rig_contract.v1")
        self.assertEqual(contract["nomenclature"], "anatomical_quadruped_v1")
        self.assertEqual(contract["color_0_channels"]["R"], "muscle_bulge")
        self.assertIn("front_leg_r_humerus", contract["joint_limits_deg"])
        self.assertIn("back_leg_l_metatarsus", contract["joint_limits_deg"])

        phys = parse_mat_pipe_physical(HERE.parent / "mat_pipe" / "catalog" / "fauna" / "ungulado_cavalo_completo.mat.pipe")
        self.assertAlmostEqual(float(phys["friction"]), 0.48, places=2)
        self.assertEqual(phys["acoustic"], "fur")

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
            raw[i, 1], raw[i, 2] = 0.62, (0.12 if i % 2 == 0 else 0.02)
            raw[i, 7], raw[i, 10] = 0.18, 0.08
        for i in range(10, 20):
            raw[i, 5], raw[i, 6], raw[i, 9] = (0.55 if i < 15 else 0.15), (0.30 if i < 15 else 0.65), 0.15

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

    def test_nan_inf_and_empty_edge_cases(self) -> None:
        parents = [-1, 0, 1]
        bad_w = np.array([[np.nan, np.inf, 0.5], [0.0, -np.inf, 0.0]], dtype=np.float32)
        edges = np.array([[0, 1], [-1, 0], [0, 99]], dtype=np.int32)
        # Raw validator must flag NaN/Inf rows in bad_sum
        raw_m = validate_skin_weights(bad_w, edges, parents)
        self.assertGreater(raw_m["bad_sum"], 0)
        # Cleaner must sanitize NaN/Inf and out-of-bounds edges cleanly
        clean = isolate_and_smooth_weights(bad_w, edges, parents, smooth_iters=2)
        self.assertTrue(np.all(np.isfinite(clean)))
        self.assertEqual(validate_skin_weights(clean, edges, parents)["bad_weights"], 0)
        # 0-bone and 0-vertex early guards
        z_bones = np.zeros((4, 0), dtype=np.float32)
        self.assertEqual(isolate_and_smooth_weights(z_bones, edges, []).shape, (4, 0))
        self.assertEqual(validate_skin_weights(z_bones, edges, [])["bad_weights"], 0)
        z_verts = np.zeros((0, 3), dtype=np.float32)
        self.assertEqual(isolate_and_smooth_weights(z_verts, edges, parents).shape, (0, 3))
        col0_nan = compute_soft_tissue_color0(bad_w, np.full((2, 3), np.nan, np.float32), edges, parents)
        self.assertTrue(np.all(np.isfinite(col0_nan)) and np.all((col0_nan >= 0.0) & (col0_nan <= 1.0)))

    def test_cli_hygiene_and_loc_budgets(self) -> None:
        args = parse_args(["--input", "in.glb", "--output", "out.glb", "--target-tris", "30000"])
        self.assertEqual(args.target_tris, 30000)
        forbidden = "/" + "Users/"
        for fname in (
            "unirig_skin_cleaner.py",
            "unirig_canonical_map.py",
            "unirig_skin_compare.py",
            "test_unirig_skin_cleaner.py",
        ):
            text = (HERE / fname).read_text(encoding="utf-8")
            self.assertNotIn(forbidden, text, fname)
            self.assertLessEqual(len(text.splitlines()), 450, fname)


if __name__ == "__main__":
    unittest.main()
