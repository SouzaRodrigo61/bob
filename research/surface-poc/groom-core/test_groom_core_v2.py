#!/usr/bin/env python3
"""Plumb Groom Core v2 (Onda 1) — Automated Verification Suite.

Covers:
  1. DeformerStack execution, non-commutative reordering, and `freeze` deterministic cache.
  2. Surface Poisson-Disk sampling + k-NN adaptive scale (`min_dist >= r_min`, 0 NaN, bounded overlap).
  3. Geodesic/curvature tangent frame transport continuity.
  4. Proxy-Cage Barycentric Surface Deform (length preservation & outward normal dot > 0.9).
  5. Validation of all 3 `.groom.pipe` recipes (< 1 KB each, valid 3-block declarative stack).

License: MIT / Apache-2.0.
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

CORE_DIR = Path(__file__).resolve().parent
PLUGINS_DIR = CORE_DIR / "plugins"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from groom_deformer_stack import (
    DeformerCache,
    DeformerOp,
    DeformerPipelineSpec,
    GeneratorBlock,
    VisualizerBlock,
    evaluate_deformer_stack,
)
from groom_plugin_api import (
    BaseMeshData,
    MODE_ORDERED_TRACTS,
    MODE_STRAND_CURVES,
    MODE_VOLUMETRIC_SHELLS,
    StrandPrimitive,
    TractPrimitive,
    parse_groom_pipe,
)
from groom_proxy_cage import (
    bind_tracts_to_proxy_cage,
    build_articulated_fan_proxy_cage,
    deform_strands_with_proxy,
    deform_tracts_with_proxy,
)
from groom_spatial_cover import (
    build_adaptive_tracts,
    compute_knn_adaptive_scale,
    sample_poisson_disk_surface,
    transport_tangent_frames,
)
from groom_strand_interp import (
    build_strand_codebook,
    extract_darboux_features,
    import_scalp_strands,
    interpolate_strands_physically_guided,
    reconstruct_from_darboux,
    reconstruct_strands_from_codebook,
)


def _make_sphere_mesh(radius: float = 0.25, rings: int = 18, segs: int = 28) -> BaseMeshData:
    mesh = BaseMeshData()
    for r in range(rings + 1):
        v = r / rings
        th = v * math.pi
        st, ct = math.sin(th), math.cos(th)
        for s in range(segs + 1):
            u = s / segs
            ph = u * 2.0 * math.pi
            nx, ny, nz = st * math.cos(ph), ct, st * math.sin(ph)
            mesh.positions.append((nx * radius, ny * radius + 0.30, nz * radius))
            mesh.normals.append((nx, ny, nz))
            mesh.uvs.append((u, v))
            mesh.part_tags.append("surface")
    stride = segs + 1
    for r in range(rings):
        for s in range(segs):
            i0 = r * stride + s
            mesh.indices.extend((i0, i0 + stride, i0 + 1, i0 + 1, i0 + stride, i0 + stride + 1))
    return mesh


def _make_test_strands(n: int = 36) -> list[StrandPrimitive]:
    strands: list[StrandPrimitive] = []
    for i in range(n):
        ang = (i / n) * 2.0 * math.pi
        x = math.cos(ang) * 0.08
        z = math.sin(ang) * 0.08
        p0 = (x, 0.38, z)
        p1 = (x * 1.10, 0.31, z * 1.10)
        p2 = (x * 1.18, 0.22, z * 1.18)
        p3 = (x * 1.22, 0.12, z * 1.22)
        strands.append(StrandPrimitive(
            p0=p0, r0=0.005, p1=p1, r1=0.0045, p2=p2, r2=0.0035, p3=p3, r3=0.0015,
            root_nrm=(math.cos(ang), 0.35, math.sin(ang)),
            flex=0.5, tint=(0.12, 0.06, 0.03), clump_phase=(i % 7) / 7.0,
        ))
    return strands


def _vdot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vdist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


class TestDeformerStack(unittest.TestCase):
    def test_full_8_operator_pipeline_and_reordering(self) -> None:
        base = _make_test_strands(32)
        ops_a = (
            DeformerOp("Guide", (("strength", 0.6), ("k", 3))),
            DeformerOp("Parting", (("axis", "x"), ("spread", 0.02))),
            DeformerOp("Clump", (("clump_strength", 0.7), ("clump_radius", 0.05))),
            DeformerOp("Noise", (("freq", 16.0), ("amp", 0.01))),
            DeformerOp("Curl", (("freq", 2.0), ("amp", 0.012))),
            DeformerOp("Children", (("count", 3), ("radius", 0.009))),
            DeformerOp("Trim", (("min_scale", 0.75), ("max_scale", 1.0), ("zone_axis", "y"))),
            DeformerOp("LocalDynamics", (("flex", 0.8), ("stiffness", 0.2), ("damping", 0.3))),
        )
        pipe_a = DeformerPipelineSpec(GeneratorBlock(), ops_a, VisualizerBlock(MODE_STRAND_CURVES, freeze=False))
        res_a = evaluate_deformer_stack(base, pipe_a)
        self.assertEqual(len(res_a.primitives), 32 * 3)
        self.assertEqual(len(res_a.applied_ops), 8)
        self.assertAlmostEqual(res_a.local_dynamics_params["flex"], 0.8, places=5)
        for s in res_a.primitives:
            for v in (*s.p0, *s.p1, *s.p2, *s.p3, s.r0, s.flex):
                self.assertTrue(math.isfinite(v), "NaN/Inf detected in DeformerStack output")

        # Reordering non-commutative ops (Clump -> Noise vs Noise -> Clump) must change output & hash
        ops_order1 = (
            DeformerOp("Clump", (("clump_strength", 0.8), ("clump_radius", 0.06))),
            DeformerOp("Noise", (("freq", 20.0), ("amp", 0.015))),
        )
        ops_order2 = (ops_order1[1], ops_order1[0])
        r1 = evaluate_deformer_stack(base, DeformerPipelineSpec(GeneratorBlock(), ops_order1, VisualizerBlock(MODE_STRAND_CURVES)))
        r2 = evaluate_deformer_stack(base, DeformerPipelineSpec(GeneratorBlock(), ops_order2, VisualizerBlock(MODE_STRAND_CURVES)))
        self.assertNotEqual(r1.cache_hash, r2.cache_hash)
        tip_diffs = sum(_vdist(a.p3, b.p3) for a, b in zip(r1.primitives, r2.primitives))
        self.assertGreater(tip_diffs, 1e-3, "Reordering Clump and Noise must produce distinct geometry")

    def test_freeze_cache_determinism(self) -> None:
        base = _make_test_strands(24)
        cache = DeformerCache()
        spec = DeformerPipelineSpec(
            GeneratorBlock("poisson_disk", 0.012, 1.0, 42),
            (
                DeformerOp("Clump", (("clump_strength", 0.65), ("clump_radius", 0.05))),
                DeformerOp("Curl", (("freq", 2.2), ("amp", 0.01))),
            ),
            VisualizerBlock(MODE_STRAND_CURVES, freeze=True),
        )
        r1 = evaluate_deformer_stack(base, spec, cache=cache)
        r2 = evaluate_deformer_stack(base, spec, cache=cache)
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)
        self.assertEqual(r1.cache_hash, r2.cache_hash)
        self.assertEqual(cache.hits, 1)
        self.assertEqual(cache.misses, 1)
        for a, b in zip(r1.primitives, r2.primitives):
            self.assertEqual(a.p3, b.p3)


class TestSpatialCover(unittest.TestCase):
    def test_poisson_disk_min_dist_and_knn_adaptive_scale(self) -> None:
        mesh = _make_sphere_mesh(radius=0.22, rings=16, segs=24)
        r_min = 0.032
        samples = sample_poisson_disk_surface(mesh, r_min=r_min, max_samples=400, seed=101)
        self.assertGreater(len(samples), 80)

        # Strict Poisson-Disk invariant: every pair separated by >= r_min
        min_pair = float("inf")
        for i in range(len(samples)):
            for j in range(i + 1, len(samples)):
                d = _vdist(samples[i].pos, samples[j].pos)
                if d < min_pair:
                    min_pair = d
        self.assertGreaterEqual(min_pair, r_min - 1e-6)

        # Adaptive k-NN scale invariants: 0 NaN, bounded width, no explosive overlap
        compute_knn_adaptive_scale(samples, k=4, overlap_factor=1.25, length_ratio=2.4, max_scale_ratio=2.2)
        for s in samples:
            self.assertTrue(math.isfinite(s.nn_dist) and s.nn_dist > 0.0)
            self.assertTrue(math.isfinite(s.adaptive_width) and s.adaptive_width > 0.0)
            self.assertTrue(math.isfinite(s.adaptive_length) and s.adaptive_length > 0.0)
            self.assertGreaterEqual(s.adaptive_width, s.nn_dist * 1.15 - 1e-6)
            self.assertLessEqual(s.adaptive_width, r_min * 2.2 * 1.35 + 1e-6)

        # Geodesic frame transport: unit orthonormal (T, B, N) and smooth neighbor alignment
        transport_tangent_frames(samples, k=6, normal_smooth=0.5, tangent_smooth=0.6, iterations=2)
        for s in samples:
            self.assertAlmostEqual(_vdot(s.normal, s.normal), 1.0, places=4)
            self.assertAlmostEqual(_vdot(s.tangent, s.tangent), 1.0, places=4)
            self.assertLess(abs(_vdot(s.normal, s.tangent)), 1e-4)


class TestProxyCageSurfaceDeform(unittest.TestCase):
    def test_wing_fold_to_open_preserves_length_and_outward_normal(self) -> None:
        rest_cage = build_articulated_fan_proxy_cage(open_factor=1.0, seg_u=14, seg_v=8)
        base_mesh = rest_cage.to_base_mesh("proxy_fan")
        samples = sample_poisson_disk_surface(base_mesh, r_min=0.028, max_samples=160, seed=7)
        compute_knn_adaptive_scale(samples, k=4, overlap_factor=1.24, length_ratio=2.3)
        transport_tangent_frames(samples, k=6)
        rest_tracts = build_adaptive_tracts(samples)
        self.assertGreater(len(rest_tracts), 40)

        anchors = bind_tracts_to_proxy_cage(rest_tracts, rest_cage)
        self.assertEqual(len(anchors), len(rest_tracts))
        for a in anchors:
            self.assertAlmostEqual(sum(a.bary), 1.0, places=5)
            self.assertTrue(all(w >= -1e-6 for w in a.bary))

        for open_f in (0.0, 0.5, 1.0):
            deformed_cage = build_articulated_fan_proxy_cage(open_factor=open_f, seg_u=14, seg_v=8)
            def_tracts = deform_tracts_with_proxy(rest_tracts, anchors, deformed_cage)
            self.assertEqual(len(def_tracts), len(rest_tracts))
            for orig, df, anc in zip(rest_tracts, def_tracts, anchors):
                # Length strictly preserved
                self.assertAlmostEqual(df.length, orig.length, places=6)
                # Outward proxy normal alignment: dot(N_feather, N_proxy) > 0.9
                i0, i1, i2 = anc.tri_verts
                b0, b1, b2 = anc.bary
                n0, n1, n2 = deformed_cage.normals[i0], deformed_cage.normals[i1], deformed_cage.normals[i2]
                nx = b0 * n0[0] + b1 * n1[0] + b2 * n2[0]
                ny = b0 * n0[1] + b1 * n1[1] + b2 * n2[1]
                nz = b0 * n0[2] + b1 * n1[2] + b2 * n2[2]
                nl = math.sqrt(nx * nx + ny * ny + nz * nz)
                n_proxy = (nx / nl, ny / nl, nz / nl)
                self.assertGreater(_vdot(df.body_nrm, n_proxy), 0.99)
                # No inward penetration: root sits strictly on or above proxy surface along N_proxy
                p0, p1, p2 = deformed_cage.positions[i0], deformed_cage.positions[i1], deformed_cage.positions[i2]
                base_p = (b0 * p0[0] + b1 * p1[0] + b2 * p2[0], b0 * p0[1] + b1 * p1[1] + b2 * p2[1], b0 * p0[2] + b1 * p1[2] + b2 * p2[2])
                signed_h = _vdot((df.root[0] - base_p[0], df.root[1] - base_p[1], df.root[2] - base_p[2]), n_proxy)
                self.assertGreaterEqual(signed_h, 0.0)

        # Verify strand deformation path as well
        strands = _make_test_strands(10)
        folded_cage = build_articulated_fan_proxy_cage(open_factor=0.0, seg_u=14, seg_v=8)
        def_strands = deform_strands_with_proxy(strands, rest_cage, folded_cage)
        self.assertEqual(len(def_strands), len(strands))


class TestGroomPipeRecipes(unittest.TestCase):
    def test_all_recipes_under_1kb_with_deformer_stack(self) -> None:
        expected = {
            "chick_shells.groom.pipe": (MODE_VOLUMETRIC_SHELLS, 4),
            "rooster_tracts.groom.pipe": (MODE_ORDERED_TRACTS, 5),
            "hen_tracts.groom.pipe": (MODE_ORDERED_TRACTS, 5),
            "bioform_hair.groom.pipe": (MODE_STRAND_CURVES, 8),
        }
        for fname, (exp_mode, min_ops) in expected.items():
            p = PLUGINS_DIR / fname
            self.assertTrue(p.is_file(), f"Missing recipe {fname}")
            size_b = p.stat().st_size
            self.assertLess(size_b, 1024, f"{fname} exceeds 1 KB budget ({size_b} bytes)")
            spec = parse_groom_pipe(p)
            self.assertEqual(spec.mode, exp_mode)
            self.assertIsNotNone(spec.deformer_pipeline)
            pipe = spec.deformer_pipeline
            self.assertGreaterEqual(len(pipe.deformers), min_ops)
            self.assertTrue(pipe.visualizer.freeze)
            self.assertEqual(pipe.visualizer.mode, exp_mode)


class TestPhysicallyGuidedStrandsAndCodebook(unittest.TestCase):
    def test_darboux_roundtrip_and_physically_guided_interpolation(self) -> None:
        guides = _make_test_strands(24)
        # Exact Darboux roundtrip preserves arc-length and control points
        for g in guides[:6]:
            feats = extract_darboux_features(g)
            rec = reconstruct_from_darboux(g.p0, g.root_nrm, feats)
            orig_len = _vdist(g.p0, g.p1) + _vdist(g.p1, g.p2) + _vdist(g.p2, g.p3)
            rec_len = _vdist(rec.p0, rec.p1) + _vdist(rec.p1, rec.p2) + _vdist(rec.p2, rec.p3)
            self.assertAlmostEqual(orig_len, rec_len, places=5)
            self.assertLess(_vdist(g.p3, rec.p3), 1e-4)

        # Physically guided interpolation preserves arc-length across curved guides (no straight collapse)
        child_roots = [(math.cos(i * 0.21) * 0.08, 0.38, math.sin(i * 0.21) * 0.08) for i in range(60)]
        child_nrms = [(math.cos(i * 0.21), 0.35, math.sin(i * 0.21)) for i in range(60)]
        interp = interpolate_strands_physically_guided(guides, child_roots, child_nrms, k=3, micro_var=0.0)
        self.assertEqual(len(interp), 60)
        ref_len = _vdist(guides[0].p0, guides[0].p1) + _vdist(guides[0].p1, guides[0].p2) + _vdist(guides[0].p2, guides[0].p3)
        for s in interp:
            s_len = _vdist(s.p0, s.p1) + _vdist(s.p1, s.p2) + _vdist(s.p2, s.p3)
            self.assertGreater(s_len, ref_len * 0.90)
            self.assertLess(s_len, ref_len * 1.10)
            for v in (*s.p0, *s.p1, *s.p2, *s.p3, s.r0, s.r3):
                self.assertTrue(math.isfinite(v))

    def test_cghair_codebook_compression_and_reconstruction(self) -> None:
        guides = _make_test_strands(32)
        roots = [(math.cos(i * 0.05) * 0.08, 0.38, math.sin(i * 0.05) * 0.08) for i in range(320)]
        nrms = [(math.cos(i * 0.05), 0.35, math.sin(i * 0.05)) for i in range(320)]
        strands = interpolate_strands_physically_guided(guides, roots, nrms, k=3, micro_var=0.06)
        cb = build_strand_codebook(strands, n_clusters=16, max_iters=8, seed=42)
        self.assertGreater(cb.compression_ratio, 6.0)
        self.assertLess(cb.compressed_bytes, cb.raw_bytes)
        recon = reconstruct_strands_from_codebook(cb)
        self.assertEqual(len(recon), len(strands))
        mean_err = sum(_vdist(a.p3, b.p3) for a, b in zip(strands, recon)) / len(strands)
        self.assertLess(mean_err, 0.035)

    def test_import_scalp_strands_safe_hair_and_perm_formats(self) -> None:
        # Synthetic SAFE-Hair (Apache-2.0) 8-point polylines + Perm (MIT) 5-point curves
        safe_payload = {
            "format": "safe_hair",
            "strands": [
                [(0.04, 0.40 - t * 0.03, 0.02 + math.sin(t * 0.4) * 0.015) for t in range(8)]
                for _ in range(12)
            ],
            "scalp_normals": [(0.4, 0.85, 0.2) for _ in range(12)],
        }
        perm_payload = {
            "format": "perm",
            "curves": [
                [(-0.04, 0.39 - t * 0.04, -0.02 + math.cos(t * 0.5) * 0.012) for t in range(5)]
                for _ in range(10)
            ],
        }
        s_safe = import_scalp_strands(safe_payload)
        s_perm = import_scalp_strands(perm_payload)
        self.assertEqual(len(s_safe), 12)
        self.assertEqual(len(s_perm), 10)
        for s in s_safe + s_perm:
            self.assertGreater(s.r0, s.r3)
            self.assertAlmostEqual(_vdot(s.root_nrm, s.root_nrm), 1.0, places=4)
            for v in (*s.p0, *s.p1, *s.p2, *s.p3):
                self.assertTrue(math.isfinite(v))


if __name__ == "__main__":
    unittest.main(verbosity=2)
