#!/usr/bin/env python3
"""Plugin 2B: Heritage Maternal Hen AAA (1:1 PR #118 Silhouette + Multiscale BSDF + Ordered Pterylae).

Plugs into Plumb Groom Engine Core v2 via DomainRuleProvider with zero core edits.
Matches heritage_hen_reference_1798488886962.jpg: plump compact maternal silhouette, warm
chestnut-mahogany Multiscale Micro-Fiber BSDF body (zero mosaic!), ordered imbricated wing
coverts & neck cape via Poisson + k-NN adaptive scale, and compact upright rounded fan tail.
License: MIT / Apache-2.0.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

from groom_plugin_api import BaseMeshData, DomainRuleProvider, GroomPipeSpec, ShotSpec, TractPrimitive
from groom_spatial_cover import (
    build_adaptive_tracts,
    compute_knn_adaptive_scale,
    sample_poisson_disk_surface,
    transport_tangent_frames,
)
from plugins.avian_silhouette import build_bird_wing_proxy_cage, load_avian_glb_with_silhouette


def _smoothstep(a: float, b: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - a) / (b - a))) if abs(b - a) > 1e-8 else 0.0
    return t * t * (3.0 - 2.0 * t)


def _lerp3(a: tuple[float, float, float], b: tuple[float, float, float], t: float) -> tuple[float, float, float]:
    t = max(0.0, min(1.0, t))
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


class AvianHenTractsProvider(DomainRuleProvider):
    """Heritage maternal hen: PR #118 silhouette + Multiscale BSDF + ordered pterylae & fan tail."""

    def __init__(self, glb_path: Path | None = None) -> None:
        self.glb_path = glb_path

    def build_base_mesh(self) -> BaseMeshData:
        if self.glb_path is None:
            raise FileNotFoundError("Hen GLB path is required")
        return load_avian_glb_with_silhouette(self.glb_path, species="hen", wing_flap=0.0)

    def zone_mask(
        self, pos: tuple[float, float, float], nrm: tuple[float, float, float], uv: tuple[float, float], part: str
    ) -> tuple[int, float, float]:
        x, y, z = pos
        if part == "eye":
            return (10, 0.0, 2.0)    # Glossy amber eye
        if part == "comb" or part == "eyelid":
            return (12, 0.0, -2.0)   # Vascular bright-red small hen comb, wattles & eyelid
        if part == "beak":
            return (13, 0.0, -0.85)  # Smooth horn beak
        if part == "claw":
            return (14, 0.0, -0.65)  # Horn claws
        if part == "leg" or y < 0.098:
            return (11, 0.0, -1.25)  # Scaly straw-yellow hen legs
        if part == "tail" or z < -0.095:
            return (6, 0.0, 0.95)    # Tail base
        if part == "wing":
            return (4, 0.0, 0.98)    # Rounded flush hen wings
        if y > 0.255 and z > 0.010:
            return (0, 0.0, 0.94)    # Neck / cape
        if z > 0.005:
            return (1, 0.0, 1.00)    # Plump chestnut breast: 100% Multiscale Micro-Fiber BSDF!
        if y > 0.215:
            return (2, 0.0, 0.96)    # Back / cushion
        return (5, 0.0, 0.92)        # Fluffy warm-buff lower belly & vent

    def tangent_flow(
        self, pos: tuple[float, float, float], nrm: tuple[float, float, float], zone_id: int
    ) -> tuple[float, float, float]:
        raw = (pos[0] * 0.16, -0.76, -0.62) if zone_id in (0, 1, 5) else (pos[0] * 0.10, -0.34, -0.92)
        dot = raw[0] * nrm[0] + raw[1] * nrm[1] + raw[2] * nrm[2]
        tx, ty, tz = raw[0] - nrm[0] * dot, raw[1] - nrm[1] * dot, raw[2] - nrm[2] * dot
        l = math.sqrt(tx * tx + ty * ty + tz * tz)
        return (tx / l, ty / l, tz / l) if l > 1e-6 else (0.0, -0.7, -0.7)

    def palette(
        self, zone_id: int, pos: tuple[float, float, float], nrm: tuple[float, float, float], part: str
    ) -> tuple[float, float, float]:
        x, y, z = pos
        if part == "eye":
            return (0.28, 0.12, 0.02)
        if part == "beak":
            return (0.36, 0.26, 0.15)    # Short horn beak
        if part == "claw":
            return (0.26, 0.22, 0.16)
        if part == "comb" or part == "eyelid":
            return (0.64, 0.032, 0.028)  # Bright red small hen comb, wattles & eyelid
        if zone_id == 6:
            return (0.14, 0.055, 0.022)  # Warm mahogany tail base
        if zone_id == 11:
            return (0.48, 0.37, 0.17)    # Straw-yellow heritage hen legs
        if zone_id == 0:
            t = _smoothstep(0.24, 0.34, y)
            return _lerp3((0.20, 0.056, 0.015), (0.28, 0.088, 0.022), t)
        if zone_id == 4:
            return (0.19, 0.054, 0.015)
        if zone_id == 5:
            vent = _smoothstep(0.18, 0.10, y)
            return _lerp3((0.20, 0.064, 0.018), (0.28, 0.105, 0.032), vent)
        return (0.17, 0.048, 0.013)

    def tract_rows(self, mesh: BaseMeshData, spec: GroomPipeSpec) -> list[TractPrimitive]:
        """Generate soft rounded hen pterylae: wing coverts, neck cape, cushion & upright fan tail."""
        tracts: list[TractPrimitive] = []
        surf_pts = [
            (mesh.positions[i], mesh.normals[i])
            for i in range(len(mesh.positions))
            if mesh.part_tags[i] in ("body", "wing", "neck", "head") and mesh.positions[i][1] > 0.14
        ]

        def _snap(tx: float, ty: float, tz: float) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
            best_p, best_n, best_d = (tx, ty, tz), (0.0, 1.0, 0.0), 1e9
            for p, n in surf_pts[::3]:
                d = (p[0] - tx) ** 2 + (p[1] - ty) ** 2 + (p[2] - tz) ** 2
                if d < best_d:
                    best_d, best_p, best_n = d, p, n
            return best_p, best_n

        # Layer 0: Soft rounded flush wing coverts via Poisson + k-NN adaptive scale
        for side in (-1.0, 1.0):
            wing_cage = build_bird_wing_proxy_cage(
                side=side, open_factor=0.0, shoulder=(0.062, 0.232, 0.015), seg_u=10, seg_v=5
            )
            samps = sample_poisson_disk_surface(
                wing_cage.to_base_mesh("hen_wing"), r_min=0.018, max_samples=100, seed=53 if side > 0 else 89,
                tangent_flow_fn=lambda p, n, z, sd=side: (sd * 0.08, -0.24, -0.96),
            )
            compute_knn_adaptive_scale(samps, k=4, overlap_factor=1.30, length_ratio=1.95)
            transport_tangent_frames(samps, k=6, normal_smooth=0.60, tangent_smooth=0.65, iterations=2)

            def _hen_wing_tint(s):
                v = s.uv[1]
                return _lerp3((0.21, 0.064, 0.016), (0.13, 0.038, 0.011), v)

            tracts.extend(build_adaptive_tracts(
                samps, tint_fn=_hen_wing_tint,
                layer_fn=lambda s: int((1.0 - s.uv[1]) * 6),
                arch=0.10, flex=0.18, irid_strength=0.0,
            ))

        # Layer 10: Soft rounded warm-chestnut neck cape rings (NOT spiky rooster hackles!)
        for ring in range(5):
            rt = ring / 4.0
            y = 0.326 - rt * 0.066
            cz = 0.094 - rt * 0.020
            n_cols = 18 + ring * 2
            for col in range(n_cols):
                ang = (col / n_cols) * 2.0 * math.pi
                if ring < 2 and math.cos(ang) > 0.45:
                    continue
                tx = math.sin(ang) * (0.036 + rt * 0.022)
                tz = cz + math.cos(ang) * (0.036 + rt * 0.024)
                rp, bn = _snap(tx, y, tz)
                direction = (math.sin(ang) * 0.22, -0.84, math.cos(ang) * 0.20 - 0.32)
                tint = _lerp3((0.36, 0.125, 0.032), (0.25, 0.080, 0.022), rt)
                tracts.append(TractPrimitive(
                    layer_id=10 + ring,
                    root=(rp[0] + bn[0] * 0.002, rp[1] + bn[1] * 0.002, rp[2] + bn[2] * 0.002),
                    length=0.030 + rt * 0.012,
                    direction=direction,
                    width=0.016 + rt * 0.003,
                    body_nrm=bn,
                    arch=0.10,
                    tint=tint,
                    irid_strength=0.0,
                    flex=0.32,
                ))

        # Layer 20: Soft maternal cushion/rump coverts
        for row in range(4):
            rt = row / 3.0
            z = -0.048 - rt * 0.056
            y = 0.236 - rt * 0.012
            n_cols = 12
            for col in range(n_cols):
                u = (col / (n_cols - 1)) * 2.0 - 1.0
                rp, bn = _snap(u * (0.050 - rt * 0.010), y, z)
                direction = (u * 0.20, -0.35, -0.90)
                tint = _lerp3((0.28, 0.095, 0.028), (0.22, 0.072, 0.022), rt)
                tracts.append(TractPrimitive(
                    layer_id=20 + row,
                    root=(rp[0] + bn[0] * 0.002, rp[1] + bn[1] * 0.002, rp[2] + bn[2] * 0.002),
                    length=0.042 + rt * 0.010,
                    direction=direction,
                    width=0.020,
                    body_nrm=bn,
                    arch=0.14,
                    tint=tint,
                    irid_strength=0.0,
                    flex=0.35,
                ))

        # Layer 30: Compact Upright Rounded Hen Fan Tail (warm chestnut-mahogany + dark slate-brown tips, ZERO sickles!)
        for tier in range(2):
            n_plumes = 14 if tier == 0 else 10
            for k in range(n_plumes):
                u = (k / max(1, n_plumes - 1)) * 2.0 - 1.0
                side = -1.0 if u < 0.0 else 1.0
                x = u * 0.020
                y = 0.214 + tier * 0.010
                z = -0.098 - tier * 0.006
                pitch = 0.68 - abs(u) * 0.22 + tier * 0.12
                yaw = u * 0.22
                dx = math.sin(yaw) * math.cos(pitch)
                dy = math.sin(pitch)
                dz = -math.cos(yaw) * math.cos(pitch)
                bn = (side * 0.72, 0.48, -0.38)
                tint = (0.12, 0.042, 0.014) if tier == 0 else (0.048, 0.026, 0.016)
                tracts.append(TractPrimitive(
                    layer_id=30 + tier,
                    root=(x, y, z),
                    length=0.105 + tier * 0.024 - abs(u) * 0.018,
                    direction=(dx, dy, dz),
                    width=0.030,
                    body_nrm=bn,
                    arch=0.16 + tier * 0.06,
                    tint=tint,
                    irid_strength=0.0,
                    flex=0.35,
                ))

        return tracts

    @staticmethod
    def default_shots() -> Sequence[ShotSpec]:
        return (
            ShotSpec(
                name="hen_hero.png",
                cam_pos=(0.90, 0.24, 0.16),
                cam_target=(0.0, 0.20, -0.02),
                fov_deg=35.0,
                exposure=0.95,
            ),
        )
