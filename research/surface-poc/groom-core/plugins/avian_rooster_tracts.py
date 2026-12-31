#!/usr/bin/env python3
"""Plugin 2: Heritage Rooster AAA (1:1 Silhouette + Multiscale BSDF + Ordered Pterylae + Wing Proxy-Cage).

Plugs into Plumb Groom Engine Core v2 via DomainRuleProvider with zero core edits.
- 1:1 Silhouette from PR #117 (barrel chest, deep belly, plump thighs, sturdy scaly straw legs,
  stout closed beak, vascular comb/wattles, amber eye + eyelid).
- Breast / chest / belly / upper back: 100% continuous Multiscale Micro-Fiber BSDF coat (zero mosaic!).
- Wing (bound to articulated Proxy-Cage for Idle 0% & Jump Flap 100%), neck hackles, saddle, and
  arching emerald-petrol iridescent tail sickles via Poisson + k-NN adaptive ordered pterylae.
License: MIT / Apache-2.0.
"""
from __future__ import annotations

import math
import struct
import zipfile
from pathlib import Path
from typing import Sequence

from groom_plugin_api import BaseMeshData, DomainRuleProvider, GroomPipeSpec, ShotSpec, TractPrimitive
from groom_proxy_cage import bind_tracts_to_proxy_cage, deform_tracts_with_proxy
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


class AvianRoosterTractsProvider(DomainRuleProvider):
    """Heritage rooster AAA: 1:1 silhouette, Multiscale BSDF chest, Proxy-Cage wing & iridescent tail."""

    def __init__(
        self,
        glb_path: Path | None = None,
        mlp_npz_path: Path | None = None,
        wing_flap: float = 0.0,
    ) -> None:
        self.glb_path = glb_path
        self.mlp_npz_path = mlp_npz_path
        self.wing_flap = max(0.0, min(1.0, wing_flap))

    def build_base_mesh(self) -> BaseMeshData:
        if self.glb_path is None:
            raise FileNotFoundError("Rooster GLB path is required")
        return load_avian_glb_with_silhouette(self.glb_path, species="rooster", wing_flap=self.wing_flap)

    def zone_mask(
        self, pos: tuple[float, float, float], nrm: tuple[float, float, float], uv: tuple[float, float], part: str
    ) -> tuple[int, float, float]:
        x, y, z = pos
        if part == "eye":
            return (10, 0.0, 2.0)    # Glossy amber eye
        if part == "comb" or part == "eyelid":
            return (12, 0.0, -2.0)   # Vascular scarlet comb, wattles & eyelid skin
        if part == "beak":
            return (13, 0.0, -0.85)  # Smooth horn beak
        if part == "claw":
            return (14, 0.0, -0.65)  # Keratin claws
        if part == "leg" or y < 0.115:
            return (11, 0.0, -1.25)  # Scaly straw-beige podotheca legs
        if part == "tail" or z < -0.100:
            return (6, 0.0, 0.95)    # Tail base
        if part == "wing":
            return (4, 0.0, 0.95)    # Wing coverts
        if y > 0.295 and z > 0.010:
            return (0, 0.0, 0.92)    # Neck hackle collar
        if z > 0.005:
            return (1, 0.0, 1.00)    # Barrel chest/breast: 100% Multiscale Micro-Fiber BSDF!
        if y > 0.245:
            return (2, 0.0, 0.95)    # Back / saddle
        return (5, 0.0, 0.92)        # Full rounded belly & plump thigh

    def tangent_flow(
        self, pos: tuple[float, float, float], nrm: tuple[float, float, float], zone_id: int
    ) -> tuple[float, float, float]:
        raw = (pos[0] * 0.18, -0.78, -0.60) if zone_id in (0, 1, 5) else (pos[0] * 0.12, -0.35, -0.92)
        dot = raw[0] * nrm[0] + raw[1] * nrm[1] + raw[2] * nrm[2]
        tx, ty, tz = raw[0] - nrm[0] * dot, raw[1] - nrm[1] * dot, raw[2] - nrm[2] * dot
        l = math.sqrt(tx * tx + ty * ty + tz * tz)
        return (tx / l, ty / l, tz / l) if l > 1e-6 else (0.0, -0.7, -0.7)

    def palette(
        self, zone_id: int, pos: tuple[float, float, float], nrm: tuple[float, float, float], part: str
    ) -> tuple[float, float, float]:
        x, y, z = pos
        if part == "eye":
            return (0.28, 0.11, 0.015)    # Bright amber-orange rooster eye
        if part == "beak":
            return (0.34, 0.25, 0.14)     # Horn beak
        if part == "claw":
            return (0.24, 0.20, 0.14)     # Dark horn claws
        if part == "comb" or part == "eyelid":
            return (0.64, 0.020, 0.016)   # Vibrant vascular scarlet comb, wattles & eyelid
        if zone_id == 6:
            return (0.006, 0.018, 0.016)  # Velvet emerald-petrol tail base
        if zone_id == 11:
            return (0.46, 0.34, 0.15)     # Straw-beige scaly rooster legs
        if zone_id == 0:
            t = _smoothstep(0.26, 0.38, y)
            return _lerp3((0.40, 0.11, 0.012), (0.50, 0.16, 0.016), t)
        if zone_id == 4:
            bar_w = _smoothstep(-0.085, -0.055, z) * _smoothstep(0.010, -0.025, z) * _smoothstep(0.255, 0.210, y)
            return _lerp3((0.20, 0.034, 0.008), (0.012, 0.046, 0.072), bar_w)
        if zone_id == 2:
            s_w = _smoothstep(0.02, -0.085, z)
            return _lerp3((0.22, 0.038, 0.010), (0.42, 0.12, 0.014), s_w)
        # Barrel chest & deep belly: rich black-charcoal contour coat with subtle warm copper hackle collar
        collar = _smoothstep(0.24, 0.315, y) * _smoothstep(0.01, 0.12, z)
        belly = _smoothstep(0.20, 0.12, y)
        base = _lerp3((0.024, 0.022, 0.021), (0.012, 0.010, 0.009), belly)
        return _lerp3(base, (0.28, 0.075, 0.014), collar * 0.65)

    def tract_rows(self, mesh: BaseMeshData, spec: GroomPipeSpec) -> list[TractPrimitive]:
        """Generate ordered pterylae via Poisson+k-NN & Proxy-Cage wings (ZERO chest cards!)."""
        tracts: list[TractPrimitive] = []
        surf_pts = [
            (mesh.positions[i], mesh.normals[i])
            for i in range(len(mesh.positions))
            if mesh.part_tags[i] in ("body", "wing", "neck", "head") and mesh.positions[i][1] > 0.16
        ]

        def _snap(tx: float, ty: float, tz: float) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
            best_p, best_n, best_d = (tx, ty, tz), (0.0, 1.0, 0.0), 1e9
            for p, n in surf_pts[::3]:
                d = (p[0] - tx) ** 2 + (p[1] - ty) ** 2 + (p[2] - tz) ** 2
                if d < best_d:
                    best_d, best_p, best_n = d, p, n
            return best_p, best_n

        # Layer 0: Articulated Wing Proxy-Cage (Idle 0% <-> Jump Flap 100%, Poisson + k-NN adaptive scale!)
        for side in (-1.0, 1.0):
            rest_cage = build_bird_wing_proxy_cage(side=side, open_factor=1.0)
            target_cage = build_bird_wing_proxy_cage(side=side, open_factor=self.wing_flap)
            rest_mesh = rest_cage.to_base_mesh("wing_proxy")
            samps = sample_poisson_disk_surface(
                rest_mesh, r_min=0.019, max_samples=150, seed=41 if side > 0 else 73,
                tangent_flow_fn=lambda p, n, z, sd=side: (sd * 0.22, -0.18, -0.94),
            )
            compute_knn_adaptive_scale(samps, k=4, overlap_factor=1.34, length_ratio=2.85)
            transport_tangent_frames(samps, k=6, normal_smooth=0.55, tangent_smooth=0.65, iterations=2)

            def _wing_tint(s):
                u, v = s.uv
                if v < 0.36:
                    return (0.21, 0.036, 0.008)      # Deep burnished mahogany wing bow
                if v < 0.64:
                    return (0.012, 0.048, 0.078)     # Iridescent petrol-blue wing bar
                return (0.30, 0.095, 0.018)          # Warm russet-cinnamon wing bay primaries

            wing_tracts = build_adaptive_tracts(
                samps, tint_fn=_wing_tint,
                layer_fn=lambda s: int((1.0 - s.uv[1]) * 8),
                arch=0.14, flex=0.22, irid_strength=0.18,
            )
            for tr, s in zip(wing_tracts, samps):
                if 0.36 <= s.uv[1] < 0.64:
                    tr.irid_strength = 0.34
                else:
                    tr.irid_strength = 0.03
            anchors = bind_tracts_to_proxy_cage(wing_tracts, rest_cage)
            deformed_wing = deform_tracts_with_proxy(wing_tracts, anchors, target_cage)
            tracts.extend(deformed_wing)

        # Layer 10: Dense Cascading Golden-Copper Neck Hackles (draping flush over dark chest!)
        for ring in range(7):
            rt = ring / 6.0
            y = 0.372 - rt * 0.086
            cz = 0.096 - rt * 0.022
            n_cols = 24 + ring * 2
            for col in range(n_cols):
                ang = (col / n_cols) * 2.0 * math.pi
                if ring < 2 and math.cos(ang) > 0.45:
                    continue
                tx = math.sin(ang) * (0.040 + rt * 0.024)
                tz = cz + math.cos(ang) * (0.040 + rt * 0.026)
                rp, bn = _snap(tx, y, tz)
                direction = (math.sin(ang) * 0.14, -0.92, math.cos(ang) * 0.10 - 0.28)
                tint = _lerp3((0.46, 0.15, 0.014), (0.30, 0.08, 0.008), rt * 0.65)
                tracts.append(TractPrimitive(
                    layer_id=10 + ring,
                    root=(rp[0] + bn[0] * 0.001, rp[1] + bn[1] * 0.001, rp[2] + bn[2] * 0.001),
                    length=0.040 + rt * 0.020,
                    direction=direction,
                    width=0.011 + rt * 0.002,
                    body_nrm=bn,
                    arch=0.10,
                    tint=tint,
                    irid_strength=0.02,
                    flex=0.48,
                ))

        # Layer 20: Fiery Amber-Copper Rump & Saddle Plumes cascading over tail base
        for row in range(6):
            rt = row / 5.0
            z = -0.042 - rt * 0.072
            y = 0.258 - rt * 0.018
            n_cols = 16
            for col in range(n_cols):
                u = (col / (n_cols - 1)) * 2.0 - 1.0
                rp, bn = _snap(u * (0.056 - rt * 0.010), y, z)
                direction = (u * 0.28, -0.58 - rt * 0.14, -0.74)
                tint = _lerp3((0.46, 0.13, 0.014), (0.30, 0.070, 0.010), abs(u) * 0.45)
                tracts.append(TractPrimitive(
                    layer_id=20 + row,
                    root=(rp[0] + bn[0] * 0.002, rp[1] + bn[1] * 0.002, rp[2] + bn[2] * 0.002),
                    length=0.062 + rt * 0.026,
                    direction=direction,
                    width=0.016,
                    body_nrm=bn,
                    arch=0.22,
                    tint=tint,
                    irid_strength=0.04,
                    flex=0.70,
                ))

        # Layer 30: Luxurious Arching Velvet-Black Tail Sickles with Subtle Emerald-Petrol Wave Iridescence!
        for tier in range(3):
            n_plumes = 18 if tier == 0 else (16 if tier == 1 else 12)
            for k in range(n_plumes):
                u = (k / max(1, n_plumes - 1)) * 2.0 - 1.0
                side = -1.0 if u < 0.0 else 1.0
                x = u * 0.020
                y = 0.240 + tier * 0.012
                z = -0.112 - tier * 0.006
                pitch = 0.50 + tier * 0.18 - abs(u) * 0.18
                yaw = u * 0.30
                dx = math.sin(yaw) * math.cos(pitch)
                dy = math.sin(pitch)
                dz = -math.cos(yaw) * math.cos(pitch)
                bn = (side * 0.78, 0.42, -0.35)
                tint = (0.004, 0.012, 0.010) if tier >= 1 else (0.005, 0.009, 0.008)
                tracts.append(TractPrimitive(
                    layer_id=30 + tier,
                    root=(x, y, z),
                    length=0.145 + tier * 0.048 - abs(u) * 0.020,
                    direction=(dx, dy, dz),
                    width=0.026 + tier * 0.004,
                    body_nrm=bn,
                    arch=1.18 + tier * 0.34,
                    tint=tint,
                    irid_strength=0.16 + tier * 0.05,
                    flex=0.75,
                ))

        return tracts

    def optional_mlp_weights(self) -> bytes | None:
        if self.mlp_npz_path is None or not self.mlp_npz_path.is_file():
            return None
        order = ("W0.npy", "b0.npy", "W1.npy", "b1.npy", "W2.npy", "b2.npy", "W3.npy", "b3.npy")
        raw = bytearray()
        with zipfile.ZipFile(self.mlp_npz_path, "r") as zf:
            for name in order:
                if name in zf.namelist():
                    blob = zf.read(name)
                    hlen = struct.unpack("<H", blob[8:10])[0]
                    raw += blob[10 + hlen :]
        return bytes(raw[: 256 * 1024])

    @staticmethod
    def default_shots() -> Sequence[ShotSpec]:
        return (
            ShotSpec(
                name="rooster_hero.png",
                cam_pos=(-1.12, 0.28, 0.14),
                cam_target=(0.0, 0.23, -0.05),
                fov_deg=36.0,
                exposure=0.92,
            ),
            ShotSpec(
                name="rooster_wing_shot.png",
                cam_pos=(-0.94, 0.56, 0.90),
                cam_target=(0.0, 0.28, -0.02),
                fov_deg=42.0,
                exposure=0.92,
            ),
        )
