#!/usr/bin/env python3
"""Plugin 1: 3-Day Golden Chick Down (MODE_VOLUMETRIC_SHELLS, 32 Soft Alpha-Blended Shells).

Plugs into Plumb Groom Engine Core v2 via DomainRuleProvider with zero core edits.
Matches golden_chick_3day_final_1798488929538.jpg: round fluffy silhouette, tangent-combed
cottony down, warm golden-cream palette, glossy dark eyes, pinky-peach beak & legs.
License: MIT / Apache-2.0.
"""
from __future__ import annotations

import math
from typing import Sequence

from groom_plugin_api import BaseMeshData, DomainRuleProvider, ShotSpec


def _add_ellipsoid(
    mesh: BaseMeshData,
    center: tuple[float, float, float],
    radii: tuple[float, float, float],
    part: str,
    rings: int = 24,
    segs: int = 36,
    deform=None,
) -> None:
    base = len(mesh.positions)
    cx, cy, cz = center
    rx, ry, rz = radii
    for r in range(rings + 1):
        v = r / rings
        theta = v * math.pi
        st, ct = math.sin(theta), math.cos(theta)
        for s in range(segs + 1):
            u = s / segs
            phi = u * 2.0 * math.pi
            cp, sp = math.cos(phi), math.sin(phi)
            lx, ly, lz = st * cp * rx, ct * ry, st * sp * rz
            if deform is not None:
                lx, ly, lz = deform(lx, ly, lz, u, v)
            px, py, pz = cx + lx, cy + ly, cz + lz
            nx, ny, nz = (st * cp / max(rx, 1e-4)), (ct / max(ry, 1e-4)), (st * sp / max(rz, 1e-4))
            nl = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
            mesh.positions.append((px, py, pz))
            mesh.normals.append((nx / nl, ny / nl, nz / nl))
            mesh.uvs.append((u, v))
            mesh.part_tags.append(part)
    stride = segs + 1
    for r in range(rings):
        for s in range(segs):
            i0 = base + r * stride + s
            i1 = i0 + 1
            i2 = i0 + stride
            i3 = i2 + 1
            mesh.indices.extend((i0, i2, i1, i1, i2, i3))


def _add_capsule(
    mesh: BaseMeshData,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    r0: float,
    r1: float,
    part: str,
    segs: int = 10,
    steps: int = 6,
) -> None:
    dx, dy, dz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    dl = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-8
    ax, ay, az = dx / dl, dy / dl, dz / dl
    ux, uy, uz = (0.0, 1.0, 0.0) if abs(ay) < 0.9 else (1.0, 0.0, 0.0)
    # Orthogonal frame (rx, ry, rz) and (bx, by, bz)
    rx, ry, rz = uy * az - uz * ay, uz * ax - ux * az, ux * ay - uy * ax
    rl = math.sqrt(rx * rx + ry * ry + rz * rz) + 1e-8
    rx, ry, rz = rx / rl, ry / rl, rz / rl
    bx, by, bz = ay * rz - az * ry, az * rx - ax * rz, ax * ry - ay * rx

    base = len(mesh.positions)
    for st in range(steps + 1):
        t = st / steps
        rad = r0 * (1.0 - t) + r1 * t
        cx = p0[0] + dx * t
        cy = p0[1] + dy * t
        cz = p0[2] + dz * t
        for s in range(segs + 1):
            ang = (s / segs) * 2.0 * math.pi
            ca, sa = math.cos(ang), math.sin(ang)
            nx = rx * ca + bx * sa
            ny = ry * ca + by * sa
            nz = rz * ca + bz * sa
            mesh.positions.append((cx + nx * rad, cy + ny * rad, cz + nz * rad))
            mesh.normals.append((nx, ny, nz))
            mesh.uvs.append((s / segs, t))
            mesh.part_tags.append(part)
    stride = segs + 1
    for st in range(steps):
        for s in range(segs):
            i0 = base + st * stride + s
            mesh.indices.extend((i0, i0 + stride, i0 + 1, i0 + 1, i0 + stride, i0 + stride + 1))


class AvianChickDownProvider(DomainRuleProvider):
    """3-day golden chick: 32 tangent-combed soft volumetric shells + warm Dual Scattering."""

    def build_base_mesh(self) -> BaseMeshData:
        mesh = BaseMeshData()

        # 1. Plump round pear-shaped torso (slightly sloped up toward chest/neck, soft fluffy rump)
        def _body_def(lx: float, ly: float, lz: float, u: float, v: float) -> tuple[float, float, float]:
            # Slightly fuller chest (+Z forward), rounded soft rump (-Z back)
            z_norm = lz / 0.044
            chest_lift = 0.008 * max(0.0, z_norm)
            belly_drop = -0.004 * math.exp(-((z_norm - 0.1) ** 2) * 2.5) * max(0.0, -ly / 0.035)
            rump_taper = 1.0 - 0.12 * max(0.0, -z_norm) ** 2
            return (lx * rump_taper, ly + chest_lift + belly_drop, lz)

        _add_ellipsoid(mesh, (0.0, 0.058, -0.004), (0.033, 0.032, 0.044), "body", rings=10, segs=14, deform=_body_def)

        # 2. Puffy round chick head (sits snug on body, facing +Z)
        def _head_def(lx: float, ly: float, lz: float, u: float, v: float) -> tuple[float, float, float]:
            cheek = 1.0 + 0.08 * math.exp(-((ly + 0.004) / 0.012) ** 2)
            return (lx * cheek, ly, lz * (1.0 + 0.06 * max(0.0, lz / 0.025)))

        _add_ellipsoid(mesh, (0.0, 0.092, 0.024), (0.025, 0.025, 0.027), "head", rings=10, segs=14, deform=_head_def)

        # 3. Tucked fluffy wing buds (left & right)
        for sign in (-1.0, 1.0):
            _add_ellipsoid(mesh, (sign * 0.028, 0.062, -0.006), (0.012, 0.017, 0.025), "wing", rings=8, segs=10)

        # 5. Cute short closed pinky-peach beak (upper + lower mandible)
        _add_capsule(mesh, (0.0, 0.0935, 0.048), (0.0, 0.0915, 0.065), 0.0058, 0.0012, "beak", segs=10, steps=6)
        _add_capsule(mesh, (0.0, 0.0895, 0.048), (0.0, 0.0890, 0.062), 0.0044, 0.0010, "beak", segs=10, steps=5)

        # 6. Glossy round dark eyes (left & right) sitting proudly amidst soft surrounding down
        for sign in (-1.0, 1.0):
            _add_ellipsoid(mesh, (sign * 0.0205, 0.0975, 0.0415), (0.0048, 0.0050, 0.0050), "eye", rings=12, segs=16)

        # 7. Pinkish-peach legs & 4 toes per foot standing solidly on y=0
        for sign in (-1.0, 1.0):
            hip = (sign * 0.015, 0.036, -0.006)
            ankle = (sign * 0.016, 0.018, -0.010)
            foot = (sign * 0.016, 0.0032, -0.003)
            _add_capsule(mesh, hip, ankle, 0.0046, 0.0030, "leg", segs=10, steps=6)
            _add_capsule(mesh, ankle, foot, 0.0029, 0.0026, "leg", segs=10, steps=6)
            # 3 forward toes + 1 rear hallux
            for dx, dz, ln in ((0.0, 1.0, 0.022), (0.48 * sign, 0.88, 0.017), (-0.42 * sign, 0.90, 0.016), (0.0, -1.0, 0.009)):
                tip = (foot[0] + dx * ln, 0.0020, foot[2] + dz * ln)
                _add_capsule(mesh, foot, tip, 0.0022, 0.0010, "leg", segs=8, steps=5)

        return mesh

    def zone_mask(
        self, pos: tuple[float, float, float], nrm: tuple[float, float, float], uv: tuple[float, float], part: str
    ) -> tuple[int, float, float]:
        if part == "eye":
            return (10, 0.0, 2.0)   # Glossy dark cornea
        if part in ("beak", "leg"):
            return (11, 0.0, -1.0)  # Bare keratin/skin, zero shells
        if part == "head":
            # Soft feather taper right up to eyelid & beak rim (no boxy polygon cutout!)
            eye_d = min(
                math.sqrt((pos[0] - 0.0205) ** 2 + (pos[1] - 0.0975) ** 2 + (pos[2] - 0.0415) ** 2),
                math.sqrt((pos[0] + 0.0205) ** 2 + (pos[1] - 0.0975) ** 2 + (pos[2] - 0.0415) ** 2),
            )
            beak_d = math.sqrt(pos[0] ** 2 + (pos[1] - 0.092) ** 2 + (pos[2] - 0.052) ** 2)
            m = 0.25 + 0.75 * min(max(0.0, (eye_d - 0.004) / 0.010), max(0.0, (beak_d - 0.005) / 0.010), 1.0)
            return (0, 0.90 * m, 0.40 * m)
        if part == "wing":
            return (2, 1.0, 0.45)
        return (1, 1.0, 0.45)

    def tangent_flow(
        self, pos: tuple[float, float, float], nrm: tuple[float, float, float], zone_id: int
    ) -> tuple[float, float, float]:
        # Gently comb down backward (-Z) and slightly downward (-Y) along body contour
        if zone_id == 0:
            raw = (pos[0] * 0.35, -0.35, -0.88)
        else:
            raw = (pos[0] * 0.25, -0.42, -0.88)
        dot = raw[0] * nrm[0] + raw[1] * nrm[1] + raw[2] * nrm[2]
        tx, ty, tz = raw[0] - nrm[0] * dot, raw[1] - nrm[1] * dot, raw[2] - nrm[2] * dot
        l = math.sqrt(tx * tx + ty * ty + tz * tz)
        return (tx / l, ty / l, tz / l) if l > 1e-6 else (0.0, -0.4, -0.9)

    def palette(
        self, zone_id: int, pos: tuple[float, float, float], nrm: tuple[float, float, float], part: str
    ) -> tuple[float, float, float]:
        if part == "eye":
            return (0.005, 0.004, 0.003)  # Deep glossy black eye
        if part == "beak":
            return (0.62, 0.30, 0.22)     # Soft pinky-peach chick beak
        if part == "leg":
            return (0.58, 0.28, 0.20)     # Warm peach-pink chick legs
        # Golden-cream fluff matching golden_chick_3day_final_1798488929538.jpg:
        # Richer warm honey-gold on crown/back/wing top, softer creamy butter-yellow on chest/cheeks
        top_w = max(0.0, min(1.0, (nrm[1] * 0.5 + 0.5) * 0.8 + (0.2 if part in ("wing", "head") else 0.0)))
        cream = (0.64, 0.40, 0.14)
        honey = (0.50, 0.24, 0.06)
        return (
            cream[0] * (1.0 - top_w * 0.55) + honey[0] * (top_w * 0.55),
            cream[1] * (1.0 - top_w * 0.55) + honey[1] * (top_w * 0.55),
            cream[2] * (1.0 - top_w * 0.55) + honey[2] * (top_w * 0.55),
        )

    @staticmethod
    def default_shots() -> Sequence[ShotSpec]:
        return (
            ShotSpec(
                name="chick_hero.png",
                cam_pos=(-0.295, 0.130, 0.245),
                cam_target=(0.0, 0.058, 0.008),
                fov_deg=32.0,
                exposure=0.86,
            ),
            ShotSpec(
                name="core_v2_chick_macro_fluff.png",
                cam_pos=(-0.135, 0.095, 0.115),
                cam_target=(0.0, 0.070, 0.012),
                fov_deg=28.0,
                exposure=0.86,
            ),
        )
