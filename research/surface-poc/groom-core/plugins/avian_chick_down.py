#!/usr/bin/env python3
"""Plugin 1: 3-Day Golden Chick Down (MODE_VOLUMETRIC_SHELLS, 32 Sharp Shells + Silhouette Fins).

Plugs into Plumb Groom Engine Core v2 via DomainRuleProvider with zero core edits.
Matches golden_chick_3day_final_1798488929538.jpg: round fluffy silhouette, tactile cottony
3D micro-fibers + backlit silhouette fins, warm golden-cream palette, glossy dark eyes framed
by soft eyelids, closed pinkish-cream beak with cere, and articulated 4-toed legs with claws.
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
    rings: int = 16,
    segs: int = 24,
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
    steps: int = 5,
    bulge: float = 0.0,
) -> None:
    dx, dy, dz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    dl = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-8
    ax, ay, az = dx / dl, dy / dl, dz / dl
    ux, uy, uz = (0.0, 1.0, 0.0) if abs(ay) < 0.9 else (1.0, 0.0, 0.0)
    rx, ry, rz = uy * az - uz * ay, uz * ax - ux * az, ux * ay - uy * ax
    rl = math.sqrt(rx * rx + ry * ry + rz * rz) + 1e-8
    rx, ry, rz = rx / rl, ry / rl, rz / rl
    bx, by, bz = ay * rz - az * ry, az * rx - ax * rz, ax * ry - ay * rx

    base = len(mesh.positions)
    for st in range(steps + 1):
        t = st / steps
        rad = (r0 * (1.0 - t) + r1 * t) * (1.0 + bulge * math.sin(t * math.pi))
        cx, cy, cz = p0[0] + dx * t, p0[1] + dy * t, p0[2] + dz * t
        for s in range(segs + 1):
            ang = (s / segs) * 2.0 * math.pi
            ca, sa = math.cos(ang), math.sin(ang)
            nx, ny, nz = rx * ca + bx * sa, ry * ca + by * sa, rz * ca + bz * sa
            mesh.positions.append((cx + nx * rad, cy + ny * rad, cz + nz * rad))
            mesh.normals.append((nx, ny, nz))
            mesh.uvs.append((s / segs, t))
            mesh.part_tags.append(part)
    stride = segs + 1
    for st in range(steps):
        for s in range(segs):
            i0 = base + st * stride + s
            mesh.indices.extend((i0, i0 + stride, i0 + 1, i0 + 1, i0 + stride, i0 + stride + 1))


def _add_eyelid_ring(
    mesh: BaseMeshData,
    center: tuple[float, float, float],
    side: float,
    major_r: float = 0.0046,
    minor_r: float = 0.0014,
    seg_u: int = 16,
    seg_v: int = 8,
) -> None:
    """Soft fleshy torus eyelid collar framing the glossy dark eye."""
    base = len(mesh.positions)
    cx, cy, cz = center
    # Normal points slightly outward & forward to match cheek contour
    nx_a, ny_a, nz_a = side * 0.88, 0.12, 0.46
    nl = math.sqrt(nx_a * nx_a + ny_a * ny_a + nz_a * nz_a)
    ax, ay, az = nx_a / nl, ny_a / nl, nz_a / nl
    # Tangent basis around eye axis
    tx, ty, tz = -az, 0.0, ax
    tl = math.sqrt(tx * tx + tz * tz) + 1e-8
    tx, tz = tx / tl, tz / tl
    bx, by, bz = ay * tz - az * ty, az * tx - ax * tz, ax * ty - ay * tx
    for i in range(seg_u + 1):
        u = (i / seg_u) * 2.0 * math.pi
        cu, su = math.cos(u), math.sin(u)
        rx, ry, rz = tx * cu + bx * su, ty * cu + by * su, tz * cu + bz * su
        for j in range(seg_v + 1):
            v = (j / seg_v) * 2.0 * math.pi
            cv, sv = math.cos(v), math.sin(v)
            nx = rx * cv + ax * sv
            ny = ry * cv + ay * sv
            nz = rz * cv + az * sv
            px = cx + rx * major_r + nx * minor_r
            py = cy + ry * major_r + ny * minor_r
            pz = cz + rz * major_r + nz * minor_r
            mesh.positions.append((px, py, pz))
            mesh.normals.append((nx, ny, nz))
            mesh.uvs.append((i / seg_u, j / seg_v))
            mesh.part_tags.append("eyelid")
    stride = seg_v + 1
    for i in range(seg_u):
        for j in range(seg_v):
            i0 = base + i * stride + j
            mesh.indices.extend((i0, i0 + stride, i0 + 1, i0 + 1, i0 + stride, i0 + stride + 1))


def _add_articulated_toe(
    mesh: BaseMeshData,
    ankle: tuple[float, float, float],
    dir_xz: tuple[float, float],
    length: float,
    base_r: float,
) -> None:
    """Two-phalanx articulated toe with knuckle swell + soft pale curved claw tip."""
    dx, dz = dir_xz
    dl = math.sqrt(dx * dx + dz * dz) + 1e-8
    dx, dz = dx / dl, dz / dl
    mid = (ankle[0] + dx * length * 0.56, 0.0024, ankle[2] + dz * length * 0.56)
    end = (ankle[0] + dx * length, 0.0018, ankle[2] + dz * length)
    claw = (end[0] + dx * 0.0036, 0.0008, end[2] + dz * 0.0036)
    _add_capsule(mesh, ankle, mid, base_r, base_r * 0.78, "leg", segs=6, steps=2, bulge=0.10)
    _add_ellipsoid(mesh, mid, (base_r * 0.85, base_r * 0.82, base_r * 0.85), "leg", rings=4, segs=6)
    _add_capsule(mesh, mid, end, base_r * 0.78, base_r * 0.50, "leg", segs=6, steps=2, bulge=0.06)
    _add_capsule(mesh, end, claw, base_r * 0.46, 0.00035, "claw", segs=5, steps=2)


class AvianChickDownProvider(DomainRuleProvider):
    """3-day golden chick: 32 sharp volumetric shells + backlit silhouette fins + organic anatomy."""

    def build_base_mesh(self) -> BaseMeshData:
        mesh = BaseMeshData()

        # 1. Plump round pear-shaped torso (full chest +Z, soft upturned cotton rump -Z)
        def _body_def(lx: float, ly: float, lz: float, u: float, v: float) -> tuple[float, float, float]:
            z_norm = lz / 0.044
            chest_lift = 0.0085 * max(0.0, z_norm)
            belly_drop = -0.0045 * math.exp(-((z_norm - 0.12) ** 2) * 2.4) * max(0.0, -ly / 0.034)
            rump_lift = 0.0040 * max(0.0, -z_norm - 0.35)
            rump_taper = 1.0 - 0.10 * max(0.0, -z_norm) ** 2
            return (lx * rump_taper, ly + chest_lift + belly_drop + rump_lift, lz)

        _add_ellipsoid(mesh, (0.0, 0.058, -0.005), (0.033, 0.032, 0.044), "body", rings=9, segs=13, deform=_body_def)

        # 2. Puffy round chick head (sits snug on body, facing +Z)
        def _head_def(lx: float, ly: float, lz: float, u: float, v: float) -> tuple[float, float, float]:
            cheek = 1.0 + 0.09 * math.exp(-((ly + 0.004) / 0.012) ** 2)
            return (lx * cheek, ly, lz * (1.0 + 0.06 * max(0.0, lz / 0.025)))

        _add_ellipsoid(mesh, (0.0, 0.092, 0.024), (0.025, 0.025, 0.027), "head", rings=9, segs=13, deform=_head_def)

        # 3. Tucked fluffy wing buds (left & right)
        for sign in (-1.0, 1.0):
            _add_ellipsoid(mesh, (sign * 0.029, 0.063, -0.007), (0.012, 0.016, 0.024), "wing", rings=5, segs=8)

        # 4. Cute short closed pinkish-cream beak (upper culmen + cere bump + closed lower mandible)
        _add_capsule(mesh, (0.0, 0.0935, 0.047), (0.0, 0.0905, 0.0635), 0.0056, 0.0009, "beak", segs=8, steps=3, bulge=0.08)
        _add_ellipsoid(mesh, (0.0, 0.0948, 0.0495), (0.0040, 0.0028, 0.0036), "beak", rings=4, segs=6)
        _add_capsule(mesh, (0.0, 0.0898, 0.0465), (0.0, 0.0890, 0.0605), 0.0042, 0.0008, "beak", segs=8, steps=3)

        # 5. Glossy dark eyes framed by soft fleshy eyelid rings
        for sign in (-1.0, 1.0):
            eye_c = (sign * 0.0198, 0.0975, 0.0408)
            _add_ellipsoid(mesh, eye_c, (0.0045, 0.0046, 0.0046), "eye", rings=8, segs=10)
            _add_eyelid_ring(mesh, (sign * 0.0190, 0.0975, 0.0403), sign, major_r=0.0048, minor_r=0.0014, seg_u=10, seg_v=5)

        # 6. Organic articulated pinkish-peach legs: hip -> hock -> scaly tarsus -> ankle -> 4 articulated toes + claws
        for sign in (-1.0, 1.0):
            hip = (sign * 0.016, 0.038, -0.007)
            hock = (sign * 0.0165, 0.022, -0.012)
            ankle = (sign * 0.016, 0.0036, -0.0025)
            _add_capsule(mesh, hip, hock, 0.0046, 0.0031, "leg", segs=6, steps=3, bulge=0.06)
            _add_ellipsoid(mesh, hock, (0.0035, 0.0033, 0.0036), "leg", rings=4, segs=6)
            _add_capsule(mesh, hock, ankle, 0.0030, 0.0027, "leg", segs=6, steps=3, bulge=0.04)
            _add_ellipsoid(mesh, ankle, (0.0034, 0.0026, 0.0034), "leg", rings=4, segs=6)
            # 3 splayed forward articulated toes + 1 rear hallux toe with claws
            _add_articulated_toe(mesh, ankle, (0.04 * sign, 1.0), 0.0215, 0.0021)
            _add_articulated_toe(mesh, ankle, (0.56 * sign, 0.83), 0.0165, 0.0019)
            _add_articulated_toe(mesh, ankle, (-0.48 * sign, 0.88), 0.0155, 0.0019)
            _add_articulated_toe(mesh, ankle, (-0.08 * sign, -1.0), 0.0088, 0.0017)

        return mesh

    def zone_mask(
        self, pos: tuple[float, float, float], nrm: tuple[float, float, float], uv: tuple[float, float], part: str
    ) -> tuple[int, float, float]:
        if part == "eye":
            return (10, 0.0, 2.0)     # Glossy dark cornea
        if part == "eyelid":
            return (12, 0.0, -0.6)    # Soft warm matte eyelid skin, zero shells
        if part == "claw":
            return (13, 0.0, -0.5)    # Pale glossy-matte tiny nail
        if part == "beak":
            return (11, 0.0, -0.8)    # Smooth pinkish-cream beak
        if part == "leg":
            return (14, 0.0, -1.25)   # Subtle scaly podotheca relief on chick tarsus/toes
        if part == "head":
            eye_d = min(
                math.sqrt((pos[0] - 0.0196) ** 2 + (pos[1] - 0.0985) ** 2 + (pos[2] - 0.0405) ** 2),
                math.sqrt((pos[0] + 0.0196) ** 2 + (pos[1] - 0.0985) ** 2 + (pos[2] - 0.0405) ** 2),
            )
            beak_d = math.sqrt(pos[0] ** 2 + (pos[1] - 0.0925) ** 2 + (pos[2] - 0.050) ** 2)
            m = 0.22 + 0.78 * min(max(0.0, (eye_d - 0.0052) / 0.010), max(0.0, (beak_d - 0.0055) / 0.010), 1.0)
            return (0, 0.94 * m, 0.42 * m)
        if part == "wing":
            return (2, 1.0, 0.48)
        return (1, 1.0, 0.48)

    def tangent_flow(
        self, pos: tuple[float, float, float], nrm: tuple[float, float, float], zone_id: int
    ) -> tuple[float, float, float]:
        raw = (pos[0] * 0.32, -0.34, -0.88) if zone_id == 0 else (pos[0] * 0.24, -0.40, -0.88)
        dot = raw[0] * nrm[0] + raw[1] * nrm[1] + raw[2] * nrm[2]
        tx, ty, tz = raw[0] - nrm[0] * dot, raw[1] - nrm[1] * dot, raw[2] - nrm[2] * dot
        l = math.sqrt(tx * tx + ty * ty + tz * tz)
        return (tx / l, ty / l, tz / l) if l > 1e-6 else (0.0, -0.4, -0.9)

    def palette(
        self, zone_id: int, pos: tuple[float, float, float], nrm: tuple[float, float, float], part: str
    ) -> tuple[float, float, float]:
        if part == "eye":
            return (0.004, 0.003, 0.003)
        if part == "eyelid":
            return (0.52, 0.34, 0.22)
        if part == "claw":
            return (0.76, 0.64, 0.56)
        if part == "beak":
            return (0.68, 0.36, 0.28)
        if part == "leg":
            return (0.62, 0.30, 0.22)
        # Golden-apricot cotton down matching golden_chick_3day_final: warm honey-apricot top, warm cream chest
        top_w = max(0.0, min(1.0, (nrm[1] * 0.5 + 0.5) * 0.80 + (0.20 if part in ("wing", "head") else 0.0)))
        cream = (0.62, 0.36, 0.12)
        honey = (0.48, 0.21, 0.050)
        return (
            cream[0] * (1.0 - top_w * 0.52) + honey[0] * (top_w * 0.52),
            cream[1] * (1.0 - top_w * 0.52) + honey[1] * (top_w * 0.52),
            cream[2] * (1.0 - top_w * 0.52) + honey[2] * (top_w * 0.52),
        )

    @staticmethod
    def default_shots() -> Sequence[ShotSpec]:
        return (
            ShotSpec(
                name="chick_hero.png",
                cam_pos=(-0.348, 0.146, 0.290),
                cam_target=(0.0, 0.058, 0.008),
                fov_deg=32.0,
                exposure=0.88,
            ),
            ShotSpec(
                name="core_v2_chick_macro_fluff.png",
                cam_pos=(-0.135, 0.095, 0.115),
                cam_target=(0.0, 0.070, 0.012),
                fov_deg=28.0,
                exposure=0.88,
            ),
        )
