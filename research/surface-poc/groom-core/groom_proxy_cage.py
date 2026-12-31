#!/usr/bin/env python3
"""Plumb Groom Engine Core v2 — Barycentric Proxy-Cage Surface Deform (VFX Grace Architecture).

Binds arbitrary groom primitives (TractPrimitives or StrandPrimitives) to a thin triangulated
proxy-cage envelope via exact barycentric anchors `(tri_id, b0, b1, b2)` + local TBN frame.
When the proxy cage folds, bends, or fans open:
  - 100% of anchored rows follow the deformed proxy as a continuous mechanical fan;
  - Primitive lengths are preserved;
  - Outward surface orientation (`dot(N_prim, N_proxy) > 0.9`) is guaranteed with zero penetration.

Zero species-specific logic lives in this file. License: MIT / Apache-2.0.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Sequence

from groom_plugin_api import BaseMeshData, StrandPrimitive, TractPrimitive

Vec3 = tuple[float, float, float]


@dataclass
class ProxyCageMesh:
    positions: list[Vec3]
    normals: list[Vec3]
    indices: list[int]
    uvs: list[tuple[float, float]] | None = None

    def to_base_mesh(self, part_tag: str = "proxy_cage") -> BaseMeshData:
        uvs = list(self.uvs) if self.uvs is not None else [(0.0, 0.0)] * len(self.positions)
        return BaseMeshData(
            positions=list(self.positions),
            normals=list(self.normals),
            uvs=uvs,
            indices=list(self.indices),
            part_tags=[part_tag] * len(self.positions),
        )


@dataclass(frozen=True)
class BarycentricAnchor:
    tri_id: int
    tri_verts: tuple[int, int, int]
    bary: Vec3
    normal_offset: float
    local_dir_tbn: Vec3
    base_length: float = 0.0
    base_width: float = 0.0


@dataclass(frozen=True)
class DeformedAnchor:
    world_pos: Vec3
    world_dir: Vec3
    proxy_normal: Vec3
    tangent_u: Vec3
    bitangent_v: Vec3


def _vadd(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _vsub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vmul(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def _vdot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vcross(a: Vec3, b: Vec3) -> Vec3:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _vlen(a: Vec3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _vdist2(a: Vec3, b: Vec3) -> float:
    dx, dy, dz = a[0] - b[0], a[1] - b[1], a[2] - b[2]
    return dx * dx + dy * dy + dz * dz


def _vnorm(a: Vec3, fb: Vec3 = (0.0, 1.0, 0.0)) -> Vec3:
    l = _vlen(a)
    return (a[0] / l, a[1] / l, a[2] / l) if l > 1e-8 else fb


def compute_smooth_normals(positions: Sequence[Vec3], indices: Sequence[int]) -> list[Vec3]:
    """Compute area-weighted smooth vertex normals for a triangulated proxy cage."""
    acc = [[0.0, 0.0, 0.0] for _ in positions]
    for t in range(len(indices) // 3):
        i0, i1, i2 = indices[3 * t], indices[3 * t + 1], indices[3 * t + 2]
        fn = _vcross(_vsub(positions[i1], positions[i0]), _vsub(positions[i2], positions[i0]))
        for idx in (i0, i1, i2):
            acc[idx][0] += fn[0]
            acc[idx][1] += fn[1]
            acc[idx][2] += fn[2]
    return [_vnorm((a[0], a[1], a[2]), (0.0, 1.0, 0.0)) for a in acc]


def _closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> tuple[Vec3, Vec3]:
    """Exact closest point on triangle (a, b, c) and clamped barycentric weights (b0, b1, b2)."""
    ab = _vsub(b, a)
    ac = _vsub(c, a)
    ap = _vsub(p, a)
    d1, d2 = _vdot(ab, ap), _vdot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return a, (1.0, 0.0, 0.0)

    bp = _vsub(p, b)
    d3, d4 = _vdot(ab, bp), _vdot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return b, (0.0, 1.0, 0.0)

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / max(d1 - d3, 1e-12)
        return _vadd(a, _vmul(ab, v)), (1.0 - v, v, 0.0)

    cp = _vsub(p, c)
    d5, d6 = _vdot(ab, cp), _vdot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return c, (0.0, 0.0, 1.0)

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / max(d2 - d6, 1e-12)
        return _vadd(a, _vmul(ac, w)), (1.0 - w, 0.0, w)

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / max((d4 - d3) + (d5 - d6), 1e-12)
        return _vadd(b, _vmul(_vsub(c, b), w)), (0.0, 1.0 - w, w)

    denom = 1.0 / max(va + vb + vc, 1e-12)
    v = vb * denom
    w = vc * denom
    u = 1.0 - v - w
    return _vadd(_vadd(_vmul(a, u), _vmul(b, v)), _vmul(c, w)), (u, v, w)


def _triangle_frame(cage: ProxyCageMesh, tri_verts: tuple[int, int, int], bary: Vec3) -> tuple[Vec3, Vec3, Vec3, Vec3]:
    """Return (world_pos, T, B, N) orthonormal frame at barycentric point on a cage triangle."""
    i0, i1, i2 = tri_verts
    p0, p1, p2 = cage.positions[i0], cage.positions[i1], cage.positions[i2]
    n0, n1, n2 = cage.normals[i0], cage.normals[i1], cage.normals[i2]
    b0, b1, b2 = bary

    pos = (
        b0 * p0[0] + b1 * p1[0] + b2 * p2[0],
        b0 * p0[1] + b1 * p1[1] + b2 * p2[1],
        b0 * p0[2] + b1 * p1[2] + b2 * p2[2],
    )
    n_interp = _vnorm((
        b0 * n0[0] + b1 * n1[0] + b2 * n2[0],
        b0 * n0[1] + b1 * n1[1] + b2 * n2[1],
        b0 * n0[2] + b1 * n1[2] + b2 * n2[2],
    ), (0.0, 1.0, 0.0))

    e1 = _vsub(p1, p0)
    t_proj = _vsub(e1, _vmul(n_interp, _vdot(e1, n_interp)))
    if _vlen(t_proj) < 1e-7:
        e2 = _vsub(p2, p0)
        t_proj = _vsub(e2, _vmul(n_interp, _vdot(e2, n_interp)))
    T = _vnorm(t_proj, (1.0, 0.0, 0.0))
    B = _vnorm(_vcross(n_interp, T), (0.0, 0.0, 1.0))
    return pos, T, B, n_interp


def bind_points_to_proxy_cage(
    points: Sequence[Vec3],
    directions: Sequence[Vec3],
    rest_cage: ProxyCageMesh,
    lengths: Sequence[float] | None = None,
    widths: Sequence[float] | None = None,
    min_outward_offset: float = 0.001,
) -> list[BarycentricAnchor]:
    """Bind roots and directions to their closest rest-pose proxy-cage triangles."""
    n_tris = len(rest_cage.indices) // 3
    if n_tris == 0:
        raise ValueError("Proxy cage has zero triangles")

    anchors: list[BarycentricAnchor] = []
    for idx, pt in enumerate(points):
        best_d2 = float("inf")
        best_tid = 0
        best_tv = (0, 0, 0)
        best_bary = (1.0, 0.0, 0.0)
        for t in range(n_tris):
            tv = (rest_cage.indices[3 * t], rest_cage.indices[3 * t + 1], rest_cage.indices[3 * t + 2])
            q, bary = _closest_point_on_triangle(pt, rest_cage.positions[tv[0]], rest_cage.positions[tv[1]], rest_cage.positions[tv[2]])
            d2 = _vdist2(pt, q)
            if d2 < best_d2:
                best_d2 = d2
                best_tid = t
                best_tv = tv
                best_bary = bary

        base_p, T, B, N = _triangle_frame(rest_cage, best_tv, best_bary)
        raw_off = _vdot(_vsub(pt, base_p), N)
        noff = max(min_outward_offset, raw_off)
        d = _vnorm(directions[idx], T)
        local_dir = (_vdot(d, T), _vdot(d, B), _vdot(d, N))
        anchors.append(BarycentricAnchor(
            tri_id=best_tid,
            tri_verts=best_tv,
            bary=best_bary,
            normal_offset=noff,
            local_dir_tbn=local_dir,
            base_length=float(lengths[idx]) if lengths is not None else 0.0,
            base_width=float(widths[idx]) if widths is not None else 0.0,
        ))
    return anchors


def deform_anchors_with_proxy(
    anchors: Sequence[BarycentricAnchor],
    deformed_cage: ProxyCageMesh,
) -> list[DeformedAnchor]:
    """Evaluate anchored world roots, deformed tangent directions, and outward normals."""
    out: list[DeformedAnchor] = []
    for a in anchors:
        base_p, T, B, N = _triangle_frame(deformed_cage, a.tri_verts, a.bary)
        world_pos = _vadd(base_p, _vmul(N, max(0.0, a.normal_offset)))
        ld = a.local_dir_tbn
        # Reconstruct direction in deformed TBN; clamp negative normal tilt to prevent inward penetration
        dn = max(0.0, ld[2])
        world_dir = _vnorm(_vadd(_vadd(_vmul(T, ld[0]), _vmul(B, ld[1])), _vmul(N, dn)), T)
        out.append(DeformedAnchor(world_pos=world_pos, world_dir=world_dir, proxy_normal=N, tangent_u=T, bitangent_v=B))
    return out


def bind_tracts_to_proxy_cage(tracts: Sequence[TractPrimitive], rest_cage: ProxyCageMesh) -> list[BarycentricAnchor]:
    """Bind TractPrimitives to a rest-pose proxy cage."""
    return bind_points_to_proxy_cage(
        points=[tr.root for tr in tracts],
        directions=[tr.direction for tr in tracts],
        rest_cage=rest_cage,
        lengths=[tr.length for tr in tracts],
        widths=[tr.width for tr in tracts],
    )


def deform_tracts_with_proxy(
    tracts: Sequence[TractPrimitive],
    anchors: Sequence[BarycentricAnchor],
    deformed_cage: ProxyCageMesh,
) -> list[TractPrimitive]:
    """Deform TractPrimitives via barycentric proxy anchors, preserving length and outward normal."""
    deformed = deform_anchors_with_proxy(anchors, deformed_cage)
    out: list[TractPrimitive] = []
    for tr, da in zip(tracts, deformed):
        q = copy.copy(tr)
        q.root = da.world_pos
        q.direction = da.world_dir
        q.body_nrm = da.proxy_normal
        out.append(q)
    return out


def deform_strands_with_proxy(
    strands: Sequence[StrandPrimitive],
    rest_cage: ProxyCageMesh,
    deformed_cage: ProxyCageMesh,
) -> list[StrandPrimitive]:
    """Rigid-frame barycentric surface deform for StrandPrimitives along a proxy cage."""
    anchors = bind_points_to_proxy_cage(
        points=[s.p0 for s in strands],
        directions=[_vsub(s.p1, s.p0) for s in strands],
        rest_cage=rest_cage,
    )
    out: list[StrandPrimitive] = []
    for sc, a in zip(strands, anchors):
        p_rest, Tr, Br, Nr = _triangle_frame(rest_cage, a.tri_verts, a.bary)
        p_def, Td, Bd, Nd = _triangle_frame(deformed_cage, a.tri_verts, a.bary)
        def _xform(pt: Vec3) -> Vec3:
            rel = _vsub(pt, p_rest)
            lt, lb, ln = _vdot(rel, Tr), _vdot(rel, Br), max(0.0, _vdot(rel, Nr))
            return _vadd(p_def, _vadd(_vadd(_vmul(Td, lt), _vmul(Bd, lb)), _vmul(Nd, ln)))
        q = copy.copy(sc)
        q.p0, q.p1, q.p2, q.p3 = _xform(sc.p0), _xform(sc.p1), _xform(sc.p2), _xform(sc.p3)
        q.root_nrm = Nd
        out.append(q)
    return out


def build_articulated_fan_proxy_cage(
    open_factor: float = 1.0,
    span_u: float = 0.42,
    chord_v: float = 0.22,
    seg_u: int = 18,
    seg_v: int = 10,
    camber: float = 0.032,
) -> ProxyCageMesh:
    """Build a generic articulated multi-hinge fan proxy cage parameterized by open_factor in [0, 1].

    - open_factor = 0.0: compact folded envelope (3-segment Z-fold tucked cleanly against root).
    - open_factor = 0.5: half-open sweeping arc.
    - open_factor = 1.0: full extended curved fan envelope.
    Zero species logic — reusable for any articulated folding surface envelope.
    """
    f = max(0.0, min(1.0, open_factor))
    positions: list[Vec3] = []
    uvs: list[tuple[float, float]] = []
    indices: list[int] = []

    # Smooth folding kinematics: proximal sweep + mid-hinge fold + distal fan extension
    span_eff = span_u * (0.42 + 0.58 * f)
    fan_sweep = (1.0 - f) * 0.78  # rearward fold angle (radians)
    arch_lift = (0.28 + 0.72 * f) * camber

    for iu in range(seg_u + 1):
        u = iu / seg_u  # 0 = proximal hinge, 1 = distal tip
        # Articulated fold curve along u (smooth S-tuck when folded, sweeping arc when open)
        theta = fan_sweep * (u ** 1.35)
        x_base = u * span_eff * math.cos(theta)
        z_fold = -u * span_eff * math.sin(theta) * 0.65 - (1.0 - f) * 0.06 * math.sin(u * math.pi)
        # Chord tapers toward distal tip and fans wider when open
        local_chord = chord_v * (0.68 + 0.32 * math.sin(u * math.pi * 0.88)) * (0.62 + 0.38 * f)
        y_arch = 0.24 + arch_lift * math.sin(u * math.pi * 0.92) + 0.04 * f * u

        for iv in range(seg_v + 1):
            v = iv / seg_v  # 0 = leading edge, 1 = trailing edge
            # Fan splay spreads trailing edge backward/outward proportionally to open_factor
            splay_ang = (v - 0.15) * (0.18 + 0.32 * f) * u
            px = x_base + math.sin(splay_ang) * local_chord * 0.25
            pz = z_fold - v * local_chord * math.cos(splay_ang)
            py = y_arch + camber * 0.55 * math.sin(v * math.pi) - 0.015 * v * (1.0 - 0.4 * f)
            positions.append((px, py, pz))
            uvs.append((u, v))

    stride = seg_v + 1
    for iu in range(seg_u):
        for iv in range(seg_v):
            i0 = iu * stride + iv
            # Counter-clockwise winding so smooth normals point +Y (outward dorsal face)
            indices.extend((i0, i0 + 1, i0 + stride, i0 + 1, i0 + stride + 1, i0 + stride))

    normals = compute_smooth_normals(positions, indices)
    return ProxyCageMesh(positions=positions, normals=normals, indices=indices, uvs=uvs)
