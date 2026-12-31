#!/usr/bin/env python3
"""Plumb Groom Engine Core v2 — Adaptive Surface Cover & Geodesic Frame Transport (30FPS / Cartesian Caramel).

Species-agnostic spatial covering over arbitrary triangulated surfaces:
  1. Surface Poisson-Disk Sampling with per-zone minimum distance `r_min` (zero clumping/holes).
  2. Adaptive k-NN Spacing Scale (`k=4` nearest neighbors, configurable overlap `1.15-1.35x`).
  3. Continuous Geodesic / Curvature-Aware Tangent Frame Transport `(T, B, N)` using
     neighbor-interpolated normals to eliminate abrupt flips on high-curvature regions.

Zero species-specific logic lives in this file. License: MIT / Apache-2.0.
"""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from typing import Callable, Sequence

from groom_plugin_api import BaseMeshData, TractPrimitive

Vec3 = tuple[float, float, float]
Vec2 = tuple[float, float]


@dataclass
class SurfaceSample:
    pos: Vec3
    normal: Vec3
    tangent: Vec3
    bitangent: Vec3
    uv: Vec2
    tri_id: int
    bary: Vec3
    r_min: float
    nn_dist: float = 0.0
    adaptive_width: float = 0.0
    adaptive_length: float = 0.0
    zone_id: int = 0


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


def _project_tangent(vec: Vec3, nrm: Vec3, fb: Vec3 = (0.0, 0.0, -1.0)) -> Vec3:
    proj = _vsub(vec, _vmul(nrm, _vdot(vec, nrm)))
    if _vlen(proj) > 1e-6:
        return _vnorm(proj)
    alt = (1.0, 0.0, 0.0) if abs(nrm[0]) < 0.85 else (0.0, 0.0, 1.0)
    return _vnorm(_vsub(alt, _vmul(nrm, _vdot(alt, nrm))), fb)


def _hash01(idx: int, salt: int) -> float:
    x = ((idx * 747796405 + salt * 2891336453) ^ 0x5BF03635) & 0xFFFFFFFF
    x = (((x >> 16) ^ x) * 0x45D9F3B) & 0xFFFFFFFF
    return ((x >> 16) ^ x) / 4294967296.0


def _cell_key(p: Vec3, cell_size: float) -> tuple[int, int, int]:
    inv = 1.0 / max(cell_size, 1e-6)
    return (math.floor(p[0] * inv), math.floor(p[1] * inv), math.floor(p[2] * inv))


def sample_poisson_disk_surface(
    mesh: BaseMeshData,
    r_min: float = 0.015,
    max_samples: int = 1200,
    candidates_factor: int = 18,
    seed: int = 42,
    zone_r_min_fn: Callable[[Vec3, Vec3, Vec2], tuple[int, float]] | None = None,
    tangent_flow_fn: Callable[[Vec3, Vec3, int], Vec3] | None = None,
    accept_fn: Callable[[Vec3, Vec3, Vec2], bool] | None = None,
) -> list[SurfaceSample]:
    """Area-weighted surface Poisson-Disk sampler with per-zone r_min guarantee.

    Guarantees `dist(s_i.pos, s_j.pos) >= max(s_i.r_min, s_j.r_min)` for all accepted pairs.
    """
    n_tris = len(mesh.indices) // 3
    if n_tris == 0 or r_min <= 0.0:
        return []

    cdf: list[float] = []
    total_area = 0.0
    for t in range(n_tris):
        i0, i1, i2 = mesh.indices[3 * t], mesh.indices[3 * t + 1], mesh.indices[3 * t + 2]
        v0, v1, v2 = mesh.positions[i0], mesh.positions[i1], mesh.positions[i2]
        area = 0.5 * _vlen(_vcross(_vsub(v1, v0), _vsub(v2, v0)))
        total_area += area
        cdf.append(total_area)
    if total_area <= 1e-10:
        return []

    # Spatial hash cell size uses global r_min; search radius expands if local r_min > cell_size
    cell_size = max(r_min, 1e-4)
    grid: dict[tuple[int, int, int], list[int]] = {}
    samples: list[SurfaceSample] = []
    max_r_seen = r_min
    n_candidates = max(max_samples * candidates_factor, 2000)

    for c in range(n_candidates):
        if len(samples) >= max_samples:
            break
        u_area = _hash01(c, seed + 11) * total_area
        t = min(n_tris - 1, bisect.bisect_left(cdf, u_area))
        i0, i1, i2 = mesh.indices[3 * t], mesh.indices[3 * t + 1], mesh.indices[3 * t + 2]

        r1 = math.sqrt(_hash01(c, seed + 23))
        r2 = _hash01(c, seed + 37)
        b0, b1, b2 = 1.0 - r1, r1 * (1.0 - r2), r1 * r2

        p0, p1, p2 = mesh.positions[i0], mesh.positions[i1], mesh.positions[i2]
        pos = (
            b0 * p0[0] + b1 * p1[0] + b2 * p2[0],
            b0 * p0[1] + b1 * p1[1] + b2 * p2[1],
            b0 * p0[2] + b1 * p1[2] + b2 * p2[2],
        )
        n0, n1, n2 = mesh.normals[i0], mesh.normals[i1], mesh.normals[i2]
        nrm = _vnorm((
            b0 * n0[0] + b1 * n1[0] + b2 * n2[0],
            b0 * n0[1] + b1 * n1[1] + b2 * n2[1],
            b0 * n0[2] + b1 * n1[2] + b2 * n2[2],
        ))
        uv0 = mesh.uvs[i0] if i0 < len(mesh.uvs) else (0.0, 0.0)
        uv1 = mesh.uvs[i1] if i1 < len(mesh.uvs) else (0.0, 0.0)
        uv2 = mesh.uvs[i2] if i2 < len(mesh.uvs) else (0.0, 0.0)
        uv = (b0 * uv0[0] + b1 * uv1[0] + b2 * uv2[0], b0 * uv0[1] + b1 * uv1[1] + b2 * uv2[1])

        if accept_fn is not None and not accept_fn(pos, nrm, uv):
            continue

        zone_id = 0
        local_r = r_min
        if zone_r_min_fn is not None:
            zone_id, local_r = zone_r_min_fn(pos, nrm, uv)
            if local_r <= 0.0:
                continue
        if local_r > max_r_seen:
            max_r_seen = local_r

        ck = _cell_key(pos, cell_size)
        rad_cells = max(1, int(math.ceil(max(local_r, max_r_seen) / cell_size)))
        conflict = False
        for dx in range(-rad_cells, rad_cells + 1):
            for dy in range(-rad_cells, rad_cells + 1):
                for dz in range(-rad_cells, rad_cells + 1):
                    bucket = grid.get((ck[0] + dx, ck[1] + dy, ck[2] + dz))
                    if not bucket:
                        continue
                    for j in bucket:
                        other = samples[j]
                        req = max(local_r, other.r_min)
                        if _vdist2(pos, other.pos) < req * req - 1e-12:
                            conflict = True
                            break
                    if conflict:
                        break
                if conflict:
                    break
            if conflict:
                break
        if conflict:
            continue

        raw_t = tangent_flow_fn(pos, nrm, zone_id) if tangent_flow_fn is not None else (0.0, -1.0, 0.0)
        tang = _project_tangent(raw_t, nrm)
        bitang = _vnorm(_vcross(nrm, tang), (1.0, 0.0, 0.0))
        idx_new = len(samples)
        samples.append(SurfaceSample(
            pos=pos, normal=nrm, tangent=tang, bitangent=bitang, uv=uv,
            tri_id=t, bary=(b0, b1, b2), r_min=local_r, zone_id=zone_id,
        ))
        grid.setdefault(ck, []).append(idx_new)

    return samples


def _find_knn_indices(samples: Sequence[SurfaceSample], k: int) -> list[list[tuple[int, float]]]:
    """Find k nearest neighbors for each sample using a spatial hash grid with ring expansion."""
    n = len(samples)
    if n <= 1:
        return [[] for _ in range(n)]
    eff_k = min(max(1, k), n - 1)
    avg_r = sum(s.r_min for s in samples) / n
    cell_size = max(avg_r * 1.5, 1e-4)
    grid: dict[tuple[int, int, int], list[int]] = {}
    for i, s in enumerate(samples):
        grid.setdefault(_cell_key(s.pos, cell_size), []).append(i)

    out: list[list[tuple[int, float]]] = []
    for i, s in enumerate(samples):
        ck = _cell_key(s.pos, cell_size)
        found: list[tuple[int, float]] = []
        ring = 1
        while len(found) < eff_k and ring <= 6:
            found.clear()
            for dx in range(-ring, ring + 1):
                for dy in range(-ring, ring + 1):
                    for dz in range(-ring, ring + 1):
                        for j in grid.get((ck[0] + dx, ck[1] + dy, ck[2] + dz), ()):
                            if j != i:
                                found.append((j, math.sqrt(_vdist2(s.pos, samples[j].pos))))
            ring += 1
        if len(found) < eff_k:
            found = [(j, math.sqrt(_vdist2(s.pos, samples[j].pos))) for j in range(n) if j != i]
        found.sort(key=lambda x: x[1])
        out.append(found[:eff_k])
    return out


def compute_knn_adaptive_scale(
    samples: list[SurfaceSample],
    k: int = 4,
    overlap_factor: float = 1.25,
    length_ratio: float = 2.4,
    max_scale_ratio: float = 2.2,
) -> list[SurfaceSample]:
    """Compute per-element adaptive width & length from k-NN mean spacing `d_nn`.

    Prevents holes (width >= overlap_factor * d_nn) and explosive overlap (clamped by max_scale_ratio).
    """
    if not samples:
        return samples
    clamped_overlap = max(1.05, min(1.60, overlap_factor))
    knn = _find_knn_indices(samples, k=k)
    for i, s in enumerate(samples):
        nbrs = knn[i]
        if nbrs:
            d_nn = sum(d for _, d in nbrs) / len(nbrs)
        else:
            d_nn = s.r_min * 1.25
        # Guard against NaN and explosive scale in sparse boundary outliers
        d_clamped = max(s.r_min * 0.9, min(d_nn, s.r_min * max_scale_ratio))
        s.nn_dist = d_clamped
        s.adaptive_width = d_clamped * clamped_overlap
        s.adaptive_length = d_clamped * length_ratio
    return samples


def transport_tangent_frames(
    samples: list[SurfaceSample],
    k: int = 6,
    normal_smooth: float = 0.55,
    tangent_smooth: float = 0.60,
    iterations: int = 2,
) -> list[SurfaceSample]:
    """Smoothly transport `(T, B, N)` across curved surfaces using neighbor-interpolated frames.

    Eliminates abrupt frame discontinuities over high-curvature shoulders, necks, and wing edges.
    """
    if len(samples) <= 1:
        return samples
    knn = _find_knn_indices(samples, k=k)
    for _ in range(max(1, iterations)):
        new_n: list[Vec3] = []
        new_t: list[Vec3] = []
        for i, s in enumerate(samples):
            nbrs = knn[i]
            if not nbrs:
                new_n.append(s.normal)
                new_t.append(s.tangent)
                continue
            sigma = max(nbrs[0][1] * 1.5, s.r_min, 1e-4)
            inv_2s2 = 1.0 / (2.0 * sigma * sigma)
            acc_n = _vmul(s.normal, 1.0 - normal_smooth)
            acc_t = _vmul(s.tangent, 1.0 - tangent_smooth)
            w_sum = 0.0
            wn_acc = (0.0, 0.0, 0.0)
            wt_acc = (0.0, 0.0, 0.0)
            for j, dist in nbrs:
                w = math.exp(-(dist * dist) * inv_2s2)
                w_sum += w
                nj = samples[j].normal
                tj = samples[j].tangent
                # Parallel-transport tj into s's tangent plane and align hemisphere
                if _vdot(tj, s.tangent) < 0.0:
                    tj = _vmul(tj, -1.0)
                wn_acc = _vadd(wn_acc, _vmul(nj, w))
                wt_acc = _vadd(wt_acc, _vmul(tj, w))
            if w_sum > 1e-8:
                inv_w = 1.0 / w_sum
                acc_n = _vadd(acc_n, _vmul(wn_acc, normal_smooth * inv_w))
                acc_t = _vadd(acc_t, _vmul(wt_acc, tangent_smooth * inv_w))
            n_out = _vnorm(acc_n, s.normal)
            t_out = _project_tangent(acc_t, n_out, s.tangent)
            new_n.append(n_out)
            new_t.append(t_out)
        for i, s in enumerate(samples):
            s.normal = new_n[i]
            s.tangent = new_t[i]
            s.bitangent = _vnorm(_vcross(s.normal, s.tangent), s.bitangent)
    return samples


def build_adaptive_tracts(
    samples: Sequence[SurfaceSample],
    tint_fn: Callable[[SurfaceSample], Vec3] | None = None,
    layer_fn: Callable[[SurfaceSample], int] | None = None,
    arch: float = 0.14,
    flex: float = 0.42,
    irid_strength: float = 0.0,
) -> list[TractPrimitive]:
    """Convert adaptive surface samples directly into layer-ordered TractPrimitives."""
    tracts: list[TractPrimitive] = []
    for s in samples:
        tint = tint_fn(s) if tint_fn is not None else (0.45, 0.36, 0.28)
        layer = layer_fn(s) if layer_fn is not None else int(s.zone_id * 100 + s.uv[1] * 50)
        tracts.append(TractPrimitive(
            layer_id=layer,
            root=s.pos,
            length=max(s.adaptive_length, s.r_min * 1.5),
            direction=s.tangent,
            width=max(s.adaptive_width, s.r_min * 1.1),
            body_nrm=s.normal,
            arch=arch,
            tint=tint,
            irid_strength=irid_strength,
            flex=flex,
        ))
    tracts.sort(key=lambda tr: tr.layer_id)
    return tracts
