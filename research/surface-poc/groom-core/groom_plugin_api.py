#!/usr/bin/env python3
"""Plumb Groom Engine Core v2 — Species-Agnostic Plugin Contract & Scene Serializer.

Any specialized domain (Avian, Mammals, BioForm, etc.) plugs into the core GPU engine by
delivering:
  1. A compact `.groom.pipe` file (< 1 KB) declaring mode, optical, shell/tract/strand, and physics params.
  2. A `DomainRuleProvider` subclass implementing:
     - build_base_mesh()
     - zone_mask(pos, nrm, uv)
     - tangent_flow(pos, nrm, zone_id)
     - palette(zone_id, pos, nrm)
     - tract_rows(verts, indices, spec)   (for MODE_ORDERED_TRACTS)
     - strand_curves(verts, indices, spec) (for MODE_STRAND_CURVES)
     - optional_mlp_weights()              (<= 256 KB CC0 Micro-MLP flat float32 bytes)

Zero species-specific logic lives in this file. License: MIT / Apache-2.0.
"""
from __future__ import annotations

import math
import re
import struct
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

MODE_VOLUMETRIC_SHELLS = 0
MODE_ORDERED_TRACTS = 1
MODE_STRAND_CURVES = 2
MODE_NAME_TO_ID = {
    "shell": MODE_VOLUMETRIC_SHELLS,
    "shells": MODE_VOLUMETRIC_SHELLS,
    "volumetric_shells": MODE_VOLUMETRIC_SHELLS,
    "tract": MODE_ORDERED_TRACTS,
    "tracts": MODE_ORDERED_TRACTS,
    "ordered_tracts": MODE_ORDERED_TRACTS,
    "strand": MODE_STRAND_CURVES,
    "strands": MODE_STRAND_CURVES,
    "strand_curves": MODE_STRAND_CURVES,
}
SCENE_MAGIC = 0x56324D47  # "GM2V"


@dataclass(frozen=True)
class GroomPipeSpec:
    name: str = "generic_groom"
    mode: int = MODE_VOLUMETRIC_SHELLS
    shell_count: int = 32
    # Dual Scattering Marschner (R, TT, TRT, roughness)
    optics_marschner: tuple[float, float, float, float] = (0.38, 0.32, 0.28, 0.36)
    # Dual scatter (local, global, rim_sss, dom_density)
    optics_dual_sss: tuple[float, float, float, float] = (0.65, 0.42, 0.55, 1.35)
    # Multiscale Micro-Fiber BSDF (freq, scallop, irid_strength, irid_shift)
    optics_micro_irid: tuple[float, float, float, float] = (64.0, 0.0, 0.0, 0.0)
    # Volumetric Shells (height_m, density, comb_tangent, curl_amp)
    shell_params: tuple[float, float, float, float] = (0.012, 180.0, 0.85, 0.15)
    # Local-frame wind (wx, wy, wz, freq)
    wind_params: tuple[float, float, float, float] = (0.008, -0.002, -0.016, 1.8)
    # DOM (slab_thickness_ndc, bias, mlp_weight_scale, ground_y)
    dom_z_params: tuple[float, float, float, float] = (0.045, 0.002, 0.012, 0.0)
    light_dir_sun: tuple[float, float, float, float] = (0.58, 0.68, 0.44, 2.75)
    light_col_amb: tuple[float, float, float, float] = (1.04, 0.96, 0.86, 0.82)
    deformer_pipeline: object | None = None


@dataclass(frozen=True)
class ShotSpec:
    name: str
    cam_pos: tuple[float, float, float]
    cam_target: tuple[float, float, float]
    fov_deg: float = 34.0
    exposure: float = 1.15
    wind_override: tuple[float, float, float] = (0.0, 0.0, 0.0)
    time_s: float = 0.0


@dataclass
class TractPrimitive:
    layer_id: int
    root: tuple[float, float, float]
    length: float
    direction: tuple[float, float, float]
    width: float
    body_nrm: tuple[float, float, float]
    arch: float
    tint: tuple[float, float, float]
    irid_strength: float = 0.0
    flex: float = 0.45


@dataclass
class StrandPrimitive:
    p0: tuple[float, float, float]
    r0: float
    p1: tuple[float, float, float]
    r1: float
    p2: tuple[float, float, float]
    r2: float
    p3: tuple[float, float, float]
    r3: float
    root_nrm: tuple[float, float, float]
    flex: float
    tint: tuple[float, float, float]
    clump_phase: float = 0.0


@dataclass
class BaseMeshData:
    positions: list[tuple[float, float, float]] = field(default_factory=list)
    normals: list[tuple[float, float, float]] = field(default_factory=list)
    uvs: list[tuple[float, float]] = field(default_factory=list)
    indices: list[int] = field(default_factory=list)
    part_tags: list[str] = field(default_factory=list)


def _extract_floats(text: str, key: str, default: tuple[float, ...]) -> tuple[float, ...]:
    m = re.search(rf"\b{re.escape(key)}\s*=\s*\(([^)]+)\)", text)
    if not m:
        return default
    vals = [float(x.strip()) for x in m.group(1).split(",") if x.strip()]
    return tuple(vals) if len(vals) == len(default) else default


def _extract_scalar(text: str, key: str, default: float) -> float:
    m = re.search(rf"\b{re.escape(key)}\s*=\s*([-+]?[0-9]*\.?[0-9]+)", text)
    return float(m.group(1)) if m else default


def parse_groom_pipe(path: Path) -> GroomPipeSpec:
    """Parse a declarative `.groom.pipe` (< 1 KB) into a species-agnostic GroomPipeSpec."""
    from groom_deformer_stack import parse_deformer_pipeline

    text = path.read_text(encoding="utf-8")
    m_name = re.search(r'groom\("([^"]+)"\)', text)
    m_mode = re.search(r'mode\s*=\s*"([^"]+)"', text)
    mode = MODE_NAME_TO_ID.get(m_mode.group(1).lower(), MODE_VOLUMETRIC_SHELLS) if m_mode else MODE_VOLUMETRIC_SHELLS
    pipeline = parse_deformer_pipeline(text, default_mode=mode)
    return GroomPipeSpec(
        name=m_name.group(1) if m_name else path.stem,
        mode=mode,
        shell_count=int(_extract_scalar(text, "shell_count", 32)),
        optics_marschner=_extract_floats(text, "marschner", (0.38, 0.32, 0.28, 0.36)),  # type: ignore[arg-type]
        optics_dual_sss=_extract_floats(text, "dual_sss", (0.65, 0.42, 0.55, 1.35)),  # type: ignore[arg-type]
        optics_micro_irid=_extract_floats(text, "micro_irid", (64.0, 0.0, 0.0, 0.0)),  # type: ignore[arg-type]
        shell_params=_extract_floats(text, "shell_params", (0.012, 180.0, 0.85, 0.15)),  # type: ignore[arg-type]
        wind_params=_extract_floats(text, "wind_params", (0.008, -0.002, -0.016, 1.8)),  # type: ignore[arg-type]
        dom_z_params=_extract_floats(text, "dom_z_params", (0.045, 0.002, 0.012, 0.0)),  # type: ignore[arg-type]
        light_dir_sun=_extract_floats(text, "light_dir_sun", (0.58, 0.68, 0.44, 2.75)),  # type: ignore[arg-type]
        light_col_amb=_extract_floats(text, "light_col_amb", (1.04, 0.96, 0.86, 0.82)),  # type: ignore[arg-type]
        deformer_pipeline=pipeline,
    )


class DomainRuleProvider(ABC):
    """Explicit extension point for Avian, Mammals, BioForm, and other domain plugins."""

    @abstractmethod
    def build_base_mesh(self) -> BaseMeshData:
        """Return base mesh geometry (positions, smooth normals, UVs, indices, optional part tags)."""

    @abstractmethod
    def zone_mask(
        self, pos: tuple[float, float, float], nrm: tuple[float, float, float], uv: tuple[float, float], part: str
    ) -> tuple[int, float, float]:
        """Return (zone_id, shell_mask [0..1], micro_fiber_mask [-2..2])."""

    @abstractmethod
    def tangent_flow(
        self, pos: tuple[float, float, float], nrm: tuple[float, float, float], zone_id: int
    ) -> tuple[float, float, float]:
        """Return unit tangent combing direction in world space."""

    @abstractmethod
    def palette(
        self, zone_id: int, pos: tuple[float, float, float], nrm: tuple[float, float, float], part: str
    ) -> tuple[float, float, float]:
        """Return linear RGB base albedo for a surface vertex."""

    def tract_rows(self, mesh: BaseMeshData, spec: GroomPipeSpec) -> list[TractPrimitive]:
        """Optional: ordered anatomical tract primitives (sorted by layer_id)."""
        return []

    def strand_curves(self, mesh: BaseMeshData, spec: GroomPipeSpec) -> list[StrandPrimitive]:
        """Optional: continuous cubic Bezier hair/strand curves."""
        return []

    def optional_mlp_weights(self) -> bytes | None:
        """Optional: <= 256 KB flat float32 Micro-MLP weights for local-frame dynamics."""
        return None


def _norm3(v: tuple[float, float, float], fb: tuple[float, float, float] = (0.0, 1.0, 0.0)) -> tuple[float, float, float]:
    l = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (v[0] / l, v[1] / l, v[2] / l) if l > 1e-8 else fb


def pack_scene_bin(
    provider: DomainRuleProvider,
    spec: GroomPipeSpec,
    shots: Sequence[ShotSpec],
    out_path: Path,
    proxy_anchors: Sequence[object] | None = None,
) -> dict[str, object]:
    """Evaluate DomainRuleProvider and serialize a species-agnostic binary scene for groom_host_core."""
    mesh = provider.build_base_mesh()
    n_verts = len(mesh.positions)
    n_indices = len(mesh.indices)
    parts = mesh.part_tags if len(mesh.part_tags) == n_verts else [""] * n_verts

    # Compute bounding sphere for light-space DOM ortho projection
    xs = [p[0] for p in mesh.positions]
    ys = [p[1] for p in mesh.positions]
    zs = [p[2] for p in mesh.positions]
    cx, cy, cz = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys)), 0.5 * (min(zs) + max(zs))
    rad = max(0.08, max(math.sqrt((p[0] - cx) ** 2 + (p[1] - cy) ** 2 + (p[2] - cz) ** 2) for p in mesh.positions))

    tracts = sorted(provider.tract_rows(mesh, spec), key=lambda tr: tr.layer_id)
    strands = provider.strand_curves(mesh, spec)
    mlp_raw = provider.optional_mlp_weights() or b""
    if len(mlp_raw) > 256 * 1024:
        raise ValueError(f"Micro-MLP weights exceed 256 KB budget ({len(mlp_raw)} bytes)")
    n_mlp_floats = len(mlp_raw) // 4
    anchors = list(proxy_anchors) if proxy_anchors else []

    # Pre-evaluate vertex attributes and partition shell-masked triangles first for zero-waste shell/fin draws
    vert_rows: list[tuple[float, ...]] = []
    shell_masks: list[float] = []
    for i in range(n_verts):
        p = mesh.positions[i]
        n = _norm3(mesh.normals[i])
        uv = mesh.uvs[i] if i < len(mesh.uvs) else (0.0, 0.0)
        zid, sh_m, mf_m = provider.zone_mask(p, n, uv, parts[i])
        t = _norm3(provider.tangent_flow(p, n, zid), (0.0, 0.0, -1.0))
        rgb = provider.palette(zid, p, n, parts[i])
        vert_rows.append((p[0], p[1], p[2], uv[0], n[0], n[1], n[2], uv[1], t[0], t[1], t[2], sh_m, rgb[0], rgb[1], rgb[2], mf_m))
        shell_masks.append(sh_m)

    shell_tris: list[int] = []
    bare_tris: list[int] = []
    for k in range(0, n_indices, 3):
        i0, i1, i2 = mesh.indices[k], mesh.indices[k + 1], mesh.indices[k + 2]
        if shell_masks[i0] > 0.01 or shell_masks[i1] > 0.01 or shell_masks[i2] > 0.01:
            shell_tris.extend((i0, i1, i2))
        else:
            bare_tris.extend((i0, i1, i2))
    ordered_indices = shell_tris + bare_tris
    num_shell_indices = len(shell_tris)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack(
            "<12I36f",
            SCENE_MAGIC, 2, spec.mode, spec.shell_count,
            n_verts, n_indices, len(tracts), len(strands),
            n_mlp_floats, len(shots), len(anchors), num_shell_indices,
            *spec.optics_marschner, *spec.optics_dual_sss, *spec.optics_micro_irid,
            *spec.shell_params, *spec.wind_params, *spec.dom_z_params,
            *spec.light_dir_sun, *spec.light_col_amb,
            cx, cy, cz, rad,
        ))
        for sh in shots:
            name_b = sh.name.encode("utf-8")[:63].ljust(64, b"\x00")
            f.write(struct.pack(
                "<12f64s",
                *sh.cam_pos, sh.exposure,
                *sh.cam_target, sh.fov_deg,
                *sh.wind_override, sh.time_s,
                name_b,
            ))
        for row in vert_rows:
            f.write(struct.pack("<16f", *row))
        f.write(struct.pack(f"<{n_indices}I", *ordered_indices))
        for tr in tracts:
            d = _norm3(tr.direction, (0.0, -1.0, 0.0))
            bn = _norm3(tr.body_nrm, (0.0, 1.0, 0.0))
            f.write(struct.pack(
                "<20f",
                tr.root[0], tr.root[1], tr.root[2], tr.length,
                d[0], d[1], d[2], tr.width,
                bn[0], bn[1], bn[2], tr.arch,
                tr.tint[0], tr.tint[1], tr.tint[2], tr.irid_strength,
                0.0, 0.0, 0.0, tr.flex,
            ))
        for sc in strands:
            rn = _norm3(sc.root_nrm, (0.0, 1.0, 0.0))
            f.write(struct.pack(
                "<24f",
                sc.p0[0], sc.p0[1], sc.p0[2], sc.r0,
                sc.p1[0], sc.p1[1], sc.p1[2], sc.r1,
                sc.p2[0], sc.p2[1], sc.p2[2], sc.r2,
                sc.p3[0], sc.p3[1], sc.p3[2], sc.r3,
                rn[0], rn[1], rn[2], sc.flex,
                sc.tint[0], sc.tint[1], sc.tint[2], sc.clump_phase,
            ))
        if n_mlp_floats > 0:
            f.write(mlp_raw[: n_mlp_floats * 4])
        for a in anchors:
            tv = getattr(a, "tri_verts")
            b0, b1, b2 = getattr(a, "bary")
            noff = float(getattr(a, "normal_offset", 0.0))
            ld = getattr(a, "local_dir_tbn", (1.0, 0.0, 0.0))
            f.write(struct.pack("<4I8f", int(tv[0]), int(tv[1]), int(tv[2]), 1, float(b0), float(b1), float(b2), noff, float(ld[0]), float(ld[1]), float(ld[2]), 0.0))

    return {
        "scene_bin": str(out_path),
        "mode": spec.mode,
        "verts": n_verts,
        "tris": n_indices // 3,
        "shells": spec.shell_count if spec.mode == MODE_VOLUMETRIC_SHELLS else 0,
        "tracts": len(tracts),
        "strands": len(strands),
        "proxy_anchors": len(anchors),
        "mlp_kb": round(len(mlp_raw) / 1024.0, 2),
    }
