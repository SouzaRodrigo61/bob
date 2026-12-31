#!/usr/bin/env python3
"""Plumb Groom Core v2 (Onda 1) — 4 Visual Proof Renders & 1080p M4 Pro Benchmark CLI.

Generates the 4 Onda 1 proof PNGs (1280x960 4x MSAA):
  1. onda1_proxy_cage_wing_fold_open.png  — VFX Grace Proxy-Cage Folded | Half-Open | Full Fan
  2. onda1_adaptive_spacing_compare.png   — 30FPS Random Scatter vs Adaptive Poisson + k-NN Scale
  3. onda1_deformer_stack_progression.png — Medusa Nodes Base Guides | +Clump | +Noise/Curl | +Children/Trim
  4. onda1_3modes_perf_dashboard.png      — All 3 Modes with Deformer Stack + real 1080p ms/FPS

Zero species-specific logic in core; zero hardcoded user paths. License: MIT / Apache-2.0.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Sequence

CORE_DIR = Path(__file__).resolve().parent
PLUGINS_DIR = CORE_DIR / "plugins"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from groom_core_bench import HOST_BIN, compile_core_shaders, ensure_host_binary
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
    DomainRuleProvider,
    GroomPipeSpec,
    MODE_ORDERED_TRACTS,
    MODE_STRAND_CURVES,
    ShotSpec,
    StrandPrimitive,
    TractPrimitive,
    pack_scene_bin,
    parse_groom_pipe,
)
from groom_proxy_cage import (
    BarycentricAnchor,
    ProxyCageMesh,
    bind_tracts_to_proxy_cage,
    build_articulated_fan_proxy_cage,
)
from groom_spatial_cover import (
    build_adaptive_tracts,
    compute_knn_adaptive_scale,
    sample_poisson_disk_surface,
    transport_tangent_frames,
)
from plugins.avian_chick_down import AvianChickDownProvider
from plugins.avian_rooster_tracts import AvianRoosterTractsProvider
from plugins.bioform_hair_strands import BioFormHairStrandsProvider


def _run(cmd: list[str]) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Command failed ({' '.join(cmd)}):\n{r.stderr}\n{r.stdout}")


class _StaticTractProvider(DomainRuleProvider):
    def __init__(self, mesh: BaseMeshData, tracts: list[TractPrimitive], base_rgb: tuple[float, float, float]) -> None:
        self._mesh = mesh
        self._tracts = tracts
        self._rgb = base_rgb

    def build_base_mesh(self) -> BaseMeshData:
        return self._mesh

    def zone_mask(self, pos, nrm, uv, part):
        return (0, 0.0, 0.45)

    def tangent_flow(self, pos, nrm, zone_id):
        return (0.3, -0.2, -0.9)

    def palette(self, zone_id, pos, nrm, part):
        return self._rgb

    def tract_rows(self, mesh: BaseMeshData, spec: GroomPipeSpec) -> list[TractPrimitive]:
        return self._tracts


class _CustomStrandsProvider(BioFormHairStrandsProvider):
    def __init__(self, strands: list[StrandPrimitive]) -> None:
        self._custom_strands = strands

    def strand_curves(self, mesh: BaseMeshData, spec: GroomPipeSpec) -> list[StrandPrimitive]:
        return self._custom_strands


def _make_dome_mesh(rx: float = 0.24, ry: float = 0.12, rz: float = 0.20) -> BaseMeshData:
    mesh = BaseMeshData()
    rings, segs = 22, 34
    for r in range(rings + 1):
        v = r / rings
        th = v * math.pi * 0.44
        st, ct = math.sin(th), math.cos(th)
        for s in range(segs + 1):
            u = s / segs
            ph = u * 2.0 * math.pi
            cp, sp = math.cos(ph), math.sin(ph)
            nx, ny, nz = st * cp / rx, ct / ry, st * sp / rz
            nl = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
            mesh.positions.append((st * cp * rx, ct * ry + 0.12, st * sp * rz))
            mesh.normals.append((nx / nl, ny / nl, nz / nl))
            mesh.uvs.append((u, v))
            mesh.part_tags.append("dome")
    stride = segs + 1
    for r in range(rings):
        for s in range(segs):
            i0 = r * stride + s
            mesh.indices.extend((i0, i0 + stride, i0 + 1, i0 + 1, i0 + stride, i0 + stride + 1))
    return mesh


def _hash01(idx: int, salt: int) -> float:
    x = ((idx * 747796405 + salt * 2891336453) ^ 0x5BF03635) & 0xFFFFFFFF
    x = (((x >> 16) ^ x) * 0x45D9F3B) & 0xFFFFFFFF
    return ((x >> 16) ^ x) / 4294967296.0


def _render_proxy_cage_proof(lib: Path, work: Path, out_png: Path) -> None:
    rest_cage = build_articulated_fan_proxy_cage(open_factor=1.0, seg_u=18, seg_v=10, camber=0.032)
    rest_mesh = rest_cage.to_base_mesh("proxy_fan")

    def _flow(pos, nrm, zid):
        return (0.38, -0.05, -0.92)

    samples = sample_poisson_disk_surface(rest_mesh, r_min=0.020, max_samples=420, seed=19, tangent_flow_fn=_flow)
    compute_knn_adaptive_scale(samples, k=4, overlap_factor=1.30, length_ratio=2.75)
    transport_tangent_frames(samples, k=6, normal_smooth=0.55, tangent_smooth=0.65, iterations=2)

    def _tint(s):
        u, v = s.uv
        # Rich mahogany-copper proximal coverts transitioning to deep iridescent bronze-teal flight rows
        r = 0.42 * (1.0 - 0.72 * v) + 0.06 * u
        g = 0.16 * (1.0 - 0.48 * v) + 0.05 * v
        b = 0.06 + 0.10 * v * u
        return (r, g, b)

    rest_tracts = build_adaptive_tracts(
        samples, tint_fn=_tint, layer_fn=lambda s: int((1.0 - s.uv[1]) * 100 + s.uv[0] * 10),
        arch=0.16, flex=0.18, irid_strength=0.35,
    )
    anchors: list[BarycentricAnchor] = bind_tracts_to_proxy_cage(rest_tracts, rest_cage)

    spec = GroomPipeSpec(
        name="proxy_cage_proof", mode=MODE_ORDERED_TRACTS, shell_count=0,
        optics_marschner=(0.40, 0.16, 0.28, 0.28),
        optics_dual_sss=(0.54, 0.24, 0.24, 1.40),
        optics_micro_irid=(112.0, 0.78, 0.30, 0.35),
        wind_params=(0.002, 0.0, -0.004, 1.4),
        light_dir_sun=(-0.48, 0.74, 0.46, 2.15),
        light_col_amb=(1.04, 0.96, 0.88, 0.62),
    )

    panels: list[str] = []
    labels = ["FOLDED 0%", "HALF-OPEN 50%", "FULL FAN 100%"]
    for idx, open_f in enumerate((0.0, 0.5, 1.0)):
        cage: ProxyCageMesh = build_articulated_fan_proxy_cage(open_factor=open_f, seg_u=18, seg_v=10, camber=0.032)
        prov = _StaticTractProvider(cage.to_base_mesh("proxy_fan"), rest_tracts, (0.10, 0.07, 0.05))
        shot_name = f"proxy_{idx}.png"
        shot = ShotSpec(
            name=shot_name, cam_pos=(0.22, 0.76, 0.62), cam_target=(0.18, 0.22, -0.10),
            fov_deg=38.0, exposure=0.88, time_s=0.0,
        )
        scene_bin = work / f"proxy_{idx}.bin"
        # Pass GPU barycentric anchors directly to Metal shader!
        pack_scene_bin(prov, spec, [shot], scene_bin, proxy_anchors=anchors)
        _run([str(HOST_BIN), "--lib", str(lib), "--scene", str(scene_bin), "--out", str(work)])
        panels.append(str(work / shot_name))

    _run([
        str(HOST_BIN), "--compose-strip", str(out_png), "3",
        panels[0], labels[0], panels[1], labels[1], panels[2], labels[2],
    ])


def _render_adaptive_spacing_proof(lib: Path, work: Path, out_png: Path) -> None:
    dome = _make_dome_mesh()

    # 1. Adaptive Poisson + k-NN scale + Geodesic frame transport
    samples = sample_poisson_disk_surface(
        dome, r_min=0.020, max_samples=520, seed=31,
        tangent_flow_fn=lambda p, n, z: (p[0] * 0.25, -0.15, -0.95),
    )
    compute_knn_adaptive_scale(samples, k=4, overlap_factor=1.34, length_ratio=2.55)
    transport_tangent_frames(samples, k=6, normal_smooth=0.60, tangent_smooth=0.65, iterations=2)
    adaptive_tracts = build_adaptive_tracts(
        samples,
        tint_fn=lambda s: (0.44, 0.24 + 0.08 * s.uv[1], 0.10),
        layer_fn=lambda s: int((1.0 - s.pos[2]) * 200),
        arch=0.22, flex=0.15,
    )
    for tr in adaptive_tracts:
        tr.root = (tr.root[0] + tr.body_nrm[0] * 0.006, tr.root[1] + tr.body_nrm[1] * 0.006, tr.root[2] + tr.body_nrm[2] * 0.006)

    # 2. Naive Random Scatter (same count, random clustering/holes + fixed naive scale + unsmoothed tilt)
    n_pts = len(adaptive_tracts)
    n_tris = len(dome.indices) // 3
    random_tracts: list[TractPrimitive] = []
    for i in range(n_pts):
        t = int(_hash01(i, 701) * n_tris) % n_tris
        i0, i1, i2 = dome.indices[3 * t], dome.indices[3 * t + 1], dome.indices[3 * t + 2]
        r1, r2 = _hash01(i, 709), _hash01(i, 719)
        if r1 + r2 > 1.0:
            r1, r2 = 1.0 - r1, 1.0 - r2
        b0, b1, b2 = 1.0 - r1 - r2, r1, r2
        p0, p1, p2 = dome.positions[i0], dome.positions[i1], dome.positions[i2]
        n0, n1, n2 = dome.normals[i0], dome.normals[i1], dome.normals[i2]
        pos = (b0 * p0[0] + b1 * p1[0] + b2 * p2[0], b0 * p0[1] + b1 * p1[1] + b2 * p2[1], b0 * p0[2] + b1 * p1[2] + b2 * p2[2])
        nrm = (b0 * n0[0] + b1 * n1[0] + b2 * n2[0], b0 * n0[1] + b1 * n1[1] + b2 * n2[1], b0 * n0[2] + b1 * n1[2] + b2 * n2[2])
        nl = math.sqrt(nrm[0] ** 2 + nrm[1] ** 2 + nrm[2] ** 2) + 1e-8
        nrm = (nrm[0] / nl, nrm[1] / nl, nrm[2] / nl)
        raw_d = ((_hash01(i, 733) - 0.5) * 1.4, 0.05, -0.85 + (_hash01(i, 739) - 0.5) * 0.9)
        dot_dn = raw_d[0] * nrm[0] + raw_d[1] * nrm[1] + raw_d[2] * nrm[2]
        tang_d = (raw_d[0] - nrm[0] * dot_dn, raw_d[1] - nrm[1] * dot_dn, raw_d[2] - nrm[2] * dot_dn)
        random_tracts.append(TractPrimitive(
            layer_id=i,
            root=(pos[0] + nrm[0] * 0.006, pos[1] + nrm[1] * 0.006, pos[2] + nrm[2] * 0.006),
            length=0.048, direction=tang_d,
            width=0.020, body_nrm=nrm, arch=0.28, tint=(0.44, 0.25, 0.10), flex=0.15,
        ))

    spec = GroomPipeSpec(
        name="adaptive_spacing_proof", mode=MODE_ORDERED_TRACTS, shell_count=0,
        optics_marschner=(0.36, 0.18, 0.24, 0.34), optics_dual_sss=(0.54, 0.26, 0.24, 1.35),
        optics_micro_irid=(96.0, 0.65, 0.0, 0.2), wind_params=(0.0, 0.0, 0.0, 1.0),
        light_dir_sun=(-0.45, 0.78, 0.42, 2.15), light_col_amb=(1.04, 0.96, 0.88, 0.64),
    )
    shot_l = ShotSpec("spacing_random.png", (0.0, 0.64, 0.48), (0.0, 0.20, 0.0), 36.0, 0.92)
    shot_r = ShotSpec("spacing_adaptive.png", (0.0, 0.64, 0.48), (0.0, 0.20, 0.0), 36.0, 0.92)

    for tag, tracts, sh in (("rand", random_tracts, shot_l), ("adap", adaptive_tracts, shot_r)):
        prov = _StaticTractProvider(dome, tracts, (0.14, 0.18, 0.24))  # Blue-grey base highlights holes clearly
        sb = work / f"spacing_{tag}.bin"
        pack_scene_bin(prov, spec, [sh], sb)
        _run([str(HOST_BIN), "--lib", str(lib), "--scene", str(sb), "--out", str(work)])

    _run([
        str(HOST_BIN), "--compose-strip", str(out_png), "2",
        str(work / "spacing_random.png"), "RANDOM SCATTER",
        str(work / "spacing_adaptive.png"), "POISSON + K-NN SCALE",
    ])


def _build_bioform_base_guides(n_guides: int = 160) -> list[StrandPrimitive]:
    head_c = (0.0, 0.315, 0.0)
    rx, ry, rz = 0.080, 0.108, 0.094
    guides: list[StrandPrimitive] = []
    for i in range(n_guides):
        if i < 40:
            phi = ((i / 40.0) * 2.0 - 1.0) * math.pi
            theta = 0.04 + 0.42 * _hash01(i, 19)
        else:
            phi = (_hash01(i, 11) * 2.0 - 1.0) * math.pi
            theta = 0.34 + _hash01(i, 23) * 0.96
            if theta > 0.62 and abs(phi) < 0.72:
                phi = (0.72 + 0.45 * _hash01(i, 37)) * (1.0 if phi >= 0 else -1.0)
        st, ct = math.sin(theta), math.cos(theta)
        nx, ny, nz = st * math.sin(phi), ct, st * math.cos(phi)
        part_side = 1.0 if (nx >= -0.008) else -1.0
        p0 = (head_c[0] + nx * rx, head_c[1] + ny * ry, head_c[2] + nz * rz)
        length = 0.24 + 0.07 * _hash01(i, 53) + (0.04 if nz < 0.0 else -0.01)
        sweep_x = part_side * (0.052 + 0.030 * max(0.0, ny))
        p1 = (p0[0] + nx * 0.008 + sweep_x * 0.62, p0[1] + ny * 0.010 - length * 0.08, p0[2] + nz * 0.008 - 0.010)
        p2 = (p0[0] + nx * 0.026 + sweep_x * 1.15, p0[1] - length * 0.54, p0[2] + nz * 0.022 - 0.020)
        p3 = (p2[0] + part_side * 0.014, p0[1] - length, p2[2] - 0.014)
        mel = _hash01(i, 71)
        guides.append(StrandPrimitive(
            p0=p0, r0=0.0052, p1=p1, r1=0.0048, p2=p2, r2=0.0038, p3=p3, r3=0.0014,
            root_nrm=(nx, ny, nz), flex=0.65,
            tint=(0.052 + 0.055 * mel, 0.019 + 0.022 * mel, 0.008 + 0.010 * mel),
            clump_phase=_hash01(i, 89),
        ))
    return guides


def _render_deformer_stack_proof(lib: Path, work: Path, out_png: Path) -> None:
    bio_spec = parse_groom_pipe(PLUGINS_DIR / "bioform_hair.groom.pipe")
    base_guides = _build_bioform_base_guides(150)
    cache = DeformerCache()

    stages = [
        ("BASE GUIDES", (
            DeformerOp("Parting", (("axis", "x"), ("offset", -0.008), ("spread", 0.028), ("falloff", 0.09))),
        )),
        ("+CLUMP", (
            DeformerOp("Parting", (("axis", "x"), ("offset", -0.008), ("spread", 0.028), ("falloff", 0.09))),
            DeformerOp("Clump", (("clump_strength", 0.72), ("clump_radius", 0.044))),
        )),
        ("+NOISE CURL", (
            DeformerOp("Parting", (("axis", "x"), ("offset", -0.008), ("spread", 0.028), ("falloff", 0.09))),
            DeformerOp("Clump", (("clump_strength", 0.72), ("clump_radius", 0.044))),
            DeformerOp("Noise", (("freq", 18.0), ("amp", 0.008))),
            DeformerOp("Curl", (("freq", 2.2), ("amp", 0.015))),
        )),
        ("+CHILDREN TRIM", (
            DeformerOp("Parting", (("axis", "x"), ("offset", -0.008), ("spread", 0.028), ("falloff", 0.09))),
            DeformerOp("Clump", (("clump_strength", 0.72), ("clump_radius", 0.044))),
            DeformerOp("Noise", (("freq", 18.0), ("amp", 0.008))),
            DeformerOp("Curl", (("freq", 2.2), ("amp", 0.015))),
            DeformerOp("Children", (("count", 10), ("radius", 0.013), ("jitter", 0.010))),
            DeformerOp("Trim", (("min_scale", 0.78), ("max_scale", 1.0), ("zone_axis", "y"), ("threshold", 0.28))),
            DeformerOp("LocalDynamics", (("flex", 0.75), ("stiffness", 0.25), ("damping", 0.28))),
        )),
    ]

    panels: list[str] = []
    labels: list[str] = []
    for idx, (lbl, ops) in enumerate(stages):
        pipe = DeformerPipelineSpec(GeneratorBlock(), ops, VisualizerBlock(MODE_STRAND_CURVES, freeze=True))
        res = evaluate_deformer_stack(base_guides, pipe, cache=cache)
        prov = _CustomStrandsProvider(res.primitives)
        shot_name = f"def_stage_{idx}.png"
        shot = ShotSpec(shot_name, (0.42, 0.31, 0.48), (0.0, 0.24, 0.0), 34.0, 0.88, (0.016, -0.002, -0.008), 0.75)
        sb = work / f"def_stage_{idx}.bin"
        pack_scene_bin(prov, bio_spec, [shot], sb)
        _run([str(HOST_BIN), "--lib", str(lib), "--scene", str(sb), "--out", str(work)])
        panels.append(str(work / shot_name))
        labels.append(lbl)

    _run([
        str(HOST_BIN), "--compose-strip", str(out_png), "4",
        panels[0], labels[0], panels[1], labels[1], panels[2], labels[2], panels[3], labels[3],
    ])


def _render_3modes_dashboard(
    lib: Path, work: Path, out_png: Path, rooster_glb: Path | None, rooster_mlp: Path | None
) -> dict[str, dict[str, float]]:
    metrics: dict[str, dict[str, float]] = {}

    # 1. Chick Shells
    chick_spec = parse_groom_pipe(PLUGINS_DIR / "chick_shells.groom.pipe")
    chick_prov = AvianChickDownProvider()
    chick_bin = work / "dash_chick.bin"
    chick_m_p = work / "dash_chick.json"
    pack_scene_bin(chick_prov, chick_spec, chick_prov.default_shots(), chick_bin)
    _run([str(HOST_BIN), "--lib", str(lib), "--scene", str(chick_bin), "--out", str(work), "--metrics", str(chick_m_p)])
    metrics["shells"] = json.loads(chick_m_p.read_text(encoding="utf-8"))

    # 2. Adaptive Ordered Tracts + Multiscale Micro-Fiber BSDF (rooster_tracts.groom.pipe)
    rooster_spec = parse_groom_pipe(PLUGINS_DIR / "rooster_tracts.groom.pipe")
    cage = build_articulated_fan_proxy_cage(open_factor=1.0, seg_u=18, seg_v=10, camber=0.032)
    samps = sample_poisson_disk_surface(
        cage.to_base_mesh(), r_min=0.020, max_samples=420, seed=19,
        tangent_flow_fn=lambda p, n, z: (0.38, -0.05, -0.92),
    )
    compute_knn_adaptive_scale(samps, k=4, overlap_factor=1.30, length_ratio=2.75)
    transport_tangent_frames(samps, k=6, normal_smooth=0.55, tangent_smooth=0.65, iterations=2)
    fan_tracts = build_adaptive_tracts(
        samps,
        tint_fn=lambda s: (0.42 * (1.0 - 0.72 * s.uv[1]) + 0.06 * s.uv[0], 0.16 * (1.0 - 0.48 * s.uv[1]) + 0.05 * s.uv[1], 0.06 + 0.10 * s.uv[1] * s.uv[0]),
        layer_fn=lambda s: int((1.0 - s.uv[1]) * 100 + s.uv[0] * 10),
        arch=0.16, flex=0.25, irid_strength=0.35,
    )
    tracts_res = evaluate_deformer_stack(fan_tracts, rooster_spec.deformer_pipeline)
    rooster_prov: DomainRuleProvider = _StaticTractProvider(cage.to_base_mesh(), tracts_res.primitives, (0.10, 0.07, 0.05))
    rooster_shots: Sequence[ShotSpec] = [ShotSpec("rooster_hero.png", (0.22, 0.76, 0.62), (0.18, 0.22, -0.10), 38.0, 0.88)]
    rooster_img = work / "rooster_hero.png"
    rooster_bin = work / "dash_rooster.bin"
    rooster_m_p = work / "dash_rooster.json"
    pack_scene_bin(rooster_prov, rooster_spec, rooster_shots, rooster_bin)
    _run([str(HOST_BIN), "--lib", str(lib), "--scene", str(rooster_bin), "--out", str(work), "--metrics", str(rooster_m_p)])
    metrics["tracts"] = json.loads(rooster_m_p.read_text(encoding="utf-8"))

    # 3. BioForm Strands (evaluated through the declarative Deformer Stack with freeze=True!)
    bio_spec = parse_groom_pipe(PLUGINS_DIR / "bioform_hair.groom.pipe")
    bio_guides = _build_bioform_base_guides(150)
    bio_res = evaluate_deformer_stack(bio_guides, bio_spec.deformer_pipeline)
    bio_prov = _CustomStrandsProvider(bio_res.primitives)
    bio_bin = work / "dash_bio.bin"
    bio_m_p = work / "dash_bio.json"
    pack_scene_bin(bio_prov, bio_spec, bio_prov.default_shots(), bio_bin)
    _run([str(HOST_BIN), "--lib", str(lib), "--scene", str(bio_bin), "--out", str(work), "--metrics", str(bio_m_p)])
    metrics["strands"] = json.loads(bio_m_p.read_text(encoding="utf-8"))

    l_s = f"SHELLS {metrics['shells']['median_ms']:.2f}MS {int(metrics['shells']['fps'])}FPS"
    l_t = f"TRACTS {metrics['tracts']['median_ms']:.2f}MS {int(metrics['tracts']['fps'])}FPS"
    l_b = f"STRANDS {metrics['strands']['median_ms']:.2f}MS {int(metrics['strands']['fps'])}FPS"
    _run([
        str(HOST_BIN), "--compose-strip", str(out_png), "3",
        str(work / "chick_hero.png"), l_s,
        str(rooster_img), l_t,
        str(work / "core_v2_bioform_strands_demo.png"), l_b,
    ])
    return metrics


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Plumb Groom Core v2 Onda 1 — 4 Proof Renders & Benchmark")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rooster-glb", type=Path, default=None)
    ap.add_argument("--rooster-mlp", type=Path, default=None)
    ap.add_argument("--skip-cross-api", action="store_true")
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="bob-groom-onda1-"))
    try:
        ensure_host_binary()
        lib = compile_core_shaders(work / "build", verify_cross_api=not args.skip_cross_api)
        _render_proxy_cage_proof(lib, work, args.out / "onda1_proxy_cage_wing_fold_open.png")
        _render_adaptive_spacing_proof(lib, work, args.out / "onda1_adaptive_spacing_compare.png")
        _render_deformer_stack_proof(lib, work, args.out / "onda1_deformer_stack_progression.png")
        metrics = _render_3modes_dashboard(
            lib, work, args.out / "onda1_3modes_perf_dashboard.png", args.rooster_glb, args.rooster_mlp
        )
        print(json.dumps({"showcase_dir": str(args.out), "metrics": metrics}, indent=2))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
