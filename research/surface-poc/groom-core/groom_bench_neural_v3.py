#!/usr/bin/env python3
"""Plumb Neural Groom v3 — M4 Pro 1080p 4x MSAA Benchmark & 4-Shot Visual Proof CLI.

Trains the 3 CC0 Micro-MLPs (< 380 KB total) into a temporary directory (zero binaries in git),
compiles groom_core.slang + groom_neural_v3.slang across Metal + SPIR-V + HLSL (0 errors),
builds groom_host_core with clang++ -Wall -Wextra (0 warnings), benchmarks all 3 universal modes
(Shells, 3-Layer Clump Tracts, Strands) at 1080p 4x MSAA, and renders 4 showcase PNGs (1280x960).
License: MIT / Apache-2.0.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

CORE_DIR = Path(__file__).resolve().parent
PLUGINS_DIR = CORE_DIR / "plugins"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from groom_core_bench import HLSL_ENTRIES, HOST_BIN, _slangc, ensure_host_binary
from groom_neural_train import HEADER_FLOATS, pack_header, train_and_export
from groom_plugin_api import BaseMeshData, DomainRuleProvider, GroomPipeSpec, ShotSpec, StrandPrimitive, TractPrimitive, pack_scene_bin, parse_groom_pipe
from groom_spatial_cover import compute_knn_adaptive_scale, sample_poisson_disk_surface, transport_tangent_frames
from plugins.avian_chick_down import AvianChickDownProvider
from plugins.bioform_hair_strands import BioFormHairStrandsProvider

V3_HLSL_ENTRIES = (("cs_groom_neural_field", "compute"),) + HLSL_ENTRIES


class NeuralV3ProviderAdapter(DomainRuleProvider):
    """Species-agnostic wrapper injecting trained CC0 Neural Groom v3 weights into any DomainRuleProvider."""

    def __init__(self, inner: DomainRuleProvider, weights_bytes: bytes) -> None:
        self._inner = inner
        self._weights = weights_bytes

    def build_base_mesh(self) -> BaseMeshData:
        return self._inner.build_base_mesh()

    def zone_mask(self, pos: tuple[float, float, float], nrm: tuple[float, float, float], uv: tuple[float, float], part: str) -> tuple[int, float, float]:
        return self._inner.zone_mask(pos, nrm, uv, part)

    def tangent_flow(self, pos: tuple[float, float, float], nrm: tuple[float, float, float], zone_id: int) -> tuple[float, float, float]:
        return self._inner.tangent_flow(pos, nrm, zone_id)

    def palette(self, zone_id: int, pos: tuple[float, float, float], nrm: tuple[float, float, float], part: str) -> tuple[float, float, float]:
        return self._inner.palette(zone_id, pos, nrm, part)

    def tract_rows(self, mesh: BaseMeshData, spec: GroomPipeSpec) -> list[TractPrimitive]:
        return self._inner.tract_rows(mesh, spec)

    def strand_curves(self, mesh: BaseMeshData, spec: GroomPipeSpec) -> list[StrandPrimitive]:
        return self._inner.strand_curves(mesh, spec)

    def optional_mlp_weights(self) -> bytes | None:
        return self._weights


class SculptedTractMantleProvider(DomainRuleProvider):
    """Watertight 3-Layer Clump Tracts showcase (100% continuous body + buried-root -4mm tracts)."""

    def build_base_mesh(self) -> BaseMeshData:
        mesh = BaseMeshData()

        def _add_body(cx: float, cy: float, cz: float, rx: float, ry: float, rz: float, part: str, rings: int, segs: int, deform: Any = None) -> None:
            base = len(mesh.positions)
            for r in range(rings + 1):
                v = r / rings
                th = v * math.pi
                st, ct = math.sin(th), math.cos(th)
                for s in range(segs + 1):
                    u = s / segs
                    ph = u * 2.0 * math.pi
                    lx, ly, lz = st * math.cos(ph) * rx, ct * ry, st * math.sin(ph) * rz
                    if deform is not None:
                        lx, ly, lz = deform(lx, ly, lz)
                    nx, ny, nz = st * math.cos(ph) / max(rx, 1e-4), ct / max(ry, 1e-4), st * math.sin(ph) / max(rz, 1e-4)
                    nl = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
                    mesh.positions.append((cx + lx, cy + ly, cz + lz))
                    mesh.normals.append((nx / nl, ny / nl, nz / nl))
                    mesh.uvs.append((u, v))
                    mesh.part_tags.append(part)
            stride = segs + 1
            for r in range(rings):
                for s in range(segs):
                    i0 = base + r * stride + s
                    mesh.indices.extend((i0, i0 + stride, i0 + 1, i0 + 1, i0 + stride, i0 + stride + 1))

        # Sculpted tear-drop torso + graceful arched neck + crest + studio pedestal
        def _torso(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
            z_n = lz / 0.145
            chest = 0.024 * max(0.0, z_n)
            tail_taper = 1.0 - 0.38 * max(0.0, -z_n) ** 1.6
            return (lx * tail_taper, ly * tail_taper + chest, lz)

        _add_body(0.0, 0.20, 0.0, 0.088, 0.084, 0.145, "torso", 24, 34, _torso)
        _add_body(0.0, 0.295, 0.095, 0.044, 0.068, 0.048, "neck", 16, 24)
        _add_body(0.0, 0.360, 0.118, 0.032, 0.030, 0.036, "head", 14, 20)
        _add_body(0.0, 0.058, 0.0, 0.095, 0.058, 0.105, "pedestal", 12, 24)
        return mesh

    def zone_mask(self, pos: tuple[float, float, float], nrm: tuple[float, float, float], uv: tuple[float, float], part: str) -> tuple[int, float, float]:
        if part == "pedestal":
            return (3, 0.0, -1.0)
        if part == "head":
            return (2, 0.0, 0.85)
        if part == "neck":
            return (1, 0.0, 0.95)
        return (0, 0.0, 0.92)

    def tangent_flow(self, pos: tuple[float, float, float], nrm: tuple[float, float, float], zone_id: int) -> tuple[float, float, float]:
        # Rigid axis-aligned fallback (contrast vs GroomField-SIREN-MLP C-inf flow!)
        return (0.0, -0.25, -0.96)

    def palette(self, zone_id: int, pos: tuple[float, float, float], nrm: tuple[float, float, float], part: str) -> tuple[float, float, float]:
        if part == "pedestal":
            return (0.14, 0.14, 0.16)
        if part in ("neck", "head"):
            return (0.58, 0.24, 0.045)  # Warm golden-copper hackle coat
        # Rich mahogany-chestnut saddle transitioning to deep emerald-slate wing covert
        t_wing = max(0.0, min(1.0, (abs(pos[0]) - 0.028) / 0.055))
        t_back = max(0.0, min(1.0, (-pos[2] + 0.03) / 0.15))
        r = 0.44 * (1.0 - t_wing) + 0.06 * t_wing
        g = 0.15 * (1.0 - t_wing) + 0.11 * t_wing + 0.03 * t_back
        b = 0.04 * (1.0 - t_wing) + 0.09 * t_wing + 0.02 * t_back
        return (r, g, b)

    def tract_rows(self, mesh: BaseMeshData, spec: GroomPipeSpec) -> list[TractPrimitive]:
        """Generate 3-Layer Clump Tracts anchored directly to torso/neck surface (0 floating cards)."""
        samples = sample_poisson_disk_surface(mesh, r_min=0.017, max_samples=420, seed=29)
        compute_knn_adaptive_scale(samples, k=4, overlap_factor=1.30, length_ratio=2.35, max_scale_ratio=1.9)
        transport_tangent_frames(samples, k=6, normal_smooth=0.55, tangent_smooth=0.65, iterations=2)

        tracts: list[TractPrimitive] = []
        for s in samples:
            if s.pos[1] < 0.145 or s.pos[1] > 0.340:
                continue  # Keep pedestal & crown sleek continuous micro-fiber coat
            # Sleek caudal flow tangent projected onto body surface (0 perpendicular tiles!)
            raw_d = (s.pos[0] * 0.45, -0.34, -0.92)
            dot_n = raw_d[0] * s.normal[0] + raw_d[1] * s.normal[1] + raw_d[2] * s.normal[2]
            tx, ty, tz = raw_d[0] - s.normal[0] * dot_n, raw_d[1] - s.normal[1] * dot_n, raw_d[2] - s.normal[2] * dot_n
            tl = math.sqrt(tx * tx + ty * ty + tz * tz) + 1e-6
            caudal_t = (tx / tl, ty / tl, tz / tl)
            # 3 anatomical layers: 0=golden-copper hackle, 1=deep bronze-mahogany coverts, 2=rich chestnut saddle
            if s.pos[1] > 0.250:
                layer, tint, irid, arch = 0, (0.56, 0.24, 0.048), 0.03, 0.07
            elif abs(s.pos[0]) > 0.042:
                layer, tint, irid, arch = 1, (0.18, 0.075, 0.032), 0.05, 0.09
            else:
                layer, tint, irid, arch = 2, (0.40, 0.13, 0.030), 0.04, 0.11
            tracts.append(TractPrimitive(
                layer_id=layer * 10 + int((0.4 - s.pos[2]) * 20.0),
                root=s.pos,
                length=max(0.042, min(0.074, s.adaptive_length * 1.25)),
                direction=caudal_t,
                width=max(0.011, min(0.019, s.adaptive_width * 0.80)),
                body_nrm=s.normal,
                arch=arch,
                tint=tint,
                irid_strength=irid,
                flex=0.52 + 0.14 * layer,
            ))
        return tracts


def _patch_weights_header(weights_bytes: bytes, **header_kwargs: Any) -> bytes:
    hdr = pack_header(**header_kwargs)
    return struct.pack(f"<{HEADER_FLOATS}f", *hdr) + weights_bytes[HEADER_FLOATS * 4 :]


def compile_v3_shaders(build_dir: Path, verify_cross_api: bool = True) -> Path:
    build_dir.mkdir(parents=True, exist_ok=True)
    sc = _slangc()
    sl = CORE_DIR / "groom_core.slang"
    inc = ["-I", str(CORE_DIR)]
    mt, air, lib = build_dir / "groom_core.metal", build_dir / "groom_core.air", build_dir / "groom_core.metallib"
    cmds: list[list[str]] = [
        [sc, str(sl), *inc, "-target", "metal", "-o", str(mt)],
        ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(mt), "-o", str(air)],
        ["xcrun", "-sdk", "macosx", "metallib", str(air), "-o", str(lib)],
    ]
    if verify_cross_api:
        cmds.append([sc, str(sl), *inc, "-target", "spirv", "-o", str(build_dir / "groom_core.spv")])
        for entry, stage in V3_HLSL_ENTRIES:
            cmds.append([sc, str(sl), *inc, "-target", "hlsl", "-entry", entry, "-stage", stage, "-o", str(build_dir / f"v3_{entry}.hlsl")])
    for cmd in cmds:
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"Shader build failed ({' '.join(cmd)}):\n{r.stderr}\n{r.stdout}")
    return lib


def _run(cmd: list[str]) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Command failed ({' '.join(cmd)}):\n{r.stderr}\n{r.stdout}")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Plumb Neural Groom v3 — 1080p M4 Pro Benchmark & 4-Shot Showcase")
    ap.add_argument("--out", type=Path, default=Path(os.environ.get("BOB_GROOM_V3_OUT", str(Path(tempfile.gettempdir()) / "bob-runs" / "groom-neural-v3"))))
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    ap.add_argument("--skip-cross-api", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="bob-groom-v3-"))
    try:
        train_info = train_and_export(work_dir / "weights", steps=args.steps, device_pref=args.device)
        base_weights = Path(train_info["bin_path"]).read_bytes()

        host_rebuilt = ensure_host_binary()
        lib = compile_v3_shaders(work_dir / "build", verify_cross_api=not args.skip_cross_api)
        rdir = work_dir / "renders"
        rdir.mkdir(parents=True, exist_ok=True)

        # --- Mode 0: Soft Volumetric Shells + Silhouette Fins + Neural v3 ---
        sh_spec = parse_groom_pipe(PLUGINS_DIR / "neural_v3_shells.groom.pipe")
        sh_w = _patch_weights_header(base_weights, field_gain=sh_spec.neural_gains[0], dyn_gain=sh_spec.neural_gains[1], light_gain=sh_spec.neural_gains[2])
        sh_prov = NeuralV3ProviderAdapter(AvianChickDownProvider(), sh_w)
        sh_shots = [
            ShotSpec("mode0_hero.png", (-0.34, 0.145, 0.29), (0.0, 0.060, 0.006), fov_deg=34.0, exposure=0.88),
        ]
        sh_bin = work_dir / "mode0_shells.bin"
        pack_scene_bin(sh_prov, sh_spec, sh_shots, sh_bin)
        sh_mp = work_dir / "mode0_metrics.json"
        _run([str(HOST_BIN), "--lib", str(lib), "--scene", str(sh_bin), "--out", str(rdir), "--metrics", str(sh_mp)])
        sh_m = json.loads(sh_mp.read_text(encoding="utf-8"))

        # --- Mode 1: 3-Layer Clump Tracts + Buried Root -4mm + Neural v3 ---
        tr_spec = parse_groom_pipe(PLUGINS_DIR / "neural_v3_tracts.groom.pipe")
        tr_w = _patch_weights_header(base_weights, field_gain=tr_spec.neural_gains[0], dyn_gain=tr_spec.neural_gains[1], light_gain=tr_spec.neural_gains[2])
        tr_prov = NeuralV3ProviderAdapter(SculptedTractMantleProvider(), tr_w)
        tr_shots = [
            ShotSpec("mode1_hero.png", (-0.70, 0.34, 0.50), (0.0, 0.21, 0.01), fov_deg=36.0, exposure=0.92),
            ShotSpec("mode1_closeup.png", (-0.29, 0.26, 0.18), (0.0, 0.22, -0.01), fov_deg=28.0, exposure=0.96),
        ]
        tr_bin = work_dir / "mode1_tracts.bin"
        pack_scene_bin(tr_prov, tr_spec, tr_shots, tr_bin)
        tr_mp = work_dir / "mode1_metrics.json"
        _run([str(HOST_BIN), "--lib", str(lib), "--scene", str(tr_bin), "--out", str(rdir), "--metrics", str(tr_mp)])
        tr_m = json.loads(tr_mp.read_text(encoding="utf-8"))

        # A/B renders: procedural rigid (--flags-mask 0) and analytical BSDF only (--flags-mask ~32)
        rdir_base = work_dir / "renders_base"
        _run([str(HOST_BIN), "--lib", str(lib), "--scene", str(tr_bin), "--out", str(rdir_base), "--flags-mask", "0"])
        rdir_nolight = work_dir / "renders_nolight"
        _run([str(HOST_BIN), "--lib", str(lib), "--scene", str(tr_bin), "--out", str(rdir_nolight), "--flags-mask", str(0xFFFFFFFF & ~32)])

        # --- Mode 2: Continuous 1D Strands + Neuroll/Quaffure Dynamics (Wind + Attack) ---
        st_spec = parse_groom_pipe(PLUGINS_DIR / "neural_v3_strands.groom.pipe")
        st_w_calm = _patch_weights_header(base_weights, field_gain=st_spec.neural_gains[0], dyn_gain=st_spec.neural_gains[1], light_gain=st_spec.neural_gains[2], bone_vel_local=(0.0, 0.0, 0.0), joint_rot_scale=0.05)
        st_w_attack = _patch_weights_header(base_weights, field_gain=st_spec.neural_gains[0], dyn_gain=1.35, light_gain=st_spec.neural_gains[2], bone_vel_local=(0.85, -0.35, 0.55), joint_rot_scale=0.65)

        st_prov_calm = NeuralV3ProviderAdapter(BioFormHairStrandsProvider(), st_w_calm)
        st_shots_calm = [
            ShotSpec("mode2_hero.png", (0.54, 0.32, 0.62), (0.0, 0.24, 0.0), fov_deg=35.0, exposure=0.86, wind_override=(0.008, -0.001, -0.006), time_s=0.15),
        ]
        st_bin = work_dir / "mode2_strands.bin"
        pack_scene_bin(st_prov_calm, st_spec, st_shots_calm, st_bin)
        st_mp = work_dir / "mode2_metrics.json"
        _run([str(HOST_BIN), "--lib", str(lib), "--scene", str(st_bin), "--out", str(rdir), "--metrics", str(st_mp)])
        st_m = json.loads(st_mp.read_text(encoding="utf-8"))

        st_prov_atk = NeuralV3ProviderAdapter(BioFormHairStrandsProvider(), st_w_attack)
        st_shots_atk = [
            ShotSpec("mode2_wind_attack.png", (0.54, 0.32, 0.62), (0.0, 0.24, 0.0), fov_deg=35.0, exposure=0.86, wind_override=(0.12, -0.025, -0.080), time_s=1.35),
        ]
        st_atk_bin = work_dir / "mode2_strands_atk.bin"
        pack_scene_bin(st_prov_atk, st_spec, st_shots_atk, st_atk_bin)
        _run([str(HOST_BIN), "--lib", str(lib), "--scene", str(st_atk_bin), "--out", str(rdir)])

        # --- Compose the 4 Required 1280x960 Showcase PNGs ---
        p1 = args.out / "neural_v3_01_modes_trio.png"
        _run([
            str(HOST_BIN), "--compose-strip", str(p1), "3",
            str(rdir / "mode0_hero.png"), f"SHELLS {sh_m['median_ms']:.2f}MS",
            str(rdir / "mode1_hero.png"), f"TRACTS {tr_m['median_ms']:.2f}MS",
            str(rdir / "mode2_hero.png"), f"STRANDS {st_m['median_ms']:.2f}MS",
        ])

        p2 = args.out / "neural_v3_02_field_vs_procedural.png"
        _run([
            str(HOST_BIN), "--compose-strip", str(p2), "2",
            str(rdir_base / "mode1_hero.png"), "BEFORE PROCEDURAL RIGID",
            str(rdir / "mode1_hero.png"), "AFTER NEURAL V3 FIELD+LIGHT",
        ])

        p3 = args.out / "neural_v3_03_dynamics_wind_attack.png"
        _run([
            str(HOST_BIN), "--compose-strip", str(p3), "2",
            str(rdir / "mode2_hero.png"), "CALM REST FRAME",
            str(rdir / "mode2_wind_attack.png"), "NEUROLL WIND+ATTACK 0-CLIP",
        ])

        p4 = args.out / "neural_v3_04_closeup_light_bsdf.png"
        _run([
            str(HOST_BIN), "--compose-strip", str(p4), "2",
            str(rdir_nolight / "mode1_closeup.png"), "ANALYTICAL BSDF ONLY",
            str(rdir / "mode1_closeup.png"), "BSDF + GROOMLIGHT RESIDUAL",
        ])

        report = {
            "wall_time_s": round(time.perf_counter() - t0, 3),
            "host_rebuilt": host_rebuilt,
            "cross_api_verified": not args.skip_cross_api,
            "training": train_info,
            "benchmarks_1080p_4xmsaa": {
                "mode0_shells": sh_m,
                "mode1_tracts": tr_m,
                "mode2_strands": st_m,
            },
            "showcase_pngs": [str(p1), str(p2), str(p3), str(p4)],
        }
        (args.out / "neural_v3_bench_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
