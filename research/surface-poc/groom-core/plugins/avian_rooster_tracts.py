#!/usr/bin/env python3
"""Plugin 2: Hero Heritage Rooster v4 (Real 56K PR #116/117 GLB + 2K PBR + 86-Blade Tail + 10.8K SIREN Silk Tracts).

Plugs into Plumb Groom Engine Core v2 via DomainRuleProvider with zero core edits.
License: MIT / Apache-2.0.
"""
from __future__ import annotations

import math
import struct
import zipfile
from pathlib import Path
from typing import Sequence

from groom_plugin_api import BaseMeshData, DomainRuleProvider, GroomPipeSpec, ShotSpec, TractPrimitive
from plugins.avian_silhouette import load_hero_rooster_glb
from plugins.avian_siren_tracts import generate_siren_silk_tracts


def _smoothstep(a: float, b: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - a) / (b - a))) if abs(b - a) > 1e-8 else 0.0
    return t * t * (3.0 - 2.0 * t)


def _lerp3(a: tuple[float, float, float], b: tuple[float, float, float], t: float) -> tuple[float, float, float]:
    t = max(0.0, min(1.0, t))
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


class AvianRoosterTractsProvider(DomainRuleProvider):
    """Hero Heritage Rooster v4: 56K GLB + 2K PBR + 86-blade iridescent tail + 10.8K SIREN silk tracts."""

    def __init__(
        self,
        glb_path: Path | None = None,
        mlp_npz_path: Path | None = None,
        tract_count: int = 10800,
    ) -> None:
        self.glb_path = glb_path
        self.mlp_npz_path = mlp_npz_path
        self.tract_count = tract_count
        self._v_jnames: list[str] = []
        self._p0_idx_cnt: int = 0

    def build_base_mesh(self) -> BaseMeshData:
        if self.glb_path is None:
            raise FileNotFoundError("Rooster GLB path is required")
        mesh, v_jnames, p0_cnt = load_hero_rooster_glb(self.glb_path)
        self._v_jnames = v_jnames
        self._p0_idx_cnt = p0_cnt
        return mesh

    def zone_mask(
        self, pos: tuple[float, float, float], nrm: tuple[float, float, float], uv: tuple[float, float], part: str
    ) -> tuple[int, float, float]:
        x, y, z = pos
        if part == "eye":
            return (10, 0.0, 2.0)   # Living glossy amber eye
        if part.startswith("tail_blade:"):
            layer_ao = float(part.split(":", 1)[1])
            return (6, layer_ao, 1.25)  # Anisotropic Iridescent Curved Blade path
        # Exact PR #116/117 2K UV Atlas layout:
        if uv[0] >= 0.595 and 0.48 <= uv[1] <= 0.77:
            return (11, 0.0, -1.25)  # Scaly straw-beige podotheca legs
        if uv[0] >= 0.595 and uv[0] < 0.795 and uv[1] > 0.77:
            return (12, 0.0, -2.0)   # Vascular scarlet comb & wattles
        if uv[0] >= 0.795 and uv[1] > 0.77 and y > 0.30:
            return (13, 0.0, -0.75)  # Short closed curved horn beak
        if uv[0] < 0.595 and y > 0.326 and z > 0.078:
            return (14, 0.0, -1.80)  # Clean bare vascular face/cheek skin (no stretched UV stripes)
        return (1, 0.0, 0.72)        # Continuous Multiscale Micro-Fiber BSDF coat (zero mosaic!)

    def tangent_flow(
        self, pos: tuple[float, float, float], nrm: tuple[float, float, float], zone_id: int
    ) -> tuple[float, float, float]:
        raw = (pos[0] * 0.16, -0.78, -0.60) if zone_id in (0, 1) else (0.0, -0.35, -0.92)
        dot = raw[0] * nrm[0] + raw[1] * nrm[1] + raw[2] * nrm[2]
        tx, ty, tz = raw[0] - nrm[0] * dot, raw[1] - nrm[1] * dot, raw[2] - nrm[2] * dot
        l = math.sqrt(tx * tx + ty * ty + tz * tz)
        return (tx / l, ty / l, tz / l) if l > 1e-6 else (0.0, -0.7, -0.7)

    def palette(
        self, zone_id: int, pos: tuple[float, float, float], nrm: tuple[float, float, float], part: str
    ) -> tuple[float, float, float]:
        x, y, z = pos
        if part == "eye":
            return (0.62, 0.20, 0.025)       # Fiery amber-orange living rooster iris
        if part.startswith("tail_blade:"):
            return (0.0020, 0.0026, 0.0028)  # Deep obsidian velvet-black (iridescence strictly in Fresnel/KK specular!)
        if zone_id == 11:
            return (0.95, 0.72, 0.38)        # Warm straw-beige podotheca tint modulating 2K atlas
        if zone_id == 12:
            return (0.88, 0.46, 0.42)        # Rich vascular scarlet comb & wattles
        if zone_id == 13:
            t = _smoothstep(0.140, 0.185, z)
            return _lerp3((0.35, 0.24, 0.14), (0.88, 0.68, 0.40), t)
        if zone_id == 14:
            return (0.26, 0.016, 0.012)      # Rich scarlet-crimson vascular eye-ring & cheek skin (matches comb/wattles!)
        # Anatomical wing shield undercoat (mahogany bow -> petrol bar -> warm cinnamon bay -> zero black holes!)
        wy_c = 0.232 + 0.28 * z
        if abs(x) > 0.050 and -0.108 < z < 0.092 and (wy_c - 0.060) < y < (wy_c + 0.078):
            if abs(y - (wy_c - 0.010)) < 0.020 and z < 0.030:
                return (0.008, 0.024, 0.042)  # Deep steel-blue undercoat under wing bar
            return (0.115, 0.034, 0.010)      # Deep mahogany/cinnamon undercoat under wing bow & bay
        # Continuous velvety obsidian-charcoal undercoat across ALL chest, belly, and thighs (zero grey patches!)
        if y < 0.278:
            return (0.012, 0.011, 0.011)
        return (0.095, 0.028, 0.008)

    def tract_rows(self, mesh: BaseMeshData, spec: GroomPipeSpec) -> list[TractPrimitive]:
        return generate_siren_silk_tracts(
            mesh, self._v_jnames, self._p0_idx_cnt, self.mlp_npz_path, total_count=self.tract_count
        )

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
            ShotSpec("rooster_side.png", (-1.10, 0.255, 0.06), (0.0, 0.240, -0.015), 36.0, 1.42, (0.008, -0.002, -0.014), 0.4),
            ShotSpec("hero_v4_34_golden_hour.png", (-0.63, 0.268, 0.51), (0.0, 0.245, -0.012), 36.0, 1.42, (0.010, -0.002, -0.016), 0.8),
            ShotSpec("hero_v4_macro_head_neck.png", (-0.31, 0.375, 0.18), (0.0, 0.365, 0.095), 32.0, 1.38, (0.006, -0.001, -0.010), 0.5),
            ShotSpec("hero_v4_macro_wing_saddle_tail.png", (-0.48, 0.255, -0.10), (0.0, 0.225, -0.045), 34.0, 1.40, (0.008, -0.002, -0.014), 0.6),
            ShotSpec("rooster_front.png", (0.04, 0.255, 0.84), (0.0, 0.235, 0.02), 38.0, 1.40, (0.006, -0.001, -0.010), 0.3),
            ShotSpec("rooster_rear.png", (-0.08, 0.275, -0.88), (0.0, 0.235, -0.02), 38.0, 1.40, (0.006, -0.001, -0.010), 0.3),
        )
