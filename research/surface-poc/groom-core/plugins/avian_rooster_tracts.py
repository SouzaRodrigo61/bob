#!/usr/bin/env python3
"""Plugin 2: Heritage Rooster (Multiscale Micro-Fiber BSDF + MODE_ORDERED_TRACTS).

Plugs into Plumb Groom Engine Core v2 via DomainRuleProvider with zero core edits.
- Breast / chest / belly / upper back: 100% continuous Multiscale Micro-Fiber BSDF coat
  (ZERO scattered cards / triangles / mosaic on the chest!).
- Wing coverts, neck hackles, rump/saddle, and arching tail sickles: anatomically ordered
  rows (pterylae) sorted by layer_id + soft alpha-fade + 88% surface normal blending + DOM.
- Optional <= 256 KB CC0 SIREN Micro-MLP weights loaded cleanly via optional_mlp_weights().
License: MIT / Apache-2.0.
"""
from __future__ import annotations

import json
import math
import struct
import zipfile
from pathlib import Path
from typing import Any, Sequence

from groom_plugin_api import BaseMeshData, DomainRuleProvider, GroomPipeSpec, ShotSpec, TractPrimitive


def _read_glb_accessor(g: dict[str, Any], bin_data: bytes, acc_idx: int) -> list[tuple[Any, ...]]:
    acc = g["accessors"][acc_idx]
    bv = g["bufferViews"][acc["bufferView"]]
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    fmt_map = {5121: "B", 5123: "H", 5125: "I", 5126: "f"}
    cnt_map = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    fmt = "<" + fmt_map[acc["componentType"]] * cnt_map[acc["type"]]
    sz = struct.calcsize(fmt)
    return [struct.unpack_from(fmt, bin_data, off + i * sz) for i in range(acc["count"])]


def _smoothstep(a: float, b: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - a) / (b - a))) if abs(b - a) > 1e-8 else 0.0
    return t * t * (3.0 - 2.0 * t)


def _lerp3(a: tuple[float, float, float], b: tuple[float, float, float], t: float) -> tuple[float, float, float]:
    t = max(0.0, min(1.0, t))
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


class AvianRoosterTractsProvider(DomainRuleProvider):
    """Heritage rooster: continuous Multiscale BSDF chest/back + ordered pterylae tracts."""

    def __init__(self, glb_path: Path | None = None, mlp_npz_path: Path | None = None) -> None:
        self.glb_path = glb_path
        self.mlp_npz_path = mlp_npz_path
        self._bone_names: list[str] = []

    def build_base_mesh(self) -> BaseMeshData:
        mesh = BaseMeshData()
        if self.glb_path is None or not self.glb_path.is_file():
            raise FileNotFoundError(f"Rooster GLB not found: {self.glb_path}")

        raw = self.glb_path.read_bytes()
        jlen = struct.unpack_from("<I", raw, 12)[0]
        g = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
        boff = 20 + jlen + 8
        bin_data = raw[boff:]

        skin_joints = g.get("skins", [{}])[0].get("joints", [])
        joint_names = [g["nodes"][j].get("name", "") for j in skin_joints]

        for pi, prim in enumerate(g["meshes"][0]["primitives"]):
            attrs = prim["attributes"]
            pos_list = _read_glb_accessor(g, bin_data, attrs["POSITION"])
            nrm_list = _read_glb_accessor(g, bin_data, attrs["NORMAL"])
            uv_list = _read_glb_accessor(g, bin_data, attrs["TEXCOORD_0"]) if "TEXCOORD_0" in attrs else [(0.0, 0.0)] * len(pos_list)
            j_list = _read_glb_accessor(g, bin_data, attrs["JOINTS_0"]) if "JOINTS_0" in attrs else None
            w_list = _read_glb_accessor(g, bin_data, attrs["WEIGHTS_0"]) if "WEIGHTS_0" in attrs else None
            idx_list = [x[0] for x in _read_glb_accessor(g, bin_data, prim["indices"])]

            vbase = len(mesh.positions)
            for i in range(len(pos_list)):
                px, py, pz = float(pos_list[i][0]), float(pos_list[i][1]), float(pos_list[i][2])
                nx, ny, nz = float(nrm_list[i][0]), float(nrm_list[i][1]), float(nrm_list[i][2])
                part = "eye" if pi == 2 else ("beak_comb" if pi == 1 else "body")
                if j_list is not None and w_list is not None and pi == 0:
                    best_k = max(range(4), key=lambda k: w_list[i][k])
                    jidx = j_list[i][best_k]
                    if 0 <= jidx < len(joint_names):
                        jn = joint_names[jidx]
                        if any(k in jn for k in ("shin", "tarsus", "toe")):
                            part = "leg"
                        elif jn == "head":
                            part = "head"
                        elif "neck" in jn:
                            part = "neck"
                        elif "wing" in jn:
                            part = "wing"
                mesh.positions.append((px, py, pz))
                mesh.normals.append((nx, ny, nz))
                mesh.uvs.append((float(uv_list[i][0]), float(uv_list[i][1])))
                mesh.part_tags.append(part)
            mesh.indices.extend(vbase + idx for idx in idx_list)

        # Normalize feet onto y = 0
        ymin = min(p[1] for p in mesh.positions)
        if abs(ymin) > 1e-5:
            mesh.positions = [(p[0], p[1] - ymin, p[2]) for p in mesh.positions]
        return mesh

    def zone_mask(
        self, pos: tuple[float, float, float], nrm: tuple[float, float, float], uv: tuple[float, float], part: str
    ) -> tuple[int, float, float]:
        x, y, z = pos
        if part == "eye":
            return (10, 0.0, 2.0)  # Glossy amber-black eye
        if part == "leg" or y < 0.125:
            return (11, 0.0, -1.0)  # Bare scaly straw legs
        # Comb, wattles, bare face, beak (high head or red skin UV region)
        if part == "head":
            if y > 0.430 or (z > 0.135 and y > 0.355) or (y < 0.390 and z > 0.118 and abs(x) < 0.025):
                is_beak = (z > 0.158 and 0.372 < y < 0.415)
                return (12, 0.0, -1.0 if is_beak else -2.0)
            return (0, 0.0, 0.85)  # Crown / hackle base
        if z < -0.095:
            return (6, 0.0, 0.95)  # Tail base / iridescent emerald-teal rectrices
        if part == "beak_comb" or (z > 0.06 and uv[0] >= 0.595 and uv[1] >= 0.48):
            return (12, 0.0, -2.0)
        if part == "neck" or y > 0.305:
            return (0, 0.0, 0.90)  # Neck hackle
        if part == "wing" or (abs(x) > 0.052 and -0.10 < z < 0.06 and 0.19 < y < 0.31):
            return (4, 0.0, 0.95)  # Wing coverts
        if z > 0.015:
            return (1, 0.0, 1.00)  # Breast/chest: 100% Multiscale Micro-Fiber BSDF continuous coat!
        if y > 0.255:
            return (2, 0.0, 0.95)  # Back / saddle
        return (5, 0.0, 0.90)      # Lower belly / thigh

    def tangent_flow(
        self, pos: tuple[float, float, float], nrm: tuple[float, float, float], zone_id: int
    ) -> tuple[float, float, float]:
        # Smooth anatomical plumage flow: downward on neck/breast, back-and-down on wings/back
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
            return (0.16, 0.07, 0.02)
        if zone_id == 6:
            return (0.010, 0.038, 0.032)  # Deep iridescent emerald-teal-black tail base
        if zone_id == 11:
            return (0.38, 0.28, 0.12)  # Warm straw-yellow heritage rooster legs
        if zone_id == 12:
            if z > 0.158 and 0.372 < y < 0.415:
                return (0.28, 0.22, 0.14)  # Horn beak
            return (0.58, 0.025, 0.020)    # Vibrant scarlet comb & wattles
        if zone_id == 0:
            # Fiery golden-copper neck hackles
            t = _smoothstep(0.28, 0.40, y)
            return _lerp3((0.36, 0.10, 0.012), (0.46, 0.14, 0.015), t)
        if zone_id == 4:
            # Deep burnished mahogany wing bow + dark teal-blue wing bar
            bar_w = _smoothstep(-0.085, -0.055, z) * _smoothstep(0.005, -0.025, z) * _smoothstep(0.265, 0.225, y)
            return _lerp3((0.18, 0.032, 0.008), (0.015, 0.045, 0.068), bar_w)
        if zone_id == 2:
            # Burnished mahogany back transitioning to amber-copper saddle
            s_w = _smoothstep(0.02, -0.09, z)
            return _lerp3((0.20, 0.036, 0.010), (0.38, 0.11, 0.014), s_w)
        # Breast/chest & lower belly: rich dark slate-charcoal-mahogany contour coat with warm copper collar transition
        collar = _smoothstep(0.26, 0.33, y) * _smoothstep(0.01, 0.11, z)
        belly = _smoothstep(0.22, 0.14, y)
        base = _lerp3((0.028, 0.025, 0.024), (0.014, 0.012, 0.011), belly)
        return _lerp3(base, (0.22, 0.065, 0.015), collar * 0.65)

    def tract_rows(self, mesh: BaseMeshData, spec: GroomPipeSpec) -> list[TractPrimitive]:
        """Generate anatomically ordered pterylae rows snapped flush onto mesh (NEVER on chest!)."""
        tracts: list[TractPrimitive] = []
        # Pre-filter body/wing/neck vertices for flush surface snapping
        surf_pts = [
            (mesh.positions[i], mesh.normals[i])
            for i in range(len(mesh.positions))
            if mesh.part_tags[i] in ("body", "wing", "neck", "head") and mesh.positions[i][1] > 0.18
        ]

        def _snap(tx: float, ty: float, tz: float) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
            best_p, best_n, best_d = (tx, ty, tz), (0.0, 1.0, 0.0), 1e9
            for p, n in surf_pts[::4]:
                d = (p[0] - tx) ** 2 + (p[1] - ty) ** 2 + (p[2] - tz) ** 2
                if d < best_d:
                    best_d, best_p, best_n = d, p, n
            return best_p, best_n

        # Layer 0: Ordered Wing Covert & Primary Rows (snapped 100% flush to wing surface!)
        for side in (-1.0, 1.0):
            for row in range(5):
                rt = row / 4.0
                n_cols = 9 + row
                for col in range(n_cols):
                    ct = col / max(1, n_cols - 1)
                    z = 0.035 - ct * 0.135
                    y = 0.280 - rt * 0.058 - ct * 0.015
                    x = side * (0.068 + 0.012 * math.sin(ct * math.pi))
                    rp, bn = _snap(x, y, z)
                    direction = (side * 0.04, -0.32 - rt * 0.12, -0.94)
                    if row <= 1:
                        tint, irid = (0.19, 0.036, 0.010), 0.02
                    elif row == 2:
                        tint, irid = (0.016, 0.052, 0.075), 0.24
                    else:
                        tint, irid = (0.28, 0.085, 0.020), 0.02
                    tracts.append(TractPrimitive(
                        layer_id=0 + row,
                        root=(rp[0] + bn[0] * 0.002, rp[1] + bn[1] * 0.002, rp[2] + bn[2] * 0.002),
                        length=0.036 + rt * 0.018,
                        direction=direction,
                        width=0.018 + rt * 0.004,
                        body_nrm=bn,
                        arch=0.10,
                        tint=tint,
                        irid_strength=irid,
                        flex=0.20,
                    ))

        # Layer 10: Ordered Neck Hackle Rings (fiery copper-amber cascading collar, snapped flush!)
        for ring in range(6):
            rt = ring / 5.0
            y = 0.390 - rt * 0.082
            cz = 0.102 - rt * 0.022
            n_cols = 20 + ring * 2
            for col in range(n_cols):
                ang = (col / n_cols) * 2.0 * math.pi
                if ring < 2 and math.cos(ang) > 0.50:
                    continue
                tx = math.sin(ang) * (0.042 + rt * 0.025)
                tz = cz + math.cos(ang) * (0.042 + rt * 0.028)
                rp, bn = _snap(tx, y, tz)
                direction = (math.sin(ang) * 0.26, -0.86, math.cos(ang) * 0.24 - 0.30)
                tint = _lerp3((0.46, 0.14, 0.016), (0.32, 0.08, 0.010), rt * 0.65)
                tracts.append(TractPrimitive(
                    layer_id=10 + ring,
                    root=(rp[0] + bn[0] * 0.002, rp[1] + bn[1] * 0.002, rp[2] + bn[2] * 0.002),
                    length=0.044 + rt * 0.022,
                    direction=direction,
                    width=0.014 + rt * 0.003,
                    body_nrm=bn,
                    arch=0.14,
                    tint=tint,
                    irid_strength=0.02,
                    flex=0.55,
                ))

        # Layer 20: Ordered Rump & Saddle Plumes (glowing amber-copper cascading over tail base)
        for row in range(5):
            rt = row / 4.0
            z = -0.045 - rt * 0.068
            y = 0.276 - rt * 0.016
            n_cols = 14
            for col in range(n_cols):
                u = (col / (n_cols - 1)) * 2.0 - 1.0
                rp, bn = _snap(u * (0.052 - rt * 0.010), y, z)
                direction = (u * 0.30, -0.58 - rt * 0.14, -0.74)
                tint = _lerp3((0.40, 0.11, 0.014), (0.28, 0.065, 0.010), abs(u) * 0.5)
                tracts.append(TractPrimitive(
                    layer_id=20 + row,
                    root=(rp[0] + bn[0] * 0.002, rp[1] + bn[1] * 0.002, rp[2] + bn[2] * 0.002),
                    length=0.058 + rt * 0.022,
                    direction=direction,
                    width=0.016,
                    body_nrm=bn,
                    arch=0.22,
                    tint=tint,
                    irid_strength=0.04,
                    flex=0.72,
                ))

        # Layer 30: Dramatic Arching Iridescent Emerald-Teal-Black Tail Sickles & Rectrices!
        for tier in range(3):
            n_plumes = 16 if tier == 0 else (14 if tier == 1 else 10)
            for k in range(n_plumes):
                u = (k / max(1, n_plumes - 1)) * 2.0 - 1.0
                side = -1.0 if u < 0.0 else 1.0
                x = u * 0.020
                y = 0.256 + tier * 0.012
                z = -0.112 - tier * 0.008
                pitch = 0.65 + tier * 0.22 - abs(u) * 0.18
                yaw = u * 0.34
                dx = math.sin(yaw) * math.cos(pitch)
                dy = math.sin(pitch)
                dz = -math.cos(yaw) * math.cos(pitch)
                bn = (side * 0.78, 0.42, -0.35)
                tint = (0.008, 0.036, 0.030) if tier >= 1 else (0.010, 0.024, 0.022)
                tracts.append(TractPrimitive(
                    layer_id=30 + tier,
                    root=(x, y, z),
                    length=0.145 + tier * 0.052 - abs(u) * 0.022,
                    direction=(dx, dy, dz),
                    width=0.026 + tier * 0.005,
                    body_nrm=bn,
                    arch=0.72 + tier * 0.26,
                    tint=tint,
                    irid_strength=0.10,
                    flex=0.80,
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
                cam_pos=(-1.06, 0.30, 0.16),
                cam_target=(0.0, 0.25, -0.03),
                fov_deg=36.0,
                exposure=0.88,
            ),
            ShotSpec(
                name="core_v2_rooster_macro_chest_wing.png",
                cam_pos=(-0.44, 0.26, 0.16),
                cam_target=(0.0, 0.23, 0.01),
                fov_deg=30.0,
                exposure=0.92,
            ),
        )
