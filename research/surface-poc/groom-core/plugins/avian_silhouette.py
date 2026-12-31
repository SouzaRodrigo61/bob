#!/usr/bin/env python3
"""Avian Plugin Geometry Helper — Multi-Mesh 1:1 GLB Loader (PR #117 Rooster & PR #118 Hen) + Wing Proxy-Cage.

Loads all anatomical meshes (body, wings, tail, legs/scutes/claws, eyes, eyelids, beak, comb/wattles)
from PR #111/#117/#118 GLBs (skipping static `plumage_*` cards so Groom Core v2 renders BSDF+Pterylae).
Lives strictly inside `plugins/` (zero species logic in groom-core). License: MIT / Apache-2.0.
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

from groom_plugin_api import BaseMeshData
from groom_proxy_cage import ProxyCageMesh, compute_smooth_normals


def _read_glb_accessor(g: dict[str, Any], bin_data: bytes, acc_idx: int) -> list[tuple[Any, ...]]:
    acc = g["accessors"][acc_idx]
    bv = g["bufferViews"][acc["bufferView"]]
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    fmt_map = {5121: "B", 5123: "H", 5125: "I", 5126: "f"}
    cnt_map = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    fmt = "<" + fmt_map[acc["componentType"]] * cnt_map[acc["type"]]
    sz = struct.calcsize(fmt)
    return [struct.unpack_from(fmt, bin_data, off + i * sz) for i in range(acc["count"])]


def _classify_mesh_part(mesh_name: str) -> str | None:
    n = mesh_name.lower()
    if n.startswith("plumage"):
        return None
    if "eye" in n and "lid" not in n:
        return "eye"
    if "eyelid" in n:
        return "eyelid"
    if "beak" in n:
        return "beak"
    if "comb" in n or "wattle" in n:
        return "comb"
    if "claw" in n:
        return "claw"
    if "leg" in n:
        return "leg"
    if "wing" in n:
        return "wing"
    if "tail" in n:
        return "tail"
    return "body"


def load_avian_glb_with_silhouette(
    glb_path: Path,
    species: str = "rooster",
    wing_flap: float = 0.0,
) -> BaseMeshData:
    """Load full anatomical GLB (all non-plumage meshes: body, legs, scutes, beak, comb, eyes)."""
    if not glb_path.is_file():
        raise FileNotFoundError(f"Avian GLB not found: {glb_path}")
    raw = glb_path.read_bytes()
    jlen = struct.unpack_from("<I", raw, 12)[0]
    g = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    bin_data = raw[20 + jlen + 8 :]

    mesh = BaseMeshData()
    flap = max(0.0, min(1.0, wing_flap))

    for m_obj in g["meshes"]:
        m_name = str(m_obj.get("name", "body"))
        part = _classify_mesh_part(m_name)
        if part is None:
            continue
        # When wing is flapping open, tuck static wing_core slightly inside body so Proxy-Cage fan is clean
        tuck_wing = (part == "wing" and flap > 0.25)

        for prim in m_obj["primitives"]:
            attrs = prim["attributes"]
            pos_list = _read_glb_accessor(g, bin_data, attrs["POSITION"])
            nrm_list = _read_glb_accessor(g, bin_data, attrs["NORMAL"])
            uv_list = _read_glb_accessor(g, bin_data, attrs["TEXCOORD_0"]) if "TEXCOORD_0" in attrs else [(0.0, 0.0)] * len(pos_list)
            idx_list = [int(x[0]) for x in _read_glb_accessor(g, bin_data, prim["indices"])]

            vbase = len(mesh.positions)
            for i in range(len(pos_list)):
                px, py, pz = float(pos_list[i][0]), float(pos_list[i][1]), float(pos_list[i][2])
                nx, ny, nz = float(nrm_list[i][0]), float(nrm_list[i][1]), float(nrm_list[i][2])
                if tuck_wing:
                    px *= 0.62
                mesh.positions.append((px, py, pz))
                mesh.normals.append((nx, ny, nz))
                mesh.uvs.append((float(uv_list[i][0]), float(uv_list[i][1])))
                mesh.part_tags.append(part)
            mesh.indices.extend(vbase + idx for idx in idx_list)

    # Ground feet cleanly at y = 0.0
    ymin = min(p[1] for p in mesh.positions)
    if abs(ymin) > 1e-5:
        mesh.positions = [(p[0], p[1] - ymin, p[2]) for p in mesh.positions]
    return mesh


def build_bird_wing_proxy_cage(
    side: float,
    open_factor: float = 0.0,
    shoulder: tuple[float, float, float] = (0.088, 0.268, 0.042),
    seg_u: int = 12,
    seg_v: int = 6,
) -> ProxyCageMesh:
    """Build an articulated left/right wing proxy cage anchored at the bird's real shoulder.

    - open_factor = 0.0 (Idle): folded flush over the flank (zero body intersection).
    - open_factor = 1.0 (Jump Flap): raised and fanned outward in a wide sweeping wing arc.
    """
    f = max(0.0, min(1.0, open_factor))
    sx, sy, sz = side * abs(shoulder[0]), shoulder[1], shoulder[2]
    positions: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    indices: list[int] = []

    for iu in range(seg_u + 1):
        u = iu / seg_u  # 0 = shoulder root, 1 = wing tip
        idle_x = sx + side * (0.014 * math.sin(u * math.pi) - 0.008 * u)
        idle_y = sy - 0.024 * u - 0.012 * (u * u)
        idle_z = sz - 0.155 * u

        flap_x = sx + side * (0.245 * u + 0.022 * math.sin(u * math.pi))
        flap_y = sy + 0.145 * (u ** 0.85) + 0.028 * math.sin(u * math.pi)
        flap_z = sz - 0.055 * u - 0.038 * (u * u)

        bx = idle_x * (1.0 - f) + flap_x * f
        by = idle_y * (1.0 - f) + flap_y * f
        bz = idle_z * (1.0 - f) + flap_z * f
        chord = (0.068 + 0.056 * f) * (0.72 + 0.28 * math.sin(u * math.pi * 0.90))

        for iv in range(seg_v + 1):
            v = iv / seg_v  # 0 = leading edge, 1 = trailing edge
            px = bx + side * (0.010 * math.sin(v * math.pi) * (1.0 - 0.25 * f))
            py = by - v * chord * (0.86 * (1.0 - f) + 0.26 * f) + 0.010 * math.sin(v * math.pi) * f
            pz = bz - v * chord * (0.34 * (1.0 - f) + 0.92 * f)
            positions.append((px, py, pz))
            uvs.append((u, v))

    stride = seg_v + 1
    for iu in range(seg_u):
        for iv in range(seg_v):
            i0 = iu * stride + iv
            if side > 0.0:
                indices.extend((i0, i0 + stride, i0 + 1, i0 + 1, i0 + stride, i0 + stride + 1))
            else:
                indices.extend((i0, i0 + 1, i0 + stride, i0 + 1, i0 + stride + 1, i0 + stride))
    normals = compute_smooth_normals(positions, indices)
    return ProxyCageMesh(positions=positions, normals=normals, indices=indices, uvs=uvs)
