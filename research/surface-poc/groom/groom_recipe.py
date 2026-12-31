#!/usr/bin/env python3
"""Plumb GPU Groom v3 Recipe Parser, SIREN Weight Unpacker & 7-Zone Anchor Generator.

Uses exact 7-zone anatomical classification + bone-group exclusion from approved Clay V2.3
(rooster_zones_v2.py) and unpacks the 229 KB CC0 SIREN Micro-MLP (.npz -> flat float32 .bin)
using pure Python stdlib (zero numpy/PIL dependency). License: MIT / Apache-2.0.
"""
from __future__ import annotations

import json
import math
import os
import re
import struct
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CACHE_DIR = Path.home() / ".cache" / "bob-groom"
DEFAULT_GLB = Path(os.environ.get("BOB_GROOM_GLB", str(CACHE_DIR / "rooster_pr111.glb")))
DEFAULT_SIREN_NPZ = Path(os.environ.get("BOB_GROOM_MLP", str(CACHE_DIR / "rooster_groom_hybrid_mlp.npz")))
DEFAULT_RECIPE = Path(__file__).resolve().parent / "rooster_groom.groom.pipe"

# 7 zones matching rooster_zones_v2.py & SIREN Micro-MLP one-hot order:
# 0=neck_hackle, 1=breast_chest, 2=back_upper, 3=rump_saddle, 4=wing_coverts, 5=belly_thigh_fluff, 6=tail_base
ZONE_NAMES_V3 = (
    "neck_hackle", "breast_chest", "back_upper", "rump_saddle",
    "wing_coverts", "belly_thigh_fluff", "tail_base",
)
DEFAULT_ZONE_WEIGHTS_V3 = (0.24, 0.21, 0.10, 0.16, 0.16, 0.11, 0.02)
EXCLUDED_BONES = {"leg_l_shin", "leg_r_shin", "leg_l_tarsus", "leg_r_tarsus", "leg_l_toe", "leg_r_toe"}


@dataclass(frozen=True)
class GroomRecipeV3:
    name: str
    tier0_count: int
    tier1_count: int
    zone_weights: tuple[float, ...]


def parse_groom_pipe(path: Path = DEFAULT_RECIPE) -> GroomRecipeV3:
    text = path.read_text(encoding="utf-8")
    m_name = re.search(r'groom\("([^"]+)"\)', text)
    m_t0 = re.search(r"tier0_count\s*=\s*(\d+)", text)
    m_t1 = re.search(r"tier1_count\s*=\s*(\d+)", text)
    w_list = list(DEFAULT_ZONE_WEIGHTS_V3)
    pipe_w = [float(m.group(1)) for m in re.finditer(r"weight\s*=\s*([0-9.]+)", text)]
    if len(pipe_w) == 7:
        w_list = pipe_w
    return GroomRecipeV3(
        name=m_name.group(1) if m_name else "rooster_heritage_v3",
        tier0_count=int(m_t0.group(1)) if m_t0 else 12000,
        tier1_count=int(m_t1.group(1)) if m_t1 else 3000,
        zone_weights=tuple(w_list),
    )


def unpack_siren_npz(npz_path: Path = DEFAULT_SIREN_NPZ, out_bin: Path | None = None) -> dict[str, Any]:
    """Unpack 229 KB CC0 SIREN Micro-MLP .npz into raw float32 .bin using pure stdlib zipfile."""
    order = ("W0.npy", "b0.npy", "W1.npy", "b1.npy", "W2.npy", "b2.npy", "W3.npy", "b3.npy")
    raw = bytearray()
    with zipfile.ZipFile(npz_path, "r") as zf:
        for name in order:
            blob = zf.read(name)
            hlen = struct.unpack("<H", blob[8:10])[0]
            raw += blob[10 + hlen :]
    if out_bin is not None:
        out_bin.parent.mkdir(parents=True, exist_ok=True)
        out_bin.write_bytes(raw)
    return {"weights_bin": str(out_bin) if out_bin else "", "float_count": len(raw) // 4, "kb": round(len(raw) / 1024.0, 2)}


def _read_glb_accessor(g: dict[str, Any], bin_data: bytes, acc_idx: int) -> list[tuple[Any, ...]]:
    acc = g["accessors"][acc_idx]
    bv = g["bufferViews"][acc["bufferView"]]
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    fmt_map = {5121: "B", 5123: "H", 5125: "I", 5126: "f"}
    cnt_map = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    fmt = "<" + fmt_map[acc["componentType"]] * cnt_map[acc["type"]]
    sz = struct.calcsize(fmt)
    return [struct.unpack_from(fmt, bin_data, off + i * sz) for i in range(acc["count"])]


def _classify_vert_v3(
    gname: str, pos_gl: tuple[float, float, float], nrm_gl: tuple[float, float, float], uv: tuple[float, float],
    species: str = "rooster",
) -> int:
    """Return SIREN 7-zone ID (0..6) or -1 if bare skin/comb/wattle/beak/eye/leg."""
    if gname in EXCLUDED_BONES:
        return -1
    u, v = uv
    if u >= 0.595 and v >= 0.48:
        return -1

    # Convert glTF Y-up -> Blender Z-up for exact anatomical thresholds
    x, y, z = pos_gl[0], -pos_gl[2], pos_gl[1]
    nz = nrm_gl[1]
    is_hen = (species == "hen")
    if z < (0.098 if is_hen else 0.120):
        return -1

    if gname == "head":
        if z > (0.382 if is_hen else 0.448):
            return -1
        ey_z = 0.370 if is_hen else 0.428
        ey_y = 0.136 if is_hen else 0.156
        dy = (z - ey_z) / (0.015 if is_hen else 0.032)
        dz = (-y - ey_y) / (0.018 if is_hen else 0.036)
        if (-y > (0.146 if is_hen else 0.150) and z > (0.346 if is_hen else 0.378)) or (dy * dy + dz * dz < 0.85 and -y > (0.122 if is_hen else 0.124)):
            return -1
        if -y > (0.136 if is_hen else 0.136) and z > (0.338 if is_hen else 0.362) and abs(x) < 0.020:
            return -1
        return 0  # neck_hackle / crown-cheek

    if gname in ("neck_01", "neck_02"):
        if z > (0.340 if is_hen else 0.390) and -y > (0.130 if is_hen else 0.145):
            return -1
        return 0
    if gname in ("wing_l_shoulder", "wing_l_elbow", "wing_l_wrist",
                 "wing_r_shoulder", "wing_r_elbow", "wing_r_wrist"):
        return 4
    if gname in ("leg_l_thigh", "leg_r_thigh"):
        return 5
    if gname in ("tail_01", "tail_02"):
        return 6
    if gname in ("spine_02", "spine_01", "pelvis"):
        z_lo, z_hi = (0.205, 0.255) if is_hen else (0.242, 0.286)
        if abs(x) > 0.064 and z_lo < z < z_hi and -0.018 < y < 0.102:
            return -1
        if y > -0.005 and z > (0.215 if is_hen else 0.248) and nz > -0.05:
            return 3  # rump_saddle
        if nz > 0.14 and y > -0.140:
            return 2  # back_upper
        if y < -0.020 and z > (0.155 if is_hen else 0.175):
            return 1  # breast_chest
        return 5  # belly_thigh_fluff
    return -1


def _pcg32(x: int) -> int:
    s = (x * 747796405 + 2891336453) & 0xFFFFFFFF
    w = (((s >> (((s >> 28) + 4) & 31)) ^ s) * 277803737) & 0xFFFFFFFF
    return ((w >> 22) ^ w) & 0xFFFFFFFF


def _hash01(a: int, b: int) -> float:
    return (_pcg32((a ^ _pcg32(b)) & 0xFFFFFFFF) & 0x00FFFFFF) / 16777216.0


def generate_groom_anchors(
    glb_path: Path = DEFAULT_GLB,
    recipe_path: Path = DEFAULT_RECIPE,
    out_path: Path | None = None,
    seed: int = 1337,
    species: str = "rooster",
) -> dict[str, Any]:
    """Generate stratified area-weighted 32B RootAnchors for 7 SIREN zones on prim 0."""
    recipe = parse_groom_pipe(recipe_path)
    with glb_path.open("rb") as f:
        f.read(12)
        clen, _ = struct.unpack("<I4s", f.read(8))
        g = json.loads(f.read(clen))
        blen, _ = struct.unpack("<I4s", f.read(8))
        bin_data = f.read(blen)

    nodes = g["nodes"]
    skin_joints = g["skins"][0]["joints"]
    joint_names = [nodes[ji].get("name", "") for ji in skin_joints]

    pr = g["meshes"][0]["primitives"][0]
    pos = _read_glb_accessor(g, bin_data, pr["attributes"]["POSITION"])
    nrm = _read_glb_accessor(g, bin_data, pr["attributes"]["NORMAL"])
    uv = _read_glb_accessor(g, bin_data, pr["attributes"]["TEXCOORD_0"])
    jnt = _read_glb_accessor(g, bin_data, pr["attributes"]["JOINTS_0"])
    wgt = _read_glb_accessor(g, bin_data, pr["attributes"]["WEIGHTS_0"])
    idx = [x[0] for x in _read_glb_accessor(g, bin_data, pr["indices"])]

    v_zone = [-1] * len(pos)
    for i in range(len(pos)):
        wi = wgt[i]
        best_k = 0
        if wi[1] > wi[best_k]: best_k = 1
        if wi[2] > wi[best_k]: best_k = 2
        if wi[3] > wi[best_k]: best_k = 3
        gname = joint_names[jnt[i][best_k]] if wi[best_k] > 0.0 else ""
        v_zone[i] = _classify_vert_v3(gname, pos[i], nrm[i], uv[i], species=species)

    zone_tris: dict[int, list[tuple[int, float]]] = {z: [] for z in range(7)}
    ntris = len(idx) // 3
    for t in range(ntris):
        i0, i1, i2 = idx[3 * t], idx[3 * t + 1], idx[3 * t + 2]
        z0, z1, z2 = v_zone[i0], v_zone[i1], v_zone[i2]
        if z0 < 0 or z1 < 0 or z2 < 0:
            continue
        p0, p1, p2 = pos[i0], pos[i1], pos[i2]
        e1 = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
        e2 = (p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2])
        cx = e1[1] * e2[2] - e1[2] * e2[1]
        cy = e1[2] * e2[0] - e1[0] * e2[2]
        cz = e1[0] * e2[1] - e1[1] * e2[0]
        area = 0.5 * math.sqrt(cx * cx + cy * cy + cz * cz)
        if area > 1e-10:
            zone_tris[z0].append((t, area))

    def _sample_tier(total_count: int, tier_seed: int, scale_mult: float) -> bytes:
        buf = bytearray()
        w_sum = sum(recipe.zone_weights)
        alloc = 0
        counts: list[int] = []
        for z in range(7):
            c = max(0, total_count - alloc) if z == 6 else int(round(total_count * (recipe.zone_weights[z] / max(w_sum, 1e-6))))
            alloc += c
            counts.append(c)
        for z, cnt in enumerate(counts):
            tris = zone_tris[z]
            if not tris or cnt == 0:
                continue
            cdf: list[float] = []
            acc = 0.0
            for _, a in tris:
                acc += a
                cdf.append(acc)
            for k in range(cnt):
                r_tri = (k + _hash01(k * 73 + z * 19, tier_seed)) / float(cnt) * acc
                lo, hi = 0, len(cdf) - 1
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if cdf[mid] < r_tri: lo = mid + 1
                    else: hi = mid
                tri_id = tris[lo][0]
                r1 = _hash01(k * 131 + 17, tier_seed ^ (z * 0x9E3779B9))
                r2 = _hash01(k * 197 + 41, tier_seed ^ (z * 0x85EBCA6B))
                sq = math.sqrt(r1)
                bu, bv = 1.0 - sq, r2 * sq
                sc = (0.86 + 0.28 * _hash01(k * 251 + 83, tier_seed + 7)) * scale_mult
                pitch = math.radians(3.5 + 1.8 * _hash01(k * 313 + 11, tier_seed + 19))
                yaw = (_hash01(k * 389 + 29, tier_seed + 37) * 2.0 - 1.0) * math.radians(4.0)
                aseed = _pcg32((k * 1664525 + z * 1013904223 + tier_seed) & 0xFFFFFFFF)
                buf += struct.pack("<IfffffII", tri_id, bu, bv, sc, pitch, yaw, z, aseed)
        return bytes(buf)

    b0 = _sample_tier(recipe.tier0_count, seed, 1.0)
    b1 = _sample_tier(recipe.tier1_count, seed ^ 0x517CC1B7, 1.65)
    n0, n1 = len(b0) // 32, len(b1) // 32
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("wb") as wf:
            wf.write(struct.pack("<4sIII", b"BGMR", 1, n0, n1))
            wf.write(b0)
            wf.write(b1)
    return {
        "recipe": recipe.name,
        "lod0_anchors": n0,
        "lod1_anchors": n1,
        "zone_tri_counts": {ZONE_NAMES_V3[z]: len(zone_tris[z]) for z in range(7)},
    }


if __name__ == "__main__":
    import argparse

    tmp_root = Path(tempfile.gettempdir()) / "bob-runs" / "groom"
    ap = argparse.ArgumentParser(description="Generate Plumb GPU Groom v3 Anchors & unpack SIREN weights")
    ap.add_argument("--glb", type=Path, default=DEFAULT_GLB)
    ap.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE)
    ap.add_argument("--siren-npz", type=Path, default=DEFAULT_SIREN_NPZ)
    ap.add_argument("--out", type=Path, default=tmp_root / "rooster_anchors.bin")
    ap.add_argument("--siren-out", type=Path, default=tmp_root / "siren_weights.bin")
    ap.add_argument("--species", choices=("rooster", "hen"), default="rooster")
    args = ap.parse_args()
    print(json.dumps({
        "anchors": generate_groom_anchors(args.glb, args.recipe, args.out, species=args.species),
        "siren": unpack_siren_npz(args.siren_npz, args.siren_out),
    }, indent=2))
