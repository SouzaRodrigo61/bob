#!/usr/bin/env python3
"""Plumb GPU Groom Recipe Parser & Stratified Barycentric RootAnchor Generator.

Parses rooster_groom.groom.pipe, reads rooster_pr111.glb (pure Python stdlib,
zero numpy/PIL dependency), classifies every triangle into anatomical zones with
STRICT exclusion of comb, wattles, beak, eyes, bare red face patch, tarsus, toes,
and emits compact 32B RootAnchor buffers for LOD 0 (12k) and LOD 1 (3k).
License: MIT / Apache-2.0.
"""
from __future__ import annotations

import json
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_GLB = Path(
    "/Users/rodrigosouza/Library/Application Support/orca/chat-scratch/"
    "20be8cfed94881edf31f131a146600d1/viewer3d-pr111/assets/rooster_pr111.glb"
)
DEFAULT_RECIPE = Path(__file__).resolve().parent / "rooster_groom.groom.pipe"


@dataclass(frozen=True)
class GroomZone:
    name: str
    zone_id: int
    atlas_slot: int
    weight: float
    length_m: float
    width_m: float
    pitch_deg: float
    arch: float
    splay_deg: float
    tint_rgb: tuple[float, float, float]


@dataclass(frozen=True)
class GroomRecipe:
    name: str
    tier0_max_m: float
    tier0_count: int
    tier1_max_m: float
    tier1_count: int
    gravity: float
    wind_strength: float
    wind_freq: float
    piloerection: float
    collision_push: float
    normal_transfer: float
    root_ao: float
    sss_strength: float
    kajiya_kay: float
    alpha_cutoff: float
    zones: tuple[GroomZone, ...]


def _parse_hex_rgb(h: str) -> tuple[float, float, float]:
    s = h.strip().lstrip("#")
    return (int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0)


def _parse_kwargs(arg_str: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for m in re.finditer(r'([a-zA-Z0-9_]+)\s*=\s*("([^"]*)"|#[0-9a-fA-F]{6}|[^,\s\)]+)', arg_str):
        val = m.group(3) if m.group(3) is not None else m.group(2)
        out[m.group(1)] = val
    return out


def parse_groom_pipe(path: Path = DEFAULT_RECIPE) -> GroomRecipe:
    text = path.read_text(encoding="utf-8")
    name = "rooster_heritage_v1"
    m_name = re.search(r'groom\("([^"]+)"\)', text)
    if m_name:
        name = m_name.group(1)

    lod_kv = _parse_kwargs(re.search(r"lod\(([^)]+)\)", text).group(1))  # type: ignore[union-attr]
    phys_kv = _parse_kwargs(re.search(r"physics\(([^)]+)\)", text).group(1))  # type: ignore[union-attr]
    shd_kv = _parse_kwargs(re.search(r"shading\(([^)]+)\)", text).group(1))  # type: ignore[union-attr]

    zones: list[GroomZone] = []
    for zm in re.finditer(r'zone\("([^"]+)",\s*([^)]+)\)', text):
        kv = _parse_kwargs(zm.group(2))
        zones.append(
            GroomZone(
                name=zm.group(1),
                zone_id=int(kv["id"]),
                atlas_slot=int(kv["atlas_slot"]),
                weight=float(kv["weight"]),
                length_m=float(kv["length_m"]),
                width_m=float(kv["width_m"]),
                pitch_deg=float(kv["pitch_deg"]),
                arch=float(kv["arch"]),
                splay_deg=float(kv["splay_deg"]),
                tint_rgb=_parse_hex_rgb(kv["tint"]),
            )
        )
    zones.sort(key=lambda z: z.zone_id)
    return GroomRecipe(
        name=name,
        tier0_max_m=float(lod_kv["tier0_max_m"]),
        tier0_count=int(lod_kv["tier0_count"]),
        tier1_max_m=float(lod_kv["tier1_max_m"]),
        tier1_count=int(lod_kv["tier1_count"]),
        gravity=float(phys_kv["gravity"]),
        wind_strength=float(phys_kv["wind_strength"]),
        wind_freq=float(phys_kv["wind_freq"]),
        piloerection=float(phys_kv["piloerection"]),
        collision_push=float(phys_kv["collision_push"]),
        normal_transfer=float(shd_kv["normal_transfer"]),
        root_ao=float(shd_kv["root_ao"]),
        sss_strength=float(shd_kv["sss_strength"]),
        kajiya_kay=float(shd_kv["kajiya_kay"]),
        alpha_cutoff=float(shd_kv["alpha_cutoff"]),
        zones=tuple(zones),
    )


def _read_glb_accessor(g: dict[str, Any], bin_data: bytes, acc_idx: int) -> list[tuple[Any, ...]]:
    acc = g["accessors"][acc_idx]
    bv = g["bufferViews"][acc["bufferView"]]
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    fmt_map = {5121: "B", 5123: "H", 5125: "I", 5126: "f"}
    cnt_map = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    k = cnt_map[acc["type"]]
    fch = fmt_map[acc["componentType"]]
    fmt = "<" + fch * k
    sz = struct.calcsize(fmt)
    return [struct.unpack_from(fmt, bin_data, off + i * sz) for i in range(acc["count"])]


def _classify_triangle(
    prim_idx: int,
    c: tuple[float, float, float],
    n: tuple[float, float, float],
    uv: tuple[float, float],
) -> int:
    """Return zone_id 0..5, or -1 if bare skin/comb/wattle/beak/eye/tarsus/toe."""
    if prim_idx == 2:
        return -1  # olho_cornea
    x, y, z = c
    nx, ny, nz = n
    u, v = uv

    if prim_idx == 1:
        # Tail prim: ONLY sleek low-profile coverts right at the lower side tail root (0 spikes at saddle junction!)
        if z > -0.148 and z < -0.105 and y < 0.305 and y > 0.258:
            return 5
        return -1

    # prim_idx == 0 (corpo_atlas_2k): exact UV exclusion of comb/wattle/beak/tarsus/toes
    if u >= 0.595:
        if v < 0.48:
            # Wing mesh (aid == 3): zone 4
            return 4
        return -1  # tarsus (0.48..0.66), toes (0.66..0.77), comb/wattle/beak/claws (>=0.77)

    # Inside AvianBody (u < 0.595):
    # Exclude lower drumstick/hock transition into bare tarsus
    if y < 0.132:
        return -1
    # Organic elliptical exclusion around bare red eye/cheek/beak/wattle (eliminates straight vertical cut!)
    eye_dx = (abs(x) - 0.020) / 0.022
    eye_dy = (y - 0.428) / 0.034
    eye_dz = (z - 0.156) / 0.038
    cheek_r2 = eye_dy * eye_dy + eye_dz * eye_dz + max(0.0, eye_dx) * 0.4
    # Subtle organic wobble along face border
    face_jit = 0.12 * math.sin(y * 140.0 + x * 95.0)
    if z > 0.152 and y > 0.380:
        return -1
    if cheek_r2 < (0.82 + face_jit) and z > 0.124:
        return -1
    # Exclude throat wattle attachment pocket right under beak
    if z > 0.138 and y > 0.362 and abs(x) < 0.024 and nz > 0.30:
        return -1

    # Exclude body skin occluded directly behind the folded wing (prevents saddle tips poking through wing bar!)
    if abs(x) > 0.052 and 0.215 < y < 0.288 and -0.140 < z < 0.025:
        return -1

    # Zone 0: Crown, ear-covert & cheek-margin micro-feathers
    if y >= 0.392 or (y >= 0.372 and z > 0.105):
        return 0
    # Zone 1: Neck hackles (collar & full neck cascading down to chest/shoulders)
    if y >= 0.305 and z > 0.015:
        return 1
    # Zone 3: Back & saddle cascade (extends cleanly to tail root so golden saddle drapes over tail base!)
    if (y >= 0.272 and z <= 0.025 and ny > -0.18) or (y >= 0.242 and z < -0.050 and ny > 0.0):
        return 3
    # Zone 2: Chest, flanks, belly, thighs
    return 2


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
) -> dict[str, Any]:
    """Generate stratified area-weighted 32B RootAnchors for LOD 0 and LOD 1.

    Binary format written to out_path:
      Header (16 bytes): magic="BGMR", version=1, count_lod0 (u32), count_lod1 (u32)
      Followed by (count_lod0 + count_lod1) * 32B RootAnchor records:
        <IfffffII  (tri_id, bary_u, bary_v, scale, pitch, yaw, zone_id, seed)
    Notice tri_id indexes into the flattened triangle list of prim0 followed by prim1!
    """
    recipe = parse_groom_pipe(recipe_path)
    with glb_path.open("rb") as f:
        f.read(12)
        clen, _ = struct.unpack("<I4s", f.read(8))
        g = json.loads(f.read(clen))
        blen, _ = struct.unpack("<I4s", f.read(8))
        bin_data = f.read(blen)

    # Collect triangles per zone across prim 0 and prim 1 (prim 2 is eyes -> skipped)
    zone_tris: dict[int, list[tuple[int, float]]] = {z.zone_id: [] for z in recipe.zones}
    tri_offset = 0
    for pi in (0, 1):
        pr = g["meshes"][0]["primitives"][pi]
        pos = _read_glb_accessor(g, bin_data, pr["attributes"]["POSITION"])
        nrm = _read_glb_accessor(g, bin_data, pr["attributes"]["NORMAL"])
        uv = _read_glb_accessor(g, bin_data, pr["attributes"]["TEXCOORD_0"])
        idx = [x[0] for x in _read_glb_accessor(g, bin_data, pr["indices"])]
        ntris = len(idx) // 3
        for t in range(ntris):
            i0, i1, i2 = idx[3 * t], idx[3 * t + 1], idx[3 * t + 2]
            p0, p1, p2 = pos[i0], pos[i1], pos[i2]
            c = ((p0[0] + p1[0] + p2[0]) / 3.0, (p0[1] + p1[1] + p2[1]) / 3.0, (p0[2] + p1[2] + p2[2]) / 3.0)
            n0, n1, n2 = nrm[i0], nrm[i1], nrm[i2]
            nx, ny, nz = n0[0] + n1[0] + n2[0], n0[1] + n1[1] + n2[1], n0[2] + n1[2] + n2[2]
            nl = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
            cn = (nx / nl, ny / nl, nz / nl)
            u0, u1, u2 = uv[i0], uv[i1], uv[i2]
            cuv = ((u0[0] + u1[0] + u2[0]) / 3.0, (u0[1] + u1[1] + u2[1]) / 3.0)
            zid = _classify_triangle(pi, c, cn, cuv)
            if zid < 0:
                continue
            e1 = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
            e2 = (p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2])
            cx = e1[1] * e2[2] - e1[2] * e2[1]
            cy = e1[2] * e2[0] - e1[0] * e2[2]
            cz = e1[0] * e2[1] - e1[1] * e2[0]
            area = 0.5 * math.sqrt(cx * cx + cy * cy + cz * cz)
            if area > 1e-10:
                zone_tris[zid].append((tri_offset + t, area))
        tri_offset += ntris

    def _sample_tier(total_count: int, tier_seed: int, scale_mult: float) -> bytes:
        buf = bytearray()
        w_sum = sum(z.weight for z in recipe.zones)
        allocated = 0
        counts: list[int] = []
        for idx_z, z in enumerate(recipe.zones):
            if idx_z == len(recipe.zones) - 1:
                cnt = max(0, total_count - allocated)
            else:
                cnt = int(round(total_count * (z.weight / max(w_sum, 1e-6))))
                allocated += cnt
            counts.append(cnt)

        for z, cnt in zip(recipe.zones, counts):
            tris = zone_tris[z.zone_id]
            if not tris or cnt == 0:
                continue
            cdf: list[float] = []
            acc = 0.0
            for _, a in tris:
                acc += a
                cdf.append(acc)
            # Stratified low-discrepancy area sampling (even coverage, zero clumping gaps)
            pitch_rad = math.radians(z.pitch_deg)
            splay_rad = math.radians(z.splay_deg)
            for k in range(cnt):
                r_tri = (k + _hash01(k * 73 + z.zone_id * 19, tier_seed)) / float(cnt) * acc
                # Binary search CDF
                lo, hi = 0, len(cdf) - 1
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if cdf[mid] < r_tri:
                        lo = mid + 1
                    else:
                        hi = mid
                tri_id = tris[lo][0]
                r1 = _hash01(k * 131 + 17, tier_seed ^ (z.zone_id * 0x9E3779B9))
                r2 = _hash01(k * 197 + 41, tier_seed ^ (z.zone_id * 0x85EBCA6B))
                sq = math.sqrt(r1)
                bu = 1.0 - sq
                bv = r2 * sq
                r3 = _hash01(k * 251 + 83, tier_seed + 7)
                r4 = _hash01(k * 313 + 11, tier_seed + 19)
                r5 = _hash01(k * 389 + 29, tier_seed + 37)
                sc = (0.84 + 0.32 * r3) * scale_mult
                pitch = pitch_rad * (0.78 + 0.44 * r4)
                yaw = (r5 * 2.0 - 1.0) * splay_rad
                aseed = _pcg32((k * 1664525 + z.zone_id * 1013904223 + tier_seed) & 0xFFFFFFFF)
                buf += struct.pack("<IfffffII", tri_id, bu, bv, sc, pitch, yaw, z.zone_id, aseed)
        return bytes(buf)

    b0 = _sample_tier(recipe.tier0_count, seed, 1.0)
    b1 = _sample_tier(recipe.tier1_count, seed ^ 0x517CC1B7, 1.72)
    n0 = len(b0) // 32
    n1 = len(b1) // 32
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
        "zone_tri_counts": {z.name: len(zone_tris[z.zone_id]) for z in recipe.zones},
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Generate Plumb GPU Groom RootAnchors from rooster_pr111.glb")
    ap.add_argument("--glb", type=Path, default=DEFAULT_GLB)
    ap.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE)
    ap.add_argument("--out", type=Path, default=Path("/tmp/bob-runs/groom/rooster_anchors.bin"))
    args = ap.parse_args()
    info = generate_groom_anchors(args.glb, args.recipe, args.out)
    print(json.dumps(info, indent=2))
