#!/usr/bin/env python3
"""Avian Plugin SIREN Micro-MLP Silk Tract Generator (7-Zone Stratified + 228KB CC0 SIREN).

Lives strictly inside `plugins/` (zero species logic in groom-core).
License: MIT / Apache-2.0.
"""
from __future__ import annotations

import math
import struct
import zipfile
from pathlib import Path

from groom_plugin_api import BaseMeshData, TractPrimitive

EXCLUDED_BONES = {"leg_l_shin", "leg_r_shin", "leg_l_tarsus", "leg_r_tarsus", "leg_l_toe", "leg_r_toe"}


def _smoothstep(e0: float, e1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - e0) / (1e-8 if abs(e1 - e0) < 1e-8 else (e1 - e0))))
    return t * t * (3.0 - 2.0 * t)


def _vnorm(v: tuple[float, float, float], fb: tuple[float, float, float] = (0.0, 1.0, 0.0)) -> tuple[float, float, float]:
    l = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (v[0] / l, v[1] / l, v[2] / l) if l > 1e-8 else fb


def _vcross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _pcg32(x: int) -> int:
    s = (x * 747796405 + 2891336453) & 0xFFFFFFFF
    w = (((s >> (((s >> 28) + 4) & 31)) ^ s) * 277803737) & 0xFFFFFFFF
    return ((w >> 22) ^ w) & 0xFFFFFFFF


def _hash01(a: int, b: int) -> float:
    return (_pcg32((a ^ _pcg32(b)) & 0xFFFFFFFF) & 0x00FFFFFF) / 16777216.0


def _classify_vert_zone(gname: str, pos: tuple[float, float, float], nrm: tuple[float, float, float], uv: tuple[float, float]) -> int:
    if gname in EXCLUDED_BONES or (uv[0] >= 0.595 and uv[1] >= 0.48):
        return -1
    x, y, z = pos[0], -pos[2], pos[1]
    if z < 0.120:
        return -1
    if gname == "head":
        if z > 0.436:
            return -1
        # Exclude ONLY the real compact bare eye ring + front lore/beak bridge (let fine copper feathers cover crown, temple & cheek!)
        dy, dz = (z - 0.404) / 0.018, (-y - 0.160) / 0.020
        if (dy * dy + dz * dz < 1.0) or (-y > 0.168 and z > 0.374):
            return -1
        return 0
    if gname in ("neck_01", "neck_02"):
        return -1 if (z > 0.374 and -y > 0.168) else 0
    if gname in ("wing_l_shoulder", "wing_l_elbow", "wing_l_wrist", "wing_r_shoulder", "wing_r_elbow", "wing_r_wrist"):
        return 4
    if gname in ("leg_l_thigh", "leg_r_thigh"):
        return 5
    if gname in ("tail_01", "tail_02"):
        return 6
    if gname in ("spine_02", "spine_01", "pelvis"):
        # Anatomical folded wing shield on lateral flank (Blender coords: x=lat, y=-gl_z, z=gl_y)
        gl_z, gl_y = -y, z
        wy_c = 0.232 + 0.28 * gl_z
        if abs(x) > 0.050 and -0.105 < gl_z < 0.092 and (wy_c - 0.048) < gl_y < (wy_c + 0.072):
            return 4
        if y > 0.005 and z > 0.242 and abs(x) < 0.068 and nrm[1] > 0.05: return 3
        if nrm[1] > 0.22 and z > 0.244 and y > -0.130: return 2
        if y < -0.020 and z > 0.151: return 1
        return 5
    return -1


def generate_siren_silk_tracts(
    mesh: BaseMeshData, v_jnames: list[str], p0_idx_cnt: int, mlp_npz: Path | None, total_count: int = 10800
) -> list[TractPrimitive]:
    """Generate 10,800 conformal silk tracts driven by 228KB CC0 SIREN Micro-MLP + 7-zone stratification."""
    n_p0_verts = len(v_jnames)
    v_zone = [_classify_vert_zone(v_jnames[i], mesh.positions[i], mesh.normals[i], mesh.uvs[i]) for i in range(n_p0_verts)]
    zone_tris: dict[int, list[tuple[int, float]]] = {z: [] for z in range(7)}
    for t in range(p0_idx_cnt // 3):
        i0, i1, i2 = mesh.indices[3 * t], mesh.indices[3 * t + 1], mesh.indices[3 * t + 2]
        if i0 >= n_p0_verts or i1 >= n_p0_verts or i2 >= n_p0_verts:
            continue
        z0 = v_zone[i0]
        if z0 < 0 or v_zone[i1] < 0 or v_zone[i2] < 0:
            continue
        p0, p1, p2 = mesh.positions[i0], mesh.positions[i1], mesh.positions[i2]
        c = _vcross((p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]), (p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]))
        area = 0.5 * math.sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2])
        if area > 1e-10:
            # Boost sampling density on crown/cheek/upper-neck so fine head micro-feathers are lush and seamless
            if z0 == 0 and (p0[1] + p1[1] + p2[1]) > 1.056:
                area *= 3.4
            zone_tris[z0].append((t, area))

    siren_guides: dict[int, list[tuple[tuple[float, float, float], tuple[float, float, float], float, float, float]]] = {z: [] for z in range(7)}
    if mlp_npz is not None and mlp_npz.is_file():
        order = ("W0.npy", "b0.npy", "W1.npy", "b1.npy", "W2.npy", "b2.npy", "W3.npy", "b3.npy")
        mats: dict[str, tuple[float, ...]] = {}
        with zipfile.ZipFile(mlp_npz, "r") as zf:
            for nm in order:
                blob = zf.read(nm)
                hlen = struct.unpack("<H", blob[8:10])[0]
                raw = blob[10 + hlen :]
                mats[nm] = struct.unpack(f"<{len(raw)//4}f", raw)
        W0, b0, W1, b1, W2, b2, W3, b3 = (mats[k] for k in order)

        def _eval_siren(p_gl, n_gl, z_id):
            pb = (p_gl[0] / 0.25, -p_gl[2] / 0.25, (p_gl[1] - 0.24) / 0.25)
            x: list[float] = []
            for k in range(4):
                fr = (1 << k) * math.pi
                x.extend((math.sin(fr * pb[0]), math.sin(fr * pb[1]), math.sin(fr * pb[2]),
                          math.cos(fr * pb[0]), math.cos(fr * pb[1]), math.cos(fr * pb[2])))
            x.extend((n_gl[0], -n_gl[2], n_gl[1]))
            x.extend(1.0 if k == z_id else 0.0 for k in range(7))
            h0 = [math.sin(1.8 * (b0[j] + sum(x[k] * W0[k * 160 + j] for k in range(34)))) for j in range(160)]
            h1 = [math.sin(1.8 * (b1[j] + sum(h0[k] * W1[k * 160 + j] for k in range(160)))) for j in range(160)]
            h2 = [math.sin(1.8 * (b2[j] + sum(h1[k] * W2[k * 160 + j] for k in range(160)))) for j in range(160)]
            o7 = [b3[j] + sum(h2[k] * W3[k * 7 + j] for k in range(160)) for j in range(7)]
            fl = (o7[0], o7[2], -o7[1])
            d = fl[0] * n_gl[0] + fl[1] * n_gl[1] + fl[2] * n_gl[2]
            fl = _vnorm((fl[0] - n_gl[0] * d, fl[1] - n_gl[1] * d, fl[2] - n_gl[2] * d), (0.0, -0.7, -0.7))
            return fl, max(0.035, min(0.095, o7[3] * 0.25)), max(0.06, min(0.16, o7[4] * 0.50)), max(0.016, min(0.068, o7[5] / 14.0))

        for z in range(7):
            tris = zone_tris[z]
            if not tris:
                continue
            step = max(1, len(tris) // 28)
            for ti, _ in tris[::step][:28]:
                i0, i1, i2 = mesh.indices[3 * ti], mesh.indices[3 * ti + 1], mesh.indices[3 * ti + 2]
                p = ((mesh.positions[i0][0] + mesh.positions[i1][0] + mesh.positions[i2][0]) / 3.0,
                     (mesh.positions[i0][1] + mesh.positions[i1][1] + mesh.positions[i2][1]) / 3.0,
                     (mesh.positions[i0][2] + mesh.positions[i1][2] + mesh.positions[i2][2]) / 3.0)
                n = _vnorm((mesh.normals[i0][0] + mesh.normals[i1][0] + mesh.normals[i2][0],
                            mesh.normals[i0][1] + mesh.normals[i1][1] + mesh.normals[i2][1],
                            mesh.normals[i0][2] + mesh.normals[i1][2] + mesh.normals[i2][2]))
                siren_guides[z].append((p, *_eval_siren(p, n, z)))

    zone_w = (0.22, 0.15, 0.09, 0.18, 0.24, 0.10, 0.02)
    zone_wid = (0.0110, 0.0185, 0.0180, 0.0148, 0.0210, 0.0185, 0.0165)
    zone_flex = (0.80, 0.15, 0.14, 0.85, 0.10, 0.15, 0.65)
    tracts: list[TractPrimitive] = []
    seed = 1337
    for z in range(7):
        tris, cnt = zone_tris[z], int(round(total_count * zone_w[z]))
        if not tris or cnt == 0:
            continue
        cdf: list[float] = []
        acc = 0.0
        for _, a in tris:
            acc += a; cdf.append(acc)
        guides = siren_guides[z]
        for k in range(cnt):
            r_t = (k + _hash01(k * 73 + z * 19, seed)) / cnt * acc
            lo, hi = 0, len(cdf) - 1
            while lo < hi:
                mid = (lo + hi) >> 1
                if cdf[mid] < r_t: lo = mid + 1
                else: hi = mid
            ti = tris[lo][0]
            i0, i1, i2 = mesh.indices[3 * ti], mesh.indices[3 * ti + 1], mesh.indices[3 * ti + 2]
            sq = math.sqrt(_hash01(k * 131 + 17, seed ^ (z * 0x9E3779B9)))
            bu, bv = 1.0 - sq, _hash01(k * 197 + 41, seed ^ (z * 0x85EBCA6B)) * sq
            bw = max(0.0, 1.0 - bu - bv)
            p0, p1, p2 = mesh.positions[i0], mesh.positions[i1], mesh.positions[i2]
            n0, n1, n2 = mesh.normals[i0], mesh.normals[i1], mesh.normals[i2]
            rp = (p0[0] * bw + p1[0] * bu + p2[0] * bv, p0[1] * bw + p1[1] * bu + p2[1] * bv, p0[2] * bw + p1[2] * bu + p2[2] * bv)
            bn = _vnorm((n0[0] * bw + n1[0] * bu + n2[0] * bv, n0[1] * bw + n1[1] * bu + n2[1] * bv, n0[2] * bw + n1[2] * bu + n2[2] * bv))
            if guides:
                g = min(guides, key=lambda q: (q[0][0] - rp[0]) ** 2 + (q[0][1] - rp[1]) ** 2 + (q[0][2] - rp[2]) ** 2)
                fl, lay, crv, flen = g[1], g[2], g[3], g[4]
            else:
                fl, lay, crv, flen = (0.0, -0.72, -0.68), 0.045, 0.10, 0.032
            d_fn = fl[0] * bn[0] + fl[1] * bn[1] + fl[2] * bn[2]
            tang = _vnorm((fl[0] - bn[0] * d_fn, fl[1] - bn[1] * d_fn, fl[2] - bn[2] * d_fn), (0.0, -0.7, -0.7))
            rnd0 = _hash01(k * 251 + 83, seed + z)
            rnd1 = _hash01(k * 389 + 29, seed + z * 17)
            if z == 3:
                # Organic silky saddle cascade: wide natural fan draping smoothly over rump & upper wing
                splay = (rnd1 - 0.5) * 0.34
                spine = _vnorm((tang[0] + bn[0] * 0.045 + splay, tang[1] - 0.32 - 0.14 * rnd0, tang[2] + bn[2] * 0.045 - 0.16), tang)
                crv, flen = 0.26 + 0.10 * rnd1, min(flen * (0.82 + 0.38 * rnd0), 0.058)
            elif z == 4:
                # Unmistakable 3-band folded wing: Bow (mahogany) -> Bar (steel-blue) -> Bay (broad rounded cinnamon primaries)
                side_s = 1.0 if rp[0] >= 0.0 else -1.0
                wy_c = 0.232 + 0.28 * rp[2]
                is_bay = rp[1] < (wy_c - 0.024)
                w_flow = (side_s * 0.02, -0.26 if is_bay else -0.22, -0.96)
                dw = w_flow[0] * bn[0] + w_flow[1] * bn[1] + w_flow[2] * bn[2]
                wt = _vnorm((w_flow[0] - bn[0] * dw, w_flow[1] - bn[1] * dw, w_flow[2] - bn[2] * dw), tang)
                lift_w = 0.038 if is_bay else 0.036
                spine = _vnorm((wt[0] * 0.92 + tang[0] * 0.08 + bn[0] * lift_w, wt[1] * 0.92 + tang[1] * 0.08 + bn[1] * lift_w, wt[2] * 0.92 + tang[2] * 0.08 + bn[2] * lift_w), wt)
                flen = min(flen * (0.90 if is_bay else 0.72), 0.042 if is_bay else 0.034)
                crv = 0.06 if is_bay else 0.05
            elif z in (1, 5):
                # Continuous low-contrast velvet charcoal breast/belly (zero sticker/scale contrast!)
                spine = _vnorm((tang[0] + bn[0] * 0.030, tang[1] + bn[1] * 0.030 - 0.06, tang[2] + bn[2] * 0.030), tang)
                flen, crv = min(flen * 0.72, 0.029), min(crv, 0.06)
            else:
                spine = _vnorm((tang[0] + bn[0] * (lay * 0.75), tang[1] + bn[1] * (lay * 0.75) - 0.05, tang[2] + bn[2] * (lay * 0.75)), tang)
                if z == 0:
                    t_hd = _smoothstep(0.336, 0.398, rp[1])
                    if t_hd > 0.01:
                        # Smooth organic gradient from crown/cheek micro-feathers into flowing golden-copper hackles (zero horizontal seam!)
                        h_flow = (0.04 * (1.0 if rp[0] >= 0.0 else -1.0), -0.58, -0.81)
                        dh = h_flow[0] * bn[0] + h_flow[1] * bn[1] + h_flow[2] * bn[2]
                        ht = _vnorm((h_flow[0] - bn[0] * dh, h_flow[1] - bn[1] * dh, h_flow[2] - bn[2] * dh), tang)
                        bl_f = (tang[0] * (1.0 - t_hd) + ht[0] * t_hd, tang[1] * (1.0 - t_hd) + ht[1] * t_hd, tang[2] * (1.0 - t_hd) + ht[2] * t_hd)
                        spine = _vnorm((bl_f[0] + bn[0] * 0.038, bl_f[1] + bn[1] * 0.038 - 0.05 * (1.0 - t_hd), bl_f[2] + bn[2] * 0.038), tang)
                        flen = min(flen, 0.046) * (1.0 - t_hd) + 0.015 * t_hd
                        crv = crv * (1.0 - t_hd) + 0.06 * t_hd
                    else:
                        flen = min(flen * (0.76 + 0.24 * _smoothstep(0.275, 0.336, rp[1])), 0.046)
            # Strict conformal outward clamp: NEVER let any feather plunge into the body mesh!
            nd = spine[0] * bn[0] + spine[1] * bn[1] + spine[2] * bn[2]
            if nd < 0.036:
                spine = _vnorm((spine[0] + bn[0] * (0.036 - nd), spine[1] + bn[1] * (0.036 - nd), spine[2] + bn[2] * (0.036 - nd)), tang)
            elif nd > 0.095:
                spine = _vnorm((spine[0] - bn[0] * (nd - 0.095), spine[1] - bn[1] * (nd - 0.095), spine[2] - bn[2] * (nd - 0.095)), tang)
            sc = 0.88 + 0.22 * rnd0
            if z == 0:
                col_fade = _smoothstep(0.270, 0.335, rp[1])
                t_hd = _smoothstep(0.342, 0.398, rp[1])
                slot = 0.0 if rp[1] > 0.368 else 1.0
                base_t = (0.72 + 0.32 * col_fade, 0.56 + 0.36 * col_fade, 0.44 + 0.34 * col_fade)
                crown_t = (0.66, 0.36, 0.17)
                tint = (base_t[0] * (1.0 - t_hd) + crown_t[0] * t_hd, base_t[1] * (1.0 - t_hd) + crown_t[1] * t_hd, base_t[2] * (1.0 - t_hd) + crown_t[2] * t_hd)
                sc *= (1.0 - 0.34 * t_hd)
                irid = 0.0
            elif z in (1, 5):
                # Continuous velvety obsidian-charcoal breast (low neighbor contrast, subtle copper collar)
                cw = _smoothstep(0.240, 0.308, rp[1]) * _smoothstep(0.02, 0.12, rp[2]) * 0.45
                slot, irid = 2.0, 0.0
                tint = (0.82 + (1.24 - 0.82) * cw, 0.80 + (0.92 - 0.80) * cw, 0.82 + (0.68 - 0.82) * cw)
            elif z == 2:
                slot, tint, irid = 4.0, (0.68, 0.38, 0.20), 0.0
            elif z == 3:
                slot, tint, irid = 3.0, (0.78, 0.54, 0.36), 0.0
            elif z == 4:
                wy_c = 0.232 + 0.28 * rp[2]
                if abs(rp[1] - (wy_c - 0.010)) < 0.020 and rp[2] < 0.030:
                    # Distinct glossy steel-blue / petrol-blue wing bar (slot 5 neutral dark teal-blue base!)
                    slot, tint, irid = 5.0, (0.28, 0.62, 0.96), 0.28
                elif rp[1] >= (wy_c + 0.010):
                    # Upper wing bow: rich deep chestnut-mahogany
                    slot, tint, irid = 4.0, (0.58, 0.22, 0.09), 0.0
                else:
                    # Lower wing bay / folded primaries: smooth warm cinnamon-brown shield
                    slot, tint, irid = 4.0, (0.76, 0.42, 0.16), 0.0
            else:
                slot, tint, irid = 5.0, (0.66, 0.72, 0.74), 0.15
            v_jit = (0.97 + 0.06 * rnd0) if z in (1, 5) else (0.92 + 0.16 * rnd0)
            tracts.append(TractPrimitive(
                layer_id=z * 10,
                root=(rp[0] + bn[0] * 0.0008, rp[1] + bn[1] * 0.0008, rp[2] + bn[2] * 0.0008),
                length=flen * sc, direction=spine, width=zone_wid[z] * sc, body_nrm=bn,
                arch=crv * (0.90 + 0.20 * rnd0),
                tint=(tint[0] * v_jit, tint[1] * v_jit, tint[2] * v_jit),
                irid_strength=slot + irid, flex=zone_flex[z],
            ))
    return tracts
