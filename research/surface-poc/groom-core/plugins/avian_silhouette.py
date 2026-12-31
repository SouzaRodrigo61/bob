#!/usr/bin/env python3
"""Avian Plugin Geometry Helper — Real PR #116/117 56K GLB Loader, 1:1 Silhouette, 86-Blade Tail & SIREN.

Lives strictly inside `plugins/` (zero species logic in groom-core).
License: MIT / Apache-2.0.
"""
from __future__ import annotations

import json
import math
import struct
import zipfile
from pathlib import Path
from typing import Any

from groom_plugin_api import BaseMeshData, TractPrimitive
from groom_proxy_cage import ProxyCageMesh, compute_smooth_normals

BG_OTHER, BG_HEAD, BG_NECK = 0, 1, 2
BG_WING_L, BG_WING_R = 3, 4
BG_THIGH_L, BG_THIGH_R = 5, 6
BG_LEG_L, BG_LEG_R = 7, 8
BG_TOE_L, BG_TOE_R = 9, 10
BG_SPINE, BG_TAIL = 11, 12
EXCLUDED_BONES = {"leg_l_shin", "leg_r_shin", "leg_l_tarsus", "leg_r_tarsus", "leg_l_toe", "leg_r_toe"}


def _smoothstep(e0: float, e1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - e0) / (1e-8 if abs(e1 - e0) < 1e-8 else (e1 - e0))))
    return t * t * (3.0 - 2.0 * t)


def _gauss(x: float, mu: float, sig: float) -> float:
    d = (x - mu) / max(sig, 1e-8)
    return math.exp(-0.5 * d * d)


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


def _classify_joint(n: str) -> int:
    if n == "head": return BG_HEAD
    if n in ("neck_01", "neck_02"): return BG_NECK
    if n in ("wing_l_shoulder", "wing_l_elbow", "wing_l_wrist"): return BG_WING_L
    if n in ("wing_r_shoulder", "wing_r_elbow", "wing_r_wrist"): return BG_WING_R
    if n == "leg_l_thigh": return BG_THIGH_L
    if n == "leg_r_thigh": return BG_THIGH_R
    if n == "leg_l_toe": return BG_TOE_L
    if n == "leg_r_toe": return BG_TOE_R
    if n in ("leg_l_tarsus", "leg_l_shin"): return BG_LEG_L
    if n in ("leg_r_tarsus", "leg_r_shin"): return BG_LEG_R
    if n in ("spine_01", "spine_02", "pelvis"): return BG_SPINE
    if n in ("tail_01", "tail_02"): return BG_TAIL
    return BG_OTHER


def _read_glb(glb_path: Path) -> tuple[dict[str, Any], bytes]:
    raw = glb_path.read_bytes()
    jlen = struct.unpack_from("<I", raw, 12)[0]
    g = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    return g, raw[20 + jlen + 8 :]


def _read_acc(g: dict[str, Any], bin_data: bytes, acc_idx: int) -> list[tuple[Any, ...]]:
    acc = g["accessors"][acc_idx]
    bv = g["bufferViews"][acc["bufferView"]]
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    fmt = "<" + {5121: "B", 5123: "H", 5125: "I", 5126: "f"}[acc["componentType"]] * {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
    sz = struct.calcsize(fmt)
    return [struct.unpack_from(fmt, bin_data, off + i * sz) for i in range(acc["count"])]


def extract_glb_pbr_textures(glb_path: Path, out_dir: Path) -> dict[str, Path]:
    """Extract embedded 2K Albedo/Normal/ORM PNGs from PR #116/117 GLB into out_dir."""
    g, bin_data = _read_glb(glb_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    bvs = g.get("bufferViews", [])
    imgs = g.get("images", [])
    texs = g.get("textures", [])
    mats = g.get("materials", [])
    result: dict[str, Path] = {}
    if not mats or not texs or not imgs:
        return result
    m0 = mats[0]
    slots = {
        "alb": m0.get("pbrMetallicRoughness", {}).get("baseColorTexture", {}).get("index"),
        "nrm": m0.get("normalTexture", {}).get("index"),
        "orm": m0.get("pbrMetallicRoughness", {}).get("metallicRoughnessTexture", {}).get("index"),
    }
    for key, ti in slots.items():
        if ti is None or ti >= len(texs):
            continue
        si = texs[ti].get("source")
        if si is None or si >= len(imgs):
            continue
        bvi = imgs[si].get("bufferView")
        if bvi is None or bvi >= len(bvs):
            continue
        bv = bvs[bvi]
        off = bv.get("byteOffset", 0)
        blob = bin_data[off : off + bv["byteLength"]]
        p = out_dir / f"base_{key}.png"
        p.write_bytes(blob)
        result[key] = p
    return result


def _append_dense_tail_86(mesh: BaseMeshData) -> None:
    """Exact port of PR #117 append_dense_tail_v3: 18 rectrices + 20 sickles + 48 coverts = 86 wide blades."""
    rump = (0.0, 0.095, 0.245)  # Blender Z-up

    def add_blade(root, length, pitch_deg, yaw_deg, droop, splay_x, side_sign, width, camber, n_seg, layer_ao):
        pitch, yaw = math.radians(pitch_deg), math.radians(yaw_deg)
        dy, dz, dx = math.cos(pitch) * math.cos(yaw), math.sin(pitch), math.cos(pitch) * math.sin(yaw)
        pts = [
            (
                root[0] + length * (dx * t + splay_x * (t ** 1.40)),
                root[1] + length * (dy * t + 0.20 * droop * (t ** 1.45) - 0.12 * droop * (t ** 3)),
                root[2] + length * (dz * t - 1.24 * droop * (t ** 2.05)),
            )
            for t in (s / (n_seg - 1) for s in range(n_seg))
        ]
        pn = _vnorm((side_sign * math.cos(yaw), -side_sign * math.sin(yaw), 0.18))
        out_h = _vnorm((side_sign * 0.88, 0.10, 0.46))
        tang, side, up = [], [], []
        dot_sum = 0.0
        for s in range(n_seg):
            a, b = (pts[s], pts[s + 1]) if s + 1 < n_seg else (pts[s - 1], pts[s])
            t_v = _vnorm((b[0] - a[0], b[1] - a[1], b[2] - a[2]))
            sd_v = _vnorm(_vcross(pn, t_v))
            up_v = _vnorm(_vcross(t_v, sd_v))
            tang.append(t_v); side.append(sd_v); up.append(up_v)
            dot_sum += up_v[0] * out_h[0] + up_v[1] * out_h[1] + up_v[2] * out_h[2]
        if dot_sum < 0.0:
            side = [(-v[0], -v[1], -v[2]) for v in side]
            up = [(-v[0], -v[1], -v[2]) for v in up]

        vbase = len(mesh.positions)
        k_lat = (-1.0, -0.5, 0.0, 0.5, 1.0)
        k_arc = (0.0, 0.75, 1.0, 0.75, 0.0)
        k_thk = (0.35, 1.0, 1.0, 1.0, 0.35)
        tag = f"tail_blade:{layer_ao:.3f}"
        for face in (0, 1):
            for s in range(n_seg):
                t = s / (n_seg - 1)
                prof = (max(math.sin(math.pi * t), 0.0)) ** 0.42
                if s == 0: prof = 0.52
                elif s == 1: prof = max(prof, 0.78)
                elif s == n_seg - 1: prof = 0.06
                hw, rh, th = 0.5 * width * prof, width * camber * prof, 0.0022 * (0.35 + 0.65 * prof)
                for k in range(5):
                    px = pts[s][0] + side[s][0] * (k_lat[k] * hw) + up[s][0] * (k_arc[k] * rh - (k_thk[k] * th if face else 0.0))
                    py = pts[s][1] + side[s][1] * (k_lat[k] * hw) + up[s][1] * (k_arc[k] * rh - (k_thk[k] * th if face else 0.0))
                    pz = pts[s][2] + side[s][2] * (k_lat[k] * hw) + up[s][2] * (k_arc[k] * rh - (k_thk[k] * th if face else 0.0))
                    ln = _vnorm((up[s][0] + side[s][0] * (k_lat[k] * 0.48), up[s][1] + side[s][1] * (k_lat[k] * 0.48), up[s][2] + side[s][2] * (k_lat[k] * 0.48)))
                    n_bl = _vnorm((up[s][0] * 0.62 + ln[0] * 0.38, up[s][1] * 0.62 + ln[1] * 0.38, up[s][2] * 0.62 + ln[2] * 0.38))
                    if face: n_bl = (-n_bl[0], -n_bl[1], -n_bl[2])
                    mesh.positions.append((px, pz, -py))
                    mesh.normals.append((n_bl[0], n_bl[2], -n_bl[1]))
                    mesh.uvs.append((k * 0.25, t))
                    mesh.part_tags.append(tag)
        off = n_seg * 5
        for s in range(n_seg - 1):
            b = vbase + s * 5
            for k in range(4):
                mesh.indices.extend((b + k, b + k + 5, b + k + 6, b + k, b + k + 6, b + k + 1))
                bb = b + off
                mesh.indices.extend((bb + k, bb + k + 1, bb + k + 6, bb + k, bb + k + 6, bb + k + 5))

    for l in (0, 1):
        yo, zo, ls, wd, nk = (0.009, -0.008, 0.94, 0.046, 4) if l else (0.0, 0.004, 1.0, 0.048, 5)
        for s in (-1.0, 1.0):
            for k in range(nk):
                u = k / max(1, nk - 1)
                r = (rump[0] + s * (0.005 + 0.018 * u), rump[1] + yo + 0.006 * u, rump[2] + zo + 0.022 * (1 - u) - 0.020 * u)
                add_blade(r, (0.188 - 0.042 * u) * ls, 54.0 - 26.0 * u - 3.0 * l, s * (6.0 + 9.0 * u + 2.5 * l), 0.42 + 0.14 * (1 - u), s * 0.028, s, wd, 0.12, 9, 0.58 if l else 0.48)
    for s in (-1.0, 1.0):
        add_blade((rump[0] + s * 0.004, rump[1] - 0.006, rump[2] + 0.024), 0.305, 75.0, s * 3.0, 1.02, s * 0.024, s, 0.046, 0.16, 13, 1.00)
        for k in range(4):
            u = k / 3.0
            add_blade((rump[0] + s * (0.008 + 0.015 * u), rump[1] - 0.008 + 0.009 * u, rump[2] + 0.022 - 0.014 * u),
                      0.278 - 0.042 * u, 69.0 - 14.0 * u, s * (6.0 + 7.0 * u), 0.92 - 0.10 * u, s * (0.026 + 0.012 * u), s, 0.042 - 0.002 * u, 0.15, 12, 0.94 - 0.12 * u)
        for k in range(5):
            u = k / 4.0
            add_blade((rump[0] + s * (0.014 + 0.020 * u), rump[1] - 0.010 + 0.012 * u, rump[2] + 0.014 - 0.022 * u),
                      0.200 - 0.040 * u, 54.0 - 20.0 * u, s * (8.5 + 8.0 * u), 0.72 - 0.08 * u, s * (0.028 + 0.012 * u), s, 0.038 - 0.002 * u, 0.14, 10, 0.80 - 0.14 * u)
    for row in (0, 1):
        for s in (-1.0, 1.0):
            for k in range(12):
                u = k / 11.0
                ang = math.radians(-58.0 + 120.0 * u)
                rr = 0.038 + 0.007 * row
                r = (rump[0] + s * (rr * math.cos(ang) * 0.85 + 0.004), rump[1] - 0.022 + 0.014 * row, rump[2] + rr * math.sin(ang) * 0.80)
                add_blade(r, 0.104 - 0.014 * row + 0.014 * math.sin(math.pi * u), 42.0 * math.sin(ang) + 22.0, s * (10.0 + 12.0 * math.cos(ang)),
                          0.50 + 0.10 * (1 - u), s * 0.028, s, 0.024, 0.13, 6, 0.72 if row else 0.62)


def load_hero_rooster_glb(glb_path: Path) -> tuple[BaseMeshData, list[str], int]:
    """Load real 56K PR #116/117 GLB (prim 0 body + prim 2 eyes), apply 1:1 silhouette & 86-blade tail."""
    g, bin_data = _read_glb(glb_path)
    skin_joints = g.get("skins", [{}])[0].get("joints", [])
    joint_names = [g["nodes"][j].get("name", "") for j in skin_joints]
    prims = g["meshes"][0]["primitives"]

    mesh = BaseMeshData()
    groups: list[int] = []
    v_jnames: list[str] = []
    p0_idx_cnt = 0

    for pi in (0, 2):
        if pi >= len(prims):
            continue
        pr = prims[pi]
        attrs = pr["attributes"]
        pos_l = _read_acc(g, bin_data, attrs["POSITION"])
        nrm_l = _read_acc(g, bin_data, attrs["NORMAL"])
        uv_l = _read_acc(g, bin_data, attrs["TEXCOORD_0"]) if "TEXCOORD_0" in attrs else [(0.0, 0.0)] * len(pos_l)
        j_l = _read_acc(g, bin_data, attrs["JOINTS_0"]) if "JOINTS_0" in attrs else None
        w_l = _read_acc(g, bin_data, attrs["WEIGHTS_0"]) if "WEIGHTS_0" in attrs else None
        idx_l = [int(x[0]) for x in _read_acc(g, bin_data, pr["indices"])]

        vbase = len(mesh.positions)
        for i in range(len(pos_l)):
            jn = ""
            bg = BG_HEAD if pi == 2 else BG_OTHER
            if j_l is not None and w_l is not None:
                bk = max(range(4), key=lambda k: w_l[i][k])
                ji = int(j_l[i][bk])
                if 0 <= ji < len(joint_names) and w_l[i][bk] > 0.0:
                    jn = joint_names[ji]
                    bg = _classify_joint(jn)
            mesh.positions.append((float(pos_l[i][0]), float(pos_l[i][1]), float(pos_l[i][2])))
            mesh.normals.append((float(nrm_l[i][0]), float(nrm_l[i][1]), float(nrm_l[i][2])))
            mesh.uvs.append((float(uv_l[i][0]), float(uv_l[i][1])))
            mesh.part_tags.append("eye" if pi == 2 else "body")
            groups.append(bg)
            v_jnames.append(jn)
        mesh.indices.extend(vbase + x for x in idx_l)
        if pi == 0:
            p0_idx_cnt = len(idx_l)

    # Exact PR #117 1:1 silhouette deformation (Blender Z-up -> glTF Y-up)
    bl: list[tuple[float, float, float]] = []
    zmin = 1e9
    for i, p in enumerate(mesh.positions):
        vx, vy, vz = p[0], -p[2], p[1]
        x, y, z = vx, vy, vz
        bg = groups[i]
        is_eye = mesh.part_tags[i] == "eye"
        is_head, is_wing = (bg == BG_HEAD), (bg in (BG_WING_L, BG_WING_R))
        is_leg_l, is_leg_r = (bg in (BG_LEG_L, BG_TOE_L)), (bg in (BG_LEG_R, BG_TOE_R))
        is_toe, is_thigh = (bg in (BG_TOE_L, BG_TOE_R)), (bg in (BG_THIGH_L, BG_THIGH_R))

        leg_shorten = 0.024
        z -= leg_shorten * _smoothstep(0.012, 0.128, vz)
        if (is_leg_l or is_leg_r) and not is_toe and 0.008 < vz < 0.125:
            ss = 1.0 if is_leg_l else -1.0
            x = ss * 0.041 + (x - ss * 0.041) * 1.24
            y = 0.019 + (y - 0.019) * 1.24
        if is_toe:
            ss = 1.0 if is_leg_l else -1.0
            z *= 1.24
            x = ss * 0.042 + (x - ss * 0.042) * 1.14
        if not is_head:
            w_ch = _smoothstep(0.02, -0.14, vy) * _gauss(vz, 0.250, 0.072)
            y -= 0.020 * w_ch; x *= 1.0 + 0.18 * w_ch
            w_bl = _gauss(vy, -0.040, 0.105) * _smoothstep(0.285, 0.165, vz) * _smoothstep(0.112, 0.152, vz)
            z -= 0.024 * w_bl; x *= 1.0 + 0.16 * w_bl
            if is_thigh:
                w_th = _smoothstep(0.115, 0.185, vz)
                cx_t = (1.0 if x >= 0.0 else -1.0) * 0.046
                x = cx_t + (x - cx_t) * (1.0 + 0.24 * w_th)
                y = 0.010 + (y - 0.010) * (1.0 + 0.22 * w_th)
                z -= 0.010 * w_th
            w_nk = _gauss(vz, 0.335, 0.048) * _smoothstep(0.415, 0.380, vz) * _smoothstep(-0.02, -0.10, vy)
            x *= 1.0 + 0.24 * w_nk; y = -0.130 + (y + 0.130) * (1.0 + 0.20 * w_nk)
            w_np = _gauss(vz, 0.315, 0.036) * _gauss(vy, -0.085, 0.045)
            z += 0.018 * w_np; y += 0.012 * w_np
        if is_wing:
            wy_r, w_sh = _smoothstep(0.005, 0.195, vy), _smoothstep(0.030, -0.085, vy)
            y -= 0.084 * (wy_r ** 1.12); x *= 0.84 - 0.07 * w_sh - 0.12 * wy_r
            z -= 0.024 * _smoothstep(0.250, 0.312, vz) + 0.022 * (wy_r ** 1.2)
        if is_head:
            w_bz = _smoothstep(0.398, 0.412, vz) * _smoothstep(0.448, 0.436, vz)
            wb = _smoothstep(-0.166, -0.215, vy) * w_bz
            if wb > 1e-4:
                y += 0.0235 * wb
                w_base = (1.0 - 0.35 * wb) * w_bz * _smoothstep(-0.164, -0.178, vy)
                x *= 1.0 + 0.34 * w_base
                zm = 0.422 - leg_shorten
                lower_pull = _smoothstep(0.421, 0.413, vz) * _smoothstep(-0.168, -0.192, vy)
                z = zm + (z - zm) * (1.0 + 0.18 * w_base) - 0.0046 * (wb ** 1.8) + 0.0028 * lower_pull
            wc = _smoothstep(0.442, 0.456, vz)
            if wc > 1e-4:
                tc = max(0.0, min(1.0, (vz - 0.446) / 0.060))
                x *= 1.0 + wc * (0.55 - 0.25 * tc); z -= 0.0040 * wc * (0.4 + 0.6 * tc)
            ww = _smoothstep(0.410, 0.388, vz) * _smoothstep(-0.140, -0.154, vy)
            if ww > 1e-4:
                td = max(0.08, min(0.92, (0.408 - vz) / 0.040))
                x *= 1.0 + 0.46 * ww * math.sin(math.pi * td)
                y = -0.160 + (y + 0.160) * (1.0 + 0.28 * ww); z -= 0.0045 * (ww ** 1.3)
            if is_eye:
                x -= (1.0 if x >= 0.0 else -1.0) * 0.0028
            else:
                de = math.hypot(vy + 0.155, vz - 0.432)
                ring = _gauss(de, 0.0085, 0.0035) * _smoothstep(0.012, 0.020, abs(vx))
                x += (1.0 if vx >= 0.0 else -1.0) * (0.0018 * ring)
            y -= 0.008
        bl.append((x, y, z))
        if z < zmin:
            zmin = z

    mesh.positions = [(b[0], b[2] - zmin, -b[1]) for b in bl]
    smooth_n = compute_smooth_normals(mesh.positions, mesh.indices[:p0_idx_cnt])
    for i in range(len(mesh.positions)):
        if mesh.part_tags[i] != "eye" and sum(c * c for c in smooth_n[i]) > 0.5:
            mesh.normals[i] = smooth_n[i]

    _append_dense_tail_86(mesh)
    return mesh, v_jnames, p0_idx_cnt


def build_bird_wing_proxy_cage(
    side: float, open_factor: float = 0.0, shoulder: tuple[float, float, float] = (0.088, 0.268, 0.042),
    seg_u: int = 12, seg_v: int = 6,
) -> ProxyCageMesh:
    """Articulated wing proxy cage for Idle (0%) <-> Jump Flap (100%) surface deformation."""
    f = max(0.0, min(1.0, open_factor))
    sx, sy, sz = side * abs(shoulder[0]), shoulder[1], shoulder[2]
    positions, uvs, indices = [], [], []
    for iu in range(seg_u + 1):
        u = iu / seg_u
        bx = (sx + side * (0.014 * math.sin(u * math.pi) - 0.008 * u)) * (1 - f) + (sx + side * (0.245 * u + 0.022 * math.sin(u * math.pi))) * f
        by = (sy - 0.024 * u - 0.012 * u * u) * (1 - f) + (sy + 0.145 * (u ** 0.85) + 0.028 * math.sin(u * math.pi)) * f
        bz = (sz - 0.155 * u) * (1 - f) + (sz - 0.055 * u - 0.038 * u * u) * f
        chord = (0.068 + 0.056 * f) * (0.72 + 0.28 * math.sin(u * math.pi * 0.90))
        for iv in range(seg_v + 1):
            v = iv / seg_v
            positions.append((bx + side * (0.010 * math.sin(v * math.pi) * (1 - 0.25 * f)),
                              by - v * chord * (0.86 * (1 - f) + 0.26 * f) + 0.010 * math.sin(v * math.pi) * f,
                              bz - v * chord * (0.34 * (1 - f) + 0.92 * f)))
            uvs.append((u, v))
    st = seg_v + 1
    for iu in range(seg_u):
        for iv in range(seg_v):
            i0 = iu * st + iv
            indices.extend((i0, i0 + st, i0 + 1, i0 + 1, i0 + st, i0 + st + 1) if side > 0 else (i0, i0 + 1, i0 + st, i0 + 1, i0 + st + 1, i0 + st))
    return ProxyCageMesh(positions=positions, normals=compute_smooth_normals(positions, indices), indices=indices, uvs=uvs)
