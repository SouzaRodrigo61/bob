#!/usr/bin/env python3
"""4K Podotheca Scutes, Reticulate Polygonal Scales & Keratin PBR Evaluator (Vectorized NumPy).

Computes anatomically faithful avian foot surface micro-geometry and PBR channels:
  - Wide horizontal overlapping scutellar plates on anterior tarsometatarsus & dorsal toes
    (evaluated in separate shank vs toe UV frames so ZERO blurry UV-blend band at toe bases!)
  - Fine polygonal Voronoi-reticulate scales on lateral/posterior shank, joints & plantar pads
  - Dry dusty straw-beige/natural ochre palette with warm crevice dust & subtle pinkish inter-plate fold
  - Satin keratin claws & spur tips (dark horn-brown base -> warm amber-ivory tip, Roughness 0.30-0.40)
  - Clearcoat = 0.0 on all scales, Roughness 0.44-0.60 on scute crests & 0.75-0.88 in sulci
"""
from __future__ import annotations

import math
import numpy as np

from feet_anatomy import LEG_SPECS_DATA, rot_z, shank_center, toe_specs_for_side


def _hash2(ix: np.ndarray, iy: np.ndarray, seed: int = 0) -> np.ndarray:
    n = (ix.astype(np.int64) * 374761393 + iy.astype(np.int64) * 668265263 + seed * 1442695041) & 0x7FFFFFFF
    n = (n ^ (n >> 13)) * 1274126177
    return ((n ^ (n >> 16)) & 0xFFFF).astype(np.float32) / 65535.0


def _srgb_hex(hex_str: str) -> np.ndarray:
    v = int(hex_str.lstrip("#"), 16)
    c = np.array([(v >> 16) & 255, (v >> 8) & 255, v & 255], dtype=np.float32) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def eval_foot_anatomy_uv_and_masks(pos: np.ndarray, wnrm: np.ndarray) -> dict[str, np.ndarray]:
    """Exact vectorized 3D anatomical masks & separate shank/toe UVs (0 transition blur)."""
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    nx, ny, nz = wnrm[:, 0], wnrm[:, 1], wnrm[:, 2]
    n = pos.shape[0]

    w_claw = np.zeros(n, dtype=np.float32)
    w_spur = np.zeros(n, dtype=np.float32)
    w_sulcus = np.zeros(n, dtype=np.float32)
    t_keratin = np.zeros(n, dtype=np.float32)
    w_scute_sh = np.zeros(n, dtype=np.float32)
    w_scute_toe = np.zeros(n, dtype=np.float32)
    w_in_toe = np.zeros(n, dtype=np.float32)
    w_plantar = np.clip((0.015 - z) / 0.011, 0.0, 1.0).astype(np.float32) * np.clip((-nz + 0.35) / 0.65, 0.0, 1.0).astype(np.float32)
    u_sh_out = np.zeros(n, dtype=np.float32)
    v_sh_out = np.zeros(n, dtype=np.float32)
    u_toe_out = np.zeros(n, dtype=np.float32)
    v_toe_out = np.zeros(n, dtype=np.float32)

    for spec in LEG_SPECS_DATA:
        _, side, top_xy, mid_xy, ank_xy, yaw_deg = spec
        sel = (y < 0.0) if side < 0.0 else (y >= 0.0)
        if not np.any(sel):
            continue
        yaw = math.radians(yaw_deg)
        cy, sy = math.cos(yaw), math.sin(yaw)

        t_sh = np.clip((z[sel] - 0.026) / (0.270 - 0.026), 0.0, 1.0)
        u_sh = 1.0 - t_sh
        sh_x = u_sh * u_sh * ank_xy[0] + 2.0 * u_sh * t_sh * mid_xy[0] + t_sh * t_sh * top_xy[0]
        sh_y = u_sh * u_sh * ank_xy[1] + 2.0 * u_sh * t_sh * mid_xy[1] + t_sh * t_sh * top_xy[1]
        dx, dy = x[sel] - sh_x, y[sel] - sh_y
        lx = cy * dx + sy * dy
        ly = -sy * dx + cy * dy
        nlx = cy * nx[sel] + sy * ny[sel]
        ang_sh = np.arctan2(ly, lx)

        # Wide horizontal anterior shank scutellar plates (~12 rows from ankle to hock, 2 interlocking columns)
        u_sh_out[sel] = ((ang_sh / math.pi) * 2.1).astype(np.float32)
        v_sh_out[sel] = (z[sel] * 34.0).astype(np.float32)
        w_scute_sh[sel] = (np.clip((nlx - 0.28) / 0.32, 0.0, 1.0) * np.clip((z[sel] - 0.024) / 0.022, 0.0, 1.0)).astype(np.float32)

        # Medial-posterior metatarsal spur mask
        sp_c0 = shank_center(spec, (0.136 - 0.026) / (0.270 - 0.026))
        sp_dir = rot_z(np.array([-0.74, -side * 0.65, 0.14]), yaw)
        sp_dir /= np.linalg.norm(sp_dir)
        sp_c0 = sp_c0 + sp_dir * 0.021
        rel_sp = pos[sel] - sp_c0[None, :]
        proj_sp = rel_sp @ sp_dir
        perp_sp = np.linalg.norm(rel_sp - proj_sp[:, None] * sp_dir[None, :], axis=1)
        in_sp = np.clip((0.022 - perp_sp) / 0.006, 0.0, 1.0) * np.clip((proj_sp - 0.011) / 0.007, 0.0, 1.0)
        t_sp = np.clip((proj_sp - 0.011) / 0.050, 0.0, 1.0)
        sul_sp = np.clip((0.022 - perp_sp) / 0.006, 0.0, 1.0) * np.exp(-(((proj_sp - 0.012) / 0.0035) ** 2))

        ns = int(sel.sum())
        cl_loc = np.zeros(ns, dtype=np.float32)
        sul_loc = sul_sp.astype(np.float32)
        tk_loc = (t_sp * in_sp).astype(np.float32)
        toe_w = np.zeros(ns, dtype=np.float32)
        toe_sc = np.zeros(ns, dtype=np.float32)
        ut_best = np.zeros(ns, dtype=np.float32)
        vt_best = np.zeros(ns, dtype=np.float32)

        for ts in toe_specs_for_side(side):
            fwd = rot_z(np.array([math.cos(ts.yaw_local), math.sin(ts.yaw_local), 0.0]), yaw)
            lat = np.array([-fwd[1], fwd[0], 0.0], dtype=np.float64)
            r_off = 0.024 if not ts.is_hallux else 0.022
            t_orig = np.array([ank_xy[0] + fwd[0] * r_off, ank_xy[1] + fwd[1] * r_off, 0.014 if not ts.is_hallux else 0.044])
            rel = pos[sel] - t_orig[None, :]
            along = rel @ fwd
            across = rel @ lat
            in_toe = (
                np.clip((along - 0.002) / 0.014, 0.0, 1.0)
                * np.clip((0.026 - np.abs(across)) / 0.007, 0.0, 1.0)
                * np.clip((0.062 - z[sel]) / 0.018, 0.0, 1.0)
            ).astype(np.float32)
            # Pick the closest/strongest toe cleanly (no UV cross-blending!)
            stronger = in_toe > toe_w
            ut_best = np.where(stronger, (across / max(ts.base_r, 1e-4)) * 0.52, ut_best)
            vt_best = np.where(stronger, along * 52.0, vt_best)
            toe_w = np.maximum(toe_w, in_toe)
            toe_dors = np.clip((nz[sel] - 0.20) / 0.35, 0.0, 1.0) * in_toe
            toe_sc = np.maximum(toe_sc, toe_dors.astype(np.float32))

            in_cl = in_toe * np.clip((along - (ts.length - 0.001)) / 0.005, 0.0, 1.0)
            sul_cl = in_toe * np.exp(-(((along - (ts.length + 0.001)) / 0.0032) ** 2))
            t_cl = np.clip((along - ts.length) / max(ts.claw_len, 1e-4), 0.0, 1.0)
            cl_loc = np.maximum(cl_loc, in_cl.astype(np.float32))
            sul_loc = np.maximum(sul_loc, sul_cl.astype(np.float32))
            tk_loc = np.maximum(tk_loc, (in_cl * t_cl).astype(np.float32))

        w_claw[sel] = cl_loc
        w_spur[sel] = in_sp.astype(np.float32)
        w_sulcus[sel] = np.clip(sul_loc, 0.0, 1.0)
        t_keratin[sel] = np.clip(tk_loc, 0.0, 1.0)
        w_in_toe[sel] = toe_w
        w_scute_toe[sel] = toe_sc * (1.0 - cl_loc)
        w_scute_sh[sel] = w_scute_sh[sel] * (1.0 - np.clip(toe_w + in_sp, 0.0, 1.0))
        u_toe_out[sel] = ut_best
        v_toe_out[sel] = vt_best

    return {
        "w_claw": w_claw,
        "w_spur": w_spur,
        "w_horn": np.clip(w_claw + w_spur, 0.0, 1.0),
        "w_sulcus": w_sulcus,
        "t_keratin": t_keratin,
        "w_scute_sh": w_scute_sh,
        "w_scute_toe": w_scute_toe,
        "w_in_toe": w_in_toe,
        "w_plantar": w_plantar,
        "u_sh": u_sh_out,
        "v_sh": v_sh_out,
        "u_toe": u_toe_out,
        "v_toe": v_toe_out,
    }


def _eval_voronoi_reticulate(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """True 2D cellular polygonal reticulate scales (3x3 Voronoi F2-F1 edge groove + dome normal)."""
    iu = np.floor(u)
    iv = np.floor(v)
    fu = u - iu
    fv = v - iv

    d1 = np.full_like(u, 1e9)
    d2 = np.full_like(u, 1e9)
    best_dx = np.zeros_like(u)
    best_dy = np.zeros_like(u)
    best_h = np.zeros_like(u)

    for ox in (-1.0, 0.0, 1.0):
        for oy in (-1.0, 0.0, 1.0):
            cx, cy = iu + ox, iv + oy
            jx = 0.16 + 0.68 * _hash2(cx, cy, 1)
            jy = 0.16 + 0.68 * _hash2(cx, cy, 2)
            dx, dy = (ox + jx) - fu, (oy + jy) - fv
            dist = np.hypot(dx, dy)
            closer1 = dist < d1
            d2 = np.where(closer1, d1, np.minimum(d2, dist))
            best_dx = np.where(closer1, dx, best_dx)
            best_dy = np.where(closer1, dy, best_dy)
            best_h = np.where(closer1, _hash2(cx, cy, 3), best_h)
            d1 = np.where(closer1, dist, d1)

    edge_dist = np.clip(d2 - d1, 0.0, 1.0)
    pebble = np.clip(edge_dist / 0.15, 0.0, 1.0)
    dome = np.sqrt(np.clip(1.0 - (d1 / 0.62) ** 2, 0.0, 1.0))
    luma = 0.56 + 0.34 * pebble + 0.12 * dome + 0.09 * (best_h - 0.5)
    nx = np.clip(best_dx * 1.40 * pebble, -1.0, 1.0)
    ny = np.clip(best_dy * 1.40 * pebble, -1.0, 1.0)
    ao = np.clip(0.45 + 0.55 * pebble, 0.36, 1.0)
    return luma.astype(np.float32), nx.astype(np.float32), ny.astype(np.float32), ao.astype(np.float32)


def _eval_scutellar_plates(
    u: np.ndarray, v: np.ndarray, stagger: float = 0.45
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Wide horizontal overlapping avian shield plates (roof-tile overlap + inter-plate fold)."""
    su = u + 0.05 * np.sin(v * 1.1)
    sv = v + 0.07 * np.cos(u * 2.2)
    row = np.floor(sv)
    su_s = su + np.mod(row, 2.0) * stagger
    col = np.floor(su_s)
    fu = su_s - col - 0.5
    fv = sv - row
    h = _hash2(col, row, 7)

    # Broad horizontal shield plate (squircle) with crisp overlapping distal lip at fv -> 0
    rx = np.abs(fu) / 0.47
    ry = np.abs(fv - 0.50) / 0.46
    r_super = (rx ** 3.4 + ry ** 3.4) ** (1.0 / 3.4)
    plate = np.clip((1.03 - r_super) / 0.15, 0.0, 1.0)
    overlap_lip = np.exp(-(((fv - 0.11) / 0.085) ** 2)) * np.clip((0.46 - np.abs(fu)) / 0.08, 0.0, 1.0)
    fold_mask = np.clip((1.0 - plate) * 0.85 + np.exp(-(((fv - 0.04) / 0.055) ** 2)) * 0.55, 0.0, 1.0)

    luma = 0.60 + 0.34 * plate + 0.15 * overlap_lip + 0.08 * (h - 0.5)
    nx = np.clip(-fu * 0.72 * plate, -1.0, 1.0)
    ny = np.clip((0.52 - fv) * 0.52 * plate - 0.92 * overlap_lip, -1.0, 1.0)
    ao = np.clip(0.42 + 0.58 * plate, 0.34, 1.0)
    return (
        luma.astype(np.float32),
        nx.astype(np.float32),
        ny.astype(np.float32),
        ao.astype(np.float32),
        fold_mask.astype(np.float32),
    )


def eval_feet_pbr_channels(
    pos: np.ndarray,
    wnrm: np.ndarray,
    ao: np.ndarray,
    luma_cooked_leg: np.ndarray,
    luma_cooked_horn: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute final linear albedo, micro-normal (nx, ny), micro-AO, and roughness for feet."""
    z = pos[:, 2]
    m = eval_foot_anatomy_uv_and_masks(pos, wnrm)

    # Evaluate shank scutes & dorsal toe scutes in their OWN clean UVs (ZERO blurry transition!)
    sh_l, sh_nx, sh_ny, sh_ao, sh_fold = _eval_scutellar_plates(m["u_sh"], m["v_sh"], stagger=0.46)
    # Dorsal toe plates are single-column wide transverse bands wrapping across each toe
    to_l, to_nx, to_ny, to_ao, to_fold = _eval_scutellar_plates(m["u_toe"], m["v_toe"], stagger=0.0)

    # Polygonal reticulate scales (lateral/posterior shank + toe sides + finer plantar pebbles)
    ret_scale = np.where(m["w_plantar"] > 0.3, 5.4, 3.8)
    rt_sh_l, rt_sh_nx, rt_sh_ny, rt_sh_ao = _eval_voronoi_reticulate(m["u_sh"] * ret_scale, m["v_sh"] * (ret_scale * 0.36))
    rt_to_l, rt_to_nx, rt_to_ny, rt_to_ao = _eval_voronoi_reticulate(m["u_toe"] * (ret_scale * 1.4), m["v_toe"] * (ret_scale * 0.30))

    wt = m["w_in_toe"]
    rt_l = (1.0 - wt) * rt_sh_l + wt * rt_to_l
    rt_nx = (1.0 - wt) * rt_sh_nx + wt * rt_to_nx
    rt_ny = (1.0 - wt) * rt_sh_ny + wt * rt_to_ny
    rt_ao = (1.0 - wt) * rt_sh_ao + wt * rt_to_ao

    ws_sh, ws_to = m["w_scute_sh"], m["w_scute_toe"]
    ws = np.clip(ws_sh + ws_to, 0.0, 1.0)
    sc_l = (ws_sh * sh_l + ws_to * to_l) / np.maximum(ws, 1e-5)
    sc_nx = (ws_sh * sh_nx + ws_to * to_nx) / np.maximum(ws, 1e-5)
    sc_ny = (ws_sh * sh_ny + ws_to * to_ny) / np.maximum(ws, 1e-5)
    sc_ao = (ws_sh * sh_ao + ws_to * to_ao) / np.maximum(ws, 1e-5)
    sc_fold = (ws_sh * sh_fold + ws_to * to_fold) / np.maximum(ws, 1e-5)

    pod_l = ws * sc_l + (1.0 - ws) * rt_l
    pod_nx = ws * sc_nx + (1.0 - ws) * rt_nx
    pod_ny = ws * sc_ny + (1.0 - ws) * rt_ny
    pod_ao = ws * sc_ao + (1.0 - ws) * rt_ao

    # Dry, dusty straw-beige / natural ochre palette (ZERO plastic yellow!)
    c_scute_crest = _srgb_hex("#bfa373")
    c_retic_base = _srgb_hex("#a88b5e")
    c_pink_fold = _srgb_hex("#a67361")
    c_dust = _srgb_hex("#52402d")

    c_pod = ws[:, None] * c_scute_crest + (1.0 - ws[:, None]) * c_retic_base
    c_pod *= (0.74 + 0.36 * pod_l[:, None]) * (0.88 + 0.18 * luma_cooked_leg)
    pink_w = np.clip(ws * sc_fold * 0.32, 0.0, 0.32)[:, None]
    c_pod = c_pod * (1.0 - pink_w) + c_pink_fold * pink_w

    ground_dust = np.clip((0.052 - z) / 0.052, 0.0, 1.0)
    dust_w = np.clip((1.0 - pod_ao) * 0.56 + (1.0 - ao) * 0.45 + ground_dust * 0.25 + m["w_sulcus"] * 0.48, 0.0, 0.76)[:, None]
    c_pod = c_pod * (1.0 - dust_w) + c_dust * dust_w

    # Keratin Claws & Spur Tips: dark horn-brown base -> satin amber-ivory tip
    tk = m["t_keratin"][:, None]
    u_k = m["u_toe"] * wt + m["u_sh"] * (1.0 - wt)
    v_k = m["v_toe"] * wt + m["v_sh"] * (1.0 - wt)
    striae = (0.91 + 0.14 * np.sin(u_k * 42.0 + v_k * 2.5))[:, None]
    c_horn_base = _srgb_hex("#35261a")
    c_horn_tip = _srgb_hex("#ccb484")
    c_horn = (c_horn_base * (1.0 - tk ** 0.85) + c_horn_tip * (tk ** 0.85)) * striae * (0.88 + 0.18 * luma_cooked_horn)
    c_horn *= (1.0 - 0.48 * m["w_sulcus"][:, None])

    wh = m["w_horn"][:, None]
    albedo = c_pod * (1.0 - wh) + c_horn * wh

    horn_nx = np.clip(0.18 * np.cos(u_k * 42.0 + v_k * 2.5), -1.0, 1.0)
    horn_ny = np.zeros_like(horn_nx)
    nx_out = pod_nx * (1.0 - m["w_horn"]) + horn_nx * m["w_horn"]
    ny_out = pod_ny * (1.0 - m["w_horn"]) + horn_ny * m["w_horn"]
    ao_out = pod_ao * (1.0 - m["w_horn"]) + (1.0 - 0.38 * m["w_sulcus"]) * m["w_horn"]

    # Calibrated Roughness:
    #   Scute crests: 0.46-0.58 | Sulci/reticulate/dust: 0.76-0.88 | Keratin claws/spurs: 0.30-0.40
    r_scute = 0.47 + 0.11 * (1.0 - ws) + 0.34 * np.clip(1.0 - pod_ao, 0.0, 1.0) + 0.08 * ground_dust
    r_scute = np.clip(r_scute, 0.44, 0.88)
    r_horn = np.clip(0.39 - 0.08 * m["t_keratin"] + 0.05 * m["w_sulcus"], 0.30, 0.41)
    rough = r_scute * (1.0 - m["w_horn"]) + r_horn * m["w_horn"]

    return {
        "albedo": albedo.astype(np.float32),
        "nx": nx_out.astype(np.float32),
        "ny": ny_out.astype(np.float32),
        "ao": np.clip(ao_out, 0.30, 1.0).astype(np.float32),
        "rough": rough.astype(np.float32),
        "w_horn": m["w_horn"].astype(np.float32),
    }
