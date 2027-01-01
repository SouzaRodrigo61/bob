#!/usr/bin/env python3
"""Anatomical 3D zone weights and UV coordinate helpers for the 435K Rooster Lookdev.

All coordinates operate in the normalized 435K rooster frame matching rooster_groom_zones.json:
  X in [-0.6434, +0.6434] (+X = beak/head, -X = tail)
  Y in [-0.2968, +0.2968] (lateral, head centerline at Y ~= -0.038)
  Z in [0.0, 1.600]       (+Z = up, ground at Z = 0.0)
"""
from __future__ import annotations

import math
import numpy as np


def smoothstep(edge0: float | np.ndarray, edge1: float | np.ndarray, x: np.ndarray) -> np.ndarray:
    """C1 cubic smoothstep over numpy arrays (supports ascending AND descending edges)."""
    d = np.asarray(edge1, dtype=np.float32) - np.asarray(edge0, dtype=np.float32)
    denom = np.where(np.abs(d) < 1e-6, 1e-6, d)
    t = np.clip((x - edge0) / denom, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def compute_zone_weights(
    pos: np.ndarray,
    wnrm: np.ndarray,
    curv: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute smooth anatomical masks [N] in [0, 1] for every rooster zone (0 chest cards)."""
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    nx, ny, nz = wnrm[:, 0], wnrm[:, 1], wnrm[:, 2]
    head_y0 = -0.038
    dy_head = np.abs(y - head_y0)

    # 1. Legs & Feet (Z < 0.355) with organic feather-cuff jaggedness + Spurs/Claws
    ang_leg = np.where(y < 0.0, np.arctan2(y - (-0.088), x - 0.116), np.arctan2(y - 0.102, x - 0.226))
    cuff_jagged = 0.014 * np.sin(ang_leg * 18.0) + 0.008 * np.sin(ang_leg * 37.0 + 1.1) + 0.010 * (curv - 0.5)
    w_legs = 1.0 - smoothstep(0.295 + cuff_jagged, 0.360 + cuff_jagged, z)
    # Claws: extreme toe tips near ground
    r_leg_r = np.hypot(x - 0.122, y - (-0.078))
    r_leg_l = np.hypot(x - 0.252, y - 0.105)
    r_leg_min = np.minimum(r_leg_r, r_leg_l)
    w_claws = w_legs * (1.0 - smoothstep(0.020, 0.052, z)) * smoothstep(0.115, 0.165, r_leg_min)
    # Spurs: backward/inward horn projections on shanks (z in [0.08, 0.19])
    spur_r = smoothstep(0.075, 0.10, z) * (1.0 - smoothstep(0.16, 0.19, z)) * (1.0 - smoothstep(0.045, 0.088, x)) * (y < 0.0)
    spur_l = smoothstep(0.075, 0.10, z) * (1.0 - smoothstep(0.16, 0.19, z)) * (1.0 - smoothstep(0.165, 0.205, x)) * (y > 0.0)
    w_spurs = w_legs * np.clip(spur_r + spur_l, 0.0, 1.0)
    w_horn_foot = np.clip(w_claws + w_spurs, 0.0, 1.0)

    # 2. Beak (cone at +X tip of head: tip around [0.643, -0.038, 1.380], tightly excluding chin/wattle)
    w_beak_x = smoothstep(0.555, 0.580, x)
    w_beak_z = smoothstep(1.356, 1.370, z) * (1.0 - smoothstep(1.404, 1.422, z))
    w_beak_y = 1.0 - smoothstep(0.024, 0.044, dy_head)
    w_beak = w_beak_x * w_beak_z * w_beak_y

    # 3. Eye sockets (both -Y and +Y sides of head, right behind beak base)
    d_eye = np.sqrt(((x - 0.516) / 0.020) ** 2 + ((z - 1.394) / 0.018) ** 2)
    side_r = smoothstep(-0.056, -0.074, y)
    side_l = smoothstep(-0.020, -0.002, y)
    on_eye_side = np.where(y < head_y0, side_r, side_l)
    w_eye = (1.0 - smoothstep(0.84, 1.06, d_eye)) * on_eye_side * (1.0 - w_beak)

    # 4. Comb, Wattles & Bare Facial Skin (deep vascular crimson, tightly confined to bare skin)
    w_comb = smoothstep(1.432, 1.458, z) * smoothstep(0.335, 0.385, x)
    # Hanging wattles below beak/throat
    w_wattle = (
        smoothstep(0.470, 0.502, x)
        * smoothstep(1.195, 1.235, z)
        * (1.0 - smoothstep(1.348, 1.378, z))
        * (1.0 - smoothstep(0.064, 0.092, dy_head))
    )
    # Facial mask around eye & cheek (tighter so hackles flow smoothly up to cheek)
    w_face = (
        smoothstep(0.468, 0.502, x)
        * smoothstep(1.340, 1.362, z)
        * (1.0 - smoothstep(1.418, 1.438, z))
        * (1.0 - smoothstep(0.076, 0.106, dy_head))
    )
    # Subtle pale-pink ear patch behind/below eye
    d_ear = np.sqrt(((x - 0.468) / 0.022) ** 2 + ((z - 1.356) / 0.017) ** 2)
    w_ear = (1.0 - smoothstep(0.65, 1.10, d_ear)) * on_eye_side * (1.0 - w_eye)
    w_skin = np.clip(np.maximum(np.maximum(w_comb, w_wattle), w_face), 0.0, 1.0)
    w_skin = w_skin * (1.0 - np.clip(w_beak + w_eye, 0.0, 1.0))

    # 5. Tail Sickles (sweeping rear feathers X < -0.15)
    # Smoothly excludes lower rump/belly and curves up along tail root
    tail_line_x = -0.145 - 0.07 * smoothstep(0.95, 0.60, z)
    w_tail = (1.0 - smoothstep(tail_line_x - 0.055, tail_line_x + 0.035, x)) * smoothstep(0.50, 0.62, z)

    # 6. Neck Hackles (draping from crown down over shoulders & upper chest with jagged feather tips)
    ang_neck = np.arctan2(y - head_y0, x - 0.34)
    strand_jagged = (
        0.024 * np.sin(ang_neck * 28.0)
        + 0.014 * np.sin(ang_neck * 59.0 + 1.2)
        + 0.016 * (curv - 0.5)
    )
    # Collar dips lower on front chest (+X) and sweeps over shoulders
    z_collar = 0.945 - 0.065 * smoothstep(0.20, 0.46, x) + 0.040 * smoothstep(0.25, 0.02, x) + strand_jagged
    w_hackle_z = smoothstep(z_collar - 0.045, z_collar + 0.040, z)
    w_hackle_x = smoothstep(0.02, 0.14, x)
    w_hackle = w_hackle_z * w_hackle_x * (1.0 - np.clip(w_skin + w_beak + w_eye + w_tail, 0.0, 1.0))

    # 7. Saddle Drape (lower back & rear flank flowing feathers before tail)
    sad_jagged = 0.020 * np.sin(y * 75.0) + 0.014 * (curv - 0.5)
    z_sad_lo = 0.725 + 0.085 * smoothstep(0.05, 0.22, np.abs(y - (-0.02))) + sad_jagged
    w_saddle = (
        smoothstep(-0.24, -0.14, x)
        * (1.0 - smoothstep(0.04, 0.15, x))
        * smoothstep(z_sad_lo - 0.04, z_sad_lo + 0.04, z)
        * (1.0 - w_tail)
        * (1.0 - w_hackle)
    )

    # 8. Folded Wing on both lateral flanks (Bow mahogany -> Bar petrol-blue -> Primaries cinnamon)
    lat_dist = np.abs(y - (-0.022))
    w_flank = smoothstep(0.140, 0.190, lat_dist) * smoothstep(0.32, 0.65, np.abs(ny))
    w_wing_env = (
        w_flank
        * smoothstep(-0.19, -0.09, x)
        * (1.0 - smoothstep(0.19, 0.27, x))
        * smoothstep(0.60, 0.66, z)
        * (1.0 - smoothstep(0.89, 0.96, z))
        * (1.0 - np.clip(w_tail + w_hackle + w_saddle + w_legs, 0.0, 1.0))
    )
    # Wing diagonal coordinate: slanted downward toward rear (-X) just like folded wing anatomy
    z_wing_diag = z - 0.22 * (x - 0.04)
    w_wing_bow = w_wing_env * smoothstep(0.745, 0.790, z_wing_diag)
    w_wing_bar = w_wing_env * smoothstep(0.675, 0.710, z_wing_diag) * (1.0 - smoothstep(0.740, 0.780, z_wing_diag))
    w_wing_prim = w_wing_env * (1.0 - smoothstep(0.675, 0.715, z_wing_diag))

    # 9. Upper Breast subtle bronze lacing transition right below hackles
    w_chest_bronze = (
        smoothstep(0.22, 0.38, x)
        * smoothstep(0.70, 0.86, z)
        * (1.0 - smoothstep(0.92, 1.00, z))
        * (1.0 - w_hackle)
        * (1.0 - w_wing_env)
    )

    # 10. Remainder is Body / Breast / Belly / Thighs (deep velvety charcoal-black)
    used = np.clip(
        w_legs + w_beak + w_eye + w_skin + w_tail + w_hackle + w_saddle + w_wing_env,
        0.0,
        1.0,
    )
    w_body = 1.0 - used

    return {
        "body": w_body,
        "chest_bronze": w_chest_bronze,
        "hackle": w_hackle,
        "saddle": w_saddle,
        "wing_bow": w_wing_bow,
        "wing_bar": w_wing_bar,
        "wing_prim": w_wing_prim,
        "tail": w_tail,
        "skin": w_skin,
        "ear": w_ear,
        "beak": w_beak,
        "eye": w_eye,
        "d_eye": d_eye,
        "legs": w_legs,
        "horn_foot": w_horn_foot,
    }


def compute_zone_rgb_preview(w: dict[str, np.ndarray]) -> np.ndarray:
    """Create a clean RGB visualization of the anatomical zones for baked_zone_mask_2k.png."""
    palette = [
        ("body", (0.12, 0.14, 0.18)),
        ("hackle", (0.92, 0.52, 0.12)),
        ("saddle", (0.85, 0.35, 0.10)),
        ("wing_bow", (0.58, 0.18, 0.10)),
        ("wing_bar", (0.12, 0.42, 0.56)),
        ("wing_prim", (0.66, 0.36, 0.16)),
        ("tail", (0.10, 0.52, 0.42)),
        ("skin", (0.88, 0.14, 0.18)),
        ("beak", (0.85, 0.78, 0.58)),
        ("eye", (1.00, 0.72, 0.08)),
        ("legs", (0.84, 0.72, 0.42)),
    ]
    n = w["body"].shape[0]
    rgb = np.zeros((n, 3), dtype=np.float32)
    wsum = np.full(n, 1e-6, dtype=np.float32)
    for k, col in palette:
        wk = w[k]
        rgb += wk[:, None] * np.array(col, dtype=np.float32)[None, :]
        wsum += wk
    return np.clip(rgb / wsum[:, None], 0.0, 1.0)


def compute_archetype_uvs(pos: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Seamless 3D-space UVs per anatomical zone so micro-details flow with feather direction."""
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    head_y0 = -0.038

    # Neck hackles: fine crisp longitudinal feather barbules cascading downward
    u_hackle = (0.5 + np.arctan2(y - head_y0, x - 0.34) / (2.0 * math.pi)) * 9.0
    v_hackle = (1.45 - z) * 3.5

    # Saddle: draped backward & downward
    u_saddle = (y - (-0.02)) * 8.5
    v_saddle = (-x + 0.5 * (1.05 - z)) * 3.8

    # Body/breast: smooth arc-length across chest & downward contour flow
    u_body = (0.5 + np.arctan2(y - (-0.02), x - 0.05) / (2.0 * math.pi)) * 5.0
    v_body = (1.05 - z - 0.35 * x) * 3.2

    # Wing: aligned along folded feather sweep (front-top -> rear-bottom)
    u_wing = (z - 0.25 * x) * 5.5
    v_wing = (-x - 0.25 * z) * 3.8

    # Tail sickles: sweeping along arch of tail feathers
    ang_tail = np.arctan2(z - 0.72, -(x + 0.12))
    r_tail = np.hypot(x + 0.12, z - 0.72)
    u_tail = ang_tail * 2.2 + y * 3.0
    v_tail = r_tail * 3.4

    # Comb/skin pores: fine triplanar-like scale
    u_skin = (x + y * 0.7) * 9.0
    v_skin = (z + y * 0.7) * 9.0

    # Beak/horn: longitudinal striations toward tip
    u_beak = (z - 1.38) * 14.0 + (y - head_y0) * 10.0
    v_beak = (x - 0.54) * 12.0

    # Legs podotheca: horizontal overlapping scutes around nearest shank
    cx = np.where(y < 0.0, 0.122, 0.252)
    cy = np.where(y < 0.0, -0.078, 0.105)
    u_leg = (0.5 + np.arctan2(y - cy, x - cx) / (2.0 * math.pi)) * 1.8
    v_leg = z * 8.5

    return {
        "hackle": (u_hackle, v_hackle),
        "saddle": (u_saddle, v_saddle),
        "body": (u_body, v_body),
        "wing": (u_wing, v_wing),
        "tail": (u_tail, v_tail),
        "skin": (u_skin, v_skin),
        "beak": (u_beak, v_beak),
        "leg": (u_leg, v_leg),
    }
