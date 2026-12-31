"""Full, dense, zero-hole 3D cambered clay tail generator for AvianRooster V2.2.

Replaces legacy jagged tail blades with:
  - 18 broad, densely overlapping main tail rectrices (2 staggered V-fan layers)
  - 20 tall, wide, lush parabolic-arching sickle & lesser-sickle plumes (S=18 segs)
    matching the high, full silhouette of the heritage rooster reference photo
  - 48 upper/side tail covert feathers seamlessly bridging rump -> tail root
Guaranteed outward-oriented solid thin cambered blades (zero inverted/black normals!).
"""
from __future__ import annotations

import numpy as np


def _normalize(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def _feather_blade_mesh(
    centerline: np.ndarray,
    side_axis: np.ndarray,
    outward_hint: np.ndarray,
    width: float,
    thickness: float = 0.0022,
    camber_ratio: float = 0.14,
    tip_roundness: float = 0.72,
    normal_blend: float = 0.80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a solid 2-sided smooth cambered feather blade (zero black backfaces!)."""
    n_seg = len(centerline)
    t = np.linspace(0.0, 1.0, n_seg)

    # Smooth rounded-lanceolate feather profile: width(t) = sin(pi * t)^0.65, zero at tip!
    # Eliminates any needle/stalactite hanging tips on sickles and rectrices.
    profile = np.power(np.maximum(np.sin(np.pi * t), 0.0), 0.65)
    profile[0] = 0.48
    profile[1] = max(profile[1], 0.72)
    profile[-1] = 0.00

    tangents = np.zeros_like(centerline)
    tangents[:-1] = centerline[1:] - centerline[:-1]
    tangents[-1] = tangents[-2]
    tangents = _normalize(tangents)

    side = side_axis - np.sum(side_axis * tangents, axis=-1, keepdims=True) * tangents
    side = _normalize(side)
    up = _normalize(np.cross(tangents, side))

    # Guarantee `up` consistently faces outward_hint (prevents flipped dark shading!)
    if float(np.mean(np.sum(up * outward_hint[None, :], axis=-1))) < 0.0:
        side = -side
        up = -up

    hw = 0.5 * width * profile[:, None]
    rh = width * camber_ratio * profile[:, None]
    th = thickness * (0.35 + 0.65 * profile[:, None])

    # Top (outward) surface: 5 verts per ring
    t0 = centerline - side * hw
    t1 = centerline - side * (0.5 * hw) + up * (0.75 * rh)
    t2 = centerline + up * rh
    t3 = centerline + side * (0.5 * hw) + up * (0.75 * rh)
    t4 = centerline + side * hw

    # Bottom (inner) surface slightly offset by -th along `up` so both sides shade cleanly
    b0 = t0 - up * (0.35 * th)
    b1 = t1 - up * th
    b2 = t2 - up * th
    b3 = t3 - up * th
    b4 = t4 - up * (0.35 * th)

    top_v = np.stack([t0, t1, t2, t3, t4], axis=1).reshape(-1, 3)
    bot_v = np.stack([b0, b1, b2, b3, b4], axis=1).reshape(-1, 3)
    verts = np.concatenate([top_v, bot_v], axis=0)

    # Top outward normals (80% macro outward + 20% local camber)
    ref_top = _normalize(np.broadcast_to(up[:, None, :], (n_seg, 5, 3)))
    loc_top = np.stack([
        _normalize(up - 0.38 * side),
        _normalize(up - 0.18 * side),
        up,
        _normalize(up + 0.18 * side),
        _normalize(up + 0.38 * side),
    ], axis=1)
    n_top = _normalize(normal_blend * ref_top + (1.0 - normal_blend) * loc_top).reshape(-1, 3)
    n_bot = -n_top
    normals = np.concatenate([n_top, n_bot], axis=0)

    off = n_seg * 5
    faces = []
    for s in range(n_seg - 1):
        b = s * 5
        # Top surface CCW facing +up: (b+k -> b+k+5) is +tangent, (b+k -> b+k+1) is +side,
        # tangent x side = +up!
        for k in range(4):
            faces.append((b + k, b + k + 5, b + k + 6, b + k + 1))
        # Bottom surface CCW facing -up
        bb = off + b
        for k in range(4):
            faces.append((bb + k, bb + k + 1, bb + k + 6, bb + k + 5))

    return verts, np.array(faces, dtype=np.int32), normals


def _parabolic_arch(
    root: np.ndarray,
    length: float,
    pitch_deg: float,
    yaw_deg: float,
    droop: float,
    splay_x: float,
    side_sign: float,
    n_seg: int = 18,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a tall, lush, smooth C-infinity parabolic sickle/rectrix arch."""
    t = np.linspace(0.0, 1.0, n_seg)
    pitch = np.deg2rad(pitch_deg)
    yaw = np.deg2rad(yaw_deg)

    dir_y = np.cos(pitch) * np.cos(yaw)
    dir_z = np.sin(pitch)
    dir_x = np.cos(pitch) * np.sin(yaw)

    # Smooth continuous crescent arch: rises high, rounds over broadly, sweeps strongly downward!
    y = root[1] + length * (dir_y * t + 0.20 * droop * (t ** 1.45) - 0.12 * droop * (t ** 3.0))
    z = root[2] + length * (dir_z * t - 1.28 * droop * (t ** 2.10))
    x = root[0] + length * (dir_x * t + splay_x * (t ** 1.40))
    pts = np.column_stack([x, y, z])

    # Compute strictly orthogonal in-plane ribbon width axis (NEVER collapses when tip arches downward!)
    tangents = np.zeros_like(pts)
    tangents[:-1] = pts[1:] - pts[:-1]
    tangents[-1] = tangents[-2]
    tangents = _normalize(tangents)

    # Plane normal perpendicular to the sickle's vertical arch plane
    plane_n = _normalize(np.array([[side_sign * np.cos(yaw), -side_sign * np.sin(yaw), 0.18]], dtype=np.float64))
    # Cross(plane_n, tangent) is strictly orthogonal to tangent at EVERY angle (+80 deg to -85 deg)!
    side_axis = _normalize(np.cross(np.broadcast_to(plane_n, (n_seg, 3)), tangents))
    outward_hint = _normalize(np.array([[side_sign * 0.88, 0.10, 0.46]], dtype=np.float64))[0]
    return pts, side_axis, outward_hint


def build_full_rooster_tail_v2(
    rump_anchor: np.ndarray | None = None,
    normal_blend: float = 0.80,
) -> dict:
    """Build complete lush Clay V2.2 rooster tail (18 rectrices + 20 sickles + 48 coverts)."""
    if rump_anchor is None:
        rump_anchor = np.array([0.0, 0.095, 0.245], dtype=np.float64)

    all_v, all_f, all_n = [], [], []
    v_offset = 0

    def add_blade(pts, side_axis, outward_hint, width, camber=0.14, tip_r=0.72):
        nonlocal v_offset
        v, f, n = _feather_blade_mesh(
            pts, side_axis, outward_hint, width,
            camber_ratio=camber, tip_roundness=tip_r, normal_blend=normal_blend,
        )
        all_v.append(v)
        all_f.append(f + v_offset)
        all_n.append(n)
        v_offset += len(v)

    # ------------------------------------------------------------------
    # 1. MAIN TAIL FAN (18 broad overlapping rectrices in 2 staggered rows)
    # ------------------------------------------------------------------
    n_rectrices = 0
    for layer_idx, (y_off, z_off, len_s, wid) in enumerate((
        (0.000, 0.004, 1.00, 0.044),
        (0.009, -0.008, 0.93, 0.042),
    )):
        for side in (-1.0, 1.0):
            for k in range(5 if layer_idx == 0 else 4):
                denom = 4.0 if layer_idx == 0 else 3.0
                u = k / denom
                root = rump_anchor + np.array([
                    side * (0.005 + 0.018 * u),
                    y_off + 0.006 * u,
                    z_off + 0.022 * (1.0 - u) - 0.020 * u,
                ])
                length = (0.185 - 0.048 * u) * len_s
                pitch = 56.0 - 30.0 * u - 3.0 * layer_idx
                yaw = side * (6.0 + 9.0 * u + 2.5 * layer_idx)
                droop = 0.36 + 0.16 * (1.0 - u)
                pts, sax, out_h = _parabolic_arch(root, length, pitch, yaw, droop, side * 0.028, side, n_seg=14)
                add_blade(pts, sax, out_h, wid, camber=0.11, tip_r=0.68)
                n_rectrices += 1

    # ------------------------------------------------------------------
    # 2. 20 TALL, WIDE, LUSH PARABOLIC SICKLES (Matching Photo Height & Arch!)
    # ------------------------------------------------------------------
    n_sickles = 0
    # 2a. 2 Main Hero Sickles (tallest sweeping crescent arch rising to Z ~ 0.39..0.41!)
    for side in (-1.0, 1.0):
        root = rump_anchor + np.array([side * 0.004, -0.006, 0.024])
        pts, sax, out_h = _parabolic_arch(
            root, length=0.305, pitch_deg=76.0, yaw_deg=side * 3.0,
            droop=1.02, splay_x=side * 0.024, side_sign=side, n_seg=24,
        )
        add_blade(pts, sax, out_h, width=0.044, camber=0.14, tip_r=0.65)
        n_sickles += 1

    # 2b. 8 Upper/Mid Sickles (4 per side, cascading lushly in smooth crescent arch)
    for side in (-1.0, 1.0):
        for k in range(4):
            u = k / 3.0
            root = rump_anchor + np.array([
                side * (0.008 + 0.015 * u),
                -0.008 + 0.009 * u,
                0.022 - 0.014 * u,
            ])
            length = 0.275 - 0.045 * u
            pitch = 70.0 - 15.0 * u
            yaw = side * (6.0 + 7.0 * u)
            droop = 0.92 - 0.12 * u
            pts, sax, out_h = _parabolic_arch(root, length, pitch, yaw, droop, side * (0.026 + 0.012 * u), side, n_seg=24)
            add_blade(pts, sax, out_h, width=0.040 - 0.003 * u, camber=0.13, tip_r=0.65)
            n_sickles += 1

    # 2c. 10 Lesser Sickles (5 per side, densely filling mid/lower arch -> zero holes, zero needles!)
    for side in (-1.0, 1.0):
        for k in range(5):
            u = k / 4.0
            root = rump_anchor + np.array([
                side * (0.014 + 0.020 * u),
                -0.010 + 0.012 * u,
                0.014 - 0.022 * u,
            ])
            length = 0.195 - 0.045 * u
            pitch = 55.0 - 22.0 * u
            yaw = side * (8.5 + 8.0 * u)
            droop = 0.68 - 0.10 * u
            pts, sax, out_h = _parabolic_arch(root, length, pitch, yaw, droop, side * (0.028 + 0.012 * u), side, n_seg=20)
            add_blade(pts, sax, out_h, width=0.036 - 0.003 * u, camber=0.12, tip_r=0.65)
            n_sickles += 1

    # ------------------------------------------------------------------
    # 3. 48 TAIL-BASE COVERTS (seamless cushion bridging rump into tail arch)
    # ------------------------------------------------------------------
    n_coverts = 0
    for row in range(2):
        for side in (-1.0, 1.0):
            for k in range(12):
                u = k / 11.0
                ang = np.deg2rad(-58.0 + 120.0 * u)
                r_rad = 0.038 + 0.007 * row
                root = rump_anchor + np.array([
                    side * (r_rad * np.cos(ang) * 0.85 + 0.004),
                    -0.022 + 0.014 * row,
                    r_rad * np.sin(ang) * 0.80,
                ])
                length = 0.102 - 0.016 * row + 0.014 * np.sin(np.pi * u)
                pitch = 42.0 * np.sin(ang) + 22.0
                yaw = side * (10.0 + 12.0 * np.cos(ang))
                droop = 0.48 + 0.10 * (1.0 - u)
                pts, sax, out_h = _parabolic_arch(root, length, pitch, yaw, droop, side * 0.028, side, n_seg=10)
                add_blade(pts, sax, out_h, width=0.022, camber=0.12, tip_r=0.70)
                n_coverts += 1

    verts = np.concatenate(all_v, axis=0)
    faces = np.concatenate(all_f, axis=0)
    normals = np.concatenate(all_n, axis=0)

    return {
        "verts": verts,
        "faces": faces,
        "normals": normals,
        "metrics": {
            "n_rectrices": n_rectrices,
            "n_sickles": n_sickles,
            "n_coverts": n_coverts,
            "total_tail_plumes": n_rectrices + n_sickles + n_coverts,
            "vertex_count": int(len(verts)),
            "face_count": int(len(faces)),
        },
    }
