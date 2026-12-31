"""Avian limbs (volumetric folded wings, inverted-V tail + sickles, anatomical legs, phalanges & curved claws)."""
from __future__ import annotations

import math
from typing import Sequence

import bmesh
from mathutils import Vector

from avian_mesh import PartSpec, add_loft_tube, link_mesh


def build_wings(variant: str = "rooster") -> list[PartSpec]:
    """Volumetric organic folded wings seated high on upper flank (above thigh, zero clipping)."""
    parts: list[PartSpec] = []
    dz = -0.036 if variant == "hen" else 0.006
    sy = 0.88 if variant == "hen" else 1.0
    sx = 0.96 if variant == "hen" else 1.0
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        bm = bmesh.new()
        # Fuller, plumper covert dome & rounded shoulder bow hugging the upper flank cleanly
        w_st = [
            (sgn * 0.060 * sx, -0.095 * sy, 0.274 + dz, 0.015, 0.022, 0.018),
            (sgn * 0.074 * sx, -0.070 * sy, 0.273 + dz, 0.023, 0.035, 0.032),
            (sgn * 0.083 * sx, -0.032 * sy, 0.270 + dz, 0.025, 0.040, 0.042),
            (sgn * 0.084 * sx, +0.012 * sy, 0.266 + dz, 0.023, 0.038, 0.044),
            (sgn * 0.079 * sx, +0.056 * sy, 0.265 + dz, 0.018, 0.032, 0.038),
            (sgn * 0.071 * sx, +0.096 * sy, 0.267 + dz, 0.012, 0.024, 0.028),
            (sgn * 0.061 * sx, +0.130 * sy, 0.271 + dz, 0.007, 0.015, 0.017),
            (sgn * 0.053 * sx, +0.154 * sy, 0.275 + dz, 0.0036, 0.008, 0.008),
        ]
        pts = [Vector((s[0], s[1], s[2])) for s in w_st]
        rings = [
            (pts[i], (pts[1] - pts[0]) if i == 0 else ((pts[-1] - pts[-2]) if i == len(pts) - 1 else (pts[i + 1] - pts[i - 1])),
             Vector((0.0, 0.0, 1.0)), s[3], s[4], s[5])
            for i, s in enumerate(w_st)
        ]
        vert_rings, _ = add_loft_tube(bm, rings, segs=16)
        for r_idx, ring in enumerate(vert_rings):
            zc = w_st[r_idx][2]
            xc = abs(w_st[r_idx][0])
            for v in ring:
                if sgn * v.co.x < xc - 0.003:
                    v.co.x = sgn * (xc - 0.003 - 0.35 * ((xc - 0.003) - sgn * v.co.x))
                if v.co.z < zc - 0.008:
                    t = min(1.0, (zc - 0.008 - v.co.z) / 0.036)
                    v.co.x = sgn * (abs(v.co.x) * (1.0 - 0.12 * t) + (xc - 0.003) * (0.12 * t))
        parts.append(PartSpec(f"AvianWing_{side}", link_mesh(f"AvianWing_{side}", bm), f"wing_{side.lower()}", mat_idx=4, subsurf=2, uv_mode="wing"))

        # 6 broader layered secondary/primary flight-feather blades for real open avian wing silhouette in Jump Flap
        for p_idx in range(6):
            f = p_idx / 5.0
            y0 = (0.012 + 0.052 * f) * sy
            z0 = 0.240 + dz + 0.014 * f
            x0 = sgn * (0.084 - 0.009 * f) * sx
            p_pts = [
                Vector((x0, y0, z0)),
                Vector((sgn * (abs(x0) - 0.005), y0 + (0.044 + 0.010 * f) * sy, z0 - 0.006 + 0.005 * f)),
                Vector((sgn * (abs(x0) - 0.014), y0 + (0.088 + 0.014 * f) * sy, z0 + 0.001 + 0.009 * f)),
                Vector((sgn * (abs(x0) - 0.024), y0 + (0.126 + 0.006 * f) * sy, z0 + 0.012 + 0.010 * f)),
            ]
            parts.append(
                _build_feather_blade(
                    f"AvianPrimary_{side}_{p_idx}",
                    p_pts,
                    [0.014, 0.017, 0.014, 0.0045],
                    0.0024,
                    sgn * math.radians(78.0 + 6.0 * f),
                    mat_idx=4,
                    rig_group=f"wing_{side.lower()}",
                )
            )
    return parts


def _build_feather_blade(
    name: str,
    ctrl_pts: Sequence[Vector],
    widths: Sequence[float],
    thick: float,
    roll_rad: float,
    mat_idx: int,
    rig_group: str,
) -> PartSpec:
    """Watertight 3D curved airfoil feather blade (never a 0-thickness open plane)."""
    bm = bmesh.new()
    rings = []
    n = len(ctrl_pts)
    for i, p in enumerate(ctrl_pts):
        tang = (ctrl_pts[1] - ctrl_pts[0]) if i == 0 else ((ctrl_pts[-1] - ctrl_pts[-2]) if i == n - 1 else (ctrl_pts[i + 1] - ctrl_pts[i - 1]))
        up = Vector((math.sin(roll_rad), 0.0, math.cos(roll_rad)))
        if abs(tang.normalized().dot(up)) > 0.92:
            up = Vector((0.0, -1.0, 0.0))
        rings.append((p, tang, up, widths[i], thick, thick))
    add_loft_tube(bm, rings, segs=8)
    return PartSpec(name, link_mesh(name, bm), rig_group, mat_idx=mat_idx, subsurf=1, uv_mode="feather")


def build_tail(variant: str = "rooster") -> list[PartSpec]:
    """Feathered tail base + inverted-V rectrices + wide rooster sickles (or compact hen coverts)."""
    parts: list[PartSpec] = []
    bm_base = bmesh.new()
    if variant == "hen":
        tb_st = [
            (+0.092, 0.236, 0.042, 0.030, 0.030),
            (+0.114, 0.248, 0.034, 0.025, 0.022),
            (+0.134, 0.264, 0.022, 0.019, 0.016),
        ]
    else:
        tb_st = [
            (+0.105, 0.274, 0.044, 0.032, 0.032),
            (+0.132, 0.290, 0.036, 0.028, 0.024),
            (+0.158, 0.312, 0.024, 0.022, 0.018),
        ]
    pts_tb = [Vector((0.0, s[0], s[1])) for s in tb_st]
    rings_tb = [
        (pts_tb[i], (pts_tb[1] - pts_tb[0]) if i == 0 else ((pts_tb[-1] - pts_tb[-2]) if i == 2 else (pts_tb[2] - pts_tb[0])),
         Vector((0.0, 0.0, 1.0)), s[2], s[3], s[4])
        for i, s in enumerate(tb_st)
    ]
    add_loft_tube(bm_base, rings_tb, segs=12)
    parts.append(PartSpec("AvianTailBase", link_mesh("AvianTailBase", bm_base), "tail", mat_idx=5, subsurf=2, uv_mode="feather"))

    for idx in range(5):
        frac = idx / 4.0
        for side, sgn in (("L", 1.0), ("R", -1.0)):
            if variant == "hen":
                x0 = sgn * (0.006 + 0.018 * frac)
                y0 = 0.102 - 0.008 * frac
                z0 = 0.244 - 0.016 * frac
                length = 0.102 - 0.018 * frac
                pitch = math.radians(38.0 - 12.0 * frac)
                splay = sgn * math.radians(4.0 + 7.0 * frac)
                widths = [0.009, 0.014, 0.015, 0.012, 0.005]
            else:
                x0 = sgn * (0.008 + 0.022 * frac)
                y0 = 0.118 - 0.010 * frac
                z0 = 0.285 - 0.022 * frac
                length = 0.145 - 0.024 * frac
                pitch = math.radians(52.0 - 16.0 * frac)
                splay = sgn * math.radians(6.0 + 11.0 * frac)
                widths = [0.009, 0.015, 0.016, 0.013, 0.005]
            pts = [
                Vector((
                    x0 + math.sin(splay) * length * (k / 4.0),
                    y0 + math.cos(pitch) * length * (k / 4.0),
                    z0 + math.sin(pitch) * length * (k / 4.0) - 0.010 * ((k / 4.0) ** 2),
                ))
                for k in range(5)
            ]
            roll = sgn * math.radians(68.0 - 10.0 * frac)
            parts.append(_build_feather_blade(f"AvianRectrix_{side}_{idx}", pts, widths, 0.0025, roll, mat_idx=5, rig_group="tail"))

    if variant == "rooster":
        sickle_defs = [
            ("MainL",  +0.008, 0.458, 0.292, 0.300, 0.023, +16.0),
            ("MainR",  -0.008, 0.458, 0.292, 0.300, 0.023, -16.0),
            ("LessL1", +0.020, 0.425, 0.270, 0.282, 0.019, +30.0),
            ("LessR1", -0.020, 0.425, 0.270, 0.282, 0.019, -30.0),
            ("LessL2", +0.032, 0.390, 0.248, 0.262, 0.016, +42.0),
            ("LessR2", -0.032, 0.390, 0.248, 0.262, 0.016, -42.0),
        ]
        for sname, x_off, z_pk, y_end, z_end, wm, rdeg in sickle_defs:
            p0 = Vector((x_off * 0.6, 0.112, 0.292))
            p1 = Vector((x_off * 1.1, 0.164, z_pk))
            p2 = Vector((x_off * 1.5, 0.238, z_pk - 0.026))
            p3 = Vector((x_off * 1.7, y_end, z_end))
            pts = [
                ((1 - k / 6.0) ** 3) * p0
                + 3 * ((1 - k / 6.0) ** 2) * (k / 6.0) * p1
                + 3 * (1 - k / 6.0) * ((k / 6.0) ** 2) * p2
                + ((k / 6.0) ** 3) * p3
                for k in range(7)
            ]
            widths = [0.010, wm * 0.92, wm, wm * 0.96, wm * 0.80, wm * 0.56, 0.0040]
            parts.append(_build_feather_blade(f"AvianSickle_{sname}", pts, widths, 0.0028, math.radians(rdeg), mat_idx=5, rig_group="tail"))
    else:
        for side, sgn in (("L", 1.0), ("R", -1.0)):
            for c_idx in range(2):
                xo = sgn * (0.010 + 0.014 * c_idx)
                p0 = Vector((xo * 0.7, 0.098, 0.248 - 0.006 * c_idx))
                p1 = Vector((xo * 1.0, 0.135, 0.278 - 0.008 * c_idx))
                p2 = Vector((xo * 1.2, 0.172, 0.290 - 0.012 * c_idx))
                parts.append(_build_feather_blade(f"AvianCovert_{side}_{c_idx}", [p0, p1, p2], [0.011, 0.014, 0.006], 0.0024, sgn * math.radians(24.0 + 18.0 * c_idx), mat_idx=5, rig_group="tail"))
    return parts


def _build_articulated_toe_and_claw(
    side: str, sgn: float, rg: str, foot_base: Vector,
    tname: str, yaw_d: float, tlen: float, bz: float, rad: float, t_scale: float,
) -> list[PartSpec]:
    """Articulated avian toe (7 stations with phalanx knuckles & plantar pads) + curved continuous talon."""
    ang = math.radians(yaw_d)
    dvec = Vector((math.sin(ang), -math.cos(ang), 0.0))
    lat = Vector((math.cos(ang), math.sin(ang), 0.0))
    bend = (0.0035 if tname == "Outer" else (-0.0030 if tname == "Inner" else 0.0)) * sgn * t_scale
    is_hallux = (tname == "Hallux")

    # 7 stations with natural phalanx knuckles & soft ventral plantar pads (zero straight PVC sticks!)
    fracs = (0.0, 0.16, 0.34, 0.52, 0.70, 0.86, 1.0)
    t_pts: list[Vector] = []
    t_rads: list[tuple[float, float, float]] = []  # (rx, rz_top, rz_bot)
    for k, u in enumerate(fracs):
        arch = math.sin(math.pi * u) * (0.0022 if not is_hallux else 0.0015) * t_scale
        z_cur = bz * (1.0 - u) + (0.0042 * t_scale) * u + arch
        pt = Vector((foot_base.x, foot_base.y, 0.0)) + dvec * (tlen * u) + lat * (bend * (u ** 1.6)) + Vector((0.0, 0.0, z_cur))
        t_pts.append(pt)
        taper = 1.0 - 0.36 * u
        # Gentle phalanx knuckle & plantar pad swell at joints (k=2, 4)
        knuckle = 1.14 if k in (2, 4) else (0.94 if k in (1, 3, 5) else 1.0)
        pad_bot = 1.24 if k in (2, 4) else 0.92
        rx = rad * taper * knuckle
        rz_t = rad * taper * (1.08 if k in (2, 4) else 0.96)
        rz_b = rad * taper * pad_bot * 0.82
        t_rads.append((rx, rz_t, rz_b))

    bm_toe = bmesh.new()
    t_rings = [
        (t_pts[i], (t_pts[1] - t_pts[0]) if i == 0 else ((t_pts[-1] - t_pts[-2]) if i == len(t_pts) - 1 else (t_pts[i + 1] - t_pts[i - 1])),
         Vector((0.0, 0.0, 1.0)), t_rads[i][0], t_rads[i][1], t_rads[i][2])
        for i in range(len(t_pts))
    ]
    add_loft_tube(bm_toe, t_rings, segs=10)
    toe_spec = PartSpec(f"AvianToe_{side}_{tname}", link_mesh(f"AvianToe_{side}_{tname}", bm_toe), rg, mat_idx=6, subsurf=1, uv_mode="toe")

    # 5-station smooth curved talon emerging continuously from the distal phalanx tip
    p_tip = t_pts[-1]
    t_dir = (t_pts[-1] - t_pts[-2]).normalized()
    t_dir.z = 0.0
    t_dir.normalize()
    cl_len = (0.016 if not is_hallux else 0.012) * t_scale
    c_pts = [
        p_tip - t_dir * (0.0025 * t_scale) + Vector((0.0, 0.0, 0.0004)),
        p_tip + t_dir * (cl_len * 0.25) + Vector((0.0, 0.0, 0.0006 * t_scale)),
        p_tip + t_dir * (cl_len * 0.55) - Vector((0.0, 0.0, 0.0004 * t_scale)),
        p_tip + t_dir * (cl_len * 0.82) - Vector((0.0, 0.0, 0.0018 * t_scale)),
        p_tip + t_dir * cl_len - Vector((0.0, 0.0, 0.0032 * t_scale)),
    ]
    r0 = rad * 0.62
    c_rads = [(r0, r0 * 1.05, r0 * 0.85), (r0 * 0.86, r0 * 0.92, r0 * 0.72), (r0 * 0.66, r0 * 0.72, r0 * 0.56), (r0 * 0.42, r0 * 0.46, r0 * 0.36), (0.0012, 0.0013, 0.0011)]
    bm_cl = bmesh.new()
    c_rings = [
        (c_pts[i], (c_pts[1] - c_pts[0]) if i == 0 else ((c_pts[-1] - c_pts[-2]) if i == len(c_pts) - 1 else (c_pts[i + 1] - c_pts[i - 1])),
         Vector((0.0, 0.0, 1.0)), c_rads[i][0], c_rads[i][1], c_rads[i][2])
        for i in range(len(c_pts))
    ]
    add_loft_tube(bm_cl, c_rings, segs=8)
    claw_spec = PartSpec(f"AvianClaw_{side}_{tname}", link_mesh(f"AvianClaw_{side}_{tname}", bm_cl), rg, mat_idx=1, subsurf=1)
    return [toe_spec, claw_spec]


def build_legs_and_feet(variant: str = "rooster") -> list[PartSpec]:
    """Feathered thighs + anatomical hock/tarsus + articulated toes/pads/curved claws (+ curved spur on rooster)."""
    parts: list[PartSpec] = []
    is_hen = variant == "hen"
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        rg = f"leg_{side.lower()}"
        bm_th = bmesh.new()
        if is_hen:
            th_st = [
                (sgn * 0.042, +0.006, 0.210, 0.046, 0.048),
                (sgn * 0.046, +0.012, 0.170, 0.036, 0.039),
                (sgn * 0.046, +0.019, 0.132, 0.023, 0.025),
                (sgn * 0.044, +0.023, 0.102, 0.012, 0.013),
            ]
            # 8-station anatomical hen tarsus: hock condyle -> organic tapered shaft -> metatarsal ankle pad
            ta_st = [
                (sgn * 0.044, +0.023, 0.108, 0.0110, 0.0122),  # hock joint condyle
                (sgn * 0.044, +0.022, 0.094, 0.0088, 0.0096),  # upper shaft
                (sgn * 0.043, +0.016, 0.074, 0.0072, 0.0080),  # mid-upper taper
                (sgn * 0.042, +0.010, 0.052, 0.0066, 0.0074),  # slender mid-tarsus
                (sgn * 0.042, +0.004, 0.032, 0.0070, 0.0078),  # lower flare
                (sgn * 0.042, -0.001, 0.016, 0.0094, 0.0102),  # metatarsal ankle knuckle
                (sgn * 0.042, -0.003, 0.007, 0.0090, 0.0095),  # plantar foot pad
                (sgn * 0.042, -0.004, 0.003, 0.0064, 0.0064),  # sole contact
            ]
            foot_base = Vector((sgn * 0.042, -0.003, 0.006))
            t_scale = 0.88
        else:
            th_st = [
                (sgn * 0.042, +0.006, 0.246, 0.046, 0.050),
                (sgn * 0.048, +0.012, 0.202, 0.037, 0.041),
                (sgn * 0.048, +0.021, 0.156, 0.024, 0.026),
                (sgn * 0.046, +0.027, 0.120, 0.013, 0.014),
            ]
            # 8-station anatomical rooster tarsus: hock condyle -> organic curved tapered shaft -> ankle pad
            ta_st = [
                (sgn * 0.046, +0.027, 0.126, 0.0120, 0.0134),  # hock joint condyle
                (sgn * 0.046, +0.025, 0.108, 0.0096, 0.0106),  # upper shaft
                (sgn * 0.045, +0.019, 0.084, 0.0078, 0.0088),  # mid-upper taper
                (sgn * 0.044, +0.012, 0.058, 0.0072, 0.0082),  # slender mid-tarsus (spur zone)
                (sgn * 0.044, +0.005, 0.034, 0.0078, 0.0086),  # lower flare
                (sgn * 0.044, -0.001, 0.017, 0.0104, 0.0114),  # metatarsal ankle knuckle
                (sgn * 0.044, -0.003, 0.008, 0.0098, 0.0104),  # plantar foot pad
                (sgn * 0.044, -0.004, 0.003, 0.0070, 0.0070),  # sole contact
            ]
            foot_base = Vector((sgn * 0.044, -0.003, 0.007))
            t_scale = 1.0

        pts = [Vector((s[0], s[1], s[2])) for s in th_st]
        rings = [
            (pts[i], (pts[1] - pts[0]) if i == 0 else ((pts[-1] - pts[-2]) if i == len(pts) - 1 else (pts[i + 1] - pts[i - 1])),
             Vector((0.0, -1.0, 0.0)), s[3], s[4], s[4])
            for i, s in enumerate(th_st)
        ]
        add_loft_tube(bm_th, rings, segs=14)
        parts.append(PartSpec(f"AvianThigh_{side}", link_mesh(f"AvianThigh_{side}", bm_th), rg, mat_idx=3, subsurf=2))

        bm_ta = bmesh.new()
        pts_t = [Vector((s[0], s[1], s[2])) for s in ta_st]
        rings_t = [
            (pts_t[i], (pts_t[1] - pts_t[0]) if i == 0 else ((pts_t[-1] - pts_t[-2]) if i == len(pts_t) - 1 else (pts_t[i + 1] - pts_t[i - 1])),
             Vector((0.0, -1.0, 0.0)), s[3], s[4], s[4])
            for i, s in enumerate(ta_st)
        ]
        add_loft_tube(bm_ta, rings_t, segs=14)
        parts.append(PartSpec(f"AvianTarsus_{side}", link_mesh(f"AvianTarsus_{side}", bm_ta), rg, mat_idx=6, subsurf=1, uv_mode="cyl_leg"))

        toe_defs = [
            ("Inner",  sgn * -28.0,  0.044 * t_scale, 0.008, 0.0046 * t_scale),
            ("Mid",    sgn * +2.0,   0.060 * t_scale, 0.008, 0.0050 * t_scale),
            ("Outer",  sgn * +32.0,  0.046 * t_scale, 0.008, 0.0045 * t_scale),
            ("Hallux", sgn * -155.0, 0.027 * t_scale, 0.014, 0.0042 * t_scale),
        ]
        for tname, yaw_d, tlen, bz, rad in toe_defs:
            parts.extend(_build_articulated_toe_and_claw(side, sgn, rg, foot_base, tname, yaw_d, tlen, bz, rad, t_scale))

        if not is_hen:
            # 5-station organically flared & upward-curving rooster spur (0 spurs on hen!)
            bm_sp = bmesh.new()
            s0 = Vector((sgn * 0.043, +0.012, 0.052))
            s_pts = [
                s0,
                s0 + Vector((-sgn * 0.0045, +0.0055, +0.0012)),
                s0 + Vector((-sgn * 0.0095, +0.0110, +0.0038)),
                s0 + Vector((-sgn * 0.0135, +0.0155, +0.0076)),
                s0 + Vector((-sgn * 0.0160, +0.0185, +0.0120)),
            ]
            s_rads = [0.0054, 0.0042, 0.0032, 0.0022, 0.0012]
            s_rings = [
                (s_pts[i], (s_pts[1] - s_pts[0]) if i == 0 else ((s_pts[-1] - s_pts[-2]) if i == len(s_pts) - 1 else (s_pts[i + 1] - s_pts[i - 1])),
                 Vector((0.0, 0.0, 1.0)), s_rads[i], s_rads[i], s_rads[i])
                for i in range(len(s_pts))
            ]
            add_loft_tube(bm_sp, s_rings, segs=8)
            parts.append(PartSpec(f"AvianSpur_{side}", link_mesh(f"AvianSpur_{side}", bm_sp), rg, mat_idx=1, subsurf=1))
    return parts
