"""Avian limbs (solid folded wings, inverted-V tail + sickles, thighs, scaled legs & toes)."""
from __future__ import annotations

import math
from typing import Sequence

import bmesh
from mathutils import Vector

from avian_mesh import PartSpec, add_loft_tube, link_mesh


def build_wings() -> list[PartSpec]:
    """Solid anatomical folded wings seated on upper-mid flank (Z in [0.215, 0.305], above belly).

    Sculpted as a real airfoil shell (rounded leading-edge covert bow, concave inner flank face,
    crisp tapered trailing edge + 4 layered primary flight-feather tips for clean Jump Flap spread).
    """
    parts: list[PartSpec] = []
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        bm = bmesh.new()
        w_st = [
            (sgn * 0.062, -0.092, 0.272, 0.012, 0.019, 0.016),  # seated shoulder/carpal bow
            (sgn * 0.075, -0.070, 0.270, 0.018, 0.032, 0.030),  # muscular shoulder + coverts
            (sgn * 0.082, -0.035, 0.266, 0.019, 0.038, 0.042),  # widest covert dome
            (sgn * 0.083, +0.008, 0.262, 0.017, 0.036, 0.046),  # mid-wing secondaries
            (sgn * 0.079, +0.052, 0.260, 0.013, 0.030, 0.040),  # rear secondaries
            (sgn * 0.072, +0.094, 0.262, 0.009, 0.022, 0.028),  # folded primaries
            (sgn * 0.062, +0.128, 0.267, 0.006, 0.014, 0.016),  # tapered primary tip
            (sgn * 0.054, +0.152, 0.272, 0.0032, 0.007, 0.007), # primary point
        ]
        pts = [Vector((s[0], s[1], s[2])) for s in w_st]
        rings = [
            (pts[i], (pts[1] - pts[0]) if i == 0 else ((pts[-1] - pts[-2]) if i == len(pts) - 1 else (pts[i + 1] - pts[i - 1])),
             Vector((0.0, 0.0, 1.0)), s[3], s[4], s[5])
            for i, s in enumerate(w_st)
        ]
        vert_rings = add_loft_tube(bm, rings, segs=16)
        # Sculpt true airfoil cross-section: concave inner flank face + thin crisp ventral trailing edge
        for r_idx, ring in enumerate(vert_rings):
            zc = w_st[r_idx][2]
            xc = abs(w_st[r_idx][0])
            for v in ring:
                # Flatten inner medial face cleanly against torso contour
                if sgn * v.co.x < xc - 0.002:
                    v.co.x = sgn * (xc - 0.002 - 0.30 * ((xc - 0.002) - sgn * v.co.x))
                # Taper bottom trailing edge (secondaries/primaries) into crisp airfoil blade
                if v.co.z < zc - 0.008:
                    t = min(1.0, (zc - 0.008 - v.co.z) / 0.036)
                    v.co.x = sgn * (abs(v.co.x) * (1.0 - 0.10 * t) + (xc - 0.003) * (0.10 * t))
        parts.append(PartSpec(f"AvianWing_{side}", link_mesh(f"AvianWing_{side}", bm), f"wing_{side.lower()}", mat_idx=4, subsurf=2, uv_mode="wing"))

        # 4 sculpted overlapping primary feather tips tucked seamlessly along outer-rear wing edge
        for p_idx in range(4):
            f = p_idx / 3.0
            y0 = 0.045 + 0.015 * f
            z0 = 0.244 + 0.008 * f
            x0 = sgn * (0.082 - 0.005 * f)
            p_pts = [
                Vector((x0, y0, z0)),
                Vector((sgn * (abs(x0) - 0.006), y0 + 0.042, z0 - 0.006 + 0.005 * f)),
                Vector((sgn * (abs(x0) - 0.016), y0 + 0.082, z0 + 0.002 + 0.008 * f)),
                Vector((sgn * (abs(x0) - 0.025), y0 + 0.114 - 0.010 * f, z0 + 0.012 + 0.008 * f)),
            ]
            parts.append(
                _build_feather_blade(
                    f"AvianPrimary_{side}_{p_idx}",
                    p_pts,
                    [0.011, 0.012, 0.009, 0.0032],
                    0.0022,
                    sgn * math.radians(82.0),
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


def build_tail() -> list[PartSpec]:
    """Full feathered tail base + inverted-V (^) rectrices + arching 3D main & lesser sickles."""
    parts: list[PartSpec] = []
    # 0. Plump tail-base covert cushion bridging rump cleanly into rectrix fan
    bm_base = bmesh.new()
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
            x0 = sgn * (0.008 + 0.022 * frac)
            y0 = 0.118 - 0.010 * frac
            z0 = 0.285 - 0.022 * frac
            length = 0.140 - 0.024 * frac
            pitch = math.radians(52.0 - 16.0 * frac)
            splay = sgn * math.radians(6.0 + 11.0 * frac)
            pts = [
                Vector((
                    x0 + math.sin(splay) * length * (k / 4.0),
                    y0 + math.cos(pitch) * length * (k / 4.0),
                    z0 + math.sin(pitch) * length * (k / 4.0) - 0.012 * ((k / 4.0) ** 2),
                ))
                for k in range(5)
            ]
            widths = [0.008, 0.013, 0.014, 0.011, 0.0045]
            roll = sgn * math.radians(68.0 - 10.0 * frac)
            parts.append(_build_feather_blade(f"AvianRectrix_{side}_{idx}", pts, widths, 0.0024, roll, mat_idx=5, rig_group="tail"))

    sickle_defs = [
        ("MainL",  +0.007, 0.455, 0.288, 0.305, 0.014, +18.0),
        ("MainR",  -0.007, 0.455, 0.288, 0.305, 0.014, -18.0),
        ("LessL1", +0.018, 0.422, 0.268, 0.285, 0.012, +32.0),
        ("LessR1", -0.018, 0.422, 0.268, 0.285, 0.012, -32.0),
        ("LessL2", +0.028, 0.388, 0.245, 0.265, 0.011, +44.0),
        ("LessR2", -0.028, 0.388, 0.245, 0.265, 0.011, -44.0),
    ]
    for sname, x_off, z_pk, y_end, z_end, wm, rdeg in sickle_defs:
        p0 = Vector((x_off * 0.6, 0.112, 0.292))
        p1 = Vector((x_off * 1.1, 0.162, z_pk))
        p2 = Vector((x_off * 1.5, 0.235, z_pk - 0.028))
        p3 = Vector((x_off * 1.7, y_end, z_end))
        pts = [
            ((1 - k / 6.0) ** 3) * p0
            + 3 * ((1 - k / 6.0) ** 2) * (k / 6.0) * p1
            + 3 * (1 - k / 6.0) * ((k / 6.0) ** 2) * p2
            + ((k / 6.0) ** 3) * p3
            for k in range(7)
        ]
        widths = [0.007, wm * 0.9, wm, wm * 0.95, wm * 0.78, wm * 0.52, 0.0032]
        parts.append(_build_feather_blade(f"AvianSickle_{sname}", pts, widths, 0.0022, math.radians(rdeg), mat_idx=5, rig_group="tail"))
    return parts


def build_legs_and_feet() -> list[PartSpec]:
    """Conical feathered thighs + cylindrical-UV tarsus + 4 toes + claws + medial spur."""
    parts: list[PartSpec] = []
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        rg = f"leg_{side.lower()}"
        bm_th = bmesh.new()
        th_st = [
            (sgn * 0.042, +0.006, 0.242, 0.044, 0.048),
            (sgn * 0.048, +0.012, 0.200, 0.036, 0.040),
            (sgn * 0.048, +0.020, 0.154, 0.023, 0.025),
            (sgn * 0.046, +0.026, 0.118, 0.012, 0.012),
        ]
        pts = [Vector((s[0], s[1], s[2])) for s in th_st]
        rings = [
            (pts[i], (pts[1] - pts[0]) if i == 0 else ((pts[-1] - pts[-2]) if i == len(pts) - 1 else (pts[i + 1] - pts[i - 1])),
             Vector((0.0, -1.0, 0.0)), s[3], s[4], s[4])
            for i, s in enumerate(th_st)
        ]
        add_loft_tube(bm_th, rings, segs=12)
        parts.append(PartSpec(f"AvianThigh_{side}", link_mesh(f"AvianThigh_{side}", bm_th), rg, mat_idx=3, subsurf=2))

        bm_ta = bmesh.new()
        ta_st = [
            (sgn * 0.046, +0.026, 0.122, 0.0095, 0.0105),
            (sgn * 0.045, +0.018, 0.085, 0.0078, 0.0085),
            (sgn * 0.044, +0.008, 0.048, 0.0072, 0.0078),
            (sgn * 0.044, -0.002, 0.015, 0.0088, 0.0095),
            (sgn * 0.044, -0.005, 0.005, 0.0075, 0.0075),
        ]
        pts_t = [Vector((s[0], s[1], s[2])) for s in ta_st]
        rings_t = [
            (pts_t[i], (pts_t[1] - pts_t[0]) if i == 0 else ((pts_t[-1] - pts_t[-2]) if i == len(pts_t) - 1 else (pts_t[i + 1] - pts_t[i - 1])),
             Vector((0.0, -1.0, 0.0)), s[3], s[4], s[4])
            for i, s in enumerate(ta_st)
        ]
        add_loft_tube(bm_ta, rings_t, segs=12)
        parts.append(PartSpec(f"AvianTarsus_{side}", link_mesh(f"AvianTarsus_{side}", bm_ta), rg, mat_idx=6, subsurf=1, uv_mode="cyl_leg"))

        foot_base = Vector((sgn * 0.044, -0.003, 0.007))
        toe_defs = [
            ("Inner",  sgn * -28.0,  0.044, 0.007, 0.0045, 0.0046),
            ("Mid",    sgn * +2.0,   0.060, 0.007, 0.0045, 0.0050),
            ("Outer",  sgn * +32.0,  0.046, 0.007, 0.0045, 0.0045),
            ("Hallux", sgn * -155.0, 0.028, 0.014, 0.0050, 0.0042),
        ]
        for tname, yaw_d, tlen, bz, tz, rad in toe_defs:
            ang = math.radians(yaw_d)
            dvec = Vector((math.sin(ang), -math.cos(ang), 0.0))
            p0 = Vector((foot_base.x, foot_base.y, bz))
            p1 = p0 + dvec * (tlen * 0.45) + Vector((0.0, 0.0, (tz - bz) * 0.55))
            p2 = p0 + dvec * tlen + Vector((0.0, 0.0, tz - bz))
            bm_toe = bmesh.new()
            t_pts = [p0, p1, p2]
            t_rads = [rad, rad * 0.85, rad * 0.68]
            t_rings = [
                (t_pts[i], (t_pts[1] - t_pts[0]) if i == 0 else ((t_pts[-1] - t_pts[-2]) if i == 2 else (t_pts[2] - t_pts[0])),
                 Vector((0.0, 0.0, 1.0)), t_rads[i], t_rads[i], t_rads[i] * 0.85)
                for i in range(3)
            ]
            add_loft_tube(bm_toe, t_rings, segs=8)
            parts.append(PartSpec(f"AvianToe_{side}_{tname}", link_mesh(f"AvianToe_{side}_{tname}", bm_toe), rg, mat_idx=6, subsurf=1, uv_mode="cyl_leg"))

            bm_cl = bmesh.new()
            c_pts = [p2 - dvec * 0.002, p2 + dvec * 0.008 - Vector((0.0, 0.0, 0.0012)), p2 + dvec * 0.015 - Vector((0.0, 0.0, 0.0034))]
            c_rads = [rad * 0.64, rad * 0.44, 0.0020]
            c_rings = [
                (c_pts[i], (c_pts[1] - c_pts[0]) if i == 0 else ((c_pts[-1] - c_pts[-2]) if i == 2 else (c_pts[2] - c_pts[0])),
                 Vector((0.0, 0.0, 1.0)), c_rads[i], c_rads[i], c_rads[i])
                for i in range(3)
            ]
            add_loft_tube(bm_cl, c_rings, segs=6)
            parts.append(PartSpec(f"AvianClaw_{side}_{tname}", link_mesh(f"AvianClaw_{side}_{tname}", bm_cl), rg, mat_idx=1, subsurf=1))

        bm_sp = bmesh.new()
        sp_dir = Vector((-sgn * 0.65, 0.72, 0.22)).normalized()
        s0 = Vector((sgn * 0.041, +0.011, 0.052))
        s_pts = [s0, s0 + sp_dir * 0.011, s0 + sp_dir * 0.022]
        s_rads = [0.0044, 0.0030, 0.0020]
        s_rings = [(s_pts[i], sp_dir, Vector((0.0, 0.0, 1.0)), s_rads[i], s_rads[i], s_rads[i]) for i in range(3)]
        add_loft_tube(bm_sp, s_rings, segs=6)
        parts.append(PartSpec(f"AvianSpur_{side}", link_mesh(f"AvianSpur_{side}", bm_sp), rg, mat_idx=1, subsurf=1))
    return parts
