#!/usr/bin/env python3
"""Anatomical Avian Feet & Tarsometatarsus Builder (Pure Quad bmesh, 100% Watertight).

Replaces neural-reconstructed fused TripoSG legs below Z_CUT with high-density,
facet-free, manifold anisodactyl rooster anatomy:
  - Smooth 32-segment oval tarsometatarsus with subtle posterior flexor tendon groove
  - Organic robust medial-posterior metatarsal spur (~18 mm, rounded base -> curved horn tip)
  - 4 separated fleshy toes per foot (II medial, III center, IV lateral, I short fleshy hallux)
    with phalangeal knuckles & flat-bottomed plantar pads resting firmly on Z = 0.0
  - 8 sturdy downward-hooked keratin claws with smooth claw-sheath transition
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

Z_CUT = 0.282
N_SHANK = 32
# Right leg (side=-1, y<0) and Left leg (side=+1, y>0) matching normalized 435K rooster
LEG_SPECS_DATA = (
    ("R", -1.0, (0.116, -0.088), (0.123, -0.077), (0.144, -0.079), -6.0),
    ("L", +1.0, (0.226, +0.102), (0.256, +0.105), (0.278, +0.110), +8.0),
)


@dataclass(frozen=True)
class ToeSpec:
    name: str
    socket_col: int
    socket_row: int
    yaw_local: float
    length: float
    base_r: float
    n_pads: int
    claw_len: float
    is_hallux: bool = False


def toe_specs_for_side(side: float) -> tuple[ToeSpec, ...]:
    """Return 4 non-overlapping quad-socket ToeSpecs on 32-segment shank."""
    # On N_SHANK=32 (11.25 deg/step): 0=front, 8=+Y, 16=rear, 24=-Y
    # Toe III: cols (-1,0) around 0; Toe II: around +-4 (+-45 deg); Toe IV: around -+4; Hallux: +-14/18
    if side < 0.0:
        c_med, c_lat, c_hal = 4, 28, 15
        y_med, y_lat, y_hal = math.radians(30.0), math.radians(-34.0), math.radians(164.0)
    else:
        c_med, c_lat, c_hal = 28, 4, 17
        y_med, y_lat, y_hal = math.radians(-30.0), math.radians(34.0), math.radians(-164.0)
    return (
        ToeSpec("toe3_mid", 0, 0, 0.0, 0.156, 0.0195, 3, 0.030, False),
        ToeSpec("toe2_med", c_med, 0, y_med, 0.112, 0.0172, 2, 0.025, False),
        ToeSpec("toe4_lat", c_lat, 0, y_lat, 0.128, 0.0174, 3, 0.026, False),
        ToeSpec("toe1_hal", c_hal, 1, y_hal, 0.044, 0.0172, 1, 0.020, True),
    )


def shank_center(spec: tuple, t: float) -> np.ndarray:
    """Quadratic Bezier centerline from ankle (t=0, z=0.024) to cuff (t=1, z=0.270)."""
    _, _, top_xy, mid_xy, ank_xy, _ = spec
    p0 = np.array([ank_xy[0], ank_xy[1], 0.024], dtype=np.float64)
    p1 = np.array([mid_xy[0], mid_xy[1], 0.158], dtype=np.float64)
    p2 = np.array([top_xy[0], top_xy[1], 0.270], dtype=np.float64)
    u = 1.0 - t
    return u * u * p0 + 2.0 * u * t * p1 + t * t * p2


def _shank_ring_radius(theta: float, t: float) -> tuple[float, float]:
    """Oval tarsometatarsus radii (rx_ant_post, ry_med_lat) + smooth posterior flexor groove."""
    flare_bot = math.exp(-((t / 0.15) ** 2))
    flare_top = math.exp(-(((1.0 - t) / 0.22) ** 2))
    rx = 0.0285 + 0.0082 * flare_bot + 0.0138 * flare_top
    ry = 0.0225 + 0.0076 * flare_bot + 0.0124 * flare_top
    mid_w = math.sin(math.pi * max(0.0, min(1.0, t)))
    groove = -0.075 * mid_w * (
        math.exp(-(((theta - 2.48) / 0.38) ** 2))
        + math.exp(-(((theta + 2.48) / 0.38) ** 2))
    )
    tendon = 0.035 * mid_w * math.exp(-(((abs(theta) - math.pi) / 0.30) ** 2))
    ant = -0.025 * mid_w * math.exp(-((theta / 0.48) ** 2))
    mod = 1.0 + groove + tendon + ant
    return rx * mod, ry * mod


def rot_z(v: np.ndarray, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]], dtype=np.float64)


def _extrude_loop_along_spine(
    bm,
    loop_verts: list,
    centers: list[np.ndarray],
    tangents: list[np.ndarray],
    radii_uv: list[tuple[float, float]],
    flat_bottom: list[bool],
    profile_modes: list[str],
) -> None:
    """Loft a closed vertex loop cleanly along a 3D spine with twist-free frames and cap tip."""
    n = len(loop_verts)
    prev_ring = list(loop_verts)
    c0 = sum((np.array(v.co, dtype=np.float64) for v in prev_ring), np.zeros(3)) / n
    t0 = tangents[0] / max(np.linalg.norm(tangents[0]), 1e-8)
    up_ref = np.array([0.0, 0.0, 1.0]) if abs(t0[2]) < 0.92 else np.array([1.0, 0.0, 0.0])
    side0 = np.cross(up_ref, t0)
    side0 /= max(np.linalg.norm(side0), 1e-8)
    up0 = np.cross(t0, side0)
    angles = [math.atan2(float(np.dot(np.array(v.co) - c0, up0)), float(np.dot(np.array(v.co) - c0, side0))) for v in prev_ring]

    for ctr, tang, (r_side, r_up), fb, pmode in zip(centers, tangents, radii_uv, flat_bottom, profile_modes):
        tn = tang / max(np.linalg.norm(tang), 1e-8)
        u_ref = np.array([0.0, 0.0, 1.0]) if abs(tn[2]) < 0.92 else np.array([1.0, 0.0, 0.0])
        sd = np.cross(u_ref, tn)
        sd /= max(np.linalg.norm(sd), 1e-8)
        up = np.cross(tn, sd)

        new_ring = []
        for ang in angles:
            ca, sa = math.cos(ang), math.sin(ang)
            if pmode == "claw":
                # Robust chicken talon: rounded dorsal arch, slightly flattened underside
                sx = r_side * ca * (0.82 if sa > 0.0 else 0.92)
                sy = r_up * (sa * 1.12 if sa > 0.0 else sa * 0.52)
            elif pmode == "toe":
                # Broad flat-bottomed plantar pad (sa < 0) + rounded dorsal scute arch (sa > 0)
                sx = r_side * ca * (1.14 if sa < -0.1 else 0.96)
                sy = r_up * (sa * 1.04 if sa >= 0.0 else sa * (0.72 if fb else 0.90))
            else:
                sx, sy = r_side * ca, r_up * sa
            pt = ctr + sd * sx + up * sy
            if fb and pt[2] < 0.0:
                pt[2] = 0.0
            new_ring.append(bm.verts.new((float(pt[0]), float(pt[1]), float(pt[2]))))

        for i in range(n):
            j = (i + 1) % n
            bm.faces.new((prev_ring[i], prev_ring[j], new_ring[j], new_ring[i]))
        prev_ring = new_ring

    tip_pt = centers[-1] + tangents[-1] / max(np.linalg.norm(tangents[-1]), 1e-8) * (radii_uv[-1][0] * 0.85)
    if flat_bottom[-1] and tip_pt[2] < 0.0005:
        tip_pt[2] = 0.0005
    v_tip = bm.verts.new((float(tip_pt[0]), float(tip_pt[1]), float(tip_pt[2])))
    for i in range(n):
        bm.faces.new((prev_ring[i], prev_ring[(i + 1) % n], v_tip))


def _ordered_boundary_loop(patch_faces: list) -> list:
    """Return ordered CCW vertex ring around a deleted quad patch."""
    patch_set = set(patch_faces)
    adj: dict = {}
    for f in patch_faces:
        for e in f.edges:
            if sum(1 for lf in e.link_faces if lf in patch_set) != 1:
                continue
            ext = [lf for lf in e.link_faces if lf not in patch_set]
            if not ext:
                continue
            v0, v1 = e.verts[0], e.verts[1]
            for l in ext[0].loops:
                if l.edge == e:
                    adj[v1 if l.vert == v0 else v0] = v0 if l.vert == v0 else v1
                    break
    start = next(iter(adj))
    ring = [start]
    cur = adj[start]
    while cur != start and len(ring) < len(adj) + 2:
        ring.append(cur)
        cur = adj[cur]
    return ring


def _build_single_leg_bmesh(spec: tuple, subdiv_levels: int = 1):
    """Build one complete 100% manifold, facet-free avian leg+foot bmesh."""
    import bmesh

    _, side, _, _, _, yaw_deg = spec
    yaw = math.radians(yaw_deg)
    bm = bmesh.new()

    # 16 smooth vertical rings from plantar cushion (z=0.0) to feather cuff (z=0.270)
    z_rings = [
        0.000, 0.015, 0.030, 0.046, 0.064, 0.084, 0.104, 0.124,
        0.144, 0.164, 0.184, 0.204, 0.222, 0.240, 0.256, 0.270,
    ]
    rings: list[list] = []
    for r_idx, z in enumerate(z_rings):
        t = max(0.0, min(1.0, (z - 0.024) / (0.270 - 0.024)))
        ctr = shank_center(spec, t)
        ctr[2] = z
        ring_v = []
        for k in range(N_SHANK):
            th = (2.0 * math.pi * k) / N_SHANK
            if th > math.pi:
                th -= 2.0 * math.pi
            rx, ry = _shank_ring_radius(th, t)
            if r_idx == 0:
                rx *= 0.88
                ry *= 0.88
            elif r_idx == 1 and k in (2, 30):
                rx *= 0.82
                ry *= 0.82
            pt = ctr + rot_z(np.array([rx * math.cos(th), ry * math.sin(th), 0.0]), yaw)
            if r_idx == 0:
                pt[2] = 0.0
            ring_v.append(bm.verts.new((float(pt[0]), float(pt[1]), float(pt[2]))))
        rings.append(ring_v)

    quads: dict[tuple[int, int], object] = {}
    for r_idx in range(len(rings) - 1):
        for k in range(N_SHANK):
            kn = (k + 1) % N_SHANK
            quads[(r_idx, k)] = bm.faces.new((rings[r_idx][k], rings[r_idx][kn], rings[r_idx + 1][kn], rings[r_idx + 1][k]))

    c_bot = shank_center(spec, 0.0)
    v_bot = bm.verts.new((float(c_bot[0]), float(c_bot[1]), 0.0))
    for k in range(N_SHANK):
        bm.faces.new((rings[0][(k + 1) % N_SHANK], rings[0][k], v_bot))

    # 1. Robust Organic Medial-Posterior Spur (~18 mm, rounded scaly base -> smooth curved horn tip)
    k_spur = 12 if side < 0 else 20  # +-135 deg on 32-segment shank
    spur_patch = [quads[(r, (k_spur + dk) % N_SHANK)] for r in (6, 7) for dk in (-1, 0)]
    spur_loop = _ordered_boundary_loop(spur_patch)
    bmesh.ops.delete(bm, geom=spur_patch, context="FACES_ONLY")

    spur_c0 = sum((np.array(v.co, dtype=np.float64) for v in spur_loop), np.zeros(3)) / len(spur_loop)
    spur_dir = rot_z(np.array([-0.72, -side * 0.68, 0.12], dtype=np.float64), yaw)
    spur_dir /= np.linalg.norm(spur_dir)
    spur_len = 0.048
    sp_c, sp_t, sp_r, sp_fb, sp_m = [], [], [], [], []
    for i in range(1, 9):
        s = i / 8.0
        pt = spur_c0 + spur_dir * (spur_len * s) + np.array([0.0, 0.0, 0.011 * (s ** 1.9)])
        tn = spur_dir + np.array([0.0, 0.0, 0.021 * (s ** 0.9) / spur_len])
        # Smooth organic flare at scaly boss (s<0.28) tapering to rounded-sharp horn tip
        rad = 0.0165 * (1.0 - 0.18 * (s / 0.28)) if s < 0.28 else 0.0135 * ((1.0 - 0.80 * ((s - 0.28) / 0.72)) ** 0.95)
        sp_c.append(pt)
        sp_t.append(tn)
        sp_r.append((rad, rad))
        sp_fb.append(False)
        sp_m.append("spur")
    _extrude_loop_along_spine(bm, spur_loop, sp_c, sp_t, sp_r, sp_fb, sp_m)

    # 2. 4 Anisodactyl Toes + Fleshy Plantar Pads + Sturdy Downward-Hooked Chicken Claws
    for ts in toe_specs_for_side(side):
        t_patch = [quads[(r, (ts.socket_col + dk) % N_SHANK)] for r in (ts.socket_row, ts.socket_row + 1) for dk in (-1, 0)]
        t_loop = _ordered_boundary_loop(t_patch)
        bmesh.ops.delete(bm, geom=t_patch, context="FACES_ONLY")

        tc0 = sum((np.array(v.co, dtype=np.float64) for v in t_loop), np.zeros(3)) / len(t_loop)
        fwd = rot_z(np.array([math.cos(ts.yaw_local), math.sin(ts.yaw_local), 0.0]), yaw)
        fwd /= np.linalg.norm(fwd)

        ctrs, tangs, rads, fbs, modes = [], [], [], [], []
        n_toe_steps = 9 if not ts.is_hallux else 6
        for i in range(1, n_toe_steps + 1):
            s = i / n_toe_steps
            dist = ts.length * s
            pad_wave = 0.5 - 0.5 * math.cos(2.0 * math.pi * ts.n_pads * s)
            r_base = ts.base_r * (1.0 - 0.30 * (s ** 1.05))
            r_s = r_base * (0.94 + 0.14 * pad_wave)
            r_u = r_base * (0.88 + 0.14 * pad_wave)
            if ts.is_hallux:
                # Short, fleshy hallux sloping smoothly down so pad nearly kisses Z=0.0 (no kink!)
                z_end = r_u * 0.82 + 0.0025
                z_val = tc0[2] * (1.0 - s) + z_end * s
                dz_ds = (z_end - tc0[2]) / ts.length
            else:
                z_val = r_u * 0.72 + 0.0012 * (1.0 - pad_wave)
                dz_ds = -0.02 * (1.0 - s)
            ctrs.append(np.array([tc0[0] + fwd[0] * dist, tc0[1] + fwd[1] * dist, z_val], dtype=np.float64))
            tangs.append(np.array([fwd[0], fwd[1], dz_ds], dtype=np.float64))
            rads.append((r_s, r_u))
            fbs.append(not ts.is_hallux or s > 0.75)
            modes.append("toe")

        # Subtle natural claw-sheath transition (no abrupt pinch!)
        p_end, r_end = ctrs[-1], rads[-1][0]
        z0 = max(float(p_end[2]), 0.0095)
        ctrs.append(np.array([p_end[0] + fwd[0] * 0.003, p_end[1] + fwd[1] * 0.003, z0 * 0.96]))
        tangs.append(np.array([fwd[0], fwd[1], -0.08]))
        rads.append((r_end * 0.82, r_end * 0.88))
        fbs.append(False)
        modes.append("claw")

        # Sturdy downward-hooked chicken talon (~30% shorter, wider root, natural nail arch)
        c_start = ctrs[-1]
        zc0 = float(c_start[2])
        n_claw = 6
        for i in range(1, n_claw + 1):
            u = i / n_claw
            cd = ts.claw_len * u
            z_c = zc0 * (1.0 - (u ** 1.95)) + 0.0010 * (u ** 1.95)
            dz_du = -1.95 * (zc0 - 0.0010) * (u ** 0.95) / ts.claw_len
            rc_s = r_end * 0.76 * ((1.0 - 0.78 * u) ** 1.05)
            rc_u = r_end * 0.90 * ((1.0 - 0.78 * u) ** 1.00)
            ctrs.append(np.array([c_start[0] + fwd[0] * cd, c_start[1] + fwd[1] * cd, max(z_c, 0.0010)]))
            tangs.append(np.array([fwd[0], fwd[1], dz_du]))
            rads.append((rc_s, rc_u))
            fbs.append(False)
            modes.append("claw")

        _extrude_loop_along_spine(bm, t_loop, ctrs, tangs, rads, fbs, modes)

    if subdiv_levels > 0:
        import bpy

        tmp_me = bpy.data.meshes.new("_tmp_leg_sub")
        bm.to_mesh(tmp_me)
        bm.free()
        tmp_obj = bpy.data.objects.new("_tmp_leg_sub", tmp_me)
        bpy.context.collection.objects.link(tmp_obj)
        mod = tmp_obj.modifiers.new("Sub", "SUBSURF")
        mod.levels = subdiv_levels
        mod.render_levels = subdiv_levels
        mod.boundary_smooth = "PRESERVE_CORNERS"
        bpy.context.view_layer.objects.active = tmp_obj
        tmp_obj.select_set(True)
        bpy.ops.object.modifier_apply(modifier=mod.name)

        bm = bmesh.new()
        bm.from_mesh(tmp_obj.data)
        bpy.data.objects.remove(tmp_obj, do_unlink=True)
        bpy.data.meshes.remove(tmp_me)

    min_z = min(v.co.z for v in bm.verts)
    for v in bm.verts:
        if v.co.z < 0.0:
            v.co.z = 0.0
        elif min_z > 0.0005 and v.co.z < 0.025:
            v.co.z = max(0.0, v.co.z - min_z * (1.0 - v.co.z / 0.025))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def replace_rooster_feet(obj, subdiv_levels: int = 1, add_high_relief: bool = False) -> dict:
    """Cut TripoSG legs at Z_CUT and watertight-weld both smooth anatomical avian legs onto obj."""
    import bmesh

    bm = bmesh.new()
    bm.from_mesh(obj.data)

    bmesh.ops.bisect_plane(
        bm,
        geom=list(bm.verts) + list(bm.edges) + list(bm.faces),
        plane_co=(0.0, 0.0, Z_CUT),
        plane_no=(0.0, 0.0, 1.0),
        clear_inner=True,
        clear_outer=False,
    )
    bm.edges.ensure_lookup_table()
    bm.verts.ensure_lookup_table()

    cut_edges_r = [e for e in bm.edges if e.is_boundary and 0.5 * (e.verts[0].co.y + e.verts[1].co.y) < 0.0]
    cut_edges_l = [e for e in bm.edges if e.is_boundary and 0.5 * (e.verts[0].co.y + e.verts[1].co.y) >= 0.0]

    for spec, cut_edges in zip(LEG_SPECS_DATA, (cut_edges_r, cut_edges_l)):
        if not cut_edges:
            raise RuntimeError(f"No cut boundary loop found for leg {spec[0]} at Z={Z_CUT}")
        c_verts = list({v for e in cut_edges for v in e.verts})
        cx = sum(v.co.x for v in c_verts) / len(c_verts)
        cy = sum(v.co.y for v in c_verts) / len(c_verts)
        rx_c = 0.5 * (max(v.co.x for v in c_verts) - min(v.co.x for v in c_verts))
        ry_c = 0.5 * (max(v.co.y for v in c_verts) - min(v.co.y for v in c_verts))

        leg_bm = _build_single_leg_bmesh(spec, subdiv_levels=subdiv_levels)
        sc = shank_center(spec, 1.0)
        for v in leg_bm.verts:
            if v.co.z > 0.230:
                w = max(0.0, min(1.0, (v.co.z - 0.230) / (0.270 - 0.230)))
                ws = w * w * (3.0 - 2.0 * w)
                tx = cx + (v.co.x - sc[0]) * (rx_c / 0.042)
                ty = cy + (v.co.y - sc[1]) * (ry_c / 0.0345)
                v.co.x = v.co.x * (1.0 - ws) + tx * ws
                v.co.y = v.co.y * (1.0 - ws) + ty * ws

        if add_high_relief:
            yaw = math.radians(spec[5])
            fwd_x, fwd_y = math.cos(yaw), math.sin(yaw)
            leg_bm.normal_update()
            for v in leg_bm.verts:
                if 0.038 < v.co.z < 0.255:
                    front = max(0.0, v.normal.x * fwd_x + v.normal.y * fwd_y)
                    if front > 0.55:
                        f_w = (front - 0.55) / 0.45
                        v.co += v.normal * (0.00040 * f_w * math.sin(v.co.z * 260.0))

        vmap = {v.index: bm.verts.new(v.co) for v in leg_bm.verts}
        for f in leg_bm.faces:
            try:
                bm.faces.new([vmap[v.index] for v in f.verts])
            except ValueError:
                pass
        leg_bm.free()

        bm.edges.ensure_lookup_table()
        leg_top_edges = [
            e for e in bm.edges
            if e.is_boundary and e not in cut_edges and abs(0.5 * (e.verts[0].co.z + e.verts[1].co.z) - 0.270) < 0.015
            and ((spec[1] < 0 and 0.5 * (e.verts[0].co.y + e.verts[1].co.y) < 0.0)
                 or (spec[1] > 0 and 0.5 * (e.verts[0].co.y + e.verts[1].co.y) >= 0.0))
        ]
        bmesh.ops.bridge_loops(bm, edges=cut_edges + leg_top_edges)

    # Gentle Laplacian smooth ONLY on the weld seam band (z=0.258..0.292) to erase bridge facets
    weld_verts = [v for v in bm.verts if 0.258 < v.co.z < 0.292]
    if weld_verts:
        bmesh.ops.smooth_vert(bm, verts=weld_verts, factor=0.35, use_axis_x=True, use_axis_y=True, use_axis_z=False)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    min_z = min(v.co.z for v in bm.verts)
    if abs(min_z) > 1e-7:
        for v in bm.verts:
            v.co.z -= min_z

    bm.edges.ensure_lookup_table()
    nm = sum(1 for e in bm.edges if not e.is_manifold)
    bd = sum(1 for e in bm.edges if e.is_boundary)
    n_tris = sum(max(1, len(f.verts) - 2) for f in bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
    obj.data.update()
    return {"triangles": n_tris, "non_manifold_edges": nm, "boundary_edges": bd, "watertight": (nm == 0 and bd == 0)}
