"""Anatomical 1:1 silhouette deformation for AvianRooster (Clay V2.2).

Applies smooth C1 in-memory anatomical proportions matching the heritage rooster
reference photo without modifying the source GLB or breaking mesh topology:
  1. Shorter (-20%) and sturdier (+28%) tarsi/shins/toes with bold curved spurs.
  2. Deeper, fuller barrel chest (+28% forward, +22% wide) & lower rounded belly
     descending smoothly over plump thighs.
  3. +32% thicker, organically curved neck base blending smoothly into chest & back.
  4. Compact, smoothly tucked wings hugged tightly against the flank (zero egg-shoulder
     bulge, zero rear wingtip spike).
  5. Shorter (-38%), stout curved beak; meatier seated comb; fuller teardrop wattles;
     recessed eye with natural eyelid rim.
"""
from __future__ import annotations

import bmesh
import bpy
import mathutils
import numpy as np


def bake_armature_to_world(obj) -> None:
    """Bake any active Armature/parent transform into obj.data in world space.

    Guarantees 1:1 geometric alignment between the rendered base mesh and all
    groom plumes (no rest-pose vs posed-armature offset).
    """
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(depsgraph)
    eval_mesh = eval_obj.to_mesh()
    mw = np.array(eval_obj.matrix_world, dtype=np.float64)
    n_verts = len(eval_mesh.vertices)
    co = np.empty(n_verts * 3, dtype=np.float64)
    eval_mesh.vertices.foreach_get("co", co)
    world_co = ((co.reshape(-1, 3) @ mw[:3, :3].T) + mw[:3, 3]).astype(np.float32)
    eval_obj.to_mesh_clear()

    # Remove armature/deform modifiers and detach parent cleanly
    for mod in list(obj.modifiers):
        obj.modifiers.remove(mod)
    obj.parent = None
    obj.matrix_world = mathutils.Matrix.Identity(4)

    obj.data.vertices.foreach_set("co", world_co.reshape(-1))
    obj.data.update()


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    span = edge1 - edge0
    if abs(span) < 1e-8:
        span = 1e-8
    t = np.clip((x - edge0) / span, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _gauss(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    d = (x - mu) / max(sigma, 1e-8)
    return np.exp(-0.5 * d * d)


def remove_old_tail_blades(obj) -> int:
    """Remove legacy jagged tail-blade polygons (material_index == 1) in-memory."""
    mesh = obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    to_del = [f for f in bm.faces if f.material_index == 1]
    n_del = len(to_del)
    if to_del:
        bmesh.ops.delete(bm, geom=to_del, context="FACES")
        loose = [v for v in bm.verts if not v.link_faces]
        if loose:
            bmesh.ops.delete(bm, geom=loose, context="VERTS")
        bm.to_mesh(mesh)
        mesh.update()
    bm.free()
    return n_del


def _get_dominant_groups(obj) -> list[str]:
    vg_names = {vg.index: vg.name for vg in obj.vertex_groups}
    out = []
    for v in obj.data.vertices:
        if v.groups:
            dom = max(v.groups, key=lambda g: g.weight)
            out.append(vg_names.get(dom.group, ""))
        else:
            out.append("")
    return out


def apply_rooster_silhouette_v2(obj) -> dict:
    """Apply smooth 1:1 anatomical silhouette corrections in-memory on obj."""
    mesh = obj.data
    mw = np.array(obj.matrix_world, dtype=np.float64)
    mw_inv = np.linalg.inv(mw)
    rot = mw[:3, :3]
    rot_inv = mw_inv[:3, :3]

    n_verts = len(mesh.vertices)
    local_co = np.empty(n_verts * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", local_co)
    v = (local_co.reshape(-1, 3) @ rot.T) + mw[:3, 3]

    is_eye = np.zeros(n_verts, dtype=bool)
    for poly in mesh.polygons:
        if poly.material_index == 2:
            for vi in poly.vertices:
                is_eye[vi] = True

    dom_groups = np.array(_get_dominant_groups(obj))
    is_head = dom_groups == "head"
    is_wing_l = np.isin(dom_groups, ["wing_l_shoulder", "wing_l_elbow", "wing_l_wrist"])
    is_wing_r = np.isin(dom_groups, ["wing_r_shoulder", "wing_r_elbow", "wing_r_wrist"])
    is_wing = is_wing_l | is_wing_r
    is_leg_l = np.isin(dom_groups, ["leg_l_tarsus", "leg_l_shin", "leg_l_toe"])
    is_leg_r = np.isin(dom_groups, ["leg_r_tarsus", "leg_r_shin", "leg_r_toe"])
    is_toe = np.isin(dom_groups, ["leg_l_toe", "leg_r_toe"])

    x = v[:, 0].copy()
    y = v[:, 1].copy()
    z = v[:, 2].copy()

    # ------------------------------------------------------------------
    # 1. LEGS: Shorten exposed tarsus/shin ~20% & thicken ~28% + sturdy toes
    # ------------------------------------------------------------------
    leg_shorten = 0.024
    w_above_ankle = _smoothstep(0.012, 0.128, z)
    z = z - leg_shorten * w_above_ankle

    for mask, side_sign in ((is_leg_l, 1.0), (is_leg_r, -1.0)):
        m_shank = mask & (~is_toe) & (v[:, 2] > 0.008) & (v[:, 2] < 0.125)
        if np.any(m_shank):
            cx = side_sign * 0.041
            cy = 0.019
            dx = x[m_shank] - cx
            dy = y[m_shank] - cy
            w_spur = _gauss(v[m_shank, 2], 0.044, 0.014) * _smoothstep(0.022, 0.034, y[m_shank])
            scale = 1.28 + 0.18 * w_spur
            x[m_shank] = cx + dx * scale
            y[m_shank] = cy + dy * scale

        m_t = mask & is_toe
        if np.any(m_t):
            z[m_t] = z[m_t] * 1.24
            cx_t = side_sign * 0.042
            x[m_t] = cx_t + (x[m_t] - cx_t) * 1.14

    # ------------------------------------------------------------------
    # 2. BODY: Athletic proud barrel chest (+22% forward, +18% wide) & rounded belly
    # ------------------------------------------------------------------
    non_head = ~is_head
    w_chest_y = _smoothstep(0.02, -0.14, v[:, 1])
    w_chest_z = _gauss(v[:, 2], 0.250, 0.072)
    w_chest = w_chest_y * w_chest_z * non_head
    y = y - 0.020 * w_chest
    x = x * (1.0 + 0.18 * w_chest)

    # Rounded belly / lower keel descending smoothly over upper thighs
    w_belly_y = _gauss(v[:, 1], -0.040, 0.105)
    w_belly_z = _smoothstep(0.285, 0.165, v[:, 2]) * _smoothstep(0.112, 0.152, v[:, 2])
    w_belly = w_belly_y * w_belly_z * non_head
    z = z - 0.024 * w_belly
    x = x * (1.0 + 0.16 * w_belly)

    # Plump thighs (drumsticks) descending smoothly to hock
    is_thigh = np.isin(dom_groups, ["leg_l_thigh", "leg_r_thigh"])
    if np.any(is_thigh):
        w_th = _smoothstep(0.115, 0.185, v[is_thigh, 2])
        sx_t = np.sign(x[is_thigh])
        cx_t = sx_t * 0.046
        x[is_thigh] = cx_t + (x[is_thigh] - cx_t) * (1.0 + 0.24 * w_th)
        y[is_thigh] = 0.010 + (y[is_thigh] - 0.010) * (1.0 + 0.22 * w_th)
        z[is_thigh] = z[is_thigh] - 0.010 * w_th

    # ------------------------------------------------------------------
    # 3. NECK: +24% thicker base, gentle forward-arched slope into back
    # ------------------------------------------------------------------
    w_neck_z = _gauss(v[:, 2], 0.335, 0.048) * _smoothstep(0.415, 0.380, v[:, 2])
    w_neck_y = _smoothstep(-0.02, -0.10, v[:, 1])
    w_neck = w_neck_z * w_neck_y * non_head
    x = x * (1.0 + 0.24 * w_neck)
    y = -0.130 + (y + 0.130) * (1.0 + 0.20 * w_neck)
    # Soften the 90-degree L-corner between back of neck and upper back
    w_nape = _gauss(v[:, 2], 0.315, 0.036) * _gauss(v[:, 1], -0.085, 0.045) * non_head
    z = z + 0.018 * w_nape
    y = y + 0.012 * w_nape

    # ------------------------------------------------------------------
    # 4. WINGS: Compact, flush against torso (eliminates egg-shoulder in Front 360!)
    # ------------------------------------------------------------------
    if np.any(is_wing):
        wy_rear = _smoothstep(0.005, 0.195, v[is_wing, 1])
        w_sh = _smoothstep(0.030, -0.085, v[is_wing, 1])  # front shoulder bow
        # Tuck rear wrist/primaries cleanly forward into flank
        y[is_wing] = y[is_wing] - 0.084 * (wy_rear ** 1.12)
        # Hug entire wing flush against torso (especially shoulder egg & rear tip)
        x[is_wing] = x[is_wing] * (0.84 - 0.07 * w_sh - 0.12 * wy_rear)
        # Lower upper shoulder bulge so neck hackles drape smoothly onto wing bow
        w_top = _smoothstep(0.250, 0.312, v[is_wing, 2])
        z[is_wing] = z[is_wing] - 0.024 * w_top - 0.022 * (wy_rear ** 1.2)

    # ------------------------------------------------------------------
    # 5. HEAD: Shorter (-44%) stout curved beak, meatier comb, smooth wattles, recessed eye
    # ------------------------------------------------------------------
    if np.any(is_head):
        # 5a. Beak: smooth C1 blend (eliminates jaw->wattle step/notch!)
        w_beak_y = _smoothstep(-0.166, -0.215, v[:, 1])
        w_beak_z = _smoothstep(0.398, 0.412, v[:, 2]) * _smoothstep(0.448, 0.436, v[:, 2])
        w_beak = w_beak_y * w_beak_z * is_head.astype(np.float64)
        m_beak = w_beak > 1e-4
        if np.any(m_beak):
            tb = w_beak[m_beak]
            y[m_beak] = y[m_beak] + 0.0210 * tb
            w_base = (1.0 - 0.35 * tb) * w_beak_z[m_beak] * _smoothstep(-0.164, -0.178, v[m_beak, 1])
            x[m_beak] = x[m_beak] * (1.0 + 0.30 * w_base)
            z_mid = 0.422 - leg_shorten
            z[m_beak] = z_mid + (z[m_beak] - z_mid) * (1.0 + 0.22 * w_base)
            z[m_beak] = z[m_beak] - 0.0056 * (tb ** 1.8)

        # 5b. Comb: smooth C1 fleshy base seated firmer on forehead (zero forehead crease!)
        w_comb = _smoothstep(0.442, 0.456, v[:, 2]) * is_head.astype(np.float64)
        m_comb = w_comb > 1e-4
        if np.any(m_comb):
            tc = np.clip((v[m_comb, 2] - 0.446) / 0.060, 0.0, 1.0)
            wc = w_comb[m_comb]
            x[m_comb] = x[m_comb] * (1.0 + wc * (0.55 - 0.25 * tc))
            z[m_comb] = z[m_comb] - 0.0040 * wc * (0.4 + 0.6 * tc)

        # 5c. Wattles: smooth C1 teardrop lobes seamlessly joined to chin (zero notch!)
        w_wat_z = _smoothstep(0.410, 0.388, v[:, 2])
        w_wat_y = _smoothstep(-0.140, -0.154, v[:, 1])
        w_wat = w_wat_z * w_wat_y * is_head.astype(np.float64)
        m_wat = w_wat > 1e-4
        if np.any(m_wat):
            tw = w_wat[m_wat]
            t_depth = np.clip((0.408 - v[m_wat, 2]) / 0.040, 0.0, 1.0)
            x[m_wat] = x[m_wat] * (1.0 + 0.46 * tw * np.sin(np.pi * np.clip(t_depth, 0.08, 0.92)))
            y_center = -0.160
            y[m_wat] = y_center + (y[m_wat] - y_center) * (1.0 + 0.28 * tw)
            z[m_wat] = z[m_wat] - 0.0045 * (tw ** 1.3)

        # 5d. Eye recess + natural eyelid rim
        if np.any(is_eye):
            x[is_eye] = x[is_eye] - np.sign(x[is_eye]) * 0.0028
        m_lid = is_head & (~is_eye)
        if np.any(m_lid):
            d_eye = np.sqrt((v[m_lid, 1] + 0.155) ** 2 + (v[m_lid, 2] - 0.432) ** 2)
            ring = _gauss(d_eye, 0.0085, 0.0035) * _smoothstep(0.012, 0.020, np.abs(v[m_lid, 0]))
            x[m_lid] = x[m_lid] + np.sign(x[m_lid]) * (0.0018 * ring)

    if np.any(is_head):
        y[is_head] = y[is_head] - 0.008

    z_min = float(z.min())
    if abs(z_min) > 1e-6:
        z = z - z_min

    v_new = np.column_stack([x, y, z])
    local_new = ((v_new - mw[:3, 3]) @ rot_inv.T).astype(np.float32)
    mesh.vertices.foreach_set("co", local_new.reshape(-1))
    mesh.update()

    return {
        "n_verts": n_verts,
        "bbox_min": v_new.min(axis=0).round(4).tolist(),
        "bbox_max": v_new.max(axis=0).round(4).tolist(),
        "leg_shorten_m": leg_shorten,
        "wing_max_y_after": round(float(v_new[is_wing, 1].max()), 4) if np.any(is_wing) else 0.0,
        "beak_tip_y_after": round(float(v_new[is_head, 1].min()), 4) if np.any(is_head) else 0.0,
    }
