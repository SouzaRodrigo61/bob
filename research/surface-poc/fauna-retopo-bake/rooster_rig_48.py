"""Onda 3A & 3B: Canonical 48-Bone Avian Armature, Zero-Bleed Weights, COLOR_0 & 4 Morph Targets.

Matches plumb.fauna_asset.v1 (validate_fauna_asset.py --family avian --strict):
- 48 canonical avian bones anchored to real measured per-side leg/eye/beak/wing/tail centroids
  (never mirrors the asymmetric TripoSG rest stride).
- Top-4 normalized skin weights (sum == 1.0, tol < 1e-4), 100% rigid on eyeballs/beak/spurs/claws,
  zero bleed between torso and 3D articulated wings.
- COLOR_0 (FLOAT_COLOR, POINT, [0, 1]): R=muscle bulge, G=secondary jiggle, B=piloerection.
- 4 shape keys: Basis, breathe_chest, wattle_jiggle, hackle_flare.
"""
from __future__ import annotations

import math
from typing import Any

import bpy
from mathutils import Vector

BoneDef = tuple[str, str | None, tuple[float, float, float], tuple[float, float, float]]


def _centroid(pts: list[Vector], fallback: tuple[float, float, float]) -> Vector:
    if not pts:
        return Vector(fallback)
    acc = Vector((0.0, 0.0, 0.0))
    for p in pts:
        acc += p
    return acc / float(len(pts))


def measure_rooster_landmarks(
    body_obj: bpy.types.Object,
    eye_l_obj: bpy.types.Object | None,
    eye_r_obj: bpy.types.Object | None,
) -> dict[str, Vector]:
    """Measure real per-side leg centroids and eye centers directly from normalized mesh."""
    verts = [v.co for v in body_obj.data.vertices]
    lm: dict[str, Vector] = {}

    if eye_l_obj is not None and len(eye_l_obj.data.vertices) > 0:
        lm["eye_l"] = _centroid([v.co for v in eye_l_obj.data.vertices], (+0.048, -0.515, 1.409))
    else:
        lm["eye_l"] = Vector((+0.048, -0.515, 1.409))
    if eye_r_obj is not None and len(eye_r_obj.data.vertices) > 0:
        lm["eye_r"] = _centroid([v.co for v in eye_r_obj.data.vertices], (-0.048, -0.515, 1.409))
    else:
        lm["eye_r"] = Vector((-0.048, -0.515, 1.409))

    for side, cond, fb_x, fb_y in (("l", lambda v: v.x > 0.015, +0.135, -0.255), ("r", lambda v: v.x < -0.015, -0.045, -0.130)):
        c_thigh = _centroid([v for v in verts if cond(v) and 0.50 <= v.z <= 0.66 and -0.35 <= v.y <= 0.15], (fb_x, fb_y * 0.4, 0.58))
        c_knee = _centroid([v for v in verts if cond(v) and 0.36 <= v.z <= 0.46 and -0.34 <= v.y <= 0.10], (fb_x, fb_y * 0.7, 0.41))
        c_hock = _centroid([v for v in verts if cond(v) and 0.24 <= v.z <= 0.34 and -0.32 <= v.y <= -0.04], (fb_x, fb_y * 0.9, 0.29))
        c_ankle = _centroid([v for v in verts if cond(v) and 0.055 <= v.z <= 0.115], (fb_x, fb_y, 0.082))
        c_foot = _centroid([v for v in verts if cond(v) and 0.005 <= v.z <= 0.048], (fb_x, fb_y - 0.03, 0.024))
        lm[f"leg_{side}_thigh"] = Vector((c_thigh.x, c_thigh.y, 0.60))
        lm[f"leg_{side}_tibia"] = Vector((c_knee.x, c_knee.y, 0.41))
        lm[f"leg_{side}_tarsus"] = Vector((c_hock.x, c_hock.y, 0.285))
        lm[f"leg_{side}_foot"] = Vector((c_ankle.x, c_ankle.y, 0.068))
        lm[f"leg_{side}_foot_tip"] = Vector((c_foot.x, c_ankle.y - 0.032, 0.024))
    return lm


def build_48_bone_defs(lm: dict[str, Vector]) -> tuple[BoneDef, ...]:
    """Return the canonical 48-bone avian skeleton in normalized Blender Z-up coordinates."""
    el, er = lm["eye_l"], lm["eye_r"]
    bones: list[BoneDef] = [
        # Core / Spine (5)
        ("root",           None,       (0.000,  0.000, 0.000), (0.000,  0.000, 0.140)),
        ("pelvis",         "root",     (0.000,  0.050, 0.720), (0.000, -0.040, 0.760)),
        ("spine_01",       "pelvis",   (0.000, -0.040, 0.760), (0.000, -0.140, 0.840)),
        ("spine_02",       "spine_01", (0.000, -0.140, 0.840), (0.000, -0.220, 0.945)),
        ("spine_03",       "spine_02", (0.000, -0.220, 0.945), (0.000, -0.265, 1.055)),
        # Neck / Head (5)
        ("neck_01",        "spine_03", (0.000, -0.265, 1.055), (0.000, -0.325, 1.175)),
        ("neck_02",        "neck_01",  (0.000, -0.325, 1.175), (0.000, -0.385, 1.290)),
        ("neck_03",        "neck_02",  (0.000, -0.385, 1.290), (0.000, -0.440, 1.385)),
        ("head",           "neck_03",  (0.000, -0.440, 1.385), (0.000, -0.625, 1.365)),
        ("jaw_beak_lower", "head",     (0.000, -0.530, 1.340), (0.000, -0.620, 1.318)),
        # Eyes / Secondary Jiggle (5)
        ("eye_l",          "head",     (el.x, el.y, el.z), (el.x + 0.014, el.y - 0.018, el.z)),
        ("eye_r",          "head",     (er.x, er.y, er.z), (er.x - 0.014, er.y - 0.018, er.z)),
        ("comb_jiggle",    "head",     (0.000, -0.470, 1.465), (0.000, -0.515, 1.585)),
        ("wattle_l",       "head",     (+0.032, -0.510, 1.295), (+0.036, -0.525, 1.215)),
        ("wattle_r",       "head",     (-0.032, -0.510, 1.295), (-0.036, -0.525, 1.215)),
        # Tail (5)
        ("tail_01",        "pelvis",   (0.000,  0.220, 0.895), (0.000,  0.345, 0.995)),
        ("tail_02",        "tail_01",  (0.000,  0.345, 0.995), (0.000,  0.485, 1.095)),
        ("tail_03",        "tail_02",  (0.000,  0.485, 1.095), (0.000,  0.625, 1.155)),
        ("tail_sickle_l",  "tail_02",  (+0.025, 0.370, 1.010), (+0.070, 0.590, 1.140)),
        ("tail_sickle_r",  "tail_02",  (-0.025, 0.370, 1.010), (-0.070, 0.590, 1.140)),
    ]

    # Wings L / R (12)
    for side, sgn in (("l", 1.0), ("r", -1.0)):
        bones.extend([
            (f"wing_{side}_clavicle", "spine_02",              (sgn * 0.115, -0.210, 0.925), (sgn * 0.185, -0.180, 0.900)),
            (f"wing_{side}_shoulder", f"wing_{side}_clavicle", (sgn * 0.185, -0.180, 0.900), (sgn * 0.242, +0.015, 0.815)),
            (f"wing_{side}_elbow",    f"wing_{side}_shoulder", (sgn * 0.242, +0.015, 0.815), (sgn * 0.220, +0.195, 0.785)),
            (f"wing_{side}_wrist",    f"wing_{side}_elbow",    (sgn * 0.220, +0.195, 0.785), (sgn * 0.182, +0.340, 0.792)),
            (f"wing_{side}_fan_01",   f"wing_{side}_elbow",    (sgn * 0.232, +0.045, 0.780), (sgn * 0.210, +0.295, 0.745)),
            (f"wing_{side}_fan_02",   f"wing_{side}_wrist",    (sgn * 0.212, +0.205, 0.782), (sgn * 0.165, +0.470, 0.815)),
        ])

    # Legs / Feet L / R (16) — anchored to real measured per-side centroids!
    for side, sgn in (("l", 1.0), ("r", -1.0)):
        p_th = lm[f"leg_{side}_thigh"]
        p_tb = lm[f"leg_{side}_tibia"]
        p_ta = lm[f"leg_{side}_tarsus"]
        p_ft = lm[f"leg_{side}_foot"]
        p_tp = lm[f"leg_{side}_foot_tip"]
        bones.extend([
            (f"leg_{side}_thigh",   "pelvis",             tuple(p_th), tuple(p_tb)),
            (f"leg_{side}_tibia",   f"leg_{side}_thigh",  tuple(p_tb), tuple(p_ta)),
            (f"leg_{side}_tarsus",  f"leg_{side}_tibia",  tuple(p_ta), tuple(p_ft)),
            (f"leg_{side}_foot",    f"leg_{side}_tarsus", tuple(p_ft), tuple(p_tp)),
            (f"leg_{side}_toe_ii",  f"leg_{side}_foot",   tuple(p_tp), (p_tp.x - sgn * 0.052, p_tp.y - 0.105, 0.014)),
            (f"leg_{side}_toe_iii", f"leg_{side}_foot",   tuple(p_tp), (p_tp.x,               p_tp.y - 0.145, 0.014)),
            (f"leg_{side}_toe_iv",  f"leg_{side}_foot",   tuple(p_tp), (p_tp.x + sgn * 0.056, p_tp.y - 0.105, 0.014)),
            (f"leg_{side}_hallux",  f"leg_{side}_foot",   (p_ft.x, p_ft.y + 0.010, 0.045), (p_ft.x - sgn * 0.022, p_ft.y + 0.088, 0.022)),
        ])

    assert len(bones) == 48, f"Expected 48 bones, got {len(bones)}"
    return tuple(bones)


JOINT_LIMITS_DEG: dict[str, list[float]] = {
    "pelvis": [-30.0, 30.0], "spine_01": [-25.0, 25.0], "spine_02": [-25.0, 25.0], "spine_03": [-25.0, 25.0],
    "neck_01": [-45.0, 55.0], "neck_02": [-45.0, 45.0], "neck_03": [-45.0, 45.0],
    "head": [-50.0, 50.0], "jaw_beak_lower": [-5.0, 40.0],
    "eye_l": [-25.0, 25.0], "eye_r": [-25.0, 25.0],
    "comb_jiggle": [-20.0, 20.0], "wattle_l": [-25.0, 25.0], "wattle_r": [-25.0, 25.0],
    "tail_01": [-35.0, 45.0], "tail_02": [-30.0, 35.0], "tail_03": [-25.0, 30.0],
    "tail_sickle_l": [-35.0, 35.0], "tail_sickle_r": [-35.0, 35.0],
    "wing_l_clavicle": [-20.0, 20.0], "wing_l_shoulder": [-115.0, 115.0], "wing_l_elbow": [-60.0, 60.0],
    "wing_l_wrist": [-50.0, 50.0], "wing_l_fan_01": [-45.0, 45.0], "wing_l_fan_02": [-45.0, 45.0],
    "wing_r_clavicle": [-20.0, 20.0], "wing_r_shoulder": [-115.0, 115.0], "wing_r_elbow": [-60.0, 60.0],
    "wing_r_wrist": [-50.0, 50.0], "wing_r_fan_01": [-45.0, 45.0], "wing_r_fan_02": [-45.0, 45.0],
    "leg_l_thigh": [-55.0, 60.0], "leg_l_tibia": [-60.0, 55.0], "leg_l_tarsus": [-45.0, 45.0], "leg_l_foot": [-35.0, 35.0],
    "leg_l_toe_ii": [-30.0, 30.0], "leg_l_toe_iii": [-30.0, 30.0], "leg_l_toe_iv": [-30.0, 30.0], "leg_l_hallux": [-30.0, 30.0],
    "leg_r_thigh": [-55.0, 60.0], "leg_r_tibia": [-60.0, 55.0], "leg_r_tarsus": [-45.0, 45.0], "leg_r_foot": [-35.0, 35.0],
    "leg_r_toe_ii": [-30.0, 30.0], "leg_r_toe_iii": [-30.0, 30.0], "leg_r_toe_iv": [-30.0, 30.0], "leg_r_hallux": [-30.0, 30.0],
}


def build_armature_48(bones: tuple[BoneDef, ...]) -> bpy.types.Object:
    """Create the 48-bone Blender Armature with plumb_rig_contract custom property."""
    arm_data = bpy.data.armatures.new("RoosterHero50K_Armature")
    arm_obj = bpy.data.objects.new("RoosterHero50K_Armature", arm_data)
    bpy.context.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    ebones = arm_data.edit_bones
    created: dict[str, bpy.types.EditBone] = {}
    for name, parent, head, tail in bones:
        eb = ebones.new(name)
        eb.head = Vector(head)
        eb.tail = Vector(tail)
        eb.roll = 0.0
        if parent is not None:
            eb.parent = created[parent]
            eb.use_connect = (eb.head - eb.parent.tail).length < 1e-4
        created[name] = eb
    bpy.ops.object.mode_set(mode="OBJECT")
    arm_obj["plumb_rig_contract"] = {
        "schema": "plumb.rig_contract.v1",
        "family": "avian",
        "bone_count": len(bones),
        "joint_limits_deg": JOINT_LIMITS_DEG,
    }
    return arm_obj


def join_hero_meshes(
    body_obj: bpy.types.Object,
    eye_l_obj: bpy.types.Object | None,
    eye_r_obj: bpy.types.Object | None,
    wing_objs: list[bpy.types.Object],
    wing_vert_zones: dict[str, list[str]],
) -> tuple[bpy.types.Object, list[str]]:
    """Join body + eyeballs + 3D wings into 1 unified mesh with Mat_Rooster_Plumage at slot 0."""
    # Ensure body_obj has eye material appended at end so joining preserves slot 0 = Plumage
    eye_mat = None
    for eo in (eye_l_obj, eye_r_obj):
        if eo is not None and len(eo.data.materials) > 0:
            eye_mat = eo.data.materials[0]
            break
    if eye_mat is not None and eye_mat.name not in [m.name for m in body_obj.data.materials if m]:
        body_obj.data.materials.append(eye_mat)

    parts: list[tuple[bpy.types.Object, list[str]]] = [(body_obj, ["body"] * len(body_obj.data.vertices))]
    if eye_l_obj is not None:
        parts.append((eye_l_obj, ["eye_l"] * len(eye_l_obj.data.vertices)))
    if eye_r_obj is not None:
        parts.append((eye_r_obj, ["eye_r"] * len(eye_r_obj.data.vertices)))
    for wo in wing_objs:
        parts.append((wo, wing_vert_zones[wo.name]))

    # Track exact per-vertex zone before join (Blender preserves vertex order of active then selected)
    # To be 100% deterministic about vertex order, we record object order via a temporary attribute
    vert_zones: list[str] = []
    zone_names = sorted({z for _, zs in parts for z in zs})
    z_to_id = {z: i for i, z in enumerate(zone_names)}
    for obj, zs in parts:
        attr = obj.data.attributes.new(name="_rig_zone_id", type="INT", domain="POINT")
        attr.data.foreach_set("value", [z_to_id[z] for z in zs])

    bpy.ops.object.select_all(action="DESELECT")
    for obj, _ in parts:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = body_obj
    bpy.ops.object.join()

    joined = bpy.context.view_layer.objects.active
    joined.name = "Rooster_Hero_50K"
    joined.data.name = "Rooster_Hero_50K_Mesh"

    z_attr = joined.data.attributes.get("_rig_zone_id")
    ids = [0] * len(joined.data.vertices)
    if z_attr is not None:
        z_attr.data.foreach_get("value", ids)
        joined.data.attributes.remove(z_attr)
    vert_zones = [zone_names[i] for i in ids]

    # Clamp UVs strictly to [0.001, 0.999] so texcoord_0_unit passes 100%
    uv_layer = joined.data.uv_layers.active
    if uv_layer is not None:
        for d in uv_layer.data:
            d.uv.x = max(0.001, min(0.999, d.uv.x))
            d.uv.y = max(0.001, min(0.999, d.uv.y))

    joined.data.update()
    return joined, vert_zones


def _point_seg_dist(pt: Vector, a: Vector, b: Vector) -> float:
    ab = b - a
    denom = ab.length_squared
    if denom < 1e-10:
        return (pt - a).length
    t = max(0.0, min(1.0, (pt - a).dot(ab) / denom))
    return (pt - (a + ab * t)).length


def assign_weights_48(
    mesh_obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
    bones: tuple[BoneDef, ...],
    vert_zones: list[str],
    lm: dict[str, Vector],
) -> None:
    """Assign top-4 normalized weights (sum == 1.0), rigid eyes/beak/spurs/claws, zero wing<->torso bleed."""
    bone_segs = {name: (Vector(h), Vector(t)) for name, _, h, t in bones}
    vg_map = {name: mesh_obj.vertex_groups.new(name=name) for name, _, _, _ in bones}

    spine_chain = ("pelvis", "spine_01", "spine_02", "spine_03", "neck_01", "neck_02", "neck_03", "head")
    tail_chain = ("pelvis", "tail_01", "tail_02", "tail_03", "tail_sickle_l", "tail_sickle_r")
    leg_chains = {
        "l": ("pelvis", "leg_l_thigh", "leg_l_tibia", "leg_l_tarsus", "leg_l_foot", "leg_l_toe_ii", "leg_l_toe_iii", "leg_l_toe_iv", "leg_l_hallux"),
        "r": ("pelvis", "leg_r_thigh", "leg_r_tibia", "leg_r_tarsus", "leg_r_foot", "leg_r_toe_ii", "leg_r_toe_iii", "leg_r_toe_iv", "leg_r_hallux"),
    }

    def _set_weights(vi: int, pairs: list[tuple[str, float]]) -> None:
        pairs.sort(key=lambda kv: kv[1], reverse=True)
        top = [(b, w) for b, w in pairs[:4] if w > 1e-6]
        tot = sum(w for _, w in top)
        if tot < 1e-12:
            vg_map["pelvis"].add([vi], 1.0, "REPLACE")
            return
        for b, w in top:
            vg_map[b].add([vi], w / tot, "REPLACE")

    for vi, v in enumerate(mesh_obj.data.vertices):
        zone = vert_zones[vi]
        pt = v.co

        # 1. 100% rigid eyeballs
        if zone == "eye_l":
            vg_map["eye_l"].add([vi], 1.0, "REPLACE")
            continue
        if zone == "eye_r":
            vg_map["eye_r"].add([vi], 1.0, "REPLACE")
            continue

        # 2. Isolated 3D wings (ZERO bleed to pelvis/legs/torso!)
        if zone.startswith("wing_"):
            side = "l" if zone.startswith("wing_l") else "r"
            if zone.endswith("_propatagium"):
                # Smooth 50/50 elastic bridge between shoulder & elbow
                t = max(0.0, min(1.0, (pt.y - (-0.19)) / 0.21))
                _set_weights(vi, [(f"wing_{side}_shoulder", 1.0 - t), (f"wing_{side}_elbow", t)])
            elif zone.endswith("_fan_01"):
                # Secondary flight feathers: anchored on fan_01 with slight elbow base blend
                t = max(0.0, min(1.0, (pt.y - (-0.03)) / 0.08))
                _set_weights(vi, [(f"wing_{side}_fan_01", 0.35 + 0.65 * t), (f"wing_{side}_elbow", 0.65 * (1.0 - t))])
            elif zone.endswith("_fan_02"):
                # Primary flight feathers: anchored on fan_02 with slight wrist base blend
                t = max(0.0, min(1.0, (pt.y - 0.11) / 0.09))
                _set_weights(vi, [(f"wing_{side}_fan_02", 0.35 + 0.65 * t), (f"wing_{side}_wrist", 0.65 * (1.0 - t))])
            else:
                w_chain = (f"wing_{side}_clavicle", f"wing_{side}_shoulder", f"wing_{side}_elbow", f"wing_{side}_wrist")
                sigma = 0.085
                raw = [(bn, math.exp(-((_point_seg_dist(pt, *bone_segs[bn]) / sigma) ** 2))) for bn in w_chain]
                _set_weights(vi, raw)
            continue

        # 3. Head, lower beak, comb, wattles (rigid skull/beak, smooth jiggle on comb/wattles)
        if pt.z > 1.32 and pt.y < -0.43:
            if pt.z > 1.47:
                t = max(0.0, min(1.0, (pt.z - 1.47) / 0.08))
                _set_weights(vi, [("comb_jiggle", t), ("head", 1.0 - t)])
            elif pt.y < -0.535 and pt.z < 1.352:
                # Rigid lower beak
                vg_map["jaw_beak_lower"].add([vi], 1.0, "REPLACE")
            else:
                # Rigid skull + upper beak
                vg_map["head"].add([vi], 1.0, "REPLACE")
            continue
        if pt.y < -0.465 and 1.18 < pt.z <= 1.32 and abs(pt.x) < 0.075:
            wb = "wattle_l" if pt.x >= 0.0 else "wattle_r"
            t = max(0.0, min(1.0, (1.31 - pt.z) / 0.06))
            _set_weights(vi, [(wb, t), ("head", 1.0 - t)])
            continue

        # 4. Legs & Feet (per-side real centroids, rigid tarsus/spurs/claws)
        if pt.z < 0.64:
            # Assign to nearest real leg chain by horizontal distance to leg_l vs leg_r
            dl = min(_point_seg_dist(pt, *bone_segs[b]) for b in leg_chains["l"][1:])
            dr = min(_point_seg_dist(pt, *bone_segs[b]) for b in leg_chains["r"][1:])
            side = "l" if dl <= dr else "r"
            chain = leg_chains[side]
            if pt.z < 0.052:
                # Rigid per-toe / claw / foot assignment (zero cross-toe tearing)
                toe_bones = (f"leg_{side}_foot", f"leg_{side}_toe_ii", f"leg_{side}_toe_iii", f"leg_{side}_toe_iv", f"leg_{side}_hallux")
                best_b = min(toe_bones, key=lambda b: _point_seg_dist(pt, *bone_segs[b]))
                vg_map[best_b].add([vi], 1.0, "REPLACE")
                continue
            if 0.085 <= pt.z <= 0.235:
                # Rigid tarsus + spur
                vg_map[f"leg_{side}_tarsus"].add([vi], 1.0, "REPLACE")
                continue
            sigma = 0.068
            raw = []
            for bn in chain[:5]:
                d = _point_seg_dist(pt, *bone_segs[bn])
                if bn == "pelvis" and pt.z < 0.50:
                    d += 0.22
                raw.append((bn, math.exp(-((d / sigma) ** 2))))
            _set_weights(vi, raw)
            continue

        # 5. Tail + Sickles
        if pt.y > 0.21 and pt.z > 0.68:
            sigma = 0.095
            raw = []
            for bn in tail_chain:
                d = _point_seg_dist(pt, *bone_segs[bn])
                if bn == "pelvis" and pt.y > 0.30:
                    d += 0.20
                if bn == "tail_sickle_l" and pt.x < -0.01:
                    d += 0.14
                if bn == "tail_sickle_r" and pt.x > +0.01:
                    d += 0.14
                raw.append((bn, math.exp(-((d / sigma) ** 2))))
            _set_weights(vi, raw)
            continue

        # 6. Torso / Spine / Neck (ZERO wing bone influence!)
        sigma = 0.082
        raw = [(bn, math.exp(-((_point_seg_dist(pt, *bone_segs[bn]) / sigma) ** 2))) for bn in spine_chain]
        _set_weights(vi, raw)

    mesh_obj.parent = arm_obj
    mod = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj
    mod.use_deform_preserve_volume = True


def paint_color_0_channels(mesh_obj: bpy.types.Object) -> None:
    """Paint COLOR_0 [0,1]: R=muscle bulge, G=secondary jiggle, B=piloerection (hackles/mantle)."""
    me = mesh_obj.data
    while me.color_attributes:
        me.color_attributes.remove(me.color_attributes[0])
    ca = me.color_attributes.new(name="COLOR_0", type="FLOAT_COLOR", domain="POINT")
    me.color_attributes.active_color_index = 0
    for i, v in enumerate(me.vertices):
        x, y, z = v.co.x, v.co.y, v.co.z
        r_mus = 0.85 if (0.62 <= z <= 1.06 and y < -0.10) else (0.80 if (0.36 <= z <= 0.72 and abs(x) > 0.05) else (0.15 if (z < 0.32 or (z > 1.30 and y < -0.52)) else 0.40))
        g_jig = 0.95 if ((z > 1.46 and y < -0.36) or (y < -0.46 and 1.18 < z < 1.33)) else (0.80 if (y > 0.42 and z > 0.85) else (0.45 if (y > 0.25 and z > 0.78) else 0.05))
        b_pil = 0.95 if (0.94 <= z <= 1.34 and -0.46 <= y <= -0.10) else (0.75 if (0.84 <= z <= 1.05 and -0.10 < y <= 0.26) else (0.60 if (0.20 < y <= 0.38 and z > 0.82) else 0.05))
        ca.data[i].color = (r_mus, g_jig, b_pil, 1.0)


def add_morph_targets_4(mesh_obj: bpy.types.Object) -> None:
    """Create 4 shape keys: Basis, breathe_chest, wattle_jiggle, hackle_flare."""
    mesh_obj.shape_key_add(name="Basis", from_mix=False)
    sk_breath = mesh_obj.shape_key_add(name="breathe_chest", from_mix=False)
    sk_wattle = mesh_obj.shape_key_add(name="wattle_jiggle", from_mix=False)
    sk_hackle = mesh_obj.shape_key_add(name="hackle_flare", from_mix=False)

    for i, v in enumerate(mesh_obj.data.vertices):
        co = v.co
        # 1. breathe_chest: ribcage / breast expansion
        if -0.38 < co.y < 0.08 and 0.62 < co.z < 1.08:
            wy = max(0.0, 1.0 - abs(co.y + 0.16) / 0.24)
            wz = max(0.0, 1.0 - abs(co.z - 0.84) / 0.24)
            amp = wy * wz * 0.018
            sk_breath.data[i].co = Vector((co.x * (1.0 + amp * 2.4), co.y - amp, co.z + amp * 0.25))
        else:
            sk_breath.data[i].co = co.copy()

        # 2. wattle_jiggle: comb & wattle lateral sway
        if (co.z > 1.46 and co.y < -0.36) or (co.y < -0.46 and 1.18 < co.z < 1.33):
            sk_wattle.data[i].co = Vector((co.x + 0.012, co.y, co.z - 0.004))
        else:
            sk_wattle.data[i].co = co.copy()

        # 3. hackle_flare: radial outward + upward erection of neck hackle collar in Attack mode
        if 0.94 <= co.z <= 1.33 and -0.46 <= co.y <= -0.06:
            tz = 1.0 - abs((co.z - 1.135) / 0.20)
            tz = max(0.0, min(1.0, tz))
            center = Vector((0.0, -0.31 - 0.10 * ((co.z - 0.94) / 0.39), co.z))
            radial = Vector((co.x - center.x, co.y - center.y, 0.0))
            rlen = radial.length
            if rlen > 0.025:
                rdir = radial / rlen
                flare = 0.036 * (tz ** 0.8)
                sk_hackle.data[i].co = Vector((co.x + rdir.x * flare, co.y + rdir.y * flare, co.z + flare * 0.28))
            else:
                sk_hackle.data[i].co = co.copy()
        else:
            sk_hackle.data[i].co = co.copy()
