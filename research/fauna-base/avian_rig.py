"""Canonical avian armature, anatomical weights, morph targets, and Blender 5.3 NLA clips."""
from __future__ import annotations

import math
from typing import Callable

import bpy
from bpy_extras import anim_utils
from mathutils import Euler, Vector

BoneDef = tuple[str, str | None, tuple[float, float, float], tuple[float, float, float]]

# Canonical 23-bone avian hierarchy (matches validate_fauna_asset.py --family avian!)
ROOSTER_BONES: tuple[BoneDef, ...] = (
    ("root",             None,              (0.0,    0.000, 0.000), (0.0,    0.000, 0.060)),
    ("pelvis",           "root",            (0.0,    0.025, 0.245), (0.0,   -0.015, 0.252)),
    ("spine_01",         "pelvis",          (0.0,   -0.015, 0.252), (0.0,   -0.075, 0.265)),
    ("spine_02",         "spine_01",        (0.0,   -0.075, 0.265), (0.0,   -0.132, 0.305)),
    ("neck_01",          "spine_02",        (0.0,   -0.132, 0.305), (0.0,   -0.140, 0.368)),
    ("neck_02",          "neck_01",         (0.0,   -0.140, 0.368), (0.0,   -0.135, 0.422)),
    ("head",             "neck_02",         (0.0,   -0.135, 0.422), (0.0,   -0.210, 0.425)),
    ("tail_01",          "pelvis",          (0.0,    0.085, 0.268), (0.0,    0.155, 0.320)),
    ("tail_02",          "tail_01",         (0.0,    0.155, 0.320), (0.0,    0.255, 0.360)),
    ("wing_l_shoulder",  "spine_02",        (+0.068, -0.065, 0.270), (+0.082, -0.005, 0.262)),
    ("wing_l_elbow",     "wing_l_shoulder", (+0.082, -0.005, 0.262), (+0.076, +0.065, 0.258)),
    ("wing_l_wrist",     "wing_l_elbow",    (+0.076, +0.065, 0.258), (+0.056, +0.142, 0.268)),
    ("wing_r_shoulder",  "spine_02",        (-0.068, -0.065, 0.270), (-0.082, -0.005, 0.262)),
    ("wing_r_elbow",     "wing_r_shoulder", (-0.082, -0.005, 0.262), (-0.076, +0.065, 0.258)),
    ("wing_r_wrist",     "wing_r_elbow",    (-0.076, +0.065, 0.258), (-0.056, +0.142, 0.268)),
    ("leg_l_thigh",      "pelvis",          (+0.048, +0.010, 0.225), (+0.047, +0.025, 0.122)),
    ("leg_l_shin",       "leg_l_thigh",     (+0.047, +0.025, 0.122), (+0.045, +0.012, 0.065)),
    ("leg_l_tarsus",     "leg_l_shin",      (+0.045, +0.012, 0.065), (+0.044, -0.003, 0.008)),
    ("leg_l_toe",        "leg_l_tarsus",    (+0.044, -0.003, 0.008), (+0.044, -0.058, 0.004)),
    ("leg_r_thigh",      "pelvis",          (-0.048, +0.010, 0.225), (-0.047, +0.025, 0.122)),
    ("leg_r_shin",       "leg_r_thigh",     (-0.047, +0.025, 0.122), (-0.045, +0.012, 0.065)),
    ("leg_r_tarsus",     "leg_r_shin",      (-0.045, +0.012, 0.065), (-0.044, -0.003, 0.008)),
    ("leg_r_toe",        "leg_r_tarsus",    (-0.044, -0.003, 0.008), (-0.044, -0.058, 0.004)),
)

HEN_BONES: tuple[BoneDef, ...] = (
    ("root",             None,              (0.0,    0.000, 0.000), (0.0,    0.000, 0.050)),
    ("pelvis",           "root",            (0.0,    0.020, 0.208), (0.0,   -0.014, 0.214)),
    ("spine_01",         "pelvis",          (0.0,   -0.014, 0.214), (0.0,   -0.066, 0.226)),
    ("spine_02",         "spine_01",        (0.0,   -0.066, 0.226), (0.0,   -0.114, 0.264)),
    ("neck_01",          "spine_02",        (0.0,   -0.114, 0.264), (0.0,   -0.118, 0.318)),
    ("neck_02",          "neck_01",         (0.0,   -0.118, 0.318), (0.0,   -0.116, 0.365)),
    ("head",             "neck_02",         (0.0,   -0.116, 0.365), (0.0,   -0.184, 0.366)),
    ("tail_01",          "pelvis",          (0.0,    0.074, 0.230), (0.0,    0.130, 0.268)),
    ("tail_02",          "tail_01",         (0.0,    0.130, 0.268), (0.0,    0.195, 0.295)),
    ("wing_l_shoulder",  "spine_02",        (+0.065, -0.058, 0.232), (+0.079, -0.004, 0.224)),
    ("wing_l_elbow",     "wing_l_shoulder", (+0.079, -0.004, 0.224), (+0.073, +0.057, 0.220)),
    ("wing_l_wrist",     "wing_l_elbow",    (+0.073, +0.057, 0.220), (+0.054, +0.125, 0.230)),
    ("wing_r_shoulder",  "spine_02",        (-0.065, -0.058, 0.232), (-0.079, -0.004, 0.224)),
    ("wing_r_elbow",     "wing_r_shoulder", (-0.079, -0.004, 0.224), (-0.073, +0.057, 0.220)),
    ("wing_r_wrist",     "wing_r_elbow",    (-0.073, +0.057, 0.220), (-0.054, +0.125, 0.230)),
    ("leg_l_thigh",      "pelvis",          (+0.045, +0.008, 0.190), (+0.044, +0.022, 0.104)),
    ("leg_l_shin",       "leg_l_thigh",     (+0.044, +0.022, 0.104), (+0.043, +0.010, 0.055)),
    ("leg_l_tarsus",     "leg_l_shin",      (+0.043, +0.010, 0.055), (+0.042, -0.003, 0.007)),
    ("leg_l_toe",        "leg_l_tarsus",    (+0.042, -0.003, 0.007), (+0.042, -0.050, 0.004)),
    ("leg_r_thigh",      "pelvis",          (-0.045, +0.008, 0.190), (-0.044, +0.022, 0.104)),
    ("leg_r_shin",       "leg_r_thigh",     (-0.044, +0.022, 0.104), (-0.043, +0.010, 0.055)),
    ("leg_r_tarsus",     "leg_r_shin",      (-0.043, +0.010, 0.055), (-0.042, -0.003, 0.007)),
    ("leg_r_toe",        "leg_r_tarsus",    (-0.042, -0.003, 0.007), (-0.042, -0.050, 0.004)),
)


def get_avian_bones(variant: str = "rooster") -> tuple[BoneDef, ...]:
    return HEN_BONES if variant == "hen" else ROOSTER_BONES


JOINT_LIMITS_DEG: dict[str, list[float]] = {
    "pelvis": [-25.0, 25.0],
    "spine_01": [-20.0, 25.0],
    "spine_02": [-20.0, 25.0],
    "neck_01": [-45.0, 55.0],
    "neck_02": [-45.0, 45.0],
    "head": [-50.0, 50.0],
    "tail_01": [-30.0, 35.0],
    "tail_02": [-25.0, 30.0],
    "wing_l_shoulder": [-85.0, 85.0],
    "wing_l_elbow": [-45.0, 45.0],
    "wing_l_wrist": [-35.0, 35.0],
    "wing_r_shoulder": [-85.0, 85.0],
    "wing_r_elbow": [-45.0, 45.0],
    "wing_r_wrist": [-35.0, 35.0],
    "leg_l_thigh": [-45.0, 55.0],
    "leg_l_shin": [-55.0, 45.0],
    "leg_l_tarsus": [-40.0, 40.0],
    "leg_l_toe": [-30.0, 30.0],
    "leg_r_thigh": [-45.0, 55.0],
    "leg_r_shin": [-55.0, 45.0],
    "leg_r_tarsus": [-40.0, 40.0],
    "leg_r_toe": [-30.0, 30.0],
}

GROUP_CHAINS: dict[str, tuple[str, ...]] = {
    "body": ("pelvis", "spine_01", "spine_02", "neck_01", "neck_02", "head"),
    "head": ("head", "neck_02"),
    "tail": ("pelvis", "tail_01", "tail_02"),
    "wing_l": ("spine_02", "wing_l_shoulder", "wing_l_elbow", "wing_l_wrist"),
    "wing_r": ("spine_02", "wing_r_shoulder", "wing_r_elbow", "wing_r_wrist"),
    "leg_l": ("pelvis", "leg_l_thigh", "leg_l_shin", "leg_l_tarsus", "leg_l_toe"),
    "leg_r": ("pelvis", "leg_r_thigh", "leg_r_shin", "leg_r_tarsus", "leg_r_toe"),
}


def build_armature(variant: str = "rooster") -> bpy.types.Object:
    """Create the canonical 23-bone Blender Armature."""
    bones = get_avian_bones(variant)
    arm_data = bpy.data.armatures.new("AvianArmature")
    arm_obj = bpy.data.objects.new("AvianArmature", arm_data)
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
    arm_obj["plumb_rig_contract"] = {"family": "avian", "joint_limits_deg": JOINT_LIMITS_DEG}
    return arm_obj


def _point_seg_dist(pt: Vector, a: Vector, b: Vector) -> float:
    ab = b - a
    denom = ab.length_squared
    if denom < 1e-10:
        return (pt - a).length
    t = max(0.0, min(1.0, (pt - a).dot(ab) / denom))
    return (pt - (a + ab * t)).length


def assign_anatomical_weights(
    mesh_obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
    vert_groups: list[str],
    variant: str = "rooster",
) -> None:
    """Zone-isolated, zero-bleed normalized skinning (top-4 weights, sum == 1.0)."""
    bones = get_avian_bones(variant)
    bone_segs = {name: (Vector(h), Vector(t)) for name, _, h, t in bones}
    vg_map = {name: mesh_obj.vertex_groups.new(name=name) for name, _, _, _ in bones}
    head_base = bone_segs["head"][0]
    thigh_cut_z = 0.14 if variant == "hen" else 0.17
    thigh_blend_z = 0.174 if variant == "hen" else 0.208
    tail_cut_y = 0.13 if variant == "hen" else 0.15

    for v_idx, v in enumerate(mesh_obj.data.vertices):
        rg = vert_groups[v_idx]
        pt = v.co
        # 100% exclusive weight on "head" for comb, wattles, earlobes, eyes, eyelids, beak AND the entire skull/chin!
        if rg == "head" or (rg == "body" and (pt.z > head_base.z - 0.010 or (pt.y < head_base.y + 0.004 and pt.z > head_base.z - 0.022))):
            vg_map["head"].add([v_idx], 1.0, "REPLACE")
            continue
        # Unified body+thighs: route Boolean-unioned thigh protrusion vertices cleanly to leg_l / leg_r chain
        if rg == "body" and pt.z < thigh_blend_z and abs(pt.x) > 0.016 and -0.045 < pt.y < 0.075:
            rg = "leg_l" if pt.x > 0.0 else "leg_r"
        chain = GROUP_CHAINS[rg]
        sigma = 0.030 if rg.startswith(("wing_", "leg_")) else 0.042
        raw: list[tuple[str, float]] = []
        for bname in chain:
            a, b = bone_segs[bname]
            d = _point_seg_dist(pt, a, b)
            if rg.startswith("wing_") and bname == "spine_02":
                d += 0.028
            elif rg.startswith("leg_") and bname == "pelvis" and pt.z < thigh_cut_z:
                d += 0.12
            elif rg == "tail" and bname == "pelvis" and pt.y > tail_cut_y:
                d += 0.10
            w = math.exp(-((d / sigma) ** 2))
            raw.append((bname, w))
        raw.sort(key=lambda kv: kv[1], reverse=True)
        top = raw[:4]
        tot = sum(w for _, w in top)
        if tot < 1e-12:
            vg_map[chain[0]].add([v_idx], 1.0, "REPLACE")
        else:
            for bname, w in top:
                nw = w / tot
                if nw > 1e-5:
                    vg_map[bname].add([v_idx], nw, "REPLACE")

    mesh_obj.parent = arm_obj
    mod = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj


def add_morph_targets(mesh_obj: bpy.types.Object, variant: str = "rooster") -> None:
    """Add real Basis + breathe_chest + wattle_jiggle shape keys (passes --strict morph check)."""
    mesh_obj.shape_key_add(name="Basis", from_mix=False)
    sk_breath = mesh_obj.shape_key_add(name="breathe_chest", from_mix=False)
    sk_wattle = mesh_obj.shape_key_add(name="wattle_jiggle", from_mix=False)
    z_lo, z_hi = (0.14, 0.27) if variant == "hen" else (0.17, 0.31)
    y_head = -0.128 if variant == "hen" else -0.145
    z_wat, z_cmb = (0.352, 0.382) if variant == "hen" else (0.408, 0.450)
    for i, v in enumerate(mesh_obj.data.vertices):
        co = v.co
        if -0.14 < co.y < 0.03 and z_lo < co.z < z_hi:
            amp = max(0.0, 1.0 - abs(co.y + 0.05) / 0.10) * 0.0045
            sk_breath.data[i].co = Vector((co.x * (1.0 + amp * 3.0), co.y - amp, co.z - amp * 0.3))
        else:
            sk_breath.data[i].co = co.copy()
        if co.y < y_head and (co.z < z_wat or co.z > z_cmb):
            sk_wattle.data[i].co = Vector((co.x + 0.0030, co.y, co.z))
        else:
            sk_wattle.data[i].co = co.copy()


def _create_action(
    arm_obj: bpy.types.Object,
    name: str,
    n_frames: int,
    pose_fn: Callable[[float], dict[str, tuple[tuple[float, float, float], tuple[float, float, float] | None]]],
) -> bpy.types.Action:
    """Create a Blender 5.3 slotted Action with quaternion & optional location keyframes."""
    action = bpy.data.actions.new(name=name)
    slot = action.slots.new(id_type="OBJECT", name=arm_obj.name)
    cb = anim_utils.action_ensure_channelbag_for_slot(action, slot)

    sample0 = pose_fn(0.0)
    rot_curves: dict[str, list[bpy.types.FCurve]] = {}
    loc_curves: dict[str, list[bpy.types.FCurve]] = {}
    for bname, (_, loc) in sample0.items():
        rpath = f'pose.bones["{bname}"].rotation_quaternion'
        rot_curves[bname] = [cb.fcurves.new(rpath, index=idx, group_name=bname) for idx in range(4)]
        if loc is not None:
            lpath = f'pose.bones["{bname}"].location'
            loc_curves[bname] = [cb.fcurves.new(lpath, index=idx, group_name=bname) for idx in range(3)]

    for f in range(n_frames + 1):
        phase = f / float(n_frames)
        frame = 1.0 + f * 2.0
        pose = pose_fn(phase)
        for bname, (rot_deg, loc) in pose.items():
            q = Euler((math.radians(rot_deg[0]), math.radians(rot_deg[1]), math.radians(rot_deg[2])), "XYZ").to_quaternion()
            for idx in range(4):
                kp = rot_curves[bname][idx].keyframe_points.insert(frame, q[idx])
                kp.interpolation = "LINEAR"
            if loc is not None and bname in loc_curves:
                for idx in range(3):
                    kp = loc_curves[bname][idx].keyframe_points.insert(frame, loc[idx])
                    kp.interpolation = "LINEAR"
    return action


def build_animations(arm_obj: bpy.types.Object) -> None:
    """Build 8 real avian animation clips pushed to NLA tracks for glTF export."""
    arm_obj.animation_data_create()
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "QUATERNION"

    def _idle(p: float) -> dict[str, tuple[tuple[float, float, float], tuple[float, float, float] | None]]:
        s = math.sin(2.0 * math.pi * p)
        s2 = math.sin(4.0 * math.pi * p)
        return {
            "spine_01": ((1.5 * s, 0.0, 0.0), None),
            "spine_02": ((2.0 * s, 0.0, 0.0), None),
            "neck_01": ((2.5 * s, 3.0 * s, 0.0), None),
            "neck_02": ((2.0 * s, 5.0 * s, 1.5 * s2), None),
            "head": ((2.5 * s2, 9.0 * s, 2.0 * s2), None),
            "tail_01": ((3.0 * s, 0.0, 1.0 * s), None),
            "tail_02": ((3.5 * s, 0.0, 0.0), None),
            "wing_l_shoulder": ((0.0, 1.5 * s, 0.0), None),
            "wing_r_shoulder": ((0.0, -1.5 * s, 0.0), None),
        }

    def _walk(p: float) -> dict[str, tuple[tuple[float, float, float], tuple[float, float, float] | None]]:
        a = 2.0 * math.pi * p
        s, c = math.sin(a), math.cos(a)
        s2 = math.sin(2.0 * a)
        return {
            "pelvis": ((2.0 * s2, 3.0 * s, 2.5 * c), (0.0, 0.0, 0.008 * abs(s))),
            "spine_02": ((-2.0 * s2, 0.0, 0.0), None),
            "neck_01": ((8.0 * s2, 0.0, 0.0), None),
            "neck_02": ((-6.0 * s2, 0.0, 0.0), None),
            "head": ((-4.0 * s2, 2.0 * s, 0.0), None),
            "tail_01": ((4.0 * s2, 0.0, 2.0 * s), None),
            "leg_l_thigh": ((26.0 * s, 0.0, 0.0), None),
            "leg_l_shin": ((-18.0 * max(0.0, s), 0.0, 0.0), None),
            "leg_l_tarsus": ((14.0 * max(0.0, s), 0.0, 0.0), None),
            "leg_r_thigh": ((-26.0 * s, 0.0, 0.0), None),
            "leg_r_shin": ((-18.0 * max(0.0, -s), 0.0, 0.0), None),
            "leg_r_tarsus": ((14.0 * max(0.0, -s), 0.0, 0.0), None),
        }

    def _run(p: float) -> dict[str, tuple[tuple[float, float, float], tuple[float, float, float] | None]]:
        a = 2.0 * math.pi * p
        s, s2 = math.sin(a), math.sin(2.0 * a)
        return {
            "pelvis": ((10.0 + 3.0 * s2, 4.0 * s, 0.0), (0.0, 0.0, 0.014 * abs(s))),
            "neck_01": ((12.0, 0.0, 0.0), None),
            "head": ((-10.0, 0.0, 0.0), None),
            "wing_l_shoulder": ((0.0, 12.0 + 6.0 * s2, -18.0), None),
            "wing_r_shoulder": ((0.0, -12.0 - 6.0 * s2, 18.0), None),
            "leg_l_thigh": ((38.0 * s, 0.0, 0.0), None),
            "leg_l_shin": ((-28.0 * max(0.0, s), 0.0, 0.0), None),
            "leg_r_thigh": ((-38.0 * s, 0.0, 0.0), None),
            "leg_r_shin": ((-28.0 * max(0.0, -s), 0.0, 0.0), None),
        }

    def _scratch(p: float) -> dict[str, tuple[tuple[float, float, float], tuple[float, float, float] | None]]:
        s = math.sin(2.0 * math.pi * p)
        return {
            "pelvis": ((12.0, 0.0, -5.0), (0.0, 0.0, 0.012)),
            "neck_01": ((28.0, 0.0, 0.0), None),
            "neck_02": ((18.0, 0.0, 0.0), None),
            "head": ((10.0, 5.0 * s, 0.0), None),
            "leg_r_thigh": ((22.0 * s + 10.0, 0.0, 0.0), None),
            "leg_r_shin": ((-24.0 * max(0.0, s), 0.0, 0.0), None),
            "leg_r_tarsus": ((16.0 * s, 0.0, 0.0), None),
        }

    def _eat(p: float) -> dict[str, tuple[tuple[float, float, float], tuple[float, float, float] | None]]:
        dip = 0.5 - 0.5 * math.cos(2.0 * math.pi * p)
        peck = max(0.0, math.sin(6.0 * math.pi * p)) * dip
        return {
            "pelvis": ((16.0 * dip, 0.0, 0.0), None),
            "spine_02": ((12.0 * dip, 0.0, 0.0), None),
            "neck_01": ((42.0 * dip + 8.0 * peck, 0.0, 0.0), None),
            "neck_02": ((26.0 * dip + 6.0 * peck, 0.0, 0.0), None),
            "head": ((14.0 * dip, 0.0, 0.0), None),
            "tail_01": ((12.0 * dip, 0.0, 0.0), None),
        }

    def _jump_flap(p: float) -> dict[str, tuple[tuple[float, float, float], tuple[float, float, float] | None]]:
        air = math.sin(math.pi * p)
        flap = math.sin(4.0 * math.pi * p) * air
        spread = min(1.0, air * 1.45)
        return {
            "pelvis": ((-10.0 * air, 0.0, 0.0), (0.0, 0.0, 0.13 * air)),
            "spine_02": ((-8.0 * air, 0.0, 0.0), None),
            "neck_01": ((-10.0 * air, 0.0, 0.0), None),
            "tail_01": ((-14.0 * air, 0.0, 0.0), None),
            # Full cambered avian wing spread: shoulder + opened elbow + fanned wrist (zero penguin flipper!)
            "wing_l_shoulder": ((12.0 * spread + 22.0 * flap, +72.0 * spread, -80.0 * spread), None),
            "wing_l_elbow": ((12.0 * flap, +14.0 * spread, -24.0 * spread), None),
            "wing_l_wrist": ((10.0 * flap, +10.0 * spread, -20.0 * spread), None),
            "wing_r_shoulder": ((12.0 * spread + 22.0 * flap, -72.0 * spread, +80.0 * spread), None),
            "wing_r_elbow": ((12.0 * flap, -14.0 * spread, +24.0 * spread), None),
            "wing_r_wrist": ((10.0 * flap, -10.0 * spread, +20.0 * spread), None),
            "leg_l_thigh": ((-20.0 * air, 0.0, 0.0), None),
            "leg_l_shin": ((36.0 * air, 0.0, 0.0), None),
            "leg_l_tarsus": ((-16.0 * air, 0.0, 0.0), None),
            "leg_r_thigh": ((-20.0 * air, 0.0, 0.0), None),
            "leg_r_shin": ((36.0 * air, 0.0, 0.0), None),
            "leg_r_tarsus": ((-16.0 * air, 0.0, 0.0), None),
        }

    def _attack(p: float) -> dict[str, tuple[tuple[float, float, float], tuple[float, float, float] | None]]:
        s = math.sin(math.pi * p)
        return {
            "pelvis": ((-12.0 * s, 0.0, 0.0), (0.0, -0.03 * s, 0.11 * s)),
            "neck_01": ((22.0 * s, 0.0, 0.0), None),
            "head": ((-12.0 * s, 0.0, 0.0), None),
            "wing_l_shoulder": ((16.0 * s, +52.0 * s, -64.0 * s), None),
            "wing_l_elbow": ((6.0 * s, +10.0 * s, -16.0 * s), None),
            "wing_r_shoulder": ((16.0 * s, -52.0 * s, +64.0 * s), None),
            "wing_r_elbow": ((6.0 * s, -10.0 * s, +16.0 * s), None),
            "leg_l_thigh": ((36.0 * s, 0.0, 0.0), None),
            "leg_l_shin": ((28.0 * s, 0.0, 0.0), None),
            "leg_r_thigh": ((30.0 * s, 0.0, 0.0), None),
            "leg_r_shin": ((24.0 * s, 0.0, 0.0), None),
        }

    def _tpose(_p: float) -> dict[str, tuple[tuple[float, float, float], tuple[float, float, float] | None]]:
        return {
            "wing_l_shoulder": ((6.0, +72.0, -82.0), None),
            "wing_l_elbow": ((0.0, +14.0, -22.0), None),
            "wing_l_wrist": ((0.0, +10.0, -18.0), None),
            "wing_r_shoulder": ((6.0, -72.0, +82.0), None),
            "wing_r_elbow": ((0.0, -14.0, +22.0), None),
            "wing_r_wrist": ((0.0, -10.0, +18.0), None),
        }

    clips = [
        ("idle", 24, _idle),
        ("walk", 16, _walk),
        ("run", 12, _run),
        ("scratch", 20, _scratch),
        ("eat", 24, _eat),
        ("jump_flap", 20, _jump_flap),
        ("attack", 16, _attack),
        ("tpose", 6, _tpose),
    ]
    pelvis_inv = arm_obj.data.bones["pelvis"].matrix_local.to_3x3().inverted()
    foot_bones = ("leg_l_toe", "leg_r_toe", "leg_l_tarsus", "leg_r_tarsus")
    for cname, nf, fn in clips:
        act = _create_action(arm_obj, cname, nf, fn)
        # Mathematically clamp pelvis Z so NO foot/toe ever sinks below ground (Z >= 0.004m) on ANY frame!
        arm_obj.animation_data.action = act
        arm_obj.animation_data.action_slot = act.slots[0]
        cb = anim_utils.action_ensure_channelbag_for_slot(act, act.slots[0])
        lpath = 'pose.bones["pelvis"].location'
        lcurves = [cb.fcurves.find(lpath, index=idx) for idx in range(3)]
        for f in range(nf + 1):
            frame = 1.0 + f * 2.0
            bpy.context.scene.frame_set(int(frame))
            bpy.context.view_layer.update()
            min_z = min(min(arm_obj.pose.bones[b].head.z, arm_obj.pose.bones[b].tail.z) for b in foot_bones)
            if min_z < 0.0045:
                lift = pelvis_inv @ Vector((0.0, 0.0, 0.0045 - min_z))
                for idx in range(3):
                    if lcurves[idx] is None:
                        lcurves[idx] = cb.fcurves.new(lpath, index=idx, group_name="pelvis")
                        for ff in range(nf + 1):
                            kp0 = lcurves[idx].keyframe_points.insert(1.0 + ff * 2.0, 0.0)
                            kp0.interpolation = "LINEAR"
                    cur_v = lcurves[idx].evaluate(frame)
                    kp = lcurves[idx].keyframe_points.insert(frame, cur_v + lift[idx])
                    kp.interpolation = "LINEAR"
        track = arm_obj.animation_data.nla_tracks.new()
        track.name = cname
        strip = track.strips.new(cname, start=1, action=act)
        strip.action_slot = act.slots[0]
        track.mute = (cname != "idle")
    arm_obj.animation_data.action = None
