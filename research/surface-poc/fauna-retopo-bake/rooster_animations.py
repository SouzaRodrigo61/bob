"""Onda 3C: 5 Blender 5.3 Slotted NLA Clips (idle, walk, crow, attack_ready, attack_jump_flap).

Uses world-axis rotation conversion into each bone's rest frame, an automatic ground-contact
pelvis-Z solver on grounded clips (foot Z >= 0.004m), and full ~1.76m cambered wing spread
on attack_jump_flap. Keys both Armature (OBJECT) and Shape Keys (KEY) via slotted NLA tracks.
"""
from __future__ import annotations

import math
from typing import Callable

import bpy
from bpy_extras import anim_utils
from mathutils import Euler, Quaternion, Vector

PoseDict = dict[str, tuple[tuple[float, float, float], tuple[float, float, float] | None]]
FOOT_CONTACT_BONES = (
    "leg_l_foot", "leg_l_toe_ii", "leg_l_toe_iii", "leg_l_toe_iv", "leg_l_hallux",
    "leg_r_foot", "leg_r_toe_ii", "leg_r_toe_iii", "leg_r_toe_iv", "leg_r_hallux",
)


def _world_euler_to_bone_local_quat(
    arm_obj: bpy.types.Object, bname: str, rx_deg: float, ry_deg: float, rz_deg: float,
) -> Quaternion:
    bone = arm_obj.data.bones[bname]
    r_rest = bone.matrix_local.to_3x3()
    r_world = Euler((math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)), "XYZ").to_matrix()
    return (r_rest.inverted() @ r_world @ r_rest).to_quaternion()


def _world_delta_to_bone_local_loc(
    arm_obj: bpy.types.Object, bname: str, dx: float, dy: float, dz: float,
) -> Vector:
    r_rest = arm_obj.data.bones[bname].matrix_local.to_3x3()
    return r_rest.inverted() @ Vector((dx, dy, dz))


def _solve_ground_pelvis_dz(arm_obj: bpy.types.Object, pose: PoseDict, target_min_z: float = 0.014) -> float:
    """Temporarily apply pose to compute exact pelvis Z offset keeping lowest foot on the ground."""
    for pb in arm_obj.pose.bones:
        pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
        pb.location = Vector((0.0, 0.0, 0.0))
    for bname, (rot_deg, loc) in pose.items():
        if bname not in arm_obj.pose.bones:
            continue
        pb = arm_obj.pose.bones[bname]
        pb.rotation_quaternion = _world_euler_to_bone_local_quat(arm_obj, bname, *rot_deg)
        if loc is not None:
            pb.location = _world_delta_to_bone_local_loc(arm_obj, bname, *loc)
    bpy.context.view_layer.update()

    min_z = math.inf
    for fb in FOOT_CONTACT_BONES:
        if fb in arm_obj.pose.bones:
            pb = arm_obj.pose.bones[fb]
            min_z = min(min_z, pb.tail.z, pb.head.z)
    if not math.isfinite(min_z):
        return 0.0
    return target_min_z - min_z


def _create_armature_action(
    arm_obj: bpy.types.Object,
    name: str,
    n_frames: int,
    pose_fn: Callable[[float], PoseDict],
    ground_lock: bool = False,
) -> bpy.types.Action:
    """Create a Blender 5.3 slotted Action on arm_obj with quaternion continuity & optional ground lock."""
    action = bpy.data.actions.new(name=name)
    slot = action.slots.new(id_type="OBJECT", name=arm_obj.name)
    cb = anim_utils.action_ensure_channelbag_for_slot(action, slot)

    sample0 = pose_fn(0.0)
    rot_curves: dict[str, list[bpy.types.FCurve]] = {}
    loc_curves: dict[str, list[bpy.types.FCurve]] = {}
    prev_q: dict[str, Quaternion] = {}

    for bname, (_, loc) in sample0.items():
        if bname not in arm_obj.data.bones:
            continue
        rpath = f'pose.bones["{bname}"].rotation_quaternion'
        rot_curves[bname] = [cb.fcurves.new(rpath, index=idx, group_name=bname) for idx in range(4)]
        if loc is not None or (ground_lock and bname == "pelvis"):
            lpath = f'pose.bones["{bname}"].location'
            loc_curves[bname] = [cb.fcurves.new(lpath, index=idx, group_name=bname) for idx in range(3)]

    for f in range(n_frames + 1):
        phase = f / float(n_frames)
        frame = 1.0 + f * 2.0
        pose = dict(pose_fn(phase))
        if ground_lock and "pelvis" in pose:
            dz_fix = _solve_ground_pelvis_dz(arm_obj, pose, target_min_z=0.014)
            prot, ploc = pose["pelvis"]
            bx, by, bz = ploc if ploc is not None else (0.0, 0.0, 0.0)
            pose["pelvis"] = (prot, (bx, by, bz + dz_fix))

        for bname, (rot_deg, loc) in pose.items():
            if bname not in rot_curves:
                continue
            q = _world_euler_to_bone_local_quat(arm_obj, bname, *rot_deg)
            if bname in prev_q and prev_q[bname].dot(q) < 0.0:
                q = -q
            prev_q[bname] = q.copy()
            for idx in range(4):
                kp = rot_curves[bname][idx].keyframe_points.insert(frame, q[idx])
                kp.interpolation = "LINEAR"
            if loc is not None and bname in loc_curves:
                l_loc = _world_delta_to_bone_local_loc(arm_obj, bname, *loc)
                for idx in range(3):
                    kp = loc_curves[bname][idx].keyframe_points.insert(frame, l_loc[idx])
                    kp.interpolation = "LINEAR"

    # Reset pose bones after solving
    for pb in arm_obj.pose.bones:
        pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
        pb.location = Vector((0.0, 0.0, 0.0))
    return action


def _create_morph_action(
    mesh_obj: bpy.types.Object, name: str, n_frames: int, morph_fn: Callable[[float], dict[str, float]],
) -> bpy.types.Action | None:
    sk = mesh_obj.data.shape_keys
    if sk is None:
        return None
    action = bpy.data.actions.new(name=f"{name}_morph")
    slot = action.slots.new(id_type="KEY", name=sk.name)
    cb = anim_utils.action_ensure_channelbag_for_slot(action, slot)
    curves = {
        k: cb.fcurves.new(f'key_blocks["{k}"].value', index=0, group_name=k)
        for k in morph_fn(0.0) if k in sk.key_blocks
    }
    for f in range(n_frames + 1):
        phase = f / float(n_frames)
        frame = 1.0 + f * 2.0
        for k, val in morph_fn(phase).items():
            if k in curves:
                kp = curves[k].keyframe_points.insert(frame, val)
                kp.interpolation = "LINEAR"
    return action


def build_rooster_animations(arm_obj: bpy.types.Object, mesh_obj: bpy.types.Object) -> list[str]:
    """Build 5 NLA clips: idle, walk, crow, attack_ready, attack_jump_flap."""
    arm_obj.animation_data_create()
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "QUATERNION"
    sk = mesh_obj.data.shape_keys
    if sk is not None:
        sk.animation_data_create()

    def _idle(p: float) -> PoseDict:
        s = math.sin(2.0 * math.pi * p)
        s2 = math.sin(4.0 * math.pi * p)
        return {
            "pelvis": ((0.5 * s, 0.0, 0.0), (0.0, 0.0, 0.0)),
            "spine_01": ((-0.6 * s, 0.0, 0.0), None),
            "spine_02": ((-0.8 * s, 0.0, 0.0), None),
            "neck_01": ((1.2 * s, 0.0, 1.5 * s), None),
            "neck_02": ((1.0 * s, 0.0, 2.5 * s), None),
            "head": ((1.2 * s2, 0.0, 4.0 * s), None),
            "comb_jiggle": ((0.0, 2.5 * s2, 0.0), None),
            "wattle_l": ((0.0, 3.5 * s2, 0.0), None),
            "wattle_r": ((0.0, 3.5 * s2, 0.0), None),
            "tail_01": ((-1.8 * s, 0.0, 1.0 * s), None),
            "tail_02": ((-2.0 * s, 0.0, 0.0), None),
            "wing_l_shoulder": ((0.0, +2.0 - 0.8 * s, +4.0 - 0.8 * s), None),
            "wing_l_elbow": ((0.0, 0.0, +5.0), None),
            "wing_l_wrist": ((0.0, 0.0, +8.0), None),
            "wing_r_shoulder": ((0.0, -2.0 + 0.8 * s, -4.0 + 0.8 * s), None),
            "wing_r_elbow": ((0.0, 0.0, -5.0), None),
            "wing_r_wrist": ((0.0, 0.0, -8.0), None),
        }

    def _walk(p: float) -> PoseDict:
        a = 2.0 * math.pi * p
        s, c, s2 = math.sin(a), math.cos(a), math.sin(2.0 * a)
        l_sw, r_sw = max(0.0, s), max(0.0, -s)
        return {
            "pelvis": ((2.0 * s2, 2.2 * c, 2.5 * s), (0.0, 0.0, 0.0)),
            "spine_02": ((-1.8 * s2, 0.0, -1.8 * s), None),
            "neck_01": ((6.0 * s2, 0.0, 0.0), None),
            "neck_02": ((-4.5 * s2, 0.0, 0.0), None),
            "head": ((-3.5 * s2, 0.0, 2.0 * s), None),
            "tail_01": ((-3.5 * s2, 0.0, 2.5 * s), None),
            "wing_l_shoulder": ((0.0, +1.5 - 2.0 * abs(s), +3.0 - 2.5 * abs(s)), None),
            "wing_l_elbow": ((0.0, 0.0, +4.0), None),
            "wing_l_wrist": ((0.0, 0.0, +6.0), None),
            "wing_r_shoulder": ((0.0, -1.5 + 2.0 * abs(s), -3.0 + 2.5 * abs(s)), None),
            "wing_r_elbow": ((0.0, 0.0, -4.0), None),
            "wing_r_wrist": ((0.0, 0.0, -6.0), None),
            "leg_l_thigh": ((-16.0 * s, 0.0, 0.0), None),
            "leg_l_tibia": ((22.0 * l_sw, 0.0, 0.0), None),
            "leg_l_tarsus": ((-14.0 * l_sw, 0.0, 0.0), None),
            "leg_l_foot": ((10.0 * l_sw, 0.0, 0.0), None),
            "leg_l_toe_iii": ((12.0 * l_sw, 0.0, 0.0), None),
            "leg_r_thigh": ((16.0 * s, 0.0, 0.0), None),
            "leg_r_tibia": ((22.0 * r_sw, 0.0, 0.0), None),
            "leg_r_tarsus": ((-14.0 * r_sw, 0.0, 0.0), None),
            "leg_r_foot": ((10.0 * r_sw, 0.0, 0.0), None),
            "leg_r_toe_iii": ((12.0 * r_sw, 0.0, 0.0), None),
        }

    def _crow(p: float) -> PoseDict:
        # Proud upright crow: neck stretched tall & forward-up, beak open ~32 deg!
        env = math.sin(math.pi * p)
        trem = math.sin(10.0 * math.pi * p) * env
        return {
            "pelvis": ((-3.0 * env, 0.0, 0.0), (0.0, 0.0, 0.0)),
            "spine_01": ((-3.0 * env, 0.0, 0.0), None),
            "spine_02": ((-4.0 * env, 0.0, 0.0), None),
            "spine_03": ((-3.0 * env, 0.0, 0.0), None),
            "neck_01": ((-5.0 * env, 0.0, 0.0), None),
            "neck_02": ((-4.0 * env, 0.0, 0.0), None),
            "neck_03": ((-3.0 * env, 0.0, 0.0), None),
            "head": ((-14.0 * env, 0.0, 2.0 * trem), None),
            "jaw_beak_lower": ((34.0 * env + 2.0 * trem, 0.0, 0.0), None),
            "comb_jiggle": ((0.0, 7.0 * trem, 0.0), None),
            "wattle_l": ((0.0, 10.0 * trem, 0.0), None),
            "wattle_r": ((0.0, -10.0 * trem, 0.0), None),
            "tail_01": ((-8.0 * env, 0.0, 0.0), None),
            "wing_l_shoulder": ((0.0, -6.0 * env, -10.0 * env), None),
            "wing_r_shoulder": ((0.0, +6.0 * env, +10.0 * env), None),
        }

    def _attack_ready(p: float) -> PoseDict:
        # Grounded intimidation crouch: hackles flared, wings arched semi-open ~35 deg, tail fanned
        env = 0.72 + 0.28 * math.sin(math.pi * p)
        sway = math.sin(2.0 * math.pi * p)
        return {
            "pelvis": ((10.0 * env, 0.0, 2.5 * sway), (0.0, 0.0, 0.0)),
            "spine_01": ((5.0 * env, 0.0, 0.0), None),
            "spine_02": ((5.0 * env, 0.0, 0.0), None),
            "neck_01": ((10.0 * env, 0.0, 0.0), None),
            "neck_02": ((-6.0 * env, 0.0, 0.0), None),
            "neck_03": ((-8.0 * env, 0.0, 0.0), None),
            "head": ((-10.0 * env, 0.0, 3.0 * sway), None),
            "jaw_beak_lower": ((10.0 * env, 0.0, 0.0), None),
            "tail_01": ((-22.0 * env, 0.0, 0.0), None),
            "tail_02": ((-10.0 * env, 0.0, 0.0), None),
            "tail_sickle_l": ((0.0, 0.0, -14.0 * env), None),
            "tail_sickle_r": ((0.0, 0.0, +14.0 * env), None),
            "wing_l_clavicle": ((0.0, -4.0 * env, -6.0 * env), None),
            "wing_l_shoulder": ((8.0 * env, -14.0 * env, -36.0 * env), None),
            "wing_l_elbow": ((4.0 * env, -2.0 * env, -10.0 * env), None),
            "wing_l_fan_01": ((26.0 * env, 0.0, -4.0 * env), None),
            "wing_l_fan_02": ((20.0 * env, 0.0, -12.0 * env), None),
            "wing_r_clavicle": ((0.0, +4.0 * env, +6.0 * env), None),
            "wing_r_shoulder": ((8.0 * env, +14.0 * env, +36.0 * env), None),
            "wing_r_elbow": ((4.0 * env, +2.0 * env, +10.0 * env), None),
            "wing_r_fan_01": ((26.0 * env, 0.0, +4.0 * env), None),
            "wing_r_fan_02": ((20.0 * env, 0.0, +12.0 * env), None),
            "leg_l_thigh": ((-12.0 * env, 0.0, 0.0), None),
            "leg_l_tibia": ((16.0 * env, 0.0, 0.0), None),
            "leg_l_tarsus": ((-4.0 * env, 0.0, 0.0), None),
            "leg_r_thigh": ((-12.0 * env, 0.0, 0.0), None),
            "leg_r_tibia": ((16.0 * env, 0.0, 0.0), None),
            "leg_r_tarsus": ((-4.0 * env, 0.0, 0.0), None),
        }

    def _attack_jump_flap(p: float) -> PoseDict:
        # Supreme stress pose at p=0.5: jump +0.35m, wide cambered avian wings (~1.76m span), spurs forward
        air = math.sin(math.pi * p)
        sp = min(1.0, air * 1.35)
        flap = math.sin(3.0 * math.pi * p) * air
        return {
            "pelvis": ((-14.0 * air, 0.0, 0.0), (0.0, 0.0, 0.35 * air)),
            "spine_01": ((-5.0 * air, 0.0, 0.0), None),
            "spine_02": ((-5.0 * air, 0.0, 0.0), None),
            "neck_01": ((10.0 * air, 0.0, 0.0), None),
            "neck_02": ((8.0 * air, 0.0, 0.0), None),
            "head": ((6.0 * air, 0.0, 0.0), None),
            "jaw_beak_lower": ((24.0 * air, 0.0, 0.0), None),
            "tail_01": ((-26.0 * air, 0.0, 0.0), None),
            "tail_02": ((-12.0 * air, 0.0, 0.0), None),
            "tail_sickle_l": ((0.0, 0.0, -24.0 * air), None),
            "tail_sickle_r": ((0.0, 0.0, +24.0 * air), None),
            # Wide deep-chord cambered avian wing fan (~1.68-1.76m span, ~30-34cm chord front-to-back!)
            "wing_l_clavicle": ((0.0, -4.0 * sp, -12.0 * sp), None),
            "wing_l_shoulder": ((6.0 * sp, -10.0 * sp - 10.0 * flap, -86.0 * sp), None),
            "wing_l_elbow": ((4.0 * sp, -4.0 * flap, -10.0 * sp), None),
            "wing_l_wrist": ((2.0 * sp, -12.0 * sp - 2.0 * flap, -6.0 * sp), None),
            "wing_l_fan_01": ((58.0 * sp, +4.0 * sp, +6.0 * sp), None),
            "wing_l_fan_02": ((26.0 * sp, -24.0 * sp, -6.0 * sp), None),
            "wing_r_clavicle": ((0.0, +4.0 * sp, +12.0 * sp), None),
            "wing_r_shoulder": ((6.0 * sp, +10.0 * sp + 10.0 * flap, +86.0 * sp), None),
            "wing_r_elbow": ((4.0 * sp, +4.0 * flap, +10.0 * sp), None),
            "wing_r_wrist": ((2.0 * sp, +12.0 * sp + 2.0 * flap, +6.0 * sp), None),
            "wing_r_fan_01": ((58.0 * sp, -4.0 * sp, -6.0 * sp), None),
            "wing_r_fan_02": ((26.0 * sp, +24.0 * sp, +6.0 * sp), None),
            # Legs thrust forward exposing spurs & claws
            "leg_l_thigh": ((-36.0 * air, 0.0, 0.0), None),
            "leg_l_tibia": ((18.0 * air, 0.0, 0.0), None),
            "leg_l_tarsus": ((-22.0 * air, 0.0, 0.0), None),
            "leg_l_foot": ((20.0 * air, 0.0, 0.0), None),
            "leg_l_toe_iii": ((18.0 * air, 0.0, 0.0), None),
            "leg_r_thigh": ((-46.0 * air, 0.0, 0.0), None),
            "leg_r_tibia": ((22.0 * air, 0.0, 0.0), None),
            "leg_r_tarsus": ((-24.0 * air, 0.0, 0.0), None),
            "leg_r_foot": ((20.0 * air, 0.0, 0.0), None),
            "leg_r_toe_iii": ((18.0 * air, 0.0, 0.0), None),
        }

    morph_specs: dict[str, Callable[[float], dict[str, float]]] = {
        "idle": lambda p: {"breathe_chest": 0.5 + 0.5 * math.sin(2.0 * math.pi * p), "wattle_jiggle": 0.15 * abs(math.sin(4.0 * math.pi * p)), "hackle_flare": 0.0},
        "walk": lambda p: {"breathe_chest": 0.35, "wattle_jiggle": 0.45 * abs(math.sin(4.0 * math.pi * p)), "hackle_flare": 0.10},
        "crow": lambda p: {"breathe_chest": math.sin(math.pi * p), "wattle_jiggle": 0.85 * abs(math.sin(8.0 * math.pi * p)), "hackle_flare": 0.45 * math.sin(math.pi * p)},
        "attack_ready": lambda p: {"breathe_chest": 0.70, "wattle_jiggle": 0.35 * abs(math.sin(4.0 * math.pi * p)), "hackle_flare": 1.0},
        "attack_jump_flap": lambda p: {"breathe_chest": 0.90 * math.sin(math.pi * p), "wattle_jiggle": 0.70 * math.sin(math.pi * p), "hackle_flare": 1.0},
    }

    clips = (
        ("idle", 16, _idle, True),
        ("walk", 16, _walk, True),
        ("crow", 16, _crow, True),
        ("attack_ready", 12, _attack_ready, True),
        ("attack_jump_flap", 16, _attack_jump_flap, False),
    )

    clip_names: list[str] = []
    for cname, n_frames, fn, glock in clips:
        act = _create_armature_action(arm_obj, cname, n_frames, fn, ground_lock=glock)
        tr = arm_obj.animation_data.nla_tracks.new()
        tr.name = cname
        strip = tr.strips.new(cname, start=1, action=act)
        if act.slots:
            strip.action_slot = act.slots[0]
        tr.mute = True

        if sk is not None:
            m_act = _create_morph_action(mesh_obj, cname, n_frames, morph_specs[cname])
            if m_act is not None:
                mtr = sk.animation_data.nla_tracks.new()
                mtr.name = cname
                mstrip = mtr.strips.new(cname, start=1, action=m_act)
                if m_act.slots:
                    mstrip.action_slot = m_act.slots[0]
                mtr.mute = True
        clip_names.append(cname)

    arm_obj.animation_data.action = None
    if sk is not None:
        sk.animation_data.action = None
    return clip_names
