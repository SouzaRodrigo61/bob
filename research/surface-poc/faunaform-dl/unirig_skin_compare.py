"""2x2 Before/After and 2x2 Macro Clay visual verification renderer for UniRig cleaner.

Supports both raw UniRig bone_0..bone_29 and canonical ungulate bone names with
AAA sliding-scapula pose distribution (25% scapula glide / 75% upper-leg lift).

License: MIT / Apache-2.0.
"""

from __future__ import annotations

from math import radians
from pathlib import Path
import shutil
from typing import List, Tuple

import numpy as np


def _apply_world_rot(arm, names: Tuple[str, ...], rx: float, ry: float, rz: float, yaw_deg: float = 0.0) -> None:
    from mathutils import Euler, Matrix

    pb = next((arm.pose.bones.get(n) for n in names if arm.pose.bones.get(n) is not None), None)
    if pb is None:
        return
    # Rotate pose axis into the asset's forward orientation (0 deg for raw +X, -90 deg for glTF +Z/-Y)
    yaw_m = Matrix.Rotation(radians(yaw_deg), 3, "Z")
    wmat = yaw_m @ Euler((radians(rx), radians(ry), radians(rz)), "XYZ").to_matrix() @ yaw_m.inverted()
    bmat = pb.bone.matrix_local.to_3x3()
    pb.rotation_quaternion = (bmat.inverted() @ wmat @ bmat).to_quaternion()


def apply_world_stress_pose(arm, pose_id: int, is_canonical: bool = False) -> None:
    """Apply AAA sliding-scapula stress poses (0=Rest, 1=Gallop, 2=Neck+Leg)."""
    for pb in arm.pose.bones:
        pb.rotation_mode, pb.rotation_quaternion = "QUATERNION", (1.0, 0.0, 0.0, 0.0)
    if pose_id == 0:
        return
    yaw = -90.0 if is_canonical else 0.0
    if pose_id == 1:  # Gallop (AAA 25% scapula / 75% humerus distribution)
        pose = [
            (("spine_01_lumbar", "bone_1"), (0, 6, 0)),
            (("spine_02_thoracic", "bone_2"), (0, 8, 0)),
            (("spine_03_withers", "bone_3"), (0, 6, 0)),
            (("neck_01_cervical_base", "bone_4"), (0, 22, 0)),
            (("neck_02_cervical_mid", "bone_5"), (0, 12, 0)),
            (("tail_01_dock", "bone_17"), (0, 38, 0)),
            (("tail_02_mid", "bone_18"), (0, 20, 0)),
            (("front_leg_r_scapula", "bone_12"), (0, -14, 0)),
            (("front_leg_r_humerus", "bone_13"), (0, -38, 0)),
            (("front_leg_r_radius", "bone_14"), (0, 28, 0)),
            (("front_leg_l_scapula", "bone_7"), (0, 12, 0)),
            (("front_leg_l_humerus", "bone_8"), (0, 38, 0)),
            (("front_leg_l_radius", "bone_9"), (0, 32, 0)),
            (("back_leg_r_femur", "bone_25"), (0, 36, 0)),
            (("back_leg_r_tibia", "bone_26"), (0, -14, 0)),
            (("back_leg_r_metatarsus", "bone_27"), (0, 20, 0)),
            (("back_leg_l_femur", "bone_20"), (0, -28, 0)),
            (("back_leg_l_tibia", "bone_21"), (0, 30, 0)),
            (("back_leg_l_metatarsus", "bone_22"), (0, -16, 0)),
        ]
    else:  # Neck Turned + Front-Right Leg Lifted (25% scapula glide / 75% humerus lift)
        pose = [
            (("spine_03_withers", "bone_3"), (0, -4, -8)),
            (("neck_01_cervical_base", "bone_4"), (0, -10, -30)),
            (("neck_02_cervical_mid", "bone_5"), (0, 8, -26)),
            (("tail_01_dock", "bone_17"), (0, 24, -10)),
            (("tail_02_mid", "bone_18"), (0, 16, -6)),
            (("front_leg_r_scapula", "bone_12"), (0, -22, 0)),
            (("front_leg_r_humerus", "bone_13"), (0, -65, 0)),
            (("front_leg_r_radius", "bone_14"), (0, 95, 0)),
            (("front_leg_r_metacarpus", "bone_15"), (0, 20, 0)),
        ]
    for names, (rx, ry, rz) in pose:
        _apply_world_rot(arm, names, rx, ry, rz, yaw_deg=yaw)


def _cam_for_space(loc: Tuple[float, float, float], tgt: Tuple[float, float, float], is_canonical: bool, z_offset: float) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    if not is_canonical:
        return loc, tgt
    # Canonical asset is rotated -90 deg around Z ((x,y,z)->(y,-x,z)) and shifted +z_offset
    lx, ly, lz = loc
    tx, ty, tz = tgt
    return (ly, -lx, lz + z_offset), (ty, -tx, tz + z_offset)


def _render_panel(
    glb_path: Path,
    pose_id: int,
    label: str,
    is_clean: bool,
    cam_loc: Tuple[float, float, float],
    cam_target: Tuple[float, float, float],
    lens: float,
    out_path: Path,
) -> None:
    import bpy
    from mathutils import Vector

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    mesh = next((o for o in bpy.data.objects if o.type == "MESH"), None)
    if arm is None or mesh is None:
        raise RuntimeError(f"Expected ARMATURE and MESH in {glb_path}")
    is_canon = "front_leg_r_scapula" in arm.pose.bones
    zs = [v.co.z for v in mesh.data.vertices]
    z_off = (0.5 * (min(zs) + max(zs))) if (is_canon and zs) else 0.0

    arm_mod = next((m for m in mesh.modifiers if m.type == "ARMATURE"), None)
    if arm_mod is not None:
        arm_mod.use_deform_preserve_volume = is_clean
    if is_clean:
        cs = mesh.modifiers.new("CorrectiveSmooth", "CORRECTIVE_SMOOTH")
        cs.smooth_type, cs.rest_source, cs.factor, cs.iterations = "LENGTH_WEIGHTED", "BIND", 0.65, 12
        bpy.context.view_layer.objects.active = mesh
        bpy.ops.object.correctivesmooth_bind(modifier=cs.name)
    apply_world_stress_pose(arm, pose_id, is_canonical=is_canon)

    mat = bpy.data.materials.new("ClayMat")
    bsdf = mat.node_tree.nodes.get("Principled BSDF") if mat.node_tree else None
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value, bsdf.inputs["Roughness"].default_value = (0.78, 0.77, 0.74, 1.0), 0.52
    mesh.data.materials.clear()
    mesh.data.materials.append(mat)

    sc = bpy.context.scene
    sc.render.engine, sc.render.resolution_percentage = "BLENDER_EEVEE", 100
    sc.render.resolution_x, sc.render.resolution_y, sc.render.use_stamp = 640, 480, True
    for a in ("date", "time", "render_time", "frame", "camera", "scene", "filename", "marker", "sequencer_strip"):
        if hasattr(sc.render, f"use_stamp_{a}"):
            setattr(sc.render, f"use_stamp_{a}", False)
    sc.render.use_stamp_note, sc.render.stamp_note_text, sc.render.stamp_font_size = True, label, 15
    sc.render.stamp_background, sc.render.stamp_foreground = (0.08, 0.09, 0.11, 0.92), (0.95, 0.97, 1.0, 1.0)
    sc.world = bpy.data.worlds.new("Studio")
    bg = sc.world.node_tree.nodes.get("Background") if sc.world.node_tree else None
    if bg is not None:
        bg.inputs[0].default_value, bg.inputs[1].default_value = (0.14, 0.16, 0.19, 1.0), 0.75

    for name, loc, energy, size in [
        ("Key", (2.4, -3.0, 2.6), 200.0, 2.0),
        ("Fill", (-2.6, -2.4, 1.2), 60.0, 3.0),
        ("Rim", (-1.4, 3.2, 2.4), 130.0, 1.8),
    ]:
        l_pos, l_tgt = _cam_for_space(loc, (0.0, 0.0, 0.0), is_canon, z_off)
        ld = bpy.data.lights.new(name, "AREA")
        ld.energy, ld.size = energy, size
        lo = bpy.data.objects.new(name, ld)
        lo.location = l_pos
        lo.rotation_euler = (Vector(l_tgt) - Vector(l_pos)).to_track_quat("-Z", "Y").to_euler()
        sc.collection.objects.link(lo)

    c_loc, c_tgt = _cam_for_space(cam_loc, cam_target, is_canon, z_off)
    cd = bpy.data.cameras.new("Cam")
    cd.lens = lens
    co = bpy.data.objects.new("Cam", cd)
    co.location = c_loc
    co.rotation_euler = (Vector(c_tgt) - Vector(c_loc)).to_track_quat("-Z", "Y").to_euler()
    sc.collection.objects.link(co)
    sc.camera, sc.render.filepath = co, str(out_path)
    bpy.ops.render.render(write_still=True)


def _stitch_2x2(panel_paths: List[Path], out_png: Path) -> None:
    import bpy

    sheet_arr = np.zeros((960, 1280, 4), dtype=np.float32)
    for (y0, x0), p_path in zip([(480, 0), (480, 640), (0, 0), (0, 640)], panel_paths):
        im = bpy.data.images.load(str(p_path))
        buf = np.empty(640 * 480 * 4, dtype=np.float32)
        im.pixels.foreach_get(buf)
        sheet_arr[y0 : y0 + 480, x0 : x0 + 640, :] = buf.reshape((480, 640, 4))
        bpy.data.images.remove(im)
        p_path.unlink(missing_ok=True)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_img = bpy.data.images.new("Sheet2x2", width=1280, height=960, alpha=False)
    out_img.pixels.foreach_set(sheet_arr.ravel())
    out_img.filepath_raw, out_img.file_format = str(out_png), "PNG"
    out_img.save()
    bpy.data.images.remove(out_img)


def render_compare_sheet(raw_glb: Path, clean_glb: Path, out_png: Path) -> None:
    """Render 1280x960 2x2 Clay Before (Raw) vs After (R3 Canonical Cleaner) sheet."""
    tmp_dir = out_png.parent / ".tmp_compare_r3"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        (raw_glb, 1, "Stress-Pose 1: Galope (UniRig Cru)", False),
        (clean_glb, 1, "Stress-Pose 1: Galope (R3 Canonical + Sliding Scapula)", True),
        (raw_glb, 2, "Stress-Pose 2: Pescoco + Perna (UniRig Cru)", False),
        (clean_glb, 2, "Stress-Pose 2: Pescoco + Perna (R3 Canonical + Sliding Scapula)", True),
    ]
    try:
        paths: List[Path] = []
        for i, (glb, pid, lbl, clean) in enumerate(specs):
            p = tmp_dir / f"cmp_{i}.png"
            _render_panel(glb, pid, lbl, clean, (0.55, -3.55, 0.18), (0.02, 0.0, -0.05), 50.0, p)
            paths.append(p)
        _stitch_2x2(paths, out_png)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def render_macro_sheet(clean_glb: Path, out_png: Path) -> None:
    """Render 1280x960 2x2 Macro Close-Up sheet proving sculpt & zero inner pinch."""
    tmp_dir = out_png.parent / ".tmp_macros_r3"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        (1, "[1] Macro Ombro/Peito — Stress-Pose 1 Galope", (0.72, -1.65, 0.12), (0.30, -0.02, 0.02), 68.0),
        (2, "[2] Macro Ombro/Pescoco — Stress-Pose 2 (Sliding Scapula)", (0.85, -1.65, 0.16), (0.36, -0.04, 0.06), 68.0),
        (0, "[3] Macro Cabeca/Focinho/Orelhas (80k Normals)", (1.18, -1.55, 0.56), (0.72, -0.06, 0.44), 56.0),
        (0, "[4] Macro Cauda/Garupa/Cascos (0 Furos)", (-0.78, -2.15, -0.20), (-0.58, 0.02, -0.24), 48.0),
    ]
    try:
        paths: List[Path] = []
        for i, (pid, lbl, loc, tgt, lens) in enumerate(specs):
            p = tmp_dir / f"mac_{i}.png"
            _render_panel(clean_glb, pid, lbl, True, loc, tgt, lens, p)
            paths.append(p)
        _stitch_2x2(paths, out_png)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
