#!/usr/bin/env python3
"""Headless Blender 5.3 Pipeline: Hero 50K Rooster AAA Rig + 3D Articulated Wings + 6 Cycles QA Renders.

Usage:
  blender --background --factory-startup \
    --python research/surface-poc/fauna-retopo-bake/run_rig_pipeline.py -- \
    --input-glb <path/to/rooster_hero_45k_feet_polished.glb> \
    --out-glb <path/to/rooster_hero_50k_rigged_attack.glb> \
    --render-dir <path/to/showcase/rooster-50k-rig-attack> \
    [--viewer-glb <path/to/viewer3d/assets/rooster_pr111.glb>] \
    [--samples 48] [--skip-render]
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Any

import bpy
from mathutils import Vector

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
MAT_PIPE_DIR = REPO_ROOT / "research" / "surface-poc" / "mat_pipe"
for _p in (str(THIS_DIR), str(MAT_PIPE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from export_and_render import (  # noqa: E402
    _configure_cycles_agx,
    _render_view,
    _setup_outdoor_world_and_ground,
)
from mat_cook_glb import _pad4, build_khr_material_extensions  # noqa: E402
from rooster_animations import build_rooster_animations  # noqa: E402
from rooster_rig_48 import (  # noqa: E402
    JOINT_LIMITS_DEG,
    add_morph_targets_4,
    assign_weights_48,
    build_48_bone_defs,
    build_armature_48,
    join_hero_meshes,
    measure_rooster_landmarks,
    paint_color_0_channels,
)
from rooster_wings_3d import (  # noqa: E402
    build_articulated_wings_3d,
    normalize_rooster_scene,
    recess_and_seal_flanks,
)

PHYSICAL_PROFILE: dict[str, Any] = {
    "friction": 0.42,
    "density_kg_m3": 320.0,
    "elasticity": 0.56,
    "acoustic": "organic_feathered_avian",
}


def _find_imported_objects() -> tuple[bpy.types.Object, bpy.types.Object | None, bpy.types.Object | None]:
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    eye_l = next((o for o in meshes if "eye_l" in o.name.lower()), None)
    eye_r = next((o for o in meshes if "eye_r" in o.name.lower()), None)
    body_candidates = [o for o in meshes if o not in (eye_l, eye_r)]
    if not body_candidates:
        raise RuntimeError("No body mesh found in imported GLB")
    body = max(body_candidates, key=lambda o: len(o.data.vertices))
    return body, eye_l, eye_r


def _patch_glb_contract(glb_path: Path, bone_count: int) -> list[str]:
    """Embed plumb_rig_contract, bob_material_physical, occlusionTexture, and KHR_materials_*."""
    raw = glb_path.read_bytes()
    if len(raw) < 28:
        raise ValueError(f"GLB too small ({len(raw)} bytes)")
    magic, version, total_len = struct.unpack("<4sII", raw[:12])
    if magic != b"glTF" or version != 2 or total_len != len(raw):
        raise ValueError("Invalid GLB header")
    j_len, j_type = struct.unpack("<II", raw[12:20])
    if j_type != 0x4E4F534A or (j_len % 4) != 0 or 20 + j_len > len(raw):
        raise ValueError("Invalid GLB JSON chunk")
    gltf = json.loads(raw[20 : 20 + j_len].decode("utf-8"))
    boff = 20 + j_len
    b_len, b_type = struct.unpack("<II", raw[boff : boff + 8])
    if b_type != 0x004E4942 or (b_len % 4) != 0 or boff + 8 + b_len != len(raw):
        raise ValueError("Invalid GLB BIN chunk")
    bin_chunk = raw[boff:]

    gltf.setdefault("extras", {})["plumb_rig_contract"] = {
        "schema": "plumb.rig_contract.v1",
        "family": "avian",
        "bone_count": bone_count,
        "joint_limits_deg": JOINT_LIMITS_DEG,
    }
    gltf["extras"]["bob_material_physical"] = PHYSICAL_PROFILE

    optics_by_slot = {
        "Plumage": {
            "anisotropy": 0.70, "anisotropy_rotation_deg": 23.0,
            "sheen_color": "#b09c84", "sheen_roughness": 0.62,
        },
        "Tail_WingBar": {
            "anisotropy": 0.68, "anisotropy_rotation_deg": 23.0,
            "sheen_color": "#286e56", "sheen_roughness": 0.52,
            "iridescence": 0.28, "iridescence_ior": 1.42, "iridescence_thickness_nm": 385.0,
        },
        "Wing_3D": {
            "anisotropy": 0.72, "anisotropy_rotation_deg": 18.0,
            "sheen_color": "#2e6858", "sheen_roughness": 0.54,
        },
        "Eye_3D": {"clearcoat": 1.0, "clearcoat_roughness": 0.02},
        "Skin_Beak_Legs": {"sheen_color": "#ac645e", "sheen_roughness": 0.64},
    }

    ext_used: set[str] = set(gltf.get("extensionsUsed", []))
    for mat in gltf.get("materials", []):
        mname = str(mat.get("name", ""))
        extras = mat.setdefault("extras", {})
        extras["bob_material_physical"] = PHYSICAL_PROFILE
        pbr = mat.setdefault("pbrMetallicRoughness", {})
        mr_tex = pbr.get("metallicRoughnessTexture")
        if isinstance(mr_tex, dict) and "index" in mr_tex:
            mat["occlusionTexture"] = {"index": mr_tex["index"], "strength": 1.0}
        if "Tail_WingBar" in mname:
            pbr["baseColorFactor"] = [0.10, 0.22, 0.16, 1.0]
        for key, optics in optics_by_slot.items():
            if key in mname:
                mat_ext, used = build_khr_material_extensions(optics)
                mat.setdefault("extensions", {}).update(mat_ext)
                ext_used.update(used)
                break

    if ext_used:
        gltf["extensionsUsed"] = sorted(ext_used)

    jb = bytearray(json.dumps(gltf, separators=(",", ":")).encode("utf-8"))
    _pad4(jb, 0x20)
    new_total = 12 + 8 + len(jb) + len(bin_chunk)
    out = (
        struct.pack("<4sII", b"glTF", 2, new_total)
        + struct.pack("<II", len(jb), 0x4E4F534A)
        + bytes(jb)
        + bin_chunk
    )
    glb_path.write_bytes(out)
    return sorted(ext_used)


def _activate_clip_at_frame(
    arm_obj: bpy.types.Object,
    mesh_obj: bpy.types.Object,
    clip_name: str,
    frame: int,
) -> None:
    """Unmute only the requested NLA clip on both armature and shape keys, then evaluate frame."""
    for tr in arm_obj.animation_data.nla_tracks:
        tr.mute = (tr.name != clip_name)
    sk = mesh_obj.data.shape_keys
    if sk is not None and sk.animation_data is not None:
        for tr in sk.animation_data.nla_tracks:
            tr.mute = (tr.name != clip_name)
    bpy.context.scene.frame_set(frame)
    bpy.context.view_layer.update()


def _measure_evaluated_bounds(mesh_obj: bpy.types.Object) -> dict[str, float]:
    """Measure evaluated world-space bounds of the deformed mesh at current frame."""
    deps = bpy.context.evaluated_depsgraph_get()
    ev_obj = mesh_obj.evaluated_get(deps)
    ev_me = ev_obj.to_mesh()
    mw = ev_obj.matrix_world
    xs, ys, zs = [], [], []
    for v in ev_me.vertices:
        w = mw @ v.co
        xs.append(w.x)
        ys.append(w.y)
        zs.append(w.z)
    ev_obj.to_mesh_clear()
    return {
        "min_x": min(xs), "max_x": max(xs), "span_x": max(xs) - min(xs),
        "min_y": min(ys), "max_y": max(ys),
        "min_z": min(zs), "max_z": max(zs),
    }


def _render_6_qa_poses(
    arm_obj: bpy.types.Object,
    mesh_obj: bpy.types.Object,
    render_dir: Path,
    samples: int,
) -> tuple[list[str], dict[str, dict[str, float]]]:
    """Render 6 Cycles Metal HDRI+AgX 1280x960 QA poses and measure evaluated bounds per pose."""
    render_dir.mkdir(parents=True, exist_ok=True)
    dev = _configure_cycles_agx(samples=samples, res_x=1280, res_y=960)
    _setup_outdoor_world_and_ground()

    cam_data = bpy.data.cameras.new("RigQACam")
    cam_obj = bpy.data.objects.new("RigQACam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj

    # Blender Z-up normalized: +X=Left, -Y=Forward(Head), +Z=Up
    # Full-body framing from comb to claws on the ground for all 6 QA poses
    pose_views = [
        ("pose_01_idle_34.png", "idle", 1,
         (2.15, -2.55, 1.05), (0.00, -0.02, 0.78), 42.0, 6.4),
        ("pose_02_walk_side.png", "walk", 9,
         (3.15, -0.05, 0.92), (0.00, -0.02, 0.78), 44.0, 6.4),
        ("pose_03_crow_34.png", "crow", 17,
         (2.35, -2.15, 1.16), (0.00, -0.10, 0.86), 44.0, 6.4),
        ("pose_04_attack_ready_34.png", "attack_ready", 13,
         (2.25, -2.65, 1.02), (0.00, -0.04, 0.76), 42.0, 6.4),
        ("pose_05_attack_jump_flap_front34.png", "attack_jump_flap", 17,
         (1.75, -3.15, 1.42), (0.00, -0.02, 1.10), 40.0, 6.4),
        ("pose_06_attack_jump_flap_topback.png", "attack_jump_flap", 17,
         (-1.55, 2.85, 2.55), (0.00, 0.02, 1.10), 40.0, 6.4),
    ]

    rendered: list[str] = []
    pose_bounds: dict[str, dict[str, float]] = {}
    for fname, clip, frame, pos, target, lens, fstop in pose_views:
        _activate_clip_at_frame(arm_obj, mesh_obj, clip, frame)
        pose_bounds[fname] = _measure_evaluated_bounds(mesh_obj)
        out_p = render_dir / fname
        _render_view(cam_obj, pos, target, lens, out_p, res_x=1280, res_y=960, dof_fstop=fstop)
        rendered.append(str(out_p))
        print(f"[rig_qa:{dev}] rendered {fname} (span_x={pose_bounds[fname]['span_x']:.3f}m, min_z={pose_bounds[fname]['min_z']:.4f}m)", flush=True)

    return rendered, pose_bounds


def main() -> int:
    t0 = time.time()
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="Hero 50K Rooster Rig + 3D Articulated Wings + 6 Cycles QA")
    ap.add_argument("--input-glb", type=Path, required=True)
    ap.add_argument("--out-glb", type=Path, required=True)
    ap.add_argument("--render-dir", type=Path, default=None)
    ap.add_argument("--viewer-glb", type=Path, default=None)
    ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--skip-render", action="store_true")
    args = ap.parse_args(argv)

    if not args.input_glb.is_file():
        raise FileNotFoundError(f"Input GLB not found: {args.input_glb}")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.input_glb))

    body_obj, eye_l_obj, eye_r_obj = _find_imported_objects()
    norm_stats = normalize_rooster_scene(body_obj, eye_l_obj, eye_r_obj)
    recess_weights = recess_and_seal_flanks(body_obj)
    wing_objs, wing_vert_zones = build_articulated_wings_3d(body_obj)

    landmarks = measure_rooster_landmarks(body_obj, eye_l_obj, eye_r_obj)
    bones = build_48_bone_defs(landmarks)
    arm_obj = build_armature_48(bones)

    hero_obj, vert_zones = join_hero_meshes(body_obj, eye_l_obj, eye_r_obj, wing_objs, wing_vert_zones)
    assign_weights_48(hero_obj, arm_obj, bones, vert_zones, landmarks)
    paint_color_0_channels(hero_obj)
    add_morph_targets_4(hero_obj)
    clip_names = build_rooster_animations(arm_obj, hero_obj)

    # Ensure rest pose before export
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()

    args.out_glb.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(args.out_glb),
        export_format="GLB",
        export_yup=True,
        export_apply=False,
        export_skins=True,
        export_morph=True,
        export_animations=True,
        export_animation_mode="NLA_TRACKS",
        export_nla_strips=True,
        export_extras=True,
        export_vertex_color="ACTIVE",
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
    )
    exts = _patch_glb_contract(args.out_glb, len(bones))

    if args.viewer_glb is not None:
        args.viewer_glb.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.out_glb, args.viewer_glb)

    rendered: list[str] = []
    pose_bounds: dict[str, dict[str, float]] = {}
    if not args.skip_render and args.render_dir is not None:
        rendered, pose_bounds = _render_6_qa_poses(arm_obj, hero_obj, args.render_dir, args.samples)

    summary = {
        "out_glb": str(args.out_glb),
        "glb_bytes": args.out_glb.stat().st_size,
        "verts": len(hero_obj.data.vertices),
        "tris": sum(len(p.vertices) - 2 for p in hero_obj.data.polygons),
        "bones": len(bones),
        "clips": clip_names,
        "recessed_verts": len(recess_weights),
        "norm_stats": norm_stats,
        "khr_extensions": exts,
        "rendered": rendered,
        "pose_bounds": pose_bounds,
        "elapsed_s": round(time.time() - t0, 2),
    }
    print("RIG_PIPELINE_SUMMARY=" + json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
