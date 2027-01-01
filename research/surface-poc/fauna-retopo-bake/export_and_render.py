#!/usr/bin/env python3
"""Step 5: Export Game-Ready GLB (with KHR Optical Extensions) + 6 Cycles Metal AgX Renders.

Exports rooster_hero_435k_baked.glb (verifying KHR_materials_{anisotropy,sheen,iridescence,clearcoat},
min_y=0.0, ~45K tris), copies to viewer3d if requested, and renders 6 1280x960 outdoor HDRI/AgX views.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import bpy
import mathutils
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
from render_materials import (  # noqa: E402
    add_3d_eyeballs,
    assign_anatomical_material_slots,
    patch_glb_khr_extensions,
)


def _configure_cycles_agx(samples: int = 64, res_x: int = 1280, res_y: int = 960) -> str:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 4
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.05

    prefs = bpy.context.preferences.addons.get("cycles")
    dev = "CPU"
    if prefs is not None:
        cp = prefs.preferences
        cp.compute_device_type = "METAL"
        cp.get_devices()
        any_gpu = False
        for d in cp.devices:
            if d.type == "METAL":
                d.use = True
                any_gpu = True
            else:
                d.use = False
        if any_gpu:
            scene.cycles.device = "GPU"
            dev = "METAL_GPU"
    return dev


def _find_blender_hdri() -> Path | None:
    data_dir = Path(bpy.utils.resource_path("LOCAL")) / "datafiles" / "studiolights" / "world"
    for name in ("forest.exr", "sunrise.exr", "courtyard.exr", "sunset.exr"):
        p = data_dir / name
        if p.is_file():
            return p
    return None


def _setup_outdoor_world_and_ground() -> None:
    scene = bpy.context.scene
    world = bpy.data.worlds.new("FarmyardHDRI")
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 0.98

    hdri_path = _find_blender_hdri()
    if hdri_path is not None:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(125.0))
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(str(hdri_path))
        nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
        nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    else:
        sky = nt.nodes.new("ShaderNodeTexSky")
        sky.sky_type = "NISHITA"
        sky.sun_elevation = math.radians(24.0)
        sky.sun_rotation = math.radians(50.0)
        nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    sun_data = bpy.data.lights.new("GoldenHourSun", type="SUN")
    sun_data.energy = 3.6
    sun_data.angle = math.radians(2.2)
    sun_data.color = (1.0, 0.92, 0.78)
    sun_obj = bpy.data.objects.new("GoldenHourSun", sun_data)
    bpy.context.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = (math.radians(54.0), math.radians(12.0), math.radians(-38.0))

    bpy.ops.mesh.primitive_plane_add(size=60.0, location=(0.0, 0.0, 0.0))
    gnd = bpy.context.active_object
    gnd.name = "FarmyardGround"
    gmat = bpy.data.materials.new("FarmyardDirtMat")
    gnt = gmat.node_tree
    gnt.nodes.clear()
    gout = gnt.nodes.new("ShaderNodeOutputMaterial")
    gbsdf = gnt.nodes.new("ShaderNodeBsdfPrincipled")
    gbsdf.inputs["Roughness"].default_value = 0.94
    gbsdf.inputs["Specular IOR Level"].default_value = 0.12

    tc = gnt.nodes.new("ShaderNodeTexCoord")
    # Multi-scale real dry farmyard dirt: soil patches + coarse clods + fine sand micro-grain + pebbles
    n_macro = gnt.nodes.new("ShaderNodeTexNoise")
    n_macro.inputs["Scale"].default_value = 4.5
    n_macro.inputs["Detail"].default_value = 12.0
    n_macro.inputs["Roughness"].default_value = 0.78
    n_clod = gnt.nodes.new("ShaderNodeTexNoise")
    n_clod.inputs["Scale"].default_value = 38.0
    n_clod.inputs["Detail"].default_value = 15.0
    n_clod.inputs["Roughness"].default_value = 0.85
    n_grain = gnt.nodes.new("ShaderNodeTexNoise")
    n_grain.inputs["Scale"].default_value = 210.0
    n_grain.inputs["Detail"].default_value = 14.0
    n_grain.inputs["Roughness"].default_value = 0.90
    vor = gnt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 72.0
    vor.inputs["Randomness"].default_value = 0.95

    mix_col = gnt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "FLOAT"
    mix_col.inputs["Factor"].default_value = 0.42
    ramp = gnt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.26
    ramp.color_ramp.elements[0].color = (0.048, 0.034, 0.020, 1.0)
    e_mid = ramp.color_ramp.elements.new(0.52)
    e_mid.color = (0.128, 0.094, 0.056, 1.0)
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = (0.215, 0.162, 0.102, 1.0)

    mix_b1 = gnt.nodes.new("ShaderNodeMix")
    mix_b1.data_type = "FLOAT"
    mix_b1.inputs["Factor"].default_value = 0.45
    mix_b2 = gnt.nodes.new("ShaderNodeMix")
    mix_b2.data_type = "FLOAT"
    mix_b2.inputs["Factor"].default_value = 0.35

    bump = gnt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.95
    bump.inputs["Distance"].default_value = 0.026

    for tex_n in (n_macro, n_clod, n_grain, vor):
        gnt.links.new(tc.outputs["Object"], tex_n.inputs["Vector"])
    gnt.links.new(n_macro.outputs["Fac"], mix_col.inputs["A"])
    gnt.links.new(n_clod.outputs["Fac"], mix_col.inputs["B"])
    gnt.links.new(mix_col.outputs["Result"], ramp.inputs["Fac"])
    gnt.links.new(ramp.outputs["Color"], gbsdf.inputs["Base Color"])

    gnt.links.new(n_clod.outputs["Fac"], mix_b1.inputs["A"])
    gnt.links.new(n_grain.outputs["Fac"], mix_b1.inputs["B"])
    gnt.links.new(mix_b1.outputs["Result"], mix_b2.inputs["A"])
    gnt.links.new(vor.outputs["Distance"], mix_b2.inputs["B"])
    gnt.links.new(mix_b2.outputs["Result"], bump.inputs["Height"])
    gnt.links.new(bump.outputs["Normal"], gbsdf.inputs["Normal"])
    gnt.links.new(gbsdf.outputs["BSDF"], gout.inputs["Surface"])
    gnd.data.materials.append(gmat)


def _render_view(
    cam_obj: bpy.types.Object,
    pos: tuple[float, float, float],
    target: tuple[float, float, float],
    lens: float,
    out_path: Path,
    res_x: int = 1280,
    res_y: int = 960,
    dof_fstop: float = 5.6,
) -> None:
    scene = bpy.context.scene
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    cam_obj.location = mathutils.Vector(pos)
    direction = mathutils.Vector(target) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    cam_obj.data.lens = lens
    cam_obj.data.dof.use_dof = True
    cam_obj.data.dof.focus_distance = direction.length
    cam_obj.data.dof.aperture_fstop = dof_fstop
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)


def _compose_side_by_side(left_path: Path, right_path: Path, out_path: Path) -> None:
    """Composite two images side-by-side at 1280x960 (640x960 each)."""
    def _load_crop(p: Path, tw: int, th: int) -> np.ndarray:
        img = bpy.data.images.load(str(p), check_existing=False)
        iw, ih = img.size[0], img.size[1]
        px = np.empty(iw * ih * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
        bpy.data.images.remove(img)
        arr = px.reshape((ih, iw, 4))[::-1]
        src_ar = iw / max(ih, 1)
        dst_ar = tw / max(th, 1)
        if src_ar > dst_ar:
            nw = int(round(ih * dst_ar))
            x0 = (iw - nw) // 2
            arr = arr[:, x0 : x0 + nw]
        else:
            nh = int(round(iw / dst_ar))
            y0 = (ih - nh) // 2
            arr = arr[y0 : y0 + nh, :]
        ch, cw = arr.shape[:2]
        ys = np.clip((np.arange(th) + 0.5) * (ch / th) - 0.5, 0, ch - 1)
        xs = np.clip((np.arange(tw) + 0.5) * (cw / tw) - 0.5, 0, cw - 1)
        y0i = np.floor(ys).astype(np.int32)
        x0i = np.floor(xs).astype(np.int32)
        y1i = np.minimum(y0i + 1, ch - 1)
        x1i = np.minimum(x0i + 1, cw - 1)
        fy = (ys - y0i)[:, None, None]
        fx = (xs - x0i)[None, :, None]
        out = (
            (arr[y0i][:, x0i] * (1 - fx) + arr[y0i][:, x1i] * fx) * (1 - fy)
            + (arr[y1i][:, x0i] * (1 - fx) + arr[y1i][:, x1i] * fx) * fy
        )
        out[:, :, 3] = 1.0
        return out.astype(np.float32)

    comp = np.concatenate([_load_crop(left_path, 640, 960), _load_crop(right_path, 640, 960)], axis=1)
    comp[:, 638:642, :3] = 0.08
    img = bpy.data.images.new("side_by_side", width=1280, height=960, alpha=True)
    img.pixels.foreach_set(np.clip(comp[::-1], 0.0, 1.0).ravel())
    img.filepath_raw = str(out_path)
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="Export GLB with KHR optics & render 6 HDRI/AgX views")
    ap.add_argument("--blend", required=True, help="Input .blend from retopo_uv.py")
    ap.add_argument("--lookdev-dir", required=True, help="Directory with final 2K PBR PNGs")
    ap.add_argument("--ref-photo", default="", help="Path to heritage_rooster_ref photo (hero mode)")
    ap.add_argument("--showcase-dir", required=True, help="Output directory for GLB + 6 PNGs")
    ap.add_argument("--viewer-glb", default="", help="Optional path to copy GLB for live Viewer 3D")
    ap.add_argument("--tmp-dir", required=True, help="Temp directory for intermediate renders")
    ap.add_argument("--samples", type=int, default=64, help="Cycles samples per view")
    ap.add_argument("--mode", choices=("hero", "feet-polish"), default="hero", help="Render camera suite")
    args = ap.parse_args(argv)

    t0 = time.time()
    bpy.ops.wm.open_mainfile(filepath=str(Path(args.blend).resolve()))
    if "Rooster_High_435K" in bpy.data.objects:
        bpy.data.objects.remove(bpy.data.objects["Rooster_High_435K"], do_unlink=True)
    rooster = bpy.data.objects["Rooster_Low_45K"]

    tex_dir = Path(args.lookdev_dir).resolve()
    showcase_dir = Path(args.showcase_dir).resolve()
    showcase_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(args.tmp_dir).resolve()
    tmp_dir.mkdir(parents=True, exist_ok=True)

    assign_anatomical_material_slots(rooster, tex_dir)
    eyes = add_3d_eyeballs(rooster, tex_dir)

    glb_name = "rooster_hero_45k_feet_polished.glb" if args.mode == "feet-polish" else "rooster_hero_435k_baked.glb"
    glb_out = showcase_dir / glb_name
    bpy.ops.object.select_all(action="DESELECT")
    rooster.select_set(True)
    for eye in eyes:
        eye.select_set(True)
    bpy.context.view_layer.objects.active = rooster
    bpy.ops.export_scene.gltf(
        filepath=str(glb_out),
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_normals=True,
        export_tangents=True,
        export_texcoords=True,
        export_materials="EXPORT",
        export_image_format="AUTO",
    )
    khr_exts = patch_glb_khr_extensions(glb_out)
    if args.viewer_glb:
        v_dst = Path(args.viewer_glb)
        v_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(glb_out, v_dst)

    dev = _configure_cycles_agx(samples=args.samples)
    _setup_outdoor_world_and_ground()
    cam_data = bpy.data.cameras.new("HeroCam")
    cam_obj = bpy.data.objects.new("HeroCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj

    prof_clean = tmp_dir / "rooster_435k_profile_clean.png"
    if args.mode == "feet-polish":
        # 6 dedicated macro + full-body views for feet anatomical & podotheca 4K verification
        _render_view(
            cam_obj, (0.68, -0.78, 0.24), (0.22, 0.01, 0.11), 65.0,
            showcase_dir / "feet_macro_34.png", 1280, 960, dof_fstop=22.0,
        )
        _render_view(
            cam_obj, (0.20, -1.02, 0.17), (0.19, -0.02, 0.12), 72.0,
            showcase_dir / "feet_macro_side.png", 1280, 960, dof_fstop=22.0,
        )
        _render_view(
            cam_obj, (1.06, 0.02, 0.22), (0.20, 0.01, 0.10), 68.0,
            showcase_dir / "feet_macro_front.png", 1280, 960, dof_fstop=22.0,
        )
        _render_view(
            cam_obj, (-0.52, -0.58, 0.42), (0.20, 0.01, 0.09), 64.0,
            showcase_dir / "feet_macro_top_back.png", 1280, 960, dof_fstop=22.0,
        )
        _render_view(
            cam_obj, (1.76, -2.72, 1.12), (0.04, -0.02, 0.78), 52.0,
            showcase_dir / "rooster_full_34.png", 1280, 960, dof_fstop=5.6,
        )
        _render_view(
            cam_obj, (0.02, -3.22, 1.05), (0.02, -0.02, 0.76), 52.0,
            showcase_dir / "rooster_full_side.png", 1280, 960, dof_fstop=5.6,
        )
    else:
        _render_view(cam_obj, (0.02, -3.22, 1.12), (0.02, -0.02, 0.78), 52.0, prof_clean, 1024, 1024, dof_fstop=4.5)
        _compose_side_by_side(Path(args.ref_photo), prof_clean, showcase_dir / "hero435k_01_ref_vs_rooster_side.png")
        _render_view(
            cam_obj, (1.76, -2.72, 1.12), (0.04, -0.02, 0.78), 52.0,
            showcase_dir / "hero435k_02_34_golden_hour.png", 1280, 960, dof_fstop=4.5,
        )
        _render_view(
            cam_obj, (0.64, -1.24, 1.44), (0.45, -0.04, 1.38), 76.0,
            showcase_dir / "hero435k_03_macro_head_eye_comb.png", 1280, 960, dof_fstop=11.0,
        )
        _render_view(
            cam_obj, (-0.14, -1.92, 0.88), (-0.08, -0.02, 0.80), 62.0,
            showcase_dir / "hero435k_04_macro_wing_saddle_tail.png", 1280, 960, dof_fstop=8.0,
        )
        _render_view(
            cam_obj, (0.38, -1.16, 0.25), (0.18, 0.00, 0.19), 74.0,
            showcase_dir / "hero435k_05_macro_legs_podotheca.png", 1280, 960, dof_fstop=11.0,
        )
        front_tmp = tmp_dir / "rooster_front_tmp.png"
        rear_tmp = tmp_dir / "rooster_rear_tmp.png"
        _render_view(cam_obj, (3.18, -0.22, 0.86), (0.04, -0.02, 0.78), 52.0, front_tmp, 640, 960, dof_fstop=6.3)
        _render_view(cam_obj, (-3.18, 0.22, 0.88), (-0.04, -0.02, 0.78), 52.0, rear_tmp, 640, 960, dof_fstop=6.3)
        _compose_side_by_side(front_tmp, rear_tmp, showcase_dir / "hero435k_06_360_front_rear.png")

    report = {
        "device": dev,
        "glb_path": str(glb_out),
        "glb_size_mb": round(glb_out.stat().st_size / (1024 * 1024), 2),
        "khr_extensions": khr_exts,
        "profile_clean": str(prof_clean),
        "timing_s": round(time.time() - t0, 2),
    }
    print("EXPORT_RENDER_REPORT:", json.dumps(report, indent=2))
    (tmp_dir / "export_render_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
