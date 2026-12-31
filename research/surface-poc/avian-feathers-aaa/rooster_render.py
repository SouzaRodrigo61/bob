#!/usr/bin/env python3
"""HDRI/AgX Outdoor Studio, 6-Shot Showcase Renderer & Game-Ready GLB Exporter."""
from __future__ import annotations

import math
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector

from bake_feather_clump_atlas import write_png, _draw_label_bar


def setup_outdoor_hdri_studio(samples: int = 64) -> tuple[bpy.types.Object, bpy.types.Object]:
    """Configure Cycles Metal GPU + AgX + outdoor forest HDRI + farmyard ground."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    has_gpu = False
    for d in prefs.devices:
        d.use = d.type == "METAL"
        has_gpu = has_gpu or d.use
    scene.cycles.device = "GPU" if has_gpu else "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 6
    scene.cycles.transparent_max_bounces = 24
    scene.render.image_settings.file_format = "PNG"

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except Exception:
        pass
    scene.view_settings.exposure = 0.20

    world = bpy.data.worlds.new("OutdoorHDRI")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 1.25
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    hdri = Path(bpy.utils.resource_path("LOCAL")) / "datafiles/studiolights/world/forest.exr"
    if hdri.exists():
        env.image = bpy.data.images.load(str(hdri), check_existing=True)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(55.0))
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    sun_d = bpy.data.lights.new("OutdoorSun", type="SUN")
    sun_d.energy = 3.4
    sun_d.color = (1.0, 0.92, 0.80)
    sun_d.angle = math.radians(2.2)
    sun = bpy.data.objects.new("OutdoorSun", sun_d)
    bpy.context.collection.objects.link(sun)
    sun.rotation_euler = (math.radians(48), math.radians(18), math.radians(-125))

    bpy.ops.mesh.primitive_plane_add(size=12.0, location=(0.0, 0.0, 0.0))
    gnd = bpy.context.active_object
    gnd.name = "StudioGround"
    mg = bpy.data.materials.new("Mat_FarmyardGround")
    mg.use_nodes = True
    gnt = mg.node_tree
    gbsdf = gnt.nodes["Principled BSDF"]
    gtc = gnt.nodes.new("ShaderNodeTexCoord")
    gn1 = gnt.nodes.new("ShaderNodeTexNoise")
    gn1.inputs["Scale"].default_value = 14.0
    gn1.inputs["Detail"].default_value = 10.0
    gnt.links.new(gtc.outputs["Object"], gn1.inputs["Vector"])
    gramp = gnt.nodes.new("ShaderNodeValToRGB")
    gramp.color_ramp.elements[0].position, gramp.color_ramp.elements[0].color = 0.25, (0.14, 0.10, 0.062, 1.0)
    gramp.color_ramp.elements[1].position, gramp.color_ramp.elements[1].color = 0.72, (0.25, 0.20, 0.11, 1.0)
    gnt.links.new(gn1.outputs["Fac"], gramp.inputs["Fac"])
    gnt.links.new(gramp.outputs["Color"], gbsdf.inputs["Base Color"])
    gbsdf.inputs["Roughness"].default_value = 0.94
    gbp = gnt.nodes.new("ShaderNodeBump")
    gbp.inputs["Strength"].default_value = 0.45
    gbp.inputs["Distance"].default_value = 0.008
    gnt.links.new(gn1.outputs["Fac"], gbp.inputs["Height"])
    gnt.links.new(gbp.outputs["Normal"], gbsdf.inputs["Normal"])
    gnd.data.materials.append(mg)
    return sun, gnd


def _render_cam(loc: tuple, target: tuple, lens: float, w: int, h: int, out_path: Path, fstop: float = 5.6) -> None:
    scene = bpy.context.scene
    cam_d = bpy.data.cameras.new("ShotCam")
    cam_d.lens = lens
    cam_d.dof.use_dof = True
    cam_d.dof.focus_distance = (Vector(target) - Vector(loc)).length
    cam_d.dof.aperture_fstop = fstop
    cam = bpy.data.objects.new("ShotCam", cam_d)
    bpy.context.collection.objects.link(cam)
    cam.location = Vector(loc)
    cam.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(cam, do_unlink=True)
    bpy.data.cameras.remove(cam_d)


def _load_rgb_u8(path: Path, tw: int, th: int) -> np.ndarray:
    img = bpy.data.images.load(str(path), check_existing=False)
    iw, ih = img.size[0], img.size[1]
    pix = np.array(img.pixels[:], dtype=np.float32).reshape(ih, iw, 4)[::-1, :, :3]
    bpy.data.images.remove(img)
    src_ar, dst_ar = iw / ih, tw / th
    if src_ar > dst_ar:
        nw = int(ih * dst_ar)
        pix = pix[:, (iw - nw) // 2 : (iw - nw) // 2 + nw]
    else:
        nh = int(iw / dst_ar)
        pix = pix[(ih - nh) // 2 : (ih - nh) // 2 + nh, :]
    ys, xs = np.linspace(0, pix.shape[0] - 1.001, th), np.linspace(0, pix.shape[1] - 1.001, tw)
    y0, x0 = ys.astype(np.int32), xs.astype(np.int32)
    fy, fx = (ys - y0)[:, None, None], (xs - x0)[None, :, None]
    out = (
        pix[y0[:, None], x0[None, :]] * (1 - fy) * (1 - fx)
        + pix[y0[:, None] + 1, x0[None, :]] * fy * (1 - fx)
        + pix[y0[:, None], x0[None, :] + 1] * (1 - fy) * fx
        + pix[y0[:, None] + 1, x0[None, :] + 1] * fy * fx
    )
    return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)


def render_showcase_suite(
    out_dir: Path, ref_img: Path | None, sun: bpy.types.Object, tmp_dir: Path
) -> None:
    """Render all 5 rooster showcase PNGs (1280x960) with calibrated 1:1 framing."""
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Shot 02: Full-body Side-by-Side 1:1 REAL PHOTO REF | AVIAN 3-LAYER AAA
    side_tmp = tmp_dir / "side_640x932.png"
    _render_cam((-1.42, 0.06, 0.27), (0.0, 0.06, 0.235), 62.0, 640, 932, side_tmp, fstop=6.3)
    plate2 = np.full((960, 1280, 3), 22, dtype=np.uint8)
    _draw_label_bar(plate2, "REAL PHOTO REF", 0, 0, 640)
    _draw_label_bar(plate2, "AVIAN 3-LAYER AAA (HDRI + AGX)", 640, 0, 640)
    if ref_img and ref_img.exists():
        plate2[28:960, 0:640] = _load_rgb_u8(ref_img, 640, 932)
    plate2[28:960, 640:1280] = _load_rgb_u8(side_tmp, 640, 932)
    write_png(out_dir / "aaa_02_ref_vs_rooster_3layer_side.png", plate2)

    # Shot 03: Macro Head & Neck Clumps (full comb + face + neck hackles)
    _render_cam((-0.48, -0.10, 0.375), (0.0, -0.095, 0.365), 82.0, 1280, 960,
                out_dir / "aaa_03_macro_head_neck_clumps.png", fstop=6.3)

    # Shot 04: Macro Chest (0 cards) + 3-Band Wing + Saddle + Iridescent Tail
    _render_cam((-0.78, 0.07, 0.255), (0.0, 0.065, 0.235), 72.0, 1280, 960,
                out_dir / "aaa_04_macro_wing_saddle_tail.png", fstop=6.3)

    # Shot 05: 360 Front + Rear side-by-side
    f_tmp, r_tmp = tmp_dir / "front_640x932.png", tmp_dir / "rear_640x932.png"
    _render_cam((-0.38, -0.96, 0.30), (0.0, 0.0, 0.235), 68.0, 640, 932, f_tmp, fstop=6.3)
    _render_cam((0.40, 1.02, 0.31), (0.0, 0.06, 0.240), 68.0, 640, 932, r_tmp, fstop=6.3)
    plate5 = np.full((960, 1280, 3), 22, dtype=np.uint8)
    _draw_label_bar(plate5, "360 FRONT / CHEST (0 CARDS)", 0, 0, 640)
    _draw_label_bar(plate5, "360 REAR / SADDLE + TAIL", 640, 0, 640)
    plate5[28:960, 0:640] = _load_rgb_u8(f_tmp, 640, 932)
    plate5[28:960, 640:1280] = _load_rgb_u8(r_tmp, 640, 932)
    write_png(out_dir / "aaa_05_360_front_rear.png", plate5)

    # Shot 06: Full-silhouette Backlit Golden Rim SSS / Thickness Proof
    orig_rot, orig_en = sun.rotation_euler.copy(), sun.data.energy
    sun.rotation_euler = (math.radians(76), math.radians(8), math.radians(55))
    sun.data.energy = 9.0
    sun.data.color = (1.0, 0.74, 0.38)
    bpy.context.scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.42
    _render_cam((-1.15, 0.06, 0.27), (0.0, 0.06, 0.245), 68.0, 1280, 960,
                out_dir / "aaa_06_backlit_sss_thickness.png", fstop=4.5)
    sun.rotation_euler, sun.data.energy = orig_rot, orig_en


def export_game_ready_glb(glb_out: Path, exclude_names: set[str]) -> dict[str, int]:
    """Export game-ready rooster GLB (meshes only, custom normals + textures) & count tris."""
    bpy.ops.object.select_all(action="DESELECT")
    total_tris, mesh_count = 0, 0
    for obj in bpy.data.objects:
        if obj.type == "MESH" and obj.name not in exclude_names:
            obj.select_set(True)
            mesh_count += 1
            for p in obj.data.polygons:
                total_tris += max(1, len(p.vertices) - 2)
    glb_out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(glb_out), export_format="GLB", use_selection=True,
        export_normals=True, export_texcoords=True, export_materials="EXPORT",
    )
    return {"meshes": mesh_count, "triangles": total_tris, "size_kb": glb_out.stat().st_size // 1024}
