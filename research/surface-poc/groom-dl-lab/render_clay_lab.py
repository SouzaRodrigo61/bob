"""Headless Blender Cycles (Metal) pure-Clay renderer for DL Groom Lab.

Renders Approaches A (Guide-Clump), B (Multi-Shell), and C (Neural Flow-MLP)
in 100% textureless neutral Clay (#b8b8b8) under studio raking-light.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import bpy
import mathutils
import numpy as np

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from approach_a_guides import generate_approach_a_guides
from approach_b_shells import generate_approach_b_shells
from approach_c_neural_mlp import generate_approach_c_neural_mlp
from rooster_zones import classify_vertex_zones

DEFAULT_GLB = (
    "/Users/rodrigosouza/Library/Application Support/orca/chat-scratch/"
    "20be8cfed94881edf31f131a146600d1/viewer3d-pr111/assets/rooster_pr111.glb"
)
DEFAULT_OUT = (
    "/Users/rodrigosouza/Library/Application Support/orca/chat-scratch/"
    "20be8cfed94881edf31f131a146600d1/showcase/dl-groom-lab-clay"
)


def setup_cycles_metal(samples: int = 48) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    has_gpu = False
    for dev in prefs.devices:
        if dev.type == "METAL":
            dev.use = True
            has_gpu = True
        else:
            dev.use = False
    scene.cycles.device = "GPU" if has_gpu else "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 2
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = -0.35


def make_pure_clay_material(name: str = "NeutralClay") -> bpy.types.Material:
    """100% textureless matte neutral Clay (#b8b8b8 -> linear ~0.479)."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    # sRGB #b8b8b8 = 0.7216 -> linear 0.4793
    bsdf.inputs["Base Color"].default_value = (0.4793, 0.4793, 0.4793, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.72
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.28
    bsdf.inputs["Metallic"].default_value = 0.0
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_backdrop_material() -> bpy.types.Material:
    mat = bpy.data.materials.new(name="StudioFloor")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.045, 0.048, 0.055, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.92
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.05
    return mat


def setup_studio_raking_lights() -> None:
    """Clinical studio raking-light rig designed to expose every macro form defect in Clay."""
    scene = bpy.context.scene
    world = bpy.data.worlds.new("ClayStudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.032, 0.035, 0.042, 1.0)
    bg.inputs["Strength"].default_value = 1.0

    # Neutral dark floor plane for clean contact shadow
    bpy.ops.mesh.primitive_plane_add(size=4.0, location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    floor.name = "ClayFloor"
    floor.data.materials.append(make_backdrop_material())

    def add_area(name, loc, target, energy, size_x, size_y, color=(1.0, 1.0, 1.0)):
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = energy
        ldata.shape = "RECTANGLE"
        ldata.size = size_x
        ldata.size_y = size_y
        ldata.color = color
        lobj = bpy.data.objects.new(name, ldata)
        scene.collection.objects.link(lobj)
        lobj.location = loc
        direction = mathutils.Vector(target) - mathutils.Vector(loc)
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        return lobj

    # 1. Raking key light (low-angle side-front, crisp shadow relief across feathers)
    add_area("KeyRaking", (-1.18, -0.62, 0.62), (0.0, 0.02, 0.27), 42.0, 0.38, 0.28, (1.0, 0.99, 0.97))
    # 2. Soft cool-neutral fill on opposite side so shadows stay readable
    add_area("SoftFill", (1.20, -0.55, 0.60), (0.0, 0.02, 0.25), 11.0, 1.1, 0.8, (0.94, 0.96, 1.0))
    # 3. Crisp silhouette rim light from behind-top
    add_area("RimSilhouette", (0.55, 1.15, 0.88), (0.0, 0.04, 0.28), 28.0, 0.65, 0.30, (0.98, 0.99, 1.0))


def create_groom_object(name: str, data: dict, clay_mat: bpy.types.Material) -> bpy.types.Object:
    """Create a Blender mesh object from NumPy verts/faces/custom normals."""
    verts = data["verts"].astype(np.float32)
    faces = data["faces"].astype(np.int32)
    nrms = data["normals"].astype(np.float32)

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts.tolist(), [], faces.tolist())
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()

    # Apply 80% blended custom split normals per vertex
    try:
        mesh.normals_split_custom_set_from_vertices(nrms.tolist())
    except Exception:
        pass

    mesh.materials.append(clay_mat)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.hide_render = True
    obj.hide_viewport = True
    return obj


def set_camera(cam: bpy.types.Object, loc: tuple, target: tuple, lens: float = 65.0) -> None:
    cam.location = loc
    direction = mathutils.Vector(target) - mathutils.Vector(loc)
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = lens
    cam.data.clip_start = 0.01
    cam.data.clip_end = 20.0


def render_view(out_path: str, width: int, height: int) -> float:
    scene = bpy.context.scene
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.filepath = out_path
    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    return round(time.perf_counter() - t0, 2)


def main() -> None:
    argv = sys.argv
    out_dir = DEFAULT_OUT
    if "--" in argv:
        extra = argv[argv.index("--") + 1 :]
        if extra:
            out_dir = extra[0]

    os.makedirs(out_dir, exist_ok=True)
    tmp_dir = "/tmp/bob-runs/dl-groom-lab"
    os.makedirs(tmp_dir, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    setup_cycles_metal(samples=48)
    bpy.ops.import_scene.gltf(filepath=DEFAULT_GLB)

    # Remove unused helper Icosphere if present
    ico = bpy.data.objects.get("Icosphere")
    if ico:
        bpy.data.objects.remove(ico, do_unlink=True)

    rooster = bpy.data.objects["AvianRooster"]
    clay_mat = make_pure_clay_material()
    # Replace ALL materials on base rooster with 100% pure neutral Clay (0 textures!)
    rooster.data.materials.clear()
    rooster.data.materials.append(clay_mat)
    rooster.data.polygons.foreach_set("use_smooth", [True] * len(rooster.data.polygons))

    setup_studio_raking_lights()

    # Extract anatomical zones once from shared base mesh
    verts_w, normals_w, zone_ids, border_w = classify_vertex_zones(rooster)

    # Build all 3 groom paradigms on the exact same base rooster
    print("[DL-Groom] Generating Approach A (IPHG/Perm Guides)...")
    res_a = generate_approach_a_guides(rooster, verts_w, normals_w, zone_ids, border_w)
    print("[DL-Groom] Generating Approach B (GSM Multi-Shell)...")
    res_b = generate_approach_b_shells(rooster, verts_w, normals_w, zone_ids, border_w)
    print("[DL-Groom] Training & Generating Approach C (Neural Flow-MLP)...")
    weights_path = os.path.join(tmp_dir, "rooster_flow_mlp_cc0.npz")
    res_c = generate_approach_c_neural_mlp(
        rooster, verts_w, normals_w, zone_ids, border_w, weights_out_path=weights_path
    )

    obj_a = create_groom_object("Groom_A_Guides", res_a, clay_mat)
    obj_b = create_groom_object("Groom_B_Shells", res_b, clay_mat)
    obj_c = create_groom_object("Groom_C_NeuralMLP", res_c, clay_mat)
    grooms = {"a": obj_a, "b": obj_b, "c": obj_c}

    # Create camera
    cdata = bpy.data.cameras.new("ClayCam")
    cam = bpy.data.objects.new("ClayCam", cdata)
    bpy.context.scene.collection.objects.link(cam)
    bpy.context.scene.camera = cam

    # Camera presets (rooster faces -Y, tail +Y, height Z=0..0.507)
    views = {
        "hero34": ((-0.88, -0.70, 0.33), (0.0, 0.025, 0.255), 52.0),
        "side": ((-1.45, 0.035, 0.26), (0.0, 0.035, 0.255), 36.0),
        "macro": ((-0.68, -0.18, 0.35), (0.0, -0.075, 0.335), 44.0),
    }

    render_times = {}

    def show_only(key: str):
        for k, o in grooms.items():
            vis = (k == key)
            o.hide_render = not vis
            o.hide_viewport = not vis

    # 1. Clean 3/4 views (1280x960)
    hero_files = {
        "a": os.path.join(out_dir, "clay_approach_a_guides.png"),
        "b": os.path.join(out_dir, "clay_approach_b_shells.png"),
        "c": os.path.join(tmp_dir, "clay_approach_c_raw.png"),
    }
    set_camera(cam, *views["hero34"])
    for key, fpath in hero_files.items():
        show_only(key)
        render_times[f"hero34_{key}_s"] = render_view(fpath, 1280, 960)
        print(f"[DL-Groom] Rendered hero34 {key} in {render_times[f'hero34_{key}_s']}s")

    # 2. Side comparison tiles (426x900 each -> stitched to 1280x960)
    set_camera(cam, *views["side"])
    for key in ("a", "b", "c"):
        show_only(key)
        fpath = os.path.join(tmp_dir, f"side_{key}.png")
        render_times[f"side_{key}_s"] = render_view(fpath, 426, 900)

    # 3. Macro Neck/Head/Wing comparison tiles (426x900 each -> stitched to 1280x960)
    set_camera(cam, *views["macro"])
    for key in ("a", "b", "c"):
        show_only(key)
        fpath = os.path.join(tmp_dir, f"macro_{key}.png")
        render_times[f"macro_{key}_s"] = render_view(fpath, 426, 900)

    raw_metrics = {
        "base_mesh": {
            "source": "rooster_pr111.glb",
            "vertices": len(rooster.data.vertices),
            "polygons": len(rooster.data.polygons),
            "material": "Neutral Clay #b8b8b8 (0 textures, roughness=0.72)",
        },
        "approach_a": res_a["metrics"],
        "approach_b": res_b["metrics"],
        "approach_c": res_c["metrics"],
        "approach_c_loss_history": res_c["loss_history"],
        "render_times_s": render_times,
        "tmp_dir": tmp_dir,
        "out_dir": out_dir,
    }
    with open(os.path.join(tmp_dir, "raw_metrics.json"), "w") as f:
        json.dump(raw_metrics, f, indent=2)
    print("[DL-Groom] Blender rendering complete.")


if __name__ == "__main__":
    main()
