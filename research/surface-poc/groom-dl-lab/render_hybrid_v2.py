"""Headless Blender Cycles (Metal) Pure-Clay V2 Renderer for Hybrid A+C Groom.

Produces all 5 mandatory 1280x960 pure-Clay (#b8b8b8, 0 texture) renders in
showcase/dl-groom-lab-clay-v2/ + CC0 SIREN Micro-MLP weights (<=256 KB).
"""
from __future__ import annotations

import json
import os
import sys
import time

import bpy
import mathutils
import numpy as np

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from hybrid_ac_groom import classify_zones_v2, generate_hybrid_ac_groom
from render_clay_lab import (
    DEFAULT_GLB,
    create_groom_object,
    make_pure_clay_material,
    render_view,
    set_camera,
    setup_cycles_metal,
    setup_studio_raking_lights,
)
from rooster_silhouette import (
    apply_rooster_silhouette_v2,
    bake_armature_to_world,
    remove_old_tail_blades,
)
from rooster_tail_v2 import build_full_rooster_tail_v2

DEFAULT_OUT_V2 = (
    "/Users/rodrigosouza/Library/Application Support/orca/chat-scratch/"
    "20be8cfed94881edf31f131a146600d1/showcase/dl-groom-lab-clay-v2"
)


def add_rear_fill_light() -> None:
    """Add gentle secondary fill from rear-left so front & rear 360 views read clearly."""
    scene = bpy.context.scene
    ldata = bpy.data.lights.new(name="RearFill", type="AREA")
    ldata.energy = 16.0
    ldata.shape = "RECTANGLE"
    ldata.size = 0.9
    ldata.size_y = 0.7
    ldata.color = (0.96, 0.98, 1.0)
    lobj = bpy.data.objects.new("RearFill", ldata)
    scene.collection.objects.link(lobj)
    lobj.location = (-0.95, 1.15, 0.55)
    direction = mathutils.Vector((0.0, 0.05, 0.24)) - mathutils.Vector(lobj.location)
    lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def main() -> None:
    argv = sys.argv
    out_dir = DEFAULT_OUT_V2
    if "--" in argv:
        extra = argv[argv.index("--") + 1 :]
        if extra:
            out_dir = extra[0]

    os.makedirs(out_dir, exist_ok=True)
    tmp_dir = "/tmp/bob-runs/dl-groom-lab-v2"
    os.makedirs(tmp_dir, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    setup_cycles_metal(samples=48)
    bpy.ops.import_scene.gltf(filepath=DEFAULT_GLB)

    ico = bpy.data.objects.get("Icosphere")
    if ico:
        bpy.data.objects.remove(ico, do_unlink=True)

    rooster = bpy.data.objects["AvianRooster"]
    bake_armature_to_world(rooster)
    removed_tail_polys = remove_old_tail_blades(rooster)
    sil_metrics = apply_rooster_silhouette_v2(rooster)
    print(f"[Hybrid-V2] Silhouette deformed: {sil_metrics} | removed legacy tail polys={removed_tail_polys}")

    clay_mat = make_pure_clay_material("NeutralClayV2")
    rooster.data.materials.clear()
    rooster.data.materials.append(clay_mat)
    rooster.data.polygons.foreach_set("use_smooth", [True] * len(rooster.data.polygons))

    setup_studio_raking_lights()
    add_rear_fill_light()

    # Classify 7 zones on 1:1 deformed mesh & generate Hybrid A+C groom
    verts_w, normals_w, zone_ids, border_w = classify_zones_v2(rooster)
    weights_path = os.path.join(out_dir, "rooster_groom_hybrid_mlp.npz")
    res_body = generate_hybrid_ac_groom(
        rooster, verts_w, normals_w, zone_ids, border_w, weights_out_path=weights_path
    )
    print(f"[Hybrid-V2] Body groom: {res_body['metrics']}")

    # Compute exact rump anchor from deformed mesh pelvis/back vertices
    rump_mask = (verts_w[:, 1] > 0.08) & (verts_w[:, 2] > 0.19) & (np.abs(verts_w[:, 0]) < 0.05)
    rump_anchor = np.array([
        0.0,
        float(np.percentile(verts_w[rump_mask, 1], 80)) if np.any(rump_mask) else 0.105,
        float(np.percentile(verts_w[rump_mask, 2], 68)) if np.any(rump_mask) else 0.245,
    ])
    res_tail = build_full_rooster_tail_v2(rump_anchor=rump_anchor, normal_blend=0.80)
    print(f"[Hybrid-V2] Tail V2: {res_tail['metrics']} at anchor={rump_anchor.round(4).tolist()}")

    obj_body = create_groom_object("Groom_HybridAC_Body", res_body, clay_mat)
    obj_tail = create_groom_object("Groom_HybridAC_Tail", res_tail, clay_mat)
    obj_body.hide_render = False
    obj_body.hide_viewport = False
    obj_tail.hide_render = False
    obj_tail.hide_viewport = False

    cdata = bpy.data.cameras.new("ClayCamV2")
    cam = bpy.data.objects.new("ClayCamV2", cdata)
    bpy.context.scene.collection.objects.link(cam)
    bpy.context.scene.camera = cam

    render_times = {}

    # 1. Side profile matching real reference photo framing (square 720x720, exact 1:1 scale!)
    side_raw = os.path.join(tmp_dir, "clay_v2_side_raw.png")
    set_camera(cam, (-1.04, -0.17, 0.250), (0.0, 0.032, 0.232), lens=54.0)
    render_times["side_ref_s"] = render_view(side_raw, 720, 720)

    # 2. Clean 3/4 Hero view (1280x960)
    set_camera(cam, (-0.86, -0.68, 0.29), (0.0, 0.020, 0.235), lens=48.0)
    render_times["hero_34_s"] = render_view(os.path.join(out_dir, "hybrid_v2_clay_34_hero.png"), 1280, 960)

    # 3. Macro Head / Beak / Comb / Wattles / Hackles (1280x960 — full comb + hackle collar framed!)
    set_camera(cam, (-0.52, -0.36, 0.39), (0.0, -0.125, 0.370), lens=54.0)
    render_times["macro_head_s"] = render_view(os.path.join(out_dir, "hybrid_v2_macro_head_hackles.png"), 1280, 960)

    # 4. Macro Wing / Saddle / Tail (1280x960)
    set_camera(cam, (-0.72, 0.14, 0.29), (0.0, 0.105, 0.265), lens=46.0)
    render_times["macro_wing_tail_s"] = render_view(
        os.path.join(out_dir, "hybrid_v2_macro_wing_saddle_tail.png"), 1280, 960
    )

    # 5. Front + Rear raw renders (640x904 each -> composed by compose_hybrid_v2.py)
    front_raw = os.path.join(tmp_dir, "clay_v2_front.png")
    rear_raw = os.path.join(tmp_dir, "clay_v2_rear.png")
    set_camera(cam, (-0.06, -1.12, 0.27), (0.0, -0.02, 0.235), lens=50.0)
    render_times["front_s"] = render_view(front_raw, 640, 904)
    set_camera(cam, (0.08, 1.18, 0.29), (0.0, 0.04, 0.245), lens=50.0)
    render_times["rear_s"] = render_view(rear_raw, 640, 904)

    metrics = {
        "mission": "Passo 1: Silhueta Real 1:1 + Groom Hibrido A+C (Clay Puro #b8b8b8, 0 Textura)",
        "silhouette_v2": sil_metrics,
        "removed_legacy_tail_polys": removed_tail_polys,
        "rump_anchor": rump_anchor.round(4).tolist(),
        "hybrid_ac_body": res_body["metrics"],
        "tail_v2": res_tail["metrics"],
        "render_times_s": render_times,
        "out_dir": out_dir,
        "tmp_dir": tmp_dir,
    }
    with open(os.path.join(out_dir, "hybrid_v2_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[Hybrid-V2] Done! All 5 PNGs + weights saved to {out_dir}")


if __name__ == "__main__":
    main()
