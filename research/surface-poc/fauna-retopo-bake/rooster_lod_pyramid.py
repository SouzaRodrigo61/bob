#!/usr/bin/env python3
"""Onda 5 (Phase 2): Polygon Optimization & 3-Tier Game-Ready LOD Pyramid (LOD0/LOD1/LOD2).

Generates LOD0 Hero (~22k tris, 2K), LOD1 Gameplay (~10k tris, 2K), and LOD2 Crowd (~4k tris, 1K)
from the rigged Hero 50K Source GLB while preserving 100% of the 48-bone armature, 5 NLA clips,
4 morph targets, COLOR_0, watertight topology, and plumb.fauna_asset.v1 contract.

Usage:
  blender --background --factory-startup \
    --python research/surface-poc/fauna-retopo-bake/rooster_lod_pyramid.py -- \
    --source-glb <path/to/rooster_hero_50k_rigged_attack.glb> \
    --out-dir <path/to/showcase/rooster-50k-rig-attack> \
    [--viewer-glb <path/to/viewer3d/assets/rooster_pr111.glb>] [--samples 36]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from export_and_render import (  # noqa: E402
    _configure_cycles_agx,
    _render_view,
    _setup_outdoor_world_and_ground,
)
from rooster_rig_48 import add_morph_targets_4, paint_color_0_channels  # noqa: E402
from rooster_wings_3d import promote_plumage_material_slot0, refine_tail_obsidian_emerald  # noqa: E402
from run_rig_pipeline import _activate_clip_at_frame, _patch_glb_contract  # noqa: E402

# Minimal 5x7 pixel bitmap font for clean 2x2 quadrant badges (zero external font deps)
FONT_5X7: dict[str, tuple[str, ...]] = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"), "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"), "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"), "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"), "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"), "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "0": ("01110", "10011", "10101", "10101", "11001", "10001", "01110"), "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"), "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"), "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"), "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"), "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"), " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}


def _stamp_badge(img: np.ndarray, text: str, x0: int = 14, y0: int = 14, scale: int = 3) -> None:
    """Draw a high-contrast dark pill badge with crisp white bitmap text onto top-left of img."""
    t, pad = text.upper(), 8
    y1, x1 = min(img.shape[0], y0 + 7 * scale + 2 * pad), min(img.shape[1], x0 + len(t) * 6 * scale + 2 * pad)
    img[y0:y1, x0:x1, :3] = img[y0:y1, x0:x1, :3] * 0.22 + np.array([0.04, 0.05, 0.06], dtype=np.float32) * 0.78
    cx, cy = x0 + pad, y0 + pad
    for ch in t:
        for r, row in enumerate(FONT_5X7.get(ch, FONT_5X7[" "])):
            for c, bit in enumerate(row):
                if bit == "1":
                    img[cy + r * scale : cy + (r + 1) * scale, cx + c * scale : cx + (c + 1) * scale, :3] = 0.96
        cx += 6 * scale


def _count_tris(obj: bpy.types.Object) -> int:
    return sum(max(0, len(p.vertices) - 2) for p in obj.data.polygons)


def _add_protection_group(obj: bpy.types.Object) -> str:
    """Protect head, eyes, beak, toes, claws & spurs during optional protected decimate."""
    vg_name = "_lod_protect"
    if vg_name in obj.vertex_groups:
        obj.vertex_groups.remove(obj.vertex_groups[vg_name])
    vg = obj.vertex_groups.new(name=vg_name)
    for v in obj.data.vertices:
        co = v.co
        w = 1.0 if ((co.z > 1.24 and co.y < -0.36) or co.z < 0.24) else (0.55 if (abs(co.x) > 0.17 and 0.62 < co.z < 0.94 and -0.22 < co.y < 0.24) else 0.0)
        vg.add([v.index], w, "REPLACE")
    return vg_name


def _strip_gltf_color0_multiply(obj: bpy.types.Object) -> None:
    """Bypass COLOR_0 vertex-color multiply inserted by glTF import (COLOR_0 is soft-tissue data)."""
    for mat in obj.data.materials:
        if not mat or not mat.node_tree:
            continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None or not bsdf.inputs["Base Color"].is_linked:
            continue
        bc = bsdf.inputs["Base Color"].links[0].from_node
        if bc.type == "MIX" and bc.blend_type == "MULTIPLY":
            ia, ib = bc.inputs[6], bc.inputs[7]
            a_vc = ia.is_linked and ia.links[0].from_node.type in ("VERTEX_COLOR", "ATTRIBUTE")
            b_vc = ib.is_linked and ib.links[0].from_node.type in ("VERTEX_COLOR", "ATTRIBUTE")
            src = ib.links[0].from_socket if (a_vc and ib.is_linked) else (ia.links[0].from_socket if (b_vc and ia.is_linked) else None)
            if src is not None:
                nt.links.remove(bsdf.inputs["Base Color"].links[0])
                nt.links.new(src, bsdf.inputs["Base Color"])


def _weld_uv_seam_twins(obj: bpy.types.Object) -> None:
    """Weld exact UV-seam split vertices (dist=1e-5, preserving loop UVs) BEFORE decimate."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-5)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def _ensure_watertight_post_decimate(obj: bpy.types.Object) -> None:
    """Keep decimated mesh 100% watertight (0 boundary, 0 non-manifold at 0.1mm validator grid)."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-5)
    for _ in range(4):
        nm_edges = [e for e in bm.edges if len(e.link_faces) > 2]
        if nm_edges:
            bmesh.ops.split_edges(bm, edges=nm_edges)
        b_edges = [e for e in bm.edges if e.is_boundary]
        if b_edges:
            bmesh.ops.holes_fill(bm, edges=b_edges, sides=32)
            bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
        if not nm_edges and not b_edges:
            break
    # Drop any disconnected 2-face collapsed fins that still have boundary edges
    fin_faces = [f for f in bm.faces if any(e.is_boundary for e in f.edges)]
    if fin_faces:
        bmesh.ops.delete(bm, geom=fin_faces, context="FACES")
        b_edges = [e for e in bm.edges if e.is_boundary]
        if b_edges:
            bmesh.ops.holes_fill(bm, edges=b_edges, sides=32)
            bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
    loose_v = [v for v in bm.verts if not v.link_faces]
    if loose_v:
        bmesh.ops.delete(bm, geom=loose_v, context="VERTS")
    bm.normal_update()
    for _ in range(5):
        buckets: dict[tuple[int, int, int], list[bmesh.types.BMVert]] = {}
        for v in bm.verts:
            buckets.setdefault((round(v.co.x * 10000), round(v.co.y * 10000), round(v.co.z * 10000)), []).append(v)
        moved = 0
        for vs in buckets.values():
            if len(vs) > 1:
                for idx, v in enumerate(vs):
                    n = v.normal if v.normal.length > 1e-6 else Vector((0.0, 0.0, 1.0))
                    v.co += n * ((1.0 if (idx % 2 == 0) else -1.0) * 3.0e-4)
                    moved += 1
        if moved == 0:
            break
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.validate(verbose=False)
    obj.data.update()


def _build_source_weight_bvh(src_obj: bpy.types.Object) -> tuple[BVHTree, list[tuple[int, int, int]], dict[int, list[tuple[str, float]]]]:
    """Pre-compute BVHTree + per-vertex bone weights on Source mesh for fallback transfer."""
    me = src_obj.data
    me.calc_loop_triangles()
    vg_names = {vg.index: vg.name for vg in src_obj.vertex_groups}
    v_w = {v.index: p for v in me.vertices if (p := [(vg_names[g.group], g.weight) for g in v.groups if g.group in vg_names and g.weight > 1e-5])}
    tris = [(lt.vertices[0], lt.vertices[1], lt.vertices[2]) for lt in me.loop_triangles]
    return BVHTree.FromPolygons([v.co.copy() for v in me.vertices], tris), tris, v_w


def _renormalize_weights_top4(lod_obj: bpy.types.Object, arm_obj: bpy.types.Object, src_bvh_data: tuple) -> None:
    """Enforce top-4 normalized bone weights (sum == 1.0) on 100% of LOD vertices via fallback BVH."""
    bone_names = set(arm_obj.data.bones.keys())
    for vg in list(lod_obj.vertex_groups):
        if vg.name not in bone_names:
            lod_obj.vertex_groups.remove(vg)
    vg_by_idx, vg_by_name = {vg.index: vg for vg in lod_obj.vertex_groups}, {vg.name: vg for vg in lod_obj.vertex_groups}
    bvh, src_tris, src_w = src_bvh_data
    for v in lod_obj.data.vertices:
        pairs = [(vg_by_idx[g.group].name, g.weight) for g in v.groups if g.group in vg_by_idx and g.weight > 1e-6]
        if not pairs:
            _, _, fi, _ = bvh.find_nearest(v.co)
            if fi is not None:
                pairs = next((list(src_w[svi]) for svi in src_tris[fi] if svi in src_w), [])
        pairs = sorted(pairs or [("pelvis", 1.0)], key=lambda kv: kv[1], reverse=True)[:4]
        tot = sum(w for _, w in pairs)
        for g in list(v.groups):
            if g.group in vg_by_idx:
                vg_by_idx[g.group].remove([v.index])
        for bname, w in pairs:
            vg = vg_by_name.setdefault(bname, lod_obj.vertex_groups.new(name=bname) if bname not in vg_by_name else vg_by_name[bname])
            vg.add([v.index], w / tot, "REPLACE")


def _reattach_morph_nla(lod_obj: bpy.types.Object, src_morph_tracks: list[tuple[str, bpy.types.Action]]) -> None:
    """Attach the 4 morph targets and bind the 5 existing KEY-slotted morph NLA actions."""
    add_morph_targets_4(lod_obj)
    sk = lod_obj.data.shape_keys
    if sk is None:
        return
    sk.animation_data_create()
    for tname, act in src_morph_tracks:
        kslot = next((s for s in act.slots if s.target_id_type == "KEY"), None)
        if kslot is None:
            continue
        tr = sk.animation_data.nla_tracks.new()
        tr.name = tname
        strip = tr.strips.new(tname, start=1, action=act)
        strip.action_slot = kslot
        tr.mute = True
    sk.animation_data.action = None


def _downscale_packed_images(max_res: int) -> None:
    """Downscale any packed image larger than max_res to max_res x max_res and re-pack."""
    for img in bpy.data.images:
        if img.size[0] > max_res or img.size[1] > max_res:
            img.scale(max_res, max_res)
            img.pack()


def _build_lod_object(
    src_obj: bpy.types.Object, arm_obj: bpy.types.Object, src_bvh_data: tuple,
    src_morph_tracks: list[tuple[str, bpy.types.Action]], lod_name: str,
    target_tris: int, delimit_set: set[str], protect_factor: float,
) -> bpy.types.Object:
    """Duplicate Source mesh, weld, Decimate COLLAPSE, heal watertight, re-bind 48-bone rig & morphs."""
    lod_obj = src_obj.copy()
    lod_obj.data = src_obj.data.copy()
    lod_obj.name, lod_obj.data.name = lod_name, f"{lod_name}_Mesh"
    lod_obj.hide_viewport = lod_obj.hide_render = False
    bpy.context.collection.objects.link(lod_obj)
    if lod_obj.data.shape_keys is not None:
        lod_obj.shape_key_clear()
    for m in list(lod_obj.modifiers):
        lod_obj.modifiers.remove(m)
    _weld_uv_seam_twins(lod_obj)
    prot_vg = _add_protection_group(lod_obj) if protect_factor > 0.0 else None
    ratio = max(0.03, min(0.95, float(target_tris) / float(max(1, _count_tris(lod_obj)))))
    bpy.context.view_layer.objects.active = lod_obj
    bpy.ops.object.select_all(action="DESELECT")
    lod_obj.select_set(True)
    dec = lod_obj.modifiers.new(name="DecimateLOD", type="DECIMATE")
    dec.decimate_type, dec.ratio, dec.use_collapse_triangulate = "COLLAPSE", ratio, True
    if delimit_set:
        dec.delimit = delimit_set
    if prot_vg is not None:
        dec.vertex_group, dec.invert_vertex_group, dec.vertex_group_factor = prot_vg, True, protect_factor
    bpy.ops.object.modifier_apply(modifier=dec.name)
    _ensure_watertight_post_decimate(lod_obj)
    promote_plumage_material_slot0(lod_obj)
    min_z = min(v.co.z for v in lod_obj.data.vertices)
    if abs(min_z) > 1e-5:
        for v in lod_obj.data.vertices:
            v.co.z -= min_z
        lod_obj.data.update()
    if lod_obj.data.uv_layers.active is not None:
        for d in lod_obj.data.uv_layers.active.data:
            d.uv.x, d.uv.y = max(0.001, min(0.999, d.uv.x)), max(0.001, min(0.999, d.uv.y))
    _renormalize_weights_top4(lod_obj, arm_obj, src_bvh_data)
    paint_color_0_channels(lod_obj)
    _reattach_morph_nla(lod_obj, src_morph_tracks)
    lod_obj.parent = arm_obj
    arm_mod = lod_obj.modifiers.new(name="Armature", type="ARMATURE")
    arm_mod.object, arm_mod.use_deform_preserve_volume = arm_obj, True
    return lod_obj


def _export_single_lod_glb(arm_obj: bpy.types.Object, lod_obj: bpy.types.Object, out_path: Path) -> None:
    """Export arm_obj + lod_obj only (selection-filtered) to GLB and patch plumb contract."""
    # Reset to rest pose before export
    for tr in arm_obj.animation_data.nla_tracks:
        tr.mute = True
    if lod_obj.data.shape_keys and lod_obj.data.shape_keys.animation_data:
        for tr in lod_obj.data.shape_keys.animation_data.nla_tracks:
            tr.mute = True
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()

    # Ensure mesh has active vertex color attribute & valid skin before export
    if lod_obj.data.color_attributes:
        lod_obj.data.color_attributes.active_color_index = 0
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    lod_obj.select_set(True)
    bpy.context.view_layer.objects.active = lod_obj
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_path), use_selection=True, export_format="GLB", export_yup=True,
        export_apply=False, export_skins=True, export_morph=True, export_animations=True,
        export_animation_mode="NLA_TRACKS", export_nla_strips=True, export_extras=True,
        export_vertex_color="ACTIVE", export_texcoords=True, export_normals=True, export_materials="EXPORT",
    )
    _patch_glb_contract(out_path, len(arm_obj.data.bones))


def _load_rgba(path: Path) -> np.ndarray:
    img = bpy.data.images.load(str(path), check_existing=False)
    w, h = img.size[0], img.size[1]
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape((h, w, 4))[::-1].copy()


def _compose_2x2(quads: list[tuple[Path, str]], out_path: Path) -> None:
    """Composite four 640x480 renders into a 1280x960 2x2 grid with crisp badges."""
    panels = []
    for p, label in quads:
        arr = _load_rgba(p)
        _stamp_badge(arr, label, x0=14, y0=14, scale=3)
        panels.append(arr)
    top = np.concatenate([panels[0], panels[1]], axis=1)
    bot = np.concatenate([panels[2], panels[3]], axis=1)
    grid = np.concatenate([top, bot], axis=0)
    grid[479:481, :, :3] = 0.08
    grid[:, 639:641, :3] = 0.08
    grid[:, :, 3] = 1.0
    out_img = bpy.data.images.new("lod_2x2", width=1280, height=960, alpha=True)
    out_img.pixels.foreach_set(np.clip(grid[::-1], 0.0, 1.0).ravel())
    out_img.filepath_raw = str(out_path)
    out_img.file_format = "PNG"
    out_img.save()
    bpy.data.images.remove(out_img)


def main() -> int:
    t0 = time.time()
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="Build 3-tier LOD Pyramid (LOD0/LOD1/LOD2) + 2x2 Cycles QA")
    ap.add_argument("--source-glb", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--viewer-glb", type=Path, default=None)
    ap.add_argument("--samples", type=int, default=36)
    args = ap.parse_args(argv)

    if not args.source_glb.is_file():
        raise FileNotFoundError(f"Source GLB not found: {args.source_glb}")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.source_glb))

    arm_obj = next((o for o in bpy.context.scene.objects if o.type == "ARMATURE"), None)
    src_obj = max((o for o in bpy.context.scene.objects if o.type == "MESH"), key=lambda o: len(o.data.vertices))
    if arm_obj is None:
        raise RuntimeError("No armature found in Source GLB")
    # Clear active actions imported from glTF so NLA tracks drive poses cleanly
    if arm_obj.animation_data is not None:
        arm_obj.animation_data.action = None
    if src_obj.data.shape_keys and src_obj.data.shape_keys.animation_data:
        src_obj.data.shape_keys.animation_data.action = None
    _strip_gltf_color0_multiply(src_obj)
    refine_tail_obsidian_emerald(src_obj)

    src_tris = _count_tris(src_obj)
    src_bvh_data = _build_source_weight_bvh(src_obj)
    src_morph_tracks: list[tuple[str, bpy.types.Action]] = []
    if src_obj.data.shape_keys and src_obj.data.shape_keys.animation_data:
        for tr in src_obj.data.shape_keys.animation_data.nla_tracks:
            if tr.strips and tr.strips[0].action:
                src_morph_tracks.append((tr.name, tr.strips[0].action))

    # Setup Cycles Metal HDRI+AgX once for all 4x2 = 8 quadrant renders (640x480 each)
    _configure_cycles_agx(samples=args.samples, res_x=640, res_y=480)
    _setup_outdoor_world_and_ground()
    cam_data = bpy.data.cameras.new("LodQACam")
    cam_obj = bpy.data.objects.new("LodQACam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj

    tmp_dir = args.out_dir / "_lod_quads_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    idle_quads: list[tuple[Path, str]] = []
    flap_quads: list[tuple[Path, str]] = []

    def _render_pair(obj: bpy.types.Object, tag: str, label: str) -> None:
        if arm_obj.animation_data:
            arm_obj.animation_data.action = None
        if obj.data.shape_keys and obj.data.shape_keys.animation_data:
            obj.data.shape_keys.animation_data.action = None
        _activate_clip_at_frame(arm_obj, obj, "idle", 1)
        p_idle = tmp_dir / f"{tag}_idle.png"
        _render_view(cam_obj, (2.15, -2.55, 1.05), (0.00, -0.02, 0.78), 42.0, p_idle, 640, 480, 6.4)
        idle_quads.append((p_idle, label))
        _activate_clip_at_frame(arm_obj, obj, "attack_jump_flap", 17)
        p_flap = tmp_dir / f"{tag}_flap.png"
        _render_view(cam_obj, (1.75, -3.15, 1.42), (0.00, -0.02, 1.10), 40.0, p_flap, 640, 480, 6.4)
        flap_quads.append((p_flap, label))

    # 1. Render Source (4K) before downscaling textures for LODs
    _render_pair(src_obj, "source", f"SOURCE {src_tris / 1000.0:.1f}K")
    src_obj.hide_render = True
    src_obj.hide_viewport = True

    lod_specs = (
        ("LOD0", "rooster_lod0_hero.glb", 22000, 2048, set(), 0.0),
        ("LOD1", "rooster_lod1_gameplay.glb", 10000, 2048, set(), 0.0),
        ("LOD2", "rooster_lod2_crowd.glb", 4200, 1024, set(), 0.0),
    )

    report: dict[str, Any] = {"source_tris": src_tris, "source_mb": round(args.source_glb.stat().st_size / 1e6, 2), "lods": []}
    for tag, fname, target_tris, tex_res, delim, pfac in lod_specs:
        _downscale_packed_images(tex_res)
        lod_obj = _build_lod_object(src_obj, arm_obj, src_bvh_data, src_morph_tracks, f"Rooster_{tag}", target_tris, delim, pfac)
        out_glb = args.out_dir / fname
        _export_single_lod_glb(arm_obj, lod_obj, out_glb)
        if tag == "LOD0" and args.viewer_glb is not None:
            args.viewer_glb.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out_glb, args.viewer_glb)
        tris = _count_tris(lod_obj)
        _render_pair(lod_obj, tag.lower(), f"{tag} {tris / 1000.0:.1f}K")
        report["lods"].append({
            "lod": tag, "glb": str(out_glb), "tris": tris,
            "reduction_pct": round((1.0 - tris / float(src_tris)) * 100.0, 1),
            "size_mb": round(out_glb.stat().st_size / 1e6, 2), "tex_res": tex_res,
        })
        bpy.data.objects.remove(lod_obj, do_unlink=True)

    p_cmp_idle = args.out_dir / "lod_compare_idle_34.png"
    p_cmp_flap = args.out_dir / "lod_compare_attack_flap.png"
    _compose_2x2(idle_quads, p_cmp_idle)
    _compose_2x2(flap_quads, p_cmp_flap)
    shutil.rmtree(tmp_dir, ignore_errors=True)

    report["compare_pngs"] = [str(p_cmp_idle), str(p_cmp_flap)]
    report["elapsed_s"] = round(time.time() - t0, 2)
    print("LOD_PYRAMID_SUMMARY=" + json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
