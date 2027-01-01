"""Species-agnostic automatic skinning cleaner for UniRig (MIT) GLB assets.

Repairs unwelded/non-manifold meshes, recomputes smooth skinning weights on the
original UniRig skeleton via Blender Bone-Heat (with deterministic capsule
fallback), enforces bone-tree topological isolation (zero distal limb bleed onto
trunk/belly), runs multi-pass Laplacian weight smoothing, normalizes Top-4
influences (sum == 1.0), enables Dual Quaternion (Preserve Volume), and exports
a compact Zero-PNG GLB plus an optional 2x2 Before/After comparison sheet.

License: MIT / Apache-2.0.
"""

from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np


def build_bone_tree_distances(parents: Sequence[int]) -> np.ndarray:
    """Return (B, B) int32 shortest-path hop distances in the bone tree."""
    n = len(parents)
    adj: List[List[int]] = [[] for _ in range(n)]
    for i, p in enumerate(parents):
        if 0 <= p < n and p != i:
            adj[i].append(p)
            adj[p].append(i)
    dist = np.full((n, n), n + 1, dtype=np.int32)
    for src in range(n):
        dist[src, src] = 0
        q: deque[int] = deque([src])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if dist[src, v] > dist[src, u] + 1:
                    dist[src, v] = dist[src, u] + 1
                    q.append(v)
    return dist


def classify_bone_topology(parents: Sequence[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classify bones purely by tree topology (0 species/name assumptions)."""
    n = len(parents)
    children: List[List[int]] = [[] for _ in range(n)]
    roots: List[int] = []
    for i, p in enumerate(parents):
        (children[p] if 0 <= p < n and p != i else roots).append(i)
    is_trunk = np.zeros(n, dtype=bool)
    for h in ({i for i in range(n) if len(children[i]) >= 2} | set(roots)):
        cur = h
        while 0 <= cur < n and not is_trunk[cur]:
            is_trunk[cur], cur = True, parents[cur]
    limb_depth, branch_id, bid = np.zeros(n, dtype=np.int32), np.full(n, -1, dtype=np.int32), 0
    for i in range(n):
        if not is_trunk[i] and (parents[i] < 0 or is_trunk[parents[i]]):
            q: deque[Tuple[int, int]] = deque([(i, 1)])
            while q:
                u, d = q.popleft()
                limb_depth[u], branch_id[u] = d, bid
                q.extend((c, d + 1) for c in children[u])
            bid += 1
    return is_trunk, limb_depth, branch_id


def geodesic_capsule_fallback_weights(
    verts: np.ndarray, bone_heads: np.ndarray, bone_tails: np.ndarray,
    sigma_scale: float = 0.45,
) -> np.ndarray:
    """Deterministic smooth capsule distance weights (V, B) as fallback."""
    v = np.asarray(verts, dtype=np.float64)
    h, t = np.asarray(bone_heads, dtype=np.float64), np.asarray(bone_tails, dtype=np.float64)
    seg = t - h
    seg_len2 = np.maximum(np.sum(seg * seg, axis=1), 1e-10)
    sigma = np.maximum(np.sqrt(seg_len2) * sigma_scale, 0.03)
    proj = np.clip(
        np.sum((v[:, None, :] - h[None, :, :]) * seg[None, :, :], axis=2) / seg_len2[None, :],
        0.0, 1.0,
    )
    closest = h[None, :, :] + proj[:, :, None] * seg[None, :, :]
    logits = -np.sum((v[:, None, :] - closest) ** 2, axis=2) / (2.0 * (sigma[None, :] ** 2))
    w = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    return (w / np.maximum(np.sum(w, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def build_vertex_adjacency(
    num_verts: int, edges: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return symmetric (src, dst, inv_deg) arrays for vectorized Laplacian."""
    if len(edges) == 0:
        return np.zeros(0, np.int32), np.zeros(0, np.int32), np.ones(num_verts, np.float32)
    e = np.asarray(edges, dtype=np.int32)
    src, dst = np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]])
    deg = np.bincount(src, minlength=num_verts).astype(np.float32)
    return src, dst, np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0).astype(np.float32)


def _build_allowed_bone_mask(parents: Sequence[int], max_tree_hops: int = 2) -> np.ndarray:
    """Return (B, B) bool mask: allowed[dom, other] for topological isolation."""
    n = len(parents)
    tdist = build_bone_tree_distances(parents)
    is_trunk, limb_depth, branch_id = classify_bone_topology(parents)
    allowed = tdist <= max_tree_hops
    for d in range(n):
        for b in range(n):
            if d == b:
                allowed[d, b] = True
            elif is_trunk[d] and limb_depth[b] >= 2:
                allowed[d, b] = False
            elif branch_id[d] >= 0 and branch_id[b] >= 0 and branch_id[d] != branch_id[b]:
                allowed[d, b] = False
    return allowed


def _truncate_and_normalize(weights: np.ndarray, top_k: int = 4) -> np.ndarray:
    """Keep Top-K weights per vertex and L1-normalize rows to sum == 1.0."""
    w = np.maximum(weights, 0.0).astype(np.float32, copy=True)
    n_verts, n_bones = w.shape
    if n_bones > top_k:
        idx = np.argpartition(w, n_bones - top_k, axis=1)[:, :-top_k]
        w[np.arange(n_verts)[:, None], idx] = 0.0
    s = np.sum(w, axis=1, keepdims=True)
    zero_rows = s[:, 0] <= 1e-8
    if np.any(zero_rows):
        best = np.argmax(weights[zero_rows], axis=1)
        w[zero_rows] = 0.0
        w[np.where(zero_rows)[0], best] = 1.0
        s = np.sum(w, axis=1, keepdims=True)
    return w / s


def isolate_and_smooth_weights(
    weights: np.ndarray, edges: np.ndarray, parents: Sequence[int],
    smooth_iters: int = 12, smooth_factor: float = 0.5,
    max_tree_hops: int = 2, top_k: int = 4,
) -> np.ndarray:
    """Apply topological isolation, multi-pass Laplacian smoothing, and Top-4 norm."""
    w = _truncate_and_normalize(np.asarray(weights, dtype=np.float32), top_k=weights.shape[1])
    src, dst, inv_deg = build_vertex_adjacency(w.shape[0], edges)
    allowed = _build_allowed_bone_mask(parents, max_tree_hops=max_tree_hops)

    def _lap_step(arr: np.ndarray, factor: float) -> np.ndarray:
        if len(src) == 0 or factor <= 0.0:
            return arr
        acc = np.zeros_like(arr)
        np.add.at(acc, src, arr[dst])
        return np.where((inv_deg > 0)[:, None], (1.0 - factor) * arr + factor * (acc * inv_deg[:, None]), arr)

    for _ in range(2):
        w = _lap_step(w, 0.35)
    w = _truncate_and_normalize(w * allowed[np.argmax(w, axis=1)], top_k=w.shape[1])
    for _ in range(max(0, smooth_iters)):
        w = _lap_step(w, smooth_factor) * allowed[np.argmax(w, axis=1)]
        s = np.sum(w, axis=1, keepdims=True)
        w = np.where(s > 1e-8, w / np.maximum(s, 1e-8), w)
    return _truncate_and_normalize(w * allowed[np.argmax(w, axis=1)], top_k=top_k)


def validate_skin_weights(
    weights: np.ndarray, edges: np.ndarray, parents: Sequence[int]
) -> Dict[str, float]:
    """Compute skinning quality & bleed metrics."""
    w = np.asarray(weights, dtype=np.float32)
    row_sum, nnz = np.sum(w, axis=1), np.sum(w > 1e-6, axis=1)
    unweighted, bad_sum, over4 = (
        int(np.sum(nnz == 0)), int(np.sum(np.abs(row_sum - 1.0) > 1e-3)), int(np.sum(nnz > 4)),
    )
    is_trunk, limb_depth, _ = classify_bone_topology(parents)
    trunk_v, distal_b = is_trunk[np.argmax(w, axis=1)], limb_depth >= 2
    bleed = int(np.sum(np.sum(w[trunk_v][:, distal_b], axis=1) > 1e-4)) if (
        np.any(trunk_v) and np.any(distal_b)
    ) else 0
    if len(edges) > 0:
        l1 = np.sum(np.abs(w[edges[:, 0]] - w[edges[:, 1]]), axis=1)
        l1_mean, l1_p95, l1_max = float(l1.mean()), float(np.percentile(l1, 95)), float(l1.max())
    else:
        l1_mean = l1_p95 = l1_max = 0.0
    return {
        "vertices": int(w.shape[0]), "bones": int(w.shape[1]), "unweighted": unweighted,
        "bad_sum": bad_sum, "over4": over4, "bad_weights": unweighted + bad_sum + over4,
        "distal_bleed_verts": bleed, "edge_l1_mean": round(l1_mean, 5),
        "edge_l1_p95": round(l1_p95, 5), "edge_l1_max": round(l1_max, 5),
    }


def _clean_mesh_topology(mesh, target_tris: int) -> Tuple[np.ndarray, int, bool]:
    """Weld triangle soup, repair non-manifold edges, decimate to target_tris."""
    import bmesh, bpy

    for mod in list(mesh.modifiers):
        mesh.modifiers.remove(mod)
    bm = bmesh.new()
    bm.from_mesh(mesh.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if e.is_boundary], sides=16)
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=1e-6)
    for v in [v for v in bm.verts if not v.link_faces]:
        bm.verts.remove(v)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    non_man = sum(1 for e in bm.edges if not e.is_manifold)
    bm.to_mesh(mesh.data)
    bm.free()

    used_voxel = non_man > 0
    if used_voxel:
        d = mesh.dimensions
        diag = float((d.x ** 2 + d.y ** 2 + d.z ** 2) ** 0.5)
        mod = mesh.modifiers.new("VoxelClean", "REMESH")
        mod.mode, mod.voxel_size, mod.use_smooth_shade = "VOXEL", max(diag / 220.0, 1e-4), True
        bpy.context.view_layer.objects.active = mesh
        bpy.ops.object.modifier_apply(modifier=mod.name)

    cur_tris = sum(len(p.vertices) - 2 for p in mesh.data.polygons)
    if target_tris > 0 and cur_tris > target_tris:
        dec = mesh.modifiers.new("DecimateClean", "DECIMATE")
        dec.decimate_type, dec.ratio = "COLLAPSE", max(0.05, min(1.0, target_tris / float(cur_tris)))
        bpy.context.view_layer.objects.active = mesh
        bpy.ops.object.modifier_apply(modifier=dec.name)

    bm = bmesh.new()
    bm.from_mesh(mesh.data)
    for _ in range(5):
        gt2 = [e for e in bm.edges if len(e.link_faces) > 2]
        if gt2:
            bmesh.ops.delete(bm, geom=list({min(e.link_faces, key=lambda f: f.calc_area()) for e in gt2}), context="FACES")
        bndry = [e for e in bm.edges if e.is_boundary]
        if bndry:
            bmesh.ops.holes_fill(bm, edges=bndry, sides=0)
        for v in [v for v in bm.verts if not v.link_faces]:
            bm.verts.remove(v)
        if sum(1 for e in bm.edges if not e.is_manifold) == 0:
            break
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    final_nm = sum(1 for e in bm.edges if not e.is_manifold)
    edges = np.array([[e.verts[0].index, e.verts[1].index] for e in bm.edges], dtype=np.int32)
    bm.to_mesh(mesh.data)
    bm.free()
    mesh.data.validate(clean_customdata=False)
    mesh.data.polygons.foreach_set("use_smooth", [True] * len(mesh.data.polygons))
    mesh.data.update()
    return edges, final_nm, used_voxel


def _blender_clean_and_export(args: argparse.Namespace) -> Dict[str, object]:
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.input))
    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    mesh = next((o for o in bpy.data.objects if o.type == "MESH"), None)
    if arm is None or mesh is None:
        raise RuntimeError("Input GLB must contain an ARMATURE and a MESH.")

    edges, final_nm, used_voxel = _clean_mesh_topology(mesh, args.target_tris)
    bones = list(arm.data.bones)
    name_to_idx = {b.name: i for i, b in enumerate(bones)}
    parents = [name_to_idx[b.parent.name] if b.parent else -1 for b in bones]
    mw_a = arm.matrix_world
    b_heads = np.array([tuple(mw_a @ b.head_local) for b in bones], dtype=np.float32)
    b_tails = np.array([tuple(mw_a @ b.tail_local) for b in bones], dtype=np.float32)

    mesh.vertex_groups.clear()
    bpy.ops.object.select_all(action="DESELECT")
    mesh.select_set(True); arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bone_heat_ok = True
    try:
        bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    except Exception:
        bone_heat_ok = False
        bpy.ops.object.parent_set(type="ARMATURE_NAME")

    n_verts, n_bones = len(mesh.data.vertices), len(bones)
    vg_to_b = {vg.index: name_to_idx[vg.name] for vg in mesh.vertex_groups if vg.name in name_to_idx}
    raw_w = np.zeros((n_verts, n_bones), dtype=np.float32)
    for v in mesh.data.vertices:
        for g in v.groups:
            if g.group in vg_to_b:
                raw_w[v.index, vg_to_b[g.group]] = g.weight
    verts_w = np.array([tuple(mesh.matrix_world @ v.co) for v in mesh.data.vertices], dtype=np.float32)
    missing = np.sum(raw_w, axis=1) < 1e-4
    fb_count = int(np.sum(missing))
    if fb_count > 0:
        raw_w[missing] = geodesic_capsule_fallback_weights(verts_w[missing], b_heads, b_tails)

    clean_w = isolate_and_smooth_weights(
        raw_w, edges, parents, args.smooth_iters, args.smooth_factor, args.max_tree_hops, 4
    )
    mesh.vertex_groups.clear()
    vgs = [mesh.vertex_groups.new(name=b.name) for b in bones]
    for vi in range(n_verts):
        for bi in np.flatnonzero(clean_w[vi] > 1e-6):
            vgs[int(bi)].add([vi], float(clean_w[vi, bi]), "REPLACE")
    arm_mod = next((m for m in mesh.modifiers if m.type == "ARMATURE"), None) or mesh.modifiers.new("Armature", "ARMATURE")
    arm_mod.object, arm_mod.use_deform_preserve_volume = arm, bool(args.preserve_volume)
    mesh.data.materials.clear()
    for img in list(bpy.data.images):
        bpy.data.images.remove(img)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True); mesh.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_path), export_format="GLB", use_selection=True, export_texcoords=False,
        export_normals=True, export_materials="NONE", export_image_format="NONE",
        export_skins=True, export_all_influences=False, export_animations=False,
    )
    metrics = validate_skin_weights(clean_w, edges, parents)
    metrics.update({
        "tris": int(sum(len(p.vertices) - 2 for p in mesh.data.polygons)),
        "non_manifold_edges": int(final_nm), "used_voxel_fallback": bool(used_voxel),
        "bone_heat_ok": bool(bone_heat_ok), "fallback_verts": fb_count,
        "output_glb_bytes": int(out_path.stat().st_size),
        "output_glb_mb": round(out_path.stat().st_size / (1024.0 * 1024.0), 3),
    })
    return metrics


def _apply_world_stress_pose(arm, pose_id: int) -> None:
    """Apply world-space stress poses (1=Gallop, 2=Neck Turn + Front Leg Lift)."""
    from math import radians
    from mathutils import Euler

    for pb in arm.pose.bones:
        pb.rotation_mode, pb.rotation_quaternion = "QUATERNION", (1.0, 0.0, 0.0, 0.0)
    pose = [
        ("bone_1", (0, 6, 0)), ("bone_2", (0, 8, 0)), ("bone_3", (0, 6, 0)), ("bone_4", (0, 22, 0)),
        ("bone_5", (0, 12, 0)), ("bone_17", (0, 38, 0)), ("bone_18", (0, 20, 0)), ("bone_12", (0, -34, 0)),
        ("bone_13", (0, -18, 0)), ("bone_14", (0, 28, 0)), ("bone_7", (0, 24, 0)), ("bone_8", (0, 26, 0)),
        ("bone_9", (0, 32, 0)), ("bone_25", (0, 36, 0)), ("bone_26", (0, -14, 0)), ("bone_27", (0, 20, 0)),
        ("bone_20", (0, -28, 0)), ("bone_21", (0, 30, 0)), ("bone_22", (0, -16, 0)),
    ] if pose_id == 1 else [
        ("bone_3", (0, -4, -10)), ("bone_4", (0, -10, -32)), ("bone_5", (0, 8, -28)), ("bone_17", (0, 24, -10)),
        ("bone_18", (0, 16, -6)), ("bone_12", (0, -42, 0)), ("bone_13", (0, -45, 0)), ("bone_14", (0, 95, 0)),
        ("bone_15", (0, 20, 0)),
    ]
    for bname, (rx, ry, rz) in pose:
        pb = arm.pose.bones.get(bname)
        if pb is not None:
            wmat = Euler((radians(rx), radians(ry), radians(rz)), "XYZ").to_matrix()
            bmat = pb.bone.matrix_local.to_3x3()
            pb.rotation_quaternion = (bmat.inverted() @ wmat @ bmat).to_quaternion()


def _render_compare_sheet(raw_glb: Path, clean_glb: Path, out_png: Path) -> None:
    """Render 1280x960 2x2 Clay Before/After sheet natively in Blender."""
    import bpy
    from mathutils import Vector

    panels = [
        (raw_glb, 1, "Stress-Pose 1: Galope (UniRig Cru)", False),
        (clean_glb, 1, "Stress-Pose 1: Galope (UniRig + Skin Cleaner)", True),
        (raw_glb, 2, "Stress-Pose 2: Pescoco + Perna (UniRig Cru)", False),
        (clean_glb, 2, "Stress-Pose 2: Pescoco + Perna (UniRig + Skin Cleaner)", True),
    ]
    tmp_dir = out_png.parent / ".tmp_compare_panels"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    rendered: List[Path] = []
    for idx, (glb_path, pose_id, label, is_clean) in enumerate(panels):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(glb_path))
        arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
        mesh = next(o for o in bpy.data.objects if o.type == "MESH")
        arm_mod = next((m for m in mesh.modifiers if m.type == "ARMATURE"), None)
        if arm_mod is not None:
            arm_mod.use_deform_preserve_volume = is_clean
        _apply_world_stress_pose(arm, pose_id)

        mat = bpy.data.materials.new("ClayMat")
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value, bsdf.inputs["Roughness"].default_value = (0.78, 0.77, 0.74, 1.0), 0.58
        mesh.data.materials.clear()
        mesh.data.materials.append(mat)
        sc = bpy.context.scene
        sc.render.engine, sc.render.resolution_percentage = "BLENDER_EEVEE", 100
        sc.render.resolution_x, sc.render.resolution_y, sc.render.use_stamp = 640, 480, True
        for a in ("date", "time", "render_time", "frame", "camera", "scene", "filename", "marker", "sequencer_strip"):
            if hasattr(sc.render, f"use_stamp_{a}"):
                setattr(sc.render, f"use_stamp_{a}", False)
        sc.render.use_stamp_note, sc.render.stamp_note_text, sc.render.stamp_font_size = True, label, 16
        sc.render.stamp_background, sc.render.stamp_foreground = (0.08, 0.09, 0.11, 0.92), (0.95, 0.97, 1.0, 1.0)
        sc.world = bpy.data.worlds.new("Studio")
        bg = sc.world.node_tree.nodes.get("Background")
        bg.inputs[0].default_value, bg.inputs[1].default_value = (0.14, 0.16, 0.19, 1.0), 0.8
        for name, loc, energy, size in [("Key", (2.2, -3.2, 2.8), 180.0, 2.5),
                                        ("Fill", (-2.5, -2.5, 1.4), 65.0, 3.0), ("Rim", (-1.5, 3.0, 2.4), 110.0, 2.0)]:
            ld = bpy.data.lights.new(name, "AREA"); ld.energy, ld.size = energy, size
            lo = bpy.data.objects.new(name, ld)
            lo.location, lo.rotation_euler = loc, (Vector((0, 0, 0)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
            sc.collection.objects.link(lo)
        cd = bpy.data.cameras.new("Cam"); cd.lens = 50.0
        co = bpy.data.objects.new("Cam", cd)
        co.location, co.rotation_euler = (0.55, -3.55, 0.18), (Vector((0.02, 0.0, -0.05)) - Vector((0.55, -3.55, 0.18))).to_track_quat("-Z", "Y").to_euler()
        sc.collection.objects.link(co); sc.camera = co
        p_out = tmp_dir / f"panel_{idx}.png"
        sc.render.filepath = str(p_out)
        bpy.ops.render.render(write_still=True)
        rendered.append(p_out)

    sheet_arr = np.zeros((960, 1280, 4), dtype=np.float32)
    for (y0, x0), p_path in zip([(480, 0), (480, 640), (0, 0), (0, 640)], rendered):
        im = bpy.data.images.load(str(p_path))
        buf = np.empty(640 * 480 * 4, dtype=np.float32); im.pixels.foreach_get(buf)
        sheet_arr[y0 : y0 + 480, x0 : x0 + 640, :] = buf.reshape((480, 640, 4))
        bpy.data.images.remove(im); p_path.unlink(missing_ok=True)
    tmp_dir.rmdir(); out_png.parent.mkdir(parents=True, exist_ok=True)
    out_img = bpy.data.images.new("CompareSheet", width=1280, height=960, alpha=False)
    out_img.pixels.foreach_set(sheet_arr.ravel())
    out_img.filepath_raw, out_img.file_format = str(out_png), "PNG"
    out_img.save(); bpy.data.images.remove(out_img)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Species-agnostic UniRig skinning cleaner.")
    for f, kw in [
        ("--input", {"required": True}), ("--output", {"required": True}),
        ("--target-tris", {"type": int, "default": 24000}),
        ("--smooth-iters", {"type": int, "default": 12}),
        ("--smooth-factor", {"type": float, "default": 0.5}),
        ("--max-tree-hops", {"type": int, "default": 2}),
        ("--preserve-volume", {"action": "store_true", "default": True}),
        ("--compare-out", {"default": ""}), ("--stats-out", {"default": ""}),
    ]:
        ap.add_argument(f, **kw)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    args = parse_args(argv)
    metrics = _blender_clean_and_export(args)
    if args.compare_out:
        _render_compare_sheet(Path(args.input), Path(args.output), Path(args.compare_out))
    if args.stats_out:
        Path(args.stats_out).write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
