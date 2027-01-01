"""Species-agnostic automatic skinning cleaner for UniRig (MIT) GLB assets (R2).

Welds unwelded triangle-soup meshes with ZERO destructive Voxel Remesh, repairs
local non-manifold edges, decimates to ~30k tris while transferring 80k sculpted
normals (DataTransfer CUSTOM_NORMAL), recomputes weights on the original UniRig
skeleton via Blender Automatic Bone-Heat (with deterministic capsule fallback),
applies cliff-free topological isolation + multi-pass Laplacian smoothing + Top-4
normalization, writes plumb.fauna_asset.v1 COLOR_0 soft-tissue masks, enables
Dual Quaternion + CorrectiveSmooth, and exports a compact Zero-PNG GLB.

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
    if num_verts <= 0 or len(edges) == 0:
        return np.zeros(0, np.int32), np.zeros(0, np.int32), np.ones(max(0, num_verts), np.float32)
    e = np.asarray(edges, dtype=np.int32)
    valid = (e[:, 0] >= 0) & (e[:, 0] < num_verts) & (e[:, 1] >= 0) & (e[:, 1] < num_verts)
    e = e[valid]
    if len(e) == 0:
        return np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(num_verts, np.float32)
    src, dst = np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]])
    deg = np.bincount(src, minlength=num_verts).astype(np.float32)
    return src, dst, np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0).astype(np.float32)


def _laplacian_smooth(
    arr: np.ndarray, src: np.ndarray, dst: np.ndarray, inv_deg: np.ndarray,
    iters: int, factor: float,
) -> np.ndarray:
    out = arr.copy()
    if len(src) == 0 or factor <= 0.0 or iters <= 0:
        return out
    has_nb = (inv_deg > 0)[:, None] if out.ndim == 2 else (inv_deg > 0)
    scale = inv_deg[:, None] if out.ndim == 2 else inv_deg
    for _ in range(iters):
        acc = np.zeros_like(out)
        np.add.at(acc, src, out[dst])
        out = np.where(has_nb, (1.0 - factor) * out + factor * (acc * scale), out)
    return out


def _build_allowed_bone_mask(parents: Sequence[int], max_tree_hops: int = 3) -> np.ndarray:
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
    """Keep Top-K finite weights per vertex and L1-normalize rows to sum == 1.0."""
    clean_in = np.nan_to_num(np.asarray(weights, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    w = np.maximum(clean_in, 0.0)
    n_verts, n_bones = w.shape
    if n_verts == 0 or n_bones == 0:
        return w
    if n_bones > top_k:
        idx = np.argpartition(w, n_bones - top_k, axis=1)[:, :-top_k]
        w[np.arange(n_verts)[:, None], idx] = 0.0
    s = np.sum(w, axis=1, keepdims=True)
    zero_rows = s[:, 0] <= 1e-8
    if np.any(zero_rows):
        best = np.argmax(clean_in[zero_rows], axis=1)
        w[zero_rows] = 0.0
        w[np.where(zero_rows)[0], best] = 1.0
        s = np.sum(w, axis=1, keepdims=True)
    return w / s


def _redirect_distal_to_proximal(
    w: np.ndarray, parents: Sequence[int], is_trunk: np.ndarray, limb_depth: np.ndarray
) -> np.ndarray:
    """Transfer any distal limb weight on trunk verts to proximal limb root (cliff-free)."""
    out = w.copy()
    trunk_v = is_trunk[np.argmax(out, axis=1)]
    if not np.any(trunk_v):
        return out
    for b in np.flatnonzero(limb_depth >= 2):
        prox = int(b)
        while prox >= 0 and limb_depth[prox] > 1:
            prox = parents[prox]
        if prox >= 0 and limb_depth[prox] == 1:
            out[trunk_v, prox] += out[trunk_v, b]
        out[trunk_v, b] = 0.0
    return out


def isolate_and_smooth_weights(
    weights: np.ndarray, edges: np.ndarray, parents: Sequence[int],
    smooth_iters: int = 20, smooth_factor: float = 0.55,
    max_tree_hops: int = 3, top_k: int = 4,
) -> np.ndarray:
    """Cliff-free topological isolation + wide Laplacian shoulder/torso smooth + Top-4."""
    arr = np.asarray(weights, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    w = _truncate_and_normalize(arr, top_k=arr.shape[1])
    src, dst, inv_deg = build_vertex_adjacency(w.shape[0], edges)
    is_trunk, limb_depth, _ = classify_bone_topology(parents)
    allowed = _build_allowed_bone_mask(parents, max_tree_hops=max_tree_hops)

    w = _laplacian_smooth(w, src, dst, inv_deg, iters=2, factor=0.35)
    w = _redirect_distal_to_proximal(w, parents, is_trunk, limb_depth)
    w = _truncate_and_normalize(w * allowed[np.argmax(w, axis=1)], top_k=w.shape[1])

    # Wide smooth pass with shoulder-friendly proximal redirection (prevents L1=2 cliffs)
    for _ in range(max(0, smooth_iters)):
        w = _laplacian_smooth(w, src, dst, inv_deg, iters=1, factor=smooth_factor)
        w = _redirect_distal_to_proximal(w, parents, is_trunk, limb_depth)
        w = w * allowed[np.argmax(w, axis=1)]
        s = np.sum(w, axis=1, keepdims=True)
        w = np.where(s > 1e-8, w / np.maximum(s, 1e-8), w)

    # Extra junction-band falloff smoothing at neck/chest/scapula (eliminates inner pinch)
    junc_cols = np.flatnonzero(is_trunk | (limb_depth == 1))
    if len(junc_cols) > 0:
        junc_v = (np.sum(w[:, is_trunk], axis=1) > 0.05) & (np.sum(w[:, limb_depth == 1], axis=1) > 0.05)
        if np.any(junc_v):
            w_j = _laplacian_smooth(w, src, dst, inv_deg, iters=10, factor=0.5)
            w[junc_v] = w_j[junc_v] * allowed[np.argmax(w_j[junc_v], axis=1)]

    w = _redirect_distal_to_proximal(w, parents, is_trunk, limb_depth)
    return _truncate_and_normalize(w * allowed[np.argmax(w, axis=1)], top_k=top_k)


def validate_skin_weights(
    weights: np.ndarray, edges: np.ndarray, parents: Sequence[int]
) -> Dict[str, float]:
    """Compute skinning quality & bleed metrics."""
    w = np.asarray(weights, dtype=np.float32)
    n_verts, n_bones = (w.shape[0], w.shape[1]) if w.ndim == 2 else (0, 0)
    if n_verts == 0 or n_bones == 0:
        return {
            "vertices": int(n_verts), "bones": int(n_bones), "unweighted": 0, "bad_sum": 0,
            "over4": 0, "bad_weights": 0, "distal_bleed_verts": 0,
            "edge_l1_mean": 0.0, "edge_l1_p95": 0.0, "edge_l1_max": 0.0,
        }
    row_sum, nnz = np.sum(w, axis=1), np.sum(np.isfinite(w) & (w > 1e-6), axis=1)
    unweighted = int(np.sum(nnz == 0))
    bad_sum = int(np.sum((~np.all(np.isfinite(w), axis=1)) | (~np.isfinite(row_sum)) | (np.abs(row_sum - 1.0) > 1e-3)))
    over4 = int(np.sum(nnz > 4))
    is_trunk, limb_depth, _ = classify_bone_topology(parents)
    w_fin = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
    trunk_v, distal_b = is_trunk[np.argmax(w_fin, axis=1)], limb_depth >= 2
    bleed = int(np.sum(np.sum(w_fin[trunk_v][:, distal_b], axis=1) > 1e-4)) if (np.any(trunk_v) and np.any(distal_b)) else 0
    e = np.asarray(edges, dtype=np.int32) if len(edges) > 0 else np.zeros((0, 2), np.int32)
    if len(e) > 0:
        e = e[(e[:, 0] >= 0) & (e[:, 0] < n_verts) & (e[:, 1] >= 0) & (e[:, 1] < n_verts)]
    if len(e) > 0:
        l1 = np.sum(np.abs(w_fin[e[:, 0]] - w_fin[e[:, 1]]), axis=1)
        l1_mean, l1_p95, l1_max = float(l1.mean()), float(np.percentile(l1, 95)), float(l1.max())
    else:
        l1_mean = l1_p95 = l1_max = 0.0
    return {
        "vertices": int(n_verts), "bones": int(n_bones), "unweighted": unweighted,
        "bad_sum": bad_sum, "over4": over4, "bad_weights": unweighted + bad_sum + over4,
        "distal_bleed_verts": bleed, "edge_l1_mean": round(l1_mean, 5),
        "edge_l1_p95": round(l1_p95, 5), "edge_l1_max": round(l1_max, 5),
    }


def _repair_bmesh_local(mesh) -> int:
    """Weld triangle soup and repair local non-manifold edges (ZERO Voxel Remesh)."""
    import bmesh

    bm = bmesh.new(); bm.from_mesh(mesh.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    for _ in range(6):
        gt2 = [e for e in bm.edges if len(e.link_faces) > 2]
        if gt2:
            bmesh.ops.delete(bm, geom=list({min(e.link_faces, key=lambda f: f.calc_area()) for e in gt2}), context="FACES")
        bndry = [e for e in bm.edges if e.is_boundary]
        if bndry:
            filled = bmesh.ops.holes_fill(bm, edges=bndry, sides=0).get("faces", [])
            if filled:
                bmesh.ops.recalc_face_normals(bm, faces=filled)
        for v in [v for v in bm.verts if not v.link_faces]:
            bm.verts.remove(v)
        if sum(1 for e in bm.edges if not e.is_manifold) == 0:
            break
    nm = sum(1 for e in bm.edges if not e.is_manifold)
    bm.to_mesh(mesh.data); bm.free()
    mesh.data.validate(clean_customdata=False)
    mesh.data.polygons.foreach_set("use_smooth", [True] * len(mesh.data.polygons))
    mesh.data.update()
    return nm


def _clean_mesh_preserve_sculpt(mesh, target_tris: int) -> Tuple[np.ndarray, int]:
    """Weld 80k soup -> local repair -> Decimate to ~30k -> DataTransfer 80k normals."""
    import bmesh, bpy

    for mod in list(mesh.modifiers):
        mesh.modifiers.remove(mod)
    _repair_bmesh_local(mesh)
    hi_data = mesh.data.copy()
    hi_obj = bpy.data.objects.new("SculptNormalRef", hi_data)
    bpy.context.scene.collection.objects.link(hi_obj)
    hi_obj.matrix_world = mesh.matrix_world.copy()
    cur_tris = sum(len(p.vertices) - 2 for p in mesh.data.polygons)
    if target_tris > 0 and cur_tris > target_tris:
        dec = mesh.modifiers.new("DecimateSculpt", "DECIMATE")
        dec.decimate_type, dec.ratio = "COLLAPSE", max(0.05, min(1.0, target_tris / float(cur_tris)))
        bpy.context.view_layer.objects.active = mesh
        bpy.ops.object.modifier_apply(modifier=dec.name)
    final_nm = _repair_bmesh_local(mesh)
    dt = mesh.modifiers.new("TransferSculptNormals", "DATA_TRANSFER")
    dt.object, dt.use_loop_data, dt.data_types_loops, dt.loop_mapping = hi_obj, True, {"CUSTOM_NORMAL"}, "POLYINTERP_NEAREST"
    bpy.context.view_layer.objects.active = mesh
    bpy.ops.object.modifier_apply(modifier=dt.name)
    bpy.data.objects.remove(hi_obj, do_unlink=True); bpy.data.meshes.remove(hi_data)
    bm = bmesh.new(); bm.from_mesh(mesh.data)
    edges = np.array([[e.verts[0].index, e.verts[1].index] for e in bm.edges], dtype=np.int32)
    bm.free()
    return edges, final_nm


def _blender_clean_and_export(args: argparse.Namespace) -> Dict[str, object]:
    import bpy
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    from unirig_canonical_map import (
        build_plumb_rig_contract, build_uv0_and_breathe_shapekey, compute_soft_tissue_color0,
        map_quadruped_canonical_bones, normalize_blender_asset_pose, parse_mat_pipe_physical,
    )

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.input))
    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    mesh = next((o for o in bpy.data.objects if o.type == "MESH"), None)
    if arm is None or mesh is None:
        raise RuntimeError("Input GLB must contain an ARMATURE and a MESH.")
    edges, final_nm = _clean_mesh_preserve_sculpt(mesh, args.target_tris)
    bones = list(arm.data.bones)
    name_to_idx = {b.name: i for i, b in enumerate(bones)}
    parents = [name_to_idx[b.parent.name] if b.parent else -1 for b in bones]
    mw_a = arm.matrix_world
    b_heads = np.array([tuple(mw_a @ b.head_local) for b in bones], dtype=np.float32)
    b_tails = np.array([tuple(mw_a @ b.tail_local) for b in bones], dtype=np.float32)
    canon_names, fwd_xy = map_quadruped_canonical_bones(parents, b_heads, b_tails)
    min_z_m, x_asym_m = normalize_blender_asset_pose(arm, mesh, fwd_xy)
    for b, cname in zip(list(arm.data.bones), canon_names):
        b.name = cname
    bones = list(arm.data.bones)
    name_to_idx = {b.name: i for i, b in enumerate(bones)}
    b_heads = np.array([tuple(arm.matrix_world @ b.head_local) for b in bones], dtype=np.float32)
    b_tails = np.array([tuple(arm.matrix_world @ b.tail_local) for b in bones], dtype=np.float32)
    mesh.vertex_groups.clear()
    bpy.ops.object.select_all(action="DESELECT")
    mesh.select_set(True); arm.select_set(True); bpy.context.view_layer.objects.active = arm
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
    v_nrms = np.array([tuple(v.normal) for v in mesh.data.vertices], dtype=np.float32)
    col0 = compute_soft_tissue_color0(clean_w, v_nrms, edges, parents)
    for attr in list(mesh.data.color_attributes):
        mesh.data.color_attributes.remove(attr)
    ca = mesh.data.color_attributes.new(name="COLOR_0", type="FLOAT_COLOR", domain="POINT")
    ca.data.foreach_set("color", col0.ravel())
    build_uv0_and_breathe_shapekey(mesh, clean_w, canon_names)
    arm["plumb_rig_contract"] = build_plumb_rig_contract(canon_names)
    mesh.data.materials.clear()
    for img in list(bpy.data.images):
        bpy.data.images.remove(img)
    mat_pipe_p = Path(args.mat_pipe) if args.mat_pipe else None
    mat = bpy.data.materials.new(mat_pipe_p.stem if mat_pipe_p else "ungulado_cavalo_completo")
    mat["bob_material_physical"] = parse_mat_pipe_physical(mat_pipe_p)
    mesh.data.materials.append(mat)
    arm_mod = next((m for m in mesh.modifiers if m.type == "ARMATURE"), None) or mesh.modifiers.new("Armature", "ARMATURE")
    arm_mod.object, arm_mod.use_deform_preserve_volume = arm, bool(args.preserve_volume)
    cs = mesh.modifiers.new("CorrectiveSmooth", "CORRECTIVE_SMOOTH")
    cs.smooth_type, cs.rest_source, cs.factor, cs.iterations = "LENGTH_WEIGHTED", "BIND", 0.65, 12
    bpy.context.view_layer.objects.active = mesh
    bpy.ops.object.correctivesmooth_bind(modifier=cs.name)
    out_path = Path(args.output); out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True); mesh.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_path), export_format="GLB", use_selection=True, export_texcoords=True,
        export_normals=True, export_attributes=True, export_extras=True, export_morph=True,
        export_materials="EXPORT", export_image_format="NONE", export_skins=True,
        export_all_influences=False, export_animations=False,
    )
    metrics = validate_skin_weights(clean_w, edges, parents)
    metrics.update({
        "tris": int(sum(len(p.vertices) - 2 for p in mesh.data.polygons)),
        "non_manifold_edges": int(final_nm), "used_voxel_remesh": False,
        "bone_heat_ok": bool(bone_heat_ok), "fallback_verts": fb_count,
        "canonical_bones": len(canon_names), "min_y_m": round(min_z_m, 5),
        "x_symmetry_offset_m": round(x_asym_m, 5), "color_0_present": True,
        "output_glb_bytes": int(out_path.stat().st_size),
        "output_glb_mb": round(out_path.stat().st_size / (1024.0 * 1024.0), 3),
    })
    return metrics


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Species-agnostic UniRig skinning cleaner (R2).")
    for f, kw in [
        ("--input", {"required": True}), ("--output", {"required": True}), ("--target-tris", {"type": int, "default": 30000}),
        ("--smooth-iters", {"type": int, "default": 20}), ("--smooth-factor", {"type": float, "default": 0.55}),
        ("--max-tree-hops", {"type": int, "default": 3}), ("--preserve-volume", {"action": "store_true", "default": True}),
        ("--mat-pipe", {"default": ""}), ("--compare-out", {"default": ""}), ("--macros-out", {"default": ""}), ("--stats-out", {"default": ""}),
    ]:
        ap.add_argument(f, **kw)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    args = parse_args(argv)
    metrics = _blender_clean_and_export(args)
    if args.compare_out or args.macros_out:
        here = str(Path(__file__).resolve().parent)
        if here not in sys.path:
            sys.path.insert(0, here)
        from unirig_skin_compare import render_compare_sheet, render_macro_sheet
        if args.compare_out:
            render_compare_sheet(Path(args.input), Path(args.output), Path(args.compare_out))
        if args.macros_out:
            render_macro_sheet(Path(args.output), Path(args.macros_out))
    if args.stats_out:
        sp = Path(args.stats_out); sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
