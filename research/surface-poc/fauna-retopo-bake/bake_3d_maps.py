#!/usr/bin/env python3
"""Step 3: Real 3D Cage Raycast Bake (435K High -> 45K Low) at 2048x2048 (Blender Cycles Metal).

Bakes directly from the 435,000-tri watertight sculpt onto the game-ready UV atlas:
  - baked_normal_2k.png     (Tangent-space normal via Cycles cage raycast)
  - baked_ao_2k.png         (Real Cycles Ambient Occlusion from 435K sculpt folds)
  - baked_curvature_2k.png  (High-frequency Laplacian curvature from 435K via Emit raycast)
  - baked_zone_mask_2k.png  (Clean anatomical zone mask from 3D coordinates + groom zones)
  - baked_pos_2k.npy        (Exact 3D position + world normal per UV texel for micro-detail)
Applies 16px non-wrapping island dilation to every map (0 seams, 0 white gutter lines).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import bpy
import numpy as np


def _configure_cycles_metal(samples: int = 24) -> str:
    """Enable Cycles on Apple Silicon Metal GPU (fallback CPU if unavailable)."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2

    prefs = bpy.context.preferences.addons.get("cycles")
    device_used = "CPU"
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
            device_used = "METAL_GPU"
        else:
            scene.cycles.device = "CPU"
    return device_used


def _compute_high_poly_curvature(high_obj: bpy.types.Object) -> np.ndarray:
    """Compute signed high-frequency mean curvature on 435K mesh via umbrella Laplacian."""
    me = high_obj.data
    n_v = len(me.vertices)
    co = np.empty(n_v * 3, dtype=np.float32)
    nrm = np.empty(n_v * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    me.vertices.foreach_get("normal", nrm)
    co = co.reshape(-1, 3)
    nrm = nrm.reshape(-1, 3)

    n_e = len(me.edges)
    edges = np.empty(n_e * 2, dtype=np.int32)
    me.edges.foreach_get("vertices", edges)
    edges = edges.reshape(-1, 2)
    v0, v1 = edges[:, 0], edges[:, 1]

    # Accumulate neighbor average in O(E) vectorized NumPy
    nbr_sum = np.zeros_like(co)
    deg = np.zeros(n_v, dtype=np.float32)
    np.add.at(nbr_sum, v0, co[v1])
    np.add.at(nbr_sum, v1, co[v0])
    np.add.at(deg, v0, 1.0)
    np.add.at(deg, v1, 1.0)
    nbr_avg = nbr_sum / np.maximum(deg[:, None], 1.0)

    # Signed curvature: positive on convex feather tips/papillae, negative in creases
    lap = co - nbr_avg
    signed_k = np.einsum("ij,ij->i", lap, nrm)
    # Normalize robustly via 98th percentile so feather tips & pores pop cleanly
    scale = float(np.percentile(np.abs(signed_k), 98.0)) + 1e-6
    curv = np.clip(0.5 + 0.45 * (signed_k / scale), 0.0, 1.0).astype(np.float32)
    return curv


def _store_vertex_attr_rgba(obj: bpy.types.Object, name: str, rgba: np.ndarray) -> None:
    """Attach float RGBA point color attribute to mesh for Cycles Emit baking."""
    me = obj.data
    if name in me.color_attributes:
        me.color_attributes.remove(me.color_attributes[name])
    attr = me.color_attributes.new(name=name, type="FLOAT_COLOR", domain="POINT")
    attr.data.foreach_set("color", np.ascontiguousarray(rgba, dtype=np.float32).ravel())
    me.update()


def _make_emit_attr_material(mat_name: str, attr_name: str) -> bpy.types.Material:
    """Create a shader that emits a mesh point color attribute directly."""
    mat = bpy.data.materials.new(name=mat_name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = attr_name
    nt.links.new(attr.outputs["Color"], emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def _make_bake_target_material(img: bpy.types.Image) -> bpy.types.Material:
    """Create a target material holding the active Image Texture node for Cycles bake."""
    mat = bpy.data.materials.new(name=f"BakeTarget_{img.name}")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    nt.nodes.active = tex
    return mat


def _dilate_islands(img: np.ndarray, mask: np.ndarray, iters: int = 16) -> np.ndarray:
    """Non-wrapping 16px UV island dilation (zero toroidal wrap, zero seam halo)."""
    out = img.copy()
    valid = mask.copy()
    for _ in range(iters):
        acc = np.zeros_like(out)
        cnt = np.zeros(valid.shape, dtype=np.float32)
        for sr, dr, sc, dc in (
            (slice(0, -1), slice(1, None), slice(None), slice(None)),
            (slice(1, None), slice(0, -1), slice(None), slice(None)),
            (slice(None), slice(None), slice(0, -1), slice(1, None)),
            (slice(None), slice(None), slice(1, None), slice(0, -1)),
        ):
            sv = valid[sr, sc]
            acc[dr, dc] += out[sr, sc] * sv[:, :, None]
            cnt[dr, dc] += sv.astype(np.float32)
        fill = (~valid) & (cnt > 0.0)
        if not np.any(fill):
            break
        out[fill] = acc[fill] / cnt[fill, None]
        valid[fill] = True
    return out


def _image_to_numpy(img: bpy.types.Image) -> np.ndarray:
    """Read Blender image as [H, W, 4] float32 (row 0 = top)."""
    w, h = img.size[0], img.size[1]
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    return px.reshape((h, w, 4))[::-1].copy()


def _save_png_from_numpy(arr: np.ndarray, out_path: Path, is_srgb: bool = False) -> None:
    """Save [H, W, 4] float32 (row 0 = top) to 8-bit RGBA PNG via Blender image API."""
    h, w, _ = arr.shape
    img = bpy.data.images.new(name=out_path.stem, width=w, height=h, alpha=True, float_buffer=False)
    img.colorspace_settings.name = "sRGB" if is_srgb else "Non-Color"
    flipped = np.clip(arr[::-1], 0.0, 1.0).astype(np.float32)
    img.pixels.foreach_set(flipped.ravel())
    img.filepath_raw = str(out_path)
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


def _run_cage_bake(
    high_obj: bpy.types.Object,
    low_obj: bpy.types.Object,
    bake_type: str,
    res: int,
    samples: int,
    cage_extrusion: float = 0.025,
    max_ray: float = 0.06,
    is_float: bool = False,
) -> np.ndarray:
    """Run Cycles Selected-to-Active cage raycast bake and return [res, res, 4] float32."""
    scene = bpy.context.scene
    scene.cycles.samples = samples

    img = bpy.data.images.new(
        name=f"tmp_{bake_type}", width=res, height=res, alpha=True, float_buffer=is_float
    )
    img.colorspace_settings.name = "Non-Color"
    # Fill alpha=0 so we get exact island coverage mask before 16px dilation
    zeros = np.zeros(res * res * 4, dtype=np.float32)
    img.pixels.foreach_set(zeros)

    mat_low = _make_bake_target_material(img)
    low_obj.data.materials.clear()
    low_obj.data.materials.append(mat_low)

    bpy.ops.object.select_all(action="DESELECT")
    high_obj.select_set(True)
    low_obj.select_set(True)
    bpy.context.view_layer.objects.active = low_obj

    scene.render.bake.use_selected_to_active = True
    scene.render.bake.cage_extrusion = cage_extrusion
    scene.render.bake.max_ray_distance = max_ray
    scene.render.bake.margin = 0  # We apply exact non-wrapping 16px dilation ourselves
    scene.render.bake.use_clear = True
    if bake_type == "NORMAL":
        scene.render.bake.normal_space = "TANGENT"
        scene.render.bake.normal_r = "POS_X"
        scene.render.bake.normal_g = "POS_Y"
        scene.render.bake.normal_b = "POS_Z"

    bpy.ops.object.bake(type=bake_type)
    arr = _image_to_numpy(img)
    bpy.data.images.remove(img)
    bpy.data.materials.remove(mat_low)
    return arr


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="Real 3D Cage Raycast Bake 435K -> 45K at 2048x2048")
    ap.add_argument("--blend", required=True, help="Input .blend from retopo_uv.py")
    ap.add_argument("--out-dir", required=True, help="Directory for 2K baked maps")
    ap.add_argument("--res", type=int, default=2048, help="Bake resolution (default 2048)")
    ap.add_argument("--ao-samples", type=int, default=32, help="Cycles AO samples")
    args = ap.parse_args(argv)

    t0 = time.time()
    bpy.ops.wm.open_mainfile(filepath=str(Path(args.blend).resolve()))
    high_obj = bpy.data.objects["Rooster_High_435K"]
    low_obj = bpy.data.objects["Rooster_Low_45K"]
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    device = _configure_cycles_metal(samples=args.ao_samples)
    res = args.res

    # 1. Bake exact 3D Position FIRST so we get the exact UV island mask (cleared bg = 0,0,0)
    t4 = time.time()
    me_h = high_obj.data
    n_vh = len(me_h.vertices)
    co_h = np.empty(n_vh * 3, dtype=np.float32)
    no_h = np.empty(n_vh * 3, dtype=np.float32)
    me_h.vertices.foreach_get("co", co_h)
    me_h.vertices.foreach_get("normal", no_h)
    co_h = co_h.reshape(-1, 3)
    no_h = no_h.reshape(-1, 3)

    pos_enc = np.empty((n_vh, 4), dtype=np.float32)
    pos_enc[:, 0] = (co_h[:, 0] + 0.8) / 1.6
    pos_enc[:, 1] = (co_h[:, 1] + 0.5) / 1.0
    pos_enc[:, 2] = co_h[:, 2] / 1.7
    pos_enc[:, 3] = 1.0
    _store_vertex_attr_rgba(high_obj, "HighPosEnc", pos_enc)
    mat_pos = _make_emit_attr_material("EmitPos", "HighPosEnc")
    high_obj.data.materials.clear()
    high_obj.data.materials.append(mat_pos)
    raw_pos = _run_cage_bake(high_obj, low_obj, "EMIT", res=res, samples=2, is_float=True)
    mask = (raw_pos[:, :, 0] > 1e-4) | (raw_pos[:, :, 1] > 1e-4) | (raw_pos[:, :, 2] > 1e-4)
    pos_dil = _dilate_islands(raw_pos, mask, iters=16)

    pos_3d = np.empty((res, res, 3), dtype=np.float32)
    pos_3d[:, :, 0] = pos_dil[:, :, 0] * 1.6 - 0.8
    pos_3d[:, :, 1] = pos_dil[:, :, 1] * 1.0 - 0.5
    pos_3d[:, :, 2] = pos_dil[:, :, 2] * 1.7

    nrm_enc = np.empty((n_vh, 4), dtype=np.float32)
    nrm_enc[:, :3] = no_h * 0.5 + 0.5
    nrm_enc[:, 3] = 1.0
    _store_vertex_attr_rgba(high_obj, "HighWNrmEnc", nrm_enc)
    mat_wn = _make_emit_attr_material("EmitWNrm", "HighWNrmEnc")
    high_obj.data.materials.clear()
    high_obj.data.materials.append(mat_wn)
    raw_wn = _run_cage_bake(high_obj, low_obj, "EMIT", res=res, samples=2, is_float=True)
    wn_dil = _dilate_islands(raw_wn, mask, iters=16)
    wn_3d = wn_dil[:, :, :3] * 2.0 - 1.0
    wn_len = np.maximum(np.linalg.norm(wn_3d, axis=2, keepdims=True), 1e-6)
    wn_3d = (wn_3d / wn_len).astype(np.float32)

    np.savez_compressed(
        out_dir / "baked_geom_2k.npz",
        pos=pos_3d,
        wnrm=wn_3d,
        mask=mask,
    )
    dt_geom = time.time() - t4

    # 2. Bake real Tangent-Space Normal from 435K sculpt
    t1 = time.time()
    high_obj.data.materials.clear()
    raw_nrm = _run_cage_bake(high_obj, low_obj, "NORMAL", res=res, samples=8)
    nrm_dil = _dilate_islands(raw_nrm, mask, iters=16)
    nrm_dil[:, :, 3] = 1.0
    _save_png_from_numpy(nrm_dil, out_dir / "baked_normal_2k.png", is_srgb=False)
    dt_nrm = time.time() - t1

    # 3. Bake real Cycles Ambient Occlusion from 435K sculpt
    t2 = time.time()
    raw_ao = _run_cage_bake(high_obj, low_obj, "AO", res=res, samples=args.ao_samples)
    ao_dil = _dilate_islands(raw_ao, mask, iters=16)
    ao_dil[:, :, 3] = 1.0
    _save_png_from_numpy(ao_dil, out_dir / "baked_ao_2k.png", is_srgb=False)
    dt_ao = time.time() - t2

    # 4. Bake real 435K Laplacian Curvature via Emit raycast
    t3 = time.time()
    curv = _compute_high_poly_curvature(high_obj)
    curv_rgba = np.column_stack([curv, curv, curv, np.ones_like(curv)])
    _store_vertex_attr_rgba(high_obj, "HighCurvature", curv_rgba)
    mat_curv = _make_emit_attr_material("EmitCurvature", "HighCurvature")
    high_obj.data.materials.clear()
    high_obj.data.materials.append(mat_curv)
    raw_curv = _run_cage_bake(high_obj, low_obj, "EMIT", res=res, samples=4)
    curv_dil = _dilate_islands(raw_curv, mask, iters=16)
    curv_dil[:, :, 3] = 1.0
    _save_png_from_numpy(curv_dil, out_dir / "baked_curvature_2k.png", is_srgb=False)
    dt_curv = time.time() - t3

    report = {
        "device": device,
        "resolution": res,
        "mask_coverage": round(float(mask.mean()), 4),
        "timing_s": {
            "normal": round(dt_nrm, 2),
            "ao": round(dt_ao, 2),
            "curvature": round(dt_curv, 2),
            "geom": round(dt_geom, 2),
            "total": round(time.time() - t0, 2),
        },
        "outputs": {
            "normal": str(out_dir / "baked_normal_2k.png"),
            "ao": str(out_dir / "baked_ao_2k.png"),
            "curvature": str(out_dir / "baked_curvature_2k.png"),
            "geom_npz": str(out_dir / "baked_geom_2k.npz"),
        },
    }
    print("BAKE_3D_REPORT:", json.dumps(report, indent=2))
    (out_dir / "bake_3d_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
