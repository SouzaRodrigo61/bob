"""FaunaForm-DL + Plumb Neural Groom v3 — Unified 100% .slang + .pipe Pipeline (ZERO PNG).

Direct reuse of:
  - research/surface-poc/groom-core/groom_neural_train.py (3 CC0 Micro-MLPs, 45.12 KB)
  - research/surface-poc/groom-core/groom_spatial_cover.py (Poisson-Disk + k-NN scale)
  - research/surface-poc/groom-core/groom_plugin_api.py (.groom.pipe parser)
  - research/surface-poc/groom-core/groom_neural_v3.slang (imported by faunaform_unified_groom.slang)
  - research/surface-poc/faunaform-dl/faunaform_neural_eval.slang + faunaform_slang_render.slang

Zero hardcoded user paths: pass --source-glb, --out-dir, and --showcase-dir via CLI.
License: MIT / Apache-2.0.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
from typing import Dict, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
GROOM_CORE_DIR = HERE.parent / "groom-core"
MAT_CATALOG_ROOT = HERE.parent / "mat_pipe"
MAT_NEURAL_DIR = HERE.parent / "mat-neural"
for _p in (str(HERE), str(GROOM_CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from chick_base_mesh import ChickMesh, build_chick_base_mesh, export_chick_zero_png_glb
from fauna_pipe import FaunaRecipe, load_all_recipes
from glb_zero_png import (
    MotherMesh,
    evaluate_clip_skin_matrices,
    export_zero_png_glb,
    load_mother_glb,
    recompute_vertex_normals,
)
from groom_neural_train import HEADER_FLOATS, pack_header, train_and_export
from groom_plugin_api import BaseMeshData
from groom_spatial_cover import compute_knn_adaptive_scale, sample_poisson_disk_surface
from neural_models import (
    apply_shape_dna,
    build_shape_features,
    compute_region_masks,
    compute_zone_hints,
    save_weights_pack,
    train_faunaform_networks,
)
from run_faunaform_pipeline import _write_scene_bin

GROOM_UNIFIED_MAGIC = 0x55475633  # "UGV3"


def _run(cmd: List[str]) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}\n{res.stdout}\n{res.stderr}")


def compute_chick_eye_exclusion_spheres(
    chick_mesh: ChickMesh, clearance_m: float = 0.001
) -> Tuple[Tuple[float, float, float, float], Tuple[float, float, float, float]]:
    """Compute exact 3D eye sphere centers + (radius + clearance_m) from chick prim_id==3."""
    eye_pts = chick_mesh.positions[chick_mesh.prim_ids == 3]
    if len(eye_pts) < 8:
        raise ValueError("Chick mesh missing rigid 3D sphere eyes (prim_id == 3)")
    left_pts = eye_pts[eye_pts[:, 0] < 0.0]
    right_pts = eye_pts[eye_pts[:, 0] >= 0.0]

    def _fit(pts: np.ndarray) -> Tuple[float, float, float, float]:
        c = pts.mean(axis=0)
        r = float(np.linalg.norm(pts - c, axis=1).max())
        return (float(c[0]), float(c[1]), float(c[2]), r + clearance_m)

    return _fit(left_pts), _fit(right_pts)


def build_strict_hackle_mantle_anchors(
    mesh: MotherMesh, r_min: float = 0.022, max_samples: int = 420, seed: int = 29
) -> np.ndarray:
    """Build barycentric UnifiedTractAnchorGPU array strictly on hackle/mantle (0.0 outside)."""
    pos_l = [tuple(map(float, p)) for p in mesh.positions]
    nrm_l = [tuple(map(float, n)) for n in mesh.normals]
    uv_l = [tuple(map(float, u)) for u in mesh.uvs]
    cape_idx: List[int] = []

    idx_tri = mesh.indices.reshape(-1, 3)
    for tri in idx_tri:
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        if mesh.prim_ids[i0] != 0 or mesh.prim_ids[i1] != 0 or mesh.prim_ids[i2] != 0:
            continue
        p = (mesh.positions[i0] + mesh.positions[i1] + mesh.positions[i2]) / 3.0
        n = (mesh.normals[i0] + mesh.normals[i1] + mesh.normals[i2]) / 3.0
        # Strict anatomical mask: ONLY neck hackle cape & upper saddle mantle!
        # Density = 0.0 on wingbar, dark breast, 3D tail, face, comb, wattles, legs.
        if p[1] < 0.94 or p[1] > 1.24 or p[2] < -0.08 or p[2] > 0.36:
            continue
        if p[1] < 1.06 and n[2] > 0.30:
            continue
        if n[1] < -0.25:
            continue
        cape_idx.extend((i0, i1, i2))

    if not cape_idx:
        raise RuntimeError("No triangles matched strict hackle/mantle mask")

    cape_mesh = BaseMeshData(positions=pos_l, normals=nrm_l, uvs=uv_l, indices=cape_idx, part_tags=[""] * len(pos_l))
    samples = sample_poisson_disk_surface(cape_mesh, r_min=r_min, max_samples=max_samples, seed=seed)
    compute_knn_adaptive_scale(samples, k=4, overlap_factor=1.55, length_ratio=2.35, max_scale_ratio=1.55)

    # Sort back-to-front by layer (upper neck -> mid mantle -> lower cape) for clean imbrication
    samples.sort(key=lambda s: -s.pos[1])

    anchor_dtype = np.dtype(
        [
            ("tri_verts_layer", "<u4", 4),
            ("bary_bury", "<f4", 4),
            ("local_dir_arch", "<f4", 4),
            ("len_wid_flex_jit", "<f4", 4),
            ("canon_u", "<f4", 4),
            ("uv_v_meta", "<f4", 4),
        ]
    )
    arr = np.zeros(len(samples), dtype=anchor_dtype)

    for k, s in enumerate(samples):
        t0 = cape_idx[s.tri_id * 3]
        t1 = cape_idx[s.tri_id * 3 + 1]
        t2 = cape_idx[s.tri_id * 3 + 2]
        v0, v1 = mesh.positions[t0], mesh.positions[t1]
        bn = np.array(s.normal, dtype=np.float32)
        bn /= max(float(np.linalg.norm(bn)), 1e-6)
        e1 = v1 - v0
        t_vec = e1 - bn * float(np.dot(e1, bn))
        t_len = float(np.linalg.norm(t_vec))
        t_vec = (t_vec / t_len) if t_len > 1e-6 else np.array([0.0, -1.0, 0.0], dtype=np.float32)
        b_vec = np.cross(bn, t_vec)
        b_len = float(np.linalg.norm(b_vec))
        b_vec = (b_vec / b_len) if b_len > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float32)

        raw_d = np.array([s.pos[0] * 0.18, -0.84, -0.52], dtype=np.float32)
        raw_d = raw_d - bn * float(np.dot(raw_d, bn))
        raw_d /= max(float(np.linalg.norm(raw_d)), 1e-6)
        loc_dir = (float(np.dot(raw_d, t_vec)), float(np.dot(raw_d, b_vec)), 0.0)

        layer = 0 if s.pos[1] > 1.14 else (1 if s.pos[1] > 1.04 else 2)
        jit = 0.96 + 0.08 * (((k * 2654435761) & 0xFF) / 255.0)
        zone_n = float(np.clip((s.pos[1] - 0.94) / 0.30, 0.0, 1.0))
        length_m = float(np.clip(s.adaptive_length * 0.72, 0.034, 0.056))
        width_m = float(np.clip(s.adaptive_width * 0.48, 0.009, 0.015))

        arr["tri_verts_layer"][k] = (t0, t1, t2, layer)
        arr["bary_bury"][k] = (s.bary[0], s.bary[1], s.bary[2], 0.004)
        arr["local_dir_arch"][k] = (loc_dir[0], loc_dir[1], loc_dir[2], 0.024)
        arr["len_wid_flex_jit"][k] = (length_m, width_m, 0.32 + 0.06 * layer, jit)
        arr["canon_u"][k] = (s.pos[0], s.pos[1], s.pos[2], s.uv[0])
        arr["uv_v_meta"][k] = (s.uv[1], zone_n, 0.02, 1.0)

    return arr


def write_groom_unified_bin(
    groom_weights_bytes: bytes,
    anchors: np.ndarray,
    eye_left: Tuple[float, float, float, float],
    eye_right: Tuple[float, float, float, float],
    chick_recipe: FaunaRecipe,
    rooster_recipe: FaunaRecipe,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_floats = len(groom_weights_bytes) // 4
    sh_cnt = chick_recipe.groom_spec.shell_count if chick_recipe.groom_spec else 20
    sh_p = chick_recipe.groom_spec.shell_params if chick_recipe.groom_spec else (0.0115, 220.0, 0.85, 0.20)
    tr_g = rooster_recipe.groom_spec.neural_gains if rooster_recipe.groom_spec else (0.85, 1.05, 1.15)

    with out_path.open("wb") as f:
        f.write(
            struct.pack(
                "<8I16f",
                GROOM_UNIFIED_MAGIC,
                1,
                n_floats,
                len(anchors),
                sh_cnt,
                0,
                0,
                0,
                *eye_left,
                *eye_right,
                sh_p[0],
                sh_p[1],
                sh_p[2],
                sh_p[3],
                tr_g[0],
                tr_g[1],
                tr_g[2],
                1.0,
            )
        )
        f.write(groom_weights_bytes)
        f.write(anchors.tobytes())


def compile_unified_shaders_and_host(build_dir: Path) -> Dict[str, Path]:
    """Compile all 3 Slang shaders (Metal 3.2 + SPIR-V 1.5 + HLSL SM 6.6) & host (-Wall -Wextra)."""
    build_dir.mkdir(parents=True, exist_ok=True)
    n_sl = HERE / "faunaform_neural_eval.slang"
    r_sl = HERE / "faunaform_slang_render.slang"
    u_sl = HERE / "faunaform_unified_groom.slang"
    inc_nn = ["-I", str(MAT_NEURAL_DIR)]
    inc_all = ["-I", str(GROOM_CORE_DIR), "-I", str(MAT_NEURAL_DIR)]

    n_mt, r_mt, u_mt = build_dir / "neural.metal", build_dir / "render.metal", build_dir / "unified.metal"
    n_ar, r_ar, u_ar = build_dir / "neural.air", build_dir / "render.air", build_dir / "unified.air"
    n_lb, r_lb, u_lb = build_dir / "neural.metallib", build_dir / "render.metallib", build_dir / "unified.metallib"

    # Cross-API Slang compilation: Metal 3.2 (metallib_3_2) + SPIR-V 1.5 + HLSL SM 6.6 (0 errors, 0 #if)
    n_entries = ["-entry", "cs_faunaform_neural_eval", "-stage", "compute", "-entry", "cs_nnet_bake_3zone", "-stage", "compute"]
    _run(["slangc", str(n_sl), *inc_nn, "-target", "metal", "-capability", "metallib_3_2", *n_entries, "-o", str(n_mt)])
    _run(["slangc", str(n_sl), *inc_nn, "-target", "spirv", "-profile", "spirv_1_5", *n_entries, "-o", str(build_dir / "neural.spv")])
    for entry in ("cs_faunaform_neural_eval", "cs_nnet_bake_3zone"):
        _run(["slangc", str(n_sl), *inc_nn, "-target", "hlsl", "-profile", "sm_6_6", "-entry", entry, "-stage", "compute", "-o", str(build_dir / f"n_{entry}.hlsl")])

    r_entries = [
        "-entry", "vs_studio_bg", "-stage", "vertex", "-entry", "fs_studio_bg", "-stage", "fragment",
        "-entry", "vs_fauna_mesh", "-stage", "vertex", "-entry", "fs_fauna_slang", "-stage", "fragment",
        "-entry", "vs_down_shell", "-stage", "vertex", "-entry", "fs_down_shell", "-stage", "fragment",
    ]
    _run(["slangc", str(r_sl), *inc_nn, "-target", "metal", "-capability", "metallib_3_2", *r_entries, "-o", str(r_mt)])
    _run(["slangc", str(r_sl), *inc_nn, "-target", "spirv", "-profile", "spirv_1_5", "-entry", "vs_fauna_mesh", "-stage", "vertex", "-entry", "fs_fauna_slang", "-stage", "fragment", "-o", str(build_dir / "render.spv")])
    _run(["slangc", str(r_sl), *inc_nn, "-target", "hlsl", "-profile", "sm_6_6", "-entry", "fs_fauna_slang", "-stage", "fragment", "-o", str(build_dir / "render.hlsl")])

    u_entries = [
        "-entry", "cs_unified_tract_groom", "-stage", "compute",
        "-entry", "vs_unified_down_shell", "-stage", "vertex", "-entry", "fs_unified_down_shell", "-stage", "fragment",
        "-entry", "vs_unified_tract", "-stage", "vertex", "-entry", "fs_unified_tract", "-stage", "fragment",
    ]
    _run(["slangc", str(u_sl), *inc_all, "-target", "metal", "-capability", "metallib_3_2", *u_entries, "-o", str(u_mt)])
    _run(["slangc", str(u_sl), *inc_all, "-target", "spirv", "-profile", "spirv_1_5", *u_entries, "-o", str(build_dir / "unified.spv")])
    for entry, stage in (("cs_unified_tract_groom", "compute"), ("fs_unified_down_shell", "fragment"), ("fs_unified_tract", "fragment")):
        _run(["slangc", str(u_sl), *inc_all, "-target", "hlsl", "-profile", "sm_6_6", "-entry", entry, "-stage", stage, "-o", str(build_dir / f"u_{entry}.hlsl")])

    for mt, ar, lb in ((n_mt, n_ar, n_lb), (r_mt, r_ar, r_lb), (u_mt, u_ar, u_lb)):
        _run(["xcrun", "-sdk", "macosx", "metal", "-std=metal3.2", "-O2", "-c", str(mt), "-o", str(ar)])
        _run(["xcrun", "-sdk", "macosx", "metallib", str(ar), "-o", str(lb)])

    host_bin = build_dir / "faunaform_unified_host"
    _run([
        "clang++", "-std=c++23", "-ObjC++", "-O2", "-Wall", "-Wextra",
        str(HERE / "faunaform_unified_host.mm"),
        "-framework", "Foundation", "-framework", "Metal",
        "-framework", "CoreGraphics", "-framework", "ImageIO",
        "-framework", "UniformTypeIdentifiers",
        "-o", str(host_bin),
    ])
    return {"neural_lib": n_lb, "render_lib": r_lb, "unified_lib": u_lb, "host_bin": host_bin}


def main() -> int:
    ap = argparse.ArgumentParser(description="FaunaForm-DL + Neural Groom v3 Unified Pipeline")
    ap.add_argument("--source-glb", type=Path, required=True, help="Canonical Avian LOD0 22K mother GLB")
    ap.add_argument("--out-dir", type=Path, required=True, help="Temp build/weights/GLB output dir")
    ap.add_argument("--showcase-dir", type=Path, required=True, help="Output directory for 4 showcase PNGs")
    ap.add_argument("--train-steps", type=int, default=260)
    ap.add_argument("--groom-steps", type=int, default=240)
    args = ap.parse_args()

    recipes = load_all_recipes(HERE / "recipes", MAT_CATALOG_ROOT)
    by_sp = {r.species: r for r in recipes}
    mesh = load_mother_glb(args.source_glb)
    chick_mesh = build_chick_base_mesh(scale=1.0)
    zone_hints = compute_zone_hints(mesh.positions, mesh.prim_ids)
    region_masks = compute_region_masks(mesh.positions, mesh.prim_ids, mesh.joints, mesh.weights, mesh.joint_names)
    adult_dnas = [np.array(r.dna, dtype=np.float32) for r in recipes if r.template != "avian_chick_base"]

    shape_net, psd_net, fauna_train = train_faunaform_networks(
        mesh.positions, mesh.normals, mesh.prim_ids, region_masks, adult_dnas, steps=args.train_steps
    )
    fauna_w_bytes = save_weights_pack(shape_net, psd_net, args.out_dir / "faunaform_weights.bin")
    groom_manifest = train_and_export(args.out_dir / "groom_weights", steps=args.groom_steps, seed=42)
    groom_w_raw = Path(groom_manifest["bin_path"]).read_bytes()
    tr_gains = by_sp["rooster"].groom_spec.neural_gains if by_sp["rooster"].groom_spec else (0.85, 1.05, 1.15)
    groom_w_bytes = struct.pack(
        f"<{HEADER_FLOATS}f",
        *pack_header(field_gain=tr_gains[0], dyn_gain=tr_gains[1], light_gain=tr_gains[2]),
    ) + groom_w_raw[HEADER_FLOATS * 4 :]

    # Export ZERO-PNG GLBs (chick 0.175 MB + adult family 1.89 MB)
    glb_reports: Dict[str, Dict[str, object]] = {}
    atk_pose = np.array([0.96, 0.96, 0.92, 0.78, 0.85, 0.90, 0.88, 0.92, 0.85, 1.00], dtype=np.float32)
    psd_out = psd_net.forward(np.concatenate([mesh.positions, zone_hints, np.broadcast_to(atk_pose, (len(mesh.positions), 10))], axis=1))
    c0_base = np.clip(psd_out[:, 3:6], 0.0, 1.0)
    for r in recipes:
        if r.template == "avian_chick_base":
            glb_reports[r.species] = export_chick_zero_png_glb(chick_mesh, r, args.out_dir / f"{r.species}_zero_png.glb")
        else:
            s_out = shape_net.forward(build_shape_features(mesh.positions, region_masks, np.array(r.dna, dtype=np.float32)))
            def_pos = apply_shape_dna(mesh.positions, s_out[:, :3], r.dna[0])
            def_nrm = recompute_vertex_normals(def_pos, mesh.indices)
            c0 = np.zeros((len(mesh.positions), 4), dtype=np.uint8)
            c0[:, 0] = np.clip(c0_base[:, 0] * r.psd_gains[1] * 255.0, 0, 255).astype(np.uint8)
            c0[:, 1] = np.clip(c0_base[:, 1] * r.psd_gains[2] * 255.0, 0, 255).astype(np.uint8)
            c0[:, 2] = np.clip(c0_base[:, 2] * r.psd_gains[3] * 255.0, 0, 255).astype(np.uint8)
            c0[:, 3] = 255
            glb_reports[r.species] = export_zero_png_glb(mesh, def_pos, def_nrm, c0, r, args.out_dir / f"{r.species}_zero_png.glb")

    skin_idle = np.broadcast_to(np.eye(4, dtype=np.float32), (len(mesh.joint_nodes), 4, 4)).copy()
    skin_atk = evaluate_clip_skin_matrices(mesh, "attack_jump_flap", 0.42)
    flat_w = np.concatenate([shape_net.flatten_f32(), psd_net.flatten_f32()], axis=0)
    scene_bin = args.out_dir / "faunaform_scene.bin"
    _write_scene_bin(mesh, chick_mesh, recipes, zone_hints, region_masks, flat_w, skin_idle, skin_atk, scene_bin)

    eye_l, eye_r = compute_chick_eye_exclusion_spheres(chick_mesh, clearance_m=0.001)
    anchors = build_strict_hackle_mantle_anchors(mesh, r_min=0.022, max_samples=420, seed=29)
    groom_bin = args.out_dir / "groom_unified.bin"
    write_groom_unified_bin(groom_w_bytes, anchors, eye_l, eye_r, by_sp["chick"], by_sp["rooster"], groom_bin)

    rooster_nn = by_sp["rooster"].mat_nnet
    if rooster_nn is None or not (rooster_nn.skin_pores_path and rooster_nn.feather_layered_path and rooster_nn.avian_podotheca_path):
        raise RuntimeError("Rooster .mat.pipe failed to resolve all 3 PR #137 .nnet weights")
    built = compile_unified_shaders_and_host(args.out_dir / "build")
    gpu_metrics_path = args.out_dir / "unified_gpu_metrics.json"
    _run([
        str(built["host_bin"]),
        "--neural-lib", str(built["neural_lib"]),
        "--render-lib", str(built["render_lib"]),
        "--unified-lib", str(built["unified_lib"]),
        "--scene", str(scene_bin),
        "--groom", str(groom_bin),
        "--nnet-skin", rooster_nn.skin_pores_path,
        "--nnet-feather", rooster_nn.feather_layered_path,
        "--nnet-podotheca", rooster_nn.avian_podotheca_path,
        "--nnet-strength", str(rooster_nn.strength),
        "--nnet-mip-fade", str(rooster_nn.mip_fade),
        "--out", str(args.showcase_dir),
        "--metrics", str(gpu_metrics_path),
    ])
    gpu_metrics = json.loads(gpu_metrics_path.read_text(encoding="utf-8"))
    nnet_kb = round(rooster_nn.total_bytes / 1024.0, 2)

    summary = {
        "weights_kb": {
            "faunaform_shapedna_psd_kb": round(fauna_w_bytes / 1024.0, 2),
            "groom_neural_v3_kb": groom_manifest["total_kb"],
            "pr137_nnet_surface_detail_kb": nnet_kb,
            "total_unified_cc0_kb": round(fauna_w_bytes / 1024.0 + float(groom_manifest["total_kb"]) + nnet_kb, 2),
        },
        "pr137_nnet_zones": {
            "strength": rooster_nn.strength,
            "mip_fade": rooster_nn.mip_fade,
            "unique_weights": list(rooster_nn.unique_weights),
            "zone_weights": rooster_nn.zone_weights,
            "total_bytes": rooster_nn.total_bytes,
        },
        "recipes_bytes": {
            r.species: {"fauna_pipe": r.recipe_bytes, "groom_pipe": r.groom_recipe_bytes}
            for r in recipes
        },
        "chick_eye_exclusion_1mm": {"left": eye_l, "right": eye_r},
        "strict_hackle_mantle_tracts": int(len(anchors)),
        "zero_png_glbs": glb_reports,
        "training_faunaform": fauna_train,
        "training_groom_v3": groom_manifest["networks"],
        "gpu_1080p_4xmsaa": gpu_metrics,
        "cross_api_slangc": "Metal 3.2 (metallib_3_2) + SPIR-V 1.5 + HLSL SM 6.6 (0 errors, 0 #if)",
    }
    (args.out_dir / "unified_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
