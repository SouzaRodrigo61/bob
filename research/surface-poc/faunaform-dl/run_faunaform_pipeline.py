"""FaunaForm-DL v1 End-to-End Pipeline: Train, Export Zero-PNG GLBs, Compile Slang & Render.

Zero hardcoded user paths: pass --source-glb, --out-dir, and --showcase-dir via CLI.
License: MIT / Apache-2.0.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import subprocess
import sys
from typing import Dict, List

import numpy as np

from chick_base_mesh import ChickMesh, build_chick_base_mesh, export_chick_zero_png_glb
from fauna_pipe import FaunaRecipe, load_all_recipes
from glb_zero_png import (
    MotherMesh,
    evaluate_clip_skin_matrices,
    export_zero_png_glb,
    load_mother_glb,
    recompute_vertex_normals,
)
from neural_models import (
    apply_shape_dna,
    build_shape_features,
    compute_region_masks,
    compute_zone_hints,
    save_weights_pack,
    train_faunaform_networks,
)

HERE = Path(__file__).resolve().parent
MAT_CATALOG_ROOT = HERE.parent / "mat_pipe"
SCENE_MAGIC = 0x46465343  # "FFSC"


def _run(cmd: List[str], cwd: Path | None = None) -> None:
    res = subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}\n{res.stdout}\n{res.stderr}")


def _write_scene_bin(
    mesh: MotherMesh,
    chick_mesh: ChickMesh,
    recipes: List[FaunaRecipe],
    zone_hints: np.ndarray,
    region_masks: np.ndarray,
    flat_weights: np.ndarray,
    skin_idle: np.ndarray,
    skin_atk: np.ndarray,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_verts = len(mesh.positions)
    n_idx = len(mesh.indices)
    n_bones = len(skin_idle)

    with out_path.open("wb") as f:
        f.write(
            struct.pack(
                "<IIIIIIIIIIII",
                SCENE_MAGIC,
                1,
                n_verts,
                n_idx,
                len(flat_weights),
                n_bones,
                len(recipes),
                len(chick_mesh.positions),
                len(chick_mesh.indices),
                0,
                0,
                0,
            )
        )
        for r in recipes:
            d = list(r.dna)
            g = list(r.psd_gains)
            tint = list(r.mat_tint)
            pilo_base = 0.42 if r.style_id == 0 else (0.18 if r.style_id == 1 else 0.08)
            f.write(
                struct.pack(
                    "<24f",
                    *d[0:4],
                    *d[4:8],
                    *d[8:12],
                    *g[0:4],
                    tint[0],
                    tint[1],
                    tint[2],
                    r.mat_scale,
                    r.mat_iridescence,
                    r.mat_rough_bias,
                    pilo_base,
                    float(r.style_id),
                )
            )
        # CanonicalVertGPU: pos_u(4f), nrm_v(4f), zone_prim(4f), region_mask(4f), joints(4u), weights(4f) = 96 bytes
        v_dtype = np.dtype(
            [
                ("pos_u", "<f4", 4),
                ("nrm_v", "<f4", 4),
                ("zone_prim", "<f4", 4),
                ("region_mask", "<f4", 4),
                ("joints", "<u4", 4),
                ("weights", "<f4", 4),
            ]
        )
        v_arr = np.zeros(n_verts, dtype=v_dtype)
        v_arr["pos_u"][:, :3] = mesh.positions
        v_arr["pos_u"][:, 3] = mesh.uvs[:, 0]
        v_arr["nrm_v"][:, :3] = mesh.normals
        v_arr["nrm_v"][:, 3] = mesh.uvs[:, 1]
        v_arr["zone_prim"][:, :3] = zone_hints
        v_arr["zone_prim"][:, 3] = mesh.prim_ids.astype(np.float32)
        v_arr["region_mask"] = region_masks
        v_arr["joints"] = mesh.joints.astype(np.uint32)
        v_arr["weights"] = mesh.weights.astype(np.float32)
        f.write(v_arr.tobytes())
        f.write(mesh.indices.astype("<u4").tobytes())
        f.write(flat_weights.astype("<f4").tobytes())
        # simd::float4x4 is column-major -> transpose row-major (48,4,4) to column-major
        f.write(skin_idle.transpose(0, 2, 1).astype("<f4").tobytes())
        f.write(skin_atk.transpose(0, 2, 1).astype("<f4").tobytes())
        # Append dedicated watertight chick_base mesh (using canon_pos in region_mask for zone shading!)
        c_arr = np.zeros(len(chick_mesh.positions), dtype=v_dtype)
        c_arr["pos_u"][:, :3] = chick_mesh.positions
        c_arr["pos_u"][:, 3] = chick_mesh.uvs[:, 0]
        c_arr["nrm_v"][:, :3] = chick_mesh.normals
        c_arr["nrm_v"][:, 3] = chick_mesh.uvs[:, 1]
        c_arr["zone_prim"][:, :3] = chick_mesh.canon_pos
        c_arr["zone_prim"][:, 3] = chick_mesh.prim_ids.astype(np.float32)
        c_arr["weights"][:, 0] = 1.0
        f.write(c_arr.tobytes())
        f.write(chick_mesh.indices.astype("<u4").tobytes())


def compile_shaders_and_host(build_dir: Path) -> Dict[str, Path]:
    """Compile Slang shaders to Metal/SPIR-V/HLSL and compile Metal host with -Wall -Wextra."""
    build_dir.mkdir(parents=True, exist_ok=True)
    neural_slang = HERE / "faunaform_neural_eval.slang"
    render_slang = HERE / "faunaform_slang_render.slang"

    neural_metal = build_dir / "faunaform_neural_eval.metal"
    render_metal = build_dir / "faunaform_slang_render.metal"
    neural_air = build_dir / "faunaform_neural_eval.air"
    render_air = build_dir / "faunaform_slang_render.air"
    neural_lib = build_dir / "faunaform_neural_eval.metallib"
    render_lib = build_dir / "faunaform_slang_render.metallib"
    temp_artifacts = [
        neural_metal,
        render_metal,
        neural_air,
        render_air,
        build_dir / "neural.spv",
        build_dir / "neural.hlsl",
        build_dir / "render.spv",
        build_dir / "render_fs.hlsl",
    ]
    try:
        # Cross-platform Slang validation: Metal + SPIR-V + HLSL
        _run(["slangc", str(neural_slang), "-target", "metal", "-entry", "cs_faunaform_neural_eval", "-stage", "compute", "-o", str(neural_metal)])
        _run(["slangc", str(neural_slang), "-target", "spirv", "-entry", "cs_faunaform_neural_eval", "-stage", "compute", "-o", str(build_dir / "neural.spv")])
        _run(["slangc", str(neural_slang), "-target", "hlsl", "-profile", "sm_6_0", "-entry", "cs_faunaform_neural_eval", "-stage", "compute", "-o", str(build_dir / "neural.hlsl")])

        _run(["slangc", str(render_slang), "-target", "metal", "-o", str(render_metal)])
        _run(["slangc", str(render_slang), "-target", "spirv", "-entry", "vs_fauna_mesh", "-stage", "vertex", "-entry", "fs_fauna_slang", "-stage", "fragment", "-o", str(build_dir / "render.spv")])
        _run(["slangc", str(render_slang), "-target", "hlsl", "-profile", "sm_6_0", "-entry", "fs_fauna_slang", "-stage", "fragment", "-o", str(build_dir / "render_fs.hlsl")])

        # Compile Metal shaders to AIR + metallib
        _run(["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(neural_metal), "-o", str(neural_air)])
        _run(["xcrun", "-sdk", "macosx", "metallib", str(neural_air), "-o", str(neural_lib)])
        _run(["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(render_metal), "-o", str(render_air)])
        _run(["xcrun", "-sdk", "macosx", "metallib", str(render_air), "-o", str(render_lib)])
    finally:
        for tmp_p in temp_artifacts:
            tmp_p.unlink(missing_ok=True)

    host_bin = build_dir / "faunaform_metal_host"
    _run(
        [
            "clang++",
            "-std=c++23",
            "-ObjC++",
            "-O2",
            "-Wall",
            "-Wextra",
            str(HERE / "faunaform_metal_host.mm"),
            "-framework",
            "Foundation",
            "-framework",
            "Metal",
            "-framework",
            "CoreGraphics",
            "-framework",
            "ImageIO",
            "-framework",
            "UniformTypeIdentifiers",
            "-o",
            str(host_bin),
        ]
    )
    return {"neural_lib": neural_lib, "render_lib": render_lib, "host_bin": host_bin}


def main() -> int:
    ap = argparse.ArgumentParser(description="FaunaForm-DL v1 Pipeline (100% .slang/.pipe, ZERO PNG)")
    ap.add_argument("--source-glb", type=Path, required=True, help="Canonical Avian LOD0 22K mother GLB")
    ap.add_argument("--out-dir", type=Path, required=True, help="Temporary build/weights/GLB output dir")
    ap.add_argument("--showcase-dir", type=Path, required=True, help="Output directory for 4 visual proof PNGs")
    ap.add_argument("--train-steps", type=int, default=260, help="AdamW training steps per MLP")
    ap.add_argument("--skip-render", action="store_true", help="Skip Metal compilation and rendering")
    args = ap.parse_args()

    recipes = load_all_recipes(HERE / "recipes", MAT_CATALOG_ROOT)
    if len(recipes) < 3:
        raise RuntimeError("Expected 3 recipes (rooster, hen, chick) in recipes/")

    mesh = load_mother_glb(args.source_glb)
    chick_mesh = build_chick_base_mesh(scale=1.0)
    zone_hints = compute_zone_hints(mesh.positions, mesh.prim_ids)
    region_masks = compute_region_masks(
        mesh.positions, mesh.prim_ids, mesh.joints, mesh.weights, mesh.joint_names
    )
    # Train ShapeDNA-MLP strictly on the adult family (Rooster <-> Hen <-> Juvenile) for razor-sharp faces!
    adult_dnas = [np.array(r.dna, dtype=np.float32) for r in recipes if r.template != "avian_chick_base"]

    shape_net, psd_net, train_stats = train_faunaform_networks(
        mesh.positions, mesh.normals, mesh.prim_ids, region_masks, adult_dnas, steps=args.train_steps
    )
    weights_path = args.out_dir / "faunaform_weights.bin"
    weights_bytes = save_weights_pack(shape_net, psd_net, weights_path)

    # Export ZERO-PNG GLBs (dedicated chick_base + ShapeDNA adult family)
    glb_reports: Dict[str, Dict[str, object]] = {}
    attack_pose = np.array([0.96, 0.96, 0.92, 0.78, 0.85, 0.90, 0.88, 0.92, 0.85, 1.00], dtype=np.float32)
    pose_b = np.broadcast_to(attack_pose.reshape(1, 10), (len(mesh.positions), 10))
    psd_out = psd_net.forward(np.concatenate([mesh.positions, zone_hints, pose_b], axis=1))
    color0_base = np.clip(psd_out[:, 3:6], 0.0, 1.0)

    for r in recipes:
        if r.template == "avian_chick_base":
            glb_reports[r.species] = export_chick_zero_png_glb(
                chick_mesh, r, args.out_dir / f"{r.species}_zero_png.glb"
            )
            continue
        x_s = build_shape_features(mesh.positions, region_masks, np.array(r.dna, dtype=np.float32))
        s_out = shape_net.forward(x_s)
        def_pos = apply_shape_dna(mesh.positions, s_out[:, :3], r.dna[0])
        def_nrm = recompute_vertex_normals(def_pos, mesh.indices)
        c0 = np.zeros((len(mesh.positions), 4), dtype=np.uint8)
        c0[:, 0] = np.clip(color0_base[:, 0] * r.psd_gains[1] * 255.0, 0, 255).astype(np.uint8)
        c0[:, 1] = np.clip(color0_base[:, 1] * r.psd_gains[2] * 255.0, 0, 255).astype(np.uint8)
        c0[:, 2] = np.clip(color0_base[:, 2] * r.psd_gains[3] * 255.0, 0, 255).astype(np.uint8)
        c0[:, 3] = 255
        glb_reports[r.species] = export_zero_png_glb(
            mesh, def_pos, def_nrm, c0, r, args.out_dir / f"{r.species}_zero_png.glb"
        )

    gpu_metrics: Dict[str, object] = {}
    if not args.skip_render:
        skin_idle = np.broadcast_to(np.eye(4, dtype=np.float32), (len(mesh.joint_nodes), 4, 4)).copy()
        skin_atk = evaluate_clip_skin_matrices(mesh, "attack_jump_flap", 0.42)
        flat_w = np.concatenate([shape_net.flatten_f32(), psd_net.flatten_f32()], axis=0)
        scene_bin = args.out_dir / "faunaform_scene.bin"
        _write_scene_bin(mesh, chick_mesh, recipes, zone_hints, region_masks, flat_w, skin_idle, skin_atk, scene_bin)

        built = compile_shaders_and_host(args.out_dir / "build")
        gpu_metrics_path = args.out_dir / "gpu_metrics.json"
        _run(
            [
                str(built["host_bin"]),
                "--neural-lib",
                str(built["neural_lib"]),
                "--render-lib",
                str(built["render_lib"]),
                "--scene",
                str(scene_bin),
                "--out",
                str(args.showcase_dir),
                "--metrics",
                str(gpu_metrics_path),
            ]
        )
        gpu_metrics = json.loads(gpu_metrics_path.read_text(encoding="utf-8"))

    summary = {
        "source_glb_mb": round(args.source_glb.stat().st_size / (1024.0 * 1024.0), 3),
        "weights_pack_kb": round(weights_bytes / 1024.0, 2),
        "recipes_bytes": {r.species: r.recipe_bytes for r in recipes},
        "training": train_stats,
        "zero_png_glbs": glb_reports,
        "gpu": gpu_metrics,
    }
    (args.out_dir / "pipeline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
