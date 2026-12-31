#!/usr/bin/env python3
"""Plumb Groom Core v4 — Hero Heritage Rooster Showcase & 1080p M4 Pro Benchmark CLI.

Renders all 5 Hero Rooster v4 1280x960 4x MSAA PNGs using the real 56K PR #116/117 GLB,
embedded 2K PBR Albedo/Normal/ORM textures, 86-blade iridescent tail, 10.8K SIREN silk tracts,
GPU-baked 3x2 silk atlas, physical Rayleigh/Mie field IBL, and AgX tone mapping:
  1. hero_v4_ref_vs_rooster_side.png
  2. hero_v4_34_golden_hour.png
  3. hero_v4_macro_head_neck.png
  4. hero_v4_macro_wing_saddle_tail.png
  5. hero_v4_360_front_rear.png

Zero hardcoded user paths; zero species logic in core. License: MIT / Apache-2.0.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

CORE_DIR = Path(__file__).resolve().parent
SURFACE_DIR = CORE_DIR.parent
GROOM_V3_DIR = SURFACE_DIR / "groom"
PLUGINS_DIR = CORE_DIR / "plugins"
for p in (CORE_DIR, GROOM_V3_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from feather_atlas_baker import compile_feather_atlas_shader
from groom_core_bench import HOST_BIN, compile_core_shaders, ensure_host_binary
from groom_plugin_api import pack_scene_bin, parse_groom_pipe
from plugins.avian_rooster_tracts import AvianRoosterTractsProvider
from plugins.avian_silhouette import extract_glb_pbr_textures


def _run(cmd: list[str]) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Command failed ({' '.join(cmd)}):\n{r.stderr}\n{r.stdout}")


def _env_path(key: str) -> Path | None:
    val = os.environ.get(key)
    return Path(val) if val else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Plumb Groom Core v4 — Hero Rooster Showcase & Benchmark")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rooster-glb", type=Path, default=_env_path("BOB_ROOSTER_GLB"), required=False)
    ap.add_argument("--rooster-mlp", type=Path, default=_env_path("BOB_ROOSTER_MLP"))
    ap.add_argument("--rooster-ref", type=Path, default=_env_path("BOB_ROOSTER_REF"))
    ap.add_argument("--tracts", type=int, default=9600)
    ap.add_argument("--skip-cross-api", action="store_true")
    args = ap.parse_args(argv)

    if args.rooster_glb is None or not args.rooster_glb.is_file():
        raise FileNotFoundError("Pass --rooster-glb or set BOB_ROOSTER_GLB to the real 56K GLB")

    t0 = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="bob-groom-hero-v4-"))
    try:
        ensure_host_binary()
        core_lib = compile_core_shaders(work / "build", verify_cross_api=not args.skip_cross_api)
        atlas_lib = compile_feather_atlas_shader(work / "build", verify_cross_api=not args.skip_cross_api)

        tex_map = extract_glb_pbr_textures(args.rooster_glb, work / "tex")
        spec = parse_groom_pipe(PLUGINS_DIR / "rooster_tracts.groom.pipe")
        prov = AvianRoosterTractsProvider(
            glb_path=args.rooster_glb, mlp_npz_path=args.rooster_mlp, tract_count=args.tracts
        )
        scene_bin = work / "hero_rooster_v4.bin"
        metrics_p = work / "hero_rooster_v4_metrics.json"
        renders = work / "renders"
        renders.mkdir(parents=True, exist_ok=True)

        scene_info = pack_scene_bin(prov, spec, prov.default_shots(), scene_bin)
        cmd = [
            str(HOST_BIN),
            "--lib", str(core_lib),
            "--scene", str(scene_bin),
            "--out", str(renders),
            "--metrics", str(metrics_p),
            "--atlas-lib", str(atlas_lib),
            "--atlas-entry", "cs_bake_feather_atlas",
            "--atlas-variant", "0",
        ]
        if "alb" in tex_map:
            cmd += ["--base-alb", str(tex_map["alb"])]
        if "nrm" in tex_map:
            cmd += ["--base-nrm", str(tex_map["nrm"])]
        if "orm" in tex_map:
            cmd += ["--base-orm", str(tex_map["orm"])]
        _run(cmd)

        # Save & compose the 5 required 1280x960 PNGs
        if args.rooster_ref is not None and args.rooster_ref.is_file():
            _run([
                str(HOST_BIN), "--compose-strip", str(args.out / "hero_v4_ref_vs_rooster_side.png"), "2",
                str(args.rooster_ref), "REAL PHOTO REF",
                str(renders / "rooster_side.png"), "PLUMB GROOM CORE V4",
            ])
        else:
            shutil.copy2(renders / "rooster_side.png", args.out / "hero_v4_ref_vs_rooster_side.png")

        shutil.copy2(renders / "hero_v4_34_golden_hour.png", args.out / "hero_v4_34_golden_hour.png")
        shutil.copy2(renders / "hero_v4_macro_head_neck.png", args.out / "hero_v4_macro_head_neck.png")
        shutil.copy2(renders / "hero_v4_macro_wing_saddle_tail.png", args.out / "hero_v4_macro_wing_saddle_tail.png")
        _run([
            str(HOST_BIN), "--compose-strip", str(args.out / "hero_v4_360_front_rear.png"), "2",
            str(renders / "rooster_front.png"), "FRONT 360",
            str(renders / "rooster_rear.png"), "REAR 360",
        ])

        bench = json.loads(metrics_p.read_text(encoding="utf-8"))
        print(json.dumps({
            "wall_time_s": round(time.perf_counter() - t0, 3),
            "showcase_dir": str(args.out),
            "scene": scene_info,
            "bench": bench,
        }, indent=2))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
