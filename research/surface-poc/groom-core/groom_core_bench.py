#!/usr/bin/env python3
"""Plumb Groom Engine Core v2 — Cross-API Build, 3-Plugin Showcase & 1080p Metal Benchmark CLI.

Compiles groom_core.slang across Metal + SPIR-V + HLSL (0 errors), builds species-agnostic
groom_host_core with clang++ -Wall -Wextra (0 warnings), runs all 3 DomainRuleProvider plugins
(Avian Chick Shells, Avian Rooster BSDF+Tracts, BioForm Hair Strands), renders all 6x 1280x960
showcase PNGs, and reports M4 Pro 1080p 4x MSAA GPU frame times.
License: MIT / Apache-2.0.
"""
from __future__ import annotations

import argparse
import hashlib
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
ARENA_DIR = SURFACE_DIR / "arena"
PLUGINS_DIR = CORE_DIR / "plugins"
CACHE_DIR = Path.home() / ".cache" / "bob-groom-core"
HOST_BIN = CACHE_DIR / "groom_host_core"
HOST_HASH = CACHE_DIR / "groom_host_core.sha256"

if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from groom_plugin_api import pack_scene_bin, parse_groom_pipe
from plugins.avian_chick_down import AvianChickDownProvider
from plugins.avian_rooster_tracts import AvianRoosterTractsProvider
from plugins.bioform_hair_strands import BioFormHairStrandsProvider

HLSL_ENTRIES = (
    ("cs_groom_local_dynamics", "compute"),
    ("vs_dom_depth_base", "vertex"),
    ("vs_base_surface", "vertex"),
    ("fs_base_surface", "fragment"),
    ("vs_volumetric_shell", "vertex"),
    ("fs_volumetric_shell", "fragment"),
    ("vs_volumetric_fin", "vertex"),
    ("fs_volumetric_fin", "fragment"),
    ("vs_ordered_tract", "vertex"),
    ("fs_ordered_tract", "fragment"),
    ("vs_strand_curve", "vertex"),
    ("fs_strand_curve", "fragment"),
    ("vs_dom_accum_shell", "vertex"),
    ("vs_dom_accum_tract", "vertex"),
    ("vs_dom_accum_strand", "vertex"),
    ("fs_dom_accum", "fragment"),
    ("vs_sky", "vertex"),
    ("fs_sky", "fragment"),
    ("vs_ground", "vertex"),
    ("fs_ground", "fragment"),
)


def _slangc() -> str:
    return shutil.which("slangc") or str(Path.home() / ".local" / "bin" / "slangc")


def ensure_host_binary() -> bool:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    host_src = CORE_DIR / "groom_host_core.mm"
    hdrs = (CORE_DIR / "groom_host_io.hpp", ARENA_DIR / "arena_image.hpp")
    h = hashlib.sha256(host_src.read_bytes())
    for p in hdrs:
        if p.is_file():
            h.update(p.read_bytes())
    want = h.hexdigest()
    if HOST_BIN.is_file() and HOST_HASH.is_file() and HOST_HASH.read_text(encoding="utf-8").strip() == want:
        return False

    tmp = CACHE_DIR / f"groom_host_core.tmp.{os.getpid()}"
    cmd = [
        "clang++", "-std=c++23", "-ObjC++", "-O2", "-Wall", "-Wextra",
        "-I", str(ARENA_DIR), "-I", str(CORE_DIR), str(host_src),
        "-framework", "Metal", "-framework", "Foundation",
        "-framework", "CoreGraphics", "-framework", "ImageIO",
        "-framework", "UniformTypeIdentifiers",
        "-o", str(tmp),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"groom_host_core compile failed:\n{r.stderr}")
    if r.stderr.strip():
        raise RuntimeError(f"groom_host_core emitted warnings:\n{r.stderr}")
    tmp.replace(HOST_BIN)
    HOST_HASH.write_text(want + "\n", encoding="utf-8")
    return True


def compile_core_shaders(build_dir: Path, verify_cross_api: bool = True) -> Path:
    build_dir.mkdir(parents=True, exist_ok=True)
    sc = _slangc()
    sl = CORE_DIR / "groom_core.slang"
    inc = ["-I", str(CORE_DIR), "-I", str(SURFACE_DIR)]
    mt = build_dir / "groom_core.metal"
    air = build_dir / "groom_core.air"
    lib = build_dir / "groom_core.metallib"

    cmds: list[list[str]] = [
        [sc, str(sl), *inc, "-target", "metal", "-o", str(mt)],
        ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(mt), "-o", str(air)],
        ["xcrun", "-sdk", "macosx", "metallib", str(air), "-o", str(lib)],
    ]
    if verify_cross_api:
        cmds.append([sc, str(sl), *inc, "-target", "spirv", "-o", str(build_dir / "groom_core.spv")])
        for entry, stage in HLSL_ENTRIES:
            cmds.append([
                sc, str(sl), *inc, "-target", "hlsl",
                "-entry", entry, "-stage", stage,
                "-o", str(build_dir / f"groom_{entry}.hlsl"),
            ])

    for cmd in cmds:
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"Shader build failed ({' '.join(cmd)}):\n{r.stderr}\n{r.stdout}")
    return lib


def _run(cmd: list[str]) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Command failed ({' '.join(cmd)}):\n{r.stderr}\n{r.stdout}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Plumb Groom Engine Core v2 — 3-Mode Showcase & 1080p Benchmark")
    ap.add_argument("--out", type=Path, default=Path(os.environ.get("BOB_GROOM_V2_OUT", str(Path(tempfile.gettempdir()) / "bob-runs" / "groom-v2-out"))))
    ap.add_argument("--chick-ref", type=Path, default=Path(os.environ["BOB_CHICK_REF"]) if os.environ.get("BOB_CHICK_REF") else None)
    ap.add_argument("--rooster-ref", type=Path, default=Path(os.environ["BOB_ROOSTER_REF"]) if os.environ.get("BOB_ROOSTER_REF") else None)
    ap.add_argument("--rooster-glb", type=Path, default=Path(os.environ["BOB_ROOSTER_GLB"]) if os.environ.get("BOB_ROOSTER_GLB") else None)
    ap.add_argument("--rooster-mlp", type=Path, default=Path(os.environ["BOB_ROOSTER_MLP"]) if os.environ.get("BOB_ROOSTER_MLP") else None)
    ap.add_argument("--skip-cross-api", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="bob-groom-v2-"))

    try:
        host_rebuilt = ensure_host_binary()
        lib = compile_core_shaders(work_dir / "build", verify_cross_api=not args.skip_cross_api)
        renders_dir = work_dir / "renders"
        renders_dir.mkdir(parents=True, exist_ok=True)

        # --- Plugin 1: Avian Chick Down (MODE_VOLUMETRIC_SHELLS, 32 shells) ---
        chick_spec = parse_groom_pipe(PLUGINS_DIR / "chick_shells.groom.pipe")
        chick_prov = AvianChickDownProvider()
        chick_bin = work_dir / "chick.groom.bin"
        chick_info = pack_scene_bin(chick_prov, chick_spec, chick_prov.default_shots(), chick_bin)
        chick_metrics_p = work_dir / "chick_metrics.json"
        _run([str(HOST_BIN), "--lib", str(lib), "--scene", str(chick_bin), "--out", str(renders_dir), "--metrics", str(chick_metrics_p)])
        chick_m = json.loads(chick_metrics_p.read_text(encoding="utf-8"))

        # Copy macro & compose side-by-side vs ref
        shutil.copy2(renders_dir / "core_v2_chick_macro_fluff.png", args.out / "core_v2_chick_macro_fluff.png")
        if args.chick_ref and args.chick_ref.is_file():
            _run([
                str(HOST_BIN), "--compose-strip", str(args.out / "core_v2_chick_shells_vs_ref.png"), "2",
                str(args.chick_ref), "REAL CHICK REF",
                str(renders_dir / "chick_hero.png"), "GROOM CORE V2 32 SHELLS",
            ])
        else:
            shutil.copy2(renders_dir / "chick_hero.png", args.out / "core_v2_chick_shells_vs_ref.png")

        # --- Plugin 2: Avian Rooster (Multiscale Micro-Fiber BSDF + MODE_ORDERED_TRACTS) ---
        rooster_spec = parse_groom_pipe(PLUGINS_DIR / "rooster_tracts.groom.pipe")
        rooster_prov = AvianRoosterTractsProvider(glb_path=args.rooster_glb, mlp_npz_path=args.rooster_mlp)
        rooster_bin = work_dir / "rooster.groom.bin"
        rooster_info = pack_scene_bin(rooster_prov, rooster_spec, rooster_prov.default_shots(), rooster_bin)
        rooster_metrics_p = work_dir / "rooster_metrics.json"
        _run([str(HOST_BIN), "--lib", str(lib), "--scene", str(rooster_bin), "--out", str(renders_dir), "--metrics", str(rooster_metrics_p)])
        rooster_m = json.loads(rooster_metrics_p.read_text(encoding="utf-8"))

        shutil.copy2(renders_dir / "core_v2_rooster_macro_chest_wing.png", args.out / "core_v2_rooster_macro_chest_wing.png")
        if args.rooster_ref and args.rooster_ref.is_file():
            _run([
                str(HOST_BIN), "--compose-strip", str(args.out / "core_v2_rooster_tracts_vs_ref.png"), "2",
                str(args.rooster_ref), "REAL ROOSTER REF",
                str(renders_dir / "rooster_hero.png"), "GROOM CORE V2 BSDF+TRACTS",
            ])
        else:
            shutil.copy2(renders_dir / "rooster_hero.png", args.out / "core_v2_rooster_tracts_vs_ref.png")

        # --- Plugin 3: BioForm Hair Strands (MODE_STRAND_CURVES + Dual Scattering + DOM + Wind) ---
        bio_spec = parse_groom_pipe(PLUGINS_DIR / "bioform_hair.groom.pipe")
        bio_prov = BioFormHairStrandsProvider()
        bio_bin = work_dir / "bioform.groom.bin"
        bio_info = pack_scene_bin(bio_prov, bio_spec, bio_prov.default_shots(), bio_bin)
        bio_metrics_p = work_dir / "bioform_metrics.json"
        _run([str(HOST_BIN), "--lib", str(lib), "--scene", str(bio_bin), "--out", str(renders_dir), "--metrics", str(bio_metrics_p)])
        bio_m = json.loads(bio_metrics_p.read_text(encoding="utf-8"))

        shutil.copy2(renders_dir / "core_v2_bioform_strands_demo.png", args.out / "core_v2_bioform_strands_demo.png")

        # --- 3-in-1 Showcase Panel with real M4 Pro 1080p ms & FPS ---
        lbl_chick = f"SHELLS {chick_m['median_ms']:.2f}MS {int(chick_m['fps'])}FPS"
        lbl_rooster = f"TRACTS {rooster_m['median_ms']:.2f}MS {int(rooster_m['fps'])}FPS"
        lbl_bio = f"STRANDS {bio_m['median_ms']:.2f}MS {int(bio_m['fps'])}FPS"
        _run([
            str(HOST_BIN), "--compose-strip", str(args.out / "core_v2_3modes_showcase.png"), "3",
            str(renders_dir / "chick_hero.png"), lbl_chick,
            str(renders_dir / "rooster_hero.png"), lbl_rooster,
            str(renders_dir / "core_v2_bioform_strands_demo.png"), lbl_bio,
        ])

        print(json.dumps({
            "wall_time_s": round(time.perf_counter() - t0, 3),
            "host_rebuilt": host_rebuilt,
            "cross_api_verified": not args.skip_cross_api,
            "chick_shells": {"scene": chick_info, "bench": chick_m},
            "rooster_tracts": {"scene": rooster_info, "bench": rooster_m},
            "bioform_strands": {"scene": bio_info, "bench": bio_m},
            "showcase_dir": str(args.out),
        }, indent=2))
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
