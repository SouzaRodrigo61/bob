#!/usr/bin/env python3
"""Plumb GPU Groom — Build, Cross-API Verify, Showcase Render & 1080p Metal Benchmark CLI.

Reuses the biome_bench.py pattern: compiles feather_atlas.slang & groom_gpu.slang across
Metal + SPIR-V + HLSL, builds groom_host in ~/.cache/bob-groom/, generates RootAnchors,
renders all 8x 1280x960 showcase PNGs, and reports exact M4 Pro 1080p GPU timings.
License: MIT / Apache-2.0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from feather_atlas_baker import compile_feather_atlas_shader
from groom_recipe import DEFAULT_GLB, DEFAULT_RECIPE, DEFAULT_SIREN_NPZ, generate_groom_anchors, unpack_siren_npz

GROOM_DIR = Path(__file__).resolve().parent
SURFACE_DIR = GROOM_DIR.parent
ARENA_DIR = SURFACE_DIR / "arena"
CACHE_DIR = Path.home() / ".cache" / "bob-groom"
HOST_BIN = CACHE_DIR / "groom_host"
HOST_HASH_FILE = CACHE_DIR / "groom_host.sha256"
HOST_SRC = GROOM_DIR / "groom_host.mm"
HOST_HDRS = (GROOM_DIR / "groom_host_io.hpp", GROOM_DIR / "groom_v3_geom.hpp", ARENA_DIR / "arena_image.hpp")

DEFAULT_REF_ENV = os.environ.get("BOB_GROOM_REF", "")
DEFAULT_REF = Path(DEFAULT_REF_ENV) if DEFAULT_REF_ENV else None
DEFAULT_SHOWCASE = Path(
    os.environ.get("BOB_GROOM_OUT", str(Path(tempfile.gettempdir()) / "bob-runs" / "groom-showcase"))
)


def _slangc() -> str:
    return shutil.which("slangc") or str(Path.home() / ".local/bin/slangc")


def ensure_groom_host() -> bool:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256(HOST_SRC.read_bytes())
    for hdr in HOST_HDRS:
        if hdr.is_file():
            h.update(hdr.read_bytes())
    want = h.hexdigest()
    if HOST_BIN.is_file() and HOST_HASH_FILE.is_file() and HOST_HASH_FILE.read_text(encoding="utf-8").strip() == want:
        return False
    tmp = CACHE_DIR / f"groom_host.tmp.{os.getpid()}"
    cmd = [
        "clang++", "-std=c++23", "-ObjC++", "-O2", "-Wall", "-Wextra",
        "-I", str(ARENA_DIR), "-I", str(GROOM_DIR), str(HOST_SRC),
        "-framework", "Metal", "-framework", "Foundation",
        "-framework", "CoreGraphics", "-framework", "ImageIO",
        "-framework", "UniformTypeIdentifiers",
        "-o", str(tmp),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to compile Metal groom_host:\n{r.stderr}")
    tmp.replace(HOST_BIN)
    HOST_HASH_FILE.write_text(want + "\n", encoding="utf-8")
    return True


def compile_groom_shader(build_dir: Path, verify_cross_api: bool = True) -> Path:
    build_dir.mkdir(parents=True, exist_ok=True)
    sc = _slangc()
    sl = GROOM_DIR / "groom_gpu.slang"
    inc = ["-I", str(SURFACE_DIR), "-I", str(GROOM_DIR)]
    mt = build_dir / "groom_gpu.metal"
    air = build_dir / "groom_gpu.air"
    lib = build_dir / "groom_gpu.metallib"

    cmds: list[list[str]] = [
        [sc, str(sl), *inc, "-target", "metal", "-o", str(mt)],
        ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(mt), "-o", str(air)],
        ["xcrun", "-sdk", "macosx", "metallib", str(air), "-o", str(lib)],
    ]
    if verify_cross_api:
        cmds.append([sc, str(sl), *inc, "-target", "spirv", "-o", str(build_dir / "groom_gpu.spv")])
        hlsl_entries = [
            ("cs_groom_clear_indirect", "compute"),
            ("cs_groom_skin_sim", "compute"),
            ("vs_groom_shadow", "vertex"),
            ("vs_groom_feather", "vertex"),
            ("fs_groom_feather", "fragment"),
            ("vs_undercoat_shadow", "vertex"),
            ("vs_undercoat", "vertex"),
            ("fs_undercoat", "fragment"),
            ("vs_sky", "vertex"),
            ("fs_sky", "fragment"),
            ("vs_ground", "vertex"),
            ("fs_ground", "fragment"),
        ]
        for entry, stage in hlsl_entries:
            cmds.append([
                sc, str(sl), *inc, "-target", "hlsl",
                "-entry", entry, "-stage", stage,
                "-o", str(build_dir / f"groom_{entry}.hlsl"),
            ])

    for cmd in cmds:
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"groom_gpu build failed ({' '.join(cmd)}):\n{r.stderr}\n{r.stdout}")
    return lib


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Plumb GPU Groom Showcase & 1080p Metal Benchmark")
    ap.add_argument("--glb", type=Path, default=DEFAULT_GLB)
    ap.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE)
    ap.add_argument("--siren-npz", type=Path, default=DEFAULT_SIREN_NPZ)
    ap.add_argument("--ref", type=Path, default=DEFAULT_REF)
    ap.add_argument("--out", type=Path, default=DEFAULT_SHOWCASE)
    ap.add_argument("--work", type=Path, default=None)
    ap.add_argument("--keep-work", action="store_true")
    ap.add_argument("--skip-cross-api", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    owns_work = args.work is None
    work_dir = args.work if args.work is not None else Path(tempfile.mkdtemp(prefix="bob-groom-"))
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        anchors_bin = work_dir / "rooster_anchors.bin"
        siren_bin = work_dir / "siren_weights.bin"
        anchor_info = generate_groom_anchors(args.glb, args.recipe, anchors_bin)
        siren_info = unpack_siren_npz(args.siren_npz, siren_bin)

        host_rebuilt = ensure_groom_host()
        build_dir = work_dir / "build"
        atlas_lib = compile_feather_atlas_shader(build_dir, verify_cross_api=not args.skip_cross_api)
        groom_lib = compile_groom_shader(build_dir, verify_cross_api=not args.skip_cross_api)

        metrics_path = work_dir / "groom_metrics.json"
        cmd = [
            str(HOST_BIN),
            "--atlas-lib", str(atlas_lib),
            "--groom-lib", str(groom_lib),
            "--glb", str(args.glb),
            "--anchors", str(anchors_bin),
            "--siren-weights", str(siren_bin),
            "--out", str(args.out),
            "--metrics", str(metrics_path),
        ]
        if args.ref is not None and args.ref.is_file():
            cmd += ["--ref", str(args.ref)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"groom_host failed:\n{r.stderr}\n{r.stdout}")

        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        print(json.dumps({
            "wall_time_s": round(time.perf_counter() - t0, 3),
            "host_rebuilt": host_rebuilt,
            "anchors": anchor_info,
            "siren": siren_info,
            "metrics": metrics,
            "showcase_dir": str(args.out),
        }, indent=2))
    finally:
        if owns_work and not args.keep_work:
            shutil.rmtree(work_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
