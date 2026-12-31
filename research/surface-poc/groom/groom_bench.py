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
HOST_HDRS = (
    GROOM_DIR / "groom_host_io.hpp",
    GROOM_DIR / "groom_v3_geom.hpp",
    GROOM_DIR / "groom_avian_variants.hpp",
    ARENA_DIR / "arena_image.hpp",
)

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


def _run_host(cmd: list[str]) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"groom_host failed:\n{r.stderr}\n{r.stdout}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Plumb GPU Groom Showcase & 1080p Metal Benchmark")
    ap.add_argument("--species", choices=("rooster", "hen", "chick", "family"), default="rooster")
    ap.add_argument("--glb", type=Path, default=DEFAULT_GLB)
    ap.add_argument("--hen-glb", type=Path, default=Path(os.environ.get("BOB_GROOM_HEN_GLB", str(CACHE_DIR / "hen_pr111.glb"))))
    ap.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE)
    ap.add_argument("--siren-npz", type=Path, default=DEFAULT_SIREN_NPZ)
    ap.add_argument("--ref", type=Path, default=DEFAULT_REF)
    ap.add_argument("--hen-ref", type=Path, default=Path(os.environ["BOB_GROOM_HEN_REF"]) if os.environ.get("BOB_GROOM_HEN_REF") else None)
    ap.add_argument("--chick-ref", type=Path, default=Path(os.environ["BOB_GROOM_CHICK_REF"]) if os.environ.get("BOB_GROOM_CHICK_REF") else None)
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
        host_rebuilt = ensure_groom_host()
        build_dir = work_dir / "build"
        atlas_lib = compile_feather_atlas_shader(build_dir, verify_cross_api=not args.skip_cross_api)
        groom_lib = compile_groom_shader(build_dir, verify_cross_api=not args.skip_cross_api)

        if args.species == "family":
            siren_bin = work_dir / "siren_weights.bin"
            siren_info = unpack_siren_npz(args.siren_npz, siren_bin)
            hen_anchors = work_dir / "hen_anchors.bin"
            hen_info = generate_groom_anchors(args.hen_glb, GROOM_DIR / "hen_groom.groom.pipe", hen_anchors, species="hen")
            rooster_anchors = work_dir / "rooster_anchors.bin"
            generate_groom_anchors(args.glb, GROOM_DIR / "rooster_groom.groom.pipe", rooster_anchors, species="rooster")

            fam_r, fam_h, fam_c = work_dir / "fam_r.png", work_dir / "fam_h.png", work_dir / "fam_c.png"
            hc, hg, cc, cg = work_dir / "hen_calm.png", work_dir / "hen_gust.png", work_dir / "chick_calm.png", work_dir / "chick_gust.png"
            m_hen, m_chick = work_dir / "hen_metrics.json", work_dir / "chick_metrics.json"

            # 1) Hen full showcase + wind + scale panel + 1080p benchmark
            cmd_h = [
                str(HOST_BIN), "--species", "hen", "--atlas-lib", str(atlas_lib), "--groom-lib", str(groom_lib),
                "--glb", str(args.hen_glb), "--anchors", str(hen_anchors), "--siren-weights", str(siren_bin),
                "--out", str(args.out), "--metrics", str(m_hen),
                "--family-panel", str(fam_h), "--wind-calm", str(hc), "--wind-gust", str(hg),
            ]
            if args.hen_ref and args.hen_ref.is_file():
                cmd_h += ["--ref", str(args.hen_ref)]
            _run_host(cmd_h)

            # 2) Chick full showcase + wind + scale panel + 1080p benchmark
            cmd_c = [
                str(HOST_BIN), "--species", "chick", "--atlas-lib", str(atlas_lib), "--groom-lib", str(groom_lib),
                "--out", str(args.out), "--metrics", str(m_chick),
                "--family-panel", str(fam_c), "--wind-calm", str(cc), "--wind-gust", str(cg),
            ]
            if args.chick_ref and args.chick_ref.is_file():
                cmd_c += ["--ref", str(args.chick_ref)]
            _run_host(cmd_c)

            # 3) Rooster shared-scale panel + compose family trio & wind compare
            _run_host([
                str(HOST_BIN), "--species", "rooster", "--atlas-lib", str(atlas_lib), "--groom-lib", str(groom_lib),
                "--glb", str(args.glb), "--anchors", str(rooster_anchors), "--siren-weights", str(siren_bin),
                "--out", str(args.out), "--family-panel", str(fam_r),
            ])
            _run_host([str(HOST_BIN), "--compose-trio", str(args.out / "avian_family_trio_scale.png"), str(fam_r), str(fam_h), str(fam_c)])
            _run_host([str(HOST_BIN), "--compose-wind", str(args.out / "hen_chick_wind_compare.png"), str(hc), str(hg), str(cc), str(cg)])

            print(json.dumps({
                "wall_time_s": round(time.perf_counter() - t0, 3),
                "host_rebuilt": host_rebuilt,
                "siren": siren_info,
                "hen_anchors": hen_info,
                "hen_metrics": json.loads(m_hen.read_text(encoding="utf-8")),
                "chick_metrics": json.loads(m_chick.read_text(encoding="utf-8")),
                "showcase_dir": str(args.out),
            }, indent=2))
            return 0

        anchors_bin = work_dir / f"{args.species}_anchors.bin"
        siren_bin = work_dir / "siren_weights.bin"
        anchor_info: dict[str, object] = {}
        siren_info: dict[str, object] = {}
        cmd = [
            str(HOST_BIN), "--species", args.species,
            "--atlas-lib", str(atlas_lib), "--groom-lib", str(groom_lib),
            "--out", str(args.out), "--metrics", str(work_dir / "groom_metrics.json"),
        ]
        if args.species != "chick":
            glb_use = args.hen_glb if args.species == "hen" else args.glb
            rec_use = (GROOM_DIR / "hen_groom.groom.pipe") if args.species == "hen" else args.recipe
            anchor_info = generate_groom_anchors(glb_use, rec_use, anchors_bin, species=args.species)
            siren_info = unpack_siren_npz(args.siren_npz, siren_bin)
            cmd += ["--glb", str(glb_use), "--anchors", str(anchors_bin), "--siren-weights", str(siren_bin)]
        if args.ref is not None and args.ref.is_file():
            cmd += ["--ref", str(args.ref)]
        _run_host(cmd)

        metrics = json.loads((work_dir / "groom_metrics.json").read_text(encoding="utf-8"))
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
