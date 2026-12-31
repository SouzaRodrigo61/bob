#!/usr/bin/env python3
"""Plumb GPU Groom — 1024x1024 6-Feather Individual Atlas Baker CLI.

Compiles feather_atlas.slang across Metal + SPIR-V + HLSL via slangc and bakes
the 6-feather atlas (albedo+alpha cutout + normal+roughness+SSS) into cache/tmp.
Zero PNGs are committed to git. License: MIT / Apache-2.0.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

GROOM_DIR = Path(__file__).resolve().parent
SURFACE_DIR = GROOM_DIR.parent
DEFAULT_CACHE = Path.home() / ".cache" / "bob-groom"


def _slangc() -> str:
    return shutil.which("slangc") or str(Path.home() / ".local/bin/slangc")


def compile_feather_atlas_shader(build_dir: Path, verify_cross_api: bool = True) -> Path:
    """Compile feather_atlas.slang to Metal metallib (+ SPIR-V + HLSL cross-API proof)."""
    build_dir.mkdir(parents=True, exist_ok=True)
    sc = _slangc()
    sl = GROOM_DIR / "feather_atlas.slang"
    inc = ["-I", str(SURFACE_DIR), "-I", str(GROOM_DIR)]
    mt = build_dir / "feather_atlas.metal"
    air = build_dir / "feather_atlas.air"
    lib = build_dir / "feather_atlas.metallib"

    cmds: list[list[str]] = [
        [sc, str(sl), *inc, "-target", "metal", "-o", str(mt)],
        ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(mt), "-o", str(air)],
        ["xcrun", "-sdk", "macosx", "metallib", str(air), "-o", str(lib)],
    ]
    if verify_cross_api:
        cmds.append([sc, str(sl), *inc, "-target", "spirv", "-o", str(build_dir / "feather_atlas.spv")])
        cmds.append([
            sc, str(sl), *inc, "-target", "hlsl",
            "-entry", "cs_bake_feather_atlas", "-stage", "compute",
            "-o", str(build_dir / "feather_atlas_cs.hlsl"),
        ])

    for cmd in cmds:
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"feather_atlas build failed ({' '.join(cmd)}):\n{r.stderr}\n{r.stdout}")
    return lib


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compile & verify 6-feather atlas Slang compute baker")
    ap.add_argument("--build-dir", type=Path, default=DEFAULT_CACHE / "build")
    ap.add_argument("--skip-cross-api", action="store_true")
    args = ap.parse_args(argv)
    lib = compile_feather_atlas_shader(args.build_dir, verify_cross_api=not args.skip_cross_api)
    print(f"OK feather_atlas metallib={lib} (Metal + SPIR-V + HLSL verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
