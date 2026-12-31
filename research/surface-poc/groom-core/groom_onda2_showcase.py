#!/usr/bin/env python3
"""Plumb Groom Engine Core v2 (Onda 2) — AAA Visual Polish Showcase & 1080p M4 Pro Benchmark CLI.

Generates all 6 Onda 2 AAA showcase PNGs (1280x960 4x MSAA):
  1. onda2_chick_aaa_vs_ref.png         — REAL CHICK REF | ONDA 2 CHICK (32 Sharp Shells + Fins)
  2. onda2_rooster_aaa_vs_ref.png       — REAL ROOSTER REF | ONDA 2 ROOSTER (1:1 + BSDF + Pterylae)
  3. onda2_hen_aaa_vs_ref.png           — REAL HEN REF | ONDA 2 HEN (Maternal + BSDF + Pterylae)
  4. onda2_rooster_wing_idle_vs_flap.png — Rooster Wing Proxy-Cage: IDLE | JUMP FLAP
  5. onda2_bioform_hair_strands_aaa.png — BioForm Hair AAA (Physically Guided Interp + DOM)
  6. onda2_all_modes_bench_summary.png  — 3-Mode Summary with real M4 Pro 1080p ms & FPS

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
PLUGINS_DIR = CORE_DIR / "plugins"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from groom_core_bench import HOST_BIN, compile_core_shaders, ensure_host_binary
from groom_plugin_api import ShotSpec, pack_scene_bin, parse_groom_pipe
from plugins.avian_chick_down import AvianChickDownProvider
from plugins.avian_hen_tracts import AvianHenTractsProvider
from plugins.avian_rooster_tracts import AvianRoosterTractsProvider
from plugins.bioform_hair_strands import BioFormHairStrandsProvider


def _run(cmd: list[str]) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Command failed ({' '.join(cmd)}):\n{r.stderr}\n{r.stdout}")


def _env_path(key: str) -> Path | None:
    val = os.environ.get(key)
    return Path(val) if val else None


def _compose_or_copy(ref: Path | None, ref_lbl: str, ren: Path, ren_lbl: str, out_png: Path) -> None:
    if ref is not None and ref.is_file():
        _run([str(HOST_BIN), "--compose-strip", str(out_png), "2", str(ref), ref_lbl, str(ren), ren_lbl])
    else:
        shutil.copy2(ren, out_png)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Plumb Groom Core v2 Onda 2 — 6 AAA Renders & Benchmark")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--chick-ref", type=Path, default=_env_path("BOB_CHICK_REF"))
    ap.add_argument("--rooster-ref", type=Path, default=_env_path("BOB_ROOSTER_REF"))
    ap.add_argument("--hen-ref", type=Path, default=_env_path("BOB_HEN_REF"))
    ap.add_argument("--rooster-glb", type=Path, default=_env_path("BOB_ROOSTER_GLB"))
    ap.add_argument("--hen-glb", type=Path, default=_env_path("BOB_HEN_GLB"))
    ap.add_argument("--rooster-mlp", type=Path, default=_env_path("BOB_ROOSTER_MLP"))
    ap.add_argument("--skip-cross-api", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="bob-groom-onda2-"))
    try:
        ensure_host_binary()
        lib = compile_core_shaders(work / "build", verify_cross_api=not args.skip_cross_api)
        renders = work / "renders"
        renders.mkdir(parents=True, exist_ok=True)

        # 1. Mode 1: Chick AAA (32 Sharp Shells + Silhouette Fins + Articulated Legs/Eyelid)
        chick_spec = parse_groom_pipe(PLUGINS_DIR / "chick_shells.groom.pipe")
        chick_prov = AvianChickDownProvider()
        chick_bin, chick_mp = work / "chick.bin", work / "chick_m.json"
        chick_info = pack_scene_bin(chick_prov, chick_spec, chick_prov.default_shots(), chick_bin)
        _run([str(HOST_BIN), "--lib", str(lib), "--scene", str(chick_bin), "--out", str(renders), "--metrics", str(chick_mp)])
        chick_m = json.loads(chick_mp.read_text(encoding="utf-8"))
        _compose_or_copy(
            args.chick_ref, "REAL CHICK REF",
            renders / "chick_hero.png", "ONDA 2 CHICK 32 SHELLS+FINS",
            args.out / "onda2_chick_aaa_vs_ref.png",
        )

        # 2. Mode 2A: Rooster AAA (Idle 0% Wing Proxy-Cage + 1:1 Silhouette + Multiscale BSDF + Pterylae)
        rooster_spec = parse_groom_pipe(PLUGINS_DIR / "rooster_tracts.groom.pipe")
        rooster_idle = AvianRoosterTractsProvider(glb_path=args.rooster_glb, mlp_npz_path=args.rooster_mlp, wing_flap=0.0)
        rooster_bin, rooster_mp = work / "rooster_idle.bin", work / "rooster_m.json"
        rooster_info = pack_scene_bin(rooster_idle, rooster_spec, rooster_idle.default_shots(), rooster_bin)
        _run([str(HOST_BIN), "--lib", str(lib), "--scene", str(rooster_bin), "--out", str(renders), "--metrics", str(rooster_mp)])
        rooster_m = json.loads(rooster_mp.read_text(encoding="utf-8"))
        _compose_or_copy(
            args.rooster_ref, "REAL ROOSTER REF",
            renders / "rooster_hero.png", "ONDA 2 ROOSTER BSDF+PTERYLAE",
            args.out / "onda2_rooster_aaa_vs_ref.png",
        )

        # 3. Mode 2B: Hen AAA (Maternal PR #118 Silhouette + Multiscale BSDF + Ordered Pterylae)
        hen_spec = parse_groom_pipe(PLUGINS_DIR / "hen_tracts.groom.pipe")
        hen_prov = AvianHenTractsProvider(glb_path=args.hen_glb)
        hen_bin, hen_mp = work / "hen.bin", work / "hen_m.json"
        hen_info = pack_scene_bin(hen_prov, hen_spec, hen_prov.default_shots(), hen_bin)
        _run([str(HOST_BIN), "--lib", str(lib), "--scene", str(hen_bin), "--out", str(renders), "--metrics", str(hen_mp)])
        hen_m = json.loads(hen_mp.read_text(encoding="utf-8"))
        _compose_or_copy(
            args.hen_ref, "REAL HEN REF",
            renders / "hen_hero.png", "ONDA 2 HEN BSDF+PTERYLAE",
            args.out / "onda2_hen_aaa_vs_ref.png",
        )

        # 4. Mode 2C: Rooster Wing Proxy-Cage Proof — IDLE (Folded) vs JUMP FLAP (Open Fan!)
        rooster_flap = AvianRoosterTractsProvider(glb_path=args.rooster_glb, mlp_npz_path=args.rooster_mlp, wing_flap=1.0)
        flap_shot = ShotSpec(
            name="rooster_wing_flap.png",
            cam_pos=(-0.94, 0.56, 0.90),
            cam_target=(0.0, 0.28, -0.02),
            fov_deg=42.0,
            exposure=0.92,
        )
        flap_bin = work / "rooster_flap.bin"
        pack_scene_bin(rooster_flap, rooster_spec, [flap_shot], flap_bin)
        _run([str(HOST_BIN), "--lib", str(lib), "--scene", str(flap_bin), "--out", str(renders)])
        _run([
            str(HOST_BIN), "--compose-strip", str(args.out / "onda2_rooster_wing_idle_vs_flap.png"), "2",
            str(renders / "rooster_wing_shot.png"), "PROXY-CAGE WING IDLE",
            str(renders / "rooster_wing_flap.png"), "PROXY-CAGE JUMP FLAP",
        ])

        # 5. Mode 3: BioForm Hair Strands AAA (Physically Guided Interp + Taper + Dual Scattering + DOM)
        bio_spec = parse_groom_pipe(PLUGINS_DIR / "bioform_hair.groom.pipe")
        bio_prov = BioFormHairStrandsProvider()
        bio_bin, bio_mp = work / "bioform.bin", work / "bioform_m.json"
        bio_info = pack_scene_bin(bio_prov, bio_spec, bio_prov.default_shots(), bio_bin)
        _run([str(HOST_BIN), "--lib", str(lib), "--scene", str(bio_bin), "--out", str(renders), "--metrics", str(bio_mp)])
        bio_m = json.loads(bio_mp.read_text(encoding="utf-8"))
        shutil.copy2(renders / "onda2_bioform_hair_strands_aaa.png", args.out / "onda2_bioform_hair_strands_aaa.png")

        # 6. All-Modes Benchmark Summary Panel (M4 Pro 1080p 4x MSAA <= 1.2 ms each!)
        l_s = f"SHELLS {chick_m['median_ms']:.2f}MS {int(chick_m['fps'])}FPS"
        l_t = f"TRACTS {rooster_m['median_ms']:.2f}MS {int(rooster_m['fps'])}FPS"
        l_b = f"STRANDS {bio_m['median_ms']:.2f}MS {int(bio_m['fps'])}FPS"
        _run([
            str(HOST_BIN), "--compose-strip", str(args.out / "onda2_all_modes_bench_summary.png"), "3",
            str(renders / "chick_hero.png"), l_s,
            str(renders / "rooster_hero.png"), l_t,
            str(renders / "onda2_bioform_hair_strands_aaa.png"), l_b,
        ])

        print(json.dumps({
            "wall_time_s": round(time.perf_counter() - t0, 3),
            "showcase_dir": str(args.out),
            "chick_shells": {"scene": chick_info, "bench": chick_m},
            "rooster_tracts": {"scene": rooster_info, "bench": rooster_m},
            "hen_tracts": {"scene": hen_info, "bench": hen_m},
            "bioform_strands": {"scene": bio_info, "bench": bio_m},
        }, indent=2))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
