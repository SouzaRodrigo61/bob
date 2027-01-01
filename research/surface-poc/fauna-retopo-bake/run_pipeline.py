#!/usr/bin/env python3
"""End-to-End Orchestrator: 435K Rooster -> Retopo 45K -> 2K Cage Bake -> PBR Lookdev -> GLB & 6 Renders.

Downloads rooster_win_450k_pack.zip from release fauna-lab-inputs-v1 into /tmp/bob-runs/<run_id>,
cooks the 6 mat_cook.py fauna archetypes, executes Steps 2-5, and cleans up /tmp/bob-runs/<run_id>
in a try/finally block (unless --keep-tmp is explicitly passed for inspection/iteration).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
MAT_COOK = REPO_ROOT / "research" / "surface-poc" / "mat_pipe" / "mat_cook.py"
CATALOG_FAUNA = REPO_ROOT / "research" / "surface-poc" / "mat_pipe" / "catalog" / "fauna"

ARCHETYPES = (
    "galo_crista_papilas",
    "galo_bico_espora",
    "galo_pata_podoteca",
    "galo_adulto_hackle",
    "ave_penugem_variantes",
    "galo_cauda_iridescente",
)


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 435K Rooster Hero Game-Ready pipeline")
    ap.add_argument("--ref-photo", default="", help="Path to heritage rooster reference photo")
    ap.add_argument("--showcase-dir", required=True, help="Output directory for GLB + 6 renders")
    ap.add_argument("--viewer-glb", default="", help="Optional path to copy GLB for live Viewer 3D")
    ap.add_argument("--work-dir", default="/tmp/bob-runs/rooster-435k", help="Temp working directory")
    ap.add_argument("--target-tris", type=int, default=45000, help="Target retopo triangle count")
    ap.add_argument("--samples", type=int, default=48, help="Cycles samples for showcase renders")
    ap.add_argument("--mode", choices=("hero", "feet-polish"), default="feet-polish", help="Render suite mode")
    ap.add_argument("--keep-tmp", action="store_true", help="Keep temp directory after completion")
    args = ap.parse_args()

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    try:
        # Step 1: Download 435K pack if not already present
        glb_in = work / "rooster_triposg_450k.glb"
        if not glb_in.is_file():
            _run([
                "gh", "release", "download", "fauna-lab-inputs-v1",
                "-p", "rooster_win_450k_pack.zip",
                "--repo", "SouzaRodrigo61/bob",
                "-D", str(work), "--clobber",
            ])
            work_resolved = work.resolve()
            with zipfile.ZipFile(work / "rooster_win_450k_pack.zip", "r") as zf:
                for info in zf.infolist():
                    dest = (work_resolved / info.filename).resolve()
                    if not dest.is_relative_to(work_resolved):
                        raise ValueError(f"Zip path traversal rejected: {info.filename}")
                zf.extractall(work_resolved)

        # Cook 6 fauna archetypes via mat_cook.py
        cooked_dir = work / "cooked"
        cooked_dir.mkdir(parents=True, exist_ok=True)
        for arch in ARCHETYPES:
            out_a = cooked_dir / arch
            if not (out_a / "albedo.png").is_file():
                _run([
                    sys.executable, str(MAT_COOK),
                    str(CATALOG_FAUNA / f"{arch}.mat.pipe"),
                    "--out", str(out_a), "--res", "1024",
                ])

        # Step 2: Retopo + Seam-Hidden UV
        blend_path = work / "rooster_retopo_uv.blend"
        _run([
            "blender", "--background", "--python-exit-code", "1",
            "--python", str(THIS_DIR / "retopo_uv.py"), "--",
            "--input-glb", str(glb_in),
            "--out-blend", str(blend_path),
            "--target-tris", str(args.target_tris),
            "--metrics-json", str(work / "retopo_metrics.json"),
        ])

        # Step 3: 4K Real 3D Cage Bake
        baked_dir = work / "baked"
        _run([
            "blender", "--background", "--python-exit-code", "1",
            "--python", str(THIS_DIR / "bake_3d_maps.py"), "--",
            "--blend", str(blend_path),
            "--out-dir", str(baked_dir),
            "--res", "4096", "--ao-samples", "24",
        ])

        # Step 4: 2K PBR Lookdev Composer
        lookdev_dir = work / "lookdev"
        _run([
            "blender", "--background", "--python-exit-code", "1",
            "--python", str(THIS_DIR / "cook_lookdev_2k.py"), "--",
            "--baked-dir", str(baked_dir),
            "--cooked-dir", str(cooked_dir),
            "--out-dir", str(lookdev_dir),
        ])

        # Step 5: Export GLB + 6 HDRI/AgX Renders
        cmd5 = [
            "blender", "--background", "--python-exit-code", "1",
            "--python", str(THIS_DIR / "export_and_render.py"), "--",
            "--blend", str(blend_path),
            "--lookdev-dir", str(lookdev_dir),
            "--showcase-dir", str(args.showcase_dir),
            "--tmp-dir", str(work / "renders_tmp"),
            "--samples", str(args.samples),
            "--mode", str(args.mode),
        ]
        if args.ref_photo:
            cmd5.extend(["--ref-photo", str(args.ref_photo)])
        if args.viewer_glb:
            cmd5.extend(["--viewer-glb", str(args.viewer_glb)])
        _run(cmd5)
    finally:
        if not args.keep_tmp and work.exists():
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
