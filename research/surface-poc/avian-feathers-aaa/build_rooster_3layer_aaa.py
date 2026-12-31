#!/usr/bin/env python3
"""Avian Feathers AAA — 3-Layer Anatomical Rooster Pipeline Orchestrator.

Builds the 3-layer rooster over rooster_pr111.glb:
  Layer 1: Continuous body/chest/belly/thighs (ZERO loose feather cards)
  Layer 2: 350-550 Clump Cards (neck hackles, saddle, wing bow & wing bar)
           with -4mm buried roots, >=75% overlap, and DATA_TRANSFER Normal Transfer
  Layer 3: 3D-modeled wing primaries/secondaries (18) & tail sickles (20)

Renders all 6 1280x960 proof PNGs (HDRI + AgX + Cycles Metal) and exports
rooster_3layer_aaa.glb (<= 90K tris game-ready).

Usage:
  blender --background --python build_rooster_3layer_aaa.py -- \
    --glb <path/to/rooster_pr111.glb> \
    --out-dir <showcase/avian-feathers-aaa-v1> \
    [--ref-img <path/to/heritage_rooster_ref.jpg>] \
    [--samples 64] [--skip-atlas]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

# Ensure sibling modules in research/surface-poc/avian-feathers-aaa/ are importable
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from bake_feather_clump_atlas import bake_atlas
from rooster_layers_geom import (
    prepare_base_rooster,
    create_normal_transfer_proxy,
    build_layer2_clumps,
    build_layer3_flight_and_tail,
)
from rooster_materials import assign_all_materials
from rooster_render import (
    setup_outdoor_hdri_studio,
    render_showcase_suite,
    export_game_ready_glb,
)


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    p = argparse.ArgumentParser(description="Build & Render Avian Feathers 3-Layer AAA Rooster")
    p.add_argument("--glb", default=os.environ.get("ROOSTER_GLB", ""), help="Path to rooster_pr111.glb")
    p.add_argument("--out-dir", required=True, help="Showcase output directory")
    p.add_argument("--ref-img", default=os.environ.get("ROOSTER_REF_IMG", ""), help="Reference photo for 1:1 plate")
    p.add_argument("--samples", type=int, default=64, help="Cycles samples per render")
    p.add_argument("--skip-atlas", action="store_true", help="Reuse existing atlas PNGs if present")
    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    if not args.glb:
        raise SystemExit("ERROR: --glb or ROOSTER_GLB env var is required.")
    glb_path = Path(args.glb).resolve()
    if not glb_path.exists():
        raise SystemExit(f"ERROR: Base GLB not found: {glb_path}")

    out_dir = Path(args.out_dir).resolve()
    atlas_dir = out_dir / "atlas"
    atlas_dir.mkdir(parents=True, exist_ok=True)
    ref_img = Path(args.ref_img).resolve() if args.ref_img else None

    # Step 1: Ensure 2K 5-map Clump Atlas exists
    if not args.skip_atlas or not (atlas_dir / "feather_clump_albedo.png").exists():
        bake_atlas(atlas_dir, out_dir / "aaa_01_clump_atlas_2k_preview.png")

    # Step 2: Build 3 Anatomical Layers over rooster_pr111.glb
    base_meshes = prepare_base_rooster(glb_path)
    proxy = create_normal_transfer_proxy(base_meshes)
    l2_objs, l2_counts = build_layer2_clumps(base_meshes, proxy)
    l3_objs, l3_counts = build_layer3_flight_and_tail(base_meshes)

    # Step 3: Assign PBR materials & configure HDRI + AgX Cycles Metal studio
    assign_all_materials(base_meshes, l2_objs, l3_objs, atlas_dir)
    sun, gnd = setup_outdoor_hdri_studio(samples=args.samples)

    # Step 4: Export game-ready GLB (rooster meshes only)
    glb_stats = export_game_ready_glb(
        out_dir / "rooster_3layer_aaa.glb",
        exclude_names={proxy.name, gnd.name},
    )

    # Step 5: Render all 5 rooster showcase shots (1280x960)
    tmp_dir = Path(tempfile.mkdtemp(prefix="bob_avian_aaa_"))
    try:
        render_showcase_suite(out_dir, ref_img, sun, tmp_dir)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    summary = {
        "layer1_chest_cards": 0,
        "layer2_clump_cards": l2_counts,
        "layer3_3d_feathers": l3_counts,
        "glb_export": glb_stats,
    }
    print("AVIAN_3LAYER_AAA_SUMMARY=" + json.dumps(summary))


if __name__ == "__main__":
    main()
