#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R7_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
TMP_DIR="/tmp/bob-runs/r7-integrated"
OUT_DIR="${1:-/Users/rodrigosouza/Library/Application Support/orca/chat-scratch/20be8cfed94881edf31f131a146600d1/showcase/bio-surface-r7}"
R6_REF="/Users/rodrigosouza/Library/Application Support/orca/chat-scratch/20be8cfed94881edf31f131a146600d1/showcase/bio-surface-poc/g2_cap_05_three_quarter.png"
BENCH_JSON="$R7_DIR/benchmarks/r6_vs_r7_m4_pro.json"

mkdir -p "$TMP_DIR" "$OUT_DIR" "$R7_DIR/benchmarks"

echo "[1/4] Compiling Slang -> SPIR-V & Metal MSL (cross-API validation)..."
slangc "$R7_DIR/worker_b/feather_atlas_r7.slang" \
    -target spirv -entry cs_bake_feather_atlas_r7 \
    -o "$TMP_DIR/feather_atlas_r7.spv"
slangc "$R7_DIR/worker_b/feather_atlas_r7.slang" \
    -target metal -entry cs_bake_feather_atlas_r7 \
    -o "$TMP_DIR/feather_atlas_r7.metal"

slangc "$R7_DIR/worker_e/skin_extremities_r7.slang" \
    -target spirv -entry cs_bake_skin_atlas_r7 \
    -o "$TMP_DIR/skin_bake_r7.spv"
slangc "$R7_DIR/worker_e/skin_extremities_r7.slang" \
    -target metal -entry cs_bake_skin_atlas_r7 \
    -o "$TMP_DIR/skin_bake_r7.metal"

slangc "$SCRIPT_DIR/bio_shading_r7.slang" \
    -target spirv \
    -entry vs_sky_r7 -entry fs_sky_r7 \
    -entry vs_shadow_mesh_r7 \
    -entry vs_shadow_feather_r7 -entry fs_shadow_feather_r7 \
    -entry vs_mesh_r7 -entry fs_mesh_r7 \
    -entry vs_cornea_r7 -entry fs_cornea_r7 \
    -entry vs_feather_r7 -entry fs_feather_r7 \
    -o "$TMP_DIR/bio_shading_r7.spv"

slangc "$SCRIPT_DIR/bio_shading_r7.slang" \
    -target metal \
    -entry vs_sky_r7 -entry fs_sky_r7 \
    -entry vs_shadow_mesh_r7 \
    -entry vs_shadow_feather_r7 -entry fs_shadow_feather_r7 \
    -entry vs_mesh_r7 -entry fs_mesh_r7 \
    -entry vs_cornea_r7 -entry fs_cornea_r7 \
    -entry vs_feather_r7 -entry fs_feather_r7 \
    -o "$TMP_DIR/bio_shading_r7.metal"

echo "[2/4] Compiling Metal MSL -> metallib..."
xcrun metal -c "$TMP_DIR/feather_atlas_r7.metal" -o "$TMP_DIR/feather_atlas_r7.air"
xcrun metallib "$TMP_DIR/feather_atlas_r7.air"   -o "$TMP_DIR/feather_atlas_r7.metallib"
xcrun metal -c "$TMP_DIR/skin_bake_r7.metal"     -o "$TMP_DIR/skin_bake_r7.air"
xcrun metallib "$TMP_DIR/skin_bake_r7.air"       -o "$TMP_DIR/skin_bake_r7.metallib"
xcrun metal -c "$TMP_DIR/bio_shading_r7.metal"   -o "$TMP_DIR/bio_shading_r7.air"
xcrun metallib "$TMP_DIR/bio_shading_r7.air"     -o "$TMP_DIR/bio_shading_r7.metallib"

echo "[3/4] Compiling C++23 / Objective-C++ Integrated R7 Studio Driver..."
clang++ -std=c++23 -O2 -Wall -Wextra -Wno-unused-parameter -fobjc-arc \
    "$SCRIPT_DIR/integrated_studio_r7.mm" \
    -o "$TMP_DIR/integrated_studio_r7" \
    -framework Metal -framework Foundation -framework CoreGraphics -framework ImageIO -framework UniformTypeIdentifiers

echo "[4/4] Running R7 Integrated Gate G5 (7 PNGs @ 1920x1080 4x MSAA) & Gate G7 Benchmark..."
"$TMP_DIR/integrated_studio_r7" \
    --feather-bake "$TMP_DIR/feather_atlas_r7.metallib" \
    --skin-bake "$TMP_DIR/skin_bake_r7.metallib" \
    --bio-shading "$TMP_DIR/bio_shading_r7.metallib" \
    --r6-ref "$R6_REF" \
    --bench-json "$BENCH_JSON" \
    --out-dir "$OUT_DIR"
