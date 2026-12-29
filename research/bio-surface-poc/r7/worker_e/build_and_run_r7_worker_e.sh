#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKER_B_DIR="$(cd "$SCRIPT_DIR/../worker_b" && pwd)"
TMP_DIR="/tmp/bob-runs/r7-worker-e"
OUT_DIR="${1:-/Users/rodrigosouza/Library/Application Support/orca/chat-scratch/20be8cfed94881edf31f131a146600d1/showcase/bio-surface-r7}"
R6_REF="/Users/rodrigosouza/Library/Application Support/orca/chat-scratch/20be8cfed94881edf31f131a146600d1/showcase/bio-surface-poc/g2_cap_10_feet_comb_beak.png"

mkdir -p "$TMP_DIR" "$OUT_DIR"

echo "[1/4] Compiling Slang -> SPIR-V & Metal MSL (cross-API validation)..."
slangc "$SCRIPT_DIR/skin_extremities_r7.slang" \
    -target spirv -entry cs_bake_skin_atlas_r7 \
    -o "$TMP_DIR/skin_bake_r7.spv"
slangc "$SCRIPT_DIR/skin_extremities_r7.slang" \
    -target spirv -entry vs_shadow_r7 -entry vs_extremities_r7 -entry fs_extremities_r7 -entry vs_cornea_r7 -entry fs_cornea_r7 \
    -o "$TMP_DIR/skin_render_r7.spv"

slangc "$SCRIPT_DIR/skin_extremities_r7.slang" \
    -target metal -entry cs_bake_skin_atlas_r7 \
    -o "$TMP_DIR/skin_bake_r7.metal"
slangc "$SCRIPT_DIR/skin_extremities_r7.slang" \
    -target metal -entry vs_shadow_r7 -entry vs_extremities_r7 -entry fs_extremities_r7 -entry vs_cornea_r7 -entry fs_cornea_r7 \
    -o "$TMP_DIR/skin_render_r7.metal"

slangc "$WORKER_B_DIR/feather_atlas_r7.slang" \
    -target metal -entry cs_bake_feather_atlas_r7 \
    -o "$TMP_DIR/feather_atlas_r7.metal"

echo "[2/4] Compiling Metal MSL -> metallib..."
xcrun metal -c "$TMP_DIR/skin_bake_r7.metal" -o "$TMP_DIR/skin_bake_r7.air"
xcrun metallib "$TMP_DIR/skin_bake_r7.air" -o "$TMP_DIR/skin_bake_r7.metallib"

xcrun metal -c "$TMP_DIR/skin_render_r7.metal" -o "$TMP_DIR/skin_render_r7.air"
xcrun metallib "$TMP_DIR/skin_render_r7.air" -o "$TMP_DIR/skin_render_r7.metallib"

xcrun metal -c "$TMP_DIR/feather_atlas_r7.metal" -o "$TMP_DIR/feather_atlas_r7.air"
xcrun metallib "$TMP_DIR/feather_atlas_r7.air" -o "$TMP_DIR/feather_atlas_r7.metallib"

echo "[3/4] Compiling C++23 / Objective-C++ Metal Studio Renderer..."
clang++ -std=c++23 -O2 -Wall -Wextra -Wno-unused-parameter -fobjc-arc \
    "$SCRIPT_DIR/head_feet_studio_r7.mm" \
    -o "$TMP_DIR/head_feet_studio_r7" \
    -framework Metal -framework Foundation -framework CoreGraphics -framework ImageIO -framework UniformTypeIdentifiers

echo "[4/4] Running Studio Renderer (2x 2048px GPU-Baked Atlases + 4x MSAA + 2048 PCF + AgX)..."
"$TMP_DIR/head_feet_studio_r7" \
    --skin-bake-metallib "$TMP_DIR/skin_bake_r7.metallib" \
    --skin-render-metallib "$TMP_DIR/skin_render_r7.metallib" \
    --feather-bake-metallib "$TMP_DIR/feather_atlas_r7.metallib" \
    --r6-ref "$R6_REF" \
    --out-dir "$OUT_DIR"
