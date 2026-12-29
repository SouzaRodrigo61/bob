#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKER_B_DIR="$SCRIPT_DIR/../worker_b"
TMP_DIR="/tmp/bob-runs/r7-worker-c"
OUT_DIR="${1:-/Users/rodrigosouza/Library/Application Support/orca/chat-scratch/20be8cfed94881edf31f131a146600d1/showcase/bio-surface-r7}"

mkdir -p "$TMP_DIR" "$OUT_DIR"

echo "[1/4] Compiling Slang -> SPIR-V & Metal MSL (cross-API validation)..."
slangc "$WORKER_B_DIR/feather_atlas_r7.slang" \
    -target spirv -entry cs_bake_feather_atlas_r7 \
    -o "$TMP_DIR/feather_atlas_r7.spv"
slangc "$WORKER_B_DIR/feather_atlas_r7.slang" \
    -target metal -entry cs_bake_feather_atlas_r7 \
    -o "$TMP_DIR/feather_atlas_r7.metal"

slangc "$SCRIPT_DIR/groom_studio_r7.slang" \
    -target spirv \
    -entry vs_shadow_anatomy \
    -entry vs_shadow_feather -entry fs_shadow_feather \
    -entry vs_anatomy_r7 -entry fs_anatomy_r7 \
    -entry vs_feather_r7 -entry fs_feather_r7 \
    -o "$TMP_DIR/groom_studio_r7.spv"

slangc "$SCRIPT_DIR/groom_studio_r7.slang" \
    -target metal \
    -entry vs_shadow_anatomy \
    -entry vs_shadow_feather -entry fs_shadow_feather \
    -entry vs_anatomy_r7 -entry fs_anatomy_r7 \
    -entry vs_feather_r7 -entry fs_feather_r7 \
    -o "$TMP_DIR/groom_studio_r7.metal"

echo "[2/4] Compiling Metal MSL -> metallib..."
xcrun metal -c "$TMP_DIR/feather_atlas_r7.metal" -o "$TMP_DIR/feather_atlas_r7.air"
xcrun metallib "$TMP_DIR/feather_atlas_r7.air" -o "$TMP_DIR/feather_atlas_r7.metallib"
xcrun metal -c "$TMP_DIR/groom_studio_r7.metal" -o "$TMP_DIR/groom_studio_r7.air"
xcrun metallib "$TMP_DIR/groom_studio_r7.air" -o "$TMP_DIR/groom_studio_r7.metallib"

echo "[3/4] Compiling C++23 / Objective-C++ Metal Groom Studio Driver..."
clang++ -std=c++23 -O2 -Wall -Wextra -Wno-unused-parameter -fobjc-arc \
    "$SCRIPT_DIR/groom_studio_r7.mm" \
    -o "$TMP_DIR/groom_studio_r7" \
    -framework Metal -framework Foundation -framework CoreGraphics -framework ImageIO -framework UniformTypeIdentifiers

echo "[4/4] Running R7 Gate G3 Groom Studio (2048px GPU-Baked Atlas + 4x MSAA + 2048 PCF Shadows -> 6 PNGs)..."
"$TMP_DIR/groom_studio_r7" \
    --bake-metallib "$TMP_DIR/feather_atlas_r7.metallib" \
    --studio-metallib "$TMP_DIR/groom_studio_r7.metallib" \
    --out-dir "$OUT_DIR"
