#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
TMP_DIR="/tmp/bob-runs/bio-arena"
mkdir -p "$TMP_DIR"

echo "[1/4] Compiling Slang -> Metal MSL & SPIR-V (cross-API validation)..."
slangc "$ROOT_DIR/research/bio-surface-poc/shaders/bio_lighting_candidates.slang" \
    -target spirv -entry cs_eval_candidates -o "$TMP_DIR/bio_lighting_candidates.spv"
slangc "$ROOT_DIR/research/bio-surface-poc/arena/shaders/atlas_bake.slang" \
    -target spirv -entry cs_bake_feather_atlas -entry cs_bake_surface_atlas -o "$TMP_DIR/atlas_bake.spv"
slangc "$ROOT_DIR/research/bio-surface-poc/arena/shaders/atlas_bake.slang" \
    -target metal -entry cs_bake_feather_atlas -entry cs_bake_surface_atlas -o "$TMP_DIR/atlas_bake.metal"
slangc "$ROOT_DIR/research/bio-surface-poc/arena/shaders/arena_bio.slang" \
    -I "$ROOT_DIR/research/bio-surface-poc/shaders" \
    -target spirv -entry vs_shadow -entry vs_main -entry fs_main -o "$TMP_DIR/arena_bio.spv"
slangc "$ROOT_DIR/research/bio-surface-poc/arena/shaders/arena_bio.slang" \
    -I "$ROOT_DIR/research/bio-surface-poc/shaders" \
    -target metal -entry vs_shadow -entry vs_main -entry fs_main -o "$TMP_DIR/arena_bio.metal"

echo "[2/4] Compiling Metal MSL -> metallib..."
xcrun metal -c "$TMP_DIR/atlas_bake.metal" -o "$TMP_DIR/atlas_bake.air"
xcrun metallib "$TMP_DIR/atlas_bake.air" -o "$TMP_DIR/atlas_bake.metallib"
xcrun metal -c "$TMP_DIR/arena_bio.metal" -o "$TMP_DIR/arena_bio.air"
xcrun metallib "$TMP_DIR/arena_bio.air" -o "$TMP_DIR/arena_bio.metallib"

echo "[3/4] Compiling C++23 / Objective-C++ Metal Arena..."
clang++ -std=c++23 -O2 -Wall -Wextra -Wno-unused-parameter -fobjc-arc \
    "$ROOT_DIR/research/bio-surface-poc/arena/src/metal_arena.mm" \
    -o "$TMP_DIR/bio_arena" \
    -framework Metal -framework Foundation -framework CoreGraphics -framework ImageIO -framework UniformTypeIdentifiers

echo "[4/4] Running Arena (Startup 2048px GPU Atlas Bake + G1 + G2 + G6)..."
"$TMP_DIR/bio_arena" --metallib "$TMP_DIR/arena_bio.metallib" --bake-metallib "$TMP_DIR/atlas_bake.metallib" "$@"
