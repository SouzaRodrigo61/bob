#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TMP_DIR="/tmp/bob-runs/r7-worker-a"
OUT_DIR="${1:-/Users/rodrigosouza/Library/Application Support/orca/chat-scratch/20be8cfed94881edf31f131a146600d1/showcase/bio-surface-r7}"

mkdir -p "$TMP_DIR" "$OUT_DIR"

echo "[1/3] Compiling clay_studio.metal -> metallib..."
xcrun metal -c "$SCRIPT_DIR/clay_studio.metal" -o "$TMP_DIR/clay_studio.air"
xcrun metallib "$TMP_DIR/clay_studio.air" -o "$TMP_DIR/clay_studio.metallib"

echo "[2/3] Compiling clay_driver.mm (C++23 / Obj-C++ Metal)..."
clang++ -std=c++23 -O2 -Wall -Wextra -Wno-unused-parameter -fobjc-arc \
    "$SCRIPT_DIR/clay_driver.mm" \
    -o "$TMP_DIR/clay_driver" \
    -framework Metal -framework Foundation -framework CoreGraphics -framework ImageIO -framework UniformTypeIdentifiers

echo "[3/3] Rendering 5 Neutral Clay Studio PNGs -> $OUT_DIR ..."
"$TMP_DIR/clay_driver" --metallib "$TMP_DIR/clay_studio.metallib" --out-dir "$OUT_DIR"
