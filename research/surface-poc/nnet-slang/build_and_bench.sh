#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
POC_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORK_DIR="${1:-/tmp/bob-runs/nnet-slang}"
SHOWCASE_DIR="${2:-${WORK_DIR}}"

mkdir -p "${WORK_DIR}" "${SHOWCASE_DIR}"

echo "[1/5] Checking ZERO #if portability in nnet_decoder.slang..."
if grep -nE '^\s*#\s*(if|ifdef|ifndef|elif|endif)' "${SCRIPT_DIR}/nnet_decoder.slang"; then
  echo "ERROR: Platform #if detected in nnet_decoder.slang!" >&2
  exit 1
fi

echo "[2/5] Compiling nnet_decoder.slang (Metal 3.2, HLSL SM 6.6, SPIR-V)..."
slangc "${SCRIPT_DIR}/nnet_decoder.slang" \
  -target metal -capability metallib_3_2 \
  -o "${WORK_DIR}/nnet_decoder.metal"
xcrun -sdk macosx metal -O2 -c "${WORK_DIR}/nnet_decoder.metal" -o "${WORK_DIR}/nnet_decoder.air"
xcrun -sdk macosx metallib "${WORK_DIR}/nnet_decoder.air" -o "${WORK_DIR}/nnet_decoder.metallib"

slangc "${SCRIPT_DIR}/nnet_decoder.slang" \
  -target hlsl -profile sm_6_6 -entry cs_nnet_eval_int8_dp4a -stage compute \
  -o "${WORK_DIR}/nnet_decoder.hlsl"
slangc "${SCRIPT_DIR}/nnet_decoder.slang" \
  -target spirv -o "${WORK_DIR}/nnet_decoder.spv"

echo "[3/5] Compiling nnet_pbr_render.slang (Metal 3.2)..."
slangc "${SCRIPT_DIR}/nnet_pbr_render.slang" \
  -I "${POC_DIR}" -I "${POC_DIR}/materials" \
  -target metal -capability metallib_3_2 \
  -o "${WORK_DIR}/nnet_pbr_render.metal"
xcrun -sdk macosx metal -O2 -c "${WORK_DIR}/nnet_pbr_render.metal" -o "${WORK_DIR}/nnet_pbr_render.air"
xcrun -sdk macosx metallib "${WORK_DIR}/nnet_pbr_render.air" -o "${WORK_DIR}/nnet_pbr_render.metallib"

echo "[4/5] Compiling nnet_bench_main.mm (C++23 ObjC++ -Wall -Wextra)..."
clang++ -std=c++23 -ObjC++ -O2 -Wall -Wextra \
  "${SCRIPT_DIR}/nnet_bench_main.mm" \
  -framework Metal \
  -framework Foundation \
  -framework CoreGraphics \
  -framework ImageIO \
  -framework UniformTypeIdentifiers \
  -o "${WORK_DIR}/nnet_bench"

echo "[5/5] Running Apple M4 Pro 1080p GPU Benchmark + PBR Render..."
"${WORK_DIR}/nnet_bench" --work-dir "${WORK_DIR}" --showcase-dir "${SHOWCASE_DIR}"
