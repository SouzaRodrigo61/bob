# Bob Neural Engine (`.nnet` v1) — Slang Block-16 INT8 + `groupshared` + `dp4a` Pilot

MIT / Apache-2.0. Zero PNGs and zero binary `.nnet` artifacts committed to git (generated on demand under `/tmp/bob-runs/nnet-slang`).

## Components
- `nnet_format.py`: Binary `.nnet` v1 codec & Block-16 INT8 + FP16-scale quantizer (`4,608 B` per `64x64` matrix = `-71.88%` VRAM vs FP32, `RMSE <= 0.01`, `0 NaN/Inf`, strict magic/version/CRC32/bounds/`isfinite` validation).
- `nnet_decoder.slang`: **ZERO `#if`** portable GPU compute decoder (`slangc 2026.24.2`):
  - Cooperative 1× per-threadgroup weight load into `groupshared` memory (`GroupMemoryBarrierWithGroupSync()`, zero VRAM cache misses inside the `K=2..3` residual loops).
  - Hardware `dot4add_i8packed` (`dp4a`) in Looped Residual MLP (`16 -> 32`, `K=2` Pre-LayerNorm, residual scale `1/sqrt(K)`, `32 -> 8`) + 4-level Block-16 INT8 HashGrid (`4 x 512 x 2`).
  - Verified with 0 errors across:
    - `slangc nnet_decoder.slang -target metal -capability metallib_3_2` (+ `xcrun -sdk macosx metal -O2` -> `.air` -> `.metallib`)
    - `slangc nnet_decoder.slang -target hlsl -profile sm_6_6 -entry cs_nnet_eval_int8_dp4a -stage compute` (emits native `dot4add_i8packed`)
    - `slangc nnet_decoder.slang -target spirv`
- `train_nnet_pbr.py`: PyTorch MPS/CPU trainer with **Composite Loss** (`L1 + Normal Angular + 2D Sobel Gradient`) + Block-16 INT8 QAT (STE), exporting a **6,960 B (6.80 KB)** `.nnet` bundle (`-71.12%` VRAM vs FP32).
- `granite_basalt_nnet.mat.pipe`: `< 1 KB` neural PBR material recipe coupling frozen `materials/granite.slang` + `.nnet` residual.
- `nnet_pbr_render.slang` & `nnet_bench_main.mm`: Apple M4 Pro Metal GPU benchmark (`FP32` vs `FP16` vs `.nnet` Block-16 INT8 + `groupshared` + `dp4a`) and 1080p PBR renderer.
- `test_nnet_slang.py`: Unit, portability, and hygiene test suite.

## Reproduce
```bash
uv run --python 3.12 --with torch --with numpy python research/surface-poc/nnet-slang/train_nnet_pbr.py --out-dir /tmp/bob-runs/nnet-slang
bash research/surface-poc/nnet-slang/build_and_bench.sh /tmp/bob-runs/nnet-slang /tmp/bob-runs/nnet-slang
python3 research/surface-poc/nnet-slang/test_nnet_slang.py
```
