# Plumb Compact Neural Material Runtime (`.nnet` Block-16 INT8 + Bare-Metal C++23 Trainer)

Zero-PNG, 100% `.slang` + `.nnet` (**2,848 B / 2.78 KB** CC0-1.0) residual neural detail layer for Bob `.mat.pipe` materials.

## Architecture (`nnet_int8_decoder.slang`, MIT)
- **Looped Residual MLP** (`16->32->[Pre-LN + 32->32 SIREN]*K->8`, `K=2..3`, `1/sqrt(K)`):
  - Block-16 INT8 weights (`18 B / 16 weights = -71.875%` vs FP32) + `dot4add_i8packed` (`dp4a`) + cooperative `groupshared` load + `GroupMemoryBarrierWithGroupSync()`.
  - Non-periodic UV warp + multi-scale irrational Fourier harmonics with NeuMIP `mip_lod` IPE attenuation.
- **OpticsBRDF-MLP** (`8->4->4` LeakyReLU, 56 FP16 params = 112 B) evaluated live per fragment.
- **Targets**: Metal 3.2 (`metallib_3_2` + AIR), DXIL/HLSL SM 6.6, Vulkan SPIR-V 1.5, CPU `shader-sharedlib`.

## Bare-Metal C++23 Trainer (`mat_nnet_train.cpp`, MIT)
- Zero Python/PyTorch/NumPy training loops, zero external dependencies.
- Compiles cleanly with `clang++ -O3 -std=c++23 -Wall -Wextra` (0 warnings).
- Forward + analytical backward + AdamW + QAT Block-16 INT8 + composite L1 / Normal Angular / Sobel Gradient / Local SSIM loss -> exports verified 2,848 B `.nnet` (magic `NNET`, IEEE CRC32, 0 NaN/Inf).

## `.mat.pipe` Directive
```text
material("paredao_basalto_escuro")
  |> base("granite", tint=#fffbd7, scale=1.000, rough_bias=-0.046, seed=67)
  |> neural_detail(weights="mat-neural/weights/granite_detail.nnet", strength=0.85, mip_fade=0.45)
```
