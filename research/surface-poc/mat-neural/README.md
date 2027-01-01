# Plumb MatDetail-MLP — Universal Residual Neural Material Shader

Zero-PNG, 100% `.slang` + `.mat.nn` (`<= 64 KB` CC0) residual neural detail layer for Bob `.mat.pipe` materials.

## Architecture (`mat_neural_residual.slang`, MIT)
- **MicroRelief-MLP** (`16->56->56->56->7` SIREN, 7,735 params, **15.11 KB FP16** `<= 48 KB`):
  - Non-periodic UV warp + multi-scale irrational Fourier harmonics (`1.0`, `2.0`, `3.73`, `7.19`, `13.73`, `17.41`) with NeuMIP-style `mip_lod` IPE attenuation to prevent far shimmering and break 2D FFT tiling periodicity.
  - Evaluated on Metal GPU into private VRAM mipmapped residual maps (`cs_eval_micro_relief`, zero PNGs on disk) and sampled per-fragment with non-periodic UV warp + `mip_lod` fade.
- **OpticsBRDF-MLP** (`8->4->4` LeakyReLU, 56 params, 112 B FP16 `<= 16 KB`):
  - Register-resident `float4` SIMD + hardware `f16tof32` in a 128-byte `ConstantBuffer<MatOpticsCB>` evaluated live per fragment in `fs_arena`.
- **Targets**: Metal MSL + AIR, Vulkan SPIR-V 1.5, D3D12 HLSL SM 6.0, CPU `shader-sharedlib`.

## Binary Format (`.mat.nn`, CC0-1.0 weights)
- 64-byte header (`magic="MTNN"`, `version=1`, `flags=1` FP16, IEEE `CRC32`, dims, `siren_w0`, defaults) + 15,584-byte FP16 payload = **15,648 bytes (15.28 KB << 64 KB budget)**.
- Pilot bundles in `weights/`:
  - `weights/wood_oak_detail.mat.nn` (15,648 B / 15.28 KB CC0)
  - `weights/brick_wall_detail.mat.nn` (15,648 B / 15.28 KB CC0)

## `.mat.pipe` Directive (Backwards-Compatible)
```text
material("oak_floor_neural")
  |> base("wood", tint=#af7a52, scale=1.000, rough_bias=0.009, seed=77)
  |> neural_detail(weights="mat-neural/weights/wood_oak_detail.mat.nn", strength=0.90, mip_fade=0.45)
```
