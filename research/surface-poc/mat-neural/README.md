# Plumb MatDetail-MLP — Universal Residual Neural Material Shader

Zero-PNG, 100% `.slang` + `.mat.nn` (`<= 64 KB` CC0) residual neural detail layer for Bob `.mat.pipe` materials.

## Architecture (`mat_neural_residual.slang`, MIT)
- **MicroRelief-MLP** (`8->8->7` SIREN, 135 params, 270 B FP16 `<= 48 KB`):
  - Register-resident `float4` SIMD + hardware `f16tof32` in a single `ConstantBuffer<MatNeuralCB>`.
  - Non-periodic UV warp + incommensurate irrational multi-scale Fourier harmonics (`1.37`, `3.73`, `13.19`, `17.41`) with NeuMIP-style `mip_lod` Integrated Positional Encoding (`IPE`) attenuation to prevent far shimmering and break 2D FFT tiling periodicity.
  - Outputs bounded `(delta_albedo, delta_normal_xy, delta_roughness, delta_ao)`.
- **OpticsBRDF-MLP** (`8->4->4` LeakyReLU, 56 params, 112 B FP16 `<= 16 KB`):
  - Inputs `(NdotV, NdotL, HdotT, base_rough, sheen_id, grazing, NdotV*NdotL, 1-base_rough)`.
  - Outputs bounded grazing-angle `(delta_spec, delta_sheen)`.
- **Targets**: Metal MSL + AIR, Vulkan SPIR-V 1.5, D3D12 HLSL SM 6.0, CPU `shader-sharedlib`.

## Binary Format (`.mat.nn`, CC0-1.0 weights)
- 64-byte header (`magic="MTNN"`, `version=1`, `flags=1` FP16, IEEE `CRC32`, dims, `siren_w0`, defaults) + 384-byte FP16 payload = **448 bytes (0.44 KB << 64 KB budget)**.
- Pilot bundles in `weights/`:
  - `weights/wood_oak_detail.mat.nn` (448 B CC0)
  - `weights/brick_wall_detail.mat.nn` (448 B CC0)

## `.mat.pipe` Directive (Backwards-Compatible)
```text
material("oak_floor_neural")
  |> base("wood", tint=#af7a52, scale=1.000, rough_bias=0.009, seed=77)
  |> neural_detail(weights="mat-neural/weights/wood_oak_detail.mat.nn", strength=0.85, mip_fade=0.45)
```

## Usage
```bash
# Train a .mat.nn residual bundle against a CC0 DSLR reference
python3 research/surface-poc/mat-neural/train_mat_detail.py \
  --archetype wood \
  --ref ~/.cache/bob-refs/patterns/ref_wood_oak_macro.jpg \
  --recipe research/surface-poc/mat_pipe/catalog/rooms/quarto_assoalho_carvalho.mat.pipe \
  --out /tmp/bob-runs/wood_detail.mat.nn

# Live 1080p Metal Arena showcase with MatDetail-MLP
python3 research/surface-poc/mat_pipe/mat_cook.py \
  research/surface-poc/mat_pipe/catalog/rooms/quarto_assoalho_carvalho.mat.pipe \
  --out /tmp/bob-runs/wood_show --res 2048 --showcase \
  --nn-weights research/surface-poc/mat-neural/weights/wood_oak_detail.mat.nn
```
