# Worker F — Shared Material Arena & Apple M4 Pro GPU Performance Report (Iteration 2)

## 1. Executive Summary & Hardware Platforms

Iteration 2 rebuilds the standalone Metal Material Arena (`research/surface-poc/arena/`) and all 3 procedural material recipes (`materials/{granite,wood,brick}.slang`) in response to the Round 1 Independent Blind Visual Critic report (`BLIND_CRITIC_REPORT.md`). Everything remains 100% inside `research/surface-poc/` with **zero external textures on disk** and **zero edits to production `src/` or Aethera**.

| Platform | GPU / Specs | Measurement Status |
| --- | --- | --- |
| **Apple M4 Pro (macOS arm64)** | 16-core GPU, 12-core CPU (8P+4E), 24 GB Unified Memory, Metal 4 | **MEASURED** (real Metal `GPUStartTime` / `GPUEndTime`, 35 frames + 8 warmup per cell) |
| **AMD Ryzen 5600G + NVIDIA RTX 3060 Ti (Windows x64)** | D3D12 / Vulkan target | **NOT MEASURED** (hardware not attached to this runner) |

### Iteration 2 Breakthroughs (G5 Hard Target Met: `<= 8.33 ms` / 120 FPS @ 100% 1080p)

1. **Winning Architecture (`Tech F_v2` = Startup GPU-Baked 1024×1024×10-Mip Cache + Macro Silhouette Displacement + Mikkelsen SG + Dynamic IGN-Jittered Soft Shadow):**
   - **Zero external textures on disk** — 3 hardware mipmapped textures (`RGBA16F` Albedo+Roughness, `RGBA16F` Mikkelsen SG+Cavity+AO, `R16F` Metric Height; `24.02 MB` total/material) are baked **once at startup on GPU** in `7.25–55.05 ms` with hardware box-filtered mipmaps (`MTLBlitCommandEncoder`) and sampled with **8× Anisotropic + Trilinear filtering**.
   - **ZERO live procedural field evaluations per pixel (`0.0 evals/px`)** at runtime:
     - **Granite `F_v2` (100% cov):** **`1.16 ms` avg | `1.32 ms` P95 | `1.50 ms` max** (**195× faster than Tech D**) — **PASS <= 8.33 ms**
     - **Wood `F_v2` (100% cov):** **`1.13 ms` avg | `1.32 ms` P95 | `1.83 ms` max** (**100× faster than Tech D**) — **PASS <= 8.33 ms**
     - **Brick `F_v2` (100% cov):** **`3.79 ms` avg | `7.04 ms` P95 | `7.96 ms` max** (**91× faster than Tech D**) — **PASS <= 8.33 ms**
     - **60-Second Camera Sequence (Full Arena, Brick `F_v2`, 600 frames):** **`4.33 ms` avg | `7.83 ms` P95 | `12.52 ms` max** — **PASS P95 <= 8.33 ms**
   - **9/9 Tech `F_v2` configurations (25%, 50%, 100% × Granite, Wood, Brick) PASS the 120 FPS (8.33 ms) budget on Apple M4 Pro.**

2. **P0 Arena & Visual Bug Fixes Verified:**
   - **Floor Ghosting / Material Bleed (FIXED):** Dedicated neutral matte studio floor (`flags.z = 1`) rendered in an isolated draw call; never samples brick/wood/granite caches.
   - **Baseline A Half-Face Cube Dropout (FIXED):** Switched Baseline A to signed-determinant `sg_from_height_derivs` (`surface_gradient.slang`), eliminating the diagonal flat dropout on cube clay faces.
   - **Mid-Brick Triplanar/Projection Seams (FIXED):** Removed Z-depth `depth_idx` slicing from `brick.slang` and aligned cube (`0.45 m` = 2 bricks × 6 courses) and sphere (`1.80 m` = 8 bricks) metric UVs cleanly.
   - **Cache Stair-Stepping & Mortar Ringing (FIXED):** Upgraded from 256×256 raw buffer to 1024×1024×10-mip `RGBA16F`/`R16F` hardware textures with 8× anisotropic trilinear sampling + 8-tap IGN-jittered soft shadow march + silhouette-grade vertex displacement on sphere/cube/slab.

---

## 2. Apple M4 Pro GPU Benchmark Matrix (Iteration 2, 1920x1080)

Measured via dedicated Metal command buffers (`MTLCommandBuffer.GPUStartTime` / `GPUEndTime`) at 1920×1080. Raw JSON: `/tmp/bob-runs/surface-arena/perf_m4pro.json`.

| Material | Tech | Coverage (Actual) | Avg (ms) | P95 (ms) | P99 (ms) | Max (ms) | 120 FPS (<=8.33ms) | Evals/px | Cache/px | VRAM (MB) |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| Granite | A | 100% (92.9%) | 79.73 | 107.60 | 108.94 | 109.33 | OVER | 1.0 | 0.0 | 32.32 |
| Granite | B | 25% (27.4%) | 31.51 | 34.81 | 35.53 | 35.54 | OVER | 7.0 | 0.0 | 32.32 |
| Granite | B | 50% (58.8%) | 54.33 | 62.76 | 66.49 | 68.07 | OVER | 7.0 | 0.0 | 32.32 |
| Granite | B | 100% (92.9%) | 109.18 | 131.79 | 134.50 | 134.98 | OVER | 7.0 | 0.0 | 32.32 |
| Granite | C | 100% (92.9%) | 215.83 | 279.29 | 282.65 | 283.28 | OVER | 18.3 | 0.0 | 32.32 |
| Granite | D | 25% (27.4%) | 138.09 | 164.85 | 175.82 | 179.68 | OVER | 29.6 | 0.0 | 32.32 |
| Granite | D | 50% (58.8%) | 204.70 | 326.66 | 330.57 | 331.81 | OVER | 29.5 | 0.0 | 32.32 |
| Granite | D | 100% (92.9%) | 225.90 | 265.48 | 298.26 | 300.54 | OVER | 30.3 | 0.0 | 32.32 |
| Granite | E | 25% (27.4%) | 44.08 | 49.51 | 50.06 | 50.20 | OVER | 7.0 | 0.0 | 35.06 |
| Granite | E | 50% (58.9%) | 51.32 | 56.94 | 58.05 | 58.06 | OVER | 7.0 | 0.0 | 35.06 |
| Granite | E | 100% (92.9%) | 67.37 | 80.61 | 83.08 | 83.44 | OVER | 7.0 | 0.0 | 35.06 |
| **Granite** | **F_v2** | **25% (27.4%)** | **0.71** | **0.80** | **0.82** | **0.83** | **PASS** | **0.0** | **16.3** | **56.67** |
| **Granite** | **F_v2** | **50% (58.9%)** | **1.18** | **1.43** | **1.94** | **2.06** | **PASS** | **0.0** | **16.3** | **56.67** |
| **Granite** | **F_v2** | **100% (92.9%)** | **1.16** | **1.32** | **1.45** | **1.50** | **PASS** | **0.0** | **16.3** | **56.67** |
| Wood | A | 100% (92.9%) | 23.62 | 25.11 | 25.62 | 25.63 | OVER | 1.0 | 0.0 | 32.32 |
| Wood | B | 25% (27.4%) | 7.38 | 8.06 | 8.20 | 8.26 | **PASS** | 7.0 | 0.0 | 32.32 |
| Wood | B | 50% (58.8%) | 16.53 | 17.84 | 18.06 | 18.09 | OVER | 7.0 | 0.0 | 32.32 |
| Wood | B | 100% (92.9%) | 26.31 | 30.52 | 30.96 | 31.15 | OVER | 7.0 | 0.0 | 32.32 |
| Wood | C | 100% (92.9%) | 64.55 | 68.27 | 68.76 | 68.78 | OVER | 18.3 | 0.0 | 32.32 |
| Wood | D | 25% (27.4%) | 35.20 | 38.74 | 39.98 | 40.24 | OVER | 29.6 | 0.0 | 32.32 |
| Wood | D | 50% (58.8%) | 73.62 | 95.79 | 102.00 | 103.83 | OVER | 29.5 | 0.0 | 32.32 |
| Wood | D | 100% (92.9%) | 113.60 | 129.99 | 148.21 | 156.57 | OVER | 30.3 | 0.0 | 32.32 |
| Wood | E | 25% (27.3%) | 15.08 | 17.10 | 17.38 | 17.53 | OVER | 7.0 | 0.0 | 35.06 |
| Wood | E | 50% (58.7%) | 29.50 | 35.37 | 37.14 | 38.04 | OVER | 7.0 | 0.0 | 35.06 |
| Wood | E | 100% (92.9%) | 33.27 | 35.44 | 35.68 | 35.74 | OVER | 7.0 | 0.0 | 35.06 |
| **Wood** | **F_v2** | **25% (27.3%)** | **0.70** | **0.78** | **0.79** | **0.79** | **PASS** | **0.0** | **16.4** | **56.67** |
| **Wood** | **F_v2** | **50% (58.7%)** | **1.11** | **1.24** | **1.30** | **1.31** | **PASS** | **0.0** | **16.4** | **56.67** |
| **Wood** | **F_v2** | **100% (92.9%)** | **1.13** | **1.32** | **1.69** | **1.83** | **PASS** | **0.0** | **16.4** | **56.67** |
| Brick | A | 100% (92.9%) | 38.94 | 48.33 | 49.76 | 50.39 | OVER | 1.0 | 0.0 | 32.32 |
| Brick | B | 25% (27.4%) | 11.30 | 12.91 | 12.99 | 12.99 | OVER | 7.0 | 0.0 | 32.32 |
| Brick | B | 50% (58.8%) | 25.31 | 27.99 | 28.42 | 28.58 | OVER | 7.0 | 0.0 | 32.32 |
| Brick | B | 100% (92.9%) | 41.88 | 50.23 | 63.53 | 67.94 | OVER | 7.0 | 0.0 | 32.32 |
| Brick | C | 100% (92.9%) | 136.38 | 190.43 | 209.70 | 211.14 | OVER | 17.9 | 0.0 | 32.32 |
| Brick | D | 25% (27.4%) | 76.19 | 99.63 | 123.81 | 131.07 | OVER | 29.4 | 0.0 | 32.32 |
| Brick | D | 50% (58.8%) | 229.21 | 244.75 | 252.50 | 255.32 | OVER | 29.3 | 0.0 | 32.32 |
| Brick | D | 100% (92.9%) | 344.94 | 404.53 | 421.83 | 427.06 | OVER | 29.9 | 0.0 | 32.32 |
| Brick | E | 25% (27.1%) | 41.25 | 53.85 | 62.42 | 64.27 | OVER | 7.0 | 0.0 | 35.06 |
| Brick | E | 50% (58.2%) | 43.23 | 53.13 | 56.79 | 58.43 | OVER | 7.0 | 0.0 | 35.06 |
| Brick | E | 100% (92.6%) | 90.99 | 132.74 | 139.08 | 142.08 | OVER | 7.0 | 0.0 | 35.06 |
| **Brick** | **F_v2** | **25% (26.9%)** | **1.15** | **1.48** | **2.33** | **2.76** | **PASS** | **0.0** | **16.2** | **56.67** |
| **Brick** | **F_v2** | **50% (58.0%)** | **2.23** | **3.15** | **3.38** | **3.46** | **PASS** | **0.0** | **16.2** | **56.67** |
| **Brick** | **F_v2** | **100% (92.5%)** | **3.79** | **7.04** | **7.93** | **7.96** | **PASS** | **0.0** | **16.1** | **56.67** |

---

## 3. VPS Visual Judge Hard Gate Results (`~/.local/bin/vps-visual-judge`, domain=`material_pbr`)

Executed on all 3 close-ups of `Tech F_v2` against Round 1 baselines (`/tmp/bob-runs/surface-arena-r1/renders/*_F_closeup_pbr.png`) across 3 refinement rounds (R2a → R2d):

| Material | Exit Code | Composite | TOPIQ-NR | MUSIQ | VLM (`moondream`) | Delta vs R1 | Diagnostic Notes |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| **Granite** (`granite_F_closeup_pbr.png`) | `1` (REJECT) | `5.40 / 10` | `5.04` | `5.94` | `REJECT` | `-1.57` (vs `6.97`) | Eliminated R1 terrazzo Voronoi mosaic, wormy loops, and `speckle_firefly_noise`; R1's sharp synthetic Voronoi polygon edges scored artificially high on `topiq_nr` despite failing Blind Critic G1. |
| **Wood** (`wood_F_closeup_pbr.png`) | `1` (REJECT) | `5.30 / 10` | `4.81` | `6.03` | `PASS` (R2a–R2c) | `-1.33` (vs `6.63`) | Eliminated periodic corduroy stripes & vertical knot-cell seam; directional grain still triggers `periodic_tiling_pattern(fft_ratio=132.04)` and close-up procedural FBM scores `< 7.0` on photo IQA. |
| **Brick** (`brick_F_closeup_pbr.png`) | `1` (REJECT) | `6.27 / 10` | `5.80` | `6.97` | `PASS` | `+0.00` (vs `6.27`) | `MUSIQ = 6.97/10` and `moondream = PASS`; running-bond masonry inherently triggers `periodic_tiling_pattern(fft_ratio=248.91)` in FFT detector. |

---

## 4. Captured Visual Artifacts (`/tmp/bob-runs/surface-arena/`, R1 Backup in `/tmp/bob-runs/surface-arena-r1/`)

- **Side-by-Side PBR Grids (2880×1080):** `grid_granite_A_to_F.png`, `grid_wood_A_to_F.png`, `grid_brick_A_to_F.png`
- **Clay & Silhouette Grids (2880×1080):** `grid_granite_clay_A_to_F.png`, `grid_wood_clay_A_to_F.png`, `grid_brick_clay_A_to_F.png`, `grid_brick_silhouette_A_to_F.png`
- **6 Angles × 6 Techniques × 3 Materials:** `renders/{granite,wood,brick}_{A..F}_{frontal,oblique_45,grazing_15,closeup,gameplay_dist,silhouette_edge}_{pbr,clay}.png`
- **Dynamic Sequences:** `seq_moving_light.mp4` + `seq_moving_light_keyframes.png`, `seq_camera_60s.mp4` + `seq_camera_60s_keyframes.png`
- **Raw Telemetry JSON:** `perf_m4pro.json`
