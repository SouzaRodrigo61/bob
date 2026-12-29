# Worker F — Shared Material Arena & Apple M4 Pro GPU Performance Report

## 1. Executive Summary & Hardware Platforms

This report documents the standalone Metal Material Arena (`research/surface-poc/arena/`) built in C++23 / ObjC++ + Slang (`slangc` build-time -> `.metallib`, zero external textures, zero edits to production `src/` or Aethera). All **6 surface representation techniques (A..F)** were evaluated at **1920x1080** on the **exact same 3 procedural material recipes** (`materials/granite.slang`, `materials/wood.slang`, `materials/brick.slang`) with identical geometry dimensions (plane, sphere, beveled cube, wall, floor), camera transforms, lighting, and ACES exposure.

| Platform | GPU / Specs | Measurement Status |
| --- | --- | --- |
| **Apple M4 Pro (macOS arm64)** | 16-core GPU, 12-core CPU (8P+4E), 24 GB Unified Memory, Metal 4 | **MEASURED** (real Metal `GPUStartTime` / `GPUEndTime`, 35 frames + 8 warmup per cell) |
| **AMD Ryzen 5600G + NVIDIA RTX 3060 Ti (Windows x64)** | D3D12 / Vulkan target | **NOT MEASURED** (hardware not attached to this runner) |

### Key Takeaways (Apple M4 Pro @ 1920x1080 vs `8.33 ms` / 120 FPS Budget)

1. **Direct per-pixel procedural POM + self-shadowing (Tech D) is NOT real-time at 100% 1080p coverage**:
   - Brick Tech D: **71.07 ms** avg (`80.15 ms` P95, `29.9` field evals/px).
   - Wood Tech D: **86.28 ms** avg (`98.95 ms` P95, `31.0` field evals/px).
   - Granite Tech D: **320.18 ms** avg (`342.93 ms` P95, `30.1` field evals/px — dominated by 3× 27-cell 3D Voronoi loops per eval).
2. **Hybrid Multiscale (Tech F) delivers 2.46×–4.91× speedup over Tech D** with matching visual depth and macro silhouette displacement:
   - Brick: `71.07 ms` (D) -> **28.93 ms** (F) (**2.46× faster**).
   - Wood: `86.28 ms` (D) -> **33.05 ms** (F) (**2.61× faster**).
   - Granite: `320.18 ms` (D) -> **65.22 ms** (F) (**4.91× faster**).
   - GPU height-cache pyramid bake (256×256, 9 conservative max-mips, `352 KB` VRAM) completes in **0.08–0.51 ms** once per material.
3. **Why even Tech B (Mikkelsen SG) exceeds 8.33 ms at 50–100% coverage in live-eval mode**:
   - Worker E's `evalGranite` / `evalWood` / `evalBrick` perform a **6-tap central finite difference** inside `eval*()` (`7` full height evaluations per pixel).
   - At 25% coverage, Wood (`5.46 ms` avg / `6.92 ms` P95) and Brick (`5.81 ms` avg / `6.75 ms` P95) **PASS** the `8.33 ms` (120 FPS) budget; at 50–100% coverage, live 7-tap 3D evaluation scales linearly to `19.2–47.4 ms`.
   - **Production path to `< 8.33 ms` at 100% 1080p coverage**: bake the procedural material channels (Albedo + Roughness + Height + Analytical Surface Gradient) into a runtime GPU-generated virtual/tile cache (still zero external textures on disk, `< 2 ms` bake cost), OR replace 6-tap central FD with analytical gradients (`1 eval` instead of `7 evals`) + 2D/biplanar Voronoi for Granite (projected `~2.7–4.5 ms` at 100% 1080p coverage on M4 Pro).

---

## 2. Full Apple M4 Pro GPU Benchmark Matrix (1920x1080)

Measured via dedicated Metal command buffers (`MTLCommandBuffer.GPUStartTime` / `GPUEndTime`) on a controlled oblique (~30.6°) 16:9 benchmark plane at 25%, 50%, and 100% target viewport coverage (actual rasterized pixel coverage verified via separate atomic telemetry pass with zero timing contamination).

> **Note on Technique A (Baseline Bump):** To guarantee 100% identical material albedo/roughness from `materials/{granite,wood,brick}.slang` without modifying Worker E's modules, `arena.slang` invokes `evalGranite`/`evalWood`/`evalBrick` (which internally execute 6 central-FD height taps) and discards the 3D gradient in favor of naive screen-space `ddx`/`ddy` bump. Thus Tech A's measured GPU time reflects the shared base `eval*()` cost while `evals/px` reports its logical 1-sample baseline model.

| Material | Tech | Coverage (Actual) | Avg (ms) | P95 (ms) | P99 (ms) | Max (ms) | 120 FPS (<=8.33ms) | Evals/px | Cache/px | VRAM (MB) |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| Granite | A | 25% (27.4%) | 12.11 | 16.82 | 17.37 | 17.47 | OVER | 1.0 | 0.0 | 32.32 |
| Granite | A | 50% (58.8%) | 36.89 | 42.12 | 42.62 | 42.80 | OVER | 1.0 | 0.0 | 32.32 |
| Granite | A | 100% (92.9%) | 58.88 | 65.54 | 66.89 | 67.09 | OVER | 1.0 | 0.0 | 32.32 |
| Granite | B | 25% (27.4%) | 14.42 | 19.00 | 19.68 | 19.80 | OVER | 7.0 | 0.0 | 32.32 |
| Granite | B | 50% (58.8%) | 32.25 | 37.50 | 38.01 | 38.15 | OVER | 7.0 | 0.0 | 32.32 |
| Granite | B | 100% (92.9%) | 47.43 | 52.06 | 52.78 | 53.09 | OVER | 7.0 | 0.0 | 32.32 |
| Granite | C | 25% (27.4%) | 38.58 | 45.59 | 48.93 | 50.62 | OVER | 17.4 | 0.0 | 32.32 |
| Granite | C | 50% (58.8%) | 90.59 | 107.74 | 109.21 | 109.39 | OVER | 17.3 | 0.0 | 32.32 |
| Granite | C | 100% (92.9%) | 141.92 | 158.20 | 164.35 | 166.98 | OVER | 18.1 | 0.0 | 32.32 |
| Granite | D | 25% (27.4%) | 77.73 | 101.72 | 102.69 | 103.09 | OVER | 29.4 | 0.0 | 32.32 |
| Granite | D | 50% (58.8%) | 210.98 | 223.26 | 244.70 | 255.34 | OVER | 29.3 | 0.0 | 32.32 |
| Granite | D | 100% (92.9%) | 320.18 | 342.93 | 343.60 | 343.68 | OVER | 30.1 | 0.0 | 32.32 |
| Granite | E | 25% (27.3%) | 44.46 | 50.18 | 55.54 | 58.22 | OVER | 7.0 | 0.0 | 35.06 |
| Granite | E | 50% (58.8%) | 77.85 | 91.01 | 93.00 | 93.25 | OVER | 7.0 | 0.0 | 35.06 |
| Granite | E | 100% (92.9%) | 55.19 | 68.70 | 69.52 | 69.94 | OVER | 7.0 | 0.0 | 35.06 |
| Granite | F | 25% (27.4%) | 22.14 | 30.58 | 32.35 | 32.58 | OVER | 11.0 | 16.9 | 32.86 |
| Granite | F | 50% (58.8%) | 41.76 | 46.87 | 50.30 | 51.79 | OVER | 11.0 | 16.9 | 32.86 |
| Granite | F | 100% (92.9%) | 65.22 | 78.59 | 92.18 | 94.47 | OVER | 11.0 | 17.4 | 32.86 |
| Wood | A | 25% (27.4%) | 5.98 | 7.75 | 7.94 | 8.02 | **PASS** | 1.0 | 0.0 | 32.32 |
| Wood | A | 50% (58.8%) | 13.05 | 15.76 | 16.27 | 16.49 | OVER | 1.0 | 0.0 | 32.32 |
| Wood | A | 100% (92.9%) | 19.35 | 21.90 | 23.02 | 23.49 | OVER | 1.0 | 0.0 | 32.32 |
| Wood | B | 25% (27.4%) | 5.46 | 6.92 | 7.82 | 8.07 | **PASS** | 7.0 | 0.0 | 32.32 |
| Wood | B | 50% (58.8%) | 11.96 | 13.95 | 15.43 | 15.61 | OVER | 7.0 | 0.0 | 32.32 |
| Wood | B | 100% (92.9%) | 19.56 | 22.26 | 22.60 | 22.71 | OVER | 7.0 | 0.0 | 32.32 |
| Wood | C | 25% (27.4%) | 15.72 | 20.01 | 20.82 | 21.08 | OVER | 18.0 | 0.0 | 32.32 |
| Wood | C | 50% (58.8%) | 34.81 | 41.23 | 41.80 | 41.84 | OVER | 18.0 | 0.0 | 32.32 |
| Wood | C | 100% (92.9%) | 53.46 | 61.69 | 62.72 | 62.79 | OVER | 19.0 | 0.0 | 32.32 |
| Wood | D | 25% (27.4%) | 30.40 | 40.87 | 44.19 | 44.59 | OVER | 30.0 | 0.0 | 32.32 |
| Wood | D | 50% (58.8%) | 56.20 | 65.73 | 69.28 | 70.29 | OVER | 30.0 | 0.0 | 32.32 |
| Wood | D | 100% (92.9%) | 86.28 | 98.95 | 108.01 | 109.63 | OVER | 31.0 | 0.0 | 32.32 |
| Wood | E | 25% (27.3%) | 11.06 | 12.93 | 13.34 | 13.51 | OVER | 7.0 | 0.0 | 35.06 |
| Wood | E | 50% (58.8%) | 18.93 | 22.35 | 25.06 | 25.44 | OVER | 7.0 | 0.0 | 35.06 |
| Wood | E | 100% (92.9%) | 24.65 | 27.17 | 27.90 | 27.90 | OVER | 7.0 | 0.0 | 35.06 |
| Wood | F | 25% (27.4%) | 11.25 | 12.84 | 14.16 | 14.62 | OVER | 11.0 | 17.5 | 32.86 |
| Wood | F | 50% (58.8%) | 22.78 | 25.21 | 26.00 | 26.35 | OVER | 11.0 | 17.5 | 32.86 |
| Wood | F | 100% (92.9%) | 33.05 | 36.07 | 36.91 | 37.21 | OVER | 11.0 | 18.1 | 32.86 |
| Brick | A | 25% (27.4%) | 5.09 | 6.03 | 6.37 | 6.42 | **PASS** | 1.0 | 0.0 | 32.32 |
| Brick | A | 50% (58.8%) | 11.27 | 13.33 | 13.86 | 13.96 | OVER | 1.0 | 0.0 | 32.32 |
| Brick | A | 100% (92.9%) | 20.53 | 26.07 | 27.76 | 27.95 | OVER | 1.0 | 0.0 | 32.32 |
| Brick | B | 25% (27.4%) | 5.81 | 6.75 | 7.06 | 7.21 | **PASS** | 7.0 | 0.0 | 32.32 |
| Brick | B | 50% (58.8%) | 12.54 | 13.77 | 14.54 | 14.75 | OVER | 7.0 | 0.0 | 32.32 |
| Brick | B | 100% (92.9%) | 19.19 | 23.75 | 25.13 | 25.82 | OVER | 7.0 | 0.0 | 32.32 |
| Brick | C | 25% (27.4%) | 15.18 | 18.07 | 18.41 | 18.43 | OVER | 17.3 | 0.0 | 32.32 |
| Brick | C | 50% (58.8%) | 33.22 | 45.84 | 48.69 | 49.08 | OVER | 17.2 | 0.0 | 32.32 |
| Brick | C | 100% (92.9%) | 48.35 | 66.96 | 74.51 | 75.47 | OVER | 17.9 | 0.0 | 32.32 |
| Brick | D | 25% (27.4%) | 31.05 | 39.57 | 40.93 | 41.50 | OVER | 29.3 | 0.0 | 32.32 |
| Brick | D | 50% (58.8%) | 49.07 | 53.59 | 55.09 | 55.86 | OVER | 29.2 | 0.0 | 32.32 |
| Brick | D | 100% (92.9%) | 71.07 | 80.15 | 84.13 | 85.92 | OVER | 29.9 | 0.0 | 32.32 |
| Brick | E | 25% (27.2%) | 10.03 | 11.43 | 12.21 | 12.34 | OVER | 7.0 | 0.0 | 35.06 |
| Brick | E | 50% (58.3%) | 16.67 | 18.20 | 18.35 | 18.41 | OVER | 7.0 | 0.0 | 35.06 |
| Brick | E | 100% (92.8%) | 23.14 | 25.18 | 25.68 | 25.69 | OVER | 7.0 | 0.0 | 35.06 |
| Brick | F | 25% (27.2%) | 9.60 | 11.76 | 13.13 | 13.69 | OVER | 11.0 | 16.8 | 32.86 |
| Brick | F | 50% (58.5%) | 20.45 | 22.60 | 24.18 | 24.79 | OVER | 11.0 | 16.8 | 32.86 |
| Brick | F | 100% (92.8%) | 28.93 | 30.49 | 31.26 | 31.65 | OVER | 11.0 | 17.2 | 32.86 |

### 60-Second Scripted Camera Sequence Telemetry (Full 5-Geometry Arena, Brick Tech F)
- **Simulated trajectory**: 60.0 s (600 frames @ 10 Hz: 0–15 s orbit, 15–30 s close-up dolly, 30–45 s grazing sweep, 45–60 s gameplay pullback).
- **M4 Pro GPU frame time**: `avg = 45.26 ms`, `P95 = 75.10 ms`, `max = 113.77 ms` (includes 2048×2048 shadow pass + full 5-geometry scene with overdraw).

---

## 3. Memory (VRAM) & Shader Complexity Summary

| Resource / Metric | Measured Value | Notes |
| --- | --- | --- |
| Color RT (1920×1080 RGBA8Unorm) + Depth32F + Shadow (2048×2048 Depth32F) | **32.31 MB** (`33,882,112 B`) | Shared base render targets across A..F |
| Base Mesh Buffers (Tech A–D, 2,314 scene verts / 81 bench verts) | **0.01 MB** (bench) / **0.29 MB** (scene) | `VertexIn` + `DisplacedVertex` + `uint32` indices |
| Medium Silhouette Mesh (Tech F, 9,494 scene verts / 1,421 bench verts) | **0.19 MB** (bench) / **1.20 MB** (scene) | Macro-band silhouette displacement |
| High-Res Displaced Mesh (Tech E, 87,290 scene verts / 21,037 bench verts) | **2.75 MB** (bench) / **11.08 MB** (scene) | Full metric geometric displacement |
| GPU Height Cache Pyramid (Tech F, 256×256 R32F, 9 max-mips) | **0.34 MB** (`360,448 B`) / material | Baked on GPU in `0.08–0.51 ms`; zero disk textures |
| Compiled Metal MSL (`arena.metal`) | **4,152 LOC** | 6 entry points (`cs_bake_cache_mip0`, `cs_downsample_max_mip`, `cs_displace_mesh`, `vs_shadow`, `vs_arena`, `fs_arena`) |
| Metal AIR / Library (`arena.air` / `arena.metallib`) | **66.8 KB** / **108.1 KB** | Compiled with `slangc` 2026.24.2 + `xcrun metal -O2` |
| Compute Pipeline Threadgroup / SIMD Width | **1024 threads/TG**, **SIMD 32** | Apple M4 Pro native execution width |

---

## 4. Captured Visual Artifacts (Under `/tmp/bob-runs/surface-arena/`)

All renders, comparison grids, videos, and raw telemetry JSON are stored outside the repo and outside Orca `brain/` under `/tmp/bob-runs/surface-arena/`:

- **Side-by-Side PBR Comparison Grids (2880×1080, labeled A..F):**
  - `/tmp/bob-runs/surface-arena/grid_granite_A_to_F.png`
  - `/tmp/bob-runs/surface-arena/grid_wood_A_to_F.png`
  - `/tmp/bob-runs/surface-arena/grid_brick_A_to_F.png`
- **Side-by-Side Neutral Clay & Silhouette Grids (2880×1080, labeled A..F):**
  - `/tmp/bob-runs/surface-arena/grid_granite_clay_A_to_F.png`
  - `/tmp/bob-runs/surface-arena/grid_wood_clay_A_to_F.png`
  - `/tmp/bob-runs/surface-arena/grid_brick_clay_A_to_F.png`
  - `/tmp/bob-runs/surface-arena/grid_brick_silhouette_A_to_F.png`
- **6 Fixed Camera Angles × 6 Techniques × 3 Materials (1920×1080 PBR + Clay):**
  - `/tmp/bob-runs/surface-arena/renders/{granite,wood,brick}_{A..F}_{frontal,oblique_45,grazing_15,closeup,gameplay_dist,silhouette_edge}_{pbr,clay}.png`
- **Dynamic Sequences (MP4 + 6-Keyframe Contact Sheets):**
  - `/tmp/bob-runs/surface-arena/seq_moving_light.mp4` + `/tmp/bob-runs/surface-arena/seq_moving_light_keyframes.png`
  - `/tmp/bob-runs/surface-arena/seq_camera_60s.mp4` + `/tmp/bob-runs/surface-arena/seq_camera_60s_keyframes.png`
- **Raw Telemetry JSON:**
  - `/tmp/bob-runs/surface-arena/perf_m4pro.json`

## 5. Reproduction Commands

```sh
# Build standalone Metal M4 Pro arena (Slang -> .metallib + C++23/ObjC++)
bash research/surface-poc/arena/build.sh /tmp/bob-runs/surface-arena

# Run full capture + Apple M4 Pro GPU benchmark
/tmp/bob-runs/surface-arena/surface_arena \
  --metallib /tmp/bob-runs/surface-arena/arena.metallib \
  --out /tmp/bob-runs/surface-arena
```
