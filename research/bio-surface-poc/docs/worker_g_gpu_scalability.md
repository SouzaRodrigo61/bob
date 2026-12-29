# AETHERA — GPU Architecture, Scalability & Gate G6 Benchmark Protocol (Worker G)

- **Status:** Design specification (`PROVISIONAL_UNMEASURED_ARENA`) — **no arena FPS/ms claims are asserted yet.**
- **License:** MIT (clean-room design; zero proprietary runtime dependencies).
- **Target Contract:** [`../contracts/gpu_pipeline_budget.json`](../contracts/gpu_pipeline_budget.json)
- **License Audit:** [`./LICENSE_AUDIT.md`](./LICENSE_AUDIT.md)
- **Primary Local Host (Observed):** Apple M4 Pro, 24 GB unified memory (`25,769,803,776` bytes), macOS `arm64`, `slangc 2026.24.2`, `Apple clang 21.0.0`, Metal toolchain present.
- **Secondary Cross-Platform Target (Pending, Unmeasured):** AMD Ryzen 5600G + NVIDIA GeForce RTX 3060 Ti (8 GB VRAM), Windows `x64`, Direct3D 12.

---

## 1. Architectural Principles

1. **Zero proprietary runtime:** C++23 host + single-source **Slang** shaders (`.slang`) compiled to **Metal MSL**, **DXIL**, and **SPIR-V**. No Houdini, Unreal Engine, Blender, or HairWorks runtime dependencies.
2. **Rest-pose determinism & 16-byte alignment:** Follow Bob's existing `tools/slang/shared.slang` and `tools/slang/proc_plumage.slang` conventions — 16-byte aligned structs (`float4`/`uint4`) shared across CPU/GPU, rest-pose object-space evaluation (`pos_bind`), and zero shipped static PNG textures.
3. **Compute-first scalability:** Keep scene culling, LOD selection, curved geometry emission, and coverage-cache baking on the GPU so CPU frame overhead stays near `O(active_animal_groups)`.
4. **Honest measurement:** Any number without `hardware_verified: true` from an actual `G6` arena run is a **provisional target budget**, never a benchmark result.

---

## 2. Pipeline Architecture Comparison & Selection

### 2.1 Direct Procedural Rendering vs. Compute-Generated Geometry

| Dimension | Direct Procedural (Fragment/Ray/Shell) | Compute-Generated Geometry (Meshlets/Ribbons/Feathers -> VS/MS) | Recommended Role in AETHERA |
| --- | --- | --- | --- |
| **Silhouette fidelity** | Weak on grazing angles unless dense shells/raymarching are used. | Exact curved rachis, vane twist, layered overlap, clean edge silhouettes. | **Compute-generated geometry for LOD0/LOD1.** |
| **Memory footprint** | Very low buffer memory; trades VRAM for ALU every frame. | Moderate transient buffer memory (ring/arena pooled meshlets). | Pool transient buffers per LOD bucket; avoid full-crowd static expansion. |
| **ALU cost per pixel** | High on close-ups due to repeated FBM/barb/shadow queries per ray or shell. | Low-to-moderate: macro shape lives in geometry, micro-barb/iridescence in fragment shader. | **Hybrid:** macro feathers/ribbons in compute; micro-barbs/sheen/SSS in fragment. |
| **Apple M4 Pro (Metal) fit** | Tile-based deferred/TBDR can suffer register pressure on heavy loops. | Strong: compute writes compact meshlet/vertex streams directly into unified memory. | Use compute emission -> indirect vertex/mesh draw. |
| **RTX 3060 Ti (D3D12) fit** | Good for simple cards; expensive for deep ray-stepped plumage. | Strong: async/direct compute emits compact vertex/index or meshlet buffers before draw. | Same Slang compute kernels compiled to DXIL; optional mesh shader path behind capability flag. |

**Decision:** **Hybrid Compute-Generated Geometry + Analytic Fragment Micro-Structure.**
- **LOD0/LOD1:** Compute shader generates curved feather ribbons/meshlets (rachis spline + vane cards) into a pooled GPU arena buffer, consumed by vertex/mesh shader. Fragment shader evaluates sub-millimeter barbs, height blend, anisotropic sheen, and iridescence analytically.
- **LOD2/LOD3:** Anatomical shell or compact card cluster shaded from GPU-generated coverage caches.

### 2.2 GPU Instancing vs. Indirect Rendering

| Dimension | Classic GPU Instancing (`DrawIndexedInstanced`) | Indirect Rendering (`MTLIndirectCommandBuffer` / `ExecuteIndirect`) |
| --- | --- | --- |
| **CPU draw submission** | 1 draw per mesh/LOD bucket; CPU must still update counts/visibility. | Near-zero CPU involvement: GPU culling writes exact visible instance/meshlet counts and draw arguments. |
| **Per-instance LOD switching** | Requires CPU sorting into LOD buckets or wasted shader divergence. | GPU compute pass classifies each animal/patch into `LOD0..LOD3` and appends directly to the matching indirect buffer. |
| **Variable feather/ribbon density** | Rigid; awkward for per-species/per-angle density scaling. | Natural: compute writes exact vertex/index/threadgroup counts per visible patch. |
| **Metal 3 support** | Native. | Native via `MTLIndirectCommandBuffer` (ICB) + `drawIndexedPrimitives` indirect encoding. |
| **D3D12 support** | Native. | Native via `ID3D12CommandSignature` + `ExecuteIndirect` with GPU counter buffer. |

**Decision:** **GPU-Driven Indirect Rendering** (`MTLIndirectCommandBuffer` on Metal, `ExecuteIndirect` on D3D12) backed by **4 fixed LOD buckets** (`LOD0_HERO`, `LOD1_MID`, `LOD2_FAR`, `LOD3_IMPOSTOR_CACHE`). Classic instancing remains the fallback for small single-hero debug captures (`G1`).

### 2.3 GPU Culling Pipeline

Executed in a single lightweight compute pass (`gpu_cull_and_lod`, target `<= 0.25 ms` on M4 Pro for hero / `<= 0.60 ms` for 100 animals):

1. **Frustum culling:** Conservative sphere + OBB test per animal and per anatomical feather patch (body, wings, tail, crest, legs).
2. **Backface / normal-cone culling:** Per-meshlet bounding cone test against camera vector (disabled for double-sided translucent feather tips and shadow cascades where thin rims contribute).
3. **Screen-size subpixel culling:** Compute projected diameter `px_diam` in `1920x1080` pixels.
   - Skip individual barb/down meshlets when `px_diam < 1.25 px`.
   - Clamp ribbon tessellation continuously via screen-space density factor.
4. **Phase 2 optional (deferred until G6 proves need):** Hi-Z depth pyramid occlusion culling for `crowd_100` behind terrain/structures. Do **not** build Hi-Z prematurely before G6 shows occlusion bottleneck.

### 2.4 Generated Coverage Caches (Zero Static PNGs)

For distant animals (`LOD2_FAR`, `LOD3_IMPOSTOR_CACHE`), full feather geometry wastes vertex throughput and causes severe alpha overdraw/aliasing. Instead, AETHERA bakes **internal GPU coverage caches** at runtime (never committed to Git, zero shipped PNGs):

- **Contents per species/state hash (`1024x1024` atlas):**
  - Target 0: `albedo_linear.rgb + alpha_coverage.a`
  - Target 1: `tangent_normal.xy + roughness.z + baked_ao.w`
  - Target 2: `barb_flow_dir.xy + thickness.z + iridescence_mask.w`
- **Alpha-coverage preserving mip chain:** Custom Slang compute downsample that preserves perceived opacity across mip levels (prevents bald/thin silhouettes at distance).
- **Invalidation:** Triggered only when `species_dna_hash` or macro plumage state (wetness/molt/damage) changes. Zero per-frame cost on steady-state frames.
- **Memory:** ~12 MB per species atlas (RGBA8/RGBA16F mip chain), negligible inside the 24 GB M4 Pro UMA and safe inside the 8 GB RTX 3060 Ti VRAM.

### 2.5 Screen-Space LOD Strategy (`1920x1080`)

| Tier | Screen Height Fraction | Representation | Tri Budget / Animal | Meshlet Budget | Target Avg Overdraw |
| --- | --- | --- | --- | --- | --- |
| `LOD0_HERO` | `>= 35%` | Compute-generated curved feather/barb meshlets + analytic micro-shader | `120k – 320k` | `1,000 – 2,600` | `<= 2.8x` |
| `LOD1_MID` | `14% – 35%` | Reduced compute ribbons/cards + analytic shading | `32k – 96k` | `260 – 800` | `<= 2.2x` |
| `LOD2_FAR` | `5% – 14%` | Anatomical shell + runtime GPU coverage cache | `6k – 18k` | `50 – 160` | `<= 1.6x` |
| `LOD3_IMPOSTOR_CACHE` | `< 5%` | Coarse hull / directional coverage card via indirect draw | `0.4k – 2.4k` | `4 – 20` | `<= 1.2x` |

**Scalability Scenario Budgets (Provisional, Unmeasured):**

| Scenario | Animals | Typical LOD Mix (`L0/L1/L2/L3`) | Total Tris Cap | Indirect Draws Cap | M4 Pro Target FPS (Provisional) | M4 Pro P99 Cap |
| --- | --- | --- | --- | --- | --- | --- |
| `hero_1` | 1 | `1 / 0 / 0 / 0` | `320k` | `16` | **120 FPS** (`8.333 ms`) | `8.333 ms` |
| `flock_10` | 10 | `1 / 3 / 4 / 2` | `680k` | `64` | **90 FPS** (`11.111 ms`) | `11.111 ms` |
| `crowd_100` | 100 | `0 / 4 / 24 / 72` | `1.10M` | `256` | **60 FPS** (`16.667 ms`) | `16.667 ms` |

---

## 3. Data Flow Diagram

```mermaid
flowchart LR
    DNA["Species DNA + Rig State\n(16B-aligned GPU buffers)"] --> CULL["Pass 1: gpu_cull_and_lod\n(Frustum + Cone + Screen-Size)"]
    CULL -->|"LOD0/LOD1 visible patches"| GEN["Pass 2: compute_geometry_gen\n(Curved rachis + vane meshlets)"]
    CULL -->|"Skinning transforms"| DEF["Pass 3: skinning_and_deform\n(Pose + wind/jiggle deltas)"]
    GEN --> DEF
    DNA -->|"On hash change only"| CACHE["Coverage Cache Bake\n(1024x1024 GPU Atlas + Alpha Mips)"]
    DEF --> ICB["Indirect Arg Builder\n(MTL ICB / D3D12 ExecuteIndirect)"]
    CULL -->|"LOD2/LOD3 instances"| ICB
    CACHE --> SHADE["Pass 4: primary_render_shading\n(Analytic barbs + sheen + SSS)"]
    ICB --> SHADE
    SHADE --> RESOLVE["Pass 5: resolve_aa_tonemap\n(1920x1080 output + metrics)"]
```

---

## 4. Provisional Frame Budget (`1920x1080`, Isolated Hero)

| Pass | Apple M4 Pro (Metal, `120 FPS` = `8.333 ms`) | RTX 3060 Ti (D3D12, `90 FPS` = `11.111 ms`) |
| --- | --- | --- |
| `gpu_cull_and_lod` | `0.25 ms` | `0.35 ms` |
| `compute_geometry_gen` | `1.10 ms` | `1.60 ms` |
| `skinning_and_deformation` | `0.75 ms` | `1.00 ms` |
| `coverage_cache_update` (amortized) | `0.40 ms` | `0.55 ms` |
| `primary_render_shading` | `4.90 ms` | `6.40 ms` |
| `resolve_aa_and_tonemap` | `0.55 ms` | `0.70 ms` |
| Safety headroom | `0.383 ms` | `0.511 ms` |
| **Total** | **`8.333 ms`** | **`11.111 ms`** |

> All values above are **design budgets**, not measured performance.

---

## 5. Reproducible Benchmark Protocol (Gate G6)

### 5.1 Hardware Isolation Rule
1. **Run 1 — Apple M4 Pro (24 GB UMA, Metal 3):** Measured directly on this macOS host with power plugged in, no competing GPU builds, recorded with `"hardware_verified": true` only after arena execution completes.
2. **Run 2 — Ryzen 5600G + RTX 3060 Ti (8 GB VRAM, D3D12):** Executed independently on Windows `x64`. Never extrapolate M4 Pro results to RTX 3060 Ti or vice versa.

### 5.2 Exact Measurement Methods

| Metric | Metal (Apple M4 Pro) | D3D12 (RTX 3060 Ti) |
| --- | --- | --- |
| **GPU frame / pass times** | `MTLCounterSampleBuffer` (`MTLCounterStageBoundary`) per pass + `MTLCommandBuffer.gpuStartTime` / `gpuEndTime`. | `ID3D12QueryHeap` (`D3D12_QUERY_TYPE_TIMESTAMP`) resolved via `GetTimestampFrequency()`. |
| **Distribution stats** | Record all `1,000` measured frames after `120` warmup frames; report `mean`, `P95`, `P99`, `max`. | Identical statistical pipeline (`N=1,000`, `warmup=120`). |
| **Geometry / tris / meshlets** | Atomic counter buffer written by `gpu_cull_and_lod` and `compute_geometry_gen` (submitted vs post-cull). | Identical Slang atomic counter buffer. |
| **VRAM / UMA footprint** | `MTLDevice.currentAllocatedSize` + arena pool watermark tracker (`allocated` & `peak`). | `IDXGIAdapter3::QueryVideoMemoryInfo` (`CurrentUsage`) + allocator watermark tracker. |
| **Overdraw (`avg`, `p99`)** | Dedicated diagnostic pass with `uint` atomic increment per pixel (`1920x1080` R32_UINT buffer), disabled during timing runs so atomics never skew FPS. | Identical Slang atomic overdraw pass, run in a separate capture pass. |
| **Generation time (`gen_cold_ms`, `gen_incremental_ms`)** | Isolated timestamp around initial species bake + coverage cache creation (cold) and single-parameter edit (incremental). | Identical isolated timestamps. |
| **Animation / deformation (`deform_mean_ms`)** | Isolated timestamp around `skinning_and_deform` pass across a fixed 1,000-frame walk/wing-flap cycle. | Identical isolated timestamp. |

### 5.3 Execution & Pass/Fail Rules
- **Fixed camera rigs:** `hero_orbit_360`, `close_up_plumage_45deg`, `flock_diagonal_pan`, `crowd_elevated_sweep`.
- **Output artifact:** Machine-readable JSON matching `required_output_fields` in `contracts/gpu_pipeline_budget.json` (saved outside Git or in `/tmp/bob-runs/<run-id>/`, summarized into Markdown report when approved).
- **Hard fail conditions:**
  1. `render_p99_ms` exceeds scenario budget on verified hardware.
  2. `vram_peak_bytes` exceeds `hard_cap_arena_total` (`2048 MB` M4 Pro / `1800 MB` RTX 3060 Ti).
  3. `overdraw_avg` exceeds scenario budget.
  4. Any target fails `slangc` compilation across `metal`, `dxil`, or `spirv`.
  5. Unverified hardware numbers presented as measured results.

---

## 6. Minimal Isolated Native Arena (`research/bio-surface-poc/arena/`)

Designed to validate the Rooster PoC progressively across Gates **`G1 -> G2 -> G3 -> G6`** without touching Bob's production `src/`, `tools/`, or `stdlib/`.

### 6.1 Directory Layout

```text
research/bio-surface-poc/arena/
├── CMakeLists.txt                  # C++23 + Ninja build (macOS Metal active; Win32 D3D12 stub)
├── shaders/
│   ├── bio_common.slang            # 16B-aligned structs (AnimalInstance, FeatherPatch, FrameStats)
│   ├── bio_cull_lod.slang          # Frustum + normal-cone + screen-size LOD classification
│   ├── bio_gen_feathers.slang      # Compute-generated curved feather/ribbon meshlets
│   ├── bio_coverage_cache.slang    # Runtime GPU atlas bake + alpha-preserving mip downsample
│   └── bio_shade_surface.slang     # Analytic barb/sheen/iridescence + overdraw diagnostic entry
├── src/
│   ├── main.cpp                    # CLI runner (--gate G1|G2|G3|G6 --scenario hero_1|flock_10|crowd_100)
│   ├── gpu_backend.hpp             # Minimal backend abstraction (buffers, pipelines, indirect, timers)
│   ├── backend_metal.mm            # Objective-C++ / Metal 3 implementation (M4 Pro)
│   ├── backend_d3d12_stub.cpp      # Interface stub for Windows D3D12 validation (pending PC run)
│   └── bench_stats.hpp             # Mean / P95 / P99 / max + JSON report writer
└── scripts/
    └── check_slang_targets.sh      # Validates single-source .slang -> metal, dxil, spirv
```

### 6.2 Single-Source Slang Validation Command
Run before every gate milestone:

```sh
slangc shaders/bio_shade_surface.slang -target metal -entry fragMain -o /tmp/bob-runs/bio_frag.metal
slangc shaders/bio_shade_surface.slang -target dxil  -entry fragMain -profile ps_6_5 -o /tmp/bob-runs/bio_frag.dxil
slangc shaders/bio_shade_surface.slang -target spirv -entry fragMain -o /tmp/bob-runs/bio_frag.spv
```

### 6.3 Gate Progression (Rooster PoC)

| Gate | Scope | Exit Proof |
| --- | --- | --- |
| **G1** | Minimal single-rooster geometry + Metal render loop + `slangc` triple-target check | Builds with CMake/Ninja, renders hero silhouette cleanly, 0 compiler errors on Metal/DXIL/SPIR-V. |
| **G2** | Compute-generated curved feathers/ribbons + analytic micro-barbs + rest-pose stability | Close-up macro/micro continuity with zero shipped PNGs; visual check under orbit & wing articulation. |
| **G3** | Skinning/deformation + GPU culling + indirect rendering + runtime coverage cache | Seamless LOD0->LOD3 transitions, deterministic animation cost, stable coverage mip alpha. |
| **G6** | Reproducible benchmark suite (`hero_1`, `flock_10`, `crowd_100`) at `1920x1080` | Verified JSON report on M4 Pro (and separately later on RTX 3060 Ti), checked against `gpu_pipeline_budget.json`. |
