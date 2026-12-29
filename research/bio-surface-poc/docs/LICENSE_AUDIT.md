# AETHERA — License & Clean-Room Compliance Audit (Gate G0)

- **Scope:** Procedural Biological Surface System (`research/bio-surface-poc/`)
- **Target Repo License Boundary:** 100% **MIT / Apache-2.0 / CC0-1.0** (matching [`../../../ARCHITECTURE.md`](../../../ARCHITECTURE.md)).
- **Audit Date:** 2026-12-29
- **Strictly Forbidden:**
  - Any Houdini, Unreal Engine, Blender, or NVIDIA HairWorks runtime/SDK dependency.
  - Any SMPL / SMPL-X models, weights, meshes, or derived parameters.
  - Any GPL / LGPL / AGPL or Non-Commercial (NC) code, shaders, datasets, or media.
  - Any copied studio code, proprietary shader source, or committed heavy binary assets.

> **Disclaimer:** This document is a technical engineering clean-room audit to enforce Bob's repository compliance policy, not formal legal counsel.

---

## 1. Mandatory 10-Reference Audit Matrix

| # | Reference | Status | Free Mathematical Theory / Public Concepts (Allowed) | Forbidden Proprietary Code / Assets / Licenses | Our Clean-Room Implementation (100% MIT / Apache-2.0) |
| --- | --- | --- | --- | --- | --- |
| 1 | **Pixar — *Hoppers* (2026)** | **CONCEPT ONLY** | High-level production principles discussed publicly (procedural organic grooming, hierarchical macro-to-micro layering, stylization/biological plausibility balance). | Any Pixar proprietary RenderMan shaders, USD assets, internal grooming tools, screenshots/frames, or unreleased internal algorithms/code. | Independent C++23 + Slang parametric layer stack driven by species DNA structs (MIT). |
| 2 | **Disney — *Zootopia* (2016)** | **CONCEPT ONLY** | Published high-level ideas on fur/plumage clump hierarchy, silhouette-preserving grooming, soft light transmission, and artistic color breakup across regions. | Disney proprietary *Tonic* / *XGen*-derived pipelines, character assets, textures, studio shader code, and copyrighted movie frames. | Independent procedural clump/barb field and transmittance approximation written from scratch in Slang (MIT). |
| 3 | **SideFX Houdini** | **CONCEPT ONLY** | General mathematical concepts of procedural graph composition, curve-guided scattering, attribute transfer, and groom/feather separation of concerns. | SideFX Houdini Engine / HDK binaries, `.hip`/`.hda`/`.bgeo` runtime loaders, VEX/OpenCL proprietary snippets, or Houdini-license-gated tooling. | Zero Houdini runtime or file dependencies; pure C++23/Slang compute kernels and JSON/Rattle DNA contracts (MIT). |
| 4 | **Chen et al. (2002)** *(Real-time hair/fur/volume & volumetric/shell texture literature)* | **THEORY ALLOWED** | Mathematical modeling of volumetric/layered fiber density, directional transmittance, and real-time multi-layer attenuation approximations published in open academic literature. | Any copyrighted reference implementation code without an explicit MIT/Apache-2.0/CC0 license, or bundled proprietary demo assets/textures. | Clean-room derivation of volumetric transmittance and density falloff directly inside our Slang fragment/compute shaders (MIT). |
| 5 | **Disney Hair (2016)** — Chiang et al., *"A Practical and Controllable Hair and Fur Model for Production Path Tracing"* (SIGGRAPH 2016) | **THEORY ALLOWED** | Published physical fiber-scattering equations (R, TT, TRT lobes, longitudinal/azimuthal parameterization, roughness/roughness-remap intuition, energy-conserving dual-scattering concepts). | Studio-internal Hyperion/RenderMan source code, proprietary LUT assets, or copyleft/restrictive ports from third-party renderers. | Clean-room Slang implementation of simplified real-time lobe terms derived directly from the published equations (MIT). |
| 6 | **Unreal Groom (Epic Games)** | **CONCEPT ONLY** | General industry architecture concepts: separating macro strands/guides from cards/meshes by LOD, GPU-driven culling/simulation concepts, and compact strand packing. | Unreal Engine source code (EULA-restricted, non-MIT), Niagara modules, HairStrands HLSL shaders, `.uasset` / Groom plugin runtime. | Original single-source Slang LOD architecture (`LOD0..LOD3`) with our own 16-byte-aligned structs and native Metal/D3D12 indirect draws (MIT). |
| 7 | **Lengyel et al. (2001)** — *"Real-Time Fur over Arbitrary Surfaces"* (I3D 2001) | **THEORY ALLOWED** | Classic shells-and-fins mathematical concept: extruding concentric shells along surface normals with procedural opacity/density attenuation for volumetric silhouettes. | Any copied sample code or copyrighted demo fur textures lacking an MIT/Apache-2.0/CC0 license. | Original compute/shell fallback and alpha-coverage-preserving mip downsample for `LOD2_FAR` coverage caches (MIT). |
| 8 | **Animal Logic — *RepTile* (2014)** | **CONCEPT ONLY** | Publicly presented concept of procedural overlapping surface tiling (scales, feathers, armor plates) with deterministic variation, orientation fields, and collision-aware stacking. | Animal Logic proprietary RepTile/AL software, studio code, internal shaders, or film assets. | Clean-room Slang/C++23 overlapping feather/scale placement field using rest-pose tangent frames and deterministic hashing (MIT). |
| 9 | ***Far Cry 4* / NVIDIA HairWorks** | **CONCEPT ONLY** | High-level real-time rendering ideas: guide-curve interpolation on GPU, screen-space density reduction, dynamic shadow/self-shadowing trade-offs, and LOD falloff. | NVIDIA HairWorks SDK, GameWorks binaries, proprietary HLSL/CUDA libraries, `.apx` asset loaders, or Ubisoft game assets/shaders. | Independent C++23 + Slang compute ribbon/meshlet generator with native Metal ICB / D3D12 ExecuteIndirect (MIT). |
| 10 | **Cornell Lab of Ornithology** *(Macaulay Library / avian anatomy references)* | **REFERENCE OBSERVATION ONLY** | General biological/anatomical facts (non-copyrightable): pterylae/feather tract layouts, rachis-barb-barbule hierarchy, pennaceous vs plumulaceous zones, structural iridescence mechanics. | Downloading, bundling, training on, or committing Cornell Lab photos, audio, videos, or datasets (restricted/non-commercial terms apply to media). | Hand-authored parametric anatomical specifications derived from public ornithological biology facts only; zero bundled media or scraped datasets (MIT/CC0-1.0). |

---

## 2. Clean-Room Verification Summary

- **References audited:** `10 / 10` mandatory references covered.
- **Direct third-party code copied:** `0` lines.
- **Proprietary SDKs / runtimes required:** `0` (no Houdini, Unreal Engine, Blender, RenderMan, or HairWorks runtime).
- **Third-party media / datasets / textures bundled:** `0` (zero PNGs, zero Cornell Lab media, zero studio assets).
- **SMPL / SMPL-X exposure:** `0` (forbidden by `ARCHITECTURE.md`).
- **GPL / LGPL / AGPL / NC dependencies:** `0`.
- **Target output license for all code in `research/bio-surface-poc/`:** **MIT** (with optional Apache-2.0 compatibility for any future neural runtime aligned with Bob's `src/nedo.rt`, and CC0-1.0 for any synthetic calibration data).

---

## 3. Clean-Room Rules for Workers A–F & Arena Implementation

1. **No shader/code porting:** Do not paste code from Unreal Engine (`HairStrands*.usf`), Blender, Houdini, HairWorks, or GPL renderers. Derive directly from published math equations or public biological descriptions.
2. **No media ingestion:** Reference photos or Cornell Lab media may be consulted by humans strictly for anatomical understanding; never download, commit, or embed them into the repository or coverage caches.
3. **Runtime-generated caches only:** All coverage cache atlases (`LOD2_FAR` / `LOD3_IMPOSTOR_CACHE`) are synthesized on the GPU from procedural Slang kernels — zero shipped static PNGs.
4. **Triple-target check:** Any `.slang` shader added to `arena/shaders/` must compile cleanly via `slangc` to `metal`, `dxil`, and `spirv` without proprietary vendor intrinsics.
5. **Diff hygiene:** Every commit touching `research/bio-surface-poc/` must pass `.githooks/pre-push` (zero `.github/workflows/*` changes, zero `.nedo` files, zero blobs `> 5 MB`).
