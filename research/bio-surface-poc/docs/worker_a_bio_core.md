# Aethera Procedural Biological Surface System — Worker A: Biological Surface Core (Gate G0)

**Status:** Gate G0 Draft Contract (`research/bio-surface-worker-a`)  
**Green Zone:** `docs/worker_a_bio_core.md`, `contracts/bio_surface_contract.json`, `contracts/bio_surface_types.h`  
**License Boundary:** 100% clean-room MIT / Apache-2.0 / CC0-1.0. Zero Houdini, Unreal Engine, Blender, or SMPL/SMPL-X runtime dependencies.

---

## 1. Executive Summary

This document defines the shared **Gate G0 biological surface core contract** for Aethera. Rather than forcing feathers, fur, whiskers, scales, and humanoid hair into one monolithic primitive, it standardizes the **underlying surface addressing, fields, guides, silhouette envelopes, LOD policy, and deformation binding** while allowing each biological structure to keep its native geometric representation.

All GPU/CPU ABI records are defined in [`bio_surface_types.h`](../contracts/bio_surface_types.h) (C++23 header-only, 16-byte aligned for Slang / Metal / D3D12) and mirrored in [`bio_surface_contract.json`](../contracts/bio_surface_contract.json).

---

## 2. Industry Research vs. Aethera Architecture

Legend: **`[INDUSTRY-DOC]`** = documented technique from published talks/docs; **`[PROPOSED-AETHERA]`** = our clean-room architectural design for Aethera.

| Source | `[INDUSTRY-DOC]` Documented Technique | `[PROPOSED-AETHERA]` How We Adapt (Clean-Room) |
| --- | --- | --- |
| **Pixar** — *Crafting Feathers for the Bird Kingdom in Hoppers* (SIGGRAPH 2026) | Skin-plus-silhouette surface model: groomers place feathers on subdivision skin while riggers articulate the silhouette; cage warp carries skin with rig. Custom Presto feather deformer supports per-feather lofting, scaling, and weight-mapped fluff/flutter. Procedural noise + spatial masks layer wind/twitch. Heavy physics treats select feathers as cloth strips; high-res curve feathers attach at render time via Weave and shade with Lama. | Adopt the **skin-plus-silhouette decoupling** via `SilhouetteEnvelopeSample` and cage-warp binding (`DeformationBindMode::CageWarp`). Represent loft/flutter as explicit per-binding weights (`loft_weight`, `flutter_weight`) inside `DeformationBinding`, without replicating Presto/Weave/Lama. |
| **Disney** — *From Armadillo to Zebra: Creating the Diverse Characters and World of Zootopia* (SIGGRAPH 2016) | Multi-scale animal kingdom (~95:1 mouse-to-giraffe ratio) prevented manual follicle authoring per species. Modernized iGroom + XGen for procedural clumping, roughness, cowlicks, and multi-species LOD; Hyperion principled fur shader captured scattering/absorption across coats without physical follicle reconstruction; directional wind controls acted per hair atop flesh/fascia simulation. | Adopt **scalable field-driven authoring** (`DirectionFieldSample`, `DensityLengthSample`) over manual per-instance sculpting, plus principled shading handoff metadata (`anisotropy`, `clump_strength`, `skin_exposure`) independent of any specific path tracer. |
| **SideFX** — *Houdini Feather Tools and Grooming* | Sparse artist-driven guides (`Guide Groom`) carrying `barborient`, `N`, `curveu`; procedural `Guide Process` modifiers; `Guide Reduce` for compact simulation subsets; `Guide Interpolation Mesh` + `Feather Template Interpolate` for smooth transitions across varying lengths/orientations; `Guide Deform` / Vellum transferring simulated guide motion to dense grooms; `Feather Deintersect` resolving planar vane overlaps. | Formalize **tract/guide separation** via `GroomGuideControl` (`rest_orient_quat` analogous to `barborient`) + `GroomGuidePoint` (`pos_curve_u`, `tangent_width`). Plan an offline/compute deintersection pass as a downstream worker contract, zero Houdini SOP/LOP dependency. |
| **Unreal Engine** — *Groom Rendering, Simulation & Geometry LODs* | Multi-representation groom asset (`Strands -> Cards -> Meshes`) sharing a single `Groom Binding Asset`. Roots bind to skeletal mesh triangles via **barycentric root binding**. Sparse simulation guides deform under physics and interpolate to dense render strands. Cards bake attributes (`GroupID`, tint, normals) from voxelized strands to preserve silhouette across LODs. | Adopt **shared barycentric root binding** (`SurfaceAnchor`: `tri_id`, `bary_u`, `bary_v`, `root_id`) across all LOD tiers (`Hero3D -> RibbonsCards -> FinShell -> FarImpostorShader`) with explicit hysteresis and coverage compensation. |

---

## 3. Shared Gate G0 Architecture (Multi-Primitive Core)

### 3.1 Multi-Primitive Policy (No Monolithic Geometry)
`SurfaceStructureKind` explicitly keeps distinct biological forms separate:
- **Feathers:** `ContourFeather`, `FlightFeather`, `DownFeather`, `Filoplume`
- **Mammals:** `FurStrand`, `GuardHair`, `Whisker`
- **Armor/Skin:** `ScalePlate`, `Scute`, `DermalSkin`, `EpidermalRidge`
- **Humanoid:** `BioformHair`

Each structure shares the exact same addressing, field evaluation, LOD ladder, and deformation binding contract, while downstream workers pick the best geometric primitive (vane mesh, tapered strand, plate instance, ribbon card, or shell).

### 3.2 Anatomical Regions & Exclusion Masks
`AnatomicalRegionId` partitions IDs so future species never collide:
- `1..63`: Shared head/torso/exclusion zones (`EyeOrbital`, `BeakOrMuzzle`, `NostrilOrEar`, `JointCrease`)
- `64..127`: Avian tracts/pterylae (`AvianWingCoverts`, `AvianWingSecondaries`, `AvianWingPrimaries`, `AvianTailRectrices`, `AvianCombWattle`, `AvianTarsusScales`)
- `128..191`: Mammalian pelage (`MammalUndercoat`, `MammalGuardCoat`, `MammalManeRuff`, `MammalVibrissae`)
- `192..223`: Reptilian/armored (`ScaleDorsalShield`, `ScaleVentralPlate`)
- `256..319`: **Aethera Bioform** humanoid (`BioformScalp`, `BioformBrowLash`, `BioformFacialHair`, `BioformVellusSkin`)

`RegionMaskParams` (32 B) encodes `priority`, `BlendMode` (`Replace`, `Max`, `Multiply`, `Smooth`), `inner_feather`/`outer_feather` transitions, continuous `coverage_weight`, and `exclusion_flags` bitmask.

### 3.3 Stable Surface Anchors (`SurfaceAnchor`, 80 B)
Every instance root is bound to rest-pose surface geometry:
- `root_id`: 64-bit deterministic hash `splitmix64((seed | region_id<<32) ^ splitmix64(tri_id | local_idx<<32))`
- `tri_id`, `bary_u`, `bary_v` (`w = 1 - u - v`)
- `rest_tangent` (xyz + handedness), `rest_bitangent` (xyz + curvature), `rest_normal` (xyz + elevation)

**Invariant:** `root_id` and `(tri_id, bary_u, bary_v)` remain invariant across animation frames, LOD switches, and multi-threaded generation.

### 3.4 Direction, Density & Length Fields
- **`DirectionFieldSample` (48 B):** `tangent_flow` (dir + strength), `lift_pitch`, `roll_twist`, `clump_strength`, `clump_radius`, `anisotropy`, `flow_divergence`, `noise_amp`, `noise_freq`.
- **`DensityLengthSample` (32 B):** `density` (instances/m²), `length_scale`, `width_scale`, `thickness_scale`, plus explicit anatomical attenuation masks (`eye_mask`, `beak_mask`, `joint_mask`, `skin_exposure`).

### 3.5 Deterministic Distribution
Four modes in `DistributionMode`:
1. `BlueNoiseSurface` — low-discrepancy organic scatter (down, undercoat, vellus hair).
2. `PoissonDisk` — minimum-spacing dart/grid sampling (scales, contour feathers, guard hairs).
3. `TractOrdered` — pteryla/row-ordered placement using `tract_index` (wing coverts, primaries, tail rectrices).
4. `GuideAnchored` — directly coupled to `GroomGuideControl` roots (whiskers, crests, hero locks).

All modes take a fixed `uint32_t seed` and produce thread-schedule-independent output.

### 3.6 Groom Guides & Interpolation
`GroomGuideControl` (48 B) indexes a contiguous slice of `GroomGuidePoint` (32 B: `pos_curve_u`, `tangent_width`). Storing `rest_orient_quat` directly on the guide establishes an unambiguous twist frame for interpolating dense child feathers, fur strands, or Bioform hair locks from sparse control curves.

### 3.7 Target Silhouette Envelopes
`SilhouetteEnvelopeSample` (32 B) captures `outer_offset`, `inner_offset`, `loft_bias`, `compressibility`, `target_volume_weight`, and hard `anatomy_clearance`. This gives riggers, LOD generators, and visual validators a single quantitative boundary separating bare anatomy from the groomed outer volume.

### 3.8 LOD Policy Ladder
`LODPolicyDescriptor` (48 B) defines a four-tier ladder with hysteresis (`screen_size_enter`, `screen_size_exit`) and `coverage_compensation` to prevent distant thinning:

| LOD | Representation | Preserves | Shadow Proxy |
| --- | --- | --- | --- |
| 0 | `Hero3D` | Individual vanes, shafts, strands, scales | Hero / Cards |
| 1 | `RibbonsCards` | Silhouette, anisotropy, clump flow | Cards |
| 2 | `FinShell` | Outer envelope volume, grazing density | Voxel / Shell |
| 3 | `FarImpostorShader` | Macro silhouette, albedo, directional sheen | None / Coarse |

### 3.9 Deformation Binding & Aethera Bioform Compatibility
`DeformationBinding` (48 B) supports five bind modes:
- `BarycentricRoot`: standard skin-triangle root binding (contour feathers, fur, Bioform hair).
- `RigidBoneJoint`: rigid articulation around `bone_index` for flight remiges and tail rectrices (prevents rubbery feather bending).
- `HybridRootRigid`: root anchored on skin while distal vane blends by `bone_weight` toward the flight bone.
- `DualQuatSkin`: volume-preserving smooth joint deformation (limbs, humanoid shoulders/neck).
- `CageWarp`: skin-to-silhouette cage transfer inspired by documented feature-animation pipelines.

`BioSurfaceHeader` sets `kFlagBioformCompatible` so the future **Aethera Bioform** humanoid consumes the exact same buffers for scalp/brow/facial hair, vellus skin, and epidermal relief without ABI breakage.

---

## 4. License & Clean-Room Audit

| Component / Reference | Classification | License Status | Notes |
| --- | --- | --- | --- |
| `bio_surface_types.h` / `bio_surface_contract.json` | Original specification | **MIT** | Clean-room C++23 / JSON contract |
| `splitmix64` root ID hash | Public domain algorithm (Vigna 2015) | **CC0-1.0 / Public Domain** | Zero external library dep |
| Barycentric coordinates & TBN frames | Standard computer graphics math | **Clean-room / Unencumbered** | Textbook formulation |
| Poisson-disk / blue-noise / tract ordering | Published math algorithms | **Clean-room MIT implementation** | No GPL/proprietary code copied |
| Pixar *Hoppers* / Disney *Zootopia* talks | Public architectural concepts | **Concepts only (no code/assets)** | Re-expressed in original ABI |
| SideFX Houdini / UE Groom docs | Public workflow terminology | **Concepts only (zero runtime deps)** | No SDK/binaries/headers used |
| SMPL / SMPL-X / proprietary human bodies | **Forbidden** | **Excluded (0 occurrences)** | Bioform uses clean-room regions |

---

## 5. Gate G0 Verification & Handoff

- **ABI alignment:** Every struct in `bio_surface_types.h` passes compile-time `static_assert` for `alignof(T) == 16` and `sizeof(T) % 16 == 0`.
- **Downstream handoff:** Feather, Fur, Scale, and Slang/Metal shader workers consume `BioSurfaceHeader` + typed structured buffers without altering `src/`, `tools/`, or `stdlib/`.
- **Next gates:** G1 (CPU/GPU reference sampler + unit test for deterministic `root_id` and barycentric binding), G2 (avian wing tract + silhouette envelope visual proof), G3 (Bioform humanoid region validation).
