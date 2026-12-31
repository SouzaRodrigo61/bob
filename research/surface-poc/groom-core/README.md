# Plumb Groom Engine Core v2 (`plumb.groom.v2`)

Species-agnostic GPU groom engine in Slang (Metal + SPIR-V + HLSL) with **zero species-specific code inside the core** and explicit extension points for specialized domains (**Avian**, **Mammals**, **BioForm**).

## Architecture

### Core (100% Species-Agnostic)
- `groom_core_abi.slang` — Shared GPU/CPU ABI structs (`GroomMeshVert`, `GroomTractInstance`, `GroomStrandCurve`, `GroomLocalDynState`, `GroomCoreUniforms`) and 3 universal primitive modes.
- `groom_shading_core.slang` — Universal optical core:
  - **Dual Scattering** (Marschner `R` / `TT` / `TRT` + local/global multiple scattering)
  - **Deep Opacity Maps (DOM)** — 4 depth strata in light space (`RGBA16Float`) for soft volumetric self-shadowing
  - **Surface-Based Multiscale Micro-Fiber BSDF** (Unizar / Lingqi Yan style) + optional thin-film wave-optics iridescence
  - **AgX Filmic Tone Mapping**
- `groom_core.slang` — 3 universal primitive modes + generic local-frame `(T, B, N)` dynamics compute shader (`cs_groom_local_dynamics`) accepting analytical wind/inertia and optional `<= 256 KB` CC0 Micro-MLP weights:
  1. `MODE_VOLUMETRIC_SHELLS` — 32 concentric alpha-blended tangent-combed soft shells (zero hard `discard`, `h^0.8` root occlusion, warm outer Rim SSS).
  2. `MODE_ORDERED_TRACTS` — anatomically ordered rows (`layer_id`) + soft edge/tip alpha-fade + `88%` surface normal blending + DOM over a continuous Multiscale Micro-Fiber BSDF base coat.
  3. `MODE_STRAND_CURVES` — continuous cubic Bezier/Catmull-Rom ribbons with curvature-guided clustering (*CGHair* style) + Dual Scattering + DOM + local-frame wind.
- `groom_host_core.mm` + `groom_host_io.hpp` — Species-agnostic Metal M4 Pro host (`clang++ -std=c++23 -ObjC++ -O2 -Wall -Wextra`, 0 warnings).

### Extension Contract (`groom_plugin_api.py`)
Any domain plugs in without modifying a single line of the core by providing:
1. A declarative `.groom.pipe` (`< 1 KB`) specifying `mode`, `shell_count`, optical parameters (`marschner`, `dual_sss`, `micro_irid`), `shell_params`, `wind_params`, and `dom_z_params`.
2. A `DomainRuleProvider` subclass implementing:
   - `build_base_mesh()`
   - `zone_mask(pos, nrm, uv, part)`
   - `tangent_flow(pos, nrm, zone_id)`
   - `palette(zone_id, pos, nrm, part)`
   - `tract_rows(mesh, spec)` (for `MODE_ORDERED_TRACTS`)
   - `strand_curves(mesh, spec)` (for `MODE_STRAND_CURVES`)
   - `optional_mlp_weights()` (`<= 256 KB` flat `float32` bytes)

### Proof Plugins (`plugins/`)
1. `avian_chick_down.py` + `chick_shells.groom.pipe` (`MODE_VOLUMETRIC_SHELLS`, 32 shells)
2. `avian_rooster_tracts.py` + `rooster_tracts.groom.pipe` (`Multiscale Micro-Fiber BSDF` + `MODE_ORDERED_TRACTS`)
3. `bioform_hair_strands.py` + `bioform_hair.groom.pipe` (`MODE_STRAND_CURVES`, ready for BioForm `SAFE-Hair` / `Perm`)

## Usage

```bash
python3 research/surface-poc/groom-core/groom_core_bench.py \
  --out /tmp/bob-runs/plumb-groom-core-v2 \
  --chick-ref <path/to/chick_ref.jpg> \
  --rooster-ref <path/to/rooster_ref.jpg> \
  --rooster-glb <path/to/rooster_pr111.glb> \
  --rooster-mlp <path/to/rooster_groom_hybrid_mlp.npz>
```
