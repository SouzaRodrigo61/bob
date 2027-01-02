# plumb-uv-foil — Native Zero-Blender UV Unwrap Backend

Pure-Rust CLI wrapper over [`codepawl/foil`](https://github.com/codepawl/foil) (`foil-core`, MIT) for fast, deterministic, zero-Blender UV unwrapping, SLIM area-distortion optimization, UDIM material-tile packing, and JSON diagnostics on `.obj` and `.glb` meshes.

## License Audit

| Dependency | License | Pinned Version / Rev | Verification |
| --- | --- | --- | --- |
| `foil-core` (`codepawl/foil`) | **MIT** | `c4185b1353ae920685c4a483a28529b784417b46` (`v0.2.0`) | Verified `LICENSE` (MIT, Copyright (c) 2026 CodePawl) & `crates/foil-core/Cargo.toml` (`license = "MIT"`) |
| `rayon` (transitive via `foil-core`) | MIT / Apache-2.0 | `1.10` | Permissive |
| `serde` / `serde_json` | MIT / Apache-2.0 | `1.0` | Permissive |
| `plumb-uv-foil` (this crate) | **MIT** | `0.1.0` | 100% MIT / Apache-2.0, 0 SMPL / non-commercial / copyleft |

## Build & Test (macOS M4 Pro)

Keep `target/` outside the repo and cap build parallelism:

```sh
export CARGO_TARGET_DIR=/tmp/bob-runs/uv-foil-target
export CARGO_BUILD_JOBS=3
export RUSTC_WRAPPER=sccache

cargo build --release --manifest-path research/surface-poc/uv_foil/Cargo.toml
cargo test  --release --manifest-path research/surface-poc/uv_foil/Cargo.toml
```

Binary path: `/tmp/bob-runs/uv-foil-target/release/plumb-uv-foil`.

## CLI Usage

```sh
# 1. Bioform 6-Axis human body: front-facing seam hiding, zero-seam hero zones, SLIM optimize
plumb-uv-foil \
  --input u6_male_athletic.glb \
  --output u6_male_uv.glb \
  --preset fewer-islands \
  --front +z \
  --protected-regions face,chest,glute \
  --res 2048 --margin-px 8 --optimize \
  --diagnose report.json

# 2. Multi-material Fauna asset: split into consecutive UDIM tiles (1001, 1002, 1003)
plumb-uv-foil \
  --input rooster.glb \
  --output rooster_udim.glb \
  --preset balanced \
  --front +y \
  --split-by-material \
  --res 2048 --margin-px 8 --optimize \
  --diagnose

# 3. X-symmetric mesh (split cleanly along X=0 center plane) with mirrored island packing
plumb-uv-foil \
  --input symmetric_mesh.obj \
  --output symmetric_uv.glb \
  --preset balanced --front +z --symmetry x --diagnose
```

### Flags

| Flag | Values / Default | Purpose |
| --- | --- | --- |
| `--input`, `-i` | `<path.obj\|path.glb>` | Input triangle mesh (`.obj` with optional `usemtl`, or glTF 2.0 `.glb` preserving `NORMAL` & materials) |
| `--output`, `-o` | `<path.obj\|path.glb>` | Output UV-unwrapped mesh (`.obj` or `.glb` with `POSITION`, `NORMAL`, `TEXCOORD_0`) |
| `--preset` | `balanced` (default), `fewer-islands`, `low-stretch`, `compact` | Unwrap/packing objective |
| `--front` | `auto` (default), `x`, `-x`, `+x`, `y`, `-y`, `+y`, `z`, `-z`, `+z` | Viewer-facing axis; biases cuts onto occluded/back faces |
| `--symmetry` | `none` (default), `x`, `y`, `z` | Mirrored island packing (requires mesh split cleanly on symmetry plane, no straddling triangles) |
| `--protected-regions` | Named zones (`face`, `chest`, `bust`, `glute`, `front-hero`) or JSON/text edge list path | Hard-locks smooth interior edges in hero zones so 0 seams cut them |
| `--split-by-material` | flag | Forces seams on material boundaries and packs each material into its own UDIM tile (`1001`, `1002`, ...) |
| `--optimize` | flag | Runs `foil-core::optimize_uvs` (SLIM / area-distortion relaxation) |
| `--diagnose [path]` | optional JSON output path (stdout if omitted) | Emits JSON metrics (`island_count`, `flipped_tris`, `overlap_count`, `mean_stretch`, `p95_stretch`, `packing_efficiency`, `runtime_ms`) |
| `--res` / `--margin-px` | `1024` / `4` | Target atlas resolution and gutter width in texels |
| `--sd-limit` / `--no-weld` | `4.2` / weld on | Symmetric Dirichlet split limit and coincident-vertex welding toggle |

## M4 Pro Benchmarks (Release Build)

Measured on Apple M4 Pro (`--release`, `--res 2048 --margin-px 8`):

| Asset | Tris / Verts | Config | Islands | Flipped | Overlaps | Mean Stretch | P95 Stretch | Pack Eff. | Protected Edges | UDIM Tiles | Runtime |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Bioform 6-Axis** (`u6_male_athletic.glb`) | 118,436 / 59,323 | `balanced`, `--front +z`, `--optimize` | 2,553 | **0** | **0** | 1.432 | 2.562 | 59.6% | 0 | 1 | **4.73 s** |
| **Bioform 6-Axis** (`u6_male_athletic.glb`) | 118,436 / 59,323 | `fewer-islands`, `--front +z`, `--optimize` | 1,330 | **0** | **0** | 1.410 | 2.498 | 59.6% | 0 | 1 | **4.32 s** |
| **Bioform 6-Axis** (`u6_male_athletic.glb`) | 118,436 / 59,323 | `fewer-islands`, `--front +z`, `--protected-regions face,chest,glute`, `--optimize` | 1,271 | **0** | **0** | 1.404 | 2.503 | **63.8%** | **2,626** | 1 | **4.29 s** |
| **Bioform 6-Axis** (`u6_male_athletic.glb`) | 118,436 / 59,323 | `low-stretch`, `--front +z` | 2,744 | **0** | **0** | **1.380** | 2.525 | 59.6% | 0 | 1 | **3.41 s** |
| **Bioform 6-Axis** (`u6_male_athletic.glb`) | 118,436 / 59,323 | `compact`, `--front +z` | 2,553 | **0** | **0** | 1.422 | 2.573 | 59.6% | 0 | 1 | **4.69 s** |
| **Fauna Rooster** (`rooster.glb`, 3 mats) | 56,040 / 28,851 | `balanced`, `--front +y`, `--optimize` | 484 | **0** | **0** | **1.215** | **1.733** | 44.5% | 0 | 1 | **1.68 s** |
| **Fauna Rooster** (`rooster.glb`, 3 mats) | 56,040 / 28,851 | `balanced`, `--front +y`, `--split-by-material`, `--optimize` | 484 | **0** | **0** | **1.215** | **1.733** | **48.4%** | 0 | **3** | **2.28 s** |
| **CC0 Mount** (`bench/fixtures/cc0_mount.obj`) | 48 / 26 | `balanced`, `--front -y`, `--optimize` | 3 | **0** | **0** | 1.147 | 1.339 | 54.9% | 0 | 1 | **45.8 ms** |

## Integration Guide

### 1. `research/surface-poc/mat_pipe/mat_cook_atlas.py`
- **UV Convention**: `plumb-uv-foil` preserves positive-winding `(u, v)` coordinates (`v = 0` bottom, `v = 1` top), matching `mat_cook_atlas.py::_rasterize_gbuffer` directly (`uv_px[:, :, 1] = (1.0 - tri_uv[:, :, 1]) * res`).
- **Zero-Blender Bake Flow**: Replace Blender's `bpy.ops.uv.smart_project` with a subprocess call to `plumb-uv-foil --input mesh.glb --output mesh_uv.glb --preset fewer-islands --front +y --res 2048 --margin-px 16 --optimize --diagnose diag.json`, assert `flipped_tris == 0 and overlap_count == 0`, then pass the extracted `TEXCOORD_0` and `POSITION` arrays straight into `_rasterize_gbuffer`.
- **UDIM Material Atlases**: With `--split-by-material`, each material primitive (`corpo_atlas_2k` → `1001`, `cauda_iridescente` → `1002`, `olho_cornea` → `1003`) occupies `u ∈ [tile_idx, tile_idx + 1]`. Subtract `math.floor(u)` per primitive when rasterizing each material's 2K tile.

### 2. Bioform 6-Axis Pipeline
- **Hero Seam Protection**: Pass `--front +z --protected-regions face,chest,glute --preset fewer-islands --optimize` to guarantee zero seams across front-facing hero patches while hiding remaining cuts toward the back (`-z`) and occluded folds.
- **Symmetry Note**: `foil-core`'s `--symmetry x` requires every triangle to lie strictly on one side of the `X = midpoint` plane (no straddling centerline triangles). If a Bioform export has centerline quads triangulated across `X = 0`, bisect along `X = 0` first before enabling `--symmetry x`, or use `--front +z --protected-regions ...` directly (as benchmarked above).
