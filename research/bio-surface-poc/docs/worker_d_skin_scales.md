# Worker D — Skin, Scales, and Rigid Structures (Gate G0/G4 Design)

**Project:** Aethera Procedural Biological Surface System (Bob → Aethera Slang/Metal/Vulkan/DX12)  
**Branch:** `research/bio-surface-worker-d`  
**Contract:** [`research/bio-surface-poc/contracts/skin_scales_spec.json`](../contracts/skin_scales_spec.json)  
**License Boundary:** 100% MIT / Apache-2.0 / CC0-1.0. Zero SMPL/SMPL-X, zero Houdini/UE/Blender runtime deps, zero binary assets.

> **Epistemic Discipline:** Every technique below is tagged **`[DOCUMENTED]`** (published in peer-reviewed graphics/histology literature with source) or **`[AETHERA-PROPOSED]`** (our architectural synthesis/design contract for Bob/Aethera). Nothing in this document claims unverified GPU timings as measured.

---

## 1. Mandatory Research Survey: Documented vs. Proposed

| Topic | Source & Core Mechanism | Tag | Bob / Aethera Adoption |
| --- | --- | --- | --- |
| **RepTile: How To Skin A Dinosaur** | Hegarty, le Blanc & Heckenberg, Animal Logic (*Walking with Dinosaurs 3D*, SIGGRAPH 2014). Bridges procedural tiling and geometry-level scale placement: artists author controllable scale tiles/charts mapped onto deforming creature surfaces without manual sculpting of thousands of scales, preserving rigid scale silhouettes during skin deformation. | `[DOCUMENTED]` | Architectural inspiration for **rigid-scale-on-flexible-hinge** layering: separate scale plates (rigid bone/local frame) from underlying flexible hinge dermis so flexion opens hinges instead of shearing plates. |
| **Burley Normalized Diffusion SSS** | Burley, *Extending the Disney BRDF to a BSDF with Integrated Subsurface Scattering*, SIGGRAPH 2015 Course Notes. Empirical Monte Carlo-matched radial diffusion profile parameterized by artist scattering distance `d` (RGB mm), area-normalized to eliminate dipole darkening at high curvature/edges. | `[DOCUMENTED]` | Canonical offline/reference scattering profile (`d_rgb` in mm) and basis for separable/screen-space SSS kernels in Aethera. |
| **Pre-Integrated Skin Shading & Dual-Lobe Specular** | Penner, *Pre-Integrated Skin Shading*, SIGGRAPH 2011; dual-lobe microfacet model (tight lipid/epidermal specular lobe + broad rough lobe). Pre-integrates diffuse curvature response into a 2D LUT indexed by `(N·L, curvature)`. | `[DOCUMENTED]` | Fast real-time SSS tier for thin vascularized avian tissues (comb, wattle, earlobes, membranes) + sharp lipid/mucus clear-coat over matte dermis. |
| **Graph/Cellular Micro-Wrinkles & Pores** | Voronoi/Delaunay cellular partitioning (plateaus = *cristae cutis*, sulci = *sulci cutis*), reaction-diffusion (Turing/Gray-Scott) for organic spatial clustering, and metric displacement along local normals. | `[DOCUMENTED]` | Analytical 3D/UV-tangent micro-relief evaluator using bounded Voronoi F1/F2-F1 + flow-aligned ridged sulci parameterized directly in **millimeters**. |
| **Avian Integument Histology** | Comb/wattle: collagen/mucopolysaccharide-rich dermis with dense vascular papillae and arteriovenous shunts (thermoregulation + signaling). Beak: hard **β-keratin** rhamphotheca with compressed **tomia** (cutting edges). Tarsus: **β-keratin** overlapping **scutellate** (anterior/dorsal) vs. **α-keratin** dome-shaped non-overlapping **reticulate** scales (posterior/plantar) with flexible hinges. | `[DOCUMENTED]` | Direct anatomical material separation and `keratin_type` (`alpha` vs `beta`) BRDF/roughness/displacement presets in our contract. |
| **Iguana & Teleost Scale Morphology** | *Iguana iguana*: enlarged conical **tuberculate** neck scales, prominent smooth **subtympanic plate**, elongated flexible **dorsal crest spines**, hyoid-extended **dewlap** with anterior gular spines. Teleosts: imbricated **cycloid** (smooth margin) / **ctenoid** (posterior *ctenii*) scales; **stratum argentum** multilayer **guanine platelets** (Bragg/thin-film structural iridescence); mechanosensory **lateral line** piercing modified flank scale row. | `[DOCUMENTED]` | Exact region recipes and thin-film interference (`iridescence`) + anisotropic flow parameters in Section 3. |
| **Dual-Frame Rigid Scale Binding** | Represent each rigid scale/plate/spine via `(anchor_pos, tangent_flow, normal, rigid_extent)` evaluated in rest space (`p_rest`) and advected without isotropic UV stretch; hinge dermis stretches in deformed space (`p_world`). | `[AETHERA-PROPOSED]` | Eliminates rubbery scale stretching across avian hock, iguana neck/tail, and fish lateral undulation. |
| **Unified Metric Budget & LOD Escalation** | Explicit millimeter thresholds deciding **real displaced geometry** vs. **POM/normal shader relief**, coupled to Bob's existing footprint band-limiting (`fp = length(fwidth(p))`) and Specular AA. | `[AETHERA-PROPOSED]` | Prevents silhouette loss on close-ups and aliasing/flicker at midground-to-far distances. |

---

## 2. Procedural Architecture for Rigid & Exposed Biological Structures

### 2.1 Metric Micro-Wrinkles, Pores, and Papillae (`mm` Scale)
All procedural frequencies are defined in **physical millimeters** (`freq = 1.0 / period_mm`), never arbitrary unitless UV numbers, so swapping species scale preserves histology:

1. **Primary sulci (fold network):** Anisotropic Voronoi `F2 - F1` warped by a 2-octave curl/flow field aligned with Langer's lines (principal tension axis). Typical period: `1.5–4.5 mm`, depth: `0.25–0.90 mm`.
2. **Secondary micro-wrinkles:** Orthogonal subdivision inside primary plateaus using flow-warped ridged sine/Voronoi (`period = 0.35–1.10 mm`, depth: `0.06–0.22 mm`).
3. **Micro-papillae (comb, wattle, avian facial skin, iguana gular skin):** Packed rounded Voronoi F1 domes with smooth radial profile `h(r) = amp * pow(saturate(1 - (r/R)^2), p_dome)`. Period: `0.40–1.80 mm`, height: `0.15–1.20 mm`.
4. **Pores / follicular pits:** Poisson-jittered cellular depressions anchored at Voronoi cell vertices/centers (`diameter = 0.08–0.35 mm`, depth: `0.05–0.18 mm`).
5. **Anti-aliasing (Bob `SurfaceContext` parity):** Attenuate any octave whose wavelength `λ_mm < 2.5 * fp_mm` (`fp = length(fwidth(p)) * 1000.0`) and convert lost normal variance into `roughness^2` (Specular AA) so papillae and scales never shimmer at distance.

### 2.2 Real Metric Displacement vs. Shader-Only Micro-Detail `[AETHERA-PROPOSED]`
Use Bob's existing displacement boundary rule scaled down from macro terrain (`8 cm`) to hero fauna close-ups (`0.25 m–2.0 m` camera distance):

| Relief Class | Physical Height (`mm`) | Silhouette Impact | Required Representation | Rationale |
| --- | ---: | --- | --- | --- |
| **Macro Rigid Structures** | `>= 3.0 mm` | Defines profile (comb lobes, dorsal spines, spur, beak tomia, claw sheath, subtympanic plate) | **Explicit watertight mesh geometry** (`stdlib/fauna_aaa.pipe` / procedural loft/sheet) | Cannot be faked with POM; must cast hard shadows and collide correctly. |
| **Meso Articulated Plates** | `0.8 – 3.0 mm` | Breaks grazing silhouette (tarsal scutellate overlapping lips, tuberculate neck cones, large fish cycloid edges) | **Adaptive tessellation / displaced shell geometry** (LOD0–LOD1); baked normal + cavity at LOD2+ | Real lip occlusion and self-shadowing across hinge gaps at hero distance. |
| **Micro Dermis & Grain** | `0.15 – 0.8 mm` | Internal shading only (comb papillae, wattle wrinkles, reticulate pads, ctenii serration) | **POM (4–6 steps) + tangent normal + raking self-shadow** (LOD0–LOD1); normal-only at LOD2+ | Avoids sub-pixel triangles while preserving close-up parallax and wet specular breakup. |
| **Nano / Optical** | `< 0.15 mm` | Specular/color shift only (skin pores, keratin growth striations, guanine Bragg stacks) | **Analytical shader roughness + anisotropy + thin-film iridescence** (zero displacement) | Beyond geometric Nyquist limit; pure BRDF/shading phenomenon. |

### 2.3 Real-Time SSS for Thin Vascularized Tissues
Comb, wattle, avian earlobes/facial skin, iguana dewlap membrane, and fish fin webbing exhibit **two distinct transport regimes**:

1. **Front-face Diffusion (Thick/Curved Dermis):**
   - **Pre-Integrated Curvature LUT (`[DOCUMENTED]`, Penner 2011):** Sample `sss_lut(dot(N, L) * 0.5 + 0.5, saturate(curvature_mm * scatter_d_mm))` using a species-authored Burley normalized diffusion RGB profile (`d_rgb`).
   - **Vascular Red-Shift:** Because oxyhemoglobin absorbs green/blue strongly, avian comb/wattle use `d_rgb = (4.2, 0.9, 0.5) mm`; avian pale face skin uses `(2.8, 0.8, 0.6) mm`; iguana dewlap uses `(2.2, 1.4, 0.7) mm`.
   - **Lipid / Moist Dual-Lobe Specular:** Combine tight epidermal/oil lobe (`roughness = 0.18–0.32`, `F0 = 0.028–0.04`) with broader diffuse-skin micro-lobe (`roughness = 0.45–0.65`) weighted `0.85 / 0.15` (dry skin) or `0.65 / 0.35` (moist comb/mucus).
2. **Backlit Thin-Tissue Transmission (`[AETHERA-PROPOSED]`):**
   - For thin flaps (`thickness_mm < 6.0 mm`), add single-pass wrap-transmission:
     `T = pow(saturate(dot(-V, normalize(L + N * distort))), trans_power) * exp(-thickness_mm * sigma_t_rgb) * trans_intensity`
   - `thickness_mm` is evaluated analytically from local mesh SDF/ray-pair or baked vertex attribute (1 byte/vert `UNORM8`, `0..15 mm` range) — zero extra full-screen RT pass required.
   - Integrates cleanly with Bob's existing **EON diffuse + Multi-GGX + Jimenez multi-bounce AO** pipeline.

### 2.4 Anatomical Overlapping Scale Distribution & Stretch-Free Deformation `[DOCUMENTED + AETHERA-PROPOSED]`
Inspired by Animal Logic's *RepTile* (`[DOCUMENTED]`), scales are generated in **flow-aligned anatomical charts** rather than naive global triplanar or raw UVs:

- **Flow Field (`T`, `B`, `N`):** Each region provides a unit tangent flow vector `T` pointing **distal/posterior** (toward toes on legs, toward tail on iguana/fish flanks, radial from tympanum on cheek).
- **Row-Staggered Imbrication (Brick/Hex Lattice):** Scale centers sit on a staggered lattice `(u_i, v_j + 0.5 * (i % 2))` with overlap ratio `overlap_v` in `[0.0, 0.55]` (`0.0` = reticulate/tuberculate, `0.25–0.45` = avian scutes / fish cycloid).
- **Dual-Frame Anti-Stretch Binding (`[AETHERA-PROPOSED]`):**
  1. Each scale cell stores its **rest-space centroid** `c_rest` and **rigid basis** `(T_rest, B_rest, N_rest)` mapped once through bone/skinning transform (`rigid_xform` from the nearest joint or dual-quaternion average at `c_rest`, *not* per-vertex linear interpolation across the scale).
  2. Vertices inside the scale plate (`mask_plate = 1`) move as a semi-rigid shingle with subtle tip lift (`hinge_pitch` prevents interpenetration during joint flexion).
  3. The underlying hinge dermis (`mask_hinge = 1 - mask_plate`) uses standard smooth LBS/DQS skinning, naturally revealing darkened crease/interstitial AO (`ao_hinge = 0.25–0.45`) when bent — zero rubbery texture stretching.

### 2.5 Keratinized Rigid Structures
| Structure | Keratin Class | Surface Signature | Shading & Geometry Recipe |
| --- | --- | --- | --- |
| **Plates / Scutes** | **β-keratin** | Overlapping anterior shields, bevelled posterior lip, subtle longitudinal striae | Rigid shingle geometry (or displaced shell) + beveled edge curvature wear + AO crease lip (`roughness = 0.36–0.58`, `F0 = 0.045`). |
| **Reticulate Pads** | **α-keratin** | Non-overlapping domed polygons separated by deep flexible sulci | Voronoi F1 dome array with wide hinge valleys (`roughness = 0.62–0.84`, higher matte scatter, soft compression deformation). |
| **Claws & Spurs** | **β-keratin** | Tapered curved cone, dorsal ridge, longitudinal micro-flutes, worn paler tip | Explicit watertight curved tube + anisotropic roughness (`aniso = 0.35`, `roughness = 0.22–0.48`), base-to-tip melanin gradient. |
| **Beak (Rhamphotheca + Cere)** | **β-keratin** sheath + soft vascular **cere** | Smooth hard horn plate, sharp compressed **tomia** edge, transverse growth lines, soft porous nostrils | Explicit upper/lower mandible shells + `mask_tomia` (higher polish `roughness = 0.16–0.28`, edge highlight) + `mask_cere` (matte micro-papillate SSS transition at nostril base). |
| **Spines / Quills** | **β-keratin** | Flattened curved lance/cone along midline ridge, fibrous base collar | Explicit instanced/arrayed spine geometry anchored to ridge spline with slight pitch/yaw jitter (`±6°`), subtle edge translucency on thin distal tips. |

---

## 3. Parametric Recipes for Worker D's 3 Targets

Exact numeric parameters mirror [`contracts/skin_scales_spec.json`](../contracts/skin_scales_spec.json).

### 3.1 Rooster (`rooster`) — Exposed & Rigid Surfaces
| Region | Bob Part Hook (`fauna_aaa.pipe`) | Morphology / Pattern | Metric Params (`mm`) | Relief Tier | SSS / BRDF Signature |
| --- | --- | --- | --- | --- | --- |
| **Comb** | `head_comb_wattles` | Erect serrated crest, packed vascular papillae | `papilla_period = 0.90`, `papilla_amp = 0.55`, `thickness = 2.5–5.5` | Macro lobes (geom) + papillae (POM) | Burley `d_rgb = (4.2, 0.9, 0.5)`, backlit `trans = 0.55`, moist dual-lobe `r = 0.22 / 0.52` |
| **Wattle** | `head_comb_wattles` | Pendulous bilateral flaps, finer directional wrinkles + papillae | `papilla_period = 0.70`, `papilla_amp = 0.40`, `wrinkle_period = 2.2`, `thickness = 1.6–3.4` | Macro flap (geom) + wrinkles/papillae (POM) | Burley `d_rgb = (4.5, 0.85, 0.48)`, backlit `trans = 0.68`, moist dual-lobe `r = 0.20 / 0.48` |
| **Facial Skin** | `head_eyelids` / face mask | Thin bare skin around eye/earlobe, micro-papillae + radial crow-feet sulci | `papilla_period = 0.45`, `papilla_amp = 0.18`, `pore_diam = 0.12` | Micro (POM/normal) | Burley `d_rgb = (2.8, 0.8, 0.6)`, satin `r = 0.38 / 0.62`, lobe weight `0.78 / 0.22` |
| **Beak (Rhamphotheca + Cere)** | `head_beak` | Curved β-keratin sheath, razor **tomia** edge, transverse growth bands, soft cere | `growth_band_period = 1.40`, `striae_period = 0.22`, `tomia_width = 0.90` | Macro shell + micro striae (shader) | Horn `r = 0.26` (tomia `0.16`), `aniso = 0.30`; cere matte `r = 0.58`, `d_rgb = (2.4, 1.0, 0.7)` |
| **Tarsus — Scutellate** | `leg_scutes` + `leg_lips` + `leg_creases` | Anterior/dorsal overlapping β-keratin shields wrapping metatarsus | `scale_w = 9.5`, `scale_h = 4.2`, `overlap_v = 0.38`, `lip_amp = 1.4` | Meso displaced shell (LOD0–1) | β-keratin `r = 0.38–0.54`, crevice AO `0.28`, dual-frame anti-stretch binding |
| **Tarsus — Reticulate** | `leg_core` (posterior/plantar) | Non-overlapping domed α-keratin pebbles with deep flexible hinges | `cell_period = 2.6`, `dome_amp = 0.85`, `hinge_width = 0.45` | Micro (POM + normal) | α-keratin matte `r = 0.66–0.84`, subtle dusty cavity albedo shift |
| **Spur** | `leg_claws` (medial tarsus) | Rigid tapered medial defensive cone with basal collar | `length = 18.0–28.0`, `base_diam = 7.5`, `curve_deg = 22` | Macro watertight geom | β-keratin `r = 0.28–0.44`, `aniso = 0.35`, darkened base → pale worn tip |
| **Claws** | `leg_claws` (digits I–IV) | Curved sheaths with dorsal ridge & ventral groove | `length = 12.0–19.0`, `base_diam = 4.8`, `curve_deg = 38` | Macro watertight geom | β-keratin `r = 0.24–0.46`, `aniso = 0.32`, worn tip polish |

### 3.2 Iguana (`iguana`) — Reptilian Armor & Ornaments
| Region | Morphology / Pattern | Metric Params (`mm`) | Relief Tier | SSS / BRDF Signature |
| --- | --- | --- | --- | --- |
| **Tuberculate Neck/Flank Scales** | Enlarged conical/rounded osteoderm-like bumps scattered in granular matrix | `base_diam = 3.5–7.5`, `height = 1.8–4.2`, `jitter = 0.35`, `overlap_v = 0.0` | Meso displaced cones (hero) / Macro clusters | Dry β-keratin `r = 0.48–0.68`, ridge highlight curvature tint, deep granular hinge AO `0.30` |
| **Dorsal Crest Spines** | Midline nuchal-to-caudal row of flattened flexible lanceolate spines | `height = 12.0–45.0` (bell-curve taper), `base_w = 5.5–10.0`, `spacing = 9.0–14.0`, `yaw_jitter_deg = 5.0` | Macro explicit spine array | Semi-translucent tip `trans = 0.22`, `d_rgb = (1.8, 1.5, 0.6)`, `r = 0.36–0.56` |
| **Gular Dewlap & Anterior Spines** | Vertically flattened fold with small pebbled gular scales + row of pointed front spines | `gular_diam = 1.4–2.8`, `spine_height = 6.0–18.0`, `thickness = 2.0–4.5` | Macro fold/spines + micro pebbled POM | Backlit thin-tissue `trans = 0.38`, `d_rgb = (2.2, 1.4, 0.7)`, dual-lobe `r = 0.44 / 0.72` |
| **Subtympanic Plate** | Large smooth pearly cheek shield directly beneath external tympanum | `width = 18.0–28.0`, `height = 16.0–24.0`, `dome_amp = 3.2`, `bevel = 1.8` | Macro watertight shield | Glossy smooth β-keratin `r = 0.18–0.30`, subtle pearly thin-film `irid = 0.18`, `F0 = 0.048` |

### 3.3 Fish (`fish`) — Imbricated Iridescent Scales & Fins
| Region | Morphology / Pattern | Metric Params (`mm`) | Relief Tier | SSS / BRDF Signature |
| --- | --- | --- | --- | --- |
| **Body Scales (Cycloid / Ctenoid)** | Staggered shingle imbrication aligned to myomere flank flow; optional posterior *ctenii* micro-teeth | `scale_w = 4.5–8.5`, `scale_h = 5.0–9.0`, `overlap_v = 0.48`, `lip_amp = 0.45`, `ctenii_teeth = 0 (cycloid) / 14 (ctenoid)` | Meso shell (LOD0) / Micro POM+normal (LOD1+) | Wet mucus clearcoat (`coat_r = 0.06–0.12`, `F0 = 0.04`) + **guanine platelet Bragg iridescence** (`film_thick_nm = 280–620`, `n_film = 1.83`, `irid_mix = 0.65`) |
| **Lateral Line** | Modified continuous flank row pierced by tiny neuromast canal pores | `pore_diam = 0.45–0.85`, `pore_spacing = 4.8–8.8`, `recess_amp = 0.35` | Micro POM + cavity normal | Distinct darker/matte canal lip (`r = 0.32`), breaks specular mirror strip cleanly |
| **Translucent Fins** | Flexible lepidotrichia rays supporting ultra-thin inter-ray membrane | `ray_spacing = 2.0–4.5`, `ray_diam = 0.6–1.4`, `membrane_thick = 0.25–0.80` | Macro fin sheet + ray normal/bump | High backlit transmission `trans = 0.82`, `d_rgb = (1.6, 2.4, 2.1)`, wet clearcoat `r = 0.08`, Fresnel rim alpha blend |

---

## 4. Gate G0 / G4 Acceptance Criteria & Verification Plan

| Gate | Requirement | Pass Metric |
| --- | --- | --- |
| **G0 (Design & Contract)** | Valid JSON contract + clear `[DOCUMENTED]` vs `[AETHERA-PROPOSED]` separation + zero runtime DCC dependencies + green-zone isolation | `python3 -m json.tool` exit `0`, `.githooks/pre-push` exit `0`, diff strictly inside `research/bio-surface-poc/` |
| **G4 (Implementation Proof — Future Slice)** | Dual-frame rigid scale binding tested under ±45° tarsal/tail flexion; millimeter micro-relief passes close-up (0.3 m) & midground (6 m) Specular AA; SSS thin-tissue backlighting matches reference plates | `< 2%` scale plate aspect distortion during flexion; zero specular sparkle variance spikes > `3σ`; 0 GPU validation errors across MSL/SPIR-V/DXIL |

## 5. References
1. Hegarty, J., le Blanc, J.-P., & Heckenberg, D. (2014). *RepTile: How To Skin A Dinosaur*. Animal Logic, SIGGRAPH 2014 Talks.
2. Burley, B. (2015). *Extending the Disney BRDF to a BSDF with Integrated Subsurface Scattering*. SIGGRAPH 2015 Course Notes.
3. Penner, E. (2011). *Pre-Integrated Skin Shading*. SIGGRAPH 2011 / GPU Pro 3.
4. Bob internal architecture refs: `ARCHITECTURE.md`, `stdlib/fauna_aaa.pipe`, `docs/r02_aethera_texturing_strategy.md`.
