// Bob Procedural Biome Generation — Onda 5B: 5 Declarative BiomeRecipe Presets
// Data-only presets: BIOME_FOREST_TRAIL, BIOME_ALPINE_RIDGE, BIOME_CANYON_STRATA,
// BIOME_VOLCANIC_BASALT, BIOME_RIVER_BANK. Zero hardcoded biome branches in shaders.
// License: MIT / Apache-2.0.
#pragma once

#include "biome_recipe.hpp"
#include <string>

struct BiomeCameraPreset {
    simd::float3 eye;
    simd::float3 target;
    float        fov_deg;
    float        fog_override;
    simd::float3 hero_player;
    float        hero_side;
    std::string  png_name;
};

// Preset #1: BIOME_FOREST_TRAIL (Medieval Forest Cobblestone Trail — 100% parity with Onda 5A)
static inline BiomeRecipe make_forest_recipe() {
    BiomeRecipe r = {};
    r.slot_mat_ids        = simd::make_uint4(kBMatCobblestone, kBMatDirtGravel, kBMatMoss, kBMatForestFloor);
    r.slot_fertility      = simd::make_float4(0.00f, 0.66f, 0.94f, 0.88f);
    r.slot_crevice_growth = simd::make_float4(0.00f, 0.84f, 0.98f, 0.76f);
    r.terrain_cover_rules = simd::make_float4(0.62f, 0.85f, 1.00f, 0.88f);
    r.eco_env_rules       = simd::make_float4(0.55f, 0.16f, 1.00f, 0.72f);
    r.grass_root_col_dens = simd::make_float4(0.015f, 0.040f, 0.009f, 1.00f);
    r.grass_tip_col_dry   = simd::make_float4(0.052f, 0.102f, 0.016f, 0.13f);
    r.grass_dry_col_hmin  = simd::make_float4(0.240f, 0.175f, 0.048f, 0.12f);
    r.grass_far_col_hmax  = simd::make_float4(0.036f, 0.072f, 0.015f, 0.34f);
    r.prop_weights_0_3    = simd::make_float4(1.00f, 1.00f, 1.00f, 1.00f);
    r.prop_weights_4_7    = simd::make_float4(1.45f, 1.45f, 1.25f, 1.00f);
    r.prop_weights_8_11   = simd::make_float4(0.00f, 0.00f, 0.00f, 0.00f);
    r.prop_scales_0_3     = simd::make_float4(1.00f, 1.00f, 1.00f, 1.00f);
    r.prop_scales_4_7     = simd::make_float4(1.32f, 1.25f, 1.05f, 1.00f);
    r.prop_scales_8_11    = simd::make_float4(1.00f, 1.00f, 1.00f, 1.00f);
    r.sun_col_intensity   = simd::make_float4(1.00f, 0.72f, 0.38f, 8.60f);
    r.fog_col_density     = simd::make_float4(0.16f, 0.20f, 0.26f, 0.0072f);
    r.particle_col_snow   = simd::make_float4(0.140f, 0.068f, 0.020f, 0.00f);
    r.sun_dir_exp         = simd::make_float4(0.56f, 0.28f, -0.78f, 1.42f);
    r.water_env_cfg       = simd::make_float4(-999.0f, 0.0f, 0.38f, 0.0f);
    r.geology             = { kGeoArchValley, kRockFamGranite, 0u, 0u,
                              0.65f, 0.18f, 0.58f, 0.30f,
                              kBMatGranite, kBMatDirtGravel, kBMatForestFloor, kBMatMoss };
    return r;
}

// Preset #2: BIOME_ALPINE_RIDGE (Granite Cliffs + Snow on N.y > 0.65 + Gravel Trail — 100% parity)
static inline BiomeRecipe make_alpine_recipe() {
    BiomeRecipe r = {};
    r.slot_mat_ids        = simd::make_uint4(kBMatGranite, kBMatDirtGravel, kBMatAlpineSnow, kBMatGranite);
    r.slot_fertility      = simd::make_float4(0.00f, 0.88f, 0.00f, 0.00f);
    r.slot_crevice_growth = simd::make_float4(0.00f, 0.70f, 0.00f, 0.00f);
    r.terrain_cover_rules = simd::make_float4(0.65f, 0.84f, 1.52f, 0.94f);
    r.eco_env_rules       = simd::make_float4(0.36f, 0.78f, 0.00f, 0.94f);
    r.grass_root_col_dens = simd::make_float4(0.068f, 0.056f, 0.024f, 1.35f);
    r.grass_tip_col_dry   = simd::make_float4(0.210f, 0.158f, 0.056f, 0.84f);
    r.grass_dry_col_hmin  = simd::make_float4(0.295f, 0.222f, 0.090f, 0.085f);
    r.grass_far_col_hmax  = simd::make_float4(0.165f, 0.138f, 0.080f, 0.25f);
    r.prop_weights_0_3    = simd::make_float4(0.00f, 0.00f, 0.00f, 0.72f);
    r.prop_weights_4_7    = simd::make_float4(0.85f, 2.35f, 0.65f, 2.35f);
    r.prop_weights_8_11   = simd::make_float4(0.00f, 0.00f, 0.00f, 0.00f);
    r.prop_scales_0_3     = simd::make_float4(0.00f, 0.00f, 0.00f, 0.90f);
    r.prop_scales_4_7     = simd::make_float4(0.95f, 1.18f, 0.95f, 1.25f);
    r.prop_scales_8_11    = simd::make_float4(1.00f, 1.00f, 1.00f, 1.00f);
    r.sun_col_intensity   = simd::make_float4(1.00f, 0.94f, 0.86f, 8.20f);
    r.fog_col_density     = simd::make_float4(0.32f, 0.42f, 0.56f, 0.0040f);
    r.particle_col_snow   = simd::make_float4(0.155f, 0.118f, 0.068f, 1.00f);
    r.sun_dir_exp         = simd::make_float4(0.62f, 0.38f, -0.68f, 1.06f);
    r.water_env_cfg       = simd::make_float4(-999.0f, 0.0f, 0.56f, 0.0f);
    r.geology             = { kGeoArchAlpine, kRockFamGranite, 0u, 0u,
                              1.45f, 0.32f, 0.56f, 0.28f,
                              kBMatGranite, kBMatDirtGravel, kBMatDirtGravel, kBMatAlpineSnow };
    return r;
}

// Preset #3: BIOME_CANYON_STRATA (Sedimentary Stratified Canyon Cliff + 33 deg Talus Cone + Dry Sand)
static inline BiomeRecipe make_canyon_recipe() {
    BiomeRecipe r = {};
    r.slot_mat_ids        = simd::make_uint4(kBMatSandstone, kBMatDirtGravel, kBMatDrySand, kBMatDrySand);
    r.slot_fertility      = simd::make_float4(0.00f, 0.34f, 0.22f, 0.18f);
    r.slot_crevice_growth = simd::make_float4(0.00f, 0.58f, 0.35f, 0.28f);
    r.terrain_cover_rules = simd::make_float4(0.76f, 0.94f, 1.38f, 0.86f);
    r.eco_env_rules       = simd::make_float4(0.10f, 0.92f, 0.00f, 0.00f);
    r.grass_root_col_dens = simd::make_float4(0.105f, 0.072f, 0.026f, 0.88f); // golden dry desert tussocks in crevices!
    r.grass_tip_col_dry   = simd::make_float4(0.245f, 0.175f, 0.058f, 0.94f);
    r.grass_dry_col_hmin  = simd::make_float4(0.320f, 0.230f, 0.085f, 0.09f);
    r.grass_far_col_hmax  = simd::make_float4(0.220f, 0.145f, 0.072f, 0.24f);
    r.prop_weights_0_3    = simd::make_float4(0.00f, 0.00f, 0.00f, 0.00f);
    r.prop_weights_4_7    = simd::make_float4(0.00f, 1.65f, 0.00f, 0.00f);
    r.prop_weights_8_11   = simd::make_float4(2.15f, 0.00f, 0.00f, 2.85f); // ROCK_STRATIFIED + rich ROCK_TALUS_SLAB!
    r.prop_scales_0_3     = simd::make_float4(0.00f, 0.00f, 0.00f, 0.00f);
    r.prop_scales_4_7     = simd::make_float4(0.00f, 1.25f, 0.00f, 0.00f);
    r.prop_scales_8_11    = simd::make_float4(1.48f, 0.00f, 0.00f, 1.85f);
    r.sun_col_intensity   = simd::make_float4(1.00f, 0.78f, 0.46f, 13.00f); // crisp golden-hour canyon sun
    r.fog_col_density     = simd::make_float4(0.54f, 0.40f, 0.28f, 0.0038f); // crisp desert clarity
    r.particle_col_snow   = simd::make_float4(0.340f, 0.175f, 0.090f, 0.00f);
    r.sun_dir_exp         = simd::make_float4(0.76f, 0.28f, 0.58f, 1.38f);
    r.water_env_cfg       = simd::make_float4(-999.0f, 0.0f, 0.28f, 0.0f);  // deep crisp desert shadows!
    r.geology             = { kGeoArchCanyon, kRockFamSandstone, 0u, 0u,
                              2.10f, 0.14f, 0.576f, 0.24f, // 33 deg repose
                              kBMatSandstone, kBMatDirtGravel, kBMatDrySand, kBMatDrySand };
    return r;
}

// Preset #4: BIOME_VOLCANIC_BASALT (Dark Columnar Basalt Cliff + Volcanic Talus Scree + Moody Cool Light)
static inline BiomeRecipe make_volcanic_recipe() {
    BiomeRecipe r = {};
    r.slot_mat_ids        = simd::make_uint4(kBMatBasalt, kBMatBasalt, kBMatMoss, kBMatDirtGravel);
    r.slot_fertility      = simd::make_float4(0.00f, 0.36f, 0.66f, 0.48f);
    r.slot_crevice_growth = simd::make_float4(0.00f, 0.50f, 0.72f, 0.56f);
    r.terrain_cover_rules = simd::make_float4(0.76f, 0.94f, 1.44f, 0.28f); // subtle dark moss pockets in hollows
    r.eco_env_rules       = simd::make_float4(0.42f, 0.86f, 0.00f, 0.00f);
    r.grass_root_col_dens = simd::make_float4(0.045f, 0.044f, 0.018f, 1.95f); // rich hardy highland dry tussocks in scree!
    r.grass_tip_col_dry   = simd::make_float4(0.165f, 0.132f, 0.048f, 0.90f);
    r.grass_dry_col_hmin  = simd::make_float4(0.235f, 0.185f, 0.072f, 0.11f);
    r.grass_far_col_hmax  = simd::make_float4(0.090f, 0.085f, 0.045f, 0.28f);
    r.prop_weights_0_3    = simd::make_float4(0.00f, 0.00f, 0.00f, 0.00f);
    r.prop_weights_4_7    = simd::make_float4(0.00f, 3.20f, 0.00f, 1.85f); // volcanic rubble + angular basalt boulders!
    r.prop_weights_8_11   = simd::make_float4(0.00f, 2.15f, 0.00f, 3.10f); // stepped ROCK_BASALT_COL + crisp ROCK_TALUS_SLAB!
    r.prop_scales_0_3     = simd::make_float4(0.00f, 0.00f, 0.00f, 0.00f);
    r.prop_scales_4_7     = simd::make_float4(0.00f, 1.55f, 0.00f, 1.38f);
    r.prop_scales_8_11    = simd::make_float4(0.00f, 1.32f, 0.00f, 1.65f);
    r.sun_col_intensity   = simd::make_float4(1.00f, 0.82f, 0.60f, 19.60f); // dramatic low golden-grazing highland sun!
    r.fog_col_density     = simd::make_float4(0.28f, 0.36f, 0.48f, 0.0048f); // crisp clear highland air
    r.particle_col_snow   = simd::make_float4(0.065f, 0.068f, 0.072f, 0.00f);
    r.sun_dir_exp         = simd::make_float4(-0.87f, 0.12f, 0.48f, 1.58f);
    r.water_env_cfg       = simd::make_float4(-999.0f, 0.0f, 0.14f, 0.0f);  // deep dramatic obsidian shadows!
    r.geology             = { kGeoArchVolcanic, kRockFamBasalt, 0u, 0u,
                              1.35f, 0.08f, 0.576f, 0.22f,
                              kBMatBasalt, kBMatBasalt, kBMatDirtGravel, kBMatMoss };
    return r;
}

// Preset #5: BIOME_RIVER_BANK (Forest Riverbank + Shallow Translucent Water + Wet River Cobbles + Mossy Granite)
static inline BiomeRecipe make_riverbank_recipe() {
    BiomeRecipe r = {};
    r.slot_mat_ids        = simd::make_uint4(kBMatGranite, kBMatDirtGravel, kBMatMoss, kBMatForestFloor);
    r.slot_fertility      = simd::make_float4(0.00f, 0.55f, 0.92f, 0.88f);
    r.slot_crevice_growth = simd::make_float4(0.00f, 0.72f, 0.96f, 0.78f);
    r.terrain_cover_rules = simd::make_float4(0.65f, 0.86f, 1.15f, 0.92f); // lush moss caps strictly on N.y > 0.65
    r.eco_env_rules       = simd::make_float4(0.82f, 0.22f, 0.00f, 0.00f);
    r.grass_root_col_dens = simd::make_float4(0.014f, 0.042f, 0.008f, 0.95f);
    r.grass_tip_col_dry   = simd::make_float4(0.048f, 0.098f, 0.015f, 0.10f);
    r.grass_dry_col_hmin  = simd::make_float4(0.200f, 0.150f, 0.042f, 0.11f);
    r.grass_far_col_hmax  = simd::make_float4(0.032f, 0.068f, 0.014f, 0.32f);
    r.prop_weights_0_3    = simd::make_float4(1.05f, 0.70f, 0.25f, 0.25f); // lush ferns + clovers on upper bank
    r.prop_weights_4_7    = simd::make_float4(0.85f, 0.35f, 0.90f, 2.85f); // hero mossy granite boulders + mossy logs
    r.prop_weights_8_11   = simd::make_float4(0.00f, 0.00f, 2.40f, 0.00f); // crisp ROCK_RIVER_COBBLE shoreline belt!
    r.prop_scales_0_3     = simd::make_float4(1.18f, 1.10f, 0.95f, 0.90f);
    r.prop_scales_4_7     = simd::make_float4(1.25f, 1.10f, 1.08f, 1.85f); // prominent mossy granite boulders
    r.prop_scales_8_11    = simd::make_float4(0.00f, 0.00f, 1.24f, 0.00f);
    r.sun_col_intensity   = simd::make_float4(1.00f, 0.80f, 0.50f, 8.40f); // warm dappled forest sun
    r.fog_col_density     = simd::make_float4(0.14f, 0.20f, 0.16f, 0.0062f); // warm humid forest mist
    r.particle_col_snow   = simd::make_float4(0.120f, 0.062f, 0.022f, 0.00f);
    r.sun_dir_exp         = simd::make_float4(-0.52f, 0.34f, -0.78f, 1.38f);
    r.water_env_cfg       = simd::make_float4(0.04f, 0.82f, 0.42f, 1.0f);  // active shallow water plane at y = 0.04m!
    r.geology             = { kGeoArchRiverCoast, kRockFamRiverCobble, 0u, 0u,
                              0.85f, 0.12f, 0.56f, 0.32f,
                              kBMatGranite, kBMatDirtGravel, kBMatForestFloor, kBMatMoss };
    return r;
}

static inline BiomeRecipe make_biome_recipe(const std::string& biome_name) {
    if (biome_name == "alpine")    return make_alpine_recipe();
    if (biome_name == "canyon")    return make_canyon_recipe();
    if (biome_name == "volcanic")  return make_volcanic_recipe();
    if (biome_name == "riverbank") return make_riverbank_recipe();
    return make_forest_recipe();
}

static inline BiomeCameraPreset get_biome_camera(const std::string& biome_name) {
    if (biome_name == "alpine") {
        return { simd::make_float3(-1.32f, 2.02f, 3.22f), simd::make_float3(0.52f, -0.78f, -7.80f),
                 43.0f, 0.0038f, simd::make_float3(0.42f, 0.25f, -0.55f), 0.52f, "pass_h_alpine_fv4.png" };
    }
    if (biome_name == "canyon") {
        // Winning North Star framing: dramatic stratified sandstone cliff + angular talus apron + hazy right mesas
        return { simd::make_float3(3.45f, 1.88f, 3.15f), simd::make_float3(-2.10f, 1.45f, -7.20f),
                 44.0f, 0.0038f, simd::make_float3(2.00f, 0.20f, -1.20f), 0.0f, "pass_i_canyon_strata.png" };
    }
    if (biome_name == "volcanic") {
        // Winning highland framing (44 deg): sweeping dark volcanic talus apron -> watertight stepped hexagonal basalt colonnade
        return { simd::make_float3(-3.75f, 1.62f, 3.15f), simd::make_float3(1.65f, 1.38f, -5.40f),
                 44.0f, 0.0044f, simd::make_float3(-2.20f, 0.20f, -1.20f), 0.0f, "pass_i_volcanic_basalt.png" };
    }
    if (biome_name == "riverbank") {
        // Framed down into lush forest riverbank (matches river_bank_forest.jpg: 0 empty sky, sparkling cobbles + mossy granite!)
        return { simd::make_float3(-1.85f, 1.72f, 2.95f), simd::make_float3(2.05f, -0.58f, -3.20f),
                 42.0f, 0.0062f, simd::make_float3(0.60f, 0.20f, -1.50f), 0.0f, "pass_i_river_bank.png" };
    }
    return { simd::make_float3(-0.52f, 1.92f, 3.25f), simd::make_float3(0.35f, -1.05f, -6.50f),
             42.0f, 0.0072f, simd::make_float3(0.45f, 0.25f, -0.50f), 0.75f, "pass_h_forest_fv4.png" };
}
