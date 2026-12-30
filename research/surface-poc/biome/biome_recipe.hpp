// Bob Procedural Biome Generation — Onda 5B: C++23 BiomeRecipe (368B) + ContactStamp (48B) ABI
// 100% data-driven presets (forest, alpine, canyon, volcanic, riverbank): zero shader branches.
// License: MIT / Apache-2.0.
#pragma once

#include <cmath>
#include <cstdint>
#include <simd/simd.h>
#include <string>

static constexpr uint32_t kBMatCobblestone = 0u;
static constexpr uint32_t kBMatDirtGravel  = 1u;
static constexpr uint32_t kBMatMoss        = 2u;
static constexpr uint32_t kBMatForestFloor = 3u;
static constexpr uint32_t kBMatGranite     = 4u;
static constexpr uint32_t kBMatAlpineSnow  = 5u;
static constexpr uint32_t kBMatDrySand     = 6u;
static constexpr uint32_t kBMatSandstone   = 7u;
static constexpr uint32_t kBMatBasalt      = 8u;

static constexpr uint32_t kSoleNone       = 0u;
static constexpr uint32_t kSoleBootLugged = 1u;
static constexpr uint32_t kSoleHorseshoe  = 2u;
static constexpr uint32_t kSoleWagonWheel = 3u;
static constexpr uint32_t kSoleAvianClaw  = 4u;

static constexpr uint32_t kMaxContactStamps = 32u;

static constexpr uint32_t kGeoArchValley     = 0u;
static constexpr uint32_t kGeoArchAlpine     = 1u;
static constexpr uint32_t kGeoArchCanyon     = 2u;
static constexpr uint32_t kGeoArchVolcanic   = 3u;
static constexpr uint32_t kGeoArchRiverCoast = 4u;
static constexpr uint32_t kGeoArchErgDesert  = 5u;

static constexpr uint32_t kRockFamGranite     = 0u;
static constexpr uint32_t kRockFamSandstone   = 1u;
static constexpr uint32_t kRockFamBasalt      = 2u;
static constexpr uint32_t kRockFamRiverCobble = 3u;

// Canonical 48-byte (3 x 16B) Geological Profile ABI (1:1 with biome_recipe.slang).
struct alignas(16) GeologyProfile {
    uint32_t terrain_archetype; // 0=Valley, 1=Alpine, 2=CanyonStrata, 3=Volcanic, 4=RiverCoast, 5=ErgDesert
    uint32_t rock_family_id;    // 0=Granite, 1=StratifiedSandstone, 2=ColumnarBasalt, 3=RiverCobble
    uint32_t _geo_pad0;
    uint32_t _geo_pad1;
    float    strata_freq;       // geological bedding frequency (cycles/m)
    float    strata_tilt;       // bedding dip angle (radians)
    float    talus_repose_rad;  // angle of repose (radians, 30-35 deg = 0.52-0.61 rad)
    float    cliff_threshold;   // slope threshold (1 - N.y) for cliff/talus shedding
    uint32_t bedrock_mat_id;    // exposed bedrock slot
    uint32_t debris_mat_id;     // talus / scree debris slot
    uint32_t soil_mat_id;       // weathered soil / gravel slot
    uint32_t top_cover_mat_id;  // top cover slot (moss / snow / sand)
};
static_assert(sizeof(GeologyProfile) == 48, "GeologyProfile GPU ABI must be exactly 48 bytes");

// Canonical 368-byte GPU BiomeRecipe (1:1 ABI match with biome_recipe.slang).
struct alignas(16) BiomeRecipe {
    simd::uint4    slot_mat_ids;        // [0]  x=slot0, y=slot1, z=slot2, w=slot3
    simd::float4   slot_fertility;      // [1]  soil_fertility per slot [0..3]
    simd::float4   slot_crevice_growth; // [2]  crevice_growth per slot [0..3]
    simd::float4   terrain_cover_rules; // [3]  x=cover_ny_min, y=cover_ny_max, z=ridge_relief_scale, w=cover_strength
    simd::float4   eco_env_rules;       // [4]  x=moisture_bias, y=sun_canopy_min, z=path_flagstone_blend, w=deform_plasticity
    simd::float4   grass_root_col_dens; // [5]  rgb=grass root color, w=grass_density_scale
    simd::float4   grass_tip_col_dry;   // [6]  rgb=grass tip color,  w=grass_dry_ratio
    simd::float4   grass_dry_col_hmin;  // [7]  rgb=dry stalk color,  w=grass_height_min_m
    simd::float4   grass_far_col_hmax;  // [8]  rgb=far canopy color, w=grass_height_max_m
    simd::float4   prop_weights_0_3;    // [9]  x=fern, y=clover, z=mushroom, w=wildflower
    simd::float4   prop_weights_4_7;    // [10] x=twig, y=pebble, z=fallen_log, w=boulder
    simd::float4   prop_weights_8_11;   // [11] x=stratified, y=basalt_col, z=river_cobble, w=talus_slab
    simd::float4   prop_scales_0_3;     // [12] x=fern, y=clover, z=mushroom, w=wildflower
    simd::float4   prop_scales_4_7;     // [13] x=twig, y=pebble, z=fallen_log, w=boulder
    simd::float4   prop_scales_8_11;    // [14] x=stratified, y=basalt_col, z=river_cobble, w=talus_slab
    simd::float4   sun_col_intensity;   // [15] rgb=sun color,        w=sun_intensity
    simd::float4   fog_col_density;     // [16] rgb=fog/horizon tint, w=fog_density
    simd::float4   particle_col_snow;   // [17] rgb=loose particle,   w=top_cover_snow_factor (0=moss/mud, 1=snow)
    simd::float4   sun_dir_exp;         // [18] xyz=sun dir (norm),   w=exposure
    simd::float4   water_env_cfg;       // [19] x=water_level_m (<-100 off), y=clarity, z=ambient_int, w=has_water
    GeologyProfile geology;             // [20..22] 48B geological profile
};
static_assert(sizeof(BiomeRecipe) == 368, "BiomeRecipe GPU ABI must be exactly 368 bytes (16B aligned)");

// Canonical 48-byte ContactStamp (1:1 ABI match with mat_pipe/deform_stamp.slang).
struct ContactStamp {
    float    world_pos[3];      // world-space XZ center (meters)
    uint32_t sole_type;         // 0=gust/none, 1=boot_lugged, 2=horseshoe, 3=wagon, 4=avian
    float    mass_kg;           // applied load (kg)
    float    contact_area_cm2;  // contact footprint area (cm^2)
    float    impact_factor;     // 1.0 standing, 1.35 walking, 2.2 running
    float    heading;           // yaw angle (radians)
    float    age_s;             // elapsed seconds since contact
    float    _pad0;
    float    _pad1;
    float    _pad2;
};
static_assert(sizeof(ContactStamp) == 48, "ContactStamp GPU ABI must be exactly 48 bytes");

static inline float recipe_approx_trail_x(float z) {
    return 0.65f * std::sin(z * 0.25f + 0.30f) + 0.26f * std::sin(z * 0.56f - 0.90f);
}

// Populates unified 48B ContactStamp buffer feeding ground deformation, foliage bend, and loose particle wake.
static inline uint32_t build_contact_stamps(simd::float3 player_pos, float side_offset, ContactStamp* out) {
    for (uint32_t i = 0; i < kMaxContactStamps; ++i) out[i] = {};
    float px = player_pos.x + side_offset, py = player_pos.y, pz = player_pos.z;
    out[0] = { { px, py, pz }, kSoleBootLugged, 95.0f, 220.0f, 1.45f, 0.08f, 0.0f, 0.0f, 0.0f, 0.0f };
    const float dzs[5]  = { 0.58f, 1.18f, 1.80f, 2.42f, 3.05f };
    const float dxs[5]  = { -0.20f, 0.18f, -0.19f, 0.17f, -0.18f };
    const float ages[5] = { 0.18f, 0.55f, 1.05f, 1.65f, 2.30f };
    const float yaws[5] = { -0.09f, 0.11f, -0.08f, 0.10f, -0.07f };
    for (int i = 0; i < 5; ++i) {
        float sz = pz + dzs[i];
        float sx = recipe_approx_trail_x(sz) + side_offset + dxs[i];
        out[1 + i] = { { sx, py, sz }, kSoleBootLugged, 95.0f, 220.0f, 1.40f, yaws[i], ages[i], 0.0f, 0.0f, 0.0f };
    }
    out[6] = { { px - 0.35f, py, pz - 0.85f }, kSoleNone, 110.0f, 1800.0f, 1.35f, -0.65f, 0.0f, 0.0f, 0.0f, 0.0f };
    return 7u;
}

#include "biome_presets.hpp"
