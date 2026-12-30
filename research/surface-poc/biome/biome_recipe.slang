// Bob Procedural Biome Generation — Onda 5B: 100% Data-Driven BiomeRecipe (368B GPU ABI)
// Zero hardcoded biome branches in scatter/blend shaders: all ground slots, eco traits,
// slope/N.y cover rules, 3-profile grass palettes, 12-species prop weights/scales, atmosphere,
// water plane, and geological profiles are driven strictly from ConstantBuffer<BiomeRecipe>.
// Targets: Metal MSL (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows). MIT/Apache-2.0.

module biome_recipe;

public static const uint BMAT_COBBLESTONE  = 0u;
public static const uint BMAT_DIRT_GRAVEL  = 1u;
public static const uint BMAT_MOSS         = 2u;
public static const uint BMAT_FOREST_FLOOR = 3u;
public static const uint BMAT_GRANITE      = 4u;
public static const uint BMAT_ALPINE_SNOW  = 5u;
public static const uint BMAT_DRY_SAND     = 6u;
public static const uint BMAT_SANDSTONE    = 7u;
public static const uint BMAT_BASALT       = 8u;

public static const uint BSOLE_NONE        = 0u;
public static const uint BSOLE_BOOT_LUGGED = 1u;
public static const uint BSOLE_HORSESHOE   = 2u;
public static const uint BSOLE_WAGON_WHEEL = 3u;
public static const uint BSOLE_AVIAN_CLAW  = 4u;

public static const uint GEO_ARCH_VALLEY       = 0u;
public static const uint GEO_ARCH_ALPINE       = 1u;
public static const uint GEO_ARCH_CANYON       = 2u;
public static const uint GEO_ARCH_VOLCANIC     = 3u;
public static const uint GEO_ARCH_RIVER_COAST  = 4u;
public static const uint GEO_ARCH_ERG_DESERT   = 5u;

public static const uint ROCK_FAM_GRANITE      = 0u;
public static const uint ROCK_FAM_SANDSTONE    = 1u;
public static const uint ROCK_FAM_BASALT       = 2u;
public static const uint ROCK_FAM_RIVER_COBBLE = 3u;

// Canonical 48-byte (3 x 16B) Geological Profile ABI (1:1 with biome_recipe.hpp).
public struct GeologyProfile {
    public uint  terrain_archetype; // 0=Valley, 1=Alpine, 2=CanyonStrata, 3=Volcanic, 4=RiverCoast, 5=ErgDesert
    public uint  rock_family_id;    // 0=Granite, 1=StratifiedSandstone, 2=ColumnarBasalt, 3=RiverCobble
    public uint  _geo_pad0;
    public uint  _geo_pad1;
    public float strata_freq;       // geological bedding frequency (cycles/m)
    public float strata_tilt;       // bedding dip angle (radians)
    public float talus_repose_rad;  // angle of repose for thermal talus diffusion (radians, 30-35 deg)
    public float cliff_threshold;   // slope threshold (1 - N.y) where cliffs shed talus
    public uint  bedrock_mat_id;    // exposed bedrock material slot
    public uint  debris_mat_id;     // talus / scree debris material slot
    public uint  soil_mat_id;       // weathered soil / gravel material slot
    public uint  top_cover_mat_id;  // top cover material slot (moss / snow / sand)
};

// Canonical 48-byte ContactStamp ABI (1:1 binary layout with mat_pipe/deform_stamp.slang).
public struct BiomeContactStamp {
    public float3 world_pos;         // world-space XZ center (meters)
    public uint   sole_type;         // 0=gust/none, 1=boot_lugged..4=avian
    public float  mass_kg;           // applied load (kg)
    public float  contact_area_cm2;  // contact footprint area (cm^2)
    public float  impact_factor;     // 1.0 standing, 1.35 walking, 2.2 running
    public float  heading;           // yaw angle (radians)
    public float  age_s;             // elapsed seconds since contact
    public float  _pad0;
    public float  _pad1;
    public float  _pad2;
};

public struct RecipeEcoTraits {
    public float soil_fertility;
    public float crevice_growth;
    public float root_tint_weight;
    public float moisture_bias;
    public float loose_litter_rate;
};

// Canonical 368-byte (20 x float4/uint4 + 48B GeologyProfile) GPU BiomeRecipe constant buffer.
public struct BiomeRecipe {
    public uint4  slot_mat_ids;        // [0]  x=slot0, y=slot1, z=slot2, w=slot3
    public float4 slot_fertility;      // [1]  soil_fertility per ground slot [0..3]
    public float4 slot_crevice_growth; // [2]  crevice_growth per ground slot [0..3]
    public float4 terrain_cover_rules; // [3]  x=cover_ny_min, y=cover_ny_max, z=ridge_relief_scale, w=cover_strength
    public float4 eco_env_rules;       // [4]  x=moisture_bias, y=sun_canopy_min, z=path_flagstone_blend, w=deform_plasticity
    public float4 grass_root_col_dens; // [5]  rgb=grass root/base palette, w=grass_density_scale
    public float4 grass_tip_col_dry;   // [6]  rgb=grass tip palette,       w=grass_dry_ratio
    public float4 grass_dry_col_hmin;  // [7]  rgb=dry stalk palette,       w=grass_height_min_m
    public float4 grass_far_col_hmax;  // [8]  rgb=far canopy match color,  w=grass_height_max_m
    public float4 prop_weights_0_3;    // [9]  x=fern, y=clover, z=mushroom, w=wildflower
    public float4 prop_weights_4_7;    // [10] x=twig, y=pebble, z=fallen_log, w=boulder
    public float4 prop_weights_8_11;   // [11] x=stratified, y=basalt_col, z=river_cobble, w=talus_slab
    public float4 prop_scales_0_3;     // [12] x=fern, y=clover, z=mushroom, w=wildflower
    public float4 prop_scales_4_7;     // [13] x=twig, y=pebble, z=fallen_log, w=boulder
    public float4 prop_scales_8_11;    // [14] x=stratified, y=basalt_col, z=river_cobble, w=talus_slab
    public float4 sun_col_intensity;   // [15] rgb=sun light color,         w=sun_intensity
    public float4 fog_col_density;     // [16] rgb=fog/horizon tint,        w=fog_density
    public float4 particle_col_snow;   // [17] rgb=loose particle tint,     w=top_cover_snow_factor
    public float4 sun_dir_exp;         // [18] xyz=sun dir (norm),          w=exposure
    public float4 water_env_cfg;       // [19] x=water_level_m (<-100 off), y=clarity, z=ambient_int, w=has_water
    public GeologyProfile geology;     // [20..22] 48B geological archetype, strata, talus & mineral slots
};

public RecipeEcoTraits recipe_slot_eco(BiomeRecipe r, uint slot) {
    float fert = (slot == 0u) ? r.slot_fertility.x
               : ((slot == 1u) ? r.slot_fertility.y
               : ((slot == 2u) ? r.slot_fertility.z : r.slot_fertility.w));
    float crev = (slot == 0u) ? r.slot_crevice_growth.x
               : ((slot == 1u) ? r.slot_crevice_growth.y
               : ((slot == 2u) ? r.slot_crevice_growth.z : r.slot_crevice_growth.w));
    RecipeEcoTraits t;
    t.soil_fertility    = fert;
    t.crevice_growth    = crev;
    t.root_tint_weight  = saturate(fert * 0.85f + 0.10f);
    t.moisture_bias     = saturate(r.eco_env_rules.x);
    t.loose_litter_rate = saturate(fert * 0.65f);
    return t;
}

public float recipe_prop_weight(BiomeRecipe r, uint arch) {
    if (arch == 0u)  return r.prop_weights_0_3.x;
    if (arch == 1u)  return r.prop_weights_0_3.y;
    if (arch == 2u)  return r.prop_weights_0_3.z;
    if (arch == 3u)  return r.prop_weights_0_3.w;
    if (arch == 4u)  return r.prop_weights_4_7.x;
    if (arch == 5u)  return r.prop_weights_4_7.y;
    if (arch == 6u)  return r.prop_weights_4_7.z;
    if (arch == 7u)  return r.prop_weights_4_7.w;
    if (arch == 8u)  return r.prop_weights_8_11.x;
    if (arch == 9u)  return r.prop_weights_8_11.y;
    if (arch == 10u) return r.prop_weights_8_11.z;
    return r.prop_weights_8_11.w;
}

public float recipe_prop_scale(BiomeRecipe r, uint arch) {
    if (arch == 0u)  return r.prop_scales_0_3.x;
    if (arch == 1u)  return r.prop_scales_0_3.y;
    if (arch == 2u)  return r.prop_scales_0_3.z;
    if (arch == 3u)  return r.prop_scales_0_3.w;
    if (arch == 4u)  return r.prop_scales_4_7.x;
    if (arch == 5u)  return r.prop_scales_4_7.y;
    if (arch == 6u)  return r.prop_scales_4_7.z;
    if (arch == 7u)  return r.prop_scales_4_7.w;
    if (arch == 8u)  return r.prop_scales_8_11.x;
    if (arch == 9u)  return r.prop_scales_8_11.y;
    if (arch == 10u) return r.prop_scales_8_11.z;
    return r.prop_scales_8_11.w;
}

// Compute data-driven fog color from BiomeRecipe (blends cool/warm horizon mist with sun scatter)
public half3 recipe_eval_fog_color(BiomeRecipe r, half3 view_dir, half3 light_dir) {
    half sun_align = pow(saturate(dot(-view_dir, light_dir)), 2.6h);
    half3 base_fog = half3(r.fog_col_density.rgb);
    half3 sun_fog  = lerp(half3(r.sun_col_intensity.rgb) * 0.92h, half3(0.95h, 0.96h, 1.00h), half(r.particle_col_snow.w));
    return lerp(base_fog, sun_fog, sun_align);
}
