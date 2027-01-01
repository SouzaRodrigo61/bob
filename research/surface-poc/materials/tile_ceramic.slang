// =============================================================================
// Bob Express Material: Matte Satin Porcelain / Natural Ceramic Floor Tiles
// Target: HomeARC & Aethera interiors (rooms, kitchens, architectural floors).
// License: MIT (100% clean-room implementation, zero external assets).
// =============================================================================
#include "../material_kit.slang"

MaterialEcoTraits defaultTileCeramicEcoTraits(uint seed) {
    MaterialEcoTraits e = mk_default_eco_traits(seed);
    e.wetness = 0.0f; e.wear = 0.20f; e.moss_cover = 0.0f; e.dust = 0.14f; e.scale_m = 0.90f;
    return e;
}
static float tc_sd_rounded_box(float2 p, float2 half_ext, float radius) {
    float2 q = abs(p) - half_ext + float2(radius, radius);
    return length(max(q, float2(0.0f, 0.0f))) + min(max(q.x, q.y), 0.0f) - radius;
}
MaterialEvalOut evalTileCeramic(float2 uv01, MaterialEcoTraits eco) {
    float tile_span_m = max(eco.scale_m, 0.20f);
    // 3x4 staggered honed limestone/ceramic tiles with organic mortar wobble & DSLR micro-relief
    const int2 grid = int2(3, 4);
    float2 uv = frac(uv01);
    float2 macro_warp = float2((mk_fbm_tile(uv, int2(2, 2), 3, 0.52f, eco.seed + 7u) - 0.5f) * 0.022f,
                               (mk_fbm_tile(uv, int2(2, 2), 3, 0.52f, eco.seed + 13u) - 0.5f) * 0.022f);
    float2 wuv = frac(uv + macro_warp);
    float row_f = wuv.y * float(grid.y); int row = int(floor(row_f));
    float col_f = wuv.x * float(grid.x) + (((row & 1) != 0) ? 0.5f : 0.0f); int col = int(floor(col_f));
    int2 cell = mk_wrap_i2(int2(col, row), grid);
    float2 local01 = float2(frac(col_f), frac(row_f));
    float2 cell_mm = (tile_span_m * 1000.0f) / float2(float(grid.x), float(grid.y));
    float2 p_mm = (local01 - 0.5f) * cell_mm;
    float2 rnd_a = mk_hash22(cell, eco.seed + 17u), rnd_b = mk_hash22(cell, eco.seed + 73u);
    float  rnd_c = mk_hash21(cell, eco.seed + 149u);
    float joint_half_mm = lerp(2.00f, 3.10f, rnd_c), bevel_mm = lerp(2.80f, 4.40f, rnd_a.y), corner_r_mm = lerp(2.50f, 4.80f, rnd_b.x);
    float2 tile_shift_mm = (rnd_b - 0.5f) * 2.80f, half_ext_mm = 0.5f * cell_mm - float2(joint_half_mm, joint_half_mm);

    float edge_wobble = (mk_fbm_tile(uv, int2(12, 12), 3, 0.54f, eco.seed + 193u) - 0.5f) * 2.20f
                      + (mk_fbm_tile(uv, int2(38, 38), 3, 0.56f, eco.seed + 211u) - 0.5f) * 1.15f
                      + (mk_fbm_tile(uv, int2(96, 96), 2, 0.55f, eco.seed + 229u) - 0.5f) * 0.52f;
    float sdf_mm = tc_sd_rounded_box(p_mm - tile_shift_mm, half_ext_mm, corner_r_mm) + edge_wobble;

    float grout_mask = smoothstep(-0.26f, 0.34f, sdf_mm);
    float tile_mask  = 1.0f - grout_mask;
    float bevel_t    = saturate((-sdf_mm) / bevel_mm);
    float bevel_prof = smoothstep(0.0f, 1.0f, bevel_t);
    float bevel_band = smoothstep(0.0f, 0.42f, bevel_t) * (1.0f - smoothstep(0.58f, 1.0f, bevel_t));

    // Per-tile decoupled rotated mineral coordinates + world-space patina
    float grain_ang = (rnd_b.x - 0.5f) * 0.95f + floor(rnd_b.y * 4.0f) * (MK_PI * 0.5f);
    float2 rot_uv = frac(mk_rot2(local01 - 0.5f, grain_ang) * 0.88f + rnd_a * 0.93f);
    float2 warp1  = mk_domain_warp_tile(rot_uv, int2(3, 3), 0.14f, eco.seed + 307u);
    float2 warp2  = mk_domain_warp_tile(warp1, int2(7, 7), 0.060f, eco.seed + 349u);

    // Rich crisp DSLR honed travertine/ceramic micro-structure: strata, veins, mineral pits & crisp grit
    float strata_wave  = 0.5f + 0.5f * sin(warp2.y * MK_TAU * 2.8f + warp1.x * 4.6f + rnd_c * MK_TAU);
    float cloud_macro  = mk_fbm_tile(warp1, int2(4, 4), 5, 0.56f, eco.seed + 353u);
    float cloud_mid    = mk_fbm_tile(warp2, int2(12, 12), 5, 0.58f, eco.seed + 389u);
    float world_patina = mk_fbm_tile(uv, int2(4, 4), 4, 0.55f, eco.seed + 397u);
    float vein_light   = smoothstep(0.62f, 0.88f, mk_ridged_tile(warp2, int2(6, 7), 5, 0.54f, eco.seed + 409u));
    float vein_dark    = smoothstep(0.66f, 0.90f, mk_ridged_tile(frac(warp2 + float2(0.31f, 0.47f)), int2(7, 8), 5, 0.52f, eco.seed + 443u));
    float fine_silt    = mk_fbm_tile(rot_uv, int2(64, 64), 5, 0.64f, eco.seed + 467u);
    float ultra_grain  = mk_fbm_tile(uv, int2(180, 180), 4, 0.62f, eco.seed + 499u);
    float crisp_micro  = mk_fbm_tile(uv, int2(380, 380), 3, 0.60f, eco.seed + 509u);
    float kiln_pits    = smoothstep(0.62f, 0.85f, mk_fbm_tile(rot_uv, int2(84, 84), 3, 0.56f, eco.seed + 521u));
    float trav_pore    = smoothstep(0.68f, 0.88f, mk_ridged_tile(rot_uv, int2(32, 18), 3, 0.54f, eco.seed + 533u));
    float ochre_fleck  = smoothstep(0.66f, 0.85f, mk_fbm_tile(warp2, int2(52, 52), 3, 0.56f, eco.seed + 547u));

    // Tactile DSLR relief: crisp mineral pits, weathered limestone/ceramic micro-grain & lippage
    float glaze_wave = (cloud_macro - 0.5f) * 0.68f
                     + (cloud_mid - 0.5f) * 0.58f
                     + (fine_silt - 0.5f) * 0.72f
                     + (ultra_grain - 0.5f) * 0.58f
                     + (crisp_micro - 0.5f) * 0.38f
                     - kiln_pits * 1.25f
                     - trav_pore * 0.95f
                     - vein_dark * 0.48f;
    float2 tilt = (rnd_b - 0.5f) * 0.0034f;
    float lippage_mm = (rnd_c - 0.5f) * 0.68f + dot(tilt, p_mm);
    float h_tile_mm = lippage_mm + glaze_wave - (1.0f - bevel_prof) * 1.75f;

    // Recessed matte sandy cementitious grout (-2.6 mm nominal, concave meniscus + coarse quartz sand)
    float grout_center = saturate(sdf_mm / max(joint_half_mm, 0.5f));
    float grout_sand   = (mk_fbm_tile(uv, int2(140, 140), 4, 0.64f, eco.seed + 631u) - 0.5f) * 1.45f;
    float grout_micro  = (mk_fbm_tile(uv, int2(320, 320), 3, 0.62f, eco.seed + 683u) - 0.5f) * 0.80f;
    float h_grout_mm   = -2.55f - 0.48f * smoothstep(0.0f, 1.0f, grout_center) + grout_sand + grout_micro;
    float h_mm = lerp(h_tile_mm, h_grout_mm, grout_mask);

    // High-contrast photographic honed warm limestone / rustic ceramic palette (linear RGB)
    float3 stone_ivory = float3(0.685f, 0.605f, 0.495f);
    float3 stone_warm  = float3(0.395f, 0.335f, 0.268f);
    float3 stone_umbra = float3(0.165f, 0.138f, 0.110f);
    float3 calcite_col = float3(0.790f, 0.735f, 0.645f);
    float3 mineral_dk  = float3(0.068f, 0.054f, 0.042f);
    float3 ochre_spot  = float3(0.415f, 0.245f, 0.110f);

    float strata_mix = saturate(cloud_macro * 0.46f + strata_wave * 0.24f + cloud_mid * 0.30f);
    float3 tile_alb = lerp(stone_warm, stone_ivory, smoothstep(0.14f, 0.84f, strata_mix));
    tile_alb = lerp(tile_alb, stone_umbra, smoothstep(0.46f, 0.86f, cloud_mid) * 0.58f);
    tile_alb = lerp(tile_alb, calcite_col, vein_light * 0.56f);
    tile_alb = lerp(tile_alb, mineral_dk, saturate(vein_dark * 0.52f + kiln_pits * 0.76f + trav_pore * 0.64f));
    tile_alb = lerp(tile_alb, ochre_spot, ochre_fleck * 0.60f);
    tile_alb *= lerp(0.68f, 1.34f, saturate(fine_silt * 0.42f + ultra_grain * 0.36f + crisp_micro * 0.22f));
    tile_alb *= lerp(0.80f, 1.20f, world_patina);
    // Natural kiln-batch per-tile tonal & warmth variation (warm ochre vs cool grey-taupe)
    float3 batch_tint = lerp(float3(0.80f, 0.86f, 0.96f), float3(1.20f, 1.06f, 0.88f), rnd_a.x);
    tile_alb *= batch_tint * lerp(0.68f, 1.30f, rnd_a.y);
    tile_alb = lerp(tile_alb, tile_alb * 1.14f, bevel_band * 0.48f);

    // Mid-tone sandy cementitious grout (rich natural contrast without black wireframe)
    float grout_var  = mk_fbm_tile(uv, int2(28, 28), 3, 0.56f, eco.seed + 739u);
    float3 grout_alb = lerp(float3(0.068f, 0.060f, 0.052f), float3(0.165f, 0.148f, 0.128f), grout_var);
    grout_alb = lerp(grout_alb, float3(0.320f, 0.290f, 0.252f), smoothstep(0.50f, 0.84f, grout_micro + 0.5f) * 0.54f);
    grout_alb *= lerp(0.70f, 1.30f, saturate(grout_sand * 0.85f + 0.5f));

    // Subtle mineral dust in recessed grout and worn bevel edges
    float3 dust_col = float3(0.27f, 0.245f, 0.212f);
    float dust_w = saturate(eco.dust) * (0.05f * tile_mask + 0.18f * bevel_band + 0.26f * grout_mask);
    float3 albedo = lerp(lerp(tile_alb, grout_alb, grout_mask), dust_col, dust_w);

    // Roughness: satin-honed ceramic/limestone [0.22, 0.38] vs coarse matte grout [0.86, 0.95]
    float r_tile = lerp(0.24f, 0.365f, saturate(cloud_mid * 0.32f + fine_silt * 0.30f + ultra_grain * 0.20f + kiln_pits * 0.38f + trav_pore * 0.30f));
    r_tile += (rnd_c - 0.5f) * 0.030f + bevel_band * 0.030f - saturate(eco.wear) * 0.030f + saturate(eco.dust) * 0.025f;
    r_tile = clamp(r_tile, 0.22f, 0.38f);
    float r_grout = clamp(lerp(0.875f, 0.948f, saturate(grout_var * 0.55f + (grout_sand + 0.35f) * 0.50f)), 0.86f, 0.95f);
    float roughness = lerp(r_tile, r_grout, grout_mask);

    MaterialEvalOut o = mk_zero_eval_out();
    o.height_mm = h_mm;
    o.albedo    = clamp(albedo, float3(0.03f), float3(0.84f));
    o.roughness = roughness;
    o.metallic  = 0.0f;
    o.cavity    = saturate(max(smoothstep(0.0f, 0.04f, grout_mask) * 0.22f, grout_mask * 0.95f) + bevel_band * 0.24f + (kiln_pits * 0.16f + trav_pore * 0.12f) * tile_mask);
    o.ao        = saturate(1.0f - grout_mask * (0.45f + 0.18f * (1.0f - grout_center)) - bevel_band * 0.12f - kiln_pits * 0.14f - trav_pore * 0.10f);
    o.porosity  = lerp(0.08f, 0.84f, grout_mask);
    mk_apply_porosity(o, eco.wetness);
    return mk_clamp_pbr(o);
}
