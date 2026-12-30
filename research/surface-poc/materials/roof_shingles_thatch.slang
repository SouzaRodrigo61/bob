#pragma once
// =============================================================================
// Bob Procedural Material: Architectural Roof Shingles & Medieval Thatch (AAA)
// Styles: 0 = Weathered terracotta beaver-tail clay shingles (default)
//         1 = Medieval layered overlapping reed/straw thatch bundles
// License: MIT (100% clean-room implementation, zero external dependencies).
// Targets: Metal MSL/AIR (macOS), Vulkan SPIR-V 1.5, D3D12 HLSL SM 6.0, CPU.
// =============================================================================

#include "../material_kit.slang"

MaterialEcoTraits defaultRoofShinglesEcoTraits(uint seed = 42u) {
    MaterialEcoTraits e = mk_default_eco_traits(seed);
    e.wetness = 0.0f; e.wear = 0.48f; e.moss_cover = 0.52f; e.dust = 0.14f; e.scale_m = 0.90f;
    return e;
}

// Signed distance to a chamfered beaver-tail clay roof tile (>0 inside, 0 at perimeter).
// loc.y increases downward toward the overhanging distal lip (+y = free lower nose).
static float rs_tile_sdf(float2 loc, float half_w, float tip_y, float chamfer, float edge_wobble) {
    float ax = abs(loc.x);
    float shoulder_y = tip_y - chamfer;
    float t_taper = saturate((loc.y - shoulder_y) / max(chamfer, 0.12f));
    float taper_w = lerp(half_w, half_w * 0.15f, t_taper * (0.80f + 0.20f * t_taper));
    float dx = ax - taper_w;
    float dy = max(loc.y - tip_y, -1.38f - loc.y);
    float rad = 0.062f;
    float2 q = max(float2(dx, dy) + float2(rad, rad), float2(0.0f, 0.0f));
    return -(length(q) + min(max(dx + rad, dy + rad), 0.0f) - rad) + edge_wobble;
}

struct RsTileHit {
    float height_mm, d_edge, bevel_band, lip_rim, seam_mask, under_shadow, rain_streak;
    float2 local_uv, rnd_a, rnd_b;
    float rnd_c;
};

static RsTileHit rs_eval_shingle_grid(float2 uv01, uint seed) {
    // 10x10 staggered courses on 0.90 m span (~9 cm exposed pitch; exact [0,1)^2 periodic).
    // Flip V so +y points downward in world/arena space (tiles hang naturally down).
    const int2 grid = int2(10, 10);
    float2 uv_flip = float2(frac(uv01.x), 1.0f - frac(uv01.y));
    float2 uv_w = mk_domain_warp_tile(uv_flip, int2(2, 2), 0.015f, seed + 11u);
    float2 q = frac(uv_w) * float2(grid);
    int base_y = clamp(int(floor(q.y)), 0, grid.y - 1);
    float fy = q.y - float(base_y);

    // Organic hand-molded clay rim wobble & micro-chipping
    float2 edge_uv = mk_domain_warp_tile(uv_w, int2(14, 14), 0.007f, seed + 23u);
    float wob1 = mk_fbm_tile(edge_uv, int2(42, 42), 3, 0.54f, seed + 29u) * 2.0f - 1.0f;
    float wob2 = mk_fbm_tile(edge_uv, int2(110, 110), 2, 0.52f, seed + 53u) * 2.0f - 1.0f;
    float edge_wobble = wob1 * 0.022f + wob2 * 0.010f;
    float chip_field = smoothstep(0.56f, 0.84f, mk_fbm_tile(edge_uv, int2(76, 76), 3, 0.56f, seed + 331u));

    float best_prio = -1e9f, best_h = -10.5f, best_dedge = -1.0f, best_bevel = 0.0f, best_lip = 0.0f;
    int best_dy = 99;
    float2 best_loc = float2(0.0f), best_ra = float2(0.5f), best_rb = float2(0.5f);
    float best_rc = 0.5f, up_sh_m2 = 0.0f, up_sh_m1 = 0.0f, up_sh_0 = 0.0f;

    for (int dy = -2; dy <= 1; ++dy) {
        int row_w = mk_wrap_i(base_y + dy, grid.y);
        float stagger = ((row_w & 1) != 0) ? 0.5f : 0.0f;
        float row_jitter = (mk_hash21(int2(row_w, 13), seed + 79u) - 0.5f) * 0.16f;
        float qx_row = q.x - stagger - row_jitter;
        int base_x = int(floor(qx_row));
        float fx_row = qx_row - float(base_x);

        for (int dx = -1; dx <= 1; ++dx) {
            int col_w = mk_wrap_i(base_x + dx, grid.x);
            int2 cid = int2(col_w, row_w);
            float2 ra = mk_hash22(cid, seed + 101u);
            float2 rb = mk_hash22(cid, seed + 197u);
            float  rc = mk_hash21(cid, seed + 283u);

            // Hand-laid lateral/vertical jitter & slight skew per tile (breaks FFT periodicity)
            float cx = float(dx) + 0.5f + (ra.x - 0.5f) * 0.088f;
            float cy = float(dy) + 0.5f + (ra.y - 0.5f) * 0.105f;
            float2 loc = mk_rot2(float2(fx_row - cx, fy - cy), (rb.x - 0.5f) * 0.072f);

            float half_w  = 0.484f - (rc - 0.5f) * 0.032f;
            float tip_y   = 0.78f + (rb.y - 0.5f) * 0.105f;
            float chamfer = 0.54f + (ra.x - 0.5f) * 0.12f;

            float chip_zone = smoothstep(-0.02f, 0.62f, loc.y);
            float d_edge = rs_tile_sdf(loc, half_w, tip_y, chamfer, edge_wobble - chip_field * 0.028f * chip_zone);

            // Razor-tight contact shadow tucked right under the thick overhanging lower lip
            float sh_dist = rs_tile_sdf(loc - float2(0.014f, 0.068f), half_w * 0.995f, tip_y + 0.018f, chamfer, edge_wobble * 0.4f);
            float sh_mask = smoothstep(-0.072f, 0.024f, sh_dist) * smoothstep(-0.10f, 0.35f, loc.y);
            if (dy == -2) up_sh_m2 = max(up_sh_m2, sh_mask);
            else if (dy == -1) up_sh_m1 = max(up_sh_m1, sh_mask);
            else if (dy == 0) up_sh_0 = max(up_sh_0, sh_mask);

            if (d_edge > 0.0f) {
                float prio = -float(dy) * 10.0f + rc * 0.15f;
                if (prio > best_prio) {
                    float slope_t = saturate((loc.y + 0.72f) / max(tip_y + 0.72f, 0.5f));
                    float bevel_w = 0.062f;
                    float bevel_t = saturate(d_edge / bevel_w);
                    float bevel_prof = smoothstep(0.0f, 1.0f, bevel_t);

                    float camber_mm = (0.30f - 0.90f * loc.x * loc.x) * (0.55f + 0.90f * rb.y);
                    float tilt_mm = (rb.x - 0.5f) * 3.2f * loc.x + (rb.y - 0.5f) * 2.4f * loc.y;
                    float lift_mm = (rc - 0.5f) * 3.4f;

                    // ~21 mm overhang relief + clean chamfered clay lip (zero POM stair-stepping)
                    float body_h_mm = lerp(-8.2f, 9.6f, slope_t) + camber_mm + tilt_mm + lift_mm;
                    float edge_drop_mm = lerp(6.0f, 11.5f, smoothstep(-0.10f, 0.65f, loc.y));
                    float h_tile = body_h_mm - (1.0f - bevel_prof) * edge_drop_mm;

                    best_prio = prio; best_dy = dy; best_h = h_tile; best_dedge = d_edge;
                    best_bevel = smoothstep(0.0f, 0.42f, bevel_t) * (1.0f - smoothstep(0.58f, 1.0f, bevel_t));
                    best_lip = smoothstep(0.16f, 0.70f, loc.y) * (1.0f - smoothstep(0.0f, 0.11f, d_edge));
                    best_loc = loc; best_ra = ra; best_rb = rb; best_rc = rc;
                }
            }
        }
    }

    float under_sh = 0.0f;
    if (best_dy == 1) under_sh = max(up_sh_0, up_sh_m1 * 0.55f);
    else if (best_dy == 0) under_sh = max(up_sh_m1, up_sh_m2 * 0.55f);
    else if (best_dy == -1) under_sh = up_sh_m2;

    float win_seam = (best_dedge < 0.0f) ? 1.0f : (1.0f - smoothstep(0.0f, 0.036f, best_dedge));

    RsTileHit hit;
    hit.height_mm = best_h; hit.d_edge = best_dedge; hit.bevel_band = best_bevel; hit.lip_rim = best_lip;
    hit.seam_mask = saturate(win_seam);
    hit.under_shadow = saturate(under_sh);
    hit.rain_streak = saturate(1.0f - smoothstep(-0.55f, 0.18f, best_loc.y));
    hit.local_uv = best_loc; hit.rnd_a = best_ra; hit.rnd_b = best_rb; hit.rnd_c = best_rc;
    return hit;
}

static MaterialEvalOut rs_eval_terracotta_shingles(float2 uv01, MaterialEcoTraits eco) {
    float2 uv = float2(frac(uv01.x), 1.0f - frac(uv01.y));
    uint seed = eco.seed;
    RsTileHit t = rs_eval_shingle_grid(uv01, seed);

    float2 tile_uv = frac(t.local_uv * 0.45f + t.rnd_a * 0.91f);
    float2 warp_clay = mk_domain_warp_tile(uv, int2(6, 6), 0.026f, seed + 401u);
    float2 warp_fine = mk_domain_warp_tile(uv, int2(24, 24), 0.007f, seed + 419u);

    // Crisp multi-scale porous kiln-fired clay grain, sand grog, extrusion streaks & micro-pores
    float clay_macro = mk_fbm_tile(warp_clay, int2(8, 8), 5, 0.56f, seed + 431u);
    float clay_drag  = mk_fbm_tile(float2(tile_uv.x, tile_uv.y * 0.22f), int2(32, 8), 4, 0.56f, seed + 467u);
    float clay_grit  = mk_fbm_tile(warp_fine, int2(96, 96), 4, 0.62f, seed + 503u);
    float clay_sand  = mk_fbm_tile(uv, int2(240, 240), 3, 0.62f, seed + 541u);
    float clay_micro = mk_fbm_tile(uv, int2(460, 460), 2, 0.58f, seed + 557u);
    float pit_n      = mk_fbm_tile(warp_fine, int2(128, 128), 3, 0.60f, seed + 577u) * 0.55f + clay_sand * 0.45f;
    float clay_pits  = smoothstep(0.62f, 0.84f, pit_n);
    float sand_speck = smoothstep(0.66f, 0.86f, clay_sand * 0.55f + clay_micro * 0.45f);
    float hairline   = smoothstep(0.83f, 0.96f, mk_ridged_tile(warp_clay, int2(12, 22), 4, 0.54f, seed + 647u)) * smoothstep(0.42f, 0.92f, t.rnd_c);

    // Strong crisp normal-driving micro-relief (coarse grog + sand grain + firing pits + cracks)
    float h_micro_mm = (clay_macro - 0.5f) * 1.40f + (clay_drag - 0.5f) * 0.85f + (clay_grit - 0.5f) * 1.65f
                     + (clay_sand - 0.5f) * 1.15f + (clay_micro - 0.5f) * 0.55f - clay_pits * 1.25f - hairline * 1.10f;
    float h_mm = t.height_mm + h_micro_mm * (1.0f - t.seam_mask * 0.72f);

    // Rich historic kiln-fired terracotta & smoked dark clay palette (ref_roof_tiles.jpg)
    float3 clay_terra  = float3(0.355f, 0.125f, 0.058f);
    float3 clay_salmon = float3(0.465f, 0.205f, 0.105f);
    float3 clay_umber  = float3(0.118f, 0.062f, 0.042f);
    float3 clay_soot   = float3(0.038f, 0.031f, 0.027f);
    float3 clay_chip   = float3(0.515f, 0.258f, 0.135f);

    // Strong macro weathering & per-tile firing diversity (crushes periodic FFT spike!)
    float macro_patch = mk_fbm_tile(uv, int2(2, 2), 4, 0.56f, seed + 661u);
    float3 tile_col = lerp(clay_terra, clay_salmon, t.rnd_a.x);
    tile_col = lerp(tile_col, clay_umber, smoothstep(0.20f, 0.80f, t.rnd_a.y * 0.62f + macro_patch * 0.38f) * 0.84f);
    tile_col = lerp(tile_col, clay_soot, smoothstep(0.58f, 0.90f, t.rnd_b.x * 0.64f + (1.0f - macro_patch) * 0.36f) * 0.88f);

    // Crisp granular kiln-fired clay texture contrast (mineral flecks, dark iron pores, firing mottle)
    float rain_grime = saturate(t.rain_streak * 0.65f + t.under_shadow * 0.45f) * smoothstep(0.30f, 0.78f, clay_macro);
    tile_col *= lerp(0.72f, 1.28f, clay_macro) * lerp(0.84f, 1.16f, clay_drag);
    tile_col *= lerp(0.68f, 1.32f, clay_grit * 0.45f + clay_sand * 0.35f + clay_micro * 0.20f);
    tile_col = lerp(tile_col, tile_col * 1.45f + float3(0.04f, 0.03f, 0.02f), sand_speck * 0.38f);
    tile_col = lerp(tile_col, clay_soot * 0.75f, rain_grime * (0.42f + 0.34f * saturate(eco.wear)));
    float rim_wear = saturate((t.bevel_band * 0.75f + t.lip_rim * 0.65f) * (0.45f + 0.55f * saturate(eco.wear)));
    tile_col = lerp(tile_col, clay_chip, rim_wear * 0.42f);
    tile_col *= lerp(1.0f, 0.38f, clay_pits * 0.88f) * lerp(1.0f, 0.32f, hairline * 0.85f);

    // Clustered organic biological weathering (localized patches, NOT uniform per-tile bands!)
    float moss_cov = saturate(eco.moss_cover);
    float2 bio_w = mk_domain_warp_tile(uv, int2(5, 5), 0.042f, seed + 701u);
    float bio_cluster = smoothstep(0.38f, 0.76f, mk_fbm_tile(bio_w, int2(4, 4), 3, 0.55f, seed + 719u));
    float moss_n = mk_fbm_tile(bio_w, int2(28, 28), 4, 0.60f, seed + 733u);
    float seam_shelter = saturate(t.seam_mask * 0.85f + t.under_shadow * 0.75f + t.rain_streak * 0.22f);
    float moss_mask = smoothstep(0.42f, 0.72f, moss_n * 0.68f + seam_shelter * 0.45f) * moss_cov * seam_shelter * (0.20f + 0.80f * bio_cluster);

    // High-contrast crisp pale sage-white crustose lichen splatters on older weathered tiles
    float lichen_macro = mk_fbm_tile(bio_w, int2(14, 14), 4, 0.58f, seed + 773u);
    float lichen_crisp = mk_fbm_tile(bio_w, int2(72, 72), 3, 0.60f, seed + 809u) * 0.55f + clay_sand * 0.45f;
    float lichen_bias  = smoothstep(0.38f, 0.82f, t.rnd_b.x * 0.60f + bio_cluster * 0.40f);
    float lichen_mask  = smoothstep(0.58f, 0.72f, lichen_macro * 0.50f + lichen_crisp * 0.50f) * moss_cov * lichen_bias * (1.0f - t.seam_mask * 0.65f);

    float3 moss_col   = lerp(float3(0.042f, 0.078f, 0.018f), float3(0.125f, 0.168f, 0.036f), clay_grit);
    float3 lichen_col = lerp(float3(0.320f, 0.345f, 0.285f), float3(0.545f, 0.560f, 0.495f), clay_sand);
    tile_col = lerp(lerp(tile_col, moss_col, saturate(moss_mask * 0.92f)), lichen_col, saturate(lichen_mask * 0.90f));
    h_mm += moss_mask * 1.45f + lichen_mask * 0.35f;

    // Crisp dark contact shadows under tile lips and deep narrow seams
    float3 alb = lerp(tile_col, float3(0.018f, 0.016f, 0.015f), t.seam_mask * 0.88f);
    alb *= lerp(1.0f, 0.16f, t.under_shadow * 0.92f);
    alb  = lerp(alb, float3(0.225f, 0.198f, 0.168f), saturate(eco.dust) * saturate(t.seam_mask * 0.42f + t.under_shadow * 0.28f) * 0.20f);

    float r_clay = clamp(lerp(0.68f, 0.86f, saturate(clay_grit * 0.48f + clay_sand * 0.32f + t.rnd_c * 0.20f))
                         + clay_pits * 0.05f + rim_wear * 0.03f + rain_grime * 0.04f - (1.0f - saturate(eco.wear)) * 0.03f, 0.65f, 0.90f);
    float rough = lerp(r_clay, 0.93f, saturate(moss_mask * 0.78f + lichen_mask * 0.45f + t.seam_mask * 0.65f));

    MaterialEvalOut o = mk_zero_eval_out();
    o.height_mm = clamp(h_mm, -13.0f, 13.0f);
    o.albedo    = alb;
    o.roughness = clamp(rough, 0.65f, 0.94f);
    o.metallic  = 0.0f;
    o.ao        = clamp(1.0f - t.under_shadow * 0.76f - t.seam_mask * 0.70f - clay_pits * 0.16f - hairline * 0.22f, 0.06f, 1.0f);
    o.cavity    = saturate(t.seam_mask * 0.92f + t.under_shadow * 0.76f + clay_pits * 0.26f + hairline * 0.34f);
    o.porosity  = lerp(0.68f, 0.88f, saturate(moss_mask + t.seam_mask));
    mk_apply_porosity(o, eco.wetness);
    return mk_clamp_pbr(o);
}

static MaterialEvalOut rs_eval_medieval_thatch(float2 uv01, MaterialEcoTraits eco) {
    float2 uv = float2(frac(uv01.x), 1.0f - frac(uv01.y));
    uint seed = eco.seed;

    // 4 overlapping horizontal reed/straw courses with organic wavy cut butt edges
    float course_wave = (mk_fbm_tile(uv, int2(4, 2), 3, 0.52f, seed + 907u) - 0.5f) * 0.22f
                      + (mk_fbm_tile(uv, int2(16, 4), 3, 0.50f, seed + 941u) - 0.5f) * 0.09f;
    float y_course = frac(uv.y * 4.0f + course_wave);
    int   c_idx    = mk_wrap_i(int(floor(uv.y * 4.0f + course_wave)), 4);
    float c_rnd    = mk_hash21(int2(c_idx, 3), seed + 971u);

    // Directional vertical straw/reed stalks with natural splay warp
    float2 uv_splay = mk_domain_warp_tile(uv, int2(8, 3), 0.014f, seed + 1009u);
    float bundle_mound = mk_fbm_tile(uv_splay, int2(10, 4), 3, 0.52f, seed + 1039u);
    float stalk_coarse = mk_ridged_tile(uv_splay, int2(52, 6), 3, 0.54f, seed + 1069u);
    float stalk_fine   = mk_ridged_tile(uv_splay, int2(136, 12), 3, 0.55f, seed + 1097u);
    float stalk_micro  = mk_vnoise_tile(uv_splay, int2(256, 24), seed + 1129u);
    float stalk_var    = mk_vnoise_tile(uv_splay, int2(76, 8), seed + 1163u);

    float step_drop    = smoothstep(0.86f, 0.99f, y_course);
    float under_shadow = (1.0f - smoothstep(0.0f, 0.24f, y_course)) * (0.72f + 0.28f * stalk_coarse);
    float butt_tips    = smoothstep(0.76f, 0.97f, y_course);

    float stalk_profile = stalk_coarse * 0.58f + stalk_fine * 0.30f + stalk_micro * 0.12f;
    float h_course_mm = lerp(-9.5f, 11.5f, smoothstep(0.0f, 0.90f, y_course)) * (1.0f - step_drop * 0.78f);
    float h_mm = clamp(h_course_mm + (stalk_profile - 0.45f) * 5.8f + (bundle_mound - 0.5f) * 3.4f, -14.5f, 14.5f);

    float3 alb = lerp(float3(0.325f, 0.232f, 0.105f), float3(0.415f, 0.328f, 0.175f), stalk_var);
    float weather_w = saturate(0.28f + 0.48f * saturate(eco.wear) + 0.32f * butt_tips + (c_rnd - 0.5f) * 0.20f);
    alb = lerp(alb, float3(0.165f, 0.152f, 0.128f), weather_w * smoothstep(0.25f, 0.85f, bundle_mound * 0.6f + stalk_fine * 0.4f));
    float groove_mask = saturate(1.0f - smoothstep(0.14f, 0.58f, stalk_profile));
    alb = lerp(alb, float3(0.062f, 0.048f, 0.032f), saturate(groove_mask * 0.78f + under_shadow * 0.72f));
    float moss_m = smoothstep(0.58f, 0.84f, mk_fbm_tile(uv, int2(10, 6), 3, 0.55f, seed + 1201u)) * saturate(eco.moss_cover) * (0.35f + 0.65f * under_shadow);
    alb = lerp(alb, float3(0.075f, 0.105f, 0.032f), moss_m * 0.65f);

    MaterialEvalOut o = mk_zero_eval_out();
    o.height_mm = h_mm;
    o.albedo    = alb;
    o.roughness = clamp(lerp(0.76f, 0.94f, saturate(groove_mask * 0.55f + weather_w * 0.35f + (1.0f - stalk_micro) * 0.20f)), 0.74f, 0.95f);
    o.metallic  = 0.0f;
    o.ao        = clamp(1.0f - under_shadow * 0.65f - groove_mask * 0.45f, 0.12f, 1.0f);
    o.cavity    = saturate(groove_mask * 0.75f + under_shadow * 0.70f);
    o.porosity  = 0.84f;
    mk_apply_porosity(o, eco.wetness);
    return mk_clamp_pbr(o);
}

MaterialEvalOut evalRoofShinglesThatch(float2 uv, MaterialEcoTraits eco) {
    return rs_eval_terracotta_shingles(uv, eco);
}

MaterialEvalOut evalRoofShinglesThatch(float2 uv, uint seed) {
    return rs_eval_terracotta_shingles(uv, defaultRoofShinglesEcoTraits(seed));
}

MaterialEvalOut evalRoofShinglesStyle(float2 uv, uint seed, uint style_id) {
    MaterialEcoTraits eco = defaultRoofShinglesEcoTraits(seed);
    return (style_id == 1u) ? rs_eval_medieval_thatch(uv, eco) : rs_eval_terracotta_shingles(uv, eco);
}
