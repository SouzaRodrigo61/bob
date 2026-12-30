#pragma once
// =============================================================================
// Bob Procedural Material: Architectural Roof Shingles & Medieval Thatch (AAA)
// Styles: 0 = Weathered terracotta beaver-tail clay shingles (Thun Castle ref)
//         1 = Medieval layered overlapping reed/straw thatch bundles
// License: MIT (100% clean-room implementation, zero external dependencies).
// Targets: Metal MSL/AIR (macOS), Vulkan SPIR-V 1.5, D3D12 HLSL SM 6.0, CPU.
// =============================================================================

#include "../material_kit.slang"

MaterialEcoTraits defaultRoofShinglesEcoTraits(uint seed = 42u) {
    MaterialEcoTraits e = mk_default_eco_traits(seed);
    e.wetness = 0.0f; e.wear = 0.45f; e.moss_cover = 0.50f; e.dust = 0.14f; e.scale_m = 0.90f;
    return e;
}

// Signed distance to a crisp chamfered beaver-tail clay roof tile (>0 inside).
// loc.y increases downward toward the overhanging distal lip (+y = free lower nose).
static float rs_tile_sdf(float2 loc, float half_w, float tip_y, float chamfer, float edge_wobble) {
    float ax = abs(loc.x);
    float shoulder_y = tip_y - chamfer;
    float t_taper = saturate((loc.y - shoulder_y) / max(chamfer, 0.12f));
    float taper_w = lerp(half_w, half_w * 0.18f, t_taper * (0.80f + 0.20f * t_taper));
    float dx = ax - taper_w;
    float dy = max(loc.y - tip_y, -1.42f - loc.y);
    float rad = 0.048f;
    float2 q = max(float2(dx, dy) + float2(rad, rad), float2(0.0f, 0.0f));
    return -(length(q) + min(max(dx + rad, dy + rad), 0.0f) - rad) + edge_wobble;
}

struct RsTileHit {
    float height_mm, d_edge, bevel_band, lip_rim, seam_mask, under_shadow, rain_zone, chip_mask;
    float2 local_uv, rnd_a, rnd_b;
    float rnd_c;
};

static RsTileHit rs_eval_shingle_grid(float2 uv01, uint seed) {
    // 12x12 staggered courses on 0.90 m span (~7.5 cm exposed pitch; exact [0,1)^2 periodic).
    // Flip V so +y points downward in world/arena space (tiles hang naturally down).
    const int2 grid = int2(12, 12);
    float2 uv_flip = float2(frac(uv01.x), 1.0f - frac(uv01.y));
    // Subtle historic rafter sag (preserves crisp straight architectural tile lines!)
    float2 uv_w = mk_domain_warp_tile(uv_flip, int2(2, 2), 0.006f, seed + 11u);
    float2 q = frac(uv_w) * float2(grid);
    int base_y = clamp(int(floor(q.y)), 0, grid.y - 1);
    float fy = q.y - float(base_y);

    // Crisp micro-chipped hand-molded clay rim (clean architectural edges, zero melted wobble)
    float wob1 = mk_fbm_tile(uv_w, int2(54, 54), 3, 0.54f, seed + 29u) * 2.0f - 1.0f;
    float wob2 = mk_vnoise_tile(uv_w, int2(160, 160), seed + 53u) * 2.0f - 1.0f;
    float edge_wobble = wob1 * 0.010f + wob2 * 0.005f;
    float chip_raw = mk_fbm_tile(uv_w, int2(96, 96), 3, 0.58f, seed + 331u);
    float chip_field = smoothstep(0.58f, 0.84f, chip_raw);

    float best_prio = -1e9f, best_h = -11.0f, best_dedge = -1.0f, best_bevel = 0.0f, best_lip = 0.0f, best_chip = 0.0f;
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

            float cx = float(dx) + 0.5f + (ra.x - 0.5f) * 0.080f;
            float cy = float(dy) + 0.5f + (ra.y - 0.5f) * 0.095f;
            float2 loc = mk_rot2(float2(fx_row - cx, fy - cy), (rb.x - 0.5f) * 0.048f);

            float half_w  = 0.484f - (rc - 0.5f) * 0.032f;
            float tip_y   = 0.78f + (rb.y - 0.5f) * 0.095f;
            float chamfer = 0.50f + (ra.x - 0.5f) * 0.10f;

            float chip_zone = smoothstep(0.0f, 0.62f, loc.y);
            float chip_bite = chip_field * 0.024f * chip_zone;
            float d_edge = rs_tile_sdf(loc, half_w, tip_y, chamfer, edge_wobble - chip_bite);

            // Razor-tight contact shadow tucked right under the thick overhanging lower lip
            float sh_dist = rs_tile_sdf(loc - float2(0.014f, 0.068f), half_w * 0.995f, tip_y + 0.018f, chamfer, edge_wobble * 0.4f);
            float sh_mask = smoothstep(-0.065f, 0.022f, sh_dist) * smoothstep(-0.08f, 0.35f, loc.y);
            if (dy == -2) up_sh_m2 = max(up_sh_m2, sh_mask);
            else if (dy == -1) up_sh_m1 = max(up_sh_m1, sh_mask);
            else if (dy == 0) up_sh_0 = max(up_sh_0, sh_mask);

            if (d_edge > 0.0f) {
                float prio = -float(dy) * 10.0f + rc * 0.15f;
                if (prio > best_prio) {
                    float slope_t = saturate((loc.y + 0.72f) / max(tip_y + 0.72f, 0.5f));
                    float bevel_w = 0.056f;
                    float bevel_t = saturate(d_edge / bevel_w);
                    float bevel_prof = smoothstep(0.0f, 1.0f, bevel_t);

                    float camber_mm = (0.28f - 0.85f * loc.x * loc.x) * (0.55f + 0.85f * rb.y);
                    float tilt_mm = (rb.x - 0.5f) * 3.6f * loc.x + (rb.y - 0.5f) * 2.6f * loc.y;
                    float lift_mm = (rc - 0.5f) * 3.6f;

                    // Crisp 23-24 mm overhang relief with solid beveled clay slab lip
                    float body_h_mm = lerp(-8.4f, 10.2f, slope_t) + camber_mm + tilt_mm + lift_mm;
                    float edge_drop_mm = lerp(6.2f, 11.8f, smoothstep(-0.08f, 0.65f, loc.y));
                    float h_tile = body_h_mm - (1.0f - bevel_prof) * edge_drop_mm - chip_bite * 22.0f * (1.0f - bevel_prof);

                    best_prio = prio; best_dy = dy; best_h = h_tile; best_dedge = d_edge;
                    best_bevel = smoothstep(0.0f, 0.42f, bevel_t) * (1.0f - smoothstep(0.58f, 1.0f, bevel_t));
                    best_lip = smoothstep(0.16f, 0.70f, loc.y) * (1.0f - smoothstep(0.0f, 0.11f, d_edge));
                    best_chip = saturate(chip_field * chip_zone * (1.0f - smoothstep(0.0f, 0.12f, d_edge)));
                    best_loc = loc; best_ra = ra; best_rb = rb; best_rc = rc;
                }
            }
        }
    }

    float under_sh = 0.0f;
    if (best_dy == 1) under_sh = max(up_sh_0, up_sh_m1 * 0.55f);
    else if (best_dy == 0) under_sh = max(up_sh_m1, up_sh_m2 * 0.55f);
    else if (best_dy == -1) under_sh = up_sh_m2;

    float win_seam = (best_dedge < 0.0f) ? 1.0f : (1.0f - smoothstep(0.0f, 0.032f, best_dedge));

    RsTileHit hit;
    hit.height_mm = best_h; hit.d_edge = best_dedge; hit.bevel_band = best_bevel; hit.lip_rim = best_lip;
    hit.seam_mask = saturate(win_seam);
    hit.under_shadow = saturate(under_sh);
    hit.rain_zone = saturate(1.0f - smoothstep(-0.55f, 0.30f, best_loc.y));
    hit.chip_mask = best_chip;
    hit.local_uv = best_loc; hit.rnd_a = best_ra; hit.rnd_b = best_rb; hit.rnd_c = best_rc;
    return hit;
}

static MaterialEvalOut rs_eval_terracotta_shingles(float2 uv01, MaterialEcoTraits eco) {
    float2 uv = float2(frac(uv01.x), 1.0f - frac(uv01.y));
    uint seed = eco.seed;
    RsTileHit t = rs_eval_shingle_grid(uv01, seed);

    float wear_eff = saturate(0.40f + 0.60f * saturate(eco.wear));
    float moss_eff = saturate(0.56f + 0.44f * saturate(eco.moss_cover));

    float2 tile_uv = frac(t.local_uv * 0.46f + t.rnd_a * 0.91f);
    float2 warp_clay = mk_domain_warp_tile(uv, int2(6, 6), 0.020f, seed + 401u);
    float2 warp_fine = mk_domain_warp_tile(uv, int2(28, 28), 0.005f, seed + 419u);

    // Crisp, tactile pressed kiln-fired clay micro-grain: fine sand grog, extrusion marks & pores
    float clay_macro = mk_fbm_tile(warp_clay, int2(8, 8), 5, 0.55f, seed + 431u);
    float clay_drag  = mk_fbm_tile(float2(tile_uv.x, tile_uv.y * 0.16f), int2(40, 8), 4, 0.55f, seed + 467u);
    float clay_grit  = mk_fbm_tile(warp_fine, int2(108, 108), 4, 0.60f, seed + 503u);
    float clay_sand  = mk_fbm_tile(uv, int2(256, 256), 3, 0.60f, seed + 541u);
    float clay_micro = mk_vnoise_tile(uv, int2(384, 384), seed + 557u);
    float pit_n      = mk_fbm_tile(warp_fine, int2(148, 148), 3, 0.60f, seed + 577u) * 0.55f + clay_sand * 0.45f;
    float clay_pits  = smoothstep(0.62f, 0.84f, pit_n);
    float grog_speck = smoothstep(0.66f, 0.85f, clay_sand * 0.52f + clay_micro * 0.48f);
    float hairline   = smoothstep(0.83f, 0.95f, mk_ridged_tile(warp_clay, int2(14, 26), 4, 0.55f, seed + 647u)) * smoothstep(0.32f, 0.88f, t.rnd_c);

    // Tactile pressed-clay relief attenuated cleanly on beveled rim (tack-sharp edges + rich surface!)
    float interior_w = smoothstep(0.028f, 0.13f, t.d_edge);
    float h_micro_mm = (clay_macro - 0.5f) * 1.15f + (clay_drag - 0.5f) * 0.85f + (clay_grit - 0.5f) * 1.55f
                     + (clay_sand - 0.5f) * 1.15f + (clay_micro - 0.5f) * 0.52f - clay_pits * 1.20f - hairline * 1.05f;
    float h_mm = t.height_mm + h_micro_mm * interior_w;

    // Bright, crisp Thun Castle kiln-fired terracotta / burnt-umber / dark-slate-kiln palette
    float3 clay_terra   = float3(0.490f, 0.145f, 0.048f); // rich fired iron-oxide terracotta red-orange
    float3 clay_sienna  = float3(0.675f, 0.255f, 0.095f); // bright sunlit burnt orange-sienna
    float3 clay_russet  = float3(0.225f, 0.074f, 0.035f); // weathered russet mahogany clay
    float3 clay_umber   = float3(0.062f, 0.033f, 0.022f); // deep burnt umber
    float3 clay_slate   = float3(0.026f, 0.022f, 0.021f); // dark slate-kiln soot-charred tile
    float3 clay_chip    = float3(0.740f, 0.335f, 0.138f); // freshly chipped bright inner terracotta

    // Clean per-tile kiln diversity: ~62% warm terracotta/sienna, ~38% dark weathered umber/slate
    float macro_patch = mk_fbm_tile(uv, int2(2, 2), 4, 0.56f, seed + 661u);
    float3 tile_col = lerp(clay_terra, clay_sienna, t.rnd_a.x);
    tile_col = lerp(tile_col, clay_russet, smoothstep(0.32f, 0.80f, t.rnd_a.y) * 0.78f);
    float umber_w = smoothstep(0.42f, 0.80f, t.rnd_b.x * 0.66f + (1.0f - macro_patch) * 0.34f);
    tile_col = lerp(tile_col, clay_umber, umber_w * 0.88f);
    float dark_tile = smoothstep(0.58f, 0.86f, t.rnd_b.y * 0.70f + (1.0f - macro_patch) * 0.30f);
    tile_col = lerp(tile_col, clay_slate, dark_tile * 0.86f);

    // Subtle vertical rainwater grime streaks & crisp kiln-fired mineral grit
    float streak1 = mk_fbm_tile(float2(uv.x, uv.y * 0.12f), int2(72, 8), 4, 0.58f, seed + 683u);
    float streak2 = mk_fbm_tile(float2(uv.x, uv.y * 0.18f), int2(156, 16), 3, 0.56f, seed + 691u);
    float rain_streak = smoothstep(0.42f, 0.78f, streak1 * 0.65f + streak2 * 0.35f)
                      * saturate(t.rain_zone * 0.82f + t.under_shadow * 0.42f + umber_w * 0.34f);
    tile_col *= lerp(0.74f, 1.26f, clay_macro) * lerp(0.84f, 1.16f, clay_drag);
    tile_col *= lerp(0.72f, 1.28f, clay_grit * 0.42f + clay_sand * 0.38f + clay_micro * 0.20f);
    tile_col = lerp(tile_col, tile_col * 1.45f + float3(0.044f, 0.028f, 0.014f), grog_speck * 0.34f);
    tile_col = lerp(tile_col, clay_slate * 0.70f, rain_streak * (0.46f + 0.34f * wear_eff));

    // Micro-chipped lower chamfered lip exposes brighter inner terracotta (no artificial side-edge halo)
    float lower_lip_w = smoothstep(-0.08f, 0.52f, t.local_uv.y);
    float rim_wear = saturate((t.bevel_band * 0.55f * lower_lip_w + t.lip_rim * 0.60f + t.chip_mask * 1.40f) * (0.42f + 0.58f * wear_eff));
    tile_col = lerp(tile_col, clay_chip, saturate(rim_wear * 0.52f));
    tile_col *= lerp(1.0f, 0.34f, clay_pits * 0.88f) * lerp(1.0f, 0.26f, hairline * 0.86f);

    // Thun Castle biological weathering: visible olive moss in seams/shoulders + crisp pale lichen flecks
    float2 bio_w = mk_domain_warp_tile(uv, int2(5, 5), 0.036f, seed + 701u);
    float bio_cluster = smoothstep(0.28f, 0.72f, mk_fbm_tile(bio_w, int2(3, 3), 3, 0.56f, seed + 719u));
    float moss_tuft = mk_fbm_tile(bio_w, int2(56, 56), 4, 0.60f, seed + 733u) * 0.62f + clay_sand * 0.38f;
    float damp_edge = saturate(t.seam_mask * 0.90f + t.under_shadow * 0.85f + t.rain_zone * 0.42f + t.lip_rim * 0.55f * (dark_tile + umber_w * 0.5f));
    float moss_mask = smoothstep(0.44f, 0.66f, moss_tuft * 0.65f + damp_edge * 0.48f) * moss_eff * damp_edge * (0.20f + 0.80f * bio_cluster);

    float lic_macro  = mk_fbm_tile(bio_w, int2(22, 22), 4, 0.58f, seed + 773u);
    float lic_ragged = mk_fbm_tile(bio_w, int2(96, 96), 4, 0.62f, seed + 809u);
    float lic_flecks = mk_fbm_tile(uv, int2(200, 200), 3, 0.60f, seed + 839u);
    float lic_tile   = smoothstep(0.26f, 0.80f, dark_tile * 0.62f + umber_w * 0.38f);
    float lic_field  = lic_macro * 0.40f + lic_ragged * 0.36f + lic_flecks * 0.24f;
    float lichen_mask = smoothstep(0.59f, 0.66f, lic_field) * moss_eff * (0.12f + 0.88f * lic_tile) * (1.0f - t.seam_mask * 0.65f);

    float3 moss_col   = lerp(float3(0.036f, 0.088f, 0.012f), float3(0.155f, 0.220f, 0.028f), clay_grit);
    float3 lichen_col = lerp(float3(0.430f, 0.475f, 0.375f), float3(0.720f, 0.735f, 0.665f), saturate(lic_flecks * 0.65f + clay_sand * 0.35f));
    tile_col = lerp(lerp(tile_col, moss_col, saturate(moss_mask * 0.94f)), lichen_col, saturate(lichen_mask * 0.92f));
    h_mm += moss_mask * 1.50f + lichen_mask * 0.28f;

    // Deep Contact AO & natural shadow crevices (soften side-seam ink outline)
    float3 alb = lerp(tile_col, float3(0.020f, 0.017f, 0.015f), t.seam_mask * 0.72f);
    alb *= lerp(1.0f, 0.16f, t.under_shadow * 0.90f);
    alb  = lerp(alb, float3(0.205f, 0.175f, 0.145f), saturate(eco.dust) * saturate(t.seam_mask * 0.38f + t.under_shadow * 0.25f) * 0.16f);

    float r_clay = clamp(lerp(0.68f, 0.86f, saturate(clay_grit * 0.48f + clay_sand * 0.32f + t.rnd_c * 0.20f))
                         + clay_pits * 0.05f + rim_wear * 0.03f + rain_streak * 0.04f - (1.0f - wear_eff) * 0.03f, 0.65f, 0.90f);
    float rough = lerp(r_clay, 0.93f, saturate(moss_mask * 0.80f + lichen_mask * 0.48f + t.seam_mask * 0.65f));

    MaterialEvalOut o = mk_zero_eval_out();
    o.height_mm = clamp(h_mm, -13.0f, 13.0f);
    o.albedo    = alb;
    o.roughness = clamp(rough, 0.65f, 0.94f);
    o.metallic  = 0.0f;
    o.ao        = clamp(1.0f - t.under_shadow * 0.78f - t.seam_mask * 0.70f - clay_pits * 0.15f - hairline * 0.20f, 0.06f, 1.0f);
    o.cavity    = saturate(t.seam_mask * 0.90f + t.under_shadow * 0.78f + clay_pits * 0.24f + hairline * 0.32f);
    o.porosity  = lerp(0.68f, 0.88f, saturate(moss_mask + t.seam_mask));
    mk_apply_porosity(o, eco.wetness);
    return mk_clamp_pbr(o);
}

static MaterialEvalOut rs_eval_medieval_thatch(float2 uv01, MaterialEcoTraits eco) {
    float2 uv = float2(frac(uv01.x), 1.0f - frac(uv01.y));
    uint seed = eco.seed;

    float course_wave = (mk_fbm_tile(uv, int2(4, 2), 3, 0.52f, seed + 907u) - 0.5f) * 0.22f
                      + (mk_fbm_tile(uv, int2(16, 4), 3, 0.50f, seed + 941u) - 0.5f) * 0.09f;
    float y_course = frac(uv.y * 4.0f + course_wave);
    int   c_idx    = mk_wrap_i(int(floor(uv.y * 4.0f + course_wave)), 4);
    float c_rnd    = mk_hash21(int2(c_idx, 3), seed + 971u);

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
