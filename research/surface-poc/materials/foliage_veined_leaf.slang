#pragma once
// =============================================================================
// Bob Express Material: Hierarchical Botanical Veined Leaf (AAA World Relief)
// License: MIT (clean-room implementation, zero external dependencies).
// Targets: Metal MSL/AIR (macOS), Vulkan SPIR-V 1.5, D3D12 HLSL SM 6.0, CPU.
//
// Anatomy (R2 Surgical Refinement):
//   - Level 1: Sleek, crisp-edged raised pale-green primary midrib with
//              sculpted vascular ridge, fine longitudinal fibers & flank crease.
//   - Level 2: Irregularly spaced curved pinnate secondary veins with organic
//              camptodromous arch & smooth-max midrib junctions.
//   - Level 3: Dense 3-tier crisp reticulate cellular venation (tertiary ribs,
//              quaternary capillary web, ultra-fine epidermal micro-areoles) +
//              organic chlorophyll micro-mottling & tiny natural imperfections.
//   - Optical: Waxy cuticle (lamina roughness 0.25-0.45, matte veins 0.50-0.65,
//              metallic 0.0), rich chlorophyll variation & backlit SSS mask.
// =============================================================================

#include "../material_kit.slang"

MaterialEcoTraits defaultFoliageVeinedLeafEcoTraits(uint seed) {
    MaterialEcoTraits e = mk_default_eco_traits(seed);
    e.wetness    = 0.0f;
    e.wear       = 0.10f;
    e.moss_cover = 0.0f;
    e.dust       = 0.05f;
    e.scale_m    = 0.90f;
    return e;
}

MaterialEcoTraits defaultFoliageVeinedLeafEcoTraits() {
    return defaultFoliageVeinedLeafEcoTraits(42u);
}

struct LeafCoreOut {
    MaterialEvalOut mat;
    float sss_mask;
};

// Crisp-edged botanical vascular ridge cross-section (eliminates soft tube edge)
static float leaf_ridge_profile(float dist, float half_w, float edge_sharp) {
    float d = abs(dist) / max(half_w, 1e-4f);
    float arch = sqrt(saturate(1.0f - min(d * d, 1.0f)));
    // Subtle central vascular crest crown + crisp attachment shoulder
    float crest = 0.88f + 0.12f * exp2(-d * d * 4.5f);
    return arch * crest * (1.0f - smoothstep(edge_sharp, 1.04f, d));
}

static float leaf_smax(float a, float b, float k) {
    float h = saturate(0.5f + 0.5f * (b - a) / max(k, 1e-4f));
    return lerp(a, b, h) + k * h * (1.0f - h);
}

// Exact-periodic integer rotation maps Z^2 -> Z^2 (seamless on [0,1)^2)
static float2 leaf_int_rot(float2 uv01, float a, float b) {
    return frac(float2(a * uv01.x + b * uv01.y, -b * uv01.x + a * uv01.y));
}

static float leaf_wrap_dist(float a, float b) {
    return abs(frac(a - b + 0.5f) - 0.5f);
}

static float leaf_eval_sec_vein(
    float dist_mid, float v_coord, float v0, float slope, float bend,
    float base_w, float warp, out float out_collar
) {
    float arch  = dist_mid * slope + bend * dist_mid * dist_mid;
    float slp   = slope + 2.0f * bend * dist_mid;
    float dv    = leaf_wrap_dist(v_coord, v0 + arch + warp);
    float dperp = dv / sqrt(1.0f + slp * slp);

    float taper = smoothstep(0.496f, 0.41f, dist_mid);
    float flare = 1.0f + 0.40f * smoothstep(0.052f, 0.008f, dist_mid);
    float hw    = lerp(base_w, base_w * 0.42f, saturate(dist_mid * 2.0f)) * flare;
    float prof  = leaf_ridge_profile(dperp, hw, 0.86f) * taper;

    out_collar = smoothstep(hw * 0.86f, hw * 1.12f, dperp)
               * (1.0f - smoothstep(hw * 1.12f, hw * 2.20f, dperp)) * taper;
    return prof;
}

static LeafCoreOut leaf_eval_core(float2 uv01, MaterialEcoTraits eco) {
    uint seed = eco.seed;
    float2 uv = frac(uv01);

    // -------------------------------------------------------------------------
    // 1. Multi-Scale Organic Domain Warp (breaks straight axes)
    // -------------------------------------------------------------------------
    float2 uv_w1 = mk_domain_warp_tile(uv, int2(2, 2), 0.042f, seed + 11u);
    float2 uv_w2 = mk_domain_warp_tile(uv, int2(6, 6), 0.017f, seed + 37u);
    float2 uv_w3 = mk_domain_warp_tile(uv, int2(14, 14), 0.0065f, seed + 47u);

    float lamina_wave = mk_fbm_tile(uv_w1, int2(2, 2), 3, 0.52f, seed + 59u) * 2.0f - 1.0f;
    float lamina_meso = mk_fbm_tile(uv_w2, int2(7, 7), 3, 0.50f, seed + 67u) * 2.0f - 1.0f;

    // -------------------------------------------------------------------------
    // 2. Level 1: Sleek Crisp-Edged Primary Midrib + Longitudinal Fibers
    //    Tighter cross-section, central vascular ridge & crisp flank crease.
    // -------------------------------------------------------------------------
    float mid_s_curve = 0.022f * sin(uv.y * MK_TAU + 0.5f);
    float mid_meander = (mk_fbm_tile(float2(0.19f, uv.y), int2(1, 3), 3, 0.52f, seed + 73u) - 0.5f) * 0.042f;
    float mid_jiggle  = (mk_vnoise_tile(float2(0.41f, uv.y), int2(1, 22), seed + 79u) - 0.5f) * 0.0040f;
    float u_mid       = 0.17f + mid_s_curve + mid_meander + mid_jiggle;
    float u_rel       = frac(uv_w1.x - u_mid + 0.5f) - 0.5f;
    float dist_mid    = abs(u_rel);
    float side_sign   = (u_rel >= 0.0f) ? 1.0f : -1.0f;

    float mid_bump   = mk_fbm_tile(float2(0.31f, uv.y), int2(1, 18), 3, 0.55f, seed + 83u);
    float mid_fib    = mk_fbm_tile(float2(uv_w2.x, uv.y), int2(240, 22), 3, 0.56f, seed + 97u);
    float mid_strand = mk_ridged_tile(float2(uv_w2.x, uv.y), int2(160, 10), 2, 0.50f, seed + 103u);
    float mid_stip   = mk_vnoise_tile(uv_w3, int2(240, 240), seed + 109u);

    float mid_half_w = 0.0118f * (0.88f + 0.24f * mid_bump + (mid_fib - 0.5f) * 0.14f);
    float mid_prof   = leaf_ridge_profile(u_rel, mid_half_w, 0.90f);
    // Crisp vascular ridge + fine longitudinal fiber grooves
    float mid_detail = mid_prof * (0.78f + 0.16f * mid_fib + 0.12f * mid_strand + 0.08f * mid_bump + (mid_stip - 0.5f) * 0.08f);
    float mid_collar = smoothstep(mid_half_w * 0.88f, mid_half_w * 1.08f, dist_mid)
                     * (1.0f - smoothstep(mid_half_w * 1.08f, mid_half_w * 2.15f, dist_mid));

    // -------------------------------------------------------------------------
    // 3. Level 2: Irregularly Spaced Curved Secondary Veins
    // -------------------------------------------------------------------------
    float sec_w_a = (mk_fbm_tile(uv_w1, int2(3, 3), 3, 0.52f, seed + 127u) - 0.5f) * 0.075f;
    float sec_w_b = (mk_fbm_tile(uv_w2, int2(9, 9), 2, 0.50f, seed + 149u) - 0.5f) * 0.024f;
    float sec_w_c = (mk_vnoise_tile(uv_w3, int2(21, 21), seed + 151u) - 0.5f) * 0.007f;
    float sw      = sec_w_a + sec_w_b + sec_w_c;

    float r0 = mk_hash21(int2(1, 3), seed + 157u);
    float r1 = mk_hash21(int2(5, 7), seed + 163u);
    float r2 = mk_hash21(int2(9, 11), seed + 173u);
    float st = (side_sign < 0.0f) ? 0.21f : 0.0f;

    float c0, c1, c2;
    float p0 = leaf_eval_sec_vein(dist_mid, uv_w1.y, frac(0.06f + st + r0 * 0.09f), 0.66f + r0 * 0.16f, 0.42f, 0.0052f, sw, c0);
    float p1 = leaf_eval_sec_vein(dist_mid, uv_w1.y, frac(0.40f + st + r1 * 0.11f), 0.82f + r1 * 0.15f, 0.34f, 0.0046f, sw * 0.92f, c1);
    float p2 = leaf_eval_sec_vein(dist_mid, uv_w1.y, frac(0.75f + st + r2 * 0.09f), 0.72f + r2 * 0.14f, 0.46f, 0.0043f, sw * 1.08f, c2);

    float sec_prof_raw = max(p0, max(p1, p2));
    float sec_prof     = sec_prof_raw * smoothstep(mid_half_w * 0.28f, mid_half_w * 0.98f, dist_mid);
    float sec_collar   = saturate(c0 + c1 + c2) * smoothstep(mid_half_w * 0.92f, mid_half_w * 1.55f, dist_mid);

    float vasc_h_unit  = leaf_smax(mid_detail, sec_prof * 0.48f, 0.10f);
    // Crisp vascular mask transition where midrib meets green lamina
    float mid_mask     = smoothstep(0.10f, 0.32f, mid_prof);
    float sec_mask     = smoothstep(0.08f, 0.32f, sec_prof) * (1.0f - mid_mask * 0.92f);
    float major_occ    = saturate(mid_mask + sec_mask);
    float lamina_open  = saturate(1.0f - major_occ);

    // -------------------------------------------------------------------------
    // 4. Level 3: Dense 3-Tier Photographic Reticulate Cellular Venation
    // -------------------------------------------------------------------------
    float2 uv_t = mk_domain_warp_tile(uv, int2(7, 7), 0.025f, seed + 199u);
    float2 uv_q = leaf_int_rot(mk_domain_warp_tile(uv, int2(15, 15), 0.011f, seed + 251u), 2.0f, 1.0f);
    float2 uv_m = leaf_int_rot(mk_domain_warp_tile(uv, int2(29, 29), 0.0055f, seed + 307u), 3.0f, 2.0f);
    float2 uv_e = leaf_int_rot(uv_w3, 4.0f, 1.0f);

    // 3a. Tertiary polygonal web (~20x20 irregular areoles/tile)
    MkVoronoiResult vt = mk_voronoi_tile(uv_t, int2(20, 20), 0.94f, seed + 353u);
    float tert_mod     = mk_fbm_tile(uv_w2, int2(11, 11), 2, 0.50f, seed + 379u);
    float tert_w       = lerp(0.026f, 0.060f, saturate(vt.cell_id.x * 0.60f + tert_mod * 0.40f));
    float tert_vein    = (1.0f - smoothstep(0.006f, tert_w, vt.edge_dist)) * (0.65f + 0.35f * tert_mod);
    float tert_edge_sh = smoothstep(tert_w * 0.8f, tert_w * 1.4f, vt.edge_dist)
                       * (1.0f - smoothstep(tert_w * 1.4f, tert_w * 2.8f, vt.edge_dist));
    float tert_pillow  = smoothstep(0.025f, 0.30f, vt.edge_dist);

    // 3b. Quaternary crisp reticulate capillary mesh
    MkVoronoiResult vq = mk_voronoi_tile(uv_q, int2(54, 54), 0.92f, seed + 409u);
    float quat_w       = lerp(0.044f, 0.094f, vq.cell_id.y);
    float quat_vein    = 1.0f - smoothstep(0.010f, quat_w, vq.edge_dist);
    float quat_pillow  = smoothstep(0.03f, 0.28f, vq.edge_dist);

    // 3c. Ultra-fine 5th-order epidermal micro-areoles + cellular cuticle grain
    MkVoronoiResult vm = mk_voronoi_tile(uv_m, int2(126, 126), 0.90f, seed + 463u);
    float micro_vein   = 1.0f - smoothstep(0.015f, 0.115f, vm.edge_dist);
    float micro_dome   = smoothstep(0.05f, 0.36f, vm.edge_dist);

    float epi_a = mk_vnoise_tile(uv_e, int2(227, 241), seed + 509u);
    float epi_b = mk_vnoise_tile(uv_m, int2(337, 353), seed + 541u);
    float epi_c = mk_vnoise_tile(uv_q, int2(433, 449), seed + 557u);
    float epi_stipple = saturate(epi_a * 0.44f + epi_b * 0.34f + epi_c * 0.22f);

    float tert_vis  = tert_vein * lamina_open;
    float quat_vis  = quat_vein * lamina_open * (1.0f - tert_vis * 0.50f);
    float micro_vis = micro_vein * lamina_open * (1.0f - saturate(tert_vis + quat_vis * 0.65f));

    // -------------------------------------------------------------------------
    // 5. Metric Height (mm): Sculpted 3D Botanical Relief
    // -------------------------------------------------------------------------
    float h_lamina = lamina_wave * 0.88f
                   + lamina_meso * 0.34f * lamina_open
                   + tert_pillow * 0.28f * lamina_open
                   + quat_pillow * 0.18f * lamina_open
                   + micro_dome * 0.14f * lamina_open
                   + (epi_stipple - 0.5f) * 0.11f * lamina_open;

    float h_veins  = vasc_h_unit * 3.85f
                   + tert_vis * 0.24f
                   - quat_vis * 0.14f
                   - micro_vis * 0.08f;

    float h_collar = -(mid_collar * 0.58f + sec_collar * 0.25f);
    float h_mm     = clamp(h_lamina + h_veins + h_collar, -4.5f, 6.5f);

    // -------------------------------------------------------------------------
    // 6. Photographic Chlorophyll Micro-Mottling & Natural Leaf Imperfections
    // -------------------------------------------------------------------------
    float chl_macro  = mk_fbm_tile(uv_w1, int2(3, 3), 3, 0.52f, seed + 563u);
    float chl_meso   = mk_fbm_tile(uv_w2, int2(10, 10), 3, 0.50f, seed + 613u);
    float chl_mottle = mk_fbm_tile(uv_w3, int2(24, 24), 3, 0.55f, seed + 641u);
    float cell_var   = saturate(vt.cell_id.x * 0.35f + vq.cell_id.y * 0.35f + vm.cell_id.x * 0.30f);
    float chl_t      = saturate(chl_macro * 0.36f + chl_meso * 0.26f + chl_mottle * 0.16f + cell_var * 0.22f);

    float3 lam_deep = float3(0.013f, 0.044f, 0.008f);
    float3 lam_mid  = float3(0.031f, 0.086f, 0.013f);
    float3 lam_rich = float3(0.064f, 0.144f, 0.020f);
    float3 alb_lam  = lerp(lam_deep, lam_mid, smoothstep(0.14f, 0.60f, chl_t));
    alb_lam         = lerp(alb_lam, lam_rich, smoothstep(0.54f, 0.94f, chl_t));

    // Organic cellular chlorophyll micro-mottling + subtle pale stomata specks
    float dome_lit = saturate(micro_dome * 0.48f + epi_stipple * 0.52f);
    alb_lam       *= lerp(0.68f, 1.34f, dome_lit);
    alb_lam        = lerp(alb_lam, float3(0.125f, 0.205f, 0.038f), smoothstep(0.72f, 0.95f, epi_stipple) * micro_dome * 0.38f);

    // Tiny natural botanical leaf imperfections (sparse dark-olive micro-flecks & warm chlorophyll spots)
    float speck_n  = mk_vnoise_tile(uv_w2, int2(37, 41), seed + 677u) * mk_vnoise_tile(uv_q, int2(71, 73), seed + 701u);
    float blemish  = smoothstep(0.62f, 0.84f, speck_n) * lamina_open;
    float warm_flt = smoothstep(0.74f, 0.92f, chl_mottle * (0.65f + 0.35f * chl_macro)) * lamina_open;
    alb_lam        = lerp(alb_lam, float3(0.048f, 0.056f, 0.012f), blemish * 0.55f);
    alb_lam        = lerp(alb_lam, float3(0.095f, 0.152f, 0.022f), warm_flt * 0.32f);

    // Crisp dark-emerald 5th-order & quaternary capillary reticulate lace
    float3 micro_col = float3(0.009f, 0.028f, 0.005f);
    float3 quat_col  = lerp(float3(0.010f, 0.032f, 0.006f), float3(0.042f, 0.092f, 0.015f), 0.25f + 0.35f * chl_macro);
    alb_lam = lerp(alb_lam, micro_col, micro_vis * 0.68f);
    alb_lam = lerp(alb_lam, quat_col, quat_vis * 0.78f);

    alb_lam *= lerp(1.0f, 0.72f, tert_edge_sh * lamina_open);
    float3 tert_col = lerp(float3(0.062f, 0.128f, 0.024f), float3(0.115f, 0.195f, 0.040f), 0.40f + 0.60f * chl_meso);
    alb_lam = lerp(alb_lam, tert_col, tert_vis * 0.74f);

    float3 sec_base = float3(0.095f, 0.172f, 0.030f);
    float3 sec_top  = float3(0.200f, 0.292f, 0.064f);
    float3 sec_col  = lerp(sec_base, sec_top, saturate(sec_prof * 0.62f + mid_fib * 0.24f + mid_stip * 0.14f));

    // Crisp fibrous celadon primary midrib with longitudinal vascular strand shading
    float3 mid_base = float3(0.165f, 0.252f, 0.064f);
    float3 mid_top  = float3(0.320f, 0.402f, 0.130f);
    float3 mid_col  = lerp(mid_base, mid_top, saturate(mid_prof * 0.48f + mid_fib * 0.26f + mid_strand * 0.16f + mid_bump * 0.10f));
    mid_col        *= lerp(0.82f, 1.15f, mid_stip * 0.65f + chl_mottle * 0.35f);

    float3 alb = lerp(alb_lam, sec_col, sec_mask);
    alb        = lerp(alb, mid_col, mid_mask);

    float flank_shd = saturate(mid_collar * 0.74f + sec_collar * 0.42f);
    alb *= lerp(1.0f, 0.42f, flank_shd);

    float wear_patch = smoothstep(0.62f, 0.90f, chl_macro) * saturate(eco.wear);
    alb = lerp(alb, float3(0.130f, 0.155f, 0.026f), wear_patch * 0.18f);
    alb = lerp(alb, float3(0.125f, 0.118f, 0.088f), saturate(eco.dust) * 0.08f);

    // -------------------------------------------------------------------------
    // 7. Waxy Cuticle Roughness (lamina 0.25-0.45, matte veins 0.50-0.65)
    // -------------------------------------------------------------------------
    float r_lamina = lerp(0.285f, 0.448f, saturate(0.30f + (1.0f - dome_lit) * 0.34f + quat_vis * 0.20f + blemish * 0.22f + eco.wear * 0.12f));
    float r_tert   = lerp(0.42f, 0.50f, chl_meso);
    float r_sec    = lerp(0.505f, 0.605f, saturate(0.32f + mid_fib * 0.48f + (1.0f - sec_prof) * 0.20f));
    float r_mid    = lerp(0.540f, 0.648f, saturate(0.28f + mid_fib * 0.42f + mid_strand * 0.16f + mid_stip * 0.14f));

    float rough = lerp(r_lamina, r_tert, tert_vis * 0.65f);
    rough       = lerp(rough, r_sec, sec_mask);
    rough       = lerp(rough, r_mid, mid_mask);
    rough       = clamp(rough, 0.25f, 0.65f);

    // -------------------------------------------------------------------------
    // 8. AO, Cavity & Backlit Yellow-Green SSS Transmission Mask
    // -------------------------------------------------------------------------
    float cavity = saturate(flank_shd * 0.80f + quat_vis * 0.28f + micro_vis * 0.18f);
    float ao     = saturate(1.0f - cavity * 0.56f);

    float sss_lam = lerp(0.68f, 0.92f, saturate(chl_t * 0.52f + tert_pillow * 0.28f + quat_pillow * 0.20f));
    float sss     = lerp(sss_lam, 0.55f, tert_vis * 0.72f);
    sss           = lerp(sss, lerp(0.22f, 0.38f, 1.0f - sec_prof), sec_mask);
    sss           = lerp(sss, lerp(0.08f, 0.18f, 1.0f - mid_prof), mid_mask);

    MaterialEvalOut m = mk_zero_eval_out();
    m.height_mm = h_mm;
    m.albedo    = alb;
    m.roughness = rough;
    m.metallic  = 0.0f;
    m.ao        = ao;
    m.cavity    = cavity;
    m.porosity  = lerp(0.18f, 0.45f, saturate(mid_mask + sec_mask * 0.7f));
    if (eco.wetness > 1e-4f) {
        mk_apply_porosity(m, eco.wetness);
    }

    LeafCoreOut res;
    res.mat      = mk_clamp_pbr(m);
    res.sss_mask = saturate(mk_finite_safe(sss, 0.65f));
    return res;
}

MaterialEvalOut evalFoliageVeinedLeaf(float2 uv, MaterialEcoTraits eco) {
    return leaf_eval_core(uv, eco).mat;
}

MaterialEvalOut evalFoliageVeinedLeaf(float2 uv, uint seed) {
    return leaf_eval_core(uv, defaultFoliageVeinedLeafEcoTraits(seed)).mat;
}

MaterialEvalOut evalFoliageVeinedLeafTranslucency(float2 uv, uint seed, out float sss_mask) {
    LeafCoreOut res = leaf_eval_core(uv, defaultFoliageVeinedLeafEcoTraits(seed));
    sss_mask = res.sss_mask;
    return res.mat;
}
