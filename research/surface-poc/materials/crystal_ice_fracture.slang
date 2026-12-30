#pragma once
// =============================================================================
// Bob Procedural Material: Glacial Blue Ice & Translucent Fractured Crystal
// License: MIT (clean-room implementation, zero external dependencies).
// Targets: Metal MSL/AIR (macOS), Vulkan SPIR-V 1.5, D3D12 HLSL SM 6.0, CPU.
//
// Anatomy (0 PNG, 2048px GPU-baked + view-dependent internal parallax):
//   - Surface: polished glassy conchoidal glacial facets & melt-water ripples
//              (roughness 0.08-0.22 on clear facets, 0.38-0.62 on frosted
//              fracture edges, metallic 0.0 dielectric).
//   - Depth 1: shallow razor-sharp white-silver internal fracture planes
//              (Snell IOR 1.31 parallax) + beveled plunging TIR crystal sheets.
//   - Depth 2: deeper multi-scale swirling clouds of suspended micro air
//              bubbles + Beer-Lambert deep glacial sapphire-cyan absorption.
// =============================================================================

#include "../material_kit.slang"

MaterialEcoTraits defaultCrystalIceEcoTraits(uint seed) {
    MaterialEcoTraits e = mk_default_eco_traits(seed);
    e.wetness    = 0.0f;
    e.wear       = 0.22f;
    e.moss_cover = 0.0f;
    e.dust       = 0.04f;
    e.scale_m    = 0.90f;
    e.seed       = seed;
    return e;
}

MaterialEcoTraits defaultCrystalIceEcoTraits() {
    return defaultCrystalIceEcoTraits(42u);
}

// -----------------------------------------------------------------------------
// Snell-Refracted Parallax Helper (Ice IOR n = 1.31)
// -----------------------------------------------------------------------------
static float2 ice_refract_offset(float3 view_ts, float depth_uv) {
    float3 v = mk_finite_safe3(view_ts, float3(0.0f, 0.0f, 1.0f));
    float len_v = length(v);
    v = (len_v > 1e-5f) ? (v / len_v) : float3(0.0f, 0.0f, 1.0f);
    float2 vxy = v.xy * (1.0f / 1.31f);
    float vz = sqrt(max(1.0f - dot(vxy, vxy), 0.16f));
    float2 ratio = vxy / max(vz, 0.22f);
    float rlen = length(ratio);
    if (rlen > 2.2f) ratio *= (2.2f / rlen);
    return -ratio * depth_uv;
}

// -----------------------------------------------------------------------------
// Fine Tileable Suspended Micro Air Bubble Field (Heavily Warped, Zero Grid)
// Returns float2(bubble_alpha, bubble_crescent_rim)
// -----------------------------------------------------------------------------
static float2 ice_micro_bubbles(float2 uv01, int2 period, float density, float rad_scale, uint seed) {
    int2 per = max(period, int2(4, 4));
    float2 q = frac(uv01) * float2(per);
    int2 base = clamp(int2(floor(q)), int2(0, 0), per - int2(1, 1));
    float2 f = q - float2(base);

    float acc = 0.0f;
    float rim_acc = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = mk_wrap_step1_i2(base + int2(dx, dy), per);
            float p_spawn = mk_hash21(cell, seed + 17u);
            if (p_spawn > density) continue;

            float2 rnd = mk_hash22(cell, seed + 43u);
            float r_var = mk_hash21(cell, seed + 89u);
            float2 ctr = float2(float(dx), float(dy)) + lerp(float2(0.08f), float2(0.92f), rnd);
            float2 d = f - ctr;

            float ang = rnd.x * MK_TAU;
            float2 loc = mk_rot2(d, ang);
            loc.x *= lerp(0.75f, 1.42f, rnd.y);

            float rad = lerp(0.055f, 0.215f, r_var * r_var) * rad_scale;
            float dist = length(loc);
            float body = 1.0f - smoothstep(rad * 0.30f, rad, dist);
            float cres = saturate(dot(normalize(d + float2(1e-4f, 1e-4f)), float2(-0.6f, 0.8f)) * 0.5f + 0.5f);
            float rim  = smoothstep(rad * 0.28f, rad * 0.78f, dist) * (1.0f - smoothstep(rad * 0.78f, rad * 1.12f, dist));

            float bright = lerp(0.40f, 1.0f, r_var);
            acc = max(acc, body * bright);
            rim_acc = max(rim_acc, rim * (0.35f + 0.65f * cres) * bright);
        }
    }
    return float2(saturate(acc), saturate(rim_acc));
}

// -----------------------------------------------------------------------------
// Sharp Anisotropic Glacial Stress Fracture Field (ZERO Voronoi Polygons)
// -----------------------------------------------------------------------------
static float ice_stress_fissure(float2 uv01, int2 per_a, int2 per_b, float sharpness, uint seed) {
    float2 w1 = mk_domain_warp_tile(uv01, int2(2, 3), 0.165f, seed + 13u);
    float2 w2 = mk_domain_warp_tile(w1, int2(5, 7), 0.042f, seed + 47u);
    float r1 = mk_ridged_tile(w2, per_a, 5, 0.56f, seed + 83u);
    float r2 = mk_ridged_tile(frac(w2 + float2(0.37f, 0.61f)), per_b, 4, 0.54f, seed + 139u);
    float f1 = exp2(log2(max(r1, 1e-4f)) * sharpness);
    float f2 = exp2(log2(max(r2, 1e-4f)) * (sharpness * 1.18f));
    return saturate(max(f1, f2 * 0.82f));
}

// -----------------------------------------------------------------------------
// Core View-Aware Evaluator (Full EcoTraits + 2-Depth Snell Parallax)
// -----------------------------------------------------------------------------
static MaterialEvalOut eval_crystal_ice_core(float2 uv01, float3 view_ts, MaterialEcoTraits eco) {
    uint seed = eco.seed;
    float2 uv = frac(uv01);

    // 1. Macro Glassy Conchoidal Facets, Sculpted Glacial Scallops & Melt Ripples
    float2 uv_macro = mk_domain_warp_tile(uv, int2(2, 3), 0.155f, seed + 19u);
    float2 uv_meso  = mk_domain_warp_tile(uv, int2(5, 4), 0.072f, seed + 37u);
    MkCushionResult scoops = mk_cushion_mounds_tile(uv_macro, int2(3, 4), seed + 53u);

    // Crisp conchoidal cleavage ridges & deep faceted crystal hollows
    float facet_a = mk_ridged_tile(uv_macro, int2(3, 5), 5, 0.56f, seed + 97u);
    float facet_b = mk_ridged_tile(uv_meso,  int2(7, 5), 4, 0.54f, seed + 113u);
    float conc_wave = mk_fbm_tile(uv_macro, int2(5, 4), 4, 0.52f, seed + 131u);

    // Curved conchoidal rib ripples across glossy cleavage facets
    float shell_phase = (scoops.height * 4.2f + conc_wave * 3.0f) * MK_TAU;
    float shell_rib   = sin(shell_phase) * 0.5f + 0.5f;

    // Subtle melt-water flow ripples across clear glassy facets
    float2 uv_melt = mk_domain_warp_tile(uv, int2(4, 7), 0.058f, seed + 173u);
    float melt_wave  = mk_fbm_tile(uv_melt, int2(5, 9), 4, 0.50f, seed + 211u);
    float melt_micro = mk_fbm_tile(uv_melt, int2(17, 23), 3, 0.48f, seed + 257u);

    // Organic fracture localization (dramatic splinter clusters + clear deep windows)
    float frac_zone = smoothstep(0.24f, 0.72f, mk_fbm_tile(uv_macro, int2(3, 2), 4, 0.54f, seed + 293u));

    // Surface-breaking jagged stress fractures & crisp crystalline frosted edges
    float surf_crack_sharp = ice_stress_fissure(uv, int2(3, 5), int2(7, 5), 7.5f, seed + 331u);
    float surf_crack_edge  = ice_stress_fissure(uv, int2(3, 5), int2(7, 5), 2.3f, seed + 331u);
    float surf_groove = smoothstep(0.24f, 0.82f, surf_crack_sharp) * lerp(0.45f, 1.0f, frac_zone);

    float micro_frost = mk_fbm_tile(uv_meso, int2(37, 41), 4, 0.58f, seed + 379u);
    float frost_halo  = smoothstep(0.26f, 0.64f, surf_crack_edge) * lerp(0.50f, 1.0f, frac_zone);
    float wear_frost  = saturate(eco.wear) * smoothstep(0.58f, 0.86f, micro_frost) * 0.36f;
    float frost_edge  = saturate(frost_halo * (0.68f + 0.48f * micro_frost) + wear_frost);

    // 2. Depth 1: Shallow Razor-Sharp White-Silver Internal Fracture Planes (Snell Parallax)
    float2 ref_d1a = ice_refract_offset(view_ts, 0.022f);
    float2 ref_d1b = ice_refract_offset(view_ts, 0.046f);
    float2 uv_d1a = frac(uv + ref_d1a + float2(0.005f, -0.003f));
    float2 uv_d1b = frac(uv + ref_d1b + float2(0.015f, -0.010f));

    float int_f1_top  = ice_stress_fissure(uv_d1a, int2(4, 7), int2(9, 6), 8.5f, seed + 419u);
    float int_f1_deep = ice_stress_fissure(uv_d1b, int2(4, 7), int2(9, 6), 4.8f, seed + 419u);
    float int_f2_fine = ice_stress_fissure(frac(uv_d1a + float2(0.23f, 0.41f)), int2(11, 13), int2(17, 11), 10.0f, seed + 463u);

    float internal_crack = saturate(smoothstep(0.20f, 0.76f, int_f1_top) * 0.92f
                                  + smoothstep(0.24f, 0.80f, int_f2_fine) * 0.78f) * lerp(0.45f, 1.0f, frac_zone);
    float internal_sheet = saturate(smoothstep(0.22f, 0.72f, int_f1_deep) * 0.65f
                                  + smoothstep(0.25f, 0.76f, int_f1_top) * 0.35f) * lerp(0.32f, 1.0f, frac_zone);

    // 3. Depth 2: Deep Suspended Cloud of Micro Air Bubbles (2 Sub-Depths, Heavy Warp)
    float2 uv_d2a = mk_domain_warp_tile(frac(uv + ice_refract_offset(view_ts, 0.052f)), int2(3, 4), 0.095f, seed + 509u);
    float2 uv_d2b = mk_domain_warp_tile(frac(uv + ice_refract_offset(view_ts, 0.088f)), int2(2, 3), 0.115f, seed + 557u);

    // High-contrast organic bubble cloud veins (dense sparkling clusters + clear cobalt windows)
    float vein_a = mk_fbm_tile(uv_d2a, int2(4, 5), 4, 0.56f, seed + 601u);
    float vein_b = mk_fbm_tile(uv_d2b, int2(5, 4), 4, 0.56f, seed + 643u);
    float cloud_a = smoothstep(0.34f, 0.72f, vein_a);
    float cloud_b = smoothstep(0.30f, 0.70f, vein_b);

    float2 bub_s1 = ice_micro_bubbles(uv_d2a, int2(71, 79),   lerp(0.06f, 0.92f, cloud_a), 0.88f, seed + 683u);
    float2 bub_s2 = ice_micro_bubbles(uv_d2a, int2(127, 137), lerp(0.10f, 0.94f, cloud_a), 0.95f, seed + 727u);
    float2 bub_m1 = ice_micro_bubbles(uv_d2b, int2(47, 53),   lerp(0.05f, 0.78f, cloud_b), 0.90f, seed + 769u);
    float2 bub_d1 = ice_micro_bubbles(uv_d2b, int2(163, 179), lerp(0.14f, 0.92f, cloud_b), 1.05f, seed + 811u);

    float shallow_bub = saturate(max(bub_s1.x, bub_s2.x * 0.94f));
    float shallow_rim = saturate(max(bub_s1.y, bub_s2.y * 0.90f));
    float deep_bub    = saturate(max(bub_m1.x * 0.72f, bub_d1.x * 0.85f));
    float deep_haze   = saturate(cloud_a * cloud_b * mk_fbm_tile(uv_d2b, int2(19, 23), 3, 0.55f, seed + 853u));

    // 4. Metric Height (mm): Bold Chiseled Conchoidal Glacial Facets + Deep Scallops
    // Uses full [-9.5, +7.8] mm relief span for real POM parallax & self-shadowing
    float2 uv_grain = mk_domain_warp_tile(uv, int2(13, 17), 0.022f, seed + 887u);
    float micro_grain = mk_vnoise_tile(uv_grain, int2(251, 269), seed + 919u) - 0.5f;

    // Smooth-stepped crystalline cleavage ledges cast real POM self-shadows
    float facet_step = smoothstep(0.22f, 0.76f, facet_a * 0.60f + facet_b * 0.40f);
    float crystal_relief = (1.0f - scoops.height) * 0.30f + facet_step * 0.48f + facet_b * 0.22f;
    float h_mm = (crystal_relief - 0.48f) * 28.0f
               + (shell_rib - 0.50f) * 3.4f
               + (melt_wave - 0.50f) * 5.0f
               + (melt_micro - 0.50f) * 1.5f
               - surf_groove * 7.2f
               + micro_grain * lerp(0.08f, 0.55f, frost_edge)
               - 0.8f;
    h_mm = clamp(h_mm, -9.9f, 7.9f);

    // 5. Deep Glacial Sapphire-Cyan-Turquoise Subsurface Absorption (Beer-Lambert)
    float norm_h = saturate((h_mm + 9.8f) / 17.5f);
    float optical_depth = lerp(2.85f, 0.28f, norm_h) + (1.0f - cloud_a) * 0.62f;
    float3 sigma_ice = float3(3.45f, 1.22f, 0.38f);
    float3 trans = exp(-sigma_ice * optical_depth);

    float3 col_abyss   = float3(0.015f, 0.028f, 0.088f); // deep abyssal glacial sapphire hollow
    float3 col_glacial = float3(0.024f, 0.155f, 0.355f); // rich translucent glacial cobalt-cyan
    float3 col_aqua    = float3(0.125f, 0.535f, 0.755f); // luminous backlit aquamarine ridge

    float3 ice_body = lerp(col_abyss, col_glacial, saturate(trans.b * 0.90f));
    ice_body = lerp(ice_body, col_aqua, saturate(trans.g * 0.90f) * (0.20f + 0.80f * norm_h));
    ice_body = lerp(ice_body, float3(0.10f, 0.40f, 0.62f), deep_haze * 0.34f);

    // Composite Depth 2: Deep absorbed cyan bubbles -> Shallow crisp white-silver bubbles
    float3 col_deep_bub    = float3(0.22f, 0.58f, 0.80f);
    float3 col_shallow_bub = float3(0.88f, 0.94f, 0.98f);
    float3 col_bubble_rim  = float3(0.94f, 0.97f, 0.99f);

    float3 alb = lerp(ice_body, col_deep_bub, deep_bub * 0.62f);
    alb = lerp(alb, col_shallow_bub, shallow_bub * 0.90f);
    alb = lerp(alb, col_bubble_rim, shallow_rim * 0.74f);

    // Composite Depth 1: Crisp plunging TIR fracture sheets + dazzling white-silver hairlines
    float3 col_sheet = float3(0.24f, 0.62f, 0.85f);
    float3 col_crack = float3(0.92f, 0.96f, 0.99f);
    alb = lerp(alb, col_sheet, internal_sheet * 0.45f);
    alb = lerp(alb, col_crack, internal_crack * 0.96f);

    // Composite Surface: Tight crystalline frosted fracture edge + crisp surface fissure highlight
    float3 col_frost = float3(0.58f, 0.78f, 0.91f);
    alb = lerp(alb, col_frost, frost_edge * 0.46f);
    alb = lerp(alb, float3(0.90f, 0.95f, 0.98f), surf_groove * 0.62f);

    // Optional glacial mineral silt in surface grooves
    float3 glacial_silt = float3(0.26f, 0.33f, 0.40f);
    alb = lerp(alb, glacial_silt, saturate(eco.dust) * surf_groove * 0.16f);

    // 6. Roughness: Glassy Clear Facets [0.08, 0.22] vs Frosted Fracture Edges [0.38, 0.62]
    float clear_rough = lerp(0.080f, 0.175f, saturate(melt_micro * 0.55f + shallow_bub * 0.25f + shell_rib * 0.20f));
    float frost_rough = lerp(0.39f, 0.61f, saturate(0.52f + micro_grain * 0.60f + surf_groove * 0.38f));
    float rough = lerp(clear_rough, frost_rough, smoothstep(0.10f, 0.60f, frost_edge));

    // 7. AO, Cavity, Porosity & Physical Wetting (Melt-Water Film)
    MaterialEvalOut o = mk_zero_eval_out();
    o.height_mm = h_mm;
    o.albedo    = clamp(alb, float3(0.015f), float3(0.94f));
    o.roughness = clamp(rough, 0.08f, 0.62f);
    o.metallic  = 0.0f;
    // Strong volumetric crevice & hollow self-occlusion vs luminous crystal crests
    o.ao        = saturate(lerp(0.30f, 1.0f, pow(norm_h, 0.85f) * 0.70f + (1.0f - surf_groove) * 0.30f));
    o.cavity    = saturate(surf_groove * 0.86f + frost_edge * 0.24f);
    o.porosity  = lerp(0.04f, 0.24f, frost_edge);

    if (eco.wetness > 1e-4f) {
        mk_apply_porosity(o, eco.wetness);
    }
    return mk_clamp_pbr(o);
}

// -----------------------------------------------------------------------------
// Public Exports
// -----------------------------------------------------------------------------

MaterialEvalOut evalCrystalIceFracture(float2 uv, MaterialEcoTraits eco) {
    return eval_crystal_ice_core(uv, float3(0.0f, 0.0f, 1.0f), eco);
}

MaterialEvalOut evalCrystalIceFracture(float2 uv, uint seed) {
    return eval_crystal_ice_core(uv, float3(0.0f, 0.0f, 1.0f), defaultCrystalIceEcoTraits(seed));
}

MaterialEvalOut evalCrystalIceView(float2 uv, float3 view_ts, uint seed) {
    return eval_crystal_ice_core(uv, view_ts, defaultCrystalIceEcoTraits(seed));
}
