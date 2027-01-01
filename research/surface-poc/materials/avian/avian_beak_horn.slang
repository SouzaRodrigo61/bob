#pragma once
// =============================================================================
// Bob Procedural Material: Avian Beak, Spur & Horn Keratin (Solid Striated Horn)
// Solid laminated beta-keratin for adult rooster/hen beaks (rhamphotheca),
// rooster spurs, claws/talons, and mammal hooves/horns (ZERO scales, ZERO cracks).
// Features:
//   - Rich warm golden-amber ivory to dusky horn-brown base gradient with
//     feathered longitudinal melanin streaks & internal translucent horn clouds.
//   - Broadband 5-scale longitudinal growth striations & fibrous keratin micro-grain.
//   - Aperiodic organic transverse growth lamellae with subtle dry shedding edges.
//   - Fine realistic foraging/pecking micro-scratches, chalky abraded keratin lips,
//     and subtle trapped earth/soil inside wear grooves.
//   - Waxy semi-glossy horn PBR: roughness [0.25, 0.44] on polished body,
//     [0.55, 0.72] inside micro-scratches & weathered crevices, metallic = 0.0.
// License: MIT (100% clean-room). Targets: Metal MSL/AIR, SPIR-V 1.5, HLSL, CPU.
// =============================================================================

#include "../../material_kit.slang"

MaterialEcoTraits defaultAvianBeakHornEcoTraits(uint seed = 42u) {
    MaterialEcoTraits eco = mk_default_eco_traits(seed);
    eco.wetness    = 0.0f;
    eco.wear       = 0.35f;
    eco.moss_cover = 0.0f;
    eco.dust       = 0.14f;
    eco.scale_m    = 0.90f;
    return eco;
}

// Fine tapered foraging/pecking micro-scratches in periodic cells (ZERO Voronoi grid!).
// Returns float3(scratch_depth, chalky_lip, crevice_dirt).
static float3 abh_eval_scratches(float2 uv01, int2 grid, float density, float width_scale, uint seed) {
    int2 per = max(grid, int2(2, 2));
    float2 q = frac(uv01) * float2(per);
    int2 base = clamp(int2(floor(q)), int2(0, 0), per - int2(1, 1));
    float2 f = q - float2(base);

    float best_depth = 0.0f;
    float best_lip   = 0.0f;
    float best_dirt  = 0.0f;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = mk_wrap_step1_i2(base + int2(dx, dy), per);
            float2 rnd  = mk_hash22(cell, seed);
            float  rnd3 = mk_hash21(cell, seed + 59u);
            float  rnd4 = mk_hash21(cell, seed + 113u);
            if (rnd.x > density) continue;

            float2 ctr = float2(float(dx), float(dy)) + lerp(float2(0.15f, 0.15f), float2(0.85f, 0.85f), rnd);
            float ang = lerp(-1.15f, 1.15f, rnd3) + ((rnd4 > 0.5f) ? 0.28f : -0.28f);
            float2 loc = mk_rot2(f - ctr, ang);

            float half_len = lerp(0.24f, 0.72f, rnd4);
            float bend = (rnd.y - 0.5f) * 0.18f;
            float t_along = clamp(loc.x / max(half_len, 1e-3f), -1.0f, 1.0f);
            float d_perp = abs(loc.y - bend * (t_along * t_along));
            float end_env = saturate(1.0f - t_along * t_along);
            float end_fade = end_env * end_env;

            float half_w = lerp(0.010f, 0.026f, rnd.y) * width_scale * (0.25f + 0.75f * end_env);
            float d_len_out = max(abs(loc.x) - half_len, 0.0f);
            float dist_seg = sqrt(d_perp * d_perp + d_len_out * d_len_out);

            float groove = (1.0f - smoothstep(half_w * 0.15f, half_w, dist_seg)) * end_fade;
            float lip = smoothstep(half_w * 0.65f, half_w * 1.35f, dist_seg)
                      * (1.0f - smoothstep(half_w * 1.35f, half_w * 2.80f, dist_seg))
                      * end_fade;
            float strength = lerp(0.40f, 1.0f, rnd3);

            best_depth = max(best_depth, groove * strength);
            best_lip   = max(best_lip,   lip * strength);
            best_dirt  = max(best_dirt,  groove * smoothstep(0.32f, 0.92f, strength));
        }
    }
    return float3(best_depth, best_lip, best_dirt);
}

static MaterialEvalOut abh_eval_core(float2 uv01, MaterialEcoTraits eco) {
    uint s = eco.seed;
    float wear = saturate(mk_finite_safe(eco.wear, 0.35f));
    float dust = saturate(mk_finite_safe(eco.dust, 0.14f));

    // 1. Multi-scale organic horn-sheath flow warp (aperiodic appearance, exact tile wrap)
    float2 uv_macro = mk_domain_warp_tile(uv01, int2(2, 2), 0.085f, s + 11u);
    float2 uv_flow  = mk_domain_warp_tile(uv_macro, int2(4, 5), 0.032f, s + 29u);
    float2 uv_fine  = mk_domain_warp_tile(uv_flow, int2(11, 15), 0.012f, s + 53u);

    // 2. Smooth organic proximal-to-distal horn gradient (subtle amber-ochre variation, zero blotchy grid)
    float base_field     = mk_fbm_tile(uv_macro, int2(2, 2), 4, 0.56f, s + 67u);
    float streak_feather = mk_fbm_tile(uv_flow, int2(3, 14), 4, 0.58f, s + 71u);
    float melanin_vein   = mk_fbm_tile(uv_flow, int2(5, 32), 4, 0.58f, s + 97u);
    float melanin_fine   = mk_ridged_tile(uv_fine, int2(8, 56), 3, 0.56f, s + 109u);
    float base_mask      = saturate(smoothstep(0.32f, 0.86f, base_field * 0.52f + streak_feather * 0.48f)) * 0.58f;
    float tip_wear_zone  = saturate(1.0f - base_mask * 0.55f);

    // 3. Broadband 5-scale longitudinal growth striations & fibrous beta-keratin (2048px crisp!)
    float flute_macro = mk_fbm_tile(uv_flow, int2(3, 12), 4, 0.56f, s + 131u);
    float stria_med   = mk_fbm_tile(uv_fine, int2(7, 42), 4, 0.58f, s + 163u);
    float stria_ridge = mk_ridged_tile(uv_fine, int2(9, 68), 3, 0.58f, s + 199u);
    float stria_fine  = mk_ridged_tile(uv_fine, int2(18, 144), 3, 0.58f, s + 233u);
    float stria_micro = mk_fbm_tile(uv_fine, int2(36, 260), 3, 0.56f, s + 271u);

    // High-frequency cellular keratin micro-grain & epidermal sheen tooth (kills synthetic blur!)
    float micro_grain = mk_fbm_tile(uv_fine, int2(88, 112), 3, 0.58f, s + 283u);
    float ultra_grain = mk_vnoise_tile(uv_fine, int2(200, 240), s + 293u);
    float cell_ridge  = mk_ridged_tile(uv_fine, int2(128, 160), 2, 0.55f, s + 311u);

    float bundle_mod   = lerp(0.60f, 1.40f, mk_fbm_tile(uv_flow, int2(4, 20), 3, 0.54f, s + 317u));
    float fiber_bundle = saturate((stria_med * 0.34f + stria_ridge * 0.38f + stria_fine * 0.28f) * bundle_mod);
    float fiber_groove = smoothstep(0.56f, 0.16f, stria_med * 0.42f + stria_fine * 0.58f);

    // 4. Aperiodic organic transverse growth bands & lamellar shedding steps (strong 3D relief)
    float lam_n1 = mk_fbm_tile(uv_flow, int2(7, 2), 4, 0.56f, s + 331u);
    float lam_n2 = mk_ridged_tile(uv_flow, int2(13, 3), 3, 0.56f, s + 349u);
    float lam_n3 = mk_fbm_tile(uv_fine, int2(26, 5), 2, 0.54f, s + 367u);
    float lam_patch = smoothstep(0.20f, 0.78f, mk_fbm_tile(uv_macro, int2(3, 3), 3, 0.54f, s + 383u));
    float growth_band  = saturate(lam_n1 * 0.55f + lam_n3 * 0.45f) * lam_patch;
    float lamellar_lip = smoothstep(0.58f, 0.86f, lam_n2) * lam_patch
                       * smoothstep(0.26f, 0.74f, mk_fbm_tile(uv_fine, int2(16, 22), 3, 0.56f, s + 401u));
    float growth_crev  = smoothstep(0.42f, 0.14f, lam_n1 * 0.65f + lam_n3 * 0.35f) * lam_patch * 0.82f;

    // 5. Fine worn/scratched tip micro-relief & pecking scuffs (hairline crisp, never clay gashes!)
    float wear_eff = saturate(wear * (0.55f + 0.75f * tip_wear_zone));
    float3 sc_med  = abh_eval_scratches(uv_flow, int2(14, 14), lerp(0.12f, 0.62f, wear_eff), lerp(0.85f, 1.15f, wear_eff), s + 461u);
    float3 sc_fine = abh_eval_scratches(uv_fine, int2(30, 30), lerp(0.18f, 0.76f, wear_eff), lerp(0.72f, 1.00f, wear_eff), s + 509u);
    float scratch_chatter = lerp(0.72f, 1.18f, ultra_grain);
    float scratch_depth = saturate(max(sc_med.x, sc_fine.x * 0.85f) * (0.58f + 0.42f * wear_eff) * scratch_chatter);
    float scratch_lip   = saturate(max(sc_med.y, sc_fine.y * 0.82f) * (1.0f - scratch_depth) * (0.52f + 0.48f * wear_eff));
    float scratch_dirt  = saturate(max(sc_med.z, sc_fine.z * 0.65f) * (0.48f + 0.52f * wear_eff));

    // Tip abrasion micro-pitting & weathered micro-flakes
    float tip_scuff_mask = smoothstep(0.36f, 0.80f, mk_fbm_tile(uv_fine, int2(12, 12), 3, 0.56f, s + 557u)) * wear_eff * tip_wear_zone;
    float micro_pit = smoothstep(0.60f, 0.86f, mk_fbm_tile(uv_fine, int2(72, 72), 3, 0.58f, s + 599u)) * tip_scuff_mask;

    // 6. Internal translucent-feeling horn depth clouds (offset UV for subsurface parallax feel)
    float2 uv_sub   = frac(uv_macro + float2(0.022f, -0.015f));
    float sub_cloud = mk_fbm_tile(uv_sub, int2(4, 8), 3, 0.54f, s + 641u);
    float sub_amber = mk_fbm_tile(uv_sub, int2(3, 5), 3, 0.52f, s + 683u);

    // 7. Metric Height Relief (waxy semi-smooth laminated beak keratin — subtle striations, not dry wood!)
    float h_macro = (flute_macro - 0.5f) * 1.10f + (base_field - 0.5f) * 0.55f;
    float h_stria = (fiber_bundle - 0.5f) * 0.72f + (stria_fine - 0.5f) * 0.34f
                  + (stria_micro - 0.5f) * 0.18f - fiber_groove * 0.26f;
    float h_grain = (micro_grain - 0.5f) * 0.22f + (cell_ridge - 0.5f) * 0.18f + (ultra_grain - 0.5f) * 0.10f;
    float h_bands = (growth_band - 0.5f) * 0.45f + lamellar_lip * 0.32f - growth_crev * 0.38f;
    float h_wear  = -scratch_depth * 0.88f + scratch_lip * 0.22f - micro_pit * 0.42f;
    float h_mm    = clamp(h_macro + h_stria + h_grain + h_bands + h_wear, -3.4f, 3.0f);

    // 8. Rich Photographic Horn Keratin Linear Albedo (100% dielectric, high tonal contrast)
    float3 col_ivory_tip  = float3(0.810f, 0.645f, 0.335f); // warm sunlit golden-ivory horn
    float3 col_amber_mid  = float3(0.565f, 0.335f, 0.088f); // rich translucent honey-amber keratin
    float3 col_dusky_base = float3(0.118f, 0.068f, 0.030f); // deep dusky horn-brown proximal base
    float3 col_melanin    = float3(0.048f, 0.026f, 0.012f); // dark sepia-umber melanin streak
    float3 col_chalk_lip  = float3(0.845f, 0.745f, 0.515f); // dry abraded keratin scratch/lamellar lip
    float3 col_crev_soil  = float3(0.095f, 0.064f, 0.034f); // subtle trapped earth/soil in wear grooves

    float3 body_tip = lerp(col_amber_mid, col_ivory_tip, saturate(0.36f + 0.50f * sub_cloud + 0.22f * (1.0f - base_mask)));
    float3 body_mid = lerp(col_amber_mid * 0.82f, body_tip, smoothstep(0.18f, 0.84f, sub_amber));
    float3 alb = lerp(body_mid, col_dusky_base, base_mask * 0.88f);

    // Feathered longitudinal melanin streaks & crisp fibrous tonal micro-contrast
    float streak_mask = saturate(smoothstep(0.36f, 0.82f, melanin_vein) * (0.28f + 0.64f * base_mask)
                               + smoothstep(0.58f, 0.90f, melanin_fine) * (0.18f + 0.42f * base_mask));
    alb = lerp(alb, col_melanin, streak_mask * 0.68f);
    alb *= lerp(0.76f, 1.22f, fiber_bundle);
    alb *= lerp(0.86f, 1.14f, stria_micro);
    alb *= lerp(0.88f, 1.12f, micro_grain);
    alb *= lerp(0.93f, 1.07f, ultra_grain);

    // Subtle transverse growth bands & dry lamellar/scratch lips
    alb *= lerp(1.0f, 0.72f, growth_crev * 0.75f);
    alb  = lerp(alb, col_chalk_lip, saturate(lamellar_lip * 0.48f + scratch_lip * 0.58f + tip_scuff_mask * 0.20f));

    // Inside scratches & weathered crevices: darker inner keratin + subtle trapped soil/dust
    float wear_crevice = saturate(max(scratch_depth, max(micro_pit * 0.85f, growth_crev * 0.60f)));
    float soil_mask = saturate((scratch_dirt * 0.80f + growth_crev * 0.48f + micro_pit * 0.58f) * (0.38f + 0.62f * dust));
    alb *= lerp(1.0f, 0.48f, scratch_depth * 0.75f);
    alb  = lerp(alb, col_crev_soil, soil_mask * 0.72f);

    // 9. Waxy Semi-Glossy Horn PBR Roughness
    //    Polished horn body: [0.25, 0.44]
    //    Inside micro-scratches & weathered crevices: [0.55, 0.72]
    float r_body = clamp(
        lerp(0.26f, 0.42f, saturate(base_mask * 0.38f + fiber_groove * 0.42f + (1.0f - sub_cloud) * 0.20f))
        + (0.5f - stria_ridge) * 0.07f
        + (micro_grain - 0.5f) * 0.06f,
        0.25f, 0.44f
    );
    float r_crev = clamp(
        lerp(0.57f, 0.71f, saturate(soil_mask * 0.55f + scratch_depth * 0.35f + dust * 0.20f)),
        0.55f, 0.72f
    );
    float rough_mask = saturate(max(wear_crevice, max(lamellar_lip * 0.62f, scratch_lip * 0.58f + tip_scuff_mask * 0.50f)));
    float rough = lerp(r_body, r_crev, smoothstep(0.08f, 0.50f, rough_mask));

    // 10. Micro-AO, Cavity & Porosity
    float cavity = saturate(scratch_depth * 0.92f + growth_crev * 0.60f + micro_pit * 0.78f + tip_scuff_mask * 0.26f + fiber_groove * 0.26f);
    float ao     = clamp(1.0f - cavity * 0.64f, 0.22f, 1.0f);

    MaterialEvalOut o = mk_zero_eval_out();
    o.height_mm = h_mm;
    o.albedo    = alb;
    o.roughness = clamp(rough, 0.25f, 0.72f);
    o.metallic  = 0.0f;
    o.ao        = ao;
    o.cavity    = cavity;
    o.porosity  = lerp(0.16f, 0.58f, rough_mask);
    mk_apply_porosity(o, eco.wetness);
    return mk_clamp_pbr(o);
}

MaterialEvalOut evalAvianBeakHorn(float2 uv, MaterialEcoTraits eco) {
    return abh_eval_core(uv, eco);
}

MaterialEvalOut evalAvianBeakHorn(float2 uv, uint seed) {
    return evalAvianBeakHorn(uv, defaultAvianBeakHornEcoTraits(seed));
}

MaterialEvalOut evalAvianBeakWear(float2 uv, float wear_amount, uint seed) {
    MaterialEcoTraits eco = defaultAvianBeakHornEcoTraits(seed);
    eco.wear = saturate(mk_finite_safe(wear_amount, 0.35f));
    return evalAvianBeakHorn(uv, eco);
}
