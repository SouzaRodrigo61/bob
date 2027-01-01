// =============================================================================
// Bob Express Material Factory (F_v2): Real Brushed Forged Steel & Weathered Iron
// License: MIT (100% clean-room procedural, zero external textures).
// Use cases: interiors, door handles, luminaires, armor, wrought iron plates.
//
// Physical PBR Contract:
//   - Clean brushed/forged steel: metallic in [0.92, 1.00], roughness in [0.22, 0.42]
//     with neutral-warm forged steel linear F0 reflectance [0.20..0.84].
//   - Subtle crevice iron-oxide patina: metallic == 0.00, roughness in [0.80, 0.92]
//     (dark charcoal-scale patina strictly inside micro-crevices; ZERO orange blobs).
//   - 2048px fine directional anisotropic brush scratches & forged hammer micro-facets.
// =============================================================================

#include "../material_kit.slang"

MaterialEcoTraits defaultMetalWeatheredEcoTraits(uint seed = 42u) {
    MaterialEcoTraits eco = mk_default_eco_traits(seed);
    eco.wetness    = 0.0f;
    eco.wear       = 0.46f;
    eco.moss_cover = 0.0f;
    eco.dust       = 0.18f;
    eco.scale_m    = 0.60f;
    return eco;
}

MaterialEvalOut evalMetalWeathered(float2 uv01, MaterialEcoTraits eco) {
    uint s = eco.seed;
    float wear = saturate(mk_finite_safe(eco.wear, 0.46f));
    float dust = saturate(mk_finite_safe(eco.dust, 0.18f));

    // 1. Subtle rolled steel undulation & forged plate flatness (no crinkled-foil embossing)
    float2 uv_w1 = mk_domain_warp_tile(uv01, int2(4, 4), 0.018f, s + 11u);
    float2 uv_w2 = mk_domain_warp_tile(uv01, int2(10, 10), 0.010f, s + 29u);
    MkCushionResult dent_l = mk_cushion_mounds_tile(uv_w1, int2(6, 6), s + 43u);
    MkCushionResult dent_s = mk_cushion_mounds_tile(uv_w2, int2(14, 14), s + 61u);
    float plate_roll = mk_fbm_tile(uv_w1, int2(3, 3), 4, 0.54f, s + 79u) - 0.5f;

    float dent_hollow = saturate((1.0f - dent_l.height) * 0.52f + (1.0f - dent_s.height) * 0.48f);
    float dent_crown  = smoothstep(0.42f, 0.88f, dent_l.height * 0.52f + dent_s.height * 0.48f);
    float forge_h     = (0.48f - dent_hollow) * 1.15f + dent_crown * 0.45f + plate_roll * 0.85f;

    // 2. Rolled iron mill-scale mottling, organic weathering streaks & micro-pitting
    float temper_var  = mk_fbm_tile(uv_w1, int2(5, 5), 4, 0.56f, s + 103u);
    float runoff_strk = mk_fbm_tile(uv_w1, int2(8, 7), 4, 0.58f, s + 119u);
    float scale_mid   = mk_fbm_tile(uv_w2, int2(26, 26), 4, 0.60f, s + 131u);
    float forge_pore  = mk_ridged_tile(uv_w2, int2(54, 54), 3, 0.60f, s + 157u);
    float micro_pit   = smoothstep(0.54f, 0.86f, 1.0f - (scale_mid * 0.60f + (1.0f - forge_pore) * 0.40f));

    // 3. Broadband brushed & hammered forged steel grain (crisp 2048px sharpness, zero FFT spike)
    float2 uv_b  = mk_domain_warp_tile(uv01, int2(5, 5), 0.036f, s + 191u);
    float b_fine = mk_fbm_tile(uv_b, int2(84, 96), 3, 0.58f, s + 211u);
    float b_med  = mk_fbm_tile(uv_b, int2(36, 44), 2, 0.56f, s + 239u);
    float b_hair = mk_ridged_tile(uv_b, int2(58, 72), 2, 0.54f, s + 263u);
    float b_env  = smoothstep(0.14f, 0.86f, mk_fbm_tile(uv_w1, int2(5, 5), 3, 0.54f, s + 281u));
    float brush_sig = ((b_fine - 0.5f) * 0.50f + (b_med - 0.5f) * 0.30f + (b_hair - 0.45f) * 0.34f)
                    * (0.38f + 0.62f * b_env);

    // Localized metallic wear scratches + crisp isotropic forged mill-scale micro-grit
    float2 uv_s1 = frac(float2(uv_b.x, uv_b.y + uv_b.x * 1.0f));
    float2 uv_s2 = frac(float2(uv_b.x + uv_b.y * 1.0f, uv_b.y));
    float sc_mask = smoothstep(0.28f, 0.76f, mk_fbm_tile(uv_w1, int2(6, 6), 3, 0.55f, s + 299u));
    float sc1 = smoothstep(0.83f, 0.972f, mk_ridged_tile(uv_s1, int2(28, 84), 2, 0.52f, s + 311u));
    float sc2 = smoothstep(0.84f, 0.975f, mk_ridged_tile(uv_s2, int2(80, 26), 2, 0.52f, s + 347u));
    float micro_grit = (mk_fbm_tile(uv_w2, int2(92, 92), 3, 0.62f, s + 367u) - 0.5f) * 0.65f
                     + (mk_ridged_tile(uv_w2, int2(168, 168), 2, 0.58f, s + 379u) - 0.45f) * 0.45f;
    float wear_scratch = saturate((sc1 * 0.78f + sc2 * 0.62f) * sc_mask * (0.48f + 0.52f * wear));

    // 4. Organic oxidized iron-scale & warm umber rust patina patches
    float ox_macro = mk_fbm_tile(uv_w1, int2(4, 4), 4, 0.60f, s + 383u);
    float ox_patch = mk_fbm_tile(uv_w2, int2(12, 10), 4, 0.62f, s + 401u);
    float ox_grain = mk_fbm_tile(uv_w2, int2(72, 72), 4, 0.66f, s + 419u);
    float ox_micro = mk_ridged_tile(uv01, int2(156, 156), 3, 0.62f, s + 449u);

    float cavity_raw = saturate(dent_hollow * 0.50f + micro_pit * 0.52f + (1.0f - temper_var) * 0.22f);
    float ox_drive   = ox_macro * 0.36f + ox_patch * 0.26f + runoff_strk * 0.16f
                     + dent_hollow * 0.18f + micro_pit * 0.18f + ox_grain * 0.14f + dust * 0.10f - 0.18f;

    // Crisp metal-to-oxide transition with organic corroded edges
    float oxide_mask  = smoothstep(0.415f, 0.465f, ox_drive);
    float oxide_core  = smoothstep(0.465f, 0.680f, ox_drive);
    float tarnish_rim = smoothstep(0.240f, 0.435f, ox_drive) * (1.0f - oxide_mask);

    // 5. Metric height (mm): grounded flat steel plate + fine brushed grain, scratches & pitted oxide
    float h_steel = forge_h + brush_sig * 0.40f + (forge_pore - 0.45f) * 0.34f
                  + micro_grit * 0.34f - micro_pit * 0.86f - wear_scratch * 0.58f;
    float h_oxide = (ox_grain - 0.5f) * 0.80f + (ox_micro - 0.45f) * 0.52f;
    float height_mm = h_steel - smoothstep(0.34f, 0.56f, ox_drive) * 0.54f + oxide_mask * h_oxide;

    // 6. Physically-calibrated weathered forged iron conductor F0 albedo
    float3 dark_forged  = float3(0.16f, 0.152f, 0.144f);
    float3 brushed_iron = float3(0.42f, 0.405f, 0.388f);
    float3 bright_steel = float3(0.72f, 0.705f, 0.685f);

    float steel_tone = saturate(0.28f + dent_crown * 0.26f + (temper_var - 0.48f) * 0.42f
                              + (runoff_strk - 0.5f) * 0.24f + brush_sig * 0.45f
                              - dent_hollow * 0.26f - micro_pit * 0.28f + wear * 0.14f);
    float3 metal_alb = lerp(dark_forged, brushed_iron, smoothstep(0.06f, 0.48f, steel_tone));
    metal_alb = lerp(metal_alb, bright_steel, smoothstep(0.50f, 0.94f, steel_tone + wear_scratch * 0.58f));
    metal_alb = lerp(metal_alb, metal_alb * float3(0.52f, 0.46f, 0.40f), tarnish_rim * 0.85f);

    // Weathered dark iron-oxide & umber patina (natural oxidized plate, zero neon orange)
    float3 ox_charcoal = float3(0.032f, 0.027f, 0.023f);
    float3 ox_umber    = float3(0.072f, 0.048f, 0.034f);
    float3 ox_patina   = float3(0.118f, 0.070f, 0.042f);
    float ox_var       = saturate(ox_grain * 0.52f + ox_micro * 0.30f + ox_patch * 0.18f);
    float3 oxide_alb   = lerp(ox_charcoal, ox_umber, smoothstep(0.14f, 0.62f, ox_var));
    oxide_alb = lerp(oxide_alb, ox_patina, smoothstep(0.62f, 0.92f, ox_var) * (1.0f - oxide_core * 0.30f));

    float3 albedo = lerp(metal_alb, oxide_alb, oxide_mask);

    // 7. Strict PBR metallic & roughness contract
    float metal_r = lerp(0.415f, 0.245f, saturate(steel_tone * 0.78f + wear_scratch * 0.42f));
    metal_r       = clamp(metal_r + (0.5f - b_fine) * 0.040f + tarnish_rim * 0.045f, 0.23f, 0.42f);
    float metal_m = clamp(lerp(0.92f, 0.99f, saturate(steel_tone * 0.80f + wear_scratch * 0.30f)), 0.92f, 1.00f);

    float oxide_r = clamp(lerp(0.82f, 0.94f, ox_var * 0.58f + oxide_core * 0.42f), 0.80f, 0.94f);

    float roughness = lerp(metal_r, oxide_r, oxide_mask);
    float metallic  = lerp(metal_m, 0.0f, oxide_mask);

    // 8. Micro AO, cavity & porosity
    float cavity = saturate(cavity_raw * 0.62f + oxide_mask * 0.38f + wear_scratch * 0.18f);
    float ao     = saturate(1.0f - dent_hollow * 0.26f - micro_pit * 0.32f - oxide_core * 0.42f - wear_scratch * 0.14f);

    MaterialEvalOut o = mk_zero_eval_out();
    o.height_mm = height_mm;
    o.albedo    = albedo;
    o.roughness = roughness;
    o.metallic  = metallic;
    o.ao        = ao;
    o.cavity    = cavity;
    o.porosity  = lerp(0.05f, 0.72f, oxide_mask);
    mk_apply_porosity(o, eco.wetness);
    return mk_clamp_pbr(o);
}
