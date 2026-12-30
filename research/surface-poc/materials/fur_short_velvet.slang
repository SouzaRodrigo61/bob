// =============================================================================
// Bob Express Material: Sleek Short Mammal Coat (Feline Velvet & Equine Gloss)
// License: MIT (clean-room implementation, zero external dependencies).
// Targets: Metal MSL/AIR (macOS), Vulkan SPIR-V 1.5, D3D12 HLSL SM 6.0 (Windows).
//
// Exports: defaultFurShortVelvetEcoTraits, evalFurShortCoat, evalFurShortVelvet
// =============================================================================
#pragma once
#include "../material_kit.slang"

MaterialEcoTraits defaultFurShortVelvetEcoTraits(uint seed = 42u) {
    MaterialEcoTraits e = mk_default_eco_traits(seed);
    e.wetness = 0.0f; e.wear = 0.12f; e.moss_cover = 0.0f; e.dust = 0.02f; e.scale_m = 0.90f;
    return e;
}

static float3 fsv_coat_sheen(float align_sig, float wave_sig, float gloss, float3 tint) {
    float a = saturate(align_sig), w = saturate(wave_sig), g = saturate(gloss);
    float spec_band  = pow(max(a, 1e-4f), lerp(3.4f, 10.0f, g)) * (0.35f + 0.65f * g);
    float velvet_rim = pow(max(w, 1e-4f), 2.0f) * lerp(0.42f, 0.20f, g);
    return max(tint, float3(0.0f)) * saturate(spec_band * 0.72f + velvet_rim * 0.32f);
}

struct FsvHairAccum {
    float  w_sum;
    float  h_sum;
    float  tip_sum;
    float  crown_sum;
    float  id_sum;
    float  max_z;
    float2 root_off_sum;
};

// High-sharpness soft-max imbricated individual short-hair shafts (anti-aliased,
// zero carpet-pixel aliasing AND zero painterly smear). Carries follicle root_off
// so rosette melanin advects naturally hair-by-hair.
static void fsv_eval_hair_layer(
    float2 uv_flow, int2 period, float splay_rad, float layer_z, float pilo,
    float flow_twist, uint seed, inout FsvHairAccum acc
) {
    int2 per = max(period, int2(8, 8));
    float2 fper = float2(per), inv_per = rcp(fper);
    float2 q = frac(uv_flow) * fper;
    int2 base = clamp(int2(floor(q)), int2(0, 0), per - int2(1, 1));
    float2 f = q - float2(base);

    for (int dy = -1; dy <= 0; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = mk_wrap_i2(base + int2(dx, dy), per);
            float2 rnd = mk_hash22(cell, seed + 17u);
            float r_a = mk_hash21(cell, seed + 53u);
            float r_l = mk_hash21(cell, seed + 89u);
            float r_w = mk_hash21(cell, seed + 131u);
            float r_id = mk_hash21(cell, seed + 197u);

            float stag = ((cell.y & 1) != 0) ? 0.50f : 0.0f;
            float2 root_pt = float2(float(dx) + stag, float(dy))
                           + lerp(float2(0.06f, 0.06f), float2(0.94f, 0.94f), rnd);
            float2 diff = f - root_pt;
            float ang = flow_twist + (r_a - 0.5f) * 2.0f * splay_rad;
            float2 loc = mk_rot2(diff, ang);

            // Strictly <= 1.00 cell length so hairs vanish before dy = -2 (exact periodic)
            float len_i = lerp(0.72f, 1.00f, r_l);
            float t = loc.y / len_i;
            if (t < -0.02f || t > 1.02f) continue;

            float t_cl = saturate(t);
            float bend = (r_w - 0.5f) * 0.28f;
            float lx = loc.x - bend * t_cl * t_cl;

            // Fine silky tapered hair shaft with anti-aliased edge
            float wid_i = lerp(0.32f, 0.54f, r_w) * (1.0f - 0.72f * t_cl * t_cl);
            float side = abs(lx) / max(wid_i, 0.04f);
            if (side >= 1.05f) continue;

            float aa = (1.0f - smoothstep(0.62f, 1.04f, side))
                     * smoothstep(-0.02f, 0.12f, t)
                     * (1.0f - smoothstep(0.80f, 1.02f, t));
            if (aa <= 1e-4f) continue;

            float crown = sqrt(saturate(1.0f - min(side * side, 1.0f)));
            float lift = smoothstep(0.0f, 0.48f, t_cl) * lerp(0.50f, 1.0f, pilo);
            float h_loc = saturate(0.24f + 0.36f * lift + 0.40f * crown);

            // Sharp soft-max depth priority (keeps top 1-2 hairs crisp without binary aliasing)
            float z_val = layer_z + (-float(dy) * 0.30f) + t_cl * 0.44f + r_l * 0.30f + crown * 0.22f;
            float w = aa * exp2(clamp((z_val - 0.65f) * 11.0f, -12.0f, 12.0f));
            acc.w_sum        += w;
            acc.h_sum        += w * h_loc;
            acc.tip_sum      += w * t_cl;
            acc.crown_sum    += w * crown;
            acc.id_sum       += w * r_id;
            acc.root_off_sum += w * (-diff * inv_per);
            acc.max_z         = max(acc.max_z, z_val);
        }
    }
}

struct FsvRosetteOut {
    float spot_mask;   // [0, 1] dark melanin rosette/spot mask evaluated at follicle root
    float core_mask;   // [0, 1] warm tawny-amber interior inside broken rosette rings
    float var_id;      // [0, 1] per-rosette organic shade variation
};

// Organic tileable leopard/jaguar rosette & spot melanin field (compact plump rosettes).
static FsvRosetteOut fsv_rosette_layer(float2 uv_pat, int2 period, float fill_scale, uint seed) {
    int2 per = max(period, int2(2, 2));
    float2 q = frac(uv_pat) * float2(per);
    int2 base = clamp(int2(floor(q)), int2(0, 0), per - int2(1, 1));
    float2 f = q - float2(base);

    float spot_acc = 0.0f, core_acc = 0.0f, var_acc = 0.5f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = mk_wrap_step1_i2(base + int2(dx, dy), per);
            float2 rnd = mk_hash22(cell, seed + 19u);
            float r_t = mk_hash21(cell, seed + 53u), r_s = mk_hash21(cell, seed + 97u);
            float r_a = mk_hash21(cell, seed + 149u), r_g = mk_hash21(cell, seed + 211u);

            float stag = ((cell.y & 1) != 0) ? 0.45f : 0.0f;
            float2 ctr = float2(float(dx) + stag, float(dy)) + lerp(float2(0.08f), float2(0.92f), rnd);
            float2 loc = mk_rot2(f - ctr, (r_a - 0.5f) * 1.45f);
            loc.x *= lerp(0.86f, 1.24f, r_s);
            loc.y *= rcp(max(lerp(0.88f, 1.22f, r_g), 0.25f));

            float r = length(loc), phi = atan2(loc.y, loc.x);
            float lobe = 1.0f + 0.14f * sin(phi * 2.0f + r_a * MK_TAU) + 0.09f * cos(phi * 3.0f - r_g * MK_TAU);
            float rad = lerp(0.32f, 0.47f, r_s) * fill_scale * lobe;
            float rn = r / max(rad, 0.08f);
            if (rn > 1.36f) continue;

            float is_rosette = step(0.45f, r_t);
            float outer_m = 1.0f - smoothstep(0.60f, 1.12f, rn);
            float inner_hole = 1.0f - smoothstep(0.20f, 0.54f, rn);

            float arc_freq = (r_g > 0.52f) ? 2.0f : 1.0f;
            float arc_wave = 0.5f + 0.5f * cos(phi * arc_freq + r_a * MK_TAU);
            float ring_break = smoothstep(0.05f, 0.42f, arc_wave + 0.30f * (1.0f - rn));
            float ring_m = saturate((outer_m - inner_hole * 0.86f) * ring_break);
            float solid_m = 1.0f - smoothstep(0.44f, 1.02f, rn * 1.06f);

            float spot_m = lerp(solid_m, ring_m, is_rosette);
            float core_m = inner_hole * is_rosette;
            if (spot_m > spot_acc) var_acc = r_s;
            spot_acc = max(spot_acc, spot_m);
            core_acc = max(core_acc, core_m);
        }
    }

    FsvRosetteOut o;
    o.spot_mask = saturate(spot_acc); o.core_mask = saturate(core_acc); o.var_id = var_acc;
    return o;
}

// Core sleek short mammal coat evaluator (feline velvet & equine glossy).
MaterialEvalOut evalFurShortCoat(
    float2 uv, float2 flow_dir, uint coat_type, float piloerection, uint seed
) {
    float pilo = clamp(mk_finite_safe(piloerection, 0.0f), 0.0f, 1.0f);
    uint ctype = (coat_type == 1u) ? 1u : 0u;

    // 1. Orthonormal flow frame (v = along hair flow, u = across; exact-periodic at (0,1))
    float2 fd = mk_finite_safe3(float3(flow_dir, 0.0f), float3(0.0f, 1.0f, 0.0f)).xy;
    float fd_len = length(fd);
    float2 dir = (fd_len > 1e-5f) ? (fd / fd_len) : float2(0.0f, 1.0f);
    float2 perp = float2(dir.y, -dir.x);
    float2 uv_flow = frac(float2(dot(uv, perp), dot(uv, dir)));

    // 2. Organic sweeping pelt / muscular whorl flow field
    float warp_amp = (ctype == 1u) ? 0.068f : 0.072f;
    float2 uv_macro = mk_domain_warp_tile(uv_flow, int2(2, 2), warp_amp, seed + 11u);
    float3 swirl_g = mk_vnoise_tile_grad(uv_macro, int2(3, 3), seed + 31u);
    float2 uv_coat = frac(uv_macro + float2(swirl_g.z, -swirl_g.y) * ((ctype == 1u) ? 0.015f : 0.012f));

    // Organic pelt flow twist (+/- 28 deg feline, +/- 15 deg equine) breaks vertical comb FFT
    float flow_twist = (mk_fbm_tile(uv_macro, int2(3, 3), 2, 0.5f, seed + 37u) - 0.5f) * ((ctype == 1u) ? 0.52f : 0.96f);
    float skin_contour = mk_fbm_tile(uv_macro, int2(3, 2), 3, 0.56f, seed + 47u);
    float coat_mottle  = mk_fbm_tile(uv_macro, int2(4, 3), 3, 0.56f, seed + 71u);
    float comb_wave    = mk_fbm_tile(uv_coat, int2(11, 5), 2, 0.52f, seed + 89u);

    // 3. Anti-aliased high-frequency individual short hair shafts (4 prime-period layers)
    //    + crisp broadband micro-hair filament bed for silky 2048px fidelity.
    float splay_a = lerp((ctype == 1u) ? 0.14f : 0.34f, 0.58f, pilo);
    float2 uv_sL = float2(uv_coat.x + 0.25f * uv_coat.y, uv_coat.y);
    float2 uv_sR = float2(uv_coat.x - 0.25f * uv_coat.y, uv_coat.y);
    float micro_l = mk_ridged_tile(uv_sL, int2(356, 89), 2, 0.55f, seed + 107u);
    float micro_r = mk_ridged_tile(uv_sR, int2(444, 113), 2, 0.55f, seed + 139u);
    float micro_g = mk_vnoise_tile(uv_coat + float2(0.31f, 0.17f), int2(821, 223), seed + 167u);
    float micro_hair = saturate(max(micro_l, micro_r * 0.94f) * 0.55f + micro_g * 0.45f);

    FsvHairAccum acc = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, -1.0f, float2(0.0f, 0.0f) };
    int2 p0 = (ctype == 1u) ? int2(293, 59) : int2(229, 47);
    int2 p1 = (ctype == 1u) ? int2(389, 73) : int2(317, 61);
    int2 p2 = (ctype == 1u) ? int2(491, 97) : int2(419, 83);
    int2 p3 = (ctype == 1u) ? int2(613, 127) : int2(523, 107);

    fsv_eval_hair_layer(uv_coat,                        p0, splay_a,         0.00f, pilo, flow_twist, seed + 211u, acc);
    fsv_eval_hair_layer(uv_coat + float2(0.37f, 0.19f), p1, splay_a * 1.08f, 0.14f, pilo, flow_twist, seed + 307u, acc);
    fsv_eval_hair_layer(uv_coat + float2(0.61f, 0.53f), p2, splay_a * 1.15f, 0.28f, pilo, flow_twist, seed + 401u, acc);
    fsv_eval_hair_layer(uv_coat + float2(0.13f, 0.79f), p3, splay_a * 1.22f, 0.40f, pilo, flow_twist, seed + 509u, acc);

    float inv_w   = (acc.w_sum > 1e-5f) ? rcp(acc.w_sum) : 0.0f;
    float h_shaft = (acc.w_sum > 1e-5f) ? saturate(acc.h_sum * inv_w) : (0.24f + 0.28f * micro_hair);
    float tip_t   = (acc.w_sum > 1e-5f) ? saturate(acc.tip_sum * inv_w) : (0.30f + 0.35f * micro_g);
    float crown   = (acc.w_sum > 1e-5f) ? saturate(acc.crown_sum * inv_w) : (micro_hair * 0.65f);
    float hair_id = (acc.w_sum > 1e-5f) ? saturate(acc.id_sum * inv_w) : micro_g;
    float2 root_off = (acc.w_sum > 1e-5f) ? (acc.root_off_sum * inv_w) : float2(0.0f, 0.0f);

    float strand_sig = saturate(crown * 0.62f + micro_hair * 0.38f);
    float bristle_n = mk_ridged_tile(uv_coat + float2(0.23f, 0.41f), int2(193, 97), 2, 0.56f, seed + 599u);
    float hair_lift = lerp(h_shaft, saturate(h_shaft * 0.60f + bristle_n * 0.40f), pilo);

    // 4. Micro AO & Cavity: continuous high AO on sleek coat; piloerection reveals dark roots
    float ao_floor = lerp((ctype == 1u) ? 0.76f : 0.70f, 0.32f, pilo);
    float root_expose = smoothstep(0.06f, 0.86f, hair_lift * 0.56f + tip_t * 0.44f);
    float ao = clamp(lerp(ao_floor, 1.0f, root_expose) * (0.84f + 0.16f * skin_contour), 0.28f, 1.0f);
    float cavity = saturate((1.0f - root_expose) * lerp(0.26f, 0.84f, pilo));

    // 5. Coat Coloration, Hair-by-Hair Melanin Advection & Micro-Sparkle Sheen
    float spot_bump = 1.0f;
    float3 alb = float3(0.30f, 0.20f, 0.10f);
    float rough = 0.55f;

    if (ctype == 0u) {
        // --- MODE 0: Feline Short Velvet (Leopard / Jaguar / Cat / Puma) ---
        float2 uv_pat_base = mk_domain_warp_tile(uv_flow, int2(2, 2), 0.044f, seed + 11u);
        float2 uv_follicle = frac(uv_pat_base + root_off * 0.85f);
        FsvRosetteOut R0 = fsv_rosette_layer(uv_follicle, int2(15, 13), 1.18f, seed + 641u);

        // Natural 2-zone hair-by-hair rosette edge (dark melanin core + warm chocolate halo)
        float raw_spot = R0.spot_mask + (hair_id - 0.5f) * 0.26f + (micro_hair - 0.5f) * 0.12f;
        float spot_mask = smoothstep(0.26f, 0.72f, raw_spot);
        float halo_mask = smoothstep(0.10f, 0.46f, raw_spot) * (1.0f - spot_mask);
        float core_mask = saturate(R0.core_mask * (1.0f - spot_mask * 0.90f));
        spot_bump = lerp(1.0f, 0.65f, spot_mask);

        float3 col_under = float3(0.095f, 0.048f, 0.013f), col_ochre = float3(0.39f, 0.220f, 0.060f);
        float3 col_cream = float3(0.84f, 0.65f, 0.32f),    col_tawny = float3(0.22f, 0.108f, 0.026f);
        float3 col_halo  = float3(0.085f, 0.046f, 0.016f), col_spot  = float3(0.015f, 0.011f, 0.008f);
        float3 col_root  = float3(0.042f, 0.022f, 0.009f);

        float flank_t = smoothstep(0.12f, 0.88f, coat_mottle * 0.56f + skin_contour * 0.44f);
        float shaft_t = saturate(tip_t * 0.60f + strand_sig * 0.40f);
        float3 base_fur = lerp(col_under, col_ochre, smoothstep(0.06f, 0.48f, shaft_t));
        base_fur = lerp(base_fur, col_cream, smoothstep(0.40f, 0.92f, shaft_t) * lerp(0.42f, 1.0f, flank_t));
        base_fur = lerp(base_fur, col_tawny * lerp(0.70f, 1.30f, shaft_t), core_mask * lerp(0.55f, 0.88f, R0.var_id));

        // Organic macro body shading + crisp per-hair luminance micro-jitter
        float macro_shade = lerp(0.58f, 1.28f, smoothstep(0.12f, 0.88f, skin_contour * 0.60f + coat_mottle * 0.40f));
        base_fur *= macro_shade * lerp(0.68f, 1.32f, hair_id * 0.56f + strand_sig * 0.44f);

        float sparkle = pow(max(crown, 1e-4f), 3.5f) * smoothstep(0.56f, 0.94f, hair_id) * smoothstep(0.30f, 0.88f, tip_t);
        base_fur += float3(0.28f, 0.22f, 0.12f) * sparkle;

        float3 spot_fur = col_spot * lerp(0.68f, 1.40f, strand_sig * 0.6f + hair_id * 0.4f)
                        + float3(0.018f, 0.012f, 0.006f) * sparkle;

        float3 coat_col = lerp(base_fur, col_halo * lerp(0.75f, 1.25f, strand_sig), halo_mask * 0.65f);
        coat_col = lerp(coat_col, spot_fur, spot_mask);
        coat_col = lerp(coat_col, col_root * lerp(1.0f, 0.35f, spot_mask), pilo * (1.0f - root_expose) * 0.72f);

        float3 velvet_tint = lerp(float3(0.14f, 0.11f, 0.058f), float3(0.006f, 0.005f, 0.003f), spot_mask);
        alb = coat_col + fsv_coat_sheen(strand_sig * 0.65f + tip_t * 0.35f, comb_wave, 0.30f * (1.0f - pilo * 0.5f), velvet_tint);

        ao = clamp(ao * lerp(1.0f, 0.46f, spot_mask), 0.28f, 1.0f);
        rough = clamp(lerp(0.68f, 0.45f, saturate(strand_sig * 0.56f + tip_t * 0.24f + comb_wave * 0.20f)) + spot_mask * 0.24f + pilo * 0.10f, 0.42f, 0.92f);
    } else {
        // --- MODE 1: Equine / Cervid Glossy Short Coat (Horse / Deer) ---
        float3 col_root = float3(0.048f, 0.020f, 0.010f), col_bay = float3(0.165f, 0.072f, 0.032f), col_sun = float3(0.345f, 0.162f, 0.074f);
        float muscle_t = smoothstep(0.18f, 0.82f, skin_contour * 0.55f + coat_mottle * 0.45f);
        float shaft_t = saturate(tip_t * 0.52f + strand_sig * 0.48f);
        float3 coat_col = lerp(col_bay, col_sun, saturate(muscle_t * 0.60f + shaft_t * 0.40f))
                        * lerp(0.76f, 1.28f, hair_id * 0.50f + strand_sig * 0.50f);
        float sparkle = pow(max(crown, 1e-4f), 4.0f) * smoothstep(0.58f, 0.94f, hair_id) * smoothstep(0.30f, 0.88f, tip_t);
        coat_col += float3(0.18f, 0.105f, 0.052f) * sparkle;
        coat_col = lerp(coat_col, col_root, pilo * (1.0f - root_expose) * 0.74f);

        float coat_glossiness = lerp(0.84f, 0.34f, pilo);
        alb = coat_col + fsv_coat_sheen(strand_sig * 0.60f + tip_t * 0.40f, comb_wave * 0.58f + muscle_t * 0.42f, coat_glossiness, float3(0.24f, 0.155f, 0.095f));
        rough = clamp(lerp(0.50f, 0.29f, saturate(strand_sig * 0.56f + comb_wave * 0.44f)) + pilo * 0.18f, 0.28f, 0.72f);
    }

    // 6. Crisp fine per-strand metric height relief (mm): sleek 1.2-1.8 mm; rises with piloerection
    float h_mm = (skin_contour - 0.5f) * lerp(0.66f, 0.82f, pilo)
               + (comb_wave - 0.5f) * lerp(0.22f, 0.42f, pilo)
               + ((hair_lift - 0.5f) * lerp((ctype == 1u) ? 0.88f : 1.18f, 2.55f, pilo)
                + (strand_sig - 0.5f) * lerp(0.36f, 0.58f, pilo)) * spot_bump;

    MaterialEvalOut o = mk_zero_eval_out();
    o.height_mm = h_mm; o.albedo = alb; o.roughness = rough; o.metallic = 0.0f;
    o.ao = ao; o.cavity = cavity; o.porosity = (ctype == 1u) ? 0.58f : 0.70f;
    return mk_clamp_pbr(o);
}

MaterialEvalOut evalFurShortVelvet(float2 uv, MaterialEcoTraits eco) {
    float pilo = saturate((eco.wear - 0.12f) * 0.85f);
    MaterialEvalOut o = evalFurShortCoat(uv, float2(0.0f, 1.0f), 0u, pilo, eco.seed);
    if (eco.dust > 1e-4f) {
        o.albedo = lerp(o.albedo, float3(0.36f, 0.30f, 0.22f), saturate(eco.dust * 0.12f) * o.ao);
    }
    mk_apply_porosity(o, eco.wetness);
    return mk_clamp_pbr(o);
}

MaterialEvalOut evalFurShortVelvet(float2 uv, uint seed) {
    return evalFurShortVelvet(uv, defaultFurShortVelvetEcoTraits(seed));
}
