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
    float spec_band  = pow(max(a, 1e-4f), lerp(3.2f, 9.5f, g)) * (0.35f + 0.65f * g);
    float velvet_rim = pow(max(w, 1e-4f), 2.0f) * lerp(0.44f, 0.22f, g);
    return max(tint, float3(0.0f)) * saturate(spec_band * 0.68f + velvet_rim * 0.34f);
}

struct FsvMicroVelvetOut {
    float  height;   // [0, 1] continuous dense short-hair elevation (zero coarse gaps)
    float  tip_t;    // [0, 1] root-to-tip coordinate along each short hair
    float  strand;   // [0, 1] crisp individual hair-shaft filament signal
    float2 root_off; // continuous small offset toward follicle root (never wrapped)
};

// Ultra-dense overlapping short-hair micro-tuft carpet (5-18 mm sleek hairs).
static FsvMicroVelvetOut fsv_velvet_layer(
    float2 uv_flow, int2 period, float splay_rad, float curve_amp, float pilo, float micro_n, uint seed
) {
    int2 per = max(period, int2(4, 4));
    float2 fper = float2(per), inv_per = rcp(fper);
    float2 q = frac(uv_flow) * fper;
    int2 base = clamp(int2(floor(q)), int2(0, 0), per - int2(1, 1));
    float2 f = q - float2(base);

    float w_sum = 0.0f, h_sum = 0.0f, tip_sum = 0.0f, str_sum = 0.0f, max_h = 0.0f;
    float2 root_off_sum = float2(0.0f, 0.0f);

    for (int dy = -2; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = mk_wrap_i2(base + int2(dx, dy), per);
            float2 rnd = mk_hash22(cell, seed + 17u);
            float r_a = mk_hash21(cell, seed + 53u), r_l = mk_hash21(cell, seed + 89u), r_s = mk_hash21(cell, seed + 131u);

            float stag = ((cell.y & 1) != 0) ? 0.48f : 0.0f;
            float2 root_pt = float2(float(dx) + stag, float(dy)) + lerp(float2(0.06f), float2(0.94f), rnd);
            float2 diff = f - root_pt;
            float2 loc = mk_rot2(diff, (r_a - 0.5f) * 2.0f * splay_rad);

            float len_i = lerp(1.12f, 1.50f, r_l), wid_i = lerp(0.74f, 1.10f, r_s);
            float t = loc.y / len_i;
            if (t < -0.08f || t > 1.06f) continue;

            float t_cl = saturate(t);
            float bend = (r_s - 0.5f) * 2.0f * curve_amp * wid_i;
            float lx = loc.x - bend * t_cl * (0.35f + 0.65f * t_cl);

            float w_prof = wid_i * (0.24f + 0.76f * pow(max(1.0f - t_cl * 0.86f, 1e-4f), 0.58f));
            float side = abs(lx) / max(w_prof, 0.07f);
            if (side > 1.24f) continue;

            float sf = lerp(3.0f, 5.2f, r_a);
            float s1 = 0.5f + 0.5f * sin((lx * sf + r_s * 17.3f + micro_n * 3.8f) * MK_TAU);
            float strand = saturate(micro_n * 0.64f + s1 * 0.36f);

            float lat_m  = 1.0f - smoothstep(0.32f, 1.14f, side + (strand - 0.5f) * 0.28f);
            float root_m = smoothstep(-0.06f, 0.20f, t);
            float tip_m  = 1.0f - smoothstep(0.56f + (strand - 0.5f) * 0.34f, 1.05f, t);
            float cov = saturate(lat_m * root_m * tip_m);
            if (cov <= 1e-4f) continue;

            float crown = sqrt(saturate(1.0f - min(side * side * 0.78f, 1.0f)));
            float lift  = smoothstep(0.0f, 0.52f, t_cl) * lerp(0.55f, 1.0f, pilo);
            float loc_h = saturate(0.26f + 0.36f * lift + 0.20f * crown + (strand - 0.5f) * 0.32f);

            float z_pri = -float(dy) * 0.34f + loc_h * 0.90f + (r_l - 0.5f) * 0.26f;
            float w = cov * exp2(clamp(z_pri * 5.0f, -9.0f, 9.0f));
            w_sum += w; h_sum += w * loc_h; tip_sum += w * t_cl; str_sum += w * strand;
            root_off_sum += w * (-diff * inv_per);
            max_h = max(max_h, loc_h);
        }
    }

    float inv_w = (w_sum > 1e-5f) ? rcp(w_sum) : 0.0f;
    FsvMicroVelvetOut o;
    o.height   = (w_sum > 1e-5f) ? saturate(lerp(h_sum * inv_w, max_h, 0.32f)) : (0.35f + 0.25f * micro_n);
    o.tip_t    = (w_sum > 1e-5f) ? saturate(tip_sum * inv_w) : 0.5f;
    o.strand   = (w_sum > 1e-5f) ? saturate(str_sum * inv_w) : micro_n;
    o.root_off = (w_sum > 1e-5f) ? (root_off_sum * inv_w) : float2(0.0f, 0.0f);
    return o;
}

struct FsvRosetteOut {
    float spot_mask;   // [0, 1] soft-feathered dark melanin rosette/spot mask
    float core_mask;   // [0, 1] warm tawny-amber interior inside broken rosette rings
    float var_id;      // [0, 1] per-rosette organic shade variation
};

// Organic tileable leopard/jaguar rosette & spot melanin field (soft furry edges, zero slop).
static FsvRosetteOut fsv_rosette_layer(
    float2 uv_pat, int2 period, float fill_scale, float hair_fuzz, uint seed
) {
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

            float stag = ((cell.y & 1) != 0) ? 0.44f : 0.0f;
            float2 ctr = float2(float(dx) + stag, float(dy)) + lerp(float2(0.06f), float2(0.94f), rnd);
            float2 loc = mk_rot2(f - ctr, (r_a - 0.5f) * 1.25f);
            loc.x *= lerp(0.80f, 1.32f, r_s);
            loc.y *= rcp(max(lerp(0.84f, 1.28f, r_g), 0.25f));

            float r = length(loc), phi = atan2(loc.y, loc.x);
            float lobe = 1.0f + 0.14f * sin(phi * 2.0f + r_a * MK_TAU) + 0.09f * cos(phi * 3.0f - r_g * MK_TAU);
            float rad = lerp(0.32f, 0.48f, r_s) * fill_scale * lobe;
            float rn = r / max(rad, 0.08f);
            if (rn > 1.48f) continue;

            // ~54% plump broken C/ring rosettes with tawny core, ~46% plump soft solid spots
            float is_rosette = step(0.46f, r_t);
            float rn_f = rn + (hair_fuzz - 0.5f) * 0.34f;
            float outer_m = 1.0f - smoothstep(0.48f, 1.22f, rn_f);
            float inner_hole = 1.0f - smoothstep(0.16f, 0.54f, rn_f);

            float arc_freq = (r_g > 0.52f) ? 2.0f : 1.0f;
            float arc_wave = 0.5f + 0.5f * cos(phi * arc_freq + r_a * MK_TAU);
            float ring_break = smoothstep(0.04f, 0.44f, arc_wave + 0.32f * (1.0f - rn));
            float ring_m = saturate((outer_m - inner_hole * 0.84f) * ring_break);
            float solid_m = 1.0f - smoothstep(0.34f, 1.08f, rn_f * 1.08f);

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
    float2 uv_flow = float2(dot(uv, perp), dot(uv, dir));

    // 2. Gentle organic sweeping pelt / muscular whorl flow field (exact-periodic)
    float warp_amp = (ctype == 1u) ? 0.068f : 0.084f;
    float2 uv_macro = mk_domain_warp_tile(uv_flow, int2(2, 2), warp_amp, seed + 11u);
    float3 swirl_g = mk_vnoise_tile_grad(uv_macro, int2(3, 3), seed + 31u);
    float2 uv_coat = frac(uv_macro + float2(swirl_g.z, -swirl_g.y) * ((ctype == 1u) ? 0.015f : 0.012f));

    float skin_contour = mk_fbm_tile(uv_macro, int2(3, 2), 3, 0.55f, seed + 47u);
    float coat_mottle  = mk_fbm_tile(uv_macro, int2(4, 3), 3, 0.56f, seed + 71u);
    float micro_patch  = mk_fbm_tile(uv_coat, int2(17, 13), 3, 0.55f, seed + 89u);

    // 3. Crisp broadband criss-crossing short-hair bed + 3 overlapping prime-period velvet layers
    float2 uv_bed = mk_domain_warp_tile(uv_coat, int2(13, 11), lerp(0.026f, 0.044f, pilo), seed + 101u);
    float2 uv_sL = float2(uv_bed.x + 0.50f * uv_bed.y, uv_bed.y);
    float2 uv_sR = float2(uv_bed.x - 0.50f * uv_bed.y, uv_bed.y);
    float bed_l = mk_ridged_tile(uv_sL, int2(236, 137), 2, 0.56f, seed + 151u);
    float bed_r = mk_ridged_tile(uv_sR, int2(292, 173), 2, 0.56f, seed + 193u);
    float h_fine  = mk_vnoise_tile(uv_bed + float2(0.17f, 0.31f), int2(487, 293), seed + 271u);
    float h_grain = mk_vnoise_tile(uv_bed + float2(0.43f, 0.19f), int2(797, 491), seed + 293u);
    float micro_n = saturate(max(bed_l, bed_r * 0.94f) * 0.42f + h_fine * 0.30f + h_grain * 0.28f);

    float splay_a = lerp((ctype == 1u) ? 0.18f : 0.42f, 0.64f, pilo);
    float curv_a  = (ctype == 1u) ? 0.22f : 0.46f;
    int2 p0 = (ctype == 1u) ? int2(43, 31) : int2(29, 23);
    int2 p1 = (ctype == 1u) ? int2(67, 53) : int2(47, 37);
    int2 p2 = (ctype == 1u) ? int2(97, 79) : int2(73, 59);
    FsvMicroVelvetOut V0 = fsv_velvet_layer(uv_coat, p0, splay_a, curv_a, pilo, micro_n, seed + 311u);
    FsvMicroVelvetOut V1 = fsv_velvet_layer(uv_coat + float2(0.31f, 0.57f), p1, splay_a * 1.10f, curv_a * 1.10f, pilo, micro_n, seed + 409u);
    FsvMicroVelvetOut V2 = fsv_velvet_layer(uv_coat + float2(0.67f, 0.19f), p2, splay_a * 1.18f, curv_a * 1.15f, pilo, micro_n, seed + 521u);

    float h_velvet = saturate(V0.height * 0.36f + V1.height * 0.36f + V2.height * 0.28f);
    float tip_eff  = saturate(V0.tip_t * 0.34f + V1.tip_t * 0.36f + V2.tip_t * 0.30f);
    float hair_sig = saturate((V0.strand * 0.34f + V1.strand * 0.34f + V2.strand * 0.32f) * 0.56f + micro_n * 0.44f);

    float comb_wave = mk_fbm_tile(uv_coat, int2(11, 5), 2, 0.52f, seed + 461u);
    float bristle_n = mk_ridged_tile(uv_bed + float2(0.37f, 0.19f), int2(148, 83), 2, 0.56f, seed + 499u);
    float hair_lift = lerp(h_velvet, saturate(h_velvet * 0.56f + bristle_n * 0.44f), pilo);

    // 4. Micro AO & Cavity: continuous high AO when sleek; piloerection reveals deeper dark roots
    float ao_floor = lerp((ctype == 1u) ? 0.78f : 0.72f, 0.34f, pilo);
    float root_expose = smoothstep(0.08f, 0.84f, hair_lift * 0.58f + tip_eff * 0.42f);
    float ao = clamp(lerp(ao_floor, 1.0f, root_expose) * (0.86f + 0.14f * skin_contour), 0.30f, 1.0f);
    float cavity = saturate((1.0f - root_expose) * lerp(0.28f, 0.84f, pilo));

    // 5. Coat Coloration, Soft Furry Spot Relief & Anisotropic Sheen
    float spot_bump_scale = 1.0f;
    float3 alb = float3(0.30f, 0.20f, 0.10f);
    float rough = 0.55f;

    if (ctype == 0u) {
        // --- MODE 0: Feline Short Velvet (Leopard / Jaguar / Cat / Puma) ---
        float2 root_shift = (V0.root_off * 0.35f + V1.root_off * 0.35f + V2.root_off * 0.30f) * 0.42f;
        float2 uv_pat = frac(uv_coat + root_shift + float2((h_fine - 0.5f) * 0.004f, (hair_sig - 0.5f) * 0.006f));
        float hair_fuzz = saturate(hair_sig * 0.56f + h_grain * 0.44f);

        // Single cohesive plump rosette layer (zero thin filler-crack slop)
        FsvRosetteOut R0 = fsv_rosette_layer(uv_pat, int2(13, 11), 1.18f, hair_fuzz, seed + 613u);
        float spot_mask = smoothstep(0.06f, 0.90f, R0.spot_mask + (hair_fuzz - 0.5f) * 0.26f);
        float core_mask = saturate(R0.core_mask * (1.0f - spot_mask * 0.86f));
        // Soften bump inside dark spots so they read as plush velvet, not crinkled leather
        spot_bump_scale = lerp(1.0f, 0.58f, spot_mask);

        float3 col_under = float3(0.11f, 0.058f, 0.016f), col_ochre = float3(0.42f, 0.245f, 0.072f);
        float3 col_cream = float3(0.86f, 0.68f, 0.36f),   col_tawny = float3(0.24f, 0.122f, 0.032f);
        float3 col_spot  = float3(0.015f, 0.010f, 0.007f), col_root = float3(0.044f, 0.024f, 0.010f);

        float flank_t = smoothstep(0.14f, 0.86f, coat_mottle * 0.58f + skin_contour * 0.42f);
        float shaft_t = saturate(tip_eff * 0.55f + hair_sig * 0.45f);
        float3 base_fur = lerp(col_under, col_ochre, smoothstep(0.08f, 0.50f, shaft_t));
        base_fur = lerp(base_fur, col_cream, smoothstep(0.42f, 0.90f, shaft_t) * lerp(0.42f, 1.0f, flank_t));
        base_fur = lerp(base_fur, col_tawny * lerp(0.70f, 1.28f, shaft_t), core_mask * lerp(0.55f, 0.86f, R0.var_id));

        base_fur *= lerp(0.66f, 1.34f, saturate(hair_sig * 0.68f + micro_patch * 0.32f));
        base_fur += float3(0.18f, 0.14f, 0.072f) * smoothstep(0.64f, 0.94f, h_grain) * smoothstep(0.32f, 0.84f, tip_eff);

        // Plush deep velvety espresso-black spots with warm dark-umber hair fringe
        float3 spot_fur = col_spot * lerp(0.70f, 1.30f, hair_sig)
                        + float3(0.014f, 0.009f, 0.004f) * smoothstep(0.72f, 0.96f, h_grain) * tip_eff;

        float3 coat_col = lerp(base_fur, spot_fur, spot_mask);
        coat_col = lerp(coat_col, col_root * lerp(1.0f, 0.35f, spot_mask), pilo * (1.0f - root_expose) * 0.72f);

        float3 velvet_tint = lerp(float3(0.15f, 0.118f, 0.062f), float3(0.006f, 0.004f, 0.003f), spot_mask);
        alb = coat_col + fsv_coat_sheen(hair_sig * 0.62f + tip_eff * 0.38f, comb_wave, 0.28f * (1.0f - pilo * 0.5f), velvet_tint);

        ao = clamp(ao * lerp(1.0f, 0.90f, spot_mask), 0.30f, 1.0f);
        rough = clamp(lerp(0.66f, 0.46f, saturate(hair_sig * 0.52f + tip_eff * 0.28f + comb_wave * 0.20f)) + spot_mask * 0.22f + pilo * 0.10f, 0.44f, 0.90f);
    } else {
        // --- MODE 1: Equine / Cervid Glossy Short Coat (Horse / Deer) ---
        float3 col_root = float3(0.048f, 0.020f, 0.010f), col_bay = float3(0.165f, 0.072f, 0.032f), col_sun = float3(0.340f, 0.160f, 0.072f);
        float muscle_t = smoothstep(0.18f, 0.82f, skin_contour * 0.55f + coat_mottle * 0.45f);
        float shaft_t = saturate(tip_eff * 0.50f + hair_sig * 0.50f);
        float3 coat_col = lerp(col_bay, col_sun, saturate(muscle_t * 0.62f + shaft_t * 0.38f)) * lerp(0.72f, 1.32f, hair_sig);
        coat_col += float3(0.11f, 0.062f, 0.030f) * smoothstep(0.65f, 0.94f, h_grain) * tip_eff;
        coat_col = lerp(coat_col, col_root, pilo * (1.0f - root_expose) * 0.74f);

        float coat_glossiness = lerp(0.84f, 0.34f, pilo);
        alb = coat_col + fsv_coat_sheen(hair_sig * 0.55f + tip_eff * 0.45f, comb_wave * 0.58f + muscle_t * 0.42f, coat_glossiness, float3(0.24f, 0.155f, 0.095f));
        rough = clamp(lerp(0.50f, 0.30f, saturate(hair_sig * 0.52f + comb_wave * 0.48f)) + pilo * 0.18f, 0.28f, 0.72f);
    }

    // 6. Metric height relief (mm): sleek 1.0-1.9 mm velvety relief; rises with piloerection
    float h_mm = (skin_contour - 0.5f) * lerp(0.56f, 0.72f, pilo)
               + (comb_wave - 0.5f) * lerp(0.22f, 0.46f, pilo)
               + ((hair_lift - 0.5f) * lerp((ctype == 1u) ? 0.96f : 1.52f, 2.75f, pilo)
                + (hair_sig - 0.5f) * lerp(0.48f, 0.72f, pilo)) * spot_bump_scale;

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
