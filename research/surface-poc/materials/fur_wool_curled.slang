// =============================================================================
// Bob Express Material: Curled Wool Fleece (AAA Biological Relief)
// License: MIT (clean-room implementation, zero external dependencies).
// Targets: Metal MSL/AIR (macOS), Vulkan SPIR-V 1.5, D3D12 HLSL SM 6.0 (Windows).
//
// Exports:
//   - defaultFurWoolCurledEcoTraits(uint seed = 42u)
//   - fwc_charlie_sheen_fuzz(float NdotV, float roughness, float3 tint)
//   - evalFurWoolState(float2 uv, float curl_tightness, float piloerection, uint seed)
//   - evalFurWoolCurled(float2 uv, uint seed)
//   - evalFurWoolCurled(float2 uv, MaterialEcoTraits eco)
// =============================================================================
#pragma once
#include "../material_kit.slang"

MaterialEcoTraits defaultFurWoolCurledEcoTraits(uint seed = 42u) {
    MaterialEcoTraits e = mk_default_eco_traits(seed);
    e.wetness    = 0.0f;
    e.wear       = 0.20f;
    e.moss_cover = 0.0f;
    e.dust       = 0.06f;
    e.scale_m    = 0.90f;
    return e;
}

// Reusable Charlie Sheen BRDF lobe (Estevez & Kulla 2017 microcylinder grazing fuzz)
// Produces the soft luminous fuzz halo along raised wool curl rims and micro-crimp.
float3 fwc_charlie_sheen_fuzz(float NdotV, float roughness, float3 tint) {
    float nv    = clamp(mk_finite_safe(NdotV, 0.5f), 0.0f, 1.0f);
    float r     = clamp(mk_finite_safe(roughness, 0.86f), 0.10f, 1.0f);
    float invr  = 1.0f / r;
    float sin_t = sqrt(saturate(1.0f - nv * nv));
    float ndf   = (2.0f + invr) * pow(max(sin_t, 1e-4f), invr) * (1.0f / MK_TAU);
    float vis   = 1.0f / (1.0f + 2.35f * nv);
    return max(mk_finite_safe3(tint, float3(0.0f)), float3(0.0f)) * saturate(ndf * vis);
}

struct FwcCurlLayerOut {
    float height;    // [0, 1] overlapping curled wool lock elevation
    float tip_t;     // [0, 1] root-to-tip longitudinal parameter along curved lock
    float fiber;     // [0, 1] fine crimped sub-fiber filament signal
    float rim;       // [0, 1] raised curl rim mask for Charlie sheen fuzz halo
    float lanolin;   // [0, 1] per-lock natural cream-vs-lanolin-dusty variation
    float root_ao;   // [0, 1] deep soft occlusion between tucked curl bases
    float coverage;  // [0, 1] dense soft lock coverage mask
};

// Evaluates one dense multidirectional layer of swirling, strongly-curled wool locks.
// Each lock is centered at its midpoint inside the cell so long overlapping J/C-hook
// curls fit cleanly in the 3x3 periodic neighborhood in all 360 degrees (ZERO straight
// parallel hair lines, ZERO seam clipping, ZERO sharp decal cutoffs).
static FwcCurlLayerOut fwc_eval_curl_layer(
    float2 uv_w, int2 period, float lock_len, float lock_wid, float curve_amp,
    float crimp_freq, float strand_freq, float swirl_ang, float phase_jit,
    float micro_wool, float curl_tight, uint seed
) {
    int2 per = max(period, int2(2, 2));
    float2 fper = float2(per);
    float2 q = frac(uv_w) * fper;
    int2 base = clamp(int2(floor(q)), int2(0, 0), per - int2(1, 1));
    float2 f = q - float2(base);

    float w_sum    = 0.0f;
    float h_sum    = 0.0f;
    float tip_sum  = 0.0f;
    float fib_sum  = 0.0f;
    float rim_sum  = 0.0f;
    float lan_sum  = 0.0f;
    float cov_acc  = 0.0f;
    float max_h    = 0.0f;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = mk_wrap_step1_i2(base + int2(dx, dy), per);

            float2 rnd  = mk_hash22(cell, seed + 17u);
            float  r_a  = mk_hash21(cell, seed + 53u);
            float  r_l  = mk_hash21(cell, seed + 89u);
            float  r_c  = mk_hash21(cell, seed + 131u);
            float  r_m  = mk_hash21(cell, seed + 197u);

            // Staggered organic lock midpoints eliminate lattice periodicity
            float2 mid_pt = float2(float(dx), float(dy))
                          + lerp(float2(0.14f, 0.14f), float2(0.86f, 0.86f), rnd);

            float2 diff = f - mid_pt;
            // Fast conservative bounding disk reject (outside max possible reach)
            if (dot(diff, diff) > 1.35f) continue;

            // Local vortex swirl direction + strong per-lock multidirectional splay
            float ang = swirl_ang + (r_a - 0.5f) * 2.55f + (phase_jit - 0.5f) * 0.85f;
            float2 loc = mk_rot2(diff, ang);

            float len_i = min(lock_len * lerp(0.76f, 1.24f, r_l), 1.48f);
            float wid_i = min(lock_wid * lerp(0.78f, 1.22f, r_m), 0.72f);

            // Longitudinal parameter t in [0, 1] from tucked root to curled wispy tip
            float t = (loc.y / max(len_i, 0.20f)) + 0.5f;
            if (t <= 0.0f || t >= 1.0f) continue;

            // Strong C/J-hook curl curvature + fine sinusoidal wool crimp along spine
            float chir = (r_c >= 0.5f) ? 1.0f : -1.0f;
            float u_arc = t - 0.42f;
            float curl_k = curve_amp * lerp(0.62f, 1.38f, curl_tight) * lerp(0.72f, 1.28f, r_c);
            float bend = chir * curl_k * wid_i * (u_arc * u_arc * 1.35f + 0.48f * t * t);
            float c_freq = crimp_freq * lerp(0.78f, 1.28f, r_a) * lerp(0.80f, 1.26f, curl_tight);
            float crimp = sin((t * c_freq + r_m * 7.3f + phase_jit * 1.6f) * MK_TAU) * (wid_i * 0.13f);
            float lx = loc.x - bend - crimp;

            // Plush rounded wool lock profile tapering smoothly to a wispy curled tip
            float taper = pow(max(1.0f - t, 1e-4f), 0.54f) * smoothstep(0.0f, 0.24f, t);
            float w_prof = wid_i * (0.20f + 0.80f * taper);
            float side = abs(lx) / max(w_prof, 0.045f);
            if (side > 1.26f) continue;

            // Dense fine crimped sub-fibers curling along the lock spine
            float sf = strand_freq * lerp(0.76f, 1.32f, r_a);
            float conv_u = (lx / max(wid_i, 0.14f)) * sf * (1.0f + 0.34f * t);
            float ph = r_m * 13.7f + phase_jit * 3.6f + micro_wool * 0.65f;
            float f1 = 0.5f + 0.5f * sin((conv_u + crimp * 2.2f + ph) * MK_TAU);
            float f2 = 0.5f + 0.5f * sin((conv_u * 1.83f - t * c_freq * 0.78f + r_c * 9.1f) * MK_TAU);
            float fib_raw = saturate(f1 * 0.52f + f2 * 0.48f);
            float fib_sig = saturate(fib_raw * 0.60f + micro_wool * 0.40f);

            // Feathered wispy wool edges & individually curling hair tips (soft flanks prevent sharp shadow trenches)
            float tip_wisp = (fib_sig - 0.5f) * 0.40f;
            float lat_wisp = (fib_sig - 0.5f) * lerp(0.28f, 0.68f, t);
            float lat_mask  = 1.0f - smoothstep(0.10f, 1.18f, side + lat_wisp * 0.58f);
            float root_mask = smoothstep(0.02f, 0.28f, t);
            float tip_mask  = 1.0f - smoothstep(0.48f + tip_wisp * 0.55f, 0.98f, t);
            float cov = saturate(lat_mask * root_mask * tip_mask);
            if (cov <= 1e-4f) continue;

            // Plush 3D lock volume + gentle fine-fiber micro-ridges (soft wool, never rock)
            float crown = sqrt(saturate(1.0f - min(side * side * 0.84f, 1.0f)));
            float lift  = smoothstep(0.0f, 0.42f, t) * (1.0f - 0.16f * smoothstep(0.76f, 1.0f, t));
            float local_h = cov * saturate(0.24f + 0.46f * lift + 0.20f * crown + (fib_sig - 0.5f) * 0.18f);

            // Fluffy curl rim mask for Charlie Sheen Fuzz halo on flanks & curled tips
            float local_rim = saturate((1.0f - crown * 0.50f) * smoothstep(0.18f, 0.78f, local_h) * (0.48f + 0.52f * fib_sig));

            // Soft organic imbrication priority (smooth exponent avoids cliff steps)
            float order_z = local_h * 1.10f + t * 0.34f + (r_l - 0.5f) * 0.30f;
            float w = cov * exp2(clamp(order_z * 3.1f, -8.0f, 8.0f));

            w_sum   += w;
            h_sum   += w * local_h;
            tip_sum += w * t;
            fib_sum += w * fib_sig;
            rim_sum += w * local_rim;
            lan_sum += w * saturate(r_m * 0.68f + r_a * 0.32f);
            cov_acc += cov;
            max_h    = max(max_h, local_h);
        }
    }

    float inv_w = (w_sum > 1e-5f) ? rcp(w_sum) : 0.0f;
    float cov_out = saturate(1.0f - exp2(-cov_acc * 1.55f));
    float cov_sm  = smoothstep(0.0f, 0.32f, cov_out);

    FwcCurlLayerOut o;
    o.coverage = cov_out;
    o.height   = (w_sum > 1e-5f) ? saturate(lerp(h_sum * inv_w, max_h, 0.32f)) * cov_out : 0.0f;
    // Coverage-weighted outputs eliminate all hard silhouette decal edges!
    o.tip_t    = (w_sum > 1e-5f) ? saturate(tip_sum * inv_w) * cov_sm : 0.0f;
    o.fiber    = (w_sum > 1e-5f) ? lerp(micro_wool, saturate(fib_sum * inv_w), cov_sm) : micro_wool;
    o.rim      = (w_sum > 1e-5f) ? saturate(rim_sum * inv_w) * cov_sm : 0.0f;
    o.lanolin  = (w_sum > 1e-5f) ? lerp(0.5f, saturate(lan_sum * inv_w), cov_sm) : 0.5f;

    float tip_ao = lerp(0.24f, 1.0f, smoothstep(0.04f, 0.60f, o.tip_t * 0.52f + o.height * 0.48f));
    o.root_ao = saturate(lerp(0.20f, tip_ao * (0.56f + 0.44f * o.height), cov_out));
    return o;
}

// Core curled/crimped wool fleece evaluator with curl tightness & piloerection loft.
MaterialEvalOut evalFurWoolState(float2 uv, float curl_tightness, float piloerection, uint seed) {
    float ct = clamp(mk_finite_safe(curl_tightness, 0.62f), 0.0f, 1.0f);
    float pe = clamp(mk_finite_safe(piloerection, 0.50f), 0.0f, 1.0f);

    // 1. Multidirectional organic swirl warps + continuous vortex flow field (ZERO straight axis)
    float2 w_macro = mk_domain_warp_tile(uv, int2(2, 3), 0.092f, seed + 11u);
    float2 w_meso  = mk_domain_warp_tile(w_macro, int2(5, 7), 0.062f, seed + 29u);
    float  macro_pillow = mk_fbm_tile(w_macro, int2(2, 2), 4, 0.60f, seed + 41u);
    float  fleece_var   = mk_fbm_tile(w_macro, int2(3, 4), 4, 0.58f, seed + 67u);
    float  phase_jit    = mk_fbm_tile(w_meso, int2(7, 5), 3, 0.55f, seed + 83u);
    float  swirl_0      = mk_fbm_tile(w_macro, int2(3, 3), 2, 0.55f, seed + 97u) * MK_TAU * 1.65f;
    float  swirl_1      = mk_fbm_tile(w_meso, int2(5, 4), 2, 0.55f, seed + 149u) * MK_TAU * 1.85f;

    // 2. Dense swirling micro-wool underbed (strongly curl-warped fine hairs, ZERO FFT grid peaks)
    float2 uv_sw1 = mk_domain_warp_tile(w_meso, int2(7, 9), 0.068f, seed + 389u);
    float2 uv_sw2 = mk_domain_warp_tile(uv_sw1 + float2(0.29f, 0.61f), int2(15, 17), 0.026f, seed + 419u);
    float2 uv_s1  = float2(uv_sw2.x + 0.50f * uv_sw2.y, uv_sw2.y); // even period.x => exact periodic
    float2 uv_s2  = float2(uv_sw2.x, uv_sw2.y + 0.50f * uv_sw2.x); // even period.y => exact periodic
    float fib_a   = mk_ridged_tile(uv_s1, int2(174, 83), 2, 0.55f, seed + 443u);
    float fib_b   = mk_ridged_tile(uv_s2, int2(89, 178), 2, 0.55f, seed + 479u);
    float fib_hi  = mk_vnoise_tile(uv_sw2 + float2(0.17f, 0.43f), int2(277, 293), seed + 521u);
    float fib_uf  = mk_vnoise_tile(uv_sw2 + float2(0.43f, 0.19f), int2(461, 479), seed + 563u);
    float micro_wool = saturate(max(fib_a, fib_b * 0.94f) * 0.46f + fib_hi * 0.28f + fib_uf * 0.26f);

    // 3. Three overlapping coprime-period layers of dense plump swirling curly wool locks
    FwcCurlLayerOut L0 = fwc_eval_curl_layer(
        w_macro, int2(11, 13), 1.44f, 0.82f, 1.10f, 2.6f, 9.5f, swirl_0, phase_jit, micro_wool, ct, seed + 101u
    );
    FwcCurlLayerOut L1 = fwc_eval_curl_layer(
        w_meso + float2(0.31f, 0.47f), int2(19, 23), 1.42f, 0.76f, 1.26f, 3.0f, 11.0f, swirl_1, phase_jit, micro_wool, ct, seed + 211u
    );
    FwcCurlLayerOut L2 = fwc_eval_curl_layer(
        w_meso + float2(0.63f, 0.19f), int2(31, 37), 1.38f, 0.70f, 1.40f, 3.4f, 12.5f, swirl_1 + 1.15f, phase_jit, micro_wool, ct, seed + 307u
    );

    // Hierarchical plush wool compositing over dense tangled underwool bed
    float w0 = L0.coverage;
    float w1 = smoothstep(0.06f, 0.70f, L1.height * 0.84f + L1.coverage * 0.26f);
    float w2 = smoothstep(0.12f, 0.76f, L2.height * 0.84f + L2.coverage * 0.24f);

    float bed_h   = 0.14f + 0.14f * micro_wool;
    float h_locks = lerp(bed_h, max(bed_h, L0.height * 0.78f), w0);
    h_locks       = lerp(h_locks, max(h_locks * 0.85f, L1.height * 0.96f), w1 * 0.84f);
    h_locks       = lerp(h_locks, max(h_locks * 0.87f, L2.height * 1.08f), w2 * 0.76f);

    float lock_cov = saturate(max(w0 * 0.84f, max(w1, w2)));
    float tip_eff  = lerp(lerp(L0.tip_t, L1.tip_t, w1), L2.tip_t, w2 * 0.72f);
    float fib_eff  = lerp(lerp(L0.fiber, L1.fiber, w1), L2.fiber, w2 * 0.68f);
    float rim_eff  = max(L0.rim * 0.66f, max(L1.rim * 0.90f, L2.rim));
    float lan_eff  = lerp(lerp(L0.lanolin, L1.lanolin, w1), L2.lanolin, w2 * 0.56f);
    float wool_sig = saturate(lerp(micro_wool, fib_eff, lock_cov) * 0.70f + micro_wool * 0.30f);

    // 4. Metric height relief: broadband 8-20 mm plush loft (macro curl pillows + gentle lock
    //    slopes prevent mud-crack shadow trenches while broadband micro-wool keeps FFT flat)
    float loft_scale = lerp(0.74f, 1.26f, pe);
    float h_mm = (macro_pillow - 0.5f) * 1.2f * loft_scale
               + (L0.height - 0.45f) * 2.2f * loft_scale
               + (L1.height - 0.45f) * 3.6f * loft_scale
               + (h_locks - 0.48f) * 6.8f * loft_scale
               + (wool_sig - 0.5f) * 2.95f * (0.55f + 0.45f * h_locks);

    // 5. Deep soft volumetric Root AO between curls with rich fibrous crevice detail
    float ao_l = lerp(L0.root_ao, L1.root_ao, w1 * 0.76f);
    ao_l       = lerp(ao_l, L2.root_ao, w2 * 0.64f);
    float root_ao = saturate(lerp(0.18f, saturate(ao_l * 1.44f), lock_cov)
                  * (0.88f + 0.12f * macro_pillow) * (0.72f + 0.28f * wool_sig));
    root_ao = clamp(root_ao, 0.18f, 1.0f);
    float cavity = saturate(1.0f - smoothstep(0.10f, 0.80f, h_locks * 0.72f + tip_eff * 0.28f));

    // 6. Luminous warm cream/ivory lanolin wool palette with deep volumetric curl pockets
    float3 col_deep    = float3(0.135f, 0.108f, 0.086f); // deep warm taupe-umber underwool recess
    float3 col_lanolin = float3(0.505f, 0.445f, 0.385f); // warm oat/lanolin mid-lock body
    float3 col_grease  = float3(0.425f, 0.362f, 0.298f); // subtle dusty/greasy lower-lock tips
    float3 col_cream   = float3(0.775f, 0.730f, 0.678f); // natural warm cream wool curls
    float3 col_ivory   = float3(0.950f, 0.930f, 0.900f); // luminous ivory-cream fluffy tips

    // Rich fibrous shadow texture inside deep pockets adds volumetric depth
    float3 deep_tex = col_deep * lerp(0.74f, 1.38f, saturate(micro_wool * 0.76f + fleece_var * 0.24f));

    float elev_t = saturate(h_locks * 0.64f + tip_eff * 0.36f);
    float3 body_col = lerp(deep_tex, col_lanolin, smoothstep(0.03f, 0.38f, elev_t));
    body_col = lerp(body_col, col_cream, smoothstep(0.30f, 0.72f, elev_t));

    // Subtle dusty/greasy lanolin tint on lower-lock tips (low height, high tip_t)
    float lower_tip = smoothstep(0.42f, 0.88f, tip_eff) * (1.0f - smoothstep(0.28f, 0.66f, h_locks))
                    * smoothstep(0.28f, 0.78f, lan_eff);
    body_col = lerp(body_col, col_grease, lower_tip * 0.30f);

    // Bright fluffy ivory crests & crisp individual curled wool wisps (positive luma skewness)
    float ivory_w = smoothstep(0.32f, 0.80f, elev_t) * (0.32f + 0.68f * wool_sig)
                  * lerp(0.74f, 1.0f, fleece_var);
    body_col = lerp(body_col, col_ivory, ivory_w * 0.88f);

    // Gentle natural warm fleece variation + crisp fluffy fiber micro-contrast
    body_col *= lerp(float3(0.93f, 0.91f, 0.89f), float3(1.05f, 1.04f, 1.02f), fleece_var * 0.55f + lan_eff * 0.45f);
    body_col *= lerp(0.72f, 1.32f, wool_sig);

    // Individual bright wispy ivory wool fiber glints along raised curled crests
    float wisp_glint = smoothstep(0.44f, 0.80f, wool_sig) * smoothstep(0.18f, 0.70f, elev_t) * lock_cov;
    body_col += float3(0.32f, 0.312f, 0.298f) * wisp_glint + float3(0.06f, 0.058f, 0.054f) * (wool_sig * wool_sig);

    // Soft Charlie Sheen Fuzz halo on curl rims & raised crimped tips
    float rim_nv = saturate(1.0f - (rim_eff * 0.72f + h_locks * 0.22f));
    float3 fuzz = fwc_charlie_sheen_fuzz(rim_nv, 0.86f, float3(0.27f, 0.26f, 0.245f))
                * smoothstep(0.16f, 0.74f, elev_t) * lock_cov;
    float3 alb = body_col + fuzz;

    // 7. High diffuse wool roughness strictly in [0.78, 0.94]
    float rough = lerp(0.94f, 0.80f, saturate(lock_cov * (h_locks * 0.48f + wool_sig * 0.34f + rim_eff * 0.18f)));
    rough = clamp(rough + (1.0f - root_ao) * 0.03f, 0.78f, 0.94f);

    MaterialEvalOut o = mk_zero_eval_out();
    o.height_mm = h_mm;
    o.albedo    = alb;
    o.roughness = rough;
    o.metallic  = 0.0f;
    o.ao        = root_ao;
    o.cavity    = cavity;
    o.porosity  = 0.88f;
    return mk_clamp_pbr(o);
}

MaterialEvalOut evalFurWoolCurled(float2 uv, MaterialEcoTraits eco) {
    float ct = clamp(0.62f + (eco.wear - 0.20f) * 0.25f, 0.25f, 0.95f);
    float pe = clamp(0.50f - (eco.wear - 0.20f) * 0.20f, 0.20f, 0.85f);
    MaterialEvalOut o = evalFurWoolState(uv, ct, pe, eco.seed);
    if (eco.dust > 1e-4f) {
        float dust_w = saturate(eco.dust * 0.18f) * (0.45f + 0.55f * (1.0f - o.ao));
        o.albedo = lerp(o.albedo, float3(0.42f, 0.37f, 0.31f), dust_w);
    }
    mk_apply_porosity(o, eco.wetness);
    if (eco.wetness <= 1e-4f) {
        o.roughness = clamp(o.roughness, 0.78f, 0.94f);
    }
    return mk_clamp_pbr(o);
}

MaterialEvalOut evalFurWoolCurled(float2 uv, uint seed) {
    return evalFurWoolCurled(uv, defaultFurWoolCurledEcoTraits(seed));
}
