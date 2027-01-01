// =============================================================================
// Bob Express Material: Layered Directional Mammal Fur (AAA Biological Relief)
// License: MIT (clean-room implementation, zero external dependencies).
// Targets: Metal MSL/AIR (macOS), Vulkan SPIR-V 1.5, D3D12 HLSL SM 6.0 (Windows).
//
// Exports:
//   - defaultFurLayeredEcoTraits(uint seed = 42u)
//   - fl_fur_anisotropic_sheen(float NdotV, float TdotH, float roughness, float3 tint)
//   - evalFurLayeredFlow(float2 uv, float2 flow_dir, float clump_scale, uint seed)
//   - evalFurLayered(float2 uv, uint seed)
//   - evalFurLayered(float2 uv, MaterialEcoTraits eco)
// =============================================================================
#pragma once
#include "../material_kit.slang"

MaterialEcoTraits defaultFurLayeredEcoTraits(uint seed = 42u) {
    MaterialEcoTraits e = mk_default_eco_traits(seed);
    e.wetness    = 0.0f;
    e.wear       = 0.20f;
    e.moss_cover = 0.0f;
    e.dust       = 0.06f;
    e.scale_m    = 0.90f;
    return e;
}

// Reusable anisotropic dual-lobe Marschner / Kajiya-Kay hair sheen helper.
// Combines shifted primary cuticle reflection (R) and broader warm internal
// scatter (TRT) along hair tangent T, modulated by grazing Fresnel response.
float3 fl_fur_anisotropic_sheen(float NdotV, float TdotH, float roughness, float3 tint) {
    float nv = clamp(mk_finite_safe(NdotV, 0.5f), 0.0f, 1.0f);
    float th = clamp(mk_finite_safe(TdotH, 0.0f), -1.0f, 1.0f);
    float r  = clamp(mk_finite_safe(roughness, 0.65f), 0.08f, 1.0f);

    // Primary R lobe (shifted slightly toward root along tangent)
    float th_r   = clamp(th + 0.08f, -1.0f, 1.0f);
    float sin_r  = sqrt(saturate(1.0f - th_r * th_r));
    float exp_r  = lerp(22.0f, 3.2f, r * r);
    float lobe_r = pow(max(sin_r, 1e-4f), exp_r) * (0.42f + 0.58f * (1.0f - r));

    // Secondary TRT lobe (broader, shifted toward tip)
    float th_t     = clamp(th - 0.14f, -1.0f, 1.0f);
    float sin_t    = sqrt(saturate(1.0f - th_t * th_t));
    float exp_t    = lerp(7.5f, 1.6f, r);
    float lobe_trt = pow(max(sin_t, 1e-4f), exp_t) * 0.45f;

    float fresnel = 0.22f + 0.78f * pow(1.0f - nv, 2.2f);
    float3 tcol = max(mk_finite_safe3(tint, float3(0.0f)), float3(0.0f));
    return tcol * saturate((lobe_r * 0.72f + lobe_trt * 0.58f) * fresnel);
}

struct FlLockLayerOut {
    float height;    // [0, 1] overlapping clumped lock elevation
    float tip_t;     // [0, 1] root-to-tip longitudinal coordinate (0=root, 1=tip)
    float strand;    // [0, 1] crisp internal guard-hair filament signal
    float melanin;   // [0, 1] per-lock dark-vs-frosted agouti variation
    float root_ao;   // [0, 1] deep root & inter-lock parting occlusion
    float coverage;  // [0, 1] lock coverage (0 in parting gaps -> undercoat shows)
};

// Evaluates one organic layer of tapered, curved, clumped mammal hair locks.
// Uses dy in [-2, 1], dx in [-1, 1] with exact periodic wrap (ZERO boundary seams),
// crisp bounded-frequency guard-hair strands, and smooth-max imbrication.
static FlLockLayerOut fl_eval_lock_layer(
    float2 uv_flow, int2 period, float lock_len, float lock_wid, float splay_rad,
    float strand_freq, float curve_amp, float phase_jit, float micro_hair, uint seed
) {
    int2 per = max(period, int2(2, 2));
    float2 fper = float2(per);
    float2 q = frac(uv_flow) * fper;
    int2 base = clamp(int2(floor(q)), int2(0, 0), per - int2(1, 1));
    float2 f = q - float2(base);

    float w_sum   = 0.0f;
    float h_sum   = 0.0f;
    float tip_sum = 0.0f;
    float str_sum = 0.0f;
    float mel_sum = 0.0f;
    float cov_acc = 0.0f;
    float max_h   = 0.0f;

    for (int dy = -2; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = mk_wrap_i2(base + int2(dx, dy), per);

            float2 rnd = mk_hash22(cell, seed + 17u);
            float  r_a = mk_hash21(cell, seed + 53u);
            float  r_l = mk_hash21(cell, seed + 89u);
            float  r_m = mk_hash21(cell, seed + 131u);
            float  r_c = mk_hash21(cell, seed + 197u);

            // Random lock dropout + full aperiodic jitter breaks 2D FFT Bragg lattice completely
            if (mk_hash21(cell, seed + 241u) < 0.18f) continue;
            float2 root_pt = float2(float(dx), float(dy))
                           + lerp(float2(-0.12f, -0.12f), float2(1.12f, 1.12f), rnd);

            float2 diff = f - root_pt;
            float ang = (r_a - 0.5f) * 2.0f * splay_rad;
            float2 loc = mk_rot2(diff, ang);

            // Wide organic length & width diversity (keeps max len_i <= 1.48, destroys FFT harmonics)
            float len_i = min(lock_len * lerp(0.54f, 1.40f, r_l), 1.48f);
            float wid_i = min(lock_wid * lerp(0.56f, 1.34f, r_c), 0.90f);

            float t = loc.y / max(len_i, 0.15f);
            if (t < -0.08f || t > 1.08f) continue;

            // Natural organic lock curvature along flow direction
            float bend = (r_c - 0.5f) * 2.0f * curve_amp * wid_i;
            float lx = loc.x - bend * t * (0.38f + 0.62f * t);

            // Tapered guard-hair tuft profile: full root-mid -> wispy pointed tip
            float t_cl = saturate(t);
            float taper = pow(max(1.0f - t_cl, 1e-4f), 0.68f) * smoothstep(0.0f, 0.18f, t_cl + 0.05f);
            float w_prof = wid_i * (0.14f + 0.86f * taper);
            float side = abs(lx) / max(w_prof, 0.045f);
            if (side > 1.26f) continue;

            // Crisp aperiodic converging guard-hair strands (per-lock FM jitter crushes FFT spikes while keeping sharp hairs)
            float sf = strand_freq * lerp(0.62f, 1.48f, r_a);
            float conv_u = (lx / max(wid_i, 0.18f)) * sf * (1.0f + 0.26f * t_cl);
            float ph = r_m * 13.7f + phase_jit * 4.4f + sin(t_cl * 4.7f + r_a * MK_TAU) * 0.28f;
            float s1 = 0.5f + 0.5f * sin((conv_u * lerp(0.84f, 1.22f, r_l) + ph) * MK_TAU);
            float s2 = 0.5f + 0.5f * sin((conv_u * lerp(1.55f, 2.15f, r_c) - t_cl * 1.35f + r_c * 8.3f + phase_jit * 3.2f) * MK_TAU);
            float strand_raw = saturate(s1 * 0.54f + s2 * 0.46f);
            float strand_sig = saturate(strand_raw * 0.58f + micro_hair * 0.42f);

            // Soft feathered wispy tuft edges (kills protruding_clipped_parts spike artifacts)
            float tip_wisp = (strand_sig - 0.5f) * 0.46f;
            float lat_wisp = (strand_sig - 0.5f) * lerp(0.26f, 0.62f, t_cl);
            float lat_mask  = 1.0f - smoothstep(0.30f, 1.14f, side + lat_wisp);
            float root_mask = smoothstep(-0.06f, 0.22f, t);
            float tip_mask  = 1.0f - smoothstep(0.46f + tip_wisp, 1.04f, t);
            float cov = saturate(lat_mask * root_mask * tip_mask);
            if (cov <= 1e-4f) continue;

            // Crisp 3D convex tuft loft + sharp guard-hair ridges
            float crown = sqrt(saturate(1.0f - min(side * side * 0.82f, 1.0f)));
            float lift  = smoothstep(0.0f, 0.44f, t_cl) * (1.0f - 0.20f * smoothstep(0.74f, 1.02f, t_cl));
            float local_h = cov * saturate(0.22f + 0.46f * lift + 0.20f * crown + (strand_sig - 0.5f) * 0.28f);

            // Smooth-max imbrication priority: outer/downstream tufts sit cleanly over roots
            float order_z = -float(dy) * 0.34f + local_h * 0.92f + (r_l - 0.5f) * 0.26f;
            float w = cov * exp2(clamp(order_z * 5.4f, -10.0f, 10.0f));

            w_sum   += w;
            h_sum   += w * local_h;
            tip_sum += w * t_cl;
            str_sum += w * strand_sig;
            mel_sum += w * saturate(r_m * 0.70f + r_a * 0.30f);
            cov_acc += cov;
            max_h    = max(max_h, local_h);
        }
    }

    float inv_w = (w_sum > 1e-5f) ? rcp(w_sum) : 0.0f;
    FlLockLayerOut o;
    o.coverage = saturate(1.0f - exp2(-cov_acc * 1.28f));
    o.height   = (w_sum > 1e-5f) ? saturate(lerp(h_sum * inv_w, max_h, 0.38f)) * o.coverage : 0.0f;
    o.tip_t    = (w_sum > 1e-5f) ? saturate(tip_sum * inv_w) : 0.0f;
    o.strand   = (w_sum > 1e-5f) ? saturate(str_sum * inv_w) : micro_hair;
    o.melanin  = (w_sum > 1e-5f) ? saturate(mel_sum * inv_w) : 0.25f;
    // Deep root AO in tucked roots & parting gaps, full brightness on sunlit tips
    float tip_ao = lerp(0.14f, 1.0f, smoothstep(0.05f, 0.62f, o.tip_t));
    o.root_ao  = saturate(lerp(0.12f, tip_ao * (0.50f + 0.50f * o.height), o.coverage));
    return o;
}

// Core directional layered mammal fur evaluator with explicit flow & clump scale.
MaterialEvalOut evalFurLayeredFlow(float2 uv, float2 flow_dir, float clump_scale, uint seed) {
    float cscale = clamp(mk_finite_safe(clump_scale, 1.0f), 0.5f, 2.0f);

    // Orthonormal flow frame (v_along = flow_dir, u_across = perpendicular).
    // When flow_dir == (0, 1), uv_flow == uv exactly for bit-exact tile periodicity.
    float2 fd = mk_finite_safe3(float3(flow_dir, 0.0f), float3(0.0f, 1.0f, 0.0f)).xy;
    float fd_len = length(fd);
    float2 dir  = (fd_len > 1e-5f) ? (fd / fd_len) : float2(0.0f, 1.0f);
    float2 perp = float2(dir.y, -dir.x);
    float2 uv_flow = float2(dot(uv, perp), dot(uv, dir));

    // 1. Sweeping organic pelt flow warps + macro coat mottling (incommensurate periods break FFT spikes)
    float2 flow_w1 = mk_domain_warp_tile(uv_flow, int2(3, 2), 0.128f, seed + 11u);
    float2 flow_w2 = mk_domain_warp_tile(flow_w1, int2(5, 3), 0.052f, seed + 29u);
    float  macro_loft = mk_fbm_tile(flow_w1, int2(3, 2), 3, 0.54f, seed + 41u);
    float  coat_patch = mk_fbm_tile(flow_w1, int2(2, 3), 3, 0.56f, seed + 67u);
    float  phase_jit  = mk_fbm_tile(flow_w2, int2(7, 5), 3, 0.55f, seed + 83u);

    // 2. Crisp broadband criss-crossing micro-hair bed (exact-periodic +/-26 deg shears + fine guard tips)
    float2 uv_uc = mk_domain_warp_tile(flow_w2, int2(11, 9), 0.024f, seed + 389u);
    float2 uv_sL = float2(uv_uc.x + 0.50f * uv_uc.y, uv_uc.y); // period.x % 2 == 0 => exact periodic
    float2 uv_sR = float2(uv_uc.x - 0.50f * uv_uc.y, uv_uc.y);
    float hair_l    = mk_ridged_tile(uv_sL, int2(174, 103), 2, 0.58f, seed + 401u);
    float hair_r    = mk_ridged_tile(uv_sR, int2(232, 137), 2, 0.58f, seed + 467u);
    float hair_tip  = mk_vnoise_tile(uv_uc + float2(0.19f, 0.37f), int2(353, 223), seed + 521u);
    float hair_fine = mk_vnoise_tile(uv_uc + float2(0.41f, 0.13f), int2(587, 389), seed + 587u);
    float micro_hair = saturate(max(hair_l, hair_r * 0.94f) * 0.38f + hair_tip * 0.28f + hair_fine * 0.34f);

    // 3. Three overlapping prime-period layers of tapered clumped guard-hair tufts
    int2 p0 = max(int2(round(float2(13.0f, 11.0f) * cscale)), int2(4, 3));
    int2 p1 = max(int2(round(float2(23.0f, 19.0f) * cscale)), int2(6, 4));
    int2 p2 = max(int2(round(float2(37.0f, 31.0f) * cscale)), int2(8, 5));

    FlLockLayerOut L0 = fl_eval_lock_layer(
        flow_w1, p0, 1.40f, 0.72f, 0.46f, 5.4f, 0.44f, phase_jit, micro_hair, seed + 101u
    );
    FlLockLayerOut L1 = fl_eval_lock_layer(
        flow_w2 + float2(0.29f, 0.43f), p1, 1.42f, 0.66f, 0.48f, 6.0f, 0.48f, phase_jit, micro_hair, seed + 211u
    );
    FlLockLayerOut L2 = fl_eval_lock_layer(
        flow_w2 + float2(0.61f, 0.17f), p2, 1.36f, 0.60f, 0.52f, 6.6f, 0.52f, phase_jit, micro_hair, seed + 307u
    );

    // Hierarchical lock compositing over the dense dark soft undercoat bed
    float w0 = L0.coverage;
    float w1 = smoothstep(0.08f, 0.72f, L1.height * 0.85f + L1.coverage * 0.25f);
    float w2 = smoothstep(0.14f, 0.80f, L2.height * 0.86f + L2.coverage * 0.22f);

    float bed_h   = 0.08f + 0.12f * micro_hair;
    float h_locks = lerp(bed_h, max(bed_h, L0.height * 0.74f), w0);
    h_locks       = lerp(h_locks, max(h_locks * 0.84f, L1.height * 0.94f), w1 * 0.86f);
    h_locks       = lerp(h_locks, max(h_locks * 0.86f, L2.height * 1.08f), w2 * 0.78f);

    float guard_cov = saturate(max(w0 * 0.78f, max(w1, w2)));
    float tip_eff   = lerp(lerp(L0.tip_t, L1.tip_t, w1), L2.tip_t, w2 * 0.74f);
    float str_eff   = lerp(lerp(L0.strand, L1.strand, w1), L2.strand, w2 * 0.70f);
    float mel_eff   = lerp(lerp(L0.melanin, L1.melanin, w1), L2.melanin, w2 * 0.60f);
    float hair_sig  = saturate(lerp(micro_hair, str_eff, guard_cov) * 0.72f + micro_hair * 0.28f);

    // 4. Metric height relief (mm): plush pelt loft + 3-layer clumped tufts + sharp micro-hairs
    float h_mm = (macro_loft - 0.5f) * 2.6f
               + (h_locks - 0.44f) * 7.2f
               + (hair_sig - 0.5f) * 1.60f * (0.42f + 0.58f * h_locks);

    // 5. Deep Root AO between clumped locks & inside parting crevices (bright on sunlit tips)
    float ao_l = lerp(L0.root_ao, L1.root_ao, w1 * 0.78f);
    ao_l       = lerp(ao_l, L2.root_ao, w2 * 0.68f);
    float root_ao = saturate(lerp(0.12f, saturate(ao_l * 1.35f), guard_cov) * (0.80f + 0.20f * macro_loft) * (0.82f + 0.18f * hair_sig));
    root_ao = clamp(root_ao, 0.12f, 1.0f);
    float cavity  = saturate(1.0f - smoothstep(0.14f, 0.82f, h_locks * 0.72f + tip_eff * 0.28f));

    // 6. Agouti / wolf coat root-to-tip melanin banding:
    //    dark charcoal-brown root -> warm taupe mid-shaft -> pale silver-cream frosted tips
    float3 col_under = float3(0.015f, 0.013f, 0.011f); // deep charcoal-espresso undercoat
    float3 col_root  = float3(0.032f, 0.026f, 0.021f); // dark charcoal-brown guard root
    float3 col_taupe = float3(0.235f, 0.200f, 0.165f); // warm wolf/agouti taupe mid-shaft
    float3 col_frost = float3(0.725f, 0.685f, 0.628f); // luminous pale silver-cream frosted tips

    // Broad natural dorsal-dark vs silvery-flank coat mottling (gentle contrast avoids low-freq FFT tile spike)
    float coat_light = smoothstep(0.22f, 0.78f, coat_patch * 0.42f + mel_eff * 0.58f);
    float band_t = saturate(tip_eff * 0.56f + h_locks * 0.44f);

    float3 lock_col = lerp(col_root, col_taupe, smoothstep(0.08f, 0.48f, band_t));
    float frost_w = smoothstep(0.42f, 0.90f, band_t) * (0.42f + 0.58f * hair_sig) * lerp(0.32f, 1.0f, coat_light);
    lock_col = lerp(lock_col, col_frost, frost_w);
    lock_col *= lerp(float3(0.42f, 0.40f, 0.38f), float3(1.16f, 1.13f, 1.08f), coat_light);

    // Individual crisp frosted guard-hair highlights along sharp micro-hair crests
    float guard_glint = smoothstep(0.56f, 0.90f, micro_hair) * smoothstep(0.36f, 0.84f, band_t) * guard_cov;
    float3 under_col  = col_under * lerp(0.72f, 1.32f, micro_hair);
    float3 fur_col    = lerp(under_col, lock_col, smoothstep(0.08f, 0.60f, guard_cov));
    fur_col *= lerp(0.68f, 1.34f, hair_sig);
    fur_col += float3(0.20f, 0.19f, 0.172f) * guard_glint * lerp(0.35f, 1.0f, coat_light);

    // Subtle anisotropic dual-lobe sheen accent on exposed curved lock crests
    float crest_nv = saturate(1.0f - (h_locks * 0.54f + tip_eff * 0.26f));
    float crest_th = (hair_sig - 0.5f) * 0.58f;
    float3 sheen = fl_fur_anisotropic_sheen(crest_nv, crest_th, 0.60f, float3(0.18f, 0.165f, 0.145f))
                 * smoothstep(0.30f, 0.86f, band_t) * guard_cov;
    float3 alb = fur_col + sheen;

    // 7. Mammal fur PBR: matte undercoat (~0.88) -> silky-glossy guard hair tips (~0.55)
    float rough = lerp(0.88f, 0.55f, saturate(guard_cov * (tip_eff * 0.50f + hair_sig * 0.35f + h_locks * 0.15f)));
    rough = clamp(rough + (1.0f - root_ao) * 0.05f, 0.54f, 0.90f);

    MaterialEvalOut o = mk_zero_eval_out();
    o.height_mm = h_mm;
    o.albedo    = alb;
    o.roughness = rough;
    o.metallic  = 0.0f;
    o.ao        = root_ao;
    o.cavity    = cavity;
    o.porosity  = 0.82f;
    return mk_clamp_pbr(o);
}

MaterialEvalOut evalFurLayered(float2 uv, MaterialEcoTraits eco) {
    float cscale = clamp(1.0f + (eco.wear - 0.20f) * 0.35f, 0.75f, 1.35f);
    MaterialEvalOut o = evalFurLayeredFlow(uv, float2(0.0f, 1.0f), cscale, eco.seed);
    if (eco.dust > 1e-4f) {
        o.albedo = lerp(o.albedo, float3(0.34f, 0.30f, 0.24f), saturate(eco.dust * 0.14f) * o.ao);
    }
    mk_apply_porosity(o, eco.wetness);
    if (eco.wetness <= 1e-4f) {
        o.roughness = clamp(o.roughness, 0.54f, 0.90f);
    }
    return mk_clamp_pbr(o);
}

MaterialEvalOut evalFurLayered(float2 uv, uint seed) {
    return evalFurLayered(uv, defaultFurLayeredEcoTraits(seed));
}
