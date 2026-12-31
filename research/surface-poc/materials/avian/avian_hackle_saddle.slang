// =============================================================================
// Bob Express Material: Adult Rooster Hackle & Saddle Feathers (AAA Bio-Surface)
// License: MIT (clean-room implementation, zero external dependencies).
// Targets: Metal MSL/AIR (macOS), Vulkan SPIR-V 1.5, D3D12 HLSL SM 6.0 (Windows).
// =============================================================================
#pragma once
#include "../../material_kit.slang"

MaterialEcoTraits defaultAvianHackleSaddleEcoTraits(uint seed) {
    MaterialEcoTraits e = mk_default_eco_traits(seed);
    e.wetness = 0.0f; e.wear = 0.15f; e.moss_cover = 0.0f; e.dust = 0.05f; e.scale_m = 0.90f;
    return e;
}

MaterialEcoTraits defaultAvianHackleSaddleEcoTraits() {
    return defaultAvianHackleSaddleEcoTraits(42u);
}

// Kajiya-Kay anisotropic gloss lobe perpendicular to silky barb tangent T_barb.
float ahs_kajiya_kay_gloss(float3 T_barb, float3 H, float roughness) {
    float3 t_in = mk_finite_safe3(T_barb, float3(0.0f, 1.0f, 0.0f));
    float3 h_in = mk_finite_safe3(H, float3(0.0f, 0.0f, 1.0f));
    float  t_l2 = dot(t_in, t_in);
    float  h_l2 = dot(h_in, h_in);
    float3 T = (t_l2 > 1e-8f) ? (t_in * rsqrt(t_l2)) : float3(0.0f, 1.0f, 0.0f);
    float3 h = (h_l2 > 1e-8f) ? (h_in * rsqrt(h_l2)) : float3(0.0f, 0.0f, 1.0f);
    float  r = clamp(mk_finite_safe(roughness, 0.44f), 0.08f, 0.98f);
    float  tdh = clamp(dot(T, h), -1.0f, 1.0f);
    float  sin_th = sqrt(saturate(1.0f - tdh * tdh));
    float  exp_p = lerp(64.0f, 5.0f, r * r);
    return saturate(exp2(log2(max(sin_th, 1e-4f)) * exp_p));
}

// Smoothly interpolated 1D hash along barb trajectory (zero step discontinuities).
static float ahs_barb_noise1d(float coord, int key, uint seed) {
    int   i0 = int(floor(coord));
    float f  = smoothstep(0.0f, 1.0f, frac(coord));
    float v0 = mk_hash21(int2(i0,     key), seed);
    float v1 = mk_hash21(int2(i0 + 1, key), seed);
    return lerp(v0, v1, f);
}

struct AhsPlumeSample {
    float  mask;        // [0, 1] soft lanceolate feather coverage (with wispy fringe)
    float  sdf_edge;    // signed distance to plume contour (<0 inside, >0 outside)
    float  height_mm;   // cell-invariant shingle height in mm
    float  rachis;      // [0, 1] bright glossy central shaft mask
    float  rachis_grv;  // [0, 1] narrow contact groove flanking rachis
    float  barb_ridge;  // [0, 1] crisp silky 25-35 deg barb filament ridge
    float  barb_clump;  // [0, 1] natural barb bundle streak variation
    float  fringe_gap;  // [0, 1] wispy loosened filament separation near margin/tip
    float  v_norm;      // [0, 1] root -> sharply pointed lanceolate tip
    float  u_norm;      // [-1, 1] lateral coordinate across plume width
    float  tone_id;     // per-plume golden/copper pigment trait
    float  dark_id;     // per-plume deep mahogany accent trait
    float2 barb_dir2;   // 2D tangent along silky barbs for Kajiya-Kay gloss
};

static AhsPlumeSample ahs_eval_lanceolate(
    float2 p_iso, int2 cell_id, float pilo, uint seed
) {
    AhsPlumeSample o;
    o.mask = 0.0f; o.sdf_edge = 1.0f; o.height_mm = -4.0f;
    o.rachis = 0.0f; o.rachis_grv = 0.0f; o.barb_ridge = 0.5f; o.barb_clump = 0.5f;
    o.fringe_gap = 0.0f; o.v_norm = 0.0f; o.u_norm = 0.0f;
    o.tone_id = 0.5f; o.dark_id = 0.0f; o.barb_dir2 = float2(0.485f, 0.875f);

    float2 r0 = mk_hash22(cell_id, seed + 17u);
    float2 r1 = mk_hash22(cell_id, seed + 73u);
    float2 r2 = mk_hash22(cell_id, seed + 149u);

    // Piloerection splay (+-14 deg sleek -> +-26 deg combat; natural organic flow)
    float max_tilt = lerp(0.24f, 0.45f, pilo);
    float tilt     = (r0.x * 2.0f - 1.0f) * max_tilt;
    float2 loc     = mk_rot2(p_iso, tilt);

    // Lush overlapping lanceolate hackle proportions, strictly bounded inside (dx=[-2,2], dy=[-3,1])
    float len_sc    = lerp(0.62f, 1.26f, r0.y);
    float wid_sc    = lerp(0.70f, 1.44f, r1.x) * lerp(1.0f, 0.88f, pilo * 0.45f);
    float bend      = (r1.y * 2.0f - 1.0f) * lerp(0.22f, 0.34f, pilo);
    float plume_len = 2.40f * len_sc;

    float v = (loc.y + 0.42f) / plume_len;
    if (v < -0.10f || v > 1.12f) return o;
    float v_c = saturate(v);

    // Graceful cascading sickle curve in isotropic space
    float u     = (loc.x - bend * v_c * v_c) / max(wid_sc, 0.42f);
    float au    = abs(u);
    float sgn_u = (u >= 0.0f) ? 1.0f : -1.0f;

    // Lush pointed lanceolate silhouette: fuller overlapping body -> acuminate golden tip
    float asym   = 1.0f + (r2.x - 0.5f) * 0.20f * sgn_u;
    float wobble = sin(v_c * 8.3f + r2.y * MK_TAU) * 0.007f + sin(v_c * 16.9f + r0.x * MK_TAU) * 0.003f;
    float w_prof = exp2(log2(max(v_c, 1e-4f)) * 0.28f) * exp2(log2(max(1.0f - v_c, 1e-4f)) * 1.06f) * 2.12f;
    float half_w = max(0.005f, (0.348f * w_prof + wobble) * asym);
    float u_n    = clamp(au / half_w, 0.0f, 2.0f);

    // Fine silky barbs at 25-35 deg from rachis (cot(25..35 deg) = 2.14..1.43)
    float barb_ang = lerp(0.44f, 0.61f, r0.y);
    float s_ang, c_ang;
    sincos(barb_ang, s_ang, c_ang);
    float cot_ang = c_ang / max(s_ang, 0.1f);
    float barb_s  = v_c * plume_len - au * (cot_ang + 0.22f * u_n);

    // Broadband aperiodic silky barb filaments (3 incommensurate smooth scales -> silky hair sheen)
    int   b_key   = cell_id.x * 41 + cell_id.y * 17 + ((sgn_u > 0.0f) ? 7 : 0);
    float b_freq  = lerp(26.0f, 62.0f, r2.y);
    float b_c     = barb_s * b_freq + r1.x * 23.0f;
    float b_n1    = ahs_barb_noise1d(b_c, b_key, seed + 251u);
    float b_n2    = ahs_barb_noise1d(b_c * 1.87f + 5.1f, b_key, seed + 283u);
    float b_n3    = ahs_barb_noise1d(b_c * 3.17f + 11.7f, b_key, seed + 331u);
    float clump_v = ahs_barb_noise1d(barb_s * lerp(5.5f, 12.5f, r0.y) + r2.x * 9.0f, cell_id.x * 19 + cell_id.y * 7, seed + 307u);

    float barb_ridge = saturate(b_n1 * 0.42f + b_n2 * 0.28f + b_n3 * 0.14f + clump_v * 0.16f);

    // Delicate wispy fringed filaments near outer margins & pointed golden-copper tips
    float tip_loosen = smoothstep(0.24f, 0.94f, v_c);
    float margin_env = smoothstep(0.36f, 0.98f, u_n);
    float fringe_w   = saturate(tip_loosen * 0.60f + margin_env * 0.58f + pilo * 0.20f);

    float fil_ext = (b_n1 * 0.54f + clump_v * 0.32f + b_n2 * 0.14f - 0.46f) * 0.082f * fringe_w;
    float sep_cut = smoothstep(0.46f, 0.14f, b_n1 * 0.52f + clump_v * 0.48f) * margin_env * smoothstep(0.22f, 0.88f, v_c) * lerp(0.56f, 0.88f, pilo);

    float eff_w   = max(0.004f, half_w * (1.0f - sep_cut * 0.26f) + fil_ext);
    float sdf_lat = au - eff_w;
    float sdf_tip = max(-v, v - 1.0f) * plume_len * 0.50f;
    float sdf     = max(sdf_lat, sdf_tip);

    // Soft feathery alpha falloff at margins (eliminates hard normal-cliff & cartoon outline!)
    float feather_aa = lerp(0.022f, 0.044f, fringe_w);
    float mask = 1.0f - smoothstep(-feather_aa, feather_aa * 0.72f, sdf);
    mask *= saturate(1.0f - sep_cut * smoothstep(0.54f, 0.98f, u_n) * 0.44f);

    o.sdf_edge = sdf;
    o.mask     = mask;
    if (mask <= 1e-4f) return o;

    // Bright glossy central rachis (quill shaft): sleek raised spine tapering to needle tip
    float rachis_w = lerp(0.021f, 0.004f, smoothstep(0.0f, 0.94f, v_c));
    float rachis_d = au / max(rachis_w, 0.0035f);
    float rachis   = smoothstep(1.0f, 0.0f, rachis_d * rachis_d) * smoothstep(0.99f, 0.82f, v_c);
    float r_groove = exp2(-pow((au - rachis_w * 1.40f) / max(rachis_w * 0.78f, 0.0035f), 2.0f) * 1.4427f) * smoothstep(0.94f, 0.68f, v_c);
    barb_ridge     = lerp(barb_ridge, 0.84f, rachis * 0.88f);

    // Strictly cell-invariant smooth height (ZERO dy dependency -> ZERO horizontal grid seams!)
    float lift_sc      = lerp(1.0f, 1.58f, pilo);
    float shingle_ramp = lerp(-1.80f, 2.00f, smoothstep(0.03f, 0.86f, v_c)) - smoothstep(0.86f, 1.0f, v_c) * 0.40f;
    float lat_arch     = smoothstep(1.0f, 0.0f, min(u_n * u_n, 1.0f));
    float dome_mm      = lat_arch * lerp(0.38f, 0.80f, sin(v_c * MK_PI)) + rachis * lerp(0.54f, 0.12f, v_c) - r_groove * 0.14f;
    float micro_mm     = (barb_ridge - 0.5f) * 0.42f + (clump_v - 0.5f) * 0.20f - sep_cut * 0.28f;
    float cell_lift    = (r1.y - 0.5f) * lerp(0.62f, 1.35f, pilo);

    float2 b_loc  = float2(sgn_u * s_ang, c_ang);
    o.barb_dir2   = mk_rot2(b_loc, -tilt);
    o.height_mm   = (shingle_ramp + dome_mm + cell_lift) * lift_sc + micro_mm;
    o.rachis      = rachis;
    o.rachis_grv  = r_groove;
    o.barb_ridge  = barb_ridge;
    o.barb_clump  = clump_v;
    o.fringe_gap  = sep_cut;
    o.v_norm      = v_c;
    o.u_norm      = clamp(u / max(half_w, 0.015f), -1.0f, 1.0f);
    o.tone_id     = r1.x;
    o.dark_id     = r2.x;
    return o;
}

static MaterialEvalOut ahs_eval_core(
    float2 uv01, float2 flow_dir, float piloerection, MaterialEcoTraits eco
) {
    uint  seed = eco.seed;
    float pilo = clamp(mk_finite_safe(piloerection, 0.22f), 0.0f, 1.0f);

    // Align UV to flow_dir (exact periodic wrapping for default (0, 1))
    float2 fd = mk_finite_safe3(float3(flow_dir, 0.0f), float3(0.0f, 1.0f, 0.0f)).xy;
    float fd_len = length(fd);
    float2 dir = (fd_len > 1e-5f) ? (fd / fd_len) : float2(0.0f, 1.0f);
    bool is_default_flow = (abs(dir.x) < 1e-4f && dir.y > 0.999f);
    float2 uv_flow = is_default_flow
        ? frac(uv01)
        : float2(uv01.x * dir.y - uv01.y * dir.x, uv01.x * dir.x + uv01.y * dir.y);

    // Multi-scale FM sweeping plumage flow warp (period 1 + 2 + 3 -> crushes periodic FFT spikes!)
    float warp_amp = lerp(0.166f, 0.196f, pilo);
    float2 uv_w = mk_domain_warp_tile(uv_flow, int2(1, 1), warp_amp, seed + 5u);
    uv_w = mk_domain_warp_tile(uv_w, int2(2, 2), warp_amp * 0.65f, seed + 11u);
    uv_w = mk_domain_warp_tile(uv_w, int2(3, 3), warp_amp * 0.32f, seed + 37u);

    // Coprime elongated lattice (27 x 11) -> lush slender cascading hackles (~5:1)
    const int2 kGrid = int2(27, 11);
    const float kAspectX = float(kGrid.y) / float(kGrid.x);
    float2 q    = uv_w * float2(kGrid);
    int2   base = int2(floor(q));
    float2 f    = q - float2(base);

    // Macro plumage undulation + golden/copper cluster patches + fine 2048px silky barbule grain
    float macro_n = mk_fbm_tile(uv_flow, int2(2, 2), 3, 0.52f, seed + 401u);
    float patch_n = mk_fbm_tile(uv_flow, int2(3, 3), 3, 0.56f, seed + 431u);
    float micro_n = mk_fbm_tile(uv_w, int2(128, 96), 4, 0.58f, seed + 463u);

    // Warm fibrous dark-mahogany under-plumage bed (deep melanin roots, zero void gaps!)
    float  acc_h     = -4.40f + (micro_n - 0.5f) * 0.52f;
    float3 acc_alb   = float3(0.026f, 0.007f, 0.002f) * lerp(0.60f, 1.30f, micro_n);
    float  acc_ao    = 0.18f;
    float  acc_cav   = 0.86f;
    float  acc_rough = 0.84f;

    // Back-to-front painter's compositing across 4 overlapping cascade layers (dy = +1 -> -3)
    for (int dy = 1; dy >= -3; --dy) {
        int cy = mk_wrap_i(base.y + dy, kGrid.y);
        float row_stagger = mk_hash21(int2(cy, 29), seed + 503u);
        for (int dx = -2; dx <= 2; ++dx) {
            int cx = mk_wrap_i(base.x + dx, kGrid.x);
            int2 cid = int2(cx, cy);

            float2 jit_amp = lerp(float2(0.84f, 0.56f), float2(0.96f, 0.66f), pilo);
            float2 jit     = (mk_hash22(cid, seed + 3u) - 0.5f) * jit_amp;
            float2 center  = float2(float(dx) + row_stagger - 0.5f, float(dy)) + float2(0.5f, 0.5f) + jit;
            float2 rel     = f - center;
            float2 p_iso   = float2(rel.x * kAspectX, rel.y);

            AhsPlumeSample cand = ahs_eval_lanceolate(p_iso, cid, pilo, seed);

            // Deep Contact AO cast onto lower layers just outside/underneath this plume's overhang
            if (cand.sdf_edge > -0.03f && cand.sdf_edge < 0.25f) {
                float prox  = 1.0f - smoothstep(-0.01f, 0.23f, cand.sdf_edge);
                float dir_w = saturate(0.55f + 0.45f * saturate(p_iso.y * 0.55f));
                float sh    = prox * dir_w * lerp(0.82f, 0.92f, pilo);
                acc_ao    *= (1.0f - sh * 0.80f);
                acc_cav    = max(acc_cav, sh * 0.88f);
                acc_alb   *= (1.0f - sh * 0.46f);
                acc_rough  = lerp(acc_rough, 0.84f, sh * 0.48f);
            }

            if (cand.mask > 1e-3f) {
                // Shade lanceolate plume: rich dark melanin roots -> burnished auburn-copper -> golden-amber tips
                float tone_mix = saturate(cand.tone_id * 0.52f + patch_n * 0.48f);
                float v_g      = cand.v_norm;
                float edge_u   = abs(cand.u_norm);

                float3 root_dark  = float3(0.018f, 0.005f, 0.0015f);
                float3 mid_copper = lerp(float3(0.160f, 0.038f, 0.005f), float3(0.390f, 0.115f, 0.012f), tone_mix);
                float3 tip_gold   = lerp(float3(0.410f, 0.165f, 0.020f), float3(0.680f, 0.320f, 0.042f), tone_mix);
                float3 rachis_col = lerp(float3(0.140f, 0.042f, 0.006f), float3(0.640f, 0.340f, 0.062f), smoothstep(0.08f, 0.86f, v_g));

                // Smooth golden-amber tip transition (no bright cartoon edge outline!)
                float tip_w  = smoothstep(0.42f, 0.94f, v_g) * lerp(0.65f, 1.0f, cand.barb_ridge);
                float3 f_col = lerp(root_dark, mid_copper, smoothstep(0.06f, 0.48f, v_g));
                f_col = lerp(f_col, tip_gold, tip_w);

                // Warm deep mahogany-chestnut under-plumes (~14%) — zero cool grey!
                float dark_mix = smoothstep(0.84f, 0.97f, cand.dark_id);
                f_col = lerp(f_col, float3(0.036f, 0.008f, 0.0015f), dark_mix * (1.0f - smoothstep(0.72f, 0.98f, v_g) * 0.45f));

                // Silky barb streaking + rachis flank groove + sleek glossy central rachis
                f_col *= lerp(0.56f, 1.34f, saturate(cand.barb_ridge * 0.58f + cand.barb_clump * 0.22f + micro_n * 0.20f));
                f_col *= (1.0f - cand.rachis_grv * 0.30f);
                f_col  = lerp(f_col, rachis_col, cand.rachis * 0.84f);

                // Refined Kajiya-Kay anisotropic golden-copper sheen + subtle warm tip translucency
                float3 T3    = normalize(float3(cand.barb_dir2.x, cand.barb_dir2.y, 0.12f * cand.u_norm));
                float3 H_ref = normalize(float3(0.24f, 0.32f, 0.91f));
                float  kk    = ahs_kajiya_kay_gloss(T3, H_ref, lerp(0.32f, 0.52f, 1.0f - v_g));
                float3 sheen = lerp(float3(0.14f, 0.052f, 0.008f), float3(0.22f, 0.115f, 0.018f), smoothstep(0.32f, 0.95f, v_g));
                f_col += sheen * kk * (1.0f - dark_mix * 0.55f) * (0.42f + 0.58f * cand.barb_ridge);
                f_col += float3(0.10f, 0.058f, 0.013f) * cand.rachis * (0.55f + 0.45f * kk);

                // Subtle warm translucency near wispy tips (melts edge into layer beneath)
                float tip_trans = smoothstep(0.52f, 0.96f, v_g) * smoothstep(0.45f, 0.98f, edge_u) * (1.0f - cand.rachis);
                f_col = lerp(f_col, f_col * 0.82f + acc_alb * 0.32f + float3(0.065f, 0.025f, 0.003f), tip_trans * 0.35f);

                float root_ao = lerp(0.16f, 1.0f, smoothstep(0.04f, 0.48f, v_g));
                float p_ao    = clamp(root_ao * lerp(0.70f, 1.0f, cand.barb_ridge) * (1.0f - cand.fringe_gap * 0.48f), 0.15f, 1.0f);
                float p_cav   = saturate(cand.fringe_gap * 0.44f + (1.0f - cand.barb_ridge) * 0.22f + (1.0f - smoothstep(0.05f, 0.48f, v_g)) * 0.65f);
                float root_mt = 1.0f - smoothstep(0.08f, 0.48f, v_g);
                float silky_r = lerp(0.31f, 0.46f, saturate(0.28f + (1.0f - cand.barb_ridge) * 0.50f - cand.rachis * 0.24f - kk * 0.14f));
                float p_rough = lerp(silky_r, 0.84f, saturate(root_mt * 0.86f + cand.fringe_gap * 0.35f));

                float a = cand.mask;
                acc_h     = lerp(acc_h, cand.height_mm, a);
                acc_alb   = lerp(acc_alb, f_col, a);
                acc_ao    = lerp(acc_ao, p_ao, a);
                acc_cav   = lerp(acc_cav, p_cav, a);
                acc_rough = lerp(acc_rough, p_rough, a);
            }
        }
    }

    float h_mm = clamp(acc_h + (macro_n - 0.5f) * 2.30f + (micro_n - 0.5f) * 0.38f, -10.0f, 7.5f);
    float3 alb = acc_alb * lerp(0.74f, 1.24f, macro_n);
    float rough = clamp(acc_rough + eco.dust * 0.04f - eco.wear * 0.03f, 0.30f, 0.86f);

    MaterialEvalOut o = mk_zero_eval_out();
    o.height_mm = h_mm;
    o.albedo    = alb;
    o.roughness = rough;
    o.metallic  = 0.0f;
    o.ao        = clamp(acc_ao, 0.15f, 1.0f);
    o.cavity    = saturate(acc_cav);
    o.porosity  = 0.45f;
    mk_apply_porosity(o, eco.wetness);
    if (eco.wetness <= 1e-4f) o.roughness = clamp(o.roughness, 0.30f, 0.86f);
    return mk_clamp_pbr(o);
}

MaterialEvalOut evalAvianHackleSaddle(float2 uv, MaterialEcoTraits eco) {
    return ahs_eval_core(uv, float2(0.0f, 1.0f), 0.22f, eco);
}

MaterialEvalOut evalAvianHackleSaddle(float2 uv, uint seed) {
    return ahs_eval_core(uv, float2(0.0f, 1.0f), 0.22f, defaultAvianHackleSaddleEcoTraits(seed));
}

MaterialEvalOut evalAvianHackleState(float2 uv, float2 flow_dir, float piloerection, uint seed) {
    return ahs_eval_core(uv, flow_dir, piloerection, defaultAvianHackleSaddleEcoTraits(seed));
}
