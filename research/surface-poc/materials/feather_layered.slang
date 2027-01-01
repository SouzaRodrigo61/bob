// =============================================================================
// Bob Express Material: Imbricated Rooster Contour Feathers (AAA Bio-Surface)
// License: MIT (clean-room implementation, zero external dependencies).
// Targets: Metal MSL/AIR (macOS), Vulkan SPIR-V 1.5, D3D12 HLSL SM 6.0 (Windows).
// =============================================================================
#pragma once
#include "../material_kit.slang"

MaterialEcoTraits defaultFeatherLayeredEcoTraits(uint seed) {
    MaterialEcoTraits e = mk_default_eco_traits(seed);
    e.wetness = 0.0f; e.wear = 0.18f; e.moss_cover = 0.0f; e.dust = 0.06f; e.scale_m = 0.90f;
    return e;
}

MaterialEcoTraits defaultFeatherLayeredEcoTraits() {
    return defaultFeatherLayeredEcoTraits(42u);
}

// Kajiya-Kay anisotropic sheen lobe perpendicular to barb tangent T_barb.
float fl_kajiya_kay_sheen(float3 T_barb, float3 H, float roughness) {
    float3 t_in = mk_finite_safe3(T_barb, float3(0.0f, 1.0f, 0.0f));
    float3 h_in = mk_finite_safe3(H, float3(0.0f, 0.0f, 1.0f));
    float  t_l2 = dot(t_in, t_in);
    float  h_l2 = dot(h_in, h_in);
    float3 T = (t_l2 > 1e-8f) ? (t_in * rsqrt(t_l2)) : float3(0.0f, 1.0f, 0.0f);
    float3 h = (h_l2 > 1e-8f) ? (h_in * rsqrt(h_l2)) : float3(0.0f, 0.0f, 1.0f);
    float  r = clamp(mk_finite_safe(roughness, 0.50f), 0.08f, 0.98f);
    float  tdh = clamp(dot(T, h), -1.0f, 1.0f);
    float  sin_th = sqrt(saturate(1.0f - tdh * tdh));
    float  exp_p = lerp(52.0f, 4.0f, r * r);
    return saturate(exp2(log2(max(sin_th, 1e-4f)) * exp_p));
}

// Biological thin-film iridescence (rooster tail/wing/neck: emerald-black -> petrol-blue -> golden-copper).
float3 fl_iridescence_tint(float NdotV, float amt) {
    float nv = clamp(mk_finite_safe(NdotV, 0.5f), 0.0f, 1.0f);
    float a  = clamp(mk_finite_safe(amt, 0.0f), 0.0f, 1.0f);
    float3 emerald_blk = float3(0.018f, 0.120f, 0.068f);
    float3 petrol_blue = float3(0.022f, 0.100f, 0.155f);
    float3 gold_copper = float3(0.470f, 0.250f, 0.052f);
    float3 irid = (nv < 0.5f)
        ? lerp(gold_copper, petrol_blue, smoothstep(0.05f, 0.50f, nv))
        : lerp(petrol_blue, emerald_blk, smoothstep(0.50f, 0.95f, nv));
    return irid * a;
}

// Smoothly interpolated 1D hash along barb trajectory (zero step discontinuities).
static float fl_barb_noise1d(float coord, int key, uint seed) {
    int   i0 = int(floor(coord));
    float f  = smoothstep(0.0f, 1.0f, frac(coord));
    float v0 = mk_hash21(int2(i0,     key), seed);
    float v1 = mk_hash21(int2(i0 + 1, key), seed);
    return lerp(v0, v1, f);
}

struct FlSample {
    float  mask;        // [0, 1] progressive micro-barb feather coverage
    float  sdf_edge;    // signed distance to contour (<0 inside, >0 outside)
    float  height_mm;   // cell-invariant shingle height in mm
    float  rachis;      // [0, 1] central quill mask
    float  barb_ridge;  // [0, 1] crisp high-frequency V-barb ridge
    float  barb_clump;  // [0, 1] natural clumped barb bundle tone
    float  split_cut;   // [0, 1] natural vane split / barb separation
    float  v_norm;      // [0, 1] root -> free tip
    float  u_norm;      // [-1, 1] lateral coordinate relative to width
    float  tone_id;     // per-feather pigment variation
    float  dark_id;     // per-feather dark covert trait
    float2 barb_dir2;   // 2D tangent along barbs for Kajiya-Kay sheen
};

static FlSample fl_eval_single_feather(float2 p_iso, int2 cell_id, uint seed) {
    FlSample o;
    o.mask = 0.0f; o.sdf_edge = 1.0f; o.height_mm = -2.2f;
    o.rachis = 0.0f; o.barb_ridge = 0.5f; o.barb_clump = 0.5f; o.split_cut = 0.0f;
    o.v_norm = 0.0f; o.u_norm = 0.0f; o.tone_id = 0.5f; o.dark_id = 0.0f;
    o.barb_dir2 = float2(0.54f, 0.84f);

    float2 r0 = mk_hash22(cell_id, seed + 17u);
    float2 r1 = mk_hash22(cell_id, seed + 73u);
    float2 r2 = mk_hash22(cell_id, seed + 149u);

    // Organic tilt (+-18 deg), broad multi-scale size diversity, and natural sickle curve
    float tilt   = (r0.x * 2.0f - 1.0f) * 0.31f;
    float2 loc   = mk_rot2(p_iso, tilt);
    float len_sc = lerp(0.56f, 1.32f, r0.y);
    float wid_sc = lerp(0.64f, 1.46f, r1.x);
    float bend   = (r1.y * 2.0f - 1.0f) * 0.30f;
    float f_len  = 2.28f * len_sc;

    // v in [0, 1]: 0 = root (upstream), 1 = free overlapping tip (downstream)
    // Strictly bounded within dy=[-3..1], dx=[-2..2] so ZERO feathers ever clip!
    float v = (loc.y + 0.42f) / f_len;
    if (v < -0.14f || v > 1.16f) return o;
    float v_c = saturate(v);
    float u   = (loc.x - bend * v_c * v_c) / max(wid_sc, 0.46f);

    // Natural overlapping rooster contour plume silhouette (graceful ovate-lanceolate, never stubby triangle!)
    float sgn_u  = (u >= 0.0f) ? 1.0f : -1.0f;
    float asym   = 1.0f + (r2.x - 0.5f) * 0.18f * sgn_u;
    float wobble = sin(v_c * 8.1f + r2.y * MK_TAU) * 0.010f + sin(v_c * 17.3f + r0.x * MK_TAU) * 0.005f;
    float w_base = exp2(log2(max(v_c, 1e-4f)) * 0.30f) * exp2(log2(max(1.0f - v_c, 1e-4f)) * 0.86f) * 2.24f;
    float half_w = max(0.008f, (0.375f * w_base + wobble) * asym);

    float au  = abs(u);
    float u_n = clamp(au / half_w, 0.0f, 1.8f);

    // Curved silky V-barb coordinate (~25-33 deg from rachis)
    float barb_slope = lerp(1.55f, 2.05f, r0.y) + 0.20f * u_n;
    float barb_s     = v_c * f_len - au * barb_slope;

    // Ultra-fine aperiodic silky micro-barbs (broad frequency spread crushes directional FFT peaks)
    int   b_key     = cell_id.x * 37 + cell_id.y * 13 + ((sgn_u > 0.0f) ? 5 : 0);
    float barb_freq = lerp(24.0f, 74.0f, r2.y);
    float b_coord   = barb_s * barb_freq + r1.x * 19.0f;
    float b_n1      = fl_barb_noise1d(b_coord, b_key, seed + 251u);
    float b_n2      = fl_barb_noise1d(b_coord * 1.93f + 4.7f, b_key, seed + 283u);
    float b_n3      = fl_barb_noise1d(b_coord * 3.31f + 9.3f, b_key, seed + 331u);
    float clump_v   = fl_barb_noise1d(barb_s * lerp(5.0f, 15.0f, r0.y) + r2.x * 7.0f, cell_id.x * 19 + cell_id.y, seed + 307u);
    float barb_ridge = saturate(b_n1 * 0.44f + b_n2 * 0.26f + b_n3 * 0.14f + clump_v * 0.16f);

    // Progressive silky micro-barb dissolution at margins & tips (integrated, zero spiky cutouts)
    float margin_env = smoothstep(0.48f, 0.98f, u_n);
    float tip_env    = smoothstep(0.42f, 0.95f, v_c);
    float fringe_w   = saturate(margin_env * 0.58f + tip_env * 0.50f);
    float barb_len_j = (b_n1 * 0.54f + clump_v * 0.30f + b_n2 * 0.16f - 0.48f) * 0.038f * fringe_w;
    float barb_gap   = smoothstep(0.40f, 0.12f, b_n1 * 0.56f + clump_v * 0.44f) * margin_env * smoothstep(0.28f, 0.88f, v_c);

    float eff_w   = max(0.007f, half_w * (1.0f - barb_gap * 0.18f) + barb_len_j);
    float sdf_lat = au - eff_w;
    float sdf_tip = max(-v, v - 1.0f) * f_len * 0.50f;
    float sdf     = max(sdf_lat, sdf_tip);

    // Smooth feathery alpha falloff so edges melt organically into lower layers
    float aa_w = lerp(0.026f, 0.056f, fringe_w);
    float mask = 1.0f - smoothstep(-aa_w, aa_w * 0.82f, sdf);
    mask *= saturate(1.0f - barb_gap * smoothstep(0.60f, 0.98f, u_n) * 0.32f);
    o.sdf_edge = sdf;
    o.mask = mask;
    if (mask <= 1e-4f) return o;

    // Central rachis (quill shaft): slender, subtly raised, tapering smoothly to tip
    float rachis_w = lerp(0.024f, 0.005f, smoothstep(0.0f, 0.92f, v_c));
    float rachis_d = au / max(rachis_w, 0.0045f);
    float rachis   = smoothstep(1.0f, 0.0f, rachis_d * rachis_d) * smoothstep(0.97f, 0.80f, v_c);
    barb_ridge     = lerp(barb_ridge, 0.80f, rachis * 0.85f);

    // Physical shingle elevation (cell-boundary invariant, smooth margin taper -> zero cliff!)
    float shingle_ramp = lerp(-1.75f, 1.95f, smoothstep(0.04f, 0.88f, v_c)) - smoothstep(0.88f, 1.0f, v_c) * 0.38f;
    float lat_arch     = smoothstep(1.0f, 0.0f, min(u_n * u_n, 1.0f));
    float dome_mm      = lat_arch * lerp(0.38f, 0.84f, sin(v_c * MK_PI)) + rachis * lerp(0.48f, 0.11f, v_c);
    float micro_mm     = (barb_ridge - 0.5f) * 0.40f + (clump_v - 0.5f) * 0.20f - barb_gap * 0.24f;
    float cell_lift    = (r1.y - 0.5f) * 0.56f;

    float2 b_loc = normalize(float2(sgn_u * 0.50f, 0.866f));
    o.barb_dir2  = mk_rot2(b_loc, -tilt);
    o.height_mm  = shingle_ramp + dome_mm + micro_mm + cell_lift;
    o.rachis     = rachis;
    o.barb_ridge = barb_ridge;
    o.barb_clump = clump_v;
    o.split_cut  = barb_gap * 0.72f;
    o.v_norm     = v_c;
    o.u_norm     = clamp(u / max(half_w, 0.02f), -1.0f, 1.0f);
    o.tone_id    = r1.x;
    o.dark_id    = r2.x;
    return o;
}

static MaterialEvalOut fl_eval_core(float2 uv01, float2 flow_dir, MaterialEcoTraits eco, float iridescence_amt) {
    uint seed = eco.seed;
    float irid_amt = clamp(mk_finite_safe(iridescence_amt, 0.55f), 0.0f, 1.0f);

    // Align UV to flow_dir (exact periodic wrapping for default (0, 1))
    float2 fd = mk_finite_safe3(float3(flow_dir, 0.0f), float3(0.0f, 1.0f, 0.0f)).xy;
    float fd_len = length(fd);
    float2 dir = (fd_len > 1e-5f) ? (fd / fd_len) : float2(0.0f, 1.0f);
    bool is_default_flow = (abs(dir.x) < 1e-4f && dir.y > 0.999f);
    float2 uv_flow = is_default_flow
        ? frac(uv01)
        : float2(uv01.x * dir.y - uv01.y * dir.x, uv01.x * dir.x + uv01.y * dir.y);

    // Multi-scale FM organic plumage flow warp (period 1 + 2 + 3 -> crushes periodic FFT spikes!)
    float2 uv_w = mk_domain_warp_tile(uv_flow, int2(1, 1), 0.215f, seed + 5u);
    uv_w = mk_domain_warp_tile(uv_w, int2(2, 1), 0.115f, seed + 11u);
    uv_w = mk_domain_warp_tile(uv_w, int2(3, 2), 0.052f, seed + 37u);

    // Elongated coprime lattice (23 x 13) -> lush cascading contour plumage, zero square-grid FFT!
    const int2 kGrid = int2(23, 13);
    const float kAspectX = float(kGrid.y) / float(kGrid.x);
    float2 q = uv_w * float2(kGrid);
    int2 base = int2(floor(q));
    float2 f = q - float2(base);

    // Macro plumage undulation + pigment patches + high-frequency keratin barbule grain
    float macro_n = mk_fbm_tile(uv_flow, int2(2, 2), 3, 0.52f, seed + 401u);
    float patch_n = mk_fbm_tile(uv_flow, int2(3, 3), 3, 0.56f, seed + 431u);
    float micro_n = mk_fbm_tile(uv_w, int2(128, 96), 4, 0.58f, seed + 463u);

    // Deep fibrous mahogany under-plumage bed (matte recessed roots)
    float  acc_h     = -4.20f + (micro_n - 0.5f) * 0.55f;
    float3 acc_alb   = float3(0.036f, 0.010f, 0.003f) * lerp(0.55f, 1.35f, micro_n);
    float  acc_ao    = 0.16f;
    float  acc_cav   = 0.86f;
    float  acc_rough = 0.90f;

    // Back-to-front soft painter's compositing: dy = +1 -> -3, dx = -2..2 (ZERO clipped tips!)
    for (int dy = 1; dy >= -3; --dy) {
        int cy = mk_wrap_i(base.y + dy, kGrid.y);
        float row_stagger = mk_hash21(int2(cy, 19), seed + 503u);
        for (int dx = -2; dx <= 2; ++dx) {
            int cx = mk_wrap_i(base.x + dx, kGrid.x);
            int2 cid = int2(cx, cy);

            float2 jit = (mk_hash22(cid, seed + 3u) - 0.5f) * float2(0.96f, 0.72f);
            float2 center = float2(float(dx) + row_stagger - 0.5f, float(dy)) + float2(0.5f, 0.5f) + jit;
            float2 rel = f - center;
            float2 p_iso = float2(rel.x * kAspectX, rel.y);

            FlSample cand = fl_eval_single_feather(p_iso, cid, seed);

            // Rich 3D Contact AO cast onto lower layers tucked under this feather's overhang
            if (cand.sdf_edge > -0.03f && cand.sdf_edge < 0.26f) {
                float prox  = 1.0f - smoothstep(-0.01f, 0.24f, cand.sdf_edge);
                float dir_w = saturate(0.54f + 0.46f * saturate(p_iso.y * 0.58f));
                float sh    = prox * dir_w * 0.82f;
                acc_ao    *= (1.0f - sh * 0.76f);
                acc_cav    = max(acc_cav, sh * 0.86f);
                acc_alb   *= (1.0f - sh * 0.38f);
                acc_rough  = lerp(acc_rough, 0.91f, sh * 0.50f);
            }

            if (cand.mask > 1e-3f) {
                // Natural multi-tone plumage: deep mahogany base, warm tawny mid-vane, pale buff-gold barbs & dark barring
                float tone_mix = saturate(cand.tone_id * 0.60f + patch_n * 0.40f);
                float v_g      = cand.v_norm;
                float bar_band = smoothstep(0.35f, 0.78f, sin(v_g * 14.0f + cand.tone_id * 6.28f) * 0.5f + 0.5f);

                float3 base_dark  = float3(0.018f, 0.008f, 0.004f);
                float3 mid_auburn = lerp(float3(0.095f, 0.034f, 0.011f), float3(0.265f, 0.115f, 0.032f), tone_mix);
                float3 tip_copper = lerp(float3(0.255f, 0.125f, 0.038f), float3(0.510f, 0.295f, 0.095f), tone_mix);
                float3 quill_col  = lerp(float3(0.030f, 0.014f, 0.006f), float3(0.360f, 0.215f, 0.075f), smoothstep(0.14f, 0.86f, v_g));

                float3 f_col = lerp(base_dark, mid_auburn, smoothstep(0.06f, 0.52f, v_g));
                f_col = lerp(f_col, tip_copper, smoothstep(0.48f, 0.95f, v_g) * lerp(0.55f, 1.0f, cand.barb_ridge));
                f_col *= lerp(0.68f, 1.12f, bar_band);

                // Glossy obsidian-emerald dark covert accents (~14% of feathers)
                float dark_mix = smoothstep(0.84f, 0.96f, cand.dark_id);
                f_col = lerp(f_col, float3(0.018f, 0.019f, 0.014f), dark_mix * (1.0f - smoothstep(0.76f, 0.98f, v_g) * 0.30f));

                // Fine silky barbule light-dark streaking + slender warm rachis
                f_col *= lerp(0.52f, 1.38f, saturate(cand.barb_ridge * 0.58f + cand.barb_clump * 0.24f + micro_n * 0.18f));
                f_col  = lerp(f_col, quill_col, cand.rachis * 0.80f);

                // Refined Kajiya-Kay anisotropic sheen + subtle biological iridescence
                float3 T3    = normalize(float3(cand.barb_dir2.x, cand.barb_dir2.y, 0.12f * cand.u_norm));
                float3 H_ref = normalize(float3(0.26f, 0.34f, 0.90f));
                float  kk    = fl_kajiya_kay_sheen(T3, H_ref, lerp(0.34f, 0.56f, 1.0f - v_g));
                float  nv_est = saturate(0.92f - abs(cand.u_norm) * 0.44f - (1.0f - v_g) * 0.16f);
                float3 irid  = fl_iridescence_tint(nv_est, irid_amt);
                f_col += irid * (0.045f + 0.18f * dark_mix) * (0.35f + 0.65f * kk);
                f_col += float3(0.095f, 0.048f, 0.011f) * kk * (1.0f - dark_mix * 0.55f) * (0.40f + 0.60f * cand.barb_ridge);

                // Deep root AO (0.14-0.28 in deep overlap crevices vs 0.90-1.0 on tips)
                float root_ao  = lerp(0.16f, 1.0f, smoothstep(0.04f, 0.50f, v_g));
                float barb_ao  = lerp(0.76f, 1.0f, cand.barb_ridge);
                float split_ao = 1.0f - cand.split_cut * 0.52f;
                float p_ao     = clamp(root_ao * barb_ao * split_ao, 0.14f, 1.0f);
                float p_cav    = saturate((1.0f - smoothstep(0.06f, 0.50f, v_g)) * 0.72f + cand.split_cut * 0.48f + (1.0f - cand.barb_ridge) * 0.20f);

                // Sharp roughness contrast: matte deep roots (0.85-0.94) vs silky mid-vane (0.30-0.44)
                float root_matte = 1.0f - smoothstep(0.08f, 0.52f, v_g);
                float silky_r    = lerp(0.30f, 0.44f, saturate(0.28f + (1.0f - cand.barb_ridge) * 0.54f - cand.rachis * 0.22f - kk * 0.14f));
                float matte_r    = lerp(0.85f, 0.94f, saturate(0.45f + (1.0f - cand.barb_ridge) * 0.45f));
                float p_rough    = lerp(silky_r, matte_r, saturate(root_matte * 0.92f + cand.split_cut * 0.48f));

                float a = cand.mask;
                acc_h     = lerp(acc_h, cand.height_mm, a);
                acc_alb   = lerp(acc_alb, f_col, a);
                acc_ao    = lerp(acc_ao, p_ao, a);
                acc_cav   = lerp(acc_cav, p_cav, a);
                acc_rough = lerp(acc_rough, p_rough, a);
            }
        }
    }

    float h_mm = clamp(acc_h + (macro_n - 0.5f) * 1.85f + (micro_n - 0.5f) * 0.36f, -9.0f, 7.0f);
    float3 alb = acc_alb * lerp(0.80f, 1.18f, macro_n);
    float rough = clamp(acc_rough + eco.dust * 0.03f - eco.wear * 0.02f, 0.30f, 0.94f);

    MaterialEvalOut o = mk_zero_eval_out();
    o.height_mm = h_mm;
    o.albedo    = alb;
    o.roughness = rough;
    o.metallic  = 0.0f;
    o.ao        = clamp(acc_ao, 0.14f, 1.0f);
    o.cavity    = saturate(acc_cav);
    o.porosity  = 0.48f;
    mk_apply_porosity(o, eco.wetness);
    if (eco.wetness <= 1e-4f) o.roughness = clamp(o.roughness, 0.30f, 0.94f);
    return mk_clamp_pbr(o);
}

MaterialEvalOut evalFeatherLayered(float2 uv01, MaterialEcoTraits eco) {
    return fl_eval_core(uv01, float2(0.0f, 1.0f), eco, 0.55f);
}

MaterialEvalOut evalFeatherLayered(float2 uv01, uint seed) {
    return fl_eval_core(uv01, float2(0.0f, 1.0f), defaultFeatherLayeredEcoTraits(seed), 0.55f);
}

MaterialEvalOut evalFeatherLayeredFlow(float2 uv01, float2 flow_dir, uint seed, float iridescence_amt) {
    return fl_eval_core(uv01, flow_dir, defaultFeatherLayeredEcoTraits(seed), iridescence_amt);
}
