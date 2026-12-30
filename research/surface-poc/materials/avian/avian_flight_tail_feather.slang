// =============================================================================
// Bob Express Material: Avian Flight & Sickle Tail Feathers (AAA Bio-Surface)
// License: MIT (clean-room implementation, zero external dependencies).
// Targets: Metal MSL/AIR (macOS), Vulkan SPIR-V 1.5, D3D12 HLSL SM 6.0 (Windows).
//
// Modes:
//   style_id = 0 (default): Adult Hen / Barred Flight Feather (remiges) — warm
//                           russet-tan & dark barred melanin across stiff barbs.
//   style_id = 1          : Adult Rooster Sickle Tail & Wing Bar — jet-black
//                           melanin base + emerald-green/petrol-blue iridescence.
// =============================================================================
#pragma once
#include "../../material_kit.slang"

MaterialEcoTraits defaultAvianFlightTailEcoTraits(uint seed) {
    MaterialEcoTraits e = mk_default_eco_traits(seed);
    e.wetness    = 0.0f;
    e.wear       = 0.16f;
    e.moss_cover = 0.0f;
    e.dust       = 0.05f;
    e.scale_m    = 0.90f;
    return e;
}

MaterialEcoTraits defaultAvianFlightTailEcoTraits() {
    return defaultAvianFlightTailEcoTraits(42u);
}

// View-dependent structural emerald-green / petrol-blue iridescence combined with
// Kajiya-Kay anisotropic keratin barb sheen (perpendicular to barb tangent T_barb).
float3 aft_iridescence_sheen(float NdotV, float3 T_barb, float3 H, float roughness, float amt) {
    float nv = clamp(mk_finite_safe(NdotV, 0.5f), 0.0f, 1.0f);
    float a  = clamp(mk_finite_safe(amt, 0.0f), 0.0f, 1.0f);
    float r  = clamp(mk_finite_safe(roughness, 0.36f), 0.08f, 0.98f);

    float3 t_in = mk_finite_safe3(T_barb, float3(0.6f, 0.8f, 0.0f));
    float3 h_in = mk_finite_safe3(H, float3(0.0f, 0.0f, 1.0f));
    float  t_l2 = dot(t_in, t_in);
    float  h_l2 = dot(h_in, h_in);
    float3 T = (t_l2 > 1e-8f) ? (t_in * rsqrt(t_l2)) : float3(0.6f, 0.8f, 0.0f);
    float3 h = (h_l2 > 1e-8f) ? (h_in * rsqrt(h_l2)) : float3(0.0f, 0.0f, 1.0f);

    float tdh    = clamp(dot(T, h), -1.0f, 1.0f);
    float sin_th = sqrt(saturate(1.0f - tdh * tdh));
    float exp_p  = lerp(64.0f, 6.0f, r * r);
    float kk     = saturate(exp2(log2(max(sin_th, 1e-4f)) * exp_p));

    // Thin-film structural interference: bronze-teal (grazing) -> petrol-blue (mid) -> emerald-green (normal)
    float3 grazing_teal = float3(0.045f, 0.140f, 0.165f);
    float3 petrol_blue  = float3(0.016f, 0.135f, 0.245f);
    float3 emerald_grn  = float3(0.018f, 0.220f, 0.095f);
    float3 irid = (nv < 0.48f)
        ? lerp(grazing_teal, petrol_blue, smoothstep(0.04f, 0.48f, nv))
        : lerp(petrol_blue, emerald_grn, smoothstep(0.48f, 0.94f, nv));

    return irid * (a * (0.28f + 0.72f * kk));
}

static MaterialEvalOut aft_eval_core(float2 uv01, float2 flow_dir, uint style_id, MaterialEcoTraits eco) {
    uint seed = eco.seed;
    bool is_sickle = (style_id == 1u);

    // Align UV to flow_dir with exact periodicity for default (0, 1)
    float2 fd = mk_finite_safe3(float3(flow_dir, 0.0f), float3(0.0f, 1.0f, 0.0f)).xy;
    float  fd_len = length(fd);
    float2 dir = (fd_len > 1e-5f) ? (fd / fd_len) : float2(0.0f, 1.0f);
    bool   is_default_flow = (abs(dir.x) < 1e-4f && dir.y > 0.999f);
    float2 uv_f = is_default_flow
        ? frac(uv01)
        : frac(float2(uv01.x * dir.y - uv01.y * dir.x, uv01.x * dir.x + uv01.y * dir.y));

    // Two adjacent stiff remiges across tile U (each spans 0.50 -> full V-chevron in closeup)
    float2 uv_warp = mk_domain_warp_tile(uv_f, int2(2, 2), 0.012f, seed + 29u);
    float  u_scaled = uv_warp.x * 2.0f;
    int    f_col_id = mk_wrap_i(int(floor(u_scaled)), 2);
    float  u_cell   = frac(u_scaled);

    float2 s_rnd = mk_hash22(int2(13 + f_col_id * 17, 37), seed + 17u);
    float  v_w   = frac(uv_warp.y + s_rnd.x);

    // Slightly off-center keratin rachis per feather (left vane 0.468, right vane 0.532)
    float u_rachis = 0.468f + (s_rnd.y - 0.5f) * 0.022f + 0.009f * sin(uv_f.y * MK_TAU + s_rnd.x * MK_TAU);
    float du   = u_cell - u_rachis;
    float side = (du >= 0.0f) ? 1.0f : -1.0f;
    float au   = abs(du);

    // Slender, crisp dark keratin rachis with central ventral groove
    float rachis_hw   = is_sickle ? 0.0125f : 0.0145f;
    float r_norm      = au / max(rachis_hw, 1e-4f);
    float rachis_mask = 1.0f - smoothstep(0.76f, 1.04f, r_norm);
    float rachis_arch = sqrt(saturate(1.0f - min(r_norm * r_norm, 1.0f)));
    float ventral_grv = exp2(-r_norm * r_norm * 22.0f) * rachis_mask;
    float shaft_rim   = saturate(rachis_arch - ventral_grv * 0.78f);

    // Dark insertion crevice & feathery melanin root blotches hugging both sides of rachis
    float root_zone   = smoothstep(rachis_hw * 0.80f, rachis_hw * 1.15f, au)
                      * (1.0f - smoothstep(rachis_hw * 1.35f, rachis_hw + 0.068f, au));
    float root_noise  = mk_fbm_tile(uv_f, int2(16, 36), 3, 0.58f, seed + 61u);
    float root_blotch = root_zone * smoothstep(0.24f, 0.74f, root_noise);

    // Asymmetric parallel diagonal barbs pointing UP-OUTWARD from rachis (exact ref chevron!)
    // ny_barbs is an exact multiple of 4 (76 / 84) -> ZERO horizontal wrap seam!
    float ny_barbs = is_sickle ? 84.0f : 76.0f;
    float nx_barbs = (side < 0.0f) ? (is_sickle ? 54.0f : 48.0f) : (is_sickle ? 48.0f : 42.0f);
    float phase_warp = (mk_fbm_tile(uv_f, int2(2, 2), 3, 0.55f, seed + 83u) - 0.5f) * 5.80f
                     + (mk_fbm_tile(uv_f, int2(5, 5), 3, 0.58f, seed + 97u) - 0.5f) * 3.10f
                     + (mk_fbm_tile(uv_f, int2(13, 13), 2, 0.55f, seed + 113u) - 0.5f) * 1.15f;
    float gentle_arc = 1.75f * sin(au * MK_PI * 1.90f);
    float barb_coord = ny_barbs * v_w - nx_barbs * au + gentle_arc + phase_warp;

    int   n_int    = int(ny_barbs);
    int   b_idx    = mk_wrap_i(int(floor(barb_coord)), n_int);
    int   side_tag = ((side > 0.0f) ? 19 : 53) + f_col_id * 11;
    float b_rnd0   = mk_hash21(int2(b_idx, side_tag), seed + 101u);
    float b_rnd1   = mk_hash21(int2(b_idx, side_tag + 7), seed + 149u);

    // Clumped barb-bundle modulation (4-barb bundles, exact divisor of ny_barbs -> zero seam)
    int   cl_idx = mk_wrap_i(int(floor(barb_coord * 0.25f)), n_int / 4);
    float cl_rnd = mk_hash21(int2(cl_idx, side_tag + 23), seed + 179u);

    // Clean seam-free barb phase + per-barb variable groove width (organic thickness diversity)
    float along_var = mk_fbm_tile(uv_f, int2(14, 26), 3, 0.58f, seed + 479u);
    float b_ph      = frac(barb_coord);
    float grv_lo    = lerp(0.04f, 0.14f, b_rnd0);
    float grv_hi    = lerp(0.86f, 0.96f, b_rnd1);
    float inter_grv = smoothstep(0.01f, grv_lo, b_ph) * smoothstep(0.99f, grv_hi, b_ph);
    float barb_body = pow(saturate(sin(saturate((b_ph - 0.05f) / 0.90f) * MK_PI)), 0.65f);
    float barb_crst = exp2(-((b_ph - lerp(0.38f, 0.52f, b_rnd0)) * (b_ph - lerp(0.38f, 0.52f, b_rnd0))) * 26.0f);

    // Crisp interlocking cross-barbules (herringbone hooklets, integer 2.0*barb_coord -> zero seam)
    float b_warp      = (mk_fbm_tile(uv_f, int2(18, 18), 2, 0.55f, seed + 193u) - 0.5f) * 2.50f;
    float barbule_f   = au * (is_sickle ? 164.0f : 142.0f) + barb_coord * 2.0f + b_warp;
    float barbule_w   = 0.5f + 0.5f * sin(barbule_f * MK_TAU);
    float barbule_2   = 0.5f + 0.5f * sin((barbule_f * 2.0f + b_ph * 3.0f) * MK_TAU);
    float micro_grain = mk_fbm_tile(uv_f, int2(144, 144), 3, 0.60f, seed + 211u);
    float meso_grain  = mk_fbm_tile(uv_f, int2(36, 36), 3, 0.58f, seed + 229u);
    float barbule_det = saturate(barbule_w * 0.38f + barbule_2 * 0.22f + micro_grain * 0.24f + meso_grain * 0.16f);

    // Occasional natural split notches (4 narrow irregular vane splits)
    float barb_frac_n = frac(barb_coord / ny_barbs);
    float sp1 = frac(0.18f + s_rnd.x * 0.37f);
    float sp2 = frac(0.46f + s_rnd.y * 0.31f);
    float sp3 = frac(0.73f + s_rnd.x * 0.23f);
    float sp4 = frac(0.91f + s_rnd.y * 0.19f);
    float d1 = abs(barb_frac_n - sp1); d1 = min(d1, 1.0f - d1) + ((side < 0.0f) ? 0.5f : 0.0f);
    float d2 = abs(barb_frac_n - sp2); d2 = min(d2, 1.0f - d2) + ((side > 0.0f) ? 0.5f : 0.0f);
    float d3 = abs(barb_frac_n - sp3); d3 = min(d3, 1.0f - d3) + ((side < 0.0f) ? 0.5f : 0.0f);
    float d4 = abs(barb_frac_n - sp4); d4 = min(d4, 1.0f - d4) + ((side > 0.0f) ? 0.5f : 0.0f);
    float d_sp = min(min(d1, d2), min(d3, d4));
    float split_env   = smoothstep(0.08f, 0.34f, au) * (1.0f - rachis_mask);
    float split_notch = (1.0f - smoothstep(0.002f, 0.0085f, d_sp)) * split_env;

    // Natural feather-to-feather overlap margin at u_cell = 0 / 1
    float edge_dist    = min(u_cell, 1.0f - u_cell);
    float edge_overlap = 1.0f - smoothstep(0.004f, 0.038f, edge_dist);

    // Combine barb ridge profile with strong interlocking barbule micro-texture
    float barb_ridge = saturate((barb_body * 0.50f + barb_crst * 0.22f + barbule_det * 0.28f) * inter_grv);
    barb_ridge *= lerp(0.70f, 1.30f, saturate(b_rnd1 * 0.60f + cl_rnd * 0.40f));
    barb_ridge = saturate(barb_ridge) * (1.0f - split_notch * 0.92f);

    // Physical metric height in mm
    float macro_undul = (mk_fbm_tile(uv_f, int2(3, 3), 3, 0.54f, seed + 257u) - 0.5f) * 1.25f;
    float vane_camber = 0.40f * (1.0f - au * 1.50f) - edge_overlap * 1.05f;
    float vane_h_mm   = vane_camber
                      + (barb_ridge - 0.42f) * (is_sickle ? 1.15f : 1.50f)
                      + (barbule_det - 0.5f) * 0.52f
                      + (cl_rnd - 0.5f) * 0.36f
                      - root_zone * 0.62f
                      - split_notch * 1.90f;
    float rachis_h_mm = 0.40f + rachis_arch * 0.92f - ventral_grv * 0.55f;
    float height_mm   = lerp(vane_h_mm, rachis_h_mm, rachis_mask) + macro_undul;
    height_mm = clamp(height_mm, -6.5f, 6.5f);

    // 3D barb tangent for anisotropic keratin sheen & iridescence
    float2 b_dir2 = normalize(float2(side * ny_barbs, nx_barbs * 2.0f));
    float3 T3     = normalize(float3(b_dir2.x, b_dir2.y, 0.12f * side));
    float3 H_ref  = normalize(float3(0.28f, 0.34f, 0.90f));
    float  nv_est = saturate(0.88f - au * 0.95f + (barb_crst - 0.5f) * 0.22f);

    float3 albedo;
    float  roughness;

    if (!is_sickle) {
        // MODE 0: Adult Hen / Barred Flight Feather (warm russet-tan & dark barred melanin)
        float band_warp  = (mk_fbm_tile(uv_f, int2(3, 4), 3, 0.56f, seed + 307u) - 0.5f) * 0.48f
                         + (mk_fbm_tile(uv_f, int2(9, 11), 3, 0.58f, seed + 353u) - 0.5f) * 0.26f;
        float barb_bleed = (b_rnd0 - 0.5f) * 0.36f + (cl_rnd - 0.5f) * 0.22f;
        float bar_phase  = v_w * 3.0f + au * ((side > 0.0f) ? 0.55f : 0.72f) + band_warp + barb_bleed;
        float bar_wave   = 0.5f + 0.5f * cos(bar_phase * MK_TAU);
        float dark_bar   = smoothstep(0.45f, 0.75f, bar_wave);

        // Deep warm russet-chestnut & pale golden-buff variation (matched to macro ref!)
        float warm_patch = mk_fbm_tile(uv_f, int2(4, 5), 3, 0.56f, seed + 401u);
        float fine_mottl = mk_fbm_tile(uv_f, int2(16, 16), 3, 0.58f, seed + 419u);
        float side_warm  = (side > 0.0f) ? 0.74f : 0.22f;
        float russet_t   = saturate(side_warm + (warm_patch - 0.5f) * 0.70f + (fine_mottl - 0.5f) * 0.30f + (b_rnd1 - 0.5f) * 0.24f);

        float3 pale_buff   = float3(0.610f, 0.370f, 0.130f);
        float3 warm_russet = float3(0.410f, 0.125f, 0.016f);
        float3 gold_crest  = float3(0.840f, 0.545f, 0.215f);
        float3 warm_col    = lerp(pale_buff, warm_russet, russet_t);
        warm_col = lerp(warm_col, gold_crest, saturate(barb_crst * 0.55f + barbule_det * 0.20f) * (1.0f - russet_t * 0.38f));

        // Dark barred melanin: deep charcoal-black grooves + silvery-ash barbule crests
        float3 mel_deep  = float3(0.015f, 0.016f, 0.017f);
        float3 mel_crest = float3(0.155f, 0.168f, 0.158f);
        float3 dark_col  = lerp(mel_deep, mel_crest, saturate(barb_crst * 0.52f + barbule_det * 0.48f) * inter_grv);

        float3 vane_col = lerp(warm_col, dark_col, dark_bar);

        // Occasional pale keratin barb fleck near rachis (natural biological detail)
        float fleck_d = abs(barb_frac_n - frac(0.19f + s_rnd.y * 0.45f));
        fleck_d = min(fleck_d, 1.0f - fleck_d);
        float pale_fleck = (1.0f - smoothstep(0.002f, 0.010f, fleck_d))
                         * smoothstep(0.02f, 0.09f, au) * (1.0f - smoothstep(0.15f, 0.26f, au))
                         * ((side > 0.0f) ? 1.0f : 0.0f);
        vane_col = lerp(vane_col, float3(0.78f, 0.72f, 0.62f), pale_fleck * 0.80f);

        // Deep ink-black inter-barb crevices + strong barbule micro-contrast + along-barb flecking
        float3 groove_col = float3(0.015f, 0.008f, 0.004f);
        vane_col = lerp(groove_col, vane_col, saturate(inter_grv * 0.95f + 0.05f));
        vane_col *= lerp(0.54f, 1.42f, saturate(barbule_det * 0.52f + b_rnd0 * 0.26f + along_var * 0.22f));
        vane_col = lerp(vane_col, float3(0.015f, 0.010f, 0.007f), root_blotch * 0.92f);
        vane_col *= (1.0f - split_notch * 0.88f) * (1.0f - edge_overlap * 0.46f);

        // Crisp keratin sheen along crests
        float3 subtle_irid = aft_iridescence_sheen(nv_est, T3, H_ref, 0.44f, 0.10f);
        vane_col += float3(0.125f, 0.078f, 0.026f) * barb_crst * (1.0f - dark_bar * 0.65f) + subtle_irid * dark_bar * 0.22f;

        // Crisp pitch-black keratin rachis with subtle ventral groove rim
        float3 rachis_col = lerp(float3(0.015f, 0.015f, 0.015f), float3(0.032f, 0.033f, 0.035f), shaft_rim * 0.42f);
        albedo = lerp(vane_col, rachis_col, rachis_mask);

        float vane_r = lerp(0.36f, 0.66f, saturate(0.24f + (1.0f - barb_ridge) * 0.50f + (1.0f - barbule_det) * 0.18f + dark_bar * 0.08f));
        float rach_r = lerp(0.28f, 0.44f, ventral_grv);
        roughness = lerp(vane_r, rach_r, rachis_mask);
        roughness = clamp(roughness + eco.dust * 0.05f - eco.wear * 0.03f, 0.26f, 0.68f);
    } else {
        // MODE 1: Adult Rooster Sickle Tail & Wing Bar (jet-black melanin + emerald/petrol iridescence)
        float3 jet_base = lerp(float3(0.015f, 0.016f, 0.018f), float3(0.028f, 0.032f, 0.035f), barb_ridge * 0.72f);
        float  irid_mod = saturate(0.55f + 0.45f * mk_fbm_tile(uv_f, int2(3, 4), 2, 0.5f, seed + 443u));
        float3 irid_col = aft_iridescence_sheen(nv_est, T3, H_ref, 0.30f, 0.95f * irid_mod);
        float3 vane_col = jet_base + irid_col * (0.45f + 0.55f * barb_ridge) * inter_grv;
        vane_col *= (1.0f - split_notch * 0.80f) * (1.0f - edge_overlap * 0.38f);

        float3 rachis_col = lerp(float3(0.015f, 0.015f, 0.017f), float3(0.042f, 0.058f, 0.054f), shaft_rim * 0.58f);
        albedo = lerp(vane_col, rachis_col, rachis_mask);

        float vane_r = lerp(0.24f, 0.46f, saturate(0.22f + (1.0f - barb_ridge) * 0.58f + (1.0f - barbule_det) * 0.14f));
        float rach_r = lerp(0.20f, 0.34f, ventral_grv);
        roughness = lerp(vane_r, rach_r, rachis_mask);
        roughness = clamp(roughness + eco.dust * 0.04f - eco.wear * 0.02f, 0.20f, 0.52f);
    }

    // Contact AO & cavity: crisp dark inter-barb trenches, rachis insertion, ventral groove & splits
    float barb_ao   = lerp(0.22f, 1.0f, saturate(inter_grv * 0.74f + barb_ridge * 0.26f));
    float root_ao   = 1.0f - root_zone * 0.65f;
    float split_ao  = 1.0f - split_notch * 0.82f;
    float rachis_ao = lerp(0.88f, 0.38f, ventral_grv);
    float ao = lerp(saturate(barb_ao * root_ao * split_ao * (1.0f - edge_overlap * 0.52f)), rachis_ao, rachis_mask);
    float cavity = lerp(
        saturate((1.0f - inter_grv) * 0.74f + root_zone * 0.58f + split_notch * 0.82f + edge_overlap * 0.55f),
        ventral_grv * 0.70f,
        rachis_mask
    );

    MaterialEvalOut o = mk_zero_eval_out();
    o.height_mm = height_mm;
    o.albedo    = albedo;
    o.roughness = roughness;
    o.metallic  = 0.0f;
    o.ao        = ao;
    o.cavity    = cavity;
    o.porosity  = is_sickle ? 0.32f : 0.44f;
    mk_apply_porosity(o, eco.wetness);
    return mk_clamp_pbr(o);
}

MaterialEvalOut evalAvianFlightTailFeather(float2 uv, MaterialEcoTraits eco) {
    return aft_eval_core(uv, float2(0.0f, 1.0f), 0u, eco);
}

MaterialEvalOut evalAvianFlightTailFeather(float2 uv, uint seed) {
    return aft_eval_core(uv, float2(0.0f, 1.0f), 0u, defaultAvianFlightTailEcoTraits(seed));
}

MaterialEvalOut evalAvianFlightStyle(float2 uv, float2 flow_dir, uint style_id, uint seed) {
    return aft_eval_core(uv, flow_dir, style_id, defaultAvianFlightTailEcoTraits(seed));
}
