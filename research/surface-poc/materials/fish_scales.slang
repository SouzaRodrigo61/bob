#pragma once
// =============================================================================
// Bob Procedural Material: Wet Iridescent Cycloid Fish Scales (AAA Biological)
// Species target: Steelhead / Rainbow Trout & Salmon flank (Peixe != Reptil!)
// License: MIT (100% clean-room implementation, zero external dependencies).
// Targets: Metal MSL/AIR (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows).
// =============================================================================

#include "../material_kit.slang"

MaterialEcoTraits defaultFishScalesEcoTraits(uint seed = 42u) {
    MaterialEcoTraits eco = mk_default_eco_traits(seed);
    eco.wetness    = 0.85f;
    eco.wear       = 0.08f;
    eco.moss_cover = 0.0f;
    eco.dust       = 0.0f;
    eco.scale_m    = 0.50f;
    return eco;
}

// View-dependent guanine crystal platelet thin-film structural iridescence.
// Produces silvery-blue-cyan pearlescence shifting into subtle trout rose-pink.
float3 fs_guanine_iridescence(float ndotv, float film_phase, float strength) {
    float nv = saturate(mk_finite_safe(ndotv, 0.75f));
    float st = saturate(mk_finite_safe(strength, 0.82f));
    // Thin-film optical path difference: guanine (n~1.83) in cytoplasm (n~1.33)
    float opd = (1.72f * sqrt(max(1.0f - 0.53f * (1.0f - nv * nv), 0.12f)) + film_phase) * MK_TAU;
    float3 spec = 0.5f + 0.5f * cos(opd + float3(0.0f, 1.90f, 3.75f));
    float3 cool_cyan = float3(0.50f, 0.80f, 1.00f);
    float3 opal_silv = float3(0.95f, 0.97f, 1.00f);
    float3 rose_pink = float3(1.00f, 0.44f, 0.54f);
    float3 tint = lerp(cool_cyan, opal_silv, saturate(spec.g * 0.68f + 0.32f));
    tint = lerp(tint, rose_pink, saturate(spec.r * 0.72f) * (1.0f - nv * 0.36f));
    float fresnel_boost = 0.44f + 0.56f * pow(1.0f - nv, 2.0f);
    return lerp(float3(1.0f, 1.0f, 1.0f), tint, st * fresnel_boost);
}

struct FsScaleHit {
    float  height_mm;     // delicate cycloid scale relief (0.3-0.8 mm step)
    float  d_edge;        // signed distance inside winning cycloid disc
    float  crescent_sh;   // subtle delicate crescent shadow beneath overhanging rim
    float  rim_glint;     // paper-thin translucent distal rim highlight
    float  crown;         // smooth convex scale center
    float  circuli;       // fine concentric growth rings
    float  radii;         // delicate radial striae fanning from focus
    float  tilt_ndotv;    // effective local micro-normal cos(theta) for iridescence
    float  film_phase;    // per-scale guanine platelet thickness phase
    float2 cell_rnd;      // deterministic per-scale variation
    float  cell_hue;      // per-scale organic pigment shift
};

// Thin, crisp, overlapping circular/cycloid scale discs with natural biological curvature.
static FsScaleHit fs_eval_cycloids(float2 uv_flow, int2 grid, uint seed) {
    // Organic biological flank curvature (dense 36x48 cycloid scales, zero AI pinching)
    float2 uv_w = mk_domain_warp_tile(uv_flow, int2(2, 2), 0.086f, seed + 11u);
    uv_w = mk_domain_warp_tile(uv_w, int2(5, 5), 0.032f, seed + 29u);
    uv_w = mk_domain_warp_tile(uv_w, int2(11, 11), 0.011f, seed + 47u);

    float2 fgrid = float2(grid);
    float2 q = frac(uv_w) * fgrid;
    int base_y = clamp(int(floor(q.y)), 0, grid.y - 1);
    float fy = q.y - float(base_y);

    float rim_n = (mk_fbm_tile(uv_w, grid * 3, 3, 0.54f, seed + 53u) - 0.5f) * 0.068f;

    float best_prio = -1e9f, best_h = -0.35f, second_h = -0.40f, best_dedge = -1.0f;
    float best_rim = 0.0f, best_crown = 0.0f, best_circ = 0.5f, best_rad = 0.5f;
    float best_ndotv = 0.80f, best_phase = 0.0f, best_hue = 0.5f;
    int   best_dy = 99;
    float2 best_rnd = float2(0.5f, 0.5f);
    float sh_m2 = 0.0f, sh_m1 = 0.0f, sh_0 = 0.0f;

    for (int dy = -2; dy <= 1; ++dy) {
        int row_w = mk_wrap_i(base_y + dy, grid.y);
        float row_stagger = ((row_w & 1) != 0) ? 0.50f : 0.0f;
        float row_drift   = (mk_hash21(int2(row_w, 3), seed + 79u) - 0.5f) * 0.34f;
        float qx_row = q.x - row_stagger - row_drift;
        int base_x = int(floor(qx_row));
        float fx_row = qx_row - float(base_x);

        for (int dx = -1; dx <= 1; ++dx) {
            int col_w = mk_wrap_i(base_x + dx, grid.x);
            int2 cid = int2(col_w, row_w);

            float2 rnd  = mk_hash22(cid, seed + 131u);
            float  rnd3 = mk_hash21(cid, seed + 197u);
            float  rnd4 = mk_hash21(cid, seed + 263u);

            float cx = float(dx) + 0.5f + (rnd.x - 0.5f) * 0.22f;
            float cy = float(dy) + 0.5f + (rnd.y - 0.5f) * 0.18f;
            float2 diff = float2(fx_row - cx, fy - cy);

            float tilt = (rnd3 - 0.5f) * 0.26f;
            float2 loc = mk_rot2(diff, tilt);
            float sx = lerp(0.84f, 1.18f, rnd.x);
            float sy = lerp(0.86f, 1.16f, rnd.y);
            loc = float2(loc.x * (1.16f / sx), loc.y * (1.02f / sy));

            float r_disc = length(float2(loc.x, loc.y + 0.05f));
            float disc_rad = 0.86f + (rnd4 - 0.5f) * 0.10f + rim_n;
            float d_edge = disc_rad - r_disc;

            // Very soft, delicate asymmetric crescent shadow downstream of distal arc
            if (d_edge > -0.30f && d_edge <= 0.03f && loc.y > 0.12f) {
                float arc_w = smoothstep(0.12f, 0.58f, loc.y);
                float sh = smoothstep(-0.30f, 0.02f, d_edge) * arc_w;
                if (dy == -2) sh_m2 = max(sh_m2, sh);
                else if (dy == -1) sh_m1 = max(sh_m1, sh);
                else if (dy == 0)  sh_0  = max(sh_0, sh);
            }

            if (d_edge > 0.0f) {
                float ramp = smoothstep(-0.72f, 0.68f, loc.y);
                float bevel = smoothstep(0.0f, 0.15f, d_edge);
                float r_norm = saturate(r_disc / max(disc_rad, 1e-4f));
                float dome = sqrt(saturate(1.0f - r_norm * r_norm * 0.85f));

                float2 from_focus = loc - float2(0.0f, -0.20f);
                float r_foc = length(from_focus);
                float ang = atan2(from_focus.x, from_focus.y + 1e-5f);

                // Ultra-fine concentric growth rings (circuli) + radial striae (radii)
                float circ_wave = 0.5f + 0.5f * sin(r_foc * 82.0f + rnd4 * MK_TAU + rim_n * 22.0f);
                float circ_env  = smoothstep(0.06f, 0.25f, r_foc) * bevel;
                float circ_val  = lerp(0.5f, circ_wave, circ_env);

                float rad_wave = 0.5f + 0.5f * sin(ang * 16.0f + rnd3 * MK_TAU);
                float rad_env  = smoothstep(0.15f, 0.48f, r_foc) * smoothstep(0.0f, 0.16f, d_edge);
                float rad_val  = lerp(0.5f, rad_wave * rad_wave, rad_env);

                // Delicate 0.42-0.80 mm cycloid relief + crisp circuli/radii micro-detail
                float step_mm = lerp(0.45f, 0.80f, rnd3);
                float h_mm = -0.30f
                           + step_mm * bevel * (0.30f + 0.70f * ramp)
                           + dome * 0.42f * bevel
                           + (circ_val - 0.5f) * 0.068f
                           + (rad_val  - 0.5f) * 0.048f;

                float prio = float(-dy) * 10.0f + bevel * 1.5f + rnd3 * 0.14f;
                if (prio > best_prio) {
                    second_h   = best_h;
                    best_prio  = prio;
                    best_dy    = dy;
                    best_h     = h_mm;
                    best_dedge = d_edge;
                    best_rim   = smoothstep(0.01f, 0.08f, d_edge) * (1.0f - smoothstep(0.08f, 0.24f, d_edge))
                               * smoothstep(-0.02f, 0.58f, loc.y);
                    best_crown = dome * bevel;
                    best_circ  = circ_val;
                    best_rad   = rad_val;
                    best_ndotv = saturate(0.35f + 0.52f * dome + (rnd.x - 0.5f) * 0.30f + (circ_val - 0.5f) * 0.06f);
                    best_phase = rnd4 * 1.05f + (rad_val - 0.5f) * 0.18f + loc.y * 0.26f;
                    best_rnd   = rnd;
                    best_hue   = rnd4;
                } else if (h_mm > second_h) {
                    second_h = h_mm;
                }
            }
        }
    }

    float crescent = 0.0f;
    if (best_dy > -2) crescent = max(crescent, sh_m2);
    if (best_dy > -1) crescent = max(crescent, sh_m1);
    if (best_dy > 0)  crescent = max(crescent, sh_0);

    FsScaleHit o;
    float in_sc = (best_dedge > 0.0f) ? 1.0f : 0.0f;
    float under = max(second_h, -0.34f);
    o.height_mm   = (in_sc > 0.5f) ? lerp(under, best_h, smoothstep(0.0f, 0.11f, best_dedge)) : -0.34f;
    o.d_edge      = best_dedge;
    o.crescent_sh = saturate(crescent * 0.78f + (1.0f - in_sc) * 0.25f);
    o.rim_glint   = best_rim * in_sc;
    o.crown       = best_crown * in_sc;
    o.circuli     = best_circ;
    o.radii       = best_rad;
    o.tilt_ndotv  = best_ndotv;
    o.film_phase  = best_phase;
    o.cell_rnd    = best_rnd;
    o.cell_hue    = best_hue;
    return o;
}

// Smooth 3x3 Gaussian chromatophore melanin speckles (crisp biological trout spots).
static float fs_melanin_spots(float2 uv_flow, float dorsal_mask, uint seed) {
    float2 uv_s = mk_domain_warp_tile(uv_flow, int2(8, 8), 0.022f, seed + 409u);
    int2 per = int2(24, 30);
    float2 q = frac(uv_s) * float2(per);
    int2 base = clamp(int2(floor(q)), int2(0, 0), per - int2(1, 1));
    float2 f = q - float2(base);
    float cluster = mk_fbm_tile(uv_flow, int2(4, 4), 3, 0.52f, seed + 491u);
    float prob = saturate(0.02f + 0.72f * dorsal_mask + (cluster - 0.5f) * 0.28f);

    float acc = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = mk_wrap_step1_i2(base + int2(dx, dy), per);
            float2 rnd  = mk_hash22(cell, seed + 431u);
            float  rnd3 = mk_hash21(cell, seed + 467u);
            if (rnd3 > prob * 0.48f) continue;
            float2 ctr = float2(float(dx), float(dy)) + lerp(float2(0.18f, 0.18f), float2(0.82f, 0.82f), rnd);
            float2 d = mk_rot2(f - ctr, rnd.x * MK_TAU);
            d.x *= lerp(0.78f, 1.28f, rnd.y);
            float rad = lerp(0.10f, 0.19f, rnd.y);
            float g = exp2(-dot(d, d) / max(rad * rad * 0.50f, 1e-4f));
            acc = max(acc, smoothstep(0.16f, 0.72f, g));
        }
    }
    return saturate(acc);
}

static MaterialEvalOut fs_eval_core(float2 uv01, float2 flow_dir, float iridescence, MaterialEcoTraits eco) {
    uint s = eco.seed;
    float irid = saturate(mk_finite_safe(iridescence, 0.82f));
    float wet  = saturate(mk_finite_safe(eco.wetness, 0.85f));

    // Flow-aligned orthonormal basis: flow_dir=(0,1) => uv_flow == uv01 identically (exact wrap)
    float f2 = dot(flow_dir, flow_dir);
    float2 fdir = (f2 > 1e-8f) ? (flow_dir * rsqrt(f2)) : float2(0.0f, 1.0f);
    float2 perp = float2(fdir.y, -fdir.x);
    float2 uv_flow = float2(dot(uv01, perp), dot(uv01, fdir));

    // Dense crisp cycloid scale discs (steelhead trout / salmon flank, ~36-48 scales/frame)
    FsScaleHit sc = fs_eval_cycloids(uv_flow, int2(36, 48), s);

    // Rich broadband biological dermis mottling & wet mucus micro-detail
    float body_wave   = mk_fbm_tile(uv_flow, int2(2, 2), 4, 0.54f, s + 313u);
    float flank_var   = mk_fbm_tile(uv_flow, int2(4, 4), 4, 0.58f, s + 331u);
    float dermis_gran = mk_fbm_tile(uv_flow, int2(32, 32), 4, 0.60f, s + 349u);
    float mucus_film  = mk_fbm_tile(uv_flow, int2(14, 14), 3, 0.56f, s + 367u);
    float micro_sheen = mk_fbm_tile(uv_flow, int2(88, 88), 3, 0.56f, s + 379u);

    // Organic broadband trout flank zones (zero pure sine-wave FFT spike!)
    float zone_n    = mk_fbm_tile(uv_flow, int2(2, 2), 4, 0.55f, s + 281u);
    float zone_n2   = mk_fbm_tile(uv_flow + float2(0.41f, 0.23f), int2(3, 3), 4, 0.54f, s + 293u);
    float rose_band = smoothstep(0.36f, 0.66f, zone_n) * smoothstep(0.84f, 0.52f, zone_n);
    float dorsal_z  = smoothstep(0.48f, 0.78f, zone_n2);
    float silver_z  = saturate(1.0f - dorsal_z * 0.65f - rose_band * 0.55f);

    // Deep biological trout chromatophore palette (rich dynamic range matching ref_fish_scales.jpg)
    float3 col_silver_cyan = float3(0.14f, 0.25f, 0.38f), col_rose_lateral = float3(0.34f, 0.058f, 0.055f);
    float3 col_olive_dorsal = float3(0.024f, 0.034f, 0.016f), col_pearl_glint = float3(0.95f, 0.98f, 1.00f);
    float3 col_melanin = float3(0.015f, 0.015f, 0.017f);

    float w_silv = 0.08f + 1.10f * silver_z, w_rose = 1.25f * rose_band, w_dors = 1.65f * dorsal_z;
    float3 base_col = (col_silver_cyan * w_silv + col_rose_lateral * w_rose + col_olive_dorsal * w_dors)
                    / max(w_silv + w_rose + w_dors, 1e-4f);
    base_col *= lerp(0.26f, 1.88f, flank_var);
    base_col *= lerp(0.74f, 1.28f, dermis_gran);

    // View-dependent guanine structural iridescence + selective bright pearlescent scale glints
    float3 irid_tint = fs_guanine_iridescence(sc.tilt_ndotv, sc.film_phase + zone_n * 0.45f, irid);
    float3 alb = base_col * irid_tint;

    alb *= lerp(0.50f, 1.62f, sc.cell_rnd.x);
    alb *= lerp(float3(0.85f, 0.99f, 1.15f), float3(1.15f, 0.94f, 0.85f), sc.cell_hue);
    // Selective bright wet pearlescent glints on convex crowns & thin distal rims (high dynamic range!)
    float pearl_flash = pow(saturate(sc.crown * sc.cell_rnd.y), 2.6f) * 0.84f + sc.rim_glint * 0.58f;
    alb  = lerp(alb, col_pearl_glint, saturate(pearl_flash) * (0.52f + 0.48f * irid));
    alb *= lerp(0.95f, 1.05f, sc.circuli);
    alb *= lerp(0.95f, 1.05f, sc.radii);
    alb *= lerp(0.84f, 1.16f, micro_sheen);

    // Translucent subsurface scattering glow through paper-thin distal scale margin
    float3 sss_tint = lerp(float3(0.75f, 0.88f, 0.96f), float3(0.95f, 0.48f, 0.46f), saturate(rose_band * 0.85f + 0.22f));
    alb = lerp(alb, sss_tint * 0.74f, sc.rim_glint * 0.38f);

    // Delicate crescent self-shadowing beneath overhanging scale rim (organic depth)
    alb *= lerp(1.0f, 0.58f, sc.crescent_sh * 0.78f);

    // Organic dark melanin speckles (seen beneath translucent wet mucus film)
    float spot = fs_melanin_spots(uv_flow, saturate(dorsal_z * 0.95f + rose_band * 0.40f), s);
    alb = lerp(alb, col_melanin, spot * 0.90f);

    // Metric height (mm): delicate 0.45-0.80 mm scale step + organic curved flank contour + wet micro-relief
    float h_mm = (body_wave - 0.5f) * 2.15f
               + (flank_var - 0.5f) * 0.65f
               + sc.height_mm
               + (mucus_film - 0.5f) * 0.22f
               + (dermis_gran - 0.5f) * 0.14f
               + (micro_sheen - 0.5f) * 0.07f;

    // Wet mucus clearcoat optical finish: roughness [0.08, 0.18], F0 = 0.04 (metallic == 0.0)
    float base_rough = lerp(0.148f, 0.085f, saturate(sc.crown * 0.82f + sc.rim_glint * 0.28f));
    base_rough += sc.crescent_sh * 0.022f
                + (1.0f - sc.circuli) * 0.014f
                + (mucus_film - 0.5f) * 0.028f
                + (micro_sheen - 0.5f) * 0.014f
                + spot * 0.016f;
    float rough = clamp(lerp(base_rough + 0.016f, base_rough - 0.012f, wet), 0.08f, 0.18f);

    // Organic crescent contact AO & cavity self-shadowing under overhanging scale rims
    float ao = clamp(1.0f - sc.crescent_sh * 0.45f - (1.0f - sc.circuli) * 0.04f, 0.56f, 1.0f);
    float cavity = saturate(sc.crescent_sh * 0.74f);

    MaterialEvalOut o = mk_zero_eval_out();
    o.height_mm = h_mm;
    o.albedo    = alb;
    o.roughness = rough;
    o.metallic  = 0.0f;
    o.ao        = ao;
    o.cavity    = cavity;
    o.porosity  = 0.10f;
    o.albedo *= lerp(1.0f, 0.90f, wet * 0.35f);
    return mk_clamp_pbr(o);
}

MaterialEvalOut evalFishScales(float2 uv, MaterialEcoTraits eco) {
    return fs_eval_core(uv, float2(0.0f, 1.0f), 0.82f, eco);
}

MaterialEvalOut evalFishScales(float2 uv, uint seed) {
    return fs_eval_core(uv, float2(0.0f, 1.0f), 0.82f, defaultFishScalesEcoTraits(seed));
}

MaterialEvalOut evalFishScalesFlow(float2 uv, float2 flow_dir, float iridescence, uint seed) {
    return fs_eval_core(uv, flow_dir, iridescence, defaultFishScalesEcoTraits(seed));
}
