#pragma once
// =============================================================================
// Bob MatPipe Real-Time Plastic Surface Deformation (deform_stamp.slang)
// License: MIT (clean-room implementation, zero external dependencies).
// Targets: Metal MSL (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows).
//
// Sculpted physical depressions (wagon ruts, footprints/hoofprints) over ANY
// F_v2/F_v3 MaterialEvalOut:
//   - Plastic indentation proportional to plasticity * max_indent_mm
//   - Lateral displaced rim berm proportional to plasticity * rim_push_mm
//   - Compaction albedo darkening (compact_darken) + trough roughness drop
//   - Exact rigid invariant: plasticity == 0.0 preserves MaterialEvalOut bit-for-bit
// =============================================================================

#include "material_kit.slang"

struct DeformParams {
    float plasticity;      // [0, 1] 0.0 = rigid (stone/ceramic), >0 = deformable
    float max_indent_mm;   // maximum plastic depression depth in mm
    float rim_push_mm;     // lateral displaced soil/snow berm height in mm
    float recovery_rate;   // [0, 1] recovery rate (wind/snowfall/elastic rebound)
    float compact_darken;  // [0.35, 1.0] compacted trough albedo multiplier
    uint  stamp_mode;      // 0 = none, 1 = wagon_rut, 2 = footprint, 3 = both
    float track_gauge;     // normalized UV spacing between parallel wagon ruts
    uint  seed;            // deterministic seed
};

DeformParams ds_default_params(uint seed) {
    DeformParams p;
    p.plasticity     = 0.0f;
    p.max_indent_mm  = 0.0f;
    p.rim_push_mm    = 0.0f;
    p.recovery_rate  = 0.0f;
    p.compact_darken = 1.0f;
    p.stamp_mode     = 0u;
    p.track_gauge    = 0.44f;
    p.seed           = seed;
    return p;
}

static float ds_wrap_delta(float a, float b) {
    float d = frac(a) - frac(b);
    if (d >  0.5f) d -= 1.0f;
    if (d < -0.5f) d += 1.0f;
    return d;
}

static void ds_apply_plastic_response(
    inout MaterialEvalOut m,
    float trough,
    float rim,
    DeformParams p
) {
    float pl = saturate(p.plasticity);
    float tr = saturate(trough) * pl;
    float rm = saturate(rim) * pl;
    if (tr <= 1e-6f && rm <= 1e-6f) return;

    float indent_mm = tr * max(p.max_indent_mm, 0.0f);
    float berm_mm   = rm * max(p.rim_push_mm, 0.0f);
    m.height_mm += berm_mm - indent_mm;

    float darken = clamp(p.compact_darken, 0.35f, 1.0f);
    m.albedo = clamp(m.albedo * lerp(1.0f, darken, tr), float3(0.015f), float3(0.98f));

    // Compacted trough packs smoother (lower roughness); displaced berm is slightly rougher
    float r_comp = max(m.roughness * 0.62f, 0.16f);
    float r_out  = lerp(m.roughness, r_comp, tr);
    r_out = clamp(r_out + rm * 0.055f, 0.04f, 1.0f);
    m.roughness = r_out;

    m.cavity = saturate(m.cavity + tr * 0.55f);
    m.ao     = saturate(m.ao * (1.0f - tr * 0.28f));
}

// 1. Parallel wagon wheel ruts along V with subtle organic meander and bilateral displaced berms.
void ds_apply_wagon_rut(inout MaterialEvalOut m, float2 uv01, DeformParams p) {
    if (p.plasticity <= 1e-6f || p.max_indent_mm <= 1e-6f) return;

    float2 uv = frac(uv01);
    float gauge = clamp(p.track_gauge, 0.22f, 0.65f);
    float meander = sin(uv.y * MK_TAU + float(p.seed & 31u) * 0.21f) * 0.022f
                  + (mk_fbm_tile(float2(0.25f, uv.y), int2(2, 4), 2, 0.5f, p.seed + 73u) - 0.5f) * 0.024f;
    float u_left  = frac(0.5f - 0.5f * gauge + meander);
    float u_right = frac(0.5f + 0.5f * gauge + meander);

    float d_left  = abs(ds_wrap_delta(uv.x, u_left));
    float d_right = abs(ds_wrap_delta(uv.x, u_right));
    float d = min(d_left, d_right);

    float half_w = 0.072f;
    float wobble = (mk_fbm_tile(uv, int2(4, 8), 2, 0.5f, p.seed + 137u) - 0.5f) * 0.014f;
    float dw = max(d + wobble, 0.0f);

    // Flat-bottomed U-shaped wheel trough + subtle longitudinal wheel-pressure ripples
    float press_var = 0.86f + 0.14f * sin(uv.y * MK_TAU * 6.0f + float(p.seed & 15u));
    float trough = (1.0f - smoothstep(half_w * 0.42f, half_w * 1.12f, dw)) * press_var;

    // Displaced lateral berm peaking just outside wheel wall
    float rim_c = half_w * 1.42f;
    float rim_s = half_w * 0.44f;
    float rim_x = (dw - rim_c) / rim_s;
    float rim   = exp(-rim_x * rim_x) * (1.0f - smoothstep(0.0f, half_w * 0.85f, half_w * 0.85f - dw));

    ds_apply_plastic_response(m, trough, rim, p);
}

// Signed distance to a stylized boot/sole footprint in local centered coordinates.
static float ds_boot_sdf(float2 q) {
    // Forefoot oval (y > 0) + heel oval (y < 0), smoothly blended
    float2 q_fore = (q - float2(0.0f,  0.026f)) / float2(0.032f, 0.044f);
    float2 q_heel = (q - float2(0.0f, -0.034f)) / float2(0.024f, 0.028f);
    float d_fore  = (length(q_fore) - 1.0f) * 0.032f;
    float d_heel  = (length(q_heel) - 1.0f) * 0.024f;
    float k = 0.014f;
    float h = saturate(0.5f + 0.5f * (d_heel - d_fore) / k);
    return lerp(d_heel, d_fore, h) - k * h * (1.0f - h);
}

// 2. Alternating left/right footprints along V with displaced rim push.
void ds_apply_footprint(inout MaterialEvalOut m, float2 uv01, DeformParams p) {
    if (p.plasticity <= 1e-6f || p.max_indent_mm <= 1e-6f) return;

    float2 uv = frac(uv01);
    float trough_acc = 0.0f;
    float rim_acc    = 0.0f;

    // 4 alternating strides per periodic tile along V, centered in [0.15..0.85] for clear framing
    for (int i = 0; i < 6; ++i) {
        float side = (i % 2 == 0) ? -1.0f : 1.0f;
        float h1 = mk_hash21(int2(i, 11), p.seed + 211u);
        float h2 = mk_hash21(int2(i, 29), p.seed + 307u);
        float cu = frac(0.46f + side * 0.088f + (h1 - 0.5f) * 0.022f);
        float cv = frac((float(i) + 0.35f) * (1.0f / 6.0f) + (h2 - 0.5f) * 0.020f);

        float2 d_uv = float2(ds_wrap_delta(uv.x, cu), ds_wrap_delta(uv.y, cv));
        float ang = side * -0.15f + (h1 - 0.5f) * 0.08f;
        float2 loc = mk_rot2(d_uv, ang);
        // Mirror slight sole asymmetry for left/right foot
        loc.x *= side;

        float sd = ds_boot_sdf(loc);
        // Deeper at heel and ball of foot
        float weight_prof = 0.78f + 0.22f * smoothstep(0.01f, 0.045f, abs(loc.y));
        float tr = smoothstep(0.008f, -0.020f, sd) * weight_prof;

        // Displaced rim ridge around the perimeter of the print
        float rx = (sd - 0.015f) / 0.013f;
        float rm = exp(-rx * rx) * smoothstep(-0.004f, 0.006f, sd);

        trough_acc = max(trough_acc, tr);
        rim_acc    = max(rim_acc, rm);
    }

    // Subtle granular edge breakup so rims look like real displaced soil/snow
    float edge_n = 0.85f + 0.30f * mk_fbm_tile(uv, int2(12, 12), 2, 0.5f, p.seed + 419u);
    ds_apply_plastic_response(m, trough_acc, rim_acc * edge_n, p);
}

// Height-driven overlay blend + contact AO rim (matches surface_blend.slang math, zero global buffer shift).
void ds_height_blend_overlay(
    inout MaterialEvalOut base_m,
    MaterialEvalOut over_m,
    float mask_raw,
    float h_min_mm,
    float h_span_mm,
    float rim_mm
) {
    float m = saturate(mask_raw);
    float hA = saturate((base_m.height_mm - h_min_mm) / max(h_span_mm, 1e-3f));
    float hB = saturate((over_m.height_mm - h_min_mm) / max(h_span_mm, 1e-3f));
    float c = 0.055f;
    float wB = (m <= 1e-6f) ? 0.0f : ((m >= 1.0f - 1e-6f) ? 1.0f : smoothstep(-c, c, lerp(-0.5f - c, 0.5f + c, m) + 0.5f * (hB - hA)));
    float outer = smoothstep(0.01f, 0.18f, wB) * (1.0f - smoothstep(0.28f, 0.62f, wB));
    float contact_ao = 1.0f - outer * 0.48f;
    float step_mm = smoothstep(0.15f, 0.85f, wB) * max(rim_mm, 0.0f);
    base_m.albedo    = lerp(base_m.albedo, over_m.albedo, wB);
    base_m.roughness = lerp(base_m.roughness, over_m.roughness, wB);
    base_m.height_mm = lerp(base_m.height_mm, over_m.height_mm, wB) + step_mm;
    base_m.ao        = saturate(lerp(base_m.ao, over_m.ao, wB) * contact_ao);
    base_m.cavity    = lerp(base_m.cavity, over_m.cavity, wB);
}

void ds_apply_deform(inout MaterialEvalOut m, float2 uv01, DeformParams p) {
    if (p.plasticity <= 1e-6f || p.max_indent_mm <= 1e-6f || p.stamp_mode == 0u) return;
    if (p.stamp_mode == 1u || p.stamp_mode == 3u) {
        ds_apply_wagon_rut(m, uv01, p);
    }
    if (p.stamp_mode == 2u || p.stamp_mode == 3u) {
        ds_apply_footprint(m, uv01, p);
    }
}

#ifndef MAT_PIPE_NO_STANDALONE_ENTRY
[shader("compute")]
[numthreads(1, 1, 1)]
void evalDeformStampBatch(
    uint3 tid : SV_DispatchThreadID,
    uniform DeformParams params,
    StructuredBuffer<float2> inUvs,
    RWStructuredBuffer<MaterialEvalOut> ioSamples
) {
    uint idx = tid.x;
    MaterialEvalOut m = ioSamples[idx];
    ds_apply_deform(m, inUvs[idx], params);
    ioSamples[idx] = m;
}
#endif
