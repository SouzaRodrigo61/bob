#pragma once
// =============================================================================
// Bob MatPipe Real-Time Bekker-Wong Soil Deformation & Procedural Sole Profiles
// License: MIT (clean-room implementation, zero external dependencies).
// Targets: Metal MSL (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows).
//
// Regimes: 0=rigid, 1=elastic, 2=granular, 3=cohesive
// SoleProfiles: 1=SOLE_BOOT_LUGGED, 2=SOLE_HORSESHOE, 3=SOLE_WAGON_WHEEL, 4=SOLE_AVIAN_CLAW
// Exact rigid invariant: regime==0 || P_kpa <= eff_yield_kpa => sinkage_mm == 0.0
// =============================================================================

#include "material_kit.slang"

static const uint DS_REGIME_RIGID    = 0u;
static const uint DS_REGIME_ELASTIC  = 1u;
static const uint DS_REGIME_GRANULAR = 2u;
static const uint DS_REGIME_COHESIVE = 3u;

static const uint SOLE_NONE        = 0u;
static const uint SOLE_BOOT_LUGGED = 1u;
static const uint SOLE_HORSESHOE   = 2u;
static const uint SOLE_WAGON_WHEEL = 3u;
static const uint SOLE_AVIAN_CLAW  = 4u;

struct ContactLoad {
    float mass_kg;          // applied load in kg (e.g. 30 child, 110 warrior, 250 hoof, 400 wheel)
    float contact_area_cm2; // contact footprint area in cm^2 (e.g. 220 boot, 95 hoof, 65 iron rim)
    float impact_factor;    // 1.0 standing, 1.35 walking, 2.2 running/jumping
    uint  sole_profile;     // SOLE_BOOT_LUGGED..SOLE_AVIAN_CLAW
};

struct DeformParams {
    uint  regime;           // 0=rigid, 1=elastic, 2=granular, 3=cohesive
    float yield_stress_kpa; // dry yield limit in kPa (granite=80000, snow=12, mud=18, sand=28)
    float stiffness_kpa;    // Bekker-Wong deformation modulus in kPa
    float plasticity;       // [0, 1] permanent plastic fraction
    float recovery_rate;    // [0, 1] elastic/wind rebound rate (moss >0.5, mud <0.05)
    float max_indent_mm;    // physical cap on indentation depth in mm
    float rim_volume_ratio; // [0, 1] displaced volume conservation pushing lateral rim
    float compact_darken;   // [0.35, 1.0] compacted trough albedo multiplier
    float wetness;          // [0, 1] coupled surface wetness softening porous soils
    float porosity;         // [0, 1] coupled material porosity
    uint  stamp_mode;       // 0=none, 1=boot, 2=horseshoe, 3=wagon, 4=avian, 10=boot_compare, 11=mud_showcase
    float track_gauge;      // normalized UV spacing for wagon wheel ruts
    uint  seed;             // deterministic PRNG seed
};

DeformParams ds_default_params(uint seed) {
    DeformParams p;
    p.regime = DS_REGIME_RIGID; p.yield_stress_kpa = 80000.0f; p.stiffness_kpa = 250000.0f;
    p.plasticity = 0.0f; p.recovery_rate = 0.0f; p.max_indent_mm = 0.0f;
    p.rim_volume_ratio = 0.0f; p.compact_darken = 1.0f; p.wetness = 0.0f; p.porosity = 0.5f;
    p.stamp_mode = 0u; p.track_gauge = 0.44f; p.seed = seed;
    return p;
}

float ds_compute_pressure_kpa(ContactLoad load) {
    float area_m2 = max(load.contact_area_cm2, 1.0f) * 1e-4f;
    return (max(load.mass_kg, 0.0f) * 9.81f * max(load.impact_factor, 0.0f)) / area_m2 / 1000.0f;
}

// Bekker-Wong real sinkage depth (mm) with wetness softening and exact rigid invariant.
float ds_compute_sinkage_mm(DeformParams p, ContactLoad load, out float out_rim_mm) {
    out_rim_mm = 0.0f;
    if (p.regime == DS_REGIME_RIGID || p.plasticity <= 1e-6f || p.max_indent_mm <= 1e-6f) return 0.0f;
    float p_kpa = ds_compute_pressure_kpa(load);
    float wp = saturate(p.wetness) * saturate(p.porosity);
    bool porous_soil = (p.regime == DS_REGIME_GRANULAR || p.regime == DS_REGIME_COHESIVE);
    float eff_yield = p.yield_stress_kpa * (porous_soil ? max(1.0f - 0.68f * wp, 0.25f) : 1.0f);
    float eff_stiff = max(p.stiffness_kpa * (porous_soil ? max(1.0f - 0.60f * wp, 0.28f) : 1.0f), 1.0f);
    if (p_kpa <= eff_yield) return 0.0f;
    float n_exp = (p.regime == DS_REGIME_GRANULAR) ? 0.92f : ((p.regime == DS_REGIME_ELASTIC) ? 0.72f : 0.85f);
    float raw_mm = 42.0f * pow((p_kpa - eff_yield) / eff_stiff, n_exp) * saturate(p.plasticity);
    float sink = min(p.max_indent_mm, raw_mm);
    out_rim_mm = sink * clamp(p.rim_volume_ratio, 0.0f, 0.85f);
    return sink;
}

static float ds_wrap_delta(float a, float b) {
    float d = frac(a) - frac(b);
    return (d > 0.5f) ? (d - 1.0f) : ((d < -0.5f) ? (d + 1.0f) : d);
}

static float ds_sd_seg(float2 p, float2 a, float2 b) {
    float2 pa = p - a, ba = b - a;
    return length(pa - ba * saturate(dot(pa, ba) / max(dot(ba, ba), 1e-6f)));
}

static float ds_sd_rbox(float2 p, float2 b, float r) {
    float2 q = abs(p) - b + float2(r);
    return length(max(q, float2(0.0f))) + min(max(q.x, q.y), 0.0f) - r;
}

// 1. SOLE_BOOT_LUGGED: anatomical forefoot + raised medial arch + separated heel + crisp tread lugs.
// Returns float3(trough_depth_01, rim_01, lug_relief_01)
static float3 ds_eval_boot_lugged(float2 q) {
    // Forefoot: tapered toe box + wider ball, slight medial/lateral curve
    float2 qf = q - float2(0.003f * sin(q.y * 22.0f), 0.036f);
    float d_fore = (length(qf / float2(0.038f, 0.056f)) - 1.0f) * 0.038f;
    // Separated squared-round heel block
    float d_heel = ds_sd_rbox(q - float2(-0.002f, -0.056f), float2(0.030f, 0.030f), 0.012f);
    // Narrow recessed waist / raised medial arch bridge (shifted laterally)
    float d_arch = ds_sd_rbox(q - float2(0.009f, -0.014f), float2(0.018f, 0.022f), 0.008f);
    float d_sole = min(min(d_fore, d_heel), d_arch);

    float fore_m = smoothstep(0.006f, -0.009f, d_fore);
    float heel_m = smoothstep(0.006f, -0.009f, d_heel);
    float arch_m = smoothstep(0.006f, -0.008f, d_arch);
    // Raised medial arch depresses much less (~0.28x) than heel (1.0x) and ball (0.95x)
    float base_depth = max(max(fore_m * 0.94f, heel_m * 1.0f), arch_m * 0.28f);

    // Crisp chevron / transverse traction lugs inside forefoot and heel
    float lug_wave = sin((q.y * 145.0f) + abs(q.x) * 42.0f);
    float lug_bar  = smoothstep(-0.15f, 0.45f, lug_wave);
    float edge_in  = smoothstep(-0.003f, -0.012f, min(d_fore, d_heel));
    float lugs     = lerp(0.76f, 1.0f, lug_bar) * edge_in + (1.0f - edge_in) * 0.92f;
    float trough   = base_depth * lerp(1.0f, lugs, max(fore_m, heel_m));

    float rx = (d_sole - 0.014f) / 0.013f;
    float rim = exp(-rx * rx) * smoothstep(-0.002f, 0.007f, d_sole);
    return float3(saturate(trough), saturate(rim), lug_bar * edge_in);
}

// 2. SOLE_HORSESHOE: narrow U-shaped iron rim + open center + 6 nail recesses.
static float3 ds_eval_horseshoe(float2 q) {
    float r = length(q / float2(0.92f, 1.05f));
    float d_ring = abs(r - 0.044f) - 0.0095f;
    // Open heel gap at q.y < -0.036
    float d_open = -(q.y + 0.036f);
    float d_u = max(d_ring, d_open);
    float trough = smoothstep(0.004f, -0.005f, d_u);
    // 6 small nail-head recesses along the iron shoe U
    float ang = atan2(q.y, q.x);
    float nail = pow(saturate(cos(ang * 6.0f)), 10.0f) * smoothstep(0.003f, -0.003f, abs(r - 0.044f) - 0.003f) * step(-0.025f, q.y);
    trough = saturate(trough * 0.88f + nail * 0.25f);
    float rx = (d_u - 0.011f) / 0.010f;
    float rim = exp(-rx * rx) * smoothstep(-0.001f, 0.005f, d_u);
    return float3(trough, saturate(rim), nail);
}

// 3. SOLE_AVIAN_CLAW: 3 diverging front toes + 1 rear hallux toe + plantar pad.
static float3 ds_eval_avian_claw(float2 q) {
    float d1 = ds_sd_seg(q, float2(0.0f, 0.0f), float2( 0.000f,  0.044f)) - 0.0042f;
    float d2 = ds_sd_seg(q, float2(0.0f, 0.0f), float2(-0.024f,  0.034f)) - 0.0038f;
    float d3 = ds_sd_seg(q, float2(0.0f, 0.0f), float2( 0.024f,  0.034f)) - 0.0038f;
    float d4 = ds_sd_seg(q, float2(0.0f, 0.0f), float2( 0.000f, -0.022f)) - 0.0036f;
    float d_pad = length(q) - 0.0085f;
    float d = min(min(min(d1, d2), min(d3, d4)), d_pad);
    float trough = smoothstep(0.0035f, -0.0035f, d);
    float rx = (d - 0.0075f) / 0.0065f;
    float rim = exp(-rx * rx) * smoothstep(-0.001f, 0.003f, d);
    return float3(saturate(trough), saturate(rim), 0.0f);
}

static void ds_apply_depth(inout MaterialEvalOut m, float trough, float rim, float sink_mm, float rim_mm, DeformParams p) {
    if (sink_mm <= 1e-6f || (trough <= 1e-6f && rim <= 1e-6f)) return;
    float tr = saturate(trough), rm = saturate(rim);
    m.height_mm += rm * rim_mm - tr * sink_mm;
    float depth_norm = saturate(sink_mm / max(p.max_indent_mm, 1.0f));
    float darken = lerp(1.0f, clamp(p.compact_darken, 0.35f, 1.0f), tr * (0.35f + 0.65f * depth_norm));
    m.albedo = clamp(m.albedo * darken, float3(0.015f), float3(0.98f));
    float r_comp = max(m.roughness * 0.60f, 0.14f);
    m.roughness = clamp(lerp(m.roughness, r_comp, tr * depth_norm) + rm * 0.05f * depth_norm, 0.04f, 1.0f);
    m.cavity = saturate(m.cavity + tr * 0.60f * depth_norm);
    m.ao     = saturate(m.ao * (1.0f - tr * 0.34f * depth_norm));
}

void ds_apply_wagon_rut(inout MaterialEvalOut m, float2 uv01, DeformParams p, ContactLoad load) {
    float rim_mm = 0.0f;
    float sink_mm = ds_compute_sinkage_mm(p, load, rim_mm);
    if (sink_mm <= 1e-6f) return;
    float2 uv = frac(uv01);
    float gauge = clamp(p.track_gauge, 0.22f, 0.65f);
    float meander = sin(uv.y * MK_TAU + float(p.seed & 31u) * 0.21f) * 0.014f;
    float d = min(abs(ds_wrap_delta(uv.x, frac(0.14f + meander))),
                  abs(ds_wrap_delta(uv.x, frac(0.14f + gauge + meander))));
    float half_w = 0.044f; // narrow iron-rimmed wagon wheel
    float strake = 0.88f + 0.12f * smoothstep(-0.2f, 0.6f, sin(uv.y * MK_TAU * 18.0f));
    float trough = (1.0f - smoothstep(half_w * 0.45f, half_w * 1.10f, d)) * strake;
    float rx = (d - half_w * 1.48f) / (half_w * 0.48f);
    float rim = exp(-rx * rx) * smoothstep(half_w * 0.70f, half_w * 1.05f, d);
    ds_apply_depth(m, trough, rim, min(sink_mm, 34.0f), min(rim_mm, 12.0f), p);
}

void ds_apply_footprint(inout MaterialEvalOut m, float2 uv01, DeformParams p, ContactLoad load, float2 center_uv, float angle_rad, float mirror_x) {
    float rim_mm = 0.0f;
    float sink_mm = ds_compute_sinkage_mm(p, load, rim_mm);
    if (sink_mm <= 1e-6f) return;
    float2 d_uv = float2(ds_wrap_delta(uv01.x, center_uv.x), ds_wrap_delta(uv01.y, center_uv.y));
    float2 loc = mk_rot2(d_uv, angle_rad);
    loc.x *= mirror_x;
    float3 res = (load.sole_profile == SOLE_HORSESHOE) ? ds_eval_horseshoe(loc)
               : ((load.sole_profile == SOLE_AVIAN_CLAW) ? ds_eval_avian_claw(loc) : ds_eval_boot_lugged(loc));
    float edge_n = 0.88f + 0.24f * mk_fbm_tile(uv01, int2(14, 14), 2, 0.5f, p.seed + 419u);
    ds_apply_depth(m, res.x, res.y * edge_n, sink_mm, rim_mm, p);
}

void ds_apply_deform(inout MaterialEvalOut m, float2 uv01, DeformParams p) {
    if (p.regime == DS_REGIME_RIGID || p.plasticity <= 1e-6f || p.stamp_mode == 0u) return;
    if (p.stamp_mode == 10u) {
        // Side-by-side comparison dead-center in closeup view: LEFT = 30 kg child vs RIGHT = 110 kg warrior
        ContactLoad light_boot = { 30.0f, 220.0f, 1.35f, SOLE_BOOT_LUGGED };
        ContactLoad heavy_boot = { 110.0f, 220.0f, 1.35f, SOLE_BOOT_LUGGED };
        ds_apply_footprint(m, uv01, p, light_boot, float2(0.19f, 0.28f),  0.08f, -1.0f);
        ds_apply_footprint(m, uv01, p, heavy_boot, float2(0.37f, 0.28f), -0.08f,  1.0f);
        ds_apply_footprint(m, uv01, p, light_boot, float2(0.19f, 0.76f),  0.06f, -1.0f);
        ds_apply_footprint(m, uv01, p, heavy_boot, float2(0.37f, 0.76f), -0.06f,  1.0f);
    } else if (p.stamp_mode == 11u) {
        // Mud showcase dead-center: wagon wheel rut (left) + 110 kg lugged boot (center) + 250 kg horseshoe (right)
        ContactLoad wheel = { 400.0f, 65.0f, 1.15f, SOLE_WAGON_WHEEL };
        ContactLoad boot  = { 110.0f, 220.0f, 1.35f, SOLE_BOOT_LUGGED };
        ContactLoad hoof  = { 250.0f, 95.0f, 1.40f, SOLE_HORSESHOE };
        ds_apply_wagon_rut(m, uv01, p, wheel);
        ds_apply_footprint(m, uv01, p, boot, float2(0.28f, 0.27f), -0.10f, 1.0f);
        ds_apply_footprint(m, uv01, p, hoof, float2(0.41f, 0.34f),  0.18f, 1.0f);
        ds_apply_footprint(m, uv01, p, hoof, float2(0.40f, 0.16f), -0.14f, 1.0f);
    } else if (p.stamp_mode == 3u) {
        ContactLoad wheel = { 400.0f, 65.0f, 1.15f, SOLE_WAGON_WHEEL };
        ds_apply_wagon_rut(m, uv01, p, wheel);
    } else {
        uint prof = (p.stamp_mode == 2u) ? SOLE_HORSESHOE : ((p.stamp_mode == 4u) ? SOLE_AVIAN_CLAW : SOLE_BOOT_LUGGED);
        ContactLoad load = (prof == SOLE_HORSESHOE) ? ContactLoad(250.0f, 95.0f, 1.40f, prof)
                         : ((prof == SOLE_AVIAN_CLAW) ? ContactLoad(3.5f, 14.0f, 1.25f, prof)
                                                      : ContactLoad(85.0f, 220.0f, 1.35f, prof));
        for (int i = 0; i < 4; ++i) {
            float side = (i % 2 == 0) ? -1.0f : 1.0f;
            ds_apply_footprint(m, uv01, p, load, float2(0.48f + side * 0.09f, frac((float(i) + 0.5f) * 0.25f)), side * -0.14f, side);
        }
    }
}

void ds_height_blend_overlay(inout MaterialEvalOut base_m, MaterialEvalOut over_m, float mask_raw, float h_min_mm, float h_span_mm, float rim_mm) {
    float m = saturate(mask_raw);
    float hA = saturate((base_m.height_mm - h_min_mm) / max(h_span_mm, 1e-3f));
    float hB = saturate((over_m.height_mm - h_min_mm) / max(h_span_mm, 1e-3f));
    float c = 0.055f;
    float wB = (m <= 1e-6f) ? 0.0f : ((m >= 1.0f - 1e-6f) ? 1.0f : smoothstep(-c, c, lerp(-0.5f - c, 0.5f + c, m) + 0.5f * (hB - hA)));
    float contact_ao = 1.0f - smoothstep(0.01f, 0.18f, wB) * (1.0f - smoothstep(0.28f, 0.62f, wB)) * 0.48f;
    base_m.albedo = lerp(base_m.albedo, over_m.albedo, wB); base_m.roughness = lerp(base_m.roughness, over_m.roughness, wB);
    base_m.height_mm = lerp(base_m.height_mm, over_m.height_mm, wB) + smoothstep(0.15f, 0.85f, wB) * max(rim_mm, 0.0f);
    base_m.ao = saturate(lerp(base_m.ao, over_m.ao, wB) * contact_ao); base_m.cavity = lerp(base_m.cavity, over_m.cavity, wB);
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
