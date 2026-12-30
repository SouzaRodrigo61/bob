#pragma once
// =============================================================================
// Bob MatPipe R3 Bekker-Wong Deformation, Angle of Repose & ContactStampBuffer
// License: MIT (clean-room implementation, zero external dependencies).
// Targets: Metal MSL (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows).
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

// Canonical 48-byte aligned dynamic stamp shared with Foliage (ground_interaction.slang).
struct ContactStamp {
    float3 world_pos;         // world-space XZ center (meters)
    uint   sole_type;         // SOLE_BOOT_LUGGED..SOLE_AVIAN_CLAW
    float  mass_kg;           // applied load (kg)
    float  contact_area_cm2;  // contact footprint area (cm^2)
    float  impact_factor;     // 1.0 standing, 1.35 walking, 2.2 running
    float  heading;           // yaw angle (radians)
    float  age_s;             // elapsed seconds since contact
    float  _pad0;
    float  _pad1;
    float  _pad2;
};

struct ContactLoad {
    float mass_kg;
    float contact_area_cm2;
    float impact_factor;
    uint  sole_profile;
};

struct DeformParams {
    uint  regime;              // 0=rigid, 1=elastic, 2=granular, 3=cohesive
    float yield_stress_kpa;    // dry yield limit (kPa)
    float stiffness_kpa;       // Bekker-Wong modulus (kPa)
    float plasticity;          // [0, 1]
    float recovery_rate;       // [0, 1] temporal rebound/erosion rate
    float max_indent_mm;       // physical indentation cap (mm)
    float rim_volume_ratio;    // [0, 1] displaced volume conservation
    float compact_darken;      // [0.35, 1.0] compacted trough albedo mult
    float angle_of_repose_deg; // [20, 90] sand~33, snow~40, cohesive mud~72
    float wetness;             // [0, 1]
    float porosity;            // [0, 1]
    uint  stamp_mode;          // 0=none, 1=boot, 2=horseshoe, 3=wagon, 4=avian, 10=boot_compare, 11=mud_showcase, 12=sand_repose
    float track_gauge;
    uint  seed;
};

DeformParams ds_default_params(uint seed) {
    DeformParams p;
    p.regime = DS_REGIME_RIGID; p.yield_stress_kpa = 80000.0f; p.stiffness_kpa = 250000.0f;
    p.plasticity = 0.0f; p.recovery_rate = 0.0f; p.max_indent_mm = 0.0f;
    p.rim_volume_ratio = 0.0f; p.compact_darken = 1.0f; p.angle_of_repose_deg = 90.0f;
    p.wetness = 0.0f; p.porosity = 0.5f; p.stamp_mode = 0u; p.track_gauge = 0.44f; p.seed = seed;
    return p;
}

float ds_compute_pressure_kpa(ContactLoad load) {
    float area_m2 = max(load.contact_area_cm2, 1.0f) * 1e-4f;
    return (max(load.mass_kg, 0.0f) * 9.81f * max(load.impact_factor, 0.0f)) / area_m2 / 1000.0f;
}

float ds_temporal_decay(float age_s, float recovery_rate) {
    return exp(-max(age_s, 0.0f) * max(recovery_rate, 0.0f) * 0.25f);
}

// Slump factor [0..1] from physical angle of repose: 72deg mud -> ~0.0, 40deg snow -> ~0.58, 33deg sand -> ~0.95.
float ds_repose_slump(float angle_of_repose_deg) {
    float rad = radians(clamp(angle_of_repose_deg, 20.0f, 89.0f));
    float inv_tan = 1.0f / max(tan(rad), 0.35f);
    return saturate((inv_tan - 0.32f) / 1.22f);
}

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

// 3-octave organic clod/crumble modulation so pushed rims never look like smooth donuts.
static float ds_rim_crumble_noise(float2 uv01, uint seed) {
    float c1 = mk_fbm_tile(uv01, int2(14, 14), 2, 0.52f, seed + 503u);
    float c2 = mk_fbm_tile(uv01, int2(32, 32), 2, 0.55f, seed + 607u);
    float c3 = mk_vnoise_tile(uv01, int2(64, 64), seed + 709u);
    return saturate(c1 * 0.48f + c2 * 0.34f + c3 * 0.18f);
}

// 1. SOLE_BOOT_LUGGED with physical angle-of-repose slumping & organic edge breakup.
static float3 ds_eval_boot_lugged(float2 q, float slump, float2 uv01, uint seed) {
    // Organic wall jitter breaks CNC perfection on snow/sand/mud
    float edge_jit = (mk_fbm_tile(uv01, int2(28, 28), 2, 0.55f, seed + 733u) - 0.5f) * lerp(0.0045f, 0.011f, slump);
    float widen = slump * 0.014f;
    float2 qf = q - float2(0.003f * sin(q.y * 22.0f), 0.036f);
    float d_fore = (length(qf / float2(0.038f + widen * 0.5f, 0.056f + widen * 0.5f)) - 1.0f) * 0.038f + edge_jit;
    float d_heel = ds_sd_rbox(q - float2(-0.002f, -0.056f), float2(0.030f + widen * 0.35f, 0.030f + widen * 0.35f), 0.012f + slump * 0.006f) + edge_jit;
    float d_arch = ds_sd_rbox(q - float2(0.009f, -0.014f), float2(0.018f + widen * 0.3f, 0.022f), 0.008f + slump * 0.005f) + edge_jit;
    float d_sole = min(min(d_fore, d_heel), d_arch);

    // Wall bevel widens strictly with angle-of-repose slump (sand=33deg broad funnel, mud=72deg crisp wall)
    float bevel = lerp(0.006f, 0.020f, slump);
    float fore_m = smoothstep(bevel, -bevel * 1.15f, d_fore);
    float heel_m = smoothstep(bevel, -bevel * 1.15f, d_heel);
    float arch_m = smoothstep(bevel, -bevel, d_arch);
    float base_depth = max(max(fore_m * 0.94f, heel_m * 1.0f), arch_m * lerp(0.28f, 0.56f, slump));

    // Chevron traction lugs: crisp in cohesive mud (72deg), softly rounded in snow (40deg), slumped in dry sand (33deg)
    float lug_wave = sin((q.y * 145.0f) + abs(q.x) * 42.0f + edge_jit * 90.0f);
    float lug_soft = lerp(0.20f, 0.78f, slump);
    float lug_bar  = smoothstep(-lug_soft, lug_soft, lug_wave);
    float edge_in  = smoothstep(-0.002f, -0.011f - bevel * 0.35f, min(d_fore, d_heel));
    float lug_amp  = lerp(0.30f, 0.08f, slump * slump);
    float lugs     = lerp(1.0f - lug_amp, 1.0f, lug_bar) * edge_in + (1.0f - edge_in) * 0.94f;
    float trough   = base_depth * lerp(1.0f, lugs, max(fore_m, heel_m));

    float rim_c = lerp(0.013f, 0.026f, slump);
    float rim_w = lerp(0.012f, 0.022f, slump);
    float rx = (d_sole - rim_c) / rim_w;
    float rim = exp(-rx * rx) * smoothstep(-0.002f, 0.008f + slump * 0.008f, d_sole);
    return float3(saturate(trough), saturate(rim), saturate(4.0f * trough * (1.0f - trough)));
}

// 2. SOLE_HORSESHOE: U-shaped iron rim + open center + 6 nail recesses.
static float3 ds_eval_horseshoe(float2 q, float slump, float2 uv01, uint seed) {
    float edge_jit = (mk_fbm_tile(uv01, int2(32, 32), 2, 0.55f, seed + 811u) - 0.5f) * lerp(0.003f, 0.009f, slump);
    float r = length(q / float2(0.92f, 1.05f));
    float d_u = max(abs(r - 0.044f) - (0.0095f + slump * 0.005f), -(q.y + 0.036f)) + edge_jit;
    float bevel = lerp(0.0045f, 0.016f, slump);
    float trough = smoothstep(bevel, -bevel, d_u);
    float ang = atan2(q.y, q.x);
    float nail = pow(saturate(cos(ang * 6.0f)), 10.0f) * smoothstep(0.003f, -0.003f, abs(r - 0.044f) - 0.003f) * step(-0.025f, q.y);
    trough = saturate(trough * 0.90f + nail * 0.22f * (1.0f - slump));
    float rx = (d_u - lerp(0.011f, 0.020f, slump)) / lerp(0.010f, 0.018f, slump);
    float rim = exp(-rx * rx) * smoothstep(-0.001f, 0.006f, d_u);
    return float3(trough, saturate(rim), saturate(4.0f * trough * (1.0f - trough)));
}

// 3. SOLE_AVIAN_CLAW: 3 diverging front toes + 1 rear hallux toe + plantar pad.
static float3 ds_eval_avian_claw(float2 q, float slump) {
    float d1 = ds_sd_seg(q, float2(0.0f, 0.0f), float2( 0.000f,  0.044f)) - 0.0042f;
    float d2 = ds_sd_seg(q, float2(0.0f, 0.0f), float2(-0.024f,  0.034f)) - 0.0038f;
    float d3 = ds_sd_seg(q, float2(0.0f, 0.0f), float2( 0.024f,  0.034f)) - 0.0038f;
    float d4 = ds_sd_seg(q, float2(0.0f, 0.0f), float2( 0.000f, -0.022f)) - 0.0036f;
    float d = min(min(min(d1, d2), min(d3, d4)), length(q) - 0.0085f);
    float bevel = lerp(0.0035f, 0.010f, slump);
    float trough = smoothstep(bevel, -bevel, d);
    float rx = (d - 0.0075f) / 0.007f;
    float rim = exp(-rx * rx) * smoothstep(-0.001f, 0.004f, d);
    return float3(saturate(trough), saturate(rim), saturate(4.0f * trough * (1.0f - trough)));
}

// Eliminates stretched planar pebbles on steep footprint/rut walls via sheared soil/snow strata.
void ds_slope_shear_breakup(inout MaterialEvalOut m, float2 uv01, float wall_slope, float sink_mm, DeformParams p) {
    if (wall_slope <= 0.35f || sink_mm <= 1e-4f) return;
    float sw = smoothstep(0.35f, 0.68f, wall_slope);
    // Triplanar/height-driven sheared coordinates prevent planar pebble UV stretching
    float2 sh_uv = frac(float2(uv01.x * 1.8f + m.height_mm * 0.0095f, uv01.y * 1.8f - m.height_mm * 0.0095f));
    float shear_n = mk_fbm_tile(sh_uv, int2(18, 18), 3, 0.55f, p.seed + 919u);
    float scrape  = mk_vnoise_tile(float2(frac(uv01.x * 3.0f), frac(m.height_mm * 0.03f)), int2(24, 12), p.seed + 971u);
    // Replace stretched pebble albedo & relief with sheared compacted matrix matching substrate hue
    float luma = dot(m.albedo, float3(0.2126f, 0.7152f, 0.0722f));
    float3 matrix_col = lerp(float3(luma * 0.92f), m.albedo, 0.42f) * lerp(0.74f, 0.98f, shear_n * 0.65f + scrape * 0.35f);
    m.albedo    = clamp(lerp(m.albedo, matrix_col, sw * 0.96f), float3(0.015f), float3(0.98f));
    m.roughness = clamp(lerp(m.roughness, lerp(0.52f, 0.86f, 1.0f - p.wetness * 0.6f), sw * 0.80f), 0.08f, 1.0f);
    // Flatten stretched pebble height bumps on steep walls and replace with sheared micro-fracture
    m.height_mm = lerp(m.height_mm, 0.0f, sw * 0.82f) + (shear_n - 0.5f) * 2.4f * sw;
}

static void ds_apply_depth(inout MaterialEvalOut m, float2 uv01, float trough, float rim, float wall_band, float sink_mm, float rim_mm, DeformParams p) {
    if (sink_mm <= 1e-6f || (trough <= 1e-6f && rim <= 1e-6f)) return;
    float tr = saturate(trough), rm = saturate(rim);
    float depth_norm = saturate(sink_mm / max(p.max_indent_mm, 1.0f));
    // Include upper lip (rim + wall_band) so pebbles never stretch over the crater shoulder
    float wall_slope = saturate(max(wall_band, rm * 0.78f) * max(depth_norm, 0.45f) * lerp(1.25f, 0.55f, ds_repose_slump(p.angle_of_repose_deg)));
    ds_slope_shear_breakup(m, uv01, wall_slope, sink_mm, p);

    float crumble = ds_rim_crumble_noise(uv01, p.seed);
    // Broken organic clods on rim crest (never a smooth donut!)
    float clod_rm = rm * lerp(0.35f, 1.42f, crumble * crumble);
    float clod_micro = (crumble - 0.45f) * 3.8f * rm * saturate(rim_mm / 10.0f);
    m.height_mm += clod_rm * rim_mm + clod_micro - tr * sink_mm;

    float darken = lerp(1.0f, clamp(p.compact_darken, 0.35f, 1.0f), tr * (0.35f + 0.65f * depth_norm));
    m.albedo = clamp(m.albedo * darken, float3(0.015f), float3(0.98f));
    float r_comp = max(m.roughness * 0.60f, 0.14f);
    m.roughness = clamp(lerp(m.roughness, r_comp, tr * depth_norm) + clod_rm * 0.08f * depth_norm, 0.04f, 1.0f);
    m.cavity = saturate(m.cavity + tr * 0.58f * depth_norm);
    m.ao     = saturate(m.ao * (1.0f - tr * 0.32f * depth_norm));
}

void ds_apply_wagon_rut(inout MaterialEvalOut m, float2 uv01, DeformParams p, ContactLoad load) {
    float rim_mm = 0.0f;
    float sink_mm = ds_compute_sinkage_mm(p, load, rim_mm);
    if (sink_mm <= 1e-6f) return;
    float2 uv = frac(uv01);
    float slump = ds_repose_slump(p.angle_of_repose_deg);
    float meander = sin(uv.y * MK_TAU + float(p.seed & 31u) * 0.21f) * 0.014f;
    float d = min(abs(ds_wrap_delta(uv.x, frac(0.14f + meander))),
                  abs(ds_wrap_delta(uv.x, frac(0.14f + clamp(p.track_gauge, 0.22f, 0.65f) + meander))));
    float half_w = 0.044f + slump * 0.012f;
    float strake = 0.88f + 0.12f * smoothstep(-0.2f, 0.6f, sin(uv.y * MK_TAU * 18.0f));
    float trough = (1.0f - smoothstep(half_w * 0.42f, half_w * (1.10f + slump * 0.35f), d)) * strake;
    float rx = (d - half_w * 1.48f) / (half_w * 0.50f);
    float rim = exp(-rx * rx) * smoothstep(half_w * 0.70f, half_w * 1.05f, d);
    ds_apply_depth(m, uv01, trough, rim, saturate(4.0f * trough * (1.0f - trough)), min(sink_mm, 32.0f), min(rim_mm, 11.0f), p);
}

void ds_apply_footprint_aged(inout MaterialEvalOut m, float2 uv01, DeformParams p, ContactLoad load, float2 center_uv, float angle_rad, float mirror_x, float age_s) {
    float rim_mm = 0.0f;
    float sink_mm = ds_compute_sinkage_mm(p, load, rim_mm);
    float decay = ds_temporal_decay(age_s, p.recovery_rate);
    sink_mm *= decay; rim_mm *= decay;
    if (sink_mm <= 1e-6f) return;
    float slump = ds_repose_slump(p.angle_of_repose_deg);
    float2 loc = mk_rot2(float2(ds_wrap_delta(uv01.x, center_uv.x), ds_wrap_delta(uv01.y, center_uv.y)), angle_rad);
    loc.x *= mirror_x;
    float3 res = (load.sole_profile == SOLE_HORSESHOE) ? ds_eval_horseshoe(loc, slump, uv01, p.seed)
               : ((load.sole_profile == SOLE_AVIAN_CLAW) ? ds_eval_avian_claw(loc, slump) : ds_eval_boot_lugged(loc, slump, uv01, p.seed));
    ds_apply_depth(m, uv01, res.x, res.y, res.z, sink_mm, rim_mm, p);
}

void ds_apply_footprint(inout MaterialEvalOut m, float2 uv01, DeformParams p, ContactLoad load, float2 center_uv, float angle_rad, float mirror_x) {
    ds_apply_footprint_aged(m, uv01, p, load, center_uv, angle_rad, mirror_x, 0.0f);
}

// Dynamic ContactStampBuffer evaluator shared with Foliage (ground_interaction.slang).
void ds_eval_contact_buffer(inout MaterialEvalOut m, float3 world_pos, DeformParams p, StructuredBuffer<ContactStamp> stamps, uint stamp_count, float tile_m) {
    if (p.regime == DS_REGIME_RIGID || p.plasticity <= 1e-6f || stamp_count == 0u) return;
    float inv_tile = 1.0f / max(tile_m, 0.1f);
    float2 uv01 = frac(world_pos.xz * inv_tile);
    uint n = min(stamp_count, 32u);
    for (uint i = 0u; i < n; ++i) {
        ContactStamp st = stamps[i];
        float2 d_m = world_pos.xz - st.world_pos.xz;
        if (dot(d_m, d_m) > 0.25f) continue;
        ContactLoad load = { st.mass_kg, st.contact_area_cm2, st.impact_factor, st.sole_type };
        ds_apply_footprint_aged(m, uv01, p, load, frac(st.world_pos.xz * inv_tile), st.heading, 1.0f, st.age_s);
    }
}

void ds_apply_deform(inout MaterialEvalOut m, float2 uv01, DeformParams p) {
    if (p.regime == DS_REGIME_RIGID || p.plasticity <= 1e-6f || p.stamp_mode == 0u) return;
    if (p.stamp_mode == 10u) {
        ContactLoad light_boot = { 30.0f, 220.0f, 1.35f, SOLE_BOOT_LUGGED };
        ContactLoad heavy_boot = { 110.0f, 220.0f, 1.35f, SOLE_BOOT_LUGGED };
        ds_apply_footprint(m, uv01, p, light_boot, float2(0.19f, 0.28f),  0.08f, -1.0f);
        ds_apply_footprint(m, uv01, p, heavy_boot, float2(0.37f, 0.28f), -0.08f,  1.0f);
    } else if (p.stamp_mode == 11u) {
        ContactLoad wheel = { 400.0f, 65.0f, 1.15f, SOLE_WAGON_WHEEL };
        ContactLoad boot  = { 110.0f, 220.0f, 1.35f, SOLE_BOOT_LUGGED };
        ContactLoad hoof  = { 250.0f, 95.0f, 1.40f, SOLE_HORSESHOE };
        ds_apply_wagon_rut(m, uv01, p, wheel);
        ds_apply_footprint(m, uv01, p, boot, float2(0.28f, 0.27f), -0.10f, 1.0f);
        ds_apply_footprint(m, uv01, p, hoof, float2(0.41f, 0.34f),  0.18f, 1.0f);
        ds_apply_footprint(m, uv01, p, hoof, float2(0.40f, 0.16f), -0.14f, 1.0f);
    } else if (p.stamp_mode == 12u) {
        ContactLoad heavy_boot = { 110.0f, 220.0f, 1.35f, SOLE_BOOT_LUGGED };
        ds_apply_footprint(m, uv01, p, heavy_boot, float2(0.19f, 0.28f),  0.06f, -1.0f);
        ds_apply_footprint(m, uv01, p, heavy_boot, float2(0.37f, 0.28f), -0.06f,  1.0f);
    } else if (p.stamp_mode == 3u) {
        ContactLoad wheel = { 400.0f, 65.0f, 1.15f, SOLE_WAGON_WHEEL };
        ds_apply_wagon_rut(m, uv01, p, wheel);
    } else {
        uint prof = (p.stamp_mode == 2u) ? SOLE_HORSESHOE : ((p.stamp_mode == 4u) ? SOLE_AVIAN_CLAW : SOLE_BOOT_LUGGED);
        ContactLoad load = (prof == SOLE_HORSESHOE) ? ContactLoad(250.0f, 95.0f, 1.40f, prof)
                         : ((prof == SOLE_AVIAN_CLAW) ? ContactLoad(3.5f, 14.0f, 1.25f, prof) : ContactLoad(85.0f, 220.0f, 1.35f, prof));
        for (int i = 0; i < 4; ++i) {
            float side = (i % 2 == 0) ? -1.0f : 1.0f;
            ds_apply_footprint(m, uv01, p, load, float2(0.28f + side * 0.09f, frac((float(i) + 0.5f) * 0.25f)), side * -0.14f, side);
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
    uniform uint stamp_count,
    StructuredBuffer<float4> inWorldPos,
    StructuredBuffer<ContactStamp> inStamps,
    RWStructuredBuffer<MaterialEvalOut> ioSamples
) {
    uint idx = tid.x;
    MaterialEvalOut m = ioSamples[idx];
    ds_eval_contact_buffer(m, inWorldPos[idx].xyz, params, inStamps, stamp_count, 0.90f);
    ioSamples[idx] = m;
}
#endif
