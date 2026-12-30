// Bob Procedural Biome Generation — Onda 5B: F_v4 Ground Shading + Adaptive Triplanar + Shallow Water
// Integrates F_v4 64x64 RG16F BRDF LUT (8 KB L1) + half FP16 ALU + Rock-Family Adaptive Triplanar
// strictly on cliff/bank pixels (N.y < 0.65, 0 UV stretching) + data-driven translucent shallow river water.
// Targets: Metal MSL (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows). MIT/Apache-2.0.

module biome_ground_fv4;

import brdf_lut;
import surface_lod;
import biome_recipe;
import biome_field;

static float bg4_fast_noise2(float2 p) {
    float2 i = floor(p), f = frac(p);
    f = f * f * (3.0f - 2.0f * f);
    float a = frac(sin(dot(i, float2(127.1f, 311.7f))) * 43758.5453f);
    float b = frac(sin(dot(i + float2(1.0f, 0.0f), float2(127.1f, 311.7f))) * 43758.5453f);
    float c = frac(sin(dot(i + float2(0.0f, 1.0f), float2(127.1f, 311.7f))) * 43758.5453f);
    float d = frac(sin(dot(i + float2(1.0f, 1.0f), float2(127.1f, 311.7f))) * 43758.5453f);
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}

// Adaptive F_v4 Triplanar strictly for steep cliff pixels (N.y < 0.65 -> slope > ~50 deg).
// Rock-family-aware palette: Granite (Alpine/Forest/River), Sandstone (Canyon), Basalt (Volcanic).
public void fv4_apply_adaptive_triplanar(
    inout half3 alb, inout half rgh, inout half3 N,
    float3 world_pos, float3 N_geo, float dist, float snow_f, GeologyProfile gp,
    Texture2D<float4> rock_t0, Texture2D<float4> rock_t1, SamplerState rep_samp
) {
    if (N_geo.y >= 0.65f) return;
    float steep_w = smoothstep(0.65f, 0.44f, N_geo.y);
    float2 axw = abs(N_geo.xz);
    float wx = axw.x / max(axw.x + axw.y, 1e-4f);
    float wz = 1.0f - wx;

    // Non-periodic dual-scale rotated warp + explicit mip level (0 quad divergence, 0 FFT stripes!)
    float w1 = bg4_fast_noise2(world_pos.xz * 0.42f + float2(world_pos.y * 0.37f, 1.9f)) - 0.5f;
    float w2 = bg4_fast_noise2(world_pos.xz * 1.27f + float2(-2.7f, world_pos.y * 0.83f)) - 0.5f;
    float3 p_sc = world_pos * 0.68f + float3(w1 * 0.65f, w2 * 0.42f, -w1 * 0.58f);
    float2 rot_xy = float2(p_sc.x * 0.83f - p_sc.y * 0.55f, p_sc.x * 0.55f + p_sc.y * 0.83f);
    float2 rot_zy = float2(p_sc.z * 0.77f + p_sc.y * 0.64f, -p_sc.z * 0.64f + p_sc.y * 0.77f);
    float mip = clamp(log2(max(dist * 0.22f, 1.0f)), 0.0f, 4.0f);

    float4 g0 = rock_t0.SampleLevel(rep_samp, rot_zy, mip) * wx + rock_t0.SampleLevel(rep_samp, rot_xy, mip) * wz;
    float4 g1 = (dist < 28.0f)
        ? (rock_t1.SampleLevel(rep_samp, rot_zy, mip) * wx + rock_t1.SampleLevel(rep_samp, rot_xy, mip) * wz)
        : float4(0.5f, 0.5f, 0.5f, 1.0f);

    // Organic geological strata bedding (heavily warped so zero periodic FFT peak)
    float ct = cos(gp.strata_tilt), st = sin(gp.strata_tilt);
    float3 tilt_dir = normalize(float3(st * 0.82f, ct, st * 0.57f));
    float strata = frac((dot(world_pos, tilt_dir) + w1 * 1.15f + w2 * 0.45f) * max(gp.strata_freq * 0.55f, 0.25f));
    float band   = smoothstep(0.16f, 0.46f, strata) * (1.0f - smoothstep(0.62f, 0.90f, strata));
    float seam   = 1.0f - smoothstep(0.0f, 0.12f, min(strata, 1.0f - strata));

    float3 rock_tint;
    if (gp.rock_family_id == ROCK_FAM_SANDSTONE) {
        // Warm terracotta / ochre / iron-oxide sedimentary canyon beds
        rock_tint = lerp(float3(0.46f, 0.19f, 0.095f), float3(0.84f, 0.48f, 0.25f), band) * (1.0f - seam * 0.38f);
    } else if (gp.rock_family_id == ROCK_FAM_BASALT) {
        // Dark charcoal volcanic basalt with vertical columnar shadow ribs
        float col_rib = bg4_fast_noise2(float2(world_pos.x * 1.8f + world_pos.z * 1.4f, world_pos.y * 0.25f));
        rock_tint = lerp(float3(0.12f, 0.125f, 0.135f), float3(0.24f, 0.245f, 0.255f), col_rib * 0.7f + band * 0.3f) * (1.0f - seam * 0.24f);
    } else {
        rock_tint = lerp(
            lerp(float3(0.46f, 0.43f, 0.38f), float3(0.66f, 0.60f, 0.52f), band),
            lerp(float3(0.42f, 0.46f, 0.53f), float3(0.70f, 0.71f, 0.74f), band),
            snow_f
        ) * (1.0f - seam * 0.32f);
    }

    half3 tri_alb = lod_srgb_to_linear_h(half3(g0.rgb)) * half3(rock_tint);
    half  tri_rgh = clamp(half(g0.a) + half(seam * 0.10f), 0.58h, 0.96h);

    float3 grad = (g1.xyz * 2.0f - 1.0f);
    float3 t_grad = grad - N_geo * dot(grad, N_geo);
    half3 tri_N = normalize(half3(N_geo - t_grad * 0.72f + float3(0.0f, seam * 0.28f, 0.0f)));

    half sw = half(steep_w);
    alb = lerp(alb, tri_alb, sw);
    rgh = lerp(rgh, tri_rgh, sw);
    N   = normalize(lerp(N, tri_N, sw));
}

// Data-driven shallow translucent reflective river water (active only when recipe.water_env_cfg.w > 0.5)
static half3 fv4_eval_shallow_water_rad(
    half3 bed_rad, float3 world_pos, float3 V_f, float3 L_f,
    half sun_int, half3 sun_col, half amb_int, BiomeRecipe recipe
) {
    float water_y = recipe.water_env_cfg.x;
    float depth = water_y - world_pos.y;
    if (depth <= 0.0f) return bed_rad;

    // Intersect view ray with water surface plane y = water_y
    float denom = max(V_f.y, 0.05f);
    float t_hit = depth / denom;
    float3 p_w  = world_pos + V_f * min(t_hit, 4.0f);

    // Multi-octave domain-warped flowing river ripples (zero periodic FFT grid!)
    float rw = bg4_fast_noise2(p_w.xz * 1.15f + float2(2.7f, -4.1f)) - 0.5f;
    float2 fuv1 = float2(p_w.x * 2.5f + p_w.z * 1.1f + rw * 1.4f, p_w.z * 1.7f - p_w.x * 0.8f - rw * 1.1f);
    float2 fuv2 = float2(p_w.x * 5.9f - p_w.z * 2.6f - rw * 0.9f, p_w.z * 4.7f + p_w.x * 2.1f + rw * 1.2f);
    float r0 = bg4_fast_noise2(fuv1) * 0.60f + bg4_fast_noise2(fuv2) * 0.40f;
    float rx = bg4_fast_noise2(fuv1 + float2(0.08f, 0.0f)) * 0.60f + bg4_fast_noise2(fuv2 + float2(0.08f, 0.0f)) * 0.40f - r0;
    float rz = bg4_fast_noise2(fuv1 + float2(0.0f, 0.08f)) * 0.60f + bg4_fast_noise2(fuv2 + float2(0.0f, 0.08f)) * 0.40f - r0;
    float rip_s = smoothstep(0.005f, 0.055f, depth) * 1.15f * (1.0f - smoothstep(10.0f, 24.0f, length(p_w - world_pos) + abs(p_w.z) * 0.6f) * 0.65f);
    half3 Nw = normalize(half3(half(-rx * rip_s), 1.0h, half(-rz * rip_s)));
    half3 V = half3(V_f), L = half3(L_f), H = normalize(V + L);

    // Beer-Lambert shallow river absorption (crystal clear at shoreline, warm tea/olive tint deeper)
    half3 absorb = half3(exp(-depth * float3(2.2f, 1.35f, 1.05f)));
    half3 refracted = bed_rad * absorb + half3(0.012h, 0.022h, 0.016h) * (1.0h - absorb) * amb_int;

    // Schlick Fresnel reflection of dappled forest canopy + sky + crisp sun water sparkle
    half NdotV = max(dot(Nw, V), 0.04h);
    half fresnel = 0.02h + 0.98h * pow(1.0h - NdotV, 5.0h);
    half3 R = reflect(-V, Nw);
    half canopy_m = half(bg4_fast_noise2(R.xz * 3.5f + p_w.xz * 0.35f));
    half3 refl_env = lerp(half3(0.035h, 0.065h, 0.028h), half3(0.24h, 0.34h, 0.38h), saturate(R.y * 1.8h + canopy_m * 0.45h)) * (amb_int * 1.45h);
    half3 spec_glint = lod_ggx_specular_h(saturate(dot(Nw, H)), NdotV, saturate(dot(Nw, L)), saturate(dot(V, H)), 0.065h, half3(0.022h))
                     * sun_col * (sun_int * saturate(dot(Nw, L)) * 1.35h);

    half shore_blend = half(smoothstep(0.0f, 0.022f, depth));
    half3 water_rad = lerp(refracted, refl_env, saturate(fresnel * 0.85h)) + spec_glint * shore_blend;
    return lerp(bed_rad, water_rad, shore_blend);
}

// Fast F_v4 Ground Shading using 64x64 RG16F BRDF LUT (8 KB L1) + half FP16 ALU.
public half3 fv4_shade_biome_ground(
    half3 alb, half rgh, half3 N, half3 V, half3 L,
    half dapple, half vis, half amb_int, half sun_int, half3 sun_col,
    float dist, float3 world_pos, float snow_f, float fog_density, float exposure,
    BiomeRecipe recipe,
    Texture2D<float2> brdf_lut, SamplerState lin_samp
) {
    // Capillary shoreline wetness darkening right above water_level_m
    if (recipe.water_env_cfg.w > 0.5f) {
        float h_abv = world_pos.y - recipe.water_env_cfg.x;
        float cap_w = 1.0f - smoothstep(-0.02f, 0.28f, h_abv);
        alb *= half(lerp(1.0f, 0.42f, cap_w));
        rgh  = lerp(rgh, 0.16h, half(cap_w * 0.85f));
    }

    // Analytical micro-grain & crystalline snow modulation (0 texel blocks at 30 cm close-up!)
    float near_grain = 1.0f - smoothstep(1.8f, 6.0f, dist);
    if (snow_f > 0.5f && near_grain > 0.01f) {
        float g1 = bg4_fast_noise2(world_pos.xz * 58.0f + float2(1.3f, -2.7f));
        float spark = smoothstep(0.84f, 0.98f, g1) * near_grain;
        alb *= half(lerp(1.0f, 0.93f + 0.14f * g1, near_grain * 0.70f));
        rgh = clamp(rgh - half(spark * 0.25f), 0.22h, 0.96h);
        N = normalize(N + half3(half((g1 - 0.5f) * 0.14f * near_grain), 0.0h, half((0.5f - g1) * 0.12f * near_grain)));
    } else {
        float det_w = max(smoothstep(20.0f, 44.0f, dist), snow_f * 0.38f);
        if (det_w > 0.01f) {
            float sc = lerp(2.2f, 13.5f, snow_f * (1.0f - smoothstep(12.0f, 34.0f, dist)));
            float2 p2 = float2(world_pos.x * 0.80f - world_pos.z * 0.60f, world_pos.x * 0.60f + world_pos.z * 0.80f) * sc;
            alb *= half(lerp(1.0f, 0.84f + 0.32f * bg4_fast_noise2(p2), det_w));
        }
    }

    half3 H = normalize(V + L);
    half NdotL = saturate(dot(N, L));
    half NdotV = max(dot(N, V), 0.05h);
    half NdotH = saturate(dot(N, H));
    half VdotH = saturate(dot(V, H));
    half3 F0 = half3(0.040h);

    half spec_damp = 1.0h - smoothstep(0.78h, 0.95h, rgh) * 0.72h;
    half3 spec = lod_ggx_specular_h(NdotH, NdotV, NdotL, VdotH, rgh, F0) * spec_damp;
    half3 direct = (alb * half(LOD_INV_PI * 1.10f) + spec * 1.28h) * sun_col * (sun_int * NdotL * dapple * vis);

    half moss_w = saturate((alb.g - alb.r * 1.12h) * 12.0h) * smoothstep(0.72h, 0.88h, rgh) * half(1.0f - snow_f);
    half3 sheen = half3(0.0h);
    if (moss_w > 0.01h) {
        half omv = saturate(1.0h - NdotV);
        sheen = half3(0.15h, 0.21h, 0.06h) * (omv * omv * moss_w * dapple * vis * 0.90h);
    }

    half2 lut_ab = fv4_sample_brdf_lut(brdf_lut, lin_samp, NdotV, rgh);
    half3 env_d = lerp(
        lerp(half3(0.11h, 0.13h, 0.17h), half3(0.14h, 0.22h, 0.34h), half(snow_f)),
        lerp(half3(0.24h, 0.40h, 0.66h), half3(0.32h, 0.50h, 0.80h), half(snow_f)),
        saturate(N.y * 0.5h + 0.5h)
    );
    half3 env_s = lerp(half3(0.26h, 0.38h, 0.54h), half3(0.46h, 0.62h, 0.88h), saturate(N.y * 0.5h + 0.5h))
                * (1.0h - rgh * 0.72h);
    half3 ambient = fv4_eval_dual_lobe_ibl_h(lut_ab, F0, alb, 0.0h, env_d, env_s) * amb_int;

    half3 rad = direct + sheen + ambient;
    if (recipe.water_env_cfg.w > 0.5f && world_pos.y < recipe.water_env_cfg.x) {
        rad = fv4_eval_shallow_water_rad(rad, world_pos, float3(V), float3(L), sun_int, sun_col, amb_int, recipe);
    }
    half fog_t = half(1.0f - exp(-max(dist - 12.0f, 0.0f) * fog_density));
    half3 fog_col = recipe_eval_fog_color(recipe, V, L);
    return lod_agx_h(lerp(rad, fog_col * (sun_int * 0.115h), fog_t) * half(exposure));
}
