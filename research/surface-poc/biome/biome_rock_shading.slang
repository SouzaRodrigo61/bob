// Bob Procedural Biome Generation — Onda 5B: 4 New Rock Families Shading + Waterline Wetness
// Shades ROCK_STRATIFIED (8), ROCK_BASALT_COL (9), ROCK_RIVER_COBBLE (10), ROCK_TALUS_SLAB (11)
// using non-periodic domain-warped triplanar mineral LUTs (0 PNGs on disk, 0 FFT tiling peaks).
// Also applies capillary surface_wetness & shallow-water Beer-Lambert overlay for riverbanks.
// Targets: Metal MSL (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows). MIT/Apache-2.0.

module biome_rock_shading;

import biome_field;
import biome_recipe;
import surface_lod;

public struct GeoRockShade {
    public float3 albedo;
    public float  roughness;
    public float3 normal_w;
    public float  ao_mult;
};

static float brs_noise2(float2 p) {
    float2 i = floor(p), f = frac(p);
    f = f * f * (3.0f - 2.0f * f);
    float a = frac(sin(dot(i, float2(127.1f, 311.7f))) * 43758.5453f);
    float b = frac(sin(dot(i + float2(1.0f, 0.0f), float2(127.1f, 311.7f))) * 43758.5453f);
    float c = frac(sin(dot(i + float2(0.0f, 1.0f), float2(127.1f, 311.7f))) * 43758.5453f);
    float d = frac(sin(dot(i + float2(1.0f, 1.0f), float2(127.1f, 311.7f))) * 43758.5453f);
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}

static float brs_fbm2(float2 p) {
    float v = 0.0f, a = 0.5f;
    for (int i = 0; i < 3; ++i) {
        v += a * brs_noise2(p);
        p = float2(p.x * 1.67f - p.y * 1.19f, p.x * 1.19f + p.y * 1.67f) + float2(5.3f, -8.1f);
        a *= 0.5f;
    }
    return v;
}

static float3 brs_perturb_n(float3 N, float3 grad, float strength) {
    float3 t_grad = grad - N * dot(grad, N);
    return normalize(N - t_grad * strength);
}

// Non-periodic domain-warped rotated triplanar sampling (eliminates repeating texture FFT peaks!)
static void brs_sample_triplanar(
    float3 world_pos, float3 N_in, float scale, float tint,
    Texture2D<float4> gran_t0, Texture2D<float4> gran_t1, SamplerState rep_samp,
    out float3 out_alb, out float out_rgh, out float3 out_grad
) {
    float3 aw = abs(N_in); aw = aw / max(aw.x + aw.y + aw.z, 1e-4f);
    float w1 = brs_noise2(world_pos.xz * 0.52f + float2(world_pos.y * 0.41f, tint * 3.7f)) - 0.5f;
    float w2 = brs_noise2(world_pos.xy * 1.18f + float2(-2.9f, world_pos.z * 0.93f)) - 0.5f;
    float3 p = world_pos * scale + float3(tint * 2.9f + w1 * 0.55f, tint * 1.7f + w2 * 0.38f, tint * 4.1f - w1 * 0.48f);
    float2 u_zy = float2(p.z * 0.82f + p.y * 0.57f, -p.z * 0.57f + p.y * 0.82f);
    float2 u_xz = float2(p.x * 0.78f - p.z * 0.62f,  p.x * 0.62f + p.z * 0.78f);
    float2 u_xy = float2(p.x * 0.85f - p.y * 0.52f,  p.x * 0.52f + p.y * 0.85f);
    float4 g0 = gran_t0.Sample(rep_samp, u_zy) * aw.x + gran_t0.Sample(rep_samp, u_xz) * aw.y + gran_t0.Sample(rep_samp, u_xy) * aw.z;
    float4 g1 = gran_t1.Sample(rep_samp, u_zy) * aw.x + gran_t1.Sample(rep_samp, u_xz) * aw.y + gran_t1.Sample(rep_samp, u_xy) * aw.z;
    out_alb  = float3(lod_srgb_to_linear_h(half3(g0.rgb)));
    out_rgh  = g0.a;
    out_grad = g1.xyz * 2.0f - 1.0f;
}

// Evaluates stratified terracotta/ochre sandstone shading (ROCK_STRATIFIED & sandstone ROCK_TALUS_SLAB)
static GeoRockShade brs_eval_sandstone(
    float3 world_pos, float3 N_in, float4 part_uv, float tint, BiomeRecipe rec,
    Texture2D<float4> gran_t0, Texture2D<float4> gran_t1, SamplerState rep_samp
) {
    float3 g_alb, g_grad; float g_rgh;
    brs_sample_triplanar(world_pos, N_in, 2.35f, tint, gran_t0, gran_t1, rep_samp, g_alb, g_rgh, g_grad);

    // Aperiodic warped sedimentary bedding (zero periodic frac() -> 0 FFT spike, authentic canyon strata!)
    float ct = cos(rec.geology.strata_tilt), st = sin(rec.geology.strata_tilt);
    float3 tilt_dir = normalize(float3(st * 0.82f, ct, st * 0.57f));
    float w1 = brs_fbm2(world_pos.xz * 0.42f + float2(world_pos.y * 0.31f, tint * 3.1f)) - 0.5f;
    float w2 = brs_noise2(world_pos.xz * 2.80f + float2(-1.7f, world_pos.y * 2.3f)) - 0.5f;
    float s_y = dot(world_pos, tilt_dir) * max(rec.geology.strata_freq * 0.55f, 0.75f) + w1 * 1.15f + w2 * 0.22f;
    float bed_a = brs_fbm2(float2(s_y * 1.65f, world_pos.x * 0.14f + world_pos.z * 0.11f));
    float bed_b = brs_fbm2(float2(s_y * 4.80f + 3.7f, world_pos.z * 0.28f - world_pos.x * 0.19f));
    float hard_band = smoothstep(0.28f, 0.72f, bed_a * 0.68f + bed_b * 0.32f);
    float soft_seam = smoothstep(0.28f, 0.10f, bed_b) * (1.0f - hard_band * 0.5f);
    float micro_grain = brs_fbm2(world_pos.xz * 24.0f + float2(world_pos.y * 28.0f, tint * 7.0f));
    float grit_hi     = brs_noise2(world_pos.xz * 54.0f + float2(world_pos.y * 48.0f, -tint * 11.0f));
    float crack_v = smoothstep(0.68f, 0.88f, brs_fbm2(float2(world_pos.x * 4.2f + world_pos.z * 3.1f, world_pos.y * 1.6f)));

    // Rich desert terracotta / ochre / iron-oxide palette matching canyon_strata.jpg
    float3 pale_ochre = float3(0.78f, 0.41f, 0.19f);
    float3 deep_rust  = float3(0.34f, 0.12f, 0.058f);
    float3 buff_sand  = float3(0.86f, 0.52f, 0.28f);
    float3 strata_tint = lerp(deep_rust, lerp(pale_ochre, buff_sand, tint * 0.55f + bed_b * 0.35f), hard_band);
    float3 alb = lerp(float3(0.45f), g_alb, 0.82f) * strata_tint * (1.10f + (micro_grain - 0.5f) * 0.48f + (grit_hi - 0.5f) * 0.24f) * (1.0f - soft_seam * 0.44f - crack_v * 0.30f);

    // Accumulated desert dust/sand on horizontal ledges (N.y > 0.60)
    float dust_n = brs_fbm2(world_pos.xz * 5.5f + float2(tint * 4.3f, -2.1f));
    float ledge_dust = smoothstep(0.56f, 0.86f, N_in.y) * smoothstep(0.26f, 0.70f, dust_n);
    alb = lerp(alb, float3(0.52f, 0.31f, 0.16f) * (0.86f + 0.28f * dust_n), ledge_dust * 0.62f);

    float3 micro_g = float3((micro_grain - 0.5f) * 0.78f + (grit_hi - 0.5f) * 0.42f, soft_seam * 0.64f + (bed_b - 0.5f) * 0.46f, (w2) * 0.56f);
    float3 nw = brs_perturb_n(N_in, g_grad * 1.48f + micro_g, 0.99f);
    float rgh = clamp(lerp(g_rgh + 0.06f, 0.94f, ledge_dust * 0.7f + soft_seam * 0.4f), 0.70f, 0.97f);
    float base_damp = 1.0f - smoothstep(0.02f, 0.26f, part_uv.z);
    GeoRockShade o = { alb * lerp(1.0f, 0.74f, base_damp), rgh, nw, lerp(1.0f, 0.62f, base_damp) * (1.0f - soft_seam * 0.32f) };
    return o;
}

// Evaluates dark charcoal columnar basalt shading + subtle pale highland lichen on standing column tops
static GeoRockShade brs_eval_basalt(
    float3 world_pos, float3 N_in, float4 part_uv, float tint, bool allow_lichen,
    Texture2D<float4> gran_t0, Texture2D<float4> gran_t1, SamplerState rep_samp
) {
    float3 g_alb, g_grad; float g_rgh;
    brs_sample_triplanar(world_pos, N_in, allow_lichen ? 2.65f : 3.65f, tint, gran_t0, gran_t1, rep_samp, g_alb, g_rgh, g_grad);

    // Rich dark volcanic charcoal basalt mineral core (crisp matte vesicular volcanic grit!)
    float macro_v = brs_fbm2(world_pos.xz * 2.6f + float2(world_pos.y * 1.8f, tint * 6.1f));
    float micro_v = brs_fbm2(world_pos.xz * 26.0f + float2(world_pos.y * 24.0f, tint * 5.0f));
    float pore_v  = brs_noise2(world_pos.xz * 72.0f + float2(world_pos.y * 68.0f, -tint * 9.0f));
    float3 dark_core = lerp(float3(0.042f, 0.045f, 0.050f), float3(0.115f, 0.118f, 0.122f), tint * 0.58f + macro_v * 0.42f);
    float3 mineral = lerp(float3(0.48f), g_alb, 0.72f);
    float3 alb = mineral * dark_core * (0.64f + 0.62f * micro_v + (pore_v - 0.5f) * 0.48f);

    // Subtle pale gray-green highland lichen patches strictly on standing basalt column tops (never freshly broken talus!)
    float lich_m = 0.0f;
    if (allow_lichen) {
        float lich_n = brs_fbm2(world_pos.xz * 3.6f + float2(world_pos.y * 2.2f, tint * 7.3f));
        lich_m = smoothstep(0.54f, 0.74f, lich_n) * saturate(smoothstep(0.35f, 0.78f, N_in.y) + part_uv.w * 0.62f);
        alb = lerp(alb, float3(0.22f, 0.25f, 0.18f) * (0.85f + 0.30f * micro_v), lich_m * 0.68f);
    }

    float3 nw = brs_perturb_n(N_in, g_grad * 1.55f + float3((micro_v - 0.5f) * 0.78f + (pore_v - 0.5f) * 0.52f, 0.0f, (macro_v - 0.5f) * 0.48f), 0.99f);
    float rgh = clamp(lerp(0.39f + (micro_v - 0.5f) * 0.26f, 0.90f, lich_m), 0.28f, 0.92f);
    float base_damp = 1.0f - smoothstep(0.02f, 0.24f, part_uv.z);
    GeoRockShade o = { alb * lerp(1.0f, 0.62f, base_damp), rgh, nw, lerp(1.0f, 0.56f, base_damp) };
    return o;
}

// Evaluates water-worn river cobbles (smooth organic mineral palette, ZERO granite polka-dots!)
static GeoRockShade brs_eval_river_cobble(
    float3 world_pos, float3 N_in, float4 part_uv, float tint,
    Texture2D<float4> gran_t0, Texture2D<float4> gran_t1, SamplerState rep_samp
) {
    float3 g_alb, g_grad; float g_rgh;
    brs_sample_triplanar(world_pos, N_in, 1.35f, tint, gran_t0, gran_t1, rep_samp, g_alb, g_rgh, g_grad);

    // Smooth water-tumbled lithology: cool slate, river gray, warm taupe, dark basalt cobbles
    float cob_id = frac(tint * 2.17f + part_uv.w * 1.13f);
    float3 col_a = float3(0.24f, 0.25f, 0.27f); // cool slate gray
    float3 col_b = float3(0.32f, 0.27f, 0.21f); // warm river ochre-taupe
    float3 col_c = float3(0.14f, 0.15f, 0.165f); // dark river basalt
    float3 col_d = float3(0.38f, 0.36f, 0.33f); // pale quartz-granite cobble
    float3 rock_t = (cob_id < 0.33f) ? lerp(col_a, col_b, cob_id * 3.0f)
                  : ((cob_id < 0.67f) ? lerp(col_b, col_c, (cob_id - 0.33f) * 3.0f)
                                      : lerp(col_c, col_d, (cob_id - 0.67f) * 3.0f));
    float smooth_m = brs_fbm2(world_pos.xz * 7.5f + float2(world_pos.y * 6.0f, tint * 11.3f));
    float vein = smoothstep(0.76f, 0.90f, brs_noise2(world_pos.xz * 19.0f + float2(world_pos.y * 14.0f, tint * 9.0f)));
    // Softly blend fine mineral grain (0.22) so water-tumbled cobbles stay smooth and never speckled!
    float3 alb = lerp(rock_t * (0.84f + 0.32f * smooth_m), g_alb * rock_t * 1.6f, 0.22f);
    alb = lerp(alb, float3(0.46f, 0.44f, 0.40f), vein * 0.18f);

    float3 nw = brs_perturb_n(N_in, g_grad, 0.24f);
    float rgh = clamp(lerp(0.62f, 0.80f, smooth_m), 0.56f, 0.86f);
    float base_damp = 1.0f - smoothstep(0.02f, 0.28f, part_uv.z);
    GeoRockShade o = { alb * lerp(1.0f, 0.58f, base_damp), rgh, nw, lerp(1.0f, 0.54f, base_damp) };
    return o;
}

// Dispatches shading for the 4 new Onda 5B geological rock families (arch 8..11)
public GeoRockShade eval_geology_rock_surface(
    uint arch, float3 world_pos, float3 N_in, float4 part_uv, float tint, BiomeRecipe rec,
    Texture2D<float4> gran_t0, Texture2D<float4> gran_t1, SamplerState rep_samp
) {
    if (arch == 8u) return brs_eval_sandstone(world_pos, N_in, part_uv, tint, rec, gran_t0, gran_t1, rep_samp);
    if (arch == 9u) return brs_eval_basalt(world_pos, N_in, part_uv, tint, true, gran_t0, gran_t1, rep_samp);
    if (arch == 10u) return brs_eval_river_cobble(world_pos, N_in, part_uv, tint, gran_t0, gran_t1, rep_samp);

    // arch == 11u: ROCK_TALUS_SLAB automatically inherits the cliff rock family above!
    if (rec.geology.rock_family_id == ROCK_FAM_SANDSTONE)
        return brs_eval_sandstone(world_pos, N_in, part_uv, tint, rec, gran_t0, gran_t1, rep_samp);
    if (rec.geology.rock_family_id == ROCK_FAM_BASALT)
        return brs_eval_basalt(world_pos, N_in, part_uv, tint, false, gran_t0, gran_t1, rep_samp);

    float3 g_alb, g_grad; float g_rgh;
    brs_sample_triplanar(world_pos, N_in, 1.95f, tint, gran_t0, gran_t1, rep_samp, g_alb, g_rgh, g_grad);
    GeoRockShade o = { g_alb * lerp(float3(0.62f, 0.65f, 0.70f), float3(0.78f, 0.76f, 0.74f), tint),
                       clamp(g_rgh, 0.62f, 0.94f), brs_perturb_n(N_in, g_grad, 0.85f), 1.0f };
    return o;
}

// Physical capillary surface_wetness near/below waterline (glossy wet cobbles near water -> matte dry on bank)
public void apply_waterline_wetness(
    inout float3 alb, inout float rgh, float3 world_pos, BiomeRecipe rec
) {
    if (rec.water_env_cfg.w < 0.5f) return;
    float h_above = world_pos.y - rec.water_env_cfg.x;
    float wet_w = 1.0f - smoothstep(-0.02f, 0.24f, h_above);
    if (wet_w <= 0.001f) return;
    alb *= lerp(1.0f, 0.44f, wet_w);
    rgh  = lerp(rgh, 0.14f, wet_w * 0.88f);
    if (h_above < 0.0f) {
        float depth = clamp(-h_above, 0.0f, 0.60f);
        float3 trans = exp(-depth * float3(1.85f, 1.10f, 0.82f));
        alb *= trans;
    }
}
