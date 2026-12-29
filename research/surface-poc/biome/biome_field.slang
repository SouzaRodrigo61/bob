// Bob Procedural Biome Generation — Layer 1: Biome Field & Dual-Cascade Surface Clipmap (F_v3)
// Pilot Biome #1: Medieval Forest Trail (Cobblestone + Dirt/Gravel + Moss R3 Velvet + Leaf Litter)
// Reuses F_v3 materials, surface_blend, surface_wetness, surface_lod directly (0 duplication).
// Targets: Metal MSL (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows). MIT/Apache-2.0.

module biome_field;

import surface_blend;
import surface_wetness;
import surface_lod;
import cobblestone_flagstone;
import dirt_gravel;
import forest_floor_leaf_litter;
import moss_r3_bridge;

public namespace biome {
public struct MaterialEcoTraits {
    public float soil_fertility, crevice_growth, root_tint_weight, moisture_bias, loose_litter_rate;
};
}

public struct SurfaceClipmapSample {
    public float3 albedo;
    public float  roughness;
    public float3 normal;
    public float  height, fertility, moisture, sun_exposure;
};

public struct BiomeFieldEval {
    public float  path_mask, height_m, slope, cavity, moisture, sun_exposure;
    public float3 normal_geo;
};

public struct ClipmapBakeParams {
    public float2 origin_xz;
    public float  span_m;
    public uint   tex_size, seed;
    public float  wetness, puddle_level, _pad0;
};

// Material IDs: 0=cobblestone, 1=dirt_gravel, 2=moss_groundcover (R3), 3=forest_floor
public biome.MaterialEcoTraits biome_material_eco_traits(uint mat_id) {
    biome.MaterialEcoTraits t;
    if (mat_id == 0u) {
        t.soil_fertility = 0.00f; t.crevice_growth = 0.00f; t.root_tint_weight = 0.00f;
        t.moisture_bias  = 0.12f; t.loose_litter_rate = 0.05f;
    } else if (mat_id == 1u) {
        t.soil_fertility = 0.66f; t.crevice_growth = 0.84f; t.root_tint_weight = 0.78f;
        t.moisture_bias  = 0.45f; t.loose_litter_rate = 0.35f;
    } else if (mat_id == 2u) {
        t.soil_fertility = 0.94f; t.crevice_growth = 0.98f; t.root_tint_weight = 0.90f;
        t.moisture_bias  = 0.84f; t.loose_litter_rate = 0.18f;
    } else {
        t.soil_fertility = 0.88f; t.crevice_growth = 0.76f; t.root_tint_weight = 0.70f;
        t.moisture_bias  = 0.62f; t.loose_litter_rate = 0.95f;
    }
    return t;
}

static uint bf_pcg(uint v) {
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

static float bf_hash21(int2 p, uint seed) {
    uint h = bf_pcg(asuint(p.x) ^ bf_pcg(asuint(p.y) ^ (seed * 0x9E3779B9u)));
    return float(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

static float bf_vnoise2(float2 p, uint seed) {
    int2 i = int2(floor(p));
    float2 f = frac(p), u = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
    float a = bf_hash21(i + int2(0, 0), seed), b = bf_hash21(i + int2(1, 0), seed);
    float c = bf_hash21(i + int2(0, 1), seed), d = bf_hash21(i + int2(1, 1), seed);
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}

public float bf_fbm2(float2 p, uint seed) {
    float v = 0.0f, a = 0.5f;
    for (int i = 0; i < 4; ++i) {
        v += a * bf_vnoise2(p, seed + uint(i) * 41u);
        p = float2(p.x * 1.62f - p.y * 1.24f, p.x * 1.24f + p.y * 1.62f) + float2(7.3f, 11.7f);
        a *= 0.5f;
    }
    return v;
}

public float biome_trail_center_x(float z) {
    return 0.65f * sin(z * 0.25f + 0.30f) + 0.26f * sin(z * 0.56f - 0.90f);
}

static float biome_macro_height(float2 xz, uint seed, out float out_path_dist, out float out_path_mask) {
    float cx = biome_trail_center_x(xz.y);
    float wobble = (bf_fbm2(xz * 0.62f, seed ^ 0x1A2B3C4Du) - 0.5f) * 0.72f;
    out_path_dist = max(abs(xz.x - cx) + wobble * 0.72f, 0.0f);
    float half_w = 0.94f + (bf_vnoise2(float2(xz.y * 0.42f, 1.7f), seed ^ 0x71u) - 0.5f) * 0.30f;
    out_path_mask = 1.0f - smoothstep(half_w * 0.52f, half_w * 1.36f, out_path_dist);

    float crown = exp(-pow(out_path_dist / max(half_w * 0.68f, 0.2f), 2.0f)) * 0.036f;
    float rut   = exp(-pow((out_path_dist - half_w * 0.82f) / 0.28f, 2.0f)) * 0.052f;
    float bank  = smoothstep(half_w * 0.78f, half_w + 3.0f, out_path_dist);
    float asym  = lerp(1.35f, 0.78f, smoothstep(-3.0f, 3.0f, xz.x));
    float bank_h = bank * bank * asym * (0.48f + 0.48f * bf_fbm2(xz * 0.26f, seed ^ 0x55AA33u));
    float slope_z = 0.078f * max(-xz.y + 2.5f, 0.0f) + 0.080f * sin(xz.y * 0.24f + xz.x * 0.12f);
    float swell = (bf_fbm2(xz * 0.68f, seed ^ 0x998877u) - 0.5f) * 0.11f * (1.0f - out_path_mask * 0.60f);
    return slope_z + crown - rut + bank_h + swell;
}

public BiomeFieldEval eval_biome_field(float2 world_xz, uint seed) {
    float pd = 0.0f, pm = 0.0f, dt = 0.0f, pt = 0.0f;
    float h0 = biome_macro_height(world_xz, seed, pd, pm);
    float eps = 0.07f;
    float hx = biome_macro_height(world_xz + float2(eps, 0.0f), seed, dt, pt);
    float hz = biome_macro_height(world_xz + float2(0.0f, eps), seed, dt, pt);
    float3 n_geo = normalize(float3(-(hx - h0) / eps, 1.0f, -(hz - h0) / eps));

    float h_avg = 0.25f * (
        biome_macro_height(world_xz + float2(0.28f, 0.0f), seed, dt, pt) +
        biome_macro_height(world_xz - float2(0.28f, 0.0f), seed, dt, pt) +
        biome_macro_height(world_xz + float2(0.0f, 0.28f), seed, dt, pt) +
        biome_macro_height(world_xz - float2(0.0f, 0.28f), seed, dt, pt)
    );
    float cavity = saturate((h_avg - h0) * 7.5f + smoothstep(0.55f, 1.10f, pd) * (1.0f - smoothstep(1.10f, 1.55f, pd)) * 0.55f);
    float moist_n = bf_fbm2(world_xz * 0.42f + float2(3.1f, -5.4f), seed ^ 0x334455u);
    float moisture = saturate(0.25f + cavity * 0.58f + (moist_n - 0.40f) * 0.50f);
    float canopy = bf_fbm2(world_xz * 0.36f + float2(-1.8f, 2.1f), seed ^ 0xCAFEBABEu);
    float sun_exp = saturate(lerp(0.18f, 1.00f, smoothstep(0.22f, 0.64f, canopy + pm * 0.16f)));

    BiomeFieldEval o;
    o.path_mask = pm; o.height_m = h0; o.slope = n_geo.y; o.cavity = cavity;
    o.moisture = moisture; o.sun_exposure = sun_exp; o.normal_geo = n_geo;
    return o;
}

public float eval_biome_moisture_fast(float2 world_xz, uint seed) {
    return saturate(0.30f + (bf_fbm2(world_xz * 0.42f + float2(3.1f, -5.4f), seed ^ 0x334455u) - 0.40f) * 0.50f);
}

public float eval_biome_sun_fast(float2 world_xz, uint seed) {
    float pm = 1.0f - smoothstep(0.65f, 1.35f, abs(world_xz.x - biome_trail_center_x(world_xz.y)));
    float c  = bf_fbm2(world_xz * 0.36f + float2(-1.8f, 2.1f), seed ^ 0xCAFEBABEu);
    return saturate(lerp(0.18f, 1.00f, smoothstep(0.22f, 0.64f, c + pm * 0.16f)));
}

public float eval_biome_path_fast(float2 world_xz, uint seed) {
    float cx = biome_trail_center_x(world_xz.y);
    float w  = (bf_fbm2(world_xz * 0.62f, seed ^ 0x1A2B3C4Du) - 0.5f) * 0.72f;
    return 1.0f - smoothstep(0.52f, 1.32f, max(abs(world_xz.x - cx) + w * 0.72f, 0.0f));
}

// Evaluates full Layer 1 biome material using the 4 real F_v3 materials + Moss R3 + surface_blend + wetness.
public SurfaceClipmapSample eval_biome_surface(float2 world_xz, uint seed, float wetness_g, float puddle_g) {
    BiomeFieldEval bf = eval_biome_field(world_xz, seed);
    float3 p_world = float3(world_xz.x, bf.height_m, world_xz.y);

    // Macro organic domain warp breaks periodic FFT tiling across flagstones & soil
    float2 warp = float2(
        bf_fbm2(world_xz * 0.48f + float2(1.3f, 4.7f), seed ^ 0xA1B2u) - 0.5f,
        bf_fbm2(world_xz * 0.48f + float2(8.1f, 2.3f), seed ^ 0xC3D4u) - 0.5f
    ) * 0.22f;
    float3 p_mat = float3(world_xz.x + warp.x * 0.35f, world_xz.y + warp.y * 0.35f, 0.0f);
    float3 p_cob = float3((world_xz.x + warp.x) * 0.52f, (world_xz.y + warp.y) * 0.52f, 0.0f);

    // Chiseled medieval flagstones: crisp beveled edges, angular chips, subtle dry fissures
    CobblestoneParams cob_p = defaultCobblestoneParams(seed + 11u);
    cob_p.stone_scale_m = 0.145f; cob_p.joint_width_m = 0.028f; cob_p.joint_depth_m = 0.018f;
    cob_p.warmth = 0.72f; cob_p.wear_polish = 0.48f; cob_p.edge_chip = 0.96f;
    CobblestoneSample cob = evalCobblestone(p_cob, cob_p);

    DirtGravelParams dirt_p = defaultDirtGravelParams(seed + 23u);
    dirt_p.gravel_scale_m = 0.056f; dirt_p.fine_gravel_scale_m = 0.020f;
    dirt_p.gravel_coverage = 0.55f; dirt_p.soil_dryness = 0.90f; dirt_p.warmth = 0.78f;
    DirtGravelSample dirt = evalDirtGravel(p_mat, dirt_p);

    // Moss R3: continuous velvet cushions + Charlie sheen fuzz (from main PR #77)
    MossParams moss_p = defaultMossParams(seed + 37u);
    moss_p.cushion_scale_m = 0.12f; moss_p.rosette_scale_m = 0.044f;
    moss_p.moss_coverage = 0.92f; moss_p.moisture = saturate(0.45f + bf.moisture * 0.40f);
    moss_p.tip_dryness = 0.24f;
    MossSample moss = evalMoss(p_mat, moss_p);

    ForestFloorParams ff_p = defaultForestFloorParams(seed + 53u);
    ff_p.leaf_scale_m = 0.12f; ff_p.moisture = saturate(0.48f + bf.moisture * 0.35f);
    ff_p.autumn_warmth = 0.88f;
    ForestFloorSample ff = evalForestFloor(p_mat, ff_p);

    float h_cob  = saturate((cob.height_m + 0.020f) / 0.030f);
    float h_dirt = saturate((dirt.height_m + 0.012f) / 0.024f);
    float h_moss = saturate((moss.height_m + 0.010f) / 0.022f);
    float h_ff   = saturate((ff.height_m + 0.012f) / 0.024f);

    // 1) Rich dark earthy dirt/gravel + forest leaf litter (matte, smooth bank gradient -> ZERO speckle!)
    float ff_mask = saturate((1.0f - bf.path_mask) * 0.84f + (1.0f - bf.sun_exposure) * 0.26f);
    float w_ff = sb_height_blend(h_dirt, h_ff, ff_mask, 0.06f);
    float3 warm_dirt = dirt.albedo_linear.rgb * float3(0.66f, 0.54f, 0.42f);
    float3 rich_ff   = ff.albedo_linear.rgb * float3(0.62f, 0.54f, 0.44f);
    float3 base_alb  = lerp(warm_dirt, rich_ff, w_ff);
    float  base_rgh  = max(lerp(dirt.roughness, ff.roughness, w_ff), 0.86f);
    float  base_h01  = lerp(h_dirt, h_ff, w_ff);
    // Attenuate high-frequency bank gradients so grazing sun never causes salt-and-pepper speckle
    float3 base_sg   = lerp(float3(dirt.gradient_xyz_mag.x, 0.0f, dirt.gradient_xyz_mag.y),
                            float3(ff.gradient_xyz_mag.x,   0.0f, ff.gradient_xyz_mag.y), w_ff) * 0.42f;
    float  base_ao   = lerp(1.0f - dirt.semantic_masks.w * 0.48f, ff.semantic_masks.w, w_ff);

    // 2) Crisp chiseled flagstones along trail (sharp bevels & subtle dry mineral fissures, zero pillowy blur)
    float edge_brk = bf_fbm2(world_xz * 0.92f, seed ^ 0x4488CCu);
    float cob_mask = saturate(bf.path_mask * 1.28f + (edge_brk - 0.50f) * 0.68f - 0.16f);
    float w_cob = sb_height_blend(base_h01, h_cob, cob_mask, 0.036f);

    float chip_hl    = cob.semantic_masks.z * 0.14f;
    float3 warm_stone = (cob.albedo_linear.rgb * float3(1.04f, 0.96f, 0.84f) * 0.78f) + float3(chip_hl * 0.10f);
    float3 trail_alb = lerp(base_alb, warm_stone, w_cob);
    float  trail_rgh = lerp(base_rgh, clamp(cob.roughness, 0.62f, 0.86f), w_cob);
    float  trail_h01 = lerp(base_h01, h_cob, w_cob);
    // Strong bevel gradient at stone edges, crisp moderate cleavage on stone faces
    float  edge_boost = lerp(0.85f, 1.45f, saturate(cob.semantic_masks.z + cob.semantic_masks.w));
    float3 trail_sg  = lerp(base_sg, float3(cob.gradient_xyz_mag.x, 0.0f, cob.gradient_xyz_mag.y) * edge_boost, w_cob);
    float  trail_ao  = lerp(base_ao, 1.0f - cob.semantic_masks.w * 0.68f, w_cob);

    // 3) Velvety R3 forest moss tucked into stone crevices, stone edges, and trail margins
    float stone_joint   = cob.semantic_masks.y;
    float stone_top_raw = cob.semantic_masks.x * w_cob;
    float moss_patch  = bf_fbm2(world_xz * 0.85f + float2(5.2f, -2.9f), seed ^ 0xBEEF11u);
    float margin_band = smoothstep(0.06f, 0.58f, 1.0f - bf.path_mask) * smoothstep(0.02f, 0.88f, bf.path_mask + 0.35f);
    float moss_mask   = saturate(
        stone_joint * w_cob * (0.72f + 0.42f * moss_patch) +
        margin_band * (0.48f + 0.44f * moss_patch) +
        (1.0f - bf.path_mask) * 0.40f * moss_patch
    );
    moss_mask *= lerp(1.0f, 0.28f * smoothstep(0.42f, 0.80f, moss_patch), smoothstep(0.25f, 0.75f, stone_top_raw));
    float w_moss = sb_height_blend(trail_h01, h_moss, moss_mask, 0.05f);

    float3 rich_moss = moss.albedo_linear.rgb * float3(0.64f, 0.78f, 0.44f);
    float3 alb = lerp(trail_alb, rich_moss, w_moss);
    float  rgh = lerp(trail_rgh, max(moss.roughness, 0.88f), w_moss);
    float  h01 = lerp(trail_h01, h_moss, w_moss);
    float3 sg  = lerp(trail_sg, float3(moss.gradient_xyz_mag.x, 0.0f, moss.gradient_xyz_mag.y) * 0.55f, w_moss);
    float  ao  = lerp(trail_ao, lerp(0.50f, 1.0f, moss.semantic_masks.w), w_moss);
    float3 n_world = normalize(bf.normal_geo - sg * 0.90f);

    // 4) Physical Wetness & Puddle Sheen STRICTLY in damp trail ruts & deep crevices (banks stay matte!)
    WetnessSample ws;
    ws.albedo = alb; ws.roughness = rgh; ws.normal_world = n_world; ws.metallic = 0.0f;
    ws.height01 = h01; ws.ao = ao; ws.f0 = 0.036f;
    ws.puddle_mask = 0.0f; ws.wet_margin = 0.0f; ws.water_depth_mm = 0.0f; ws._pad0 = 0.0f; ws._pad1 = 0.0f;

    float rut_wet = saturate(bf.cavity * 1.15f + stone_joint * w_cob * 0.48f) * smoothstep(0.22f, 0.72f, bf.path_mask);
    WetnessParams wp = defaultWetnessParams();
    wp.wetness          = saturate(wetness_g * rut_wet);
    wp.puddle_level     = saturate(puddle_g * rut_wet * (1.0f - stone_top_raw * 0.95f));
    wp.porosity         = lerp(0.86f, 0.36f, stone_top_raw);
    wp.slope_puddle_min = 0.88f;
    wp.ripple_strength  = 0.08f;
    wp.height_span_mm   = 24.0f;
    sw_apply_wetness_puddle(ws, wp, p_world, bf.normal_geo);

    // 5) Ecological Fertility — HARD RULE: strictly 0.0 on solid stone tops!
    biome.MaterialEcoTraits eco_cob  = biome_material_eco_traits(0u);
    biome.MaterialEcoTraits eco_dirt = biome_material_eco_traits(1u);
    biome.MaterialEcoTraits eco_moss = biome_material_eco_traits(2u);
    biome.MaterialEcoTraits eco_ff   = biome_material_eco_traits(3u);

    float w_dirt_eff = (1.0f - w_ff) * (1.0f - w_cob) * (1.0f - w_moss);
    float w_ff_eff   = w_ff * (1.0f - w_cob) * (1.0f - w_moss);
    float w_cob_eff  = w_cob * (1.0f - w_moss);

    float base_fert = w_cob_eff  * eco_cob.soil_fertility + w_dirt_eff * eco_dirt.soil_fertility
                    + w_moss     * eco_moss.soil_fertility + w_ff_eff  * eco_ff.soil_fertility;
    float crevice_fert = smoothstep(0.28f, 0.74f, stone_joint) * w_cob * (eco_moss.crevice_growth * 0.72f + eco_dirt.crevice_growth * 0.28f);
    float fertility = saturate(base_fert + crevice_fert * 0.98f);

    float rock_kill   = smoothstep(0.10f, 0.26f, stone_top_raw);
    float puddle_kill = smoothstep(0.38f, 0.72f, ws.puddle_mask);
    fertility *= (1.0f - rock_kill) * (1.0f - puddle_kill);

    SurfaceClipmapSample out_s;
    out_s.albedo       = clamp(ws.albedo * lerp(0.54f, 1.0f, ws.ao), float3(0.010f), float3(0.92f));
    out_s.roughness    = clamp(ws.roughness, 0.04f, 0.98f);
    out_s.normal       = normalize(ws.normal_world);
    out_s.height       = bf.height_m + (h01 - 0.45f) * 0.044f;
    out_s.fertility    = fertility;
    out_s.moisture     = bf.moisture;
    out_s.sun_exposure = bf.sun_exposure;
    return out_s;
}

public SurfaceClipmapSample sample_surface_clipmap(
    Texture2D<float4> clip_tex0, Texture2D<float4> clip_tex1, SamplerState lin_samp,
    float2 world_xz, float2 origin_xz, float inv_span_m, uint seed
) {
    float2 uv = saturate((world_xz - origin_xz) * inv_span_m);
    float4 t0 = clip_tex0.SampleLevel(lin_samp, uv, 0.0f);
    float4 t1 = clip_tex1.SampleLevel(lin_samp, uv, 0.0f);
    SurfaceClipmapSample s;
    s.albedo       = float3(lod_srgb_to_linear_h(half3(t0.rgb)));
    s.roughness    = max(t0.a, 0.04f);
    float nx = clamp(t1.g, -0.95f, 0.95f), nz = clamp(t1.b, -0.95f, 0.95f);
    s.normal       = normalize(float3(nx, sqrt(max(1.0f - nx * nx - nz * nz, 0.04f)), nz));
    s.height       = t1.r;
    s.fertility    = saturate(t1.a);
    s.moisture     = eval_biome_moisture_fast(world_xz, seed);
    s.sun_exposure = eval_biome_sun_fast(world_xz, seed);
    return s;
}

[shader("compute")]
[numthreads(8, 8, 1)]
public void cs_bake_surface_clipmap(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<ClipmapBakeParams> p,
    RWTexture2D<float4> out_tex0,
    RWTexture2D<float4> out_tex1
) {
    if (tid.x >= p.tex_size || tid.y >= p.tex_size) return;
    float2 world_xz = p.origin_xz + ((float2(tid.xy) + 0.5f) / float(p.tex_size)) * p.span_m;
    SurfaceClipmapSample s = eval_biome_surface(world_xz, p.seed, p.wetness, p.puddle_level);
    out_tex0[tid.xy] = float4(lod_linear_to_srgb(s.albedo), s.roughness);
    out_tex1[tid.xy] = float4(s.height, s.normal.x, s.normal.z, s.fertility);
}
