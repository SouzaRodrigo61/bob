// Plumb GPU Groom — 1024x1024 6-Feather Individual Atlas Baker (Compute Shader)
// Reuses barb/rachis/lanceolate/iridescence math from avian_hackle_saddle.slang & avian_flight_tail_feather.slang.
// Layout: 3 cols x 2 rows = 6 individual feathers with real alpha barb cutout + normal + roughness + SSS.
// Cross-API: Metal MSL, Vulkan SPIR-V, D3D12 HLSL SM 6.0. License: MIT / Apache-2.0.

module feather_atlas;

import surface_lod;

static const float FA_PI  = 3.14159265358979323846f;

public struct AtlasBakeParams {
    public uint atlas_size;
    public uint seed;
    public uint _pad0;
    public uint _pad1;
};

static uint fa_pcg(uint v) {
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

static float fa_hash21(int2 p, uint seed) {
    uint h = fa_pcg(asuint(p.x) ^ fa_pcg(asuint(p.y) ^ (seed * 0x9E3779B9u)));
    return float(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

static float fa_noise1d(float x, int key, uint seed) {
    int i0 = int(floor(x));
    float f = smoothstep(0.0f, 1.0f, frac(x));
    return lerp(fa_hash21(int2(i0, key), seed), fa_hash21(int2(i0 + 1, key), seed), f);
}

static float fa_fbm1d(float x, int key, uint seed) {
    return fa_noise1d(x, key, seed) * 0.54f
         + fa_noise1d(x * 2.03f + 7.1f, key + 13, seed + 31u) * 0.30f
         + fa_noise1d(x * 4.17f + 19.3f, key + 29, seed + 67u) * 0.16f;
}

struct FeatherEval {
    float3 albedo_lin;
    float  alpha;
    float  height_mm;
    float  roughness;
    float  sss_mask;
};

static FeatherEval eval_individual_feather(float2 uv, uint slot, uint seed) {
    FeatherEval o;
    // v = 0 at root (bottom), v = 1 at tip (top); always evaluate color even outside alpha for bleed-free mipmaps
    float v = (uv.y - 0.04f) / 0.92f;
    float vc = saturate(v);

    float curve_amp = (slot == 4u) ? 0.055f : ((slot == 5u) ? 0.075f : ((slot == 1u || slot == 3u) ? 0.028f : 0.012f));
    float u_center = 0.5f + curve_amp * (vc * vc - 0.35f * vc);
    float du = uv.x - u_center;
    float sgn = (du >= 0.0f) ? 1.0f : -1.0f;
    float au = abs(du);

    float half_w = 0.30f, barb_angle = 0.52f, barb_freq = 64.0f, fringe_amt = 0.28f, split_amt = 0.25f;

    if (slot == 0u) {
        // Crown / cheek micro-feather: compact rounded ovate
        float prof = pow(max(vc, 1e-4f), 0.34f) * pow(max(1.0f - vc, 1e-4f), 0.52f) * 1.95f;
        half_w = 0.35f * prof; barb_angle = 0.58f; barb_freq = 58.0f; fringe_amt = 0.34f; split_amt = 0.22f;
    } else if (slot == 1u) {
        // Neck hackle: slender pointed lanceolate plume (avian_hackle_saddle.slang)
        float prof = pow(max(vc, 1e-4f), 0.28f) * pow(max(1.0f - vc, 1e-4f), 1.06f) * 2.18f;
        half_w = 0.29f * prof; barb_angle = 0.42f; barb_freq = 82.0f; fringe_amt = 0.62f; split_amt = 0.48f;
    } else if (slot == 2u) {
        // Chest / thigh contour: broad plush rounded velvety charcoal feather
        float prof = pow(max(vc, 1e-4f), 0.32f) * pow(max(1.0f - vc, 1e-4f), 0.40f) * 1.82f;
        half_w = 0.41f * prof; barb_angle = 0.62f; barb_freq = 64.0f; fringe_amt = 0.46f; split_amt = 0.30f;
    } else if (slot == 3u) {
        // Back / saddle cascade: rich fiery mahogany-copper lanceolate plume
        float prof = pow(max(vc, 1e-4f), 0.28f) * pow(max(1.0f - vc, 1e-4f), 0.90f) * 2.08f;
        half_w = 0.32f * prof; barb_angle = 0.46f; barb_freq = 76.0f; fringe_amt = 0.54f; split_amt = 0.42f;
    } else if (slot == 4u) {
        // Wing covert / remex: stiff structured asymmetric chestnut-mahogany + dark blue-black bar
        float asym = (sgn > 0.0f) ? 1.14f : 0.84f;
        float prof = pow(max(vc, 1e-4f), 0.24f) * pow(max(1.0f - vc, 1e-4f), 0.48f) * 1.86f;
        half_w = 0.36f * prof * asym; barb_angle = 0.56f; barb_freq = 88.0f; fringe_amt = 0.24f; split_amt = 0.34f;
    } else {
        // Tail sickle / covert: sweeping jet-black melanin + subtle emerald/petrol iridescence
        float asym = (sgn > 0.0f) ? 1.08f : 0.90f;
        float prof = pow(max(vc, 1e-4f), 0.24f) * pow(max(1.0f - vc, 1e-4f), 0.68f) * 1.98f;
        half_w = 0.33f * prof * asym; barb_angle = 0.46f; barb_freq = 94.0f; fringe_amt = 0.30f; split_amt = 0.36f;
    }

    half_w = max(half_w, 0.008f);
    float u_n = clamp(au / half_w, 0.0f, 2.5f);

    float cot_a = cos(barb_angle) / max(sin(barb_angle), 0.15f);
    float barb_s = vc - au * (cot_a * 0.52f + 0.18f * u_n);
    int bkey = int(slot) * 53 + ((sgn > 0.0f) ? 11 : 29);

    float b_c = barb_s * barb_freq + float(slot) * 13.7f;
    float b_n1 = fa_noise1d(b_c, bkey, seed + 101u);
    float b_n2 = fa_noise1d(b_c * 1.93f + 4.3f, bkey + 5, seed + 149u);
    float b_clump = fa_fbm1d(barb_s * 14.0f + float(slot) * 5.1f, bkey + 17, seed + 211u);

    float b_ph = frac(b_c);
    float b_strand = pow(saturate(sin(b_ph * FA_PI)), 0.55f);
    float barb_ridge = saturate(b_strand * 0.48f + b_n1 * 0.30f + b_n2 * 0.12f + b_clump * 0.10f);

    float margin_env = smoothstep(0.45f, 1.0f, u_n);
    float tip_env = smoothstep(0.28f, 0.96f, vc);
    float down_base = (1.0f - smoothstep(0.04f, 0.24f, vc)) * ((slot == 2u) ? 0.85f : 0.45f);
    float split_noise = fa_noise1d(barb_s * 11.5f + float(slot) * 3.1f, bkey + 41, seed + 307u);
    float split_notch = smoothstep(0.26f, 0.06f, split_noise) * margin_env * split_amt * smoothstep(0.15f, 0.85f, vc);

    float fringe_ext = (b_n1 * 0.55f + b_clump * 0.45f - 0.44f) * 0.105f * fringe_amt * saturate(margin_env + tip_env * 0.4f);
    float eff_w = max(0.004f, half_w * (1.0f - split_notch * 0.42f - down_base * 0.22f) + fringe_ext);

    float sdf_lat = au - eff_w;
    float sdf_v = max(-v, v - 1.0f) * 0.55f;
    float sdf = max(sdf_lat, sdf_v);

    float aa = lerp(0.010f, 0.022f, margin_env * fringe_amt);
    float alpha = 1.0f - smoothstep(-aa, aa * 0.65f, sdf);
    float gap_cut = smoothstep(0.48f, 0.16f, b_strand * 0.55f + b_clump * 0.45f)
                  * smoothstep(0.62f, 0.98f, u_n) * fringe_amt;
    alpha *= saturate(1.0f - gap_cut * 0.74f - split_notch * 0.65f);
    alpha *= smoothstep(0.0f, 0.05f, vc);
    if (v < -0.02f || v > 1.03f) alpha = 0.0f;

    // Central glossy rachis (shaft)
    float rachis_w = lerp(0.024f, 0.004f, smoothstep(0.0f, 0.95f, vc));
    float r_norm = au / max(rachis_w, 0.003f);
    float rachis = (1.0f - smoothstep(0.55f, 1.05f, r_norm)) * smoothstep(0.99f, 0.85f, vc);
    float r_arch = sqrt(saturate(1.0f - min(r_norm * r_norm, 1.0f)));
    if (v >= 0.0f && v <= 1.0f) alpha = max(alpha, rachis * smoothstep(0.0f, 0.03f, vc));

    // Rich heritage rooster pigmentation (matched to reference photo, linear RGB)
    float3 root_c, mid_c, tip_c, rach_c;
    float base_rgh = 0.48f;
    if (slot == 0u) {
        // Crown/face: deep burnished copper-red -> warm auburn-orange
        root_c = float3(0.035f, 0.008f, 0.002f);
        mid_c  = float3(0.210f, 0.042f, 0.005f);
        tip_c  = float3(0.380f, 0.115f, 0.012f);
        rach_c = float3(0.240f, 0.068f, 0.008f);
        base_rgh = 0.46f;
    } else if (slot == 1u) {
        // Neck hackle: dark chestnut root -> rich fiery burnt-copper -> warm amber-gold tips
        root_c = float3(0.018f, 0.004f, 0.001f);
        mid_c  = float3(0.220f, 0.044f, 0.004f);
        tip_c  = float3(0.450f, 0.155f, 0.014f);
        rach_c = float3(0.320f, 0.105f, 0.012f);
        base_rgh = 0.42f;
    } else if (slot == 2u) {
        // Chest/thigh contour: deep velvety charcoal-black with subtle warm espresso/slate lacing
        root_c = float3(0.007f, 0.006f, 0.006f);
        mid_c  = float3(0.013f, 0.011f, 0.011f);
        tip_c  = float3(0.034f, 0.025f, 0.019f);
        rach_c = float3(0.010f, 0.009f, 0.010f);
        base_rgh = 0.58f;
    } else if (slot == 3u) {
        // Back/saddle cascade: deep mahogany-russet -> fiery burnished copper-orange tips
        root_c = float3(0.024f, 0.006f, 0.002f);
        mid_c  = float3(0.200f, 0.038f, 0.005f);
        tip_c  = float3(0.450f, 0.130f, 0.012f);
        rach_c = float3(0.280f, 0.080f, 0.010f);
        base_rgh = 0.42f;
    } else if (slot == 4u) {
        // Wing covert/remex: rich deep mahogany-chestnut with dark petrol-blue/black wing bar
        float bar_m = smoothstep(0.46f, 0.72f, vc) * (1.0f - smoothstep(0.84f, 0.96f, vc));
        root_c = float3(0.020f, 0.006f, 0.003f);
        mid_c  = lerp(float3(0.165f, 0.032f, 0.006f), float3(0.012f, 0.024f, 0.036f), bar_m * 0.72f);
        tip_c  = float3(0.220f, 0.056f, 0.010f);
        rach_c = float3(0.025f, 0.010f, 0.006f);
        base_rgh = 0.44f;
    } else {
        // Tail sickle/covert: deep velvety obsidian-black melanin (iridescence comes from shader specular!)
        root_c = float3(0.005f, 0.006f, 0.007f);
        mid_c  = float3(0.008f, 0.014f, 0.014f);
        tip_c  = float3(0.009f, 0.018f, 0.015f);
        rach_c = float3(0.008f, 0.010f, 0.011f);
        base_rgh = 0.34f;
    }

    float3 fcol = lerp(root_c, mid_c, smoothstep(0.06f, 0.48f, vc));
    fcol = lerp(fcol, tip_c, smoothstep(0.42f, 0.92f, vc) * lerp(0.72f, 1.0f, barb_ridge));
    fcol *= lerp(0.68f, 1.24f, barb_ridge);
    // Subtle darkening at outer edge prevents bright rim halo
    fcol *= lerp(1.0f, 0.76f, smoothstep(0.78f, 1.02f, u_n));
    fcol = lerp(fcol, rach_c, rachis * 0.85f);

    // Smooth height_mm WITHOUT cliff at alpha boundary (eliminates white normal-spike outline!)
    float u_cl = min(u_n, 1.0f);
    float dome = (1.0f - u_cl * u_cl) * 0.55f;
    float h_mm = dome + (barb_ridge - 0.5f) * 0.48f + rachis * r_arch * 0.95f - split_notch * 0.45f;

    float rgh = clamp(lerp(base_rgh + 0.14f, base_rgh - 0.08f, barb_ridge), 0.24f, 0.80f);
    rgh = lerp(rgh, 0.28f, rachis * 0.75f);

    float sss_zone = (slot == 1u || slot == 3u) ? 1.0f : ((slot == 0u || slot == 4u) ? 0.75f : 0.45f);
    float sss = saturate((0.30f + 0.70f * smoothstep(0.20f, 0.92f, vc)) * (0.40f + 0.60f * margin_env) * (1.0f - rachis * 0.85f)) * sss_zone;

    o.albedo_lin = fcol;
    o.alpha = saturate(alpha);
    o.height_mm = h_mm;
    o.roughness = rgh;
    o.sss_mask = sss;
    return o;
}

[shader("compute")]
[numthreads(8, 8, 1)]
public void cs_bake_feather_atlas(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<AtlasBakeParams> p,
    RWTexture2D<float4> out_albedo_alpha,
    RWTexture2D<float4> out_nrm_rgh_sss
) {
    if (tid.x >= p.atlas_size || tid.y >= p.atlas_size) return;

    float2 global_uv = (float2(tid.xy) + 0.5f) / float(p.atlas_size);
    uint col = min(uint(floor(global_uv.x * 3.0f)), 2u);
    uint row = min(uint(floor(global_uv.y * 2.0f)), 1u);
    uint slot = row * 3u + col;

    float2 tile_uv = float2(global_uv.x * 3.0f - float(col), 1.0f - (global_uv.y * 2.0f - float(row)));
    FeatherEval c = eval_individual_feather(tile_uv, slot, p.seed);

    float du = 3.0f / float(p.atlas_size);
    float dv = 2.0f / float(p.atlas_size);
    float hx = eval_individual_feather(tile_uv + float2(du, 0.0f), slot, p.seed).height_mm
             - eval_individual_feather(tile_uv - float2(du, 0.0f), slot, p.seed).height_mm;
    float hy = eval_individual_feather(tile_uv + float2(0.0f, dv), slot, p.seed).height_mm
             - eval_individual_feather(tile_uv - float2(0.0f, dv), slot, p.seed).height_mm;
    // Attenuate normal gradient near alpha edge -> ZERO white outline artifact!
    float edge_fade = smoothstep(0.20f, 0.80f, c.alpha);
    float3 n_ts = normalize(float3(clamp(-hx * 1.15f, -0.75f, 0.75f) * edge_fade,
                                   clamp(-hy * 1.15f, -0.75f, 0.75f) * edge_fade, 1.0f));

    out_albedo_alpha[tid.xy] = float4(lod_linear_to_srgb(c.albedo_lin), c.alpha);
    out_nrm_rgh_sss[tid.xy]  = float4(n_ts.x * 0.5f + 0.5f, n_ts.y * 0.5f + 0.5f, c.roughness, c.sss_mask);
}
