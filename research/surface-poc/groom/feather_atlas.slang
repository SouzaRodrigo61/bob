// Plumb GPU Groom v3 — 1024x1024 Photorealistic Heritage Rooster 6-Feather Atlas Baker
// 1:1 color-matched to heritage_rooster_ref_1798500475118.jpg:
//   - Hackles & Saddle: deep burnt copper-mahogany -> rich warm amber-gold (ZERO pale straw-yellow!)
//   - Chest/Belly/Thigh: deep velvety obsidian-charcoal (ZERO washed-out gray!)
//   - Wing: deep mahogany-chestnut coverts + ultra-dark obsidian-petrol wing bar (ZERO fluorescent turquoise!)
// Cross-API: Metal MSL, Vulkan SPIR-V, D3D12 HLSL SM 6.0. License: MIT / Apache-2.0.

module feather_atlas;
import surface_lod;

static const float FA_PI = 3.14159265358979323846f;
public struct AtlasBakeParams { public uint atlas_size, seed, _pad0, _pad1; };

static uint fa_pcg(uint v) { uint s = v * 747796405u + 2891336453u; uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
static float fa_hash21(int2 p, uint seed) { return float(fa_pcg(asuint(p.x) ^ fa_pcg(asuint(p.y) ^ (seed * 0x9E3779B9u))) & 0x00FFFFFFu) * (1.0f / 16777216.0f); }
static float fa_noise1d(float x, int key, uint seed) { int i0 = int(floor(x)); return lerp(fa_hash21(int2(i0, key), seed), fa_hash21(int2(i0 + 1, key), seed), smoothstep(0.0f, 1.0f, frac(x))); }
static float fa_fbm1d(float x, int key, uint seed) {
    return fa_noise1d(x, key, seed) * 0.54f + fa_noise1d(x * 2.03f + 7.1f, key + 13, seed + 31u) * 0.30f + fa_noise1d(x * 4.17f + 19.3f, key + 29, seed + 67u) * 0.16f;
}

struct FeatherEval { float3 albedo_lin; float alpha, height_mm, roughness, sss_mask; };

static FeatherEval eval_individual_feather(float2 uv, uint slot, uint seed) {
    FeatherEval o;
    float v = (uv.y - 0.03f) / 0.94f, vc = saturate(v);
    float curve_amp = (slot == 4u) ? 0.042f : ((slot == 5u) ? 0.055f : ((slot == 1u || slot == 3u) ? 0.024f : 0.010f));
    float du = uv.x - (0.5f + curve_amp * (vc * vc - 0.35f * vc));
    float sgn = (du >= 0.0f) ? 1.0f : -1.0f, au = abs(du);

    float half_w = 0.30f, barb_angle = 0.48f, barb_freq = 96.0f, fringe_amt = 0.40f, split_amt = 0.22f;
    if (slot == 0u) {
        half_w = 0.36f * pow(max(vc, 1e-4f), 0.34f) * pow(max(1.0f - vc, 1e-4f), 0.58f) * 1.96f;
        barb_angle = 0.54f; barb_freq = 90.0f; fringe_amt = 0.48f; split_amt = 0.18f;
    } else if (slot == 1u) {
        half_w = 0.27f * pow(max(vc, 1e-4f), 0.26f) * pow(max(1.0f - vc, 1e-4f), 1.24f) * 2.28f;
        barb_angle = 0.36f; barb_freq = 122.0f; fringe_amt = 0.72f; split_amt = 0.34f;
    } else if (slot == 2u) {
        half_w = 0.43f * pow(max(vc, 1e-4f), 0.30f) * pow(max(1.0f - vc, 1e-4f), 0.44f) * 1.84f;
        barb_angle = 0.58f; barb_freq = 94.0f; fringe_amt = 0.56f; split_amt = 0.22f;
    } else if (slot == 3u) {
        half_w = 0.30f * pow(max(vc, 1e-4f), 0.26f) * pow(max(1.0f - vc, 1e-4f), 1.08f) * 2.18f;
        barb_angle = 0.40f; barb_freq = 116.0f; fringe_amt = 0.68f; split_amt = 0.32f;
    } else if (slot == 4u) {
        float asym = (sgn > 0.0f) ? 1.12f : 0.86f;
        half_w = 0.38f * pow(max(vc, 1e-4f), 0.24f) * pow(max(1.0f - vc, 1e-4f), 0.50f) * 1.88f * asym;
        barb_angle = 0.52f; barb_freq = 110.0f; fringe_amt = 0.30f; split_amt = 0.22f;
    } else {
        float asym = (sgn > 0.0f) ? 1.08f : 0.90f;
        half_w = 0.36f * pow(max(vc, 1e-4f), 0.24f) * pow(max(1.0f - vc, 1e-4f), 0.60f) * 1.94f * asym;
        barb_angle = 0.44f; barb_freq = 118.0f; fringe_amt = 0.34f; split_amt = 0.24f;
    }

    half_w = max(half_w, 0.006f);
    float u_n = clamp(au / half_w, 0.0f, 2.5f);
    float barb_s = vc - au * (cos(barb_angle) / max(sin(barb_angle), 0.14f) * 0.46f + 0.16f * u_n);
    int bkey = int(slot) * 53 + ((sgn > 0.0f) ? 11 : 29);

    float b_c = barb_s * barb_freq + float(slot) * 13.7f;
    float b_n1 = fa_noise1d(b_c, bkey, seed + 101u), b_n2 = fa_noise1d(b_c * 1.93f + 4.3f, bkey + 5, seed + 149u);
    float b_clump = fa_fbm1d(barb_s * 18.0f + float(slot) * 5.1f, bkey + 17, seed + 211u);
    float b_strand = pow(saturate(sin(frac(b_c) * FA_PI)), 0.50f);
    float barb_ridge = saturate(b_strand * 0.46f + b_n1 * 0.32f + b_n2 * 0.12f + b_clump * 0.10f);

    float margin_env = smoothstep(0.42f, 1.0f, u_n), tip_env = smoothstep(0.32f, 0.98f, vc);
    float down_base = (1.0f - smoothstep(0.04f, 0.22f, vc)) * ((slot == 2u) ? 0.80f : 0.40f);
    float split_notch = smoothstep(0.20f, 0.04f, fa_noise1d(barb_s * 14.0f + float(slot) * 3.1f, bkey + 41, seed + 307u))
                      * margin_env * split_amt * smoothstep(0.18f, 0.86f, vc);
    float fringe_ext = (b_n1 * 0.55f + b_clump * 0.45f - 0.46f) * 0.065f * fringe_amt * saturate(margin_env + tip_env * 0.45f);
    float eff_w = max(0.003f, half_w * (1.0f - split_notch * 0.32f - down_base * 0.20f) + fringe_ext);

    float sdf = max(au - eff_w, max(-v, v - 1.0f) * 0.50f);
    float aa = lerp(0.014f, 0.036f, saturate(margin_env * 0.7f + tip_env * 0.4f) * fringe_amt);
    float alpha = (1.0f - smoothstep(-aa, aa * 0.75f, sdf))
                * saturate(1.0f - smoothstep(0.46f, 0.14f, b_strand * 0.58f + b_clump * 0.42f) * smoothstep(0.66f, 0.99f, u_n) * fringe_amt * 0.68f - split_notch * 0.55f)
                * smoothstep(0.0f, 0.06f, vc);
    if (v < -0.02f || v > 1.03f) alpha = 0.0f;

    float rachis_w = lerp(0.018f, 0.003f, smoothstep(0.0f, 0.94f, vc));
    float r_norm = au / max(rachis_w, 0.0025f);
    float rachis = (1.0f - smoothstep(0.50f, 1.05f, r_norm)) * smoothstep(0.98f, 0.80f, vc);
    float r_arch = sqrt(saturate(1.0f - min(r_norm * r_norm, 1.0f)));
    if (v >= 0.0f && v <= 1.0f) alpha = max(alpha, rachis * smoothstep(0.0f, 0.04f, vc));

    // 1:1 Photorealistic Heritage Rooster Palette (linear RGB — rich dark melanin & burnt copper!)
    float3 root_c, mid_c, tip_c, rach_c;
    float base_rgh = 0.48f;
    if (slot == 0u) {
        // Crown/cheek micro-feathers: deep dark mahogany -> burnished copper-red
        root_c = float3(0.020f, 0.004f, 0.001f); mid_c = float3(0.115f, 0.020f, 0.002f);
        tip_c  = float3(0.215f, 0.052f, 0.005f); rach_c = float3(0.140f, 0.032f, 0.004f); base_rgh = 0.48f;
    } else if (slot == 1u) {
        // Neck hackles: deep espresso root -> rich burnt copper -> warm golden-amber tips (0 pale straw!)
        root_c = float3(0.014f, 0.003f, 0.001f); mid_c = float3(0.145f, 0.028f, 0.002f);
        tip_c  = float3(0.320f, 0.105f, 0.008f); rach_c = float3(0.210f, 0.062f, 0.006f); base_rgh = 0.42f;
    } else if (slot == 2u) {
        // Chest, belly & thighs: DEEP velvety obsidian-charcoal (0 light gray!)
        root_c = float3(0.003f, 0.003f, 0.003f); mid_c = float3(0.006f, 0.0055f, 0.005f);
        tip_c  = float3(0.014f, 0.011f, 0.009f); rach_c = float3(0.005f, 0.005f, 0.005f); base_rgh = 0.56f;
    } else if (slot == 3u) {
        // Back & saddle cascade: deep burnt mahogany -> rich fiery copper-amber
        root_c = float3(0.015f, 0.003f, 0.001f); mid_c = float3(0.130f, 0.022f, 0.002f);
        tip_c  = float3(0.290f, 0.078f, 0.006f); rach_c = float3(0.185f, 0.048f, 0.005f); base_rgh = 0.44f;
    } else if (slot == 4u) {
        // Wing coverts & primaries: rich dark mahogany-chestnut
        root_c = float3(0.012f, 0.003f, 0.001f); mid_c = float3(0.095f, 0.016f, 0.003f);
        tip_c  = float3(0.155f, 0.036f, 0.005f); rach_c = float3(0.018f, 0.006f, 0.003f); base_rgh = 0.46f;
    } else {
        // Wing bar & tail covert: ULTRA-DEEP velvety obsidian-black (subtle petrol only in specular!)
        root_c = float3(0.002f, 0.003f, 0.004f); mid_c = float3(0.004f, 0.007f, 0.010f);
        tip_c  = float3(0.005f, 0.010f, 0.014f); rach_c = float3(0.004f, 0.005f, 0.006f); base_rgh = 0.36f;
    }

    float3 fcol = lerp(root_c, mid_c, smoothstep(0.06f, 0.48f, vc));
    fcol = lerp(fcol, tip_c, smoothstep(0.40f, 0.92f, vc) * lerp(0.74f, 1.0f, barb_ridge));
    fcol *= lerp(0.72f, 1.22f, barb_ridge) * lerp(1.0f, 0.80f, smoothstep(0.78f, 1.02f, u_n));
    fcol = lerp(fcol, rach_c, rachis * 0.82f);

    float u_cl = min(u_n, 1.0f);
    float h_mm = (1.0f - u_cl * u_cl) * 0.42f + (barb_ridge - 0.5f) * 0.42f + rachis * r_arch * 0.80f - split_notch * 0.35f;
    float rgh = lerp(clamp(lerp(base_rgh + 0.14f, base_rgh - 0.08f, barb_ridge), 0.24f, 0.80f), 0.28f, rachis * 0.72f);
    float sss_zone = (slot == 1u || slot == 3u) ? 1.0f : ((slot == 0u || slot == 4u) ? 0.72f : 0.38f);
    float sss = saturate((0.30f + 0.70f * smoothstep(0.20f, 0.92f, vc)) * (0.42f + 0.58f * margin_env) * (1.0f - rachis * 0.85f)) * sss_zone;

    o.albedo_lin = fcol; o.alpha = saturate(alpha); o.height_mm = h_mm; o.roughness = rgh; o.sss_mask = sss;
    return o;
}

[shader("compute")] [numthreads(8, 8, 1)]
public void cs_bake_feather_atlas(
    uint3 tid : SV_DispatchThreadID, ConstantBuffer<AtlasBakeParams> p,
    RWTexture2D<float4> out_albedo_alpha, RWTexture2D<float4> out_nrm_rgh_sss
) {
    if (tid.x >= p.atlas_size || tid.y >= p.atlas_size) return;
    float2 global_uv = (float2(tid.xy) + 0.5f) / float(p.atlas_size);
    uint col = min(uint(floor(global_uv.x * 3.0f)), 2u), row = min(uint(floor(global_uv.y * 2.0f)), 1u);
    uint slot = row * 3u + col;
    float2 tile_uv = float2(global_uv.x * 3.0f - float(col), 1.0f - (global_uv.y * 2.0f - float(row)));
    FeatherEval c = eval_individual_feather(tile_uv, slot, p.seed);

    float du = 3.0f / float(p.atlas_size), dv = 2.0f / float(p.atlas_size);
    float hx = eval_individual_feather(tile_uv + float2(du, 0.0f), slot, p.seed).height_mm - eval_individual_feather(tile_uv - float2(du, 0.0f), slot, p.seed).height_mm;
    float hy = eval_individual_feather(tile_uv + float2(0.0f, dv), slot, p.seed).height_mm - eval_individual_feather(tile_uv - float2(0.0f, dv), slot, p.seed).height_mm;
    float edge_fade = smoothstep(0.22f, 0.82f, c.alpha);
    float3 n_ts = normalize(float3(clamp(-hx * 0.95f, -0.65f, 0.65f) * edge_fade, clamp(-hy * 0.95f, -0.65f, 0.65f) * edge_fade, 1.0f));
    out_albedo_alpha[tid.xy] = float4(lod_linear_to_srgb(c.albedo_lin), c.alpha);
    out_nrm_rgh_sss[tid.xy]  = float4(n_ts.x * 0.5f + 0.5f, n_ts.y * 0.5f + 0.5f, c.roughness, c.sss_mask);
}
