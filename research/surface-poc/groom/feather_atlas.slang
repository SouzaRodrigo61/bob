// Plumb GPU Groom v3 — 1024x1024 Photorealistic Heritage Rooster 6-Feather Atlas Baker
// 1:1 color-matched to heritage_rooster_ref_1798500475118.jpg:
//   - Hackles & Saddle: deep burnt copper-mahogany -> rich warm amber-gold (ZERO pale straw-yellow!)
//   - Chest/Belly/Thigh: deep velvety obsidian-charcoal (ZERO washed-out gray!)
//   - Wing: deep mahogany-chestnut coverts + ultra-dark obsidian-petrol wing bar (ZERO fluorescent turquoise!)
// Cross-API: Metal MSL, Vulkan SPIR-V, D3D12 HLSL SM 6.0. License: MIT / Apache-2.0.

module feather_atlas;
import surface_lod;

static const float FA_PI = 3.14159265358979323846f;
public struct AtlasBakeParams { public uint atlas_size, seed, species, _pad1; };

static uint fa_pcg(uint v) { uint s = v * 747796405u + 2891336453u; uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
static float fa_hash21(int2 p, uint seed) { return float(fa_pcg(asuint(p.x) ^ fa_pcg(asuint(p.y) ^ (seed * 0x9E3779B9u))) & 0x00FFFFFFu) * (1.0f / 16777216.0f); }
static float fa_noise1d(float x, int key, uint seed) { int i0 = int(floor(x)); return lerp(fa_hash21(int2(i0, key), seed), fa_hash21(int2(i0 + 1, key), seed), smoothstep(0.0f, 1.0f, frac(x))); }
static float fa_fbm1d(float x, int key, uint seed) {
    return fa_noise1d(x, key, seed) * 0.54f + fa_noise1d(x * 2.03f + 7.1f, key + 13, seed + 31u) * 0.30f + fa_noise1d(x * 4.17f + 19.3f, key + 29, seed + 67u) * 0.16f;
}

struct FeatherEval { float3 albedo_lin; float alpha, height_mm, roughness, sss_mask; };

static FeatherEval eval_chick_down(float2 uv, uint slot, uint seed) {
    FeatherEval o;
    // Ultra-soft radial/fan cluster of 24 fine wispy golden down filaments (ZERO rigid feather cards!)
    float2 p = float2(uv.x - 0.5f, uv.y - 0.06f);
    float r = length(p);
    float ang = atan2(p.x, max(p.y, 1e-4f)); // -pi/2 .. +pi/2
    float fan_w = (slot == 4u) ? 0.68f : ((slot == 5u) ? 1.18f : 1.02f);
    float fan_mask = smoothstep(fan_w, fan_w * 0.25f, abs(ang)) * smoothstep(-0.04f, 0.06f, p.y);

    float n_strands = (slot == 5u) ? 28.0f : 22.0f;
    float s_pos = (ang / max(fan_w, 0.1f) * 0.5f + 0.5f) * n_strands + float(slot) * 3.7f;
    int s_id = int(floor(s_pos));
    float s_f = frac(s_pos);
    float s_rnd = fa_hash21(int2(s_id, int(slot) * 19 + 7), seed + 503u);
    float s_rnd2 = fa_hash21(int2(s_id, int(slot) * 31 + 13), seed + 709u);

    float bend = (s_rnd - 0.5f) * 0.22f * r * r;
    float s_dist = abs((s_f - 0.5f) + bend);
    float max_r = lerp(0.58f, 0.92f, s_rnd2) * (1.0f - 0.22f * abs(ang));
    float r_norm = saturate(r / max(max_r, 0.1f));

    // Fine wispy primary filament + fluffy secondary micro-barbules
    float strand_w = lerp(0.32f, 0.08f, r_norm);
    float filament = smoothstep(strand_w, strand_w * 0.18f, s_dist);
    float micro = 0.62f + 0.38f * sin(r * 135.0f + s_rnd * 18.0f);
    float soft_core = (1.0f - smoothstep(0.08f, 0.52f, r)) * 0.72f * smoothstep(fan_w * 0.95f, 0.1f, abs(ang));
    float tip_fade = 1.0f - smoothstep(0.45f, 1.0f, r_norm);
    float alpha = saturate((filament * micro * tip_fade * 0.92f + soft_core) * fan_mask) * smoothstep(0.0f, 0.05f, r);
    if (uv.y < 0.02f || uv.y > 0.98f || uv.x < 0.02f || uv.x > 0.98f) alpha = 0.0f;

    // 1:1 3-Day Golden Chick Palette (warm sunlit apricot-gold & pale cream-buff, linear RGB)
    float3 root_c, tip_c;
    if (slot == 0u)      { root_c = float3(0.46f, 0.28f, 0.080f); tip_c = float3(0.74f, 0.54f, 0.205f); }
    else if (slot == 1u) { root_c = float3(0.52f, 0.35f, 0.125f); tip_c = float3(0.82f, 0.65f, 0.295f); }
    else if (slot == 2u) { root_c = float3(0.48f, 0.32f, 0.105f); tip_c = float3(0.78f, 0.60f, 0.265f); }
    else if (slot == 3u) { root_c = float3(0.42f, 0.24f, 0.062f); tip_c = float3(0.68f, 0.46f, 0.155f); }
    else if (slot == 4u) { root_c = float3(0.46f, 0.29f, 0.095f); tip_c = float3(0.74f, 0.54f, 0.215f); }
    else                 { root_c = float3(0.56f, 0.40f, 0.155f); tip_c = float3(0.88f, 0.74f, 0.375f); }

    float3 col = lerp(root_c, tip_c, smoothstep(0.10f, 0.88f, r_norm)) * lerp(0.88f, 1.12f, s_rnd);
    o.albedo_lin = col;
    o.alpha = alpha;
    o.height_mm = (1.0f - r_norm) * 0.35f + filament * 0.25f;
    o.roughness = lerp(0.84f, 0.72f, r_norm);
    o.sss_mask = lerp(0.82f, 1.00f, smoothstep(0.15f, 0.85f, r_norm));
    return o;
}

static FeatherEval eval_individual_feather(float2 uv, uint slot, uint seed, uint species) {
    if (species == 2u) return eval_chick_down(uv, slot, seed);
    FeatherEval o;
    float v = (uv.y - 0.03f) / 0.94f, vc = saturate(v);
    float curve_amp = (species == 1u) ? ((slot == 4u) ? 0.022f : 0.008f)
                    : ((slot == 4u) ? 0.042f : ((slot == 5u) ? 0.055f : ((slot == 1u || slot == 3u) ? 0.024f : 0.010f)));
    float du = uv.x - (0.5f + curve_amp * (vc * vc - 0.35f * vc));
    float sgn = (du >= 0.0f) ? 1.0f : -1.0f, au = abs(du);

    float half_w = 0.30f, barb_angle = 0.48f, barb_freq = 96.0f, fringe_amt = 0.40f, split_amt = 0.22f;
    if (species == 1u) {
        // Heritage Hen: ALL 6 slots softly rounded/oval (ZERO pointed rooster hackles or saddle spikes!)
        float w_base = (slot == 0u) ? 0.36f : ((slot == 1u) ? 0.34f : ((slot == 5u) ? 0.44f : 0.42f));
        float tip_p  = (slot == 1u) ? 0.56f : ((slot == 5u) ? 0.38f : 0.44f);
        half_w = w_base * pow(max(vc, 1e-4f), 0.28f) * pow(max(1.0f - vc, 1e-4f), tip_p) * 1.88f;
        barb_angle = (slot == 5u) ? 0.58f : 0.52f;
        barb_freq = (slot == 5u) ? 118.0f : 132.0f;
        fringe_amt = (slot == 5u) ? 0.82f : 0.56f;
        split_amt = (slot == 5u) ? 0.28f : 0.16f;
    } else if (slot == 0u) {
        half_w = 0.35f * pow(max(vc, 1e-4f), 0.34f) * pow(max(1.0f - vc, 1e-4f), 0.62f) * 1.96f;
        barb_angle = 0.50f; barb_freq = 112.0f; fringe_amt = 0.56f; split_amt = 0.18f;
    } else if (slot == 1u) {
        half_w = 0.25f * pow(max(vc, 1e-4f), 0.26f) * pow(max(1.0f - vc, 1e-4f), 1.30f) * 2.30f;
        barb_angle = 0.34f; barb_freq = 148.0f; fringe_amt = 0.78f; split_amt = 0.34f;
    } else if (slot == 2u) {
        half_w = 0.44f * pow(max(vc, 1e-4f), 0.28f) * pow(max(1.0f - vc, 1e-4f), 0.42f) * 1.84f;
        barb_angle = 0.56f; barb_freq = 128.0f; fringe_amt = 0.68f; split_amt = 0.20f;
    } else if (slot == 3u) {
        half_w = 0.28f * pow(max(vc, 1e-4f), 0.26f) * pow(max(1.0f - vc, 1e-4f), 1.14f) * 2.20f;
        barb_angle = 0.38f; barb_freq = 142.0f; fringe_amt = 0.74f; split_amt = 0.32f;
    } else if (slot == 4u) {
        float asym = (sgn > 0.0f) ? 1.10f : 0.88f;
        half_w = 0.35f * pow(max(vc, 1e-4f), 0.24f) * pow(max(1.0f - vc, 1e-4f), 0.56f) * 1.88f * asym;
        barb_angle = 0.48f; barb_freq = 136.0f; fringe_amt = 0.48f; split_amt = 0.26f;
    } else {
        float asym = (sgn > 0.0f) ? 1.08f : 0.90f;
        half_w = 0.34f * pow(max(vc, 1e-4f), 0.24f) * pow(max(1.0f - vc, 1e-4f), 0.62f) * 1.94f * asym;
        barb_angle = 0.44f; barb_freq = 138.0f; fringe_amt = 0.46f; split_amt = 0.26f;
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

    // 1:1 Photorealistic Palette (linear RGB) for Rooster (species 0) and Heritage Hen (species 1)
    float3 root_c, mid_c, tip_c, rach_c;
    float base_rgh = 0.48f;
    if (species == 1u) {
        // Heritage Hen: deep rich warm reddish-chestnut / mahogany-russet (1:1 heritage_hen_reference)
        if (slot == 0u) {
            root_c = float3(0.028f, 0.008f, 0.002f); mid_c = float3(0.082f, 0.020f, 0.004f);
            tip_c  = float3(0.135f, 0.036f, 0.007f); rach_c = float3(0.105f, 0.028f, 0.005f); base_rgh = 0.50f;
        } else if (slot == 1u) {
            root_c = float3(0.024f, 0.007f, 0.002f); mid_c = float3(0.098f, 0.024f, 0.004f);
            tip_c  = float3(0.185f, 0.056f, 0.009f); rach_c = float3(0.155f, 0.046f, 0.008f); base_rgh = 0.46f;
        } else if (slot == 2u) {
            root_c = float3(0.022f, 0.006f, 0.002f); mid_c = float3(0.072f, 0.019f, 0.004f);
            tip_c  = float3(0.118f, 0.035f, 0.008f); rach_c = float3(0.095f, 0.028f, 0.006f); base_rgh = 0.54f;
        } else if (slot == 3u) {
            root_c = float3(0.024f, 0.007f, 0.002f); mid_c = float3(0.086f, 0.022f, 0.005f);
            tip_c  = float3(0.142f, 0.044f, 0.009f); rach_c = float3(0.112f, 0.034f, 0.007f); base_rgh = 0.50f;
        } else if (slot == 4u) {
            root_c = float3(0.020f, 0.006f, 0.002f); mid_c = float3(0.076f, 0.020f, 0.004f);
            tip_c  = float3(0.128f, 0.038f, 0.008f); rach_c = float3(0.098f, 0.028f, 0.006f); base_rgh = 0.48f;
        } else {
            root_c = float3(0.042f, 0.015f, 0.004f); mid_c = float3(0.108f, 0.042f, 0.012f);
            tip_c  = float3(0.168f, 0.072f, 0.022f); rach_c = float3(0.125f, 0.050f, 0.014f); base_rgh = 0.64f;
        }
    } else if (slot == 0u) {
        // Crown/cheek micro-feathers: smooth warm copper-auburn (0 dark nape step!)
        root_c = float3(0.055f, 0.014f, 0.003f); mid_c = float3(0.135f, 0.028f, 0.003f);
        tip_c  = float3(0.225f, 0.058f, 0.006f); rach_c = float3(0.155f, 0.038f, 0.004f); base_rgh = 0.46f;
    } else if (slot == 1u) {
        // Neck hackles: warm burnt-copper root -> rich golden-amber silk tips
        root_c = float3(0.048f, 0.011f, 0.002f); mid_c = float3(0.160f, 0.034f, 0.003f);
        tip_c  = float3(0.325f, 0.110f, 0.009f); rach_c = float3(0.225f, 0.068f, 0.007f); base_rgh = 0.40f;
    } else if (slot == 2u) {
        // Chest, belly & thighs: low-contrast velvety obsidian-charcoal (ZERO speckled mosaic!)
        root_c = float3(0.006f, 0.0055f, 0.0055f); mid_c = float3(0.0085f, 0.008f, 0.008f);
        tip_c  = float3(0.0135f, 0.0115f, 0.0105f); rach_c = float3(0.0075f, 0.007f, 0.007f); base_rgh = 0.54f;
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
    FeatherEval c = eval_individual_feather(tile_uv, slot, p.seed, p.species);

    float du = 3.0f / float(p.atlas_size), dv = 2.0f / float(p.atlas_size);
    float hx = eval_individual_feather(tile_uv + float2(du, 0.0f), slot, p.seed, p.species).height_mm - eval_individual_feather(tile_uv - float2(du, 0.0f), slot, p.seed, p.species).height_mm;
    float hy = eval_individual_feather(tile_uv + float2(0.0f, dv), slot, p.seed, p.species).height_mm - eval_individual_feather(tile_uv - float2(0.0f, dv), slot, p.seed, p.species).height_mm;
    float edge_fade = smoothstep(0.22f, 0.82f, c.alpha);
    float3 n_ts = normalize(float3(clamp(-hx * 0.95f, -0.65f, 0.65f) * edge_fade, clamp(-hy * 0.95f, -0.65f, 0.65f) * edge_fade, 1.0f));
    out_albedo_alpha[tid.xy] = float4(lod_linear_to_srgb(c.albedo_lin), c.alpha);
    out_nrm_rgh_sss[tid.xy]  = float4(n_ts.x * 0.5f + 0.5f, n_ts.y * 0.5f + 0.5f, c.roughness, c.sss_mask);
}
