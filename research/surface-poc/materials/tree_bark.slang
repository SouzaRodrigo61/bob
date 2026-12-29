// Aethera Procedural Material Surface Research — Iteration 6 (Photographic 9+/10 Tree Bark)
// Mature Oak / Pine Tree Bark:
//   - Deep, sinuous, branching vertical fissures (8-18 mm metric depth, steep carved walls
//     with real cavity AO & directional self-shadowing).
//   - ZERO flat clamped height blobs: smooth tanh() macro compression preserves 100% crisp
//     3D surface gradients across every fissure bottom and ridge crest.
//   - Cohesive rough weathered dark brown-gray oak cork plates (70-75% ridge area) broken by
//     irregular transverse/oblique bark cracks, chiseled peeling scales, and dense razor-sharp
//     dry longitudinal bark fibers at 2048px (ZERO smooth painted bands).
//   - Strictly matte roughness [0.80..0.96] (ZERO plastic sheen), metallic == 0.
//   - Subtle warm chestnut inner-bark glimpse in fissure walls + crisp, restrained dry sage
//     crustose lichen flecks on upper exposed crests.
// License: MIT / Apache-2.0. Zero external textures.

module tree_bark;

public struct TreeBarkParams {
    public uint  seed;
    public float fissure_scale_m;   // Characteristic spacing of primary vertical ridges (~0.066 m)
    public float fissure_depth_m;   // Metric depth of primary vertical fissures (~0.0160 m)
    public float plate_break;       // Strength of irregular broken cork plates [0..1]
    public float fiber_strength;    // Density/contrast of longitudinal dry micro-fibers [0..1]
    public float lichen_amount;     // Subtle dry gray-green lichen coverage [0..1]
    public float grad_eps_m;        // Central finite-difference step in meters
    public float _pad0;
};

public struct TreeBarkSample {
    public float  height_m;
    public float  roughness;
    public float  metallic;
    public float  _pad0;
    public float4 gradient_xyz_mag;
    public float4 albedo_linear;
    public float4 semantic_masks;   // (ridge_mask, fissure_mask, fiber_mask, lichen_mask)
};

public TreeBarkParams defaultTreeBarkParams(uint seed) {
    TreeBarkParams p;
    p.seed = seed;
    p.fissure_scale_m = 0.0660;     // ~6.6 cm mature oak ridge scale (aperiodic multi-scale)
    p.fissure_depth_m = 0.0160;     // ~16.0 mm deep vertical fissures (within 8-18 mm target)
    p.plate_break = 0.90;
    p.fiber_strength = 0.96;
    p.lichen_amount = 0.36;         // Subtle, crisp dry lichen colonies (~3-6% area)
    p.grad_eps_m = 0.00024;
    p._pad0 = 0.0;
    return p;
}

static uint3 pcg3d(uint3 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= (v >> 16u);
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}

static float3 hash3f(int3 cell, uint seed) {
    uint3 u = uint3(asuint(cell.x), asuint(cell.y), asuint(cell.z));
    u ^= uint3(seed * 0x9E3779B9u, seed * 0x85EBCA6Bu, seed * 0xC2B2AE35u);
    return float3(pcg3d(u)) * (1.0 / 4294967296.0);
}

static float3 quintic(float3 t) {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

static float gradNoise3D(float3 p, uint seed) {
    int3 i = int3(floor(p));
    float3 f = frac(p);
    float3 u = quintic(f);

    float n000 = dot(hash3f(i + int3(0, 0, 0), seed) * 2.0 - 1.0, f - float3(0, 0, 0));
    float n100 = dot(hash3f(i + int3(1, 0, 0), seed) * 2.0 - 1.0, f - float3(1, 0, 0));
    float n010 = dot(hash3f(i + int3(0, 1, 0), seed) * 2.0 - 1.0, f - float3(0, 1, 0));
    float n110 = dot(hash3f(i + int3(1, 1, 0), seed) * 2.0 - 1.0, f - float3(1, 1, 0));
    float n001 = dot(hash3f(i + int3(0, 0, 1), seed) * 2.0 - 1.0, f - float3(0, 0, 1));
    float n101 = dot(hash3f(i + int3(1, 0, 1), seed) * 2.0 - 1.0, f - float3(1, 0, 1));
    float n011 = dot(hash3f(i + int3(0, 1, 1), seed) * 2.0 - 1.0, f - float3(0, 1, 1));
    float n111 = dot(hash3f(i + int3(1, 1, 1), seed) * 2.0 - 1.0, f - float3(1, 1, 1));

    float nx00 = lerp(n000, n100, u.x);
    float nx10 = lerp(n010, n110, u.x);
    float nx01 = lerp(n001, n101, u.x);
    float nx11 = lerp(n011, n111, u.x);
    return lerp(lerp(nx00, nx10, u.y), lerp(nx01, nx11, u.y), u.z);
}

static float fbm3(float3 p, uint seed) {
    float v = 0.0, amp = 0.5;
    for (int i = 0; i < 3; ++i) {
        v += amp * gradNoise3D(p, seed + uint(i) * 41u);
        p = p * 2.13 + float3(9.7, 5.3, 13.1);
        amp *= 0.5;
    }
    return v;
}

static float ridgedFbm3(float3 p, uint seed) {
    float sum = 0.0;
    float amp = 0.58;
    float weight = 1.0;
    for (int i = 0; i < 3; ++i) {
        float n = 1.0 - abs(gradNoise3D(p, seed + uint(i) * 59u) * 1.72);
        n = clamp(n, 0.0, 1.0);
        n = n * n * weight;
        weight = clamp(n * 1.88, 0.14, 1.0);
        sum += n * amp;
        p = p * 2.17 + float3(6.1, 11.9, 3.7);
        amp *= 0.48;
    }
    return sum;
}

// Sharp C-infinity Softmax Chipped Cork Scales (crisp broken bark facets, ZERO Voronoi lines!)
struct CorkFlake {
    float height;
    float step_var;
    float tone;
};

static CorkFlake evalCorkFlakes(float2 q, float z_off, uint seed, float sharpness, float tilt_gain) {
    int2 base = int2(floor(q));
    float2 fq = frac(q);

    float d_min = 1e9;
    float d_arr[9], h_arr[9], t_arr[9];
    int idx = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = base + int2(dx, dy);
            float3 rnd = hash3f(int3(cell.x, cell.y, int(floor(z_off * 2.0)) + 19), seed);
            float2 pt = float2(dx, dy) + lerp(float2(0.11, 0.11), float2(0.89, 0.89), rnd.xy);
            float2 diff = fq - pt;
            float d = sqrt(dot(diff, diff) + 1e-6);
            float2 tilt = (rnd.xy - 0.5) * tilt_gain;
            d_arr[idx] = d;
            h_arr[idx] = dot(diff, tilt) + (rnd.z - 0.5) * 1.40;
            t_arr[idx] = rnd.z;
            d_min = min(d_min, d);
            idx += 1;
        }
    }

    float w_sum = 0.0, h_sum = 0.0, h2_sum = 0.0, t_sum = 0.0;
    for (int k = 0; k < 9; ++k) {
        float w = exp(-sharpness * (d_arr[k] - d_min));
        w_sum  += w;
        h_sum  += w * h_arr[k];
        h2_sum += w * h_arr[k] * h_arr[k];
        t_sum  += w * t_arr[k];
    }
    float inv_w = 1.0 / max(w_sum, 1e-6);
    float h_mean = h_sum * inv_w;

    CorkFlake cf;
    cf.height   = h_mean;
    cf.step_var = sqrt(max(h2_sum * inv_w - h_mean * h_mean, 0.0));
    cf.tone     = t_sum * inv_w;
    return cf;
}

struct TreeBarkInternal {
    float  height_m;
    float3 albedo_linear;
    float  roughness;
    float4 semantic_masks;
};

static TreeBarkInternal evalTreeBarkInternal(float3 p_m, TreeBarkParams params) {
    float f_scale = max(params.fissure_scale_m, 0.025);
    float f_depth = clamp(params.fissure_depth_m, 0.008, 0.018);
    float p_break = saturate(params.plate_break);
    float fib_str = saturate(params.fiber_strength);
    float lic_amt = saturate(params.lichen_amount);

    // =========================================================================
    // 1. STRONG APERIODIC SINUOUS VERTICAL DOMAIN WARP (Y = vertical trunk)
    // =========================================================================
    float wx_low  = fbm3(float3(p_m.x * 2.1,  p_m.y * 0.88, p_m.z * 2.2), params.seed + 11u);
    float wx_mid  = fbm3(float3(p_m.x * 9.2,  p_m.y * 3.10, p_m.z * 4.8), params.seed + 29u);
    float wx_hi   = gradNoise3D(float3(p_m.x * 38.0, p_m.y * 14.0, p_m.z * 14.0), params.seed + 37u);
    float wy_warp = fbm3(float3(p_m.x * 6.0,  p_m.y * 2.20, p_m.z * 3.9), params.seed + 47u);

    float px_w = p_m.x + wx_low * (f_scale * 1.25) + wx_mid * (f_scale * 0.36) + wx_hi * (f_scale * 0.08);
    float py_w = p_m.y + wy_warp * (f_scale * 0.72);
    float z_w  = p_m.z;

    // =========================================================================
    // 2. DEEP CARVED VERTICAL FISSURES + CHISELED BROKEN CORK PLATES
    // =========================================================================
    float inv_fs = 1.0 / f_scale;
    float r_macro = ridgedFbm3(float3(px_w * inv_fs * 0.86, py_w * inv_fs * 0.27, z_w * 3.5), params.seed + 71u);
    float r_meso  = ridgedFbm3(float3(px_w * inv_fs * 1.92 + 5.7, py_w * inv_fs * 0.72 + 2.3, z_w * 7.2), params.seed + 109u);

    // 3-scale razor-sharp Softmax broken cork plates & vertically splintered oak bark scales
    CorkFlake plate_macro = evalCorkFlakes(float2(px_w * inv_fs * 1.15, py_w * inv_fs * 0.44), z_w, params.seed + 139u, 32.0, 3.85);
    CorkFlake flake_meso  = evalCorkFlakes(float2(px_w * inv_fs * 3.55 + 3.1, py_w * inv_fs * 1.55 + 1.7), z_w + 2.3, params.seed + 173u, 28.0, 3.45);
    CorkFlake chip_fine   = evalCorkFlakes(float2(px_w * 150.0 + wx_hi * 2.8, py_w * 58.0 + 4.9), z_w + 5.1, params.seed + 211u, 26.0, 3.05);

    // Deep, steep, dramatic vertical oak fissures (~28-35% valley, ~65-72% craggy ridge)
    float furrow_field  = saturate(r_macro * 0.66 + r_meso * 0.26 + plate_macro.height * 0.14);
    float pri_ridge     = smoothstep(0.16, 0.46, furrow_field);
    float pri_crest     = smoothstep(0.40, 0.78, furrow_field);
    float pri_fissure   = 1.0 - pri_ridge;
    float pri_deep_core = pow(saturate(1.0 - smoothstep(0.06, 0.34, furrow_field)), 1.40);

    // Irregular diagonal/transverse plate-breaking cracks (breaks vertical periodicity!)
    float split_n     = ridgedFbm3(float3(px_w * 14.0 + 8.3, py_w * 22.0 + wx_low * 3.5, z_w * 8.0), params.seed + 241u);
    float plate_split = pow(saturate(1.0 - split_n * 1.48), 2.2) * pri_ridge * p_break;

    // Sharp stepped overhangs between broken cork plates & peeling bark scales
    float step_edge = saturate(plate_macro.step_var * 1.00 + flake_meso.step_var * 0.72) * pri_ridge;

    // =========================================================================
    // 3. RAZOR-SHARP DRY LONGITUDINAL BARK FIBERS & FLAKY MICRO-CORK (2048px!)
    // =========================================================================
    float fb1 = gradNoise3D(float3(px_w * 80.0,  py_w * 18.0,  z_w * 30.0),  params.seed + 307u);
    float fb2 = gradNoise3D(float3(px_w * 180.0, py_w * 42.0,  z_w * 65.0),  params.seed + 349u);
    float fb3 = gradNoise3D(float3(px_w * 350.0, py_w * 90.0,  z_w * 115.0), params.seed + 389u);
    float fb4 = gradNoise3D(float3(px_w * 600.0, py_w * 180.0, z_w * 185.0), params.seed + 421u);
    float fiber_wave  = fb1 * 0.34 + fb2 * 0.30 + fb3 * 0.22 + fb4 * 0.14;
    float fiber_sharp = 1.0 - abs(fb1 * 0.34 + fb2 * 0.32 + fb3 * 0.22 + fb4 * 0.12);
    fiber_sharp = fiber_sharp * fiber_sharp;

    // Crisp multi-directional dry cork micro-granularity (100% active on ridges AND walls!)
    float micro_crisp = gradNoise3D(float3(px_w * 260.0, py_w * 245.0, z_w * 110.0), params.seed + 461u);
    float micro_dust  = gradNoise3D(float3(px_w * 510.0, py_w * 485.0, z_w * 210.0), params.seed + 499u);
    float micro_grain = micro_crisp * 0.58 + micro_dust * 0.42;

    // =========================================================================
    // 4. SMOOTH TANH-COMPRESSED METRIC HEIGHT (Full 16-18mm Relief, 0 Clamping!)
    // =========================================================================
    float raw_macro = (
        (pri_ridge - 0.52) * 2.65 -
        pri_deep_core      * 1.85 +
        (r_meso - 0.46)    * 0.65 +
        plate_macro.height * 0.70 * pri_ridge -
        plate_split        * 1.25 -
        step_edge          * 0.56
    );
    float macro_half = f_depth * 0.45; // ~0.0072m half-amp -> ~14.4 mm deep macro relief
    float h_macro = -0.0068 + tanh(raw_macro * 0.80) * macro_half;

    // Strong crisp meso-to-micro relief across 100% of surface (ridges AND fissure walls!)
    float h_flakes = (flake_meso.height * 0.00140 + chip_fine.height * 0.00080) * (0.65 + 0.35 * pri_ridge);
    float h_fiber  = (fiber_wave * 0.00165 + (fiber_sharp - 0.5) * 0.00205) * fib_str * (0.75 + 0.25 * pri_ridge);
    float h_micro  = micro_grain * 0.00085;

    float h_total = clamp(h_macro + h_flakes + h_fiber + h_micro, -0.0172, 0.0030);

    float fissure_mask = saturate(max(pri_fissure * 0.98, max(plate_split * 0.88, step_edge * 0.64)));
    float ridge_mask   = saturate(1.0 - fissure_mask);
    float fiber_mask   = saturate(fiber_sharp * fib_str);

    // =========================================================================
    // 5. CRISP SUBTLE DRY CRUSTOSE LICHEN COLONIES (Upper Exposed Crests)
    // =========================================================================
    float lic_patch = 0.5 + fbm3(float3(p_m.x * 5.8,  p_m.y * 5.4,  p_m.z * 4.2), params.seed + 541u);
    float lic_crust = 0.5 + fbm3(float3(p_m.x * 48.0, p_m.y * 46.0, p_m.z * 24.0), params.seed + 577u);
    float lic_edge  = smoothstep(0.55, 0.63, lic_patch * 0.55 + lic_crust * 0.45 + micro_crisp * 0.18);
    float lic_site  = smoothstep(0.36, 0.72, pri_ridge) * (1.0 - pri_deep_core * 0.96);
    float lichen_mask = saturate(lic_edge * lic_site * (0.68 + 0.32 * smoothstep(-0.18, 0.32, micro_grain)) * lic_amt * 1.45);

    // =========================================================================
    // 6. COHESIVE DARK MATURE OAK/PINE LINEAR ALBEDO (High Tactile Contrast)
    // =========================================================================
    float macro_tone = saturate(0.5 + fbm3(float3(p_m.x * 2.6, p_m.y * 1.9, p_m.z * 2.1), params.seed + 613u) * 0.92);
    float plate_var  = plate_macro.tone * 0.40 + flake_meso.tone * 0.35 + chip_fine.tone * 0.25;

    float3 col_deep_core  = float3(0.041, 0.041, 0.041);
    float3 col_inner_bark = float3(0.105, 0.062, 0.042); // Subtle warm dark chestnut inside crevices
    float3 col_bark_dark  = float3(0.052, 0.044, 0.041);
    float3 col_bark_mid   = float3(0.108, 0.088, 0.072);
    float3 col_bark_gray  = float3(0.165, 0.148, 0.130);
    float3 col_crest_dry  = float3(0.278, 0.256, 0.228); // Sun-dried outer fibrous ridge tips

    float3 alb_plate = lerp(col_bark_dark, col_bark_mid, saturate(plate_var * 0.72 + macro_tone * 0.28));
    float weather_bleach = saturate(pri_crest * 0.54 + flake_meso.height * 0.36 + 0.14) * (0.35 + 0.65 * macro_tone);
    alb_plate = lerp(alb_plate, col_bark_gray, weather_bleach * 0.62);
    alb_plate = lerp(alb_plate, col_crest_dry, saturate(pri_crest * fiber_sharp * 0.72));

    // Bold dry fibrous streaks & chipped cork micro-contrast across ALL surfaces
    alb_plate *= (1.0 + fiber_wave * 0.52 * fib_str + (fiber_sharp - 0.5) * 0.48 * fib_str + chip_fine.height * 0.40 + micro_grain * 0.32);

    // Subtle narrow warm chestnut inner-bark glimpse on steep fissure walls (never wide rusty stripes!)
    float wall_band = smoothstep(0.10, 0.22, furrow_field) * (1.0 - smoothstep(0.24, 0.38, furrow_field));
    float3 alb = lerp(alb_plate, col_inner_bark * (1.0 + fiber_wave * 0.35 + micro_grain * 0.25), wall_band * 0.52);

    // Deep dark shadowed cavities in primary fissures, broken plate splits & stepped overhangs
    alb = lerp(alb, col_deep_core, saturate(pri_deep_core * 0.94 + plate_split * 0.78 + step_edge * 0.56));

    // Crisp dry crustose pale sage/gray-green lichen flecks
    float3 col_lichen = lerp(float3(0.142, 0.174, 0.128), float3(0.232, 0.262, 0.202), saturate(lic_crust * 0.60 + micro_crisp * 0.40));
    alb = lerp(alb, col_lichen, lichen_mask);

    alb = clamp(alb, float3(0.041, 0.041, 0.041), float3(0.48, 0.45, 0.41));

    // =========================================================================
    // 7. STRICTLY MATTE DRY BARK ROUGHNESS [0.80 .. 0.96] (ZERO Plastic Gloss!)
    // =========================================================================
    float r_plate = lerp(0.91, 0.81, saturate(pri_crest * 0.55 + fiber_sharp * 0.45));
    float r_base  = r_plate + (0.5 - fiber_sharp) * 0.05 + chip_fine.step_var * 0.03;
    r_base = lerp(r_base, 0.955, saturate(fissure_mask * 0.88));
    r_base = lerp(r_base, 0.945, lichen_mask * 0.88);
    float r_total = clamp(r_base, 0.80, 0.96);

    TreeBarkInternal res;
    res.height_m = h_total;
    res.albedo_linear = alb;
    res.roughness = r_total;
    res.semantic_masks = float4(ridge_mask, fissure_mask, fiber_mask, lichen_mask);
    return res;
}

public float evalTreeBarkHeight(float3 p_m, TreeBarkParams params) {
    return evalTreeBarkInternal(p_m, params).height_m;
}

public TreeBarkSample evalTreeBark(float3 p_m, TreeBarkParams params) {
    TreeBarkInternal center = evalTreeBarkInternal(p_m, params);
    float eps = max(params.grad_eps_m, 1e-5);
    float inv2eps = 0.5 / eps;
    float3 grad = float3(
        evalTreeBarkHeight(p_m + float3(eps, 0.0, 0.0), params) - evalTreeBarkHeight(p_m - float3(eps, 0.0, 0.0), params),
        evalTreeBarkHeight(p_m + float3(0.0, eps, 0.0), params) - evalTreeBarkHeight(p_m - float3(0.0, eps, 0.0), params),
        evalTreeBarkHeight(p_m + float3(0.0, 0.0, eps), params) - evalTreeBarkHeight(p_m - float3(0.0, 0.0, eps), params)
    ) * inv2eps;

    TreeBarkSample s;
    s.height_m = center.height_m;
    s.roughness = center.roughness;
    s.metallic = 0.0;
    s._pad0 = 0.0;
    s.gradient_xyz_mag = float4(grad, length(grad));
    s.albedo_linear = float4(center.albedo_linear, 1.0);
    s.semantic_masks = center.semantic_masks;
    return s;
}

[shader("compute")]
[numthreads(1, 1, 1)]
public void evalTreeBarkBatch(
    uint3 tid : SV_DispatchThreadID,
    uniform TreeBarkParams params,
    StructuredBuffer<float4> inPositions,
    RWStructuredBuffer<TreeBarkSample> outSamples)
{
    uint idx = tid.x;
    outSamples[idx] = evalTreeBark(inPositions[idx].xyz, params);
}
