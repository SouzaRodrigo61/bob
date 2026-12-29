// Aethera Procedural Material Surface Research — Worker E / Iteration 2b (Photographic Granite)
// Rough Unpolished Natural Granite: angular broken rock facets, deep spall cavities,
// bold interlocking quartz / feldspar / biotite crystalline speckle, ZERO wormy contour lines.
// License: MIT / Apache-2.0. Zero external textures.

module granite;

public struct GraniteParams {
    public uint  seed;
    public float grain_scale_m;
    public float fracture_scale_m;
    public float fracture_strength;
    public float polish;
    public float warmth;
    public float grad_eps_m;
    public float _pad0;
};

public struct GraniteSample {
    public float  height_m;
    public float  roughness;
    public float  metallic;
    public float  _pad0;
    public float4 gradient_xyz_mag;
    public float4 albedo_linear;
    public float4 semantic_masks;
};

public GraniteParams defaultGraniteParams(uint seed) {
    GraniteParams p;
    p.seed = seed;
    p.grain_scale_m = 0.0078;
    p.fracture_scale_m = 0.1300;
    p.fracture_strength = 0.85;
    p.polish = 0.0;
    p.warmth = 0.35;
    p.grad_eps_m = 0.00030;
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

static float fbm5(float3 p, uint seed) {
    float v = 0.0, amp = 0.5;
    for (int i = 0; i < 5; ++i) {
        v += amp * gradNoise3D(p, seed + uint(i) * 37u);
        p = p * 2.08 + float3(11.3, 7.1, 5.7);
        amp *= 0.5;
    }
    return v;
}

struct GraniteInternal {
    float  height_m;
    float3 albedo_linear;
    float  roughness;
    float4 semantic_masks;
};

static GraniteInternal evalGraniteInternal(float3 p_m, GraniteParams params) {
    float gs = max(params.grain_scale_m, 0.001);
    float fs = max(params.fracture_scale_m, 0.02);
    float polish = saturate(params.polish);
    float frac_str = saturate(params.fracture_strength);
    float warmth = saturate(params.warmth);

    // 1. Broad Angular Broken-Rock Macro Relief (NO closed wormy contour lines!)
    float3 p_macro = p_m / fs;
    float3 m_warp = float3(
        gradNoise3D(p_macro * 1.2, params.seed + 11u),
        gradNoise3D(p_macro * 1.2 + float3(9.3, 4.1, 2.7), params.seed + 23u),
        gradNoise3D(p_macro * 1.2 + float3(3.1, 12.8, 7.4), params.seed + 37u)
    );
    // Intersecting planar cleavage facets via sharp min/max of multi-scale warped FBM
    float f_a = fbm5(p_macro * 1.1 + m_warp * 0.45, params.seed + 59u);
    float f_b = fbm5(p_macro * 1.9 + float3(6.2, 3.8, 1.9) - m_warp * 0.35, params.seed + 97u);
    float facet = max(f_a, f_b * 0.85) - 0.35 * min(f_a, f_b);
    float h_macro = facet * 0.0115;

    // Deep irregular spall cavities / weathered rock pockets
    float spall_raw = fbm5(p_m * 14.0 + m_warp * 0.75, params.seed + 157u);
    float spall_pit = smoothstep(0.14, 0.46, -spall_raw) * frac_str;

    // 2. Bold Salt-and-Pepper Interlocking Crystalline Mineral Grain (3-8 mm readable crystals, zero static!)
    float3 p_c = p_m / gs;
    float3 c_warp = float3(
        gradNoise3D(p_c * 0.65, params.seed + 211u),
        gradNoise3D(p_c * 0.65 + float3(7.1, 3.3, 11.4), params.seed + 239u),
        gradNoise3D(p_c * 0.65 + float3(2.9, 14.2, 5.1), params.seed + 263u)
    );
    float3 pw = p_c + c_warp * 0.65;

    float c1 = gradNoise3D(pw * 0.75, params.seed + 307u);
    float c2 = gradNoise3D(pw * 1.45 + float3(4.3, 8.1, 2.5), params.seed + 337u);
    float c3 = gradNoise3D(pw * 2.40 + float3(9.2, 1.7, 6.8), params.seed + 373u);
    float grit = gradNoise3D(pw * 3.20 + float3(2.1, 5.4, 9.3), params.seed + 409u);

    // Biotite / Hornblende: readable dark charcoal crystal clusters (~24%)
    float bio_f = c2 * 0.60 + c3 * 0.40;
    float w_biotite = smoothstep(0.10, 0.28, bio_f);

    // Smoky Quartz: translucent medium-cool gray glassy crystals (~34%)
    float qtz_f = c1 * 0.58 - c2 * 0.22 + c3 * 0.20;
    float w_quartz = smoothstep(0.02, 0.24, qtz_f) * (1.0 - w_biotite);

    // Alkali Feldspar: warm-gray / pale crystalline matrix (~42%)
    float w_feldspar = saturate(1.0 - w_biotite - w_quartz);

    // Crisp crystalline & rock-face relief (zero 1-pixel firefly noise)
    float h_crystal = (w_quartz * 0.00120 + w_feldspar * 0.00035 - w_biotite * 0.00095)
                    + c3 * 0.00060 + grit * 0.00022;

    float relief_atten = lerp(1.0, 0.08, polish);
    float h_total = clamp((h_macro + h_crystal) * relief_atten - spall_pit * 0.0042, -0.0085, 0.0055);

    // 3. High-Contrast Natural Quarried Granite Linear Albedo (rich medium-gray, zero chalky overexposure!)
    float mineral_var = fbm5(p_macro * 1.4 + float3(3.3, 7.7, 2.1), params.seed + 503u);

    // Feldspar: natural medium-light warm/cool gray [0.24..0.44]
    float f_v = clamp(0.32 + mineral_var * 0.12 + c1 * 0.08 + grit * 0.05, 0.20, 0.46);
    float3 alb_feld = lerp(float3(f_v * 0.99, f_v * 0.99, f_v * 0.97),
                           float3(f_v * 1.12, f_v * 0.96, f_v * 0.87),
                           saturate(warmth + mineral_var * 0.35));

    // Smoky Quartz: cool translucent mid-dark gray [0.14..0.28]
    float q_v = clamp(0.19 + qtz_f * 0.11 + grit * 0.04, 0.12, 0.30);
    float3 alb_quartz = float3(q_v * 0.94, q_v * 0.97, q_v * 1.03);

    // Biotite / Hornblende: rich dark charcoal-black crystal clusters [0.038..0.085]
    float b_v = clamp(0.048 - bio_f * 0.020 + grit * 0.015, 0.038, 0.085);
    float3 alb_biotite = float3(b_v * 0.95, b_v * 0.97, b_v * 1.05);

    float3 alb = w_feldspar * alb_feld + w_quartz * alb_quartz + w_biotite * alb_biotite;
    // Deep weathered spall cavities carry subtle darker mineral iron-gray patina
    alb = lerp(alb, float3(0.13, 0.125, 0.12), spall_pit * 0.55);
    alb *= lerp(1.0, 0.88, polish);
    alb = clamp(alb, float3(0.042, 0.042, 0.042), float3(0.68, 0.68, 0.68));

    // 4. Physical Roughness with Crisp Mica Cleavage Specular Micro-Glint
    float mica_glint = smoothstep(0.22, 0.65, grit) * w_biotite;
    float r_feld   = clamp(0.72 + c1 * 0.08 + grit * 0.08, 0.58, 0.86);
    float r_quartz = clamp(0.38 - qtz_f * 0.08 + grit * 0.06, 0.26, 0.52);
    float r_bio    = lerp(0.36, 0.16, mica_glint);
    float r_total  = lerp(w_feldspar * r_feld + w_quartz * r_quartz + w_biotite * r_bio, 0.12, polish);
    r_total = clamp(lerp(r_total, 0.90, spall_pit * 0.80), 0.16, 0.95);

    GraniteInternal res;
    res.height_m = h_total;
    res.albedo_linear = alb;
    res.roughness = r_total;
    res.semantic_masks = float4(w_quartz, w_feldspar, w_biotite, spall_pit);
    return res;
}

public float evalGraniteHeight(float3 p_m, GraniteParams params) {
    return evalGraniteInternal(p_m, params).height_m;
}

public GraniteSample evalGranite(float3 p_m, GraniteParams params) {
    GraniteInternal center = evalGraniteInternal(p_m, params);
    float eps = max(params.grad_eps_m, 1e-5);
    float inv2eps = 0.5 / eps;
    float3 grad = float3(
        evalGraniteHeight(p_m + float3(eps, 0.0, 0.0), params) - evalGraniteHeight(p_m - float3(eps, 0.0, 0.0), params),
        evalGraniteHeight(p_m + float3(0.0, eps, 0.0), params) - evalGraniteHeight(p_m - float3(0.0, eps, 0.0), params),
        evalGraniteHeight(p_m + float3(0.0, 0.0, eps), params) - evalGraniteHeight(p_m - float3(0.0, 0.0, eps), params)
    ) * inv2eps;

    GraniteSample s;
    s.height_m = center.height_m; s.roughness = center.roughness; s.metallic = 0.0; s._pad0 = 0.0;
    s.gradient_xyz_mag = float4(grad, length(grad));
    s.albedo_linear = float4(center.albedo_linear, 1.0);
    s.semantic_masks = center.semantic_masks;
    return s;
}

[shader("compute")]
[numthreads(1, 1, 1)]
public void evalGraniteBatch(
    uint3 tid : SV_DispatchThreadID,
    uniform GraniteParams params,
    StructuredBuffer<float4> inPositions,
    RWStructuredBuffer<GraniteSample> outSamples)
{
    uint idx = tid.x;
    outSamples[idx] = evalGranite(inPositions[idx].xyz, params);
}
