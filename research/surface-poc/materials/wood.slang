// Aethera Procedural Material Surface Research — Worker E / Iteration 2b (Photographic Wood)
// Natural Weathered Timber: irregular organic grain flow (ZERO periodic corduroy stripes!),
// crisp high-frequency longitudinal fiber bundles, open dark vessel pores, weathered splits,
// and sun-bleached silver-umber patina.
// License: MIT / Apache-2.0. Zero external textures.

module wood;

public struct WoodParams {
    public uint  seed;
    public float ring_width_m;
    public float pore_strength;
    public float knot_strength;
    public float weathering;
    public float timber_tone;
    public float grad_eps_m;
    public float _pad0;
};

public struct WoodSample {
    public float  height_m;
    public float  roughness;
    public float  metallic;
    public float  _pad0;
    public float4 gradient_xyz_mag;
    public float4 albedo_linear;
    public float4 semantic_masks;
};

public WoodParams defaultWoodParams(uint seed) {
    WoodParams p;
    p.seed = seed;
    p.ring_width_m = 0.0110;
    p.pore_strength = 0.85;
    p.knot_strength = 0.35;
    p.weathering = 0.50;
    p.timber_tone = 0.58;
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

struct WoodInternal {
    float  height_m;
    float3 albedo_linear;
    float  roughness;
    float4 semantic_masks;
};

static WoodInternal evalWoodInternal(float3 p_m, WoodParams params) {
    float pore_str = saturate(params.pore_strength);
    float knot_str = saturate(params.knot_strength);
    float weather  = saturate(params.weathering);
    float tone     = saturate(params.timber_tone);

    // 1. Wide Natural Weathered Planks (0.225 m = 4 planks per 0.90 m tile)
    float plank_w = 0.225;
    float plank_y = p_m.y / plank_w;
    int   plank_id = int(floor(plank_y));
    float plank_fy = frac(plank_y);
    float3 plank_rnd = hash3f(int3(plank_id, 19, 73), params.seed + 17u);

    float edge_d = min(plank_fy, 1.0 - plank_fy) * plank_w;
    float seam_wobble = gradNoise3D(float3(p_m.x * 24.0, p_m.y * 24.0, 0.0), params.seed + 23u) * 0.0008;
    float plank_seam = 1.0 - smoothstep(0.0004, 0.0032, edge_d + seam_wobble);

    // Per-plank offset + slight natural grain angle tilt (breaks horizontal FFT periodicity!)
    float grain_tilt = (plank_rnd.y - 0.5) * 0.065;
    float3 pp = float3(
        p_m.x + plank_rnd.x * 2.3,
        p_m.y + p_m.x * grain_tilt + plank_rnd.y * 0.65,
        p_m.z + plank_rnd.z * 0.35
    );

    // 2. Non-Periodic Organic Cathedral / Tangential Grain (NO uniform frac() corduroy stripes!)
    float warp_y = gradNoise3D(float3(pp.x * 1.8, pp.y * 6.5, pp.z * 4.0), params.seed + 29u) * 0.042
                 + gradNoise3D(float3(pp.x * 4.5, pp.y * 16.0, pp.z * 8.0), params.seed + 43u) * 0.012;
    float py_warped = pp.y + warp_y;

    // Sparse natural knot (3-neighbor X check -> ZERO cell boundary seam!)
    float knot_cell = floor(pp.x / 0.45);
    float knot_core = 0.0;
    for (int dk = -1; dk <= 1; ++dk) {
        int kc = int(knot_cell) + dk;
        float3 krnd = hash3f(int3(kc, plank_id, 5), params.seed + 701u);
        if (krnd.x < 0.42 && knot_str > 1e-4) {
            float kx = (float(kc) + 0.25 + 0.50 * krnd.y) * 0.45;
            float ky = (float(plank_id) + 0.28 + 0.44 * krnd.z) * plank_w;
            float2 kd = float2((pp.x - kx) * 0.48, p_m.y - ky);
            float dist = length(kd);
            float rad = lerp(0.012, 0.026, krnd.z);
            knot_core = max(knot_core, (1.0 - smoothstep(rad * 0.30, rad, dist)) * knot_str);
            py_warped += exp(-(dist * dist) / (2.0 * rad * rad * 3.8)) * rad * 1.3 * knot_str;
        }
    }

    // Organic non-periodic grain density (multi-scale anisotropic FBM instead of periodic sawtooth!)
    float g_macro = gradNoise3D(float3(pp.x * 2.4, py_warped * 32.0, pp.z * 12.0), params.seed + 61u);
    float g_mid   = gradNoise3D(float3(pp.x * 5.2, py_warped * 74.0, pp.z * 24.0), params.seed + 79u);
    float g_fine  = gradNoise3D(float3(pp.x * 11.0, py_warped * 155.0, pp.z * 40.0), params.seed + 97u);
    // Ridged cathedral grain veins (organic, irregular spacing!)
    float cathedral = 1.0 - abs(g_macro * 0.65 + g_mid * 0.35);
    float latewood  = smoothstep(0.42, 0.86, cathedral * cathedral + g_fine * 0.22);
    float earlywood = saturate(1.0 - latewood);

    // 3. Crisp High-Frequency Anisotropic Wood Fiber Bundles & Tactile Rough-Sawn Grit
    float f1 = gradNoise3D(float3(pp.x * 8.0,  py_warped * 95.0,  pp.z * 40.0), params.seed + 107u);
    float f2 = gradNoise3D(float3(pp.x * 16.0, py_warped * 175.0, pp.z * 60.0), params.seed + 131u);
    float f3 = gradNoise3D(float3(pp.x * 28.0, py_warped * 255.0, pp.z * 80.0), params.seed + 157u);
    float fiber = f1 * 0.45 + f2 * 0.35 + f3 * 0.20;
    float fiber_ridge = 1.0 - abs(f2 * 0.55 + f3 * 0.45);
    fiber_ridge = fiber_ridge * fiber_ridge;

    // 4. Open Elongated Vessel Pores (crisp dark recessed longitudinal channels!)
    float p_n1 = gradNoise3D(float3(pp.x * 16.0, py_warped * 165.0, pp.z * 60.0), params.seed + 223u);
    float p_n2 = gradNoise3D(float3(pp.x * 32.0, py_warped * 245.0, pp.z * 80.0), params.seed + 251u);
    float pore_groove = smoothstep(0.12, 0.42, p_n1 * 0.60 + p_n2 * 0.40) * (0.38 + 0.62 * earlywood) * pore_str;

    // 5. Deep Weathered Longitudinal Drying Checks / Grain Splits
    float chk_raw  = abs(gradNoise3D(float3(pp.x * 3.2, py_warped * 34.0, pp.z * 16.0), params.seed + 311u));
    float chk_gate = smoothstep(0.08, 0.48, gradNoise3D(float3(pp.x * 1.9, py_warped * 11.0, 0.0), params.seed + 337u) * 0.5 + 0.5);
    float weather_check = (1.0 - smoothstep(0.0, 0.042, chk_raw)) * chk_gate * saturate(weather + 0.35);

    // 6. Metric Height ([-0.0038 .. +0.0018] m — crisp tactile fibrous relief!)
    float h_plank_off = (plank_rnd.z - 0.5) * 0.00050;
    float h_ring      = (latewood - 0.40) * 0.00095;
    float h_fiber     = fiber * 0.00092 + (fiber_ridge - 0.5) * 0.00078;
    float h_pore      = -pore_groove * 0.00135;
    float h_check     = -weather_check * 0.00240;
    float h_seam      = -plank_seam * 0.00190;
    float h_knot      = knot_core * 0.00050;
    float h_total     = clamp(h_plank_off + h_ring + h_fiber + h_pore + h_check + h_seam + h_knot, -0.0038, 0.0018);

    // 7. Authentic Weathered Timber Linear Albedo (rich aged oak/walnut + silvered fibers)
    float3 early_oak = float3(0.28, 0.185, 0.112);
    float3 late_oak  = float3(0.13, 0.082, 0.048);
    float3 early_wal = float3(0.15, 0.095, 0.058);
    float3 late_wal  = float3(0.072, 0.046, 0.030);

    float pt = saturate(tone + (plank_rnd.x - 0.5) * 0.38);
    float3 alb = lerp(lerp(early_oak, early_wal, pt), lerp(late_oak, late_wal, pt), latewood);

    float macro_stain = gradNoise3D(float3(pp.x * 1.5, pp.y * 5.0, 0.0), params.seed + 409u) * 0.16;
    alb *= (1.0 + macro_stain + fiber * 0.18);
    alb *= lerp(1.0, 0.52, pore_groove);
    alb *= lerp(1.0, 0.42, weather_check);
    alb *= lerp(1.0, 0.48, plank_seam);
    alb = lerp(alb, float3(0.065, 0.042, 0.028), knot_core * 0.80);

    // Sun-bleached weathered silver-gray patina on raised fibrous grain
    float weather_patch = smoothstep(-0.18, 0.52, gradNoise3D(float3(pp.x * 2.1, pp.y * 7.5, 0.0), params.seed + 491u));
    float lum = dot(alb, float3(0.2126, 0.7152, 0.0722));
    float3 alb_silver = float3(lum * 1.12 + 0.065, lum * 1.09 + 0.060, lum * 1.04 + 0.055);
    alb = lerp(alb, alb_silver, weather * weather_patch * (0.35 + 0.50 * fiber_ridge) * (1.0 - weather_check));
    alb = clamp(alb, float3(0.042, 0.036, 0.032), float3(0.66, 0.62, 0.56));

    // 8. Matte-vs-Satin Roughness Contrast
    float r_base = lerp(0.80, 0.44, latewood) + (0.5 - fiber_ridge) * 0.10
                 + pore_groove * 0.16 + weather_check * 0.18 + plank_seam * 0.15;
    r_base = lerp(r_base, 0.38, knot_core * 0.65) + weather * weather_patch * 0.12;
    float r_total = clamp(r_base, 0.38, 0.92);

    WoodInternal res;
    res.height_m = h_total;
    res.albedo_linear = alb;
    res.roughness = r_total;
    res.semantic_masks = float4(earlywood, latewood, pore_groove, saturate(max(weather_check, plank_seam)));
    return res;
}

public float evalWoodHeight(float3 p_m, WoodParams params) {
    return evalWoodInternal(p_m, params).height_m;
}

public WoodSample evalWood(float3 p_m, WoodParams params) {
    WoodInternal center = evalWoodInternal(p_m, params);
    float eps = max(params.grad_eps_m, 1e-5);
    float inv2eps = 0.5 / eps;
    float3 grad = float3(
        evalWoodHeight(p_m + float3(eps, 0.0, 0.0), params) - evalWoodHeight(p_m - float3(eps, 0.0, 0.0), params),
        evalWoodHeight(p_m + float3(0.0, eps, 0.0), params) - evalWoodHeight(p_m - float3(0.0, eps, 0.0), params),
        evalWoodHeight(p_m + float3(0.0, 0.0, eps), params) - evalWoodHeight(p_m - float3(0.0, 0.0, eps), params)
    ) * inv2eps;

    WoodSample s;
    s.height_m = center.height_m; s.roughness = center.roughness; s.metallic = 0.0; s._pad0 = 0.0;
    s.gradient_xyz_mag = float4(grad, length(grad));
    s.albedo_linear = float4(center.albedo_linear, 1.0);
    s.semantic_masks = center.semantic_masks;
    return s;
}

[shader("compute")]
[numthreads(1, 1, 1)]
public void evalWoodBatch(
    uint3 tid : SV_DispatchThreadID,
    uniform WoodParams params,
    StructuredBuffer<float4> inPositions,
    RWStructuredBuffer<WoodSample> outSamples)
{
    uint idx = tid.x;
    outSamples[idx] = evalWood(inPositions[idx].xyz, params);
}
