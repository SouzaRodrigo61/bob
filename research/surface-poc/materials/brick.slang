// Aethera Procedural Material Surface Research — Worker E / Iteration 2b (Photographic Brick)
// Kiln-Fired Clay Brick Masonry: heavy hand-molded clay surface grit, deep firing pores,
// rich kiln-burn mottling & efflorescence, chipped edges, and Nyquist-clean coarse sandy mortar.
// License: MIT / Apache-2.0. Zero external textures.

module brick;

public struct BrickParams {
    public uint  seed;
    public float brick_length_m;
    public float brick_height_m;
    public float brick_depth_m;
    public float mortar_joint_m;
    public float mortar_depth_m;
    public float edge_chip;
    public float grad_eps_m;
};

public struct BrickSample {
    public float  height_m;
    public float  roughness;
    public float  metallic;
    public float  _pad0;
    public float4 gradient_xyz_mag;
    public float4 albedo_linear;
    public float4 semantic_masks;
};

public BrickParams defaultBrickParams(uint seed) {
    BrickParams p;
    p.seed = seed;
    p.brick_length_m = 0.1320;
    p.brick_height_m = 0.0410;
    p.brick_depth_m  = 0.0750;
    p.mortar_joint_m = 0.0064;
    p.mortar_depth_m = 0.0052;
    p.edge_chip      = 0.92;
    p.grad_eps_m     = 0.00028;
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

static float sdRoundedBox2D(float2 p, float2 halfExtents, float radius) {
    float2 q = abs(p) - halfExtents + float2(radius, radius);
    return length(max(q, float2(0.0, 0.0))) + min(max(q.x, q.y), 0.0) - radius;
}

struct BrickInternal {
    float  height_m;
    float3 albedo_linear;
    float  roughness;
    float4 semantic_masks;
};

static BrickInternal evalBrickInternal(float3 p_m, BrickParams params) {
    float L = max(params.brick_length_m, 0.05);
    float H = max(params.brick_height_m, 0.02);
    float J = max(params.mortar_joint_m, 0.002);
    float mortar_depth = clamp(params.mortar_depth_m, 0.0048, 0.0085);
    float chip_str = saturate(params.edge_chip);

    float pitch_x = L + J;
    float pitch_y = H + J;

    // Organic hand-laid course undulation & irregular bond offset (breaks rigid FFT periodicity)
    float course_wave = gradNoise3D(float3(p_m.x * 3.4, p_m.y * 2.6, 0.0), params.seed + 71u) * 0.0205;
    float y_laid = p_m.y + course_wave;
    int row = int(floor(y_laid / pitch_y));
    float3 row_rnd = hash3f(int3(row, 17, 0), params.seed + 83u);
    float stagger = (((row & 1) != 0) ? 0.5 : 0.0) * pitch_x + (row_rnd.x - 0.5) * 0.42 * pitch_x;
    float x_shifted = p_m.x + stagger + gradNoise3D(float3(p_m.x * 2.6, p_m.y * 3.4, 0.0), params.seed + 97u) * 0.0105;
    int col = int(floor(x_shifted / pitch_x));

    float lx = (x_shifted - (float(col) + 0.5) * pitch_x);
    float ly = (y_laid    - (float(row) + 0.5) * pitch_y);

    int3 brick_id = int3(col, row, 0);
    float3 rndA = hash3f(brick_id, params.seed + 101u);
    float3 rndB = hash3f(brick_id, params.seed + 257u);
    float3 rndC = hash3f(brick_id, params.seed + 419u);

    // 1. Hand-Molded Irregular Edge Wobble, Per-Brick Size Jitter & Chipped Kiln Corners
    float edge_wobble = gradNoise3D(p_m * 34.0, params.seed + 313u) * 0.0036
                      + gradNoise3D(p_m * 88.0 + float3(2.1, 9.4, 3.7), params.seed + 349u) * 0.0016;
    float chip_n1 = gradNoise3D(p_m * 56.0 + float3(5.3, 11.7, 2.1), params.seed + 389u);
    float chip_n2 = gradNoise3D(p_m * 130.0 + float3(9.1, 3.4, 7.2), params.seed + 401u);
    float chip_bite = smoothstep(0.10, 0.60, chip_n1 * 0.62 + chip_n2 * 0.38) * 0.0068 * chip_str;

    float2 half_ext = float2(0.5 * L + (rndA.x - 0.5) * 0.0082, 0.5 * H + (rndA.y - 0.5) * 0.0058);
    float corner_r = 0.0040 + rndA.z * 0.0020;
    float sdf = sdRoundedBox2D(float2(lx, ly), half_ext, corner_r) + edge_wobble + chip_bite;

    float bevel_w = 0.0030;
    float brick_mask  = 1.0 - smoothstep(-bevel_w, 0.0010, sdf);
    float mortar_mask = saturate(1.0 - brick_mask);
    float edge_bevel  = saturate(smoothstep(-bevel_w * 1.8, -bevel_w * 0.25, sdf) * (1.0 - smoothstep(-0.0002, 0.0022, sdf)));
    float edge_chip_m = saturate(edge_bevel * (0.45 + 0.55 * smoothstep(0.08, 0.54, chip_n1) * chip_str));

    // 2. Hand-Laid Tilt, Face Offset & Natural Hand-Molded Clay Surface Grit + Selective Pitting
    float2 tilt = (rndB.xy - 0.5) * 0.022;
    float h_tilt = clamp(tilt.x * lx + tilt.y * ly, -0.0016, 0.0016);
    float h_offset = (rndB.z - 0.5) * 0.0022;

    // Tactile clay ripples, wire-cut horizontal drag striations & hand-molded creases
    float clay_macro = gradNoise3D(p_m * 26.0 + rndA * 9.0, params.seed + 443u) * 0.00125
                     + gradNoise3D(float3(p_m.x * 18.0, p_m.y * 85.0, 0.0) + rndC * 5.0, params.seed + 479u) * 0.00075;

    // Selective kiln-fired clay pitting & fine sandy clay grain (crisp without cork/sponge over-pitting)
    float p1 = gradNoise3D(p_m * 90.0, params.seed + 521u);
    float p2 = gradNoise3D(p_m * 190.0 + float3(3.1, 7.4, 1.9), params.seed + 577u);
    float p3 = gradNoise3D(p_m * 360.0 + float3(8.7, 1.2, 4.3), params.seed + 607u);
    float p4 = gradNoise3D(p_m * 580.0 + float3(2.4, 6.9, 5.1), params.seed + 619u);
    float clay_pits  = smoothstep(0.22, 0.56, p1 * 0.48 + p2 * 0.52);
    float clay_micro = smoothstep(0.18, 0.54, p2 * 0.42 + p3 * 0.58);
    float clay_pore  = saturate(max(clay_pits, clay_micro * 0.78));
    float h_clay_pore = -clay_pits * 0.00142 - clay_micro * 0.00074 + p3 * 0.00096 + p4 * 0.00056;

    float h_brick = h_offset + h_tilt + clay_macro + h_clay_pore - chip_bite * edge_bevel * 0.72;

    // 3. Coarse Sandy Lime-Cement Mortar (varying joint depth breaks horizontal shadow FFT peak)
    float joint_fill = saturate(0.55 + gradNoise3D(p_m * 4.5 + float3(1.8, 6.2, 3.3), params.seed + 631u) * 0.75);
    float trowel_groove = gradNoise3D(float3(p_m.x * 18.0, p_m.y * 62.0, 0.0), params.seed + 641u) * 0.0016;
    float sand_coarse   = gradNoise3D(p_m * 185.0, params.seed + 691u) * 0.00175;
    float sand_fine     = gradNoise3D(p_m * 380.0 + float3(4.2, 6.8, 1.5), params.seed + 719u) * 0.00115;
    float h_mortar = -clamp(mortar_depth * lerp(0.24, 0.95, joint_fill) - trowel_groove - sand_coarse - sand_fine, 0.0012, 0.0074);

    float bevel_t  = saturate((-sdf) / bevel_w);
    float shoulder = smoothstep(0.0, 1.0, bevel_t);
    float h_total  = clamp(lerp(h_mortar, h_brick, shoulder), -0.0105, 0.0030);

    // 4. Rich Aged Kiln-Fired Clay Albedo (broad per-brick kiln diversity + wall-scale weathering)
    float3 clay_red   = float3(0.24, 0.078, 0.048);
    float3 clay_ochre = float3(0.36, 0.148, 0.068);
    float3 clay_clink = float3(0.085, 0.052, 0.042);
    float3 clay_umber = float3(0.165, 0.082, 0.058);

    float3 brick_col = lerp(clay_red, clay_ochre, rndA.x);
    brick_col = lerp(brick_col, clay_umber, rndA.y * 0.72);
    brick_col = lerp(brick_col, clay_clink, smoothstep(0.56, 1.0, rndA.z) * 0.88);

    // Broad wall-scale soot/weathering gradient (breaks global row repetition in FFT)
    float wall_weather = gradNoise3D(p_m * 3.2 + float3(4.1, 7.3, 1.9), params.seed + 733u);
    float kiln_mottle = gradNoise3D(p_m * 22.0 + rndB * 7.0, params.seed + 751u);
    float scorch = smoothstep(0.08, 0.54, gradNoise3D(p_m * 34.0 + rndC * 11.0, params.seed + 773u)) * (0.42 + 0.58 * rndC.x);
    brick_col *= lerp(0.54, 1.38, rndC.y) * (1.0 + kiln_mottle * 0.36 + wall_weather * 0.32 + p3 * 0.24 + p4 * 0.18);
    brick_col = lerp(brick_col, float3(0.042, 0.030, 0.026), scorch * 0.84);

    // Chipped edges expose fresher lighter inner clay
    brick_col = lerp(brick_col, brick_col * 1.32 + float3(0.060, 0.026, 0.015), edge_chip_m * 0.72);

    // Crisp darker clay pits & firing pores
    brick_col *= lerp(1.0, 0.44, clay_pits * 0.94);
    brick_col *= lerp(1.0, 0.68, clay_micro * 0.82);

    // Crisp white lime efflorescence salt specks along mortar shoulders & brick faces
    float eff_salt = smoothstep(0.40, 0.70, gradNoise3D(p_m * 145.0 + float3(6.1, 2.7, 9.4), params.seed + 809u));
    float efflor = eff_salt * (edge_bevel * 0.88 + smoothstep(0.26, 0.66, gradNoise3D(p_m * 24.0, params.seed + 811u)) * rndC.z * 0.44);
    brick_col = lerp(brick_col, float3(0.68, 0.66, 0.62), saturate(efflor));

    // Coarse sandy weathered mortar (uneven gritty tone so mortar lines don't form periodic bars)
    float sand_grain = gradNoise3D(p_m * 220.0, params.seed + 821u) * 0.155
                     + gradNoise3D(p_m * 440.0, params.seed + 853u) * 0.125;
    float mortar_mottle = gradNoise3D(p_m * 9.5 + float3(2.3, 5.1, 1.7), params.seed + 863u);
    float3 mortar_alb = float3(0.145, 0.136, 0.124) * (1.0 + wall_weather * 0.34 + mortar_mottle * 0.38)
                      + float3(sand_grain, sand_grain * 0.96, sand_grain * 0.90);
    float crevice_grime = saturate(mortar_mask * (1.0 - smoothstep(0.0, 0.0045, max(sdf, 0.0))));
    mortar_alb *= lerp(1.0, 0.38, crevice_grime * 0.90);
    mortar_alb = lerp(mortar_alb, float3(0.66, 0.64, 0.60), eff_salt * crevice_grime * 0.50);

    float smear = edge_bevel * smoothstep(-0.08, 0.42, gradNoise3D(p_m * 46.0, params.seed + 877u)) * 0.78;
    brick_col = lerp(brick_col, mortar_alb, smear);

    float3 alb = lerp(mortar_alb, brick_col, brick_mask);
    alb = clamp(alb, float3(0.050, 0.044, 0.040), float3(0.74, 0.72, 0.68));

    // 5. Matte Mineral Roughness [0.76..0.95]
    float r_brick  = lerp(0.77, 0.89, rndB.x) + clay_pore * 0.06 + edge_chip_m * 0.04 + scorch * 0.04;
    float r_mortar = 0.91 + sand_grain * 0.45;
    float r_total  = clamp(lerp(r_mortar, r_brick, brick_mask), 0.76, 0.95);

    BrickInternal res;
    res.height_m = h_total;
    res.albedo_linear = alb;
    res.roughness = r_total;
    res.semantic_masks = float4(brick_mask, mortar_mask, edge_chip_m, clay_pore * brick_mask);
    return res;
}

public float evalBrickHeight(float3 p_m, BrickParams params) {
    return evalBrickInternal(p_m, params).height_m;
}

public BrickSample evalBrick(float3 p_m, BrickParams params) {
    BrickInternal center = evalBrickInternal(p_m, params);
    float eps = max(params.grad_eps_m, 1e-5);
    float inv2eps = 0.5 / eps;
    float3 grad = float3(
        evalBrickHeight(p_m + float3(eps, 0.0, 0.0), params) - evalBrickHeight(p_m - float3(eps, 0.0, 0.0), params),
        evalBrickHeight(p_m + float3(0.0, eps, 0.0), params) - evalBrickHeight(p_m - float3(0.0, eps, 0.0), params),
        evalBrickHeight(p_m + float3(0.0, 0.0, eps), params) - evalBrickHeight(p_m - float3(0.0, 0.0, eps), params)
    ) * inv2eps;

    BrickSample s;
    s.height_m = center.height_m; s.roughness = center.roughness; s.metallic = 0.0; s._pad0 = 0.0;
    s.gradient_xyz_mag = float4(grad, length(grad));
    s.albedo_linear = float4(center.albedo_linear, 1.0);
    s.semantic_masks = center.semantic_masks;
    return s;
}

[shader("compute")]
[numthreads(1, 1, 1)]
public void evalBrickBatch(
    uint3 tid : SV_DispatchThreadID,
    uniform BrickParams params,
    StructuredBuffer<float4> inPositions,
    RWStructuredBuffer<BrickSample> outSamples)
{
    uint idx = tid.x;
    outSamples[idx] = evalBrick(inPositions[idx].xyz, params);
}
