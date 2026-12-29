// Aethera Procedural Material Surface Research — Natural Forest Moss Groundcover (Iter 12)
// Photographic Dense Forest Moss Cushions, Stellate Bryophyte Rosettes & Crumbly Humus (2048px):
//   - Macro: lush, plump organic moss cushions (warped multi-lobed hummocks, ZERO Voronoi grid)
//     separated by deep irregular dark damp humus crevices with scattered dry pine needles.
//   - Meso: dense overlapping stellate bryophyte rosettes (5-7 pointed radiating moss leaflets)
//     with natural metric relief (-6.0 mm humus crevices to +10.0 mm cushion crowns).
//   - Micro (2048px): crisp velvety rotated-octave micro-filaments with deep Root AO in tuft
//     bases, lush deep forest-olive cores, sunlit yellow-olive tips & crumbly peat granules
//     (ZERO neon green, ZERO sponge/plastic, ZERO concentric rings, ZERO FFT lattice).
//   - Strictly matte velvety roughness (0.82-0.96), metallic = 0.0, zero black acne.
// License: MIT / Apache-2.0. Zero external textures.

module moss_groundcover;

public struct MossParams {
    public uint  seed;
    public float cushion_scale_m;
    public float rosette_scale_m;
    public float moss_coverage;
    public float moisture;
    public float tip_dryness;
    public float grad_eps_m;
    public float _pad0;
};

public struct MossSample {
    public float  height_m;
    public float  roughness;
    public float  metallic;
    public float  _pad0;
    public float4 gradient_xyz_mag;
    public float4 albedo_linear;
    public float4 semantic_masks; // x=cushion, y=rosette_tip, z=needle_litter, w=root_ao_cavity
};

public MossParams defaultMossParams(uint seed) {
    MossParams p;
    p.seed = seed; p.cushion_scale_m = 0.078; p.rosette_scale_m = 0.0135;
    p.moss_coverage = 0.87; p.moisture = 0.58; p.tip_dryness = 0.44;
    p.grad_eps_m = 0.00028; p._pad0 = 0.0;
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
    float3 f = frac(p), u = quintic(f);
    float n000 = dot(hash3f(i + int3(0, 0, 0), seed) * 2.0 - 1.0, f - float3(0, 0, 0));
    float n100 = dot(hash3f(i + int3(1, 0, 0), seed) * 2.0 - 1.0, f - float3(1, 0, 0));
    float n010 = dot(hash3f(i + int3(0, 1, 0), seed) * 2.0 - 1.0, f - float3(0, 1, 0));
    float n110 = dot(hash3f(i + int3(1, 1, 0), seed) * 2.0 - 1.0, f - float3(1, 1, 0));
    float n001 = dot(hash3f(i + int3(0, 0, 1), seed) * 2.0 - 1.0, f - float3(0, 0, 1));
    float n101 = dot(hash3f(i + int3(1, 0, 1), seed) * 2.0 - 1.0, f - float3(1, 0, 1));
    float n011 = dot(hash3f(i + int3(0, 1, 1), seed) * 2.0 - 1.0, f - float3(0, 1, 1));
    float n111 = dot(hash3f(i + int3(1, 1, 1), seed) * 2.0 - 1.0, f - float3(1, 1, 1));
    return lerp(lerp(lerp(n000, n100, u.x), lerp(n010, n110, u.x), u.y),
                lerp(lerp(n001, n101, u.x), lerp(n011, n111, u.x), u.y), u.z);
}

static float2 rot2(float2 v, float a) {
    float s = sin(a), c = cos(a);
    return float2(c * v.x - s * v.y, s * v.x + c * v.y);
}

static float fbm3(float3 p, uint seed) {
    float v = 0.0, amp = 0.5;
    for (int i = 0; i < 3; ++i) {
        v += amp * gradNoise3D(p, seed + uint(i) * 37u);
        p = p * 2.07 + float3(11.3, 7.1, 5.7);
        amp *= 0.5;
    }
    return v;
}

static float ridgedFbm3(float3 p, uint seed) {
    float sum = 0.0, amp = 0.55, w = 1.0;
    for (int i = 0; i < 3; ++i) {
        float n = clamp(1.0 - abs(gradNoise3D(p, seed + uint(i) * 53u) * 1.65), 0.0, 1.0);
        n = n * n * w;
        w = clamp(n * 1.75, 0.16, 1.0);
        sum += n * amp;
        float2 pr = rot2(p.xy, 0.67) * 2.11 + float2(6.3, 12.1);
        p = float3(pr.x, pr.y, p.z * 2.11 + 4.1);
        amp *= 0.48;
    }
    return sum;
}

// 1. Irregular Organic Moss Cushion Field (Domain-Warped Lobed Hummocks, ZERO circular Voronoi)
struct CushionEval { float height_01, coverage, crevice, species_id; };

static CushionEval evalMossCushions(float3 p_warped, float cell_m, float cov_bias, float fuse_n, uint seed) {
    float2 q = (p_warped.xy + float2(p_warped.z * 0.53, -p_warped.z * 0.41)) / cell_m;
    int2 base = int2(floor(q));
    float2 fq = frac(q);
    float d1 = 8.0, d2 = 8.0, best_h = 0.0, best_sp = 0.5, sum_w = 0.0, acc_h = 0.0, acc_sp = 0.0;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = base + int2(dx, dy);
            float3 r0 = hash3f(int3(cell.x, cell.y, 13), seed);
            float3 r1 = hash3f(int3(cell.x, cell.y, 47), seed + 97u);

            float2 ctr = float2(dx, dy) + lerp(float2(0.14, 0.14), float2(0.86, 0.86), r0.xy);
            float2 loc = rot2(fq - ctr, r1.x * 6.2831853);
            loc.x /= lerp(1.05, 1.62, r1.y);

            float theta = atan2(loc.y, loc.x);
            float lobe  = 1.0 + 0.20 * sin(theta * 3.0 + r0.z * 6.2831)
                              + 0.12 * cos(theta * 5.0 + r1.z * 6.2831);
            float dist  = length(loc) / max(lobe, 0.65);

            if (dist < d1) { d2 = d1; d1 = dist; best_sp = r0.z; }
            else if (dist < d2) { d2 = dist; }

            float rad  = lerp(0.60, 0.92, r1.z) * lerp(0.80, 1.14, cov_bias);
            float u    = saturate(1.0 - dist / max(rad, 0.2));
            float dome = pow(u, 0.65) * lerp(0.68, 1.10, r0.z);
            float w    = exp(7.5 * dome) * smoothstep(0.0, 0.08, u);
            sum_w += w; acc_h += dome * w; acc_sp += r0.z * w;
            best_h = max(best_h, dome);
        }
    }

    float border_gap = saturate((d2 - d1) * 3.0);
    float smooth_h   = (sum_w > 1e-5) ? (acc_h / sum_w) : 0.0;
    float fissure    = (1.0 - smoothstep(0.02, 0.26, border_gap)) * smoothstep(0.28, 0.62, d1) * lerp(0.45, 1.18, fuse_n);
    float mound      = saturate(lerp(smooth_h, best_h, 0.35) * (0.44 + 0.56 * smoothstep(0.0, 0.24, border_gap)));

    CushionEval ce;
    ce.height_01  = mound;
    ce.coverage   = smoothstep(0.14, 0.42, mound - fissure * 0.34);
    ce.crevice    = saturate(max(fissure * 1.12, 1.0 - ce.coverage));
    ce.species_id = (sum_w > 1e-5) ? (acc_sp / sum_w) : best_sp;
    return ce;
}

// 2. Stellate Bryophyte Rosettes / Radiating Leafy Shoots (Meso 6-16mm)
struct RosetteEval { float height_01, tip_mask, root_ao, tone_id; };

static RosetteEval evalBryophyteRosettes(float3 p_m, float cell_m, float rot_a, uint seed) {
    float2 q = rot2(p_m.xy + float2(p_m.z * 0.43, p_m.z * 0.67), rot_a) / cell_m;
    int2 base = int2(floor(q));
    float2 fq = frac(q);
    float best_h = 0.0, best_tip = 0.0, best_tone = 0.5, valley_acc = 0.0;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = base + int2(dx, dy);
            float3 r0 = hash3f(int3(cell.x, cell.y, 23), seed);
            float3 r1 = hash3f(int3(cell.x, cell.y, 61), seed + 173u);

            float2 dv  = fq - (float2(dx, dy) + lerp(float2(0.14, 0.14), float2(0.86, 0.86), r0.xy));
            float  r   = length(dv);
            float  rad = lerp(0.46, 0.80, r0.z);
            if (r > rad * 1.15) continue;

            float theta  = atan2(dv.y, dv.x) + r1.x * 6.2831853;
            float n_rays = floor(lerp(5.0, 7.99, r1.y));
            float star   = 0.5 + 0.5 * cos((theta + r * (r1.z - 0.5) * 2.2) * n_rays);
            float ray    = pow(star, 1.55);
            float r_norm = r / max(rad, 1e-4);
            float shoot_h = pow(saturate(1.0 - r_norm), 0.72) * (0.34 + 0.66 * ray) * lerp(0.72, 1.15, r1.z);
            float tip     = smoothstep(0.32, 0.86, shoot_h) * (0.45 + 0.55 * ray);

            valley_acc = max(valley_acc, smoothstep(0.55, 1.05, r_norm) * (1.0 - ray * 0.6));
            if (shoot_h > best_h) { best_h = shoot_h; best_tip = tip; best_tone = r0.z; }
        }
    }

    RosetteEval re;
    re.height_01 = saturate(best_h);
    re.tip_mask  = saturate(best_tip);
    re.root_ao   = saturate((1.0 - re.height_01) * 0.78 + valley_acc * 0.35);
    re.tone_id   = best_tone;
    return re;
}

// 3. Crisp Scattered Dry Pine Needles & Tiny Forest Twigs
struct LitterEval { float mask, height_m, shadow, tone; };

static LitterEval evalForestLitter(float3 p_m, float cell_m, float rot_a, float density, uint seed) {
    float2 q = rot2(p_m.xy + float2(p_m.z * 0.37, -p_m.z * 0.59), rot_a) / cell_m;
    int2 base = int2(floor(q));
    float2 fq = frac(q);
    LitterEval best; best.mask = 0.0; best.height_m = 0.0; best.shadow = 0.0; best.tone = 0.5;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = base + int2(dx, dy);
            float3 r0 = hash3f(int3(cell.x, cell.y, 31), seed);
            float3 r1 = hash3f(int3(cell.x, cell.y, 79), seed + 211u);
            if (r0.z > density) continue;

            float2 ctr = float2(dx, dy) + lerp(float2(0.16, 0.16), float2(0.84, 0.84), r0.xy);
            float2 loc = rot2(fq - ctr, r1.x * 6.2831853);
            float half_len = lerp(0.24, 0.54, r1.y);
            float cx = clamp(loc.x, -half_len, half_len);
            float cy = (r1.z - 0.5) * 0.28 * (cx * cx) / max(half_len, 0.1);
            float d  = length(float2(max(0.0, abs(loc.x) - half_len), abs(loc.y - cy)));
            float rad = lerp(0.015, 0.025, r0.x);

            best.shadow = max(best.shadow, exp(-((d / max(rad, 1e-4)) - 1.0) * 1.5) * step(rad * 0.8, d) * 0.45);
            if (d < rad) {
                float u = saturate(1.0 - d / rad);
                float m = smoothstep(0.0, 0.30, u);
                if (m > best.mask) {
                    best.mask = m;
                    best.height_m = sqrt(saturate(1.0 - (1.0 - u) * (1.0 - u))) * 0.00115;
                    best.tone = r1.z;
                }
            }
        }
    }
    return best;
}

struct MossInternal { float height_m; float3 albedo_linear; float roughness; float4 semantic_masks; };

static MossInternal evalMossInternal(float3 p_m, MossParams params) {
    float cush_s = max(params.cushion_scale_m, 0.025);
    float ros_s  = max(params.rosette_scale_m, 0.005);
    float cov    = saturate(params.moss_coverage);
    float moist  = saturate(params.moisture);
    float dry_t  = saturate(params.tip_dryness);

    // 1. Multi-scale organic warp (zero wide-wall periodicity)
    float3 warp_l = float3(
        fbm3(p_m * 1.9, params.seed + 11u),
        fbm3(p_m * 1.9 + float3(7.3, 4.1, 2.9), params.seed + 29u),
        fbm3(p_m * 1.9 + float3(3.1, 9.7, 6.2), params.seed + 43u)
    );
    float3 warp_m = float3(
        fbm3(p_m * 7.5 + float3(2.4, 8.3, 1.7), params.seed + 59u),
        fbm3(p_m * 7.5 + float3(9.1, 3.6, 5.4), params.seed + 71u),
        0.0
    );
    float3 p_cush    = p_m + warp_l * 0.048 + warp_m * 0.012;
    float macro_lush = saturate(0.55 + fbm3(p_m * 1.45 + float3(5.2, 1.9, 8.4), params.seed + 83u) * 0.95);
    float fuse_n     = saturate(0.50 + fbm3(p_cush * 3.4 + float3(2.9, 6.4, 1.5), params.seed + 91u) * 1.05);
    float cov_local  = saturate(cov * lerp(0.76, 1.14, macro_lush));

    // 2. Macro cushions + meso sub-tufts
    CushionEval c_macro = evalMossCushions(p_cush, cush_s, cov_local, fuse_n, params.seed + 101u);
    CushionEval c_meso  = evalMossCushions(p_cush + float3(0.031, -0.027, 0.013), cush_s * 0.46, cov_local, 1.0 - fuse_n * 0.5, params.seed + 157u);
    float cushion_h = saturate(c_macro.height_01 * 0.72 + c_meso.height_01 * 0.36);
    float moss_raw  = saturate(max(c_macro.coverage, c_meso.coverage * 0.72 * c_macro.coverage));
    float soil_crev = saturate(c_macro.crevice * 0.92 + (1.0 - moss_raw) * 0.85);
    float moss_mask = smoothstep(0.18, 0.54, moss_raw - c_macro.crevice * 0.28);

    // 3. Meso stellate bryophyte rosettes (2 rotated overlapping layers)
    float3 p_ros = p_m + warp_m * 0.0065;
    RosetteEval ros_a = evalBryophyteRosettes(p_ros, ros_s, 0.31, params.seed + 223u);
    RosetteEval ros_b = evalBryophyteRosettes(p_ros + float3(0.007, -0.005, 0.003), ros_s * 0.62, 1.47, params.seed + 277u);
    float ros_h   = max(ros_a.height_01, ros_b.height_01 * 0.82);
    float ros_tip = saturate(max(ros_a.tip_mask, ros_b.tip_mask * 0.85));
    float ros_ao  = saturate(min(ros_a.root_ao, ros_b.root_ao * 1.15));

    // 4. Micro feathery anisotropic velvety filaments (2048px fine leafy moss fibers, ZERO sponge!)
    float flow_a   = fbm3(p_m * 16.0 + float3(4.1, 7.8, 2.3), params.seed + 331u) * 3.14159;
    float2 fdir1   = rot2(p_m.xy, flow_a);
    float2 fdir2   = rot2(p_m.xy, flow_a + 1.18);
    float fil_1    = ridgedFbm3(float3(fdir1.x * 210.0, fdir1.y * 95.0, p_m.z * 140.0), params.seed + 389u);
    float fil_2    = ridgedFbm3(float3(fdir2.x * 340.0, fdir2.y * 155.0, p_m.z * 190.0), params.seed + 439u);
    float fil_fine = gradNoise3D(p_m * 560.0 + warp_m * 3.5, params.seed + 491u);
    float filament_h   = saturate(fil_1 * 0.52 + fil_2 * 0.36 + (0.5 + 0.5 * fil_fine) * 0.14);
    float filament_tip = smoothstep(0.45, 0.84, filament_h);

    // Crumbly DSLR-sharp dark forest humus in crevices
    float humus_clod = ridgedFbm3(p_m * 95.0 + warp_m * 1.4, params.seed + 547u);
    float humus_grit = gradNoise3D(p_m * 340.0 + float3(1.9, 6.2, 3.7), params.seed + 593u);
    float humus_fine = gradNoise3D(p_m * 580.0 + float3(6.4, 3.1, 8.2), params.seed + 613u);

    // 5. Crisp opaque scattered dry pine needles & tiny twigs (ZERO ghost-blending!)
    LitterEval lit_a  = evalForestLitter(p_m, 0.062, 0.52, 0.34, params.seed + 641u);
    LitterEval lit_b  = evalForestLitter(p_m + float3(0.023, 0.017, -0.009), 0.044, 2.09, 0.24, params.seed + 701u);
    float litter_mask = saturate(max(lit_a.mask, lit_b.mask));
    float litter_h    = max(lit_a.height_m, lit_b.height_m);
    float litter_sh   = saturate(max(lit_a.shadow, lit_b.shadow));
    float litter_tone = (lit_a.mask >= lit_b.mask) ? lit_a.tone : lit_b.tone;
    float litter_vis  = smoothstep(0.15, 0.45, litter_mask);

    // 6. Metric height (-6.0 mm crumbly humus crevices to +10.0 mm moss crowns)
    float h_soil = -0.0053 + (humus_clod - 0.45) * 0.0019 + humus_grit * 0.00058 + humus_fine * 0.00022 - soil_crev * 0.00060;
    float h_moss = -0.0024 + cushion_h * 0.0094 + ros_h * 0.00270 * (0.45 + 0.55 * cushion_h)
                 + (filament_h - 0.45) * 0.00170 + fil_fine * 0.00026;
    float h_total = clamp(lerp(h_soil, h_moss, moss_mask) + litter_vis * litter_h, -0.0060, 0.0100);

    // 7. Deep Root AO / cavity mask
    float moss_root_ao = saturate(ros_ao * 0.58 + (1.0 - filament_h) * 0.40 + (1.0 - cushion_h) * 0.30);
    float cavity_mask  = saturate(lerp(0.80, moss_root_ao, moss_mask) * (1.0 - litter_vis * 0.72));

    // 8. Lush deep photographic forest moss albedo (ZERO neon green!)
    float patch_hue = saturate(0.50 + fbm3(p_m * 2.2 + float3(8.1, 2.3, 6.5), params.seed + 757u) * 1.18);
    float dry_patch = saturate(0.50 + fbm3(p_m * 4.6 + float3(1.7, 9.4, 3.2), params.seed + 809u) * 1.10);

    float3 alb_soil = lerp(float3(0.018, 0.013, 0.009), float3(0.072, 0.050, 0.032),
                           saturate(humus_clod * 0.85 + (1.0 - moist) * 0.28)) * (0.72 + 0.56 * saturate(0.5 + humus_grit));
    alb_soil = lerp(alb_soil, float3(0.155, 0.118, 0.078), smoothstep(0.42, 0.78, humus_fine) * 0.40);

    float3 moss_root  = float3(0.015, 0.025, 0.008);
    float3 moss_core  = lerp(float3(0.042, 0.076, 0.018), float3(0.088, 0.136, 0.029),
                             saturate(c_macro.species_id * 0.55 + patch_hue * 0.45));
    float shoot_elev  = saturate(cushion_h * 0.42 + ros_h * 0.38 + filament_h * 0.28);
    float3 alb_moss   = lerp(moss_root, moss_core, smoothstep(0.10, 0.64, shoot_elev));

    float tip_w    = saturate(ros_tip * 0.68 + filament_tip * 0.54) * smoothstep(0.18, 0.76, cushion_h);
    float3 tip_col = lerp(float3(0.182, 0.236, 0.048), float3(0.242, 0.212, 0.060),
                          saturate(dry_t * 0.58 + dry_patch * 0.48 + ros_a.tone_id * 0.25));
    alb_moss = lerp(alb_moss, tip_col, tip_w * 0.82) * (0.76 + 0.48 * filament_h + 0.12 * fil_fine);

    float3 alb_litter = lerp(float3(0.098, 0.060, 0.028), float3(0.245, 0.160, 0.076), litter_tone)
                      * (0.88 + 0.24 * humus_fine);

    float3 alb = lerp(alb_soil, alb_moss, moss_mask);
    alb *= (1.0 - litter_sh * (1.0 - litter_vis) * 0.52);
    alb = lerp(alb, alb_litter, litter_vis);
    alb = clamp(alb * (1.0 - cavity_mask * 0.68), float3(0.012, 0.011, 0.008), float3(0.28, 0.26, 0.12));

    // 9. Strictly matte velvety roughness (0.82 - 0.96, metallic = 0.0)
    float r_moss   = lerp(0.86, 0.955, saturate(0.42 + (1.0 - tip_w) * 0.32 + filament_h * 0.25));
    float r_soil   = lerp(0.84, 0.93, saturate(0.62 - moist * 0.30 + humus_clod * 0.28));
    float r_litter = lerp(0.82, 0.89, litter_tone);
    float r_total  = lerp(lerp(r_soil, r_moss, moss_mask), r_litter, litter_vis);
    r_total        = clamp(lerp(r_total, 0.958, cavity_mask * 0.44), 0.82, 0.96);

    MossInternal res;
    res.height_m = h_total; res.albedo_linear = alb; res.roughness = r_total;
    res.semantic_masks = float4(moss_mask, tip_w * moss_mask, litter_vis, cavity_mask);
    return res;
}

public float evalMossHeight(float3 p_m, MossParams params) {
    return evalMossInternal(p_m, params).height_m;
}

public MossSample evalMoss(float3 p_m, MossParams params) {
    MossInternal center = evalMossInternal(p_m, params);
    float eps = max(params.grad_eps_m, 1e-5);
    float inv2eps = 0.5 / eps;
    float3 grad = float3(
        evalMossHeight(p_m + float3(eps, 0.0, 0.0), params) - evalMossHeight(p_m - float3(eps, 0.0, 0.0), params),
        evalMossHeight(p_m + float3(0.0, eps, 0.0), params) - evalMossHeight(p_m - float3(0.0, eps, 0.0), params),
        evalMossHeight(p_m + float3(0.0, 0.0, eps), params) - evalMossHeight(p_m - float3(0.0, 0.0, eps), params)
    ) * inv2eps;

    MossSample s;
    s.height_m = center.height_m; s.roughness = center.roughness; s.metallic = 0.0; s._pad0 = 0.0;
    s.gradient_xyz_mag = float4(grad, length(grad));
    s.albedo_linear    = float4(center.albedo_linear, 1.0);
    s.semantic_masks   = center.semantic_masks;
    return s;
}

[shader("compute")]
[numthreads(1, 1, 1)]
public void evalMossBatch(
    uint3 tid : SV_DispatchThreadID,
    uniform MossParams params,
    StructuredBuffer<float4> inPositions,
    RWStructuredBuffer<MossSample> outSamples)
{
    uint idx = tid.x;
    outSamples[idx] = evalMoss(inPositions[idx].xyz, params);
}
