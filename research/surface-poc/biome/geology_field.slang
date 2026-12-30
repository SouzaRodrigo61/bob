// Bob Procedural Biome Generation — Onda 5A: Unified GeologyField (6 Archetypes + 4 Physical Masks)
// Implements macro-relief for 6 geomorphological signatures (Valley, Alpine, CanyonStrata, Volcanic,
// RiverCoast, ErgDesert) + GPU thermal talus diffusion (10 passes, angle of repose 30-35 deg, 0 on ridges)
// + hydraulic flow in concave thalwegs + inclined strata_phase. Output: RGBA16F geo_mask_tex.
// Targets: Metal MSL (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows). MIT/Apache-2.0.

module geology_field;

import biome_recipe;

public struct GeoBakeParams {
    public float2 origin_xz;
    public float  span_m;
    public uint   grid_size;
    public uint   seed;
    public float  relief_scale;
    public float  cell_m;
    public uint   pass_idx;
};

public struct GeoMaskSample {
    public float slope;        // 1 - N.y [0..1]
    public float talus;        // accumulated thermal scree/debris [0..1] (0 on hilltops!)
    public float flow;         // hydraulic runoff in concave thalwegs [0..1]
    public float strata_phase; // inclined geological bedding phase [0..1]
};

static uint geo_pcg(uint v) {
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

static float geo_hash21(int2 p, uint seed) {
    uint h = geo_pcg(asuint(p.x) ^ geo_pcg(asuint(p.y) ^ (seed * 0x9E3779B9u)));
    return float(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

static float geo_vnoise2(float2 p, uint seed) {
    int2 i = int2(floor(p));
    float2 f = frac(p), u = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
    float a = geo_hash21(i + int2(0, 0), seed), b = geo_hash21(i + int2(1, 0), seed);
    float c = geo_hash21(i + int2(0, 1), seed), d = geo_hash21(i + int2(1, 1), seed);
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}

public float geo_fbm2(float2 p, uint seed) {
    float v = 0.0f, a = 0.5f;
    for (int i = 0; i < 4; ++i) {
        v += a * geo_vnoise2(p, seed + uint(i) * 41u);
        p = float2(p.x * 1.62f - p.y * 1.24f, p.x * 1.24f + p.y * 1.62f) + float2(7.3f, 11.7f);
        a *= 0.5f;
    }
    return v;
}

public float geo_ridged2(float2 p, uint seed) {
    float v = 0.0f, a = 0.55f, w = 1.0f;
    for (int i = 0; i < 3; ++i) {
        float n = saturate(1.0f - abs(geo_vnoise2(p, seed + uint(i) * 59u) * 2.0f - 1.0f));
        n = n * n * w; w = clamp(n * 1.8f, 0.15f, 1.0f);
        v += n * a;
        p = float2(p.x * 1.78f - p.y * 1.12f, p.x * 1.12f + p.y * 1.78f) + float2(4.1f, 9.3f);
        a *= 0.48f;
    }
    return saturate(v);
}

// Terraced sedimentary strata shaping for CanyonStrata & layered rock walls
public float geo_strata_step(float h, float freq, float sharpness) {
    float s = h * max(freq, 0.05f);
    float fl = floor(s), fr = frac(s);
    float stair = fl + smoothstep(0.5f - sharpness, 0.5f + sharpness, fr);
    return stair / max(freq, 0.05f);
}

public float geo_trail_center_x(float z) {
    return 0.65f * sin(z * 0.25f + 0.30f) + 0.26f * sin(z * 0.56f - 0.90f);
}

// Evaluates inclined geological bedding phase dot(p, tilt_dir) * strata_freq
public float geo_eval_strata_phase(float3 p_world, GeologyProfile gp, uint seed) {
    float ct = cos(gp.strata_tilt), st = sin(gp.strata_tilt);
    float3 tilt_dir = normalize(float3(st * 0.82f, ct, st * 0.57f));
    float warp = (geo_fbm2(p_world.xz * 0.22f + float2(2.7f, -4.1f), seed ^ 0x57A7Au) - 0.5f) * 0.55f;
    return frac((dot(p_world, tilt_dir) + warp) * max(gp.strata_freq, 0.1f));
}

// Unified macro-relief evaluator supporting all 6 geomorphological archetypes.
public float geo_eval_macro_height(
    float2 xz, uint seed, float relief_scale, GeologyProfile gp,
    out float out_path_dist, out float out_path_mask
) {
    float cx = geo_trail_center_x(xz.y);
    float wobble = (geo_fbm2(xz * 0.62f, seed ^ 0x1A2B3C4Du) - 0.5f) * 0.72f;
    out_path_dist = max(abs(xz.x - cx) + wobble * 0.72f, 0.0f);
    float half_w = 0.94f + (geo_vnoise2(float2(xz.y * 0.42f, 1.7f), seed ^ 0x71u) - 0.5f) * 0.30f;
    out_path_mask = 1.0f - smoothstep(half_w * 0.52f, half_w * 1.36f, out_path_dist);

    float crown = exp(-pow(out_path_dist / max(half_w * 0.68f, 0.2f), 2.0f)) * 0.036f;
    float rut   = exp(-pow((out_path_dist - half_w * 0.82f) / 0.28f, 2.0f)) * 0.052f;
    float bank  = smoothstep(half_w * 0.78f, half_w + 3.0f, out_path_dist);
    float asym  = lerp(1.35f, 0.78f, smoothstep(-3.0f, 3.0f, xz.x));
    float bank_h = bank * bank * asym * (0.48f + 0.48f * geo_fbm2(xz * 0.26f, seed ^ 0x55AA33u)) * relief_scale;
    float slope_z = 0.078f * max(-xz.y + 2.5f, 0.0f) + 0.080f * sin(xz.y * 0.24f + xz.x * 0.12f);
    float swell = (geo_fbm2(xz * 0.68f, seed ^ 0x998877u) - 0.5f) * 0.11f * (1.0f - out_path_mask * 0.60f);

    uint arch = gp.terrain_archetype;
    float extra_h = 0.0f;
    float ridge_extra = max(relief_scale - 1.0f, 0.0f);

    if (arch == GEO_ARCH_ALPINE) {
        float crag_m = smoothstep(1.85f, 6.8f, out_path_dist);
        float cliff_r = geo_ridged2(xz * 0.17f + float2(1.4f, -2.1f), seed ^ 0xA1B2C3u);
        float ledge_r = geo_fbm2(xz * 0.44f + float2(-3.2f, 1.7f), seed ^ 0xD4E5F6u);
        float glacial_step = geo_strata_step(cliff_r * 2.35f, max(gp.strata_freq * 0.65f, 0.5f), 0.28f);
        extra_h = crag_m * max(ridge_extra, 0.45f) * (lerp(cliff_r * 2.25f, glacial_step, 0.28f) + (ledge_r - 0.45f) * 0.72f);
    } else if (arch == GEO_ARCH_CANYON) {
        // Dramatic stratified sedimentary cliff rising on left/center-left + 33-deg talus apron sloping right + distant mesas
        float cliff_line = -1.25f + 0.85f * sin(xz.y * 0.14f + 0.4f) + (geo_fbm2(xz * 0.22f, seed ^ 0xC4A70Au) - 0.5f) * 1.65f;
        float into_cliff = max(cliff_line - xz.x, 0.0f);
        float buttress   = 0.72f + 0.56f * geo_ridged2(xz * 0.18f + float2(1.7f, -2.3f), seed ^ 0xC4A71Bu);
        // Steep stepped cliff face + gradual 33-deg talus apron transitioning into flat arid canyon wash
        float apron_h = smoothstep(0.0f, 4.8f, max(cliff_line + 3.8f - xz.x, 0.0f)) * 1.55f;
        float wall_raw = smoothstep(0.0f, 3.6f, into_cliff) * (5.6f * buttress) + smoothstep(3.2f, 11.0f, into_cliff) * 3.8f;
        float cliff_h = geo_strata_step(wall_raw, max(gp.strata_freq * 0.75f, 1.0f), 0.13f);
        // Distant sunlit mesas across the canyon wash on the far right/back (organic non-periodic contours)
        float mesa_m = smoothstep(14.0f, 36.0f, xz.x - cliff_line) + smoothstep(-28.0f, -65.0f, xz.y) * 0.85f;
        float mesa_h = saturate(mesa_m) * (5.8f + 7.2f * geo_fbm2(xz * 0.032f + float2(1.3f, -2.1f), seed ^ 0xC4A72Cu));
        float wash_und = (geo_fbm2(xz * 0.48f, seed ^ 0xC4A73Du) - 0.5f) * 0.18f;
        return 0.10f + wash_und + apron_h + cliff_h + mesa_h;
    } else if (arch == GEO_ARCH_VOLCANIC) {
        // Dramatic dark volcanic columnar basalt escarpment rising on right/center-right + scree apron left + misty hills far left
        float cliff_line = 0.85f + 0.75f * sin(xz.y * 0.16f - 0.5f) + (geo_fbm2(xz * 0.24f, seed ^ 0xB45A17u) - 0.5f) * 1.35f;
        float into_cliff = max(xz.x - cliff_line, 0.0f);
        float col_tier   = 0.78f + 0.48f * geo_ridged2(xz * 0.22f + float2(-2.1f, 3.3f), seed ^ 0xB45A28u);
        float apron_h    = smoothstep(0.0f, 4.6f, max(xz.x - (cliff_line - 3.6f), 0.0f)) * 1.42f;
        float esc_raw    = smoothstep(0.0f, 3.4f, into_cliff) * (4.8f * col_tier) + smoothstep(3.0f, 12.0f, into_cliff) * 3.4f;
        float esc_h      = geo_strata_step(esc_raw, 1.15f, 0.15f);
        // Distant rolling dark highland ridges in the left/far background (smooth non-stepped horizon)
        float bg_m       = smoothstep(-14.0f, -55.0f, xz.x) * 0.72f + smoothstep(-26.0f, -78.0f, xz.y) * 0.65f;
        float bg_h       = saturate(bg_m) * (2.2f + 4.8f * geo_fbm2(xz * 0.024f + float2(4.1f, -1.9f), seed ^ 0xB45A39u));
        float ash_und    = (geo_fbm2(xz * 0.55f, seed ^ 0xB45A4Au) - 0.5f) * 0.16f;
        return 0.08f + ash_und + apron_h + esc_h + bg_h;
    } else if (arch == GEO_ARCH_RIVER_COAST) {
        // Shallow forest riverbed on left (y < water_level = 0.04m) -> cobble shoreline -> earthen mossy forest bank on right/back
        float shore_x = -0.35f + 0.72f * sin(xz.y * 0.22f + 0.35f) + (geo_fbm2(xz * 0.35f, seed ^ 0x81FE8Cu) - 0.5f) * 0.85f;
        float d_shore = xz.x - shore_x; // negative = riverbed (water), positive = bank
        float bed_dip = -0.24f * smoothstep(0.10f, -2.40f, d_shore);
        float cob_bar = 0.22f * smoothstep(-0.35f, 1.35f, d_shore);
        float bank_rise = smoothstep(0.85f, 3.60f, d_shore) * (1.28f + 0.75f * geo_fbm2(xz * 0.26f, seed ^ 0x81FE9Du));
        float far_hills = smoothstep(4.5f, 32.0f, d_shore) * (2.4f + 5.2f * geo_fbm2(xz * 0.038f, seed ^ 0x81FEAEu))
                        + smoothstep(-14.0f, -55.0f, xz.y) * (1.8f + 3.6f * geo_fbm2(xz * 0.045f, seed ^ 0x81FEBFu));
        float micro_u = (geo_fbm2(xz * 0.82f, seed ^ 0x81FEC0u) - 0.5f) * 0.085f;
        return 0.02f + bed_dip + cob_bar + bank_rise + far_hills + micro_u;
    } else if (arch == GEO_ARCH_ERG_DESERT) {
        float2 dune_uv = float2(xz.x * 0.86f - xz.y * 0.50f, xz.x * 0.50f + xz.y * 0.86f);
        float warp_d = geo_fbm2(dune_uv * 0.08f, seed ^ 0xD00EA1u) * 3.5f;
        float crest = 1.0f - abs(sin(dune_uv.x * 0.22f + warp_d));
        extra_h = smoothstep(1.2f, 5.0f, out_path_dist) * (crest * crest * 1.85f) * relief_scale;
    }

    float valley_w = smoothstep(5.5f, 42.0f, out_path_dist);
    float valley_h = valley_w * valley_w * (2.6f + 6.5f * geo_fbm2(xz * 0.024f + float2(1.7f, -2.3f), seed ^ 0x771234u))
                   * lerp(1.0f, 1.95f, saturate(ridge_extra * 0.75f));
    return slope_z + crown - rut + bank_h + swell + extra_h + valley_h;
}

// --- GPU Thermal Talus Diffusion & Physical Mask Bake (RGBA16F) ---
// Working buffer layout: R = bedrock_height_m, G = talus_depth_m, B = flow_acc, A = slope_raw

[shader("compute")]
[numthreads(8, 8, 1)]
public void cs_geo_init_field(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<GeoBakeParams> gp,
    ConstantBuffer<BiomeRecipe> recipe,
    RWTexture2D<float4> outState
) {
    if (tid.x >= gp.grid_size || tid.y >= gp.grid_size) return;
    float2 xz = gp.origin_xz + ((float2(tid.xy) + 0.5f) / float(gp.grid_size)) * gp.span_m;
    float pd = 0.0f, pm = 0.0f, dt = 0.0f, pt = 0.0f;
    float h0 = geo_eval_macro_height(xz, gp.seed, gp.relief_scale, recipe.geology, pd, pm);
    float eps = max(gp.cell_m, 0.06f);
    float hx = geo_eval_macro_height(xz + float2(eps, 0.0f), gp.seed, gp.relief_scale, recipe.geology, dt, pt);
    float hz = geo_eval_macro_height(xz + float2(0.0f, eps), gp.seed, gp.relief_scale, recipe.geology, dt, pt);
    float3 n_geo = normalize(float3(-(hx - h0) / eps, 1.0f, -(hz - h0) / eps));
    float slope = saturate(1.0f - n_geo.y);
    // Initial loose scree supply only on steep cliffs (> cliff_threshold ~ 45 deg), 0 on flat ridges!
    float cliff_shed = smoothstep(recipe.geology.cliff_threshold * 0.55f, recipe.geology.cliff_threshold * 1.15f, slope);
    outState[tid.xy] = float4(h0, cliff_shed * 0.38f, 0.0f, slope);
}

// Thermal erosion / talus diffusion pass (dispatch 10 ping-pong iterations at startup!)
// Sheds scree downhill from steep faces (slope > angle of repose 30-35 deg) into concave aprons;
// hilltops/ridges strictly lose material and settle to 0 talus!
[shader("compute")]
[numthreads(8, 8, 1)]
public void cs_geo_thermal_talus(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<GeoBakeParams> gp,
    ConstantBuffer<BiomeRecipe> recipe,
    Texture2D<float4> inState,
    RWTexture2D<float4> outState
) {
    if (tid.x >= gp.grid_size || tid.y >= gp.grid_size) return;
    int2 c = int2(tid.xy);
    int max_i = int(gp.grid_size) - 1;
    float4 cur = inState.Load(int3(c, 0));
    float h_cur = cur.r + cur.g;
    float talus_repose = tan(clamp(recipe.geology.talus_repose_rad, 0.48f, 0.68f)) * gp.cell_m;

    static const int2 kOff[4] = { int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1) };
    float out_flux = 0.0f;
    float in_flux  = 0.0f;
    float flow_in  = 0.0f;

    for (int k = 0; k < 4; ++k) {
        int2 nc = clamp(c + kOff[k], int2(0, 0), int2(max_i, max_i));
        float4 nb = inState.Load(int3(nc, 0));
        float h_nb = nb.r + nb.g;
        float dh = h_cur - h_nb;
        // Outflow if we are steeper than angle of repose AND have talus/cliff supply
        if (dh > talus_repose) {
            float excess = (dh - talus_repose) * 0.34f;
            float avail  = cur.g + smoothstep(recipe.geology.cliff_threshold * 0.65f, recipe.geology.cliff_threshold * 1.20f, cur.a) * 0.10f;
            out_flux += min(excess, avail * 0.25f);
        }
        // Inflow from higher neighbor exceeding repose angle
        float dh_in = h_nb - h_cur;
        if (dh_in > talus_repose) {
            float excess_in = (dh_in - talus_repose) * 0.34f;
            float avail_in  = nb.g + smoothstep(recipe.geology.cliff_threshold * 0.65f, recipe.geology.cliff_threshold * 1.20f, nb.a) * 0.10f;
            in_flux += min(excess_in, avail_in * 0.25f);
        }
        if (nb.r > cur.r + 0.002f) {
            flow_in += (nb.b + 0.08f) * saturate((nb.r - cur.r) / max(gp.cell_m * 0.65f, 0.05f)) * 0.24f;
        }
    }

    float new_talus = clamp(cur.g + in_flux - out_flux, 0.0f, 1.5f);
    // Strict zero-talus on convex hilltops / ridges: if all neighbors are lower, shed completely
    float avg_nb_h = 0.25f * (
        inState.Load(int3(clamp(c + int2(1, 0), int2(0, 0), int2(max_i, max_i)), 0)).r +
        inState.Load(int3(clamp(c + int2(-1, 0), int2(0, 0), int2(max_i, max_i)), 0)).r +
        inState.Load(int3(clamp(c + int2(0, 1), int2(0, 0), int2(max_i, max_i)), 0)).r +
        inState.Load(int3(clamp(c + int2(0, -1), int2(0, 0), int2(max_i, max_i)), 0)).r
    );
    float convexity = cur.r - avg_nb_h;
    if (convexity > 0.004f) new_talus *= saturate(1.0f - convexity * 18.0f);

    float new_flow = clamp(cur.b * 0.45f + flow_in + max(avg_nb_h - cur.r, 0.0f) * 3.5f, 0.0f, 2.0f);
    outState[tid.xy] = float4(cur.r, new_talus, new_flow, cur.a);
}

// Finalizes 4 Physical Masks into RGBA16F geo_mask_tex:
//   R = slope (1 - N.y), G = talus [0..1], B = flow [0..1], A = strata_phase [0..1]
[shader("compute")]
[numthreads(8, 8, 1)]
public void cs_geo_finalize_masks(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<GeoBakeParams> gp,
    ConstantBuffer<BiomeRecipe> recipe,
    Texture2D<float4> inState,
    RWTexture2D<float4> outGeoMasks
) {
    if (tid.x >= gp.grid_size || tid.y >= gp.grid_size) return;
    int2 c = int2(tid.xy);
    float4 st = inState.Load(int3(c, 0));
    float2 xz = gp.origin_xz + ((float2(tid.xy) + 0.5f) / float(gp.grid_size)) * gp.span_m;
    float slope = saturate(st.a);
    // Suppress talus on vertical cliff faces themselves (talus rests at foot of cliff, 6..38 deg!)
    // Foot-of-cliff apron carry extends scree fans realistically across foreground aprons (0 on hilltops!)
    float foot_apron = smoothstep(0.025f, 0.14f, slope) * (1.0f - smoothstep(0.32f, 0.52f, slope));
    float talus_mask = saturate(max(st.g * 5.2f, foot_apron * 0.72f)) * (1.0f - smoothstep(0.34f, 0.54f, slope));
    float flow_mask  = saturate(st.b * 1.15f);
    float strata     = geo_eval_strata_phase(float3(xz.x, st.r, xz.y), recipe.geology, gp.seed);
    outGeoMasks[tid.xy] = float4(slope, talus_mask, flow_mask, strata);
}

public GeoMaskSample sample_geo_masks(Texture2D<float4> geo_tex, SamplerState lin_samp, float2 world_xz, float2 origin_xz, float inv_span_m) {
    float2 uv = saturate((world_xz - origin_xz) * inv_span_m);
    float4 g = geo_tex.SampleLevel(lin_samp, uv, 0.0f);
    GeoMaskSample o = { saturate(g.r), saturate(g.g), saturate(g.b), frac(g.a) };
    return o;
}
