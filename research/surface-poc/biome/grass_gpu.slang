// Bob Procedural Biome Generation — Layer 2: GPU Bezier Grass & Ground Renderer
// Voronoi Clumping + Hard Stone-Top Exclusion + Distance Widening + Indirect DrawProcedural
// (7/5/3-vert Cubic Bezier ribbons, 0 alpha-test cards) + Root Color Matching + Normal Inheritance
// + 2-Layer Wind + Golden-Hour SSS + AgX. Targets: Metal / SPIR-V / HLSL. MIT/Apache-2.0.

module grass_gpu;

import biome_field;
import surface_lod;

public static const float GG_PI  = 3.14159265358979323846f;
public static const float GG_TAU = 6.28318530717958647692f;

public struct GrassFrameUniforms {
    public float4x4 view_proj;
    public float4   camera_pos_exp;    // xyz = cam_pos, w = exposure
    public float4   camera_fwd_time;   // xyz = cam_fwd, w = wind_time_s
    public float4   light_dir_sun;     // xyz = sun_dir, w = sun_intensity
    public float4   light_col_amb;     // rgb = sun_color, w = ambient_intensity
    public float4   clip_origin_span;  // xy = origin_xz, z = span_m, w = inv_span_m
    public float4   grid_origin_cell;  // xy = grid_origin_xz, z = cell_m, w = max_dist_m
    public float4   sky_right_aspect;  // xyz = cam_right, w = aspect
    public float4   sky_up_tanfov;     // xyz = cam_up, w = tan(fov/2)
    public uint4    grid_cfg;          // x = grid_w, y = grid_h, z = max_per_tier, w = seed
    public float4   wind_fog_cfg;      // xy = wind_dir, z = wind_strength, w = aerial_density
    public float4   frustum_planes[4]; // left, right, bottom, top (xyz normal, w dist)
};

public struct GrassBladeInstance {
    public float4 pos_height;       // xyz = world pos (root), w = blade height (m)
    public float4 root_alb_width;   // rgb = clipmap linear albedo, a = base width (m)
    public float4 gnorm_bend;       // xyz = clipmap ground normal, w = bend amount
    public float4 yaw_tilt_tint_dry;// x = yaw, y = tilt, z = clump tint [0..1], w = tip dryness/clump_ao
};

public struct DrawIndirectArgs {
    public uint vertexCount, instanceCount, vertexStart, baseInstance;
};

static uint gg_pcg(uint v) {
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

static float2 gg_hash22(int2 p, uint seed) {
    uint h1 = gg_pcg(asuint(p.x) ^ gg_pcg(asuint(p.y) ^ (seed * 0x9E3779B9u)));
    uint h2 = gg_pcg(h1 ^ 0x85EBCA6Bu);
    return float2(h1 & 0x00FFFFFFu, h2 & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

static float gg_hash21(int2 p, uint seed) {
    uint h = gg_pcg(asuint(p.x) ^ gg_pcg(asuint(p.y) ^ (seed * 0xC2B2AE35u)));
    return float(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

struct VoronoiClump {
    float2 center_xz;
    float  dist_norm, height_scale, tint, lean_yaw, dryness, tuft_active;
};

static VoronoiClump gg_eval_voronoi_clump(float2 world_xz, float clump_size_m, uint seed) {
    float2 q = world_xz / max(clump_size_m, 0.05f);
    int2 base = int2(floor(q)), best_cell = base;
    float2 f = frac(q), best_pt = float2(0.5f, 0.5f);
    float best_d2 = 1e9f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = base + int2(dx, dy);
            float2 pt = float2(float(dx), float(dy)) + lerp(float2(0.14f), float2(0.86f), gg_hash22(cell, seed ^ 0x517CC1B7u));
            float2 d = f - pt;
            float d2 = dot(d, d);
            if (d2 < best_d2) { best_d2 = d2; best_cell = cell; best_pt = pt; }
        }
    }
    float2 r1 = gg_hash22(best_cell, seed ^ 0x9E3779B9u), r2 = gg_hash22(best_cell, seed ^ 0x27D4EB2Fu);
    VoronoiClump c;
    c.center_xz    = (float2(base) + best_pt) * clump_size_m;
    c.dist_norm    = saturate(sqrt(best_d2) * 1.45f);
    c.height_scale = lerp(0.52f, 1.38f, r1.x);
    c.tint         = r1.y;
    c.lean_yaw     = r2.x * GG_TAU;
    c.dryness      = r2.y;
    c.tuft_active  = gg_hash21(best_cell, seed ^ 0xDEAD1234u);
    return c;
}

[shader("compute")]
[numthreads(3, 1, 1)]
public void cs_clear_indirect(uint3 tid : SV_DispatchThreadID, RWStructuredBuffer<DrawIndirectArgs> args) {
    uint t = tid.x;
    if (t >= 3u) return;
    static const uint kVerts[3] = { 7u, 5u, 3u };
    DrawIndirectArgs a = { kVerts[t], 0u, 0u, 0u };
    args[t] = a;
}

[shader("compute")]
[numthreads(8, 8, 1)]
public void cs_scatter_grass(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<GrassFrameUniforms> u,
    Texture2D<float4> clip_tex0, Texture2D<float4> clip_tex1, SamplerState lin_samp,
    RWStructuredBuffer<GrassBladeInstance> out_instances,
    RWStructuredBuffer<DrawIndirectArgs> io_args
) {
    if (tid.x >= u.grid_cfg.x || tid.y >= u.grid_cfg.y) return;
    int2 cell = int2(int(tid.x), int(tid.y));
    uint seed = u.grid_cfg.w;
    float2 world_xz = u.grid_origin_cell.xy + (float2(tid.xy) + gg_hash22(cell, seed ^ 0x13579BDFu)) * u.grid_origin_cell.z;
    float2 uv_clip = (world_xz - u.clip_origin_span.xy) * u.clip_origin_span.w;
    if (uv_clip.x < 0.01f || uv_clip.x > 0.99f || uv_clip.y < 0.01f || uv_clip.y > 0.99f) return;

    // 4-tap 7mm stone-edge erosion on fertility: allows mossy-crevice tufts while blocking stone tops!
    float duv = 0.007f * u.clip_origin_span.w;
    float f_c = clip_tex1.SampleLevel(lin_samp, uv_clip, 0.0f).a;
    float f_min = min(f_c, min(
        min(clip_tex1.SampleLevel(lin_samp, uv_clip + float2(duv, 0.0f), 0.0f).a,
            clip_tex1.SampleLevel(lin_samp, uv_clip - float2(duv, 0.0f), 0.0f).a),
        min(clip_tex1.SampleLevel(lin_samp, uv_clip + float2(0.0f, duv), 0.0f).a,
            clip_tex1.SampleLevel(lin_samp, uv_clip - float2(0.0f, duv), 0.0f).a)
    ));
    if (f_min < 0.24f) return; // HARD RULE: 0 blades on stone tops

    SurfaceClipmapSample surf = sample_surface_clipmap(clip_tex0, clip_tex1, lin_samp, world_xz, u.clip_origin_span.xy, u.clip_origin_span.w, seed);
    float3 root_pos = float3(world_xz.x, surf.height - 0.006f, world_xz.y);
    float dist = length(root_pos - u.camera_pos_exp.xyz);
    if (dist < 0.25f || dist > u.grid_origin_cell.w) return;
    for (int p = 0; p < 4; ++p) {
        if (dot(u.frustum_planes[p].xyz, root_pos) + u.frustum_planes[p].w < -0.35f) return;
    }

    // Voronoi Clumping: distinct organic tufts with natural gaps (zero spiky carpet!)
    float on_trail = eval_biome_path_fast(world_xz, seed);
    VoronoiClump clump = gg_eval_voronoi_clump(world_xz, lerp(0.30f, 0.22f, on_trail), seed);

    // On the stone trail, ~42% of Voronoi cells form lush focused mossy-crevice tufts!
    if (on_trail > 0.45f && clump.tuft_active > 0.42f) return;
    float clump_mask = 1.0f - smoothstep(0.48f, 0.98f, clump.dist_norm);
    if (clump_mask < 0.12f) return;

    // Distance thinning (cull 75-85% far) + Distance Widening
    float far_t = saturate((dist - 4.0f) / max(u.grid_origin_cell.w - 4.0f, 1.0f));
    float keep_prob = lerp(1.0f, 0.20f, far_t * far_t) * smoothstep(0.24f, 0.72f, f_min) * lerp(0.42f, 1.0f, clump_mask);
    if (gg_hash21(cell, seed ^ 0xA5A55A5Au) > keep_prob) return;

    float2 rnd_b = gg_hash22(cell, seed ^ 0xF00DCAFEu);
    float2 from_c = world_xz - clump.center_xz;
    float radial_yaw = (dot(from_c, from_c) > 1e-6f) ? atan2(from_c.y, from_c.x) : clump.lean_yaw;
    float yaw = lerp(clump.lean_yaw, radial_yaw, 0.72f) + (rnd_b.x - 0.5f) * 1.05f;

    // Slender, varied grass blades: shorter perky tufts in trail crevices, lush arching grass on banks
    float bank_scale = lerp(1.18f, 0.66f, on_trail);
    float height_m = (0.08f + 0.17f * rnd_b.y) * clump.height_scale * bank_scale * lerp(0.68f, 1.12f, clump_mask);
    float width_m  = lerp(0.0032f, 0.0058f, rnd_b.x) * lerp(1.0f, 2.75f, far_t); // Ultra-crisp near, widened far!
    float tilt     = lerp(0.20f, 0.68f, clump.dist_norm * 0.62f + rnd_b.y * 0.38f);
    float bend     = lerp(0.28f, 0.74f, rnd_b.x) * (0.72f + 0.52f * tilt);

    uint tier = (dist < 4.5f) ? 0u : ((dist < 10.5f) ? 1u : 2u);
    uint slot = 0u;
    InterlockedAdd(io_args[tier].instanceCount, 1u, slot);
    if (slot >= u.grid_cfg.z) return;

    GrassBladeInstance inst;
    inst.pos_height = float4(root_pos, height_m);
    inst.root_alb_width = float4(surf.albedo, width_m);
    inst.gnorm_bend = float4(surf.normal, bend);
    inst.yaw_tilt_tint_dry = float4(yaw, tilt, clump.tint, clump.dryness);
    out_instances[tier * u.grid_cfg.z + slot] = inst;
}

public struct GrassVSOut {
    public float4 clip_pos    : SV_Position;
    public float3 world_pos   : TEXCOORD0;
    public float3 normal_w    : TEXCOORD1;
    public float3 root_albedo : TEXCOORD2;
    public float4 blade_uv_td : TEXCOORD3;
};

[shader("vertex")]
public GrassVSOut vs_grass_blade(
    uint vid : SV_VertexID, uint iid : SV_InstanceID,
    ConstantBuffer<GrassFrameUniforms> u,
    StructuredBuffer<GrassBladeInstance> instances,
    uniform uint tier_id
) {
    GrassBladeInstance b = instances[tier_id * u.grid_cfg.z + iid];
    uint total_v = (tier_id == 0u) ? 7u : ((tier_id == 1u) ? 5u : 3u);
    uint segs = (total_v - 1u) / 2u;
    bool is_tip = (vid == total_v - 1u);
    float t = is_tip ? 1.0f : (float(vid / 2u) / float(segs));
    float side = is_tip ? 0.0f : ((vid & 1u) == 0u ? -1.0f : 1.0f);

    float3 root = b.pos_height.xyz;
    float h = b.pos_height.w, w0 = b.root_alb_width.w, yaw = b.yaw_tilt_tint_dry.x;
    float tilt = b.yaw_tilt_tint_dry.y, bend = b.gnorm_bend.w;
    float3 dir_xz = float3(cos(yaw), 0.0f, sin(yaw));
    float3 side_v = float3(-dir_xz.z, 0.0f, dir_xz.x);
    float3 up_v   = normalize(lerp(float3(0.0f, 1.0f, 0.0f), b.gnorm_bend.xyz, 0.30f));

    // 2-Layer Procedural Wind (macro gust + per-blade flutter)
    float time = u.camera_fwd_time.w;
    float2 wdir = normalize(u.wind_fog_cfg.xy + float2(1e-4f, 0.0f));
    float w_wave = sin(dot(root.xz, wdir) * 0.72f + time * 1.55f) * 0.65f + 0.35f
                 + sin(time * 4.3f + root.x * 5.7f + root.z * 6.3f) * 0.25f;
    float3 wind_off = float3(wdir.x, -0.22f, wdir.y) * (w_wave * u.wind_fog_cfg.z * h * 0.38f);

    // Graceful Cubic Bezier Arc P0..P3
    float3 p0 = float3(0.0f);
    float3 p1 = up_v * (h * 0.40f) + dir_xz * (h * tilt * 0.24f);
    float3 p2 = up_v * (h * 0.78f) + dir_xz * (h * (tilt * 0.65f + bend * 0.35f)) + wind_off * 0.45f;
    float3 p3 = up_v * (h * (1.0f - bend * 0.34f)) + dir_xz * (h * (tilt + bend * 0.78f)) + wind_off;

    float omt = 1.0f - t;
    float3 pos_loc = (omt * omt * omt) * p0 + (3.0f * omt * omt * t) * p1
                   + (3.0f * omt * t * t) * p2 + (t * t * t) * p3;
    float3 tang = normalize((3.0f * omt * omt) * (p1 - p0) + (6.0f * omt * t) * (p2 - p1) + (3.0f * t * t) * (p3 - p2));

    float taper = saturate(1.0f - t * t * 0.88f) * (1.0f - smoothstep(0.78f, 1.0f, t));
    float3 world_pos = root + pos_loc + side_v * (side * w0 * taper);

    float3 blade_n = normalize(cross(side_v, tang));
    float3 view_v = normalize(u.camera_pos_exp.xyz - world_pos);
    if (dot(blade_n, view_v) < 0.0f) blade_n = -blade_n;
    blade_n = normalize(blade_n + side_v * (side * 0.32f));

    // Normal Inheritance at root -> eliminates dark contact seam
    float3 final_n = normalize(lerp(b.gnorm_bend.xyz, blade_n, smoothstep(0.0f, 0.42f, t)));

    GrassVSOut o;
    o.clip_pos = mul(u.view_proj, float4(world_pos, 1.0f));
    o.world_pos = world_pos; o.normal_w = final_n; o.root_albedo = b.root_alb_width.rgb;
    o.blade_uv_td = float4(side, t, b.yaw_tilt_tint_dry.z, b.yaw_tilt_tint_dry.w);
    return o;
}

[shader("fragment")]
public float4 fs_grass_blade(GrassVSOut inp, ConstantBuffer<GrassFrameUniforms> u) : SV_Target0 {
    float u_lat = inp.blade_uv_td.x, v = saturate(inp.blade_uv_td.y);
    float tint = inp.blade_uv_td.z, dry = inp.blade_uv_td.w;

    // Deep rich temperate forest grass palette (rich emerald shadows -> golden-green tips)
    float3 base_g = lerp(float3(0.018f, 0.044f, 0.010f), float3(0.032f, 0.062f, 0.014f), tint);
    float3 tip_g  = lerp(float3(0.062f, 0.118f, 0.018f), float3(0.120f, 0.155f, 0.028f), tint);
    float3 blade_alb = lerp(base_g, tip_g, smoothstep(0.12f, 0.88f, v));
    blade_alb = lerp(blade_alb, float3(0.165f, 0.125f, 0.042f), smoothstep(0.68f, 1.0f, v) * dry * 0.55f);
    blade_alb *= lerp(0.88f, 1.08f, 1.0f - abs(u_lat));

    // Root Color Matching: seamless fusion with clipmap moss/soil underneath
    float3 albedo = lerp(inp.root_albedo, blade_alb, smoothstep(0.0f, 0.35f, v));

    float3 N = normalize(inp.normal_w), V = normalize(u.camera_pos_exp.xyz - inp.world_pos);
    float3 L = normalize(u.light_dir_sun.xyz), H = normalize(V + L);
    float rough = lerp(0.68f, 0.44f, v);
    float NdotL = saturate(dot(N, L) * 0.78f + 0.22f), NdotV = max(dot(N, V), 0.06f);
    float NdotH = saturate(dot(N, H)), VdotH = saturate(dot(V, H));

    float dapple = eval_biome_sun_fast(inp.world_pos.xz, u.grid_cfg.w);
    float3 spec = float3(lod_ggx_specular_h(half(NdotH), half(NdotV), half(NdotL), half(VdotH), half(rough), half3(0.032h)));
    // Golden-Hour Backlit SSS Translucency on upper blade tips
    float sss_view = pow(saturate(dot(V, -(L + N * 0.28f))), 3.5f);
    float sss_mask = smoothstep(0.22f, 0.94f, v) * (0.22f + 0.78f * sss_view);
    float3 sss_col = lerp(float3(0.18f, 0.26f, 0.032f), float3(0.32f, 0.26f, 0.048f), dry) * (0.85f * sss_mask);

    // Rich clump depth AO (darker inside tuft base, bright sunlit crown)
    float root_ao = lerp(0.42f, 1.0f, smoothstep(0.0f, 0.52f, v));
    float3 sun_rad = u.light_col_amb.rgb * (u.light_dir_sun.w * dapple);
    float3 direct = (albedo * (NdotL / GG_PI) + spec * saturate(dot(N, L)) * 0.55f + sss_col) * sun_rad * root_ao;
    float3 env_d = lerp(float3(0.14f, 0.12f, 0.08f), float3(0.26f, 0.34f, 0.44f), saturate(N.y * 0.5f + 0.5f));
    float3 ambient = albedo * env_d * (u.light_col_amb.w * root_ao);

    float dist = length(u.camera_pos_exp.xyz - inp.world_pos);
    half3 rad = half3(direct + ambient);
    half fog_t = half(1.0f - exp(-max(dist - 5.5f, 0.0f) * u.wind_fog_cfg.w));
    half3 fog_col = lerp(half3(0.18h, 0.15h, 0.11h), half3(0.72h, 0.52h, 0.28h), pow(saturate(dot(half3(-V), half3(L))), 2.8h));
    rad = lerp(rad, fog_col * half(u.light_dir_sun.w * 0.16f), fog_t);
    return float4(float3(lod_agx_h(rad * half(u.camera_pos_exp.w))), 1.0f);
}

public struct GroundVSOut {
    public float4 clip_pos  : SV_Position;
    public float3 world_pos : TEXCOORD0;
    public float2 clip_uv   : TEXCOORD1;
};

[shader("vertex")]
public GroundVSOut vs_ground(
    uint vid : SV_VertexID, ConstantBuffer<GrassFrameUniforms> u,
    Texture2D<float4> clip_tex1, SamplerState lin_samp, uniform uint mesh_res
) {
    uint qid = vid / 6u, c = vid % 6u;
    static const uint2 kOff[6] = { uint2(0,0), uint2(0,1), uint2(1,0), uint2(1,0), uint2(0,1), uint2(1,1) };
    float2 uv = float2(uint2(qid % mesh_res, qid / mesh_res) + kOff[c]) / float(mesh_res);
    float2 xz = u.clip_origin_span.xy + uv * u.clip_origin_span.z;
    float3 wp = float3(xz.x, clip_tex1.SampleLevel(lin_samp, uv, 0.0f).r, xz.y);
    GroundVSOut o = { mul(u.view_proj, float4(wp, 1.0f)), wp, uv };
    return o;
}

[shader("fragment")]
public float4 fs_ground(
    GroundVSOut inp, ConstantBuffer<GrassFrameUniforms> u,
    Texture2D<float4> clip_tex0, Texture2D<float4> clip_tex1, SamplerState aniso_samp
) : SV_Target0 {
    float4 t0 = clip_tex0.Sample(aniso_samp, inp.clip_uv), t1 = clip_tex1.Sample(aniso_samp, inp.clip_uv);
    half3 alb = lod_srgb_to_linear_h(half3(t0.rgb));
    half  rgh = max(half(t0.a), 0.04h);
    float nx = clamp(t1.g, -0.95f, 0.95f), nz = clamp(t1.b, -0.95f, 0.95f);
    float dist = length(u.camera_pos_exp.xyz - inp.world_pos);

    // Near-field sub-mm micro-grain detail (pure ALU, zero extra textures, razor-sharp closeups!)
    float detail_w = 1.0f - smoothstep(1.8f, 6.2f, dist);
    if (detail_w > 0.01f) {
        float2 p_d = inp.world_pos.xz * 28.0f;
        float g0 = bf_fbm2(p_d, u.grid_cfg.w ^ 0x5511u);
        float gx = bf_fbm2(p_d + float2(0.18f, 0.0f), u.grid_cfg.w ^ 0x5511u) - g0;
        float gz = bf_fbm2(p_d + float2(0.0f, 0.18f), u.grid_cfg.w ^ 0x5511u) - g0;
        nx = clamp(nx - gx * 1.15f * detail_w, -0.95f, 0.95f);
        nz = clamp(nz - gz * 1.15f * detail_w, -0.95f, 0.95f);
        alb *= half(1.0f + (g0 - 0.5f) * 0.28f * detail_w);
    }
    half3 N = normalize(half3(float3(nx, sqrt(max(1.0f - nx * nx - nz * nz, 0.04f)), nz)));

    float3 V_f = normalize(u.camera_pos_exp.xyz - inp.world_pos);
    float3 L_f = normalize(u.light_dir_sun.xyz);
    half3 V = half3(V_f), L = half3(L_f), H = normalize(V + L);
    rgh = lod_kaplanyan_aa_h(rgh, half3(ddx(float3(N))), half3(ddy(float3(N))));

    // 4-tap height-field micro-shadowing from clipmap height (crisp stone-edge shadows in joints!)
    float h0 = t1.r;
    float2 l_step = L_f.xz * (0.045f * u.clip_origin_span.w);
    float occ = 0.0f;
    for (int s = 1; s <= 4; ++s) {
        float hs = clip_tex1.SampleLevel(aniso_samp, inp.clip_uv + l_step * float(s), 0.0f).r;
        float expected = h0 + float(s) * 0.045f * max(L_f.y, 0.15f);
        occ = max(occ, saturate((hs - expected) * 28.0f));
    }
    half micro_vis = half(1.0f - occ * 0.72f);

    half NdotL = saturate(dot(N, L)), NdotV = max(dot(N, V), 0.05h);
    half NdotH = saturate(dot(N, H)), VdotH = saturate(dot(V, H));
    half3 F0 = half3(0.038h);
    half dapple = half(eval_biome_sun_fast(inp.world_pos.xz, u.grid_cfg.w));
    half3 direct = (lod_eon_diffuse_h(alb, rgh, NdotL, NdotV, dot(L, V))
                  + lod_ggx_specular_h(NdotH, NdotV, NdotL, VdotH, rgh, F0))
                  * half3(u.light_col_amb.rgb) * (half(u.light_dir_sun.w) * NdotL * dapple * micro_vis);

    half3 env_d = lerp(half3(0.16h, 0.13h, 0.09h), half3(0.28h, 0.36h, 0.48h), saturate(N.y * 0.5h + 0.5h));
    half3 env_s = lod_sky_eval_h(reflect(-V, N), L) * (1.0h - rgh * 0.72h);
    half omv = saturate(1.0h - NdotV); half omv2 = omv * omv;
    half3 F_ibl = F0 + (max(half3(1.0h - rgh), F0) - F0) * (omv2 * omv2 * omv);
    half3 rad = direct + ((1.0h - F_ibl) * alb * env_d + F_ibl * env_s) * half(u.light_col_amb.w);

    half fog_t = half(1.0f - exp(-max(dist - 5.5f, 0.0f) * u.wind_fog_cfg.w));
    half3 fog_col = lerp(half3(0.18h, 0.15h, 0.11h), half3(0.72h, 0.52h, 0.28h), pow(saturate(dot(-V, L)), 2.8h));
    rad = lerp(rad, fog_col * half(u.light_dir_sun.w * 0.16f), fog_t);
    return float4(float3(lod_agx_h(rad * half(u.camera_pos_exp.w))), 1.0f);
}

public struct SkyVSOut { public float4 clip_pos : SV_Position; public float2 ndc : TEXCOORD0; };

[shader("vertex")]
public SkyVSOut vs_sky(uint vid : SV_VertexID) {
    float2 pos = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);
    SkyVSOut o = { float4(pos, 1.0f, 1.0f), pos };
    return o;
}

[shader("fragment")]
public float4 fs_sky(SkyVSOut inp, ConstantBuffer<GrassFrameUniforms> u) : SV_Target0 {
    float3 d = normalize(u.camera_fwd_time.xyz
      + u.sky_right_aspect.xyz * (inp.ndc.x * u.sky_right_aspect.w * u.sky_up_tanfov.w)
      + u.sky_up_tanfov.xyz * (inp.ndc.y * u.sky_up_tanfov.w));
    half3 L = half3(normalize(u.light_dir_sun.xyz));
    half3 sky = lod_sky_eval_h(half3(d), L) * 0.72h;
    half haz = exp(-abs(half(d.y)) * 6.5h);
    half sun_glow = pow(saturate(dot(half3(d), L)), 4.5h);
    half3 warm_haze = lerp(half3(0.24h, 0.20h, 0.14h), half3(0.98h, 0.68h, 0.34h), sun_glow);
    return float4(float3(lod_agx_h(lerp(sky, warm_haze, haz * 0.88h) * half(u.camera_pos_exp.w))), 1.0f);
}
