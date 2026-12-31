// Plumb GPU Groom v2 — Conformal Shingle Laydown + Coherent Clump Flow + Fluid GPU Wind + 80% Normal Blending
// Reuses DrawProceduralIndirect + Bezier + PCF + AgX from grass_gpu.slang & surface_lod.slang.
// Targets: Metal MSL (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows). License: MIT / Apache-2.0.

module groom_gpu;
import surface_lod;

static const float GR_PI = 3.14159265358979323846f;

public struct RootAnchor {
    public uint tri_id; public float bary_u, bary_v, scale, pitch, yaw; public uint zone_id, seed;
};
public struct MeshVert { public float4 pos_u, nrm_v, col_mat; };
public struct GroomZoneParam { public float4 len_wid_arch_slot, tint_irid; };
public struct GroomFrameUniforms {
    public float4x4 view_proj, light_view_proj;
    public float4 camera_pos_exp, camera_fwd_time, light_dir_sun, light_col_amb;
    public float4 sky_right_aspect, sky_up_tanfov, wind_pilo_col, shade_cfg, lod_cfg;
    public uint4  counts;
    public float4 frustum_planes[4];
    public GroomZoneParam zones[6];
};
public struct FeatherInstance {
    public float4 root_len;       // xyz = world root pos, w = length_m
    public float4 dir_wid;        // xyz = unit conformal spine dir, w = width_m
    public float4 body_nrm_arch;  // xyz = smooth body normal, w = arch
    public float4 tint_meta;      // rgb = linear tint mod, w = slot_id + rnd01 * 0.94
    public float4 sway_flex;      // xyz = fluid tip wind sway (m), w = max_elev_m
};
public struct DrawIndirectArgs { public uint vertexCount, instanceCount, vertexStart, baseInstance; };

static uint gr_pcg(uint v) { uint s = v * 747796405u + 2891336453u; uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
static float gr_hash01(uint s) { return float(gr_pcg(s) & 0x00FFFFFFu) * (1.0f / 16777216.0f); }

static float gr_noise2(float2 p) {
    int2 i = int2(floor(p));
    float2 f = smoothstep(float2(0.0f), float2(1.0f), frac(p));
    float a = gr_hash01(asuint(i.x) ^ gr_pcg(asuint(i.y)));
    float b = gr_hash01(asuint(i.x + 1) ^ gr_pcg(asuint(i.y)));
    float c = gr_hash01(asuint(i.x) ^ gr_pcg(asuint(i.y + 1)));
    float d = gr_hash01(asuint(i.x + 1) ^ gr_pcg(asuint(i.y + 1)));
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}

static float gr_sample_shadow_pcf(Texture2D<float> smap, SamplerState ssamp, float4 lclip, float bias) {
    float3 p = lclip.xyz / max(lclip.w, 1e-5f);
    float2 uv = float2(p.x * 0.5f + 0.5f, 0.5f - p.y * 0.5f);
    if (uv.x < 0.01f || uv.x > 0.99f || uv.y < 0.01f || uv.y > 0.99f || p.z <= 0.0f || p.z >= 1.0f) return 1.0f;
    float t = 1.5f / 2048.0f, z = p.z - bias;
    float vis = ((z <= smap.SampleLevel(ssamp, uv, 0.0f)) ? 1.0f : 0.0f)
              + ((z <= smap.SampleLevel(ssamp, uv + float2( t,  t), 0.0f)) ? 1.0f : 0.0f)
              + ((z <= smap.SampleLevel(ssamp, uv + float2(-t,  t), 0.0f)) ? 1.0f : 0.0f)
              + ((z <= smap.SampleLevel(ssamp, uv + float2( t, -t), 0.0f)) ? 1.0f : 0.0f)
              + ((z <= smap.SampleLevel(ssamp, uv + float2(-t, -t), 0.0f)) ? 1.0f : 0.0f);
    return vis * 0.2f;
}

static float3 gr_anatomical_flow(float3 p, uint zid) {
    if (zid == 0u) return normalize(float3(p.x * 0.22f, -0.52f, -0.84f));
    if (zid == 1u) return normalize(float3(p.x * 0.44f, -0.90f, -0.20f));
    if (zid == 2u) return normalize(float3(p.x * 0.14f, -0.84f, -0.50f));
    if (zid == 3u) return normalize(float3(p.x * 0.58f, -0.56f, -0.72f));
    if (zid == 4u) return normalize(float3(p.x * 0.08f, -0.26f, -0.96f));
    return normalize(float3(p.x * 0.18f, -0.40f, -0.90f));
}

static float3 gr_rotate_around_axis(float3 v, float3 axis, float ang) {
    float s, c; sincos(ang, s, c);
    return v * c + cross(axis, v) * s + axis * (dot(axis, v) * (1.0f - c));
}

// --- 1. Compute: Clear Indirect & Conformal Skin Simulation + Fluid Wind + Clumping ---

[shader("compute")] [numthreads(2, 1, 1)]
public void cs_groom_clear_indirect(uint3 tid : SV_DispatchThreadID, RWStructuredBuffer<DrawIndirectArgs> args) {
    if (tid.x >= 2u) return;
    static const uint kVerts[2] = { 10u, 6u };
    DrawIndirectArgs a = { kVerts[tid.x], 0u, 0u, 0u };
    args[tid.x] = a;
}

[shader("compute")] [numthreads(64, 1, 1)]
public void cs_groom_skin_sim(
    uint3 tid : SV_DispatchThreadID, ConstantBuffer<GroomFrameUniforms> u,
    StructuredBuffer<MeshVert> mesh_verts, StructuredBuffer<uint> tri_indices,
    StructuredBuffer<RootAnchor> anchors, RWStructuredBuffer<FeatherInstance> out_instances,
    RWStructuredBuffer<DrawIndirectArgs> io_args
) {
    float cam_dist = length(u.camera_pos_exp.xyz - float3(0.0f, 0.27f, 0.0f));
    uint active_lod = (u.lod_cfg.z >= 0.0f) ? uint(u.lod_cfg.z + 0.5f)
                    : ((cam_dist < u.lod_cfg.x) ? 0u : ((cam_dist < u.lod_cfg.y) ? 1u : 2u));
    if (active_lod >= 2u) return;
    uint count = (active_lod == 0u) ? u.counts.x : u.counts.y;
    if (tid.x >= count) return;
    RootAnchor a = anchors[(active_lod == 0u) ? tid.x : (u.counts.x + tid.x)];

    MeshVert v0 = mesh_verts[tri_indices[a.tri_id * 3u + 0u]];
    MeshVert v1 = mesh_verts[tri_indices[a.tri_id * 3u + 1u]];
    MeshVert v2 = mesh_verts[tri_indices[a.tri_id * 3u + 2u]];
    float bw = max(0.0f, 1.0f - a.bary_u - a.bary_v);
    float3 root_p = v0.pos_u.xyz * bw + v1.pos_u.xyz * a.bary_u + v2.pos_u.xyz * a.bary_v;
    float3 body_n = normalize(v0.nrm_v.xyz * bw + v1.nrm_v.xyz * a.bary_u + v2.nrm_v.xyz * a.bary_v + float3(0.0f, 1e-5f, 0.0f));

    for (int p = 0; p < 4; ++p)
        if (dot(u.frustum_planes[p].xyz, root_p) + u.frustum_planes[p].w < -0.10f) return;
    if (dot(body_n, normalize(u.camera_pos_exp.xyz - root_p)) < -0.42f) return;

    uint zid = min(a.zone_id, 5u);
    GroomZoneParam zp = u.zones[zid];

    // Coherent spatial clumping (neighboring feathers align into silky flowing locks)
    int3 c_cell = int3(floor(root_p * 30.0f));
    uint c_hash = gr_pcg(asuint(c_cell.x) ^ gr_pcg(asuint(c_cell.y) ^ gr_pcg(asuint(c_cell.z))));
    float clump_yaw = (gr_hash01(c_hash ^ 0xA341316Cu) - 0.5f) * 0.14f;
    float clump_phase = gr_hash01(c_hash ^ 0xC8013EA4u) * 6.28318f;

    float3 raw_flow = gr_anatomical_flow(root_p, zid);
    float3 tang_flow = raw_flow - body_n * dot(raw_flow, body_n);
    float tlen = length(tang_flow);
    tang_flow = (tlen > 1e-4f) ? (tang_flow / tlen) : normalize(cross(body_n, float3(1.0f, 0.0f, 0.0f)) + float3(0.0f, -1.0f, 0.0f));
    tang_flow = normalize(gr_rotate_around_axis(tang_flow, body_n, a.yaw * 0.65f + clump_yaw));

    // Conformal shingle laydown: 2-6 deg tangent lift (ZERO porcupine spikes!)
    float lift = clamp(a.pitch + u.wind_pilo_col.z * 0.05f, 0.030f, 0.095f);
    float3 spine = normalize(tang_flow + body_n * lift + float3(0.0f, -u.lod_cfg.w * 0.08f, 0.0f));
    // Wing leading-edge shoulder guard: wing feathers NEVER point upward above horizontal!
    if (zid == 4u && spine.y > -0.04f) spine = normalize(float3(spine.x, -0.04f, spine.z));
    float nd = dot(spine, body_n);
    if (nd < 0.028f)      spine = normalize(spine + body_n * (0.028f - nd));
    else if (nd > 0.095f) spine = normalize(spine - body_n * (nd - 0.095f));

    // Multi-frequency traveling GPU wind wave + coherent clump sway + zone stiffness
    float time = u.camera_fwd_time.w, rnd0 = gr_hash01(a.seed ^ 0x9E3779B9u), rnd1 = gr_hash01(a.seed ^ 0x85EBCA6Bu);
    float flex = (zid == 1u) ? 0.92f : ((zid == 3u) ? 1.00f : ((zid == 5u) ? 0.80f : ((zid == 2u) ? 0.36f : 0.14f)));
    float wave1 = sin(time * u.wind_pilo_col.y * 2.1f - root_p.z * 11.5f + root_p.y * 6.5f);
    float wave2 = sin(time * u.wind_pilo_col.y * 4.4f - root_p.z * 21.0f + clump_phase) * 0.42f;
    float gust_env = 0.65f + 0.35f * sin(time * 1.45f + root_p.y * 3.0f);
    float wind_mag = (0.45f + 0.55f * (wave1 + wave2) * 0.72f) * gust_env * u.wind_pilo_col.x * flex;
    // Lateral + trailing breeze projected strictly onto skin tangent plane so wind NEVER lifts spikes!
    float3 breeze_dir = normalize(float3(0.26f, -0.16f, -0.95f));
    float3 breeze_tan = breeze_dir - body_n * dot(breeze_dir, body_n);
    float3 side_axis = normalize(cross(body_n, spine) + float3(1e-5f, 0.0f, 0.0f));
    float3 tip_sway = (breeze_tan * wind_mag + side_axis * (wave2 * u.wind_pilo_col.x * flex * 0.55f)) * 0.038f;

    // Smooth cheek/crown & upper-neck length taper (eliminates hard vertical line at cheek!)
    float taper = 1.0f;
    if (zid == 0u) taper = lerp(0.42f, 1.05f, smoothstep(0.148f, 0.092f, root_p.z));
    else if (zid == 1u) taper = lerp(1.06f, 0.46f, smoothstep(0.325f, 0.412f, root_p.y));

    float f_len = zp.len_wid_arch_slot.x * a.scale * taper;
    float f_wid = zp.len_wid_arch_slot.y * a.scale * lerp(1.0f, 0.68f, 1.0f - saturate(taper)) * ((active_lod == 1u) ? 1.38f : 1.0f);
    float f_arch = zp.len_wid_arch_slot.z * lerp(0.86f, 1.14f, rnd1);
    float3 root_pushed = root_p + body_n * u.wind_pilo_col.w;

    // Authentic heritage wing palette: copper wing bow -> iridescent petrol-blue wing bar -> deep mahogany primaries
    float atlas_slot = zp.len_wid_arch_slot.w;
    float3 tint = float3(1.0f);
    if (zid == 4u) {
        if (root_p.z > -0.094f && root_p.z < -0.012f && root_p.y < 0.286f) {
            atlas_slot = 5.0f; // Dark petrol-blue / emerald iridescent wing bar!
            tint = float3(0.88f, 1.02f, 1.18f);
        } else if (root_p.y >= 0.278f || root_p.z >= -0.012f) {
            tint = float3(1.18f, 0.94f, 0.78f); // Warm burnished copper lesser coverts
        } else {
            tint = float3(0.92f, 0.76f, 0.66f); // Deep cinnamon-mahogany primaries
        }
    }
    tint *= lerp(0.88f, 1.12f, rnd0);

    // Hard tip elevation cap (3.5-5.5 mm above skin plane -> ZERO porcupine spikes!)
    float max_elev = (zid == 1u || zid == 3u) ? 0.0052f : 0.0034f;

    uint slot = 0u;
    InterlockedAdd(io_args[active_lod].instanceCount, 1u, slot);
    if (slot >= u.counts.z) return;
    FeatherInstance inst = {
        float4(root_pushed, f_len), float4(spine, f_wid), float4(body_n, f_arch),
        float4(tint, atlas_slot + rnd1 * 0.94f), float4(tip_sway, max_elev)
    };
    out_instances[slot] = inst;
}

// --- 2. Conformal Body-Hugging 3D Feather Geometry (Inward Curvature + Quadratic Wind Bend) ---

static void gr_eval_feather_vertex(
    FeatherInstance f, uint vid, uint lod_id,
    out float3 out_wp, out float3 out_n_geom, out float3 out_t_spine, out float3 out_b_side, out float2 out_uv_local
) {
    uint segs = (lod_id == 0u) ? 4u : 2u;
    float v = float(min(vid / 2u, segs)) / float(segs);
    float side = ((vid & 1u) == 0u) ? -1.0f : 1.0f;
    float3 root = f.root_len.xyz, spine = normalize(f.dir_wid.xyz), bn = normalize(f.body_nrm_arch.xyz);
    float len_m = f.root_len.w, wid_m = f.dir_wid.w, arch = f.body_nrm_arch.w, max_elev = f.sway_flex.w;

    float3 side_raw = cross(bn, spine);
    float3 side_v = (length(side_raw) > 1e-4f) ? normalize(side_raw) : normalize(cross(float3(0.0f, 1.0f, 0.0f), spine));
    float3 lift_n = normalize(cross(spine, side_v));
    if (dot(lift_n, bn) < 0.0f) { lift_n = -lift_n; side_v = -side_v; }

    // Conformal body-hugging Bezier: tiny mid-rise (<=2.2mm), then hugs INWARD along body contour & gravity!
    float mid_lift = min(len_m * arch * 0.08f, 0.0022f);
    float3 p0 = float3(0.0f);
    float3 p1 = spine * (len_m * 0.50f) + lift_n * mid_lift;
    float3 p2 = spine * len_m - lift_n * (len_m * arch * 0.14f) + float3(0.0f, -len_m * arch * 0.12f, 0.0f);
    float omv = 1.0f - v;
    float3 center_loc = (omv * omv) * p0 + (2.0f * omv * v) * p1 + (v * v) * p2 + f.sway_flex.xyz * (v * v);

    // Hard conformal elevation clamp: tip NEVER projects more than max_elev (3.4-5.2mm) off body!
    float elev = dot(center_loc, bn);
    if (elev > max_elev) center_loc -= bn * (elev - max_elev);

    float3 t_sp = normalize(2.0f * omv * (p1 - p0) + 2.0f * v * (p2 - p1) + f.sway_flex.xyz * (2.0f * v));
    float3 n_vane = normalize(cross(t_sp, side_v));
    if (dot(n_vane, bn) < 0.0f) n_vane = -n_vane;

    out_wp = root + center_loc + side_v * (side * wid_m * 0.5f) - n_vane * (wid_m * 0.10f * sin(v * GR_PI));
    out_n_geom = normalize(n_vane + side_v * (side * 0.16f));
    out_t_spine = t_sp; out_b_side = side_v;
    out_uv_local = float2(side * 0.5f + 0.5f, v);
}

public struct FeatherVSOut {
    public float4 clip_pos : SV_Position;
    public float3 world_pos : TEXCOORD0, body_nrm : TEXCOORD1, geom_nrm : TEXCOORD2, tang_spine : TEXCOORD3, bitang_sid : TEXCOORD4;
    public float4 uv_meta : TEXCOORD5; public float3 tint_lin : TEXCOORD6; public float4 light_clip : TEXCOORD7;
};

[shader("vertex")]
public float4 vs_groom_shadow(uint vid : SV_VertexID, uint iid : SV_InstanceID, ConstantBuffer<GroomFrameUniforms> u,
                              StructuredBuffer<FeatherInstance> instances, uniform uint lod_id) : SV_Position {
    float3 wp, ng, ts, bs; float2 uv;
    gr_eval_feather_vertex(instances[iid], vid, lod_id, wp, ng, ts, bs, uv);
    return mul(u.light_view_proj, float4(wp, 1.0f));
}

[shader("vertex")]
public FeatherVSOut vs_groom_feather(uint vid : SV_VertexID, uint iid : SV_InstanceID, ConstantBuffer<GroomFrameUniforms> u,
                                     StructuredBuffer<FeatherInstance> instances, uniform uint lod_id) {
    FeatherInstance f = instances[iid];
    float3 wp, ng, ts, bs; float2 uv;
    gr_eval_feather_vertex(f, vid, lod_id, wp, ng, ts, bs, uv);
    float slot_f = floor(max(f.tint_meta.w, 0.0f));
    FeatherVSOut o = {
        mul(u.view_proj, float4(wp, 1.0f)), wp, f.body_nrm_arch.xyz, ng, ts, bs,
        float4(uv, slot_f, saturate((f.tint_meta.w - slot_f) / 0.94f)), f.tint_meta.rgb, mul(u.light_view_proj, float4(wp, 1.0f))
    };
    return o;
}

static float gr_kajiya_kay(float3 T_barb, float3 H, float rgh) {
    float tdh = clamp(dot(normalize(T_barb), normalize(H)), -1.0f, 1.0f);
    return pow(max(sqrt(saturate(1.0f - tdh * tdh)), 1e-4f), lerp(48.0f, 6.0f, rgh * rgh));
}

[shader("fragment")]
public float4 fs_groom_feather(
    FeatherVSOut inp, ConstantBuffer<GroomFrameUniforms> u,
    Texture2D<float4> atlas_alb, Texture2D<float4> atlas_nrm, Texture2D<float> shd_tex,
    SamplerState lin_samp, SamplerState shd_samp
) : SV_Target0 {
    uint slot = min(uint(inp.uv_meta.z + 0.5f), 5u);
    float2 local_uv = saturate(inp.uv_meta.xy);
    float2 auv = float2((float(slot % 3u) + local_uv.x) / 3.0f, (float(slot / 3u) + (1.0f - local_uv.y)) / 2.0f);

    float4 s_alb = atlas_alb.Sample(lin_samp, auv);
    if (s_alb.a < 0.20f) discard;
    float4 s_nrm = atlas_nrm.Sample(lin_samp, auv);
    float3 alb = float3(lod_srgb_to_linear_h(half3(s_alb.rgb))) * inp.tint_lin * lerp(0.90f, 1.10f, inp.uv_meta.w);

    float3 V = normalize(u.camera_pos_exp.xyz - inp.world_pos), L = normalize(u.light_dir_sun.xyz), H = normalize(V + L);
    float2 nxy = s_nrm.rg * 2.0f - 1.0f;
    float3 n_ts = normalize(float3(nxy.x * 0.60f, nxy.y * 0.60f, sqrt(saturate(1.0f - dot(nxy, nxy)))));
    float3 T = normalize(inp.tang_spine), B = normalize(inp.bitang_sid), Ng = normalize(inp.geom_nrm);
    if (dot(Ng, V) < 0.0f) Ng = -Ng;
    float3 N_detail = normalize(B * n_ts.x + T * n_ts.y + Ng * n_ts.z);
    // AAA 75-85% Smooth Body Normal Transfer -> fuses 12,000 feathers into one continuous silky coat!
    float3 N = normalize(lerp(N_detail, normalize(inp.body_nrm), clamp(u.shade_cfg.x, 0.72f, 0.86f)));

    float rgh = clamp(s_nrm.b, 0.22f, 0.82f), sss_m = s_nrm.a;
    // Soft analytical root->tip occlusion + macro base-mesh shadow (ZERO zebra stripes on wing!)
    float ao_base = (slot == 1u) ? max(u.shade_cfg.y, 0.50f) : u.shade_cfg.y;
    float root_ao = lerp(ao_base, 1.0f, smoothstep(0.0f, 0.62f, local_uv.y));
    float shd = lerp(0.42f, 1.0f, gr_sample_shadow_pcf(shd_tex, shd_samp, inp.light_clip, 0.0055f));
    float NdotL = saturate(dot(N, L) * 0.84f + 0.16f), NdotV = max(dot(N, V), 0.06f), d_vis = saturate(dot(N, L) + 0.18f);

    float3 T_barb = normalize(T * 0.84f + B * ((local_uv.x >= 0.5f ? 1.0f : -1.0f) * 0.54f));
    float kk = gr_kajiya_kay(T_barb, H, rgh) * u.shade_cfg.w;
    float3 spec_tint = (slot == 1u || slot == 3u) ? float3(0.76f, 0.36f, 0.08f)
                     : ((slot == 5u) ? float3(0.05f, 0.22f, 0.28f) : float3(0.22f, 0.15f, 0.10f));
    float3 spec = spec_tint * (kk * 0.24f * d_vis);

    float irid_amt = (slot == 5u) ? 0.78f : u.zones[slot].tint_irid.w;
    if (irid_amt > 0.01f) {
        float3 irid_c = lerp(float3(0.010f, 0.068f, 0.135f), float3(0.010f, 0.115f, 0.065f), smoothstep(0.15f, 0.85f, NdotV));
        spec += irid_c * (irid_amt * (0.24f + 0.76f * kk) * 0.28f * d_vis);
    }

    float backlit = pow(saturate(dot(V, -(L + N * 0.22f))), 3.2f);
    float rim_sss = pow(1.0f - NdotV, 2.6f) * pow(saturate(dot(L, -V) * 0.5f + 0.5f), 2.0f);
    float3 sss_tint = (slot == 1u || slot == 3u || slot == 0u) ? float3(0.95f, 0.34f, 0.03f)
                    : ((slot == 4u) ? float3(0.55f, 0.16f, 0.03f) : float3(0.16f, 0.10f, 0.06f));
    float3 sss = sss_tint * (sss_m * u.shade_cfg.z * (backlit * 1.70f + rim_sss * 0.34f));

    float3 sun_rad = u.light_col_amb.rgb * (u.light_dir_sun.w * shd);
    float3 direct = (alb * (NdotL * LOD_INV_PI) + spec + sss) * sun_rad * root_ao;
    float3 env_d = lerp(float3(0.14f, 0.11f, 0.08f), float3(0.24f, 0.34f, 0.48f), saturate(N.y * 0.5f + 0.5f));
    float3 env_s = float3(lod_sky_eval_h(half3(reflect(-V, N)), half3(L))) * (0.022f * (1.0f - rgh * 0.7f));
    float3 rad = direct + (alb * env_d + env_s) * (u.light_col_amb.w * root_ao);
    return float4(float3(lod_agx_h(half3(rad) * half(u.camera_pos_exp.w))), saturate((s_alb.a - 0.20f) / 0.65f));
}

// --- 3. Undercoat / LOD 2 Base Mesh Shader (PR #116 2K Atlas + Tail + Living Eye) ---

public struct UndercoatVSOut {
    public float4 clip_pos : SV_Position;
    public float3 world_pos : TEXCOORD0, normal_w : TEXCOORD1; public float2 uv : TEXCOORD2; public float4 light_clip : TEXCOORD3;
};

[shader("vertex")]
public float4 vs_undercoat_shadow(uint vid : SV_VertexID, ConstantBuffer<GroomFrameUniforms> u,
                                  StructuredBuffer<MeshVert> verts, StructuredBuffer<uint> indices, uniform uint idx_offset) : SV_Position {
    return mul(u.light_view_proj, float4(verts[indices[idx_offset + vid]].pos_u.xyz, 1.0f));
}

[shader("vertex")]
public UndercoatVSOut vs_undercoat(uint vid : SV_VertexID, ConstantBuffer<GroomFrameUniforms> u,
                                   StructuredBuffer<MeshVert> verts, StructuredBuffer<uint> indices, uniform uint idx_offset) {
    MeshVert v = verts[indices[idx_offset + vid]];
    UndercoatVSOut o = { mul(u.view_proj, float4(v.pos_u.xyz, 1.0f)), v.pos_u.xyz, normalize(v.nrm_v.xyz),
                         float2(v.pos_u.w, v.nrm_v.w), mul(u.light_view_proj, float4(v.pos_u.xyz, 1.0f)) };
    return o;
}

[shader("fragment")]
public float4 fs_undercoat(
    UndercoatVSOut inp, ConstantBuffer<GroomFrameUniforms> u,
    Texture2D<float4> alb_tex, Texture2D<float4> nrm_tex, Texture2D<float4> orm_tex, Texture2D<float> shd_tex,
    SamplerState lin_samp, SamplerState shd_samp, uniform uint mat_id
) : SV_Target0 {
    float3 alb = float3(lod_srgb_to_linear_h(half3(alb_tex.Sample(lin_samp, inp.uv).rgb)));
    float4 orm = orm_tex.Sample(lin_samp, inp.uv);
    float ao = max(orm.r, 0.25f), rgh = clamp(orm.g, 0.08f, 0.94f);
    if (mat_id == 1u) alb *= 0.045f;

    float3 N = normalize(inp.normal_w), n_map = nrm_tex.Sample(lin_samp, inp.uv).xyz * 2.0f - 1.0f;
    float3 dpx = ddx(inp.world_pos), dpy = ddy(inp.world_pos);
    float2 dux = ddx(inp.uv), duy = ddy(inp.uv);
    float3 T = normalize(dpx * duy.y - dpy * dux.y + float3(1e-5f, 0.0f, 0.0f));
    float3 B = normalize(cross(N, T));
    N = normalize(T * (n_map.x * 0.55f) + B * (n_map.y * 0.55f) + N * max(n_map.z, 0.25f));

    float3 V = normalize(u.camera_pos_exp.xyz - inp.world_pos), L = normalize(u.light_dir_sun.xyz), H = normalize(V + L);
    float NdotL = saturate(dot(N, L)), NdotV = max(dot(N, V), 0.05f);
    float shd = lerp(0.32f, 1.0f, gr_sample_shadow_pcf(shd_tex, shd_samp, inp.light_clip, 0.0024f));

    half3 spec = lod_ggx_specular_h(half(saturate(dot(N, H))), half(NdotV), half(NdotL), half(saturate(dot(V, H))), half(rgh), half3(0.04h));
    if (mat_id == 1u) {
        float3 irid = lerp(float3(0.004f, 0.024f, 0.040f), float3(0.004f, 0.038f, 0.020f), smoothstep(0.15f, 0.85f, NdotV));
        spec += half3(irid * (0.28f + 0.72f * pow(saturate(dot(N, H)), 14.0f)));
    } else if (mat_id == 2u) {
        spec = lod_ggx_specular_h(half(saturate(dot(N, H))), half(NdotV), half(NdotL), half(saturate(dot(V, H))), 0.04h, half3(0.05h)) * 1.4h;
    }

    float3 direct = (alb * (NdotL * LOD_INV_PI) + float3(spec) * max(NdotL, 0.08f)) * u.light_col_amb.rgb * (u.light_dir_sun.w * shd);
    float3 env_d = lerp(float3(0.15f, 0.12f, 0.09f), float3(0.25f, 0.36f, 0.52f), saturate(N.y * 0.5f + 0.5f));
    float3 env_s = float3(lod_sky_eval_h(half3(reflect(-V, N)), half3(L))) * (mat_id == 2u ? 0.05f : 0.03f * (1.0f - rgh));
    return float4(float3(lod_agx_h(half3(direct + (alb * env_d + env_s) * (u.light_col_amb.w * ao)) * half(u.camera_pos_exp.w))), 1.0f);
}

// --- 4. Physical Sky & Organic Earthen Farm Ground Shadow Catcher ---

public struct SkyVSOut { public float4 clip_pos : SV_Position; public float2 ndc : TEXCOORD0; };

[shader("vertex")]
public SkyVSOut vs_sky(uint vid : SV_VertexID) {
    float2 pos = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);
    SkyVSOut o = { float4(pos, 1.0f, 1.0f), pos }; return o;
}

[shader("fragment")]
public float4 fs_sky(SkyVSOut inp, ConstantBuffer<GroomFrameUniforms> u) : SV_Target0 {
    float3 d = normalize(u.camera_fwd_time.xyz + u.sky_right_aspect.xyz * (inp.ndc.x * u.sky_right_aspect.w * u.sky_up_tanfov.w)
                       + u.sky_up_tanfov.xyz * (inp.ndc.y * u.sky_up_tanfov.w));
    half3 sky = lod_sky_eval_h(half3(d), half3(normalize(u.light_dir_sun.xyz))) * 0.68h;
    half hz = exp(-abs(half(d.y)) * 4.2h);
    return float4(float3(lod_agx_h(lerp(sky, half3(0.40h, 0.36h, 0.28h), hz * 0.68h) * half(u.camera_pos_exp.w))), 1.0f);
}

public struct GroundVSOut { public float4 clip_pos : SV_Position; public float3 world_pos : TEXCOORD0; public float4 light_clip : TEXCOORD1; };

[shader("vertex")]
public GroundVSOut vs_ground(uint vid : SV_VertexID, ConstantBuffer<GroomFrameUniforms> u) {
    static const float2 kQ[6] = { float2(-1,-1), float2(1,-1), float2(-1,1), float2(1,-1), float2(1,1), float2(-1,1) };
    float3 wp = float3(kQ[vid].x * 5.0f, 0.0f, kQ[vid].y * 5.0f);
    GroundVSOut o = { mul(u.view_proj, float4(wp, 1.0f)), wp, mul(u.light_view_proj, float4(wp, 1.0f)) }; return o;
}

[shader("fragment")]
public float4 fs_ground(GroundVSOut inp, ConstantBuffer<GroomFrameUniforms> u, Texture2D<float> shd_tex, SamplerState shd_samp) : SV_Target0 {
    float2 xz = inp.world_pos.xz;
    float fade = 1.0f - smoothstep(0.95f, 4.2f, length(xz));
    float fbm = gr_noise2(xz * 3.5f) * 0.50f + gr_noise2(xz * 14.0f + float2(4.2f, -1.7f)) * 0.32f + gr_noise2(xz * 48.0f - float2(2.3f, 8.1f)) * 0.18f;
    float3 soil = lerp(float3(0.11f, 0.085f, 0.060f), float3(0.24f, 0.19f, 0.13f), fbm);
    float shd = lerp(0.24f, 1.0f, gr_sample_shadow_pcf(shd_tex, shd_samp, inp.light_clip, 0.0018f));
    float3 rad = soil * (max(normalize(u.light_dir_sun.xyz).y, 0.08f) * LOD_INV_PI * u.light_col_amb.rgb * u.light_dir_sun.w * shd
                       + float3(0.20f, 0.25f, 0.34f) * u.light_col_amb.w);
    float3 fog = float3(0.32f, 0.30f, 0.25f) * u.light_dir_sun.w * 0.12f;
    return float4(float3(lod_agx_h(half3(lerp(fog, rad, fade)) * half(u.camera_pos_exp.w))), 1.0f);
}
