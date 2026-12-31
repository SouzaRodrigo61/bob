// Plumb GPU Groom v3 — SIREN Micro-MLP C-infinity Field + Conformal Laydown + Photorealistic Golden-Hour Optics
// Reuses DrawProceduralIndirect + Bezier + PCF + AgX from grass_gpu.slang & surface_lod.slang.
// Targets: Metal MSL (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows). License: MIT / Apache-2.0.

module groom_gpu;
import surface_lod;

static const float GR_PI = 3.14159265358979323846f;

public struct RootAnchor { public uint tri_id; public float bary_u, bary_v, scale, pitch, yaw; public uint zone_id, seed; };
public struct SirenAnchorPred { public float4 flow_len, lay_curv_wid_c; };
public struct MeshVert { public float4 pos_u, nrm_v, col_mat; };
public struct GroomZoneParam { public float4 len_wid_arch_slot, tint_irid; };
public struct GroomFrameUniforms {
    public float4x4 view_proj, light_view_proj;
    public float4 camera_pos_exp, camera_fwd_time, light_dir_sun, light_col_amb, sky_right_aspect, sky_up_tanfov, wind_pilo_col, shade_cfg, lod_cfg;
    public uint4 counts; public float4 frustum_planes[4]; public GroomZoneParam zones[6];
};
public struct FeatherInstance { public float4 root_len, dir_wid, body_nrm_arch, tint_meta, sway_flex; };
public struct DrawIndirectArgs { public uint vertexCount, instanceCount, vertexStart, baseInstance; };

static uint gr_pcg(uint v) { uint s = v * 747796405u + 2891336453u; uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
static float gr_hash01(uint s) { return float(gr_pcg(s) & 0x00FFFFFFu) * (1.0f / 16777216.0f); }
static float3 safe_norm(float3 v, float3 fb) { float l2 = dot(v, v); return (l2 > 1e-10f) ? (v * rsqrt(l2)) : fb; }

static float gr_noise2(float2 p) {
    int2 i = int2(floor(p)); float2 f = smoothstep(float2(0.0f), float2(1.0f), frac(p));
    float a = gr_hash01(asuint(i.x) ^ gr_pcg(asuint(i.y))), b = gr_hash01(asuint(i.x + 1) ^ gr_pcg(asuint(i.y)));
    float c = gr_hash01(asuint(i.x) ^ gr_pcg(asuint(i.y + 1))), d = gr_hash01(asuint(i.x + 1) ^ gr_pcg(asuint(i.y + 1)));
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}
static float gr_sample_shadow_pcf(Texture2D<float> smap, SamplerState ssamp, float4 lclip, float bias) {
    float3 p = lclip.xyz / max(lclip.w, 1e-5f); float2 uv = float2(p.x * 0.5f + 0.5f, 0.5f - p.y * 0.5f);
    if (uv.x < 0.01f || uv.x > 0.99f || uv.y < 0.01f || uv.y > 0.99f || p.z <= 0.0f || p.z >= 1.0f) return 1.0f;
    float t = 1.6f / 2048.0f, z = p.z - bias;
    float vis = ((z <= smap.SampleLevel(ssamp, uv, 0.0f)) ? 1.0f : 0.0f) + ((z <= smap.SampleLevel(ssamp, uv + float2( t,  t), 0.0f)) ? 1.0f : 0.0f)
              + ((z <= smap.SampleLevel(ssamp, uv + float2(-t,  t), 0.0f)) ? 1.0f : 0.0f) + ((z <= smap.SampleLevel(ssamp, uv + float2( t, -t), 0.0f)) ? 1.0f : 0.0f)
              + ((z <= smap.SampleLevel(ssamp, uv + float2(-t, -t), 0.0f)) ? 1.0f : 0.0f);
    return vis * 0.2f;
}
static float3 gr_rotate_around_axis(float3 v, float3 axis, float ang) { float s, c; sincos(ang, s, c); return v * c + cross(axis, v) * s + axis * (dot(axis, v) * (1.0f - c)); }

// --- 1. Compute: Clear Indirect & SIREN-Driven Conformal Skin Sim + Fluid GPU Wind ---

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
    StructuredBuffer<RootAnchor> anchors, StructuredBuffer<SirenAnchorPred> siren_preds,
    RWStructuredBuffer<FeatherInstance> out_instances, RWStructuredBuffer<DrawIndirectArgs> io_args
) {
    uint species = u.counts.w;
    float cam_dist = length(u.camera_pos_exp.xyz - float3(0.0f, (species == 2u) ? 0.055f : 0.22f, 0.0f));
    uint active_lod = (u.lod_cfg.z >= 0.0f) ? uint(u.lod_cfg.z + 0.5f)
                    : ((cam_dist < u.lod_cfg.x) ? 0u : ((cam_dist < u.lod_cfg.y) ? 1u : 2u));
    if (active_lod >= 2u) return;
    uint count = (active_lod == 0u) ? u.counts.x : u.counts.y;
    if (tid.x >= count) return;
    uint aidx = (active_lod == 0u) ? tid.x : (u.counts.x + tid.x);
    RootAnchor a = anchors[aidx];
    SirenAnchorPred sp = siren_preds[aidx];

    MeshVert v0 = mesh_verts[tri_indices[a.tri_id * 3u + 0u]];
    MeshVert v1 = mesh_verts[tri_indices[a.tri_id * 3u + 1u]];
    MeshVert v2 = mesh_verts[tri_indices[a.tri_id * 3u + 2u]];
    float bw = max(0.0f, 1.0f - a.bary_u - a.bary_v);
    float3 root_p = v0.pos_u.xyz * bw + v1.pos_u.xyz * a.bary_u + v2.pos_u.xyz * a.bary_v;
    float3 body_n = safe_norm(v0.nrm_v.xyz * bw + v1.nrm_v.xyz * a.bary_u + v2.nrm_v.xyz * a.bary_v, float3(0.0f, 1.0f, 0.0f));

    for (int p = 0; p < 4; ++p)
        if (dot(u.frustum_planes[p].xyz, root_p) + u.frustum_planes[p].w < ((species == 2u) ? -0.05f : -0.10f)) return;
    if (dot(body_n, safe_norm(u.camera_pos_exp.xyz - root_p, float3(0.0f, 0.0f, 1.0f))) < ((species == 2u) ? -0.32f : -0.45f)) return;

    uint z7 = min(a.zone_id, 6u);
    int3 c_cell = int3(floor(root_p * ((species == 2u) ? 70.0f : 30.0f)));
    uint c_hash = gr_pcg(asuint(c_cell.x) ^ gr_pcg(asuint(c_cell.y) ^ gr_pcg(asuint(c_cell.z))));
    float clump_yaw = (gr_hash01(c_hash ^ 0xA341316Cu) - 0.5f) * (sp.lay_curv_wid_c.w * 0.45f);
    float clump_phase = gr_hash01(c_hash ^ 0xC8013EA4u) * 6.28318f;

    float3 tang_flow = safe_norm(sp.flow_len.xyz - body_n * dot(sp.flow_len.xyz, body_n),
                                 safe_norm(cross(body_n, float3(1.0f, 0.0f, 0.0f)), float3(0.0f, -1.0f, 0.0f)));
    tang_flow = safe_norm(gr_rotate_around_axis(tang_flow, body_n, a.yaw * 0.45f + clump_yaw), tang_flow);

    float3 spine;
    if (species == 2u) {
        float lift = clamp(sp.lay_curv_wid_c.x + u.wind_pilo_col.z * 0.22f, 0.30f, 1.15f);
        spine = safe_norm(tang_flow * 0.58f + body_n * lift, body_n);
    } else {
        float lift = clamp(sp.lay_curv_wid_c.x + u.wind_pilo_col.z * 0.04f, 0.032f, 0.092f);
        spine = normalize(tang_flow + body_n * lift + float3(0.0f, -u.lod_cfg.w * 0.07f, 0.0f));
        if (z7 == 4u && spine.y > -0.04f) spine = normalize(float3(spine.x, -0.04f, spine.z));
        float nd = dot(spine, body_n);
        if (nd < 0.028f)      spine = normalize(spine + body_n * (0.028f - nd));
        else if (nd > 0.092f) spine = normalize(spine - body_n * (nd - 0.092f));
    }

    float time = u.camera_fwd_time.w, rnd0 = gr_hash01(a.seed ^ 0x9E3779B9u), rnd1 = gr_hash01(a.seed ^ 0x85EBCA6Bu);
    float flex = (species == 2u) ? 0.85f
               : ((species == 1u) ? ((z7 == 0u || z7 == 5u) ? 0.55f : ((z7 == 3u || z7 == 6u) ? 0.48f : 0.24f))
               : ((z7 == 0u) ? 0.92f : ((z7 == 3u) ? 1.00f : ((z7 == 6u) ? 0.80f : ((z7 == 1u || z7 == 5u) ? 0.34f : 0.14f)))));
    float wave1 = sin(time * u.wind_pilo_col.y * 2.1f - root_p.z * 11.5f + root_p.y * 6.5f);
    float wave2 = sin(time * u.wind_pilo_col.y * 4.4f - root_p.z * 21.0f + clump_phase) * 0.42f;
    float gust_env = 0.65f + 0.35f * sin(time * 1.45f + root_p.y * 3.0f);
    float wind_mag = (0.45f + 0.55f * (wave1 + wave2) * 0.72f) * gust_env * u.wind_pilo_col.x * flex;
    float3 breeze_dir = normalize(float3(0.26f, -0.16f, -0.95f));
    float3 breeze_tan = breeze_dir - body_n * dot(breeze_dir, body_n);
    float3 side_axis = safe_norm(cross(body_n, spine), float3(1.0f, 0.0f, 0.0f));
    float3 tip_sway = (breeze_tan * wind_mag + side_axis * (wave2 * u.wind_pilo_col.x * flex * 0.55f)) * ((species == 2u) ? 0.015f : 0.036f);

    float f_len = sp.flow_len.w * a.scale, f_wid = sp.lay_curv_wid_c.z * a.scale * ((active_lod == 1u) ? 1.42f : 1.0f);
    float f_arch = sp.lay_curv_wid_c.y * lerp(0.88f, 1.12f, rnd1);
    float3 root_pushed = root_p + body_n * u.wind_pilo_col.w, tint = float3(1.0f);
    float atlas_slot = 2.0f;
    if (species == 2u) {
        atlas_slot = float(min(z7, 5u)); tint = lerp(float3(0.94f, 0.90f, 0.84f), float3(1.08f, 1.03f, 0.96f), rnd0);
    } else if (species == 1u) {
        if (z7 == 0u)      { atlas_slot = (root_p.y > 0.305f) ? 0.0f : 1.0f; tint = float3(1.02f, 0.92f, 0.84f); }
        else if (z7 == 1u) { atlas_slot = 2.0f; tint = float3(0.95f, 0.86f, 0.80f); }
        else if (z7 == 5u) { atlas_slot = (root_p.z < -0.02f) ? 5.0f : 2.0f; tint = float3(1.02f, 0.94f, 0.88f); }
        else if (z7 == 2u || z7 == 3u) { atlas_slot = 3.0f; tint = float3(1.00f, 0.90f, 0.82f); }
        else if (z7 == 4u) { atlas_slot = 4.0f; tint = float3(0.96f, 0.86f, 0.78f); }
        else               { atlas_slot = 3.0f; tint = float3(0.78f, 0.66f, 0.58f); }
        tint *= lerp(0.92f, 1.08f, rnd0);
    } else {
        if (z7 == 0u) { atlas_slot = (root_p.y > 0.358f) ? 0.0f : 1.0f; tint = (root_p.y > 0.358f) ? float3(0.95f, 0.85f, 0.78f) : float3(1.04f, 0.94f, 0.86f); }
        else if (z7 == 1u || z7 == 5u) { atlas_slot = 2.0f; tint = lerp(float3(0.88f, 0.86f, 0.86f), float3(1.55f, 1.12f, 0.82f), smoothstep(0.225f, 0.295f, root_p.y) * smoothstep(0.02f, 0.12f, root_p.z) * 0.65f); }
        else if (z7 == 2u || z7 == 3u) { atlas_slot = 3.0f; tint = float3(1.02f, 0.92f, 0.84f); }
        else if (z7 == 4u) {
            if (root_p.z > -0.088f && root_p.z < -0.015f && root_p.y < 0.268f) { atlas_slot = 5.0f; tint = float3(0.80f, 0.92f, 1.10f); }
            else { atlas_slot = 4.0f; tint = (root_p.y >= 0.258f || root_p.z >= -0.015f) ? float3(1.12f, 0.86f, 0.72f) : float3(0.95f, 0.76f, 0.64f); }
        } else { atlas_slot = 5.0f; tint = float3(0.85f, 0.90f, 0.92f); }
        tint *= lerp(0.88f, 1.12f, rnd0);
    }

    float max_elev = (species == 2u) ? 0.018f : ((species == 1u) ? 0.0036f : ((z7 == 0u || z7 == 3u) ? 0.0048f : 0.0032f));
    uint slot = 0u;
    InterlockedAdd(io_args[active_lod].instanceCount, 1u, slot);
    if (slot >= u.counts.z) { InterlockedMin(io_args[active_lod].instanceCount, u.counts.z); return; }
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

    float3 side_v = safe_norm(cross(bn, spine), safe_norm(cross(float3(0.0f, 1.0f, 0.0f), spine), float3(1.0f, 0.0f, 0.0f)));
    float3 lift_n = safe_norm(cross(spine, side_v), bn);
    if (dot(lift_n, bn) < 0.0f) { lift_n = -lift_n; side_v = -side_v; }

    bool is_down = (max_elev > 0.010f);
    float mid_lift = is_down ? (len_m * arch * 0.28f) : min(len_m * arch * 0.14f, 0.0032f);
    float3 p0 = float3(0.0f);
    float3 p1 = spine * (len_m * 0.50f) + lift_n * mid_lift;
    float3 p2 = spine * len_m - lift_n * (len_m * arch * (is_down ? 0.03f : 0.08f)) + float3(0.0f, -len_m * arch * (is_down ? 0.04f : 0.10f), 0.0f);
    float omv = 1.0f - v;
    float3 center_loc = (omv * omv) * p0 + (2.0f * omv * v) * p1 + (v * v) * p2 + f.sway_flex.xyz * (v * v);

    float elev = dot(center_loc, bn);
    if (elev > max_elev) center_loc -= bn * (elev - max_elev);

    float3 t_sp = safe_norm(2.0f * omv * (p1 - p0) + 2.0f * v * (p2 - p1) + f.sway_flex.xyz * (2.0f * v), spine);
    float3 n_vane = safe_norm(cross(t_sp, side_v), bn);
    if (dot(n_vane, bn) < 0.0f) n_vane = -n_vane;

    out_wp = root + center_loc + side_v * (side * wid_m * 0.5f) - n_vane * (wid_m * 0.10f * sin(v * GR_PI));
    out_n_geom = safe_norm(n_vane + side_v * (side * 0.16f), n_vane);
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
    float tdh = clamp(dot(safe_norm(T_barb, float3(0.0f, 1.0f, 0.0f)), safe_norm(H, float3(0.0f, 1.0f, 0.0f))), -1.0f, 1.0f);
    return pow(max(sqrt(saturate(1.0f - tdh * tdh)), 1e-4f), lerp(48.0f, 6.0f, rgh * rgh));
}

[shader("fragment")]
public float4 fs_groom_feather(
    FeatherVSOut inp, ConstantBuffer<GroomFrameUniforms> u,
    Texture2D<float4> atlas_alb, Texture2D<float4> atlas_nrm, Texture2D<float> shd_tex,
    SamplerState lin_samp, SamplerState shd_samp
) : SV_Target0 {
    uint species = u.counts.w;
    uint slot = min(uint(inp.uv_meta.z + 0.5f), 5u);
    float2 local_uv = saturate(inp.uv_meta.xy);
    float2 auv = float2((float(slot % 3u) + local_uv.x) / 3.0f, (float(slot / 3u) + (1.0f - local_uv.y)) / 2.0f);

    float4 s_alb = atlas_alb.Sample(lin_samp, auv);
    float acut = (species == 2u) ? 0.22f : 0.20f;
    if (s_alb.a < acut) discard;
    float4 s_nrm = atlas_nrm.Sample(lin_samp, auv);
    float var_lo = (slot == 2u && species == 0u) ? 0.94f : 0.90f, var_hi = (slot == 2u && species == 0u) ? 1.06f : 1.10f;
    float3 alb = float3(lod_srgb_to_linear_h(half3(s_alb.rgb))) * inp.tint_lin * lerp(var_lo, var_hi, inp.uv_meta.w);

    float3 V = safe_norm(u.camera_pos_exp.xyz - inp.world_pos, float3(0, 0, 1)), L = safe_norm(u.light_dir_sun.xyz, float3(0, 1, 0)), H = safe_norm(V + L, float3(0, 1, 0));
    float2 nxy = s_nrm.rg * 2.0f - 1.0f;
    float3 n_ts = safe_norm(float3(nxy.x * 0.60f, nxy.y * 0.60f, sqrt(saturate(1.0f - dot(nxy, nxy)))), float3(0, 0, 1));
    float3 T = safe_norm(inp.tang_spine, float3(0, -1, 0)), B = safe_norm(inp.bitang_sid, float3(1, 0, 0)), Ng = safe_norm(inp.geom_nrm, float3(0, 1, 0));
    if (dot(Ng, V) < 0.0f) Ng = -Ng;
    float3 N_detail = safe_norm(B * n_ts.x + T * n_ts.y + Ng * n_ts.z, Ng);
    float3 N = safe_norm(lerp(N_detail, safe_norm(inp.body_nrm, Ng), (species == 2u) ? 0.88f : clamp(u.shade_cfg.x, 0.72f, 0.86f)), Ng);

    float rgh = clamp(s_nrm.b, 0.24f, 0.88f), sss_m = s_nrm.a;
    float ao_base = (species == 2u) ? 0.80f : ((slot == 0u || slot == 1u) ? 0.66f : ((slot == 2u) ? 0.62f : u.shade_cfg.y));
    float root_ao = lerp(ao_base, 1.0f, smoothstep(0.0f, 0.58f, local_uv.y));
    float shd = lerp((species == 2u) ? 0.74f : 0.38f, 1.0f, gr_sample_shadow_pcf(shd_tex, shd_samp, inp.light_clip, (species == 2u) ? 0.0085f : 0.0055f));
    float NdotL = saturate(dot(N, L) * ((species == 2u) ? 0.64f : 0.84f) + ((species == 2u) ? 0.36f : 0.16f));
    float NdotV = max(dot(N, V), 0.06f), d_vis = saturate(dot(N, L) + 0.12f);

    float3 T_barb = normalize(T * 0.84f + B * ((local_uv.x >= 0.5f ? 1.0f : -1.0f) * 0.54f));
    float kk = gr_kajiya_kay(T_barb, H, rgh) * u.shade_cfg.w;
    float3 spec_tint = (species == 2u) ? float3(0.32f, 0.25f, 0.12f)
                     : ((species == 1u) ? float3(0.46f, 0.22f, 0.07f)
                     : ((slot == 1u || slot == 3u) ? float3(0.84f, 0.38f, 0.07f)
                     : ((slot == 5u) ? float3(0.02f, 0.11f, 0.16f) : float3(0.16f, 0.11f, 0.08f))));
    float3 spec = spec_tint * (kk * ((species == 2u) ? 0.09f : ((slot == 1u || slot == 3u) ? 0.28f : 0.18f)) * d_vis);

    if (species == 0u && slot == 5u) {
        float fres = pow(1.0f - NdotV, 2.2f);
        float3 irid_c = lerp(float3(0.008f, 0.036f, 0.072f), float3(0.006f, 0.055f, 0.042f), smoothstep(0.2f, 0.85f, NdotV));
        spec += irid_c * ((0.18f + 0.82f * kk) * (0.45f + 0.55f * fres) * 0.24f * d_vis);
    }

    float backlit = pow(saturate(dot(V, -(L + N * 0.22f))), (species == 2u) ? 2.4f : 3.2f);
    float rim_sss = pow(1.0f - NdotV, (species == 2u) ? 2.0f : 2.6f) * pow(saturate(dot(L, -V) * 0.5f + 0.5f), (species == 2u) ? 1.2f : 2.0f);
    float3 sss_tint = (species == 2u) ? float3(1.00f, 0.84f, 0.36f)
                    : ((species == 1u) ? float3(0.80f, 0.30f, 0.05f)
                    : ((slot == 1u || slot == 3u || slot == 0u) ? float3(0.95f, 0.30f, 0.02f)
                    : ((slot == 4u) ? float3(0.50f, 0.14f, 0.02f) : float3(0.14f, 0.08f, 0.04f))));
    float3 sss = sss_tint * (sss_m * u.shade_cfg.z * (backlit * 1.75f + rim_sss * ((species == 2u) ? 1.05f : 0.32f)));

    float3 sun_rad = u.light_col_amb.rgb * (u.light_dir_sun.w * shd);
    float3 direct = (alb * (NdotL * LOD_INV_PI) + spec + sss) * sun_rad * root_ao;
    float3 env_d = lerp(float3(0.22f, 0.16f, 0.10f), float3(0.26f, 0.34f, 0.44f), saturate(N.y * 0.5f + 0.5f));
    float3 env_s = float3(lod_sky_eval_h(half3(reflect(-V, N)), half3(L))) * (0.018f * (1.0f - rgh * 0.7f));
    float3 rad = direct + (alb * env_d + env_s) * (u.light_col_amb.w * root_ao);
    return float4(float3(lod_agx_h(half3(rad) * half(u.camera_pos_exp.w))), saturate((s_alb.a - acut) / (0.85f - acut)));
}

// --- 3. Photorealistic Undercoat / Dense Obsidian-Black Tail / Dusty Cream Legs / Living Eye ---

public struct UndercoatVSOut {
    public float4 clip_pos : SV_Position;
    public float3 world_pos : TEXCOORD0, normal_w : TEXCOORD1; public float3 uv_ao : TEXCOORD2; public float4 light_clip : TEXCOORD3;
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
                         float3(v.pos_u.w, v.nrm_v.w, v.col_mat.r), mul(u.light_view_proj, float4(v.pos_u.xyz, 1.0f)) };
    return o;
}

[shader("fragment")]
public float4 fs_undercoat(
    UndercoatVSOut inp, ConstantBuffer<GroomFrameUniforms> u,
    Texture2D<float4> alb_tex, Texture2D<float4> nrm_tex, Texture2D<float4> orm_tex, Texture2D<float> shd_tex,
    SamplerState lin_samp, SamplerState shd_samp, uniform uint mat_id
) : SV_Target0 {
    uint species = u.counts.w;
    float2 uv = inp.uv_ao.xy;
    float layer_ao = inp.uv_ao.z;
    float3 alb = float3(lod_srgb_to_linear_h(half3(alb_tex.Sample(lin_samp, uv).rgb)));
    float4 orm = orm_tex.Sample(lin_samp, uv);
    float ao = max(orm.r, 0.28f), rgh = clamp(orm.g, 0.10f, 0.94f);
    float3 N = normalize(inp.normal_w);

    if (species == 2u) {
        if (mat_id == 0u) {
            if (uv.x < 0.50f) { alb = lerp(float3(0.46f, 0.29f, 0.095f), float3(0.72f, 0.54f, 0.22f), saturate(uv.y)); ao = lerp(0.84f, 1.0f, layer_ao); rgh = 0.86f; }
            else if (uv.x < 0.75f) { alb = lerp(float3(0.68f, 0.38f, 0.28f), float3(0.82f, 0.58f, 0.44f), saturate(uv.y)); ao = 0.96f; rgh = lerp(0.40f, 0.26f, saturate(uv.y)); }
            else { float sc = 0.5f + 0.5f * sin(inp.world_pos.y * 920.0f); alb = float3(0.66f, 0.38f, 0.28f) * lerp(0.94f, 1.04f, smoothstep(0.15f, 0.45f, sc)); N = normalize(N + float3(0.0f, cos(inp.world_pos.y * 920.0f) * 0.07f, 0.0f)); ao = 0.94f; rgh = 0.54f; }
        } else if (mat_id == 2u) { alb = float3(0.003f, 0.0025f, 0.0025f); ao = 1.0f; rgh = 0.020f; }
    } else if (mat_id == 0u) {
        if (uv.x >= 0.595f && uv.y >= 0.48f && uv.y <= 0.77f) {
            float lum = dot(alb, float3(0.299f, 0.587f, 0.114f));
            float scute_ph = inp.world_pos.y * 460.0f + sin(atan2(inp.world_pos.x, inp.world_pos.z) * 4.0f) * 0.55f;
            float scute_grv = smoothstep(0.08f, 0.32f, 0.5f + 0.5f * sin(scute_ph));
            float dust = saturate(1.0f - inp.world_pos.y / 0.085f);
            float3 straw = float3(0.56f, 0.38f, 0.18f) * lerp(0.68f, 1.24f, saturate(lum * 2.1f));
            alb = lerp(straw * lerp(0.76f, 1.06f, scute_grv), float3(0.28f, 0.20f, 0.11f), dust * 0.32f + (1.0f - scute_grv) * 0.22f);
            N = normalize(N + float3(0.0f, cos(scute_ph) * 0.28f, 0.0f));
            ao *= lerp(0.74f, 1.0f, scute_grv); rgh = lerp(0.84f, 0.64f, scute_grv);
        } else if (uv.x >= 0.595f && uv.x < 0.795f && uv.y > 0.77f) {
            alb *= float3(0.88f, 0.46f, 0.42f); rgh = clamp(rgh, 0.36f, 0.58f);
        } else if (uv.x >= 0.795f && uv.y > 0.77f && inp.world_pos.y > ((species == 1u) ? 0.25f : 0.30f)) {
            float tip_t = smoothstep(0.140f, 0.185f, inp.world_pos.z);
            alb = lerp(float3(0.18f, 0.11f, 0.06f), float3(0.54f, 0.40f, 0.22f), tip_t); rgh = lerp(0.46f, 0.32f, tip_t);
        } else if (uv.x < 0.595f && inp.world_pos.y > ((species == 1u) ? 0.315f : 0.340f) && inp.world_pos.z > 0.095f) {
            float pore = gr_noise2(inp.world_pos.zy * 260.0f) * 0.55f + gr_noise2(inp.world_pos.zy * 520.0f) * 0.45f;
            float3 face_skin = float3(0.28f, 0.048f, 0.036f) * lerp(0.78f, 1.22f, pore);
            float face_w = smoothstep(0.095f, 0.125f, inp.world_pos.z) * smoothstep((species == 1u) ? 0.315f : 0.340f, (species == 1u) ? 0.342f : 0.372f, inp.world_pos.y);
            alb = lerp(alb, face_skin, face_w * 0.88f); rgh = lerp(rgh, 0.50f, face_w);
        } else if (species == 1u && uv.x < 0.595f) {
            alb = lerp(float3(0.055f, 0.016f, 0.004f), float3(0.105f, 0.036f, 0.010f), smoothstep(-0.08f, 0.08f, -inp.world_pos.z));
            rgh = 0.68f;
        } else if (uv.x < 0.595f && inp.world_pos.y < 0.285f && inp.world_pos.z > -0.09f) {
            alb = min(alb * 0.20f, float3(0.0075f, 0.0070f, 0.0068f));
        }
    } else if (mat_id == 1u) {
        float edge_sep = smoothstep(0.0f, 0.16f, min(uv.x, 1.0f - uv.x));
        float barb_f = 0.78f + 0.22f * sin(uv.y * 190.0f - abs(uv.x - 0.5f) * 110.0f);
        float rach = 1.0f - smoothstep(0.0f, 0.055f, abs(uv.x - 0.5f));
        if (species == 1u) {
            float dark_tip = smoothstep(0.55f, 0.92f, uv.y) * smoothstep(0.12f, 0.42f, min(uv.x, 1.0f - uv.x)) * (1.0f - smoothstep(0.75f, 0.92f, layer_ao));
            float3 hen_t = lerp(float3(0.105f, 0.030f, 0.007f), float3(0.018f, 0.014f, 0.012f), dark_tip);
            alb = (hen_t * barb_f + float3(0.032f, 0.012f, 0.004f) * rach) * lerp(0.58f, 1.0f, edge_sep);
            rgh = lerp(0.52f, 0.38f, rach);
        } else {
            alb = (float3(0.0045f, 0.0075f, 0.0080f) * barb_f + float3(0.005f, 0.006f, 0.006f) * rach) * lerp(0.45f, 1.0f, edge_sep);
            rgh = lerp(0.30f, 0.22f, rach);
        }
        ao = layer_ao * lerp(0.42f, 1.0f, smoothstep(0.0f, 0.45f, uv.y)) * lerp(0.65f, 1.0f, edge_sep);
    } else if (mat_id == 2u) {
        float lid_sh = smoothstep(0.82f, 0.42f, uv.y);
        alb *= float3(0.68f, 0.36f, 0.16f) * lerp(0.48f, 1.0f, lid_sh);
    }

    if (species != 2u && mat_id != 1u) {
        float3 n_map = nrm_tex.Sample(lin_samp, uv).xyz * 2.0f - 1.0f;
        float3 dpx = ddx(inp.world_pos), dpy = ddy(inp.world_pos);
        float2 dux = ddx(uv), duy = ddy(uv);
        float3 T = safe_norm(dpx * duy.y - dpy * dux.y, float3(1.0f, 0.0f, 0.0f));
        float3 B = safe_norm(cross(N, T), float3(0.0f, 0.0f, 1.0f));
        float n_str = (mat_id == 0u && uv.x >= 0.595f && uv.y >= 0.48f && uv.y <= 0.77f) ? 0.92f : 0.55f;
        N = safe_norm(T * (n_map.x * n_str) + B * (n_map.y * n_str) + N * max(n_map.z, 0.25f), N);
    }

    float3 V = safe_norm(u.camera_pos_exp.xyz - inp.world_pos, float3(0, 0, 1)), L = safe_norm(u.light_dir_sun.xyz, float3(0, 1, 0)), H = safe_norm(V + L, float3(0, 1, 0));
    float NdotL = saturate(dot(N, L)), NdotV = max(dot(N, V), 0.05f);
    float shd = lerp(0.30f, 1.0f, gr_sample_shadow_pcf(shd_tex, shd_samp, inp.light_clip, 0.0024f));

    half3 spec = lod_ggx_specular_h(half(saturate(dot(N, H))), half(NdotV), half(NdotL), half(saturate(dot(V, H))), half(rgh), half3(0.04h));
    if (mat_id == 1u && species == 0u) {
        float3 T_bl = safe_norm(ddx(inp.world_pos) * ddy(uv).y - ddy(inp.world_pos) * ddx(uv).y, float3(0.0f, 0.0f, -1.0f));
        float kk_t = gr_kajiya_kay(T_bl, H, 0.36f);
        float fres = pow(1.0f - NdotV, 2.2f);
        float barb_hl = 0.72f + 0.28f * sin(uv.y * 190.0f - abs(uv.x - 0.5f) * 110.0f);
        float3 irid = lerp(float3(0.012f, 0.082f, 0.105f), float3(0.016f, 0.128f, 0.062f), smoothstep(0.12f, 0.88f, NdotV));
        spec = half3(irid * (0.34f * fres + 1.15f * kk_t) * barb_hl * (0.26f + 0.74f * NdotL) * (0.45f + 0.55f * layer_ao));
    } else if (mat_id == 2u) {
        spec = lod_ggx_specular_h(half(saturate(dot(N, H))), half(NdotV), half(NdotL), half(saturate(dot(V, H))), (species == 2u) ? 0.025h : 0.04h, half3(0.06h)) * ((species == 2u) ? 2.4h : 1.6h);
    }

    float3 comb_sss = float3(0.0f);
    if (mat_id == 0u && uv.x >= 0.595f && uv.x < 0.795f && uv.y > 0.77f) {
        float bl = pow(saturate(dot(V, -(L + N * 0.2f))), 3.0f);
        comb_sss = float3(0.85f, 0.08f, 0.04f) * (bl * 0.90f);
    }

    float3 direct = (alb * (NdotL * LOD_INV_PI) + float3(spec) * max(NdotL, 0.14f) + comb_sss) * u.light_col_amb.rgb * (u.light_dir_sun.w * shd * (mat_id == 1u ? ao : 1.0f));
    float3 env_d = lerp(float3(0.22f, 0.16f, 0.10f), float3(0.26f, 0.34f, 0.44f), saturate(N.y * 0.5f + 0.5f));
    float3 env_s = float3(lod_sky_eval_h(half3(reflect(-V, N)), half3(L))) * (mat_id == 2u ? 0.05f : (mat_id == 1u ? 0.045f : 0.02f * (1.0f - rgh)));
    return float4(float3(lod_agx_h(half3(direct + (alb * env_d + env_s) * (u.light_col_amb.w * ao)) * half(u.camera_pos_exp.w))), 1.0f);
}

// --- 4. Warm Golden-Hour Farm Backdrop & Earthen Ground ---

public struct SkyVSOut { public float4 clip_pos : SV_Position; public float2 ndc : TEXCOORD0; };

[shader("vertex")] public SkyVSOut vs_sky(uint vid : SV_VertexID) { float2 pos = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f); SkyVSOut o = { float4(pos, 1.0f, 1.0f), pos }; return o; }
[shader("fragment")]
public float4 fs_sky(SkyVSOut inp, ConstantBuffer<GroomFrameUniforms> u) : SV_Target0 {
    float3 d = normalize(u.camera_fwd_time.xyz + u.sky_right_aspect.xyz * (inp.ndc.x * u.sky_right_aspect.w * u.sky_up_tanfov.w) + u.sky_up_tanfov.xyz * (inp.ndc.y * u.sky_up_tanfov.w));
    half3 sky = lod_sky_eval_h(half3(d), half3(normalize(u.light_dir_sun.xyz))) * 0.58h;
    float hz = exp(-max(d.y, 0.0f) * 5.2f);
    float3 pasture = lerp(float3(0.24f, 0.22f, 0.14f), float3(0.42f, 0.36f, 0.22f), gr_noise2(float2(atan2(d.z, d.x) * 4.5f, d.y * 8.0f)));
    return float4(float3(lod_agx_h(half3(lerp(float3(sky), pasture, saturate(hz * 0.88f))) * half(u.camera_pos_exp.w))), 1.0f);
}
public struct GroundVSOut { public float4 clip_pos : SV_Position; public float3 world_pos : TEXCOORD0; public float4 light_clip : TEXCOORD1; };
[shader("vertex")] public GroundVSOut vs_ground(uint vid : SV_VertexID, ConstantBuffer<GroomFrameUniforms> u) {
    static const float2 kQ[6] = { float2(-1,-1), float2(1,-1), float2(-1,1), float2(1,-1), float2(1,1), float2(-1,1) };
    float3 wp = float3(kQ[vid].x * 5.5f, 0.0f, kQ[vid].y * 5.5f);
    GroundVSOut o = { mul(u.view_proj, float4(wp, 1.0f)), wp, mul(u.light_view_proj, float4(wp, 1.0f)) }; return o;
}
[shader("fragment")]
public float4 fs_ground(GroundVSOut inp, ConstantBuffer<GroomFrameUniforms> u, Texture2D<float> shd_tex, SamplerState shd_samp) : SV_Target0 {
    float2 xz = inp.world_pos.xz;
    float fade = 1.0f - smoothstep(1.1f, 4.6f, length(xz));
    float fbm = gr_noise2(xz * 3.5f) * 0.45f + gr_noise2(xz * 15.0f + float2(4.2f, -1.7f)) * 0.35f + gr_noise2(xz * 55.0f - float2(2.3f, 8.1f)) * 0.20f;
    float grass_m = smoothstep(0.58f, 0.78f, gr_noise2(xz * 2.4f + float2(1.7f, -3.1f))) * smoothstep(0.22f, 0.45f, length(xz));
    float3 soil = lerp(lerp(float3(0.14f, 0.105f, 0.072f), float3(0.30f, 0.23f, 0.155f), fbm), float3(0.15f, 0.18f, 0.08f), grass_m * 0.55f);
    float shd = lerp(0.24f, 1.0f, gr_sample_shadow_pcf(shd_tex, shd_samp, inp.light_clip, 0.0018f));
    float3 rad = soil * (max(normalize(u.light_dir_sun.xyz).y, 0.08f) * LOD_INV_PI * u.light_col_amb.rgb * u.light_dir_sun.w * shd + float3(0.24f, 0.26f, 0.30f) * u.light_col_amb.w);
    return float4(float3(lod_agx_h(half3(lerp(float3(0.34f, 0.30f, 0.20f) * u.light_dir_sun.w * 0.11f, rad, fade)) * half(u.camera_pos_exp.w))), 1.0f);
}
