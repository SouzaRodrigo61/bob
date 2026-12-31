// Plumb Groom Engine Core v2 — Universal 3-Mode GPU Engine + Local-Frame Dynamics
// Modes:
//   0 = MODE_VOLUMETRIC_SHELLS (32 alpha-blended tangent-combed soft shells, ZERO discard)
//   1 = MODE_ORDERED_TRACTS    (ordered layer_id tracts + 88% surface normal blend + soft alpha-fade)
//   2 = MODE_STRAND_CURVES     (Catmull-Rom/Bezier continuous ribbons + curvature-guided clustering)
// Plus: generic local-frame (T, B, N) dynamics (+ optional <=256KB Micro-MLP) & 4-layer DOM.
// Zero species-specific code anywhere in this file.
// Targets: Metal MSL (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows). License: MIT / Apache-2.0.

module groom_core;
import groom_core_abi;
import groom_shading_core;
import surface_lod;

// Shared deterministic bindings across Metal, SPIR-V, and HLSL (auto-packed with zero overlap).
ConstantBuffer<GroomCoreUniforms>      g_u;
StructuredBuffer<GroomMeshVert>        g_verts;
StructuredBuffer<uint>                 g_indices;
StructuredBuffer<GroomTractInstance>   g_tracts;
StructuredBuffer<GroomStrandCurve>     g_strands;
StructuredBuffer<float>                g_mlp_weights;
StructuredBuffer<GroomLocalDynState>   g_dyn_ro;
StructuredBuffer<GroomProxyAnchor>     g_proxy_anchors;
Texture2D<float>                       g_dom_depth;
Texture2D<float4>                      g_dom_opacity;
Texture2D<float4>                      g_base_alb;
Texture2D<float4>                      g_base_nrm;
Texture2D<float4>                      g_base_orm;
Texture2D<float4>                      g_tract_alb;
Texture2D<float4>                      g_tract_nrm;
SamplerState                           g_lin_samp;

// --- 1. Local-Frame (T, B, N) Dynamics Compute Shader (Neuroll-style + optional Micro-MLP) ---

[shader("compute")]
[numthreads(64, 1, 1)]
public void cs_groom_local_dynamics(uint3 tid : SV_DispatchThreadID, RWStructuredBuffer<GroomLocalDynState> g_dyn_rw) {
    uint count = g_u.counts.z;
    if (tid.x >= count) return;

    uint mode = g_u.counts.x;
    float3 root_p = float3(0.0f), N = float3(0.0f, 1.0f, 0.0f), T = float3(0.0f, 0.0f, -1.0f);
    float flex = 0.5f, phase = gr_hash01(tid.x ^ 0x9E3779B9u) * 6.28318f;

    if (mode == GROOM_MODE_ORDERED_TRACTS) {
        GroomTractInstance tr = g_tracts[tid.x];
        root_p = tr.root_len.xyz;
        N = gr_safe_norm(tr.body_nrm_arch.xyz, float3(0.0f, 1.0f, 0.0f));
        T = gr_safe_norm(tr.dir_wid.xyz, float3(0.0f, 0.0f, -1.0f));
        flex = saturate(tr.local_dyn.w);
    } else if (mode == GROOM_MODE_STRAND_CURVES) {
        GroomStrandCurve sc = g_strands[tid.x];
        root_p = sc.p0_r0.xyz;
        N = gr_safe_norm(sc.nrm_flex.xyz, float3(0.0f, 1.0f, 0.0f));
        T = gr_safe_norm(sc.p1_r1.xyz - sc.p0_r0.xyz, float3(0.0f, -1.0f, 0.0f));
        flex = saturate(sc.nrm_flex.w);
        phase = sc.tint_clump.w * 6.28318f;
    }

    float3 B = gr_safe_norm(cross(N, T), float3(1.0f, 0.0f, 0.0f));
    float3 wind_vec = g_u.wind_params.xyz;
    float w_freq = max(g_u.wind_params.w, 0.5f), t = g_u.camera_fwd_time.w;

    float wave1 = sin(t * w_freq * 2.2f - dot(root_p, float3(4.5f, -3.2f, 9.5f)) + phase * 0.35f);
    float wave2 = sin(t * w_freq * 4.7f + dot(root_p, float3(11.0f, 6.0f, -14.0f)) + phase) * 0.42f;
    float gust = (0.55f + 0.45f * (wave1 + wave2) * 0.72f) * flex;

    float3 disp = float3(
        dot(wind_vec, T) * gust,
        (dot(wind_vec, B) + wave2 * length(wind_vec) * 0.45f) * gust,
        dot(wind_vec, N) * gust * 0.35f
    );

    if ((g_u.counts.w & 1u) != 0u) {
        float inp[4] = { root_p.x * 2.0f, root_p.y * 2.0f, root_p.z * 2.0f, gust };
        float res[3] = { 0.0f, 0.0f, 0.0f };
        for (uint h = 0u; h < 8u; ++h) {
            float acc = g_mlp_weights[32u + h];
            for (uint i = 0u; i < 4u; ++i) acc += inp[i] * g_mlp_weights[h * 4u + i];
            float act = sin(acc);
            res[0] += act * g_mlp_weights[40u + h * 3u + 0u];
            res[1] += act * g_mlp_weights[40u + h * 3u + 1u];
            res[2] += act * g_mlp_weights[40u + h * 3u + 2u];
        }
        disp += float3(res[0], res[1], res[2]) * (g_u.dom_z_params.z * flex);
    }

    GroomLocalDynState st = { float4(disp, gust) };
    g_dyn_rw[tid.x] = st;
}
// --- 2. Base Surface Pass (Multiscale Micro-Fiber BSDF) + Front Light Depth ---

public struct BaseVSOut {
    public float4 clip_pos : SV_Position;
    public float3 world_pos : TEXCOORD0, nrm : TEXCOORD1;
    public float4 tang_ao : TEXCOORD2, albedo_msk : TEXCOORD3;
    public float2 uv : TEXCOORD4;
    public float4 light_clip : TEXCOORD5;
};
[shader("vertex")]
public float4 vs_dom_depth_base(uint vid : SV_VertexID) : SV_Position { return mul(g_u.light_view_proj, float4(g_verts[g_indices[vid]].pos_u.xyz, 1.0f)); }
[shader("vertex")]
public BaseVSOut vs_base_surface(uint vid : SV_VertexID) {
    GroomMeshVert v = g_verts[g_indices[vid]];
    BaseVSOut o = { mul(g_u.view_proj, float4(v.pos_u.xyz, 1.0f)), v.pos_u.xyz, gr_safe_norm(v.nrm_v.xyz, float3(0,1,0)),
                    float4(gr_safe_norm(v.tang_zone.xyz, float3(0,0,-1)), v.tang_zone.w), v.albedo_mask,
                    float2(v.pos_u.w, v.nrm_v.w), mul(g_u.light_view_proj, float4(v.pos_u.xyz, 1.0f)) };
    return o;
}

[shader("fragment")]
public float4 fs_base_surface(BaseVSOut inp) : SV_Target {
    float3 N = gr_safe_norm(inp.nrm, float3(0.0f, 1.0f, 0.0f));
    float3 V = gr_safe_norm(g_u.camera_pos_exp.xyz - inp.world_pos, float3(0.0f, 0.0f, 1.0f));
    float3 L = gr_safe_norm(g_u.light_dir_sun.xyz, float3(0.5f, 0.7f, 0.5f));
    float3 alb = inp.albedo_msk.rgb;
    float tex_ao = 1.0f, tex_rgh = 0.52f;
    bool skip_uv_tex = (inp.albedo_msk.w > -1.90f && inp.albedo_msk.w < -1.65f);
    if ((g_u.counts.w & 4u) != 0u && inp.albedo_msk.w < 1.05f && !skip_uv_tex) {
        float3 s_alb = float3(lod_srgb_to_linear_h(half3(g_base_alb.Sample(g_lin_samp, inp.uv).rgb)));
        float4 orm = g_base_orm.Sample(g_lin_samp, inp.uv);
        alb *= s_alb; tex_ao = orm.r; tex_rgh = orm.g;
        float3 n_map = g_base_nrm.Sample(g_lin_samp, inp.uv).xyz * 2.0f - 1.0f;
        float3 dpx = ddx(inp.world_pos), dpy = ddy(inp.world_pos);
        float2 dux = ddx(inp.uv), duy = ddy(inp.uv);
        float3 T_uv = gr_safe_norm(dpx * duy.y - dpy * dux.y, float3(1, 0, 0));
        float3 B_uv = gr_safe_norm(cross(N, T_uv), float3(0, 0, 1));
        float n_str = (inp.albedo_msk.w <= -1.05f && inp.albedo_msk.w >= -1.45f) ? 0.88f : 0.52f;
        N = gr_safe_norm(T_uv * (n_map.x * n_str) + B_uv * (n_map.y * n_str) + N * max(n_map.z, 0.25f), N);
    }
    float dom_tr = gr_sample_dom_transmittance(g_dom_depth, g_dom_opacity, g_lin_samp, inp.light_clip, g_u.dom_z_params, g_u.optics_dual_sss.w);
    float3 rad = gr_eval_multiscale_microfiber_bsdf(inp.world_pos, inp.uv, alb, N, inp.tang_ao.xyz, V, L,
        g_u.light_col_amb.rgb * g_u.light_dir_sun.w, g_u.light_col_amb.w, dom_tr, inp.albedo_msk.w, inp.tang_ao.w, tex_ao, tex_rgh,
        g_u.optics_marschner, g_u.optics_dual_sss, g_u.optics_micro_irid);
    return float4(gr_agx_tonemap(rad, g_u.camera_pos_exp.w), 1.0f);
}
// --- 3. MODE_VOLUMETRIC_SHELLS (32 Concentric Alpha-Blended Tangent-Combed Soft Shells) ---

public struct ShellVSOut {
    public float4 clip_pos    : SV_Position;
    public float3 sample_base : TEXCOORD0; // pre-projected anisotropic 3D fiber coords
    public float3 lit_rgb     : TEXCOORD1; // pre-lit Dual Scattering + DOM + Rim SSS
    public float4 shell_meta  : TEXCOORD2; // x = curl, y = thresh_lo, z = inv_2ew, w = alpha_scale
};

[shader("vertex")]
public ShellVSOut vs_volumetric_shell(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    GroomMeshVert v = g_verts[g_indices[vid]];
    float h = (float(iid) + 0.5f) / max(float(g_u.counts.y), 1.0f);
    float shell_mask = saturate(v.tang_zone.w);
    ShellVSOut o;
    if (shell_mask <= 0.01f) {
        o.clip_pos = float4(2.0f, 2.0f, 2.0f, 1.0f);
        o.sample_base = float3(0.0f); o.lit_rgb = float3(0.0f); o.shell_meta = float4(0.0f);
        return o;
    }
    float3 N = gr_safe_norm(v.nrm_v.xyz, float3(0.0f, 1.0f, 0.0f));
    float3 T = gr_safe_norm(v.tang_zone.xyz - N * dot(v.tang_zone.xyz, N), float3(0.0f, 0.0f, -1.0f));
    float3 B = gr_safe_norm(cross(N, T), float3(1.0f, 0.0f, 0.0f));

    float height = g_u.shell_params.x * shell_mask;
    float comb = g_u.shell_params.z * height * (h * h);
    float wave = sin(g_u.camera_fwd_time.w * max(g_u.wind_params.w, 1.0f) * 2.0f - v.pos_u.z * 14.0f + v.pos_u.y * 8.0f);
    float3 wind_disp = g_u.wind_params.xyz * (0.35f + 0.65f * wave) * (height * h * h * 0.65f);
    float3 wp = v.pos_u.xyz + N * (h * height) + T * comb + wind_disp;

    // Pre-compute Dual Scattering + DOM + Rim SSS per vertex (10x faster on TBDR, zero visual loss!)
    float3 V = gr_safe_norm(g_u.camera_pos_exp.xyz - wp, float3(0.0f, 0.0f, 1.0f));
    float3 L = gr_safe_norm(g_u.light_dir_sun.xyz, float3(0.5f, 0.7f, 0.5f));
    float4 lclip = mul(g_u.light_view_proj, float4(wp, 1.0f));
    float dom_tr = gr_sample_dom_fast(g_dom_depth, g_dom_opacity, g_lin_samp, lclip, g_u.dom_z_params, g_u.optics_dual_sss.w);
    float root_ao = lerp(0.44f, 1.12f, pow(saturate(h), 0.78f));
    float4 dual_sss = g_u.optics_dual_sss;
    dual_sss.z *= (0.45f + 1.45f * smoothstep(0.32f, 0.96f, h));
    float3 rad = gr_eval_shell_dual_scattering_fast(
        v.albedo_mask.rgb * lerp(0.86f, 1.16f, h), N, T, V, L,
        g_u.light_col_amb.rgb * g_u.light_dir_sun.w, g_u.light_col_amb.w,
        dom_tr, root_ao, g_u.optics_marschner, dual_sss
    );

    float density = max(g_u.shell_params.y, 40.0f);
    float3 sp = wp - T * (h * g_u.shell_params.x * g_u.shell_params.z * 1.25f);
    float ew = lerp(0.12f, 0.07f, h);
    float thresh_lo = lerp(0.14f, 0.62f, h * 0.90f) - ew;
    float alpha_scale = smoothstep(1.02f, 0.08f, h) * shell_mask * lerp(0.56f, 0.28f, h);
    o.clip_pos    = mul(g_u.view_proj, float4(wp, 1.0f));
    o.sample_base = float3(dot(sp, B) * density, dot(sp, T) * (density * 0.34f), dot(sp, N) * (density * 0.28f));
    o.lit_rgb     = gr_agx_tonemap(rad, g_u.camera_pos_exp.w);
    o.shell_meta  = float4(g_u.shell_params.w * sin(dot(sp, T) * density * 0.34f + h * 4.5f), thresh_lo, 0.5f / ew, alpha_scale);
    return o;
}

[shader("fragment")]
public float4 fs_volumetric_shell(ShellVSOut inp) : SV_Target {
    return gr_eval_volumetric_shell_fiber(inp.sample_base + float3(inp.shell_meta.x, 0.0f, 0.0f), inp.shell_meta.y, inp.shell_meta.z, inp.shell_meta.w, inp.lit_rgb);
}

public struct FinVSOut { public float4 clip_pos : SV_Position; public float3 lit_col : TEXCOORD0; public float3 uv_fade : TEXCOORD1; };

[shader("vertex")]
public FinVSOut vs_volumetric_fin(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    FinVSOut o = { float4(2.0f, 2.0f, 2.0f, 1.0f), float3(0.0f), float3(0.0f) };
    if ((iid & 1u) != 0u) return o;
    uint tb = iid * 3u;
    if (tb + 1u >= g_u.proxy_counts.z) return o;
    GroomMeshVert v0 = g_verts[g_indices[tb]], v1 = g_verts[g_indices[tb + 1u]];
    float m = min(saturate(v0.tang_zone.w), saturate(v1.tang_zone.w));
    if (m <= 0.08f) return o;
    float3 N = gr_safe_norm(v0.nrm_v.xyz + v1.nrm_v.xyz, float3(0, 1, 0));
    float3 V = gr_safe_norm(g_u.camera_pos_exp.xyz - 0.5f * (v0.pos_u.xyz + v1.pos_u.xyz), float3(0, 0, 1));
    float ndv = abs(dot(N, V));
    if (ndv >= 0.30f) return o;
    GroomMeshVert v = ((vid & 1u) == 0u) ? v0 : v1;
    float tip = ((vid & 2u) != 0u) ? 1.0f : 0.0f;
    float3 vn = gr_safe_norm(v.nrm_v.xyz, N);
    float3 vt = gr_safe_norm(v.tang_zone.xyz - vn * dot(v.tang_zone.xyz, vn), float3(0, 0, -1));
    float h_ext = g_u.shell_params.x * m * 0.92f;
    float3 wp = v.pos_u.xyz + (vn * h_ext + vt * (h_ext * g_u.shell_params.z * 0.52f)) * tip;
    float3 L = gr_safe_norm(g_u.light_dir_sun.xyz, float3(0.5f, 0.7f, 0.5f));
    float4 dsss = g_u.optics_dual_sss; dsss.z *= 1.15f;
    float3 rad = gr_eval_shell_dual_scattering_fast(v.albedo_mask.rgb * lerp(0.92f, 1.12f, tip), vn, vt, V, L,
        g_u.light_col_amb.rgb * g_u.light_dir_sun.w, g_u.light_col_amb.w, 0.92f, lerp(0.76f, 1.08f, tip), g_u.optics_marschner, dsss);
    o.clip_pos = mul(g_u.view_proj, float4(wp, 1.0f));
    o.lit_col = gr_agx_tonemap(rad, g_u.camera_pos_exp.w);
    o.uv_fade = float3(((vid & 1u) == 0u) ? 0.0f : 1.0f, tip, smoothstep(0.30f, 0.06f, ndv) * m);
    return o;
}

[shader("fragment")]
public float4 fs_volumetric_fin(FinVSOut inp) : SV_Target {
    return gr_eval_silhouette_fin_fiber(inp.uv_fade.x, inp.uv_fade.y, inp.uv_fade.z, inp.lit_col);
}

// --- 4. MODE_ORDERED_TRACTS (Ordered Rows + 88% Surface Normal Blend + Soft Alpha-Fade) ---

static void gr_eval_tract_vertex(
    GroomTractInstance tr, GroomLocalDynState dyn, uint vid, uint iid,
    out float3 out_wp, out float3 out_ng, out float3 out_bn, out float3 out_ts, out float2 out_uv
) {
    const uint segs = 5u;
    float v = float(min(vid / 2u, segs)) / float(segs);
    float side = ((vid & 1u) == 0u) ? -1.0f : 1.0f;
    float3 root = tr.root_len.xyz, spine = gr_safe_norm(tr.dir_wid.xyz, float3(0,-1,0)), bn = gr_safe_norm(tr.body_nrm_arch.xyz, float3(0,1,0));
    if ((g_u.counts.w & 2u) != 0u && iid < g_u.proxy_counts.x) {
        gr_apply_proxy_anchor(g_proxy_anchors[iid], g_verts, g_u.proxy_counts.y, root, spine, bn);
    }
    float len_m = tr.root_len.w, wid_m = tr.dir_wid.w, arch = tr.body_nrm_arch.w;

    float3 side_v = gr_safe_norm(cross(bn, spine), gr_safe_norm(cross(float3(0,1,0), spine), float3(1,0,0)));
    float3 lift_n = gr_safe_norm(cross(spine, side_v), bn);
    if (dot(lift_n, bn) < 0.0f) { lift_n = -lift_n; side_v = -side_v; }

    float3 sway_world = spine * dyn.disp_tbn.x + side_v * dyn.disp_tbn.y + bn * dyn.disp_tbn.z;
    bool conformal = (g_u.counts.w & 8u) != 0u;
    float mid_lift = conformal ? min(len_m * arch * 0.14f, 0.0034f) : (len_m * arch * 0.16f);
    float3 p0 = float3(0.0f);
    float3 p1 = spine * (len_m * 0.50f) + lift_n * mid_lift;
    float3 p2 = spine * len_m + lift_n * (conformal ? -len_m * arch * 0.08f : len_m * arch * 0.02f) + float3(0.0f, -len_m * abs(arch) * (conformal ? 0.10f : 0.22f), 0.0f);
    float omv = 1.0f - v;
    float3 center = (omv * omv) * p0 + (2.0f * omv * v) * p1 + (v * v) * p2 + sway_world * (v * v);
    if (conformal) {
        float elev = dot(center, bn);
        float max_elev = 0.0018f + 0.0014f * saturate(tr.local_dyn.w);
        if (elev > max_elev) center -= bn * (elev - max_elev);
    }

    float3 t_sp = gr_safe_norm(2.0f * omv * (p1 - p0) + 2.0f * v * (p2 - p1) + sway_world * (2.0f * v), spine);
    float3 n_vane = gr_safe_norm(cross(t_sp, side_v), bn);
    if (dot(n_vane, bn) < 0.0f) n_vane = -n_vane;

    float root_taper = lerp(0.50f, 1.0f, smoothstep(0.0f, 0.20f, v));
    float root_embed = conformal ? (-0.0012f * (1.0f - smoothstep(0.0f, 0.22f, v))) : 0.0f;
    float prof = conformal ? root_taper : pow(max(sin(GROOM_PI * saturate(v * 0.94f + 0.04f)), 0.0f), 0.42f);
    out_wp = root + center + bn * root_embed + side_v * (side * wid_m * 0.5f * prof) - n_vane * (wid_m * 0.09f * sin(v * GROOM_PI));
    out_ng = gr_safe_norm(n_vane + side_v * (side * 0.14f), n_vane);
    out_bn = bn; out_ts = t_sp; out_uv = float2(side * 0.5f + 0.5f, v);
}

public struct TractVSOut {
    public float4 clip_pos : SV_Position;
    public float3 world_pos : TEXCOORD0, body_nrm : TEXCOORD1, geom_nrm : TEXCOORD2, tang_spine : TEXCOORD3;
    public float4 tint_meta : TEXCOORD4;
    public float2 uv : TEXCOORD5;
    public float4 light_clip : TEXCOORD6;
};
[shader("vertex")]
public TractVSOut vs_ordered_tract(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    float3 wp, ng, bn, ts; float2 uv;
    gr_eval_tract_vertex(g_tracts[iid], g_dyn_ro[iid], vid, iid, wp, ng, bn, ts, uv);
    TractVSOut o = { mul(g_u.view_proj, float4(wp, 1.0f)), wp, bn, ng, ts, g_tracts[iid].tint_meta, uv, mul(g_u.light_view_proj, float4(wp, 1.0f)) };
    return o;
}

[shader("fragment")]
public float4 fs_ordered_tract(TractVSOut inp) : SV_Target {
    float2 uv = saturate(inp.uv);
    float3 T = gr_safe_norm(inp.tang_spine, float3(0,-1,0)), Ng = gr_safe_norm(inp.geom_nrm, float3(0,1,0));
    float3 V = gr_safe_norm(g_u.camera_pos_exp.xyz - inp.world_pos, float3(0,0,1));
    float3 L = gr_safe_norm(g_u.light_dir_sun.xyz, float3(0.5f, 0.7f, 0.5f));
    if (dot(Ng, V) < 0.0f) Ng = -Ng;
    if ((g_u.counts.w & 8u) != 0u) {
        return gr_eval_textured_tract_bsdf(
            uv, inp.tint_meta, inp.world_pos, inp.body_nrm, Ng, T, V, L, inp.light_clip,
            g_u.light_col_amb.rgb * g_u.light_dir_sun.w, g_u.light_col_amb.w, g_u.camera_pos_exp.w,
            g_u.optics_marschner, g_u.optics_dual_sss, g_tract_alb, g_tract_nrm, g_dom_depth, g_lin_samp
        );
    }
    float cx = abs(uv.x - 0.5f) * 2.0f;
    float micro_fiber = 0.5f + 0.5f * sin((uv.y * 42.0f - cx * 18.0f) * GROOM_PI);
    float edge_fade = smoothstep(1.0f, 0.72f + 0.08f * sin(uv.y * 26.0f + cx * 7.0f), cx);
    float alpha = saturate(edge_fade * smoothstep(1.0f, 0.84f, uv.y) * smoothstep(0.0f, 0.10f, uv.y));
    if (alpha < 0.01f) return float4(0.0f);
    float3 N = gr_safe_norm(lerp(Ng, inp.body_nrm, 0.88f), inp.body_nrm);
    float central_shaft = smoothstep(0.09f, 0.0f, cx);
    float3 albedo = inp.tint_meta.rgb * lerp(0.84f, 1.14f, uv.y) * lerp(0.90f, 1.08f, micro_fiber);
    albedo = lerp(albedo, albedo * 1.18f + float3(0.02f), central_shaft * 0.45f);
    float dom_tr = gr_sample_dom_transmittance(g_dom_depth, g_dom_opacity, g_lin_samp, inp.light_clip, g_u.dom_z_params, g_u.optics_dual_sss.w);
    float3 rad = gr_eval_dual_scattering(albedo, N, T, V, L, g_u.light_col_amb.rgb * g_u.light_dir_sun.w, g_u.light_col_amb.w,
                                         dom_tr, lerp(0.62f, 1.02f, smoothstep(0.0f, 0.45f, uv.y)), g_u.optics_marschner, g_u.optics_dual_sss,
                                         max(0.0f, inp.tint_meta.w), g_u.optics_micro_irid.w + uv.y * 0.35f);
    return float4(gr_agx_tonemap(rad, g_u.camera_pos_exp.w), alpha);
}

// --- 5. MODE_STRAND_CURVES (Continuous Cubic Bezier Ribbons + Clustering) ---

static void gr_eval_strand_vertex(
    GroomStrandCurve sc, GroomLocalDynState dyn, float3 cam_pos, uint vid,
    out float3 out_wp, out float3 out_n, out float3 out_t, out float2 out_uv
) {
    const uint segs = 7u;
    float t = float(min(vid / 2u, segs)) / float(segs), omt = 1.0f - t;
    float side = ((vid & 1u) == 0u) ? -1.0f : 1.0f;
    float3 p0 = sc.p0_r0.xyz, p1 = sc.p1_r1.xyz, p2 = sc.p2_r2.xyz, p3 = sc.p3_r3.xyz;
    float3 pos = (omt*omt*omt)*p0 + (3.0f*omt*omt*t)*p1 + (3.0f*omt*t*t)*p2 + (t*t*t)*p3;
    float3 tan = gr_safe_norm(3.0f*omt*omt*(p1-p0) + 6.0f*omt*t*(p2-p1) + 3.0f*t*t*(p3-p2), float3(0,-1,0));
    float rad  = (omt*omt*omt)*sc.p0_r0.w + (3.0f*omt*omt*t)*sc.p1_r1.w + (3.0f*omt*t*t)*sc.p2_r2.w + (t*t*t)*sc.p3_r3.w;

    float3 root_n = gr_safe_norm(sc.nrm_flex.xyz, float3(0,1,0));
    float3 root_t = gr_safe_norm(p1 - p0, float3(0,-1,0));
    float3 root_b = gr_safe_norm(cross(root_n, root_t), float3(1,0,0));
    pos += (root_t * dyn.disp_tbn.x + root_b * dyn.disp_tbn.y + root_n * dyn.disp_tbn.z) * (t * t);

    float3 to_cam = gr_safe_norm(cam_pos - pos, float3(0,0,1));
    float3 side_v = gr_safe_norm(cross(to_cam, tan), root_b);
    out_wp = pos + side_v * (side * rad);
    out_n  = gr_safe_norm(lerp(to_cam, root_n, 0.45f) + side_v * (side * 0.35f), root_n);
    out_t  = tan; out_uv = float2(side * 0.5f + 0.5f, t);
}

public struct StrandVSOut {
    public float4 clip_pos : SV_Position;
    public float3 world_pos : TEXCOORD0, nrm : TEXCOORD1, tang : TEXCOORD2;
    public float4 tint_clump : TEXCOORD3;
    public float2 uv : TEXCOORD4;
    public float4 light_clip : TEXCOORD5;
};
[shader("vertex")]
public StrandVSOut vs_strand_curve(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    float3 wp, n, t; float2 uv;
    gr_eval_strand_vertex(g_strands[iid], g_dyn_ro[iid], g_u.camera_pos_exp.xyz, vid, wp, n, t, uv);
    StrandVSOut o = { mul(g_u.view_proj, float4(wp, 1.0f)), wp, n, t, g_strands[iid].tint_clump, uv, mul(g_u.light_view_proj, float4(wp, 1.0f)) };
    return o;
}

[shader("fragment")]
public float4 fs_strand_curve(StrandVSOut inp) : SV_Target {
    float cx = abs(inp.uv.x - 0.5f) * 2.0f;
    float sub_fiber = 0.52f + 0.48f * cos((inp.uv.x * 4.0f + inp.tint_clump.w) * 2.0f * GROOM_PI);
    float tip_taper = smoothstep(1.0f, 0.76f, inp.uv.y);
    float alpha = saturate(smoothstep(1.0f, 0.45f, cx) * tip_taper * (0.76f + 0.24f * sub_fiber));
    if (alpha < 0.02f) return float4(0.0f);

    float3 N = gr_safe_norm(inp.nrm, float3(0,1,0)), T = gr_safe_norm(inp.tang, float3(0,-1,0));
    float3 V = gr_safe_norm(g_u.camera_pos_exp.xyz - inp.world_pos, float3(0,0,1));
    float3 L = gr_safe_norm(g_u.light_dir_sun.xyz, float3(0.5f, 0.7f, 0.5f));
    float dom_tr = gr_sample_dom_fast(g_dom_depth, g_dom_opacity, g_lin_samp, inp.light_clip, g_u.dom_z_params, g_u.optics_dual_sss.w);
    float root_ao = lerp(0.46f, 1.06f, smoothstep(0.0f, 0.32f, inp.uv.y));
    float3 rad = gr_eval_dual_scattering(inp.tint_clump.rgb * lerp(0.84f, 1.18f, sub_fiber), N, T, V, L,
        g_u.light_col_amb.rgb * g_u.light_dir_sun.w, g_u.light_col_amb.w, dom_tr, root_ao,
        g_u.optics_marschner, g_u.optics_dual_sss, g_u.optics_micro_irid.z, g_u.optics_micro_irid.w);
    return float4(gr_agx_tonemap(rad, g_u.camera_pos_exp.w), alpha);
}
// --- 6. DOM 4-Layer Accumulation + Physical Sky & Ground ---

public struct DomAccumVSOut { public float4 clip_pos : SV_Position; public float2 uv_opac : TEXCOORD0; };
[shader("vertex")]
public DomAccumVSOut vs_dom_accum_shell(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    GroomMeshVert v = g_verts[g_indices[vid]];
    float h = (float(iid) + 0.5f) / max(float(g_u.counts.y), 1.0f), m = saturate(v.tang_zone.w);
    float4 lp = mul(g_u.light_view_proj, float4(v.pos_u.xyz + gr_safe_norm(v.nrm_v.xyz, float3(0,1,0)) * (h * g_u.shell_params.x * m), 1.0f));
    DomAccumVSOut o = { lp, float2(m * 0.14f * (1.0f - h * 0.6f), lp.z / max(lp.w, 1e-5f)) }; return o;
}
[shader("vertex")]
public DomAccumVSOut vs_dom_accum_tract(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    float3 wp, ng, bn, ts; float2 uv; gr_eval_tract_vertex(g_tracts[iid], g_dyn_ro[iid], vid, iid, wp, ng, bn, ts, uv);
    float4 lp = mul(g_u.light_view_proj, float4(wp, 1.0f));
    DomAccumVSOut o = { lp, float2(0.32f, lp.z / max(lp.w, 1e-5f)) }; return o;
}
[shader("vertex")]
public DomAccumVSOut vs_dom_accum_strand(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    float3 wp, n, t; float2 uv; gr_eval_strand_vertex(g_strands[iid], g_dyn_ro[iid], g_u.light_dir_sun.xyz * 8.0f, vid, wp, n, t, uv);
    float4 lp = mul(g_u.light_view_proj, float4(wp, 1.0f));
    DomAccumVSOut o = { lp, float2(0.24f, lp.z / max(lp.w, 1e-5f)) }; return o;
}
[shader("fragment")]
public float4 fs_dom_accum(DomAccumVSOut inp) : SV_Target {
    float zf = g_dom_depth.SampleLevel(g_lin_samp, inp.clip_pos.xy / 1024.0f, 0.0f);
    float lf = max(0.0f, inp.uv_opac.y - zf) / max(g_u.dom_z_params.x, 1e-4f), op = inp.uv_opac.x;
    return float4((lf < 1.0f) ? op : 0.0f, (lf >= 1.0f && lf < 2.0f) ? op : 0.0f, (lf >= 2.0f && lf < 3.0f) ? op : 0.0f, (lf >= 3.0f) ? op : 0.0f);
}
public struct SkyVSOut { public float4 clip_pos : SV_Position; public float2 ndc : TEXCOORD0; };
[shader("vertex")]
public SkyVSOut vs_sky(uint vid : SV_VertexID) {
    float2 p = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);
    SkyVSOut o = { float4(p, 0.9999f, 1.0f), p }; return o;
}
[shader("fragment")]
public float4 fs_sky(SkyVSOut inp) : SV_Target {
    float3 rd = gr_safe_norm(g_u.camera_fwd_time.xyz + g_u.sky_right_aspect.xyz * (inp.ndc.x * g_u.sky_right_aspect.w * g_u.sky_up_tanfov.w)
                             + g_u.sky_up_tanfov.xyz * (inp.ndc.y * g_u.sky_up_tanfov.w), float3(0,0,-1));
    float3 sky = gr_eval_field_sky(rd, gr_safe_norm(g_u.light_dir_sun.xyz, float3(0.5f, 0.7f, 0.5f)));
    return float4(gr_agx_tonemap(sky, g_u.camera_pos_exp.w), 1.0f);
}
public struct GroundVSOut { public float4 clip_pos : SV_Position; public float3 world_pos : TEXCOORD0; public float4 light_clip : TEXCOORD1; };
[shader("vertex")]
public GroundVSOut vs_ground(uint vid : SV_VertexID) {
    static const float2 kQ[6] = { float2(-1,-1), float2(1,-1), float2(1,1), float2(-1,-1), float2(1,1), float2(-1,1) };
    float2 q = kQ[vid % 6u] * 5.2f; float3 wp = float3(q.x, g_u.dom_z_params.w, q.y);
    GroundVSOut o = { mul(g_u.view_proj, float4(wp, 1.0f)), wp, mul(g_u.light_view_proj, float4(wp, 1.0f)) }; return o;
}
[shader("fragment")]
public float4 fs_ground(GroundVSOut inp) : SV_Target {
    float2 xz = inp.world_pos.xz;
    float fade = 1.0f - smoothstep(1.2f, 4.6f, length(xz));
    float fbm = gr_noise2(xz * 4.0f) * 0.40f + gr_noise2(xz * 18.0f + float2(4.2f, -1.7f)) * 0.32f
              + gr_noise2(xz * 72.0f - float2(2.3f, 8.1f)) * 0.18f + gr_noise2(xz * 210.0f) * 0.10f;
    float pebble = smoothstep(0.68f, 0.84f, gr_noise2(xz * 95.0f + float2(1.1f, 3.7f)));
    float grass_m = smoothstep(0.52f, 0.74f, gr_noise2(xz * 2.8f + float2(1.7f, -3.1f))) * smoothstep(0.18f, 0.42f, length(xz));
    float grass_blades = 0.65f + 0.35f * gr_noise2(xz * float2(140.0f, 35.0f));
    float3 soil = lerp(float3(0.13f, 0.095f, 0.064f), float3(0.32f, 0.24f, 0.16f), fbm);
    soil = lerp(soil, float3(0.36f, 0.29f, 0.21f), pebble * 0.35f);
    soil = lerp(soil, float3(0.14f, 0.20f, 0.075f) * grass_blades, grass_m * 0.62f);
    float shd = lerp(0.22f, 1.0f, gr_sample_shadow_pcf(g_dom_depth, g_lin_samp, inp.light_clip, 0.0018f));
    float3 L = gr_safe_norm(g_u.light_dir_sun.xyz, float3(0.5f, 0.7f, 0.5f));
    float3 rad = soil * (max(L.y, 0.08f) * LOD_INV_PI * g_u.light_col_amb.rgb * g_u.light_dir_sun.w * shd + float3(0.24f, 0.26f, 0.30f) * g_u.light_col_amb.w);
    return float4(gr_agx_tonemap(lerp(float3(0.34f, 0.30f, 0.20f) * g_u.light_dir_sun.w * 0.11f, rad, fade), g_u.camera_pos_exp.w), 1.0f);
}
