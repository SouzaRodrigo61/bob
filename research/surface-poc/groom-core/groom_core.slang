// Plumb Groom Engine Core v3 — Universal 3-Mode GPU Engine + Neural Groom v3
// Modes: 0=SHELLS, 1=ORDERED_TRACTS, 2=STRAND_CURVES. Species-agnostic, Zero PNG.
// Targets: Metal MSL, Vulkan SPIR-V, D3D12 HLSL SM 6.0. License: MIT / Apache-2.0.

module groom_core;
import groom_core_abi;
import groom_shading_core;
import groom_neural_v3;

// Shared deterministic bindings across Metal, SPIR-V, and HLSL (auto-packed with zero overlap).
ConstantBuffer<GroomCoreUniforms>        g_u;
StructuredBuffer<GroomMeshVert>          g_verts;
StructuredBuffer<uint>                   g_indices;
StructuredBuffer<GroomTractInstance>     g_tracts;
StructuredBuffer<GroomStrandCurve>       g_strands;
StructuredBuffer<float>                  g_mlp_weights;
StructuredBuffer<GroomLocalDynState>     g_dyn_ro;
StructuredBuffer<GroomProxyAnchor>       g_proxy_anchors;
StructuredBuffer<GroomNeuralFieldState>  g_field_ro;
Texture2D<float>                         g_dom_depth;
Texture2D<float4>                        g_dom_opacity;
SamplerState                             g_lin_samp;

// --- 0. Live Neural Field + Base Light Residual Compute Shader (Zero PNG flowmap) ---
[shader("compute")]
[numthreads(64, 1, 1)]
public void cs_groom_neural_field(uint3 tid : SV_DispatchThreadID, RWStructuredBuffer<GroomNeuralFieldState> g_field_rw) {
    if (tid.x >= g_u.proxy_counts.y) return;
    GroomMeshVert v = g_verts[tid.x];
    GroomNeuralFieldState st;
    float3 N = gr_safe_norm(v.nrm_v.xyz, float3(0.0f, 1.0f, 0.0f));
    float3 T = gr_safe_norm(v.tang_zone.xyz - N * dot(v.tang_zone.xyz, N), float3(0.0f, 0.0f, -1.0f));
    if ((g_u.counts.w & GROOM_FLAG_NEURAL_FIELD) != 0u) {
        float3 dna = float3(g_mlp_weights[8u], g_mlp_weights[9u], g_mlp_weights[10u]);
        GroomFieldEval fe = gr_eval_field_siren_mlp(g_mlp_weights, v.pos_u.xyz, N, v.tang_zone.w, dna);
        st.flow_len = float4(fe.flow_tangent, fe.length_scale);
        st.clump_lift_pilo = float4(fe.clump_strength, fe.lift_angle, fe.piloerection_gain, 1.0f);
        T = gr_safe_norm(lerp(T, fe.flow_tangent, saturate(g_mlp_weights[4u])), T);
    } else {
        st.flow_len = float4(v.tang_zone.xyz, 1.0f);
        st.clump_lift_pilo = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    if ((g_u.counts.w & GROOM_FLAG_NEURAL_LIGHT) != 0u) {
        float3 V = gr_safe_norm(g_u.camera_pos_exp.xyz - v.pos_u.xyz, float3(0.0f, 0.0f, 1.0f));
        float3 L = gr_safe_norm(g_u.light_dir_sun.xyz, float3(0.5f, 0.7f, 0.5f));
        float3 H = gr_safe_norm(L + V, N);
        float3 lr = gr_eval_light_residual_mlp(g_mlp_weights, dot(N, L), dot(N, V), dot(T, H), dot(L, V), 0.72f, 0.85f, v.albedo_mask.rgb);
        st.light_res = float4(lr * g_u.light_col_amb.rgb, 1.0f);
    } else {
        st.light_res = float4(0.0f);
    }
    g_field_rw[tid.x] = st;
}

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

    if ((g_u.counts.w & GROOM_FLAG_NEURAL_DYN) != 0u) {
        float3 bone_vel = float3(g_mlp_weights[12u], g_mlp_weights[13u], g_mlp_weights[14u]);
        float rot_s = g_mlp_weights[15u];
        float3 jrot = float3(wave1 * rot_s, wave2 * rot_s, (wave1 - wave2) * 0.5f * rot_s);
        float3 wloc = float3(dot(wind_vec, T), dot(wind_vec, B), dot(wind_vec, N)) * (0.65f + 0.55f * gust);
        GroomDynEval de = gr_eval_dynamics_mlp(g_mlp_weights, bone_vel, jrot, wloc, 1.0f, clamp(1.0f - flex, 0.05f, 0.95f));
        float dgain = clamp(g_mlp_weights[5u], 0.0f, 2.0f);
        disp = disp * 0.35f + de.disp_tbn * (dgain * flex);
        disp.z = max(disp.z, de.anti_clipping_lift * dgain);
    } else if ((g_u.counts.w & GROOM_FLAG_LEGACY_MLP) != 0u) {
        float inp[4] = { root_p.x * 2.0f, root_p.y * 2.0f, root_p.z * 2.0f, gust }, res[3] = { 0, 0, 0 };
        for (uint h = 0u; h < 8u; ++h) {
            float acc = g_mlp_weights[32u + h];
            for (uint i = 0u; i < 4u; ++i) acc += inp[i] * g_mlp_weights[h * 4u + i];
            float a = sin(acc); res[0] += a * g_mlp_weights[40u + h * 3u]; res[1] += a * g_mlp_weights[41u + h * 3u]; res[2] += a * g_mlp_weights[42u + h * 3u];
        }
        disp += float3(res[0], res[1], res[2]) * (g_u.dom_z_params.z * flex);
    }
    GroomLocalDynState st = { float4(disp, gust) };
    g_dyn_rw[tid.x] = st;
}

// --- 2. Base Surface Pass (Multiscale Micro-Fiber BSDF) + Front Light Depth ---

public struct BaseVSOut {
    public float4 clip_pos : SV_Position; public float3 world_pos : TEXCOORD0;
    public float3 nrm : TEXCOORD1; public float3 tang : TEXCOORD2;
    public float4 albedo_msk : TEXCOORD3; public float2 uv : TEXCOORD4;
    public float4 light_clip : TEXCOORD5; public float3 light_res : TEXCOORD6;
};

[shader("vertex")]
public float4 vs_dom_depth_base(uint vid : SV_VertexID) : SV_Position { return mul(g_u.light_view_proj, float4(g_verts[g_indices[vid]].pos_u.xyz, 1.0f)); }

[shader("vertex")]
public BaseVSOut vs_base_surface(uint vid : SV_VertexID) {
    uint idx = g_indices[vid]; GroomMeshVert v = g_verts[idx];
    BaseVSOut o; o.world_pos = v.pos_u.xyz; o.clip_pos = mul(g_u.view_proj, float4(v.pos_u.xyz, 1.0f));
    o.nrm = gr_safe_norm(v.nrm_v.xyz, float3(0, 1, 0));
    float3 bt = gr_safe_norm(v.tang_zone.xyz, float3(0, 0, -1));
    o.tang = ((g_u.counts.w & GROOM_FLAG_NEURAL_FIELD) != 0u) ? gr_apply_neural_field_tangent(g_field_ro[idx], bt, o.nrm, g_mlp_weights[4u]) : bt;
    o.albedo_msk = v.albedo_mask; o.uv = float2(v.pos_u.w, v.nrm_v.w); o.light_clip = mul(g_u.light_view_proj, float4(v.pos_u.xyz, 1.0f));
    o.light_res = ((g_u.counts.w & GROOM_FLAG_NEURAL_LIGHT) != 0u) ? g_field_ro[idx].light_res.rgb : float3(0.0f);
    return o;
}

[shader("fragment")]
public float4 fs_base_surface(BaseVSOut inp) : SV_Target {
    float3 N = gr_safe_norm(inp.nrm, float3(0, 1, 0)), V = gr_safe_norm(g_u.camera_pos_exp.xyz - inp.world_pos, float3(0, 0, 1));
    float3 L = gr_safe_norm(g_u.light_dir_sun.xyz, float3(0.5f, 0.7f, 0.5f));
    float dom_tr = gr_sample_dom_transmittance(g_dom_depth, g_dom_opacity, g_lin_samp, inp.light_clip, g_u.dom_z_params, g_u.optics_dual_sss.w);
    float3 rad = gr_eval_multiscale_microfiber_bsdf(inp.world_pos, inp.uv, inp.albedo_msk.rgb, N, inp.tang, V, L, g_u.light_col_amb.rgb * g_u.light_dir_sun.w, g_u.light_col_amb.w, dom_tr, inp.albedo_msk.w, g_u.optics_marschner, g_u.optics_dual_sss, g_u.optics_micro_irid);
    if ((g_u.counts.w & GROOM_FLAG_NEURAL_LIGHT) != 0u && inp.albedo_msk.w >= -0.05f && inp.albedo_msk.w < 1.45f) rad += inp.light_res * (0.55f + 0.45f * (1.0f - dom_tr));
    return float4(gr_agx_tonemap(rad, g_u.camera_pos_exp.w), 1.0f);
}

// --- 3. MODE_VOLUMETRIC_SHELLS (32 Concentric Alpha-Blended Tangent-Combed Soft Shells) ---

public struct ShellVSOut {
    public float4 clip_pos : SV_Position; public float3 sample_base : TEXCOORD0;
    public float4 lit_h : TEXCOORD1; public float2 mask_curl : TEXCOORD2;
};

[shader("vertex")]
public ShellVSOut vs_volumetric_shell(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    uint idx = g_indices[vid];
    GroomMeshVert v = g_verts[idx];
    float h = (float(iid) + 0.5f) / max(float(g_u.counts.y), 1.0f);
    float shell_mask = saturate(v.tang_zone.w);
    ShellVSOut o;
    if (shell_mask <= 0.01f) {
        o.clip_pos = float4(2.0f, 2.0f, 2.0f, 1.0f);
        o.sample_base = float3(0.0f); o.lit_h = float4(0.0f); o.mask_curl = float2(0.0f);
        return o;
    }
    float3 N = gr_safe_norm(v.nrm_v.xyz, float3(0.0f, 1.0f, 0.0f));
    float3 T = gr_safe_norm(v.tang_zone.xyz - N * dot(v.tang_zone.xyz, N), float3(0.0f, 0.0f, -1.0f));
    float len_mul = 1.0f, lift_ang = 0.0f, pilo = 0.0f;
    if ((g_u.counts.w & GROOM_FLAG_NEURAL_FIELD) != 0u) {
        GroomNeuralFieldState nf = g_field_ro[idx];
        T = gr_apply_neural_field_tangent(nf, T, N, g_mlp_weights[4u]);
        len_mul = lerp(1.0f, nf.flow_len.w, 0.65f);
        lift_ang = nf.clump_lift_pilo.y;
        pilo = nf.clump_lift_pilo.z;
    }
    float3 B = gr_safe_norm(cross(N, T), float3(1.0f, 0.0f, 0.0f));

    float height = g_u.shell_params.x * shell_mask * len_mul * (1.0f + 0.18f * pilo);
    float comb = g_u.shell_params.z * height * (h * h) * max(0.35f, 1.0f - lift_ang * 0.6f);
    float wave = sin(g_u.camera_fwd_time.w * max(g_u.wind_params.w, 1.0f) * 2.0f - v.pos_u.z * 14.0f + v.pos_u.y * 8.0f);
    float3 wind_disp = g_u.wind_params.xyz * (0.35f + 0.65f * wave) * (height * h * h * 0.65f);
    // Soft silhouette fin grazing lift prevents harsh shell stepping without spiky hedgehog tips
    float3 V_pre = gr_safe_norm(g_u.camera_pos_exp.xyz - v.pos_u.xyz, float3(0.0f, 0.0f, 1.0f));
    float sil_fin = pow(1.0f - saturate(abs(dot(N, V_pre))), 2.2f) * 0.22f * h;
    float3 wp = v.pos_u.xyz + N * (h * height * (1.0f + sil_fin)) + T * comb + wind_disp;
    float3 V = gr_safe_norm(g_u.camera_pos_exp.xyz - wp, float3(0, 0, 1)), L = gr_safe_norm(g_u.light_dir_sun.xyz, float3(0.5f, 0.7f, 0.5f));
    float dom_tr = gr_sample_dom_fast(g_dom_depth, g_dom_opacity, g_lin_samp, mul(g_u.light_view_proj, float4(wp, 1.0f)), g_u.dom_z_params, g_u.optics_dual_sss.w);
    float root_ao = lerp(0.50f, 1.06f, pow(saturate(h), 0.80f));
    float4 dual_sss = g_u.optics_dual_sss; dual_sss.z *= (0.40f + 1.25f * smoothstep(0.35f, 0.95f, h));
    float3 col_s = v.albedo_mask.rgb * lerp(0.92f, 1.10f, h);
    float3 rad = gr_eval_shell_dual_scattering_fast(col_s, N, T, V, L, g_u.light_col_amb.rgb * g_u.light_dir_sun.w, g_u.light_col_amb.w, dom_tr, root_ao, g_u.optics_marschner, dual_sss);
    if ((g_u.counts.w & GROOM_FLAG_NEURAL_LIGHT) != 0u) {
        rad += g_field_ro[idx].light_res.rgb * (0.45f + 0.70f * h);
    }
    float density = max(g_u.shell_params.y, 40.0f);
    float3 sp = wp - T * (h * g_u.shell_params.x * g_u.shell_params.z * 1.25f);
    o.clip_pos = mul(g_u.view_proj, float4(wp, 1.0f));
    o.sample_base = float3(dot(sp, B) * density, dot(sp, T) * (density * 0.38f), dot(sp, N) * (density * 0.25f));
    o.lit_h = float4(gr_agx_tonemap(rad, g_u.camera_pos_exp.w), h);
    o.mask_curl = float2(shell_mask, g_u.shell_params.w * sin(dot(sp, T) * density * 0.32f + h * 4.0f));
    return o;
}

[shader("fragment")]
public float4 fs_volumetric_shell(ShellVSOut inp) : SV_Target {
    float mask = inp.mask_curl.x;
    if (mask <= 0.02f) return float4(0.0f);
    float h = inp.lit_h.w;
    float3 p = inp.sample_base + float3(inp.mask_curl.y, 0.0f, 0.0f);
    // Ultra-fast SFU-free 3D periodic cotton-fiber field (pure frac/abs/mad for <= 1.2ms 32-shell TBDR)
    float3 t1 = abs(frac(p * 0.14f) - 0.5f) * 2.0f;
    float3 t2 = abs(frac(p * 0.38f + t1.yzx * 0.42f) - 0.5f) * 2.0f;
    float f_macro = saturate((t1.x + t1.y + t1.z) * 0.3333f);
    float fiber_val = saturate(f_macro * 0.46f + ((t2.x + t2.y + t2.z) * 0.3333f) * 0.54f);

    float height_taper = smoothstep(1.02f, 0.10f, h);
    float threshold = lerp(0.16f, 0.68f, h * 0.88f);
    float soft_cov = smoothstep(threshold - 0.15f, threshold + 0.16f, fiber_val);
    float alpha = saturate(soft_cov * height_taper * mask * lerp(0.52f, 0.24f, h));
    if (alpha < 0.008f) return float4(0.0f);
    return float4(inp.lit_h.rgb * lerp(0.90f, 1.10f, f_macro), alpha);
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

    bool nv3 = (g_u.counts.w & GROOM_FLAG_NEURAL_V3) != 0u;
    float3 sway_world = spine * dyn.disp_tbn.x + side_v * dyn.disp_tbn.y + bn * max(dyn.disp_tbn.z, 0.0f);
    float root_bury = ((g_u.counts.w & GROOM_FLAG_BURIED_ROOT) != 0u) ? 0.004f : 0.0f;
    float conf_arch = nv3 ? clamp(arch, 0.01f, 0.07f) : arch;
    float3 p0 = -bn * root_bury;
    float3 p1 = spine * (len_m * 0.50f) + lift_n * (len_m * conf_arch * 0.14f + root_bury * 0.85f);
    float3 p2 = nv3
              ? (spine * len_m + lift_n * (len_m * conf_arch * 0.04f))
              : (spine * len_m + lift_n * (len_m * arch * 0.02f) + float3(0.0f, -len_m * abs(arch) * 0.22f, 0.0f));
    float omv = 1.0f - v;
    float3 center = (omv * omv) * p0 + (2.0f * omv * v) * p1 + (v * v) * p2 + sway_world * (v * v);

    float3 t_sp = gr_safe_norm(2.0f * omv * (p1 - p0) + 2.0f * v * (p2 - p1) + sway_world * (2.0f * v), spine);
    float3 n_vane = gr_safe_norm(cross(t_sp, side_v), bn);
    if (dot(n_vane, bn) < 0.0f) n_vane = -n_vane;

    float prof = ((g_u.counts.w & GROOM_FLAG_NEURAL_V3) != 0u)
               ? (pow(max(sin(GROOM_PI * saturate(v)), 0.0f), 0.68f) * lerp(0.95f, 0.42f, v * v))
               : pow(max(sin(GROOM_PI * saturate(v * 0.94f + 0.04f)), 0.0f), 0.42f);
    out_wp = root + center + side_v * (side * wid_m * 0.5f * prof) - n_vane * (wid_m * 0.08f * sin(v * GROOM_PI));
    out_ng = gr_safe_norm(n_vane + side_v * (side * 0.14f), n_vane);
    out_bn = bn; out_ts = t_sp; out_uv = float2(side * 0.5f + 0.5f, v);
}

public struct TractVSOut {
    public float4 clip_pos : SV_Position; public float3 world_pos : TEXCOORD0;
    public float3 body_nrm : TEXCOORD1; public float3 geom_nrm : TEXCOORD2;
    public float3 tang_spine : TEXCOORD3; public float4 tint_meta : TEXCOORD4;
    public float2 uv : TEXCOORD5; public float4 light_clip : TEXCOORD6; public float3 light_res : TEXCOORD7;
};

[shader("vertex")]
public TractVSOut vs_ordered_tract(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    float3 wp, ng, bn, ts; float2 uv;
    gr_eval_tract_vertex(g_tracts[iid], g_dyn_ro[iid], vid, iid, wp, ng, bn, ts, uv);
    float3 lr = float3(0.0f);
    if ((g_u.counts.w & GROOM_FLAG_NEURAL_LIGHT) != 0u) {
        float3 N = gr_safe_norm(lerp(ng, bn, 0.88f), bn);
        float3 V = gr_safe_norm(g_u.camera_pos_exp.xyz - wp, float3(0, 0, 1));
        float3 L = gr_safe_norm(g_u.light_dir_sun.xyz, float3(0.5f, 0.7f, 0.5f));
        float3 H = gr_safe_norm(L + V, N);
        lr = gr_eval_light_residual_mlp(g_mlp_weights, dot(N, L), dot(N, V), dot(ts, H), dot(L, V), 0.68f, lerp(0.62f, 1.02f, uv.y), g_tracts[iid].tint_meta.rgb) * g_u.light_col_amb.rgb;
    }
    TractVSOut o = { mul(g_u.view_proj, float4(wp, 1.0f)), wp, bn, ng, ts, g_tracts[iid].tint_meta, uv, mul(g_u.light_view_proj, float4(wp, 1.0f)), lr };
    return o;
}

[shader("fragment")]
public float4 fs_ordered_tract(TractVSOut inp) : SV_Target {
    float2 uv = inp.uv; float cx = abs(uv.x - 0.5f) * 2.0f;
    bool nv3 = (g_u.counts.w & GROOM_FLAG_NEURAL_V3) != 0u;
    float micro_fiber = 0.5f + 0.5f * sin((uv.y * (nv3 ? 92.0f : 42.0f) - cx * (nv3 ? 42.0f : 18.0f)) * GROOM_PI);
    float tip_fade = nv3 ? smoothstep(1.0f, 0.64f, uv.y) : smoothstep(1.0f, 0.84f, uv.y);
    float root_fade = nv3 ? smoothstep(0.0f, 0.22f, uv.y) : smoothstep(0.0f, 0.10f, uv.y);
    float alpha = saturate(smoothstep(1.0f, 0.60f + 0.06f * sin(uv.y * 44.0f + cx * 11.0f), cx) * tip_fade * root_fade);
    if (alpha < 0.01f) return float4(0.0f);
    float nb_w = nv3 ? lerp(0.90f, 0.70f, uv.y) : 0.88f;
    float3 N = gr_safe_norm(lerp(inp.geom_nrm, inp.body_nrm, nb_w), inp.body_nrm), T = gr_safe_norm(inp.tang_spine, float3(0, -1, 0));
    float3 V = gr_safe_norm(g_u.camera_pos_exp.xyz - inp.world_pos, float3(0, 0, 1)), L = gr_safe_norm(g_u.light_dir_sun.xyz, float3(0.5f, 0.7f, 0.5f));
    float3 albedo = inp.tint_meta.rgb * (nv3 ? (lerp(0.96f, 1.08f, uv.y) * lerp(0.95f, 1.05f, micro_fiber)) : (lerp(0.84f, 1.14f, uv.y) * lerp(0.92f, 1.08f, micro_fiber)));
    albedo = lerp(albedo, albedo * 1.10f + float3(0.01f), smoothstep(0.07f, 0.0f, cx) * 0.35f);
    float dom_tr = gr_sample_dom_transmittance(g_dom_depth, g_dom_opacity, g_lin_samp, inp.light_clip, g_u.dom_z_params, g_u.optics_dual_sss.w);
    float root_ao = nv3 ? lerp(0.22f, 1.00f, smoothstep(0.0f, 0.42f, uv.y)) : lerp(0.62f, 1.02f, smoothstep(0.0f, 0.45f, uv.y));
    float3 rad = gr_eval_dual_scattering(albedo, N, T, V, L, g_u.light_col_amb.rgb * g_u.light_dir_sun.w, g_u.light_col_amb.w, dom_tr, root_ao, g_u.optics_marschner, g_u.optics_dual_sss, max(0.0f, inp.tint_meta.w), g_u.optics_micro_irid.w + uv.y * 0.35f);
    if ((g_u.counts.w & GROOM_FLAG_NEURAL_LIGHT) != 0u) rad += inp.light_res * (0.65f + 0.45f * (1.0f - dom_tr));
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
    public float4 clip_pos : SV_Position; public float3 world_pos : TEXCOORD0;
    public float3 nrm : TEXCOORD1; public float3 tang : TEXCOORD2;
    public float4 tint_clump : TEXCOORD3; public float2 uv : TEXCOORD4;
    public float4 light_clip : TEXCOORD5; public float3 light_res : TEXCOORD6;
};

[shader("vertex")]
public StrandVSOut vs_strand_curve(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    float3 wp, n, t; float2 uv;
    gr_eval_strand_vertex(g_strands[iid], g_dyn_ro[iid], g_u.camera_pos_exp.xyz, vid, wp, n, t, uv);
    float3 lr = float3(0.0f);
    if ((g_u.counts.w & GROOM_FLAG_NEURAL_LIGHT) != 0u) {
        float3 V = gr_safe_norm(g_u.camera_pos_exp.xyz - wp, float3(0, 0, 1));
        float3 L = gr_safe_norm(g_u.light_dir_sun.xyz, float3(0.5f, 0.7f, 0.5f));
        float3 H = gr_safe_norm(L + V, n);
        lr = gr_eval_light_residual_mlp(g_mlp_weights, dot(n, L), dot(n, V), dot(t, H), dot(L, V), 0.65f, lerp(0.52f, 1.04f, uv.y), g_strands[iid].tint_clump.rgb) * g_u.light_col_amb.rgb;
    }
    StrandVSOut o = { mul(g_u.view_proj, float4(wp, 1.0f)), wp, n, t, g_strands[iid].tint_clump, uv, mul(g_u.light_view_proj, float4(wp, 1.0f)), lr };
    return o;
}

[shader("fragment")]
public float4 fs_strand_curve(StrandVSOut inp) : SV_Target {
    float cx = abs(inp.uv.x - 0.5f) * 2.0f;
    float sub_fiber = 0.55f + 0.45f * cos((inp.uv.x * 3.0f + inp.tint_clump.w) * 2.0f * GROOM_PI);
    float root_soft = ((g_u.counts.w & GROOM_FLAG_NEURAL_V3) != 0u) ? smoothstep(0.0f, 0.16f, inp.uv.y) : 1.0f;
    float alpha = saturate(smoothstep(1.0f, 0.55f, cx) * smoothstep(1.0f, 0.88f, inp.uv.y) * root_soft * (0.72f + 0.28f * sub_fiber));
    if (alpha < 0.02f) return float4(0.0f);
    float3 N = gr_safe_norm(inp.nrm, float3(0, 1, 0)), T = gr_safe_norm(inp.tang, float3(0, -1, 0));
    float3 V = gr_safe_norm(g_u.camera_pos_exp.xyz - inp.world_pos, float3(0, 0, 1)), L = gr_safe_norm(g_u.light_dir_sun.xyz, float3(0.5f, 0.7f, 0.5f));
    float dom_tr = gr_sample_dom_fast(g_dom_depth, g_dom_opacity, g_lin_samp, inp.light_clip, g_u.dom_z_params, g_u.optics_dual_sss.w);
    float3 rad = gr_eval_dual_scattering(inp.tint_clump.rgb * lerp(0.85f, 1.15f, sub_fiber), N, T, V, L, g_u.light_col_amb.rgb * g_u.light_dir_sun.w, g_u.light_col_amb.w, dom_tr, lerp(0.52f, 1.04f, smoothstep(0.0f, 0.35f, inp.uv.y)), g_u.optics_marschner, g_u.optics_dual_sss, g_u.optics_micro_irid.z, g_u.optics_micro_irid.w);
    if ((g_u.counts.w & GROOM_FLAG_NEURAL_LIGHT) != 0u) rad += inp.light_res * (0.55f + 0.45f * (1.0f - dom_tr));
    return float4(gr_agx_tonemap(rad, g_u.camera_pos_exp.w), alpha);
}

// --- 6. DOM 4-Layer Accumulation + Physical Sky & Ground ---

public struct DomAccumVSOut { public float4 clip_pos : SV_Position; public float2 uv_opac : TEXCOORD0; };

[shader("vertex")]
public DomAccumVSOut vs_dom_accum_shell(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    GroomMeshVert v = g_verts[g_indices[vid]];
    float h = (float(iid) + 0.5f) / max(float(g_u.counts.y), 1.0f), m = saturate(v.tang_zone.w);
    float3 wp = v.pos_u.xyz + gr_safe_norm(v.nrm_v.xyz, float3(0,1,0)) * (h * g_u.shell_params.x * m);
    float4 lp = mul(g_u.light_view_proj, float4(wp, 1.0f));
    DomAccumVSOut o = { lp, float2(m * 0.14f * (1.0f - h * 0.6f), lp.z / max(lp.w, 1e-5f)) };
    return o;
}

[shader("vertex")]
public DomAccumVSOut vs_dom_accum_tract(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    float3 wp, ng, bn, ts; float2 uv;
    gr_eval_tract_vertex(g_tracts[iid], g_dyn_ro[iid], vid, iid, wp, ng, bn, ts, uv);
    float4 lp = mul(g_u.light_view_proj, float4(wp, 1.0f));
    DomAccumVSOut o = { lp, float2(0.32f, lp.z / max(lp.w, 1e-5f)) };
    return o;
}

[shader("vertex")]
public DomAccumVSOut vs_dom_accum_strand(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    float3 wp, n, t; float2 uv;
    gr_eval_strand_vertex(g_strands[iid], g_dyn_ro[iid], g_u.light_dir_sun.xyz * 8.0f, vid, wp, n, t, uv);
    float4 lp = mul(g_u.light_view_proj, float4(wp, 1.0f));
    DomAccumVSOut o = { lp, float2(0.24f, lp.z / max(lp.w, 1e-5f)) };
    return o;
}

[shader("fragment")]
public float4 fs_dom_accum(DomAccumVSOut inp) : SV_Target {
    float z_front = g_dom_depth.SampleLevel(g_lin_samp, inp.clip_pos.xy / 512.0f, 0.0f);
    float lf = max(0.0f, inp.uv_opac.y - z_front) / max(g_u.dom_z_params.x, 1e-4f);
    float op = inp.uv_opac.x;
    return float4((lf < 1.0f) ? op : 0.0f, (lf >= 1.0f && lf < 2.0f) ? op : 0.0f,
                  (lf >= 2.0f && lf < 3.0f) ? op : 0.0f, (lf >= 3.0f) ? op : 0.0f);
}

public struct SkyVSOut { public float4 clip_pos : SV_Position; public float2 ndc : TEXCOORD0; };
[shader("vertex")]
public SkyVSOut vs_sky(uint vid : SV_VertexID) {
    float2 p = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);
    SkyVSOut o = { float4(p, 0.9999f, 1.0f), p }; return o;
}
[shader("fragment")]
public float4 fs_sky(SkyVSOut inp) : SV_Target { return float4(gr_eval_sky_color(inp.ndc, g_u), 1.0f); }

public struct GroundVSOut { public float4 clip_pos : SV_Position; public float3 world_pos : TEXCOORD0; public float4 light_clip : TEXCOORD1; };
[shader("vertex")]
public GroundVSOut vs_ground(uint vid : SV_VertexID) {
    static const float2 kQ[6] = { float2(-1,-1), float2(1,-1), float2(1,1), float2(-1,-1), float2(1,1), float2(-1,1) };
    float2 q = kQ[vid % 6u] * 3.5f; float3 wp = float3(q.x, g_u.dom_z_params.w, q.y);
    GroundVSOut o = { mul(g_u.view_proj, float4(wp, 1.0f)), wp, mul(g_u.light_view_proj, float4(wp, 1.0f)) }; return o;
}
[shader("fragment")]
public float4 fs_ground(GroundVSOut inp) : SV_Target {
    float dom_tr = gr_sample_dom_transmittance(g_dom_depth, g_dom_opacity, g_lin_samp, inp.light_clip, g_u.dom_z_params, g_u.optics_dual_sss.w * 1.4f);
    return float4(gr_eval_ground_color(inp.world_pos, dom_tr, g_u), 1.0f);
}
