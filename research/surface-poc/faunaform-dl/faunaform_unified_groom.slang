// =============================================================================
// FaunaForm-DL + Plumb Neural Groom v3 — Unified Slang Compute & Render Pipeline
// Direct reuse of groom_core_abi + groom_neural_v3 (from ../groom-core/) and
// frozen avian material archetypes (from ../materials/) — ZERO PNG, ZERO dupes.
//   1. cs_unified_tract_groom: Proxy-anchored deformed tracts + Field-SIREN +
//      Neuroll/Quaffure Dynamics (0-clipping) + GroomLight Residual.
//   2. vs/fs_unified_down_shell: 20-layer chick down shells + GroomLight
//      Residual + strict 1.0 mm 3D dark eye sphere exclusion (0 texel overlap).
//   3. vs/fs_unified_tract: Mode 1 imbricated hackle/mantle tracts with buried
//      root-dissolve, 1:1 surface color inheritance, and GroomLight Residual.
// Targets: Metal MSL/AIR, Vulkan SPIR-V 1.5, D3D12 HLSL SM 6.0 (0 errors).
// License: MIT / Apache-2.0.
// =============================================================================

import groom_core_abi;
import groom_neural_v3;

#include "../materials/avian/avian_hackle_saddle.slang"
#include "../materials/down_plumage.slang"
#include "../materials/feather_layered.slang"
#include "../mat-neural/nnet_int8_decoder.slang"

struct DeformedVert {
    float4 pos_u;
    float4 nrm_v;
    float4 color0_prim;
    float4 canon_psdmag;
};

struct UnifiedTractAnchor {
    uint4  tri_verts_layer;  // xyz = triangle vertex indices, w = layer_id
    float4 bary_bury;        // xyz = barycentric (b0,b1,b2), w = root_bury_m
    float4 local_dir_arch;   // xyz = caudal dir in tri (T,B,N), w = arch
    float4 len_wid_flex_jit; // x = len_m, y = wid_m, z = flex, w = color_jitter
    float4 canon_u;          // xyz = canonical root pos, w = root u
    float4 uv_v_meta;        // x = root v, y = zone_norm, z = irid, w = enabled
};

struct UnifiedTractOut {
    float4 root_len;      // xyz = deformed root, w = scaled length
    float4 spine_wid;     // xyz = unit spine, w = scaled width
    float4 bn_arch;       // xyz = deformed normal, w = arch
    float4 disp_bury;     // xyz = Neuroll disp_tbn, w = root_bury_m
    float4 canon_u;       // xyz = canonical root pos, w = root u
    float4 uv_v_meta;     // x = root v, y = color_jitter, z = irid, w = pilo
    float4 light_res_en;  // rgb = GroomLight residual, w = enabled
    float4 pad0;
};

struct UnifiedGroomUniforms {
    float4x4 view_proj;
    float4   cam_pos_exp;   // xyz = cam_pos, w = exposure
    float4   light_dir_sun; // xyz = key light dir, w = sun intensity
    float4   fill_dir_amb;  // xyz = fill light dir, w = ambient intensity
    float4   wind_time;     // xyz = wind vector, w = time_s
    float4   bone_vel_rot;  // xyz = bone_vel_local, w = joint_rot_scale
    float4   eye_left;      // xyz = chick left eye center, w = radius + 0.001
    float4   eye_right;     // xyz = chick right eye center, w = radius + 0.001
    float4   shell_ctrl;    // x = shell_height, y = world_x, z = species_scale, w = style_id
    float4   neural_gains;  // x = field_gain, y = dyn_gain, z = light_gain, w = tract_scale
    uint4    counts;        // x = num_tracts, y = num_verts, z = shell_count, w = flags
};

[[vk::binding(0, 0)]] ConstantBuffer<UnifiedGroomUniforms> u_ug;
[[vk::binding(1, 0)]] StructuredBuffer<DeformedVert>       g_def_verts;
[[vk::binding(2, 0)]] StructuredBuffer<float>              g_groom_weights;
[[vk::binding(3, 0)]] StructuredBuffer<UnifiedTractAnchor> g_anchors;
[[vk::binding(4, 0)]] StructuredBuffer<UnifiedTractOut>    g_tracts_ro;
[[vk::binding(5, 0)]] StructuredBuffer<uint>               g_nnet_feather;

static float3 ug_agx_tonemap(float3 x) {
    float3 m = max(x, float3(0.0f));
    return saturate((m * (2.51f * m + 0.025f)) / (m * (2.43f * m + 0.55f) + 0.12f));
}

// 1:1 color + AO inheritance matching faunaform_slang_render.slang at root canon_pos & UV
static float3 eval_inherited_plumage_albedo(float3 canon_p, float2 uv, uint style_id, float pilo) {
    float2 uvs = uv * 1.2f;
    uint seed = 420u + style_id * 37u;
    if (style_id == 3u) {
        MaterialEvalOut o = evalFeatherLayeredFlow(uvs * 11.0f, float2(0.0f, 1.0f), seed + 17u, 0.03f);
        float back_warm = smoothstep(0.65f, 1.25f, canon_p.y);
        float3 col = lerp(float3(0.24f, 0.13f, 0.05f), float3(0.64f, 0.38f, 0.13f),
                          saturate(o.albedo.x * 1.45f) * 0.65f + back_warm * 0.35f);
        return col * lerp(0.58f, 0.92f, o.ao);
    }
    if (style_id == 1u) {
        MaterialEvalOut o = evalFeatherLayeredFlow(uvs * 10.5f, float2(0.0f, 1.0f), seed + 13u, 0.05f);
        float neck_gold = smoothstep(0.96f, 1.28f, canon_p.y);
        float3 hen_body = lerp(float3(0.11f, 0.042f, 0.016f), float3(0.38f, 0.155f, 0.055f), saturate(o.albedo.x * 1.6f));
        float3 hen_neck = lerp(float3(0.28f, 0.11f, 0.032f), float3(0.58f, 0.28f, 0.082f), saturate(o.albedo.x * 1.5f));
        return lerp(hen_body, hen_neck, neck_gold) * lerp(0.54f, 0.90f, o.ao);
    }
    MaterialEvalOut o = evalAvianHackleState(uvs * 11.5f, float2(0.0f, 1.0f), pilo, seed);
    float org_n = (mk_fbm_tile(frac(canon_p.yz * 2.8f), int2(6, 6), 3, 0.55f, 77u) - 0.5f) * 0.14f;
    float hackle_zone = smoothstep(0.94f, 1.18f, canon_p.y + org_n);
    float saddle_zone = smoothstep(0.84f, 1.06f, canon_p.y + org_n) * smoothstep(0.12f, -0.14f, canon_p.z);
    float copper_mask = saturate(max(hackle_zone, saddle_zone * 0.85f));
    float micro_v = saturate(dot(o.albedo, float3(0.45f, 0.35f, 0.20f)) * 1.65f);
    float3 obsidian_chest = lerp(float3(0.012f, 0.011f, 0.012f), float3(0.048f, 0.035f, 0.026f), micro_v);
    float3 copper_hackle  = lerp(float3(0.18f, 0.046f, 0.008f), float3(0.76f, 0.32f, 0.055f), micro_v);
    return lerp(obsidian_chest, copper_hackle, copper_mask) * lerp(0.54f, 0.92f, o.ao);
}

// =============================================================================
// 1. Unified Compute: Proxy-Anchored Deformed Tracts + Neural Groom v3 MLPs
// =============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void cs_unified_tract_groom(
    uint3 tid : SV_DispatchThreadID,
    RWStructuredBuffer<UnifiedTractOut> g_tracts_rw
) {
    uint idx = tid.x;
    if (idx >= u_ug.counts.x) return;

    UnifiedTractAnchor a = g_anchors[idx];
    uint i0 = min(a.tri_verts_layer.x, u_ug.counts.y - 1u);
    uint i1 = min(a.tri_verts_layer.y, u_ug.counts.y - 1u);
    uint i2 = min(a.tri_verts_layer.z, u_ug.counts.y - 1u);

    DeformedVert v0 = g_def_verts[i0];
    DeformedVert v1 = g_def_verts[i1];
    DeformedVert v2 = g_def_verts[i2];
    float3 b = a.bary_bury.xyz;

    float3 root = v0.pos_u.xyz * b.x + v1.pos_u.xyz * b.y + v2.pos_u.xyz * b.z;
    float3 bn   = gr_safe_norm(v0.nrm_v.xyz * b.x + v1.nrm_v.xyz * b.y + v2.nrm_v.xyz * b.z, float3(0.0f, 1.0f, 0.0f));
    float3 e1   = v1.pos_u.xyz - v0.pos_u.xyz;
    float3 T    = gr_safe_norm(e1 - bn * dot(e1, bn), float3(0.0f, -1.0f, 0.0f));
    float3 B    = gr_safe_norm(cross(bn, T), float3(1.0f, 0.0f, 0.0f));
    float3 spine = gr_safe_norm(T * a.local_dir_arch.x + B * a.local_dir_arch.y + bn * max(0.0f, a.local_dir_arch.z), T);
    spine = gr_safe_norm(spine - bn * dot(spine, bn), T);

    float sp_scale = max(u_ug.shell_ctrl.z, 0.15f);
    float tr_scale = max(u_ug.neural_gains.w, 0.0f);
    float len_m = a.len_wid_flex_jit.x * sp_scale * tr_scale;
    float wid_m = a.len_wid_flex_jit.y * sp_scale * tr_scale;
    float flex  = saturate(a.len_wid_flex_jit.z);
    float arch  = a.local_dir_arch.w;
    float pilo  = saturate(v0.color0_prim.z * b.x + v1.color0_prim.z * b.y + v2.color0_prim.z * b.z);

    // 1a. GroomField-SIREN-MLP (direct reuse from groom_neural_v3.slang)
    if ((u_ug.counts.w & GROOM_FLAG_NEURAL_FIELD) != 0u) {
        float3 dna_g = float3(g_groom_weights[8u], g_groom_weights[9u], g_groom_weights[10u]);
        GroomFieldEval fe = gr_eval_field_siren_mlp(g_groom_weights, a.canon_u.xyz * 0.4f, bn, a.uv_v_meta.y, dna_g);
        float3 ft = gr_safe_norm(fe.flow_tangent - bn * dot(fe.flow_tangent, bn), spine);
        spine = gr_safe_norm(lerp(spine, ft, saturate(u_ug.neural_gains.x * 0.45f)), spine);
        len_m *= lerp(1.0f, fe.length_scale, 0.25f);
        pilo = saturate(pilo + fe.piloerection_gain * 0.25f);
    }

    // 1b. Neuroll/Quaffure-Dynamics-MLP (local TBN sway + guaranteed anti_clipping_lift >= 0)
    float3 side_v = gr_safe_norm(cross(bn, spine), B);
    float3 wind_v = u_ug.wind_time.xyz;
    float time_s = u_ug.wind_time.w;
    float phase = gr_hash01(idx ^ 0x9E3779B9u) * 6.28318f;
    float w1 = sin(time_s * 3.8f - dot(root, float3(4.5f, -3.2f, 9.5f)) + phase * 0.35f);
    float w2 = sin(time_s * 7.6f + dot(root, float3(11.0f, 6.0f, -14.0f)) + phase) * 0.42f;
    float gust = (0.60f + 0.40f * (w1 + w2) * 0.72f) * flex;

    float3 disp = float3(dot(wind_v, spine) * gust, (dot(wind_v, side_v) + w2 * length(wind_v) * 0.4f) * gust, max(0.0f, dot(wind_v, bn) * gust * 0.25f));
    if ((u_ug.counts.w & GROOM_FLAG_NEURAL_DYN) != 0u) {
        float rot_s = u_ug.bone_vel_rot.w;
        float3 jrot = float3(w1 * rot_s, w2 * rot_s, (w1 - w2) * 0.5f * rot_s);
        float3 wloc = float3(dot(wind_v, spine), dot(wind_v, side_v), dot(wind_v, bn)) * (0.70f + 0.50f * gust);
        GroomDynEval de = gr_eval_dynamics_mlp(g_groom_weights, u_ug.bone_vel_rot.xyz, jrot, wloc, 1.0f, clamp(1.0f - flex, 0.08f, 0.92f));
        float dgain = clamp(u_ug.neural_gains.y, 0.0f, 2.0f) * sp_scale;
        disp = disp * 0.35f + de.disp_tbn * (dgain * flex * 0.42f);
        disp.z = max(disp.z, de.anti_clipping_lift * dgain * 0.55f);
    }

    // 1c. 1:1 Inherited Surface Albedo + GroomLight-Residual-MLP (precomputed in CS -> 0 frag noise!)
    uint style_id = uint(u_ug.shell_ctrl.w + 0.5f);
    float3 base_c = eval_inherited_plumage_albedo(a.canon_u.xyz, float2(a.canon_u.w, a.uv_v_meta.x), style_id, pilo)
                  * a.len_wid_flex_jit.w;
    float3 lres = float3(0.0f);
    float3 V_tr = gr_safe_norm(u_ug.cam_pos_exp.xyz - root, float3(0.0f, 0.0f, 1.0f));
    float3 L_tr = gr_safe_norm(u_ug.light_dir_sun.xyz, float3(0.5f, 0.7f, 0.5f));
    float3 H_tr = gr_safe_norm(L_tr + V_tr, bn);
    if ((u_ug.counts.w & GROOM_FLAG_NEURAL_LIGHT) != 0u) {
        lres = gr_eval_light_residual_mlp(g_groom_weights, dot(bn, L_tr), dot(bn, V_tr), dot(spine, H_tr), dot(L_tr, V_tr), 0.72f, 0.85f, base_c)
             * u_ug.neural_gains.z;
    }
    if ((u_ug.counts.w & 128u) != 0u) {
        NnetBufStore bs = { g_nnet_feather };
        NnetMicroReliefOut mr = nnet_eval_micro_relief(bs, float2(a.canon_u.w, a.uv_v_meta.x) * 10.5f, 0.0f, 0.25f, 0.35f, 0.48f, 0.35f, 1.0f);
        NnetOpticsOut nop = nnet_eval_optics(bs, dot(bn, V_tr), dot(bn, L_tr), dot(spine, H_tr), 0.48f, 0.65f, 0.35f);
        base_c = saturate(base_c + mr.delta_albedo * (base_c + float3(0.06f))) * clamp(1.0f + mr.delta_ao, 0.72f, 1.18f);
        lres += nop.delta_spec * saturate(dot(bn, L_tr)) + base_c * nop.delta_sheen;
    }

    float bury = ((u_ug.counts.w & GROOM_FLAG_BURIED_ROOT) != 0u) ? (a.bary_bury.w * sp_scale) : 0.0f;
    UnifiedTractOut o;
    o.root_len     = float4(root, len_m);
    o.spine_wid    = float4(spine, wid_m);
    o.bn_arch      = float4(bn, arch);
    o.disp_bury    = float4(disp, bury);
    o.canon_u      = a.canon_u;
    o.uv_v_meta    = float4(a.uv_v_meta.x, a.len_wid_flex_jit.w, a.uv_v_meta.z, pilo);
    o.light_res_en = float4(lres, (tr_scale > 0.01f && a.uv_v_meta.w > 0.5f) ? 1.0f : 0.0f);
    o.pad0         = float4(base_c, 1.0f);
    g_tracts_rw[idx] = o;
}

// =============================================================================
// 2. Chick 3d 20-Layer Volumetric Down Shells + GroomLight + 1mm Eye Exclusion
// =============================================================================
struct UnifiedShellVSOut {
    float4 sv_pos    : SV_Position;
    float3 world_p   : TEXCOORD0;
    float3 world_n   : TEXCOORD1;
    float2 uv        : TEXCOORD2;
    float  layer_t   : TEXCOORD3;
    float  prim_id   : TEXCOORD4;
    float3 light_res : TEXCOORD5;
};

[shader("vertex")]
UnifiedShellVSOut vs_unified_down_shell(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    DeformedVert v = g_def_verts[vid];
    float scnt = max(float(u_ug.counts.z), 1.0f);
    float t = (float(iid) + 1.0f) / scnt;
    float is_down = (v.color0_prim.w < 0.5f) ? 1.0f : 0.0f;
    float3 n = gr_safe_norm(v.nrm_v.xyz, float3(0.0f, 1.0f, 0.0f));

    // Smooth vertex-level height taper near both 3D eye spheres + delicate baby beak
    float3 lp = v.pos_u.xyz - float3(u_ug.shell_ctrl.y, 0.0f, 0.0f);
    float d_eye = min(length(lp - u_ug.eye_left.xyz) - u_ug.eye_left.w,
                      length(lp - u_ug.eye_right.xyz) - u_ug.eye_right.w);
    float eye_taper  = smoothstep(0.0f, 0.0055f, d_eye);
    float beak_taper = 1.0f - smoothstep(0.084f, 0.094f, lp.z) * smoothstep(0.205f, 0.218f, lp.y);
    float h_scale = is_down * eye_taper * beak_taper;

    float h_max = max(u_ug.shell_ctrl.x, 0.008f);
    float3 p = v.pos_u.xyz + n * (t * h_max * h_scale) + float3(0.0f, -0.0020f * t * t * h_scale, 0.0f);

    float3 lres = float3(0.0f);
    if ((u_ug.counts.w & GROOM_FLAG_NEURAL_LIGHT) != 0u && h_scale > 0.01f) {
        float3 V = gr_safe_norm(u_ug.cam_pos_exp.xyz - p, float3(0.0f, 0.0f, 1.0f));
        float3 L = gr_safe_norm(u_ug.light_dir_sun.xyz, float3(0.5f, 0.7f, 0.5f));
        float3 T = gr_safe_norm(cross(n, float3(1.0f, 0.0f, 0.0f)), float3(0.0f, 0.0f, -1.0f));
        float3 H = gr_safe_norm(L + V, n);
        float3 down_alb = lerp(float3(0.72f, 0.44f, 0.05f), float3(1.00f, 0.80f, 0.18f), t);
        lres = gr_eval_light_residual_mlp(g_groom_weights, dot(n, L), dot(n, V), dot(T, H), dot(L, V),
                                          0.68f, lerp(0.55f, 1.0f, t), down_alb) * u_ug.neural_gains.z;
    }

    UnifiedShellVSOut o;
    o.sv_pos    = mul(u_ug.view_proj, float4(p, 1.0f));
    o.world_p   = p;
    o.world_n   = n;
    o.uv        = float2(v.pos_u.w, v.nrm_v.w);
    o.layer_t   = t;
    o.prim_id   = v.color0_prim.w;
    o.light_res = lres;
    return o;
}

[shader("fragment")]
float4 fs_unified_down_shell(UnifiedShellVSOut i) : SV_Target0 {
    if (i.prim_id > 0.5f) discard;
    // Strict 1.0 mm 3D eye sphere exclusion: ZERO texel of down touches either dark 3D eye!
    float3 lp = i.world_p - float3(u_ug.shell_ctrl.y, 0.0f, 0.0f);
    if (length(lp - u_ug.eye_left.xyz) < u_ug.eye_left.w ||
        length(lp - u_ug.eye_right.xyz) < u_ug.eye_right.w) {
        discard;
    }

    float t = i.layer_t;
    float2 uv_f = frac(i.uv * float2(26.0f, 22.0f) + float2(t * 0.08f, -t * 0.14f));
    float n1 = mk_fbm_tile(uv_f, int2(10, 10), 3, 0.58f, 311u);
    float n2 = mk_vnoise_tile(frac(i.uv * 68.0f), int2(16, 16), 509u);
    float tuft = saturate(n1 * 0.65f + n2 * 0.35f);
    float alpha = smoothstep(t * 0.78f, t * 0.78f + 0.24f, tuft) * (1.0f - t * 0.62f) * 0.52f;
    if (alpha < 0.02f) discard;

    float3 N = gr_safe_norm(i.world_n, float3(0.0f, 1.0f, 0.0f));
    float3 V = gr_safe_norm(u_ug.cam_pos_exp.xyz - i.world_p, float3(0.0f, 0.0f, 1.0f));
    float3 L = gr_safe_norm(u_ug.light_dir_sun.xyz, float3(0.5f, 0.7f, 0.5f));
    float ndl = saturate(dot(N, L) * 0.65f + 0.35f);
    float rim = pow(1.0f - saturate(dot(N, V)), 2.2f);
    float3 root_c = float3(0.72f, 0.44f, 0.05f);
    float3 tip_c  = float3(1.00f, 0.80f, 0.18f);
    float3 col = lerp(root_c, tip_c, t * 0.75f + tuft * 0.25f) * (ndl * 1.15f + 0.32f)
               + float3(1.00f, 0.78f, 0.22f) * rim * (0.45f + 0.55f * t)
               + i.light_res * (0.45f + 0.65f * t);
    return float4(pow(ug_agx_tonemap(col * u_ug.cam_pos_exp.w), 1.0f / 2.2f), alpha);
}

// =============================================================================
// 3. Adult/Juvenile/Hen/Rooster Mode 1 Ordered Tracts (Root-Dissolve + 1:1 Color)
// =============================================================================
struct UnifiedTractVSOut {
    float4 sv_pos    : SV_Position;
    float3 world_p   : TEXCOORD0;
    float3 body_n    : TEXCOORD1;
    float3 geom_n    : TEXCOORD2;
    float3 tang_s    : TEXCOORD3;
    float2 f_uv      : TEXCOORD4;
    float4 canon_u   : TEXCOORD5;
    float4 uv_v_meta : TEXCOORD6;
    float3 light_res : TEXCOORD7;
};

[shader("vertex")]
UnifiedTractVSOut vs_unified_tract(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    UnifiedTractOut tr = g_tracts_ro[iid];
    UnifiedTractVSOut o;
    if (tr.light_res_en.w < 0.5f) {
        o.sv_pos = float4(2.0f, 2.0f, 2.0f, 1.0f);
        o.world_p = float3(0.0f); o.body_n = float3(0.0f, 1.0f, 0.0f); o.geom_n = o.body_n;
        o.tang_s = float3(0.0f, -1.0f, 0.0f); o.f_uv = float2(0.0f);
        o.canon_u = float4(0.0f); o.uv_v_meta = float4(0.0f); o.light_res = float3(0.0f);
        return o;
    }

    const uint segs = 5u;
    float v = float(min(vid / 2u, segs)) / float(segs);
    float side = ((vid & 1u) == 0u) ? -1.0f : 1.0f;

    float3 root  = tr.root_len.xyz;
    float  len_m = tr.root_len.w;
    float3 spine = gr_safe_norm(tr.spine_wid.xyz, float3(0.0f, -1.0f, 0.0f));
    float  wid_m = tr.spine_wid.w;
    float3 bn    = gr_safe_norm(tr.bn_arch.xyz, float3(0.0f, 1.0f, 0.0f));
    float  arch  = clamp(tr.bn_arch.w, 0.01f, 0.07f);
    float  bury  = tr.disp_bury.w;

    float3 side_v = gr_safe_norm(cross(bn, spine), gr_safe_norm(cross(float3(0.0f, 1.0f, 0.0f), spine), float3(1.0f, 0.0f, 0.0f)));
    float3 lift_n = gr_safe_norm(cross(spine, side_v), bn);
    if (dot(lift_n, bn) < 0.0f) { lift_n = -lift_n; side_v = -side_v; }

    float3 sway_w = spine * tr.disp_bury.x + side_v * tr.disp_bury.y + bn * max(tr.disp_bury.z, 0.0f);
    float3 p0 = -bn * bury;
    float3 p1 = spine * (len_m * 0.50f) + lift_n * (len_m * arch * 0.14f + bury * 0.90f);
    float3 p2 = spine * len_m + lift_n * (len_m * arch * 0.04f);
    float omv = 1.0f - v;
    float3 ctr = (omv * omv) * p0 + (2.0f * omv * v) * p1 + (v * v) * p2 + sway_w * (v * v);

    float3 t_sp = gr_safe_norm(2.0f * omv * (p1 - p0) + 2.0f * v * (p2 - p1) + sway_w * (2.0f * v), spine);
    float3 n_v  = gr_safe_norm(cross(t_sp, side_v), bn);
    if (dot(n_v, bn) < 0.0f) n_v = -n_v;

    float prof = pow(max(sin(GROOM_PI * saturate(v)), 0.0f), 0.72f) * lerp(0.92f, 0.30f, v * v);
    float3 wp = root + ctr + side_v * (side * wid_m * 0.5f * prof) - n_v * (wid_m * 0.07f * sin(v * GROOM_PI));

    o.sv_pos    = mul(u_ug.view_proj, float4(wp, 1.0f));
    o.world_p   = wp;
    o.body_n    = bn;
    o.geom_n    = gr_safe_norm(n_v + side_v * (side * 0.14f), n_v);
    o.tang_s    = t_sp;
    o.f_uv      = float2(side * 0.5f + 0.5f, v);
    o.canon_u   = float4(tr.pad0.rgb, 1.0f);
    o.uv_v_meta = tr.uv_v_meta;
    o.light_res = tr.light_res_en.rgb;
    return o;
}

[shader("fragment")]
float4 fs_unified_tract(UnifiedTractVSOut i) : SV_Target0 {
    float2 uv = i.f_uv;
    float cx = abs(uv.x - 0.5f) * 2.0f;
    float barb_phase = (uv.y * 84.0f - cx * 38.0f) * GROOM_PI;
    float micro_barb = 0.5f + 0.5f * sin(barb_phase);
    float barb_notch = 0.5f + 0.5f * sin(uv.y * 46.0f + cx * 14.0f);
    // Smooth buried root-dissolve + finely barbed lanceolate edge + soft tip fade
    float root_fade = smoothstep(0.0f, 0.30f, uv.y);
    float tip_fade  = smoothstep(1.0f, 0.56f, uv.y);
    float edge_fade = smoothstep(1.0f, 0.44f + 0.12f * barb_notch, cx);
    float alpha = saturate(edge_fade * tip_fade * root_fade * 0.80f);
    if (alpha < 0.02f) discard;

    // 1:1 inherited surface albedo precomputed in CS (0 redundant frag noise!)
    float3 base_albedo = i.canon_u.rgb;
    float3 albedo = base_albedo * lerp(0.86f, 1.12f, uv.y) * lerp(0.76f, 1.16f, micro_barb);
    albedo = lerp(albedo, albedo * 1.16f + float3(0.012f), smoothstep(0.08f, 0.0f, cx) * 0.42f);

    float3 N = gr_safe_norm(lerp(i.geom_n, i.body_n, lerp(0.90f, 0.72f, uv.y)), i.body_n);
    float3 T = gr_safe_norm(i.tang_s, float3(0.0f, -1.0f, 0.0f));
    float3 V = gr_safe_norm(u_ug.cam_pos_exp.xyz - i.world_p, float3(0.0f, 0.0f, 1.0f));
    float3 L_key  = gr_safe_norm(u_ug.light_dir_sun.xyz, float3(0.5f, 0.7f, 0.5f));
    float3 L_fill = gr_safe_norm(u_ug.fill_dir_amb.xyz, float3(-0.6f, 0.36f, 0.54f));
    float3 L_rim  = gr_safe_norm(float3(-L_key.x * 0.75f, 0.58f, -L_key.z), float3(0.0f, 0.6f, -0.8f));

    float ndl_k = saturate(dot(N, L_key));
    float ndl_f = saturate(dot(N, L_fill));
    float ndv   = saturate(dot(N, V));
    float3 H_k  = gr_safe_norm(L_key + V, N);

    float kk = ahs_kajiya_kay_gloss(T, H_k, 0.34f);
    float3 sheen = (albedo * 0.42f + float3(0.055f, 0.038f, 0.020f)) * kk * (0.28f + 0.42f * ndl_k);
    float root_ao = lerp(0.32f, 1.00f, smoothstep(0.0f, 0.42f, uv.y));
    float rim = pow(1.0f - ndv, 2.6f) * saturate(dot(N, L_rim) * 0.55f + 0.45f);
    float3 sky_ibl = lerp(float3(0.18f, 0.15f, 0.12f), float3(0.26f, 0.28f, 0.32f), N.y * 0.5f + 0.5f) * u_ug.fill_dir_amb.w;

    float3 lit = albedo * (float3(1.12f, 1.02f, 0.88f) * ndl_k * u_ug.light_dir_sun.w
                         + float3(0.68f, 0.74f, 0.84f) * ndl_f * 0.34f
                         + sky_ibl) * root_ao
               + sheen
               + i.light_res * (0.55f + 0.45f * uv.y)
               + (albedo * 0.42f + float3(0.18f, 0.14f, 0.10f)) * rim * 0.34f;
    return float4(pow(ug_agx_tonemap(lit * u_ug.cam_pos_exp.w), 1.0f / 2.2f), alpha);
}
