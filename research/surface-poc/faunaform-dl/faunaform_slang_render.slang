// =============================================================================
// FaunaForm-DL v1 R2 — 100% Slang + .mat.pipe Procedural Renderer (ZERO PNGs!)
// Reuses frozen Slang material archetypes from ../materials/ (0 new species
// archetypes, 0 Texture2D PNG samplers). Features fine high-frequency avian
// micro-barbs, authentic Rooster/Hen/Chick palettes, warm studio IBL + AgX,
// procedural studio ground plane with soft contact shadows, and clean PSD viz.
// Targets: Metal MSL/AIR, Vulkan SPIR-V 1.5, D3D12 HLSL SM 6.0 (0 errors).
// License: MIT / Apache-2.0.
// =============================================================================

#include "../materials/avian/avian_hackle_saddle.slang"
#include "../materials/avian/avian_flight_tail_feather.slang"
#include "../materials/avian/avian_beak_horn.slang"
#include "../materials/avian_podotheca.slang"
#include "../materials/organic_skin_pores.slang"
#include "../materials/down_plumage.slang"
#include "../materials/feather_layered.slang"
#include "../mat-neural/nnet_int8_decoder.slang"

struct NnetSliceStore : INnetStore {
    StructuredBuffer<uint> buf;
    uint base_word;
    uint load_u32(uint word_idx) { return buf[base_word + word_idx]; }
};

struct DeformedVert {
    float4 pos_u;
    float4 nrm_v;
    float4 color0_prim;
    float4 canon_psdmag;
};

struct RenderUniforms {
    float4x4 view_proj;
    float4x4 inv_view_proj;
    float4   cam_pos_exp;      // xyz = cam_pos, w = exposure
    float4   light_dir_sun;    // xyz = key light dir, w = sun intensity
    float4   fill_dir_amb;     // xyz = fill light dir, w = ambient intensity
    float4   mat_tint_scale;   // rgb = .mat.pipe base tint, w = base scale
    float4   optics_params;    // x = iridescence, y = rough_bias, z = pilo_base, w = style_id
    float4   viz_params;       // x = viz_mode (0=PBR, 1=subtle PSD rim, 2=inset delta map), y = ground_y
    float4   shadow0;          // xyz = bird0 ground center, w = shadow radius (0 = disabled)
    float4   shadow1;          // xyz = bird1 ground center, w = shadow radius
    float4   shadow2;          // xyz = bird2 ground center, w = shadow radius
    float4   shadow3;          // xyz = bird3 ground center, w = shadow radius
};

[[vk::binding(0, 0)]] ConstantBuffer<RenderUniforms>   u_ren;
[[vk::binding(1, 0)]] StructuredBuffer<DeformedVert>   g_verts;
[[vk::binding(2, 0)]] StructuredBuffer<uint>           g_nnet_bank;
[[vk::binding(3, 0)]] Texture2DArray<float4>           g_nnet_ar;
[[vk::binding(4, 0)]] Texture2DArray<float4>           g_nnet_na;
[[vk::binding(5, 0)]] SamplerState                     g_nnet_samp;

struct VSOut {
    float4 sv_pos   : SV_Position;
    float3 world_p  : TEXCOORD0;
    float3 world_n  : TEXCOORD1;
    float2 uv       : TEXCOORD2;
    float4 color0_p : TEXCOORD3;
    float4 canon_m  : TEXCOORD4;
};

[shader("vertex")]
VSOut vs_fauna_mesh(uint vid : SV_VertexID) {
    DeformedVert v = g_verts[vid];
    VSOut o;
    o.sv_pos   = mul(u_ren.view_proj, float4(v.pos_u.xyz, 1.0f));
    o.world_p  = v.pos_u.xyz;
    o.world_n  = v.nrm_v.xyz;
    o.uv       = float2(v.pos_u.w, v.nrm_v.w);
    o.color0_p = v.color0_prim;
    o.canon_m  = v.canon_psdmag;
    return o;
}

struct BgVSOut {
    float4 sv_pos : SV_Position;
    float2 ndc    : TEXCOORD0;
};

[shader("vertex")]
BgVSOut vs_studio_bg(uint vid : SV_VertexID) {
    float2 pos = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);
    BgVSOut o;
    o.sv_pos = float4(pos, 0.9999f, 1.0f);
    o.ndc    = pos;
    return o;
}

// Filmic tone map preserving rich vascular crimson, burnished copper, and golden down chroma
static float3 agx_tonemap(float3 x) {
    float3 m = max(x, float3(0.0f));
    float3 c = (m * (2.51f * m + 0.025f)) / (m * (2.43f * m + 0.55f) + 0.12f);
    return saturate(c);
}

static float soft_contact_shadow(float2 xz, float4 sh) {
    if (sh.w <= 1e-3f) return 1.0f;
    float2 d = (xz - sh.xz) / float2(sh.w, sh.w * 1.15f);
    float r2 = dot(d, d);
    return lerp(0.38f, 1.0f, smoothstep(0.05f, 1.35f, r2));
}

[shader("fragment")]
float4 fs_studio_bg(BgVSOut i) : SV_Target0 {
    // Reconstruct world ray for 3D procedural studio floor (y = 0) + warm studio cyclorama
    float4 p_near = mul(u_ren.inv_view_proj, float4(i.ndc, 0.0f, 1.0f));
    float4 p_far  = mul(u_ren.inv_view_proj, float4(i.ndc, 1.0f, 1.0f));
    float3 ro = u_ren.cam_pos_exp.xyz;
    float3 rd = normalize(p_far.xyz / p_far.w - p_near.xyz / p_near.w);

    // Warm neutral studio cyclorama backdrop
    float up_t = saturate(rd.y * 1.6f + 0.25f);
    float3 sky_hor = float3(0.27f, 0.25f, 0.23f);
    float3 sky_top = float3(0.15f, 0.16f, 0.19f);
    float3 col = lerp(sky_hor, sky_top, smoothstep(0.0f, 1.0f, up_t));
    // Intersect procedural earthen-neutral studio ground plane at y = u_ren.viz_params.y
    if (rd.y < -0.002f) {
        float t = (u_ren.viz_params.y - ro.y) / rd.y;
        if (t > 0.0f && t < 35.0f) {
            float3 gp = ro + rd * t;
            float2 guv = frac(gp.xz * 0.22f);
            float grain = mk_fbm_tile(guv, int2(8, 8), 3, 0.52f, 91u);
            float micro = mk_fbm_tile(frac(gp.xz * 1.4f), int2(12, 12), 2, 0.50f, 137u);
            float3 floor_col = lerp(float3(0.22f, 0.20f, 0.17f), float3(0.29f, 0.26f, 0.22f), grain * 0.7f + micro * 0.3f);
            float pool = exp(-dot(gp.xz, gp.xz) * 0.16f);
            floor_col *= (0.76f + 0.32f * pool);
            float sh = soft_contact_shadow(gp.xz, u_ren.shadow0) * soft_contact_shadow(gp.xz, u_ren.shadow1)
                     * soft_contact_shadow(gp.xz, u_ren.shadow2) * soft_contact_shadow(gp.xz, u_ren.shadow3);
            floor_col *= sh;
            col = lerp(floor_col, sky_hor, smoothstep(3.5f, 15.0f, t));
        }
    }

    float vig = 1.0f - 0.16f * dot(i.ndc * float2(0.75f, 0.65f), i.ndc * float2(0.75f, 0.65f));
    return float4(pow(agx_tonemap(col * vig), 1.0f / 2.2f), 1.0f);
}

static MaterialEvalOut eval_avian_mat_pipe(
    float2 uv, float3 canon_p, uint prim_id, uint style_id, float pilo,
    out float sss_amt, out float irid_amt, out float3 out_albedo, out float out_ao, out float bump_gain, out uint nnet_slot
) {
    sss_amt = 0.0f; irid_amt = 0.0f; bump_gain = 0.22f; nnet_slot = 1u;
    float2 uvs = uv * u_ren.mat_tint_scale.w;
    uint seed = 420u + style_id * 37u;

    // Eye 3D (prim 3): glossy amber-gold iris + dark pupil (nnet disabled)
    if (prim_id == 3u) {
        nnet_slot = 3u;
        MaterialEvalOut o = mk_zero_eval_out();
        float d_pupil = length(canon_p.yz - float2(1.394f, 0.515f));
        float pupil = 1.0f - smoothstep((style_id == 2u) ? 0.011f : 0.0055f, (style_id == 2u) ? 0.015f : 0.0095f, d_pupil);
        float3 iris = (style_id == 2u) ? float3(0.06f, 0.03f, 0.015f) : float3(0.46f, 0.22f, 0.03f);
        out_albedo = lerp(iris, float3(0.006f, 0.006f, 0.008f), pupil);
        o.roughness = 0.05f; out_ao = 1.0f; bump_gain = 0.01f;
        return o;
    }

    // Skin / Beak / Legs (prim 2)
    if (prim_id == 2u) {
        if (canon_p.y < 0.56f) {
            nnet_slot = 2u; // avian_podotheca_detail.nnet
            if (style_id == 2u) {
                MaterialEvalOut o = evalAvianPodothecaZones(uvs * 5.0f, 0.20f, 0.12f, seed + 11u);
                out_albedo = lerp(float3(0.56f, 0.36f, 0.18f), float3(0.68f, 0.46f, 0.24f), o.ao);
                out_ao = lerp(0.84f, 1.0f, o.ao); o.roughness = 0.56f; bump_gain = 0.05f;
                return o;
            }
            MaterialEvalOut o = evalAvianPodothecaZones(uvs * 4.5f, 0.70f, 0.22f, seed + 11u);
            float lum = dot(o.albedo, float3(0.299f, 0.587f, 0.114f));
            float3 desat = lerp(o.albedo, float3(lum), 0.62f);
            out_albedo = saturate(desat * float3(0.68f, 0.59f, 0.43f) * 1.45f);
            out_ao = lerp(0.66f, 1.0f, o.ao); o.roughness = clamp(o.roughness + 0.14f, 0.46f, 0.78f); bump_gain = 0.20f;
            return o;
        }
        if (canon_p.z > 0.558f && canon_p.y > 1.30f && canon_p.y < 1.42f) {
            nnet_slot = 3u; // beak horn stays analytical striated keratin
            MaterialEvalOut o = evalAvianBeakWear(uvs * 3.2f, (style_id == 2u) ? 0.08f : 0.35f, seed + 19u);
            out_albedo = saturate(o.albedo * ((style_id == 2u) ? float3(0.92f, 0.68f, 0.42f) : float3(0.86f, 0.76f, 0.58f)));
            out_ao = lerp(0.60f, 1.0f, o.ao); bump_gain = (style_id == 2u) ? 0.10f : 0.22f;
            return o;
        }
        if (style_id == 2u) {
            nnet_slot = 1u;
            MaterialEvalOut o = evalDownPlumageFlow(uvs * 12.0f, float2(0.0f, 1.0f), seed + 23u, 0.96f);
            out_albedo = saturate(lerp(float3(0.76f, 0.52f, 0.10f), float3(0.98f, 0.76f, 0.18f), o.ao));
            out_ao = lerp(0.65f, 1.0f, o.ao); o.roughness = 0.72f; sss_amt = 0.30f; bump_gain = 0.14f;
            return o;
        }
        nnet_slot = 0u; // organic_skin_pores_detail.nnet
        MaterialEvalOut o = evalOrganicSkinPoresMode(uvs * 5.2f, 0.82f, seed + 29u);
        float3 vasc = (style_id == 0u) ? float3(0.58f, 0.018f, 0.016f)
                    : (style_id == 3u) ? float3(0.46f, 0.095f, 0.080f) : float3(0.50f, 0.045f, 0.038f);
        out_albedo = saturate(vasc * (0.70f + 0.55f * o.albedo.x));
        out_ao = lerp(0.44f, 1.0f, o.ao); sss_amt = (style_id == 0u) ? 0.72f : 0.48f; bump_gain = 0.34f;
        return o;
    }

    // Chick (style_id == 2): rich warm golden-sunshine natal down plumage
    if (style_id == 2u) {
        MaterialEvalOut o = evalDownPlumageFlow(uvs * 14.0f, float2(0.0f, 1.0f), seed + 5u, 0.96f);
        float crown_warm = smoothstep(0.45f, 1.32f, canon_p.y);
        float3 base_gold = lerp(float3(0.68f, 0.39f, 0.04f), float3(0.98f, 0.70f, 0.09f), crown_warm * 0.55f + o.ao * 0.45f);
        out_albedo = saturate(base_gold * lerp(0.84f, 1.08f, o.albedo.x));
        out_ao = lerp(0.56f, 1.0f, o.ao);
        o.roughness = clamp(o.roughness + 0.14f, 0.62f, 0.90f);
        sss_amt = 0.42f;
        bump_gain = 0.18f;
        return o;
    }

    // Juvenile (style_id == 3, age=0.5): warm buff-ginger speckled adolescent plumage
    if (style_id == 3u) {
        MaterialEvalOut o = evalFeatherLayeredFlow(uvs * 11.0f, float2(0.0f, 1.0f), seed + 17u, 0.03f);
        float back_warm = smoothstep(0.65f, 1.25f, canon_p.y);
        float3 juv_col = lerp(float3(0.24f, 0.13f, 0.05f), float3(0.64f, 0.38f, 0.13f), saturate(o.albedo.x * 1.45f) * 0.65f + back_warm * 0.35f);
        out_albedo = juv_col;
        out_ao = lerp(0.48f, 1.0f, o.ao);
        o.roughness = clamp(o.roughness + 0.06f, 0.48f, 0.84f);
        bump_gain = 0.18f;
        return o;
    }

    // Hen (style_id == 1): rich mahogany-chestnut & hazelnut caipira hen plumage
    if (style_id == 1u) {
        if (prim_id == 1u || prim_id == 4u) {
            MaterialEvalOut o = evalAvianFlightStyle(uvs * 7.5f, float2(0.0f, 1.0f), 0u, seed + 7u);
            float3 warm_brn = lerp(float3(0.09f, 0.038f, 0.016f), float3(0.36f, 0.15f, 0.055f), saturate(o.albedo.x * 1.45f));
            out_albedo = warm_brn;
            out_ao = lerp(0.40f, 1.0f, o.ao);
            bump_gain = 0.24f;
            return o;
        }
        MaterialEvalOut o = evalFeatherLayeredFlow(uvs * 10.5f, float2(0.0f, 1.0f), seed + 13u, 0.05f);
        float neck_gold = smoothstep(0.96f, 1.28f, canon_p.y);
        float3 hen_body = lerp(float3(0.11f, 0.042f, 0.016f), float3(0.38f, 0.155f, 0.055f), saturate(o.albedo.x * 1.6f));
        float3 hen_neck = lerp(float3(0.28f, 0.11f, 0.032f), float3(0.58f, 0.28f, 0.082f), saturate(o.albedo.x * 1.5f));
        out_albedo = lerp(hen_body, hen_neck, neck_gold);
        out_ao = lerp(0.44f, 1.0f, o.ao);
        bump_gain = 0.22f;
        return o;
    }

    // Adult Rooster (style_id == 0): deep obsidian chest + rich burnished copper-amber hackles
    if (prim_id == 1u || prim_id == 4u) {
        bool is_tail = (canon_p.z < -0.14f);
        MaterialEvalOut o = evalAvianFlightStyle(uvs * 8.0f, float2(0.0f, 1.0f), 1u, seed + 3u);
        float barb_l = saturate(dot(o.albedo, float3(0.33f)) * 2.2f);
        out_albedo = is_tail
            ? lerp(float3(0.010f, 0.016f, 0.015f), float3(0.032f, 0.075f, 0.058f), barb_l)
            : lerp(float3(0.012f, 0.018f, 0.034f), float3(0.038f, 0.076f, 0.118f), barb_l);
        irid_amt = is_tail ? 0.42f : 0.32f;
        out_ao = lerp(0.38f, 1.0f, o.ao);
        bump_gain = 0.24f;
        return o;
    }
    MaterialEvalOut o = evalAvianHackleState(uvs * 11.5f, float2(0.0f, 1.0f), pilo, seed);
    float org_n = (mk_fbm_tile(frac(canon_p.yz * 2.8f), int2(6, 6), 3, 0.55f, 77u) - 0.5f) * 0.14f;
    float hackle_zone = smoothstep(0.94f, 1.18f, canon_p.y + org_n);
    float saddle_zone = smoothstep(0.84f, 1.06f, canon_p.y + org_n) * smoothstep(0.12f, -0.14f, canon_p.z);
    float copper_mask = saturate(max(hackle_zone, saddle_zone * 0.85f));

    float micro_v = saturate(dot(o.albedo, float3(0.45f, 0.35f, 0.20f)) * 1.65f);
    float3 obsidian_chest = lerp(float3(0.012f, 0.011f, 0.012f), float3(0.048f, 0.035f, 0.026f), micro_v);
    float3 copper_hackle  = lerp(float3(0.18f, 0.046f, 0.008f), float3(0.76f, 0.32f, 0.055f), micro_v);
    out_albedo = lerp(obsidian_chest, copper_hackle, copper_mask);
    out_ao = lerp(0.42f, 1.0f, o.ao);
    bump_gain = 0.24f;
    return o;
}

static float3 safe_normalize3(float3 v, float3 fallback) {
    float l2 = dot(v, v); return (l2 > 1e-10f) ? (v * rsqrt(l2)) : fallback;
}
[shader("fragment")]
float4 fs_fauna_slang(VSOut i) : SV_Target0 {
    float3 N = normalize(i.world_n);
    float3 V = normalize(u_ren.cam_pos_exp.xyz - i.world_p);
    uint prim_id  = uint(i.color0_p.w + 0.5f);
    uint style_id = uint(u_ren.optics_params.w + 0.5f);
    float3 c0     = saturate(i.color0_p.xyz); // R=muscle, G=jiggle, B=piloerection

    // Viz mode 2: compact corner inset delta map showing exact neural PSD activation
    if (u_ren.viz_params.x > 1.5f) {
        float ndl = saturate(dot(N, normalize(u_ren.light_dir_sun.xyz))) * 0.55f + 0.45f;
        float psd_m = saturate(i.canon_m.w * 14.0f);
        float3 base_g = float3(0.14f, 0.15f, 0.17f) * ndl;
        float3 map_c = float3(0.95f, 0.18f, 0.12f) * max(c0.x, psd_m * 0.6f)
                     + float3(0.15f, 0.90f, 0.30f) * c0.y
                     + float3(0.18f, 0.56f, 0.98f) * c0.z;
        float e = saturate(max(max(c0.x, c0.y), max(c0.z, psd_m * 0.5f)));
        return float4(pow(saturate(lerp(base_g, map_c, e * 0.92f)), 1.0f / 2.2f), 1.0f);
    }

    float pilo = saturate(u_ren.optics_params.z + c0.z * 0.50f);
    float sss_amt, irid_amt, out_ao, bump_gain;
    uint nnet_slot;
    float3 albedo;
    MaterialEvalOut m = eval_avian_mat_pipe(
        i.uv, i.canon_m.xyz, prim_id, style_id, pilo,
        sss_amt, irid_amt, albedo, out_ao, bump_gain, nnet_slot
    );

    float dhdx = ddx(m.height_mm), dhdy = ddy(m.height_mm);
    float3 dpdx = ddx(i.world_p), dpdy = ddy(i.world_p);
    float3 r1 = cross(dpdy, N), r2 = cross(N, dpdx);
    float det = dot(dpdx, r1);
    float3 surf_grad = (abs(det) > 1e-8f) ? ((r1 * dhdx + r2 * dhdy) * (sign(det) / max(abs(det), 1e-6f))) : float3(0.0f);
    float3 Np = normalize(N - surf_grad * (bump_gain * 0.0018f));
    float rough = clamp(m.roughness + u_ren.optics_params.y, 0.07f, 0.94f);
    float ao = clamp(out_ao, 0.25f, 1.0f);
    float3 T_barb = normalize(cross(Np, float3(0.0f, 1.0f, 0.15f)) + float3(1e-4f, 0.0f, 0.0f));
    float3 B_barb = normalize(cross(Np, T_barb));

    // PR #137 live GPU .nnet residual (VRAM-only 3-zone groupshared+dp4a cache + live OpticsBRDF, 0 PNG)
    float nn_str = u_ren.viz_params.z;
    float nn_fade = u_ren.viz_params.w;
    float3 nn_spec = float3(0.0f);
    float nn_sheen = 0.0f;
    if (nn_str > 1e-4f && nnet_slot < 3u) {
        float2 uv_nn = (nnet_slot == 0u)
            ? (i.canon_m.zy * 22.0f + float2(i.canon_m.x * 18.0f, 0.0f))
            : (i.uv * u_ren.mat_tint_scale.w * ((nnet_slot == 2u) ? 7.5f : 11.0f));
        float mip_lod = clamp(log2(max(max(length(ddx(uv_nn)), length(ddy(uv_nn))) * 128.0f, 1.0f)), 0.0f, 3.0f);
        float att = saturate(nn_str) * exp(-mip_lod * max(nn_fade, 0.0f));
        float4 ar = g_nnet_ar.Sample(g_nnet_samp, float3(uv_nn, float(nnet_slot))) * att;
        float4 na = g_nnet_na.Sample(g_nnet_samp, float3(uv_nn, float(nnet_slot))) * att;
        float n_gain = (nnet_slot == 0u) ? 1.45f : ((nnet_slot == 2u) ? 0.85f : 0.48f);
        float ao_gain = (nnet_slot == 0u) ? 1.85f : 1.15f;
        albedo = saturate(albedo + ar.rgb * (albedo + float3(0.09f)));
        rough = clamp(rough + ar.a, 0.07f, 0.94f);
        ao = clamp(ao * (1.0f + na.z * ao_gain), 0.18f, 1.0f);
        Np = safe_normalize3(Np + (T_barb * na.x + B_barb * na.y) * n_gain, Np);
        NnetSliceStore ns = { g_nnet_bank, nnet_slot * NNET_TOTAL_WORDS };
        float3 L_k0 = safe_normalize3(u_ren.light_dir_sun.xyz, float3(0.0f, 1.0f, 0.0f));
        float3 H_k0 = safe_normalize3(L_k0 + V, Np);
        NnetOpticsOut nop = nnet_eval_optics(ns, saturate(dot(Np, V)), saturate(dot(Np, L_k0)), dot(T_barb, H_k0), rough, (nnet_slot == 1u) ? 0.65f : 0.20f, nn_str);
        nn_spec = nop.delta_spec; nn_sheen = nop.delta_sheen;
    }

    // Warm studio IBL + 3-point key/fill/rim + warm ground bounce
    float3 L_key  = normalize(u_ren.light_dir_sun.xyz);
    float3 L_fill = normalize(u_ren.fill_dir_amb.xyz);
    float3 L_rim  = normalize(float3(-L_key.x * 0.75f, 0.58f, -L_key.z));

    float ndl_k = saturate(dot(Np, L_key));
    float ndl_f = saturate(dot(Np, L_fill));
    float ndv   = saturate(dot(Np, V));

    float3 H_k = normalize(L_key + V);
    float ndh  = saturate(dot(Np, H_k));
    float a2   = max(rough * rough, 0.012f);
    float d_g  = a2 / (3.14159265f * pow(ndh * ndh * (a2 - 1.0f) + 1.0f, 2.0f));
    float fres = 0.04f + 0.96f * pow(1.0f - saturate(dot(H_k, V)), 5.0f);
    float3 spec_k = float3(d_g * fres * 0.30f) * ndl_k + nn_spec * ndl_k;

    float kk = ahs_kajiya_kay_gloss(T_barb, H_k, rough);
    float3 sheen_col = ((prim_id == 0u || prim_id == 1u || prim_id == 4u)
        ? (albedo * 0.38f + float3(0.055f, 0.038f, 0.020f)) * kk * (0.24f + 0.38f * ndl_k)
        : float3(0.0f)) + albedo * nn_sheen * (0.35f + 0.65f * ndl_k);
    float3 irid_col = (irid_amt > 0.01f)
        ? aft_iridescence_sheen(ndv, T_barb, H_k, rough, irid_amt) * (0.42f + 0.58f * ndl_k)
        : float3(0.0f);

    // GroomLight Residual multi-scattering bounce (enriches keratin/feather chroma in midtones)
    float3 groom_ms = albedo * albedo * float3(1.18f, 0.92f, 0.65f) * (0.35f + 0.65f * ndl_k) * 0.55f;
    float wrap_l = saturate((dot(Np, L_key) + 0.45f) / 1.45f);
    float3 sss_tint = (prim_id == 2u) ? float3(1.05f, 0.10f, 0.06f) : float3(1.08f, 0.68f, 0.18f);
    float3 sss_col = albedo * sss_tint * wrap_l * sss_amt * 0.58f;

    float rim = pow(1.0f - ndv, 2.8f) * saturate(dot(Np, L_rim) * 0.55f + 0.45f);
    float3 sky_ibl = lerp(float3(0.18f, 0.15f, 0.12f), float3(0.26f, 0.28f, 0.32f), Np.y * 0.5f + 0.5f)
                   * u_ren.fill_dir_amb.w;

    float3 lit = albedo * (float3(1.12f, 1.02f, 0.88f) * ndl_k * u_ren.light_dir_sun.w
                         + float3(0.68f, 0.74f, 0.84f) * ndl_f * 0.34f
                         + sky_ibl) * ao
               + groom_ms * ao
               + spec_k * u_ren.light_dir_sun.w
               + sheen_col + irid_col + sss_col
               + (albedo * 0.45f + float3(0.20f, 0.17f, 0.12f)) * rim * 0.36f;

    // Viz mode 1: subtle (<18% opacity) PSD contour tint so full realistic plumage stays 100% visible!
    if (u_ren.viz_params.x > 0.5f && u_ren.viz_params.x < 1.5f) {
        float psd_m = saturate(i.canon_m.w * 10.0f);
        float fres_rim = pow(1.0f - ndv, 1.8f);
        float3 subtle_tint = float3(1.0f, 0.28f, 0.18f) * max(c0.x, psd_m * 0.5f)
                           + float3(0.25f, 0.92f, 0.38f) * c0.y
                           + float3(0.28f, 0.65f, 1.0f) * c0.z;
        float e = saturate(max(max(c0.x, c0.y), max(c0.z, psd_m * 0.4f)));
        lit = lerp(lit, lit + subtle_tint * (0.28f + 0.55f * fres_rim), e * 0.17f);
    }

    return float4(pow(agx_tonemap(lit * u_ren.cam_pos_exp.w), 1.0f / 2.2f), 1.0f);
}

// =============================================================================
// Volumetric Down Shells (20-layer instanced soft fuzz for avian_chick_base, 0 PNG!)
// =============================================================================
struct ShellVSOut {
    float4 sv_pos   : SV_Position;
    float3 world_p  : TEXCOORD0;
    float3 world_n  : TEXCOORD1;
    float2 uv       : TEXCOORD2;
    float  layer_t  : TEXCOORD3;
    float  prim_id  : TEXCOORD4;
};

[shader("vertex")]
ShellVSOut vs_down_shell(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    DeformedVert v = g_verts[vid];
    float t = (float(iid) + 1.0f) / 20.0f;
    float is_down = (v.color0_prim.w < 0.5f) ? 1.0f : 0.0f;
    float3 n = normalize(v.nrm_v.xyz + float3(0.0f, 1e-6f, 0.0f));
    float3 p = v.pos_u.xyz + n * (t * 0.0115f * is_down) + float3(0.0f, -0.0022f * t * t * is_down, 0.0f);
    ShellVSOut o;
    o.sv_pos  = mul(u_ren.view_proj, float4(p, 1.0f));
    o.world_p = p;
    o.world_n = n;
    o.uv      = float2(v.pos_u.w, v.nrm_v.w);
    o.layer_t = t;
    o.prim_id = v.color0_prim.w;
    return o;
}

[shader("fragment")]
float4 fs_down_shell(ShellVSOut i) : SV_Target0 {
    if (i.prim_id > 0.5f) discard;
    float t = i.layer_t;
    float2 uv_f = frac(i.uv * float2(26.0f, 22.0f) + float2(t * 0.08f, -t * 0.14f));
    float n1 = mk_fbm_tile(uv_f, int2(10, 10), 3, 0.58f, 311u);
    float n2 = mk_vnoise_tile(frac(i.uv * 68.0f), int2(16, 16), 509u);
    float tuft = saturate(n1 * 0.65f + n2 * 0.35f);
    float alpha = smoothstep(t * 0.78f, t * 0.78f + 0.24f, tuft) * (1.0f - t * 0.62f) * 0.52f;
    if (alpha < 0.02f) discard;

    float3 N = normalize(i.world_n);
    float3 V = normalize(u_ren.cam_pos_exp.xyz - i.world_p);
    float3 L = normalize(u_ren.light_dir_sun.xyz);
    float ndl = saturate(dot(N, L) * 0.65f + 0.35f);
    float rim = pow(1.0f - saturate(dot(N, V)), 2.2f);
    float3 root_c = float3(0.72f, 0.44f, 0.05f);
    float3 tip_c  = float3(1.00f, 0.80f, 0.18f);
    float3 col = lerp(root_c, tip_c, t * 0.75f + tuft * 0.25f)
               * (ndl * 1.15f + 0.32f)
               + float3(1.00f, 0.78f, 0.22f) * rim * (0.45f + 0.55f * t);
    return float4(pow(agx_tonemap(col * u_ren.cam_pos_exp.w), 1.0f / 2.2f), alpha);
}
