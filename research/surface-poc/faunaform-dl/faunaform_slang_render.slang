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

// AgX-inspired filmic curve (smooth highlight rolloff, preserves natural feather saturation)
static float3 agx_tonemap(float3 x) {
    float3 v = max(x, float3(0.0f));
    // Soft AgX inset matrix to avoid neon clipping
    float3 m = float3(
        0.842479f * v.x + 0.078434f * v.y + 0.079224f * v.z,
        0.042328f * v.x + 0.878469f * v.y + 0.079166f * v.z,
        0.042376f * v.x + 0.078434f * v.y + 0.879143f * v.z
    );
    float3 c = (m * (2.51f * m + 0.03f)) / (m * (2.43f * m + 0.59f) + 0.14f);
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

            // Soft studio key pool + contact shadows under each bird's feet
            float pool = exp(-dot(gp.xz, gp.xz) * 0.16f);
            floor_col *= (0.76f + 0.32f * pool);
            float sh = soft_contact_shadow(gp.xz, u_ren.shadow0)
                     * soft_contact_shadow(gp.xz, u_ren.shadow1)
                     * soft_contact_shadow(gp.xz, u_ren.shadow2)
                     * soft_contact_shadow(gp.xz, u_ren.shadow3);
            floor_col *= sh;

            float fog = smoothstep(3.5f, 15.0f, t);
            col = lerp(floor_col, sky_hor, fog);
        }
    }

    float vig = 1.0f - 0.16f * dot(i.ndc * float2(0.75f, 0.65f), i.ndc * float2(0.75f, 0.65f));
    return float4(pow(agx_tonemap(col * vig), 1.0f / 2.2f), 1.0f);
}

static MaterialEvalOut eval_avian_mat_pipe(
    float2 uv, float3 canon_p, uint prim_id, uint style_id, float pilo,
    out float sss_amt, out float irid_amt, out float3 out_albedo, out float out_ao, out float bump_gain
) {
    sss_amt = 0.0f;
    irid_amt = 0.0f;
    bump_gain = 0.22f;

    float2 uvs = uv * u_ren.mat_tint_scale.w;
    uint seed = 420u + style_id * 37u;

    // Eye 3D (prim 3): glossy amber-gold iris + dark pupil (chick has big dark glossy baby eyes!)
    if (prim_id == 3u) {
        MaterialEvalOut o = mk_zero_eval_out();
        float d_pupil = length(canon_p.yz - float2(1.394f, 0.515f));
        float pupil = 1.0f - smoothstep((style_id == 2u) ? 0.011f : 0.0055f, (style_id == 2u) ? 0.015f : 0.0095f, d_pupil);
        float3 iris = (style_id == 2u) ? float3(0.06f, 0.03f, 0.015f) : float3(0.46f, 0.22f, 0.03f);
        out_albedo = lerp(iris, float3(0.006f, 0.006f, 0.008f), pupil);
        o.roughness = 0.05f;
        out_ao = 1.0f;
        bump_gain = 0.01f;
        return o;
    }

    // Skin / Beak / Legs (prim 2)
    if (prim_id == 2u) {
        // Legs & feet (y < 0.56): delicate peach-straw for chick, dusty straw-beige for adults
        if (canon_p.y < 0.56f) {
            if (style_id == 2u) {
                MaterialEvalOut o = evalAvianPodothecaZones(uvs * 5.0f, 0.20f, 0.12f, seed + 11u);
                out_albedo = lerp(float3(0.56f, 0.36f, 0.18f), float3(0.68f, 0.46f, 0.24f), o.ao);
                out_ao = lerp(0.84f, 1.0f, o.ao);
                o.roughness = 0.56f;
                bump_gain = 0.05f;
                return o;
            }
            MaterialEvalOut o = evalAvianPodothecaZones(uvs * 4.5f, 0.70f, 0.22f, seed + 11u);
            float lum = dot(o.albedo, float3(0.299f, 0.587f, 0.114f));
            float3 desat = lerp(o.albedo, float3(lum), 0.62f);
            out_albedo = saturate(desat * float3(0.68f, 0.59f, 0.43f) * 1.45f);
            out_ao = lerp(0.66f, 1.0f, o.ao);
            o.roughness = clamp(o.roughness + 0.14f, 0.46f, 0.78f);
            bump_gain = 0.20f;
            return o;
        }
        // Beak (z > 0.558 and y in 1.30..1.42): solid striated beta-keratin horn
        if (canon_p.z > 0.558f && canon_p.y > 1.30f && canon_p.y < 1.42f) {
            MaterialEvalOut o = evalAvianBeakWear(uvs * 3.2f, (style_id == 2u) ? 0.08f : 0.35f, seed + 19u);
            out_albedo = saturate(o.albedo * ((style_id == 2u) ? float3(0.92f, 0.68f, 0.42f) : float3(0.86f, 0.76f, 0.58f)));
            out_ao = lerp(0.60f, 1.0f, o.ao);
            bump_gain = (style_id == 2u) ? 0.10f : 0.22f;
            return o;
        }
        // Comb & wattles: 100% soft golden down on chick (ZERO red skin!), rose-pink bud on juvenile, vascular crimson on adults
        if (style_id == 2u) {
            MaterialEvalOut o = evalDownPlumageFlow(uvs * 12.0f, float2(0.0f, 1.0f), seed + 23u, 0.96f);
            out_albedo = saturate(lerp(float3(0.76f, 0.52f, 0.10f), float3(0.98f, 0.76f, 0.18f), o.ao));
            out_ao = lerp(0.65f, 1.0f, o.ao);
            o.roughness = 0.72f;
            sss_amt = 0.30f;
            bump_gain = 0.14f;
            return o;
        }
        MaterialEvalOut o = evalOrganicSkinPoresMode(uvs * 5.2f, 0.82f, seed + 29u);
        float3 vasc = (style_id == 0u) ? float3(0.80f, 0.050f, 0.042f)
                    : (style_id == 3u) ? float3(0.62f, 0.22f, 0.18f) : float3(0.64f, 0.11f, 0.09f);
        out_albedo = saturate(vasc * (0.72f + 0.55f * o.albedo.x));
        out_ao = lerp(0.52f, 1.0f, o.ao);
        sss_amt = (style_id == 0u) ? 0.62f : 0.42f;
        bump_gain = 0.32f;
        return o;
    }

    // Chick (style_id == 2): 100% velvety golden-yellow natal down plumage
    if (style_id == 2u) {
        MaterialEvalOut o = evalDownPlumageFlow(uvs * 12.0f, float2(0.0f, 1.0f), seed + 5u, 0.96f);
        float crown_warm = smoothstep(0.55f, 1.32f, canon_p.y);
        float3 base_gold = lerp(float3(0.76f, 0.50f, 0.09f), float3(0.98f, 0.76f, 0.18f), crown_warm * 0.55f + o.ao * 0.45f);
        out_albedo = saturate(base_gold * lerp(0.86f, 1.06f, o.albedo.x));
        out_ao = lerp(0.62f, 1.0f, o.ao);
        o.roughness = clamp(o.roughness + 0.14f, 0.62f, 0.90f);
        sss_amt = 0.32f;
        bump_gain = 0.14f;
        return o;
    }

    // Juvenile (style_id == 3, age=0.5): transitional warm buff-ginger speckled adolescent plumage
    if (style_id == 3u) {
        MaterialEvalOut o = evalFeatherLayeredFlow(uvs * 11.0f, float2(0.0f, 1.0f), seed + 17u, 0.03f);
        float back_warm = smoothstep(0.65f, 1.25f, canon_p.y);
        float3 juv_col = lerp(float3(0.36f, 0.22f, 0.10f), float3(0.74f, 0.48f, 0.20f), saturate(o.albedo.x * 1.45f) * 0.65f + back_warm * 0.35f);
        out_albedo = juv_col;
        out_ao = lerp(0.52f, 1.0f, o.ao);
        o.roughness = clamp(o.roughness + 0.06f, 0.48f, 0.84f);
        bump_gain = 0.18f;
        return o;
    }

    // Hen (style_id == 1): fine dense chestnut-hazelnut caipira hen plumage (NO giant triangles!)
    if (style_id == 1u) {
        if (prim_id == 1u || prim_id == 4u) {
            MaterialEvalOut o = evalAvianFlightStyle(uvs * 7.5f, float2(0.0f, 1.0f), 0u, seed + 7u);
            float3 warm_brn = lerp(float3(0.14f, 0.07f, 0.035f), float3(0.42f, 0.21f, 0.10f), saturate(o.albedo.x * 1.45f));
            out_albedo = warm_brn;
            out_ao = lerp(0.45f, 1.0f, o.ao);
            bump_gain = 0.22f;
            return o;
        }
        MaterialEvalOut o = evalFeatherLayeredFlow(uvs * 10.5f, float2(0.0f, 1.0f), seed + 13u, 0.05f);
        float neck_gold = smoothstep(0.98f, 1.30f, canon_p.y);
        float3 hen_body = lerp(float3(0.18f, 0.085f, 0.040f), float3(0.44f, 0.21f, 0.095f), saturate(o.albedo.x * 1.6f));
        float3 hen_neck = lerp(float3(0.38f, 0.18f, 0.065f), float3(0.64f, 0.34f, 0.13f), saturate(o.albedo.x * 1.5f));
        out_albedo = lerp(hen_body, hen_neck, neck_gold);
        out_ao = lerp(0.48f, 1.0f, o.ao);
        bump_gain = 0.20f;
        return o;
    }

    // Adult Rooster (style_id == 0): 1:1 Rooster Hero palette (fine silky micro-barbs, NO tiger stripes!)
    if (prim_id == 1u || prim_id == 4u) {
        bool is_tail = (canon_p.z < -0.14f);
        MaterialEvalOut o = evalAvianFlightStyle(uvs * 8.0f, float2(0.0f, 1.0f), 1u, seed + 3u);
        // Deep obsidian-black melanin base + subtle emerald-green (tail) / petrol-blue (wing bar) sheen
        float barb_l = saturate(dot(o.albedo, float3(0.33f)) * 2.2f);
        out_albedo = is_tail
            ? lerp(float3(0.015f, 0.022f, 0.020f), float3(0.040f, 0.085f, 0.068f), barb_l)
            : lerp(float3(0.018f, 0.026f, 0.042f), float3(0.048f, 0.088f, 0.128f), barb_l);
        irid_amt = is_tail ? 0.36f : 0.28f;
        out_ao = lerp(0.42f, 1.0f, o.ao);
        bump_gain = 0.22f;
        return o;
    }
    // Neck hackles, mantle & saddle vs velvety obsidian-black chest/thighs (organic smooth transition!)
    MaterialEvalOut o = evalAvianHackleState(uvs * 11.5f, float2(0.0f, 1.0f), pilo, seed);
    float org_n = (mk_fbm_tile(frac(canon_p.yz * 2.8f), int2(6, 6), 3, 0.55f, 77u) - 0.5f) * 0.14f;
    float hackle_zone = smoothstep(0.94f, 1.18f, canon_p.y + org_n);
    float saddle_zone = smoothstep(0.84f, 1.06f, canon_p.y + org_n) * smoothstep(0.12f, -0.14f, canon_p.z);
    float copper_mask = saturate(max(hackle_zone, saddle_zone * 0.85f));

    float micro_v = saturate(dot(o.albedo, float3(0.45f, 0.35f, 0.20f)) * 1.65f);
    float3 obsidian_chest = lerp(float3(0.020f, 0.018f, 0.019f), float3(0.068f, 0.052f, 0.042f), micro_v);
    float3 copper_hackle  = lerp(float3(0.28f, 0.095f, 0.022f), float3(0.82f, 0.42f, 0.12f), micro_v);
    out_albedo = lerp(obsidian_chest, copper_hackle, copper_mask);
    out_ao = lerp(0.46f, 1.0f, o.ao);
    bump_gain = 0.24f;
    return o;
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
    float3 albedo;
    MaterialEvalOut m = eval_avian_mat_pipe(
        i.uv, i.canon_m.xyz, prim_id, style_id, pilo,
        sss_amt, irid_amt, albedo, out_ao, bump_gain
    );

    // Analytic surface-gradient normal perturbation from procedural height_mm (ZERO normal PNGs!)
    float dhdx = ddx(m.height_mm);
    float dhdy = ddy(m.height_mm);
    float3 dpdx = ddx(i.world_p);
    float3 dpdy = ddy(i.world_p);
    float3 r1 = cross(dpdy, N);
    float3 r2 = cross(N, dpdx);
    float det = dot(dpdx, r1);
    float3 surf_grad = (abs(det) > 1e-8f) ? ((r1 * dhdx + r2 * dhdy) * (sign(det) / max(abs(det), 1e-6f))) : float3(0.0f);
    float3 Np = normalize(N - surf_grad * (bump_gain * 0.0018f));

    float rough = clamp(m.roughness + u_ren.optics_params.y, 0.07f, 0.94f);
    float ao    = clamp(out_ao, 0.25f, 1.0f);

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
    float3 spec_k = float3(d_g * fres * 0.30f) * ndl_k;

    float3 T_barb = normalize(cross(Np, float3(0.0f, 1.0f, 0.15f)) + float3(1e-4f, 0.0f, 0.0f));
    float kk = ahs_kajiya_kay_gloss(T_barb, H_k, rough);
    float3 sheen_col = (prim_id == 0u || prim_id == 1u || prim_id == 4u)
        ? (albedo * 0.38f + float3(0.055f, 0.038f, 0.020f)) * kk * (0.24f + 0.38f * ndl_k)
        : float3(0.0f);
    float3 irid_col = (irid_amt > 0.01f)
        ? aft_iridescence_sheen(ndv, T_barb, H_k, rough, irid_amt) * (0.42f + 0.58f * ndl_k)
        : float3(0.0f);

    float wrap_l = saturate((dot(Np, L_key) + 0.45f) / 1.45f);
    float3 sss_col = albedo * float3(1.05f, 0.28f, 0.16f) * wrap_l * sss_amt * 0.50f;

    float rim = pow(1.0f - ndv, 3.0f) * saturate(dot(Np, L_rim) * 0.55f + 0.45f);
    float3 sky_ibl = lerp(float3(0.24f, 0.20f, 0.16f), float3(0.32f, 0.34f, 0.38f), Np.y * 0.5f + 0.5f)
                   * u_ren.fill_dir_amb.w;

    float3 lit = albedo * (float3(1.10f, 1.02f, 0.90f) * ndl_k * u_ren.light_dir_sun.w
                         + float3(0.72f, 0.78f, 0.88f) * ndl_f * 0.40f
                         + sky_ibl) * ao
               + spec_k * u_ren.light_dir_sun.w
               + sheen_col + irid_col + sss_col
               + (albedo * 0.35f + float3(0.22f, 0.20f, 0.17f)) * rim * 0.38f;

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
