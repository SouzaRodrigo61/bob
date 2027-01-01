// =============================================================================
// FaunaForm-DL v1 — 100% Slang + .mat.pipe Procedural Renderer (ZERO PNGs!)
// Reuses frozen Slang material archetypes from ../materials/ (0 new species
// archetypes, 0 Texture2D PNG samplers). Compiles to Metal, SPIR-V, and HLSL.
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
    float4   cam_pos_exp;      // xyz = cam_pos, w = exposure
    float4   light_dir_sun;    // xyz = key light dir, w = sun intensity
    float4   fill_dir_amb;     // xyz = fill light dir, w = ambient intensity
    float4   mat_tint_scale;   // rgb = .mat.pipe base tint, w = base scale
    float4   optics_params;    // x = iridescence, y = rough_bias, z = pilo_base, w = style_id (0=rooster,1=hen,2=chick)
    float4   viz_params;       // x = heatmap_mode (0=PBR, 1=PSD overlay), y = ground_y, z = world_x, w = radius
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

// Studio backdrop & ground plane (full-screen triangle, 0 PNGs)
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

static float3 aces_tonemap(float3 x) {
    const float a = 2.51f, b = 0.03f, c = 2.43f, d = 0.59f, e = 0.14f;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

[shader("fragment")]
float4 fs_studio_bg(BgVSOut i) : SV_Target0 {
    float gy = saturate(i.ndc.y * 0.5f + 0.5f);
    float3 low  = float3(0.11f, 0.12f, 0.14f);
    float3 mid  = float3(0.17f, 0.19f, 0.22f);
    float3 high = float3(0.24f, 0.27f, 0.31f);
    float3 col  = (gy < 0.36f) ? lerp(low, mid, smoothstep(0.0f, 0.36f, gy))
                               : lerp(mid, high, smoothstep(0.36f, 1.0f, gy));
    float vig = 1.0f - 0.22f * dot(i.ndc * float2(0.75f, 0.60f), i.ndc * float2(0.75f, 0.60f));
    return float4(pow(saturate(col * vig), 1.0f / 2.2f), 1.0f);
}

// Classify anatomical surface zone from canonical mesh coordinates & primitive slot
// (Zero PNG mask maps: 100% deterministic from canonical geometry + .mat.pipe style)
static MaterialEvalOut eval_avian_mat_pipe(
    float2 uv, float3 canon_p, uint prim_id, uint style_id, float pilo,
    out float sss_amt, out float irid_amt, out float3 tint_mul, out float bump_gain
) {
    sss_amt = 0.0f;
    irid_amt = 0.0f;
    tint_mul = float3(1.0f, 1.0f, 1.0f);
    bump_gain = 0.28f;

    float2 uvs = uv * u_ren.mat_tint_scale.w;
    uint seed = 420u + style_id * 37u;

    // Eye 3D (prim 3): glossy amber-gold iris + dark pupil
    if (prim_id == 3u) {
        MaterialEvalOut o = mk_zero_eval_out();
        float d_pupil = length(canon_p.yz - float2(1.394f, 0.515f));
        float pupil = 1.0f - smoothstep(0.0055f, 0.0095f, d_pupil);
        o.albedo = lerp(float3(0.42f, 0.20f, 0.03f), float3(0.012f, 0.012f, 0.015f), pupil);
        o.roughness = 0.08f;
        o.ao = 1.0f;
        bump_gain = 0.02f;
        return o;
    }

    // Skin / Beak / Legs (prim 2)
    if (prim_id == 2u) {
        // Legs & feet (y < 0.56): podotheca reptilian scales
        if (canon_p.y < 0.56f) {
            MaterialEvalOut o = evalAvianPodothecaZones(uvs * 2.2f, 0.72f, 0.25f, seed + 11u);
            tint_mul = (style_id == 2u) ? float3(1.08f, 0.92f, 0.55f) : float3(1.02f, 0.90f, 0.62f);
            bump_gain = 0.42f;
            return o;
        }
        // Beak (z > 0.558 and y in 1.30..1.42): solid striated beta-keratin horn
        if (canon_p.z > 0.558f && canon_p.y > 1.30f && canon_p.y < 1.42f) {
            MaterialEvalOut o = evalAvianBeakWear(uvs * 1.8f, (style_id == 2u) ? 0.10f : 0.35f, seed + 19u);
            tint_mul = (style_id == 2u) ? float3(1.12f, 0.88f, 0.48f) : float3(1.02f, 0.94f, 0.82f);
            bump_gain = 0.32f;
            return o;
        }
        // Comb & wattles: dermal papillae skin (rooster vivid crimson, hen muted rose, chick soft down)
        if (style_id == 2u) {
            MaterialEvalOut o = evalDownPlumageFlow(uvs * 3.0f, float2(0.0f, 1.0f), seed + 23u, 0.92f);
            tint_mul = u_ren.mat_tint_scale.rgb * 1.35f;
            bump_gain = 0.35f;
            return o;
        }
        MaterialEvalOut o = evalOrganicSkinPoresMode(uvs * 2.4f, 0.82f, seed + 29u);
        tint_mul = (style_id == 0u) ? float3(1.38f, 0.20f, 0.16f) : float3(1.12f, 0.34f, 0.30f);
        sss_amt = (style_id == 0u) ? 0.65f : 0.40f;
        bump_gain = 0.48f;
        return o;
    }

    // Chick (style_id == 2): 100% natal down plumage across body, wings & tail
    if (style_id == 2u) {
        MaterialEvalOut o = evalDownPlumageFlow(uvs * 3.4f, float2(0.0f, 1.0f), seed + 5u, 0.94f);
        float belly_soft = smoothstep(0.65f, 1.35f, canon_p.y);
        tint_mul = lerp(u_ren.mat_tint_scale.rgb * 1.15f, u_ren.mat_tint_scale.rgb * 1.48f, belly_soft);
        sss_amt = 0.22f;
        bump_gain = 0.36f;
        return o;
    }

    // Hen (style_id == 1): warm barred brown/buff flight & layered plumage
    if (style_id == 1u) {
        if (prim_id == 1u || prim_id == 4u) {
            MaterialEvalOut o = evalAvianFlightStyle(uvs * 1.7f, float2(0.0f, 1.0f), 0u, seed + 7u);
            tint_mul = float3(1.06f, 0.94f, 0.84f);
            bump_gain = 0.34f;
            return o;
        }
        MaterialEvalOut o = evalFeatherLayeredFlow(uvs * 2.4f, float2(0.0f, 1.0f), seed + 13u, 0.08f);
        float neck_gold = smoothstep(0.95f, 1.30f, canon_p.y);
        tint_mul = lerp(float3(0.92f, 0.72f, 0.56f), float3(1.14f, 0.84f, 0.52f), neck_gold);
        bump_gain = 0.34f;
        return o;
    }

    // Adult Rooster (style_id == 0): hero multi-zone plumage from galo_adulto_completo.mat.pipe
    if (prim_id == 1u || prim_id == 4u) {
        // Sickle tail & wing bar: deep jet-black melanin + subtle emerald/petrol iridescence
        bool is_tail = (canon_p.z < -0.14f);
        MaterialEvalOut o = evalAvianFlightStyle(uvs * 1.8f, float2(0.0f, 1.0f), 1u, seed + 3u);
        irid_amt = is_tail ? 0.42f : 0.28f;
        tint_mul = is_tail ? float3(0.45f, 0.58f, 0.52f) : float3(0.55f, 0.52f, 0.48f);
        bump_gain = 0.36f;
        return o;
    }
    // Neck hackles, mantle & saddle (prim 0)
    MaterialEvalOut o = evalAvianHackleState(uvs * 2.2f, float2(0.0f, 1.0f), pilo, seed);
    float chest_dark = (1.0f - smoothstep(0.76f, 1.04f, canon_p.y)) * smoothstep(0.05f, 0.35f, canon_p.z);
    tint_mul = lerp(float3(1.18f, 0.96f, 0.74f), float3(0.42f, 0.22f, 0.14f), chest_dark * 0.72f);
    bump_gain = 0.42f;
    return o;
}

[shader("fragment")]
float4 fs_fauna_slang(VSOut i) : SV_Target0 {
    float3 N = normalize(i.world_n);
    float3 V = normalize(u_ren.cam_pos_exp.xyz - i.world_p);
    uint prim_id  = uint(i.color0_p.w + 0.5f);
    uint style_id = uint(u_ren.optics_params.w + 0.5f);
    float3 c0     = saturate(i.color0_p.xyz); // R=muscle, G=jiggle, B=piloerection
    float pilo    = saturate(u_ren.optics_params.z + c0.z * 0.55f);

    float sss_amt, irid_amt, bump_gain;
    float3 tint_mul;
    MaterialEvalOut m = eval_avian_mat_pipe(
        i.uv, i.canon_m.xyz, prim_id, style_id, pilo,
        sss_amt, irid_amt, tint_mul, bump_gain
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
    float3 Np = normalize(N - surf_grad * (bump_gain * 0.0022f));

    float3 albedo = saturate(m.albedo * tint_mul);
    float rough   = clamp(m.roughness + u_ren.optics_params.y, 0.08f, 0.94f);
    float ao      = clamp(m.ao, 0.20f, 1.0f);

    // 3-point studio lighting (key + warm rim + cool sky fill)
    float3 L_key  = normalize(u_ren.light_dir_sun.xyz);
    float3 L_fill = normalize(u_ren.fill_dir_amb.xyz);
    float3 L_rim  = normalize(float3(-L_key.x * 0.7f, 0.55f, -L_key.z));

    float ndl_k = saturate(dot(Np, L_key));
    float ndl_f = saturate(dot(Np, L_fill));
    float ndv   = saturate(dot(Np, V));

    float3 H_k = normalize(L_key + V);
    float ndh  = saturate(dot(Np, H_k));
    float a2   = max(rough * rough, 0.012f);
    float d_g  = a2 / (3.14159265f * pow(ndh * ndh * (a2 - 1.0f) + 1.0f, 2.0f));
    float fres = 0.04f + 0.96f * pow(1.0f - saturate(dot(H_k, V)), 5.0f);
    float3 spec_k = float3(d_g * fres * 0.35f) * ndl_k;

    // Anisotropic feather sheen & structural iridescence
    float3 T_barb = normalize(cross(Np, float3(0.0f, 1.0f, 0.15f)) + float3(1e-4f, 0.0f, 0.0f));
    float kk = ahs_kajiya_kay_gloss(T_barb, H_k, rough);
    float3 sheen_col = (prim_id == 0u || prim_id == 1u || prim_id == 4u)
        ? (albedo * 0.35f + float3(0.09f, 0.06f, 0.03f)) * kk * (0.28f + 0.35f * ndl_k)
        : float3(0.0f);
    float3 irid_col = (irid_amt > 0.01f)
        ? aft_iridescence_sheen(ndv, T_barb, H_k, rough, irid_amt) * (0.55f + 0.75f * ndl_k)
        : float3(0.0f);

    // Dermal wrap-SSS for comb/wattles & soft down
    float wrap_l = saturate((dot(Np, L_key) + 0.45f) / 1.45f);
    float3 sss_col = albedo * float3(1.10f, 0.32f, 0.20f) * wrap_l * sss_amt * 0.55f;

    // Rim backlight & hemisphere ambient
    float rim = pow(1.0f - ndv, 3.2f) * saturate(dot(Np, L_rim) * 0.6f + 0.4f);
    float3 amb = lerp(float3(0.14f, 0.13f, 0.12f), float3(0.30f, 0.33f, 0.38f), Np.y * 0.5f + 0.5f)
               * u_ren.fill_dir_amb.w;

    float3 lit = albedo * (float3(1.06f, 1.00f, 0.92f) * ndl_k * u_ren.light_dir_sun.w
                         + float3(0.68f, 0.76f, 0.88f) * ndl_f * 0.42f
                         + amb) * ao
               + spec_k * u_ren.light_dir_sun.w
               + sheen_col + irid_col + sss_col
               + (albedo * 0.4f + float3(0.18f, 0.19f, 0.22f)) * rim * 0.45f;

    // Shot 2 PSD Heatmap / Overlay mode: crisp PBR + separated R=Muscle, G=Jiggle, B=Pilo
    if (u_ren.viz_params.x > 0.5f) {
        float psd_mag = saturate(i.canon_m.w * 10.0f);
        float m_r = smoothstep(0.18f, 0.78f, c0.x);
        float j_g = smoothstep(0.22f, 0.80f, c0.y);
        float p_b = smoothstep(0.18f, 0.78f, c0.z);
        float3 heat = float3(1.00f, 0.16f, 0.10f) * max(m_r, psd_mag * 0.65f)
                    + float3(0.14f, 0.96f, 0.28f) * j_g
                    + float3(0.15f, 0.58f, 1.00f) * p_b;
        float energy = saturate(max(max(m_r, j_g), max(p_b, psd_mag * 0.55f)));
        lit = lerp(lit, lit * 0.58f + heat * 0.85f, energy * 0.62f);
    }

    float3 mapped = aces_tonemap(lit * u_ren.cam_pos_exp.w);
    return float4(pow(saturate(mapped), 1.0f / 2.2f), 1.0f);
}
