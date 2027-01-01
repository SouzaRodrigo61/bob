// Bob Neural Engine (.nnet v1) — Neural PBR Material Pilot Renderer (Slang)
// Couples analytic materials/granite.slang + .nnet Block-16 INT8 dp4a residual buffer
// into 2048px GPU-baked PBR cache + Physical Rayleigh/Mie Sky + AgX + IGN POM + Mikkelsen SG.
// License: MIT / Apache-2.0. Zero PNGs on disk.

import surface_gradient;
import procedural_pom;
import materials.granite;

static const float NNET_PI = 3.14159265358979323846f;

float3 safe_normalize(float3 v, float3 fallback = float3(0.0f, 1.0f, 0.0f)) {
    float len_sq = dot(v, v);
    return (len_sq > 1e-10f) ? (v * rsqrt(len_sq)) : fallback;
}

struct NNetPbrOut {
    float4 alb_rough; // xyz = delta_albedo, w = delta_roughness
    float4 nxy_h_ao;  // xy = delta_normal_xy, z = delta_height, w = delta_ao
};

struct RenderUniforms {
    float4x4 view_proj;
    float4x4 light_view_proj;
    float4x4 model;
    float4   camera_pos;  // xyz = pos, w = exposure
    float4   light_dir;   // xyz = toward sun, w = sun intensity
    float4   light_color; // rgb = linear sun color, w = sky intensity
    uint4    flags;       // x = is_floor, y = use_shadow, z = pad, w = pad
    float4   disp_cfg;    // x = disp_scale, y = tile_m, z = inv_aspect, w = tan_half_fov
};

struct VertexIn {
    float4 pos_u;
    float4 norm_v;
    float4 tang_sign;
};

struct VSOut {
    float4 clip_pos   : SV_Position;
    float3 world_pos  : TEXCOORD0;
    float3 world_n    : TEXCOORD1;
    float3 world_t    : TEXCOORD2;
    float3 world_b    : TEXCOORD3;
    float2 uv_m       : TEXCOORD4;
    float4 light_clip : TEXCOORD5;
};

struct SkyVSOut {
    float4 clip_pos : SV_Position;
    float2 ndc      : TEXCOORD0;
};

struct BakeNNetParams {
    uint  tex_size;
    uint  nn_w;
    uint  nn_h;
    uint  seed;
    float tile_m;
    float h_min;
    float inv_span;
    float nn_strength;
};

float3 nnet_sky_tr(float y_up, float k) {
    float e = max(y_up, 0.0f) * 800.0f;
    float am = 1601.0f / (sqrt(e * e + 1601.0f) + e);
    float3 sc = float3(0.046f, 0.108f, 0.265f) + 0.023f * 0.45f;
    return exp(-am * (sc * k + float3(0.03f, 0.035f, 0.002f)));
}

float3 nnet_sky_eval(float3 d, float3 sun_dir) {
    float y = d.y;
    float cg = clamp(dot(d, sun_dir), -1.0f, 1.0f);
    float day = smoothstep(-0.12f, 0.0f, sun_dir.y);
    float mie = 0.021f * 0.45f;
    float hg = max(1.5776f - 1.52f * cg, 1e-4f);
    float pm = mie * 0.0337f / (hg * sqrt(hg));
    float3 rayleigh = float3(0.046f, 0.108f, 0.265f);
    float3 scatter = rayleigh * (0.0597f * (1.0f + cg * cg)) + pm;
    float3 ext = rayleigh + mie * 1.1f;
    float3 tv = nnet_sky_tr(y, 1.0f);
    float yp = saturate(y), k = 1.0f - yp;
    float3 dusk = nnet_sky_tr(sun_dir.y, 0.15f);
    float3 ts = nnet_sky_tr(sun_dir.y, k * k * k * k) + 0.2f * dusk;
    float3 c = (scatter / ext) * (1.0f - tv) * ts * (4.0f * 1.15f * day);
    float3 sunTint = dusk * dusk * dusk;
    if (y >= 0.0f) {
        float zen = sqrt(yp);
        float anti = 0.55f + 0.45f * saturate(0.5f - 0.5f * cg);
        float3 fill = lerp(float3(0.46f, 0.66f, 0.96f), float3(0.24f, 0.48f, 0.96f), zen)
                    * (day * 0.28f * anti * (0.35f + 0.65f * zen));
        float cgp = saturate(cg);
        float p = cgp * cgp; p *= p; p *= p; p *= p; p *= p;
        float glow = p * 0.32f + (p * p * p) * 0.80f + smoothstep(0.99978f, 0.99993f, cgp) * 2.4f;
        return c + fill + sunTint * (glow * saturate(y * 25.0f) * 1.15f * day * 0.42f);
    }
    float3 warmBounce = float3(0.36f, 0.29f, 0.22f) * (sunTint * 0.32f + float3(0.08f, 0.11f, 0.17f)) * day;
    return lerp(c, warmBounce, sqrt(saturate(-y)));
}

float3 nnet_agx(float3 c) {
    float3 x = float3(dot(c, float3(0.8425f, 0.0784f, 0.0792f)),
                      dot(c, float3(0.0423f, 0.8785f, 0.0792f)),
                      dot(c, float3(0.0424f, 0.0784f, 0.8791f)));
    float3 v = saturate((log(max(x, float3(1e-10f))) * 1.442695f + 12.47393f) / 16.5f);
    float3 v2 = v * v, v4 = v2 * v2;
    float3 q = 15.5f * v4 * v2 - 40.14f * v4 * v + 31.96f * v4 - 6.868f * v2 * v
             + 0.4298f * v2 + 0.1191f * v - 0.00232f;
    float3 o = saturate(float3(dot(q, float3( 1.1969f, -0.0980f, -0.0990f)),
                               dot(q, float3(-0.0529f,  1.1519f, -0.0990f)),
                               dot(q, float3(-0.0530f, -0.0980f,  1.1511f))));
    o = pow(o, float3(1.18f));
    float l = dot(o, float3(0.2126f, 0.7152f, 0.0722f));
    return saturate(lerp(float3(l), o, 1.18f));
}

float3 nnet_ibl(float3 N, float3 V, float3 L, float3 alb, float rough, float sky_int, float ao) {
    float3 R = reflect(-V, N);
    float3 up = nnet_sky_eval(safe_normalize(float3(N.x * 0.45f, max(N.y, 0.15f), N.z * 0.45f), float3(0.0f, 1.0f, 0.0f)), L);
    float3 hor = nnet_sky_eval(safe_normalize(float3(N.x, 0.05f, N.z), float3(1.0f, 0.0f, 0.0f)), L);
    float3 gnd = nnet_sky_eval(safe_normalize(float3(N.x * 0.3f, -0.45f, N.z * 0.3f), float3(0.0f, -1.0f, 0.0f)), L);
    float3 diff_irrad = lerp(gnd, lerp(hor, up, saturate(N.y * 0.7f + 0.3f)), saturate(N.y * 0.5f + 0.5f));
    float3 env_spec = lerp(nnet_sky_eval(R, L), diff_irrad, rough * rough);
    float NdotV = saturate(dot(N, V));
    float3 F = float3(0.04f) + (max(float3(1.0f - rough), float3(0.04f)) - float3(0.04f)) * pow(1.0f - NdotV, 5.0f);
    return ((1.0f - F) * alb * diff_irrad + F * env_spec * (1.0f - 0.55f * rough)) * (sky_int * ao);
}

// Bake 2048x2048 PBR cache coupling analytic materials/granite.slang + .nnet neural residual buffer
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_bake_granite_nnet_cache(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<BakeNNetParams> bp,
    StructuredBuffer<NNetPbrOut> nn_field,
    RWTexture2D<float4> out_albedo_rough,
    RWTexture2D<float4> out_sg_cavity,
    RWTexture2D<float>  out_height
) {
    if (tid.x >= bp.tex_size || tid.y >= bp.tex_size) return;
    float2 uv01 = (float2(tid.xy) + 0.5f) / float2(float(bp.tex_size));
    float2 uv_m = uv01 * bp.tile_m;

    GraniteParams gp = defaultGraniteParams(bp.seed);
    gp.fracture_strength = 1.28f;
    gp.warmth = 0.42f;
    GraniteSample gs = evalGranite(float3(uv_m.x, uv_m.y, 0.0f), gp);

    // Bilinear sample from evaluated .nnet residual field
    float2 np = uv01 * float2(float(bp.nn_w), float(bp.nn_h)) - 0.5f;
    int2 c0 = clamp(int2(floor(np)), int2(0, 0), int2(int(bp.nn_w) - 1, int(bp.nn_h) - 1));
    int2 c1 = clamp(c0 + int2(1, 1), int2(0, 0), int2(int(bp.nn_w) - 1, int(bp.nn_h) - 1));
    float2 f = frac(max(np, float2(0.0f)));
    NNetPbrOut s00 = nn_field[uint(c0.y) * bp.nn_w + uint(c0.x)];
    NNetPbrOut s10 = nn_field[uint(c0.y) * bp.nn_w + uint(c1.x)];
    NNetPbrOut s01 = nn_field[uint(c1.y) * bp.nn_w + uint(c0.x)];
    NNetPbrOut s11 = nn_field[uint(c1.y) * bp.nn_w + uint(c1.x)];
    float4 ar = lerp(lerp(s00.alb_rough, s10.alb_rough, f.x), lerp(s01.alb_rough, s11.alb_rough, f.x), f.y) * bp.nn_strength;
    float4 nh = lerp(lerp(s00.nxy_h_ao,  s10.nxy_h_ao,  f.x), lerp(s01.nxy_h_ao,  s11.nxy_h_ao,  f.x), f.y) * bp.nn_strength;

    // Rich natural weathered granite mineral variation (warm iron-oxide ochre + dark biotite crevices + .nnet residual)
    float3 warm_weather = lerp(float3(0.84f, 0.87f, 0.92f), float3(1.18f, 0.98f, 0.78f), saturate(gs.semantic_masks.x * 1.4f + ar.r * 2.2f + 0.35f));
    float3 alb = pow(clamp(gs.albedo_linear.rgb * warm_weather * (1.0f + ar.rgb * 0.45f), float3(0.012f), float3(0.92f)), float3(1.15f));
    float rough = clamp(gs.roughness + 0.14f + ar.w * 0.14f, 0.58f, 0.96f);
    float2 sg = gs.gradient_xyz_mag.xy * 1.24f + nh.xy * 0.14f;
    float cavity = saturate(gs.semantic_masks.w - nh.w * 0.25f);
    float ao = saturate(1.0f - cavity * 0.48f);
    float h_m = gs.height_m + nh.z * 0.0012f;
    float h_norm = saturate((h_m - bp.h_min) * bp.inv_span);

    out_albedo_rough[tid.xy] = float4(alb, rough);
    out_sg_cavity[tid.xy]    = float4(sg.x, sg.y, 0.0f, ao);
    out_height[tid.xy]       = h_norm;
}

[shader("vertex")]
SkyVSOut vs_sky(uint vid : SV_VertexID) {
    float2 pos[3] = { float2(-1.0f, -1.0f), float2(3.0f, -1.0f), float2(-1.0f, 3.0f) };
    SkyVSOut o;
    o.clip_pos = float4(pos[vid], 0.9999f, 1.0f);
    o.ndc = pos[vid];
    return o;
}

[shader("fragment")]
float4 fs_sky(SkyVSOut inp, ConstantBuffer<RenderUniforms> u) : SV_Target0 {
    float3 fwd = safe_normalize(float3(0.0f, 0.34f, -0.02f) - u.camera_pos.xyz, float3(0.0f, 0.0f, -1.0f));
    float3 right = safe_normalize(cross(fwd, float3(0.0f, 1.0f, 0.0f)), float3(1.0f, 0.0f, 0.0f));
    float3 up = safe_normalize(cross(right, fwd), float3(0.0f, 1.0f, 0.0f));
    float inv_aspect = max(abs(u.disp_cfg.z), 1e-5f);
    float3 ray = safe_normalize(fwd + right * (inp.ndc.x * u.disp_cfg.w / inv_aspect) + up * (inp.ndc.y * u.disp_cfg.w), fwd);
    return float4(nnet_agx(nnet_sky_eval(ray, safe_normalize(u.light_dir.xyz, float3(0.0f, 1.0f, 0.0f))) * u.camera_pos.w), 1.0f);
}

[shader("vertex")]
float4 vs_shadow(uint vid : SV_VertexID, ConstantBuffer<RenderUniforms> u, StructuredBuffer<VertexIn> verts) : SV_Position {
    float4 wp = mul(u.model, float4(verts[vid].pos_u.xyz, 1.0f));
    return mul(u.light_view_proj, wp);
}

[shader("vertex")]
VSOut vs_pbr(uint vid : SV_VertexID, ConstantBuffer<RenderUniforms> u, StructuredBuffer<VertexIn> verts) {
    VertexIn v = verts[vid];
    float4 wp = mul(u.model, float4(v.pos_u.xyz, 1.0f));
    VSOut o;
    o.clip_pos   = mul(u.view_proj, wp);
    o.world_pos  = wp.xyz;
    o.world_n    = safe_normalize(mul((float3x3)u.model, v.norm_v.xyz), float3(0.0f, 1.0f, 0.0f));
    o.world_t    = safe_normalize(mul((float3x3)u.model, v.tang_sign.xyz), float3(1.0f, 0.0f, 0.0f));
    o.world_b    = safe_normalize(cross(o.world_n, o.world_t) * v.tang_sign.w, float3(0.0f, 0.0f, 1.0f));
    o.uv_m       = float2(v.pos_u.w, v.norm_v.w);
    o.light_clip = mul(u.light_view_proj, wp);
    return o;
}

float nnet_shadow_pcf(Texture2D<float> smap, SamplerState ss, float4 lc) {
    float3 proj = lc.xyz / max(lc.w, 1e-5f);
    float2 uv = float2(proj.x * 0.5f + 0.5f, 0.5f - proj.y * 0.5f);
    if (uv.x < 0.0f || uv.x > 1.0f || uv.y < 0.0f || uv.y > 1.0f || proj.z > 1.0f) return 1.0f;
    float vis = 0.0f;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            float d = smap.SampleLevel(ss, uv + float2(float(x), float(y)) * (1.0f / 2048.0f), 0.0f);
            vis += (proj.z - 0.0018f <= d) ? 1.0f : 0.0f;
        }
    }
    return vis * (1.0f / 9.0f);
}

[shader("fragment")]
float4 fs_pbr(
    VSOut inp,
    ConstantBuffer<RenderUniforms> u,
    Texture2D<float4> cache_alb_r,
    Texture2D<float4> cache_sg_ao,
    Texture2D<float>  cache_h,
    SamplerState      aniso_s,
    Texture2D<float>  shadow_map,
    SamplerState      shadow_s
) : SV_Target0 {
    float3 N_geo = safe_normalize(inp.world_n, float3(0.0f, 1.0f, 0.0f));
    float3 t_ref = (abs(N_geo.y) > 0.9f) ? float3(1.0f, 0.0f, 0.0f) : float3(0.0f, 1.0f, 0.0f);
    float3 t_fallback = safe_normalize(cross(t_ref, N_geo), float3(1.0f, 0.0f, 0.0f));
    float3 T_geo = safe_normalize(inp.world_t - dot(inp.world_t, N_geo) * N_geo, t_fallback);
    float3 B_geo = safe_normalize(cross(N_geo, T_geo), float3(0.0f, 0.0f, 1.0f));
    float3 V = safe_normalize(u.camera_pos.xyz - inp.world_pos, float3(0.0f, 0.0f, 1.0f));
    float3 L = safe_normalize(u.light_dir.xyz, float3(0.0f, 1.0f, 0.0f));

    if (u.flags.x != 0u) {
        float vis = (u.flags.y != 0u) ? nnet_shadow_pcf(shadow_map, shadow_s, inp.light_clip) : 1.0f;
        float3 fa = float3(0.24f, 0.23f, 0.21f);
        float3 direct = (fa * (1.0f / NNET_PI)) * u.light_color.rgb * (u.light_dir.w * saturate(dot(N_geo, L)) * vis);
        float3 amb = nnet_ibl(N_geo, V, L, fa, 0.88f, u.light_color.w, 1.0f);
        return float4(nnet_agx((direct + amb) * u.camera_pos.w), 1.0f);
    }

    float tile_m = max(u.disp_cfg.y, 0.1f);
    float h_span = 0.0180f;
    float3 view_ts  = safe_normalize(float3(dot(V, T_geo), dot(V, B_geo), max(dot(V, N_geo), 1e-4f)), float3(0.0f, 0.0f, 1.0f));
    float3 light_ts = safe_normalize(float3(dot(L, T_geo), dot(L, B_geo), dot(L, N_geo)), float3(0.0f, 0.0f, 1.0f));
    float2 uv01 = inp.uv_m / tile_m;
    float2 duv_dx = ddx(uv01), duv_dy = ddy(uv01);
    float ign = frac(52.9829189f * frac(dot(inp.clip_pos.xy, float2(0.06711056f, 0.00583715f))));

    // IGN-jittered 10-step POM + 3-step binary refinement
    float gw = pom_grazing_fade(view_ts.z, 0.24f, 0.06f);
    float2 ratio = view_ts.xy / max(view_ts.z, 0.08f);
    float rlen = length(ratio);
    if (rlen > 3.2f) ratio *= (3.2f / rlen);
    float2 span_uv = ratio * ((h_span * 0.72f / tile_m) * gw);
    float2 cur_uv = uv01;
    float cur_h = cache_h.SampleGrad(aniso_s, cur_uv, duv_dx, duv_dy);
    if (gw > 0.01f) {
        float lstep = 0.1f, ld = ign * 0.05f;
        float2 duv = span_uv * lstep;
        cur_uv -= duv * (ign * 0.5f);
        cur_h = cache_h.SampleGrad(aniso_s, cur_uv, duv_dx, duv_dy);
        float sd = 1.0f - cur_h, pld = 0.0f, psd = sd;
        float2 puv = cur_uv;
        uint st = 0u;
        [loop]
        while (ld < sd && st < 10u) {
            pld = ld; psd = sd; puv = cur_uv;
            cur_uv -= duv; ld += lstep;
            cur_h = cache_h.SampleGrad(aniso_s, cur_uv, duv_dx, duv_dy);
            sd = 1.0f - cur_h; st += 1u;
        }
        float lt = pld, ht = ld, lsd = psd, hsd = sd;
        float2 luv = puv, huv = cur_uv;
        if (st > 0u && ld >= sd) {
            for (uint b = 0u; b < 3u; ++b) {
                float mt = 0.5f * (lt + ht);
                float2 muv = 0.5f * (luv + huv);
                float msd = 1.0f - cache_h.SampleGrad(aniso_s, muv, duv_dx, duv_dy);
                if (mt < msd) { lt = mt; lsd = msd; luv = muv; }
                else          { ht = mt; hsd = msd; huv = muv; }
            }
        }
        float den = (lsd - lt) - (hsd - ht);
        float w = (den > 1e-5f) ? saturate((lsd - lt) / den) : 0.5f;
        cur_uv = lerp(luv, huv, w);
        cur_h = saturate(1.0f - lerp(lt, ht, w));
    }

    // 8-tap IGN soft self-shadow
    float local_vis = 1.0f;
    if (light_ts.z > 0.04f) {
        float rem = 1.0f - cur_h - 0.018f;
        if (rem > 0.01f) {
            float2 lr = light_ts.xy / max(light_ts.z, 0.12f);
            float ll = length(lr);
            if (ll > 4.5f) lr *= (4.5f / ll);
            float2 ssp = lr * ((h_span / tile_m) * rem);
            float mocc = 0.0f;
            for (uint s = 0u; s < 8u; ++s) {
                float t = (float(s) + 0.35f + 0.65f * ign) * 0.125f;
                float sh = cache_h.SampleGrad(aniso_s, cur_uv + ssp * t, duv_dx, duv_dy);
                float rh = cur_h + 0.018f + rem * t;
                if (sh > rh) mocc = max(mocc, (sh - rh) * (1.0f - t * 0.72f) * 4.2f);
            }
            local_vis = saturate(1.0f - mocc);
        }
    } else {
        local_vis = 0.0f;
    }

    float4 alb_r = cache_alb_r.SampleGrad(aniso_s, cur_uv, duv_dx * 0.85f, duv_dy * 0.85f);
    float4 sg_ao = cache_sg_ao.SampleGrad(aniso_s, cur_uv, duv_dx * 0.90f, duv_dy * 0.90f);
    float3 N_sh = sg_resolve_normal(N_geo, V, T_geo * sg_ao.x + B_geo * sg_ao.y, 1.0f);
    float rough = sg_kaplanyan_specular_aa(alb_r.a, ddx(N_sh), ddy(N_sh), 0.35f, 0.22f);

    float vis = ((u.flags.y != 0u) ? nnet_shadow_pcf(shadow_map, shadow_s, inp.light_clip) : 1.0f) * local_vis;
    float3 H = safe_normalize(V + L, N_sh);
    float NdotL = saturate(dot(N_sh, L));
    float NdotV = max(dot(N_sh, V), 0.05f);
    float NdotH = saturate(dot(N_sh, H));
    float VdotH = saturate(dot(V, H));
    float a = max(rough * rough, 0.002f);
    float a2 = a * a;
    float d_den = NdotH * NdotH * (a2 - 1.0f) + 1.0f;
    float D = a2 / max(NNET_PI * d_den * d_den, 1e-6f);
    float Vis = 0.5f / max(NdotL * sqrt(NdotV * NdotV * (1.0f - a2) + a2) + NdotV * sqrt(NdotL * NdotL * (1.0f - a2) + a2), 1e-5f);
    float3 F = float3(0.04f) + float3(0.96f) * pow(1.0f - VdotH, 5.0f);
    float3 direct = ((1.0f - F) * alb_r.rgb * (1.0f / NNET_PI) + D * Vis * F) * u.light_color.rgb * (u.light_dir.w * NdotL * vis);
    float3 amb = nnet_ibl(N_sh, V, L, alb_r.rgb, rough, u.light_color.w, sg_ao.w);
    return float4(nnet_agx((direct + amb) * u.camera_pos.w), 1.0f);
}
