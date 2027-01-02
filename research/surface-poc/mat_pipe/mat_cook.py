#!/usr/bin/env python3
"""Bob Unified .mat.pipe Metal GPU Cooker & PBR/BC7/glTF-2.0 Exporter (MIT)."""
from __future__ import annotations

import argparse, concurrent.futures, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
from typing import Any
SCRIPT_DIR = Path(__file__).resolve().parent; SURFACE_POC_DIR = SCRIPT_DIR.parent; ARENA_DIR, FV4_DIR = SURFACE_POC_DIR / "arena", SURFACE_POC_DIR / "fv4"
CACHE_DIR = Path.home() / ".cache" / "bob-mat-cook"; ZONES_CACHE = CACHE_DIR / "zones"; HOST_BIN, HOST_SRC, HOST_HASH = CACHE_DIR / "cook_host", CACHE_DIR / "cook_host.mm", CACHE_DIR / "cook_host.sha256"
COMP_LIB, COMP_HASH, BC7_LIB, BC7_HASH, NNET_LIB, NNET_HASH, NTC_LIB, NTC_HASH = CACHE_DIR / "composite.metallib", CACHE_DIR / "composite.sha256", CACHE_DIR / "bc7.metallib", CACHE_DIR / "bc7.sha256", CACHE_DIR / "nnet.metallib", CACHE_DIR / "nnet.sha256", CACHE_DIR / "ntc_v1.metallib", CACHE_DIR / "ntc_v1.sha256"
if str(SCRIPT_DIR) not in sys.path: sys.path.insert(0, str(SCRIPT_DIR))
import mat_pipe  # noqa: E402
from mat_cook_glb import export_material_glb, validate_glb  # noqa: E402
ZONE_SLANG_TMPL = r"""
#include "{wrapper_slang}"
struct ZoneEvalParams { uint seed, res; float tile_m, wetness, wear, moss, dust, _p0; };
[shader("compute")] [numthreads(8, 8, 1)]
void cs_eval_zone(uint3 tid : SV_DispatchThreadID, ConstantBuffer<ZoneEvalParams> p, RWTexture2D<float4> out_ar, RWTexture2D<float4> out_hmac) {
    if (tid.x >= p.res || tid.y >= p.res) return;
    float2 uv = (float2(tid.xy) + 0.5f) / float(p.res); MaterialEcoTraits eco = { p.wetness, p.wear, p.moss, p.dust, p.tile_m, p.seed };
    MaterialEvalOut m = mk_clamp_pbr(evalMatPipeRecipe(uv, eco)); out_ar[tid.xy] = float4(m.albedo, m.roughness); out_hmac[tid.xy] = float4(m.height_mm, m.metallic, m.ao, m.cavity);
}
"""
COMPOSITE_SLANG = r"""
#include "material_kit.slang"
static const float ARENA_PI = 3.14159265358979323846f;
static const uint NNET_CB_MAGIC = 0x54454E4Eu;
struct NnetOpticsCB { uint4 hdr; uint w[28]; }; struct NnetOptOut { float3 delta_spec; float delta_sheen; };
float nnet_cb_tanh(float x) { return x / (1.0f + abs(x)); }
float2 nnet_cb_warp_uv(float2 uv) { float2 p = frac(uv * float2(0.371f, 0.293f) + float2(0.13f, 0.41f)) - 0.5f, w = p * (0.25f - p * p) * 0.32f; return uv + float2(w.y, -w.x); }
float4 nnet_cb_load4(NnetOpticsCB cb, uint ie) { uint a = cb.w[ie >> 1u], b = cb.w[(ie >> 1u) + 1u]; return float4(f16tof32(a & 0xFFFFu), f16tof32(a >> 16u), f16tof32(b & 0xFFFFu), f16tof32(b >> 16u)); }
NnetOptOut nnet_eval_optics_cb(NnetOpticsCB cb, float nv, float nl, float ht, float br, float sid, float str) {
    NnetOptOut z = { float3(0.0f), 0.0f }; if (str <= 1e-4f || cb.hdr.x != NNET_CB_MAGIC) return z;
    nv = saturate(nv); nl = saturate(nl); float r = clamp(br, 0.04f, 0.99f), gr = (1.0f - nv) * (1.0f - nv) * (1.0f - nv), gs = saturate(str) * (0.25f + 0.75f * gr);
    float4 o0 = float4(nv, nl, clamp(ht, -1.0f, 1.0f), r), o1 = float4(clamp(sid, 0.0f, 1.0f), gr, nv * nl, 1.0f - r);
    float4 hz = nnet_cb_load4(cb, 32u) + float4(dot(o0, nnet_cb_load4(cb, 0u)) + dot(o1, nnet_cb_load4(cb, 4u)), dot(o0, nnet_cb_load4(cb, 8u)) + dot(o1, nnet_cb_load4(cb, 12u)), dot(o0, nnet_cb_load4(cb, 16u)) + dot(o1, nnet_cb_load4(cb, 20u)), dot(o0, nnet_cb_load4(cb, 24u)) + dot(o1, nnet_cb_load4(cb, 28u)));
    float4 h = max(hz, hz * 0.10f), ov = nnet_cb_load4(cb, 52u) + float4(dot(h, nnet_cb_load4(cb, 36u)), dot(h, nnet_cb_load4(cb, 40u)), dot(h, nnet_cb_load4(cb, 44u)), dot(h, nnet_cb_load4(cb, 48u)));
    NnetOptOut e = { float3(nnet_cb_tanh(ov.x), nnet_cb_tanh(ov.y), nnet_cb_tanh(ov.z)) * (0.14f * gs), saturate(nnet_cb_tanh(ov.w) * 0.5f + 0.5f) * (0.16f * gs) }; return e;
}
struct CompParams { uint res, num_zones, seed, _p0; float tile_m, h_min_mm, inv_span_mm, tw_band, noise_amp, wetness, hao_strength, aniso_strength, aniso_rot_rad, _p1, _p2, _p3; };
struct ArenaUniforms { float4x4 view_proj, light_view_proj, model; float4 camera_pos, light_dir, light_color; uint4 config, flags; float4 disp_cfg; };
struct VertexIn { float4 pos_u, norm_v, tang_sign; };
struct DisplacedVertex { float4 pos_u, norm_v, tang_sign, base_pos_h; };
struct VSOut { float4 clip_pos : SV_Position; float3 world_pos : TEXCOORD0; float3 base_pos : TEXCOORD1; float3 world_n : TEXCOORD2; float3 world_t : TEXCOORD3; float3 world_b : TEXCOORD4; float2 uv_m : TEXCOORD5; float4 light_clip : TEXCOORD6; };
struct SkyVSOut { float4 clip_pos : SV_Position; float2 ndc : TEXCOORD0; };
struct DisplaceParams { uint vertex_count, material_id, seed, use_cache_tex; float disp_scale, tile_m, h_min, h_span; };

float3 lin2srgb(float3 c) {
    float3 x = saturate(c), lo = x * 12.92f, hi = 1.055f * pow(max(x, float3(1e-6f)), float3(1.0f / 2.4f)) - 0.055f;
    return saturate(select(x <= float3(0.0031308f), lo, hi));
}
[shader("compute")] [numthreads(8, 8, 1)]
void cs_composite_zones(uint3 tid : SV_DispatchThreadID, ConstantBuffer<CompParams> p, Texture2DArray<float4> z_ar, Texture2DArray<float4> z_hm, RWTexture2D<float4> out_alb, RWTexture2D<float4> out_orm, RWTexture2D<float> out_hmm, RWTexture2D<float4> out_lin) {
    if (tid.x >= p.res || tid.y >= p.res) return;
    int2 xy = int2(tid.xy); float2 uv = (float2(tid.xy) + 0.5f) / float(p.res); float4 ar = z_ar.Load(int4(xy, 0, 0)), hm = z_hm.Load(int4(xy, 0, 0));
    if (p.num_zones > 1u) {
        float nz = float(p.num_zones), zn = (mk_fbm_tile(uv, int2(4, 4), 3, 0.5f, p.seed + 311u) * 0.65f + mk_fbm_tile(uv, int2(14, 14), 3, 0.55f, p.seed + 521u) * 0.35f - 0.5f) * (2.0f * p.noise_amp);
        float zp = clamp(uv.y + zn, 0.0f, 0.9999f) * nz - 0.5f; int z0 = clamp(int(floor(zp)), 0, int(p.num_zones) - 1), z1 = min(z0 + 1, int(p.num_zones) - 1);
        float w_uv = smoothstep(0.5f - p.tw_band * 0.5f, 0.5f + p.tw_band * 0.5f, saturate(zp - float(z0))); ar = z_ar.Load(int4(xy, z0, 0)); hm = z_hm.Load(int4(xy, z0, 0));
        if (z1 != z0 && w_uv > 1e-4f) {
            float4 ar1 = z_ar.Load(int4(xy, z1, 0)), hm1 = z_hm.Load(int4(xy, z1, 0));
            float h_diff = clamp((hm1.x - hm.x) * p.inv_span_mm, -1.0f, 1.0f) * 0.32f, h_mic = (mk_fbm_tile(uv, int2(28, 28), 2, 0.5f, p.seed + 733u) - 0.5f) * (2.4f * p.noise_amp);
            float bz = smoothstep(0.0f, 1.0f, saturate(w_uv + clamp(h_diff + h_mic, -0.35f, 0.35f) * (4.0f * w_uv * (1.0f - w_uv))));
            ar = lerp(ar, ar1, bz); hm = lerp(hm, hm1, bz);
        }
    }
    float ao = saturate(hm.z * (1.0f - hm.w * 0.35f)); out_alb[tid.xy] = float4(lin2srgb(ar.rgb), saturate(ar.a)); out_orm[tid.xy] = float4(ao, saturate(ar.a), saturate(hm.y), 1.0f); out_hmm[tid.xy] = hm.x; out_lin[tid.xy] = float4(ar.rgb, saturate(ar.a));
}
[shader("compute")] [numthreads(8, 8, 1)]
void cs_height_to_normal(uint3 tid : SV_DispatchThreadID, ConstantBuffer<CompParams> p, Texture2D<float> in_hmm, Texture2D<float4> in_orm, RWTexture2D<float4> out_nrm, RWTexture2D<float> out_h, RWTexture2D<float4> out_sg) {
    if (tid.x >= p.res || tid.y >= p.res) return;
    int r = int(p.res), x = int(tid.x), y = int(tid.y); float hc = in_hmm.Load(int3(x, y, 0));
    float hpx = in_hmm.Load(int3((x + 1) % r, y, 0)), hmx = in_hmm.Load(int3((x + r - 1) % r, y, 0)), hpy = in_hmm.Load(int3(x, (y + 1) % r, 0)), hmy = in_hmm.Load(int3(x, (y + r - 1) % r, 0));
    float step_m = (2.0f / float(p.res)) * max(p.tile_m, 1e-4f), gx = clamp(((hpx - hmx) * 0.001f) / step_m, -8.0f, 8.0f), gy = clamp(((hpy - hmy) * 0.001f) / step_m, -8.0f, 8.0f);
    float3 N = normalize(float3(-gx, -gy, 1.0f)); float4 orm = in_orm.Load(int3(x, y, 0));
    out_nrm[tid.xy] = float4(N * 0.5f + 0.5f, orm.x); out_h[tid.xy] = saturate((hc - p.h_min_mm) * p.inv_span_mm); out_sg[tid.xy] = float4(gx, gy, orm.z, orm.x);
}
float3 arena_sky_tr(float y_up, float k) { float el = max(y_up, 0.0f) * 800.0f, am = 1601.0f / (sqrt(el * el + 1601.0f) + el); return exp(-am * ((float3(0.046f, 0.108f, 0.265f) + 0.01035f) * k + float3(0.03f, 0.035f, 0.002f))); }
float3 arena_sky_eval(float3 d, float3 sd) {
    float y = d.y, cg = clamp(dot(d, sd), -1.0f, 1.0f), day = smoothstep(-0.12f, 0.0f, sd.y), mie = 0.00945f, hg = max(1.5776f - 1.52f * cg, 1e-4f);
    float3 ray = float3(0.046f, 0.108f, 0.265f), sc = ray * (0.0597f * (1.0f + cg * cg)) + mie * 0.0337f / (hg * sqrt(hg)), ext = ray + mie * 1.1f;
    float yp = saturate(y), k = 1.0f - yp; float3 dusk = arena_sky_tr(sd.y, 0.15f), ts = arena_sky_tr(sd.y, k * k * k * k) + 0.2f * dusk, c = (sc / ext) * (1.0f - arena_sky_tr(y, 1.0f)) * ts * (4.6f * day), st = dusk * dusk * dusk;
    if (y >= 0.0f) { float zen = sqrt(yp), anti = 0.55f + 0.45f * saturate(0.5f - 0.5f * cg), cgp = saturate(cg), p = cgp * cgp; p *= p; p *= p; p *= p; p *= p; return c + lerp(float3(0.46f,0.66f,0.96f), float3(0.24f,0.48f,0.96f), zen) * (day * 0.28f * anti * (0.35f + 0.65f * zen)) + st * ((p * 0.32f + p * p * p * 0.80f + smoothstep(0.99978f, 0.99993f, cgp) * 2.4f) * saturate(y * 25.0f) * 0.483f * day); }
    return lerp(c, float3(0.36f, 0.29f, 0.22f) * (st * 0.32f + float3(0.08f, 0.11f, 0.17f)) * day, sqrt(saturate(-y)));
}
float3 arena_agx(float3 c) {
    float3 x = float3(dot(c, float3(0.8425f,0.0784f,0.0792f)), dot(c, float3(0.0423f,0.8785f,0.0792f)), dot(c, float3(0.0424f,0.0784f,0.8791f)));
    float3 v = saturate((log(max(x, float3(1e-10f))) * 1.442695f + 12.47393f) / 16.5f), v2 = v * v, v4 = v2 * v2;
    float3 q = 15.5f * v4 * v2 - 40.14f * v4 * v + 31.96f * v4 - 6.868f * v2 * v + 0.4298f * v2 + 0.1191f * v - 0.00232f;
    float3 o = pow(saturate(float3(dot(q, float3(1.1969f,-0.0980f,-0.0990f)), dot(q, float3(-0.0529f,1.1519f,-0.0990f)), dot(q, float3(-0.0530f,-0.0980f,1.1511f)))), float3(1.16f));
    float l = dot(o, float3(0.2126f,0.7152f,0.0722f)); return saturate(float3(l) + (o - float3(l)) * 1.12f);
}
float3 eval_ibl(float3 N, float3 V, float3 sd, float3 alb, float r, float met, float amb, float ao) {
    float3 R = reflect(-V, N), ed = lerp(float3(0.32f,0.25f,0.18f), float3(0.30f,0.48f,0.78f), saturate(N.y * 0.5f + 0.5f));
    float3 sr = arena_sky_eval(R, sd), er = lerp(float3(0.30f,0.25f,0.20f), float3(0.42f,0.60f,0.92f), saturate(R.y * 0.5f + 0.5f));
    float3 es = lerp(sr * (1.0f - r * 0.72f), lerp(sr, er, r * r * 0.55f) * (1.0f - r * 0.32f) * 1.35f, met);
    float NV = max(dot(N, V), 0.05f); float3 F0 = lerp(float3(0.04f), alb, met), F = F0 + (max(float3(1.0f - r), F0) - F0) * pow(1.0f - NV, 5.0f);
    return ((1.0f - F) * (1.0f - met) * alb * ed * ao + F * es * lerp(ao, saturate(pow(NV + ao, exp2(-16.0f * r - 1.0f)) - 1.0f + ao), met)) * amb;
}
[shader("compute")] [numthreads(64, 1, 1)]
void cs_displace_mesh(uint3 tid : SV_DispatchThreadID, ConstantBuffer<DisplaceParams> p, StructuredBuffer<VertexIn> src, RWStructuredBuffer<DisplacedVertex> dst, Texture2D<float> htex, SamplerState samp) {
    uint i = tid.x; if (i >= p.vertex_count) return;
    VertexIn v = src[i]; float3 pos = v.pos_u.xyz, n = normalize(v.norm_v.xyz);
    float h = (p.disp_scale > 1e-6f) ? (p.h_min + htex.SampleLevel(samp, float2(v.pos_u.w, v.norm_v.w) / max(p.tile_m, 1e-4f), 2.0f) * p.h_span) * p.disp_scale : 0.0f;
    DisplacedVertex o = { float4(pos + n * h, v.pos_u.w), v.norm_v, v.tang_sign, float4(pos, h) }; dst[i] = o;
}
[shader("vertex")] SkyVSOut vs_sky(uint vid : SV_VertexID) { float2 pos = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f); SkyVSOut o = { float4(pos, 1.0f, 1.0f), pos }; return o; }
[shader("fragment")] float4 fs_sky(SkyVSOut inp, ConstantBuffer<ArenaUniforms> u) : SV_Target0 { return float4(arena_agx(arena_sky_eval(normalize(u.model[2].xyz + u.model[0].xyz * (inp.ndc.x * u.disp_cfg.z * u.disp_cfg.w) + u.model[1].xyz * (inp.ndc.y * u.disp_cfg.w)), normalize(u.light_dir.xyz)) * u.camera_pos.w), 1.0f); }
[shader("vertex")] VSOut vs_arena(uint vid : SV_VertexID, ConstantBuffer<ArenaUniforms> u, StructuredBuffer<DisplacedVertex> verts) {
    DisplacedVertex v = verts[vid]; float4 wp = mul(u.model, float4(v.pos_u.xyz, 1.0f)); float3x3 m3 = (float3x3)u.model;
    float3 wn = normalize(mul(m3, v.norm_v.xyz)), wt = normalize(mul(m3, v.tang_sign.xyz));
    VSOut o = { mul(u.view_proj, wp), wp.xyz, v.base_pos_h.xyz, wn, wt, normalize(cross(wn, wt) * v.tang_sign.w), float2(v.pos_u.w, v.norm_v.w), mul(u.light_view_proj, wp) }; return o;
}
[shader("fragment")]
float4 fs_arena(VSOut inp, ConstantBuffer<ArenaUniforms> u, ConstantBuffer<float4> nn_cfg, ConstantBuffer<NnetOpticsCB> nn_opt, Texture2D<float4> c_alb, Texture2D<float4> c_sg, Texture2D<float4> c_nn_alb, Texture2D<float4> c_nn_nrm, SamplerState asamp) : SV_Target0 {
    float3 Ng = normalize(inp.world_n), Tg = normalize(inp.world_t - dot(inp.world_t, Ng) * Ng), Bg = normalize(cross(Ng, Tg)), V = normalize(u.camera_pos.xyz - inp.world_pos), L = normalize(u.light_dir.xyz);
    if (u.flags.z != 0u) { float3 fa = float3(0.24f,0.23f,0.21f); return float4(arena_agx(((fa * (1.0f / ARENA_PI)) * u.light_color.rgb * (u.light_dir.w * saturate(dot(Ng, L))) + eval_ibl(Ng, V, L, fa, 0.88f, 0.0f, u.light_color.w, 1.0f)) * u.camera_pos.w), 1.0f); }
    float2 uv01 = inp.uv_m / max(u.disp_cfg.y, 0.1f), dux = ddx(uv01), duy = ddy(uv01); float4 ar = c_alb.SampleGrad(asamp, uv01, dux, duy), sg = c_sg.SampleGrad(asamp, uv01, dux, duy);
    float3 alb = ar.rgb, nn_spec = float3(0.0f); float rough = clamp(ar.a, 0.04f, 0.99f), ao_v = sg.w, nn_sheen = 0.0f; float2 sxy = sg.xy;
    if (nn_cfg.x > 1e-4f) {
        float mip_lod = max(0.0f, log2(max(max(length(dux), length(duy)) * 1024.0f, 1e-4f))), att = saturate(nn_cfg.x) * exp(-mip_lod * max(nn_cfg.y, 0.0f));
        float2 nuv = nnet_cb_warp_uv(uv01); float4 na = c_nn_alb.SampleLevel(asamp, nuv, mip_lod), nn = c_nn_nrm.SampleLevel(asamp, nuv, mip_lod);
        alb = clamp(alb * (float3(1.0f) + na.rgb * att), float3(0.015f), float3(0.96f)); sxy += nn.xy * (0.50f * att); rough = clamp(rough + na.a * att, 0.04f, 0.99f); ao_v = clamp(ao_v + nn.z * att, 0.12f, 1.0f);
    }
    float3 Nraw = Ng - (Tg * sxy.x + Bg * sxy.y), Ns = (dot(Nraw, Nraw) > 1e-10f) ? (Nraw * rsqrt(dot(Nraw, Nraw))) : Ng; if (dot(Ns, V) < 0.02f) Ns = normalize(lerp(Ns, Ng, 0.5f));
    float3 H = normalize(V + L); float met = saturate(sg.z), NL = saturate(dot(Ns, L)), NV = max(dot(Ns, V), 0.05f), NH = saturate(dot(Ns, H)), VH = saturate(dot(V, H)), a = max(rough * rough, 0.002f), a2 = a * a, d = (NH * NH) * (a2 - 1.0f) + 1.0f;
    if (nn_cfg.x > 1e-4f) { NnetOptOut op = nnet_eval_optics_cb(nn_opt, NV, NL, dot(H, Tg), rough, nn_cfg.w, nn_cfg.x); nn_spec = op.delta_spec; nn_sheen = op.delta_sheen; }
    float D = a2 / max(ARENA_PI * d * d, 1e-6f), Vis = 0.5f / max(NL * sqrt(NV * NV * (1.0f - a2) + a2) + NV * sqrt(NL * NL * (1.0f - a2) + a2), 1e-5f);
    float3 F0 = lerp(float3(0.04f), alb, met), F = F0 + (float3(1.0f) - F0) * pow(saturate(1.0f - VH), 5.0f), dir = ((1.0f - F) * (1.0f - met) * alb * (1.0f / ARENA_PI) + D * Vis * F + max(nn_spec, float3(0.0f))) * u.light_color.rgb * (u.light_dir.w * NL);
    return float4(arena_agx((dir + alb * (nn_sheen * (0.35f + 0.65f * NL)) * u.light_color.w + eval_ibl(Ns, V, L, alb, rough, met, u.light_color.w, ao_v)) * u.camera_pos.w), 1.0f);
}
[shader("compute")] [numthreads(8, 8, 1)]
void cs_horizon_ao(uint3 tid : SV_DispatchThreadID, ConstantBuffer<CompParams> p, Texture2D<float> in_hmm, Texture2D<float4> in_orm, RWTexture2D<float4> out_orm, RWTexture2D<float4> out_aniso) {
    if (tid.x >= p.res || tid.y >= p.res) return;
    int r = int(p.res), x = int(tid.x), y = int(tid.y); float hc = in_hmm.Load(int3(x, y, 0)); float4 orm = in_orm.Load(int3(x, y, 0));
    float px_mm = max(p.tile_m * 1000.0f / float(p.res), 1e-4f), r_sc = max(float(p.res) / 512.0f, 0.5f), vis_sum = 0.0f;
    static const float2 dirs[8] = { float2(1,0), float2(0.70710678f,0.70710678f), float2(0,1), float2(-0.70710678f,0.70710678f), float2(-1,0), float2(-0.70710678f,-0.70710678f), float2(0,-1), float2(0.70710678f,-0.70710678f) };
    static const float radii[8] = { 1.0f, 2.0f, 4.0f, 7.0f, 11.0f, 16.0f, 22.0f, 30.0f };
    for (int d = 0; d < 8; ++d) {
        float max_sin = 0.0f;
        for (int s = 0; s < 8; ++s) {
            float rp = max(radii[s] * r_sc, 1.0f), dh = in_hmm.Load(int3((x + int(round(dirs[d].x * rp)) + r * 4) % r, (y + int(round(dirs[d].y * rp)) + r * 4) % r, 0)) - hc;
            if (dh > 0.08f) { float t = (dh - 0.08f) / max(rp * px_mm * 1.65f, 1e-3f), att = 1.0f - (float(s) / 9.0f) * (float(s) / 9.0f) * 0.45f; max_sin = max(max_sin, (t * rsqrt(1.0f + t * t)) * att); }
        }
        vis_sum += 1.0f - saturate(max_sin);
    }
    float hao_eff = lerp(1.0f, pow(saturate(vis_sum * 0.125f), 0.70f + 0.45f * p.hao_strength), saturate(p.hao_strength));
    float ao_final = (p.hao_strength > 1e-4f) ? clamp(lerp(orm.x * hao_eff, hao_eff, 0.40f * saturate(p.hao_strength)), 0.12f, 1.0f) : orm.x;
    out_orm[tid.xy] = float4(ao_final, orm.y, orm.z, 1.0f);
    float hpx = in_hmm.Load(int3((x + 1) % r, y, 0)), hmx = in_hmm.Load(int3((x + r - 1) % r, y, 0)), hpy = in_hmm.Load(int3(x, (y + 1) % r, 0)), hmy = in_hmm.Load(int3(x, (y + r - 1) % r, 0));
    float step_m = (2.0f / float(p.res)) * max(p.tile_m, 1e-4f), gx = clamp(((hpx - hmx) * 0.001f) / step_m, -8.0f, 8.0f), gy = clamp(((hpy - hmy) * 0.001f) / step_m, -8.0f, 8.0f);
    float2 bdir = float2(cos(p.aniso_rot_rad), sin(p.aniso_rot_rad)), flow = bdir; float glen = length(float2(gx, gy));
    if (glen > 1e-4f) { float2 gp = float2(-gy, gx) / glen; if (dot(gp, bdir) < 0.0f) gp = -gp; flow = normalize(lerp(bdir, gp, smoothstep(0.05f, 0.65f, glen))); }
    out_aniso[tid.xy] = float4(flow * 0.5f + 0.5f, saturate(p.aniso_strength * (0.55f + 0.45f * ao_final)), 1.0f);
}
[shader("compute")] [numthreads(8, 8, 1)]
void cs_zone_h_norm(uint3 tid : SV_DispatchThreadID, ConstantBuffer<CompParams> p, Texture2D<float4> in_hm, RWTexture2D<float> out_h) {
    if (tid.x >= p.res || tid.y >= p.res) return;
    out_h[tid.xy] = saturate((in_hm.Load(int3(int2(tid.xy), 0)).x - p.h_min_mm) * p.inv_span_mm);
}
[shader("compute")] [numthreads(8, 8, 1)]
void cs_apply_zone_nnet(uint3 tid : SV_DispatchThreadID, ConstantBuffer<float4> cfg, Texture2D<float4> in_na, Texture2D<float4> in_nn, RWTexture2D<float4> io_ar, RWTexture2D<float4> io_hm, RWTexture2D<float4> out_dn) {
    uint w, h; io_ar.GetDimensions(w, h); if (tid.x >= w || tid.y >= h) return;
    float att = saturate(cfg.x); if (att <= 1e-4f) { out_dn[tid.xy] = float4(0.0f); return; }
    int3 p = int3(int2(tid.xy), 0); float4 ar = io_ar[tid.xy], hm = io_hm[tid.xy], na = in_na.Load(p), nn = in_nn.Load(p);
    io_ar[tid.xy] = float4(clamp(ar.rgb * (float3(1.0f) + na.rgb * att), float3(0.015f), float3(0.96f)), clamp(ar.a + na.a * att, 0.04f, 0.99f));
    io_hm[tid.xy] = float4(hm.x, hm.y, clamp(hm.z + nn.z * att, 0.12f, 1.0f), hm.w); out_dn[tid.xy] = float4(nn.xy * att, nn.z * att, 0.0f);
}
[shader("compute")] [numthreads(8, 8, 1)]
void cs_apply_comp_dn(uint3 tid : SV_DispatchThreadID, ConstantBuffer<CompParams> p, Texture2DArray<float4> z_hm, Texture2DArray<float4> z_dn, Texture2D<float4> in_orm, RWTexture2D<float4> io_nrm, RWTexture2D<float4> io_sg) {
    if (tid.x >= p.res || tid.y >= p.res) return;
    int2 xy = int2(tid.xy); float2 uv = (float2(tid.xy) + 0.5f) / float(p.res); float4 dn = z_dn.Load(int4(xy, 0, 0));
    if (p.num_zones > 1u) {
        float nz = float(p.num_zones), zn = (mk_fbm_tile(uv, int2(4, 4), 3, 0.5f, p.seed + 311u) * 0.65f + mk_fbm_tile(uv, int2(14, 14), 3, 0.55f, p.seed + 521u) * 0.35f - 0.5f) * (2.0f * p.noise_amp);
        float zp = clamp(uv.y + zn, 0.0f, 0.9999f) * nz - 0.5f; int z0 = clamp(int(floor(zp)), 0, int(p.num_zones) - 1), z1 = min(z0 + 1, int(p.num_zones) - 1);
        float w_uv = smoothstep(0.5f - p.tw_band * 0.5f, 0.5f + p.tw_band * 0.5f, saturate(zp - float(z0))); dn = z_dn.Load(int4(xy, z0, 0));
        if (z1 != z0 && w_uv > 1e-4f) {
            float h_diff = clamp((z_hm.Load(int4(xy, z1, 0)).x - z_hm.Load(int4(xy, z0, 0)).x) * p.inv_span_mm, -1.0f, 1.0f) * 0.32f;
            float h_mic = (mk_fbm_tile(uv, int2(28, 28), 2, 0.5f, p.seed + 733u) - 0.5f) * (2.4f * p.noise_amp);
            dn = lerp(dn, z_dn.Load(int4(xy, z1, 0)), smoothstep(0.0f, 1.0f, saturate(w_uv + clamp(h_diff + h_mic, -0.35f, 0.35f) * (4.0f * w_uv * (1.0f - w_uv)))));
        }
    }
    float4 sg = io_sg[tid.xy], orm = in_orm.Load(int3(xy, 0)); float gx = clamp(sg.x + dn.x * 0.50f, -8.0f, 8.0f), gy = clamp(sg.y + dn.y * 0.50f, -8.0f, 8.0f);
    io_nrm[tid.xy] = float4(normalize(float3(-gx, -gy, 1.0f)) * 0.5f + 0.5f, orm.x); io_sg[tid.xy] = float4(gx, gy, sg.z, orm.x);
}
[shader("compute")] [numthreads(8, 8, 1)]
void cs_ntc_to_cook(uint3 tid : SV_DispatchThreadID, ConstantBuffer<CompParams> p, Texture2D<float4> in_ar, Texture2D<float4> in_nh, Texture2D<float> in_ao, RWTexture2D<float4> out_alb, RWTexture2D<float4> out_nrm, RWTexture2D<float4> out_orm, RWTexture2D<float> out_h, RWTexture2D<float4> out_lin, RWTexture2D<float4> out_sg, RWTexture2D<float4> out_aniso) {
    if (tid.x >= p.res || tid.y >= p.res) return;
    int3 xy = int3(int2(tid.xy), 0); float4 ar = in_ar.Load(xy), nh = in_nh.Load(xy); float ao = clamp(pow(saturate(in_ao.Load(xy)), 1.38f), 0.10f, 1.0f);
    float3 N = normalize(nh.xyz); float gx = clamp(-N.x / max(N.z, 0.18f) * 1.48f, -5.0f, 5.0f), gy = clamp(N.y / max(N.z, 0.18f) * 1.48f, -5.0f, 5.0f);
    out_alb[tid.xy] = float4(lin2srgb(ar.rgb), saturate(ar.a)); out_lin[tid.xy] = float4(ar.rgb, saturate(ar.a)); out_orm[tid.xy] = float4(ao, saturate(ar.a), 0.0f, 1.0f); out_h[tid.xy] = saturate(nh.w); out_nrm[tid.xy] = float4(N * 0.5f + 0.5f, ao); out_sg[tid.xy] = float4(gx, gy, 0.0f, ao); out_aniso[tid.xy] = float4(0.5f, 0.5f, 0.0f, 1.0f);
}
"""
COOK_HOST_MM = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "arena_geom.hpp"
#include "arena_image.hpp"
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
namespace fs = std::filesystem;
struct ZoneEvalParams { uint32_t seed, res; float tile_m, wetness, wear, moss, dust, _p0; }; struct CompParams { uint32_t res, num_zones, seed, _p0; float tile_m, h_min_mm, inv_span_mm, tw_band, noise_amp, wetness, hao_strength, aniso_strength, aniso_rot_rad, _p1, _p2, _p3; };
struct Bc7MipParams { uint32_t src_width, src_height, blocks_x, blocks_y, mip_level, _p0, _p1, _p2; }; struct GpuMesh { id<MTLBuffer> src = nil, dst = nil, idx = nil; uint32_t vc = 0, ic = 0; };
struct NtcDecodeParams { simd::float4 tileUvRect; simd::uint4 tileDims, pyrGrids, pyrQ, pyrS, mlpQ, mlpS, mlpE; };
static bool save_img(const std::string& path, const void* data, uint32_t w, uint32_t h, int mode) {
    CGColorSpaceRef cs = mode == 2 ? CGColorSpaceCreateDeviceGray() : (mode == 0 ? CGColorSpaceCreateWithName(kCGColorSpaceSRGB) : CGColorSpaceCreateDeviceRGB());
    CGContextRef ctx = CGBitmapContextCreate((void*)data, w, h, mode == 2 ? 16 : 8, mode == 2 ? w * 2 : w * 4, cs, mode == 2 ? ((uint32_t)kCGImageAlphaNone | (uint32_t)kCGBitmapByteOrder16Host) : ((uint32_t)kCGImageAlphaNoneSkipLast | (uint32_t)kCGBitmapByteOrder32Big));
    if (!ctx) { CGColorSpaceRelease(cs); return false; }
    CGImageRef img = CGBitmapContextCreateImage(ctx); NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageDestinationRef dst = CGImageDestinationCreateWithURL((__bridge CFURLRef)url, (__bridge CFStringRef)UTTypePNG.identifier, 1, nullptr);
    bool ok = dst && img && (CGImageDestinationAddImage(dst, img, nullptr), CGImageDestinationFinalize(dst));
    if (dst) CFRelease(dst); if (img) CGImageRelease(img); CGContextRelease(ctx); CGColorSpaceRelease(cs); return ok;
}
static GpuMesh upload_mesh(id<MTLDevice> d, const CpuMesh& c) { GpuMesh g; g.vc = (uint32_t)c.vertices.size(); g.ic = (uint32_t)c.indices.size(); g.src = [d newBufferWithBytes:c.vertices.data() length:g.vc * sizeof(VertexIn) options:MTLResourceStorageModeShared]; g.dst = [d newBufferWithLength:g.vc * sizeof(DisplacedVertex) options:MTLResourceStorageModePrivate]; g.idx = [d newBufferWithBytes:c.indices.data() length:g.ic * sizeof(uint32_t) options:MTLResourceStorageModeShared]; return g; }
int main(int argc, const char** argv) {
@autoreleasepool {
    std::string compPath, bc7Path, nnetPath, ntcPath, ntcWeights, zoneCsv, zoneNnetCsv, outDir, nnPath; uint32_t res = 1024u, seed = 42u, doBc7 = 0u, doShow = 0u;
    float h_min = -12.0f, h_max = 8.0f, wet = 0.0f, tw_b = 0.4f, amp = 0.035f, hao_s = 1.0f, aniso_s = 0.0f, aniso_rot = 0.0f, tile_m = 0.90f, nn_str = 0.0f, nn_fade = 0.45f, nn_mid = 0.5f, nn_shid = 0.25f;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        if (a == "--comp-lib") compPath = argv[i + 1]; else if (a == "--bc7-lib") bc7Path = argv[i + 1]; else if (a == "--nnet-lib") nnetPath = argv[i + 1]; else if (a == "--ntc-lib") ntcPath = argv[i + 1]; else if (a == "--ntc-weights") ntcWeights = argv[i + 1]; else if (a == "--zone-libs") zoneCsv = argv[i + 1]; else if (a == "--zone-nnets") zoneNnetCsv = argv[i + 1]; else if (a == "--out") outDir = argv[i + 1];
        else if (a == "--res") res = (uint32_t)std::stoul(argv[i + 1]); else if (a == "--seed") seed = (uint32_t)std::stoul(argv[i + 1]); else if (a == "--tile-m") tile_m = std::stof(argv[i + 1]);
        else if (a == "--h-min-mm") h_min = std::stof(argv[i + 1]); else if (a == "--h-max-mm") h_max = std::stof(argv[i + 1]); else if (a == "--wetness") wet = std::stof(argv[i + 1]);
        else if (a == "--tw-band") tw_b = std::stof(argv[i + 1]); else if (a == "--amp") amp = std::stof(argv[i + 1]); else if (a == "--hao-strength") hao_s = std::stof(argv[i + 1]);
        else if (a == "--aniso-strength") aniso_s = std::stof(argv[i + 1]); else if (a == "--aniso-rot-deg") aniso_rot = std::stof(argv[i + 1]) * 0.0174532925f;
        else if (a == "--bc7") doBc7 = (uint32_t)std::stoul(argv[i + 1]); else if (a == "--showcase") doShow = (uint32_t)std::stoul(argv[i + 1]);
        else if (a == "--nn-weights") nnPath = argv[i + 1]; else if (a == "--nn-strength") nn_str = std::stof(argv[i + 1]); else if (a == "--nn-mip-fade") nn_fade = std::stof(argv[i + 1]);
        else if (a == "--nn-mat-id") nn_mid = std::stof(argv[i + 1]); else if (a == "--nn-sheen-id") nn_shid = std::stof(argv[i + 1]);
    }
    std::vector<std::string> zlibs, znnets; std::stringstream ss(zoneCsv), ssn(zoneNnetCsv); std::string tok;
    while (std::getline(ss, tok, ',')) if (!tok.empty()) zlibs.push_back(tok);
    while (std::getline(ssn, tok, ',')) znnets.push_back(tok);
    bool hasZoneNnet = false;
    if (nn_str > 1e-4f) for (const auto& zp : znnets) if (!zp.empty() && zp != "-" && fs::is_regular_file(zp)) { hasZoneNnet = true; break; }
    bool useNtc = (!ntcWeights.empty() && !ntcPath.empty() && fs::is_regular_file(ntcWeights));
    if (compPath.empty() || (!useNtc && zlibs.empty()) || outDir.empty()) return 2;
    fs::create_directories(outDir); id<MTLDevice> dev = MTLCreateSystemDefaultDevice(); if (!dev) return 1;
    NSError* err = nil;
    auto loadLib = [&](const std::string& p) { id<MTLLibrary> l = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:p.c_str()]] error:&err]; if (!l) std::exit(1); return l; };
    auto mkC = [&](id<MTLLibrary> l, NSString* n) { id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[l newFunctionWithName:n] error:&err]; if (!p) std::exit(3); return p; };
    id<MTLLibrary> cLib = loadLib(compPath), bLib = doBc7 ? loadLib(bc7Path) : nil; id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLComputePipelineState> psoComp = mkC(cLib, @"cs_composite_zones"), psoHao = mkC(cLib, @"cs_horizon_ao"), psoNrm = mkC(cLib, @"cs_height_to_normal"), psoBc7 = doBc7 ? mkC(bLib, @"cs_bc7_compress_mip") : nil;
    auto mkArr = [&](uint32_t slices) { MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:res height:res mipmapped:NO]; td.textureType = MTLTextureType2DArray; td.arrayLength = slices; td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite; td.storageMode = MTLStorageModePrivate; return [dev newTextureWithDescriptor:td]; };
    auto mkT = [&](MTLPixelFormat f, uint32_t w, uint32_t h, bool mip, MTLTextureUsage u, MTLStorageMode s) { MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:mip]; td.usage = u; td.storageMode = s; return [dev newTextureWithDescriptor:td]; };
    auto rw = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite; id<MTLTexture> zAr = useNtc ? nil : mkArr((uint32_t)zlibs.size()), zHm = useNtc ? nil : mkArr((uint32_t)zlibs.size());
    id<MTLTexture> tAlb = mkT(MTLPixelFormatRGBA8Unorm, res, res, NO, rw, MTLStorageModeShared), tNrm = mkT(MTLPixelFormatRGBA8Unorm, res, res, NO, rw, MTLStorageModeShared), tOrmRaw = mkT(MTLPixelFormatRGBA8Unorm, res, res, NO, rw, MTLStorageModePrivate), tOrm = mkT(MTLPixelFormatRGBA8Unorm, res, res, NO, rw, MTLStorageModeShared);
    id<MTLTexture> tAniso = mkT(MTLPixelFormatRGBA8Unorm, res, res, NO, rw, MTLStorageModeShared), tHmm = mkT(MTLPixelFormatR32Float, res, res, NO, rw, MTLStorageModePrivate), tH = mkT(MTLPixelFormatR16Unorm, res, res, YES, rw, MTLStorageModeShared), tLin = mkT(MTLPixelFormatRGBA16Float, res, res, YES, rw, MTLStorageModePrivate), tSg = mkT(MTLPixelFormatRGBA16Float, res, res, YES, rw, MTLStorageModePrivate);
    double bake_ms = 0.0, nnet_ms = 0.0, comp_ms = 0.0, bc7_ms = 0.0, arena_gpu_ms = 0.0;
    float h_span = std::max(h_max - h_min, 0.5f);
    CompParams cp = { res, (uint32_t)std::max<size_t>(zlibs.size(), 1u), seed, 0u, tile_m, h_min, 1.0f / h_span, tw_b, amp, wet, hao_s, aniso_s, aniso_rot, 0.0f, 0.0f, 0.0f };
    if (useNtc) {
        std::ifstream nf(ntcWeights, std::ios::binary); std::vector<uint8_t> nb((std::istreambuf_iterator<char>(nf)), std::istreambuf_iterator<char>());
        if (nb.size() < 64u || std::memcmp(nb.data(), "ANET", 4) != 0) return 4;
        auto u32 = [&](size_t o) { uint32_t v; std::memcpy(&v, nb.data() + o, 4); return v; };
        uint32_t g[4] = { u32(12), u32(16), u32(20), u32(24) }, c[4] = { u32(28), u32(32), u32(36), u32(40) }, cur = 0u, pq[4]{}, ps[4]{}, qw1, sw1, qw2, sw2, qw3, sw3;
        auto pushB = [&](uint32_t nel, uint32_t& qw, uint32_t& sw) { qw = cur / 4u; cur += nel; sw = cur / 4u; cur += (nel / 16u) * 2u; };
        for (int l = 0; l < 4; ++l) pushB(g[l] * g[l] * c[l], pq[l], ps[l]);
        pushB(512u, qw1, sw1); pushB(1024u, qw2, sw2); pushB(256u, qw3, sw3); uint32_t b1 = cur / 4u; cur += 64u; uint32_t b2 = cur / 4u; cur += 64u; uint32_t b3 = cur / 4u;
        NtcDecodeParams np = { simd::make_float4(0,0,1,1), simd::make_uint4(res,res,0,1), simd::make_uint4(g[0],g[1],g[2],g[3]), simd::make_uint4(pq[0],pq[1],pq[2],pq[3]), simd::make_uint4(ps[0],ps[1],ps[2],ps[3]), simd::make_uint4(qw1,qw2,qw3,b1), simd::make_uint4(sw1,sw2,sw3,b2), simd::make_uint4(b3,0,0,0) };
        id<MTLBuffer> ntcBuf = [dev newBufferWithBytes:nb.data() + 64 length:nb.size() - 64 options:MTLResourceStorageModeShared];
        id<MTLTexture> tNtcAr = mkT(MTLPixelFormatRGBA16Float, res, res, NO, rw, MTLStorageModePrivate), tNtcNh = mkT(MTLPixelFormatRGBA16Float, res, res, NO, rw, MTLStorageModePrivate), tNtcAo = mkT(MTLPixelFormatR32Float, res, res, NO, rw, MTLStorageModePrivate);
        id<MTLComputePipelineState> psoNtc = mkC(loadLib(ntcPath), @"cs_ntc_decode_tile"), psoConv = mkC(cLib, @"cs_ntc_to_cook");
        id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:psoNtc]; [ce setBytes:&np length:sizeof(np) atIndex:0]; [ce setBuffer:ntcBuf offset:0 atIndex:1]; [ce setTexture:tNtcAr atIndex:0]; [ce setTexture:tNtcNh atIndex:1]; [ce setTexture:tNtcAo atIndex:2]; [ce dispatchThreads:MTLSizeMake(res, res, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [ce setComputePipelineState:psoConv]; [ce setBytes:&cp length:sizeof(cp) atIndex:15]; [ce setTexture:tNtcAr atIndex:32]; [ce setTexture:tNtcNh atIndex:33]; [ce setTexture:tNtcAo atIndex:34]; [ce setTexture:tAlb atIndex:35]; [ce setTexture:tNrm atIndex:36]; [ce setTexture:tOrm atIndex:37]; [ce setTexture:tH atIndex:38]; [ce setTexture:tLin atIndex:39]; [ce setTexture:tSg atIndex:40]; [ce setTexture:tAniso atIndex:41]; [ce dispatchThreads:MTLSizeMake(res, res, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)]; [ce endEncoding];
        if (doShow) { id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder]; [be generateMipmapsForTexture:tLin]; [be generateMipmapsForTexture:tSg]; [be generateMipmapsForTexture:tH]; [be endEncoding]; }
        [cb commit]; [cb waitUntilCompleted]; nnet_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    } else {
    for (size_t zi = 0; zi < zlibs.size(); ++zi) {
        id<MTLComputePipelineState> psoZ = mkC(loadLib(zlibs[zi]), @"cs_eval_zone");
        id<MTLTexture> sAr = [zAr newTextureViewWithPixelFormat:MTLPixelFormatRGBA16Float textureType:MTLTextureType2D levels:NSMakeRange(0,1) slices:NSMakeRange(zi,1)], sHm = [zHm newTextureViewWithPixelFormat:MTLPixelFormatRGBA16Float textureType:MTLTextureType2D levels:NSMakeRange(0,1) slices:NSMakeRange(zi,1)];
        id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder]; ZoneEvalParams zp = { seed, res, tile_m, wet, 0.25f, 0.0f, 0.15f, 0.0f };
        [ce setComputePipelineState:psoZ]; [ce setBytes:&zp length:sizeof(zp) atIndex:0]; [ce setTexture:sAr atIndex:0]; [ce setTexture:sHm atIndex:1]; [ce dispatchThreads:MTLSizeMake(res, res, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)]; [ce endEncoding]; [cb commit]; [cb waitUntilCompleted];
        bake_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }
    id<MTLTexture> zDn = nil;
    if (hasZoneNnet) {
        zDn = mkArr((uint32_t)zlibs.size()); id<MTLTexture> tZh = mkT(MTLPixelFormatR32Float, res, res, NO, rw, MTLStorageModePrivate), tZna = mkT(MTLPixelFormatRGBA16Float, res, res, NO, rw, MTLStorageModePrivate), tZnn = mkT(MTLPixelFormatRGBA16Float, res, res, NO, rw, MTLStorageModePrivate);
        id<MTLComputePipelineState> psoNnet = mkC(loadLib(nnetPath), @"cs_nnet_micro_relief"), psoZh = mkC(cLib, @"cs_zone_h_norm"), psoApplyZ = mkC(cLib, @"cs_apply_zone_nnet");
        std::unordered_map<std::string, id<MTLBuffer>> nnCache; simd::float4 zCfgOn = simd::make_float4(nn_str, nn_fade, nn_mid, nn_shid), zCfgOff = simd::make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (size_t zi = 0; zi < zlibs.size(); ++zi) {
            id<MTLTexture> sAr = [zAr newTextureViewWithPixelFormat:MTLPixelFormatRGBA16Float textureType:MTLTextureType2D levels:NSMakeRange(0,1) slices:NSMakeRange(zi,1)], sHm = [zHm newTextureViewWithPixelFormat:MTLPixelFormatRGBA16Float textureType:MTLTextureType2D levels:NSMakeRange(0,1) slices:NSMakeRange(zi,1)], sDn = [zDn newTextureViewWithPixelFormat:MTLPixelFormatRGBA16Float textureType:MTLTextureType2D levels:NSMakeRange(0,1) slices:NSMakeRange(zi,1)];
            bool bound = (zi < znnets.size() && !znnets[zi].empty() && znnets[zi] != "-" && fs::is_regular_file(znnets[zi]));
            id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
            if (bound) {
                auto it = nnCache.find(znnets[zi]);
                if (it == nnCache.end()) { std::ifstream nf(znnets[zi], std::ios::binary); std::vector<uint8_t> nb((std::istreambuf_iterator<char>(nf)), std::istreambuf_iterator<char>()); it = nnCache.emplace(znnets[zi], [dev newBufferWithBytes:nb.data() length:nb.size() options:MTLResourceStorageModeShared]).first; }
                [ce setComputePipelineState:psoZh]; [ce setBytes:&cp length:sizeof(cp) atIndex:12]; [ce setTexture:sHm atIndex:20]; [ce setTexture:tZh atIndex:21]; [ce dispatchThreads:MTLSizeMake(res, res, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [ce setComputePipelineState:psoNnet]; [ce setBytes:&zCfgOn length:sizeof(zCfgOn) atIndex:0]; [ce setBuffer:it->second offset:0 atIndex:1]; [ce setTexture:sAr atIndex:0]; [ce setTexture:tZh atIndex:1]; [ce setTexture:tZna atIndex:2]; [ce setTexture:tZnn atIndex:3]; [ce dispatchThreads:MTLSizeMake(res, res, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [ce setComputePipelineState:psoApplyZ]; [ce setBytes:&zCfgOn length:sizeof(zCfgOn) atIndex:13]; [ce setTexture:tZna atIndex:22]; [ce setTexture:tZnn atIndex:23]; [ce setTexture:sAr atIndex:24]; [ce setTexture:sHm atIndex:25]; [ce setTexture:sDn atIndex:26]; [ce dispatchThreads:MTLSizeMake(res, res, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            } else { [ce setComputePipelineState:psoApplyZ]; [ce setBytes:&zCfgOff length:sizeof(zCfgOff) atIndex:13]; [ce setTexture:tZna atIndex:22]; [ce setTexture:tZnn atIndex:23]; [ce setTexture:sAr atIndex:24]; [ce setTexture:sHm atIndex:25]; [ce setTexture:sDn atIndex:26]; [ce dispatchThreads:MTLSizeMake(res, res, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)]; }
            [ce endEncoding]; [cb commit]; [cb waitUntilCompleted]; if (bound) nnet_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
    }
    {
        id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:psoComp]; [ce setBytes:&cp length:sizeof(cp) atIndex:0]; [ce setTexture:zAr atIndex:0]; [ce setTexture:zHm atIndex:1]; [ce setTexture:tAlb atIndex:2]; [ce setTexture:tOrmRaw atIndex:3]; [ce setTexture:tHmm atIndex:4]; [ce setTexture:tLin atIndex:5]; [ce dispatchThreads:MTLSizeMake(res, res, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [ce setComputePipelineState:psoHao]; [ce setBytes:&cp length:sizeof(cp) atIndex:11]; [ce setTexture:tHmm atIndex:16]; [ce setTexture:tOrmRaw atIndex:17]; [ce setTexture:tOrm atIndex:18]; [ce setTexture:tAniso atIndex:19]; [ce dispatchThreads:MTLSizeMake(res, res, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [ce setComputePipelineState:psoNrm]; [ce setBytes:&cp length:sizeof(cp) atIndex:1]; [ce setTexture:tHmm atIndex:6]; [ce setTexture:tOrm atIndex:7]; [ce setTexture:tNrm atIndex:8]; [ce setTexture:tH atIndex:9]; [ce setTexture:tSg atIndex:10]; [ce dispatchThreads:MTLSizeMake(res, res, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        if (hasZoneNnet) { id<MTLComputePipelineState> psoApplyC = mkC(cLib, @"cs_apply_comp_dn"); [ce setComputePipelineState:psoApplyC]; [ce setBytes:&cp length:sizeof(cp) atIndex:14]; [ce setTexture:zHm atIndex:27]; [ce setTexture:zDn atIndex:28]; [ce setTexture:tOrm atIndex:29]; [ce setTexture:tNrm atIndex:30]; [ce setTexture:tSg atIndex:31]; [ce dispatchThreads:MTLSizeMake(res, res, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)]; }
        [ce endEncoding];
        if (doShow) { id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder]; [be generateMipmapsForTexture:tLin]; [be generateMipmapsForTexture:tSg]; [be generateMipmapsForTexture:tH]; [be endEncoding]; }
        [cb commit]; [cb waitUntilCompleted]; comp_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }
    }
    if (doBc7) {
        uint32_t bx = (res + 3u) / 4u, by = (res + 3u) / 4u; size_t bbytes = (size_t)bx * by * 16u;
        id<MTLBuffer> bAlb = [dev newBufferWithLength:bbytes options:MTLResourceStorageModeShared], bNrm = [dev newBufferWithLength:bbytes options:MTLResourceStorageModeShared];
        Bc7MipParams bp = { res, res, bx, by, 0u, 0u, 0u, 0u }; id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:psoBc7]; [ce setBytes:&bp length:sizeof(bp) atIndex:0]; [ce setTexture:tAlb atIndex:0]; [ce setBuffer:bAlb offset:0 atIndex:1]; [ce dispatchThreads:MTLSizeMake(bx, by, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [ce setBytes:&bp length:sizeof(bp) atIndex:0]; [ce setTexture:tNrm atIndex:0]; [ce setBuffer:bNrm offset:0 atIndex:1]; [ce dispatchThreads:MTLSizeMake(bx, by, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)]; [ce endEncoding]; [cb commit]; [cb waitUntilCompleted]; bc7_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        std::ofstream(outDir + "/bc7_albedo_rough.bin", std::ios::binary).write((const char*)bAlb.contents, bbytes); std::ofstream(outDir + "/bc7_normal_ao.bin", std::ios::binary).write((const char*)bNrm.contents, bbytes);
    }
    std::vector<uint8_t> rgba((size_t)res * res * 4u); std::vector<uint16_t> h16((size_t)res * res); MTLRegion reg = MTLRegionMake2D(0, 0, res, res);
    [tAlb getBytes:rgba.data() bytesPerRow:res*4u fromRegion:reg mipmapLevel:0]; if (!save_img(outDir+"/albedo.png", rgba.data(), res, res, 0)) return 5;
    [tNrm getBytes:rgba.data() bytesPerRow:res*4u fromRegion:reg mipmapLevel:0]; if (!save_img(outDir+"/normal.png", rgba.data(), res, res, 1)) return 5;
    [tOrm getBytes:rgba.data() bytesPerRow:res*4u fromRegion:reg mipmapLevel:0]; if (!save_img(outDir+"/orm.png", rgba.data(), res, res, 1)) return 5;
    [tAniso getBytes:rgba.data() bytesPerRow:res*4u fromRegion:reg mipmapLevel:0]; if (!save_img(outDir+"/anisotropy.png", rgba.data(), res, res, 1)) return 5;
    [tH getBytes:h16.data() bytesPerRow:res*2u fromRegion:reg mipmapLevel:0]; if (!save_img(outDir+"/height.png", h16.data(), res, res, 2)) return 5;
    if (doShow) {
        auto mkR = [&](NSString* vs, NSString* fs) { MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new]; d.vertexFunction = [cLib newFunctionWithName:vs]; d.fragmentFunction = [cLib newFunctionWithName:fs]; d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm; d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float; id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err]; if (!p) std::exit(6); return p; };
        id<MTLComputePipelineState> psoDisp = mkC(cLib, @"cs_displace_mesh"); id<MTLRenderPipelineState> psoArena = mkR(@"vs_arena", @"fs_arena"), psoSky = mkR(@"vs_sky", @"fs_sky");
        MTLDepthStencilDescriptor* ds = [MTLDepthStencilDescriptor new]; ds.depthCompareFunction = MTLCompareFunctionLessEqual; ds.depthWriteEnabled = YES; id<MTLDepthStencilState> dsOn = [dev newDepthStencilStateWithDescriptor:ds]; ds.depthWriteEnabled = NO; id<MTLDepthStencilState> dsOff = [dev newDepthStencilStateWithDescriptor:ds];
        MTLSamplerDescriptor* asd = [MTLSamplerDescriptor new]; asd.minFilter = asd.magFilter = MTLSamplerMinMagFilterLinear; asd.mipFilter = MTLSamplerMipFilterLinear; asd.maxAnisotropy = 8; asd.sAddressMode = asd.tAddressMode = MTLSamplerAddressModeRepeat; id<MTLSamplerState> aniso = [dev newSamplerStateWithDescriptor:asd];
        id<MTLTexture> colTex = mkT(MTLPixelFormatRGBA8Unorm, kWidth, kHeight, NO, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, MTLStorageModeShared), depTex = mkT(MTLPixelFormatDepth32Float, kWidth, kHeight, NO, MTLTextureUsageRenderTarget, MTLStorageModePrivate);
        GpuMesh floorM = upload_mesh(dev, build_arena_floor()), sceneM = upload_mesh(dev, build_arena_scene(1)); float h_min_m = (useNtc ? -0.006f : h_min * 0.001f), h_span_m = (useNtc ? 0.012f : h_span * 0.001f);
        auto disp = [&](id<MTLCommandBuffer> cb, const GpuMesh& gm, float sc) { id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder]; DisplaceParams dp = { gm.vc, 0u, seed, 1u, sc, tile_m, h_min_m, h_span_m }; [e setComputePipelineState:psoDisp]; [e setBytes:&dp length:sizeof(dp) atIndex:2]; [e setBuffer:gm.src offset:0 atIndex:3]; [e setBuffer:gm.dst offset:0 atIndex:4]; [e setTexture:tH atIndex:11]; [e setSamplerState:aniso atIndex:0]; [e dispatchThreads:MTLSizeMake(gm.vc, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; [e endEncoding]; };
        { id<MTLCommandBuffer> cb = [q commandBuffer]; disp(cb, floorM, 0.0f); disp(cb, sceneM, 0.45f); [cb commit]; [cb waitUntilCompleted]; }
        simd::float3 L = simd::normalize(f3(0.62f, 0.56f, 0.54f)); std::vector<uint8_t> nnBytes(2848, 0u), optBytes(128, 0u); bool hasNnet = false;
        if (!nnPath.empty() && fs::is_regular_file(nnPath)) { std::ifstream nf(nnPath, std::ios::binary); nnBytes.assign((std::istreambuf_iterator<char>(nf)), std::istreambuf_iterator<char>()); hasNnet = (nnBytes.size() >= 64u && *(const uint32_t*)nnBytes.data() == 0x54454E4Eu); }
        if (hasNnet) { uint32_t mg = 0x54454E4Eu, optOff = ((const uint32_t*)nnBytes.data())[9] * 4u; std::copy_n((const uint8_t*)&mg, 4, optBytes.data()); if (optOff + 112u <= nnBytes.size()) std::copy_n(nnBytes.data() + optOff, 112, optBytes.data() + 16); }
        id<MTLBuffer> nnBuf = [dev newBufferWithBytes:nnBytes.data() length:std::max<size_t>(nnBytes.size(), 64u) options:MTLResourceStorageModeShared], nnOptBuf = [dev newBufferWithBytes:optBytes.data() length:128 options:MTLResourceStorageModeShared];
        simd::float4 nnCfg = simd::make_float4((hasNnet && nn_str > 1e-4f) ? nn_str : 0.0f, nn_fade, nn_mid, nn_shid), nnOff = simd::make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        id<MTLTexture> tNnAlb = mkT(MTLPixelFormatRGBA16Float, 1024, 1024, YES, rw, MTLStorageModePrivate), tNnNrm = mkT(MTLPixelFormatRGBA16Float, 1024, 1024, YES, rw, MTLStorageModePrivate);
        if (nnCfg.x > 1e-4f) {
            id<MTLComputePipelineState> psoMr = mkC(loadLib(nnetPath), @"cs_nnet_micro_relief"); id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
            [ce setComputePipelineState:psoMr]; [ce setBytes:&nnCfg length:sizeof(nnCfg) atIndex:0]; [ce setBuffer:nnBuf offset:0 atIndex:1]; [ce setTexture:tLin atIndex:0]; [ce setTexture:tH atIndex:1]; [ce setTexture:tNnAlb atIndex:2]; [ce setTexture:tNnNrm atIndex:3]; [ce dispatchThreads:MTLSizeMake(1024, 1024, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)]; [ce endEncoding];
            id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder]; [be generateMipmapsForTexture:tNnAlb]; [be generateMipmapsForTexture:tNnNrm]; [be endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        const std::vector<CameraPreset> cams = { { "closeup", f3(0.08f,0.38f,0.88f), f3(-0.02f,0.25f,0.44f), 34.0f }, { "silhouette_edge", f3(-1.08f,0.40f,0.65f), f3(-0.62f,0.30f,-0.04f), 34.0f } }; std::vector<uint8_t> srgba((size_t)kWidth * kHeight * 4);
        for (size_t ci = 0; ci < cams.size(); ++ci) {
            const auto& c = cams[ci]; int reps = (ci == 0) ? 20 : 1; std::vector<double> fms; ArenaUniforms u = makeUniforms(c.eye, c.target, c.fov_deg, L, 0u, 5u, false, false, false), su = makeSkyUniforms(c.eye, c.target, c.fov_deg, L); u.disp_cfg = simd::make_float4(h_span_m, tile_m, 0.0f, 0.0f);
            for (int r = 0; r < reps; ++r) {
                id<MTLCommandBuffer> cb = [q commandBuffer]; MTLRenderPassDescriptor* mp = [MTLRenderPassDescriptor renderPassDescriptor];
                mp.colorAttachments[0].texture = colTex; mp.colorAttachments[0].loadAction = MTLLoadActionClear; mp.colorAttachments[0].storeAction = MTLStoreActionStore; mp.colorAttachments[0].clearColor = MTLClearColorMake(0.18, 0.28, 0.44, 1.0);
                mp.depthAttachment.texture = depTex; mp.depthAttachment.loadAction = MTLLoadActionClear; mp.depthAttachment.storeAction = MTLStoreActionDontCare; mp.depthAttachment.clearDepth = 1.0;
                id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:mp]; [e setRenderPipelineState:psoArena]; [e setDepthStencilState:dsOn]; [e setFrontFacingWinding:MTLWindingCounterClockwise]; [e setCullMode:MTLCullModeBack];
                [e setFragmentTexture:tLin atIndex:12]; [e setFragmentTexture:tSg atIndex:13]; [e setFragmentTexture:tNnAlb atIndex:14]; [e setFragmentTexture:tNnNrm atIndex:15]; [e setFragmentSamplerState:aniso atIndex:1]; [e setFragmentBuffer:nnOptBuf offset:0 atIndex:10];
                [e setVertexBytes:&u length:sizeof(u) atIndex:6]; [e setVertexBuffer:sceneM.dst offset:0 atIndex:7]; [e setFragmentBytes:&u length:sizeof(u) atIndex:8]; [e setFragmentBytes:&nnCfg length:sizeof(nnCfg) atIndex:9]; [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:sceneM.ic indexType:MTLIndexTypeUInt32 indexBuffer:sceneM.idx indexBufferOffset:0];
                ArenaUniforms uf = u; uf.flags.z = 1u; [e setVertexBytes:&uf length:sizeof(uf) atIndex:6]; [e setVertexBuffer:floorM.dst offset:0 atIndex:7]; [e setFragmentBytes:&uf length:sizeof(uf) atIndex:8]; [e setFragmentBytes:&nnOff length:sizeof(nnOff) atIndex:9]; [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:floorM.ic indexType:MTLIndexTypeUInt32 indexBuffer:floorM.idx indexBufferOffset:0];
                [e setRenderPipelineState:psoSky]; [e setDepthStencilState:dsOff]; [e setCullMode:MTLCullModeNone]; [e setFragmentBytes:&su length:sizeof(su) atIndex:5]; [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3]; [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (ci == 0 && r >= 10) fms.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1000.0);
            }
            if (ci == 0 && !fms.empty()) { std::sort(fms.begin(), fms.end()); arena_gpu_ms = fms[fms.size() / 2]; }
            [colTex getBytes:srgba.data() bytesPerRow:kWidth * 4 fromRegion:MTLRegionMake2D(0, 0, kWidth, kHeight) mipmapLevel:0]; save_rgba_png(outDir + "/" + c.name + ".png", srgba.data(), kWidth, kHeight);
        }
    }
    std::ofstream(outDir + "/cook_metrics.json") << std::fixed << std::setprecision(4) << "{\"gpu_device\":\"" << dev.name.UTF8String << "\",\"resolution\":" << res << ",\"bake_ms\":" << bake_ms << ",\"nnet_ms\":" << nnet_ms << ",\"composite_ms\":" << comp_ms << ",\"bc7_ms\":" << bc7_ms << ",\"arena_gpu_ms\":" << arena_gpu_ms << "}\n";
}
return 0;
}
"""
def _slangc_bin() -> str: return shutil.which("slangc") or str(Path.home() / ".local" / "bin" / "slangc")
def _build_metallib(slang_file: Path, out_lib: Path, entries: list[str] | None, extra_inc: Path, metal32: bool = False) -> None:
    m_path, a_path, e_flags = out_lib.with_suffix(".metal"), out_lib.with_suffix(".air"), [x for e in (entries or []) for x in ("-entry", e)]
    cap, mstd = (["-capability", "metallib_3_2"] if metal32 else []), (["-std=metal3.2"] if metal32 else [])
    for cmd in ([_slangc_bin(), str(slang_file), "-I", str(SURFACE_POC_DIR), "-I", str(extra_inc), *e_flags, "-target", "metal", *cap, "-o", str(m_path)], ["xcrun", "-sdk", "macosx", "metal", *mstd, "-O2", "-c", str(m_path), "-o", str(a_path)], ["xcrun", "-sdk", "macosx", "metallib", str(a_path), "-o", str(out_lib)]):
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if r.returncode != 0: raise RuntimeError(f"Shader build failed ({slang_file.name}):\n{r.stderr}\n{r.stdout}")
def ensure_cook_runtime(need_bc7: bool) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True); ZONES_CACHE.mkdir(parents=True, exist_ok=True); h = hashlib.sha256(COOK_HOST_MM.encode("utf-8"))
    for hdr in ("arena_geom.hpp", "arena_image.hpp"):
        if (ARENA_DIR / hdr).is_file(): h.update((ARENA_DIR / hdr).read_bytes())
    want_h = h.hexdigest()
    if not (HOST_BIN.is_file() and HOST_HASH.is_file() and HOST_HASH.read_text(encoding="utf-8").strip() == want_h):
        HOST_SRC.write_text(COOK_HOST_MM, encoding="utf-8"); tmp = CACHE_DIR / f"cook_host.tmp.{os.getpid()}"
        r = subprocess.run(["clang++", "-std=c++23", "-ObjC++", "-O2", "-Wall", "-Wextra", "-I", str(ARENA_DIR), str(HOST_SRC), "-framework", "Metal", "-framework", "Foundation", "-framework", "CoreGraphics", "-framework", "ImageIO", "-framework", "UniformTypeIdentifiers", "-o", str(tmp)], capture_output=True, text=True, timeout=30)
        if r.returncode != 0: tmp.unlink(missing_ok=True); raise RuntimeError(f"Failed to compile cook_host:\n{r.stderr}")
        tmp.replace(HOST_BIN); HOST_HASH.write_text(want_h + "\n", encoding="utf-8")
    want_c = hashlib.sha256(COMPOSITE_SLANG.encode("utf-8")).hexdigest()
    if not (COMP_LIB.is_file() and COMP_HASH.is_file() and COMP_HASH.read_text(encoding="utf-8").strip() == want_c):
        cs = CACHE_DIR / "composite.slang"; cs.write_text(COMPOSITE_SLANG, encoding="utf-8"); _build_metallib(cs, COMP_LIB, None, CACHE_DIR); COMP_HASH.write_text(want_c + "\n", encoding="utf-8")
    for src_name, lib_p, hash_p, ep in (("nnet_int8_decoder.slang", NNET_LIB, NNET_HASH, ["cs_nnet_micro_relief"]), ("nnet_ntc_v1_decoder.slang", NTC_LIB, NTC_HASH, ["cs_ntc_decode_tile"])):
        sp = SURFACE_POC_DIR / "mat-neural" / src_name; wh = hashlib.sha256(sp.read_bytes()).hexdigest()
        if not (lib_p.is_file() and hash_p.is_file() and hash_p.read_text(encoding="utf-8").strip() == wh): _build_metallib(sp, lib_p, ep, sp.parent, metal32=True); hash_p.write_text(wh + "\n", encoding="utf-8")
    if need_bc7:
        bc7_src = FV4_DIR / "block_compress_bake.slang"; want_b = hashlib.sha256(bc7_src.read_bytes()).hexdigest()
        if not (BC7_LIB.is_file() and BC7_HASH.is_file() and BC7_HASH.read_text(encoding="utf-8").strip() == want_b): _build_metallib(bc7_src, BC7_LIB, ["cs_bc7_compress_mip"], FV4_DIR); BC7_HASH.write_text(want_b + "\n", encoding="utf-8")
def _compile_zone_cached(wrapper_src: str, needs_ff: bool) -> Path:
    key = hashlib.sha256(wrapper_src.encode("utf-8")).hexdigest()[:16]; out_lib = ZONES_CACHE / f"zone_{key}.metallib"
    if out_lib.is_file(): return out_lib
    zdir = ZONES_CACHE / f"build_{key}_{os.getpid()}"; zdir.mkdir(parents=True, exist_ok=True)
    try:
        wpath = zdir / "w.slang"; wpath.write_text(wrapper_src, encoding="utf-8")
        if needs_ff: (zdir / "mp_ff_bridge.slang").write_text(mat_pipe.FF_BRIDGE_SLANG, encoding="utf-8")
        epath = zdir / "eval.slang"; epath.write_text(ZONE_SLANG_TMPL.replace("{wrapper_slang}", str(wpath)), encoding="utf-8")
        tmp_lib = zdir / "out.metallib"; _build_metallib(epath, tmp_lib, ["cs_eval_zone"], zdir); tmp_lib.replace(out_lib)
    finally: shutil.rmtree(zdir, ignore_errors=True)
    return out_lib
def _compile_recipe_zones(recipe: mat_pipe.MatPipeRecipe, contract: dict[str, Any]) -> list[Path]:
    tasks: list[tuple[str, bool]] = []
    if recipe.zones:
        for z in recipe.zones["items"]:
            zrec = mat_pipe.MatPipeRecipe(name=f"{recipe.name}_{z['name']}", base={"archetype": z["archetype"], "tint": z["tint"], "scale": z["scale"], "rough_bias": z["rough_bias"], "seed": recipe.base["seed"] + z["seed_offset"], "style": z["style"]}, weather=dict(recipe.weather))
            src = mat_pipe.emit_slang_wrapper(zrec, mat_pipe.validate_recipe(zrec))
            if z["piloerection"] > 1e-5: src = src.replace("return mk_clamp_pbr(m);", f"m.height_mm *= {1.0 + 0.16 * z['piloerection']:.4f}f; m.roughness = clamp(m.roughness - {0.04 * z['piloerection']:.4f}f, 0.04f, 1.0f); return mk_clamp_pbr(m);")
            tasks.append((src, z["archetype"] == "forest_floor_leaf_litter"))
    else: tasks.append((mat_pipe.emit_slang_wrapper(recipe, contract), "forest_floor_leaf_litter" in {recipe.base["archetype"], *([recipe.overlay["archetype"]] if recipe.overlay else [])}))
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(tasks), 6)) as pool: return list(pool.map(lambda t: _compile_zone_cached(t[0], t[1]), tasks))
def cook_recipe(recipe_path: Path, out_dir: Path, res: int = 1024, bc7: bool = False, glb: bool = False, showcase: bool = False, neural_weights: Path | None = None, neural_strength: float | None = None, neural_mip_fade: float | None = None) -> dict[str, Any]:
    t0 = time.perf_counter(); recipe = mat_pipe.parse_mat_pipe(recipe_path.read_text(encoding="utf-8")); contract = mat_pipe.validate_recipe(recipe); out_dir.mkdir(parents=True, exist_ok=True); ensure_cook_runtime(need_bc7=bc7)
    t_cmp = time.perf_counter(); ntc_cfg = contract.get("ntc_material") or {}; ntc_w = str((SURFACE_POC_DIR / ntc_cfg["weights"]).resolve()) if ntc_cfg.get("weights") else ""; zone_libs = [] if ntc_w else _compile_recipe_zones(recipe, contract); compile_ms = (time.perf_counter() - t_cmp) * 1000.0
    nz = max(len(zone_libs), 1); tw_b = min(max(recipe.zones["transition_width"] * nz, 0.12), 0.92) if recipe.zones else 0.4; amp = recipe.zones["organic_noise_amp"] if recipe.zones else 0.0; opt = contract["optics"]; tile_m = max(float(opt["physical_tile_cm"]) * 0.01, 0.01)
    nd = contract.get("neural_detail") or {}; z_binds = nd.get("zone_bindings") if (not neural_weights and nd.get("zone_bindings")) else None; raw_w = str(neural_weights) if neural_weights else ("" if z_binds else (nd.get("resolved_weights") or nd.get("weights", "")))
    nn_w = str((SURFACE_POC_DIR / raw_w).resolve()) if (raw_w and raw_w != "auto" and not Path(raw_w).is_absolute()) else (raw_w if raw_w != "auto" else ""); nn_s = neural_strength if neural_strength is not None else float(nd.get("strength", 0.85 if (nn_w or z_binds) else 0.0)); nn_f = neural_mip_fade if neural_mip_fade is not None else float(nd.get("mip_fade", 0.45))
    z_nn_csv = ",".join(str((SURFACE_POC_DIR / b["weights"]).resolve()) if b["weights"] else "-" for b in z_binds) if z_binds else ""; nn_args = (["--ntc-lib", str(NTC_LIB), "--ntc-weights", ntc_w] if ntc_w else []) + (["--zone-nnets", z_nn_csv] if z_nn_csv else (["--nn-weights", nn_w] if nn_w else [])) + (["--nn-strength", f"{nn_s:.4f}", "--nn-mip-fade", f"{nn_f:.4f}", "--nn-mat-id", f"{float(nd.get('mat_id', 0.5)):.4f}", "--nn-sheen-id", f"{float(nd.get('sheen_id', 0.25)):.4f}"] if (nn_w or z_nn_csv) else [])
    r = subprocess.run([str(HOST_BIN), "--comp-lib", str(COMP_LIB), "--bc7-lib", str(BC7_LIB), "--nnet-lib", str(NNET_LIB), "--zone-libs", ",".join(str(p) for p in zone_libs), "--out", str(out_dir), "--res", str(res), "--seed", str(recipe.base["seed"]), "--tile-m", f"{tile_m:.4f}", "--h-min-mm", str(contract["derived"]["h_min_mm"]), "--h-max-mm", str(contract["derived"]["h_max_mm"]), "--wetness", str(recipe.weather["wetness"]), "--tw-band", f"{tw_b:.4f}", "--amp", f"{amp:.4f}", "--hao-strength", f"{opt['horizon_ao_strength']:.4f}", "--aniso-strength", f"{opt['anisotropy']:.4f}", "--aniso-rot-deg", f"{opt['anisotropy_rotation_deg']:.4f}", "--bc7", "1" if bc7 else "0", "--showcase", "1" if showcase else "0", *nn_args], capture_output=True, text=True, timeout=60)
    if r.returncode != 0: raise RuntimeError(f"cook_host failed:\n{r.stderr}\n{r.stdout}")
    gpu = json.loads((out_dir / "cook_metrics.json").read_text(encoding="utf-8")); maps = {k: str((out_dir / f"{k}.png").resolve()) for k in ("albedo", "normal", "orm", "height", "anisotropy")}
    bc7_out = ({"albedo_rough": str((out_dir / "bc7_albedo_rough.bin").resolve()), "normal_ao": str((out_dir / "bc7_normal_ao.bin").resolve()), "bytes_each": (out_dir / "bc7_albedo_rough.bin").stat().st_size} if bc7 else None); t_exp = time.perf_counter(); glb_path = None
    if glb: gp = export_material_glb(out_dir / f"{recipe.name}.glb", contract, out_dir / "albedo.png", out_dir / "normal.png", out_dir / "orm.png", out_dir / "anisotropy.png"); validate_glb(gp); glb_path = str(gp.resolve())
    export_ms = (time.perf_counter() - t_exp) * 1000.0; nnet_ms = round(gpu.get("nnet_ms", 0.0), 3); showcase_out = ({k: str((out_dir / f"{k}.png").resolve()) for k in ("closeup", "silhouette_edge")} if showcase else None)
    nn_summary = ({**{k: nd[k] for k in ("mode", "zone_bindings", "unique_weights", "bound_zone_count", "unique_nnet_count", "total_nnet_bytes", "total_nnet_kb") if k in nd}, "strength": nn_s, "mip_fade": nn_f, "nnet_gpu_ms": nnet_ms} if z_binds else ({"weights": nn_w, "strength": nn_s, "mip_fade": nn_f} if nn_w else None))
    profile = {"schema": "bob.material_physical_profile.v1", "material": recipe.name, "resolution": res, "gpu_device": gpu["gpu_device"], "physical": contract["physical"], "optics": opt, "zones": contract["zones"], "neural_detail": nn_summary, "derived": contract["derived"], "maps": maps, "bc7": bc7_out, "glb": glb_path, "showcase": showcase_out, "timing_ms": {"compile_ms": round(compile_ms, 2), "bake_ms": round(gpu["bake_ms"], 3), "nnet_ms": nnet_ms, "composite_ms": round(gpu["composite_ms"], 3), "bc7_ms": round(gpu["bc7_ms"], 3), "arena_gpu_ms": round(gpu.get("arena_gpu_ms", 0.0), 4), "export_ms": round(export_ms, 2), "total_ms": round((time.perf_counter() - t0) * 1000.0, 2)}}
    (out_dir / "physical_profile.json").write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8"); return profile
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Bob Unified .mat.pipe GPU Cooker & Exporter"); ap.add_argument("recipe", type=Path); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--res", type=int, default=1024, choices=(256, 512, 1024, 2048)); ap.add_argument("--bc7", action="store_true"); ap.add_argument("--glb", action="store_true"); ap.add_argument("--showcase", action="store_true"); ap.add_argument("--nn-weights", type=Path, default=None); ap.add_argument("--nn-strength", type=float, default=None); ap.add_argument("--nn-mip-fade", type=float, default=None)
    a = ap.parse_args(argv); print(json.dumps(cook_recipe(a.recipe, a.out, res=a.res, bc7=a.bc7, glb=a.glb, showcase=a.showcase, neural_weights=a.nn_weights, neural_strength=a.nn_strength, neural_mip_fade=a.nn_mip_fade), indent=2)); return 0
if __name__ == "__main__": raise SystemExit(main())
