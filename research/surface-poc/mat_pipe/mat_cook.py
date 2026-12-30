#!/usr/bin/env python3
"""Bob Unified .mat.pipe Metal GPU Cooker & PBR/BC7/glTF-2.0 Exporter (MIT)."""
from __future__ import annotations

import argparse, concurrent.futures, hashlib, json, math, os, shutil, struct, subprocess, sys, time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
SURFACE_POC_DIR = SCRIPT_DIR.parent
ARENA_DIR, FV4_DIR = SURFACE_POC_DIR / "arena", SURFACE_POC_DIR / "fv4"
CACHE_DIR = Path.home() / ".cache" / "bob-mat-cook"
ZONES_CACHE = CACHE_DIR / "zones"
HOST_BIN, HOST_SRC, HOST_HASH = CACHE_DIR / "cook_host", CACHE_DIR / "cook_host.mm", CACHE_DIR / "cook_host.sha256"
COMP_LIB, COMP_HASH = CACHE_DIR / "composite.metallib", CACHE_DIR / "composite.sha256"
BC7_LIB, BC7_HASH = CACHE_DIR / "bc7.metallib", CACHE_DIR / "bc7.sha256"

if str(SCRIPT_DIR) not in sys.path: sys.path.insert(0, str(SCRIPT_DIR))
import mat_pipe  # noqa: E402

ZONE_SLANG_TMPL = r"""
#include "{wrapper_slang}"
struct ZoneEvalParams { uint seed, res; float tile_m, wetness, wear, moss, dust, _p0; };
[shader("compute")] [numthreads(8, 8, 1)]
void cs_eval_zone(uint3 tid : SV_DispatchThreadID, ConstantBuffer<ZoneEvalParams> p,
                  RWTexture2D<float4> out_ar, RWTexture2D<float4> out_hmac) {
    if (tid.x >= p.res || tid.y >= p.res) return;
    float2 uv = (float2(tid.xy) + 0.5f) / float(p.res);
    MaterialEcoTraits eco = { p.wetness, p.wear, p.moss, p.dust, p.tile_m, p.seed };
    MaterialEvalOut m = mk_clamp_pbr(evalMatPipeRecipe(uv, eco));
    out_ar[tid.xy] = float4(m.albedo, m.roughness); out_hmac[tid.xy] = float4(m.height_mm, m.metallic, m.ao, m.cavity);
}
"""

COMPOSITE_SLANG = r"""
#include "material_kit.slang"
static const float ARENA_PI = 3.14159265358979323846f;
struct CompParams { uint res, num_zones, seed, _p0; float tile_m, h_min_mm, inv_span_mm, tw_band, noise_amp, wetness, _p1, _p2; };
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
void cs_composite_zones(uint3 tid : SV_DispatchThreadID, ConstantBuffer<CompParams> p,
                        Texture2DArray<float4> z_ar, Texture2DArray<float4> z_hm,
                        RWTexture2D<float4> out_alb, RWTexture2D<float4> out_orm,
                        RWTexture2D<float> out_hmm, RWTexture2D<float4> out_lin) {
    if (tid.x >= p.res || tid.y >= p.res) return;
    int2 xy = int2(tid.xy); float2 uv = (float2(tid.xy) + 0.5f) / float(p.res);
    float4 ar = z_ar.Load(int4(xy, 0, 0)), hm = z_hm.Load(int4(xy, 0, 0));
    if (p.num_zones > 1u) {
        float nz = float(p.num_zones);
        float zn = (mk_fbm_tile(uv, int2(4, 4), 3, 0.5f, p.seed + 311u) * 0.65f +
                    mk_fbm_tile(uv, int2(14, 14), 3, 0.55f, p.seed + 521u) * 0.35f - 0.5f) * (2.0f * p.noise_amp);
        float zp = clamp(uv.y + zn, 0.0f, 0.9999f) * nz - 0.5f;
        int z0 = clamp(int(floor(zp)), 0, int(p.num_zones) - 1), z1 = min(z0 + 1, int(p.num_zones) - 1);
        float w_uv = smoothstep(0.5f - p.tw_band * 0.5f, 0.5f + p.tw_band * 0.5f, saturate(zp - float(z0)));
        ar = z_ar.Load(int4(xy, z0, 0)); hm = z_hm.Load(int4(xy, z0, 0));
        if (z1 != z0 && w_uv > 1e-4f) {
            float4 ar1 = z_ar.Load(int4(xy, z1, 0)), hm1 = z_hm.Load(int4(xy, z1, 0));
            float h_diff = clamp((hm1.x - hm.x) * p.inv_span_mm, -1.0f, 1.0f) * 0.32f;
            float h_mic = (mk_fbm_tile(uv, int2(28, 28), 2, 0.5f, p.seed + 733u) - 0.5f) * (2.4f * p.noise_amp);
            float bz = smoothstep(0.0f, 1.0f, saturate(w_uv + clamp(h_diff + h_mic, -0.35f, 0.35f) * (4.0f * w_uv * (1.0f - w_uv))));
            ar = lerp(ar, ar1, bz); hm = lerp(hm, hm1, bz);
        }
    }
    float ao = saturate(hm.z * (1.0f - hm.w * 0.35f));
    out_alb[tid.xy] = float4(lin2srgb(ar.rgb), saturate(ar.a)); out_orm[tid.xy] = float4(ao, saturate(ar.a), saturate(hm.y), 1.0f);
    out_hmm[tid.xy] = hm.x; out_lin[tid.xy] = float4(ar.rgb, saturate(ar.a));
}
[shader("compute")] [numthreads(8, 8, 1)]
void cs_height_to_normal(uint3 tid : SV_DispatchThreadID, ConstantBuffer<CompParams> p,
                         Texture2D<float> in_hmm, Texture2D<float4> in_orm,
                         RWTexture2D<float4> out_nrm, RWTexture2D<float> out_h, RWTexture2D<float4> out_sg) {
    if (tid.x >= p.res || tid.y >= p.res) return;
    int r = int(p.res), x = int(tid.x), y = int(tid.y);
    float hc = in_hmm.Load(int3(x, y, 0));
    float hpx = in_hmm.Load(int3((x + 1) % r, y, 0)), hmx = in_hmm.Load(int3((x + r - 1) % r, y, 0));
    float hpy = in_hmm.Load(int3(x, (y + 1) % r, 0)), hmy = in_hmm.Load(int3(x, (y + r - 1) % r, 0));
    float step_m = (2.0f / float(p.res)) * max(p.tile_m, 1e-4f);
    float gx = clamp(((hpx - hmx) * 0.001f) / step_m, -8.0f, 8.0f), gy = clamp(((hpy - hmy) * 0.001f) / step_m, -8.0f, 8.0f);
    float3 N = normalize(float3(-gx, -gy, 1.0f)); float4 orm = in_orm.Load(int3(x, y, 0));
    out_nrm[tid.xy] = float4(N * 0.5f + 0.5f, orm.x); out_h[tid.xy] = saturate((hc - p.h_min_mm) * p.inv_span_mm);
    out_sg[tid.xy] = float4(gx, gy, orm.z, orm.x);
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
float4 fs_arena(VSOut inp, ConstantBuffer<ArenaUniforms> u, Texture2D<float4> c_alb, Texture2D<float4> c_sg, Texture2D<float> c_h, SamplerState asamp) : SV_Target0 {
    float3 Ng = normalize(inp.world_n), Tg = normalize(inp.world_t - dot(inp.world_t, Ng) * Ng), Bg = normalize(cross(Ng, Tg)), V = normalize(u.camera_pos.xyz - inp.world_pos), L = normalize(u.light_dir.xyz);
    if (u.flags.z != 0u) { float3 fa = float3(0.24f,0.23f,0.21f); return float4(arena_agx(((fa * (1.0f / ARENA_PI)) * u.light_color.rgb * (u.light_dir.w * saturate(dot(Ng, L))) + eval_ibl(Ng, V, L, fa, 0.88f, 0.0f, u.light_color.w, 1.0f)) * u.camera_pos.w), 1.0f); }
    float2 uv01 = inp.uv_m / max(u.disp_cfg.y, 0.1f), dux = ddx(uv01), duy = ddy(uv01);
    float4 ar = c_alb.SampleGrad(asamp, uv01, dux, duy), sg = c_sg.SampleGrad(asamp, uv01, dux, duy);
    float3 Nraw = Ng - (Tg * sg.x + Bg * sg.y), Ns = (dot(Nraw, Nraw) > 1e-10f) ? (Nraw * rsqrt(dot(Nraw, Nraw))) : Ng;
    if (dot(Ns, V) < 0.02f) Ns = normalize(lerp(Ns, Ng, 0.5f));
    float3 H = normalize(V + L); float rough = clamp(ar.a, 0.04f, 0.99f), met = saturate(sg.z);
    float NL = saturate(dot(Ns, L)), NV = max(dot(Ns, V), 0.05f), NH = saturate(dot(Ns, H)), VH = saturate(dot(V, H)), a = max(rough * rough, 0.002f), a2 = a * a, d = (NH * NH) * (a2 - 1.0f) + 1.0f;
    float D = a2 / max(ARENA_PI * d * d, 1e-6f), Vis = 0.5f / max(NL * sqrt(NV * NV * (1.0f - a2) + a2) + NV * sqrt(NL * NL * (1.0f - a2) + a2), 1e-5f);
    float3 F0 = lerp(float3(0.04f), ar.rgb, met), F = F0 + (float3(1.0f) - F0) * pow(saturate(1.0f - VH), 5.0f);
    float3 dir = ((1.0f - F) * (1.0f - met) * ar.rgb * (1.0f / ARENA_PI) + D * Vis * F) * u.light_color.rgb * (u.light_dir.w * NL);
    return float4(arena_agx((dir + eval_ibl(Ns, V, L, ar.rgb, rough, met, u.light_color.w, sg.w)) * u.camera_pos.w), 1.0f);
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
#include <vector>
namespace fs = std::filesystem;
struct ZoneEvalParams { uint32_t seed, res; float tile_m, wetness, wear, moss, dust, _p0; };
struct CompParams { uint32_t res, num_zones, seed, _p0; float tile_m, h_min_mm, inv_span_mm, tw_band, noise_amp, wetness, _p1, _p2; };
struct Bc7MipParams { uint32_t src_width, src_height, blocks_x, blocks_y, mip_level, _p0, _p1, _p2; };
struct GpuMesh { id<MTLBuffer> src = nil, dst = nil, idx = nil; uint32_t vc = 0, ic = 0; };
static bool save_img(const std::string& path, const void* data, uint32_t w, uint32_t h, int mode) {
    CGColorSpaceRef cs = mode == 2 ? CGColorSpaceCreateDeviceGray() : (mode == 0 ? CGColorSpaceCreateWithName(kCGColorSpaceSRGB) : CGColorSpaceCreateDeviceRGB());
    CGContextRef ctx = CGBitmapContextCreate((void*)data, w, h, mode == 2 ? 16 : 8, mode == 2 ? w * 2 : w * 4, cs, mode == 2 ? ((uint32_t)kCGImageAlphaNone | (uint32_t)kCGBitmapByteOrder16Host) : ((uint32_t)kCGImageAlphaNoneSkipLast | (uint32_t)kCGBitmapByteOrder32Big));
    if (!ctx) { CGColorSpaceRelease(cs); return false; }
    CGImageRef img = CGBitmapContextCreateImage(ctx); NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageDestinationRef dst = CGImageDestinationCreateWithURL((__bridge CFURLRef)url, (__bridge CFStringRef)UTTypePNG.identifier, 1, nullptr);
    bool ok = dst && img && (CGImageDestinationAddImage(dst, img, nullptr), CGImageDestinationFinalize(dst));
    if (dst) CFRelease(dst); if (img) CGImageRelease(img); CGContextRelease(ctx); CGColorSpaceRelease(cs); return ok;
}
static GpuMesh upload_mesh(id<MTLDevice> d, const CpuMesh& c) {
    GpuMesh g; g.vc = (uint32_t)c.vertices.size(); g.ic = (uint32_t)c.indices.size();
    g.src = [d newBufferWithBytes:c.vertices.data() length:g.vc * sizeof(VertexIn) options:MTLResourceStorageModeShared];
    g.dst = [d newBufferWithLength:g.vc * sizeof(DisplacedVertex) options:MTLResourceStorageModePrivate];
    g.idx = [d newBufferWithBytes:c.indices.data() length:g.ic * sizeof(uint32_t) options:MTLResourceStorageModeShared]; return g;
}
int main(int argc, const char** argv) {
@autoreleasepool {
    std::string compPath, bc7Path, zoneCsv, outDir; uint32_t res = 1024u, seed = 42u, doBc7 = 0u, doShow = 0u;
    float tile_m = 0.90f, h_min = -12.0f, h_max = 8.0f, wet = 0.0f, tw_b = 0.4f, amp = 0.035f;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        if (a == "--comp-lib") compPath = argv[i + 1]; else if (a == "--bc7-lib") bc7Path = argv[i + 1];
        else if (a == "--zone-libs") zoneCsv = argv[i + 1]; else if (a == "--out") outDir = argv[i + 1];
        else if (a == "--res") res = (uint32_t)std::stoul(argv[i + 1]); else if (a == "--seed") seed = (uint32_t)std::stoul(argv[i + 1]);
        else if (a == "--tile-m") tile_m = std::stof(argv[i + 1]); else if (a == "--h-min-mm") h_min = std::stof(argv[i + 1]);
        else if (a == "--h-max-mm") h_max = std::stof(argv[i + 1]); else if (a == "--wetness") wet = std::stof(argv[i + 1]);
        else if (a == "--tw-band") tw_b = std::stof(argv[i + 1]); else if (a == "--amp") amp = std::stof(argv[i + 1]);
        else if (a == "--bc7") doBc7 = (uint32_t)std::stoul(argv[i + 1]); else if (a == "--showcase") doShow = (uint32_t)std::stoul(argv[i + 1]);
    }
    std::vector<std::string> zlibs; std::stringstream ss(zoneCsv); std::string tok;
    while (std::getline(ss, tok, ',')) if (!tok.empty()) zlibs.push_back(tok);
    if (compPath.empty() || zlibs.empty() || outDir.empty()) return 2;
    fs::create_directories(outDir); id<MTLDevice> dev = MTLCreateSystemDefaultDevice(); if (!dev) return 1;
    NSError* err = nil;
    auto loadLib = [&](const std::string& p) { id<MTLLibrary> l = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:p.c_str()]] error:&err]; if (!l) std::exit(1); return l; };
    auto mkC = [&](id<MTLLibrary> l, NSString* n) { id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[l newFunctionWithName:n] error:&err]; if (!p) std::exit(3); return p; };
    id<MTLLibrary> cLib = loadLib(compPath), bLib = doBc7 ? loadLib(bc7Path) : nil;
    id<MTLComputePipelineState> psoComp = mkC(cLib, @"cs_composite_zones"), psoNrm = mkC(cLib, @"cs_height_to_normal"), psoBc7 = doBc7 ? mkC(bLib, @"cs_bc7_compress_mip") : nil;
    id<MTLCommandQueue> q = [dev newCommandQueue];
    auto mkArr = [&](uint32_t slices) { MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:res height:res mipmapped:NO]; td.textureType = MTLTextureType2DArray; td.arrayLength = slices; td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite; td.storageMode = MTLStorageModePrivate; return [dev newTextureWithDescriptor:td]; };
    auto mkT = [&](MTLPixelFormat f, uint32_t w, uint32_t h, bool mip, MTLTextureUsage u, MTLStorageMode s) { MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:mip]; td.usage = u; td.storageMode = s; return [dev newTextureWithDescriptor:td]; };
    id<MTLTexture> zAr = mkArr((uint32_t)zlibs.size()), zHm = mkArr((uint32_t)zlibs.size());
    auto rw = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    id<MTLTexture> tAlb = mkT(MTLPixelFormatRGBA8Unorm, res, res, NO, rw, MTLStorageModeShared), tNrm = mkT(MTLPixelFormatRGBA8Unorm, res, res, NO, rw, MTLStorageModeShared);
    id<MTLTexture> tOrm = mkT(MTLPixelFormatRGBA8Unorm, res, res, NO, rw, MTLStorageModeShared), tHmm = mkT(MTLPixelFormatR32Float, res, res, NO, rw, MTLStorageModePrivate);
    id<MTLTexture> tH = mkT(MTLPixelFormatR16Unorm, res, res, YES, rw, MTLStorageModeShared), tLin = mkT(MTLPixelFormatRGBA16Float, res, res, YES, rw, MTLStorageModePrivate), tSg = mkT(MTLPixelFormatRGBA16Float, res, res, YES, rw, MTLStorageModePrivate);
    double bake_ms = 0.0, comp_ms = 0.0, bc7_ms = 0.0;
    for (size_t zi = 0; zi < zlibs.size(); ++zi) {
        id<MTLComputePipelineState> psoZ = mkC(loadLib(zlibs[zi]), @"cs_eval_zone");
        id<MTLTexture> sAr = [zAr newTextureViewWithPixelFormat:MTLPixelFormatRGBA16Float textureType:MTLTextureType2D levels:NSMakeRange(0,1) slices:NSMakeRange(zi,1)];
        id<MTLTexture> sHm = [zHm newTextureViewWithPixelFormat:MTLPixelFormatRGBA16Float textureType:MTLTextureType2D levels:NSMakeRange(0,1) slices:NSMakeRange(zi,1)];
        id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        ZoneEvalParams zp = { seed, res, tile_m, wet, 0.25f, 0.0f, 0.15f, 0.0f };
        [ce setComputePipelineState:psoZ]; [ce setBytes:&zp length:sizeof(zp) atIndex:0]; [ce setTexture:sAr atIndex:0]; [ce setTexture:sHm atIndex:1];
        [ce dispatchThreads:MTLSizeMake(res, res, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)]; [ce endEncoding]; [cb commit]; [cb waitUntilCompleted];
        bake_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }
    float h_span = std::max(h_max - h_min, 0.5f);
    {
        CompParams cp = { res, (uint32_t)zlibs.size(), seed, 0u, tile_m, h_min, 1.0f / h_span, tw_b, amp, wet, 0.0f, 0.0f };
        id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:psoComp]; [ce setBytes:&cp length:sizeof(cp) atIndex:0];
        [ce setTexture:zAr atIndex:0]; [ce setTexture:zHm atIndex:1]; [ce setTexture:tAlb atIndex:2]; [ce setTexture:tOrm atIndex:3]; [ce setTexture:tHmm atIndex:4]; [ce setTexture:tLin atIndex:5];
        [ce dispatchThreads:MTLSizeMake(res, res, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [ce setComputePipelineState:psoNrm]; [ce setBytes:&cp length:sizeof(cp) atIndex:1];
        [ce setTexture:tHmm atIndex:6]; [ce setTexture:tOrm atIndex:7]; [ce setTexture:tNrm atIndex:8]; [ce setTexture:tH atIndex:9]; [ce setTexture:tSg atIndex:10];
        [ce dispatchThreads:MTLSizeMake(res, res, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)]; [ce endEncoding];
        if (doShow) { id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder]; [be generateMipmapsForTexture:tLin]; [be generateMipmapsForTexture:tSg]; [be generateMipmapsForTexture:tH]; [be endEncoding]; }
        [cb commit]; [cb waitUntilCompleted]; comp_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }
    if (doBc7) {
        uint32_t bx = (res + 3u) / 4u, by = (res + 3u) / 4u; size_t bbytes = (size_t)bx * by * 16u;
        id<MTLBuffer> bAlb = [dev newBufferWithLength:bbytes options:MTLResourceStorageModeShared], bNrm = [dev newBufferWithLength:bbytes options:MTLResourceStorageModeShared];
        Bc7MipParams bp = { res, res, bx, by, 0u, 0u, 0u, 0u };
        id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:psoBc7];
        [ce setBytes:&bp length:sizeof(bp) atIndex:0]; [ce setTexture:tAlb atIndex:0]; [ce setBuffer:bAlb offset:0 atIndex:1]; [ce dispatchThreads:MTLSizeMake(bx, by, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [ce setBytes:&bp length:sizeof(bp) atIndex:0]; [ce setTexture:tNrm atIndex:0]; [ce setBuffer:bNrm offset:0 atIndex:1]; [ce dispatchThreads:MTLSizeMake(bx, by, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [ce endEncoding]; [cb commit]; [cb waitUntilCompleted]; bc7_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        std::ofstream(outDir + "/bc7_albedo_rough.bin", std::ios::binary).write((const char*)bAlb.contents, bbytes);
        std::ofstream(outDir + "/bc7_normal_ao.bin", std::ios::binary).write((const char*)bNrm.contents, bbytes);
    }
    std::vector<uint8_t> rgba((size_t)res * res * 4u); std::vector<uint16_t> h16((size_t)res * res); MTLRegion reg = MTLRegionMake2D(0, 0, res, res);
    [tAlb getBytes:rgba.data() bytesPerRow:res * 4u fromRegion:reg mipmapLevel:0]; if (!save_img(outDir + "/albedo.png", rgba.data(), res, res, 0)) return 5;
    [tNrm getBytes:rgba.data() bytesPerRow:res * 4u fromRegion:reg mipmapLevel:0]; if (!save_img(outDir + "/normal.png", rgba.data(), res, res, 1)) return 5;
    [tOrm getBytes:rgba.data() bytesPerRow:res * 4u fromRegion:reg mipmapLevel:0]; if (!save_img(outDir + "/orm.png", rgba.data(), res, res, 1)) return 5;
    [tH getBytes:h16.data() bytesPerRow:res * 2u fromRegion:reg mipmapLevel:0]; if (!save_img(outDir + "/height.png", h16.data(), res, res, 2)) return 5;
    if (doShow) {
        auto mkR = [&](NSString* vs, NSString* fs) { MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new]; d.vertexFunction = [cLib newFunctionWithName:vs]; d.fragmentFunction = [cLib newFunctionWithName:fs]; d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm; d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float; id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err]; if (!p) std::exit(6); return p; };
        id<MTLComputePipelineState> psoDisp = mkC(cLib, @"cs_displace_mesh"); id<MTLRenderPipelineState> psoArena = mkR(@"vs_arena", @"fs_arena"), psoSky = mkR(@"vs_sky", @"fs_sky");
        MTLDepthStencilDescriptor* ds = [MTLDepthStencilDescriptor new]; ds.depthCompareFunction = MTLCompareFunctionLessEqual; ds.depthWriteEnabled = YES;
        id<MTLDepthStencilState> dsOn = [dev newDepthStencilStateWithDescriptor:ds]; ds.depthWriteEnabled = NO; id<MTLDepthStencilState> dsOff = [dev newDepthStencilStateWithDescriptor:ds];
        MTLSamplerDescriptor* asd = [MTLSamplerDescriptor new]; asd.minFilter = asd.magFilter = MTLSamplerMinMagFilterLinear; asd.mipFilter = MTLSamplerMipFilterLinear; asd.maxAnisotropy = 8; asd.sAddressMode = asd.tAddressMode = MTLSamplerAddressModeRepeat;
        id<MTLSamplerState> aniso = [dev newSamplerStateWithDescriptor:asd];
        id<MTLTexture> colTex = mkT(MTLPixelFormatRGBA8Unorm, kWidth, kHeight, NO, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, MTLStorageModeShared), depTex = mkT(MTLPixelFormatDepth32Float, kWidth, kHeight, NO, MTLTextureUsageRenderTarget, MTLStorageModePrivate);
        GpuMesh floorM = upload_mesh(dev, build_arena_floor()), sceneM = upload_mesh(dev, build_arena_scene(1)); float h_min_m = h_min * 0.001f, h_span_m = h_span * 0.001f;
        auto disp = [&](id<MTLCommandBuffer> cb, const GpuMesh& gm, float sc) {
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder]; DisplaceParams dp = { gm.vc, 0u, seed, 1u, sc, tile_m, h_min_m, h_span_m };
            [e setComputePipelineState:psoDisp]; [e setBytes:&dp length:sizeof(dp) atIndex:2]; [e setBuffer:gm.src offset:0 atIndex:3]; [e setBuffer:gm.dst offset:0 atIndex:4]; [e setTexture:tH atIndex:11]; [e setSamplerState:aniso atIndex:0];
            [e dispatchThreads:MTLSizeMake(gm.vc, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; [e endEncoding];
        };
        { id<MTLCommandBuffer> cb = [q commandBuffer]; disp(cb, floorM, 0.0f); disp(cb, sceneM, 0.45f); [cb commit]; [cb waitUntilCompleted]; }
        simd::float3 L = simd::normalize(f3(0.62f, 0.56f, 0.54f));
        const std::vector<CameraPreset> cams = { { "closeup", f3(0.08f,0.38f,0.88f), f3(-0.02f,0.25f,0.44f), 34.0f }, { "silhouette_edge", f3(-1.08f,0.40f,0.65f), f3(-0.62f,0.30f,-0.04f), 34.0f } };
        std::vector<uint8_t> srgba((size_t)kWidth * kHeight * 4);
        for (const auto& c : cams) {
            ArenaUniforms u = makeUniforms(c.eye, c.target, c.fov_deg, L, 0u, 5u, false, false, false); u.disp_cfg = simd::make_float4(h_span_m, tile_m, 0.0f, 0.0f);
            ArenaUniforms su = makeSkyUniforms(c.eye, c.target, c.fov_deg, L); id<MTLCommandBuffer> cb = [q commandBuffer];
            MTLRenderPassDescriptor* mp = [MTLRenderPassDescriptor renderPassDescriptor]; mp.colorAttachments[0].texture = colTex; mp.colorAttachments[0].loadAction = MTLLoadActionClear; mp.colorAttachments[0].storeAction = MTLStoreActionStore; mp.colorAttachments[0].clearColor = MTLClearColorMake(0.18, 0.28, 0.44, 1.0);
            mp.depthAttachment.texture = depTex; mp.depthAttachment.loadAction = MTLLoadActionClear; mp.depthAttachment.storeAction = MTLStoreActionDontCare; mp.depthAttachment.clearDepth = 1.0;
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:mp]; [e setRenderPipelineState:psoArena]; [e setDepthStencilState:dsOn]; [e setFrontFacingWinding:MTLWindingCounterClockwise]; [e setCullMode:MTLCullModeBack];
            [e setFragmentTexture:tLin atIndex:12]; [e setFragmentTexture:tSg atIndex:13]; [e setFragmentSamplerState:aniso atIndex:1];
            [e setVertexBytes:&u length:sizeof(u) atIndex:6]; [e setVertexBuffer:sceneM.dst offset:0 atIndex:7]; [e setFragmentBytes:&u length:sizeof(u) atIndex:8]; [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:sceneM.ic indexType:MTLIndexTypeUInt32 indexBuffer:sceneM.idx indexBufferOffset:0];
            ArenaUniforms uf = u; uf.flags.z = 1u; [e setVertexBytes:&uf length:sizeof(uf) atIndex:6]; [e setVertexBuffer:floorM.dst offset:0 atIndex:7]; [e setFragmentBytes:&uf length:sizeof(uf) atIndex:8]; [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:floorM.ic indexType:MTLIndexTypeUInt32 indexBuffer:floorM.idx indexBufferOffset:0];
            [e setRenderPipelineState:psoSky]; [e setDepthStencilState:dsOff]; [e setCullMode:MTLCullModeNone]; [e setFragmentBytes:&su length:sizeof(su) atIndex:5]; [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            [colTex getBytes:srgba.data() bytesPerRow:kWidth * 4 fromRegion:MTLRegionMake2D(0, 0, kWidth, kHeight) mipmapLevel:0]; save_rgba_png(outDir + "/" + c.name + ".png", srgba.data(), kWidth, kHeight);
        }
    }
    std::ofstream(outDir + "/cook_metrics.json") << std::fixed << std::setprecision(4) << "{\"gpu_device\":\"" << dev.name.UTF8String << "\",\"resolution\":" << res << ",\"bake_ms\":" << bake_ms << ",\"composite_ms\":" << comp_ms << ",\"bc7_ms\":" << bc7_ms << "}\n";
}
return 0;
}
"""


def _slangc_bin() -> str: return shutil.which("slangc") or str(Path.home() / ".local" / "bin" / "slangc")

def _build_metallib(slang_file: Path, out_lib: Path, entries: list[str] | None, extra_inc: Path) -> None:
    m_path, a_path = out_lib.with_suffix(".metal"), out_lib.with_suffix(".air")
    e_flags = [x for e in (entries or []) for x in ("-entry", e)]
    for cmd in ([_slangc_bin(), str(slang_file), "-I", str(SURFACE_POC_DIR), "-I", str(extra_inc), *e_flags, "-target", "metal", "-o", str(m_path)],
                ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(m_path), "-o", str(a_path)],
                ["xcrun", "-sdk", "macosx", "metallib", str(a_path), "-o", str(out_lib)]):
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if r.returncode != 0: raise RuntimeError(f"Shader build failed ({slang_file.name}):\n{r.stderr}\n{r.stdout}")

def ensure_cook_runtime(need_bc7: bool) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True); ZONES_CACHE.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256(COOK_HOST_MM.encode("utf-8"))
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
        cs = CACHE_DIR / "composite.slang"; cs.write_text(COMPOSITE_SLANG, encoding="utf-8")
        _build_metallib(cs, COMP_LIB, None, CACHE_DIR); COMP_HASH.write_text(want_c + "\n", encoding="utf-8")
    if need_bc7:
        bc7_src = FV4_DIR / "block_compress_bake.slang"; want_b = hashlib.sha256(bc7_src.read_bytes()).hexdigest()
        if not (BC7_LIB.is_file() and BC7_HASH.is_file() and BC7_HASH.read_text(encoding="utf-8").strip() == want_b):
            _build_metallib(bc7_src, BC7_LIB, ["cs_bc7_compress_mip"], FV4_DIR); BC7_HASH.write_text(want_b + "\n", encoding="utf-8")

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
            zrec = mat_pipe.MatPipeRecipe(name=f"{recipe.name}_{z['name']}", base={"archetype": z["archetype"], "tint": z["tint"], "scale": z["scale"], "rough_bias": z["rough_bias"], "seed": recipe.base["seed"] + z["seed_offset"]}, weather=dict(recipe.weather))
            src = mat_pipe.emit_slang_wrapper(zrec, mat_pipe.validate_recipe(zrec))
            if z["piloerection"] > 1e-5:
                src = src.replace("return mk_clamp_pbr(m);", f"m.height_mm *= {1.0 + 0.16 * z['piloerection']:.4f}f; m.roughness = clamp(m.roughness - {0.04 * z['piloerection']:.4f}f, 0.04f, 1.0f); return mk_clamp_pbr(m);")
            tasks.append((src, z["archetype"] == "forest_floor_leaf_litter"))
    else:
        arches = {recipe.base["archetype"], *([recipe.overlay["archetype"]] if recipe.overlay else [])}
        tasks.append((mat_pipe.emit_slang_wrapper(recipe, contract), "forest_floor_leaf_litter" in arches))
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(tasks), 6)) as pool:
        return list(pool.map(lambda t: _compile_zone_cached(t[0], t[1]), tasks))


def _pad4(buf: bytearray, pad_byte: int = 0) -> None:
    if (rem := len(buf) % 4): buf.extend(bytes([pad_byte]) * (4 - rem))


def _build_uv_sphere(lat: int = 24, lon: int = 32, r: float = 0.5) -> tuple[bytes, bytes, bytes, bytes, bytes, list[float], list[float], int, int]:
    pos, nrm, tan, uv, idx = bytearray(), bytearray(), bytearray(), bytearray(), bytearray()
    pmin, pmax = [1e9, 1e9, 1e9], [-1e9, -1e9, -1e9]
    for j in range(lat + 1):
        v = j / lat; st, ct = math.sin(v * math.pi), math.cos(v * math.pi)
        for i in range(lon + 1):
            u = i / lon; sp, cp = math.sin(u * 2.0 * math.pi), math.cos(u * 2.0 * math.pi)
            nx, ny, nz = st * cp, ct, st * sp; px, py, pz = nx * r, ny * r, nz * r
            pmin = [min(pmin[0], px), min(pmin[1], py), min(pmin[2], pz)]; pmax = [max(pmax[0], px), max(pmax[1], py), max(pmax[2], pz)]
            pos += struct.pack("<3f", px, py, pz); nrm += struct.pack("<3f", nx, ny, nz); tan += struct.pack("<4f", -sp, 0.0, cp, 1.0); uv += struct.pack("<2f", u, v)
    s = lon + 1
    for j in range(lat):
        for i in range(lon): a, b, c, d = j * s + i, (j + 1) * s + i, (j + 1) * s + i + 1, j * s + i + 1; idx += struct.pack("<6H", a, b, d, b, c, d)
    return bytes(pos), bytes(nrm), bytes(tan), bytes(uv), bytes(idx), pmin, pmax, (lat + 1) * (lon + 1), lat * lon * 6

def export_material_glb(out_glb: Path, contract: dict[str, Any], albedo_png: Path, normal_png: Path, orm_png: Path) -> Path:
    pos_b, nrm_b, tan_b, uv_b, idx_b, pmin, pmax, vc, ic = _build_uv_sphere(); bin_buf, views = bytearray(), []
    def add_view(data: bytes, target: int | None = None) -> int:
        _pad4(bin_buf); off = len(bin_buf); bin_buf.extend(data)
        bv: dict[str, Any] = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target is not None: bv["target"] = target
        views.append(bv); return len(views) - 1
    bv_pos, bv_nrm, bv_tan, bv_uv, bv_idx = add_view(pos_b, 34962), add_view(nrm_b, 34962), add_view(tan_b, 34962), add_view(uv_b, 34962), add_view(idx_b, 34963)
    bv_alb, bv_nim, bv_orm = add_view(albedo_png.read_bytes()), add_view(normal_png.read_bytes()), add_view(orm_png.read_bytes()); _pad4(bin_buf)
    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "bob-mat-cook/1.0"}, "scene": 0, "scenes": [{"name": contract["name"], "nodes": [0]}], "nodes": [{"name": f"{contract['name']}_sphere", "mesh": 0}],
        "meshes": [{"name": f"{contract['name']}_mesh", "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TANGENT": 2, "TEXCOORD_0": 3}, "indices": 4, "material": 0}]}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
        "images": [{"name": "albedo", "mimeType": "image/png", "bufferView": bv_alb}, {"name": "normal", "mimeType": "image/png", "bufferView": bv_nim}, {"name": "orm", "mimeType": "image/png", "bufferView": bv_orm}],
        "textures": [{"sampler": 0, "source": 0}, {"sampler": 0, "source": 1}, {"sampler": 0, "source": 2}],
        "materials": [{"name": contract["name"], "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicRoughnessTexture": {"index": 2}, "metallicFactor": 1.0, "roughnessFactor": 1.0}, "normalTexture": {"index": 1, "scale": 1.0}, "occlusionTexture": {"index": 2, "strength": 1.0}, "extras": {"bob_material_physical": contract["physical"], "bob_material_name": contract["name"], "bob_zones": contract.get("zones")}}],
        "accessors": [{"bufferView": bv_pos, "componentType": 5126, "count": vc, "type": "VEC3", "min": pmin, "max": pmax}, {"bufferView": bv_nrm, "componentType": 5126, "count": vc, "type": "VEC3"}, {"bufferView": bv_tan, "componentType": 5126, "count": vc, "type": "VEC4"}, {"bufferView": bv_uv, "componentType": 5126, "count": vc, "type": "VEC2"}, {"bufferView": bv_idx, "componentType": 5123, "count": ic, "type": "SCALAR"}],
        "bufferViews": views, "buffers": [{"byteLength": len(bin_buf)}],
    }
    jb = bytearray(json.dumps(gltf, separators=(",", ":")).encode("utf-8")); _pad4(jb, 0x20)
    out_glb.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(jb) + len(bin_buf)) + struct.pack("<II", len(jb), 0x4E4F534A) + bytes(jb) + struct.pack("<II", len(bin_buf), 0x004E4942) + bytes(bin_buf))
    return out_glb

def validate_glb(glb_path: Path) -> dict[str, Any]:
    raw = glb_path.read_bytes()
    if len(raw) < 28: raise ValueError("GLB too small")
    magic, ver, tlen = struct.unpack("<4sII", raw[:12])
    if magic != b"glTF" or ver != 2 or tlen != len(raw): raise ValueError("Invalid GLB header")
    jlen, jtype = struct.unpack("<II", raw[12:20])
    if jtype != 0x4E4F534A or (jlen % 4) != 0: raise ValueError("Invalid GLB JSON chunk")
    gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8")); boff = 20 + jlen; blen, btype = struct.unpack("<II", raw[boff : boff + 8])
    if btype != 0x004E4942 or (blen % 4) != 0 or boff + 8 + blen != len(raw) or gltf.get("asset", {}).get("version") != "2.0": raise ValueError("Invalid GLB BIN/version")
    bdata = raw[boff + 8 : boff + 8 + blen]
    for bv in gltf["bufferViews"]:
        if bv["byteOffset"] + bv["byteLength"] > len(bdata): raise ValueError("bufferView out of BIN bounds")
    for img in gltf["images"]:
        bv = gltf["bufferViews"][img["bufferView"]]
        if bdata[bv["byteOffset"] : bv["byteOffset"] + 8] != b"\x89PNG\r\n\x1a\n": raise ValueError(f"Bad PNG: {img.get('name')}")
    if "bob_material_physical" not in gltf["materials"][0].get("extras", {}): raise ValueError("Missing extras.bob_material_physical")
    return gltf

def cook_recipe(recipe_path: Path, out_dir: Path, res: int = 1024, bc7: bool = False, glb: bool = False, showcase: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter(); recipe = mat_pipe.parse_mat_pipe(recipe_path.read_text(encoding="utf-8")); contract = mat_pipe.validate_recipe(recipe)
    out_dir.mkdir(parents=True, exist_ok=True); ensure_cook_runtime(need_bc7=bc7)
    t_cmp = time.perf_counter(); zone_libs = _compile_recipe_zones(recipe, contract); compile_ms = (time.perf_counter() - t_cmp) * 1000.0
    nz = len(zone_libs); tw_b = min(max(recipe.zones["transition_width"] * nz, 0.12), 0.92) if recipe.zones else 0.4
    amp = recipe.zones["organic_noise_amp"] if recipe.zones else 0.0
    r = subprocess.run([str(HOST_BIN), "--comp-lib", str(COMP_LIB), "--bc7-lib", str(BC7_LIB), "--zone-libs", ",".join(str(p) for p in zone_libs), "--out", str(out_dir), "--res", str(res), "--seed", str(recipe.base["seed"]), "--tile-m", "0.90", "--h-min-mm", str(contract["derived"]["h_min_mm"]), "--h-max-mm", str(contract["derived"]["h_max_mm"]), "--wetness", str(recipe.weather["wetness"]), "--tw-band", f"{tw_b:.4f}", "--amp", f"{amp:.4f}", "--bc7", "1" if bc7 else "0", "--showcase", "1" if showcase else "0"], capture_output=True, text=True, timeout=60)
    if r.returncode != 0: raise RuntimeError(f"cook_host failed:\n{r.stderr}\n{r.stdout}")
    gpu = json.loads((out_dir / "cook_metrics.json").read_text(encoding="utf-8"))
    maps = {k: str((out_dir / f"{k}.png").resolve()) for k in ("albedo", "normal", "orm", "height")}
    bc7_out = ({"albedo_rough": str((out_dir / "bc7_albedo_rough.bin").resolve()), "normal_ao": str((out_dir / "bc7_normal_ao.bin").resolve()), "bytes_each": (out_dir / "bc7_albedo_rough.bin").stat().st_size} if bc7 else None)
    t_exp = time.perf_counter(); glb_path = None
    if glb: gp = export_material_glb(out_dir / f"{recipe.name}.glb", contract, out_dir / "albedo.png", out_dir / "normal.png", out_dir / "orm.png"); validate_glb(gp); glb_path = str(gp.resolve())
    export_ms = (time.perf_counter() - t_exp) * 1000.0
    showcase_out = ({k: str((out_dir / f"{k}.png").resolve()) for k in ("closeup", "silhouette_edge")} if showcase else None)
    profile = {"schema": "bob.material_physical_profile.v1", "material": recipe.name, "resolution": res, "gpu_device": gpu["gpu_device"], "physical": contract["physical"], "zones": contract["zones"], "derived": contract["derived"], "maps": maps, "bc7": bc7_out, "glb": glb_path, "showcase": showcase_out, "timing_ms": {"compile_ms": round(compile_ms, 2), "bake_ms": round(gpu["bake_ms"], 3), "composite_ms": round(gpu["composite_ms"], 3), "bc7_ms": round(gpu["bc7_ms"], 3), "export_ms": round(export_ms, 2), "total_ms": round((time.perf_counter() - t0) * 1000.0, 2)}}
    (out_dir / "physical_profile.json").write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    return profile

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Bob Unified .mat.pipe GPU Cooker & Exporter")
    ap.add_argument("recipe", type=Path); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--res", type=int, default=1024, choices=(256, 512, 1024, 2048))
    ap.add_argument("--bc7", action="store_true"); ap.add_argument("--glb", action="store_true"); ap.add_argument("--showcase", action="store_true")
    a = ap.parse_args(argv); print(json.dumps(cook_recipe(a.recipe, a.out, res=a.res, bc7=a.bc7, glb=a.glb, showcase=a.showcase), indent=2)); return 0

if __name__ == "__main__": raise SystemExit(main())
