// Plumb GPU Groom — GLB Loader, Uniforms, Image Compositor & Metrics (Metal Host Helper)
// Zero external C++ deps (pure Foundation + CoreGraphics + ImageIO). MIT / Apache-2.0.
#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#include "arena_image.hpp"
#include "groom_v3_geom.hpp"
#include "groom_avian_variants.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <simd/simd.h>
#include <string>
#include <vector>

static constexpr uint32_t kShotW = 1280, kShotH = 960;
static constexpr uint32_t kBenchW = 1920, kBenchH = 1080;
static constexpr uint32_t kShadowSize = 2048, kAtlasSize = 1024;
static constexpr uint32_t kMaxFeathers = 16384;

struct RootAnchor {
    uint32_t tri_id; float bary_u, bary_v, scale, pitch, yaw; uint32_t zone_id, seed;
};
struct FeatherInstanceGPU { simd::float4 root_len, dir_wid, body_nrm_arch, tint_meta, sway_flex; };
static_assert(sizeof(FeatherInstanceGPU) == 80, "FeatherInstanceGPU must match Slang 80B layout");
struct MeshVert { simd::float4 pos_u, nrm_v, col_mat; };
struct GroomZoneParam { simd::float4 len_wid_arch_slot, tint_irid; };
struct AtlasBakeParams { uint32_t atlas_size, seed, species, _p1; };
struct DrawIndirectArgs { uint32_t vertexCount, instanceCount, vertexStart, baseInstance; };

struct GroomFrameUniforms {
    simd::float4x4 view_proj, light_view_proj;
    simd::float4 camera_pos_exp, camera_fwd_time, light_dir_sun, light_col_amb;
    simd::float4 sky_right_aspect, sky_up_tanfov;
    simd::float4 wind_pilo_col, shade_cfg, lod_cfg;
    simd::uint4  counts;
    simd::float4 frustum_planes[4];
    GroomZoneParam zones[6];
};

struct LoadedRooster {
    std::vector<MeshVert> verts;
    std::vector<uint32_t> indices;
    std::vector<uint8_t>  bone_groups;
    uint32_t prim_idx_offset[3] = {};
    uint32_t prim_idx_count[3] = {};
    id<MTLTexture> alb[3] = {};
    id<MTLTexture> nrm[3] = {};
    id<MTLTexture> orm[3] = {};
};

static inline id<MTLTexture> decode_png_to_mtl(id<MTLDevice> dev, const uint8_t* data, size_t len) {
    NSData* ns = [NSData dataWithBytesNoCopy:(void*)data length:len freeWhenDone:NO];
    CGImageSourceRef src = CGImageSourceCreateWithData((__bridge CFDataRef)ns, nullptr);
    if (!src) return nil;
    CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
    CFRelease(src);
    if (!img) return nil;
    size_t w = CGImageGetWidth(img), h = CGImageGetHeight(img);
    std::vector<uint8_t> rgba(w * h * 4, 255);
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef ctx = CGBitmapContextCreate(rgba.data(), w, h, 8, w * 4, cs,
        (uint32_t)kCGImageAlphaPremultipliedLast | (uint32_t)kCGBitmapByteOrder32Big);
    if (!ctx) { CGColorSpaceRelease(cs); CGImageRelease(img); return nil; }
    CGContextDrawImage(ctx, CGRectMake(0, 0, w, h), img);
    CGContextRelease(ctx); CGColorSpaceRelease(cs); CGImageRelease(img);
    MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:w height:h mipmapped:YES];
    td.usage = MTLTextureUsageShaderRead; td.storageMode = MTLStorageModeShared;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
    [tex replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:rgba.data() bytesPerRow:w * 4];
    return tex;
}

static inline std::vector<uint8_t> load_image_resized(const std::string& path, uint32_t tw, uint32_t th) {
    std::vector<uint8_t> out((size_t)tw * th * 4, 30);
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
    if (!src) return out;
    CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
    CFRelease(src);
    if (!img) return out;
    double sw = (double)CGImageGetWidth(img), sh = (double)CGImageGetHeight(img);
    double s_asp = sw / std::max(sh, 1.0), t_asp = (double)tw / (double)th;
    CGRect crop;
    if (s_asp > t_asp) { double cw = sh * t_asp; crop = CGRectMake((sw - cw) * 0.5, 0, cw, sh); }
    else { double ch = sw / t_asp; crop = CGRectMake(0, (sh - ch) * 0.5, sw, ch); }
    CGImageRef cropped = CGImageCreateWithImageInRect(img, crop);
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef ctx = CGBitmapContextCreate(out.data(), tw, th, 8, tw * 4, cs,
        (uint32_t)kCGImageAlphaPremultipliedLast | (uint32_t)kCGBitmapByteOrder32Big);
    if (ctx) {
        CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
        CGContextDrawImage(ctx, CGRectMake(0, 0, tw, th), cropped ? cropped : img);
        CGContextRelease(ctx);
    }
    CGColorSpaceRelease(cs);
    if (cropped) CGImageRelease(cropped);
    CGImageRelease(img);
    return out;
}

static inline id<MTLTexture> make_1x1_rgba_tex(id<MTLDevice> dev, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:1 height:1 mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead; td.storageMode = MTLStorageModeShared;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
    uint8_t px[4] = { r, g, b, a };
    [tex replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:px bytesPerRow:4];
    return tex;
}

static inline bool load_rooster_glb(id<MTLDevice> dev, const std::string& path, LoadedRooster& out, uint32_t species = 0u) {
    NSData* fileData = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]];
    if (!fileData || fileData.length < 28) return false;
    const size_t fileLen = (size_t)fileData.length;
    const uint8_t* raw = (const uint8_t*)fileData.bytes;
    uint32_t magic = 0, ver = 0, declaredLen = 0, clen = 0, ctype = 0;
    std::memcpy(&magic, raw + 0, 4); std::memcpy(&ver, raw + 4, 4); std::memcpy(&declaredLen, raw + 8, 4);
    std::memcpy(&clen, raw + 12, 4); std::memcpy(&ctype, raw + 16, 4);
    if (magic != 0x46546C67u || ver != 2u || declaredLen > fileLen || ctype != 0x4E4F534Au) return false;
    if ((size_t)clen > fileLen - 20 || 20 + (size_t)clen + 8 > fileLen) return false;

    NSData* jsonData = [NSData dataWithBytes:raw + 20 length:clen];
    NSDictionary* g = [NSJSONSerialization JSONObjectWithData:jsonData options:0 error:nil];
    if (!g || ![g isKindOfClass:[NSDictionary class]]) return false;
    uint32_t blen = 0, btype = 0; size_t boff = 20 + (size_t)clen;
    std::memcpy(&blen, raw + boff, 4); std::memcpy(&btype, raw + boff + 4, 4);
    if (btype != 0x004E4942u || (size_t)blen > fileLen - (boff + 8)) return false;
    const uint8_t* bin = raw + boff + 8;

    NSArray* accs = g[@"accessors"]; NSArray* bvs = g[@"bufferViews"];
    NSArray* imgs = g[@"images"]; NSArray* texs = g[@"textures"]; NSArray* mats = g[@"materials"];
    if (!accs || !bvs || !imgs || !texs || !mats || mats.count < 3) return false;

    auto bv_ptr = [&](int bvi, size_t& len) -> const uint8_t* {
        if (bvi < 0 || (NSUInteger)bvi >= bvs.count) return nullptr;
        NSDictionary* bv = bvs[bvi];
        size_t off = [bv[@"byteOffset"] unsignedLongValue];
        len = [bv[@"byteLength"] unsignedLongValue];
        if (off > blen || len > blen - off) return nullptr;
        return bin + off;
    };
    auto acc_ptr = [&](int ai, uint32_t& cnt, uint32_t& ctype_out, size_t expected_elems) -> const uint8_t* {
        if (ai < 0 || (NSUInteger)ai >= accs.count) return nullptr;
        NSDictionary* a = accs[ai];
        size_t bvLen = 0;
        const uint8_t* base = bv_ptr([a[@"bufferView"] intValue], bvLen);
        if (!base) return nullptr;
        cnt = [a[@"count"] unsignedIntValue];
        ctype_out = [a[@"componentType"] unsignedIntValue];
        size_t compSz = (ctype_out == 5121u) ? 1u : ((ctype_out == 5123u) ? 2u : 4u);
        size_t accOff = [a[@"byteOffset"] unsignedLongValue];
        size_t stride = compSz * expected_elems;
        if (accOff > bvLen || (size_t)cnt > (bvLen - accOff) / std::max(stride, (size_t)1)) return nullptr;
        return base + accOff;
    };
    auto load_tex = [&](NSDictionary* ref) -> id<MTLTexture> {
        if (!ref) return nil;
        int ti = [ref[@"index"] intValue];
        if (ti < 0 || (NSUInteger)ti >= texs.count) return nil;
        int ii = [texs[ti][@"source"] intValue];
        if (ii < 0 || (NSUInteger)ii >= imgs.count) return nil;
        size_t len = 0;
        const uint8_t* p = bv_ptr([imgs[ii][@"bufferView"] intValue], len);
        return p ? decode_png_to_mtl(dev, p, len) : nil;
    };

    for (int m = 0; m < 3; ++m) {
        NSDictionary* mat = mats[m];
        NSDictionary* pbr = mat[@"pbrMetallicRoughness"];
        out.alb[m] = load_tex(pbr[@"baseColorTexture"]);
        out.orm[m] = load_tex(pbr[@"metallicRoughnessTexture"]);
        out.nrm[m] = load_tex(mat[@"normalTexture"]);
    }

    NSArray* nodes = g[@"nodes"];
    NSArray* skins = g[@"skins"];
    NSArray* meshes = g[@"meshes"];
    if (!nodes || !skins || skins.count == 0 || !meshes || meshes.count == 0) return false;
    NSArray* skinJoints = skins[0][@"joints"];
    std::vector<uint8_t> jointGroup(skinJoints.count, BG_OTHER);
    for (NSUInteger ji = 0; ji < skinJoints.count; ++ji) {
        int ni = [skinJoints[ji] intValue];
        if (ni >= 0 && (NSUInteger)ni < nodes.count) {
            NSString* jn = nodes[ni][@"name"];
            if (jn) jointGroup[ji] = classify_joint_name(jn.UTF8String);
        }
    }

    NSArray* prims = meshes[0][@"primitives"];
    if (!prims || prims.count < 3) return false;
    // Load prim 0 (body) and prim 2 (eyes); prim 1 (legacy jagged tail) is replaced by dense 86-plume Clay V2.3 tail!
    for (int pi : { 0, 2 }) {
        NSDictionary* pr = prims[pi];
        NSDictionary* at = pr[@"attributes"];
        uint32_t vc = 0, vt = 0, nc = 0, nt = 0, uc = 0, ut = 0, ic = 0, it = 0, jc = 0, jt = 0, wc = 0, wt = 0;
        const float* pos = (const float*)acc_ptr([at[@"POSITION"] intValue], vc, vt, 3);
        const float* nrm = (const float*)acc_ptr([at[@"NORMAL"] intValue], nc, nt, 3);
        const float* uv  = (const float*)acc_ptr([at[@"TEXCOORD_0"] intValue], uc, ut, 2);
        const uint8_t* jraw = acc_ptr([at[@"JOINTS_0"] intValue], jc, jt, 4);
        const float* wgt = (const float*)acc_ptr([at[@"WEIGHTS_0"] intValue], wc, wt, 4);
        const uint8_t* idx_raw = acc_ptr([pr[@"indices"] intValue], ic, it, 1);
        if (!pos || !nrm || !uv || !jraw || !wgt || !idx_raw) return false;
        if (nc < vc || uc < vc || jc < vc || wc < vc) return false;

        uint32_t vbase = (uint32_t)out.verts.size();
        out.prim_idx_offset[pi] = (uint32_t)out.indices.size();
        out.prim_idx_count[pi] = ic;
        for (uint32_t i = 0; i < vc; ++i) {
            MeshVert mv;
            mv.pos_u   = simd::make_float4(pos[i*3+0], pos[i*3+1], pos[i*3+2], uv[i*2+0]);
            mv.nrm_v   = simd::make_float4(nrm[i*3+0], nrm[i*3+1], nrm[i*3+2], uv[i*2+1]);
            mv.col_mat = simd::make_float4(1.0f, 1.0f, 1.0f, (float)pi);
            out.verts.push_back(mv);
            int bk = 0;
            for (int k = 1; k < 4; ++k) if (wgt[i*4+k] > wgt[i*4+bk]) bk = k;
            uint32_t jid = (jt == 5121u) ? jraw[i*4+bk] : ((const uint16_t*)jraw)[i*4+bk];
            out.bone_groups.push_back((jid < jointGroup.size()) ? jointGroup[jid] : BG_OTHER);
        }
        for (uint32_t i = 0; i < ic; ++i) {
            uint32_t idx = (it == 5123u) ? ((const uint16_t*)idx_raw)[i] : ((const uint32_t*)idx_raw)[i];
            if (idx >= vc) return false;
            out.indices.push_back(vbase + idx);
        }
    }
    if (species == 1u) {
        apply_hen_silhouette_v3(out.verts, out.bone_groups, out.indices, out.prim_idx_offset[0], out.prim_idx_count[0]);
        append_hen_fan_tail_v3(out.verts, out.indices, out.prim_idx_offset[1], out.prim_idx_count[1]);
    } else {
        apply_rooster_silhouette_v3(out.verts, out.bone_groups, out.indices, out.prim_idx_offset[0], out.prim_idx_count[0]);
        append_dense_tail_v3(out.verts, out.indices, out.prim_idx_offset[1], out.prim_idx_count[1]);
    }
    return true;
}

static inline bool load_anchors_bin(const std::string& path, std::vector<RootAnchor>& out, uint32_t& n0, uint32_t& n1) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[4] = {}; uint32_t ver = 0;
    f.read(magic, 4); f.read((char*)&ver, 4); f.read((char*)&n0, 4); f.read((char*)&n1, 4);
    if (!f || std::memcmp(magic, "BGMR", 4) != 0 || ver != 1u || n0 > kMaxFeathers || n1 > kMaxFeathers) return false;
    out.resize((size_t)n0 + (size_t)n1);
    f.read((char*)out.data(), (std::streamsize)(out.size() * sizeof(RootAnchor)));
    return (bool)f;
}

static inline simd::float4x4 gr_look_at(simd::float3 eye, simd::float3 target, simd::float3 up,
                                        simd::float3& out_r, simd::float3& out_u, simd::float3& out_f) {
    out_f = simd::normalize(target - eye);
    out_r = simd::normalize(simd::cross(out_f, up));
    out_u = simd::cross(out_r, out_f);
    simd::float4x4 m = matrix_identity_float4x4;
    m.columns[0] = simd::make_float4(out_r.x, out_u.x, -out_f.x, 0.0f);
    m.columns[1] = simd::make_float4(out_r.y, out_u.y, -out_f.y, 0.0f);
    m.columns[2] = simd::make_float4(out_r.z, out_u.z, -out_f.z, 0.0f);
    m.columns[3] = simd::make_float4(-simd::dot(out_r, eye), -simd::dot(out_u, eye), simd::dot(out_f, eye), 1.0f);
    return m;
}

static inline simd::float4x4 gr_persp(float fov_deg, float aspect, float zn, float zf) {
    float f = 1.0f / std::tan(fov_deg * 0.5f * 3.1415926535f / 180.0f);
    simd::float4x4 m = {};
    m.columns[0] = simd::make_float4(f / aspect, 0, 0, 0);
    m.columns[1] = simd::make_float4(0, f, 0, 0);
    m.columns[2] = simd::make_float4(0, 0, zf / (zn - zf), -1.0f);
    m.columns[3] = simd::make_float4(0, 0, (zn * zf) / (zn - zf), 0);
    return m;
}

static inline simd::float4x4 gr_ortho(float l, float r, float b, float t, float zn, float zf) {
    simd::float4x4 m = {};
    m.columns[0] = simd::make_float4(2.0f / (r - l), 0, 0, 0);
    m.columns[1] = simd::make_float4(0, 2.0f / (t - b), 0, 0);
    m.columns[2] = simd::make_float4(0, 0, 1.0f / (zn - zf), 0);
    m.columns[3] = simd::make_float4(-(r + l) / (r - l), -(t + b) / (t - b), zn / (zn - zf), 1.0f);
    return m;
}

static inline simd::float4 gr_norm_plane(simd::float4 p) {
    float l = simd::length(simd::make_float3(p.x, p.y, p.z));
    return (l > 1e-6f) ? (p / l) : p;
}

static inline GroomFrameUniforms make_groom_uniforms(
    simd::float3 eye, simd::float3 target, float fov_deg, uint32_t w, uint32_t h,
    simd::float3 sun_dir, float sun_int, float amb_int, float exp_v,
    float wind_t, float force_lod, uint32_t n0, uint32_t n1, float wind_str = 0.18f, uint32_t species = 0u
) {
    simd::float3 r, u, f;
    float aspect = (float)w / (float)h;
    simd::float4x4 V = gr_look_at(eye, target, simd::make_float3(0, 1, 0), r, u, f);
    simd::float4x4 P = gr_persp(fov_deg, aspect, (species == 2u) ? 0.01f : 0.03f, 60.0f);
    simd::float4x4 VP = simd_mul(P, V);
    auto row = [&](int i) { return simd::make_float4(VP.columns[0][i], VP.columns[1][i], VP.columns[2][i], VP.columns[3][i]); };
    simd::float4 r0 = row(0), r1 = row(1), r3 = row(3);

    simd::float3 sd = simd::normalize(sun_dir);
    simd::float3 lr, lu, lf;
    simd::float3 ctr = (species == 2u) ? simd::make_float3(0.0f, 0.06f, 0.0f) : simd::make_float3(0.0f, 0.24f, -0.02f);
    float s_ext = (species == 2u) ? 0.16f : 0.55f;
    simd::float4x4 LV = gr_look_at(ctr + sd * 2.4f, ctr, simd::make_float3(0, 1, 0), lr, lu, lf);
    simd::float4x4 LP = gr_ortho(-s_ext, s_ext, -s_ext, s_ext, 0.2f, 5.5f);

    GroomFrameUniforms g = {};
    g.view_proj        = VP;
    g.light_view_proj  = simd_mul(LP, LV);
    g.camera_pos_exp   = simd::make_float4(eye.x, eye.y, eye.z, exp_v);
    g.camera_fwd_time  = simd::make_float4(f.x, f.y, f.z, wind_t);
    g.light_dir_sun    = simd::make_float4(sd.x, sd.y, sd.z, sun_int);
    g.light_col_amb    = simd::make_float4(1.00f, 0.90f, 0.74f, amb_int);
    g.sky_right_aspect = simd::make_float4(r.x, r.y, r.z, aspect);
    g.sky_up_tanfov    = simd::make_float4(u.x, u.y, u.z, std::tan(fov_deg * 0.5f * 3.1415926535f / 180.0f));
    g.wind_pilo_col    = (species == 2u) ? simd::make_float4(wind_str, 3.20f, 0.35f, 0.0005f)
                                         : simd::make_float4(wind_str, 2.20f, 0.04f, 0.0020f);
    g.shade_cfg        = (species == 2u) ? simd::make_float4(0.88f, 0.58f, 1.45f, 0.28f)
                       : ((species == 1u) ? simd::make_float4(0.80f, 0.42f, 0.85f, 0.72f)
                                          : simd::make_float4(0.80f, 0.38f, 0.95f, 0.82f));
    g.lod_cfg          = simd::make_float4(3.0f, 12.0f, force_lod, (species == 2u) ? 0.18f : 0.52f);
    g.counts           = simd::make_uint4(n0, n1, kMaxFeathers, species);
    g.frustum_planes[0] = gr_norm_plane(r3 + r0);
    g.frustum_planes[1] = gr_norm_plane(r3 - r0);
    g.frustum_planes[2] = gr_norm_plane(r3 + r1);
    g.frustum_planes[3] = gr_norm_plane(r3 - r1);

    // 6 anatomical zones matching rooster_groom.groom.pipe v2 (conformal silky laydown)
    g.zones[0] = { simd::make_float4(0.013f, 0.0068f, 0.10f, 0.0f), simd::make_float4(0.48f, 0.13f, 0.02f, 0.00f) };
    g.zones[1] = { simd::make_float4(0.052f, 0.0120f, 0.14f, 1.0f), simd::make_float4(0.66f, 0.22f, 0.02f, 0.00f) };
    g.zones[2] = { simd::make_float4(0.034f, 0.0185f, 0.12f, 2.0f), simd::make_float4(0.04f, 0.03f, 0.03f, 0.04f) };
    g.zones[3] = { simd::make_float4(0.056f, 0.0140f, 0.15f, 3.0f), simd::make_float4(0.50f, 0.12f, 0.02f, 0.00f) };
    g.zones[4] = { simd::make_float4(0.038f, 0.0165f, 0.10f, 4.0f), simd::make_float4(0.24f, 0.06f, 0.02f, 0.28f) };
    g.zones[5] = { simd::make_float4(0.040f, 0.0155f, 0.12f, 5.0f), simd::make_float4(0.01f, 0.04f, 0.05f, 0.78f) };
    return g;
}

static inline void compose_strip_png(const std::string& out_path, uint32_t out_w, uint32_t out_h,
                                     const std::vector<std::vector<uint8_t>>& panels,
                                     const std::vector<std::string>& labels, uint32_t src_w, uint32_t src_h) {
    if (panels.empty() || src_w == 0 || src_h == 0) return;
    uint32_t n = (uint32_t)panels.size();
    uint32_t pw = out_w / n;
    std::vector<uint8_t> dst((size_t)out_w * out_h * 4, 18);
    for (size_t i = 3; i < dst.size(); i += 4) dst[i] = 255;
    double s_asp = (double)src_w / (double)src_h, p_asp = (double)pw / (double)out_h;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t ox = i * pw;
        for (uint32_t y = 0; y < out_h; ++y) {
            for (uint32_t x = 0; x < pw; ++x) {
                uint32_t sx = x, sy = y;
                if (src_w != pw || src_h != out_h) {
                    if (s_asp > p_asp) {
                        double cw = src_h * p_asp, x0 = (src_w - cw) * 0.5;
                        sx = std::min(src_w - 1, (uint32_t)(x0 + (double)x / pw * cw));
                        sy = std::min(src_h - 1, (uint32_t)((double)y / out_h * src_h));
                    } else {
                        double ch = src_w / p_asp, y0 = (src_h - ch) * 0.5;
                        sx = std::min(src_w - 1, (uint32_t)((double)x / pw * src_w));
                        sy = std::min(src_h - 1, (uint32_t)(y0 + (double)y / out_h * ch));
                    }
                }
                size_t si = ((size_t)sy * src_w + sx) * 4;
                size_t di = ((size_t)y * out_w + (ox + x)) * 4;
                dst[di+0] = panels[i][si+0]; dst[di+1] = panels[i][si+1]; dst[di+2] = panels[i][si+2]; dst[di+3] = 255;
            }
        }
        if (i > 0) {
            for (uint32_t y = 0; y < out_h; ++y) {
                size_t di = ((size_t)y * out_w + ox) * 4;
                dst[di+0] = 220; dst[di+1] = 220; dst[di+2] = 225; dst[di+3] = 255;
            }
        }
        draw_label_badge(dst, out_w, out_h, ox + 14, 14, labels[i], 3);
    }
    save_rgba_png(out_path, dst.data(), out_w, out_h);
}

static inline void compose_grid2x2_png(const std::string& out_path, uint32_t out_w, uint32_t out_h,
                                       const std::vector<std::vector<uint8_t>>& panels,
                                       const std::vector<std::string>& labels, uint32_t src_w, uint32_t src_h) {
    if (panels.size() < 4 || labels.size() < 4 || src_w == 0 || src_h == 0) return;
    uint32_t hw = out_w / 2, hh = out_h / 2;
    std::vector<uint8_t> dst((size_t)out_w * out_h * 4, 18);
    for (size_t i = 3; i < dst.size(); i += 4) dst[i] = 255;
    for (uint32_t q = 0; q < 4; ++q) {
        uint32_t ox = (q & 1u) * hw, oy = (q >> 1u) * hh;
        for (uint32_t y = 0; y < hh; ++y) {
            uint32_t sy = std::min(src_h - 1, (uint32_t)((double)y / hh * src_h));
            for (uint32_t x = 0; x < hw; ++x) {
                uint32_t sx = std::min(src_w - 1, (uint32_t)((double)x / hw * src_w));
                size_t si = ((size_t)sy * src_w + sx) * 4, di = ((size_t)(oy + y) * out_w + (ox + x)) * 4;
                dst[di+0] = panels[q][si+0]; dst[di+1] = panels[q][si+1]; dst[di+2] = panels[q][si+2]; dst[di+3] = 255;
            }
        }
        draw_label_badge(dst, out_w, out_h, ox + 12, oy + 12, labels[q], 2);
    }
    for (uint32_t y = 0; y < out_h; ++y) { size_t di = ((size_t)y * out_w + hw) * 4; dst[di]=dst[di+1]=dst[di+2]=220; }
    for (uint32_t x = 0; x < out_w; ++x) { size_t di = ((size_t)hh * out_w + x) * 4; dst[di]=dst[di+1]=dst[di+2]=220; }
    save_rgba_png(out_path, dst.data(), out_w, out_h);
}

static inline std::string json_escape(const char* s) {
    std::string out;
    if (!s) return out;
    for (const unsigned char* p = (const unsigned char*)s; *p; ++p) {
        if (*p == '"' || *p == '\\') { out.push_back('\\'); out.push_back((char)*p); }
        else if (*p >= 0x20) out.push_back((char)*p);
    }
    return out;
}

static inline double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t)(p * (double)(v.size() - 1)))];
}
