// Plumb GPU Groom — GLB Loader, Uniforms, Image Compositor & Metrics (Metal Host Helper)
// Zero external C++ deps (pure Foundation + CoreGraphics + ImageIO). MIT / Apache-2.0.
#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#include "arena_image.hpp"
#include "groom_v3_geom.hpp"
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
struct MeshVert { simd::float4 pos_u, nrm_v, col_mat; };
struct GroomZoneParam { simd::float4 len_wid_arch_slot, tint_irid; };
struct AtlasBakeParams { uint32_t atlas_size, seed, _p0, _p1; };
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
    CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
    CGContextDrawImage(ctx, CGRectMake(0, 0, tw, th), cropped ? cropped : img);
    CGContextRelease(ctx); CGColorSpaceRelease(cs);
    if (cropped) CGImageRelease(cropped);
    CGImageRelease(img);
    return out;
}

static inline bool load_rooster_glb(id<MTLDevice> dev, const std::string& path, LoadedRooster& out) {
    NSData* fileData = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]];
    if (!fileData || fileData.length < 20) return false;
    const uint8_t* raw = (const uint8_t*)fileData.bytes;
    uint32_t clen = 0; std::memcpy(&clen, raw + 12, 4);
    NSData* jsonData = [NSData dataWithBytes:raw + 20 length:clen];
    NSDictionary* g = [NSJSONSerialization JSONObjectWithData:jsonData options:0 error:nil];
    if (!g) return false;
    uint32_t blen = 0; size_t boff = 20 + clen;
    std::memcpy(&blen, raw + boff, 4);
    const uint8_t* bin = raw + boff + 8;

    NSArray* accs = g[@"accessors"]; NSArray* bvs = g[@"bufferViews"];
    NSArray* imgs = g[@"images"]; NSArray* texs = g[@"textures"]; NSArray* mats = g[@"materials"];
    auto bv_ptr = [&](int bvi, size_t& len) -> const uint8_t* {
        NSDictionary* bv = bvs[bvi];
        size_t off = [bv[@"byteOffset"] unsignedLongValue];
        len = [bv[@"byteLength"] unsignedLongValue];
        return bin + off;
    };
    auto acc_ptr = [&](int ai, uint32_t& cnt, uint32_t& ctype) -> const uint8_t* {
        NSDictionary* a = accs[ai];
        NSDictionary* bv = bvs[[a[@"bufferView"] intValue]];
        cnt = [a[@"count"] unsignedIntValue];
        ctype = [a[@"componentType"] unsignedIntValue];
        return bin + [bv[@"byteOffset"] unsignedLongValue] + [a[@"byteOffset"] unsignedLongValue];
    };
    auto load_tex = [&](NSDictionary* ref) -> id<MTLTexture> {
        if (!ref) return nil;
        int ti = [ref[@"index"] intValue];
        int ii = [texs[ti][@"source"] intValue];
        size_t len = 0;
        const uint8_t* p = bv_ptr([imgs[ii][@"bufferView"] intValue], len);
        return decode_png_to_mtl(dev, p, len);
    };

    for (int m = 0; m < 3; ++m) {
        NSDictionary* mat = mats[m];
        NSDictionary* pbr = mat[@"pbrMetallicRoughness"];
        out.alb[m] = load_tex(pbr[@"baseColorTexture"]);
        out.orm[m] = load_tex(pbr[@"metallicRoughnessTexture"]);
        out.nrm[m] = load_tex(mat[@"normalTexture"]);
    }

    NSArray* nodes = g[@"nodes"];
    NSArray* skinJoints = g[@"skins"][0][@"joints"];
    std::vector<uint8_t> jointGroup(skinJoints.count, BG_OTHER);
    for (NSUInteger ji = 0; ji < skinJoints.count; ++ji) {
        NSString* jn = nodes[[skinJoints[ji] intValue]][@"name"];
        if (jn) jointGroup[ji] = classify_joint_name(jn.UTF8String);
    }

    NSArray* prims = g[@"meshes"][0][@"primitives"];
    // Load prim 0 (body) and prim 2 (eyes); prim 1 (legacy jagged tail) is replaced by dense 86-plume Clay V2.3 tail!
    for (int pi : { 0, 2 }) {
        NSDictionary* pr = prims[pi];
        NSDictionary* at = pr[@"attributes"];
        uint32_t vc = 0, vt = 0, nc = 0, nt = 0, uc = 0, ut = 0, ic = 0, it = 0, jc = 0, jt = 0, wc = 0, wt = 0;
        const float* pos = (const float*)acc_ptr([at[@"POSITION"] intValue], vc, vt);
        const float* nrm = (const float*)acc_ptr([at[@"NORMAL"] intValue], nc, nt);
        const float* uv  = (const float*)acc_ptr([at[@"TEXCOORD_0"] intValue], uc, ut);
        const uint8_t* jraw = acc_ptr([at[@"JOINTS_0"] intValue], jc, jt);
        const float* wgt = (const float*)acc_ptr([at[@"WEIGHTS_0"] intValue], wc, wt);
        const uint8_t* idx_raw = acc_ptr([pr[@"indices"] intValue], ic, it);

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
            uint32_t jid = (jt == 5121) ? jraw[i*4+bk] : ((const uint16_t*)jraw)[i*4+bk];
            out.bone_groups.push_back((jid < jointGroup.size()) ? jointGroup[jid] : BG_OTHER);
        }
        for (uint32_t i = 0; i < ic; ++i) {
            uint32_t idx = (it == 5123) ? ((const uint16_t*)idx_raw)[i] : ((const uint32_t*)idx_raw)[i];
            out.indices.push_back(vbase + idx);
        }
    }
    // Apply 1:1 approved anatomical silhouette deformation & append dense 86-plume tail (prim 1)!
    apply_rooster_silhouette_v3(out.verts, out.bone_groups, out.indices, out.prim_idx_offset[0], out.prim_idx_count[0]);
    append_dense_tail_v3(out.verts, out.indices, out.prim_idx_offset[1], out.prim_idx_count[1]);
    return true;
}

static inline bool load_anchors_bin(const std::string& path, std::vector<RootAnchor>& out, uint32_t& n0, uint32_t& n1) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[4] = {}; uint32_t ver = 0;
    f.read(magic, 4); f.read((char*)&ver, 4); f.read((char*)&n0, 4); f.read((char*)&n1, 4);
    if (std::memcmp(magic, "BGMR", 4) != 0) return false;
    out.resize((size_t)n0 + n1);
    f.read((char*)out.data(), out.size() * sizeof(RootAnchor));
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
    float wind_t, float force_lod, uint32_t n0, uint32_t n1, float wind_str = 0.18f
) {
    simd::float3 r, u, f;
    float aspect = (float)w / (float)h;
    simd::float4x4 V = gr_look_at(eye, target, simd::make_float3(0, 1, 0), r, u, f);
    simd::float4x4 P = gr_persp(fov_deg, aspect, 0.03f, 60.0f);
    simd::float4x4 VP = simd_mul(P, V);
    auto row = [&](int i) { return simd::make_float4(VP.columns[0][i], VP.columns[1][i], VP.columns[2][i], VP.columns[3][i]); };
    simd::float4 r0 = row(0), r1 = row(1), r3 = row(3);

    simd::float3 sd = simd::normalize(sun_dir);
    simd::float3 lr, lu, lf;
    simd::float3 ctr = simd::make_float3(0.0f, 0.25f, -0.02f);
    simd::float4x4 LV = gr_look_at(ctr + sd * 2.4f, ctr, simd::make_float3(0, 1, 0), lr, lu, lf);
    simd::float4x4 LP = gr_ortho(-0.55f, 0.55f, -0.55f, 0.55f, 0.2f, 5.5f);

    GroomFrameUniforms g = {};
    g.view_proj        = VP;
    g.light_view_proj  = simd_mul(LP, LV);
    g.camera_pos_exp   = simd::make_float4(eye.x, eye.y, eye.z, exp_v);
    g.camera_fwd_time  = simd::make_float4(f.x, f.y, f.z, wind_t);
    g.light_dir_sun    = simd::make_float4(sd.x, sd.y, sd.z, sun_int);
    g.light_col_amb    = simd::make_float4(1.00f, 0.90f, 0.74f, amb_int);
    g.sky_right_aspect = simd::make_float4(r.x, r.y, r.z, aspect);
    g.sky_up_tanfov    = simd::make_float4(u.x, u.y, u.z, std::tan(fov_deg * 0.5f * 3.1415926535f / 180.0f));
    g.wind_pilo_col    = simd::make_float4(wind_str, 2.20f, 0.04f, 0.0024f);
    g.shade_cfg        = simd::make_float4(0.80f, 0.38f, 0.95f, 0.82f);
    g.lod_cfg          = simd::make_float4(3.0f, 12.0f, force_lod, 0.52f);
    g.counts           = simd::make_uint4(n0, n1, kMaxFeathers, 1337u);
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

static inline void compose_fit_strip_png(const std::string& out_path, uint32_t out_w, uint32_t out_h,
                                         const std::vector<std::vector<uint8_t>>& panels,
                                         const std::vector<std::string>& labels, uint32_t src_w, uint32_t src_h) {
    uint32_t n = (uint32_t)panels.size();
    uint32_t pw = out_w / n;
    std::vector<uint8_t> dst((size_t)out_w * out_h * 4, 22);
    for (size_t i = 3; i < dst.size(); i += 4) dst[i] = 255;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t ox = i * pw;
        double scale = std::min((double)(pw - 16) / (double)src_w, (double)(out_h - 64) / (double)src_h);
        uint32_t dw = (uint32_t)(src_w * scale), dh = (uint32_t)(src_h * scale);
        uint32_t px0 = ox + (pw - dw) / 2, py0 = 50 + (out_h - 50 - dh) / 2;
        for (uint32_t y = 0; y < dh; ++y) {
            uint32_t sy = std::min(src_h - 1, (uint32_t)((double)y / dh * src_h));
            for (uint32_t x = 0; x < dw; ++x) {
                uint32_t sx = std::min(src_w - 1, (uint32_t)((double)x / dw * src_w));
                size_t si = ((size_t)sy * src_w + sx) * 4;
                size_t di = ((size_t)(py0 + y) * out_w + (px0 + x)) * 4;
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

static inline void compose_strip_png(const std::string& out_path, uint32_t out_w, uint32_t out_h,
                                     const std::vector<std::vector<uint8_t>>& panels,
                                     const std::vector<std::string>& labels, uint32_t src_w, uint32_t src_h) {
    uint32_t n = (uint32_t)panels.size();
    uint32_t pw = out_w / n;
    std::vector<uint8_t> dst((size_t)out_w * out_h * 4, 18);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t ox = i * pw;
        for (uint32_t y = 0; y < out_h; ++y) {
            uint32_t sy = (uint32_t)((uint64_t)y * src_h / out_h);
            for (uint32_t x = 0; x < pw; ++x) {
                uint32_t sx = (uint32_t)((uint64_t)(x + (src_w > pw ? (src_w - pw) / 2 : 0)) * src_w / std::max(src_w, pw));
                if (src_w == pw && src_h == out_h) { sx = x; sy = y; }
                else {
                    // Center-crop preserving aspect ratio
                    double s_asp = (double)src_w / (double)src_h, p_asp = (double)pw / (double)out_h;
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

static inline double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t)(p * (double)(v.size() - 1)))];
}
