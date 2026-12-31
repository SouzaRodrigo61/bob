// Plumb Groom Engine Core v2 — Species-Agnostic Binary Scene Loader, Camera Math & Image Composers
// Zero species-specific code, constants, or branches. Reuses arena_image.hpp for PNG & badges.
// License: MIT / Apache-2.0.
#pragma once

#include "arena_image.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <simd/simd.h>
#include <string>
#include <vector>

static constexpr uint32_t kShotW = 1280u;
static constexpr uint32_t kShotH = 960u;
static constexpr uint32_t kBenchW = 1920u;
static constexpr uint32_t kBenchH = 1080u;
static constexpr uint32_t kDomSize = 1024u;
static constexpr uint32_t kSceneMagic = 0x56324D47u; // "GM2V"
static constexpr uint32_t kMaxVerts = 2000000u;
static constexpr uint32_t kMaxIndices = 6000000u;
static constexpr uint32_t kMaxPrims = 1000000u;
static constexpr uint32_t kMaxShots = 128u;
static constexpr uint32_t kMaxProxyAnchors = 1000000u;

struct GroomMeshVertGPU {
    simd::float4 pos_u, nrm_v, tang_zone, albedo_mask;
};
struct GroomTractGPU {
    simd::float4 root_len, dir_wid, body_nrm_arch, tint_meta, local_dyn;
};
struct GroomStrandGPU {
    simd::float4 p0_r0, p1_r1, p2_r2, p3_r3, nrm_flex, tint_clump;
};
struct GroomLocalDynGPU {
    simd::float4 disp_tbn;
};
struct GroomProxyAnchorGPU {
    simd::uint4 tri_verts_en;
    simd::float4 bary_off, local_dir;
};
struct GroomCoreUniformsGPU {
    simd::float4x4 view_proj, light_view_proj;
    simd::float4 camera_pos_exp, camera_fwd_time, light_dir_sun, light_col_amb;
    simd::float4 sky_right_aspect, sky_up_tanfov;
    simd::float4 optics_marschner, optics_dual_sss, optics_micro_irid;
    simd::float4 shell_params, wind_params, dom_z_params;
    simd::uint4  counts, proxy_counts;
};

struct GroomSceneHeader {
    uint32_t magic, version, mode, shell_count;
    uint32_t num_verts, num_indices, num_tracts, num_strands;
    uint32_t num_mlp_floats, num_shots, num_proxy_anchors, num_shell_indices;
    simd::float4 optics_marschner, optics_dual_sss, optics_micro_irid;
    simd::float4 shell_params, wind_params, dom_z_params;
    simd::float4 light_dir_sun, light_col_amb, bounds_center_rad;
};

struct GroomShotDesc {
    simd::float4 cam_pos_exp;
    simd::float4 cam_target_fov;
    simd::float4 wind_override;
    char name[64];
};

struct LoadedGroomScene {
    GroomSceneHeader hdr{};
    std::vector<GroomShotDesc> shots;
    std::vector<GroomMeshVertGPU> verts;
    std::vector<uint32_t> indices;
    std::vector<GroomTractGPU> tracts;
    std::vector<GroomStrandGPU> strands;
    std::vector<float> mlp_weights;
    std::vector<GroomProxyAnchorGPU> proxy_anchors;
};

static inline bool load_groom_scene_bin(const std::string& path, LoadedGroomScene& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::cerr << "Cannot open scene: " << path << "\n"; return false; }
    f.read(reinterpret_cast<char*>(&out.hdr), sizeof(GroomSceneHeader));
    if (!f || out.hdr.magic != kSceneMagic || out.hdr.version != 2u) {
        std::cerr << "Invalid groom scene magic/version\n";
        return false;
    }
    if (out.hdr.num_verts == 0u || out.hdr.num_indices == 0u || (out.hdr.num_indices % 3u) != 0u ||
        out.hdr.num_verts > kMaxVerts || out.hdr.num_indices > kMaxIndices ||
        out.hdr.num_tracts > kMaxPrims || out.hdr.num_strands > kMaxPrims ||
        out.hdr.num_shots > kMaxShots || out.hdr.num_proxy_anchors > kMaxProxyAnchors ||
        out.hdr.num_mlp_floats > 65536u) {
        std::cerr << "Invalid or out-of-bounds scene counts\n";
        return false;
    }
    const uint64_t expected_bytes =
        sizeof(GroomSceneHeader) +
        (uint64_t)out.hdr.num_shots * sizeof(GroomShotDesc) +
        (uint64_t)out.hdr.num_verts * sizeof(GroomMeshVertGPU) +
        (uint64_t)out.hdr.num_indices * sizeof(uint32_t) +
        (uint64_t)out.hdr.num_tracts * sizeof(GroomTractGPU) +
        (uint64_t)out.hdr.num_strands * sizeof(GroomStrandGPU) +
        (uint64_t)out.hdr.num_mlp_floats * sizeof(float) +
        (uint64_t)out.hdr.num_proxy_anchors * sizeof(GroomProxyAnchorGPU);
    if (expected_bytes > (uint64_t)512u * 1024u * 1024u) {
        std::cerr << "Scene binary exceeds 512 MB safety bound\n";
        return false;
    }
    out.shots.resize(out.hdr.num_shots);
    out.verts.resize(out.hdr.num_verts);
    out.indices.resize(out.hdr.num_indices);
    out.tracts.resize(out.hdr.num_tracts);
    out.strands.resize(out.hdr.num_strands);
    out.mlp_weights.resize(std::max(out.hdr.num_mlp_floats, 64u), 0.0f);
    out.proxy_anchors.resize(out.hdr.num_proxy_anchors);

    if (out.hdr.num_shots)   f.read(reinterpret_cast<char*>(out.shots.data()), out.shots.size() * sizeof(GroomShotDesc));
    f.read(reinterpret_cast<char*>(out.verts.data()), out.verts.size() * sizeof(GroomMeshVertGPU));
    f.read(reinterpret_cast<char*>(out.indices.data()), out.indices.size() * sizeof(uint32_t));
    if (out.hdr.num_tracts)  f.read(reinterpret_cast<char*>(out.tracts.data()), out.tracts.size() * sizeof(GroomTractGPU));
    if (out.hdr.num_strands) f.read(reinterpret_cast<char*>(out.strands.data()), out.strands.size() * sizeof(GroomStrandGPU));
    if (out.hdr.num_mlp_floats) f.read(reinterpret_cast<char*>(out.mlp_weights.data()), out.hdr.num_mlp_floats * sizeof(float));
    if (out.hdr.num_proxy_anchors) f.read(reinterpret_cast<char*>(out.proxy_anchors.data()), out.proxy_anchors.size() * sizeof(GroomProxyAnchorGPU));
    if (!f) return false;
    for (uint32_t idx : out.indices) {
        if (idx >= out.hdr.num_verts) { std::cerr << "Vertex index out of bounds\n"; return false; }
    }
    for (const auto& a : out.proxy_anchors) {
        if (a.tri_verts_en.w != 0u &&
            (a.tri_verts_en.x >= out.hdr.num_verts || a.tri_verts_en.y >= out.hdr.num_verts || a.tri_verts_en.z >= out.hdr.num_verts)) {
            std::cerr << "Proxy anchor vertex index out of bounds\n";
            return false;
        }
    }
    return true;
}

// --- Matrix Helpers (Column-Major Metal NDC [0, 1] Depth) ---

static inline simd::float3 gr_safe_norm3(simd::float3 v, simd::float3 fb) {
    float l2 = simd::length_squared(v);
    return (l2 > 1e-12f) ? (v / std::sqrt(l2)) : fb;
}

static inline simd::float4x4 gr_look_at(simd::float3 eye, simd::float3 center, simd::float3 up) {
    simd::float3 f = gr_safe_norm3(center - eye, simd::make_float3(0.0f, 0.0f, -1.0f));
    simd::float3 r = gr_safe_norm3(simd::cross(f, up), simd::make_float3(1.0f, 0.0f, 0.0f));
    simd::float3 u = simd::cross(r, f);
    simd::float4x4 m = matrix_identity_float4x4;
    m.columns[0] = simd::make_float4(r.x, u.x, -f.x, 0.0f);
    m.columns[1] = simd::make_float4(r.y, u.y, -f.y, 0.0f);
    m.columns[2] = simd::make_float4(r.z, u.z, -f.z, 0.0f);
    m.columns[3] = simd::make_float4(-simd::dot(r, eye), -simd::dot(u, eye), simd::dot(f, eye), 1.0f);
    return m;
}

static inline simd::float4x4 gr_perspective(float fov_rad, float aspect, float zn, float zf) {
    float ys = 1.0f / std::tan(fov_rad * 0.5f);
    float xs = ys / aspect;
    float zs = zf / (zn - zf);
    simd::float4x4 m = {};
    m.columns[0] = simd::make_float4(xs, 0, 0, 0);
    m.columns[1] = simd::make_float4(0, ys, 0, 0);
    m.columns[2] = simd::make_float4(0, 0, zs, -1.0f);
    m.columns[3] = simd::make_float4(0, 0, zn * zs, 0);
    return m;
}

static inline simd::float4x4 gr_ortho(float l, float r, float b, float t, float zn, float zf) {
    simd::float4x4 m = matrix_identity_float4x4;
    m.columns[0].x = 2.0f / (r - l);
    m.columns[1].y = 2.0f / (t - b);
    m.columns[2].z = 1.0f / (zn - zf);
    m.columns[3] = simd::make_float4(-(r + l) / (r - l), -(t + b) / (t - b), zn / (zn - zf), 1.0f);
    return m;
}

static inline GroomCoreUniformsGPU build_frame_uniforms(
    const GroomSceneHeader& hdr, const GroomShotDesc& shot, uint32_t width, uint32_t height
) {
    GroomCoreUniformsGPU u{};
    simd::float3 eye = shot.cam_pos_exp.xyz;
    simd::float3 tgt = shot.cam_target_fov.xyz;
    float fov_deg = std::max(shot.cam_target_fov.w, 12.0f);
    float fov_rad = fov_deg * 0.0174532925f;
    float aspect = (float)width / (float)height;

    simd::float3 fwd = gr_safe_norm3(tgt - eye, simd::make_float3(0.0f, 0.0f, -1.0f));
    simd::float3 right = gr_safe_norm3(simd::cross(fwd, simd::make_float3(0.0f, 1.0f, 0.0f)), simd::make_float3(1.0f, 0.0f, 0.0f));
    simd::float3 up = simd::cross(right, fwd);

    simd::float4x4 vp = simd_mul(gr_perspective(fov_rad, aspect, 0.015f, 25.0f), gr_look_at(eye, tgt, up));
    simd::float3 ldir = gr_safe_norm3(hdr.light_dir_sun.xyz, simd::make_float3(0.5f, 0.7f, 0.5f));
    simd::float3 bc = hdr.bounds_center_rad.xyz;
    float br = std::max(hdr.bounds_center_rad.w, 0.12f);
    simd::float3 leye = bc + ldir * (br * 4.5f);
    simd::float3 lup = (std::fabs(ldir.y) > 0.92f) ? simd::make_float3(0, 0, 1) : simd::make_float3(0, 1, 0);
    simd::float4x4 lvp = simd_mul(gr_ortho(-br * 1.45f, br * 1.45f, -br * 1.45f, br * 1.45f, br * 0.5f, br * 9.5f),
                                   gr_look_at(leye, bc, lup));

    u.view_proj = vp;
    u.light_view_proj = lvp;
    u.camera_pos_exp = simd::make_float4(eye.x, eye.y, eye.z, shot.cam_pos_exp.w);
    u.camera_fwd_time = simd::make_float4(fwd.x, fwd.y, fwd.z, shot.wind_override.w);
    u.light_dir_sun = hdr.light_dir_sun;
    u.light_col_amb = hdr.light_col_amb;
    u.sky_right_aspect = simd::make_float4(right.x, right.y, right.z, aspect);
    u.sky_up_tanfov = simd::make_float4(up.x, up.y, up.z, std::tan(fov_rad * 0.5f));
    u.optics_marschner = hdr.optics_marschner;
    u.optics_dual_sss = hdr.optics_dual_sss;
    u.optics_micro_irid = hdr.optics_micro_irid;
    u.shell_params = hdr.shell_params;
    u.wind_params = (simd::length(shot.wind_override.xyz) > 1e-5f)
                        ? simd::make_float4(shot.wind_override.x, shot.wind_override.y, shot.wind_override.z, hdr.wind_params.w)
                        : hdr.wind_params;
    u.dom_z_params = hdr.dom_z_params;
    uint32_t prim_cnt = (hdr.mode == 1u) ? hdr.num_tracts : ((hdr.mode == 2u) ? hdr.num_strands : 0u);
    uint32_t flags = ((hdr.num_mlp_floats >= 64u) ? 1u : 0u) | ((hdr.num_proxy_anchors > 0u) ? 2u : 0u);
    u.counts = simd::make_uint4(hdr.mode, hdr.shell_count, prim_cnt, flags);
    u.proxy_counts = simd::make_uint4(hdr.num_proxy_anchors, hdr.num_verts, hdr.num_indices, 0u);
    return u;
}

static inline id<MTLTexture> make_1x1_tex(id<MTLDevice> dev, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:1 height:1 mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead; td.storageMode = MTLStorageModeShared;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
    if (!tex) return nil;
    uint8_t px[4] = { r, g, b, a };
    [tex replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:px bytesPerRow:4];
    return tex;
}

static inline id<MTLTexture> load_png_mtl_tex(id<MTLDevice> dev, const std::string& path) {
    if (path.empty()) return nil;
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
    if (!src) return nil;
    CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
    CFRelease(src);
    if (!img) return nil;
    size_t w = CGImageGetWidth(img), h = CGImageGetHeight(img);
    if (w == 0 || h == 0 || w > 8192 || h > 8192) { CGImageRelease(img); return nil; }
    std::vector<uint8_t> rgba(w * h * 4, 255);
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef ctx = CGBitmapContextCreate(rgba.data(), w, h, 8, w * 4, cs,
                                             (uint32_t)kCGImageAlphaPremultipliedLast | (uint32_t)kCGBitmapByteOrder32Big);
    if (!ctx) { CGColorSpaceRelease(cs); CGImageRelease(img); return nil; }
    CGContextDrawImage(ctx, CGRectMake(0, 0, w, h), img);
    CGContextRelease(ctx); CGColorSpaceRelease(cs); CGImageRelease(img);
    MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:w height:h mipmapped:YES];
    td.usage = MTLTextureUsageShaderRead; td.storageMode = MTLStorageModeShared;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
    if (!tex) return nil;
    [tex replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:rgba.data() bytesPerRow:w * 4];
    return tex;
}

// --- Image Load & Side-by-Side / 3-Panel Composers ---

static inline std::vector<uint8_t> load_image_cover(const std::string& path, uint32_t dst_w, uint32_t dst_h) {
    std::vector<uint8_t> out((size_t)dst_w * dst_h * 4, 24);
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
    if (!src) return out;
    CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
    CFRelease(src);
    if (!img) return out;

    double sw = (double)CGImageGetWidth(img), sh = (double)CGImageGetHeight(img);
    if (sw <= 0.0 || sh <= 0.0) { CGImageRelease(img); return out; }
    double scale = std::max((double)dst_w / sw, (double)dst_h / sh);
    double dw = sw * scale, dh = sh * scale;
    double ox = ((double)dst_w - dw) * 0.5, oy = ((double)dst_h - dh) * 0.5;

    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef ctx = CGBitmapContextCreate(out.data(), dst_w, dst_h, 8, dst_w * 4, cs,
                                             (uint32_t)kCGImageAlphaPremultipliedLast | (uint32_t)kCGBitmapByteOrder32Big);
    if (ctx) {
        CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
        CGContextDrawImage(ctx, CGRectMake(ox, oy, dw, dh), img);
        CGContextRelease(ctx);
    }
    CGColorSpaceRelease(cs);
    CGImageRelease(img);
    return out;
}

static inline void compose_strip_panels(
    const std::string& out_path, uint32_t out_w, uint32_t out_h,
    const std::vector<std::string>& img_paths, const std::vector<std::string>& labels
) {
    uint32_t n = (uint32_t)img_paths.size();
    if (n == 0u) return;
    uint32_t pw = out_w / n;
    std::vector<uint8_t> canvas((size_t)out_w * out_h * 4, 18);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t w_i = (i + 1u == n) ? (out_w - i * pw) : pw;
        auto panel = load_image_cover(img_paths[i], w_i, out_h);
        uint32_t ox = i * pw;
        for (uint32_t y = 0; y < out_h; ++y) {
            std::memcpy(&canvas[((size_t)y * out_w + ox) * 4], &panel[(size_t)y * w_i * 4], (size_t)w_i * 4);
        }
        if (i < labels.size() && !labels[i].empty()) {
            draw_label_badge(canvas, out_w, out_h, ox + 14, 14, labels[i], (n >= 3u) ? 2u : 3u);
        }
        if (i > 0u) {
            for (uint32_t y = 0; y < out_h; ++y) {
                for (uint32_t d = 0; d < 3u && ox + d < out_w; ++d) {
                    size_t idx = ((size_t)y * out_w + ox + d) * 4;
                    canvas[idx] = 28; canvas[idx+1] = 30; canvas[idx+2] = 34; canvas[idx+3] = 255;
                }
            }
        }
    }
    save_rgba_png(out_path, canvas.data(), out_w, out_h);
}
