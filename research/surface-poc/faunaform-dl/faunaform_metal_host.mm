// =============================================================================
// FaunaForm-DL v1 R5 — Metal GPU Compute & 100% Slang Renderer Host (M4 Pro)
// Zero PNG textures, zero hardcoded user paths, 4x MSAA 1280x960 studio output.
// Compiles cleanly with: clang++ -std=c++23 -ObjC++ -O2 -Wall -Wextra
// License: MIT / Apache-2.0.
// =============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../arena/arena_image.hpp"
#include "faunaform_host_io.hpp"
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static simd::float4x4 make_look_at(simd::float3 eye, simd::float3 center, simd::float3 up) {
    simd::float3 f = simd::normalize(center - eye);
    simd::float3 s = simd::normalize(simd::cross(f, up));
    simd::float3 u = simd::cross(s, f);
    simd::float4x4 m = matrix_identity_float4x4;
    m.columns[0] = simd::make_float4(s.x, u.x, -f.x, 0.0f);
    m.columns[1] = simd::make_float4(s.y, u.y, -f.y, 0.0f);
    m.columns[2] = simd::make_float4(s.z, u.z, -f.z, 0.0f);
    m.columns[3] = simd::make_float4(-simd::dot(s, eye), -simd::dot(u, eye), simd::dot(f, eye), 1.0f);
    return m;
}

static simd::float4x4 make_perspective(float fov_y_rad, float aspect, float zn, float zf) {
    float ys = 1.0f / std::tan(fov_y_rad * 0.5f);
    float xs = ys / aspect;
    float zs = zf / (zn - zf);
    simd::float4x4 m{};
    m.columns[0] = simd::make_float4(xs, 0.0f, 0.0f, 0.0f);
    m.columns[1] = simd::make_float4(0.0f, ys, 0.0f, 0.0f);
    m.columns[2] = simd::make_float4(0.0f, 0.0f, zs, -1.0f);
    m.columns[3] = simd::make_float4(0.0f, 0.0f, zn * zs, 0.0f);
    return m;
}

struct InstanceDraw {
    uint32_t     species_idx, enable_shape_dna, enable_psd, enable_skinning;
    float        world_x, viz_mode, shadow_radius;
    uint32_t     use_chick_base;
    simd::float4 pose0, pose1, pose2;
};

struct RenderCtx {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    id<MTLComputePipelineState> cps;
    id<MTLRenderPipelineState> bg_pso, mesh_pso, shell_pso;
    id<MTLDepthStencilState> dss, dss_ro;
    id<MTLBuffer> in_v, w_buf, s_idl, s_atk, idx_buf, chick_v, chick_idx;
    uint32_t num_verts, num_indices, chick_verts, chick_indices;
    const std::vector<SpeciesSceneSpec>* specs;
};

static std::vector<uint8_t> render_buffer(
    const RenderCtx& rc, uint32_t w, uint32_t h,
    const std::vector<InstanceDraw>& draws,
    simd::float3 cam_pos, simd::float3 cam_target, float fov_deg, float exposure, float ground_y
) {
    if (draws.empty() || !rc.specs || rc.specs->empty()) return {};
    for (const auto& dr : draws) {
        if (dr.species_idx >= rc.specs->size()) {
            std::cerr << "species_idx out of bounds: " << dr.species_idx << "\n";
            return {};
        }
    }

    std::vector<id<MTLBuffer>> def_bufs;
    def_bufs.reserve(draws.size());
    for (size_t i = 0; i < draws.size(); ++i) {
        uint32_t nv = draws[i].use_chick_base ? rc.chick_verts : rc.num_verts;
        def_bufs.push_back([rc.dev newBufferWithLength:(size_t)nv * sizeof(DeformedVertGPU)
                                               options:MTLResourceStorageModePrivate]);
    }
    auto mkTex = [&](MTLPixelFormat fmt, bool msaa, MTLStorageMode sm) {
        MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:NO];
        if (msaa) { d.textureType = MTLTextureType2DMultisample; d.sampleCount = 4; }
        d.usage = MTLTextureUsageRenderTarget;
        d.storageMode = sm;
        return [rc.dev newTextureWithDescriptor:d];
    };
    id<MTLTexture> msaa_tex = mkTex(MTLPixelFormatRGBA8Unorm, true, MTLStorageModePrivate);
    id<MTLTexture> res_tex  = mkTex(MTLPixelFormatRGBA8Unorm, false, MTLStorageModeShared);
    id<MTLTexture> dep_tex  = mkTex(MTLPixelFormatDepth32Float, true, MTLStorageModePrivate);

    id<MTLCommandBuffer> cb = [rc.q commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:rc.cps];
    for (size_t i = 0; i < draws.size(); ++i) {
        const auto& dr = draws[i];
        const auto& sp = (*rc.specs)[dr.species_idx];
        uint32_t nv = dr.use_chick_base ? rc.chick_verts : rc.num_verts;
        NeuralEvalUniformsGPU eu{};
        eu.num_verts = nv;
        eu.enable_shape_dna = dr.use_chick_base ? 0u : dr.enable_shape_dna;
        eu.enable_psd = dr.use_chick_base ? 0u : dr.enable_psd;
        eu.enable_skinning = dr.use_chick_base ? 0u : dr.enable_skinning;
        eu.dna0 = sp.dna0; eu.dna1 = sp.dna1; eu.dna2 = sp.dna2;
        eu.pose0 = dr.pose0; eu.pose1 = dr.pose1;
        eu.pose2 = simd::make_float4(dr.pose2.x, dr.pose2.y, dr.pose2.z, dr.world_x);
        eu.psd_gains = sp.psd_gains;
        [ce setBytes:&eu length:sizeof(eu) atIndex:0];
        [ce setBuffer:(dr.use_chick_base ? rc.chick_v : rc.in_v) offset:0 atIndex:1];
        [ce setBuffer:rc.w_buf offset:0 atIndex:2];
        [ce setBuffer:(dr.enable_skinning ? rc.s_atk : rc.s_idl) offset:0 atIndex:3];
        [ce setBuffer:def_bufs[i] offset:0 atIndex:4];
        MTLSize tg = MTLSizeMake(128, 1, 1);
        MTLSize grid = MTLSizeMake(((nv + 127u) / 128u) * 128u, 1, 1);
        [ce dispatchThreads:grid threadsPerThreadgroup:tg];
    }
    [ce endEncoding];

    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = msaa_tex;
    rp.colorAttachments[0].resolveTexture = res_tex;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.18, 0.17, 0.16, 1.0);
    rp.depthAttachment.texture = dep_tex;
    rp.depthAttachment.loadAction = MTLLoadActionClear;
    rp.depthAttachment.storeAction = MTLStoreActionDontCare;
    rp.depthAttachment.clearDepth = 1.0;

    simd::float4x4 vp = simd_mul(
        make_perspective(fov_deg * 3.14159265f / 180.0f, (float)w / (float)h, 0.04f, 40.0f),
        make_look_at(cam_pos, cam_target, simd::make_float3(0.0f, 1.0f, 0.0f))
    );
    simd::float4x4 ivp = simd_inverse(vp);
    simd::float4 sh[4] = {
        simd::make_float4(0,0,0,0), simd::make_float4(0,0,0,0),
        simd::make_float4(0,0,0,0), simd::make_float4(0,0,0,0)
    };
    for (size_t i = 0; i < draws.size() && i < 4u; ++i) {
        sh[i] = simd::make_float4(draws[i].world_x, 0.0f, 0.05f, draws[i].shadow_radius);
    }

    id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
    [re setRenderPipelineState:rc.bg_pso];
    RenderUniformsGPU bg_u{};
    bg_u.view_proj = vp; bg_u.inv_view_proj = ivp;
    bg_u.cam_pos_exp = simd::make_float4(cam_pos.x, cam_pos.y, cam_pos.z, exposure);
    bg_u.viz_params = simd::make_float4(0.0f, ground_y, 0.0f, 0.0f);
    bg_u.shadow0 = sh[0]; bg_u.shadow1 = sh[1]; bg_u.shadow2 = sh[2]; bg_u.shadow3 = sh[3];
    [re setVertexBytes:&bg_u length:sizeof(bg_u) atIndex:0];
    [re setVertexBuffer:def_bufs[0] offset:0 atIndex:1];
    [re setFragmentBytes:&bg_u length:sizeof(bg_u) atIndex:0];
    [re setFragmentBuffer:def_bufs[0] offset:0 atIndex:1];
    [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

    [re setRenderPipelineState:rc.mesh_pso];
    [re setDepthStencilState:rc.dss];
    [re setCullMode:MTLCullModeNone];
    for (size_t i = 0; i < draws.size(); ++i) {
        const auto& dr = draws[i];
        const auto& sp = (*rc.specs)[dr.species_idx];
        RenderUniformsGPU ru = bg_u;
        ru.light_dir_sun  = simd::make_float4(0.62f, 0.74f, 0.44f, 1.95f);
        ru.fill_dir_amb   = simd::make_float4(-0.62f, 0.36f, 0.54f, 0.56f);
        ru.mat_tint_scale = sp.mat_tint_scale;
        ru.optics_params  = sp.optics_params;
        ru.viz_params     = simd::make_float4(dr.viz_mode, ground_y, dr.world_x, 0.5f);
        [re setVertexBytes:&ru length:sizeof(ru) atIndex:0];
        [re setVertexBuffer:def_bufs[i] offset:0 atIndex:1];
        [re setFragmentBytes:&ru length:sizeof(ru) atIndex:0];
        [re setFragmentBuffer:def_bufs[i] offset:0 atIndex:1];
        [re drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                       indexCount:(dr.use_chick_base ? rc.chick_indices : rc.num_indices)
                        indexType:MTLIndexTypeUInt32
                      indexBuffer:(dr.use_chick_base ? rc.chick_idx : rc.idx_buf)
                indexBufferOffset:0];
        if (dr.use_chick_base) {
            [re setRenderPipelineState:rc.shell_pso];
            [re setDepthStencilState:rc.dss_ro];
            [re drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                           indexCount:rc.chick_indices
                            indexType:MTLIndexTypeUInt32
                          indexBuffer:rc.chick_idx
                    indexBufferOffset:0
                        instanceCount:20];
            [re setRenderPipelineState:rc.mesh_pso];
            [re setDepthStencilState:rc.dss];
        }
    }
    [re endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    std::vector<uint8_t> rgba((size_t)w * h * 4u);
    [res_tex getBytes:rgba.data() bytesPerRow:w * 4u fromRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0];
    return rgba;
}

static void blit_rgba(
    std::vector<uint8_t>& dst, uint32_t dw, uint32_t dh,
    const std::vector<uint8_t>& src, uint32_t sw, uint32_t sh,
    uint32_t ox, uint32_t oy, bool border
) {
    if (src.size() < (size_t)sw * sh * 4u || dst.size() < (size_t)dw * dh * 4u) return;
    for (uint32_t y = 0; y < sh && oy + y < dh; ++y) {
        for (uint32_t x = 0; x < sw && ox + x < dw; ++x) {
            bool is_b = border && (x < 2u || y < 2u || x + 2u >= sw || y + 2u >= sh);
            size_t di = ((size_t)(oy + y) * dw + (ox + x)) * 4u;
            size_t si = ((size_t)y * sw + x) * 4u;
            if (is_b) {
                dst[di + 0] = 220; dst[di + 1] = 215; dst[di + 2] = 205; dst[di + 3] = 255;
            } else {
                std::memcpy(&dst[di], &src[si], 4u);
            }
        }
    }
}

int main(int argc, const char** argv) {
@autoreleasepool {
    std::string neuralLibPath, renderLibPath, scenePath, outDir, metricsPath;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need_val = [&](std::string& dst) -> bool {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for option: " << a << "\n";
                return false;
            }
            dst = argv[++i];
            return true;
        };
        if (a == "--neural-lib") { if (!need_val(neuralLibPath)) return 2; }
        else if (a == "--render-lib") { if (!need_val(renderLibPath)) return 2; }
        else if (a == "--scene") { if (!need_val(scenePath)) return 2; }
        else if (a == "--out") { if (!need_val(outDir)) return 2; }
        else if (a == "--metrics") { if (!need_val(metricsPath)) return 2; }
        else {
            std::cerr << "Unknown CLI argument: " << a << "\n";
            return 2;
        }
    }
    if (neuralLibPath.empty() || renderLibPath.empty() || scenePath.empty() || outDir.empty()) {
        std::cerr << "Usage: faunaform_metal_host --neural-lib <m> --render-lib <m> --scene <bin> --out <dir> [--metrics <json>]\n";
        return 2;
    }
    fs::create_directories(outDir);

    LoadedFaunaScene sc;
    if (!load_fauna_scene_bin(scenePath, sc)) return 3;
    const SceneHeader& hdr = sc.hdr;

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) return 1;
    NSError* err = nil;
    id<MTLLibrary> nLib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:neuralLibPath.c_str()]] error:&err];
    id<MTLLibrary> rLib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:renderLibPath.c_str()]] error:&err];
    if (!nLib || !rLib) return 4;

    id<MTLComputePipelineState> cps = [dev newComputePipelineStateWithFunction:[nLib newFunctionWithName:@"cs_faunaform_neural_eval"] error:&err];
    auto mkR = [&](NSString* vs, NSString* fs, bool alpha_blend) {
        MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [rLib newFunctionWithName:vs];
        d.fragmentFunction = [rLib newFunctionWithName:fs];
        d.rasterSampleCount = 4;
        d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        if (alpha_blend) {
            d.colorAttachments[0].blendingEnabled = YES;
            d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
            d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
            d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        }
        d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        return [dev newRenderPipelineStateWithDescriptor:d error:&err];
    };
    id<MTLRenderPipelineState> bg_pso    = mkR(@"vs_studio_bg", @"fs_studio_bg", false);
    id<MTLRenderPipelineState> mesh_pso  = mkR(@"vs_fauna_mesh", @"fs_fauna_slang", false);
    id<MTLRenderPipelineState> shell_pso = mkR(@"vs_down_shell", @"fs_down_shell", true);
    if (!cps || !bg_pso || !mesh_pso || !shell_pso) return 5;

    MTLDepthStencilDescriptor* dd = [MTLDepthStencilDescriptor new];
    dd.depthCompareFunction = MTLCompareFunctionLessEqual;
    dd.depthWriteEnabled = YES;
    id<MTLDepthStencilState> dss = [dev newDepthStencilStateWithDescriptor:dd];
    dd.depthWriteEnabled = NO;
    id<MTLDepthStencilState> dss_ro = [dev newDepthStencilStateWithDescriptor:dd];

    id<MTLBuffer> in_v  = [dev newBufferWithBytes:sc.verts.data() length:sc.verts.size() * sizeof(CanonicalVertGPU) options:MTLResourceStorageModeShared];
    id<MTLBuffer> idx_b = [dev newBufferWithBytes:sc.indices.data() length:sc.indices.size() * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> w_b   = [dev newBufferWithBytes:sc.weights.data() length:sc.weights.size() * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> s_idl = [dev newBufferWithBytes:sc.skin_idle.data() length:sc.skin_idle.size() * sizeof(simd::float4x4) options:MTLResourceStorageModeShared];
    id<MTLBuffer> s_atk = [dev newBufferWithBytes:sc.skin_atk.data() length:sc.skin_atk.size() * sizeof(simd::float4x4) options:MTLResourceStorageModeShared];
    id<MTLBuffer> ch_v  = [dev newBufferWithBytes:sc.chick_verts.data() length:sc.chick_verts.size() * sizeof(CanonicalVertGPU) options:MTLResourceStorageModeShared];
    id<MTLBuffer> ch_i  = [dev newBufferWithBytes:sc.chick_indices.data() length:sc.chick_indices.size() * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_out = [dev newBufferWithLength:sc.verts.size() * sizeof(DeformedVertGPU) options:MTLResourceStorageModePrivate];
    id<MTLCommandQueue> q = [dev newCommandQueue];

    NeuralEvalUniformsGPU bu{};
    bu.num_verts = hdr.num_verts; bu.enable_shape_dna = 1u; bu.enable_psd = 1u; bu.enable_skinning = 1u;
    bu.dna0 = sc.specs[0].dna0; bu.dna1 = sc.specs[0].dna1; bu.dna2 = sc.specs[0].dna2;
    bu.pose0 = simd::make_float4(0.96f, 0.96f, 0.92f, 0.78f);
    bu.pose1 = simd::make_float4(0.85f, 0.90f, 0.88f, 0.92f);
    bu.pose2 = simd::make_float4(0.85f, 1.00f, 1.00f, 0.00f);
    bu.psd_gains = sc.specs[0].psd_gains;
    auto run_bench = [&](int iters) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:cps];
        [ce setBytes:&bu length:sizeof(bu) atIndex:0];
        [ce setBuffer:in_v offset:0 atIndex:1];
        [ce setBuffer:w_b offset:0 atIndex:2];
        [ce setBuffer:s_atk offset:0 atIndex:3];
        [ce setBuffer:b_out offset:0 atIndex:4];
        MTLSize tg = MTLSizeMake(128, 1, 1);
        MTLSize grid = MTLSizeMake(((hdr.num_verts + 127u) / 128u) * 128u, 1, 1);
        for (int k = 0; k < iters; ++k) [ce dispatchThreads:grid threadsPerThreadgroup:tg];
        [ce endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0 / (double)iters;
    };
    (void)run_bench(10);
    double gpu_ms = run_bench(200);
    std::cout << "GPU Neural Eval (" << dev.name.UTF8String << ", " << hdr.num_verts
              << " verts): " << std::fixed << std::setprecision(4) << gpu_ms << " ms\n";

    RenderCtx rc{dev, q, cps, bg_pso, mesh_pso, shell_pso, dss, dss_ro, in_v, w_b, s_idl, s_atk, idx_b, ch_v, ch_i, hdr.num_verts, hdr.num_indices, hdr.chick_verts, hdr.chick_indices, &sc.specs};
    simd::float4 pi0 = simd::make_float4(0.05f, 0.05f, 0.0f, 0.05f);
    simd::float4 pi1 = simd::make_float4(0.05f, 0.0f, 0.05f, 0.05f);
    simd::float4 pi2 = simd::make_float4(0.0f, 0.0f, 0.25f, 0.0f);
    simd::float4 pa0 = simd::make_float4(0.96f, 0.96f, 0.92f, 0.78f);
    simd::float4 pa1 = simd::make_float4(0.85f, 0.90f, 0.88f, 0.92f);
    simd::float4 pa2 = simd::make_float4(0.85f, 1.00f, 1.15f, 0.0f);

    auto s1 = render_buffer(rc, kShotW, kShotH,
        {
            {2u, 0u, 0u, 0u, -1.14f, 0.0f, 0.14f, 1u, pi0, pi1, pi2},
            {3u, 1u, 1u, 0u, -0.54f, 0.0f, 0.26f, 0u, pi0, pi1, pi2},
            {1u, 1u, 1u, 0u,  0.22f, 0.0f, 0.36f, 0u, pi0, pi1, pi2},
            {0u, 1u, 1u, 0u,  1.06f, 0.0f, 0.42f, 0u, pi0, pi1, pi2},
        },
        simd::make_float3(2.55f, 1.02f, 3.15f), simd::make_float3(0.02f, 0.62f, 0.02f), 36.0f, 1.24f, 0.0f);
    draw_label_badge(s1, kShotW, kShotH, 24u, 22u, "AVIAN 2-BASE GROWTH: CHICK 3D - JUVENILE - HEN - ROOSTER", 2u);
    save_rgba_png((fs::path(outDir) / "faunaform_01_trio_dna_zero_png.png").string(), s1.data(), kShotW, kShotH);

    auto s2 = render_buffer(rc, kShotW, kShotH,
        {
            {0u, 1u, 0u, 1u, -0.86f, 0.0f, 0.40f, 0u, pa0, pa1, pa2},
            {0u, 1u, 1u, 1u,  0.86f, 1.0f, 0.40f, 0u, pa0, pa1, pa2},
        },
        simd::make_float3(0.32f, 1.18f, 3.85f), simd::make_float3(0.0f, 0.86f, 0.02f), 38.0f, 1.20f, 0.0f);
    auto s2_inset = render_buffer(rc, 256u, 192u,
        {{0u, 1u, 1u, 1u, 0.0f, 2.0f, 0.0f, 0u, pa0, pa1, pa2}},
        simd::make_float3(0.20f, 1.12f, 2.35f), simd::make_float3(0.0f, 0.88f, 0.02f), 38.0f, 1.10f, -10.0f);
    blit_rgba(s2, kShotW, kShotH, s2_inset, 256u, 192u, kShotW - 280u, kShotH - 216u, true);
    draw_label_badge(s2, kShotW, kShotH, 24u, 22u, "LBS PURE: ATTACK JUMP-FLAP", 2u);
    draw_label_badge(s2, kShotW, kShotH, kShotW / 2u + 24u, 22u, "LBS + PSD-MLP: VOLUME + MUSCLE + JIGGLE", 2u);
    draw_label_badge(s2, kShotW, kShotH, kShotW - 280u, kShotH - 248u, "DELTA MAP: R-MUSCLE G-JIG B-PILO", 1u);
    save_rgba_png((fs::path(outDir) / "faunaform_02_attack_psd_compare.png").string(), s2.data(), kShotW, kShotH);

    auto s3 = render_buffer(rc, kShotW, kShotH,
        {{0u, 1u, 1u, 0u, 0.0f, 0.0f, 0.44f, 0u, pi0, pi1, pi2}},
        simd::make_float3(2.12f, 0.96f, 1.56f), simd::make_float3(0.0f, 0.78f, 0.02f), 38.0f, 1.26f, 0.0f);
    draw_label_badge(s3, kShotW, kShotH, 24u, 22u, "ROOSTER HERO: PURE SLANG + MAT.PIPE - ZERO PNG", 2u);
    save_rgba_png((fs::path(outDir) / "faunaform_03_rooster_slang_closeup.png").string(), s3.data(), kShotW, kShotH);

    auto s4_chk = render_buffer(rc, kShotW / 2u, kShotH,
        {{2u, 0u, 0u, 0u, 0.0f, 0.0f, 0.14f, 1u, pi0, pi1, pi2}},
        simd::make_float3(0.42f, 0.21f, 0.36f), simd::make_float3(0.0f, 0.14f, 0.01f), 38.0f, 1.22f, 0.0f);
    auto s4_hen = render_buffer(rc, kShotW / 2u, kShotH,
        {{1u, 1u, 1u, 0u, 0.0f, 0.0f, 0.38f, 0u, pi0, pi1, pi2}},
        simd::make_float3(1.82f, 0.80f, 1.48f), simd::make_float3(0.0f, 0.64f, 0.02f), 40.0f, 1.26f, 0.0f);
    std::vector<uint8_t> s4((size_t)kShotW * kShotH * 4u, 255u);
    blit_rgba(s4, kShotW, kShotH, s4_chk, kShotW / 2u, kShotH, 0u, 0u, false);
    blit_rgba(s4, kShotW, kShotH, s4_hen, kShotW / 2u, kShotH, kShotW / 2u, 0u, false);
    draw_label_badge(s4, kShotW, kShotH, 24u, 22u, "CHICK 3D BASE: ZERO COMB - PURE SLANG", 2u);
    draw_label_badge(s4, kShotW, kShotH, kShotW / 2u + 24u, 22u, "ADULT HEN: SHAPEDNA-MLP + PURE SLANG", 2u);
    save_rgba_png((fs::path(outDir) / "faunaform_04_hen_chick_closeup.png").string(), s4.data(), kShotW, kShotH);

    if (!metricsPath.empty()) {
        std::ofstream mf(metricsPath);
        mf << "{\n"
           << "  \"gpu_device\": \"" << dev.name.UTF8String << "\",\n"
           << "  \"num_verts\": " << hdr.num_verts << ",\n"
           << "  \"gpu_neural_eval_ms\": " << std::fixed << std::setprecision(4) << gpu_ms << ",\n"
           << "  \"target_ms\": 0.30\n"
           << "}\n";
    }
    return 0;
}
}
