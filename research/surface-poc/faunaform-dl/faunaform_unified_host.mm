// =============================================================================
// FaunaForm-DL + Plumb Neural Groom v3 — Unified Metal GPU Host (M4 Pro)
// Combines ShapeDNA-MLP + PSD-Correctives-MLP + 48-Bone LBS + Neural Groom v3
// (GroomField-SIREN, Neuroll/Quaffure Dynamics 0-clipping, GroomLight Residual,
// Mode 1 Imbricated Tracts, Chick 20-Shells with 1.0mm Eye Exclusion).
// Compiles cleanly with: clang++ -std=c++23 -ObjC++ -O2 -Wall -Wextra
// License: MIT / Apache-2.0.
// =============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../arena/arena_image.hpp"
#include "faunaform_unified_io.hpp"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct UnifiedCtx {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    id<MTLComputePipelineState> cps_fauna, cps_groom;
    id<MTLRenderPipelineState> bg_pso, mesh_pso, shell_pso, tract_pso;
    id<MTLDepthStencilState> dss, dss_ro;
    id<MTLBuffer> in_v, w_buf, s_idl, s_atk, idx_buf, chick_v, chick_idx, gw_buf, anchor_buf;
    uint32_t num_verts, num_indices, chick_verts, chick_indices, num_tracts, shell_count;
    simd::float4 eye_left, eye_right, shell_params, tract_gains;
    const std::vector<SpeciesSceneSpec>* specs;
};

static UnifiedGroomUniformsGPU make_ug_uniforms(
    const UnifiedCtx& rc, const UnifiedDraw& dr, const SpeciesSceneSpec& sp,
    simd::float4x4 vp, simd::float3 cam_pos, float exposure
) {
    UnifiedGroomUniformsGPU ug{};
    ug.view_proj     = vp;
    ug.cam_pos_exp   = simd::make_float4(cam_pos.x, cam_pos.y, cam_pos.z, exposure);
    ug.light_dir_sun = simd::make_float4(0.62f, 0.74f, 0.44f, 1.95f);
    ug.fill_dir_amb  = simd::make_float4(-0.62f, 0.36f, 0.54f, 0.56f);
    ug.wind_time     = dr.wind_time;
    ug.bone_vel_rot  = dr.bone_vel_rot;
    ug.eye_left      = rc.eye_left;
    ug.eye_right     = rc.eye_right;
    ug.shell_ctrl    = simd::make_float4(rc.shell_params.x, dr.world_x, sp.dna0.x, sp.optics_params.w);
    ug.neural_gains  = simd::make_float4(rc.tract_gains.x, rc.tract_gains.y, rc.tract_gains.z, dr.tract_scale);
    ug.counts        = simd::make_uint4(rc.num_tracts, dr.use_chick_base ? rc.chick_verts : rc.num_verts, rc.shell_count, dr.groom_flags);
    return ug;
}

static void encode_compute_pair(
    id<MTLComputeCommandEncoder> ce, const UnifiedCtx& rc, const UnifiedDraw& dr,
    const SpeciesSceneSpec& sp, const UnifiedGroomUniformsGPU& ug, id<MTLBuffer> def_b, id<MTLBuffer> tr_b
) {
    uint32_t nv = dr.use_chick_base ? rc.chick_verts : rc.num_verts;
    NeuralEvalUniformsGPU eu{
        nv, dr.use_chick_base ? 0u : dr.enable_shape_dna, dr.use_chick_base ? 0u : dr.enable_psd,
        dr.use_chick_base ? 0u : dr.enable_skinning, sp.dna0, sp.dna1, sp.dna2, dr.pose0, dr.pose1,
        simd::make_float4(dr.pose2.x, dr.pose2.y, dr.pose2.z, dr.world_x), sp.psd_gains
    };
    [ce setComputePipelineState:rc.cps_fauna];
    [ce setBytes:&eu length:sizeof(eu) atIndex:0];
    [ce setBuffer:(dr.use_chick_base ? rc.chick_v : rc.in_v) offset:0 atIndex:1];
    [ce setBuffer:rc.w_buf offset:0 atIndex:2];
    [ce setBuffer:(dr.enable_skinning ? rc.s_atk : rc.s_idl) offset:0 atIndex:3];
    [ce setBuffer:def_b offset:0 atIndex:4];
    [ce dispatchThreads:MTLSizeMake(((nv + 127u) / 128u) * 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    if (!dr.use_chick_base && dr.tract_scale > 0.01f) {
        [ce setComputePipelineState:rc.cps_groom];
        [ce setBytes:&ug length:sizeof(ug) atIndex:0];
        [ce setBuffer:def_b offset:0 atIndex:1]; [ce setBuffer:rc.gw_buf offset:0 atIndex:2];
        [ce setBuffer:rc.anchor_buf offset:0 atIndex:3]; [ce setBuffer:tr_b offset:0 atIndex:4];
        [ce setBuffer:tr_b offset:0 atIndex:5];
        [ce dispatchThreads:MTLSizeMake(((rc.num_tracts + 63u) / 64u) * 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
}

static void encode_groom_draw(
    id<MTLRenderCommandEncoder> re, const UnifiedCtx& rc, const UnifiedDraw& dr,
    const UnifiedGroomUniformsGPU& ug, id<MTLBuffer> def_b, id<MTLBuffer> tr_b
) {
    [re setRenderPipelineState:(dr.use_chick_base ? rc.shell_pso : rc.tract_pso)];
    [re setDepthStencilState:rc.dss_ro];
    [re setVertexBytes:&ug length:sizeof(ug) atIndex:0];
    [re setVertexBuffer:def_b offset:0 atIndex:1]; [re setVertexBuffer:rc.gw_buf offset:0 atIndex:2];
    [re setVertexBuffer:rc.anchor_buf offset:0 atIndex:3]; [re setVertexBuffer:tr_b offset:0 atIndex:4];
    [re setFragmentBytes:&ug length:sizeof(ug) atIndex:0];
    [re setFragmentBuffer:def_b offset:0 atIndex:1]; [re setFragmentBuffer:rc.gw_buf offset:0 atIndex:2];
    [re setFragmentBuffer:rc.anchor_buf offset:0 atIndex:3]; [re setFragmentBuffer:tr_b offset:0 atIndex:4];
    if (dr.use_chick_base) {
        [re drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:rc.chick_indices
                        indexType:MTLIndexTypeUInt32 indexBuffer:rc.chick_idx indexBufferOffset:0 instanceCount:rc.shell_count];
    } else {
        [re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:12 instanceCount:rc.num_tracts];
    }
}

static id<MTLTexture> make_rt_tex(id<MTLDevice> dev, MTLPixelFormat fmt, uint32_t w, uint32_t h, bool msaa, MTLStorageMode sm) {
    MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:NO];
    if (msaa) { d.textureType = MTLTextureType2DMultisample; d.sampleCount = 4; }
    d.usage = MTLTextureUsageRenderTarget; d.storageMode = sm;
    return [dev newTextureWithDescriptor:d];
}

static std::vector<uint8_t> render_unified(
    const UnifiedCtx& rc, uint32_t w, uint32_t h, const std::vector<UnifiedDraw>& draws,
    simd::float3 cam_pos, simd::float3 cam_target, float fov_deg, float exposure, float ground_y
) {
    if (draws.empty() || !rc.specs || rc.specs->empty()) return {};
    std::vector<id<MTLBuffer>> def_bufs, tr_bufs;
    std::vector<UnifiedGroomUniformsGPU> ugs;
    simd::float4x4 vp = simd_mul(ug_perspective(fov_deg * 3.14159265f / 180.0f, (float)w / (float)h, 0.04f, 40.0f),
                                 ug_look_at(cam_pos, cam_target, simd::make_float3(0.0f, 1.0f, 0.0f)));
    for (const auto& dr : draws) {
        uint32_t nv = dr.use_chick_base ? rc.chick_verts : rc.num_verts;
        def_bufs.push_back([rc.dev newBufferWithLength:(size_t)nv * sizeof(DeformedVertGPU) options:MTLResourceStorageModePrivate]);
        tr_bufs.push_back([rc.dev newBufferWithLength:(size_t)rc.num_tracts * sizeof(UnifiedTractOutGPU) options:MTLResourceStorageModePrivate]);
        ugs.push_back(make_ug_uniforms(rc, dr, (*rc.specs)[dr.species_idx], vp, cam_pos, exposure));
    }
    id<MTLTexture> msaa_t = make_rt_tex(rc.dev, MTLPixelFormatRGBA8Unorm, w, h, true, MTLStorageModePrivate);
    id<MTLTexture> res_t  = make_rt_tex(rc.dev, MTLPixelFormatRGBA8Unorm, w, h, false, MTLStorageModeShared);
    id<MTLTexture> dep_t  = make_rt_tex(rc.dev, MTLPixelFormatDepth32Float, w, h, true, MTLStorageModePrivate);

    id<MTLCommandBuffer> cb = [rc.q commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    for (size_t i = 0; i < draws.size(); ++i) encode_compute_pair(ce, rc, draws[i], (*rc.specs)[draws[i].species_idx], ugs[i], def_bufs[i], tr_bufs[i]);
    [ce endEncoding];

    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = msaa_t; rp.colorAttachments[0].resolveTexture = res_t;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear; rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.18, 0.17, 0.16, 1.0);
    rp.depthAttachment.texture = dep_t; rp.depthAttachment.loadAction = MTLLoadActionClear;
    rp.depthAttachment.storeAction = MTLStoreActionDontCare; rp.depthAttachment.clearDepth = 1.0;

    simd::float4 sh[4] = {};
    for (size_t i = 0; i < draws.size() && i < 4u; ++i) sh[i] = simd::make_float4(draws[i].world_x, 0.0f, 0.05f, draws[i].shadow_radius);
    RenderUniformsGPU bg_u{};
    bg_u.view_proj = vp; bg_u.inv_view_proj = simd_inverse(vp);
    bg_u.cam_pos_exp = simd::make_float4(cam_pos.x, cam_pos.y, cam_pos.z, exposure);
    bg_u.viz_params = simd::make_float4(0.0f, ground_y, 0.0f, 0.0f);
    bg_u.shadow0 = sh[0]; bg_u.shadow1 = sh[1]; bg_u.shadow2 = sh[2]; bg_u.shadow3 = sh[3];

    id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
    [re setRenderPipelineState:rc.bg_pso];
    [re setVertexBytes:&bg_u length:sizeof(bg_u) atIndex:0]; [re setVertexBuffer:def_bufs[0] offset:0 atIndex:1];
    [re setFragmentBytes:&bg_u length:sizeof(bg_u) atIndex:0]; [re setFragmentBuffer:def_bufs[0] offset:0 atIndex:1];
    [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

    [re setCullMode:MTLCullModeNone];
    for (size_t i = 0; i < draws.size(); ++i) {
        const auto& dr = draws[i];
        const auto& sp = (*rc.specs)[dr.species_idx];
        RenderUniformsGPU ru = bg_u;
        ru.light_dir_sun = simd::make_float4(0.62f, 0.74f, 0.44f, 1.95f);
        ru.fill_dir_amb  = simd::make_float4(-0.62f, 0.36f, 0.54f, 0.56f);
        ru.mat_tint_scale = sp.mat_tint_scale; ru.optics_params = sp.optics_params;
        ru.viz_params = simd::make_float4(dr.viz_mode, ground_y, dr.world_x, 0.5f);
        [re setRenderPipelineState:rc.mesh_pso]; [re setDepthStencilState:rc.dss];
        [re setVertexBytes:&ru length:sizeof(ru) atIndex:0]; [re setVertexBuffer:def_bufs[i] offset:0 atIndex:1];
        [re setFragmentBytes:&ru length:sizeof(ru) atIndex:0]; [re setFragmentBuffer:def_bufs[i] offset:0 atIndex:1];
        [re drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:(dr.use_chick_base ? rc.chick_indices : rc.num_indices)
                        indexType:MTLIndexTypeUInt32 indexBuffer:(dr.use_chick_base ? rc.chick_idx : rc.idx_buf) indexBufferOffset:0];
        if (dr.use_chick_base || (dr.tract_scale > 0.01f && dr.viz_mode < 1.5f)) encode_groom_draw(re, rc, dr, ugs[i], def_bufs[i], tr_bufs[i]);
    }
    [re endEncoding]; [cb commit]; [cb waitUntilCompleted];
    std::vector<uint8_t> rgba((size_t)w * h * 4u);
    [res_t getBytes:rgba.data() bytesPerRow:w * 4u fromRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0];
    return rgba;
}

static double bench_1080p_pass(
    const UnifiedCtx& rc, const UnifiedDraw& dr, simd::float3 cam_pos, simd::float3 cam_tgt, bool include_base, int iters
) {
    const uint32_t bw = 1920u, bh = 1080u;
    const auto& sp = (*rc.specs)[dr.species_idx];
    uint32_t nv = dr.use_chick_base ? rc.chick_verts : rc.num_verts;
    id<MTLBuffer> def_b = [rc.dev newBufferWithLength:(size_t)nv * sizeof(DeformedVertGPU) options:MTLResourceStorageModePrivate];
    id<MTLBuffer> tr_b  = [rc.dev newBufferWithLength:(size_t)rc.num_tracts * sizeof(UnifiedTractOutGPU) options:MTLResourceStorageModePrivate];
    id<MTLTexture> msaa_t = make_rt_tex(rc.dev, MTLPixelFormatRGBA8Unorm, bw, bh, true, MTLStorageModePrivate);
    id<MTLTexture> res_t  = make_rt_tex(rc.dev, MTLPixelFormatRGBA8Unorm, bw, bh, false, MTLStorageModePrivate);
    id<MTLTexture> dep_t  = make_rt_tex(rc.dev, MTLPixelFormatDepth32Float, bw, bh, true, MTLStorageModePrivate);

    simd::float4x4 vp = simd_mul(ug_perspective(38.0f * 3.14159265f / 180.0f, (float)bw / (float)bh, 0.04f, 40.0f),
                                 ug_look_at(cam_pos, cam_tgt, simd::make_float3(0.0f, 1.0f, 0.0f)));
    UnifiedGroomUniformsGPU ug = make_ug_uniforms(rc, dr, sp, vp, cam_pos, 1.24f);
    RenderUniformsGPU ru{};
    ru.view_proj = vp; ru.inv_view_proj = simd_inverse(vp);
    ru.cam_pos_exp = ug.cam_pos_exp; ru.light_dir_sun = ug.light_dir_sun; ru.fill_dir_amb = ug.fill_dir_amb;
    ru.mat_tint_scale = sp.mat_tint_scale; ru.optics_params = sp.optics_params; ru.viz_params = simd::make_float4(0, 0, 0, 0.5f);

    std::vector<double> samples;
    for (int k = 0; k < iters; ++k) {
        id<MTLCommandBuffer> cb = [rc.q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        encode_compute_pair(ce, rc, dr, sp, ug, def_b, tr_b);
        [ce endEncoding];
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = msaa_t; rp.colorAttachments[0].resolveTexture = res_t;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear; rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
        rp.depthAttachment.texture = dep_t; rp.depthAttachment.loadAction = MTLLoadActionClear; rp.depthAttachment.storeAction = MTLStoreActionDontCare;
        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
        [re setCullMode:MTLCullModeNone];
        if (include_base) {
            [re setRenderPipelineState:rc.mesh_pso]; [re setDepthStencilState:rc.dss];
            [re setVertexBytes:&ru length:sizeof(ru) atIndex:0]; [re setVertexBuffer:def_b offset:0 atIndex:1];
            [re setFragmentBytes:&ru length:sizeof(ru) atIndex:0]; [re setFragmentBuffer:def_b offset:0 atIndex:1];
            [re drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:(dr.use_chick_base ? rc.chick_indices : rc.num_indices)
                            indexType:MTLIndexTypeUInt32 indexBuffer:(dr.use_chick_base ? rc.chick_idx : rc.idx_buf) indexBufferOffset:0];
        }
        encode_groom_draw(re, rc, dr, ug, def_b, tr_b);
        [re endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (k >= 10) samples.push_back(([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0);
    }
    std::sort(samples.begin(), samples.end());
    return samples.empty() ? 0.0 : samples[samples.size() / 2u];
}

int main(int argc, const char** argv) {
@autoreleasepool {
    std::string nLibP, rLibP, uLibP, scP, grP, outDir, metP;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nv = [&](std::string& d) { if (i + 1 >= argc) return false; d = argv[++i]; return true; };
        if (a == "--neural-lib") { if (!nv(nLibP)) return 2; }
        else if (a == "--render-lib") { if (!nv(rLibP)) return 2; }
        else if (a == "--unified-lib") { if (!nv(uLibP)) return 2; }
        else if (a == "--scene") { if (!nv(scP)) return 2; }
        else if (a == "--groom") { if (!nv(grP)) return 2; }
        else if (a == "--out") { if (!nv(outDir)) return 2; }
        else if (a == "--metrics") { if (!nv(metP)) return 2; }
        else { std::cerr << "Unknown arg: " << a << "\n"; return 2; }
    }
    if (nLibP.empty() || rLibP.empty() || uLibP.empty() || scP.empty() || grP.empty() || outDir.empty()) return 2;
    fs::create_directories(outDir);

    LoadedFaunaScene sc;
    LoadedGroomUnified gr;
    if (!load_fauna_scene_bin(scP, sc) || !load_groom_unified_bin(grP, sc.hdr.num_verts, gr)) return 3;

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) return 1;
    NSError* err = nil;
    auto ldL = [&](const std::string& p) { return [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:p.c_str()]] error:&err]; };
    id<MTLLibrary> nLib = ldL(nLibP), rLib = ldL(rLibP), uLib = ldL(uLibP);
    if (!nLib || !rLib || !uLib) return 4;

    id<MTLComputePipelineState> cps_f = [dev newComputePipelineStateWithFunction:[nLib newFunctionWithName:@"cs_faunaform_neural_eval"] error:&err];
    id<MTLComputePipelineState> cps_g = [dev newComputePipelineStateWithFunction:[uLib newFunctionWithName:@"cs_unified_tract_groom"] error:&err];
    auto mkR = [&](id<MTLLibrary> lib, NSString* vs, NSString* fs, bool blend) {
        MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [lib newFunctionWithName:vs]; d.fragmentFunction = [lib newFunctionWithName:fs];
        d.rasterSampleCount = 4; d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        if (blend) {
            d.colorAttachments[0].blendingEnabled = YES;
            d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
            d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
            d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        }
        d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        return [dev newRenderPipelineStateWithDescriptor:d error:&err];
    };
    id<MTLRenderPipelineState> bg_pso = mkR(rLib, @"vs_studio_bg", @"fs_studio_bg", false);
    id<MTLRenderPipelineState> mesh_pso = mkR(rLib, @"vs_fauna_mesh", @"fs_fauna_slang", false);
    id<MTLRenderPipelineState> shell_pso = mkR(uLib, @"vs_unified_down_shell", @"fs_unified_down_shell", true);
    id<MTLRenderPipelineState> tract_pso = mkR(uLib, @"vs_unified_tract", @"fs_unified_tract", true);
    if (!cps_f || !cps_g || !bg_pso || !mesh_pso || !shell_pso || !tract_pso) return 5;

    MTLDepthStencilDescriptor* dd = [MTLDepthStencilDescriptor new];
    dd.depthCompareFunction = MTLCompareFunctionLessEqual; dd.depthWriteEnabled = YES;
    id<MTLDepthStencilState> dss = [dev newDepthStencilStateWithDescriptor:dd];
    dd.depthWriteEnabled = NO;
    id<MTLDepthStencilState> dss_ro = [dev newDepthStencilStateWithDescriptor:dd];

    auto mkB = [&](const void* ptr, size_t len) { return [dev newBufferWithBytes:ptr length:len options:MTLResourceStorageModeShared]; };
    id<MTLBuffer> in_v = mkB(sc.verts.data(), sc.verts.size() * sizeof(CanonicalVertGPU));
    id<MTLBuffer> idx_b = mkB(sc.indices.data(), sc.indices.size() * sizeof(uint32_t));
    id<MTLBuffer> w_b = mkB(sc.weights.data(), sc.weights.size() * sizeof(float));
    id<MTLBuffer> s_idl = mkB(sc.skin_idle.data(), sc.skin_idle.size() * sizeof(simd::float4x4));
    id<MTLBuffer> s_atk = mkB(sc.skin_atk.data(), sc.skin_atk.size() * sizeof(simd::float4x4));
    id<MTLBuffer> ch_v = mkB(sc.chick_verts.data(), sc.chick_verts.size() * sizeof(CanonicalVertGPU));
    id<MTLBuffer> ch_i = mkB(sc.chick_indices.data(), sc.chick_indices.size() * sizeof(uint32_t));
    id<MTLBuffer> gw_b = mkB(gr.groom_weights.data(), gr.groom_weights.size() * sizeof(float));
    id<MTLBuffer> an_b = mkB(gr.anchors.data(), gr.anchors.size() * sizeof(UnifiedTractAnchorGPU));
    id<MTLCommandQueue> q = [dev newCommandQueue];

    UnifiedCtx rc{
        dev, q, cps_f, cps_g, bg_pso, mesh_pso, shell_pso, tract_pso, dss, dss_ro,
        in_v, w_b, s_idl, s_atk, idx_b, ch_v, ch_i, gw_b, an_b,
        sc.hdr.num_verts, sc.hdr.num_indices, sc.hdr.chick_verts, sc.hdr.chick_indices,
        gr.hdr.num_tracts, gr.hdr.shell_count,
        simd::make_float4(gr.hdr.eye_left[0], gr.hdr.eye_left[1], gr.hdr.eye_left[2], gr.hdr.eye_left[3]),
        simd::make_float4(gr.hdr.eye_right[0], gr.hdr.eye_right[1], gr.hdr.eye_right[2], gr.hdr.eye_right[3]),
        simd::make_float4(gr.hdr.shell_params[0], gr.hdr.shell_params[1], gr.hdr.shell_params[2], gr.hdr.shell_params[3]),
        simd::make_float4(gr.hdr.tract_gains[0], gr.hdr.tract_gains[1], gr.hdr.tract_gains[2], gr.hdr.tract_gains[3]),
        &sc.specs
    };

    const uint32_t f_all = kGroomFlagNeuralV3 | kGroomFlagNeuralField | kGroomFlagNeuralDyn | kGroomFlagNeuralLight | kGroomFlagBuriedRoot;
    const uint32_t f_calm = kGroomFlagNeuralV3 | kGroomFlagNeuralField | kGroomFlagNeuralLight | kGroomFlagBuriedRoot;
    simd::float4 pi0 = {0.05f, 0.05f, 0.0f, 0.05f}, pi1 = {0.05f, 0.0f, 0.05f, 0.05f}, pi2 = {0.0f, 0.0f, 0.25f, 0.0f};
    simd::float4 pa0 = {0.96f, 0.96f, 0.92f, 0.78f}, pa1 = {0.85f, 0.90f, 0.88f, 0.92f}, pa2 = {0.85f, 1.00f, 1.15f, 0.0f};
    simd::float4 w_calm = {0.010f, -0.002f, -0.016f, 0.20f}, b_calm = {0.0f, 0.0f, 0.0f, 0.05f};
    simd::float4 w_gale = {0.140f, -0.024f, -0.095f, 1.35f}, b_atk  = {0.90f, -0.35f, 0.60f, 0.65f};

    UnifiedDraw b_rooster{0u, 1u, 1u, 1u, 0.0f, 0.0f, 0.42f, 1.00f, 0u, f_all, pa0, pa1, pa2, w_gale, b_atk};
    UnifiedDraw b_chick{2u, 0u, 0u, 0u, 0.0f, 0.0f, 0.14f, 0.00f, 1u, f_all, pi0, pi1, pi2, w_calm, b_calm};
    auto f3 = [](float x, float y, float z) { return simd::make_float3(x, y, z); };
    double unified_neural_plus_tracts_1080p_ms = bench_1080p_pass(rc, b_rooster, f3(2.12f, 0.96f, 1.56f), f3(0.0f, 0.78f, 0.02f), false, 50);
    double rooster_full_pbr_1080p_ms = bench_1080p_pass(rc, b_rooster, f3(2.12f, 0.96f, 1.56f), f3(0.0f, 0.78f, 0.02f), true, 50);
    double chick_20shell_1080p_ms = bench_1080p_pass(rc, b_chick, f3(0.42f, 0.21f, 0.36f), f3(0.0f, 0.14f, 0.01f), true, 50);

    id<MTLBuffer> tmp_def = [dev newBufferWithLength:sc.verts.size() * sizeof(DeformedVertGPU) options:MTLResourceStorageModePrivate];
    id<MTLBuffer> tmp_tr  = [dev newBufferWithLength:gr.anchors.size() * sizeof(UnifiedTractOutGPU) options:MTLResourceStorageModePrivate];
    auto bench_cs = [&](bool run_groom, int iters) {
        NeuralEvalUniformsGPU eu{sc.hdr.num_verts, 1u, 1u, 1u, sc.specs[0].dna0, sc.specs[0].dna1, sc.specs[0].dna2, pa0, pa1, pa2, sc.specs[0].psd_gains};
        UnifiedGroomUniformsGPU ug = make_ug_uniforms(rc, b_rooster, sc.specs[0], matrix_identity_float4x4, f3(2.12f, 0.96f, 1.56f), 1.24f);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        for (int k = 0; k < iters; ++k) {
            if (!run_groom) {
                [ce setComputePipelineState:cps_f]; [ce setBytes:&eu length:sizeof(eu) atIndex:0];
                [ce setBuffer:in_v offset:0 atIndex:1]; [ce setBuffer:w_b offset:0 atIndex:2]; [ce setBuffer:s_atk offset:0 atIndex:3]; [ce setBuffer:tmp_def offset:0 atIndex:4];
                [ce dispatchThreads:MTLSizeMake(((sc.hdr.num_verts + 127u) / 128u) * 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [ce setComputePipelineState:cps_g]; [ce setBytes:&ug length:sizeof(ug) atIndex:0];
                [ce setBuffer:tmp_def offset:0 atIndex:1]; [ce setBuffer:gw_b offset:0 atIndex:2]; [ce setBuffer:an_b offset:0 atIndex:3];
                [ce setBuffer:tmp_tr offset:0 atIndex:4]; [ce setBuffer:tmp_tr offset:0 atIndex:5];
                [ce dispatchThreads:MTLSizeMake(((gr.hdr.num_tracts + 63u) / 64u) * 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
        }
        [ce endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0 / (double)iters;
    };
    (void)bench_cs(false, 10); double fauna_cs_ms = bench_cs(false, 160);
    (void)bench_cs(true, 10);  double groom_cs_ms = bench_cs(true, 160);

    auto s1 = render_unified(rc, kShotW, kShotH, {
        {2u, 0u, 0u, 0u, -1.14f, 0.0f, 0.14f, 0.00f, 1u, f_all, pi0, pi1, pi2, w_calm, b_calm},
        {3u, 1u, 1u, 0u, -0.54f, 0.0f, 0.26f, 0.72f, 0u, f_all, pi0, pi1, pi2, w_calm, b_calm},
        {1u, 1u, 1u, 0u,  0.22f, 0.0f, 0.36f, 0.85f, 0u, f_all, pi0, pi1, pi2, w_calm, b_calm},
        {0u, 1u, 1u, 0u,  1.06f, 0.0f, 0.42f, 1.00f, 0u, f_all, pi0, pi1, pi2, w_calm, b_calm},
    }, f3(2.55f, 1.02f, 3.15f), f3(0.02f, 0.62f, 0.02f), 36.0f, 1.24f, 0.0f);
    draw_label_badge(s1, kShotW, kShotH, 24u, 22u, "UNIFIED FAUNAFORM-DL + NEURAL GROOM V3 - 4 STAGES ZERO PNG", 2u);
    save_rgba_png((fs::path(outDir) / "unified_01_4stages_groom_zero_png.png").string(), s1.data(), kShotW, kShotH);

    auto s2 = render_unified(rc, kShotW, kShotH, {
        {0u, 1u, 0u, 1u, -0.86f, 0.0f, 0.40f, 1.00f, 0u, f_calm, pa0, pa1, pa2, w_calm, b_calm},
        {0u, 1u, 1u, 1u,  0.86f, 1.0f, 0.40f, 1.00f, 0u, f_all,  pa0, pa1, pa2, w_gale, b_atk},
    }, f3(0.32f, 1.18f, 3.85f), f3(0.0f, 0.86f, 0.02f), 38.0f, 1.20f, 0.0f);
    auto s2_in = render_unified(rc, 256u, 192u, {{0u, 1u, 1u, 1u, 0.0f, 2.0f, 0.0f, 0.0f, 0u, f_all, pa0, pa1, pa2, w_gale, b_atk}},
                                f3(0.20f, 1.12f, 2.35f), f3(0.0f, 0.88f, 0.02f), 38.0f, 1.10f, -10.0f);
    ug_blit_rgba(s2, kShotW, kShotH, s2_in, 256u, 192u, kShotW - 280u, kShotH - 216u, true);
    draw_label_badge(s2, kShotW, kShotH, 24u, 22u, "LBS PURE: CALM TRACTS", 2u);
    draw_label_badge(s2, kShotW, kShotH, kShotW / 2u + 24u, 22u, "PSD + NEUROLL WIND ATTACK 0-CLIP", 2u);
    draw_label_badge(s2, kShotW, kShotH, kShotW - 280u, kShotH - 248u, "PSD DELTA: R-MUSC G-JIG B-PILO", 1u);
    save_rgba_png((fs::path(outDir) / "unified_02_attack_wind_psd_neuroll.png").string(), s2.data(), kShotW, kShotH);

    auto s3 = render_unified(rc, kShotW, kShotH, {{0u, 1u, 1u, 0u, 0.0f, 0.0f, 0.44f, 1.00f, 0u, f_all, pi0, pi1, pi2, w_calm, b_calm}},
                             f3(1.58f, 1.24f, 1.12f), f3(0.0f, 1.10f, 0.14f), 36.0f, 1.24f, 0.0f);
    draw_label_badge(s3, kShotW, kShotH, 24u, 22u, "ROOSTER MACRO: IMBRICATED HACKLES + ROOT DISSOLVE + GROOMLIGHT", 2u);
    save_rgba_png((fs::path(outDir) / "unified_03_rooster_macro_groomlight.png").string(), s3.data(), kShotW, kShotH);

    auto s4_c = render_unified(rc, kShotW / 2u, kShotH, {{2u, 0u, 0u, 0u, 0.0f, 0.0f, 0.14f, 0.00f, 1u, f_all, pi0, pi1, pi2, w_calm, b_calm}},
                               f3(0.30f, 0.21f, 0.24f), f3(0.0f, 0.18f, 0.04f), 36.0f, 1.22f, 0.0f);
    auto s4_h = render_unified(rc, kShotW / 2u, kShotH, {{1u, 1u, 1u, 0u, 0.0f, 0.0f, 0.38f, 0.85f, 0u, f_all, pi0, pi1, pi2, w_calm, b_calm}},
                               f3(1.78f, 0.96f, 1.38f), f3(0.0f, 0.78f, 0.10f), 38.0f, 1.24f, 0.0f);
    std::vector<uint8_t> s4((size_t)kShotW * kShotH * 4u, 255u);
    ug_blit_rgba(s4, kShotW, kShotH, s4_c, kShotW / 2u, kShotH, 0u, 0u, false);
    ug_blit_rgba(s4, kShotW, kShotH, s4_h, kShotW / 2u, kShotH, kShotW / 2u, 0u, false);
    draw_label_badge(s4, kShotW, kShotH, 24u, 22u, "CHICK 3D: 1MM EYE EXCL + 20-SHELLS", 2u);
    draw_label_badge(s4, kShotW, kShotH, kShotW / 2u + 24u, 22u, "HEN MACRO: SHAPEDNA + TRACTS + GROOMLIGHT", 2u);
    save_rgba_png((fs::path(outDir) / "unified_04_chick_hen_macro.png").string(), s4.data(), kShotW, kShotH);

    if (!metP.empty()) {
        std::ofstream mf(metP);
        mf << std::fixed << std::setprecision(4)
           << "{\n"
           << "  \"gpu_device\": \"" << dev.name.UTF8String << "\",\n"
           << "  \"num_verts\": " << sc.hdr.num_verts << ",\n"
           << "  \"num_tracts\": " << gr.hdr.num_tracts << ",\n"
           << "  \"shell_count\": " << gr.hdr.shell_count << ",\n"
           << "  \"faunaform_neural_eval_ms\": " << fauna_cs_ms << ",\n"
           << "  \"groom_neural_v3_compute_ms\": " << groom_cs_ms << ",\n"
           << "  \"neural_compute_total_ms\": " << (fauna_cs_ms + groom_cs_ms) << ",\n"
           << "  \"unified_neural_plus_tracts_1080p_4xmsaa_ms\": " << unified_neural_plus_tracts_1080p_ms << ",\n"
           << "  \"rooster_full_pbr_1080p_4xmsaa_ms\": " << rooster_full_pbr_1080p_ms << ",\n"
           << "  \"chick_20shell_1080p_4xmsaa_ms\": " << chick_20shell_1080p_ms << ",\n"
           << "  \"target_ms\": 1.00\n"
           << "}\n";
    }
    return 0;
}
}
