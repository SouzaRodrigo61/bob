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
#include <cerrno>
#include <cstdlib>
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
    id<MTLComputePipelineState> cps_fauna, cps_groom, cps_nnet;
    id<MTLRenderPipelineState> bg_pso, mesh_pso, shell_pso, tract_pso;
    id<MTLDepthStencilState> dss, dss_ro;
    id<MTLBuffer> in_v, w_buf, s_idl, s_atk, idx_buf, chick_v, chick_idx, gw_buf, anchor_buf, nnet_buf;
    id<MTLTexture> nnet_ar, nnet_na;
    id<MTLSamplerState> nnet_samp;
    uint32_t num_verts, num_indices, chick_verts, chick_indices, num_tracts, shell_count;
    simd::float4 eye_left, eye_right, shell_params, tract_gains;
    const std::vector<SpeciesSceneSpec>* specs;
};

static UnifiedGroomUniformsGPU make_ug_uniforms(
    const UnifiedCtx& rc, const UnifiedDraw& dr, const SpeciesSceneSpec& sp,
    simd::float4x4 vp, simd::float3 cam_pos, float exposure
) {
    UnifiedGroomUniformsGPU ug{};
    ug.view_proj = vp; ug.cam_pos_exp = simd::make_float4(cam_pos.x, cam_pos.y, cam_pos.z, exposure);
    ug.light_dir_sun = simd::make_float4(0.62f, 0.74f, 0.44f, 1.95f);
    ug.fill_dir_amb  = simd::make_float4(-0.62f, 0.36f, 0.54f, 0.56f);
    ug.wind_time = dr.wind_time; ug.bone_vel_rot = dr.bone_vel_rot;
    ug.eye_left = rc.eye_left; ug.eye_right = rc.eye_right;
    ug.shell_ctrl   = simd::make_float4(rc.shell_params.x, dr.world_x, sp.dna0.x, sp.optics_params.w);
    ug.neural_gains = simd::make_float4(rc.tract_gains.x, rc.tract_gains.y, rc.tract_gains.z, dr.tract_scale);
    ug.counts       = simd::make_uint4(rc.num_tracts, dr.use_chick_base ? rc.chick_verts : rc.num_verts, rc.shell_count, dr.groom_flags);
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
        [ce setBuffer:rc.nnet_buf offset:kNnetBundleBytes atIndex:5];
        [ce setBuffer:tr_b offset:0 atIndex:6];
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
    [re setVertexBuffer:rc.nnet_buf offset:kNnetBundleBytes atIndex:5];
    [re setFragmentBytes:&ug length:sizeof(ug) atIndex:0];
    [re setFragmentBuffer:def_b offset:0 atIndex:1]; [re setFragmentBuffer:rc.gw_buf offset:0 atIndex:2];
    [re setFragmentBuffer:rc.anchor_buf offset:0 atIndex:3]; [re setFragmentBuffer:tr_b offset:0 atIndex:4];
    [re setFragmentBuffer:rc.nnet_buf offset:kNnetBundleBytes atIndex:5];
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
    [re setVertexBuffer:rc.nnet_buf offset:0 atIndex:2];
    [re setFragmentBytes:&bg_u length:sizeof(bg_u) atIndex:0]; [re setFragmentBuffer:def_bufs[0] offset:0 atIndex:1];
    [re setFragmentBuffer:rc.nnet_buf offset:0 atIndex:2];
    [re setFragmentTexture:rc.nnet_ar atIndex:0]; [re setFragmentTexture:rc.nnet_na atIndex:1];
    [re setFragmentSamplerState:rc.nnet_samp atIndex:0];
    [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

    [re setCullMode:MTLCullModeNone];
    for (size_t i = 0; i < draws.size(); ++i) {
        const auto& dr = draws[i];
        const auto& sp = (*rc.specs)[dr.species_idx];
        RenderUniformsGPU ru = bg_u;
        ru.light_dir_sun = simd::make_float4(0.62f, 0.74f, 0.44f, 1.95f);
        ru.fill_dir_amb  = simd::make_float4(-0.62f, 0.36f, 0.54f, 0.56f);
        ru.mat_tint_scale = sp.mat_tint_scale; ru.optics_params = sp.optics_params;
        ru.viz_params = simd::make_float4(dr.viz_mode, ground_y, dr.nnet_strength, dr.nnet_mip_fade);
        [re setRenderPipelineState:rc.mesh_pso]; [re setDepthStencilState:rc.dss];
        [re setVertexBytes:&ru length:sizeof(ru) atIndex:0]; [re setVertexBuffer:def_bufs[i] offset:0 atIndex:1];
        [re setVertexBuffer:rc.nnet_buf offset:0 atIndex:2];
        [re setFragmentBytes:&ru length:sizeof(ru) atIndex:0]; [re setFragmentBuffer:def_bufs[i] offset:0 atIndex:1];
        [re setFragmentBuffer:rc.nnet_buf offset:0 atIndex:2];
        [re setFragmentTexture:rc.nnet_ar atIndex:0]; [re setFragmentTexture:rc.nnet_na atIndex:1];
        [re setFragmentSamplerState:rc.nnet_samp atIndex:0];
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
    ru.mat_tint_scale = sp.mat_tint_scale; ru.optics_params = sp.optics_params;
    ru.viz_params = simd::make_float4(0.0f, 0.0f, dr.nnet_strength, dr.nnet_mip_fade);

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
            [re setVertexBuffer:rc.nnet_buf offset:0 atIndex:2];
            [re setFragmentBytes:&ru length:sizeof(ru) atIndex:0]; [re setFragmentBuffer:def_b offset:0 atIndex:1];
            [re setFragmentBuffer:rc.nnet_buf offset:0 atIndex:2];
            [re setFragmentTexture:rc.nnet_ar atIndex:0]; [re setFragmentTexture:rc.nnet_na atIndex:1];
            [re setFragmentSamplerState:rc.nnet_samp atIndex:0];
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
    std::string nnSkinP, nnFeathP, nnPodoP;
    float nnStrength = 0.35f, nnMipFade = 1.0f;
    auto pf = [](const std::string& s, float& out) {
        if (s.empty()) return false;
        errno = 0; char* end = nullptr;
        float v = std::strtof(s.c_str(), &end);
        if (errno != 0 || end == s.c_str() || *end != '\0' || !std::isfinite(v) || v < 0.0f) return false;
        out = v; return true;
    };
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nv = [&](std::string& d) { if (i + 1 >= argc) return false; d = argv[++i]; return true; };
        if (a == "--neural-lib") { if (!nv(nLibP)) return 2; }
        else if (a == "--render-lib") { if (!nv(rLibP)) return 2; }
        else if (a == "--unified-lib") { if (!nv(uLibP)) return 2; }
        else if (a == "--scene") { if (!nv(scP)) return 2; }
        else if (a == "--groom") { if (!nv(grP)) return 2; }
        else if (a == "--nnet-skin") { if (!nv(nnSkinP)) return 2; }
        else if (a == "--nnet-feather") { if (!nv(nnFeathP)) return 2; }
        else if (a == "--nnet-podotheca") { if (!nv(nnPodoP)) return 2; }
        else if (a == "--nnet-strength") { std::string s; if (!nv(s) || !pf(s, nnStrength)) { std::cerr << "Invalid --nnet-strength\n"; return 2; } }
        else if (a == "--nnet-mip-fade") { std::string s; if (!nv(s) || !pf(s, nnMipFade)) { std::cerr << "Invalid --nnet-mip-fade\n"; return 2; } }
        else if (a == "--out") { if (!nv(outDir)) return 2; }
        else if (a == "--metrics") { if (!nv(metP)) return 2; }
        else { std::cerr << "Unknown arg: " << a << "\n"; return 2; }
    }
    if (nLibP.empty() || rLibP.empty() || uLibP.empty() || scP.empty() || grP.empty() || outDir.empty() ||
        nnSkinP.empty() || nnFeathP.empty() || nnPodoP.empty()) return 2;
    fs::create_directories(outDir);

    LoadedFaunaScene sc; LoadedGroomUnified gr; LoadedNnetBank nnBank;
    if (!load_fauna_scene_bin(scP, sc) || !load_groom_unified_bin(grP, sc.hdr.num_verts, gr) ||
        !load_nnet_bank_bin(nnSkinP, nnFeathP, nnPodoP, nnBank)) return 3;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) return 1;
    NSError* err = nil;
    auto ldL = [&](const std::string& p) { return [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:p.c_str()]] error:&err]; };
    id<MTLLibrary> nLib = ldL(nLibP), rLib = ldL(rLibP), uLib = ldL(uLibP);
    if (!nLib || !rLib || !uLib) return 4;
    id<MTLComputePipelineState> cps_f = [dev newComputePipelineStateWithFunction:[nLib newFunctionWithName:@"cs_faunaform_neural_eval"] error:&err];
    id<MTLComputePipelineState> cps_n = [dev newComputePipelineStateWithFunction:[nLib newFunctionWithName:@"cs_nnet_bake_3zone"] error:&err];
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
    if (!cps_f || !cps_n || !cps_g || !bg_pso || !mesh_pso || !shell_pso || !tract_pso) return 5;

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
    id<MTLBuffer> nn_b = mkB(nnBank.words.data(), nnBank.words.size() * sizeof(uint32_t));
    id<MTLCommandQueue> q = [dev newCommandQueue];
    MTLTextureDescriptor* ntd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:256 height:256 mipmapped:NO];
    ntd.textureType = MTLTextureType2DArray; ntd.arrayLength = 3;
    ntd.usage = MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead; ntd.storageMode = MTLStorageModePrivate;
    id<MTLTexture> nn_ar = [dev newTextureWithDescriptor:ntd], nn_na = [dev newTextureWithDescriptor:ntd];
    MTLSamplerDescriptor* sd = [MTLSamplerDescriptor new];
    sd.minFilter = MTLSamplerMinMagFilterLinear; sd.magFilter = MTLSamplerMinMagFilterLinear;
    sd.sAddressMode = MTLSamplerAddressModeRepeat; sd.tAddressMode = MTLSamplerAddressModeRepeat;
    id<MTLSamplerState> nn_samp = [dev newSamplerStateWithDescriptor:sd];
    if (!nn_b || !nn_ar || !nn_na || !nn_samp) { std::cerr << "Failed to allocate Metal .nnet resources\n"; return 6; }

    // Live GPU groupshared+dp4a bake of all 3 PR #137 .nnet weights into VRAM-only Texture2DArray (0 PNG!)
    double nnet_bake_3zone_ms = 0.0;
    for (int k = 0; k < 12; ++k) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:cps_n];
        [ce setBuffer:nn_b offset:0 atIndex:5];
        [ce setTexture:nn_ar atIndex:0]; [ce setTexture:nn_na atIndex:1];
        [ce dispatchThreadgroups:MTLSizeMake(32, 32, 3) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [ce endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (k >= 2) nnet_bake_3zone_ms += ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0 / 10.0;
    }

    UnifiedCtx rc{
        dev, q, cps_f, cps_g, cps_n, bg_pso, mesh_pso, shell_pso, tract_pso, dss, dss_ro,
        in_v, w_b, s_idl, s_atk, idx_b, ch_v, ch_i, gw_b, an_b, nn_b, nn_ar, nn_na, nn_samp,
        sc.hdr.num_verts, sc.hdr.num_indices, sc.hdr.chick_verts, sc.hdr.chick_indices,
        gr.hdr.num_tracts, gr.hdr.shell_count,
        simd::make_float4(gr.hdr.eye_left[0], gr.hdr.eye_left[1], gr.hdr.eye_left[2], gr.hdr.eye_left[3]),
        simd::make_float4(gr.hdr.eye_right[0], gr.hdr.eye_right[1], gr.hdr.eye_right[2], gr.hdr.eye_right[3]),
        simd::make_float4(gr.hdr.shell_params[0], gr.hdr.shell_params[1], gr.hdr.shell_params[2], gr.hdr.shell_params[3]),
        simd::make_float4(gr.hdr.tract_gains[0], gr.hdr.tract_gains[1], gr.hdr.tract_gains[2], gr.hdr.tract_gains[3]),
        &sc.specs
    };

    const uint32_t f_base = kGroomFlagNeuralV3 | kGroomFlagNeuralField | kGroomFlagNeuralDyn | kGroomFlagNeuralLight | kGroomFlagBuriedRoot;
    const uint32_t f_all  = f_base | kGroomFlagNnetDetail;
    simd::float4 pi0 = {0.05f, 0.05f, 0.0f, 0.05f}, pi1 = {0.05f, 0.0f, 0.05f, 0.05f}, pi2 = {0.0f, 0.0f, 0.25f, 0.0f};
    simd::float4 pa0 = {0.96f, 0.96f, 0.92f, 0.78f}, pa1 = {0.85f, 0.90f, 0.88f, 0.92f}, pa2 = {0.85f, 1.00f, 1.15f, 0.0f};
    simd::float4 w_calm = {0.010f, -0.002f, -0.016f, 0.20f}, b_calm = {0.0f, 0.0f, 0.0f, 0.05f};
    simd::float4 w_gale = {0.140f, -0.024f, -0.095f, 1.35f}, b_atk  = {0.90f, -0.35f, 0.60f, 0.65f};

    UnifiedDraw b_rooster_an{0u, 1u, 1u, 1u, 0.0f, 0.0f, 0.42f, 1.00f, 0u, f_base, pa0, pa1, pa2, w_gale, b_atk, 0.0f, nnMipFade};
    UnifiedDraw b_rooster_nn{0u, 1u, 1u, 1u, 0.0f, 0.0f, 0.42f, 1.00f, 0u, f_all,  pa0, pa1, pa2, w_gale, b_atk, nnStrength, nnMipFade};
    UnifiedDraw b_chick{2u, 0u, 0u, 0u, 0.0f, 0.0f, 0.14f, 0.00f, 1u, f_all, pi0, pi1, pi2, w_calm, b_calm, nnStrength, nnMipFade};
    auto f3 = [](float x, float y, float z) { return simd::make_float3(x, y, z); };
    double unified_neural_plus_tracts_1080p_ms = bench_1080p_pass(rc, b_rooster_nn, f3(2.12f, 0.96f, 1.56f), f3(0.0f, 0.78f, 0.02f), false, 50);
    double rooster_analytic_1080p_ms = bench_1080p_pass(rc, b_rooster_an, f3(2.12f, 0.96f, 1.56f), f3(0.0f, 0.78f, 0.02f), true, 50);
    double rooster_full_nnet_1080p_ms = bench_1080p_pass(rc, b_rooster_nn, f3(2.12f, 0.96f, 1.56f), f3(0.0f, 0.78f, 0.02f), true, 50);
    double chick_20shell_1080p_ms = bench_1080p_pass(rc, b_chick, f3(0.42f, 0.21f, 0.36f), f3(0.0f, 0.14f, 0.01f), true, 50);

    id<MTLBuffer> tmp_def = [dev newBufferWithLength:sc.verts.size() * sizeof(DeformedVertGPU) options:MTLResourceStorageModePrivate];
    id<MTLBuffer> tmp_tr  = [dev newBufferWithLength:gr.anchors.size() * sizeof(UnifiedTractOutGPU) options:MTLResourceStorageModePrivate];
    auto bench_cs = [&](bool run_groom, int iters) {
        NeuralEvalUniformsGPU eu{sc.hdr.num_verts, 1u, 1u, 1u, sc.specs[0].dna0, sc.specs[0].dna1, sc.specs[0].dna2, pa0, pa1, pa2, sc.specs[0].psd_gains};
        UnifiedGroomUniformsGPU ug = make_ug_uniforms(rc, b_rooster_nn, sc.specs[0], matrix_identity_float4x4, f3(2.12f, 0.96f, 1.56f), 1.24f);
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
                [ce setBuffer:tmp_tr offset:0 atIndex:4]; [ce setBuffer:nn_b offset:kNnetBundleBytes atIndex:5]; [ce setBuffer:tmp_tr offset:0 atIndex:6];
                [ce dispatchThreads:MTLSizeMake(((gr.hdr.num_tracts + 63u) / 64u) * 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
        }
        [ce endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0 / (double)iters;
    };
    (void)bench_cs(false, 10); double fauna_cs_ms = bench_cs(false, 160);
    (void)bench_cs(true, 10);  double groom_cs_ms = bench_cs(true, 160);

    // 1. Before vs After PR #137 .nnet 8.34 KB side-by-side (1280x960, full comb-to-toes framing)
    auto s1_l = render_unified(rc, kShotW / 2u, kShotH, {{0u, 1u, 1u, 0u, 0.0f, 0.0f, 0.44f, 1.00f, 0u, f_base, pi0, pi1, pi2, w_calm, b_calm, 0.0f, nnMipFade}},
                               f3(2.22f, 0.96f, 1.72f), f3(0.0f, 0.78f, 0.04f), 36.0f, 1.24f, 0.0f);
    auto s1_r = render_unified(rc, kShotW / 2u, kShotH, {{0u, 1u, 1u, 0u, 0.0f, 0.0f, 0.44f, 1.00f, 0u, f_all,  pi0, pi1, pi2, w_calm, b_calm, nnStrength, nnMipFade}},
                               f3(2.22f, 0.96f, 1.72f), f3(0.0f, 0.78f, 0.04f), 36.0f, 1.24f, 0.0f);
    std::vector<uint8_t> s1((size_t)kShotW * kShotH * 4u, 255u);
    ug_blit_rgba(s1, kShotW, kShotH, s1_l, kShotW / 2u, kShotH, 0u, 0u, false);
    ug_blit_rgba(s1, kShotW, kShotH, s1_r, kShotW / 2u, kShotH, kShotW / 2u, 0u, false);
    draw_label_badge(s1, kShotW, kShotH, 24u, 22u, "BEFORE: UNIFIED V1 ANALYTICAL", 2u);
    draw_label_badge(s1, kShotW, kShotH, kShotW / 2u + 24u, 22u, "AFTER: UNIFIED + PR137 NNET 8.34 KB", 2u);
    save_rgba_png((fs::path(outDir) / "pr137_01_rooster_before_after_nnet.png").string(), s1.data(), kShotW, kShotH);

    // 2. Macro close-up Head / Comb / Face / Wattles (organic_skin_pores_detail.nnet)
    auto s2 = render_unified(rc, kShotW, kShotH, {{0u, 1u, 1u, 0u, 0.0f, 0.0f, 0.44f, 1.00f, 0u, f_all, pi0, pi1, pi2, w_calm, b_calm, nnStrength, nnMipFade}},
                             f3(0.68f, 1.38f, 0.66f), f3(0.0f, 1.33f, 0.38f), 32.0f, 1.24f, 0.0f);
    draw_label_badge(s2, kShotW, kShotH, 24u, 22u, "MACRO COMB + WATTLES: ORGANIC_SKIN_PORES.NNET (2.78 KB)", 2u);
    save_rgba_png((fs::path(outDir) / "pr137_02_macro_head_comb_pores.png").string(), s2.data(), kShotW, kShotH);

    // 3. Macro close-up Legs / Feet (avian_podotheca_detail.nnet)
    auto s3 = render_unified(rc, kShotW, kShotH, {{0u, 1u, 1u, 0u, 0.0f, 0.0f, 0.44f, 1.00f, 0u, f_all, pi0, pi1, pi2, w_calm, b_calm, nnStrength, nnMipFade}},
                             f3(0.66f, 0.30f, 0.68f), f3(0.0f, 0.24f, 0.06f), 34.0f, 1.26f, 0.0f);
    draw_label_badge(s3, kShotW, kShotH, 24u, 22u, "MACRO LEGS + FEET: AVIAN_PODOTHECA.NNET (2.78 KB)", 2u);
    save_rgba_png((fs::path(outDir) / "pr137_03_macro_legs_podotheca.png").string(), s3.data(), kShotW, kShotH);

    // 4. 4-Stage Progression with Complete 88.84 KB CC0 Neural Stack (ZERO PNG)
    auto s4 = render_unified(rc, kShotW, kShotH, {
        {2u, 0u, 0u, 0u, -1.14f, 0.0f, 0.14f, 0.00f, 1u, f_all, pi0, pi1, pi2, w_calm, b_calm, nnStrength, nnMipFade},
        {3u, 1u, 1u, 0u, -0.54f, 0.0f, 0.26f, 0.72f, 0u, f_all, pi0, pi1, pi2, w_calm, b_calm, nnStrength, nnMipFade},
        {1u, 1u, 1u, 0u,  0.22f, 0.0f, 0.36f, 0.85f, 0u, f_all, pi0, pi1, pi2, w_calm, b_calm, nnStrength, nnMipFade},
        {0u, 1u, 1u, 0u,  1.06f, 0.0f, 0.42f, 1.00f, 0u, f_all, pi0, pi1, pi2, w_calm, b_calm, nnStrength, nnMipFade},
    }, f3(2.55f, 1.02f, 3.15f), f3(0.02f, 0.62f, 0.02f), 36.0f, 1.24f, 0.0f);
    draw_label_badge(s4, kShotW, kShotH, 24u, 22u, "4 STAGES FULL STACK: 88.84 KB CC0 (SHAPEDNA+PSD+GROOMV3+3X NNET, 0 PNG)", 2u);
    save_rgba_png((fs::path(outDir) / "pr137_04_4stages_full_nnet_stack.png").string(), s4.data(), kShotW, kShotH);

    if (!metP.empty()) {
        std::ofstream mf(metP);
        mf << std::fixed << std::setprecision(4) << "{\n"
           << "  \"gpu_device\": \"" << dev.name.UTF8String << "\", \"num_verts\": " << sc.hdr.num_verts
           << ", \"num_tracts\": " << gr.hdr.num_tracts << ", \"shell_count\": " << gr.hdr.shell_count << ",\n"
           << "  \"nnet_bank_bytes\": " << (nnBank.words.size() * 4u) << ", \"nnet_strength\": " << nnStrength
           << ", \"nnet_mip_fade\": " << nnMipFade << ", \"nnet_bake_3zone_groupshared_dp4a_ms\": " << nnet_bake_3zone_ms << ",\n"
           << "  \"faunaform_neural_eval_ms\": " << fauna_cs_ms << ", \"groom_neural_v3_compute_ms\": " << groom_cs_ms
           << ", \"neural_compute_total_ms\": " << (fauna_cs_ms + groom_cs_ms) << ",\n"
           << "  \"unified_neural_plus_tracts_1080p_4xmsaa_ms\": " << unified_neural_plus_tracts_1080p_ms << ",\n"
           << "  \"rooster_analytic_1080p_4xmsaa_ms\": " << rooster_analytic_1080p_ms << ",\n"
           << "  \"rooster_full_pr137_nnet_1080p_4xmsaa_ms\": " << rooster_full_nnet_1080p_ms << ",\n"
           << "  \"nnet_delta_1080p_ms\": " << (rooster_full_nnet_1080p_ms - rooster_analytic_1080p_ms) << ",\n"
           << "  \"chick_20shell_1080p_4xmsaa_ms\": " << chick_20shell_1080p_ms << ", \"target_ms\": 1.00\n}\n";
    }
    return 0;
}
}
