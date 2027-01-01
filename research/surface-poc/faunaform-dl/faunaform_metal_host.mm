// =============================================================================
// FaunaForm-DL v1 — Metal GPU Compute & 100% Slang Renderer Host (M4 Pro)
// Zero PNG textures, zero hardcoded user paths, 4x MSAA 1280x960 output.
// Compiles cleanly with: clang++ -std=c++20 -ObjC++ -O2 -Wall -Wextra
// License: MIT / Apache-2.0.
// =============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../arena/arena_image.hpp"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <simd/simd.h>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static constexpr uint32_t kShotW = 1280u;
static constexpr uint32_t kShotH = 960u;
static constexpr uint32_t kSceneMagic = 0x46465343u; // "FFSC"

struct CanonicalVertGPU {
    simd::float4 pos_u;
    simd::float4 nrm_v;
    simd::float4 zone_prim;
    simd::uint4  joints;
    simd::float4 weights;
};

struct DeformedVertGPU {
    simd::float4 pos_u;
    simd::float4 nrm_v;
    simd::float4 color0_prim;
    simd::float4 canon_psdmag;
};

struct NeuralEvalUniformsGPU {
    uint32_t     num_verts;
    uint32_t     enable_shape_dna;
    uint32_t     enable_psd;
    uint32_t     enable_skinning;
    simd::float4 dna0, dna1, dna2;
    simd::float4 pose0, pose1, pose2;
    simd::float4 psd_gains;
};

struct RenderUniformsGPU {
    simd::float4x4 view_proj;
    simd::float4   cam_pos_exp;
    simd::float4   light_dir_sun;
    simd::float4   fill_dir_amb;
    simd::float4   mat_tint_scale;
    simd::float4   optics_params;
    simd::float4   viz_params;
};

struct SpeciesSceneSpec {
    simd::float4 dna0, dna1, dna2;
    simd::float4 psd_gains;
    simd::float4 mat_tint_scale;
    simd::float4 optics_params; // x=irid, y=rough_bias, z=pilo_base, w=style_id
};

struct SceneHeader {
    uint32_t magic, version, num_verts, num_indices;
    uint32_t num_weights, num_bones, num_species, pad0;
};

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
    uint32_t     species_idx;
    uint32_t     enable_shape_dna;
    uint32_t     enable_psd;
    uint32_t     enable_skinning;
    float        world_x;
    float        heatmap_mode;
    simd::float4 pose0, pose1, pose2;
};

static bool render_shot(
    id<MTLDevice> dev,
    id<MTLCommandQueue> q,
    id<MTLComputePipelineState> cps,
    id<MTLRenderPipelineState> bg_pso,
    id<MTLRenderPipelineState> mesh_pso,
    id<MTLDepthStencilState> dss,
    id<MTLBuffer> in_verts_buf,
    id<MTLBuffer> weights_buf,
    id<MTLBuffer> skin_idle_buf,
    id<MTLBuffer> skin_atk_buf,
    id<MTLBuffer> idx_buf,
    uint32_t num_verts,
    uint32_t num_indices,
    const std::vector<SpeciesSceneSpec>& specs,
    const std::vector<InstanceDraw>& draws,
    simd::float3 cam_pos,
    simd::float3 cam_target,
    float fov_deg,
    float exposure,
    const std::string& label_left,
    const std::string& label_right,
    const std::string& out_png
) {
    // Allocate one deformed vertex buffer per draw instance
    std::vector<id<MTLBuffer>> def_bufs;
    def_bufs.reserve(draws.size());
    for (size_t i = 0; i < draws.size(); ++i) {
        def_bufs.push_back([dev newBufferWithLength:(size_t)num_verts * sizeof(DeformedVertGPU)
                                            options:MTLResourceStorageModePrivate]);
    }

    MTLTextureDescriptor* msaa_d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                      width:kShotW height:kShotH mipmapped:NO];
    msaa_d.textureType = MTLTextureType2DMultisample;
    msaa_d.sampleCount = 4;
    msaa_d.usage = MTLTextureUsageRenderTarget;
    msaa_d.storageMode = MTLStorageModePrivate;
    id<MTLTexture> msaa_tex = [dev newTextureWithDescriptor:msaa_d];

    MTLTextureDescriptor* res_d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                     width:kShotW height:kShotH mipmapped:NO];
    res_d.usage = MTLTextureUsageRenderTarget;
    res_d.storageMode = MTLStorageModeShared;
    id<MTLTexture> res_tex = [dev newTextureWithDescriptor:res_d];

    MTLTextureDescriptor* dep_d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                     width:kShotW height:kShotH mipmapped:NO];
    dep_d.textureType = MTLTextureType2DMultisample;
    dep_d.sampleCount = 4;
    dep_d.usage = MTLTextureUsageRenderTarget;
    dep_d.storageMode = MTLStorageModePrivate;
    id<MTLTexture> dep_tex = [dev newTextureWithDescriptor:dep_d];

    id<MTLCommandBuffer> cb = [q commandBuffer];

    // 1. Compute pass: evaluate ShapeDNA-MLP + LBS + PSD-Correctives-MLP on GPU
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:cps];
    for (size_t i = 0; i < draws.size(); ++i) {
        const auto& dr = draws[i];
        const auto& sp = specs[dr.species_idx];
        NeuralEvalUniformsGPU eu{};
        eu.num_verts = num_verts;
        eu.enable_shape_dna = dr.enable_shape_dna;
        eu.enable_psd = dr.enable_psd;
        eu.enable_skinning = dr.enable_skinning;
        eu.dna0 = sp.dna0; eu.dna1 = sp.dna1; eu.dna2 = sp.dna2;
        eu.pose0 = dr.pose0; eu.pose1 = dr.pose1;
        eu.pose2 = simd::make_float4(dr.pose2.x, dr.pose2.y, dr.pose2.z, dr.world_x);
        eu.psd_gains = sp.psd_gains;

        [ce setBytes:&eu length:sizeof(eu) atIndex:0];
        [ce setBuffer:in_verts_buf offset:0 atIndex:1];
        [ce setBuffer:weights_buf offset:0 atIndex:2];
        [ce setBuffer:(dr.enable_skinning ? skin_atk_buf : skin_idle_buf) offset:0 atIndex:3];
        [ce setBuffer:def_bufs[i] offset:0 atIndex:4];
        MTLSize tg = MTLSizeMake(64, 1, 1);
        MTLSize grid = MTLSizeMake(((num_verts + 63u) / 64u) * 64u, 1, 1);
        [ce dispatchThreads:grid threadsPerThreadgroup:tg];
    }
    [ce endEncoding];

    // 2. Render pass: studio backdrop + 100% Slang procedural surface rendering (ZERO PNGs)
    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = msaa_tex;
    rp.colorAttachments[0].resolveTexture = res_tex;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.14, 0.16, 0.19, 1.0);
    rp.depthAttachment.texture = dep_tex;
    rp.depthAttachment.loadAction = MTLLoadActionClear;
    rp.depthAttachment.storeAction = MTLStoreActionDontCare;
    rp.depthAttachment.clearDepth = 1.0;

    simd::float4x4 vp = simd_mul(
        make_perspective(fov_deg * 3.14159265f / 180.0f, (float)kShotW / (float)kShotH, 0.05f, 30.0f),
        make_look_at(cam_pos, cam_target, simd::make_float3(0.0f, 1.0f, 0.0f))
    );

    id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
    [re setRenderPipelineState:bg_pso];
    RenderUniformsGPU bg_u{};
    bg_u.view_proj = vp;
    [re setVertexBytes:&bg_u length:sizeof(bg_u) atIndex:0];
    [re setVertexBuffer:def_bufs[0] offset:0 atIndex:1];
    [re setFragmentBytes:&bg_u length:sizeof(bg_u) atIndex:0];
    [re setFragmentBuffer:def_bufs[0] offset:0 atIndex:1];
    [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

    [re setRenderPipelineState:mesh_pso];
    [re setDepthStencilState:dss];
    [re setCullMode:MTLCullModeNone];

    for (size_t i = 0; i < draws.size(); ++i) {
        const auto& dr = draws[i];
        const auto& sp = specs[dr.species_idx];
        RenderUniformsGPU ru{};
        ru.view_proj      = vp;
        ru.cam_pos_exp    = simd::make_float4(cam_pos.x, cam_pos.y, cam_pos.z, exposure);
        ru.light_dir_sun  = simd::make_float4(0.58f, 0.72f, 0.42f, 1.65f);
        ru.fill_dir_amb   = simd::make_float4(-0.62f, 0.35f, 0.55f, 0.85f);
        ru.mat_tint_scale = sp.mat_tint_scale;
        ru.optics_params  = sp.optics_params;
        ru.viz_params     = simd::make_float4(dr.heatmap_mode, 0.0f, dr.world_x, 0.5f);

        [re setVertexBytes:&ru length:sizeof(ru) atIndex:0];
        [re setVertexBuffer:def_bufs[i] offset:0 atIndex:1];
        [re setFragmentBytes:&ru length:sizeof(ru) atIndex:0];
        [re setFragmentBuffer:def_bufs[i] offset:0 atIndex:1];
        [re drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                       indexCount:num_indices
                        indexType:MTLIndexTypeUInt32
                      indexBuffer:idx_buf
                indexBufferOffset:0];
    }
    [re endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    std::vector<uint8_t> rgba((size_t)kShotW * kShotH * 4u);
    [res_tex getBytes:rgba.data() bytesPerRow:kShotW * 4u
           fromRegion:MTLRegionMake2D(0, 0, kShotW, kShotH) mipmapLevel:0];
    if (!label_left.empty()) {
        draw_label_badge(rgba, kShotW, kShotH, 24u, 22u, label_left, 2u);
    }
    if (!label_right.empty()) {
        draw_label_badge(rgba, kShotW, kShotH, kShotW / 2u + 24u, 22u, label_right, 2u);
    }
    return save_rgba_png(out_png, rgba.data(), kShotW, kShotH);
}

int main(int argc, const char** argv) {
@autoreleasepool {
    std::string neuralLibPath, renderLibPath, scenePath, outDir, metricsPath;
    for (int i = 1; i + 1 < argc; ++i) {
        std::string a = argv[i];
        if (a == "--neural-lib") neuralLibPath = argv[++i];
        else if (a == "--render-lib") renderLibPath = argv[++i];
        else if (a == "--scene") scenePath = argv[++i];
        else if (a == "--out") outDir = argv[++i];
        else if (a == "--metrics") metricsPath = argv[++i];
    }
    if (neuralLibPath.empty() || renderLibPath.empty() || scenePath.empty() || outDir.empty()) {
        std::cerr << "Usage: faunaform_metal_host --neural-lib <m> --render-lib <m> --scene <bin> --out <dir> [--metrics <json>]\n";
        return 2;
    }
    fs::create_directories(outDir);

    std::ifstream f(scenePath, std::ios::binary);
    if (!f) { std::cerr << "Cannot open scene binary\n"; return 3; }
    SceneHeader hdr{};
    f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!f || hdr.magic != kSceneMagic || hdr.version != 1u || hdr.num_species < 3u) {
        std::cerr << "Invalid FaunaForm scene header\n";
        return 3;
    }
    std::vector<SpeciesSceneSpec> specs(hdr.num_species);
    std::vector<CanonicalVertGPU> verts(hdr.num_verts);
    std::vector<uint32_t> indices(hdr.num_indices);
    std::vector<float> weights(hdr.num_weights);
    std::vector<simd::float4x4> skin_idle(hdr.num_bones);
    std::vector<simd::float4x4> skin_atk(hdr.num_bones);
    f.read(reinterpret_cast<char*>(specs.data()), specs.size() * sizeof(SpeciesSceneSpec));
    f.read(reinterpret_cast<char*>(verts.data()), verts.size() * sizeof(CanonicalVertGPU));
    f.read(reinterpret_cast<char*>(indices.data()), indices.size() * sizeof(uint32_t));
    f.read(reinterpret_cast<char*>(weights.data()), weights.size() * sizeof(float));
    f.read(reinterpret_cast<char*>(skin_idle.data()), skin_idle.size() * sizeof(simd::float4x4));
    f.read(reinterpret_cast<char*>(skin_atk.data()), skin_atk.size() * sizeof(simd::float4x4));
    if (!f) { std::cerr << "Truncated scene binary\n"; return 3; }

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { std::cerr << "No Metal GPU device\n"; return 1; }
    NSError* err = nil;
    id<MTLLibrary> nLib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:neuralLibPath.c_str()]] error:&err];
    id<MTLLibrary> rLib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:renderLibPath.c_str()]] error:&err];
    if (!nLib || !rLib) { std::cerr << "Failed to load metallib\n"; return 4; }

    id<MTLComputePipelineState> cps = [dev newComputePipelineStateWithFunction:[nLib newFunctionWithName:@"cs_faunaform_neural_eval"] error:&err];
    if (!cps) { std::cerr << "Compute PSO error\n"; return 5; }

    auto mkR = [&](NSString* vs, NSString* fs, bool depth) {
        MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [rLib newFunctionWithName:vs];
        d.fragmentFunction = [rLib newFunctionWithName:fs];
        d.rasterSampleCount = 4;
        d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        (void)depth;
        id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
        if (!p) { std::cerr << "Render PSO error: " << vs.UTF8String << "\n"; std::exit(5); }
        return p;
    };
    id<MTLRenderPipelineState> bg_pso   = mkR(@"vs_studio_bg", @"fs_studio_bg", false);
    id<MTLRenderPipelineState> mesh_pso = mkR(@"vs_fauna_mesh", @"fs_fauna_slang", true);

    MTLDepthStencilDescriptor* dd = [MTLDepthStencilDescriptor new];
    dd.depthCompareFunction = MTLCompareFunctionLessEqual;
    dd.depthWriteEnabled = YES;
    id<MTLDepthStencilState> dss = [dev newDepthStencilStateWithDescriptor:dd];

    id<MTLBuffer> in_v_buf  = [dev newBufferWithBytes:verts.data() length:verts.size() * sizeof(CanonicalVertGPU) options:MTLResourceStorageModeShared];
    id<MTLBuffer> idx_buf   = [dev newBufferWithBytes:indices.data() length:indices.size() * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> w_buf     = [dev newBufferWithBytes:weights.data() length:weights.size() * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> s_idl_buf = [dev newBufferWithBytes:skin_idle.data() length:skin_idle.size() * sizeof(simd::float4x4) options:MTLResourceStorageModeShared];
    id<MTLBuffer> s_atk_buf = [dev newBufferWithBytes:skin_atk.data() length:skin_atk.size() * sizeof(simd::float4x4) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bench_out = [dev newBufferWithLength:verts.size() * sizeof(DeformedVertGPU) options:MTLResourceStorageModePrivate];
    id<MTLCommandQueue> q   = [dev newCommandQueue];

    // GPU Benchmark: ShapeDNA + LBS + PSD-Correctives on 21,528 verts (10 warmup + 200 timed)
    NeuralEvalUniformsGPU bu{};
    bu.num_verts = hdr.num_verts; bu.enable_shape_dna = 1u; bu.enable_psd = 1u; bu.enable_skinning = 1u;
    bu.dna0 = specs[0].dna0; bu.dna1 = specs[0].dna1; bu.dna2 = specs[0].dna2;
    bu.pose0 = simd::make_float4(0.96f, 0.96f, 0.92f, 0.78f);
    bu.pose1 = simd::make_float4(0.85f, 0.90f, 0.88f, 0.92f);
    bu.pose2 = simd::make_float4(0.85f, 1.00f, 1.00f, 0.00f);
    bu.psd_gains = specs[0].psd_gains;
    auto run_bench = [&](int iters) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:cps];
        [ce setBytes:&bu length:sizeof(bu) atIndex:0];
        [ce setBuffer:in_v_buf offset:0 atIndex:1];
        [ce setBuffer:w_buf offset:0 atIndex:2];
        [ce setBuffer:s_atk_buf offset:0 atIndex:3];
        [ce setBuffer:bench_out offset:0 atIndex:4];
        MTLSize tg = MTLSizeMake(64, 1, 1);
        MTLSize grid = MTLSizeMake(((hdr.num_verts + 63u) / 64u) * 64u, 1, 1);
        for (int k = 0; k < iters; ++k) [ce dispatchThreads:grid threadsPerThreadgroup:tg];
        [ce endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0 / (double)iters;
    };
    (void)run_bench(10);
    double gpu_ms = run_bench(200);
    std::cout << "GPU Neural Eval (" << dev.name.UTF8String << ", " << hdr.num_verts
              << " verts): " << std::fixed << std::setprecision(4) << gpu_ms << " ms\n";

    simd::float4 p_idle0 = simd::make_float4(0.05f, 0.05f, 0.0f, 0.05f);
    simd::float4 p_idle1 = simd::make_float4(0.05f, 0.0f, 0.05f, 0.05f);
    simd::float4 p_idle2 = simd::make_float4(0.0f, 0.0f, 0.25f, 0.0f);

    simd::float4 p_atk0 = simd::make_float4(0.96f, 0.96f, 0.92f, 0.78f);
    simd::float4 p_atk1 = simd::make_float4(0.85f, 0.90f, 0.88f, 0.92f);
    simd::float4 p_atk2 = simd::make_float4(0.85f, 1.00f, 1.15f, 0.0f);

    // Shot 1: Trio (Rooster + Hen + Chick) side-by-side, same 22K mother mesh, 100% Slang ZERO-PNG
    render_shot(dev, q, cps, bg_pso, mesh_pso, dss, in_v_buf, w_buf, s_idl_buf, s_atk_buf, idx_buf,
                hdr.num_verts, hdr.num_indices, specs,
                {
                    {0u, 1u, 1u, 0u, -0.82f, 0.0f, p_idle0, p_idle1, p_idle2},
                    {1u, 1u, 1u, 0u,  0.12f, 0.0f, p_idle0, p_idle1, p_idle2},
                    {2u, 1u, 1u, 0u,  0.82f, 0.0f, p_idle0, p_idle1, p_idle2},
                },
                simd::make_float3(1.85f, 1.05f, 2.75f), simd::make_float3(-0.04f, 0.66f, 0.02f),
                36.0f, 1.18f,
                "FAUNAFORM-DL TRIO: SAME 22K MESH - PURE SLANG ZERO-PNG", "",
                (fs::path(outDir) / "faunaform_01_trio_dna_zero_png.png").string());

    // Shot 2: Attack Jump-Flap — Left: LBS Pure vs Right: LBS + Fauna-PSD-Correctives-MLP + Overlay
    render_shot(dev, q, cps, bg_pso, mesh_pso, dss, in_v_buf, w_buf, s_idl_buf, s_atk_buf, idx_buf,
                hdr.num_verts, hdr.num_indices, specs,
                {
                    {0u, 1u, 0u, 1u, -0.84f, 0.0f, p_atk0, p_atk1, p_atk2},
                    {0u, 1u, 1u, 1u,  0.84f, 1.0f, p_atk0, p_atk1, p_atk2},
                },
                simd::make_float3(0.35f, 1.22f, 3.85f), simd::make_float3(0.0f, 0.88f, 0.02f),
                38.0f, 1.12f,
                "LBS PURE: ATTACK JUMP-FLAP", "LBS + PSD-MLP: R-MUSCLE G-JIGGLE B-PILO",
                (fs::path(outDir) / "faunaform_02_attack_psd_compare.png").string());

    // Shot 3: Rooster Hero Close-Up (100% .slang + .mat.pipe, ZERO PNG)
    render_shot(dev, q, cps, bg_pso, mesh_pso, dss, in_v_buf, w_buf, s_idl_buf, s_atk_buf, idx_buf,
                hdr.num_verts, hdr.num_indices, specs,
                {{0u, 1u, 1u, 0u, 0.0f, 0.0f, p_idle0, p_idle1, p_idle2}},
                simd::make_float3(1.96f, 0.98f, 1.44f), simd::make_float3(0.0f, 0.76f, 0.02f),
                38.0f, 1.22f,
                "ROOSTER HERO: PURE SLANG + MAT.PIPE - ZERO PNG", "",
                (fs::path(outDir) / "faunaform_03_rooster_slang_closeup.png").string());

    // Shot 4: Hen + Chick Close-Up (derived via ShapeDNA-MLP + .mat.pipe 100% .slang)
    render_shot(dev, q, cps, bg_pso, mesh_pso, dss, in_v_buf, w_buf, s_idl_buf, s_atk_buf, idx_buf,
                hdr.num_verts, hdr.num_indices, specs,
                {
                    {1u, 1u, 1u, 0u, -0.28f, 0.0f, p_idle0, p_idle1, p_idle2},
                    {2u, 1u, 1u, 0u,  0.26f, 0.0f, p_idle0, p_idle1, p_idle2},
                },
                simd::make_float3(1.24f, 0.72f, 1.52f), simd::make_float3(-0.04f, 0.50f, 0.04f),
                38.0f, 1.22f,
                "HEN + CHICK: SHAPEDNA-MLP + PURE SLANG ZERO-PNG", "",
                (fs::path(outDir) / "faunaform_04_hen_chick_closeup.png").string());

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
