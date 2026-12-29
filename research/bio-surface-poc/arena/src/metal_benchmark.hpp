#pragma once
// Aethera Bio-Surface Arena — Gate G6 Apple M4 Pro Benchmark (1 / 10 / 100 Roosters + 2048 PCF Shadow Map)
// License: MIT

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "math_types.hpp"
#include "feather_engine.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace arena {

struct CameraSpec {
    Vec3 eye;
    Vec3 target;
    Vec3 up = {0.0f, 0.0f, 1.0f};
    float fovDeg = 34.0f;
};

struct RenderTarget {
    uint32_t width = 0, height = 0;
    id<MTLTexture> msaaColor = nil;
    id<MTLTexture> resolveColor = nil;
    id<MTLTexture> msaaDepth = nil;
};

struct GPUMesh {
    id<MTLBuffer> vb = nil;
    id<MTLBuffer> ib = nil;
    uint32_t indexCount = 0;
};

struct ArenaContext {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLRenderPipelineState> pso = nil;
    id<MTLRenderPipelineState> shadowPSO = nil;
    id<MTLDepthStencilState> depthState = nil;
    id<MTLTexture> shadowMap = nil;
    id<MTLSamplerState> shadowSampler = nil;
    id<MTLTexture> featherAlbAlpha = nil;
    id<MTLTexture> featherNrmH = nil;
    id<MTLTexture> featherRMA = nil;
    id<MTLTexture> surfaceAlbRough = nil;
    id<MTLTexture> surfaceNrmAO = nil;
    id<MTLSamplerState> anisoSampler = nil;
    double startupAtlasBakeMs = 0.0;

    BareMesh bareMeshCPU;
    FeatherTemplateLibrary featherLib;
    RoosterPlumageData plumage;

    GPUMesh bareGPU, featherLibGPU, guidesGPU, groundGPU, skyGPU;
    id<MTLBuffer> bareIdentityInst = nil;
    std::array<id<MTLBuffer>, 8> fullFeatherInstBufs{};
    std::array<uint32_t, 8> fullFeatherCounts{};
    std::array<id<MTLBuffer>, 8> sparseFeatherInstBufs{};
    std::array<uint32_t, 8> sparseFeatherCounts{};
};

inline void bindAtlasResources(id<MTLRenderCommandEncoder> enc, const ArenaContext& ctx) {
    [enc setFragmentTexture:ctx.shadowMap atIndex:0];
    [enc setFragmentTexture:ctx.featherAlbAlpha atIndex:1];
    [enc setFragmentTexture:ctx.featherNrmH atIndex:2];
    [enc setFragmentTexture:ctx.featherRMA atIndex:3];
    [enc setFragmentTexture:ctx.surfaceAlbRough atIndex:4];
    [enc setFragmentTexture:ctx.surfaceNrmAO atIndex:5];
    [enc setFragmentSamplerState:ctx.shadowSampler atIndex:0];
    [enc setFragmentSamplerState:ctx.anisoSampler atIndex:1];
}

inline id<MTLTexture> makeAtlas2048(id<MTLDevice> device) {
    MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                 width:2048 height:2048 mipmapped:YES];
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    d.storageMode = MTLStorageModePrivate;
    return [device newTextureWithDescriptor:d];
}

inline bool bakeStartupAtlases(ArenaContext& ctx, const std::string& bakeMetallibPath) {
    NSError* err = nil;
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:bakeMetallibPath.c_str()]];
    id<MTLLibrary> blib = [ctx.device newLibraryWithURL:url error:&err];
    if (!blib) { std::cerr << "ERROR: Failed to load bake metallib.\n"; return false; }
    id<MTLComputePipelineState> cpsF = [ctx.device newComputePipelineStateWithFunction:[blib newFunctionWithName:@"cs_bake_feather_atlas"] error:&err];
    id<MTLComputePipelineState> cpsS = [ctx.device newComputePipelineStateWithFunction:[blib newFunctionWithName:@"cs_bake_surface_atlas"] error:&err];
    if (!cpsF || !cpsS) { std::cerr << "ERROR: Failed to create atlas compute PSOs.\n"; return false; }

    ctx.featherAlbAlpha = makeAtlas2048(ctx.device);
    ctx.featherNrmH     = makeAtlas2048(ctx.device);
    ctx.featherRMA      = makeAtlas2048(ctx.device);
    ctx.surfaceAlbRough = makeAtlas2048(ctx.device);
    ctx.surfaceNrmAO    = makeAtlas2048(ctx.device);

    id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cmd computeCommandEncoder];
    MTLSize tg = MTLSizeMake(8, 8, 1), grid = MTLSizeMake(256, 256, 1);
    [ce setComputePipelineState:cpsF];
    [ce setTexture:ctx.featherAlbAlpha atIndex:0];
    [ce setTexture:ctx.featherNrmH atIndex:1];
    [ce setTexture:ctx.featherRMA atIndex:2];
    [ce dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    [ce setComputePipelineState:cpsS];
    [ce setTexture:ctx.surfaceAlbRough atIndex:0];
    [ce setTexture:ctx.surfaceNrmAO atIndex:1];
    [ce setTexture:ctx.featherRMA atIndex:2];
    [ce dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    [ce endEncoding];

    id<MTLBlitCommandEncoder> be = [cmd blitCommandEncoder];
    [be generateMipmapsForTexture:ctx.featherAlbAlpha];
    [be generateMipmapsForTexture:ctx.featherNrmH];
    [be generateMipmapsForTexture:ctx.featherRMA];
    [be generateMipmapsForTexture:ctx.surfaceAlbRough];
    [be generateMipmapsForTexture:ctx.surfaceNrmAO];
    [be endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    ctx.startupAtlasBakeMs = (cmd.GPUEndTime - cmd.GPUStartTime) * 1000.0;
    std::cout << "[Arena R6] Baked 5x 2048x2048 (11-mip) GPU Atlases in " << std::fixed << std::setprecision(2)
              << ctx.startupAtlasBakeMs << " ms\n";
    return true;
}

inline ArenaInstance makeIdentityInstance(Vec3 offset = {0, 0, 0}, float rotZ = 0.0f) {
    float c = std::cos(rotZ), s = std::sin(rotZ);
    ArenaInstance inst{};
    inst.row0 = {c, -s, 0.0f, offset.x};
    inst.row1 = {s,  c, 0.0f, offset.y};
    inst.row2 = {0.0f, 0.0f, 1.0f, offset.z};
    inst.tint_layer = {1.0f, 1.0f, 1.0f, 0.0f};
    inst.feather_meta = {0.0f, 0.0f, 515.0f, 0.5f};
    return inst;
}

inline ArenaInstance composeWorldInstance(const ArenaInstance& localInst, Vec3 roosterPos, float rotZ) {
    float c = std::cos(rotZ), s = std::sin(rotZ);
    auto rotVec = [&](float x, float y, float z) -> Vec3 { return {c * x - s * y, s * x + c * y, z}; };
    Vec3 col0 = rotVec(localInst.row0.x, localInst.row1.x, localInst.row2.x);
    Vec3 col1 = rotVec(localInst.row0.y, localInst.row1.y, localInst.row2.y);
    Vec3 col2 = rotVec(localInst.row0.z, localInst.row1.z, localInst.row2.z);
    Vec3 t    = rotVec(localInst.row0.w, localInst.row1.w, localInst.row2.w) + roosterPos;

    ArenaInstance out = localInst;
    out.row0 = {col0.x, col1.x, col2.x, t.x};
    out.row1 = {col0.y, col1.y, col2.y, t.y};
    out.row2 = {col0.z, col1.z, col2.z, t.z};
    Vec3 bn = rotVec(localInst.bodyNormal_ao.x, localInst.bodyNormal_ao.y, localInst.bodyNormal_ao.z);
    out.bodyNormal_ao = {bn, localInst.bodyNormal_ao.w};
    return out;
}

inline FrameUniforms makeStudioUniforms(
    const CameraSpec& cam, float aspect, int renderMode,
    bool enableShadow = true, float shadowHalfExtent = 0.65f, Vec3 shadowCenter = {0.0f, 0.02f, 0.26f},
    Vec3 bg = {0.13f, 0.14f, 0.16f}
) {
    Mat4 view = Mat4::lookAt(cam.eye, cam.target, cam.up);
    Mat4 proj = Mat4::perspectiveMetal(cam.fovDeg * (kPi / 180.0f), aspect, 0.02f, 35.0f);
    Vec3 keyDir = normalize({0.58f, -0.52f, 0.63f});
    Vec3 lightEye = shadowCenter + keyDir * (shadowHalfExtent * 3.0f);
    Mat4 lView = Mat4::lookAt(lightEye, shadowCenter, {0.0f, 0.0f, 1.0f});
    Mat4 lProj = Mat4::orthoMetal(-shadowHalfExtent, shadowHalfExtent, -shadowHalfExtent, shadowHalfExtent,
                                  0.05f, shadowHalfExtent * 6.5f);

    FrameUniforms u{};
    u.viewProj = Mat4::mul(proj, view);
    u.lightViewProj = Mat4::mul(lProj, lView);
    u.camPos_mode = {cam.eye, float(renderMode)};
    u.keyLightDir_int  = {keyDir, 2.45f};
    u.keyLightColor    = {1.00f, 0.95f, 0.87f, 1.05f};
    u.fillLightDir_int = {normalize({-0.65f, 0.48f, 0.58f}), 1.05f};
    u.fillLightColor   = {0.72f, 0.82f, 1.00f, enableShadow ? 1.0f : 0.0f};
    u.bgColor_time     = {bg, 0.0f};
    return u;
}

struct BenchScenarioResult {
    std::string id;
    int animalCount = 0, lod0Count = 0, lod1Count = 0, lod2Count = 0;
    uint64_t triCount = 0, featherCount = 0, gpuBufferBytes = 0;
    double genMs = 0.0, deformMs = 0.0;
    double gpuAvgMs = 0.0, gpuP95Ms = 0.0, gpuP99Ms = 0.0, gpuMaxMs = 0.0, fpsAvg = 0.0;
};

inline BenchScenarioResult runBenchmarkScenario(
    const ArenaContext& ctx, const RenderTarget& rt1080,
    const std::string& scenarioId, int animalCount, double baseGenMs
) {
    BenchScenarioResult res{};
    res.id = scenarioId;
    res.animalCount = animalCount;
    res.genMs = baseGenMs;

    CameraSpec cam = (animalCount == 1)
        ? CameraSpec{{0.88f, -0.56f, 0.44f}, {0.0f, 0.03f, 0.29f}, {0, 0, 1}, 36.0f}
        : (animalCount == 10)
        ? CameraSpec{{2.2f, -2.4f, 1.15f}, {0.0f, 0.6f, 0.28f}, {0, 0, 1}, 40.0f}
        : CameraSpec{{4.5f, -5.8f, 2.8f}, {0.0f, 3.2f, 0.28f}, {0, 0, 1}, 44.0f};

    float shHalf = (animalCount == 1) ? 0.65f : (animalCount == 10 ? 2.4f : 5.5f);
    Vec3 shCenter = (animalCount == 1) ? Vec3{0, 0.02f, 0.26f} : (animalCount == 10 ? Vec3{0, 0.6f, 0.28f} : Vec3{0, 3.2f, 0.28f});

    struct RoosterPlacement { Vec3 pos; float rotZ; int lod; };
    std::vector<RoosterPlacement> placements;
    placements.reserve(animalCount);

    int cols = (animalCount == 1) ? 1 : (animalCount == 10 ? 5 : 10);
    Rng rng(0xB34C01u + animalCount);
    for (int i = 0; i < animalCount; ++i) {
        int gx = i % cols, gy = i / cols;
        Vec3 pos = (animalCount == 1)
            ? Vec3{0.0f, 0.0f, 0.0f}
            : Vec3{(float(gx) - 0.5f * (cols - 1)) * 0.72f + rng.range(-0.08f, 0.08f),
                   float(gy) * 0.78f + rng.range(-0.08f, 0.08f), 0.0f};
        float dist = length(pos - cam.eye);
        int lod = (animalCount == 1) ? 0
                : (animalCount == 10) ? ((i == 0) ? 0 : (i < 4 ? 1 : 2))
                : ((dist < 3.6f) ? 0 : (dist < 6.8f ? 1 : 2));
        if (lod == 0) res.lod0Count++;
        else if (lod == 1) res.lod1Count++;
        else res.lod2Count++;
        placements.push_back({pos, rng.range(-0.7f, 0.7f), lod});
    }

    std::vector<ArenaInstance> bareInsts;
    bareInsts.reserve(animalCount);
    std::array<std::array<std::vector<ArenaInstance>, 8>, 3> instBuckets;

    auto tDefStart = std::chrono::steady_clock::now();
    for (const auto& rp : placements) {
        bareInsts.push_back(makeIdentityInstance(rp.pos, rp.rotZ));
        for (uint32_t tid = 0; tid < 8; ++tid) {
            const auto& src = ctx.plumage.gpuInstancesByTemplate[tid];
            int step = (rp.lod == 0) ? 1 : (rp.lod == 1 ? 2 : 3);
            for (size_t k = 0; k < src.size(); k += step)
                instBuckets[rp.lod][tid].push_back(composeWorldInstance(src[k], rp.pos, rp.rotZ));
        }
    }
    res.deformMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tDefStart).count();

    uint64_t totalBytes = ctx.bareGPU.vb.length + ctx.bareGPU.ib.length
                        + ctx.featherLibGPU.vb.length + ctx.featherLibGPU.ib.length
                        + 2048ULL * 2048ULL * 4ULL + 5ULL * 2048ULL * 2048ULL * 4ULL * 4ULL / 3ULL; // shadow + 5 mipmapped 2048px atlases
    id<MTLBuffer> bareInstBuf = [ctx.device newBufferWithBytes:bareInsts.data()
                                                       length:bareInsts.size() * sizeof(ArenaInstance)
                                                      options:MTLResourceStorageModeShared];
    totalBytes += bareInstBuf.length;

    struct IndirectBatch { id<MTLBuffer> instBuf; id<MTLBuffer> indirectArgs; };
    std::vector<IndirectBatch> batches;
    res.triCount = uint64_t(ctx.bareGPU.indexCount / 3) * uint64_t(animalCount);

    for (int lod = 0; lod < 3; ++lod) {
        for (uint32_t tid = 0; tid < 8; ++tid) {
            const auto& vec = instBuckets[lod][tid];
            if (vec.empty()) continue;
            const auto& slice = ctx.featherLib.slices[tid][lod];
            id<MTLBuffer> ibuf = [ctx.device newBufferWithBytes:vec.data()
                                                         length:vec.size() * sizeof(ArenaInstance)
                                                        options:MTLResourceStorageModeShared];
            MTLDrawIndexedPrimitivesIndirectArguments args{slice.indexCount, uint32_t(vec.size()), slice.indexOffset, 0, 0};
            id<MTLBuffer> abuf = [ctx.device newBufferWithBytes:&args length:sizeof(args) options:MTLResourceStorageModeShared];
            totalBytes += ibuf.length + abuf.length;
            res.triCount += uint64_t(slice.indexCount / 3) * uint64_t(vec.size());
            res.featherCount += vec.size();
            batches.push_back({ibuf, abuf});
        }
    }
    res.gpuBufferBytes = totalBytes;

    const int kWarmup = 30, kMeasured = 200;
    std::vector<double> gpuTimesMs;
    gpuTimesMs.reserve(kMeasured);
    FrameUniforms u = makeStudioUniforms(cam, 1920.0f / 1080.0f, 0, true, shHalf, shCenter);

    for (int f = 0; f < kWarmup + kMeasured; ++f) {
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];

            // Pass 1: 2048x2048 Directional Shadow Map Pass
            MTLRenderPassDescriptor* sp = [MTLRenderPassDescriptor renderPassDescriptor];
            sp.depthAttachment.texture = ctx.shadowMap;
            sp.depthAttachment.loadAction = MTLLoadActionClear;
            sp.depthAttachment.storeAction = MTLStoreActionStore;
            sp.depthAttachment.clearDepth = 1.0;
            id<MTLRenderCommandEncoder> senc = [cmd renderCommandEncoderWithDescriptor:sp];
            [senc setRenderPipelineState:ctx.shadowPSO];
            [senc setDepthStencilState:ctx.depthState];
            [senc setCullMode:MTLCullModeNone];
            [senc setVertexBytes:&u length:sizeof(FrameUniforms) atIndex:0];
            [senc setVertexBuffer:ctx.bareGPU.vb offset:0 atIndex:1];
            [senc setVertexBuffer:bareInstBuf offset:0 atIndex:2];
            [senc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:ctx.bareGPU.indexCount
                              indexType:MTLIndexTypeUInt32 indexBuffer:ctx.bareGPU.ib
                      indexBufferOffset:0 instanceCount:animalCount];
            [senc setVertexBuffer:ctx.featherLibGPU.vb offset:0 atIndex:1];
            for (const auto& b : batches) {
                [senc setVertexBuffer:b.instBuf offset:0 atIndex:2];
                [senc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexType:MTLIndexTypeUInt32
                                indexBuffer:ctx.featherLibGPU.ib indexBufferOffset:0
                             indirectBuffer:b.indirectArgs indirectBufferOffset:0];
            }
            [senc endEncoding];

            // Pass 2: Main 1920x1080 4x MSAA Bio-Shading Pass with PCF 3x3 Shadows
            MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = rt1080.msaaColor;
            rp.colorAttachments[0].resolveTexture = rt1080.resolveColor;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
            rp.colorAttachments[0].clearColor = MTLClearColorMake(0.36, 0.48, 0.64, 1.0);
            rp.depthAttachment.texture = rt1080.msaaDepth;
            rp.depthAttachment.loadAction = MTLLoadActionClear;
            rp.depthAttachment.storeAction = MTLStoreActionDontCare;
            rp.depthAttachment.clearDepth = 1.0;

            id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rp];
            [enc setRenderPipelineState:ctx.pso];
            [enc setDepthStencilState:ctx.depthState];
            [enc setCullMode:MTLCullModeNone];
            [enc setVertexBytes:&u length:sizeof(FrameUniforms) atIndex:0];
            [enc setFragmentBytes:&u length:sizeof(FrameUniforms) atIndex:0];
            [enc setFragmentTexture:ctx.shadowMap atIndex:0];
            [enc setFragmentTexture:ctx.featherAlbAlpha atIndex:1];
            [enc setFragmentTexture:ctx.featherNrmH atIndex:2];
            [enc setFragmentTexture:ctx.featherRMA atIndex:3];
            [enc setFragmentTexture:ctx.surfaceAlbRough atIndex:4];
            [enc setFragmentTexture:ctx.surfaceNrmAO atIndex:5];
            [enc setFragmentSamplerState:ctx.shadowSampler atIndex:0];
            [enc setFragmentSamplerState:ctx.anisoSampler atIndex:1];

            // Ground & sky
            [enc setVertexBuffer:ctx.groundGPU.vb offset:0 atIndex:1];
            [enc setVertexBuffer:ctx.bareIdentityInst offset:0 atIndex:2];
            [enc setFragmentBuffer:ctx.groundGPU.vb offset:0 atIndex:1];
            [enc setFragmentBuffer:ctx.bareIdentityInst offset:0 atIndex:2];
            [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:ctx.groundGPU.indexCount
                             indexType:MTLIndexTypeUInt32 indexBuffer:ctx.groundGPU.ib indexBufferOffset:0 instanceCount:1];

            [enc setVertexBuffer:ctx.bareGPU.vb offset:0 atIndex:1];
            [enc setVertexBuffer:bareInstBuf offset:0 atIndex:2];
            [enc setFragmentBuffer:ctx.bareGPU.vb offset:0 atIndex:1];
            [enc setFragmentBuffer:bareInstBuf offset:0 atIndex:2];
            [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:ctx.bareGPU.indexCount
                             indexType:MTLIndexTypeUInt32 indexBuffer:ctx.bareGPU.ib
                     indexBufferOffset:0 instanceCount:animalCount];

            [enc setVertexBuffer:ctx.featherLibGPU.vb offset:0 atIndex:1];
            [enc setFragmentBuffer:ctx.featherLibGPU.vb offset:0 atIndex:1];
            for (const auto& b : batches) {
                [enc setVertexBuffer:b.instBuf offset:0 atIndex:2];
                [enc setFragmentBuffer:b.instBuf offset:0 atIndex:2];
                [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexType:MTLIndexTypeUInt32
                               indexBuffer:ctx.featherLibGPU.ib indexBufferOffset:0
                            indirectBuffer:b.indirectArgs indirectBufferOffset:0];
            }
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (f >= kWarmup) {
                double ms = (cmd.GPUEndTime - cmd.GPUStartTime) * 1000.0;
                if (ms > 0.0) gpuTimesMs.push_back(ms);
            }
        }
    }

    if (!gpuTimesMs.empty()) {
        std::sort(gpuTimesMs.begin(), gpuTimesMs.end());
        res.gpuAvgMs = std::accumulate(gpuTimesMs.begin(), gpuTimesMs.end(), 0.0) / double(gpuTimesMs.size());
        res.gpuP95Ms = gpuTimesMs[size_t(0.95 * (gpuTimesMs.size() - 1))];
        res.gpuP99Ms = gpuTimesMs[size_t(0.99 * (gpuTimesMs.size() - 1))];
        res.gpuMaxMs = gpuTimesMs.back();
        res.fpsAvg   = 1000.0 / std::max(res.gpuAvgMs, 1e-4);
    }
    return res;
}

inline void writeBenchmarkJSON(
    const std::string& outPath, const char* deviceName, double startupAtlasBakeMs,
    const std::vector<BenchScenarioResult>& results
) {
    std::ofstream jf(outPath);
    jf << std::fixed << std::setprecision(4);
    jf << "{\n"
       << "  \"schema_version\": \"1.0.0\",\n"
       << "  \"gate\": \"G6_MEASURED_APPLE_M4_PRO\",\n"
       << "  \"hardware\": \"Apple M4 Pro, 24 GB\",\n"
       << "  \"metal_device\": \"" << deviceName << "\",\n"
       << "  \"resolution\": \"1920x1080\",\n"
       << "  \"msaa_samples\": 4,\n"
       << "  \"shadow_map\": \"2048x2048_PCF3x3\",\n"
       << "  \"gpu_baked_atlases\": \"5x_2048x2048_11mip_aniso16x\",\n"
       << "  \"startup_atlas_bake_ms\": " << startupAtlasBakeMs << ",\n"
       << "  \"warmup_frames\": 30,\n"
       << "  \"measured_frames\": 200,\n"
       << "  \"secondary_hardware_rtx3060ti\": \"untested_on_this_host\",\n"
       << "  \"scenarios\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        jf << "    {\n"
           << "      \"id\": \"" << r.id << "\",\n"
           << "      \"animal_count\": " << r.animalCount << ",\n"
           << "      \"lod_mix\": { \"lod0\": " << r.lod0Count << ", \"lod1\": " << r.lod1Count << ", \"lod2\": " << r.lod2Count << " },\n"
           << "      \"tri_count\": " << r.triCount << ",\n"
           << "      \"feather_count\": " << r.featherCount << ",\n"
           << "      \"gpu_buffer_bytes\": " << r.gpuBufferBytes << ",\n"
           << "      \"gen_ms\": " << r.genMs << ",\n"
           << "      \"deform_ms\": " << r.deformMs << ",\n"
           << "      \"gpu_frame_ms_avg\": " << r.gpuAvgMs << ",\n"
           << "      \"p95\": " << r.gpuP95Ms << ",\n"
           << "      \"p99\": " << r.gpuP99Ms << ",\n"
           << "      \"max\": " << r.gpuMaxMs << ",\n"
           << "      \"fps_avg\": " << r.fpsAvg << "\n"
           << "    }" << (i + 1 < results.size() ? "," : "") << "\n";
        std::cout << "[G6] " << r.id << " (" << r.animalCount << " roosters): tris=" << r.triCount
                  << " feathers=" << r.featherCount << " gpu_avg=" << r.gpuAvgMs
                  << "ms p95=" << r.gpuP95Ms << "ms p99=" << r.gpuP99Ms << "ms fps=" << r.fpsAvg << "\n";
    }
    jf << "  ]\n}\n";
}

} // namespace arena
