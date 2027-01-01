// Bob Neural Engine (.nnet v1) — Apple M4 Pro Metal GPU Benchmark & PBR Renderer
// Compares FP32 vs FP16 vs .nnet Block-16 INT8 + groupshared + dot4add_i8packed (dp4a)
// at 1920x1080 (2,073,600 px) and renders hero PBR + FP32-vs-INT8 diff PNGs.
// License: MIT / Apache-2.0. Compile: clang++ -std=c++23 -ObjC++ -O2 -Wall -Wextra.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../arena/arena_geom.hpp"
#include "../arena/arena_image.hpp"
#include "nnet_host_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct NNetDispatchArgs { uint32_t width, height, loop_k, hash_base_res; float tile_m, strength, seed_phase, _pad0; };
struct NNetPbrOut { simd::float4 alb_rough, nxy_h_ao; };
struct RenderUniforms { simd::float4x4 view_proj, light_view_proj, model; simd::float4 camera_pos, light_dir, light_color; simd::uint4 flags; simd::float4 disp_cfg; };
struct BakeNNetParams { uint32_t tex_size, nn_w, nn_h, seed; float tile_m, h_min, inv_span, nn_strength; };
struct BenchStats { double min_ms = 0.0, median_ms = 0.0, mean_ms = 0.0; size_t vram_bytes = 0; };

static BenchStats run_kernel_bench(
    id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> pso,
    const NNetDispatchArgs& args,
    uint32_t args_idx,
    id<MTLBuffer> weights_buf,
    uint32_t weights_idx,
    id<MTLBuffer> out_buf,
    uint32_t out_idx,
    size_t weight_bytes,
    int warmup,
    int iters
) {
    MTLSize tg = MTLSizeMake(16, 16, 1);
    MTLSize tgs = MTLSizeMake((args.width + 15u) / 16u, (args.height + 15u) / 16u, 1);
    auto dispatch_one = [&]() -> double {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBytes:&args length:sizeof(NNetDispatchArgs) atIndex:args_idx];
        [enc setBuffer:weights_buf offset:0 atIndex:weights_idx];
        [enc setBuffer:out_buf offset:0 atIndex:out_idx];
        [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };
    for (int i = 0; i < warmup; ++i) (void)dispatch_one();
    std::vector<double> samples;
    samples.reserve((size_t)iters);
    double sum = 0.0;
    for (int i = 0; i < iters; ++i) {
        double ms = dispatch_one();
        samples.push_back(ms);
        sum += ms;
    }
    std::sort(samples.begin(), samples.end());
    BenchStats st;
    st.min_ms = samples.front();
    st.median_ms = samples[samples.size() / 2];
    st.mean_ms = sum / (double)samples.size();
    st.vram_bytes = weight_bytes;
    return st;
}

static RenderUniforms make_render_uniforms(simd::float3 eye, simd::float3 target, float fov_deg, simd::float3 light_dir, bool is_floor, float tile_m = 1.35f) {
    RenderUniforms u = {};
    float aspect = (float)kWidth / (float)kHeight;
    u.view_proj = simd_mul(mat_perspective(fov_deg, aspect, 0.05f, 25.0f), mat_look_at(eye, target, f3(0, 1, 0)));
    simd::float3 L = simd::normalize(light_dir);
    u.light_view_proj = simd_mul(mat_ortho(-1.85f, 1.85f, -1.55f, 1.55f, 0.5f, 10.0f), mat_look_at(L * 4.5f, f3(0.0f, 0.35f, -0.05f), f3(0, 1, 0)));
    u.model = mat_identity();
    u.camera_pos = simd::make_float4(eye.x, eye.y, eye.z, 1.20f);
    u.light_dir = simd::make_float4(L.x, L.y, L.z, 5.8f);
    u.light_color = simd::make_float4(1.0f, 0.92f, 0.81f, 0.46f);
    u.flags = simd::make_uint4(is_floor ? 1u : 0u, 1u, 0u, 0u);
    u.disp_cfg = simd::make_float4(0.0f, tile_m, 1.0f / aspect, std::tan(fov_deg * 0.5f * 3.14159265f / 180.0f));
    return u;
}

static std::string fmt_f(double v, int prec) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

int main(int argc, const char** argv) {
    @autoreleasepool {
        std::string work_dir = "/tmp/bob-runs/nnet-slang";
        std::string showcase_dir = "/tmp/bob-runs/nnet-slang";
        std::string model_name = "oak_pilot_k2";
        int iters = 30;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--work-dir" && i + 1 < argc) work_dir = argv[++i];
            else if (a == "--showcase-dir" && i + 1 < argc) showcase_dir = argv[++i];
            else if (a == "--model" && i + 1 < argc) model_name = argv[++i];
            else if (a == "--iters" && i + 1 < argc) iters = bob_nnet::parse_iters_arg(argv[++i]);
        }
        fs::create_directories(work_dir);
        fs::create_directories(showcase_dir);

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { std::cerr << "ERROR: No Metal GPU.\n"; return 1; }
        std::cout << "[nnet-slang] GPU: " << dev.name.UTF8String << " @ " << kWidth << "x" << kHeight << "\n";

        auto loadLib = [&](const std::string& p) -> id<MTLLibrary> {
            NSError* err = nil;
            NSURL* u = [NSURL fileURLWithPath:[NSString stringWithUTF8String:p.c_str()]];
            id<MTLLibrary> lib = [dev newLibraryWithURL:u error:&err];
            if (!lib) { std::cerr << "ERROR loading metallib: " << p << "\n"; std::exit(1); }
            return lib;
        };
        auto makeCS = [&](id<MTLLibrary> lib, NSString* name) -> id<MTLComputePipelineState> {
            NSError* err = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];
            if (!pso) { std::cerr << "ERROR PSO: " << name.UTF8String << "\n"; std::exit(1); }
            return pso;
        };

        id<MTLLibrary> decLib = loadLib(work_dir + "/nnet_decoder.metallib");
        id<MTLLibrary> renLib = loadLib(work_dir + "/nnet_pbr_render.metallib");
        id<MTLComputePipelineState> psoInt8 = makeCS(decLib, @"cs_nnet_eval_int8_dp4a");
        id<MTLComputePipelineState> psoFp32 = makeCS(decLib, @"cs_nnet_eval_fp32");
        id<MTLComputePipelineState> psoFp16 = makeCS(decLib, @"cs_nnet_eval_fp16");
        id<MTLComputePipelineState> psoBake = makeCS(renLib, @"cs_bake_granite_nnet_cache");

        const std::string nnetPath = work_dir + "/" + model_name + ".nnet";
        const std::string fp32Path = work_dir + "/" + model_name + ".fp32.bin";
        const std::string fp16Path = work_dir + "/" + model_name + ".fp16.bin";
        auto rawNnet = bob_nnet::read_binary_file(nnetPath);
        auto rawFp32 = bob_nnet::read_binary_file(fp32Path);
        auto rawFp16 = bob_nnet::read_binary_file(fp16Path);
        bob_nnet::validate_nnet_blob(rawNnet, nnetPath);
        bob_nnet::validate_fp32_weights(rawFp32, fp32Path);
        bob_nnet::validate_fp16_weights(rawFp16, fp16Path);

        id<MTLBuffer> bufNnet = [dev newBufferWithBytes:rawNnet.data() length:rawNnet.size() options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufFp32 = [dev newBufferWithBytes:rawFp32.data() length:rawFp32.size() options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufFp16 = [dev newBufferWithBytes:rawFp16.data() length:rawFp16.size() options:MTLResourceStorageModeShared];

        const size_t totalPx = (size_t)kWidth * kHeight;
        id<MTLBuffer> outInt8 = [dev newBufferWithLength:totalPx * sizeof(NNetPbrOut) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> outFp32 = [dev newBufferWithLength:totalPx * sizeof(NNetPbrOut) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> outFp16 = [dev newBufferWithLength:totalPx * sizeof(NNetPbrOut) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> readInt8 = [dev newBufferWithLength:totalPx * sizeof(NNetPbrOut) options:MTLResourceStorageModeShared];
        id<MTLBuffer> readFp32 = [dev newBufferWithLength:totalPx * sizeof(NNetPbrOut) options:MTLResourceStorageModeShared];

        id<MTLCommandQueue> queue = [dev newCommandQueue];
        NNetDispatchArgs dargs = { kWidth, kHeight, 2u, 16u, kCacheTileM, 0.88f, 0.0f, 0.0f };
        NNetDispatchArgs targs = { 128u, 128u, 2u, 16u, kCacheTileM, 0.88f, 0.0f, 0.0f };

        BenchStats tileFp32 = run_kernel_bench(queue, psoFp32, targs, 3u, bufFp32, 4u, outFp32, 5u, rawFp32.size(), 5, iters);
        BenchStats tileFp16 = run_kernel_bench(queue, psoFp16, targs, 6u, bufFp16, 7u, outFp16, 8u, rawFp16.size(), 5, iters);
        BenchStats tileInt8 = run_kernel_bench(queue, psoInt8, targs, 0u, bufNnet, 1u, outInt8, 2u, rawNnet.size(), 5, iters);

        BenchStats stFp32 = run_kernel_bench(queue, psoFp32, dargs, 3u, bufFp32, 4u, outFp32, 5u, rawFp32.size(), 5, iters);
        BenchStats stFp16 = run_kernel_bench(queue, psoFp16, dargs, 6u, bufFp16, 7u, outFp16, 8u, rawFp16.size(), 5, iters);
        BenchStats stInt8 = run_kernel_bench(queue, psoInt8, dargs, 0u, bufNnet, 1u, outInt8, 2u, rawNnet.size(), 5, iters);

        // Copy private GPU outputs once to shared buffers for exact RMSE verification
        {
            id<MTLCommandBuffer> cbc = [queue commandBuffer];
            id<MTLBlitCommandEncoder> bc = [cbc blitCommandEncoder];
            [bc copyFromBuffer:outFp32 sourceOffset:0 toBuffer:readFp32 destinationOffset:0 size:totalPx * sizeof(NNetPbrOut)];
            [bc copyFromBuffer:outInt8 sourceOffset:0 toBuffer:readInt8 destinationOffset:0 size:totalPx * sizeof(NNetPbrOut)];
            [bc endEncoding];
            [cbc commit]; [cbc waitUntilCompleted];
        }

        // Compute exact GPU RMSE (FP32 vs INT8) and NaN/Inf check across all 1920x1080x8 floats
        const auto* pFp32 = reinterpret_cast<const float*>(readFp32.contents);
        const auto* pInt8 = reinterpret_cast<const float*>(readInt8.contents);
        const size_t totalFloats = totalPx * 8;
        double sqErr = 0.0, maxErr = 0.0;
        uint64_t nanInf = 0;
        for (size_t i = 0; i < totalFloats; ++i) {
            float a = pFp32[i], b = pInt8[i];
            if (!std::isfinite(a) || !std::isfinite(b)) { ++nanInf; continue; }
            double d = std::abs((double)a - (double)b);
            sqErr += d * d;
            if (d > maxErr) maxErr = d;
        }
        double gpuRmse = std::sqrt(sqErr / (double)totalFloats);
        double speedupVsFp32 = stFp32.median_ms / std::max(stInt8.median_ms, 1e-6);
        double speedupVsFp16 = stFp16.median_ms / std::max(stInt8.median_ms, 1e-6);

        std::cout << "[bench pbr-tile 128x128 -> 1080p] FP32=" << fmt_f(tileFp32.median_ms, 3) << "ms | FP16=" << fmt_f(tileFp16.median_ms, 3)
                  << "ms | INT8+dp4a+gs=" << fmt_f(tileInt8.median_ms, 3) << "ms\n";
        std::cout << "[bench full 1080p] FP32=" << fmt_f(stFp32.median_ms, 3) << "ms (" << (stFp32.vram_bytes / 1024.0) << " KB)"
                  << " | FP16=" << fmt_f(stFp16.median_ms, 3) << "ms (" << (stFp16.vram_bytes / 1024.0) << " KB)"
                  << " | INT8+dp4a+gs=" << fmt_f(stInt8.median_ms, 3) << "ms (" << (stInt8.vram_bytes / 1024.0) << " KB)"
                  << " | speedup=" << fmt_f(speedupVsFp32, 2) << "x vs FP32"
                  << " | RMSE=" << fmt_f(gpuRmse, 6) << " | NaN/Inf=" << nanInf << "\n";

        // Build PBR render pipelines
        auto makeRPSO = [&](NSString* vs, NSString* fs, bool hasColor) -> id<MTLRenderPipelineState> {
            NSError* err = nil;
            MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
            d.vertexFunction = [renLib newFunctionWithName:vs];
            if (fs) d.fragmentFunction = [renLib newFunctionWithName:fs];
            if (hasColor) d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
            if (!p) { std::cerr << "Render PSO error\n"; std::exit(1); }
            return p;
        };
        id<MTLRenderPipelineState> psoShadow = makeRPSO(@"vs_shadow", nil, false);
        id<MTLRenderPipelineState> psoPbr    = makeRPSO(@"vs_pbr", @"fs_pbr", true);
        id<MTLRenderPipelineState> psoSky    = makeRPSO(@"vs_sky", @"fs_sky", true);

        MTLDepthStencilDescriptor* dsD = [MTLDepthStencilDescriptor new];
        dsD.depthCompareFunction = MTLCompareFunctionLessEqual; dsD.depthWriteEnabled = YES;
        id<MTLDepthStencilState> depthState = [dev newDepthStencilStateWithDescriptor:dsD];
        dsD.depthWriteEnabled = NO;
        id<MTLDepthStencilState> depthSky = [dev newDepthStencilStateWithDescriptor:dsD];

        MTLSamplerDescriptor* aSD = [MTLSamplerDescriptor new];
        aSD.minFilter = aSD.magFilter = MTLSamplerMinMagFilterLinear; aSD.mipFilter = MTLSamplerMipFilterLinear;
        aSD.maxAnisotropy = 8; aSD.sAddressMode = aSD.tAddressMode = MTLSamplerAddressModeRepeat;
        id<MTLSamplerState> anisoSamp = [dev newSamplerStateWithDescriptor:aSD];
        MTLSamplerDescriptor* sSD = [MTLSamplerDescriptor new];
        sSD.minFilter = sSD.magFilter = MTLSamplerMinMagFilterNearest;
        sSD.sAddressMode = sSD.tAddressMode = MTLSamplerAddressModeClampToEdge;
        id<MTLSamplerState> shadowSamp = [dev newSamplerStateWithDescriptor:sSD];

        auto makeTex = [&](MTLPixelFormat fmt, uint32_t w, uint32_t h, bool mips, MTLTextureUsage usage, MTLStorageMode sm) -> id<MTLTexture> {
            MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:mips];
            if (mips) td.mipmapLevelCount = kCacheMipCount;
            td.usage = usage; td.storageMode = sm;
            return [dev newTextureWithDescriptor:td];
        };

        id<MTLTexture> colorTex = makeTex(MTLPixelFormatRGBA8Unorm, kWidth, kHeight, false, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, MTLStorageModeShared);
        id<MTLTexture> depthTex = makeTex(MTLPixelFormatDepth32Float, kWidth, kHeight, false, MTLTextureUsageRenderTarget, MTLStorageModePrivate);
        id<MTLTexture> shadowTex = makeTex(MTLPixelFormatDepth32Float, kShadowSize, kShadowSize, false, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, MTLStorageModePrivate);
        id<MTLTexture> cacheAlb = makeTex(MTLPixelFormatRGBA16Float, kCacheTexSize, kCacheTexSize, true, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, MTLStorageModePrivate);
        id<MTLTexture> cacheSg = makeTex(MTLPixelFormatRGBA16Float, kCacheTexSize, kCacheTexSize, true, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, MTLStorageModePrivate);
        id<MTLTexture> cacheH = makeTex(MTLPixelFormatR16Float, kCacheTexSize, kCacheTexSize, true, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, MTLStorageModePrivate);

        // Natural sculpted weathered granite/basalt boulder outcrop on sunlit stone terrain (0 clipping, 0 boxes)
        auto rockDisp = [](simd::float3 p) -> float {
            return 0.11f * std::sin(p.x * 3.1f + 0.4f) * std::cos(p.z * 2.7f - 0.3f)
                 + 0.07f * std::sin(p.y * 4.3f - p.x * 2.9f)
                 + 0.045f * std::cos(p.x * 7.2f + p.z * 6.4f + p.y * 5.1f)
                 + 0.022f * std::sin(p.x * 13.0f - p.y * 11.5f + p.z * 9.8f);
        };
        auto appendBoulder = [&](CpuMesh& dst, simd::float3 center, simd::float3 radii) {
            CpuMesh s = make_sphere(1.0f, 96, 48);
            uint32_t base = (uint32_t)dst.vertices.size();
            for (auto& v : s.vertices) {
                simd::float3 d = simd::normalize(v.pos_u.xyz);
                float r = 1.0f + rockDisp(d * 1.4f + center);
                simd::float3 wp = center + f3(d.x * radii.x * r, d.y * radii.y * r, d.z * radii.z * r);
                // Recompute organic rock normal via finite diff
                float eps = 0.02f;
                float rx = (rockDisp((d + f3(eps, 0, 0)) * 1.4f + center) - r + 1.0f) / eps;
                float ry = (rockDisp((d + f3(0, eps, 0)) * 1.4f + center) - r + 1.0f) / eps;
                float rz = (rockDisp((d + f3(0, 0, eps)) * 1.4f + center) - r + 1.0f) / eps;
                simd::float3 wn = simd::normalize(f3(d.x / radii.x - rx * 0.45f, d.y / radii.y - ry * 0.45f, d.z / radii.z - rz * 0.45f));
                simd::float3 wt = simd::normalize(simd::cross(std::abs(wn.y) > 0.9f ? f3(1, 0, 0) : f3(0, 1, 0), wn));
                dst.vertices.push_back({ simd::make_float4(wp.x, wp.y, wp.z, wp.x * 1.1f + wp.z * 0.35f), simd::make_float4(wn.x, wn.y, wn.z, wp.y * 1.1f + wp.z * 0.75f), simd::make_float4(wt.x, wt.y, wt.z, 1.0f) });
            }
            for (uint32_t idx : s.indices) dst.indices.push_back(base + idx);
        };
        CpuMesh heroCpu = make_grid_plane(6.0f, 6.0f, 96, 96, true);
        for (auto& v : heroCpu.vertices) {
            float h = 0.06f * std::sin(v.pos_u.x * 2.1f) * std::cos(v.pos_u.z * 1.9f) + 0.025f * std::cos(v.pos_u.x * 5.3f + v.pos_u.z * 4.7f);
            v.pos_u.y += h;
        }
        appendBoulder(heroCpu, f3( 0.02f, 0.20f, -0.08f), f3(0.56f, 0.34f, 0.46f));
        appendBoulder(heroCpu, f3(-0.52f, 0.14f,  0.14f), f3(0.36f, 0.25f, 0.30f));
        appendBoulder(heroCpu, f3( 0.56f, 0.14f,  0.12f), f3(0.34f, 0.22f, 0.30f));
        id<MTLBuffer> heroV = [dev newBufferWithBytes:heroCpu.vertices.data() length:heroCpu.vertices.size() * sizeof(VertexIn) options:MTLResourceStorageModeShared];
        id<MTLBuffer> heroI = [dev newBufferWithBytes:heroCpu.indices.data() length:heroCpu.indices.size() * sizeof(uint32_t) options:MTLResourceStorageModeShared];

        auto renderHeroWithNeuralBuf = [&](id<MTLBuffer> nnFieldBuf) -> std::vector<uint8_t> {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
            BakeNNetParams bp = { kCacheTexSize, kWidth, kHeight, kSeed, kCacheTileM, -0.0110f, 1.0f / 0.0180f, 1.0f };
            [ce setComputePipelineState:psoBake];
            [ce setBytes:&bp length:sizeof(BakeNNetParams) atIndex:7];
            [ce setBuffer:nnFieldBuf offset:0 atIndex:8];
            [ce setTexture:cacheAlb atIndex:0];
            [ce setTexture:cacheSg atIndex:1];
            [ce setTexture:cacheH atIndex:2];
            [ce dispatchThreads:MTLSizeMake(kCacheTexSize, kCacheTexSize, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [ce endEncoding];

            id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
            [be generateMipmapsForTexture:cacheAlb];
            [be generateMipmapsForTexture:cacheSg];
            [be generateMipmapsForTexture:cacheH];
            [be endEncoding];

            // Natural outdoor DSLR framing of sunlit weathered granite basalt outcrop
            simd::float3 eye = f3(0.30f, 0.54f, 1.14f), tgt = f3(0.00f, 0.16f, -0.04f);
            simd::float3 sun = simd::normalize(f3(0.79f, 0.38f, 0.46f));
            RenderUniforms uHero = make_render_uniforms(eye, tgt, 32.5f, sun, false, kCacheTileM);

            MTLRenderPassDescriptor* sp = [MTLRenderPassDescriptor renderPassDescriptor];
            sp.depthAttachment.texture = shadowTex; sp.depthAttachment.loadAction = MTLLoadActionClear;
            sp.depthAttachment.storeAction = MTLStoreActionStore; sp.depthAttachment.clearDepth = 1.0;
            id<MTLRenderCommandEncoder> se = [cb renderCommandEncoderWithDescriptor:sp];
            [se setRenderPipelineState:psoShadow]; [se setDepthStencilState:depthState];
            [se setFrontFacingWinding:MTLWindingCounterClockwise]; [se setCullMode:MTLCullModeBack];
            [se setVertexBytes:&uHero length:sizeof(RenderUniforms) atIndex:10];
            [se setVertexBuffer:heroV offset:0 atIndex:11];
            [se drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:heroCpu.indices.size() indexType:MTLIndexTypeUInt32 indexBuffer:heroI indexBufferOffset:0];
            [se endEncoding];

            MTLRenderPassDescriptor* mp = [MTLRenderPassDescriptor renderPassDescriptor];
            mp.colorAttachments[0].texture = colorTex; mp.colorAttachments[0].loadAction = MTLLoadActionClear;
            mp.colorAttachments[0].storeAction = MTLStoreActionStore; mp.colorAttachments[0].clearColor = MTLClearColorMake(0.18, 0.28, 0.44, 1.0);
            mp.depthAttachment.texture = depthTex; mp.depthAttachment.loadAction = MTLLoadActionClear;
            mp.depthAttachment.storeAction = MTLStoreActionDontCare; mp.depthAttachment.clearDepth = 1.0;
            id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:mp];
            [re setRenderPipelineState:psoPbr]; [re setDepthStencilState:depthState];
            [re setFrontFacingWinding:MTLWindingCounterClockwise]; [re setCullMode:MTLCullModeBack];
            [re setFragmentTexture:cacheAlb atIndex:3]; [re setFragmentTexture:cacheSg atIndex:4];
            [re setFragmentTexture:cacheH atIndex:5]; [re setFragmentSamplerState:anisoSamp atIndex:0];
            [re setFragmentTexture:shadowTex atIndex:6]; [re setFragmentSamplerState:shadowSamp atIndex:1];
            [re setVertexBytes:&uHero length:sizeof(RenderUniforms) atIndex:12];
            [re setVertexBuffer:heroV offset:0 atIndex:13];
            [re setFragmentBytes:&uHero length:sizeof(RenderUniforms) atIndex:14];
            [re drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:heroCpu.indices.size() indexType:MTLIndexTypeUInt32 indexBuffer:heroI indexBufferOffset:0];

            [re setRenderPipelineState:psoSky]; [re setDepthStencilState:depthSky]; [re setCullMode:MTLCullModeNone];
            [re setFragmentBytes:&uHero length:sizeof(RenderUniforms) atIndex:9];
            [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [re endEncoding];

            [cb commit]; [cb waitUntilCompleted];
            std::vector<uint8_t> img((size_t)kWidth * kHeight * 4);
            [colorTex getBytes:img.data() bytesPerRow:kWidth * 4 fromRegion:MTLRegionMake2D(0, 0, kWidth, kHeight) mipmapLevel:0];
            return img;
        };

        auto imgInt8 = renderHeroWithNeuralBuf(outInt8);
        auto imgFp32 = renderHeroWithNeuralBuf(outFp32);
        save_rgba_png(showcase_dir + "/nnet_01_pilot_pbr_1080p.png", imgInt8.data(), kWidth, kHeight);

        // Compose side-by-side FP32 vs INT8 + 20x Diff panel (1920x1080)
        std::vector<uint8_t> cmp((size_t)kWidth * kHeight * 4, 255);
        uint32_t split1 = 640, split2 = 1280;
        for (uint32_t y = 0; y < kHeight; ++y) {
            for (uint32_t x = 0; x < kWidth; ++x) {
                size_t dstIdx = ((size_t)y * kWidth + x) * 4;
                if (x == split1 || x == split1 + 1 || x == split2 || x == split2 + 1) {
                    cmp[dstIdx] = 240; cmp[dstIdx + 1] = 240; cmp[dstIdx + 2] = 240; cmp[dstIdx + 3] = 255;
                    continue;
                }
                uint32_t sx = (x < split1) ? (x + 320) : ((x < split2) ? (x - split1 + 320) : (x - split2 + 320));
                size_t srcIdx = ((size_t)y * kWidth + std::min(sx, kWidth - 1)) * 4;
                if (x < split1) {
                    std::memcpy(&cmp[dstIdx], &imgFp32[srcIdx], 4);
                } else if (x < split2) {
                    std::memcpy(&cmp[dstIdx], &imgInt8[srcIdx], 4);
                } else {
                    int dr = std::abs((int)imgFp32[srcIdx] - (int)imgInt8[srcIdx]);
                    int dg = std::abs((int)imgFp32[srcIdx + 1] - (int)imgInt8[srcIdx + 1]);
                    int db = std::abs((int)imgFp32[srcIdx + 2] - (int)imgInt8[srcIdx + 2]);
                    int amp = std::min(255, (dr + dg + db) * 12);
                    cmp[dstIdx + 0] = (uint8_t)amp;
                    cmp[dstIdx + 1] = (uint8_t)std::min(255, amp / 2);
                    cmp[dstIdx + 2] = (uint8_t)(24 + (255 - amp) / 6);
                    cmp[dstIdx + 3] = 255;
                }
            }
        }
        draw_label_badge(cmp, kWidth, kHeight, 16, 16, "FP32 " + fmt_f(stFp32.median_ms, 2) + "MS " + fmt_f(stFp32.vram_bytes / 1024.0, 1) + "KB", 2);
        draw_label_badge(cmp, kWidth, kHeight, split1 + 16, 16, "INT8 DP4A " + fmt_f(stInt8.median_ms, 2) + "MS " + fmt_f(stInt8.vram_bytes / 1024.0, 1) + "KB", 2);
        draw_label_badge(cmp, kWidth, kHeight, split2 + 16, 16, "DIFF 12X RMSE " + fmt_f(gpuRmse, 4), 2);
        save_rgba_png(showcase_dir + "/nnet_02_fp32_vs_int8_diff.png", cmp.data(), kWidth, kHeight);

        const std::string jsonPath = work_dir + "/bench_m4_1080p.json";
        std::ofstream jf(jsonPath);
        if (!jf.is_open()) {
            std::cerr << "ERROR: cannot open JSON output " << jsonPath << "\n";
            return 1;
        }
        jf << "{\n"
           << "  \"gpu\": \"" << dev.name.UTF8String << "\",\n"
           << "  \"resolution\": \"" << kWidth << "x" << kHeight << "\",\n"
           << "  \"tile128_fp32_median_ms\": " << fmt_f(tileFp32.median_ms, 4) << ",\n"
           << "  \"tile128_fp16_median_ms\": " << fmt_f(tileFp16.median_ms, 4) << ",\n"
           << "  \"tile128_int8_dp4a_median_ms\": " << fmt_f(tileInt8.median_ms, 4) << ",\n"
           << "  \"fp32_median_ms\": " << fmt_f(stFp32.median_ms, 4) << ",\n"
           << "  \"fp32_min_ms\": " << fmt_f(stFp32.min_ms, 4) << ",\n"
           << "  \"fp32_vram_bytes\": " << stFp32.vram_bytes << ",\n"
           << "  \"fp16_median_ms\": " << fmt_f(stFp16.median_ms, 4) << ",\n"
           << "  \"fp16_min_ms\": " << fmt_f(stFp16.min_ms, 4) << ",\n"
           << "  \"fp16_vram_bytes\": " << stFp16.vram_bytes << ",\n"
           << "  \"int8_dp4a_median_ms\": " << fmt_f(stInt8.median_ms, 4) << ",\n"
           << "  \"int8_dp4a_min_ms\": " << fmt_f(stInt8.min_ms, 4) << ",\n"
           << "  \"int8_dp4a_vram_bytes\": " << stInt8.vram_bytes << ",\n"
           << "  \"speedup_vs_fp32\": " << fmt_f(speedupVsFp32, 3) << ",\n"
           << "  \"speedup_vs_fp16\": " << fmt_f(speedupVsFp16, 3) << ",\n"
           << "  \"vram_saving_vs_fp32_pct\": " << fmt_f((1.0 - (double)stInt8.vram_bytes / (double)stFp32.vram_bytes) * 100.0, 2) << ",\n"
           << "  \"gpu_fp32_vs_int8_rmse\": " << fmt_f(gpuRmse, 6) << ",\n"
           << "  \"gpu_max_abs_err\": " << fmt_f(maxErr, 6) << ",\n"
           << "  \"nan_inf_count\": " << nanInf << "\n"
           << "}\n";
        jf.flush();
        if (!jf.good()) {
            std::cerr << "ERROR: failed writing JSON output " << jsonPath << "\n";
            return 1;
        }
    }
    return 0;
}
