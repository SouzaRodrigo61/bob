// =============================================================================
// Aethera Procedural Material Surface Research — Worker F
// Standalone Apple M4 Pro Metal Material Arena & GPU Performance Benchmark
// =============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "arena_geom.hpp"
#include "arena_image.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct GpuMesh {
    id<MTLBuffer> src_verts = nil;
    id<MTLBuffer> dst_verts = nil;
    id<MTLBuffer> indices   = nil;
    uint32_t      vertex_count = 0;
    uint32_t      index_count  = 0;
    size_t        allocated_bytes = 0;
};

static GpuMesh upload_mesh(id<MTLDevice> dev, const CpuMesh& cpu) {
    GpuMesh gm;
    gm.vertex_count = (uint32_t)cpu.vertices.size();
    gm.index_count  = (uint32_t)cpu.indices.size();
    gm.src_verts = [dev newBufferWithBytes:cpu.vertices.data() length:cpu.vertices.size() * sizeof(VertexIn) options:MTLResourceStorageModeShared];
    gm.dst_verts = [dev newBufferWithLength:cpu.vertices.size() * sizeof(DisplacedVertex) options:MTLResourceStorageModePrivate];
    gm.indices   = [dev newBufferWithBytes:cpu.indices.data() length:cpu.indices.size() * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    gm.allocated_bytes = gm.src_verts.allocatedSize + gm.dst_verts.allocatedSize + gm.indices.allocatedSize;
    return gm;
}

struct CameraPreset { std::string name; simd::float3 eye; simd::float3 target; float fov_deg; };

struct PerfStats {
    double avg_ms = 0, p50_ms = 0, p95_ms = 0, p99_ms = 0, max_ms = 0, min_ms = 0;
    uint64_t rendered_pixels = 0;
    double actual_coverage_pct = 0, avg_field_evals_per_px = 0, avg_cache_lookups_per_px = 0, avg_pom_steps_per_px = 0;
    size_t vram_bytes = 0;
};

static double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = (p / 100.0) * (double)(v.size() - 1);
    size_t lo = (size_t)std::floor(idx), hi = (size_t)std::ceil(idx);
    return v[lo] * (1.0 - (idx - (double)lo)) + v[hi] * (idx - (double)lo);
}

int main(int argc, const char** argv) {
    @autoreleasepool {
        std::string metallib_path = "/tmp/bob-runs/surface-arena/arena.metallib";
        std::string out_dir       = "/tmp/bob-runs/surface-arena";
        bool run_renders = true, run_bench = true;

        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--metallib" && i + 1 < argc) metallib_path = argv[++i];
            else if (arg == "--out" && i + 1 < argc) out_dir = argv[++i];
            else if (arg == "--bench-only") run_renders = false;
            else if (arg == "--renders-only") run_bench = false;
        }

        fs::create_directories(out_dir + "/renders");
        fs::create_directories(out_dir + "/seq_light");
        fs::create_directories(out_dir + "/seq_cam60");

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) { std::cerr << "ERROR: No Metal GPU device found.\n"; return 1; }
        std::cout << "[Arena] GPU: " << device.name.UTF8String
                  << " | UnifiedMem: " << (device.hasUnifiedMemory ? "YES" : "NO")
                  << " | MaxWorkingSet: " << (device.recommendedMaxWorkingSetSize / (1024 * 1024)) << " MB\n";

        NSError* err = nil;
        NSURL* libURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib_path.c_str()]];
        id<MTLLibrary> library = [device newLibraryWithURL:libURL error:&err];
        if (!library) { std::cerr << "ERROR loading metallib\n"; return 1; }

        auto makeCompute = [&](NSString* name) -> id<MTLComputePipelineState> {
            NSError* e = nil;
            id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:[library newFunctionWithName:name] error:&e];
            if (!pso) { std::cerr << "PSO error: " << name.UTF8String << "\n"; std::exit(1); }
            return pso;
        };

        id<MTLComputePipelineState> psoBakeMip0   = makeCompute(@"cs_bake_cache_mip0");
        id<MTLComputePipelineState> psoDownsample = makeCompute(@"cs_downsample_max_mip");
        id<MTLComputePipelineState> psoDisplace   = makeCompute(@"cs_displace_mesh");

        MTLRenderPipelineDescriptor* shadowDesc = [MTLRenderPipelineDescriptor new];
        shadowDesc.vertexFunction = [library newFunctionWithName:@"vs_shadow"];
        shadowDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        id<MTLRenderPipelineState> psoShadow = [device newRenderPipelineStateWithDescriptor:shadowDesc error:&err];

        MTLRenderPipelineDescriptor* arenaDesc = [MTLRenderPipelineDescriptor new];
        arenaDesc.vertexFunction   = [library newFunctionWithName:@"vs_arena"];
        arenaDesc.fragmentFunction = [library newFunctionWithName:@"fs_arena"];
        arenaDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        arenaDesc.depthAttachmentPixelFormat      = MTLPixelFormatDepth32Float;
        id<MTLRenderPipelineState> psoArena = [device newRenderPipelineStateWithDescriptor:arenaDesc error:&err];
        if (!psoShadow || !psoArena) { std::cerr << "Render PSO error\n"; return 1; }

        MTLDepthStencilDescriptor* dsDesc = [MTLDepthStencilDescriptor new];
        dsDesc.depthCompareFunction = MTLCompareFunctionLessEqual;
        dsDesc.depthWriteEnabled = YES;
        id<MTLDepthStencilState> depthState = [device newDepthStencilStateWithDescriptor:dsDesc];

        MTLSamplerDescriptor* sampDesc = [MTLSamplerDescriptor new];
        sampDesc.minFilter = MTLSamplerMinMagFilterNearest;
        sampDesc.magFilter = MTLSamplerMinMagFilterNearest;
        sampDesc.sAddressMode = MTLSamplerAddressModeClampToEdge;
        sampDesc.tAddressMode = MTLSamplerAddressModeClampToEdge;
        id<MTLSamplerState> shadowSampler = [device newSamplerStateWithDescriptor:sampDesc];
        id<MTLCommandQueue> queue = [device newCommandQueue];

        MTLTextureDescriptor* colorTD = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:kWidth height:kHeight mipmapped:NO];
        colorTD.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        colorTD.storageMode = MTLStorageModeShared;
        id<MTLTexture> colorTex = [device newTextureWithDescriptor:colorTD];

        MTLTextureDescriptor* depthTD = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:kWidth height:kHeight mipmapped:NO];
        depthTD.usage = MTLTextureUsageRenderTarget;
        depthTD.storageMode = MTLStorageModePrivate;
        id<MTLTexture> depthTex = [device newTextureWithDescriptor:depthTD];

        MTLTextureDescriptor* shadowTD = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:kShadowSize height:kShadowSize mipmapped:NO];
        shadowTD.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        shadowTD.storageMode = MTLStorageModePrivate;
        id<MTLTexture> shadowTex = [device newTextureWithDescriptor:shadowTD];
        size_t rt_base_vram = colorTex.allocatedSize + depthTex.allocatedSize + shadowTex.allocatedSize;

        std::array<GpuMesh, 3> sceneMeshes = { upload_mesh(device, build_arena_scene(0)), upload_mesh(device, build_arena_scene(1)), upload_mesh(device, build_arena_scene(2)) };
        std::array<GpuMesh, 3> benchMeshes = {
            upload_mesh(device, make_grid_plane(1.60f, 0.90f, 8, 8, false)),
            upload_mesh(device, make_grid_plane(1.60f, 0.90f, 48, 28, false)),
            upload_mesh(device, make_grid_plane(1.60f, 0.90f, 192, 108, false)),
        };

        HeightCacheDesc cacheDesc = {};
        cacheDesc.base_size = kCacheBaseSize; cacheDesc.mip_count = kCacheMipCount;
        cacheDesc.uv_origin = simd::make_float2(0.0f, 0.0f);
        cacheDesc.uv_extent = simd::make_float2(kCacheTileM, kCacheTileM);
        uint32_t total_floats = 0;
        for (uint32_t m = 0; m < kCacheMipCount; ++m) {
            cacheDesc.mip_offsets[m] = total_floats;
            uint32_t dim = std::max(1u, kCacheBaseSize >> m);
            total_floats += dim * dim;
        }

        std::array<id<MTLBuffer>, 3> cacheBuffers;
        const float h_mins[3] = { -0.0042f, -0.0014f, -0.0145f };
        const float h_spans[3] = { 0.0062f, 0.0022f, 0.0170f };
        std::array<double, 3> cacheBakeMs = {0, 0, 0};

        for (uint32_t mat = 0; mat < 3; ++mat) {
            cacheBuffers[mat] = [device newBufferWithLength:total_floats * sizeof(float) options:MTLResourceStorageModePrivate];
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            BakeParams bp = { mat, kSeed, kCacheBaseSize, 0, 0, cacheDesc.mip_offsets[0], 0, kCacheBaseSize, kCacheTileM, h_mins[mat], 1.0f / h_spans[mat], 0.0f };
            [enc setComputePipelineState:psoBakeMip0];
            [enc setBytes:&bp length:sizeof(BakeParams) atIndex:7];
            [enc setBuffer:cacheBuffers[mat] offset:0 atIndex:8];
            [enc dispatchThreads:MTLSizeMake(kCacheBaseSize, kCacheBaseSize, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [enc setComputePipelineState:psoDownsample];
            for (uint32_t m = 1; m < kCacheMipCount; ++m) {
                uint32_t sdim = std::max(1u, kCacheBaseSize >> (m - 1)), ddim = std::max(1u, kCacheBaseSize >> m);
                bp.mip_level = m; bp.src_offset = cacheDesc.mip_offsets[m - 1]; bp.dst_offset = cacheDesc.mip_offsets[m]; bp.src_dim = sdim; bp.dst_dim = ddim;
                [enc setBytes:&bp length:sizeof(BakeParams) atIndex:9];
                [enc setBuffer:cacheBuffers[mat] offset:0 atIndex:10];
                [enc dispatchThreads:MTLSizeMake(ddim, ddim, 1) threadsPerThreadgroup:MTLSizeMake(std::min(8u, ddim), std::min(8u, ddim), 1)];
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            cacheBakeMs[mat] = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
        size_t cache_vram_per_mat = cacheBuffers[0].allocatedSize;
        id<MTLBuffer> telemetryBuf = [device newBufferWithLength:sizeof(uint32_t) * 4 options:MTLResourceStorageModeShared];

        auto dispatchDisplace = [&](id<MTLCommandBuffer> cb, const GpuMesh& gm, uint32_t mat_id, uint32_t tech_id) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            DisplaceParams dp = { gm.vertex_count, mat_id, kSeed, (tech_id == 5u) ? 1u : 0u, (tech_id == 4u) ? 1.0f : ((tech_id == 5u) ? 0.55f : 0.0f), 0, 0, 0 };
            [enc setComputePipelineState:psoDisplace];
            [enc setBytes:&dp length:sizeof(DisplaceParams) atIndex:11];
            [enc setBuffer:gm.src_verts offset:0 atIndex:12];
            [enc setBuffer:gm.dst_verts offset:0 atIndex:13];
            [enc dispatchThreads:MTLSizeMake(gm.vertex_count, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
        };

        auto renderFrame = [&](const GpuMesh& gm, const ArenaUniforms& uni, uint32_t mat_id, uint32_t tech_id, bool do_disp, bool do_shadow) -> double {
            if (uni.flags.x != 0u) std::memset(telemetryBuf.contents, 0, sizeof(uint32_t) * 4);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            if (do_disp) dispatchDisplace(cb, gm, mat_id, tech_id);
            if (do_shadow) {
                MTLRenderPassDescriptor* sp = [MTLRenderPassDescriptor renderPassDescriptor];
                sp.depthAttachment.texture = shadowTex; sp.depthAttachment.loadAction = MTLLoadActionClear;
                sp.depthAttachment.storeAction = MTLStoreActionStore; sp.depthAttachment.clearDepth = 1.0;
                id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:sp];
                [enc setRenderPipelineState:psoShadow]; [enc setDepthStencilState:depthState];
                [enc setFrontFacingWinding:MTLWindingCounterClockwise]; [enc setCullMode:MTLCullModeBack];
                [enc setVertexBytes:&uni length:sizeof(ArenaUniforms) atIndex:14];
                [enc setVertexBuffer:gm.dst_verts offset:0 atIndex:15];
                [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:gm.index_count indexType:MTLIndexTypeUInt32 indexBuffer:gm.indices indexBufferOffset:0];
                [enc endEncoding];
            }
            {
                MTLRenderPassDescriptor* mp = [MTLRenderPassDescriptor renderPassDescriptor];
                mp.colorAttachments[0].texture = colorTex; mp.colorAttachments[0].loadAction = MTLLoadActionClear;
                mp.colorAttachments[0].storeAction = MTLStoreActionStore; mp.colorAttachments[0].clearColor = MTLClearColorMake(0.055, 0.060, 0.072, 1.0);
                mp.depthAttachment.texture = depthTex; mp.depthAttachment.loadAction = MTLLoadActionClear;
                mp.depthAttachment.storeAction = MTLStoreActionDontCare; mp.depthAttachment.clearDepth = 1.0;
                id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:mp];
                [enc setRenderPipelineState:psoArena]; [enc setDepthStencilState:depthState];
                [enc setFrontFacingWinding:MTLWindingCounterClockwise]; [enc setCullMode:MTLCullModeBack];
                [enc setVertexBytes:&uni length:sizeof(ArenaUniforms) atIndex:16];
                [enc setVertexBuffer:gm.dst_verts offset:0 atIndex:17];
                [enc setFragmentBytes:&uni length:sizeof(ArenaUniforms) atIndex:18];
                [enc setFragmentBytes:&cacheDesc length:sizeof(HeightCacheDesc) atIndex:19];
                [enc setFragmentBuffer:cacheBuffers[mat_id] offset:0 atIndex:20];
                [enc setFragmentTexture:shadowTex atIndex:0];
                [enc setFragmentSamplerState:shadowSampler atIndex:0];
                [enc setFragmentBuffer:telemetryBuf offset:0 atIndex:21];
                [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:gm.index_count indexType:MTLIndexTypeUInt32 indexBuffer:gm.indices indexBufferOffset:0];
                [enc endEncoding];
            }
            [cb commit]; [cb waitUntilCompleted];
            return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        };

        auto readbackColor = [&]() -> std::vector<uint8_t> {
            std::vector<uint8_t> buf((size_t)kWidth * kHeight * 4);
            [colorTex getBytes:buf.data() bytesPerRow:kWidth * 4 fromRegion:MTLRegionMake2D(0, 0, kWidth, kHeight) mipmapLevel:0];
            return buf;
        };

        auto meshForTech = [&](const std::array<GpuMesh, 3>& arr, uint32_t tech) -> const GpuMesh& {
            return (tech == 4u) ? arr[2] : ((tech == 5u) ? arr[1] : arr[0]);
        };

        auto makeUniforms = [&](simd::float3 eye, simd::float3 target, float fov_deg, simd::float3 light_dir,
                                uint32_t mat_id, uint32_t tech_id, bool clay, bool tel, bool use_shadow,
                                simd::float4x4 model_mat = mat_identity()) -> ArenaUniforms {
            ArenaUniforms u = {};
            u.view_proj = simd_mul(mat_perspective(fov_deg, (float)kWidth / (float)kHeight, 0.05f, 25.0f), mat_look_at(eye, target, f3(0, 1, 0)));
            simd::float3 L = simd::normalize(light_dir);
            u.light_view_proj = simd_mul(mat_ortho(-1.85f, 1.85f, -1.55f, 1.55f, 0.5f, 10.0f), mat_look_at(L * 4.5f, f3(0.0f, 0.35f, -0.05f), f3(0, 1, 0)));
            u.model       = model_mat;
            u.camera_pos  = simd::make_float4(eye.x, eye.y, eye.z, 1.15f);
            u.light_dir   = simd::make_float4(L.x, L.y, L.z, 3.6f);
            u.light_color = simd::make_float4(1.0f, 0.96f, 0.90f, 0.55f);
            u.config      = simd::make_uint4(mat_id, tech_id, clay ? 1u : 0u, kSeed);
            u.flags       = simd::make_uint4(tel ? 1u : 0u, use_shadow ? 1u : 0u, 0u, 0u);
            u.disp_cfg    = simd::make_float4((tech_id == 4u) ? 1.0f : ((tech_id == 5u) ? 0.55f : 0.0f), kCacheTileM, 0.0f, 0.0f);
            return u;
        };

        const std::array<std::string, 3> matNames  = { "granite", "wood", "brick" };
        const std::array<std::string, 6> techCodes = { "A", "B", "C", "D", "E", "F" };
        const std::array<std::string, 6> techLabels = {
            "A: BASELINE BUMP", "B: MIKKELSEN SG", "C: ADAPTIVE POM",
            "D: POM + SHADOW", "E: GEOM DISP", "F: HYBRID MULTISCALE"
        };
        const std::vector<CameraPreset> cameras = {
            { "frontal",         f3( 0.00f, 0.62f, 1.82f), f3( 0.00f, 0.36f, -0.05f), 42.0f },
            { "oblique_45",      f3( 1.28f, 0.78f, 1.32f), f3( 0.00f, 0.34f, -0.02f), 42.0f },
            { "grazing_15",      f3( 1.48f, 0.24f, 0.62f), f3(-0.15f, 0.24f,  0.05f), 38.0f },
            { "closeup",         f3( 0.14f, 0.42f, 0.92f), f3( 0.00f, 0.28f,  0.40f), 34.0f },
            { "gameplay_dist",   f3( 0.65f, 1.35f, 3.05f), f3( 0.00f, 0.36f, -0.10f), 45.0f },
            { "silhouette_edge", f3(-1.02f, 0.40f, 0.68f), f3(-0.48f, 0.32f, -0.04f), 34.0f },
        };
        simd::float3 defaultLight = simd::normalize(f3(0.62f, 0.58f, 0.52f));
        double seq60_avg_ms = 0.0, seq60_p95_ms = 0.0, seq60_max_ms = 0.0;

        if (run_renders) {
            for (uint32_t mat = 0; mat < 3; ++mat) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                dispatchDisplace(cb, sceneMeshes[0], mat, 0u);
                dispatchDisplace(cb, sceneMeshes[1], mat, 5u);
                dispatchDisplace(cb, sceneMeshes[2], mat, 4u);
                [cb commit]; [cb waitUntilCompleted];

                std::array<std::vector<uint8_t>, 6> pbr_oblique, clay_oblique, pbr_sil;
                for (uint32_t tech = 0; tech < 6; ++tech) {
                    const GpuMesh& gm = meshForTech(sceneMeshes, tech);
                    for (size_t ci = 0; ci < cameras.size(); ++ci) {
                        const auto& cam = cameras[ci];
                        renderFrame(gm, makeUniforms(cam.eye, cam.target, cam.fov_deg, defaultLight, mat, tech, false, false, true), mat, tech, false, true);
                        auto img = readbackColor();
                        save_rgba_png(out_dir + "/renders/" + matNames[mat] + "_" + techCodes[tech] + "_" + cam.name + "_pbr.png", img.data(), kWidth, kHeight);
                        if (ci == 1) pbr_oblique[tech] = std::move(img);
                        else if (ci == 5) pbr_sil[tech] = std::move(img);

                        if (ci == 1 || ci == 3 || ci == 5 || mat == 2) {
                            renderFrame(gm, makeUniforms(cam.eye, cam.target, cam.fov_deg, defaultLight, mat, tech, true, false, true), mat, tech, false, true);
                            auto cimg = readbackColor();
                            save_rgba_png(out_dir + "/renders/" + matNames[mat] + "_" + techCodes[tech] + "_" + cam.name + "_clay.png", cimg.data(), kWidth, kHeight);
                            if (ci == 1) clay_oblique[tech] = std::move(cimg);
                        }
                    }
                }
                compose_3x2_grid(out_dir + "/grid_" + matNames[mat] + "_A_to_F.png", kWidth, kHeight, pbr_oblique, techLabels);
                compose_3x2_grid(out_dir + "/grid_" + matNames[mat] + "_clay_A_to_F.png", kWidth, kHeight, clay_oblique, techLabels);
                if (mat == 2) compose_3x2_grid(out_dir + "/grid_brick_silhouette_A_to_F.png", kWidth, kHeight, pbr_sil, techLabels);
            }

            { // Moving-light sequence (36 frames, Brick Tech F)
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                dispatchDisplace(cb, sceneMeshes[1], 2u, 5u);
                [cb commit]; [cb waitUntilCompleted];
                std::array<std::vector<uint8_t>, 6> kf_imgs;
                std::array<std::string, 6> kf_labels;
                for (int f = 0; f < 36; ++f) {
                    float t = (float)f / 35.0f;
                    float az = (-72.0f + 144.0f * t) * (float)M_PI / 180.0f;
                    float el = (20.0f + 38.0f * std::sin(t * (float)M_PI)) * (float)M_PI / 180.0f;
                    simd::float3 L = f3(std::cos(el) * std::sin(az), std::sin(el), std::cos(el) * std::cos(az));
                    renderFrame(sceneMeshes[1], makeUniforms(cameras[1].eye, cameras[1].target, cameras[1].fov_deg, L, 2u, 5u, false, false, true), 2u, 5u, false, true);
                    auto img = readbackColor();
                    char fn[64]; std::snprintf(fn, sizeof(fn), "/seq_light/frame_%03d.png", f);
                    save_rgba_png(out_dir + fn, img.data(), kWidth, kHeight);
                    if (f % 6 == 0 && (f / 6) < 6) {
                        kf_imgs[f / 6] = std::move(img);
                        char lbl[64]; std::snprintf(lbl, sizeof(lbl), "LIGHT KF %d AZ %d DEG", f / 6 + 1, (int)std::round(-72.0f + 144.0f * t));
                        kf_labels[f / 6] = lbl;
                    }
                }
                compose_3x2_grid(out_dir + "/seq_moving_light_keyframes.png", kWidth, kHeight, kf_imgs, kf_labels);
            }

            { // 60-second camera sequence (600 frames @ 10Hz)
                std::vector<double> cam_times; cam_times.reserve(600);
                std::array<std::vector<uint8_t>, 6> kf_imgs;
                std::array<std::string, 6> kf_labels;
                for (int f = 0; f < 600; ++f) {
                    float sec = (float)f * 0.1f, fov = 42.0f;
                    simd::float3 eye, tgt = f3(0.0f, 0.34f, -0.02f);
                    if (sec < 15.0f) { float a = -0.8f + (sec / 15.0f) * 1.6f; eye = f3(1.75f * std::sin(a), 0.72f + 0.15f * std::sin(a * 2.0f), 1.75f * std::cos(a)); }
                    else if (sec < 30.0f) { float u = (sec - 15.0f) / 15.0f; eye = lerp3(f3(1.25f, 0.75f, 1.30f), f3(0.14f, 0.42f, 0.90f), u); tgt = lerp3(f3(0.0f, 0.34f, -0.02f), f3(0.0f, 0.28f, 0.40f), u); fov = 42.0f - 8.0f * u; }
                    else if (sec < 45.0f) { float u = (sec - 30.0f) / 15.0f; eye = lerp3(f3(1.50f, 0.24f, 0.65f), f3(-1.10f, 0.38f, 0.70f), u); tgt = lerp3(f3(-0.10f, 0.25f, 0.05f), f3(-0.48f, 0.32f, -0.04f), u); fov = 36.0f; }
                    else { float u = (sec - 45.0f) / 15.0f; eye = lerp3(f3(-1.05f, 0.40f, 0.72f), f3(0.65f, 1.35f, 3.05f), u); tgt = f3(0.0f, 0.36f, -0.08f); fov = 36.0f + 9.0f * u; }
                    cam_times.push_back(renderFrame(sceneMeshes[1], makeUniforms(eye, tgt, fov, defaultLight, 2u, 5u, false, false, true), 2u, 5u, false, true));
                    if (f % 5 == 0) {
                        auto img = readbackColor();
                        char fn[64]; std::snprintf(fn, sizeof(fn), "/seq_cam60/frame_%03d.png", f / 5);
                        save_rgba_png(out_dir + fn, img.data(), kWidth, kHeight);
                        if (f % 100 == 0 && (f / 100) < 6) {
                            kf_imgs[f / 100] = std::move(img);
                            char lbl[64]; std::snprintf(lbl, sizeof(lbl), "CAM 60S T+%02dS", (int)sec);
                            kf_labels[f / 100] = lbl;
                        }
                    }
                }
                compose_3x2_grid(out_dir + "/seq_camera_60s_keyframes.png", kWidth, kHeight, kf_imgs, kf_labels);
                seq60_avg_ms = std::accumulate(cam_times.begin(), cam_times.end(), 0.0) / cam_times.size();
                seq60_p95_ms = percentile(cam_times, 95.0);
                seq60_max_ms = *std::max_element(cam_times.begin(), cam_times.end());
            }
        }

        if (run_bench) {
            const std::array<int, 3> covTargets = { 25, 50, 100 };
            const std::array<simd::float2, 3> covScales = { simd::make_float2(0.571f, 0.492f), simd::make_float2(0.808f, 0.696f), simd::make_float2(1.600f, 1.400f) };
            struct BenchRow { std::string material, technique; int target_cov; PerfStats stats; };
            std::vector<BenchRow> rows;

            for (uint32_t mat = 0; mat < 3; ++mat) {
                for (uint32_t tech = 0; tech < 6; ++tech) {
                    const GpuMesh& gm = meshForTech(benchMeshes, tech);
                    { id<MTLCommandBuffer> cb = [queue commandBuffer]; dispatchDisplace(cb, gm, mat, tech); [cb commit]; [cb waitUntilCompleted]; }
                    size_t tech_vram = rt_base_vram + gm.allocated_bytes + ((tech == 5u) ? cache_vram_per_mat : 0);
                    for (size_t ci = 0; ci < 3; ++ci) {
                        simd::float4x4 model = mat_scale(f3(covScales[ci].x, covScales[ci].y, 1.0f));
                        auto uni = makeUniforms(f3(0.52f, 0.16f, 0.92f), f3(0, 0, 0), 45.0f, defaultLight, mat, tech, false, false, (tech == 4u), model);
                        for (int w = 0; w < 8; ++w) renderFrame(gm, uni, mat, tech, false, (tech == 4u));
                        std::vector<double> times; times.reserve(35);
                        for (int f = 0; f < 35; ++f) times.push_back(renderFrame(gm, uni, mat, tech, false, (tech == 4u)));
                        auto uni_tel = uni; uni_tel.flags.x = 1u;
                        renderFrame(gm, uni_tel, mat, tech, false, (tech == 4u));
                        uint32_t* tptr = (uint32_t*)telemetryBuf.contents;
                        uint64_t px = std::max<uint64_t>(tptr[0], 1u);
                        PerfStats st;
                        st.avg_ms = std::accumulate(times.begin(), times.end(), 0.0) / (double)times.size();
                        st.p50_ms = percentile(times, 50.0); st.p95_ms = percentile(times, 95.0);
                        st.p99_ms = percentile(times, 99.0); st.max_ms = *std::max_element(times.begin(), times.end());
                        st.min_ms = *std::min_element(times.begin(), times.end());
                        st.rendered_pixels = tptr[0];
                        st.actual_coverage_pct = 100.0 * (double)tptr[0] / (double)(kWidth * kHeight);
                        st.avg_field_evals_per_px   = (double)tptr[1] / (double)px;
                        st.avg_cache_lookups_per_px = (double)tptr[2] / (double)px;
                        st.avg_pom_steps_per_px     = (double)tptr[3] / (double)px;
                        st.vram_bytes               = tech_vram;
                        rows.push_back({ matNames[mat], techCodes[tech], covTargets[ci], st });
                    }
                }
            }

            std::ofstream jf(out_dir + "/perf_m4pro.json");
            jf << std::fixed << std::setprecision(4)
               << "{\n  \"hardware\": { \"measured_gpu\": \"" << device.name.UTF8String
               << "\", \"gpu_cores\": 16, \"unified_memory_gb\": 24, \"resolution\": \"1920x1080\", \"frame_budget_120fps_ms\": "
               << kBudget120FpsMs << ", \"ryzen_5600g_rtx_3060_ti\": \"NOT MEASURED\" },\n"
               << "  \"shader_pipeline_stats\": { \"cs_bake_cache_mip0_max_tg\": " << psoBakeMip0.maxTotalThreadsPerThreadgroup
               << ", \"cs_bake_cache_mip0_simd_width\": " << psoBakeMip0.threadExecutionWidth
               << ", \"cs_displace_mesh_max_tg\": " << psoDisplace.maxTotalThreadsPerThreadgroup
               << ", \"cs_displace_mesh_simd_width\": " << psoDisplace.threadExecutionWidth
               << ", \"cache_bake_ms_granite\": " << cacheBakeMs[0] << ", \"cache_bake_ms_wood\": " << cacheBakeMs[1]
               << ", \"cache_bake_ms_brick\": " << cacheBakeMs[2] << ", \"cache_vram_bytes_per_material\": " << cache_vram_per_mat
               << ", \"rt_base_vram_bytes\": " << rt_base_vram << " },\n"
               << "  \"camera_60s_sequence_brick_tech_f\": { \"frames\": 600, \"avg_ms\": " << seq60_avg_ms
               << ", \"p95_ms\": " << seq60_p95_ms << ", \"max_ms\": " << seq60_max_ms << " },\n  \"benchmarks\": [\n";
            for (size_t i = 0; i < rows.size(); ++i) {
                const auto& r = rows[i];
                jf << "    { \"material\": \"" << r.material << "\", \"technique\": \"" << r.technique
                   << "\", \"target_coverage_pct\": " << r.target_cov << ", \"actual_coverage_pct\": " << r.stats.actual_coverage_pct
                   << ", \"rendered_pixels\": " << r.stats.rendered_pixels << ", \"avg_ms\": " << r.stats.avg_ms
                   << ", \"p50_ms\": " << r.stats.p50_ms << ", \"p95_ms\": " << r.stats.p95_ms
                   << ", \"p99_ms\": " << r.stats.p99_ms << ", \"max_ms\": " << r.stats.max_ms
                   << ", \"min_ms\": " << r.stats.min_ms << ", \"within_120fps_budget\": " << (r.stats.p95_ms <= kBudget120FpsMs ? "true" : "false")
                   << ", \"avg_field_evals_per_px\": " << r.stats.avg_field_evals_per_px
                   << ", \"avg_cache_lookups_per_px\": " << r.stats.avg_cache_lookups_per_px
                   << ", \"avg_pom_steps_per_px\": " << r.stats.avg_pom_steps_per_px
                   << ", \"vram_bytes\": " << r.stats.vram_bytes << ", \"vram_mb\": " << (r.stats.vram_bytes / (1024.0 * 1024.0))
                   << " }" << (i + 1 < rows.size() ? "," : "") << "\n";
            }
            jf << "  ]\n}\n";
        }
        std::cout << "[Arena] Complete.\n";
    }
    return 0;
}
