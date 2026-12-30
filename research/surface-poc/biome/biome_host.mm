// Bob Procedural Biome Generation — Metal Host Onda 4 (Data-Driven BiomeRecipe + ContactStamp 48B)
// Compiles once into ~/.cache/bob-biome-bench/biome_host. Supports --biome forest|alpine. MIT/Apache-2.0.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "arena_image.hpp"
#include "biome_host_math.hpp"
#include "biome_props_mesh.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <simd/simd.h>
#include <string>
#include <vector>

namespace fs = std::filesystem;

int main(int argc, const char** argv) {
@autoreleasepool {
    std::string fieldLibPath, grassLibPath, propsLibPath, leavesLibPath, propMatLibPath, geoLibPath, brdfLibPath, outDir, biomeName = "forest";
    uint32_t seed = 42u;
    float wetness = 0.62f, puddle = 0.42f;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        if (a == "--field-lib") fieldLibPath = argv[i + 1]; else if (a == "--grass-lib") grassLibPath = argv[i + 1];
        else if (a == "--props-lib") propsLibPath = argv[i + 1]; else if (a == "--leaves-lib") leavesLibPath = argv[i + 1];
        else if (a == "--prop-mat-lib") propMatLibPath = argv[i + 1]; else if (a == "--geo-lib") geoLibPath = argv[i + 1];
        else if (a == "--brdf-lib") brdfLibPath = argv[i + 1]; else if (a == "--out") outDir = argv[i + 1];
        else if (a == "--biome") biomeName = argv[i + 1]; else if (a == "--seed") seed = (uint32_t)std::stoul(argv[i + 1]);
        else if (a == "--wetness") wetness = std::stof(argv[i + 1]); else if (a == "--puddle") puddle = std::stof(argv[i + 1]);
    }
    if (fieldLibPath.empty() || grassLibPath.empty() || propsLibPath.empty() || leavesLibPath.empty() || propMatLibPath.empty() || geoLibPath.empty() || brdfLibPath.empty() || outDir.empty()) return 2;
    fs::create_directories(outDir);

    BiomeRecipe recipe = make_biome_recipe(biomeName);
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) return 1;
    NSError* err = nil;
    auto loadLib = [&](const std::string& p) {
        id<MTLLibrary> l = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:p.c_str()]] error:&err];
        if (!l) { std::cerr << "Failed to load " << p << "\n"; std::exit(1); }
        return l;
    };
    id<MTLLibrary> fieldLib = loadLib(fieldLibPath), grassLib = loadLib(grassLibPath);
    id<MTLLibrary> propsLib = loadLib(propsLibPath), leavesLib = loadLib(leavesLibPath), propMatLib = loadLib(propMatLibPath);
    id<MTLLibrary> geoLib = loadLib(geoLibPath), brdfLib = loadLib(brdfLibPath);

    auto mkC = [&](id<MTLLibrary> lib, NSString* n) {
        id<MTLFunction> fn = [lib newFunctionWithName:n];
        if (!fn) { std::cerr << "Missing kernel " << n.UTF8String << "\n"; std::exit(1); }
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!p) { std::cerr << "PSO fail " << n.UTF8String << "\n"; std::exit(1); }
        return p;
    };
    auto mkR = [&](id<MTLLibrary> lib, NSString* vs, NSString* fs, bool hasCol) {
        MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [lib newFunctionWithName:vs]; if (fs) d.fragmentFunction = [lib newFunctionWithName:fs];
        if (hasCol) d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
        if (!p) { std::cerr << "Render PSO fail " << vs.UTF8String << "\n"; std::exit(1); }
        return p;
    };
    id<MTLComputePipelineState> psoBake = mkC(fieldLib, @"cs_bake_surface_clipmap"), psoBakeMat = mkC(propMatLib, @"cs_bake_prop_materials");
    id<MTLComputePipelineState> psoBrdfLut = mkC(brdfLib, @"cs_bake_brdf_lut"), psoGeoInit = mkC(geoLib, @"cs_geo_init_field");
    id<MTLComputePipelineState> psoGeoTalus = mkC(geoLib, @"cs_geo_thermal_talus"), psoGeoFin = mkC(geoLib, @"cs_geo_finalize_masks");
    id<MTLComputePipelineState> psoClear = mkC(grassLib, @"cs_clear_indirect"), psoScatter = mkC(grassLib, @"cs_scatter_grass");
    id<MTLComputePipelineState> psoPropClear = mkC(propsLib, @"cs_clear_props_indirect"), psoPropScatter = mkC(propsLib, @"cs_scatter_props");
    id<MTLComputePipelineState> psoLeafClear = mkC(leavesLib, @"cs_clear_leaf_indirect"), psoLeafInit = mkC(leavesLib, @"cs_init_loose_leaves");
    id<MTLComputePipelineState> psoLeafUpdate = mkC(leavesLib, @"cs_update_loose_leaves");
    id<MTLRenderPipelineState> psoGndShd = mkR(grassLib, @"vs_ground_shadow", nil, false), psoGrsShd = mkR(grassLib, @"vs_grass_shadow", nil, false);
    id<MTLRenderPipelineState> psoPropShd = mkR(propsLib, @"vs_prop_shadow", nil, false), psoLeafShd = mkR(leavesLib, @"vs_loose_leaf_shadow", nil, false);
    id<MTLRenderPipelineState> psoGround = mkR(grassLib, @"vs_ground", @"fs_ground", true), psoGrass = mkR(grassLib, @"vs_grass_blade", @"fs_grass_blade", true);
    id<MTLRenderPipelineState> psoProps = mkR(propsLib, @"vs_prop", @"fs_prop", true), psoLeaves = mkR(leavesLib, @"vs_loose_leaf", @"fs_loose_leaf", true);
    id<MTLRenderPipelineState> psoSky = mkR(grassLib, @"vs_sky", @"fs_sky", true);

    MTLDepthStencilDescriptor* ds = [MTLDepthStencilDescriptor new];
    ds.depthCompareFunction = MTLCompareFunctionLessEqual; ds.depthWriteEnabled = YES;
    id<MTLDepthStencilState> dsOn = [dev newDepthStencilStateWithDescriptor:ds];
    ds.depthWriteEnabled = NO; id<MTLDepthStencilState> dsOff = [dev newDepthStencilStateWithDescriptor:ds];
    MTLSamplerDescriptor* lsd = [MTLSamplerDescriptor new];
    lsd.minFilter = lsd.magFilter = MTLSamplerMinMagFilterLinear; lsd.mipFilter = MTLSamplerMipFilterLinear;
    lsd.sAddressMode = lsd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    id<MTLSamplerState> linSamp = [dev newSamplerStateWithDescriptor:lsd];
    lsd.maxAnisotropy = 2; id<MTLSamplerState> anisoSamp = [dev newSamplerStateWithDescriptor:lsd];
    lsd.maxAnisotropy = 1; lsd.sAddressMode = lsd.tAddressMode = MTLSamplerAddressModeRepeat;
    id<MTLSamplerState> repSamp = [dev newSamplerStateWithDescriptor:lsd];
    MTLSamplerDescriptor* ssd = [MTLSamplerDescriptor new];
    ssd.minFilter = ssd.magFilter = MTLSamplerMinMagFilterNearest; ssd.sAddressMode = ssd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    id<MTLSamplerState> shdSamp = [dev newSamplerStateWithDescriptor:ssd];

    auto mkT = [&](MTLPixelFormat f, uint32_t w, uint32_t h, bool mip, MTLTextureUsage u, MTLStorageMode s) {
        MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:mip];
        td.usage = u; td.storageMode = s; return [dev newTextureWithDescriptor:td];
    };
    MTLTextureUsage rw = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    id<MTLTexture> colTex = mkT(MTLPixelFormatRGBA8Unorm, kWidth, kHeight, NO, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, MTLStorageModeShared);
    id<MTLTexture> depTex = mkT(MTLPixelFormatDepth32Float, kWidth, kHeight, NO, MTLTextureUsageRenderTarget, MTLStorageModePrivate);
    id<MTLTexture> shdTex = mkT(MTLPixelFormatDepth32Float, kShadowSize, kShadowSize, NO, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, MTLStorageModePrivate);
    id<MTLTexture> clipTex0 = mkT(MTLPixelFormatRGBA8Unorm, kClipSize, kClipSize, YES, rw, MTLStorageModePrivate), clipTex1 = mkT(MTLPixelFormatRGBA16Float, kClipSize, kClipSize, YES, rw, MTLStorageModePrivate);
    id<MTLTexture> nearTex0 = mkT(MTLPixelFormatRGBA8Unorm, kClipSize, kClipSize, YES, rw, MTLStorageModePrivate), nearTex1 = mkT(MTLPixelFormatRGBA16Float, kClipSize, kClipSize, YES, rw, MTLStorageModePrivate);
    id<MTLTexture> farTex0  = mkT(MTLPixelFormatRGBA8Unorm, kFarClipSize, kFarClipSize, YES, rw, MTLStorageModePrivate), farTex1  = mkT(MTLPixelFormatRGBA16Float, kFarClipSize, kFarClipSize, YES, rw, MTLStorageModePrivate);
    id<MTLTexture> barkT0 = mkT(MTLPixelFormatRGBA8Unorm, kPropMatSize, kPropMatSize, YES, rw, MTLStorageModePrivate), barkT1 = mkT(MTLPixelFormatRGBA8Unorm, kPropMatSize, kPropMatSize, YES, rw, MTLStorageModePrivate);
    id<MTLTexture> granT0 = mkT(MTLPixelFormatRGBA8Unorm, kPropMatSize, kPropMatSize, YES, rw, MTLStorageModePrivate), granT1 = mkT(MTLPixelFormatRGBA8Unorm, kPropMatSize, kPropMatSize, YES, rw, MTLStorageModePrivate);
    id<MTLTexture> topT0  = mkT(MTLPixelFormatRGBA8Unorm, kPropMatSize, kPropMatSize, YES, rw, MTLStorageModePrivate), topT1  = mkT(MTLPixelFormatRGBA8Unorm, kPropMatSize, kPropMatSize, YES, rw, MTLStorageModePrivate);
    id<MTLTexture> brdfLutTex = mkT(MTLPixelFormatRG16Float, kBrdfLutSize, kBrdfLutSize, NO, rw, MTLStorageModePrivate);
    id<MTLTexture> geoPing = mkT(MTLPixelFormatRGBA16Float, kGeoMaskSize, kGeoMaskSize, NO, rw, MTLStorageModePrivate), geoPong = mkT(MTLPixelFormatRGBA16Float, kGeoMaskSize, kGeoMaskSize, NO, rw, MTLStorageModePrivate);
    id<MTLTexture> geoMaskTex = mkT(MTLPixelFormatRGBA16Float, kGeoMaskSize, kGeoMaskSize, NO, rw, MTLStorageModePrivate);

    id<MTLBuffer> instBuf = [dev newBufferWithLength:(size_t)kMaxPerTier * 3 * 64 options:MTLResourceStorageModePrivate], argsBuf = [dev newBufferWithLength:sizeof(DrawIndirectArgs) * 3 options:MTLResourceStorageModeShared];
    id<MTLBuffer> stampBuf = [dev newBufferWithLength:sizeof(ContactStamp) * kMaxContactStamps options:MTLResourceStorageModeShared], leafBuf = [dev newBufferWithLength:(size_t)kLeafCount * 64 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> leafVisBuf = [dev newBufferWithLength:(size_t)kLeafCount * sizeof(uint32_t) options:MTLResourceStorageModePrivate], leafArgsBuf = [dev newBufferWithLength:sizeof(DrawIndirectArgs) options:MTLResourceStorageModeShared];
    PropMeshLibrary pmesh = build_procedural_prop_library();
    id<MTLBuffer> propVertBuf = [dev newBufferWithBytes:pmesh.vertices.data() length:pmesh.vertices.size() * sizeof(PropVertex) options:MTLResourceStorageModeShared];
    id<MTLBuffer> propIdxBuf = [dev newBufferWithBytes:pmesh.indices.data() length:pmesh.indices.size() * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> propRangeBuf = [dev newBufferWithBytes:pmesh.ranges length:sizeof(pmesh.ranges) options:MTLResourceStorageModeShared];
    id<MTLBuffer> propInstBuf = [dev newBufferWithLength:(size_t)kNumPropBuckets * kMaxPerPropBucket * 64 options:MTLResourceStorageModeShared];
    id<MTLBuffer> propArgsBuf = [dev newBufferWithLength:sizeof(DrawIndexedIndirectArgs) * kNumPropBuckets options:MTLResourceStorageModeShared];

    id<MTLCommandQueue> q = [dev newCommandQueue];
    simd::float2 clipOrig = simd::make_float2(-18.0f, -32.0f), nearOrig = simd::make_float2(-4.5f, -5.5f), farOrig = simd::make_float2(-120.0f, -215.0f);
    float clipSpan = 36.0f, nearSpan = 9.0f, farSpan = 240.0f;

    // Populate unified 48B ContactStamp buffer BEFORE clipmap bake so ground deformation, foliage bend,
    // and loose leaf/debris wake all read the exact same player footstep trail!
    simd::float3 heroPlayer = (biomeName == "alpine") ? simd::make_float3(0.42f, 0.25f, -0.55f) : simd::make_float3(0.45f, 0.25f, -0.50f);
    float heroSide = (biomeName == "alpine") ? 0.52f : 0.75f;
    uint32_t initStampCnt = build_contact_stamps(heroPlayer, heroSide, (ContactStamp*)stampBuf.contents);

    // 1. Bake F_v4 64x64 RG16F BRDF LUT + GeologyField (10-pass thermal talus) + 3-Cascade Surface Clipmap + Prop LUTs
    double bake_ms = 0.0;
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:psoBrdfLut];
        [ce setTexture:brdfLutTex atIndex:0];
        [ce dispatchThreads:MTLSizeMake(kBrdfLutSize, kBrdfLutSize, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        auto bakeGeo = [&](simd::float2 org, float sp) {
            GeoBakeParams gp = { org, sp, kGeoMaskSize, seed, std::max(recipe.terrain_cover_rules.z, 0.5f), sp / (float)kGeoMaskSize, 0u };
            [ce setComputePipelineState:psoGeoInit];
            [ce setBytes:&gp length:sizeof(gp) atIndex:0]; [ce setBytes:&recipe length:sizeof(recipe) atIndex:1];
            [ce setTexture:geoPing atIndex:0];
            [ce dispatchThreads:MTLSizeMake(kGeoMaskSize, kGeoMaskSize, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [ce setComputePipelineState:psoGeoTalus];
            id<MTLTexture> src = geoPing, dst = geoPong;
            for (uint32_t p = 0; p < kGeoThermalPasses; ++p) {
                gp.pass_idx = p;
                [ce setBytes:&gp length:sizeof(gp) atIndex:2]; [ce setBytes:&recipe length:sizeof(recipe) atIndex:3];
                [ce setTexture:src atIndex:1]; [ce setTexture:dst atIndex:2];
                [ce dispatchThreads:MTLSizeMake(kGeoMaskSize, kGeoMaskSize, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                std::swap(src, dst);
            }
            [ce setComputePipelineState:psoGeoFin];
            [ce setBytes:&gp length:sizeof(gp) atIndex:4]; [ce setBytes:&recipe length:sizeof(recipe) atIndex:5];
            [ce setTexture:src atIndex:3]; [ce setTexture:geoMaskTex atIndex:4];
            [ce dispatchThreads:MTLSizeMake(kGeoMaskSize, kGeoMaskSize, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        };
        auto bakeClip = [&](simd::float2 org, float sp, uint32_t sz, simd::float2 gorg, float gsp, id<MTLTexture> t0, id<MTLTexture> t1, uint32_t st_n) {
            [ce setComputePipelineState:psoBake];
            ClipmapBakeParams bp = { org, sp, sz, seed, wetness, puddle, st_n, simd::make_float4(gorg.x, gorg.y, gsp, 1.0f / gsp) };
            [ce setBytes:&bp length:sizeof(bp) atIndex:2]; [ce setBytes:&recipe length:sizeof(recipe) atIndex:3];
            [ce setBuffer:stampBuf offset:0 atIndex:4];
            [ce setTexture:geoMaskTex atIndex:0]; [ce setSamplerState:linSamp atIndex:0];
            [ce setTexture:t0 atIndex:1]; [ce setTexture:t1 atIndex:2];
            [ce dispatchThreads:MTLSizeMake(sz, sz, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        };
        bakeGeo(clipOrig, clipSpan);
        bakeClip(clipOrig, clipSpan, kClipSize, clipOrig, clipSpan, clipTex0, clipTex1, initStampCnt);
        bakeClip(nearOrig, nearSpan, kClipSize, clipOrig, clipSpan, nearTex0, nearTex1, initStampCnt);
        bakeGeo(farOrig, farSpan);
        bakeClip(farOrig,  farSpan,  kFarClipSize, farOrig, farSpan, farTex0, farTex1, 0u);
        [ce setComputePipelineState:psoBakeMat];
        auto bakeMat = [&](uint32_t mid, id<MTLTexture> t0, id<MTLTexture> t1) {
            PropMatBakeParams mp = { kPropMatSize, seed, mid, 0u };
            [ce setBytes:&mp length:sizeof(mp) atIndex:2]; [ce setTexture:t0 atIndex:0]; [ce setTexture:t1 atIndex:1];
            [ce dispatchThreads:MTLSizeMake(kPropMatSize, kPropMatSize, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        };
        bakeMat(0u, barkT0, barkT1); bakeMat(1u, granT0, granT1); bakeMat(recipe.slot_mat_ids.z, topT0, topT1);
        [ce endEncoding];
        id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
        for (id<MTLTexture> t in @[clipTex0, clipTex1, nearTex0, nearTex1, farTex0, farTex1, barkT0, barkT1, granT0, granT1, topT0, topT1])
            [be generateMipmapsForTexture:t];
        [be endEncoding]; [cb commit]; [cb waitUntilCompleted];
        bake_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }

    auto init_leaves = [&](const LeafFrameUniforms& lu) {
        id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:psoLeafInit]; [ce setBytes:&lu length:sizeof(lu) atIndex:3];
        [ce setBuffer:leafBuf offset:0 atIndex:4]; [ce setTexture:clipTex1 atIndex:0]; [ce setTexture:farTex1 atIndex:1]; [ce setSamplerState:linSamp atIndex:0];
        [ce dispatchThreads:MTLSizeMake(kLeafCount, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [ce endEncoding]; [cb commit]; [cb waitUntilCompleted];
    };

    auto run_grass_compute = [&](const GrassFrameUniforms& u) -> double {
        simd::float3 eye = u.camera_pos_exp.xyz, fwd = u.camera_fwd_time.xyz;
        GrassCascadeParams c0 = make_grass_cascade(eye, fwd, 352, 352, 0.060f, 0.25f, 18.0f, 0u);
        GrassCascadeParams c1 = make_grass_cascade(eye, fwd, 264, 264, 0.168f, 16.0f, 55.0f, 1u);
        GrassCascadeParams c2 = make_grass_cascade(eye, fwd, 240, 240, 0.490f, 48.0f, 170.0f, 2u);
        id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:psoClear]; [ce setBuffer:argsBuf offset:0 atIndex:2];
        [ce dispatchThreads:MTLSizeMake(3, 1, 1) threadsPerThreadgroup:MTLSizeMake(3, 1, 1)];
        [ce setComputePipelineState:psoScatter]; [ce setBytes:&u length:sizeof(u) atIndex:3];
        [ce setBytes:&recipe length:sizeof(recipe) atIndex:5];
        [ce setBuffer:instBuf offset:0 atIndex:6]; [ce setBuffer:argsBuf offset:0 atIndex:7];
        [ce setTexture:clipTex0 atIndex:0]; [ce setTexture:clipTex1 atIndex:1]; [ce setTexture:farTex0 atIndex:2]; [ce setTexture:farTex1 atIndex:3];
        [ce setSamplerState:linSamp atIndex:0];
        for (const GrassCascadeParams& cc : { c0, c1, c2 }) {
            [ce setBytes:&cc length:sizeof(cc) atIndex:4];
            [ce dispatchThreads:MTLSizeMake(cc.base_cell_dims.z, cc.base_cell_dims.w, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        }
        [ce endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    PropScatterConfig lastPropCfg = {};
    auto run_props_compute = [&](const GrassFrameUniforms& u) -> double {
        PropScatterConfig pcNear = make_prop_scatter_cfg(u, seed, 0.14f, 0.35f, 28.0f, false);
        PropScatterConfig pcFar  = make_prop_scatter_cfg(u, seed, 0.65f, 26.0f, 102.0f, true);
        lastPropCfg = pcNear;
        id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:psoPropClear]; [ce setBuffer:propRangeBuf offset:0 atIndex:2]; [ce setBuffer:propArgsBuf offset:0 atIndex:3];
        [ce dispatchThreads:MTLSizeMake(kNumPropBuckets, 1, 1) threadsPerThreadgroup:MTLSizeMake(kNumPropBuckets, 1, 1)];
        [ce setComputePipelineState:psoPropScatter]; [ce setBytes:&u length:sizeof(u) atIndex:4];
        [ce setBytes:&recipe length:sizeof(recipe) atIndex:6];
        [ce setBuffer:propInstBuf offset:0 atIndex:7]; [ce setBuffer:propArgsBuf offset:0 atIndex:8];
        [ce setTexture:clipTex0 atIndex:0]; [ce setTexture:clipTex1 atIndex:1]; [ce setTexture:farTex0 atIndex:2]; [ce setTexture:farTex1 atIndex:3];
        [ce setSamplerState:linSamp atIndex:0];
        for (const PropScatterConfig& pc : { pcNear, pcFar }) {
            [ce setBytes:&pc length:sizeof(pc) atIndex:5];
            [ce dispatchThreads:MTLSizeMake(kPropGridW, kPropGridH, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        }
        [ce endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    auto run_leaves_physics = [&](const LeafFrameUniforms& lu) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:psoLeafClear]; [ce setBuffer:leafArgsBuf offset:0 atIndex:2];
        [ce dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [ce setComputePipelineState:psoLeafUpdate]; [ce setBytes:&lu length:sizeof(lu) atIndex:5];
        [ce setBuffer:stampBuf offset:0 atIndex:6]; [ce setBuffer:leafBuf offset:0 atIndex:7];
        [ce setBuffer:leafVisBuf offset:0 atIndex:8]; [ce setBuffer:leafArgsBuf offset:0 atIndex:9];
        [ce setTexture:clipTex1 atIndex:2]; [ce setTexture:farTex1 atIndex:3]; [ce setSamplerState:linSamp atIndex:1];
        [ce dispatchThreads:MTLSizeMake(kLeafCount, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [ce endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    auto run_shadow = [&](const GrassFrameUniforms& u, const LeafFrameUniforms& lu) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor* sp = [MTLRenderPassDescriptor renderPassDescriptor];
        sp.depthAttachment.texture = shdTex; sp.depthAttachment.loadAction = MTLLoadActionClear;
        sp.depthAttachment.storeAction = MTLStoreActionStore; sp.depthAttachment.clearDepth = 1.0;
        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:sp];
        [re setDepthStencilState:dsOn]; [re setCullMode:MTLCullModeNone];
        [re setRenderPipelineState:psoGndShd]; uint32_t mres = kMeshResNear;
        [re setVertexBytes:&mres length:sizeof(mres) atIndex:19]; [re setVertexBytes:&u length:sizeof(u) atIndex:20];
        [re setVertexTexture:clipTex1 atIndex:5]; [re setVertexSamplerState:linSamp atIndex:2];
        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:kMeshResNear * kMeshResNear * 6];
        [re setRenderPipelineState:psoGrsShd]; [re setVertexBytes:&u length:sizeof(u) atIndex:9];
        [re setVertexBuffer:instBuf offset:0 atIndex:10]; [re setVertexBuffer:stampBuf offset:0 atIndex:11];
        for (uint32_t t = 0; t < 2; ++t) {
            [re setVertexBytes:&t length:sizeof(t) atIndex:8];
            [re drawPrimitives:MTLPrimitiveTypeTriangleStrip indirectBuffer:argsBuf indirectBufferOffset:t * sizeof(DrawIndirectArgs)];
        }
        [re setRenderPipelineState:psoPropShd]; [re setVertexBytes:&u length:sizeof(u) atIndex:10];
        [re setVertexBytes:&lastPropCfg length:sizeof(lastPropCfg) atIndex:11];
        [re setVertexBuffer:propVertBuf offset:0 atIndex:12]; [re setVertexBuffer:propInstBuf offset:0 atIndex:13];
        [re setVertexBuffer:stampBuf offset:0 atIndex:14];
        for (uint32_t b = 0; b < kNumPropBuckets; ++b) {
            [re setVertexBytes:&b length:sizeof(b) atIndex:9];
            [re drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexType:MTLIndexTypeUInt32
                          indexBuffer:propIdxBuf indexBufferOffset:0
                       indirectBuffer:propArgsBuf indirectBufferOffset:b * sizeof(DrawIndexedIndirectArgs)];
        }
        [re setRenderPipelineState:psoLeafShd]; [re setVertexBytes:&lu length:sizeof(lu) atIndex:10];
        [re setVertexBuffer:leafBuf offset:0 atIndex:11]; [re setVertexBuffer:leafVisBuf offset:0 atIndex:12];
        [re drawPrimitives:MTLPrimitiveTypeTriangle indirectBuffer:leafArgsBuf indirectBufferOffset:0];
        [re endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    auto run_ground = [&](const GrassFrameUniforms& u) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = colTex; rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore; rp.colorAttachments[0].clearColor = MTLClearColorMake(0.2, 0.25, 0.3, 1.0);
        rp.depthAttachment.texture = depTex; rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.storeAction = MTLStoreActionStore; rp.depthAttachment.clearDepth = 1.0;
        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
        [re setRenderPipelineState:psoGround]; [re setDepthStencilState:dsOn]; [re setCullMode:MTLCullModeNone];
        [re setVertexBytes:&u length:sizeof(u) atIndex:22]; [re setVertexBytes:&recipe length:sizeof(recipe) atIndex:23]; [re setVertexSamplerState:linSamp atIndex:3];
        [re setFragmentBytes:&u length:sizeof(u) atIndex:24]; [re setFragmentBytes:&recipe length:sizeof(recipe) atIndex:25];
        [re setFragmentTexture:clipTex0 atIndex:7]; [re setFragmentTexture:clipTex1 atIndex:8];
        [re setFragmentTexture:nearTex0 atIndex:9]; [re setFragmentTexture:nearTex1 atIndex:10];
        [re setFragmentTexture:farTex0 atIndex:11]; [re setFragmentTexture:farTex1 atIndex:12]; [re setFragmentTexture:shdTex atIndex:13];
        [re setFragmentTexture:brdfLutTex atIndex:14]; [re setFragmentTexture:granT0 atIndex:15]; [re setFragmentTexture:granT1 atIndex:16];
        [re setFragmentSamplerState:anisoSamp atIndex:4]; [re setFragmentSamplerState:shdSamp atIndex:5];
        [re setFragmentSamplerState:linSamp atIndex:6]; [re setFragmentSamplerState:repSamp atIndex:7];
        GroundEntryParams epN = { kMeshResNear, 0u }, epF = { kMeshResFar, 1u };
        [re setVertexBytes:&epN length:sizeof(epN) atIndex:21]; [re setVertexTexture:clipTex1 atIndex:6];
        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:kMeshResNear * kMeshResNear * 6];
        [re setVertexBytes:&epF length:sizeof(epF) atIndex:21]; [re setVertexTexture:farTex1 atIndex:6];
        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:kMeshResFar * kMeshResFar * 6];
        [re setRenderPipelineState:psoSky]; [re setDepthStencilState:dsOff];
        [re setFragmentBytes:&u length:sizeof(u) atIndex:26]; [re setFragmentBytes:&recipe length:sizeof(recipe) atIndex:27];
        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [re endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    auto run_grass_draw = [&](const GrassFrameUniforms& u) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = colTex; rp.colorAttachments[0].loadAction = MTLLoadActionLoad; rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.depthAttachment.texture = depTex; rp.depthAttachment.loadAction = MTLLoadActionLoad; rp.depthAttachment.storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
        [re setRenderPipelineState:psoGrass]; [re setDepthStencilState:dsOn]; [re setCullMode:MTLCullModeNone];
        [re setVertexBytes:&u length:sizeof(u) atIndex:13]; [re setVertexBytes:&recipe length:sizeof(recipe) atIndex:14];
        [re setVertexBuffer:instBuf offset:0 atIndex:15]; [re setVertexBuffer:stampBuf offset:0 atIndex:16];
        [re setFragmentBytes:&u length:sizeof(u) atIndex:17]; [re setFragmentBytes:&recipe length:sizeof(recipe) atIndex:18];
        [re setFragmentTexture:shdTex atIndex:4]; [re setFragmentSamplerState:shdSamp atIndex:1];
        for (uint32_t t = 0; t < 3; ++t) {
            [re setVertexBytes:&t length:sizeof(t) atIndex:12];
            [re drawPrimitives:MTLPrimitiveTypeTriangleStrip indirectBuffer:argsBuf indirectBufferOffset:t * sizeof(DrawIndirectArgs)];
        }
        [re endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    auto run_props_and_leaves_draw = [&](const GrassFrameUniforms& u, const LeafFrameUniforms& lu, double& out_leaf_draw_ms) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = colTex; rp.colorAttachments[0].loadAction = MTLLoadActionLoad; rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.depthAttachment.texture = depTex; rp.depthAttachment.loadAction = MTLLoadActionLoad; rp.depthAttachment.storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
        [re setRenderPipelineState:psoProps]; [re setDepthStencilState:dsOn]; [re setCullMode:MTLCullModeNone];
        [re setVertexBytes:&u length:sizeof(u) atIndex:16]; [re setVertexBytes:&lastPropCfg length:sizeof(lastPropCfg) atIndex:17];
        [re setVertexBuffer:propVertBuf offset:0 atIndex:18]; [re setVertexBuffer:propInstBuf offset:0 atIndex:19]; [re setVertexBuffer:stampBuf offset:0 atIndex:20];
        [re setFragmentBytes:&u length:sizeof(u) atIndex:21]; [re setFragmentBytes:&recipe length:sizeof(recipe) atIndex:22];
        [re setFragmentTexture:shdTex atIndex:4]; [re setFragmentSamplerState:shdSamp atIndex:1];
        [re setFragmentTexture:barkT0 atIndex:5]; [re setFragmentTexture:barkT1 atIndex:6];
        [re setFragmentTexture:granT0 atIndex:7]; [re setFragmentTexture:granT1 atIndex:8];
        [re setFragmentTexture:topT0  atIndex:9]; [re setFragmentTexture:topT1  atIndex:10];
        [re setFragmentTexture:clipTex0 atIndex:11]; [re setFragmentTexture:clipTex1 atIndex:12];
        [re setFragmentTexture:farTex0  atIndex:13]; [re setFragmentTexture:farTex1  atIndex:14];
        [re setFragmentSamplerState:repSamp atIndex:2]; [re setFragmentSamplerState:linSamp atIndex:3];
        for (uint32_t b = 0; b < kNumPropBuckets; ++b) {
            [re setVertexBytes:&b length:sizeof(b) atIndex:15];
            [re drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexType:MTLIndexTypeUInt32
                          indexBuffer:propIdxBuf indexBufferOffset:0
                       indirectBuffer:propArgsBuf indirectBufferOffset:b * sizeof(DrawIndexedIndirectArgs)];
        }
        [re endEncoding]; [cb commit]; [cb waitUntilCompleted];
        double props_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;

        id<MTLCommandBuffer> cb2 = [q commandBuffer];
        MTLRenderPassDescriptor* rp2 = [MTLRenderPassDescriptor renderPassDescriptor];
        rp2.colorAttachments[0].texture = colTex; rp2.colorAttachments[0].loadAction = MTLLoadActionLoad; rp2.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp2.depthAttachment.texture = depTex; rp2.depthAttachment.loadAction = MTLLoadActionLoad; rp2.depthAttachment.storeAction = MTLStoreActionDontCare;
        id<MTLRenderCommandEncoder> re2 = [cb2 renderCommandEncoderWithDescriptor:rp2];
        [re2 setRenderPipelineState:psoLeaves]; [re2 setDepthStencilState:dsOn]; [re2 setCullMode:MTLCullModeNone];
        [re2 setVertexBytes:&lu length:sizeof(lu) atIndex:13]; [re2 setVertexBuffer:leafBuf offset:0 atIndex:14]; [re2 setVertexBuffer:leafVisBuf offset:0 atIndex:15];
        [re2 setFragmentBytes:&lu length:sizeof(lu) atIndex:16]; [re2 setFragmentBytes:&recipe length:sizeof(recipe) atIndex:17];
        [re2 setFragmentTexture:shdTex atIndex:4]; [re2 setFragmentSamplerState:shdSamp atIndex:2];
        [re2 drawPrimitives:MTLPrimitiveTypeTriangle indirectBuffer:leafArgsBuf indirectBufferOffset:0];
        [re2 endEncoding]; [cb2 commit]; [cb2 waitUntilCompleted];
        out_leaf_draw_ms = (cb2.GPUEndTime - cb2.GPUStartTime) * 1000.0;
        return props_ms;
    };

    std::vector<uint8_t> rgba((size_t)kWidth * kHeight * 4);
    auto render_scene = [&](simd::float3 eye, simd::float3 target, float fov, float wind_t,
                            simd::float3 player_pos, float imp_side, float fog_d, int leaf_steps,
                            const std::string& png_name, GrassFrameUniforms* out_u = nullptr, LeafFrameUniforms* out_lu = nullptr) {
        uint32_t n_st = build_contact_stamps(player_pos, imp_side, (ContactStamp*)stampBuf.contents);
        GrassFrameUniforms u = make_frame_uniforms(eye, target, fov, wind_t, seed, recipe, clipOrig, clipSpan, nearOrig, nearSpan, farOrig, farSpan, player_pos, n_st, fog_d);
        LeafFrameUniforms lu = make_leaf_uniforms(u, player_pos, 0.022f, n_st, seed);
        init_leaves(lu);
        for (int s = 0; s < leaf_steps; ++s) { lu.camera_fwd_time.w = wind_t + (float)s * 0.022f; run_leaves_physics(lu); }
        run_grass_compute(u); run_props_compute(u); run_shadow(u, lu); run_ground(u); run_grass_draw(u);
        double ld = 0.0; run_props_and_leaves_draw(u, lu, ld);
        [colTex getBytes:rgba.data() bytesPerRow:kWidth * 4 fromRegion:MTLRegionMake2D(0, 0, kWidth, kHeight) mipmapLevel:0];
        save_rgba_png(outDir + "/" + png_name, rgba.data(), kWidth, kHeight);
        if (out_u) *out_u = u;
        if (out_lu) *out_lu = lu;
    };

    GrassFrameUniforms u_bench = {}; LeafFrameUniforms lu_bench = {};
    if (biomeName == "alpine") {
        render_scene(simd::make_float3(-1.32f, 2.02f, 3.22f), simd::make_float3(0.52f, -0.78f, -7.80f),
                     43.0f, 1.35f, heroPlayer, heroSide, 0.0038f, 14, "pass_h_alpine_fv4.png", &u_bench, &lu_bench);
        uint32_t bcounts[kNumPropBuckets] = {};
        auto* pa0 = (DrawIndexedIndirectArgs*)propArgsBuf.contents;
        for (uint32_t b = 0; b < kNumPropBuckets; ++b) bcounts[b] = pa0[b].instanceCount;
        simd::float3 hpos = simd::make_float3(1.6f, 0.3f, -1.8f); float hsc = 1.0f, hyaw = 0.0f;
        find_hero_prop((simd::float4*)propInstBuf.contents, bcounts, 7u, simd::make_float3(1.8f, 0.3f, -1.6f), hpos, hsc, hyaw);
        render_scene(hpos + simd::make_float3(-1.35f * hsc, 0.55f * hsc, 1.35f * hsc), hpos + simd::make_float3(0.05f, 0.16f * hsc, -0.10f),
                     38.0f, 1.35f, heroPlayer, heroSide, 0.0030f, 10, "pass_h_closeup_skirt_blend.png");
    } else {
        render_scene(simd::make_float3(-0.52f, 1.92f, 3.25f), simd::make_float3(0.35f, -1.05f, -6.50f),
                     42.0f, 1.35f, heroPlayer, heroSide, 0.0072f, 16, "pass_h_forest_fv4.png", &u_bench, &lu_bench);
    }

    auto* ga = (DrawIndirectArgs*)argsBuf.contents;
    uint32_t blades_lod0 = ga[0].instanceCount, blades_lod1 = ga[1].instanceCount, blades_lod2 = ga[2].instanceCount;
    auto* pa = (DrawIndexedIndirectArgs*)propArgsBuf.contents;
    uint32_t total_props = 0u, props_by_arch[8] = {}, near_phys_props = 0u;
    auto* pinst = (simd::float4*)propInstBuf.contents;
    for (uint32_t b = 0; b < kNumPropBuckets; ++b) {
        total_props += pa[b].instanceCount; props_by_arch[b / kNumPropLods] += pa[b].instanceCount;
        uint32_t a = b / kNumPropLods;
        if (a == 4u || a == 5u) {
            uint32_t cnt = std::min(pa[b].instanceCount, kMaxPerPropBucket);
            for (uint32_t k = 0; k < cnt; ++k)
                if ((uint32_t)(pinst[(b * kMaxPerPropBucket + k) * 4 + 3].x + 0.5f) >= 16u) ++near_phys_props;
        }
    }
    uint32_t vis_leaves = ((DrawIndirectArgs*)leafArgsBuf.contents)[0].instanceCount;

    // Benchmark 60 frames @ 100% 1080p (10 warmup + 60 timed)
    build_contact_stamps(heroPlayer, heroSide, (ContactStamp*)stampBuf.contents);
    init_leaves(lu_bench);
    for (int w = 0; w < 10; ++w) {
        double ld = 0.0;
        run_grass_compute(u_bench); run_props_compute(u_bench); run_leaves_physics(lu_bench);
        run_shadow(u_bench, lu_bench); run_ground(u_bench); run_grass_draw(u_bench);
        run_props_and_leaves_draw(u_bench, lu_bench, ld);
    }
    BiomeBenchResult br = { dev.name.UTF8String, biomeName, bake_ms, {}, {}, {}, {}, {}, {}, {}, {},
                            blades_lod0, blades_lod1, blades_lod2, total_props, near_phys_props, vis_leaves, {} };
    for (int i = 0; i < 8; ++i) br.props_by_arch[i] = props_by_arch[i];
    for (int f = 0; f < 60; ++f) {
        float t = 1.35f + (float)f * 0.0167f; u_bench.camera_fwd_time.w = t; lu_bench.camera_fwd_time.w = t;
        double mgc = run_grass_compute(u_bench), mpc = run_props_compute(u_bench), mlp = run_leaves_physics(lu_bench);
        double ms = run_shadow(u_bench, lu_bench), mg = run_ground(u_bench), mgd = run_grass_draw(u_bench);
        double mld = 0.0, mpd = run_props_and_leaves_draw(u_bench, lu_bench, mld);
        double mleaf = mlp + mld;
        br.gnd.push_back(mg); br.shd.push_back(ms); br.gcs.push_back(mgc); br.gdrw.push_back(mgd);
        br.pcs.push_back(mpc); br.pdrw.push_back(mpd); br.lphys.push_back(mleaf);
        br.tot.push_back(mg + ms + mgc + mgd + mpc + mpd + mleaf);
    }
    write_biome_metrics_json(outDir + "/biome_metrics_" + biomeName + ".json", br);
}
return 0;
}
