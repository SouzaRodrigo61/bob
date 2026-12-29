#pragma once
// ============================================================================
// Aethera Bio-Surface R7 — Onda 3 Integrated Metal Host Helpers
// GPU-baked 2048px Feather Atlas + 2048px Skin/Extremities Atlas (11 mip, 16x Aniso),
// 4x MSAA + 2048x2048 PCF Shadow Map + PNG I/O & Compositing.
// Zero external dependencies. License: MIT.
// ============================================================================

#import <Metal/Metal.h>
#include "integrated_math_io_r7.h"
#include <array>
#include <chrono>
#include <cstdio>

namespace aethera::r7::integrated {

struct alignas(16) IntegratedUniformsR7 {
    Mat4 viewProj;
    Mat4 lightViewProj;
    Mat4 invViewProj;
    Vec4 camPos_exposure;
    Vec4 keyDir_int;
    Vec4 keyColor_envId;
    Vec4 fillDir_int;
    Vec4 fillColor_diag;
    Vec4 rimDir_int;
    Vec4 rimColor_anim;
    Vec4 params;
};

struct MeshGPU {
    id<MTLBuffer> vb = nil;
    id<MTLBuffer> ib = nil;
    uint32_t indexCount = 0;
    uint32_t triCount = 0;
    size_t bytes = 0;
};

struct GroomBucketGPU {
    id<MTLBuffer> instBuf = nil;
    uint32_t count = 0;
    size_t bytes = 0;
};

struct RenderTargetR7 {
    uint32_t width = 1920, height = 1080;
    id<MTLTexture> msaaColor = nil;
    id<MTLTexture> resolveColor = nil;
    id<MTLTexture> msaaDepth = nil;
};

struct IntegratedCtxR7 {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    std::string deviceName;

    // Pipelines
    id<MTLRenderPipelineState> psoSky = nil;
    id<MTLRenderPipelineState> psoShadowMesh = nil;
    id<MTLRenderPipelineState> psoShadowFeather = nil;
    id<MTLRenderPipelineState> psoMesh = nil;
    id<MTLRenderPipelineState> psoCornea = nil;
    id<MTLRenderPipelineState> psoFeather = nil;

    id<MTLDepthStencilState> depthWrite = nil;
    id<MTLDepthStencilState> depthReadOnly = nil;
    id<MTLDepthStencilState> depthNone = nil;
    id<MTLSamplerState> anisoSampler = nil;
    id<MTLSamplerState> shadowSampler = nil;

    // GPU-Baked 2048px Atlases (11 mips, 16x Aniso)
    id<MTLTexture> featherAlbAlpha = nil;
    id<MTLTexture> featherNormH = nil;
    id<MTLTexture> featherRMA = nil;
    id<MTLTexture> featherBarbMeta = nil;
    id<MTLTexture> skinAlb = nil;
    id<MTLTexture> skinNormH = nil;
    id<MTLTexture> skinRMA = nil;
    id<MTLTexture> shadowMap = nil;

    // Scene Geometry
    MeshGPU opaqueMesh, corneaMesh, groundMesh;
    aethera_r7::FeatherTemplateLibraryR7 featherLib;
    id<MTLBuffer> featherVB = nil;
    id<MTLBuffer> featherIB = nil;
    std::array<std::array<GroomBucketGPU, 8>, 4> groomBuckets;

    // Telemetry
    double atlasGenMs = 0.0;
    uint64_t memoryBytes = 0;
    uint64_t totalTriCount = 0;
    uint32_t totalFeatherCount = 0;
};

inline id<MTLTexture> makeAtlasTex(id<MTLDevice> dev, uint32_t sz, uint64_t& memAcc) {
    MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                 width:sz height:sz mipmapped:YES];
    d.usage = MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead;
    d.storageMode = MTLStorageModePrivate;
    // 2048x2048 RGBA8 + full mip chain (~1.333x)
    memAcc += uint64_t(double(sz) * double(sz) * 4.0 * 1.3334);
    return [dev newTextureWithDescriptor:d];
}

inline MeshGPU uploadMesh(id<MTLDevice> dev, const MeshR7& m, uint64_t& memAcc) {
    MeshGPU g{};
    size_t vbSz = m.vertices.size() * sizeof(VertexR7);
    size_t ibSz = m.indices.size() * sizeof(uint32_t);
    g.vb = [dev newBufferWithBytes:m.vertices.data() length:vbSz options:MTLResourceStorageModeShared];
    g.ib = [dev newBufferWithBytes:m.indices.data() length:ibSz options:MTLResourceStorageModeShared];
    g.indexCount = uint32_t(m.indices.size());
    g.triCount   = g.indexCount / 3;
    g.bytes      = vbSz + ibSz;
    memAcc += g.bytes;
    return g;
}

inline RenderTargetR7 createRT(id<MTLDevice> dev, uint32_t w, uint32_t h) {
    RenderTargetR7 rt{w, h, nil, nil, nil};
    MTLTextureDescriptor* mc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:w height:h mipmapped:NO];
    mc.textureType = MTLTextureType2DMultisample; mc.sampleCount = 4;
    mc.usage = MTLTextureUsageRenderTarget; mc.storageMode = MTLStorageModePrivate;
    rt.msaaColor = [dev newTextureWithDescriptor:mc];

    MTLTextureDescriptor* rc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:w height:h mipmapped:NO];
    rc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead; rc.storageMode = MTLStorageModeManaged;
    rt.resolveColor = [dev newTextureWithDescriptor:rc];

    MTLTextureDescriptor* md = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:w height:h mipmapped:NO];
    md.textureType = MTLTextureType2DMultisample; md.sampleCount = 4;
    md.usage = MTLTextureUsageRenderTarget; md.storageMode = MTLStorageModePrivate;
    rt.msaaDepth = [dev newTextureWithDescriptor:md];
    return rt;
}

inline bool initIntegratedCtx(
    IntegratedCtxR7& ctx,
    const std::string& featherBakeLib,
    const std::string& skinBakeLib,
    const std::string& bioShadingLib
) {
    ctx.device = MTLCreateSystemDefaultDevice();
    if (!ctx.device) return false;
    ctx.deviceName = [[ctx.device name] UTF8String];
    ctx.queue = [ctx.device newCommandQueue];

    auto loadLib = [&](const std::string& p) -> id<MTLLibrary> {
        NSError* err = nil;
        NSURL* u = [NSURL fileURLWithPath:[NSString stringWithUTF8String:p.c_str()]];
        id<MTLLibrary> l = [ctx.device newLibraryWithURL:u error:&err];
        if (!l) std::fprintf(stderr, "Failed to load metallib %s: %s\n", p.c_str(), [[err localizedDescription] UTF8String]);
        return l;
    };

    id<MTLLibrary> libFB = loadLib(featherBakeLib);
    id<MTLLibrary> libSB = loadLib(skinBakeLib);
    id<MTLLibrary> libSh = loadLib(bioShadingLib);
    if (!libFB || !libSB || !libSh) return false;

    // 1. Allocate & Bake 2x 2048px GPU Atlases (11 mips) + Measure exact atlas_gen_ms
    ctx.featherAlbAlpha = makeAtlasTex(ctx.device, 2048, ctx.memoryBytes);
    ctx.featherNormH    = makeAtlasTex(ctx.device, 2048, ctx.memoryBytes);
    ctx.featherRMA      = makeAtlasTex(ctx.device, 2048, ctx.memoryBytes);
    ctx.featherBarbMeta = makeAtlasTex(ctx.device, 2048, ctx.memoryBytes);
    ctx.skinAlb         = makeAtlasTex(ctx.device, 2048, ctx.memoryBytes);
    ctx.skinNormH       = makeAtlasTex(ctx.device, 2048, ctx.memoryBytes);
    ctx.skinRMA         = makeAtlasTex(ctx.device, 2048, ctx.memoryBytes);

    NSError* err = nil;
    id<MTLComputePipelineState> cpsFeather = [ctx.device newComputePipelineStateWithFunction:[libFB newFunctionWithName:@"cs_bake_feather_atlas_r7"] error:&err];
    id<MTLComputePipelineState> cpsSkin    = [ctx.device newComputePipelineStateWithFunction:[libSB newFunctionWithName:@"cs_bake_skin_atlas_r7"] error:&err];
    if (!cpsFeather || !cpsSkin) return false;

    auto t0 = std::chrono::steady_clock::now();
    {
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cmd computeCommandEncoder];
        MTLSize grid = MTLSizeMake(2048, 2048, 1);
        MTLSize tg   = MTLSizeMake(16, 16, 1);
        [ce setComputePipelineState:cpsFeather];
        [ce setTexture:ctx.featherAlbAlpha atIndex:0];
        [ce setTexture:ctx.featherNormH    atIndex:1];
        [ce setTexture:ctx.featherRMA      atIndex:2];
        [ce setTexture:ctx.featherBarbMeta atIndex:3];
        [ce dispatchThreads:grid threadsPerThreadgroup:tg];

        [ce setComputePipelineState:cpsSkin];
        [ce setTexture:ctx.skinAlb   atIndex:0];
        [ce setTexture:ctx.skinNormH atIndex:1];
        [ce setTexture:ctx.skinRMA   atIndex:2];
        [ce dispatchThreads:grid threadsPerThreadgroup:tg];
        [ce endEncoding];

        id<MTLBlitCommandEncoder> bl = [cmd blitCommandEncoder];
        [bl generateMipmapsForTexture:ctx.featherAlbAlpha];
        [bl generateMipmapsForTexture:ctx.featherNormH];
        [bl generateMipmapsForTexture:ctx.featherRMA];
        [bl generateMipmapsForTexture:ctx.featherBarbMeta];
        [bl generateMipmapsForTexture:ctx.skinAlb];
        [bl generateMipmapsForTexture:ctx.skinNormH];
        [bl generateMipmapsForTexture:ctx.skinRMA];
        [bl endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }
    auto t1 = std::chrono::steady_clock::now();
    ctx.atlasGenMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // 2. Shadow map (2048x2048 Depth32Float)
    MTLTextureDescriptor* smd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:2048 height:2048 mipmapped:NO];
    smd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead; smd.storageMode = MTLStorageModePrivate;
    ctx.shadowMap = [ctx.device newTextureWithDescriptor:smd];
    ctx.memoryBytes += 2048ULL * 2048ULL * 4ULL;

    // 3. Samplers & Depth states
    MTLSamplerDescriptor* asd = [MTLSamplerDescriptor new];
    asd.minFilter = MTLSamplerMinMagFilterLinear; asd.magFilter = MTLSamplerMinMagFilterLinear;
    asd.mipFilter = MTLSamplerMipFilterLinear; asd.maxAnisotropy = 16;
    asd.sAddressMode = MTLSamplerAddressModeClampToEdge; asd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    ctx.anisoSampler = [ctx.device newSamplerStateWithDescriptor:asd];

    MTLSamplerDescriptor* ssd = [MTLSamplerDescriptor new];
    ssd.minFilter = MTLSamplerMinMagFilterNearest; ssd.magFilter = MTLSamplerMinMagFilterNearest;
    ssd.sAddressMode = MTLSamplerAddressModeClampToEdge; ssd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    ctx.shadowSampler = [ctx.device newSamplerStateWithDescriptor:ssd];

    MTLDepthStencilDescriptor* dsd = [MTLDepthStencilDescriptor new];
    dsd.depthCompareFunction = MTLCompareFunctionLessEqual; dsd.depthWriteEnabled = YES;
    ctx.depthWrite = [ctx.device newDepthStencilStateWithDescriptor:dsd];
    dsd.depthWriteEnabled = NO;
    ctx.depthReadOnly = [ctx.device newDepthStencilStateWithDescriptor:dsd];
    dsd.depthCompareFunction = MTLCompareFunctionAlways;
    ctx.depthNone = [ctx.device newDepthStencilStateWithDescriptor:dsd];

    // 4. Graphics Pipelines
    auto makePSO = [&](NSString* vs, NSString* fs, bool isShadow, bool alphaBlend) -> id<MTLRenderPipelineState> {
        MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [libSh newFunctionWithName:vs];
        d.fragmentFunction = fs ? [libSh newFunctionWithName:fs] : nil;
        d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        if (!isShadow) {
            d.rasterSampleCount = 4;
            d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            if (alphaBlend) {
                d.colorAttachments[0].blendingEnabled = YES;
                d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
                d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
                d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
                d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            }
        }
        NSError* pe = nil;
        id<MTLRenderPipelineState> pso = [ctx.device newRenderPipelineStateWithDescriptor:d error:&pe];
        if (!pso) std::fprintf(stderr, "PSO %s failed: %s\n", [vs UTF8String], [[pe localizedDescription] UTF8String]);
        return pso;
    };

    ctx.psoSky           = makePSO(@"vs_sky_r7",            @"fs_sky_r7",            false, false);
    ctx.psoShadowMesh    = makePSO(@"vs_shadow_mesh_r7",    nil,                     true,  false);
    ctx.psoShadowFeather = makePSO(@"vs_shadow_feather_r7", @"fs_shadow_feather_r7", true,  false);
    ctx.psoMesh          = makePSO(@"vs_mesh_r7",           @"fs_mesh_r7",           false, false);
    ctx.psoCornea        = makePSO(@"vs_cornea_r7",         @"fs_cornea_r7",         false, true);
    ctx.psoFeather       = makePSO(@"vs_feather_r7",        @"fs_feather_r7",        false, false);

    // 5. Build & Upload Unified R7 Scene
    IntegratedSceneR7 sc = build_integrated_rooster_r7();
    ctx.opaqueMesh = uploadMesh(ctx.device, sc.opaqueMesh, ctx.memoryBytes);
    ctx.corneaMesh = uploadMesh(ctx.device, sc.corneaMesh, ctx.memoryBytes);
    ctx.groundMesh = uploadMesh(ctx.device, sc.groundMesh, ctx.memoryBytes);
    ctx.totalTriCount = ctx.opaqueMesh.triCount + ctx.corneaMesh.triCount + ctx.groundMesh.triCount;

    ctx.featherLib = aethera_r7::buildFeatherTemplateLibraryR7();
    size_t fvbSz = ctx.featherLib.vertices.size() * sizeof(aethera_r7::FeatherVertexR7);
    size_t fibSz = ctx.featherLib.indices.size() * sizeof(uint32_t);
    ctx.featherVB = [ctx.device newBufferWithBytes:ctx.featherLib.vertices.data() length:fvbSz options:MTLResourceStorageModeShared];
    ctx.featherIB = [ctx.device newBufferWithBytes:ctx.featherLib.indices.data()  length:fibSz options:MTLResourceStorageModeShared];
    ctx.memoryBytes += fvbSz + fibSz;

    ctx.totalFeatherCount = sc.groom.stats.totalFeathers;
    for (int l = 1; l <= 3; ++l) {
        for (int f = 0; f < 8; ++f) {
            const auto& v = sc.groom.buckets[l][f];
            if (v.empty()) continue;
            size_t bsz = v.size() * sizeof(FeatherInstanceR7);
            ctx.groomBuckets[l][f].instBuf = [ctx.device newBufferWithBytes:v.data() length:bsz options:MTLResourceStorageModeShared];
            ctx.groomBuckets[l][f].count = uint32_t(v.size());
            ctx.groomBuckets[l][f].bytes = bsz;
            ctx.memoryBytes += bsz;
            ctx.totalTriCount += uint64_t(v.size()) * uint64_t(ctx.featherLib.slices[f].indexCount / 3);
        }
    }
    return true;
}

// Execute full 2-pass frame (2048 PCF Shadow + 4x MSAA Main) and return GPU elapsed ms
inline double renderFrameGPU(
    const IntegratedCtxR7& ctx, const RenderTargetR7& rt,
    const IntegratedUniformsR7& u, std::vector<uint8_t>* outRGBA
) {
    id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];

    // Pass 1: 2048x2048 Shadow Map
    {
        MTLRenderPassDescriptor* sp = [MTLRenderPassDescriptor renderPassDescriptor];
        sp.depthAttachment.texture = ctx.shadowMap;
        sp.depthAttachment.loadAction = MTLLoadActionClear;
        sp.depthAttachment.storeAction = MTLStoreActionStore;
        sp.depthAttachment.clearDepth = 1.0;
        id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:sp];
        [enc setDepthStencilState:ctx.depthWrite];
        [enc setCullMode:MTLCullModeNone];
        [enc setRenderPipelineState:ctx.psoShadowMesh];
        [enc setVertexBytes:&u length:sizeof(u) atIndex:0];
        [enc setVertexBuffer:ctx.opaqueMesh.vb offset:0 atIndex:1];
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:ctx.opaqueMesh.indexCount indexType:MTLIndexTypeUInt32 indexBuffer:ctx.opaqueMesh.ib indexBufferOffset:0];

        [enc setRenderPipelineState:ctx.psoShadowFeather];
        [enc setVertexBuffer:ctx.featherVB offset:0 atIndex:2];
        [enc setFragmentTexture:ctx.featherAlbAlpha atIndex:0];
        [enc setFragmentSamplerState:ctx.anisoSampler atIndex:0];
        for (int l = 1; l <= 3; ++l) {
            for (int f = 0; f < 8; ++f) {
                const auto& b = ctx.groomBuckets[l][f];
                if (!b.count) continue;
                const auto& sl = ctx.featherLib.slices[f];
                [enc setVertexBuffer:b.instBuf offset:0 atIndex:3];
                [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:sl.indexCount indexType:MTLIndexTypeUInt32
                               indexBuffer:ctx.featherIB indexBufferOffset:sl.indexOffset * sizeof(uint32_t) instanceCount:b.count];
            }
        }
        [enc endEncoding];
    }

    // Pass 2: 4x MSAA Sky + Ground + Opaque Anatomy/Head/Feet + 3-Layer Feathers + Transparent Cornea
    {
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = rt.msaaColor;
        rp.colorAttachments[0].resolveTexture = rt.resolveColor;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0.1, 0.1, 0.1, 1.0);
        rp.depthAttachment.texture = rt.msaaDepth;
        rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.storeAction = MTLStoreActionDontCare;
        rp.depthAttachment.clearDepth = 1.0;

        id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rp];
        [enc setCullMode:MTLCullModeNone];
        [enc setVertexBytes:&u length:sizeof(u) atIndex:0];
        [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
        [enc setFragmentTexture:ctx.featherAlbAlpha atIndex:0];
        [enc setFragmentTexture:ctx.featherNormH    atIndex:1];
        [enc setFragmentTexture:ctx.featherRMA      atIndex:2];
        [enc setFragmentTexture:ctx.featherBarbMeta atIndex:3];
        [enc setFragmentTexture:ctx.skinAlb         atIndex:4];
        [enc setFragmentTexture:ctx.skinNormH       atIndex:5];
        [enc setFragmentTexture:ctx.skinRMA         atIndex:6];
        [enc setFragmentTexture:ctx.shadowMap       atIndex:7];
        [enc setFragmentSamplerState:ctx.anisoSampler  atIndex:0];
        [enc setFragmentSamplerState:ctx.shadowSampler atIndex:1];

        // 2a. Sky / Studio Backdrop
        [enc setRenderPipelineState:ctx.psoSky];
        [enc setDepthStencilState:ctx.depthNone];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

        // 2b. Ground & Opaque Rooster (Dermal Core + Worker E Head/Comb/Wattles/Beak/Iris/Scaled Legs)
        [enc setRenderPipelineState:ctx.psoMesh];
        [enc setDepthStencilState:ctx.depthWrite];
        [enc setVertexBuffer:ctx.groundMesh.vb offset:0 atIndex:1];
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:ctx.groundMesh.indexCount indexType:MTLIndexTypeUInt32 indexBuffer:ctx.groundMesh.ib indexBufferOffset:0];
        [enc setVertexBuffer:ctx.opaqueMesh.vb offset:0 atIndex:1];
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:ctx.opaqueMesh.indexCount indexType:MTLIndexTypeUInt32 indexBuffer:ctx.opaqueMesh.ib indexBufferOffset:0];

        // 2c. 3-Layer Soft Biological Feathers
        [enc setRenderPipelineState:ctx.psoFeather];
        [enc setVertexBuffer:ctx.featherVB offset:0 atIndex:2];
        for (int l = 1; l <= 3; ++l) {
            for (int f = 0; f < 8; ++f) {
                const auto& b = ctx.groomBuckets[l][f];
                if (!b.count) continue;
                const auto& sl = ctx.featherLib.slices[f];
                [enc setVertexBuffer:b.instBuf offset:0 atIndex:3];
                [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:sl.indexCount indexType:MTLIndexTypeUInt32
                               indexBuffer:ctx.featherIB indexBufferOffset:sl.indexOffset * sizeof(uint32_t) instanceCount:b.count];
            }
        }

        // 2d. Transparent Convex Cornea Dome
        [enc setRenderPipelineState:ctx.psoCornea];
        [enc setDepthStencilState:ctx.depthReadOnly];
        [enc setVertexBuffer:ctx.corneaMesh.vb offset:0 atIndex:1];
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:ctx.corneaMesh.indexCount indexType:MTLIndexTypeUInt32 indexBuffer:ctx.corneaMesh.ib indexBufferOffset:0];
        [enc endEncoding];
    }

    if (outRGBA) {
        id<MTLBlitCommandEncoder> bl = [cmd blitCommandEncoder];
        [bl synchronizeResource:rt.resolveColor];
        [bl endEncoding];
    }

    auto cpu0 = std::chrono::steady_clock::now();
    [cmd commit];
    [cmd waitUntilCompleted];
    auto cpu1 = std::chrono::steady_clock::now();

    double gpuMs = (cmd.GPUEndTime > cmd.GPUStartTime)
        ? (cmd.GPUEndTime - cmd.GPUStartTime) * 1000.0
        : std::chrono::duration<double, std::milli>(cpu1 - cpu0).count();

    if (outRGBA) {
        outRGBA->resize(size_t(rt.width) * rt.height * 4);
        [rt.resolveColor getBytes:outRGBA->data() bytesPerRow:rt.width * 4
                       fromRegion:MTLRegionMake2D(0, 0, rt.width, rt.height) mipmapLevel:0];
    }
    return gpuMs;
}

} // namespace aethera::r7::integrated
