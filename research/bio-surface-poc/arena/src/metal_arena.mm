// Aethera Procedural Biological Surface System — Isolated Native Metal 3 Arena R2 (C++23 / Obj-C++)
// Renders Gate G1 (8 Feather Templates Board), Gate G2 (6 Layers + 10 Captures with 2048x2048 PCF Shadows,
// Natural Earth Ground & Physical Sky), and executes Gate G6 (Apple M4 Pro 1920x1080 Benchmark).
// License: MIT

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

#include "metal_benchmark.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace arena;

namespace {

bool saveRGBA8ToPNG(const std::string& path, const uint8_t* rgba, uint32_t width, uint32_t height) {
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGDataProviderRef provider = CGDataProviderCreateWithData(nullptr, rgba, size_t(width) * height * 4, nullptr);
    CGImageRef image = CGImageCreate(
        width, height, 8, 32, size_t(width) * 4, cs,
        static_cast<CGBitmapInfo>(kCGBitmapByteOrderDefault) | static_cast<CGBitmapInfo>(kCGImageAlphaLast),
        provider, nullptr, false, kCGRenderingIntentDefault
    );
    NSString* nsPath = [NSString stringWithUTF8String:path.c_str()];
    NSURL* url = [NSURL fileURLWithPath:nsPath];
    CGImageDestinationRef dest = CGImageDestinationCreateWithURL(
        (__bridge CFURLRef)url, (__bridge CFStringRef)UTTypePNG.identifier, 1, nullptr);
    bool ok = false;
    if (dest && image) {
        CGImageDestinationAddImage(dest, image, nullptr);
        ok = CGImageDestinationFinalize(dest);
    }
    if (dest) CFRelease(dest);
    if (image) CGImageRelease(image);
    if (provider) CGDataProviderRelease(provider);
    if (cs) CGColorSpaceRelease(cs);
    return ok;
}

RenderTarget createRenderTarget(id<MTLDevice> device, uint32_t w, uint32_t h) {
    RenderTarget rt{w, h, nil, nil, nil};
    MTLTextureDescriptor* msaaDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                        width:w height:h mipmapped:NO];
    msaaDesc.textureType = MTLTextureType2DMultisample;
    msaaDesc.sampleCount = 4;
    msaaDesc.usage = MTLTextureUsageRenderTarget;
    msaaDesc.storageMode = MTLStorageModePrivate;
    rt.msaaColor = [device newTextureWithDescriptor:msaaDesc];

    MTLTextureDescriptor* resDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                       width:w height:h mipmapped:NO];
    resDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    resDesc.storageMode = MTLStorageModeManaged;
    rt.resolveColor = [device newTextureWithDescriptor:resDesc];

    MTLTextureDescriptor* depthDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                         width:w height:h mipmapped:NO];
    depthDesc.textureType = MTLTextureType2DMultisample;
    depthDesc.sampleCount = 4;
    depthDesc.usage = MTLTextureUsageRenderTarget;
    depthDesc.storageMode = MTLStorageModePrivate;
    rt.msaaDepth = [device newTextureWithDescriptor:depthDesc];
    return rt;
}

GPUMesh uploadMesh(id<MTLDevice> device, const std::vector<ArenaVertex>& verts, const std::vector<uint32_t>& inds) {
    GPUMesh m{};
    if (!verts.empty())
        m.vb = [device newBufferWithBytes:verts.data() length:verts.size() * sizeof(ArenaVertex) options:MTLResourceStorageModeShared];
    if (!inds.empty()) {
        m.ib = [device newBufferWithBytes:inds.data() length:inds.size() * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        m.indexCount = static_cast<uint32_t>(inds.size());
    }
    return m;
}

GPUMesh buildGroundDisk(id<MTLDevice> device, float radius = 14.0f) {
    std::vector<ArenaVertex> v;
    std::vector<uint32_t> idx;
    const int segs = 48;
    v.push_back({{{0, 0, 0}, 0.5f}, {{0, 0, 1}, 0.5f}, {{1, 0, 0}, 8.0f}, {{1, 1, 1}, 0.0f}, {0, 1, 0, 0}});
    for (int i = 0; i <= segs; ++i) {
        float a = float(i) / float(segs) * kTwoPi;
        v.push_back({{{std::cos(a) * radius, std::sin(a) * radius, 0.0f}, 0.0f},
                     {{0, 0, 1}, 0.0f}, {{1, 0, 0}, 8.0f}, {{1, 1, 1}, 0.0f}, {0, 1, 0, 0}});
        if (i < segs) { idx.push_back(0); idx.push_back(uint32_t(i + 1)); idx.push_back(uint32_t(i + 2)); }
    }
    // 3D farm grass tufts, dry straw blades & soil pebbles around the rooster's feet
    Rng rng(0x62A5501u);
    for (int tuft = 0; tuft < 42; ++tuft) {
        float ang = rng.range(0.0f, kTwoPi), dist = rng.range(0.16f, 0.95f);
        Vec3 base = {std::cos(ang) * dist, std::sin(ang) * dist, 0.0f};
        bool dryStraw = (tuft % 3 == 0);
        for (int b = 0; b < 6 + (tuft % 4); ++b) {
            float ba = rng.range(0.0f, kTwoPi), h = rng.range(0.025f, 0.072f), w = rng.range(0.0025f, 0.0050f), lean = rng.range(0.012f, 0.038f);
            Vec3 bPos = base + Vec3{rng.range(-0.028f, 0.028f), rng.range(-0.028f, 0.028f), 0.0f};
            Vec3 dir = {std::cos(ba), std::sin(ba), 0.0f}, side = {-dir.y * w, dir.x * w, 0.0f};
            Vec3 mid = bPos + dir * (lean * 0.45f) + Vec3{0, 0, h * 0.55f}, tip = bPos + dir * lean + Vec3{0, 0, h};
            Vec3 nrm = normalize(Vec3{dir.x * 0.3f, dir.y * 0.3f, 0.95f});
            Vec3 c0 = dryStraw ? Vec3{0.26f, 0.19f, 0.08f} : Vec3{0.08f, 0.16f, 0.04f};
            Vec3 c1 = dryStraw ? Vec3{0.44f, 0.34f, 0.15f} : Vec3{0.20f, 0.30f, 0.07f};
            uint32_t bv = static_cast<uint32_t>(v.size());
            v.push_back({{bPos - side, 0.0f}, {nrm, 0.0f}, {{0, 0, 1}, 10.0f}, {c0, 0.0f}, {0, 1, 0, 0}});
            v.push_back({{bPos + side, 1.0f}, {nrm, 0.0f}, {{0, 0, 1}, 10.0f}, {c0, 0.0f}, {0, 1, 0, 0}});
            v.push_back({{mid - side * 0.6f, 0.0f}, {nrm, 0.5f}, {{0, 0, 1}, 10.0f}, {lerp3(c0, c1, 0.5f), 0.0f}, {0, 1, 0, 0}});
            v.push_back({{mid + side * 0.6f, 1.0f}, {nrm, 0.5f}, {{0, 0, 1}, 10.0f}, {lerp3(c0, c1, 0.5f), 0.0f}, {0, 1, 0, 0}});
            v.push_back({{tip, 0.5f}, {nrm, 1.0f}, {{0, 0, 1}, 10.0f}, {c1, 0.0f}, {0, 1, 0, 0}});
            idx.insert(idx.end(), {bv, bv+1, bv+2, bv+1, bv+3, bv+2, bv+2, bv+3, bv+4});
        }
    }
    BareMesh pebbles;
    for (int p = 0; p < 65; ++p) {
        float ang = rng.range(0.0f, kTwoPi), dist = rng.range(0.11f, 0.85f);
        float rx = rng.range(0.004f, 0.013f), ry = rng.range(0.004f, 0.012f), rz = rng.range(0.0025f, 0.0065f);
        appendEllipsoid(pebbles, {std::cos(ang) * dist, std::sin(ang) * dist, rz * 0.4f},
                        {rx, ry, rz}, 4, 6, 0, 10.0f, Vec3{0.26f, 0.20f, 0.14f} * rng.range(0.65f, 1.25f), 0.0f);
    }
    uint32_t pBase = static_cast<uint32_t>(v.size());
    v.insert(v.end(), pebbles.vertices.begin(), pebbles.vertices.end());
    for (uint32_t pi : pebbles.indices) idx.push_back(pBase + pi);
    return uploadMesh(device, v, idx);
}

GPUMesh buildSkyDome(id<MTLDevice> device, float radius = 16.0f) {
    BareMesh tmp;
    appendEllipsoid(tmp, {0, 0, 0}, {radius, radius, radius}, 16, 24, 0, 9.0f, {1, 1, 1}, 0.0f);
    return uploadMesh(device, tmp.vertices, tmp.indices);
}

void encodeShadowPass(
    id<MTLCommandBuffer> cmd, const ArenaContext& ctx, const FrameUniforms& u,
    bool drawBare, bool drawFeathers, bool sparseFeathers, int lod
) {
    MTLRenderPassDescriptor* sp = [MTLRenderPassDescriptor renderPassDescriptor];
    sp.depthAttachment.texture = ctx.shadowMap;
    sp.depthAttachment.loadAction = MTLLoadActionClear;
    sp.depthAttachment.storeAction = MTLStoreActionStore;
    sp.depthAttachment.clearDepth = 1.0;

    id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:sp];
    [enc setRenderPipelineState:ctx.shadowPSO];
    [enc setDepthStencilState:ctx.depthState];
    [enc setCullMode:MTLCullModeNone];
    [enc setVertexBytes:&u length:sizeof(FrameUniforms) atIndex:0];

    if (drawBare) {
        [enc setVertexBuffer:ctx.bareGPU.vb offset:0 atIndex:1];
        [enc setVertexBuffer:ctx.bareIdentityInst offset:0 atIndex:2];
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:ctx.bareGPU.indexCount
                         indexType:MTLIndexTypeUInt32 indexBuffer:ctx.bareGPU.ib indexBufferOffset:0 instanceCount:1];
    }
    if (drawFeathers) {
        [enc setVertexBuffer:ctx.featherLibGPU.vb offset:0 atIndex:1];
        for (uint32_t tid = 0; tid < 8; ++tid) {
            uint32_t count = sparseFeathers ? ctx.sparseFeatherCounts[tid] : ctx.fullFeatherCounts[tid];
            if (count == 0) continue;
            id<MTLBuffer> ibuf = sparseFeathers ? ctx.sparseFeatherInstBufs[tid] : ctx.fullFeatherInstBufs[tid];
            const auto& slice = ctx.featherLib.slices[tid][lod];
            [enc setVertexBuffer:ibuf offset:0 atIndex:2];
            [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:slice.indexCount
                             indexType:MTLIndexTypeUInt32 indexBuffer:ctx.featherLibGPU.ib
                     indexBufferOffset:slice.indexOffset * sizeof(uint32_t) instanceCount:count];
        }
    }
    [enc endEncoding];
}

void drawRoosterPass(
    id<MTLRenderCommandEncoder> enc, const ArenaContext& ctx, const FrameUniforms& uniforms,
    bool drawEnv, bool drawBare, bool drawGuides, bool drawFeathers, bool sparseFeathers, int lod
) {
    [enc setRenderPipelineState:ctx.pso];
    [enc setDepthStencilState:ctx.depthState];
    [enc setCullMode:MTLCullModeNone];
    [enc setVertexBytes:&uniforms length:sizeof(FrameUniforms) atIndex:0];
    [enc setFragmentBytes:&uniforms length:sizeof(FrameUniforms) atIndex:0];
    bindAtlasResources(enc, ctx);

    if (drawEnv) {
        [enc setVertexBuffer:ctx.skyGPU.vb offset:0 atIndex:1]; [enc setVertexBuffer:ctx.bareIdentityInst offset:0 atIndex:2];
        [enc setFragmentBuffer:ctx.skyGPU.vb offset:0 atIndex:1]; [enc setFragmentBuffer:ctx.bareIdentityInst offset:0 atIndex:2];
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:ctx.skyGPU.indexCount indexType:MTLIndexTypeUInt32 indexBuffer:ctx.skyGPU.ib indexBufferOffset:0 instanceCount:1];
        [enc setVertexBuffer:ctx.groundGPU.vb offset:0 atIndex:1]; [enc setFragmentBuffer:ctx.groundGPU.vb offset:0 atIndex:1];
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:ctx.groundGPU.indexCount indexType:MTLIndexTypeUInt32 indexBuffer:ctx.groundGPU.ib indexBufferOffset:0 instanceCount:1];
    }
    if (drawBare) {
        [enc setVertexBuffer:ctx.bareGPU.vb offset:0 atIndex:1]; [enc setVertexBuffer:ctx.bareIdentityInst offset:0 atIndex:2];
        [enc setFragmentBuffer:ctx.bareGPU.vb offset:0 atIndex:1]; [enc setFragmentBuffer:ctx.bareIdentityInst offset:0 atIndex:2];
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:ctx.bareGPU.indexCount indexType:MTLIndexTypeUInt32 indexBuffer:ctx.bareGPU.ib indexBufferOffset:0 instanceCount:1];
    }
    if (drawGuides && ctx.guidesGPU.indexCount > 0) {
        [enc setVertexBuffer:ctx.guidesGPU.vb offset:0 atIndex:1]; [enc setVertexBuffer:ctx.bareIdentityInst offset:0 atIndex:2];
        [enc setFragmentBuffer:ctx.guidesGPU.vb offset:0 atIndex:1]; [enc setFragmentBuffer:ctx.bareIdentityInst offset:0 atIndex:2];
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:ctx.guidesGPU.indexCount indexType:MTLIndexTypeUInt32 indexBuffer:ctx.guidesGPU.ib indexBufferOffset:0 instanceCount:1];
    }
    if (drawFeathers) {
        [enc setVertexBuffer:ctx.featherLibGPU.vb offset:0 atIndex:1];
        [enc setFragmentBuffer:ctx.featherLibGPU.vb offset:0 atIndex:1];
        for (uint32_t tid = 0; tid < 8; ++tid) {
            uint32_t count = sparseFeathers ? ctx.sparseFeatherCounts[tid] : ctx.fullFeatherCounts[tid];
            if (count == 0) continue;
            id<MTLBuffer> ibuf = sparseFeathers ? ctx.sparseFeatherInstBufs[tid] : ctx.fullFeatherInstBufs[tid];
            const auto& slice = ctx.featherLib.slices[tid][lod];
            [enc setVertexBuffer:ibuf offset:0 atIndex:2];
            [enc setFragmentBuffer:ibuf offset:0 atIndex:2];
            [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:slice.indexCount
                             indexType:MTLIndexTypeUInt32 indexBuffer:ctx.featherLibGPU.ib
                     indexBufferOffset:slice.indexOffset * sizeof(uint32_t) instanceCount:count];
        }
    }
}

void readbackAndSave(id<MTLCommandQueue> queue, const RenderTarget& rt, const std::string& outPath) {
    id<MTLCommandBuffer> blitCmd = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [blitCmd blitCommandEncoder];
    [blit synchronizeResource:rt.resolveColor];
    [blit endEncoding];
    [blitCmd commit];
    [blitCmd waitUntilCompleted];

    std::vector<uint8_t> pixels(size_t(rt.width) * rt.height * 4);
    [rt.resolveColor getBytes:pixels.data() bytesPerRow:rt.width * 4
                   fromRegion:MTLRegionMake2D(0, 0, rt.width, rt.height) mipmapLevel:0];
    if (!saveRGBA8ToPNG(outPath, pixels.data(), rt.width, rt.height))
        std::cerr << "ERROR: Failed to save PNG: " << outPath << "\n";
}

void renderSingleShot(
    const ArenaContext& ctx, const RenderTarget& rt, const CameraSpec& cam, int renderMode,
    bool drawEnv, bool drawBare, bool drawGuides, bool drawFeathers, bool sparseFeathers,
    const std::string& outPath
) {
    FrameUniforms u = makeStudioUniforms(cam, float(rt.width) / float(rt.height), renderMode, true);
    id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
    encodeShadowPass(cmd, ctx, u, drawBare, drawFeathers, sparseFeathers, 0);

    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = rt.msaaColor;
    rp.colorAttachments[0].resolveTexture = rt.resolveColor;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.36, 0.46, 0.60, 1.0);
    rp.depthAttachment.texture = rt.msaaDepth;
    rp.depthAttachment.loadAction = MTLLoadActionClear;
    rp.depthAttachment.storeAction = MTLStoreActionDontCare;
    rp.depthAttachment.clearDepth = 1.0;

    id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rp];
    drawRoosterPass(enc, ctx, u, drawEnv, drawBare, drawGuides, drawFeathers, sparseFeathers, 0);
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    readbackAndSave(ctx.queue, rt, outPath);
}

void renderG1TemplatesBoard(const ArenaContext& ctx, const std::string& outPath) {
    RenderTarget rt = createRenderTarget(ctx.device, 1920, 1080);
    const PlumageStyle styles[8] = {
        {{0.36f, 0.22f, 0.14f}, 0.0f, 515.0f}, {{0.52f, 0.12f, 0.04f}, 0.0f, 515.0f},
        {{0.58f, 0.26f, 0.07f}, 0.0f, 515.0f}, {{0.03f, 0.07f, 0.05f}, 0.92f, 515.0f},
        {{0.78f, 0.34f, 0.04f}, 0.0f, 515.0f}, {{0.68f, 0.22f, 0.04f}, 0.0f, 515.0f},
        {{0.52f, 0.44f, 0.36f}, 0.0f, 515.0f}, {{0.72f, 0.68f, 0.62f}, 0.0f, 515.0f},
    };
    id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = rt.msaaColor;
    rp.colorAttachments[0].resolveTexture = rt.resolveColor;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.11, 0.12, 0.14, 1.0);
    rp.depthAttachment.texture = rt.msaaDepth;
    rp.depthAttachment.loadAction = MTLLoadActionClear;
    rp.depthAttachment.storeAction = MTLStoreActionDontCare;
    rp.depthAttachment.clearDepth = 1.0;

    id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rp];
    [enc setRenderPipelineState:ctx.pso];
    [enc setDepthStencilState:ctx.depthState];
    [enc setCullMode:MTLCullModeNone];
    [enc setVertexBuffer:ctx.featherLibGPU.vb offset:0 atIndex:1];
    [enc setFragmentBuffer:ctx.featherLibGPU.vb offset:0 atIndex:1];
    bindAtlasResources(enc, ctx);

    const uint32_t cellW = 1920 / 4, cellH = 1080 / 2;
    for (uint32_t tid = 0; tid < 8; ++tid) {
        [enc setViewport:MTLViewport{double((tid % 4) * cellW), double((tid / 4) * cellH), double(cellW), double(cellH), 0.0, 1.0}];
        const auto& slice = ctx.featherLib.slices[tid][0];
        Vec3 bmin{1e9f}, bmax{-1e9f};
        for (uint32_t i = 0; i < slice.indexCount; ++i) {
            Vec3 p = ctx.featherLib.vertices[ctx.featherLib.indices[slice.indexOffset + i]].pos_u.xyz();
            bmin = {std::min(bmin.x, p.x), std::min(bmin.y, p.y), std::min(bmin.z, p.z)};
            bmax = {std::max(bmax.x, p.x), std::max(bmax.y, p.y), std::max(bmax.z, p.z)};
        }
        Vec3 center = (bmin + bmax) * 0.5f, ext = bmax - bmin;
        float radius = std::max({ext.x, ext.y, ext.z, 0.01f});
        CameraSpec cam{center + Vec3{radius * 0.42f, -radius * 0.18f, radius * 1.48f}, center, {0, 1, 0}, 36.0f};
        FrameUniforms u = makeStudioUniforms(cam, float(cellW) / float(cellH), 0, false);
        u.keyLightDir_int = {normalize({0.55f, 0.30f, 0.78f}), 2.65f};
        ArenaInstance inst = makeIdentityInstance();
        inst.tint_layer = {styles[tid].albedo, 0.10f};
        inst.feather_meta = {0.10f, styles[tid].iridMix, styles[tid].filmNm, 0.37f + 0.07f * tid};
        [enc setVertexBytes:&u length:sizeof(FrameUniforms) atIndex:0];
        [enc setFragmentBytes:&u length:sizeof(FrameUniforms) atIndex:0];
        [enc setVertexBytes:&inst length:sizeof(ArenaInstance) atIndex:2];
        [enc setFragmentBytes:&inst length:sizeof(ArenaInstance) atIndex:2];
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:slice.indexCount
                         indexType:MTLIndexTypeUInt32 indexBuffer:ctx.featherLibGPU.ib
                 indexBufferOffset:slice.indexOffset * sizeof(uint32_t) instanceCount:1];
    }
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    readbackAndSave(ctx.queue, rt, outPath);
}

void renderG2Cap10Split(const ArenaContext& ctx, const RenderTarget& rt, const std::string& outPath) {
    uint32_t halfW = rt.width / 2;
    uint32_t gap = 4;
    FrameUniforms uHead = makeStudioUniforms({{0.26f, -0.24f, 0.52f}, {0.0f, -0.125f, 0.498f}, {0, 0, 1}, 34.0f},
                                             float(halfW - gap) / float(rt.height), 0, true);
    FrameUniforms uFeet = makeStudioUniforms({{0.31f, -0.21f, 0.12f}, {0.0f, 0.0f, 0.072f}, {0, 0, 1}, 34.0f},
                                             float(rt.width - halfW - gap) / float(rt.height), 0, true);
    id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
    encodeShadowPass(cmd, ctx, uHead, true, true, false, 0);

    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = rt.msaaColor;
    rp.colorAttachments[0].resolveTexture = rt.resolveColor;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.10, 0.11, 0.12, 1.0);
    rp.depthAttachment.texture = rt.msaaDepth;
    rp.depthAttachment.loadAction = MTLLoadActionClear;
    rp.depthAttachment.storeAction = MTLStoreActionDontCare;
    rp.depthAttachment.clearDepth = 1.0;

    id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rp];
    [enc setViewport:MTLViewport{0.0, 0.0, double(halfW - gap), double(rt.height), 0.0, 1.0}];
    drawRoosterPass(enc, ctx, uHead, true, true, false, true, false, 0);
    [enc setViewport:MTLViewport{double(halfW + gap), 0.0, double(rt.width - halfW - gap), double(rt.height), 0.0, 1.0}];
    drawRoosterPass(enc, ctx, uFeet, true, true, false, true, false, 0);
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    readbackAndSave(ctx.queue, rt, outPath);
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string metallibPath = "/tmp/bob-runs/bio-arena/arena_bio.metallib";
        std::string bakeLibPath  = "/tmp/bob-runs/bio-arena/atlas_bake.metallib";
        std::string showcaseDir  = "/Users/rodrigosouza/Library/Application Support/orca/chat-scratch/20be8cfed94881edf31f131a146600d1/showcase/bio-surface-poc";
        std::string benchOutPath = "research/bio-surface-poc/benchmarks/m4_pro_benchmark.json";
        std::string objOutPath   = "/tmp/bob-runs/bio-arena/rooster_bare.obj";
        bool skipBench = false;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--metallib" && i + 1 < argc) metallibPath = argv[++i];
            else if (a == "--bake-metallib" && i + 1 < argc) bakeLibPath = argv[++i];
            else if (a == "--showcase" && i + 1 < argc) showcaseDir = argv[++i];
            else if (a == "--bench-out" && i + 1 < argc) benchOutPath = argv[++i];
            else if (a == "--skip-bench") skipBench = true;
        }

        ArenaContext ctx{};
        ctx.device = MTLCreateSystemDefaultDevice();
        if (!ctx.device) { std::cerr << "ERROR: No Metal device.\n"; return 1; }
        std::cout << "[Arena R2] Metal Device: " << ctx.device.name.UTF8String << "\n";
        ctx.queue = [ctx.device newCommandQueue];

        NSError* err = nil;
        NSURL* libURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallibPath.c_str()]];
        id<MTLLibrary> lib = [ctx.device newLibraryWithURL:libURL error:&err];
        if (!lib) { std::cerr << "ERROR: Failed to load metallib.\n"; return 1; }

        MTLRenderPipelineDescriptor* psoDesc = [[MTLRenderPipelineDescriptor alloc] init];
        psoDesc.vertexFunction = [lib newFunctionWithName:@"vs_main"];
        psoDesc.fragmentFunction = [lib newFunctionWithName:@"fs_main"];
        psoDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        psoDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        psoDesc.rasterSampleCount = 4;
        ctx.pso = [ctx.device newRenderPipelineStateWithDescriptor:psoDesc error:&err];

        MTLRenderPipelineDescriptor* shDesc = [[MTLRenderPipelineDescriptor alloc] init];
        shDesc.vertexFunction = [lib newFunctionWithName:@"vs_shadow"];
        shDesc.fragmentFunction = nil;
        shDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        ctx.shadowPSO = [ctx.device newRenderPipelineStateWithDescriptor:shDesc error:&err];
        if (!ctx.pso || !ctx.shadowPSO) { std::cerr << "ERROR: Failed to create PSOs.\n"; return 1; }

        MTLDepthStencilDescriptor* dsDesc = [[MTLDepthStencilDescriptor alloc] init];
        dsDesc.depthCompareFunction = MTLCompareFunctionLess;
        dsDesc.depthWriteEnabled = YES;
        ctx.depthState = [ctx.device newDepthStencilStateWithDescriptor:dsDesc];

        MTLTextureDescriptor* smDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                          width:2048 height:2048 mipmapped:NO];
        smDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        smDesc.storageMode = MTLStorageModePrivate;
        ctx.shadowMap = [ctx.device newTextureWithDescriptor:smDesc];

        MTLSamplerDescriptor* smpDesc = [[MTLSamplerDescriptor alloc] init];
        smpDesc.minFilter = MTLSamplerMinMagFilterNearest;
        smpDesc.magFilter = MTLSamplerMinMagFilterNearest;
        smpDesc.sAddressMode = MTLSamplerAddressModeClampToEdge;
        smpDesc.tAddressMode = MTLSamplerAddressModeClampToEdge;
        ctx.shadowSampler = [ctx.device newSamplerStateWithDescriptor:smpDesc];
        MTLSamplerDescriptor* anisoDesc = [[MTLSamplerDescriptor alloc] init];
        anisoDesc.minFilter = MTLSamplerMinMagFilterLinear;
        anisoDesc.magFilter = MTLSamplerMinMagFilterLinear;
        anisoDesc.mipFilter = MTLSamplerMipFilterLinear;
        anisoDesc.maxAnisotropy = 16;
        anisoDesc.sAddressMode = MTLSamplerAddressModeClampToEdge;
        anisoDesc.tAddressMode = MTLSamplerAddressModeClampToEdge;
        ctx.anisoSampler = [ctx.device newSamplerStateWithDescriptor:anisoDesc];
        if (!bakeStartupAtlases(ctx, bakeLibPath)) return 1;

        auto tGen0 = std::chrono::steady_clock::now();
        ctx.bareMeshCPU = buildRoosterBareAnatomy();
        ctx.featherLib = buildFeatherTemplateLibrary();
        ctx.plumage = generateRoosterPlumage(ctx.bareMeshCPU);
        double genMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tGen0).count();

        exportBareMeshOBJ(ctx.bareMeshCPU, objOutPath);
        std::cout << "[Arena R2] Bare: " << ctx.bareMeshCPU.vertices.size() << " verts, "
                  << (ctx.bareMeshCPU.indices.size() / 3) << " tris | Plumage: "
                  << ctx.plumage.totalFeathers << " feathers | gen_ms=" << std::fixed << std::setprecision(2) << genMs << "\n";

        ctx.bareGPU = uploadMesh(ctx.device, ctx.bareMeshCPU.vertices, ctx.bareMeshCPU.indices);
        ctx.featherLibGPU = uploadMesh(ctx.device, ctx.featherLib.vertices, ctx.featherLib.indices);
        ctx.guidesGPU = uploadMesh(ctx.device, ctx.plumage.guideVertices, ctx.plumage.guideIndices);
        ctx.groundGPU = buildGroundDisk(ctx.device);
        ctx.skyGPU = buildSkyDome(ctx.device);
        ArenaInstance bareId = makeIdentityInstance();
        ctx.bareIdentityInst = [ctx.device newBufferWithBytes:&bareId length:sizeof(bareId) options:MTLResourceStorageModeShared];

        for (uint32_t tid = 0; tid < 8; ++tid) {
            const auto& full = ctx.plumage.gpuInstancesByTemplate[tid];
            ctx.fullFeatherCounts[tid] = static_cast<uint32_t>(full.size());
            if (!full.empty())
                ctx.fullFeatherInstBufs[tid] = [ctx.device newBufferWithBytes:full.data() length:full.size() * sizeof(ArenaInstance) options:MTLResourceStorageModeShared];
            std::vector<ArenaInstance> sparse;
            for (size_t k = 0; k < full.size(); k += 3) sparse.push_back(full[k]);
            ctx.sparseFeatherCounts[tid] = static_cast<uint32_t>(sparse.size());
            if (!sparse.empty())
                ctx.sparseFeatherInstBufs[tid] = [ctx.device newBufferWithBytes:sparse.data() length:sparse.size() * sizeof(ArenaInstance) options:MTLResourceStorageModeShared];
        }

        renderG1TemplatesBoard(ctx, showcaseDir + "/g1_feather_templates_board.png");
        RenderTarget rt1024 = createRenderTarget(ctx.device, 1024, 1024);
        CameraSpec hero34{{0.88f, -0.56f, 0.44f}, {0.0f, 0.03f, 0.29f}, {0, 0, 1}, 36.0f};

        renderSingleShot(ctx, rt1024, hero34, 1, true, true, false, false, false, showcaseDir + "/g2_layer_01_bare_anatomy.png");
        renderSingleShot(ctx, rt1024, hero34, 2, false,true, false, false, false, showcaseDir + "/g2_layer_02_region_map.png");
        renderSingleShot(ctx, rt1024, hero34, 1, true, true, true,  false, false, showcaseDir + "/g2_layer_03_guides.png");
        renderSingleShot(ctx, rt1024, hero34, 4, true, true, false, true,  true,  showcaseDir + "/g2_layer_04_individual_feathers.png");
        renderSingleShot(ctx, rt1024, hero34, 5, true, true, false, true,  false, showcaseDir + "/g2_layer_05_complete_plumage.png");
        renderSingleShot(ctx, rt1024, hero34, 0, true, true, false, true,  false, showcaseDir + "/g2_layer_06_final_bio_shading.png");

        renderSingleShot(ctx, rt1024, {{0.00f, -1.06f, 0.36f}, {0.0f, 0.00f, 0.29f}, {0,0,1}, 36.0f}, 0, true, true, false, true, false, showcaseDir + "/g2_cap_01_front.png");
        renderSingleShot(ctx, rt1024, {{1.08f,  0.04f, 0.34f}, {0.0f, 0.04f, 0.29f}, {0,0,1}, 36.0f}, 0, true, true, false, true, false, showcaseDir + "/g2_cap_02_side.png");
        renderSingleShot(ctx, rt1024, {{0.00f,  1.12f, 0.38f}, {0.0f, 0.05f, 0.29f}, {0,0,1}, 36.0f}, 0, true, true, false, true, false, showcaseDir + "/g2_cap_03_rear.png");
        renderSingleShot(ctx, rt1024, {{0.00f, -0.02f, 1.24f}, {0.0f, 0.04f, 0.28f}, {0,-1,0}, 36.0f}, 0, true, true, false, true, false, showcaseDir + "/g2_cap_04_top.png");
        renderSingleShot(ctx, rt1024, hero34, 0, true, true, false, true, false, showcaseDir + "/g2_cap_05_three_quarter.png");
        renderSingleShot(ctx, rt1024, {{0.38f, -0.29f, 0.48f}, {0.0f, -0.105f, 0.465f}, {0,0,1}, 36.0f}, 0, true, true, false, true, false, showcaseDir + "/g2_cap_06_macro_neck.png");
        renderSingleShot(ctx, rt1024, {{0.38f, -0.48f, 0.35f}, {0.0f, -0.04f, 0.32f}, {0,0,1}, 36.0f}, 0, true, true, false, true, false, showcaseDir + "/g2_cap_07_macro_breast.png");
        renderSingleShot(ctx, rt1024, {{0.38f,  0.04f, 0.29f}, {0.05f, 0.04f, 0.28f}, {0,0,1}, 34.0f}, 0, true, true, false, true, false, showcaseDir + "/g2_cap_08_macro_wing.png");
        renderSingleShot(ctx, rt1024, {{0.56f,  0.38f, 0.39f}, {0.0f, 0.16f, 0.34f}, {0,0,1}, 36.0f}, 0, true, true, false, true, false, showcaseDir + "/g2_cap_09_tail_silhouette.png");
        renderG2Cap10Split(ctx, rt1024, showcaseDir + "/g2_cap_10_feet_comb_beak.png");
        std::cout << "[Arena R2] Saved G1 + G2 (17 PNGs).\n";

        if (!skipBench) {
            RenderTarget rt1080 = createRenderTarget(ctx.device, 1920, 1080);
            std::vector<BenchScenarioResult> results = {
                runBenchmarkScenario(ctx, rt1080, "hero_1",    1, genMs),
                runBenchmarkScenario(ctx, rt1080, "flock_10",  10, genMs),
                runBenchmarkScenario(ctx, rt1080, "crowd_100", 100, genMs),
            };
            writeBenchmarkJSON(benchOutPath, ctx.device.name.UTF8String, ctx.startupAtlasBakeMs, results);
            std::cout << "[Arena R2] Wrote G6 Benchmark: " << benchOutPath << "\n";
        }
    }
    return 0;
}
