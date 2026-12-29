// AETHERA BIO-SURFACE R7 — Worker B: Photographic Neutral Studio Metal Renderer
// Bakes 4x 2048x2048x11-mip Feather Atlases on GPU at startup, then renders:
//   1. r7_g2_feathers_macro_pbr.png     (1920x1080, 4x MSAA, all 8 families in isolation)
//   2. r7_g2_feathers_channels.png      (1920x1080, 4x MSAA, BaseColor | Normals | Roughness | Alpha)
//   3. r7_g2_feather_extreme_macro.png  (1920x1080, 4x MSAA, extreme zoom on neck_hackle & contour_breast)
// License: MIT

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

#include "feather_templates_r7.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace aethera_r7;

namespace {

struct alignas(16) Mat4 {
    float m[16] = {
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1
    };

    static Mat4 identity() { return Mat4{}; }

    static Mat4 mul(const Mat4& a, const Mat4& b) {
        Mat4 r{};
        for (int c = 0; c < 4; ++c)
            for (int row = 0; row < 4; ++row) {
                float s = 0.0f;
                for (int k = 0; k < 4; ++k) s += a.m[k * 4 + row] * b.m[c * 4 + k];
                r.m[c * 4 + row] = s;
            }
        return r;
    }

    static Mat4 lookAt(Vec3 eye, Vec3 target, Vec3 up) {
        Vec3 f = normalize3(target - eye, {0, 0, -1});
        Vec3 s = normalize3(cross3(f, up), {1, 0, 0});
        Vec3 u = cross3(s, f);
        Mat4 r = identity();
        r.m[0] = s.x;  r.m[4] = s.y;  r.m[8]  = s.z;  r.m[12] = -dot3(s, eye);
        r.m[1] = u.x;  r.m[5] = u.y;  r.m[9]  = u.z;  r.m[13] = -dot3(u, eye);
        r.m[2] = -f.x; r.m[6] = -f.y; r.m[10] = -f.z; r.m[14] =  dot3(f, eye);
        return r;
    }

    static Mat4 perspective(float fovDeg, float aspect, float zn, float zf) {
        float f = 1.0f / std::tan(fovDeg * 0.5f * kPi / 180.0f);
        Mat4 r{};
        std::memset(r.m, 0, sizeof(r.m));
        r.m[0] = f / aspect; r.m[5] = f;
        r.m[10] = zf / (zn - zf); r.m[11] = -1.0f; r.m[14] = (zn * zf) / (zn - zf);
        return r;
    }
};

struct alignas(16) StudioUniformsR7 {
    Mat4 viewProj;
    Mat4 modelMat;
    Vec4 camPos_mode;
    Vec4 keyDir_int;
    Vec4 fillDir_int;
    Vec4 rimDir_int;
    Vec4 studioParams;
};

struct RenderTarget {
    uint32_t width = 1920, height = 1080;
    id<MTLTexture> msaaColor = nil;
    id<MTLTexture> resolveColor = nil;
    id<MTLTexture> msaaDepth = nil;
};

struct StudioContext {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLRenderPipelineState> psoPBR = nil;
    id<MTLRenderPipelineState> psoAlphaDiag = nil;
    id<MTLDepthStencilState> depthState = nil;
    id<MTLSamplerState> anisoSampler = nil;
    id<MTLTexture> atlasAlbAlpha = nil;
    id<MTLTexture> atlasNormalHeight = nil;
    id<MTLTexture> atlasRMA = nil;
    id<MTLTexture> atlasBarbMeta = nil;
    id<MTLBuffer> vb = nil;
    id<MTLBuffer> ib = nil;
    FeatherTemplateLibraryR7 lib;
    double bakeMs = 0.0;
};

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

id<MTLTexture> makeAtlas2048Mip11(id<MTLDevice> device) {
    MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                 width:2048 height:2048 mipmapped:YES];
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    d.storageMode = MTLStorageModePrivate;
    return [device newTextureWithDescriptor:d];
}

RenderTarget createRT(id<MTLDevice> device, uint32_t w, uint32_t h) {
    RenderTarget rt{w, h, nil, nil, nil};
    MTLTextureDescriptor* msaa = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                    width:w height:h mipmapped:NO];
    msaa.textureType = MTLTextureType2DMultisample;
    msaa.sampleCount = 4;
    msaa.usage = MTLTextureUsageRenderTarget;
    msaa.storageMode = MTLStorageModePrivate;
    rt.msaaColor = [device newTextureWithDescriptor:msaa];

    MTLTextureDescriptor* res = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                   width:w height:h mipmapped:NO];
    res.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    res.storageMode = MTLStorageModeManaged;
    rt.resolveColor = [device newTextureWithDescriptor:res];

    MTLTextureDescriptor* dep = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                   width:w height:h mipmapped:NO];
    dep.textureType = MTLTextureType2DMultisample;
    dep.sampleCount = 4;
    dep.usage = MTLTextureUsageRenderTarget;
    dep.storageMode = MTLStorageModePrivate;
    rt.msaaDepth = [device newTextureWithDescriptor:dep];
    return rt;
}

bool bakeAtlasR7(StudioContext& ctx, const std::string& bakeLibPath) {
    NSError* err = nil;
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:bakeLibPath.c_str()]];
    id<MTLLibrary> blib = [ctx.device newLibraryWithURL:url error:&err];
    if (!blib) { std::cerr << "ERROR: Failed to load atlas metallib.\n"; return false; }
    id<MTLComputePipelineState> cps = [ctx.device newComputePipelineStateWithFunction:[blib newFunctionWithName:@"cs_bake_feather_atlas_r7"] error:&err];
    if (!cps) { std::cerr << "ERROR: Failed to create atlas compute PSO.\n"; return false; }

    ctx.atlasAlbAlpha     = makeAtlas2048Mip11(ctx.device);
    ctx.atlasNormalHeight = makeAtlas2048Mip11(ctx.device);
    ctx.atlasRMA          = makeAtlas2048Mip11(ctx.device);
    ctx.atlasBarbMeta     = makeAtlas2048Mip11(ctx.device);

    id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cmd computeCommandEncoder];
    [ce setComputePipelineState:cps];
    [ce setTexture:ctx.atlasAlbAlpha     atIndex:0];
    [ce setTexture:ctx.atlasNormalHeight atIndex:1];
    [ce setTexture:ctx.atlasRMA          atIndex:2];
    [ce setTexture:ctx.atlasBarbMeta     atIndex:3];
    [ce dispatchThreadgroups:MTLSizeMake(256, 256, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [ce endEncoding];

    id<MTLBlitCommandEncoder> be = [cmd blitCommandEncoder];
    [be generateMipmapsForTexture:ctx.atlasAlbAlpha];
    [be generateMipmapsForTexture:ctx.atlasNormalHeight];
    [be generateMipmapsForTexture:ctx.atlasRMA];
    [be generateMipmapsForTexture:ctx.atlasBarbMeta];
    [be endEncoding];

    [cmd commit];
    [cmd waitUntilCompleted];
    ctx.bakeMs = (cmd.GPUEndTime - cmd.GPUStartTime) * 1000.0;
    std::cout << "[R7 Worker B] Baked 4x 2048x2048 (11-mip) Feather Atlas in "
              << std::fixed << std::setprecision(2) << ctx.bakeMs << " ms\n";
    return true;
}

void bindStudioResources(id<MTLRenderCommandEncoder> enc, const StudioContext& ctx) {
    [enc setVertexBuffer:ctx.vb offset:0 atIndex:1];
    [enc setFragmentBuffer:ctx.vb offset:0 atIndex:1];
    [enc setFragmentTexture:ctx.atlasAlbAlpha     atIndex:0];
    [enc setFragmentTexture:ctx.atlasNormalHeight atIndex:1];
    [enc setFragmentTexture:ctx.atlasRMA          atIndex:2];
    [enc setFragmentTexture:ctx.atlasBarbMeta     atIndex:3];
    [enc setFragmentSamplerState:ctx.anisoSampler atIndex:0];
}

void drawFeatherInViewport(
    id<MTLRenderCommandEncoder> enc, const StudioContext& ctx,
    uint32_t tid, MTLViewport vp, int renderMode,
    float yawDeg, float pitchDeg, float zoomFactor, float focusYFrac
) {
    [enc setViewport:vp];
    const auto& slice = ctx.lib.slices[tid];
    Vec3 center = (slice.bboxMin + slice.bboxMax) * 0.5f;
    Vec3 ext    = slice.bboxMax - slice.bboxMin;

    // Frame feather upright along screen +Y, slightly angled in 3D so rachis arch & cupping read clearly
    Vec3 focus = center + Vec3{0.0f, (focusYFrac - 0.5f) * ext.y, 0.0f};
    float aspect = float(vp.width / vp.height);
    float fovDeg = 32.0f;
    float tanHalf = std::tan(fovDeg * 0.5f * kPi / 180.0f);
    // Fit vertical height + horizontal width comfortably with studio breathing room
    float distH = (ext.y * 0.58f) / tanHalf;
    float distW = (ext.x * 0.65f) / (tanHalf * aspect);
    float dist  = std::max({distH, distW, 0.015f}) / zoomFactor;

    float yaw   = yawDeg   * kPi / 180.0f;
    float pitch = pitchDeg * kPi / 180.0f;
    Vec3 camOffset{
        dist * std::sin(yaw) * std::cos(pitch),
        dist * std::sin(pitch),
        dist * std::cos(yaw) * std::cos(pitch)
    };
    Vec3 eye = focus + camOffset;

    Mat4 view = Mat4::lookAt(eye, focus, {0.0f, 1.0f, 0.0f});
    Mat4 proj = Mat4::perspective(fovDeg, aspect, 0.002f, 5.0f);

    StudioUniformsR7 u{};
    u.viewProj     = Mat4::mul(proj, view);
    u.modelMat     = Mat4::identity();
    u.camPos_mode  = {eye, float(renderMode)};
    // Photographic neutral studio 3-point lighting:
    // Raking upper-right key for crisp barb 3D relief & anisotropic sheen, subtle cool fill, warm rim kicker
    u.keyDir_int   = {normalize3({0.72f, 0.34f, 0.60f}), 3.35f};
    u.fillDir_int  = {normalize3({-0.72f, 0.18f, 0.67f}), 0.78f};
    u.rimDir_int   = {normalize3({-0.36f, 0.56f, -0.74f}), 2.65f};
    u.studioParams = {0.58f, 1.15f, 1.0f, float(tid)};

    [enc setVertexBytes:&u length:sizeof(u) atIndex:0];
    [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
    [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                    indexCount:slice.indexCount
                     indexType:MTLIndexTypeUInt32
                   indexBuffer:ctx.ib
             indexBufferOffset:slice.indexOffset * sizeof(uint32_t)
                 instanceCount:1];
}

void readbackPNG(id<MTLCommandQueue> queue, const RenderTarget& rt, const std::string& path, bool drawGridLines, int cols, int rows) {
    id<MTLCommandBuffer> blitCmd = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [blitCmd blitCommandEncoder];
    [blit synchronizeResource:rt.resolveColor];
    [blit endEncoding];
    [blitCmd commit];
    [blitCmd waitUntilCompleted];

    std::vector<uint8_t> px(size_t(rt.width) * rt.height * 4);
    [rt.resolveColor getBytes:px.data() bytesPerRow:rt.width * 4
                   fromRegion:MTLRegionMake2D(0, 0, rt.width, rt.height) mipmapLevel:0];

    // Subtle 1px studio plate divider lines for clean photographic presentation
    if (drawGridLines) {
        for (int c = 1; c < cols; ++c) {
            uint32_t x = (rt.width * c) / cols;
            for (uint32_t y = 0; y < rt.height; ++y) {
                size_t idx = (size_t(y) * rt.width + x) * 4;
                px[idx + 0] = 48; px[idx + 1] = 51; px[idx + 2] = 56; px[idx + 3] = 255;
            }
        }
        for (int r = 1; r < rows; ++r) {
            uint32_t y = (rt.height * r) / rows;
            for (uint32_t x = 0; x < rt.width; ++x) {
                size_t idx = (size_t(y) * rt.width + x) * 4;
                px[idx + 0] = 48; px[idx + 1] = 51; px[idx + 2] = 56; px[idx + 3] = 255;
            }
        }
    }

    if (!saveRGBA8ToPNG(path, px.data(), rt.width, rt.height))
        std::cerr << "ERROR: Failed to save PNG: " << path << "\n";
    else
        std::cout << "[R7 Worker B] Saved " << path << " (" << rt.width << "x" << rt.height << ")\n";
}

// Deliverable 1: 1920x1080 Macro PBR Plate with all 8 feather families in isolation
void renderMacroPBRPlate(const StudioContext& ctx, const RenderTarget& rt, const std::string& outPath) {
    id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = rt.msaaColor;
    rp.colorAttachments[0].resolveTexture = rt.resolveColor;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
    // Neutral photographic studio dark-mid charcoal backdrop (sRGB ~#202226)
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.125, 0.133, 0.149, 1.0);
    rp.depthAttachment.texture = rt.msaaDepth;
    rp.depthAttachment.loadAction = MTLLoadActionClear;
    rp.depthAttachment.storeAction = MTLStoreActionDontCare;
    rp.depthAttachment.clearDepth = 1.0;

    id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rp];
    [enc setRenderPipelineState:ctx.psoPBR];
    [enc setDepthStencilState:ctx.depthState];
    [enc setCullMode:MTLCullModeNone];
    bindStudioResources(enc, ctx);

    const double cellW = 1920.0 / 4.0, cellH = 1080.0 / 2.0;
    // Slight 3/4 macro angle per family so 3D arch, cupping & iridescence show naturally
    const float yaws[8]   = { 16.0f, 14.0f, 18.0f, 16.0f, 14.0f, 24.0f, 15.0f, 12.0f };
    const float pitchs[8] = { -6.0f, -5.0f, -7.0f, -6.0f, -4.0f, -9.0f, -5.0f, -6.0f };
    const float zooms[8]  = { 1.06f, 1.08f, 1.08f, 1.06f, 1.08f, 1.05f, 1.06f, 1.04f };

    for (uint32_t tid = 0; tid < 8; ++tid) {
        MTLViewport vp{double(tid % 4) * cellW, double(tid / 4) * cellH, cellW, cellH, 0.0, 1.0};
        drawFeatherInViewport(enc, ctx, tid, vp, 0, yaws[tid], pitchs[tid], zooms[tid], 0.50f);
    }

    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    readbackPNG(ctx.queue, rt, outPath, true, 4, 2);
}

// Deliverable 2: 1920x1080 Channel Diagnostics (BaseColor | Normals | Roughness | Alpha/Coverage)
void renderChannelsDiagnostic(const StudioContext& ctx, const RenderTarget& rt, const std::string& outPath) {
    id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = rt.msaaColor;
    rp.colorAttachments[0].resolveTexture = rt.resolveColor;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.06, 0.065, 0.075, 1.0);
    rp.depthAttachment.texture = rt.msaaDepth;
    rp.depthAttachment.loadAction = MTLLoadActionClear;
    rp.depthAttachment.storeAction = MTLStoreActionDontCare;
    rp.depthAttachment.clearDepth = 1.0;

    id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rp];
    [enc setDepthStencilState:ctx.depthState];
    [enc setCullMode:MTLCullModeNone];
    bindStudioResources(enc, ctx);

    // 4 columns = BaseColor(1), Normals(2), Roughness(3), Alpha/Coverage(4)
    // 2 rows = Top: neck_hackle(1) & contour_breast(0) paired? Even cleaner: 3 stacked rows of distinct families!
    // Row 0: neck_hackle (1), Row 1: contour_breast (0), Row 2: primary_flight (4)
    const uint32_t rowFams[3] = { 1u, 0u, 4u };
    const int colModes[4]     = { 1, 2, 3, 4 };
    const double colW = 1920.0 / 4.0;
    const double rowH = 1080.0 / 3.0;

    for (int c = 0; c < 4; ++c) {
        [enc setRenderPipelineState:(colModes[c] == 4 ? ctx.psoAlphaDiag : ctx.psoPBR)];
        for (int r = 0; r < 3; ++r) {
            MTLViewport vp{double(c) * colW, double(r) * rowH, colW, rowH, 0.0, 1.0};
            drawFeatherInViewport(enc, ctx, rowFams[r], vp, colModes[c], 8.0f, -4.0f, 1.12f, 0.50f);
        }
    }

    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    readbackPNG(ctx.queue, rt, outPath, true, 4, 3);
}

// Deliverable 3: 1920x1080 Extreme Macro Close-Up of neck_hackle (left) and contour_breast (right)
void renderExtremeMacro(const StudioContext& ctx, const RenderTarget& rt, const std::string& outPath) {
    id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = rt.msaaColor;
    rp.colorAttachments[0].resolveTexture = rt.resolveColor;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.11, 0.118, 0.132, 1.0);
    rp.depthAttachment.texture = rt.msaaDepth;
    rp.depthAttachment.loadAction = MTLLoadActionClear;
    rp.depthAttachment.storeAction = MTLStoreActionDontCare;
    rp.depthAttachment.clearDepth = 1.0;

    id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rp];
    [enc setRenderPipelineState:ctx.psoPBR];
    [enc setDepthStencilState:ctx.depthState];
    [enc setCullMode:MTLCullModeNone];
    bindStudioResources(enc, ctx);

    // Left 960x1080: neck_hackle (1) extreme macro centered on mid-to-distal vane + rachis + golden splits
    MTLViewport vpLeft{0.0, 0.0, 960.0, 1080.0, 0.0, 1.0};
    drawFeatherInViewport(enc, ctx, 1u, vpLeft, 0, 14.0f, -6.0f, 1.95f, 0.54f);

    // Right 960x1080: contour_breast (0) extreme macro centered on plumulaceous->pennaceous transition + copper lacing
    MTLViewport vpRight{960.0, 0.0, 960.0, 1080.0, 0.0, 1.0};
    drawFeatherInViewport(enc, ctx, 0u, vpRight, 0, 16.0f, -6.0f, 1.85f, 0.52f);

    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    readbackPNG(ctx.queue, rt, outPath, true, 2, 1);
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string studioLibPath = "/tmp/bob-runs/r7-worker-b/feather_studio_r7.metallib";
        std::string bakeLibPath   = "/tmp/bob-runs/r7-worker-b/feather_atlas_r7.metallib";
        std::string outDir        = "/Users/rodrigosouza/Library/Application Support/orca/chat-scratch/20be8cfed94881edf31f131a146600d1/showcase/bio-surface-r7";

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--studio-metallib" && i + 1 < argc) studioLibPath = argv[++i];
            else if (a == "--bake-metallib" && i + 1 < argc) bakeLibPath = argv[++i];
            else if (a == "--out-dir" && i + 1 < argc) outDir = argv[++i];
        }

        StudioContext ctx{};
        ctx.device = MTLCreateSystemDefaultDevice();
        if (!ctx.device) { std::cerr << "ERROR: No Metal device.\n"; return 1; }
        std::cout << "[R7 Worker B] Metal Device: " << ctx.device.name.UTF8String << "\n";
        ctx.queue = [ctx.device newCommandQueue];

        NSError* err = nil;
        NSURL* sUrl = [NSURL fileURLWithPath:[NSString stringWithUTF8String:studioLibPath.c_str()]];
        id<MTLLibrary> slib = [ctx.device newLibraryWithURL:sUrl error:&err];
        if (!slib) { std::cerr << "ERROR: Failed to load studio metallib.\n"; return 1; }

        // Main PBR pipeline with 4x MSAA + Alpha-to-Coverage for silky anti-aliased feather barbs
        MTLRenderPipelineDescriptor* psoDesc = [[MTLRenderPipelineDescriptor alloc] init];
        psoDesc.vertexFunction = [slib newFunctionWithName:@"vs_studio_r7"];
        psoDesc.fragmentFunction = [slib newFunctionWithName:@"fs_studio_r7"];
        psoDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        psoDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        psoDesc.rasterSampleCount = 4;
        psoDesc.alphaToCoverageEnabled = YES;
        ctx.psoPBR = [ctx.device newRenderPipelineStateWithDescriptor:psoDesc error:&err];

        // Alpha diagnostic pipeline without alpha-to-coverage so continuous coverage grayscale renders faithfully
        psoDesc.alphaToCoverageEnabled = NO;
        ctx.psoAlphaDiag = [ctx.device newRenderPipelineStateWithDescriptor:psoDesc error:&err];
        if (!ctx.psoPBR || !ctx.psoAlphaDiag) { std::cerr << "ERROR: Failed to create render PSOs.\n"; return 1; }

        MTLDepthStencilDescriptor* dsDesc = [[MTLDepthStencilDescriptor alloc] init];
        dsDesc.depthCompareFunction = MTLCompareFunctionLess;
        dsDesc.depthWriteEnabled = YES;
        ctx.depthState = [ctx.device newDepthStencilStateWithDescriptor:dsDesc];

        MTLSamplerDescriptor* smp = [[MTLSamplerDescriptor alloc] init];
        smp.minFilter = MTLSamplerMinMagFilterLinear;
        smp.magFilter = MTLSamplerMinMagFilterLinear;
        smp.mipFilter = MTLSamplerMipFilterLinear;
        smp.maxAnisotropy = 16;
        smp.sAddressMode = MTLSamplerAddressModeClampToEdge;
        smp.tAddressMode = MTLSamplerAddressModeClampToEdge;
        ctx.anisoSampler = [ctx.device newSamplerStateWithDescriptor:smp];

        if (!bakeAtlasR7(ctx, bakeLibPath)) return 1;

        ctx.lib = buildFeatherTemplateLibraryR7();
        ctx.vb  = [ctx.device newBufferWithBytes:ctx.lib.vertices.data()
                                          length:ctx.lib.vertices.size() * sizeof(FeatherVertexR7)
                                         options:MTLResourceStorageModeShared];
        ctx.ib  = [ctx.device newBufferWithBytes:ctx.lib.indices.data()
                                          length:ctx.lib.indices.size() * sizeof(r7_u32)
                                         options:MTLResourceStorageModeShared];

        std::cout << "[R7 Worker B] Built 8 feather templates: " << ctx.lib.vertices.size()
                  << " verts, " << (ctx.lib.indices.size() / 3) << " tris.\n";

        RenderTarget rt1080 = createRT(ctx.device, 1920, 1080);
        renderMacroPBRPlate(ctx, rt1080, outDir + "/r7_g2_feathers_macro_pbr.png");
        renderChannelsDiagnostic(ctx, rt1080, outDir + "/r7_g2_feathers_channels.png");
        renderExtremeMacro(ctx, rt1080, outDir + "/r7_g2_feather_extreme_macro.png");
    }
    return 0;
}
