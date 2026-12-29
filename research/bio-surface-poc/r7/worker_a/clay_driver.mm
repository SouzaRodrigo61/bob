// Aethera Bio-Surface R7 — Gate G1 Neutral Clay Studio Metal Driver (C++23 / Obj-C++)
// Renders 5 clay validation PNGs (4x MSAA + 2048x2048 PCF shadow map, 0 textures, 0 feathers):
//   - r7_g1_clay_front.png
//   - r7_g1_clay_side.png  (exact profile matching ref_rooster_adult.jpg)
//   - r7_g1_clay_rear.png
//   - r7_g1_clay_top.png
//   - r7_g1_envelope_comparison.png (Left: R6 Bare | Center: R7 Bare | Right: R7 Plumage Envelope)
// License: MIT

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

#include "anatomy_r7.h"
// Read-only inclusion of R6 baseline for side-by-side comparison only (never modified!)
#include "../../arena/src/rooster_anatomy.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace aethera::r7;

struct alignas(16) ClayUniforms {
    arena::Mat4 viewProj;
    arena::Mat4 lightViewProj;
    arena::Mat4 model;
    Vec4        camPos_isGround;
    Vec4        keyDir_intensity;
    Vec4        fillDir_intensity;
    Vec4        clayTint_unused;
};

struct GPUMesh {
    id<MTLBuffer> vb = nil;
    id<MTLBuffer> ib = nil;
    uint32_t indexCount = 0;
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

GPUMesh uploadR7Mesh(id<MTLDevice> dev, const MeshR7& m) {
    GPUMesh g{};
    if (!m.vertices.empty())
        g.vb = [dev newBufferWithBytes:m.vertices.data() length:m.vertices.size() * sizeof(VertexR7) options:MTLResourceStorageModeShared];
    if (!m.indices.empty()) {
        g.ib = [dev newBufferWithBytes:m.indices.data() length:m.indices.size() * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        g.indexCount = static_cast<uint32_t>(m.indices.size());
    }
    return g;
}

// Convert R6 BareMesh (ArenaVertex is binary-identical 80-byte layout to VertexR7)
MeshR7 convertR6Mesh(const arena::BareMesh& r6) {
    MeshR7 out;
    out.vertices.resize(r6.vertices.size());
    for (size_t i = 0; i < r6.vertices.size(); ++i) {
        const auto& v = r6.vertices[i];
        out.vertices[i] = {
            {v.pos_u.x, v.pos_u.y, v.pos_u.z, v.pos_u.w},
            {v.normal_v.x, v.normal_v.y, v.normal_v.z, v.normal_v.w},
            {v.tangent_mat.x, v.tangent_mat.y, v.tangent_mat.z, v.tangent_mat.w},
            {v.color_extra.x, v.color_extra.y, v.color_extra.z, v.color_extra.w},
            {v.meta.x, v.meta.y, v.meta.z, v.meta.w},
        };
    }
    out.indices = r6.indices;
    return out;
}

MeshR7 buildStudioFloor(float radius = 6.0f) {
    MeshR7 m;
    const int segs = 64;
    m.vertices.push_back({{{0, 0, 0}, 0.5f}, {{0, 0, 1}, 0.5f}, {{1, 0, 0}, 0.0f}, {{1, 1, 1}, 0.0f}, {0, 1, 0, 0}});
    for (int i = 0; i <= segs; ++i) {
        float a = (float(i) / float(segs)) * kTwoPi;
        m.vertices.push_back({{{std::cos(a) * radius, std::sin(a) * radius, 0.0f}, 0.0f},
                              {{0, 0, 1}, 0.0f}, {{1, 0, 0}, 0.0f}, {{1, 1, 1}, 0.0f}, {0, 1, 0, 0}});
        if (i < segs) {
            m.indices.push_back(0);
            m.indices.push_back(uint32_t(i + 1));
            m.indices.push_back(uint32_t(i + 2));
        }
    }
    return m;
}

struct DrawItem {
    GPUMesh     mesh;
    arena::Mat4 model;
    Vec3        clayTint;
    bool        isGround;
};

struct ShotSpec {
    std::string filename;
    uint32_t    width;
    uint32_t    height;
    arena::Vec3 eye;
    arena::Vec3 target;
    arena::Vec3 up;
    float       fovDeg;
    float       shadowHalfExtent;
    arena::Vec3 shadowCenter;
    std::vector<DrawItem> items;
};

void renderShot(
    id<MTLDevice> dev,
    id<MTLCommandQueue> queue,
    id<MTLRenderPipelineState> shadowPSO,
    id<MTLRenderPipelineState> clayPSO,
    id<MTLDepthStencilState> depthState,
    const ShotSpec& shot,
    const std::string& outDir
) {
    // 1. Create shadow map (2048x2048)
    MTLTextureDescriptor* smDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                      width:2048 height:2048 mipmapped:NO];
    smDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    smDesc.storageMode = MTLStorageModePrivate;
    id<MTLTexture> shadowMap = [dev newTextureWithDescriptor:smDesc];

    // 2. Create 4x MSAA color + depth + resolved color target
    MTLTextureDescriptor* msaaDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                        width:shot.width height:shot.height mipmapped:NO];
    msaaDesc.textureType = MTLTextureType2DMultisample;
    msaaDesc.sampleCount = 4;
    msaaDesc.usage = MTLTextureUsageRenderTarget;
    msaaDesc.storageMode = MTLStorageModePrivate;
    id<MTLTexture> msaaColor = [dev newTextureWithDescriptor:msaaDesc];

    MTLTextureDescriptor* resDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                       width:shot.width height:shot.height mipmapped:NO];
    resDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    resDesc.storageMode = MTLStorageModeManaged;
    id<MTLTexture> resolveColor = [dev newTextureWithDescriptor:resDesc];

    MTLTextureDescriptor* depthDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                         width:shot.width height:shot.height mipmapped:NO];
    depthDesc.textureType = MTLTextureType2DMultisample;
    depthDesc.sampleCount = 4;
    depthDesc.usage = MTLTextureUsageRenderTarget;
    depthDesc.storageMode = MTLStorageModePrivate;
    id<MTLTexture> msaaDepth = [dev newTextureWithDescriptor:depthDesc];

    // Camera & light matrices
    float aspect = float(shot.width) / float(shot.height);
    arena::Mat4 proj = arena::Mat4::perspectiveMetal(shot.fovDeg * (kPi / 180.0f), aspect, 0.05f, 20.0f);
    arena::Mat4 view = arena::Mat4::lookAt(shot.eye, shot.target, shot.up);
    arena::Mat4 viewProj = arena::Mat4::mul(proj, view);

    // Classic studio 3/4 overhead key light from front-left-top
    arena::Vec3 keyDir  = arena::normalize({-0.55f, -0.52f, 0.85f});
    arena::Vec3 fillDir = arena::normalize({ 0.65f,  0.48f, 0.42f});
    arena::Vec3 lightPos = shot.shadowCenter + keyDir * 3.0f;
    arena::Mat4 lView = arena::Mat4::lookAt(lightPos, shot.shadowCenter, {0, 0, 1});
    float hs = shot.shadowHalfExtent;
    arena::Mat4 lProj = arena::Mat4::orthoMetal(-hs, hs, -hs, hs, 0.1f, 8.0f);
    arena::Mat4 lightViewProj = arena::Mat4::mul(lProj, lView);

    id<MTLCommandBuffer> cmd = [queue commandBuffer];

    // Pass 1: Shadow Map
    {
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.depthAttachment.texture = shadowMap;
        rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.storeAction = MTLStoreActionStore;
        rp.depthAttachment.clearDepth = 1.0;

        id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rp];
        [enc setRenderPipelineState:shadowPSO];
        [enc setDepthStencilState:depthState];
        [enc setCullMode:MTLCullModeBack];
        [enc setFrontFacingWinding:MTLWindingCounterClockwise];

        for (const auto& item : shot.items) {
            if (item.isGround || item.mesh.indexCount == 0) continue;
            ClayUniforms u{};
            u.viewProj = viewProj;
            u.lightViewProj = lightViewProj;
            u.model = item.model;
            [enc setVertexBuffer:item.mesh.vb offset:0 atIndex:0];
            [enc setVertexBytes:&u length:sizeof(u) atIndex:1];
            [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                            indexCount:item.mesh.indexCount
                             indexType:MTLIndexTypeUInt32
                           indexBuffer:item.mesh.ib
                     indexBufferOffset:0];
        }
        [enc endEncoding];
    }

    // Pass 2: Neutral Clay Studio (4x MSAA -> resolve)
    {
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = msaaColor;
        rp.colorAttachments[0].resolveTexture = resolveColor;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
        // Studio neutral gray matching floor horizon (sRGB ~0.86)
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0.86, 0.87, 0.88, 1.0);
        rp.depthAttachment.texture = msaaDepth;
        rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.storeAction = MTLStoreActionDontCare;
        rp.depthAttachment.clearDepth = 1.0;

        id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rp];
        [enc setRenderPipelineState:clayPSO];
        [enc setDepthStencilState:depthState];
        [enc setCullMode:MTLCullModeBack];
        [enc setFrontFacingWinding:MTLWindingCounterClockwise];
        [enc setFragmentTexture:shadowMap atIndex:0];

        for (const auto& item : shot.items) {
            if (item.mesh.indexCount == 0) continue;
            ClayUniforms u{};
            u.viewProj          = viewProj;
            u.lightViewProj     = lightViewProj;
            u.model             = item.model;
            u.camPos_isGround   = {shot.eye.x, shot.eye.y, shot.eye.z, item.isGround ? 1.0f : 0.0f};
            u.keyDir_intensity  = {keyDir.x, keyDir.y, keyDir.z, 1.35f};
            u.fillDir_intensity = {fillDir.x, fillDir.y, fillDir.z, 0.72f};
            u.clayTint_unused   = {item.clayTint.x, item.clayTint.y, item.clayTint.z, 0.0f};
            [enc setVertexBuffer:item.mesh.vb offset:0 atIndex:0];
            [enc setVertexBytes:&u length:sizeof(u) atIndex:1];
            [enc setFragmentBytes:&u length:sizeof(u) atIndex:1];
            [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                            indexCount:item.mesh.indexCount
                             indexType:MTLIndexTypeUInt32
                           indexBuffer:item.mesh.ib
                     indexBufferOffset:0];
        }
        [enc endEncoding];
    }

    // Sync managed texture to CPU
    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
    [blit synchronizeResource:resolveColor];
    [blit endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];

    std::vector<uint8_t> pixels(size_t(shot.width) * shot.height * 4);
    [resolveColor getBytes:pixels.data()
               bytesPerRow:shot.width * 4
                fromRegion:MTLRegionMake2D(0, 0, shot.width, shot.height)
               mipmapLevel:0];

    std::string fullPath = outDir + "/" + shot.filename;
    if (saveRGBA8ToPNG(fullPath, pixels.data(), shot.width, shot.height)) {
        std::cout << "[OK] Rendered " << fullPath << " (" << shot.width << "x" << shot.height << ")\n";
    } else {
        std::cerr << "[FAIL] Could not save " << fullPath << "\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string metallibPath;
        std::string outDir = ".";
        for (int i = 1; i + 1 < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--metallib") metallibPath = argv[++i];
            else if (arg == "--out-dir") outDir = argv[++i];
        }
        if (metallibPath.empty()) {
            std::cerr << "Usage: clay_driver --metallib <path> --out-dir <dir>\n";
            return 1;
        }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { std::cerr << "No Metal device found\n"; return 1; }
        id<MTLCommandQueue> queue = [dev newCommandQueue];

        NSError* err = nil;
        NSURL* libURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallibPath.c_str()]];
        id<MTLLibrary> lib = [dev newLibraryWithURL:libURL error:&err];
        if (!lib) {
            std::cerr << "Failed to load metallib: " << (err ? [[err localizedDescription] UTF8String] : "unknown") << "\n";
            return 1;
        }

        // Shadow PSO
        MTLRenderPipelineDescriptor* spDesc = [[MTLRenderPipelineDescriptor alloc] init];
        spDesc.vertexFunction = [lib newFunctionWithName:@"vs_shadow"];
        spDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        id<MTLRenderPipelineState> shadowPSO = [dev newRenderPipelineStateWithDescriptor:spDesc error:&err];

        // Clay PSO (4x MSAA)
        MTLRenderPipelineDescriptor* cpDesc = [[MTLRenderPipelineDescriptor alloc] init];
        cpDesc.vertexFunction = [lib newFunctionWithName:@"vs_clay"];
        cpDesc.fragmentFunction = [lib newFunctionWithName:@"fs_clay"];
        cpDesc.rasterSampleCount = 4;
        cpDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        cpDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        id<MTLRenderPipelineState> clayPSO = [dev newRenderPipelineStateWithDescriptor:cpDesc error:&err];

        MTLDepthStencilDescriptor* dsDesc = [[MTLDepthStencilDescriptor alloc] init];
        dsDesc.depthCompareFunction = MTLCompareFunctionLessEqual;
        dsDesc.depthWriteEnabled = YES;
        id<MTLDepthStencilState> depthState = [dev newDepthStencilStateWithDescriptor:dsDesc];

        // Build meshes
        MeshR7 r7Bare = build_rooster_bare_anatomy_r7();
        MeshR7 r7Env  = build_plumage_envelope();
        MeshR7 r6Bare = convertR6Mesh(arena::buildRoosterBareAnatomy());
        MeshR7 floorM = buildStudioFloor();

        std::cout << "Meshes built: R6 Bare (" << r6Bare.vertices.size() << " v, " << r6Bare.indices.size()/3 << " tris), "
                  << "R7 Bare (" << r7Bare.vertices.size() << " v, " << r7Bare.indices.size()/3 << " tris), "
                  << "R7 Envelope (" << r7Env.vertices.size() << " v, " << r7Env.indices.size()/3 << " tris)\n";

        GPUMesh gR7Bare = uploadR7Mesh(dev, r7Bare);
        GPUMesh gR7Env  = uploadR7Mesh(dev, r7Env);
        GPUMesh gR6Bare = uploadR7Mesh(dev, r6Bare);
        GPUMesh gFloor  = uploadR7Mesh(dev, floorM);

        const Vec3 neutralClay  = {0.54f, 0.51f, 0.48f};
        const Vec3 r6Clay       = {0.50f, 0.49f, 0.48f};
        const Vec3 envelopeClay = {0.57f, 0.54f, 0.50f};

        std::vector<ShotSpec> shots;

        // 1. Front view (camera at -Y looking toward +Y)
        shots.push_back({
            "r7_g1_clay_front.png", 1024, 1024,
            {0.0f, -1.18f, 0.34f}, {0.0f, 0.0f, 0.29f}, {0, 0, 1}, 36.0f,
            0.55f, {0.0f, 0.0f, 0.28f},
            {
                {gFloor,  arena::Mat4::identity(), {1,1,1}, true},
                {gR7Bare, arena::Mat4::identity(), neutralClay, false},
            }
        });

        // 2. Exact Side Profile (camera at -X looking toward +X -> head on RIGHT, matching ref_rooster_adult.jpg!)
        shots.push_back({
            "r7_g1_clay_side.png", 1024, 1024,
            {-1.22f, -0.01f, 0.31f}, {0.0f, -0.01f, 0.29f}, {0, 0, 1}, 34.0f,
            0.55f, {0.0f, 0.0f, 0.28f},
            {
                {gFloor,  arena::Mat4::identity(), {1,1,1}, true},
                {gR7Bare, arena::Mat4::identity(), neutralClay, false},
            }
        });

        // 3. Rear view (camera at +Y looking toward -Y)
        shots.push_back({
            "r7_g1_clay_rear.png", 1024, 1024,
            {0.0f, 1.18f, 0.34f}, {0.0f, 0.0f, 0.29f}, {0, 0, 1}, 36.0f,
            0.55f, {0.0f, 0.0f, 0.28f},
            {
                {gFloor,  arena::Mat4::identity(), {1,1,1}, true},
                {gR7Bare, arena::Mat4::identity(), neutralClay, false},
            }
        });

        // 4. Top-down dorsal view (camera at +Z looking straight down; up = -Y so head is at top)
        shots.push_back({
            "r7_g1_clay_top.png", 1024, 1024,
            {0.0f, 0.01f, 1.38f}, {0.0f, 0.00f, 0.26f}, {0, -1, 0}, 34.0f,
            0.55f, {0.0f, 0.0f, 0.28f},
            {
                {gFloor,  arena::Mat4::identity(), {1,1,1}, true},
                {gR7Bare, arena::Mat4::identity(), neutralClay, false},
            }
        });

        // 5. Side-by-side comparison (1920x1080):
        // Camera at -X looking toward +X: +Y is LEFT, -Y is RIGHT!
        // Place Left = R6 Bare (+Y = +0.58), Center = R7 Bare (Y = 0.0), Right = R7 Plumage Envelope (Y = -0.60)
        shots.push_back({
            "r7_g1_envelope_comparison.png", 1920, 1080,
            {-2.05f, 0.02f, 0.34f}, {0.0f, 0.02f, 0.28f}, {0, 0, 1}, 27.0f,
            1.15f, {0.0f, 0.02f, 0.28f},
            {
                {gFloor,  arena::Mat4::identity(), {1,1,1}, true},
                {gR6Bare, arena::Mat4::translate({0.0f,  0.58f, 0.0f}), r6Clay,       false},
                {gR7Bare, arena::Mat4::translate({0.0f,  0.00f, 0.0f}), neutralClay,  false},
                {gR7Env,  arena::Mat4::translate({0.0f, -0.58f, 0.0f}), envelopeClay, false},
            }
        });

        for (const auto& shot : shots) {
            renderShot(dev, queue, shadowPSO, clayPSO, depthState, shot, outDir);
        }
    }
    return 0;
}
