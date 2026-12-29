#pragma once
// AETHERA BIO-SURFACE R7 — Worker C: 3-Layer Groom Studio Metal Driver (Gate G3)
// Startup GPU-baked 2048x2048x11-mip Feather Atlas (Worker B) + R7 Bare Anatomy (Worker A)
// + 3-Layer Anatomical Grooming (Worker C) -> 4x MSAA + 2048x2048 PCF Shadows + AgX Studio!
//
// Outputs 6 PNGs:
//   - r7_g3_groom_front.png            (1280x1280)
//   - r7_g3_groom_side.png             (1280x1280, exact profile matching ref_rooster_adult.jpg)
//   - r7_g3_groom_rear.png             (1280x1280)
//   - r7_g3_groom_top.png              (1280x1280)
//   - r7_g3_groom_3q.png               (1920x1080)
//   - r7_g3_groom_layers_breakdown.png (1920x1080: Bare+Down | +Intermediate | Full 3-Layer)
// License: MIT

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

#include "groom_r7.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace aethera::r7;
using namespace aethera::r7::groom;

struct alignas(16) Mat4 {
    float m[16] = {
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1
    };

    static Mat4 identity() { return Mat4{}; }

    static Mat4 translate(Vec3 t) {
        Mat4 r = identity();
        r.m[12] = t.x; r.m[13] = t.y; r.m[14] = t.z;
        return r;
    }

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
        Vec3 f = aethera::r7::detail::normalize(target - eye, {0, 1, 0});
        Vec3 s = aethera::r7::detail::normalize(aethera::r7::detail::cross(f, up), {1, 0, 0});
        Vec3 u = aethera::r7::detail::cross(s, f);
        Mat4 r = identity();
        r.m[0] = s.x;  r.m[4] = s.y;  r.m[8]  = s.z;  r.m[12] = -aethera::r7::detail::dot(s, eye);
        r.m[1] = u.x;  r.m[5] = u.y;  r.m[9]  = u.z;  r.m[13] = -aethera::r7::detail::dot(u, eye);
        r.m[2] = -f.x; r.m[6] = -f.y; r.m[10] = -f.z; r.m[14] =  aethera::r7::detail::dot(f, eye);
        return r;
    }

    static Mat4 perspectiveMetal(float fovDeg, float aspect, float zn, float zf) {
        float f = 1.0f / std::tan(fovDeg * 0.5f * kPi / 180.0f);
        Mat4 r{};
        std::memset(r.m, 0, sizeof(r.m));
        r.m[0] = f / aspect; r.m[5] = f;
        r.m[10] = zf / (zn - zf); r.m[11] = -1.0f; r.m[14] = (zn * zf) / (zn - zf);
        return r;
    }

    static Mat4 orthoMetal(float l, float r_, float b, float t, float zn, float zf) {
        Mat4 m{};
        std::memset(m.m, 0, sizeof(m.m));
        m.m[0]  = 2.0f / (r_ - l);
        m.m[5]  = 2.0f / (t - b);
        m.m[10] = 1.0f / (zn - zf);
        m.m[12] = -(r_ + l) / (r_ - l);
        m.m[13] = -(t + b) / (t - b);
        m.m[14] = zn / (zn - zf);
        m.m[15] = 1.0f;
        return m;
    }
};

struct alignas(16) SceneUniformsR7 {
    Mat4 viewProj;
    Mat4 lightViewProj;
    Mat4 modelMat;
    Vec4 camPos_exposure;
    Vec4 keyDir_int;
    Vec4 fillDir_int;
    Vec4 rimDir_int;
    Vec4 studioParams; // x = envIntensity, y = normalTransferWeight, z = isGround, w = reserved
};

struct GPUMesh {
    id<MTLBuffer> vb = nil;
    id<MTLBuffer> ib = nil;
    uint32_t indexCount = 0;
};

struct GPUBucket {
    id<MTLBuffer> instBuf = nil;
    uint32_t count = 0;
};

struct StudioContext {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;

    id<MTLRenderPipelineState> psoShadowAnatomy = nil;
    id<MTLRenderPipelineState> psoShadowFeather = nil;
    id<MTLRenderPipelineState> psoAnatomy       = nil;
    id<MTLRenderPipelineState> psoFeather       = nil;
    id<MTLDepthStencilState>   depthState       = nil;

    id<MTLSamplerState> anisoSampler  = nil;
    id<MTLSamplerState> shadowSampler = nil;

    id<MTLTexture> atlasAlbAlpha     = nil;
    id<MTLTexture> atlasNormalHeight = nil;
    id<MTLTexture> atlasRMA          = nil;
    id<MTLTexture> atlasBarbMeta     = nil;

    GPUMesh bareMesh;
    GPUMesh floorMesh;
    id<MTLBuffer> featherVB = nil;
    id<MTLBuffer> featherIB = nil;
    aethera_r7::FeatherTemplateLibraryR7 featherLib;

    std::array<std::array<GPUBucket, 8>, 4> groomBuckets;
    GroomStatsR7 stats;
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

GPUMesh uploadAnatomyMesh(id<MTLDevice> dev, const MeshR7& m) {
    GPUMesh g{};
    if (!m.vertices.empty())
        g.vb = [dev newBufferWithBytes:m.vertices.data() length:m.vertices.size() * sizeof(VertexR7) options:MTLResourceStorageModeShared];
    if (!m.indices.empty()) {
        g.ib = [dev newBufferWithBytes:m.indices.data() length:m.indices.size() * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        g.indexCount = static_cast<uint32_t>(m.indices.size());
    }
    return g;
}

MeshR7 buildStudioFloor(float radius = 6.0f) {
    MeshR7 m;
    const int segs = 64;
    m.vertices.push_back({{{0, 0, 0}, 0.5f}, {{0, 0, 1}, 0.5f}, {{1, 0, 0}, 5.0f}, {{1, 1, 1}, 0.0f}, {0, 1, 0, 0}});
    for (int i = 0; i <= segs; ++i) {
        float a = (float(i) / float(segs)) * kTwoPi;
        m.vertices.push_back({{{std::cos(a) * radius, std::sin(a) * radius, 0.0f}, 0.0f},
                              {{0, 0, 1}, 0.0f}, {{1, 0, 0}, 5.0f}, {{1, 1, 1}, 0.0f}, {0, 1, 0, 0}});
        if (i < segs) {
            m.indices.push_back(0);
            m.indices.push_back(uint32_t(i + 1));
            m.indices.push_back(uint32_t(i + 2));
        }
    }
    return m;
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
    double bakeMs = (cmd.GPUEndTime - cmd.GPUStartTime) * 1000.0;
    std::cout << "[R7 Worker C] Startup GPU-baked 4x 2048x2048 (11-mip) Atlas in "
              << std::fixed << std::setprecision(2) << bakeMs << " ms\n";
    return true;
}

struct RoosterPlacement {
    Mat4 model;
    int  maxLayer; // 1 = Bare+Down, 2 = Bare+Down+Intermediate, 3 = Full 3-Layer
};

struct ShotSpec {
    std::string filename;
    uint32_t    width;
    uint32_t    height;
    Vec3        eye;
    Vec3        target;
    Vec3        up;
    float       fovDeg;
    float       shadowHalfExtent;
    Vec3        shadowCenter;
    std::vector<RoosterPlacement> roosters;
};

void bindCommonTextures(id<MTLRenderCommandEncoder> enc, const StudioContext& ctx, id<MTLTexture> shadowMap) {
    [enc setFragmentTexture:ctx.atlasAlbAlpha     atIndex:0];
    [enc setFragmentTexture:ctx.atlasNormalHeight atIndex:1];
    [enc setFragmentTexture:ctx.atlasRMA          atIndex:2];
    [enc setFragmentTexture:ctx.atlasBarbMeta     atIndex:3];
    [enc setFragmentTexture:shadowMap             atIndex:4];
    [enc setFragmentSamplerState:ctx.anisoSampler  atIndex:0];
    [enc setFragmentSamplerState:ctx.shadowSampler atIndex:1];
}

