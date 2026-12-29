#pragma once
// AETHERA BIO-SURFACE R7 — Worker E: Metal Studio Math, Targets & Image I/O Helpers
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

#include "head_extremities_r7.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace aethera::r7;
using namespace aethera::r7::worker_e;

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
        Vec3 f = aethera::r7::detail::normalize(target - eye, {0, -1, 0});
        Vec3 s = aethera::r7::detail::normalize(aethera::r7::detail::cross(f, up), {1, 0, 0});
        Vec3 u = aethera::r7::detail::cross(s, f);
        Mat4 r = identity();
        r.m[0] = s.x;  r.m[4] = s.y;  r.m[8]  = s.z;  r.m[12] = -aethera::r7::detail::dot(s, eye);
        r.m[1] = u.x;  r.m[5] = u.y;  r.m[9]  = u.z;  r.m[13] = -aethera::r7::detail::dot(u, eye);
        r.m[2] = -f.x; r.m[6] = -f.y; r.m[10] = -f.z; r.m[14] =  aethera::r7::detail::dot(f, eye);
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

    static Mat4 ortho(float l, float r_, float b, float t, float zn, float zf) {
        Mat4 r{};
        std::memset(r.m, 0, sizeof(r.m));
        r.m[0]  = 2.0f / (r_ - l);
        r.m[5]  = 2.0f / (t - b);
        r.m[10] = 1.0f / (zn - zf);
        r.m[12] = -(r_ + l) / (r_ - l);
        r.m[13] = -(t + b) / (t - b);
        r.m[14] = zn / (zn - zf);
        r.m[15] = 1.0f;
        return r;
    }
};

struct alignas(16) FrameUniformsR7E {
    Mat4 viewProj;
    Mat4 lightViewProj;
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

struct StudioCtx {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLRenderPipelineState> psoShadow = nil;
    id<MTLRenderPipelineState> psoOpaque = nil;
    id<MTLRenderPipelineState> psoCornea = nil;
    id<MTLDepthStencilState> depthWrite = nil;
    id<MTLDepthStencilState> depthReadOnly = nil;
    id<MTLSamplerState> anisoSampler = nil;
    id<MTLSamplerState> shadowSampler = nil;

    id<MTLTexture> skinAlb = nil;
    id<MTLTexture> skinNormH = nil;
    id<MTLTexture> skinRMA = nil;

    id<MTLTexture> featherAlb = nil;
    id<MTLTexture> featherNormH = nil;
    id<MTLTexture> featherRMA = nil;
    id<MTLTexture> featherMeta = nil;

    id<MTLTexture> shadowMap = nil;

    id<MTLBuffer> opaqueVB = nil;
    id<MTLBuffer> opaqueIB = nil;
    uint32_t opaqueIndexCount = 0;

    id<MTLBuffer> corneaVB = nil;
    id<MTLBuffer> corneaIB = nil;
    uint32_t corneaIndexCount = 0;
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

bool loadPNGToRGBA8(const std::string& path, std::vector<uint8_t>& outRGBA, uint32_t& outW, uint32_t& outH) {
    NSString* nsPath = [NSString stringWithUTF8String:path.c_str()];
    NSURL* url = [NSURL fileURLWithPath:nsPath];
    CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
    if (!src) return false;
    CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
    CFRelease(src);
    if (!img) return false;
    outW = static_cast<uint32_t>(CGImageGetWidth(img));
    outH = static_cast<uint32_t>(CGImageGetHeight(img));
    outRGBA.resize(size_t(outW) * outH * 4, 0);
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef ctx = CGBitmapContextCreate(
        outRGBA.data(), outW, outH, 8, size_t(outW) * 4, cs,
        static_cast<CGBitmapInfo>(kCGBitmapByteOrderDefault) | static_cast<CGBitmapInfo>(kCGImageAlphaPremultipliedLast)
    );
    CGContextDrawImage(ctx, CGRectMake(0, 0, outW, outH), img);
    CGContextRelease(ctx);
    CGColorSpaceRelease(cs);
    CGImageRelease(img);
    return true;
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

void bindCommonResources(id<MTLRenderCommandEncoder> enc, const StudioCtx& ctx, id<MTLBuffer> vb, const FrameUniformsR7E& u) {
    [enc setVertexBytes:&u length:sizeof(u) atIndex:0];
    [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
    [enc setVertexBuffer:vb offset:0 atIndex:1];
    [enc setFragmentBuffer:vb offset:0 atIndex:1];

    [enc setFragmentTexture:ctx.skinAlb atIndex:3];
    [enc setFragmentTexture:ctx.skinNormH atIndex:4];
    [enc setFragmentTexture:ctx.skinRMA atIndex:5];
    [enc setFragmentTexture:ctx.featherAlb atIndex:6];
    [enc setFragmentTexture:ctx.featherNormH atIndex:7];
    [enc setFragmentTexture:ctx.featherRMA atIndex:8];
    [enc setFragmentTexture:ctx.shadowMap atIndex:9];
    [enc setFragmentSamplerState:ctx.anisoSampler atIndex:0];
    [enc setFragmentSamplerState:ctx.shadowSampler atIndex:1];
}



// Bilinear blit of a source RGBA image into a destination rect
void blitBilinear(
    const std::vector<uint8_t>& src, uint32_t sw, uint32_t sh,
    uint32_t srcX0, uint32_t srcY0, uint32_t srcW, uint32_t srcH,
    std::vector<uint8_t>& dst, uint32_t dw, uint32_t dh,
    uint32_t dstX0, uint32_t dstY0, uint32_t dstW, uint32_t dstH
) {
    for (uint32_t y = 0; y < dstH; ++y) {
        if (dstY0 + y >= dh) continue;
        float fy = float(srcY0) + (float(y) + 0.5f) * float(srcH) / float(dstH) - 0.5f;
        int y0 = std::clamp(int(std::floor(fy)), 0, int(sh) - 1);
        int y1 = std::clamp(y0 + 1, 0, int(sh) - 1);
        float wy = fy - float(y0);
        for (uint32_t x = 0; x < dstW; ++x) {
            if (dstX0 + x >= dw) continue;
            float fx = float(srcX0) + (float(x) + 0.5f) * float(srcW) / float(dstW) - 0.5f;
            int x0 = std::clamp(int(std::floor(fx)), 0, int(sw) - 1);
            int x1 = std::clamp(x0 + 1, 0, int(sw) - 1);
            float wx = fx - float(x0);
            size_t i00 = (size_t(y0) * sw + x0) * 4;
            size_t i10 = (size_t(y0) * sw + x1) * 4;
            size_t i01 = (size_t(y1) * sw + x0) * 4;
            size_t i11 = (size_t(y1) * sw + x1) * 4;
            size_t o = (size_t(dstY0 + y) * dw + (dstX0 + x)) * 4;
            for (int c = 0; c < 3; ++c) {
                float top = src[i00 + c] * (1.0f - wx) + src[i10 + c] * wx;
                float bot = src[i01 + c] * (1.0f - wx) + src[i11 + c] * wx;
                dst[o + c] = static_cast<uint8_t>(std::clamp(std::lround(top * (1.0f - wy) + bot * wy), 0L, 255L));
            }
            dst[o + 3] = 255;
        }
    }
}

} // namespace
