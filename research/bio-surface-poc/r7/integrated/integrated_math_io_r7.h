#pragma once
// Aethera Bio-Surface R7 — Onda 3 Math & PNG I/O Helpers (<= 160 LOC). License: MIT.
#import <Foundation/Foundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

#include "sculpted_feathers_r7.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace aethera::r7::integrated {

struct Mat4 {
    float m[16];
    static Mat4 identity() { Mat4 r{}; r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0f; return r; }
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
    static Mat4 lookAt(Vec3 eye, Vec3 center, Vec3 up) {
        Vec3 f = normalize(center - eye, {1, 0, 0});
        Vec3 s = normalize(aethera::r7::detail::cross(f, up), {0, -1, 0});
        Vec3 u = aethera::r7::detail::cross(s, f);
        Mat4 r = identity();
        r.m[0] =  s.x; r.m[4] =  s.y; r.m[8]  =  s.z; r.m[12] = -aethera::r7::detail::dot(s, eye);
        r.m[1] =  u.x; r.m[5] =  u.y; r.m[9]  =  u.z; r.m[13] = -aethera::r7::detail::dot(u, eye);
        r.m[2] = -f.x; r.m[6] = -f.y; r.m[10] = -f.z; r.m[14] =  aethera::r7::detail::dot(f, eye);
        return r;
    }
    static Mat4 perspective(float fovDeg, float aspect, float zn, float zf) {
        float f = 1.0f / std::tan(fovDeg * 0.5f * kPi / 180.0f);
        Mat4 r{}; r.m[0] = f / aspect; r.m[5] = f; r.m[10] = zf / (zn - zf); r.m[11] = -1.0f; r.m[14] = (zf * zn) / (zn - zf);
        return r;
    }
    static Mat4 ortho(float l, float rt, float b, float t, float zn, float zf) {
        Mat4 r{};
        r.m[0] = 2.0f / (rt - l); r.m[12] = -(rt + l) / (rt - l);
        r.m[5] = 2.0f / (t - b);  r.m[13] = -(t + b) / (t - b);
        r.m[10] = -1.0f / (zf - zn); r.m[14] = -zn / (zf - zn); r.m[15] = 1.0f;
        return r;
    }
    static Mat4 inverse(const Mat4& in) {
        float inv[16]; const float* m = in.m;
        inv[0]  =  m[5]*m[10]*m[15] - m[5]*m[11]*m[14] - m[9]*m[6]*m[15] + m[9]*m[7]*m[14] + m[13]*m[6]*m[11] - m[13]*m[7]*m[10];
        inv[4]  = -m[4]*m[10]*m[15] + m[4]*m[11]*m[14] + m[8]*m[6]*m[15] - m[8]*m[7]*m[14] - m[12]*m[6]*m[11] + m[12]*m[7]*m[10];
        inv[8]  =  m[4]*m[9]*m[15]  - m[4]*m[11]*m[13] - m[8]*m[5]*m[15] + m[8]*m[7]*m[13] + m[12]*m[5]*m[11] - m[12]*m[7]*m[9];
        inv[12] = -m[4]*m[9]*m[14]  + m[4]*m[10]*m[13] + m[8]*m[5]*m[14] - m[8]*m[6]*m[13] - m[12]*m[5]*m[10] + m[12]*m[6]*m[9];
        inv[1]  = -m[1]*m[10]*m[15] + m[1]*m[11]*m[14] + m[9]*m[2]*m[15] - m[9]*m[3]*m[14] - m[13]*m[2]*m[11] + m[13]*m[3]*m[10];
        inv[5]  =  m[0]*m[10]*m[15] - m[0]*m[11]*m[14] - m[8]*m[2]*m[15] + m[8]*m[3]*m[14] + m[12]*m[2]*m[11] - m[12]*m[3]*m[10];
        inv[9]  = -m[0]*m[9]*m[15]  + m[0]*m[11]*m[13] + m[8]*m[1]*m[15] - m[8]*m[3]*m[13] - m[12]*m[1]*m[11] + m[12]*m[3]*m[9];
        inv[13] =  m[0]*m[9]*m[14]  - m[0]*m[10]*m[13] - m[8]*m[1]*m[14] + m[8]*m[2]*m[13] + m[12]*m[1]*m[10] - m[12]*m[2]*m[9];
        inv[2]  =  m[1]*m[6]*m[15]  - m[1]*m[7]*m[14]  - m[5]*m[2]*m[15] + m[5]*m[3]*m[14] + m[13]*m[2]*m[7]  - m[13]*m[3]*m[6];
        inv[6]  = -m[0]*m[6]*m[15]  + m[0]*m[7]*m[14]  + m[4]*m[2]*m[15] - m[4]*m[3]*m[14] - m[12]*m[2]*m[7]  + m[12]*m[3]*m[6];
        inv[10] =  m[0]*m[5]*m[15]  - m[0]*m[7]*m[13]  - m[4]*m[1]*m[15] + m[4]*m[3]*m[13] + m[12]*m[1]*m[7]  - m[12]*m[3]*m[5];
        inv[14] = -m[0]*m[5]*m[14]  + m[0]*m[6]*m[13]  + m[4]*m[1]*m[14] - m[4]*m[2]*m[13] - m[12]*m[1]*m[6]  + m[12]*m[2]*m[5];
        inv[3]  = -m[1]*m[6]*m[11]  + m[1]*m[7]*m[10]  + m[5]*m[2]*m[11] - m[5]*m[3]*m[10] - m[9]*m[2]*m[7]   + m[9]*m[3]*m[6];
        inv[7]  =  m[0]*m[6]*m[11]  - m[0]*m[7]*m[10]  - m[4]*m[2]*m[11] + m[4]*m[3]*m[10] + m[8]*m[2]*m[7]   - m[8]*m[3]*m[6];
        inv[11] = -m[0]*m[5]*m[11]  + m[0]*m[7]*m[9]   + m[4]*m[1]*m[11] - m[4]*m[3]*m[9]  - m[8]*m[1]*m[7]   + m[8]*m[3]*m[5];
        inv[15] =  m[0]*m[5]*m[10]  - m[0]*m[6]*m[9]   - m[4]*m[1]*m[10] + m[4]*m[2]*m[9]  + m[8]*m[1]*m[6]   - m[8]*m[2]*m[5];
        float det = m[0]*inv[0] + m[1]*inv[4] + m[2]*inv[8] + m[3]*inv[12];
        Mat4 r = identity();
        if (std::abs(det) > 1e-12f) { float id = 1.0f / det; for (int i = 0; i < 16; ++i) r.m[i] = inv[i] * id; }
        return r;
    }
};

inline bool savePNG(const std::string& path, const uint8_t* rgba, uint32_t w, uint32_t h) {
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGBitmapInfo bi = uint32_t(kCGImageAlphaPremultipliedLast) | uint32_t(kCGBitmapByteOrder32Big);
    CGContextRef cg = CGBitmapContextCreate((void*)rgba, w, h, 8, w * 4, cs, bi);
    CGImageRef img = CGBitmapContextCreateImage(cg);
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageDestinationRef dst = CGImageDestinationCreateWithURL((__bridge CFURLRef)url, (__bridge CFStringRef)UTTypePNG.identifier, 1, nullptr);
    CGImageDestinationAddImage(dst, img, nullptr);
    bool ok = CGImageDestinationFinalize(dst);
    CFRelease(dst); CGImageRelease(img); CGContextRelease(cg); CGColorSpaceRelease(cs);
    return ok;
}

inline bool loadPNGResized(const std::string& path, uint32_t dstW, uint32_t dstH, std::vector<uint8_t>& outRGBA) {
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
    if (!src) return false;
    CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
    CFRelease(src);
    if (!img) return false;
    outRGBA.assign(size_t(dstW) * dstH * 4, 255);
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGBitmapInfo bi = uint32_t(kCGImageAlphaPremultipliedLast) | uint32_t(kCGBitmapByteOrder32Big);
    CGContextRef cg = CGBitmapContextCreate(outRGBA.data(), dstW, dstH, 8, dstW * 4, cs, bi);
    CGContextSetInterpolationQuality(cg, kCGInterpolationHigh);
    double sw = double(CGImageGetWidth(img)), sh = double(CGImageGetHeight(img));
    double scale = std::max(double(dstW) / sw, double(dstH) / sh);
    double dw = sw * scale, dh = sh * scale;
    CGContextDrawImage(cg, CGRectMake((double(dstW) - dw) * 0.5, (double(dstH) - dh) * 0.5, dw, dh), img);
    CGContextRelease(cg); CGColorSpaceRelease(cs); CGImageRelease(img);
    return true;
}

inline void blitPanel(std::vector<uint8_t>& dst, uint32_t dstW, uint32_t dstH,
                      const std::vector<uint8_t>& src, uint32_t srcW, uint32_t srcH,
                      uint32_t ox, uint32_t oy) {
    for (uint32_t y = 0; y < srcH && (oy + y) < dstH; ++y)
        std::memcpy(&dst[(size_t(oy + y) * dstW + ox) * 4], &src[size_t(y) * srcW * 4], size_t(std::min(srcW, dstW - ox)) * 4);
}

} // namespace aethera::r7::integrated
