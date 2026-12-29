#pragma once
// Aethera Bio-Surface Arena — Lightweight C++23 Math & Deterministic PRNG
// License: MIT

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace arena {

inline constexpr float kPi = 3.14159265358979323846f;
inline constexpr float kTwoPi = 6.28318530717958647692f;
inline constexpr float kHalfPi = 1.57079632679489661923f;

struct Vec2 {
    float x = 0.0f, y = 0.0f;
    constexpr Vec2() = default;
    constexpr Vec2(float x_, float y_) : x(x_), y(y_) {}
    constexpr Vec2 operator+(Vec2 b) const { return {x + b.x, y + b.y}; }
    constexpr Vec2 operator-(Vec2 b) const { return {x - b.x, y - b.y}; }
    constexpr Vec2 operator*(float s) const { return {x * s, y * s}; }
};

struct Vec3 {
    float x = 0.0f, y = 0.0f, z = 0.0f;
    constexpr Vec3() = default;
    constexpr Vec3(float v) : x(v), y(v), z(v) {}
    constexpr Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    constexpr Vec3 operator+(Vec3 b) const { return {x + b.x, y + b.y, z + b.z}; }
    constexpr Vec3 operator-(Vec3 b) const { return {x - b.x, y - b.y, z - b.z}; }
    constexpr Vec3 operator-() const { return {-x, -y, -z}; }
    constexpr Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    constexpr Vec3 operator*(Vec3 b) const { return {x * b.x, y * b.y, z * b.z}; }
    constexpr Vec3 operator/(float s) const { return {x / s, y / s, z / s}; }
    Vec3& operator+=(Vec3 b) { x += b.x; y += b.y; z += b.z; return *this; }
    Vec3& operator-=(Vec3 b) { x -= b.x; y -= b.y; z -= b.z; return *this; }
    Vec3& operator*=(float s) { x *= s; y *= s; z *= s; return *this; }
};

inline constexpr Vec3 operator*(float s, Vec3 v) { return {v.x * s, v.y * s, v.z * s}; }

struct alignas(16) Vec4 {
    float x = 0.0f, y = 0.0f, z = 0.0f, w = 0.0f;
    constexpr Vec4() = default;
    constexpr Vec4(float x_, float y_, float z_, float w_) : x(x_), y(y_), z(z_), w(w_) {}
    constexpr Vec4(Vec3 v, float w_) : x(v.x), y(v.y), z(v.z), w(w_) {}
    constexpr Vec3 xyz() const { return {x, y, z}; }
};

inline float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float lengthSq(Vec3 v) { return dot(v, v); }
inline float length(Vec3 v) { return std::sqrt(lengthSq(v)); }
inline Vec3 normalize(Vec3 v, Vec3 fallback = {0.0f, 0.0f, 1.0f}) {
    float l2 = lengthSq(v);
    return (l2 > 1e-12f) ? (v * (1.0f / std::sqrt(l2))) : fallback;
}
inline float clampf(float v, float lo, float hi) { return std::max(lo, std::min(hi, v)); }
inline float lerpf(float a, float b, float t) { return a + (b - a) * t; }
inline Vec3 lerp3(Vec3 a, Vec3 b, float t) { return a + (b - a) * t; }
inline float smoothstep(float e0, float e1, float x) {
    float t = clampf((x - e0) / std::max(e1 - e0, 1e-6f), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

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
        for (int c = 0; c < 4; ++c) {
            for (int row = 0; row < 4; ++row) {
                float sum = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    sum += a.m[k * 4 + row] * b.m[c * 4 + k];
                }
                r.m[c * 4 + row] = sum;
            }
        }
        return r;
    }

    static Mat4 translate(Vec3 t) {
        Mat4 r = identity();
        r.m[12] = t.x; r.m[13] = t.y; r.m[14] = t.z;
        return r;
    }

    static Mat4 rotateZ(float rad) {
        Mat4 r = identity();
        float c = std::cos(rad), s = std::sin(rad);
        r.m[0] = c; r.m[1] = s;
        r.m[4] = -s; r.m[5] = c;
        return r;
    }

    static Mat4 scale(float s) {
        Mat4 r = identity();
        r.m[0] = s; r.m[5] = s; r.m[10] = s;
        return r;
    }

    // Right-handed LookAt (Z-up)
    static Mat4 lookAt(Vec3 eye, Vec3 target, Vec3 up) {
        Vec3 f = normalize(target - eye, {0, 1, 0});
        Vec3 s = normalize(cross(f, up), {1, 0, 0});
        Vec3 u = cross(s, f);
        Mat4 r = identity();
        r.m[0] = s.x;  r.m[4] = s.y;  r.m[8]  = s.z;  r.m[12] = -dot(s, eye);
        r.m[1] = u.x;  r.m[5] = u.y;  r.m[9]  = u.z;  r.m[13] = -dot(u, eye);
        r.m[2] = -f.x; r.m[6] = -f.y; r.m[10] = -f.z; r.m[14] =  dot(f, eye);
        return r;
    }

    // Metal clip space Z in [0, 1], right-handed
    static Mat4 perspectiveMetal(float fovYRad, float aspect, float zn, float zf) {
        float f = 1.0f / std::tan(fovYRad * 0.5f);
        Mat4 r{};
        for (float& v : r.m) v = 0.0f;
        r.m[0] = f / aspect;
        r.m[5] = f;
        r.m[10] = zf / (zn - zf);
        r.m[11] = -1.0f;
        r.m[14] = (zn * zf) / (zn - zf);
        return r;
    }

    static Mat4 orthoMetal(float l, float r_, float b, float t, float zn, float zf) {
        Mat4 res = identity();
        res.m[0] = 2.0f / (r_ - l);
        res.m[5] = 2.0f / (t - b);
        res.m[10] = 1.0f / (zn - zf);
        res.m[12] = -(r_ + l) / (r_ - l);
        res.m[13] = -(t + b) / (t - b);
        res.m[14] = zn / (zn - zf);
        return res;
    }
};

struct Rng {
    uint64_t state;
    explicit constexpr Rng(uint64_t seed) : state(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    constexpr uint64_t nextU64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    constexpr uint32_t nextU32() { return static_cast<uint32_t>(nextU64() >> 32); }
    float next01() { return static_cast<float>(nextU64() >> 40) * (1.0f / 16777216.0f); }
    float range(float a, float b) { return a + (b - a) * next01(); }
};

inline float hash31(Vec3 p) {
    float h = std::sin(dot(p, {127.1f, 311.7f, 74.7f})) * 43758.5453123f;
    return h - std::floor(h);
}

inline float valueNoise3(Vec3 p) {
    Vec3 i = {std::floor(p.x), std::floor(p.y), std::floor(p.z)};
    Vec3 f = {p.x - i.x, p.y - i.y, p.z - i.z};
    Vec3 u = {f.x * f.x * (3.0f - 2.0f * f.x),
              f.y * f.y * (3.0f - 2.0f * f.y),
              f.z * f.z * (3.0f - 2.0f * f.z)};
    auto n = [&](float dx, float dy, float dz) { return hash31({i.x + dx, i.y + dy, i.z + dz}); };
    float nx00 = lerpf(n(0,0,0), n(1,0,0), u.x);
    float nx10 = lerpf(n(0,1,0), n(1,1,0), u.x);
    float nx01 = lerpf(n(0,0,1), n(1,0,1), u.x);
    float nx11 = lerpf(n(0,1,1), n(1,1,1), u.x);
    float nxy0 = lerpf(nx00, nx10, u.y);
    float nxy1 = lerpf(nx01, nx11, u.y);
    return lerpf(nxy0, nxy1, u.z);
}

// GPU-shared vertex & instance structures (16-byte aligned, matches arena_bio.slang)
// Material IDs:
//   0 = Bare Dermal Skin
//   1 = Comb / Wattle / Facial Skin (Burley SSS + micro-papillae)
//   2 = Beak / Spur Keratin (IOR 1.54 + striations + tip SSS)
//   3 = Tarsus / Toe Scales (Keratin scute plates)
//   4 = Eye (Glossy amber iris + pupil)
//   5 = Feather (Dual barb anisotropy + Charlie sheen + thin-edge trans + barb slits)
//   6 = Iridescent Feather (Feather BRDF + Thin-film / Bragg iridescence for sickles & wing bar)
//   7 = Guide / Debug line
struct alignas(16) ArenaVertex {
    Vec4 pos_u;        // xyz local/world pos, w = u (feather lateral [-1..1] or mesh u)
    Vec4 normal_v;     // xyz normal, w = v (feather longitudinal [0..1] or mesh v)
    Vec4 tangent_mat;  // xyz tangent (along rachis for feathers), w = materialId (float)
    Vec4 color_extra;  // rgb base albedo, w = extra (plumulaceous fraction / thickness / iris)
    Vec4 meta;         // x = barbAngleRad, y = barbZip, z = tractId, w = rachisMask (1 on shaft, 0 on vane)
};
static_assert(sizeof(ArenaVertex) == 80 && alignof(ArenaVertex) == 16);

struct alignas(16) ArenaInstance {
    Vec4 row0;          // 3x4 affine transform row 0 (world from local)
    Vec4 row1;          // row 1
    Vec4 row2;          // row 2
    Vec4 tint_layer;    // rgb instance color tint/override, w = layerDepth [0..1]
    Vec4 feather_meta;  // x = overlapHeight [0..1], y = iridMix [0..1], z = filmNm, w = instanceSeed01
    Vec4 bodyNormal_ao; // xyz = smooth body normal for Normal Transfer, w = layerAO [0.45..1.0] (z<0 disables transfer)
};
static_assert(sizeof(ArenaInstance) == 96 && alignof(ArenaInstance) == 16);

struct alignas(16) FrameUniforms {
    Mat4 viewProj;
    Mat4 lightViewProj;
    Vec4 camPos_mode;     // xyz camera pos, w = renderMode (0..5)
    Vec4 keyLightDir_int; // xyz normalized key light dir, w = intensity
    Vec4 keyLightColor;   // rgb key light color, w = envIntensity
    Vec4 fillLightDir_int;// xyz fill/rim light dir, w = intensity
    Vec4 fillLightColor;  // rgb fill color, w = shadowEnabled (1.0 or 0.0)
    Vec4 bgColor_time;    // rgb background color, w = timeSec
};
static_assert(sizeof(FrameUniforms) == 224 && alignof(FrameUniforms) == 16);

} // namespace arena
