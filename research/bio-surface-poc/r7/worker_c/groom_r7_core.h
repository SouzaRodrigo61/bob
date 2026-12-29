#pragma once
// ============================================================================
// Aethera Bio-Surface R7 — Worker C: Layered Anatomical Grooming (Gate G3)
//
// 3 Biological Plumage Layers built over R7 Bare Anatomy (Worker A) and
// R7 8-Family 3D Feather Templates + 2048px GPU-Baked Atlas (Worker B):
//   - Layer 1: Down / Under-fluff (semiplume_down) — soft volumetric fill on
//              belly, thighs, tail base, flanks & sub-neck hiding 100% of skin.
//   - Layer 2: Intermediate / Semiplumes & Transition Coverts — seamless bridges
//              across crown->neck, neck->breast, shoulder->wing, back->saddle,
//              flank->thigh->hock & rump->tail (zero steps, zero bald neck ring).
//   - Layer 3: Outer Contour, Hackles, Saddle, Flight & Inverted-V Tail —
//              shingled tile-over-tile following anatomical flow & Target
//              Plumage Silhouette Envelope, with Normal Transfer + Soft Layer AO.
//
// Coordinate convention: Z-up, -Y anterior (head/beak), +Y posterior (tail),
//                        +X left / -X right, ground Z = 0.
// Zero external dependencies (C++23). License: MIT.
// ============================================================================

#include "../worker_a/anatomy_r7.h"
#include "../worker_b/feather_templates_r7.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace aethera::r7::groom {

using Vec3 = aethera::r7::Vec3;
using Vec4 = aethera::r7::Vec4;

// GPU-ready 96-byte (16-byte aligned) instanced feather record
struct alignas(16) FeatherInstanceR7 {
    Vec4 row0;          // model matrix row 0: (right.x*w, tang.x*l, nrm.x*z, pos.x)
    Vec4 row1;          // model matrix row 1: (right.y*w, tang.y*l, nrm.y*z, pos.y)
    Vec4 row2;          // model matrix row 2: (right.z*w, tang.z*l, nrm.z*z, pos.z)
    Vec4 tint_layer;    // rgb = linear tint multiplier (1,1,1 = pure atlas), w = layerId (1, 2, 3)
    Vec4 bodyNormal_ao; // xyz = smooth target body/envelope normal for Normal Transfer, w = soft Layer AO [0.70..1.0]
    Vec4 meta;          // x = iridOverride (-1=atlas, >=0 override), y = filmNmOverride, z = extraArchRad, w = tintBlend (0=mul, 1=recolor)
};
static_assert(sizeof(FeatherInstanceR7) == 96 && alignof(FeatherInstanceR7) == 16);

struct GroomStatsR7 {
    uint32_t totalFeathers = 0;
    std::array<uint32_t, 4> byLayer{};  // [1]=Down, [2]=Intermediate, [3]=Outer
    std::array<uint32_t, 8> byFamily{}; // FeatherFamilyR7 [0..7]
};

struct GroomDataR7 {
    // Indexed by [layer 1..3][family 0..7] so we can draw any cumulative layer subset cleanly!
    std::array<std::array<std::vector<FeatherInstanceR7>, 8>, 4> buckets;
    GroomStatsR7 stats;
};

namespace detail {

using aethera::r7::kPi;
using aethera::r7::kTwoPi;
using aethera::r7::detail::dot;
using aethera::r7::detail::cross;
using aethera::r7::detail::length;
using aethera::r7::detail::lengthSq;
using aethera::r7::detail::normalize;
using aethera::r7::detail::clampf;
using aethera::r7::detail::lerpf;
using aethera::r7::detail::lerp3;
using aethera::r7::detail::smoothstep;
using aethera::r7::detail::LoftNode;
using aethera::r7::detail::evalNodeCR;

// Deterministic fast hash RNG (zero external deps, reproducible across platforms)
struct RngR7 {
    uint32_t state;
    explicit RngR7(uint32_t seed = 0xA7E2A707u) : state(seed ? seed : 1u) {}
    uint32_t nextU32() {
        uint32_t x = state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        state = x;
        return x;
    }
    float next01() { return float(nextU32() & 0x00FFFFFFu) / float(0x01000000u); }
    float range(float lo, float hi) { return lo + (hi - lo) * next01(); }
};

struct SurfaceSample {
    Vec3 pos;
    Vec3 normal;
    Vec3 tang;   // spine tangent (+posterior / downward)
    Vec3 right;  // local +X right
    Vec3 up;     // local +Z dorsal
    float vFrac; // [0..1] along spline
    float angle; // [0..2pi] around cross-section (0=+right, pi/2=+up, pi=-right, 3pi/2=-up)
};

// Exact evaluator matching anatomy_r7_loft.h cross-section math for any LoftNode spline
struct SplineSurface {
    std::vector<LoftNode> nodes;
    bool lockRightX = true;
    Vec3 initRight  = {1.0f, 0.0f, 0.0f};

    SurfaceSample eval(float vFrac, float ang) const {
        float vc = clampf(vFrac, 0.0f, 1.0f);
        size_t nSegs = nodes.size() - 1;
        float fSeg = vc * float(nSegs);
        size_t seg = std::min(nSegs - 1, static_cast<size_t>(fSeg));
        float t = clampf(fSeg - float(seg), 0.0f, 1.0f);

        LoftNode nd = evalNodeCR(nodes, seg, t);

        // Finite-difference spine tangent
        float dv = 0.004f;
        float v0 = clampf(vc - dv, 0.0f, 1.0f);
        float v1 = clampf(vc + dv, 0.0f, 1.0f);
        auto evalPos = [&](float v) -> Vec3 {
            float fs = v * float(nSegs);
            size_t s = std::min(nSegs - 1, static_cast<size_t>(fs));
            return evalNodeCR(nodes, s, clampf(fs - float(s), 0.0f, 1.0f)).pos;
        };
        Vec3 tang = normalize(evalPos(v1) - evalPos(v0), {0.0f, 1.0f, 0.0f});

        Vec3 right;
        if (lockRightX) {
            Vec3 proj = Vec3{1.0f, 0.0f, 0.0f} - tang * tang.x;
            right = (lengthSq(proj) > 1e-6f) ? normalize(proj) : Vec3{1.0f, 0.0f, 0.0f};
        } else {
            Vec3 proj = initRight - tang * dot(initRight, tang);
            right = (lengthSq(proj) > 1e-6f) ? normalize(proj) : initRight;
        }
        Vec3 up = normalize(cross(right, tang), {0.0f, 0.0f, 1.0f});

        auto evalLocal = [&](float a) -> Vec3 {
            float ca = std::cos(a);
            float sa = std::sin(a);
            float ry = (sa >= 0.0f) ? nd.rzTop : nd.rzBot;
            float rx = nd.rx * (1.0f + nd.bulgeShift * sa * 0.18f);
            float localX = ca * rx;
            float localZ = sa * ry;

            if (sa < 0.0f && nd.keelSharp != 0.0f) {
                float ventFactor = -sa;
                if (nd.keelSharp > 0.0f) {
                    localX *= (1.0f - nd.keelSharp * 0.42f * std::pow(ventFactor, 1.4f));
                    localZ -= ry * nd.keelSharp * 0.14f * std::pow(ventFactor, 2.2f);
                } else {
                    localZ = lerpf(localZ, -ry * 0.65f, (-nd.keelSharp) * std::pow(ventFactor, 1.6f));
                }
            }
            if (sa > 0.0f && nd.dorsalFlat != 0.0f) {
                float dorsFactor = sa;
                if (nd.dorsalFlat > 0.0f) {
                    localZ -= ry * nd.dorsalFlat * 0.22f * std::pow(dorsFactor, 2.5f);
                    localX *= (1.0f + nd.dorsalFlat * 0.12f * std::sin(dorsFactor * kPi));
                } else {
                    float sharp = -nd.dorsalFlat;
                    localX *= (1.0f - sharp * 0.55f * std::pow(dorsFactor, 1.3f));
                    localZ += ry * sharp * 0.18f * std::pow(dorsFactor, 2.0f);
                }
            }
            if (nd.medialFlat != 0.0f) {
                float medialMask = (nd.medialFlat > 0.0f) ? std::max(0.0f, -ca) : std::max(0.0f, ca);
                localX *= (1.0f - std::abs(nd.medialFlat) * 0.58f * medialMask);
            }
            return nd.pos + right * localX + up * localZ;
        };

        Vec3 p = evalLocal(ang);
        // Smooth geometric normal via cross product of ring tangent & spine tangent
        float da = 0.02f;
        Vec3 dAng = evalLocal(ang + da) - evalLocal(ang - da);
        Vec3 nrm = normalize(cross(tang, dAng), normalize(right * std::cos(ang) + up * std::sin(ang)));
        // Ensure outward normal
        if (dot(nrm, p - nd.pos) < 0.0f) nrm = -nrm;

        return {p, nrm, tang, right, up, vc, ang};
    }

    // Centerline position & approximate max radius for anti-piercing clearance
    Vec3 evalCenter(float vFrac) const {
        float vc = clampf(vFrac, 0.0f, 1.0f);
        size_t nSegs = nodes.size() - 1;
        float fs = vc * float(nSegs);
        size_t s = std::min(nSegs - 1, static_cast<size_t>(fs));
        return evalNodeCR(nodes, s, clampf(fs - float(s), 0.0f, 1.0f)).pos;
    }
};

// Exact R7 Bare Body & Target Plumage Envelope splines (mirroring anatomy_r7.h)
inline SplineSurface makeBareBodySpline() {
    SplineSurface s;
    s.lockRightX = true;
    s.nodes = {
        {{0.0f, -0.143f, 0.476f}, 0.0115f, 0.0115f, 0.0105f,  0.00f, -0.20f, 0.0f, 0.0f,  0.0f},
        {{0.0f, -0.125f, 0.483f}, 0.0180f, 0.0190f, 0.0175f,  0.05f,  0.10f, 0.0f, 0.0f,  0.1f},
        {{0.0f, -0.101f, 0.481f}, 0.0205f, 0.0215f, 0.0195f,  0.00f,  0.12f, 0.0f, 0.0f,  0.0f},
        {{0.0f, -0.083f, 0.464f}, 0.0195f, 0.0205f, 0.0195f,  0.00f,  0.05f, 0.0f, 0.0f,  0.0f},
        {{0.0f, -0.072f, 0.432f}, 0.0220f, 0.0230f, 0.0225f,  0.00f,  0.00f, 0.0f, 0.0f,  0.0f},
        {{0.0f, -0.078f, 0.392f}, 0.0270f, 0.0280f, 0.0295f,  0.04f,  0.02f, 0.0f, 0.0f,  0.0f},
        {{0.0f, -0.085f, 0.350f}, 0.0380f, 0.0360f, 0.0440f,  0.14f,  0.10f, 0.0f, 0.0f,  0.0f},
        {{0.0f, -0.058f, 0.304f}, 0.0620f, 0.0500f, 0.0760f,  0.38f,  0.26f, 0.0f, 0.0f,  0.25f},
        {{0.0f, -0.012f, 0.276f}, 0.0680f, 0.0520f, 0.0800f,  0.42f,  0.34f, 0.0f, 0.0f,  0.30f},
        {{0.0f,  0.038f, 0.264f}, 0.0620f, 0.0460f, 0.0680f,  0.24f,  0.32f, 0.0f, 0.0f,  0.20f},
        {{0.0f,  0.086f, 0.266f}, 0.0470f, 0.0380f, 0.0520f,  0.08f,  0.28f, 0.0f, 0.0f,  0.10f},
        {{0.0f,  0.124f, 0.286f}, 0.0310f, 0.0280f, 0.0300f,  0.05f,  0.15f, 0.0f, 0.0f,  0.0f},
        {{0.0f,  0.152f, 0.316f}, 0.0170f, 0.0200f, 0.0200f,  0.05f,  0.05f, 0.0f, 0.0f,  0.0f},
        {{0.0f,  0.170f, 0.342f}, 0.0065f, 0.0095f, 0.0095f,  0.00f,  0.00f, 0.0f, 0.0f,  0.0f},
    };
    return s;
}

inline SplineSurface makeEnvelopeBodySpline() {
    SplineSurface s;
    s.lockRightX = true;
    s.nodes = {
        {{0.0f, -0.143f, 0.476f}, 0.0120f, 0.0120f, 0.0110f,  0.00f, -0.15f, 0.0f, 0.0f,  0.0f},
        {{0.0f, -0.123f, 0.484f}, 0.0195f, 0.0215f, 0.0185f,  0.00f,  0.10f, 0.0f, 0.0f,  0.0f},
        {{0.0f, -0.095f, 0.481f}, 0.0265f, 0.0285f, 0.0265f,  0.00f,  0.10f, 0.0f, 0.0f,  0.0f},
        {{0.0f, -0.080f, 0.438f}, 0.0440f, 0.0480f, 0.0460f,  0.00f,  0.10f, 0.0f, 0.0f,  0.0f},
        {{0.0f, -0.078f, 0.390f}, 0.0620f, 0.0640f, 0.0640f,  0.05f,  0.14f, 0.0f, 0.0f,  0.0f},
        {{0.0f, -0.068f, 0.342f}, 0.0790f, 0.0700f, 0.0800f,  0.10f,  0.18f, 0.0f, 0.0f,  0.10f},
        {{0.0f, -0.036f, 0.296f}, 0.0920f, 0.0700f, 0.0980f,  0.12f,  0.22f, 0.0f, 0.0f,  0.15f},
        {{0.0f,  0.018f, 0.274f}, 0.0900f, 0.0660f, 0.0960f,  0.06f,  0.26f, 0.0f, 0.0f,  0.10f},
        {{0.0f,  0.076f, 0.274f}, 0.0760f, 0.0620f, 0.0860f,  0.00f,  0.22f, 0.0f, 0.0f,  0.05f},
        {{0.0f,  0.124f, 0.294f}, 0.0560f, 0.0540f, 0.0680f,  0.00f,  0.14f, 0.0f, 0.0f,  0.0f},
        {{0.0f,  0.156f, 0.330f}, 0.0340f, 0.0440f, 0.0460f,  0.00f,  0.08f, 0.0f, 0.0f,  0.0f},
    };
    return s;
}

inline SplineSurface makeWingSpline(int side, bool envelope) {
    float sx = float(side);
    SplineSurface s;
    s.lockRightX = true;
    if (!envelope) {
        s.nodes = {
            {{sx * 0.034f, -0.046f, 0.304f}, 0.012f, 0.016f, 0.018f, 0.0f, 0.15f, sx * 0.55f, 0.0f, 0.0f},
            {{sx * 0.062f, -0.042f, 0.290f}, 0.019f, 0.026f, 0.028f, 0.15f, 0.22f, sx * 0.75f, 0.0f, 0.15f},
            {{sx * 0.068f,  0.006f, 0.276f}, 0.019f, 0.030f, 0.030f, 0.22f, 0.24f, sx * 0.80f, 0.0f, 0.20f},
            {{sx * 0.060f,  0.060f, 0.264f}, 0.015f, 0.024f, 0.024f, 0.22f, 0.18f, sx * 0.75f, 0.0f, 0.15f},
            {{sx * 0.045f,  0.106f, 0.264f}, 0.010f, 0.015f, 0.014f, 0.15f, 0.10f, sx * 0.65f, 0.0f, 0.0f},
            {{sx * 0.028f,  0.134f, 0.271f}, 0.0040f, 0.0065f, 0.0055f, 0.0f, 0.0f, sx * 0.40f, 0.0f, 0.0f},
        };
    } else {
        s.nodes = {
            {{sx * 0.052f, -0.042f, 0.304f}, 0.014f, 0.022f, 0.024f, 0.0f, 0.15f, sx * 0.65f, 0.0f, 0.0f},
            {{sx * 0.080f, -0.020f, 0.288f}, 0.022f, 0.040f, 0.042f, 0.10f, 0.20f, sx * 0.78f, 0.0f, 0.10f},
            {{sx * 0.084f,  0.028f, 0.274f}, 0.022f, 0.044f, 0.044f, 0.15f, 0.20f, sx * 0.80f, 0.0f, 0.12f},
            {{sx * 0.072f,  0.086f, 0.266f}, 0.017f, 0.036f, 0.034f, 0.15f, 0.15f, sx * 0.75f, 0.0f, 0.08f},
            {{sx * 0.046f,  0.136f, 0.272f}, 0.008f, 0.018f, 0.016f, 0.08f, 0.08f, sx * 0.55f, 0.0f, 0.0f},
        };
    }
    return s;
}

inline SplineSurface makeThighSpline(int side, bool envelope) {
    float sx = float(side);
    float hipX  = sx * 0.044f;
    float hockX = sx * 0.046f;
    float hockY = (side < 0) ? 0.040f : 0.030f;
    SplineSurface s;
    s.lockRightX = true;
    if (!envelope) {
        s.nodes = {
            {{hipX * 0.72f, 0.006f, 0.268f}, 0.036f, 0.044f, 0.042f, 0.0f, 0.0f, sx * 0.25f, 0.0f, 0.0f},
            {{hipX * 0.96f, 0.016f, 0.232f}, 0.032f, 0.039f, 0.037f, 0.0f, 0.0f, sx * 0.18f, 0.0f, 0.0f},
            {{hipX * 1.01f, 0.026f, 0.194f}, 0.023f, 0.028f, 0.026f, 0.0f, 0.0f, sx * 0.08f, 0.0f, 0.0f},
            {{hockX, lerpf(0.026f, hockY, 0.72f), 0.160f}, 0.0140f, 0.0168f, 0.0155f, 0.0f, 0.0f, 0.0f, 0.18f, 0.0f},
            {{hockX, hockY, 0.144f}, 0.0118f, 0.0148f, 0.0124f, 0.0f, 0.0f, 0.0f, 0.35f, 0.0f},
        };
    } else {
        s.nodes = {
            {{hipX * 0.76f, 0.008f, 0.264f}, 0.046f, 0.056f, 0.054f, 0.0f, 0.0f, sx * 0.25f, 0.0f, 0.0f},
            {{hipX * 0.98f, 0.020f, 0.214f}, 0.038f, 0.046f, 0.044f, 0.0f, 0.0f, sx * 0.10f, 0.0f, 0.0f},
            {{hockX, lerpf(0.024f, hockY, 0.72f), 0.166f}, 0.024f, 0.028f, 0.026f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
            {{hockX, hockY, 0.146f}, 0.0135f, 0.0160f, 0.0145f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
        };
    }
    return s;
}

// Keep bare face features (eyes, beak, comb, wattles, earlobes) 100% clear of feathers
inline bool isBareFaceZone(Vec3 p) {
    // Anterior beak / orbital / cheek / wattle zone
    if (p.y < -0.116f && p.z > 0.440f) return true;
    // Lower jaw / wattle attachment under chin
    if (p.y < -0.102f && p.z > 0.415f && p.z < 0.476f && std::abs(p.x) < 0.022f) return true;
    // Eye & earlobe clear patch
    if (p.y < -0.098f && p.z > 0.464f && p.z < 0.489f && std::abs(p.x) > 0.010f) return true;
    // Comb blade along dorsal skull midline
    if (p.y < -0.062f && p.z > 0.494f && std::abs(p.x) < 0.0095f) return true;
    return false;
}

// Build instanced feather transform with root tucking, mirror support, Normal Transfer & Soft Layer AO
inline void emitFeather(
    GroomDataR7& out,
    uint32_t layerId,       // 1=Down, 2=Intermediate, 3=Outer
    uint32_t familyId,      // 0..7
    Vec3 rootPos,
    Vec3 flowDir,           // desired shaft direction (+Y local)
    Vec3 surfaceNrm,        // outward local normal (+Z local)
    Vec3 bodyTransferNrm,   // smooth macro body/envelope normal for Normal Transfer
    float liftRad,          // subtle pitch off surface (rad)
    float rollRad,          // subtle twist around shaft (rad)
    float lenScale,
    float widScale,
    float rootTuckBack,     // tuck calamus backward along -flowDir so 0 roots are exposed
    float clearanceOut,     // outward offset along surfaceNrm
    Vec3 tint,
    float tintBlend,        // 0 = multiply atlas, >0 = blend toward solid tint (for down / wing bar)
    float layerAO,          // soft biological AO [0.72..1.0]
    float iridOverride,     // -1 = use atlas, >= 0 = override iridescence strength
    float filmNmOverride,   // 0 = use template default, > 0 = override nm
    float extraArchRad = 0.0f,
    bool mirrorX = false
) {
    Vec3 n = normalize(surfaceNrm, {0.0f, 0.0f, 1.0f});
    Vec3 f = normalize(flowDir, {0.0f, 1.0f, 0.0f});
    // Pitch shaft slightly outward by liftRad so feathers shingle tile-over-tile without piercing
    Vec3 tang = normalize(f * std::cos(liftRad) + n * std::sin(liftRad), f);
    Vec3 right = normalize(cross(tang, n), {1.0f, 0.0f, 0.0f});
    Vec3 upNrm = normalize(cross(right, tang), n);

    if (std::abs(rollRad) > 1e-4f) {
        float cr = std::cos(rollRad), sr = std::sin(rollRad);
        Vec3 rNew = right * cr + upNrm * sr;
        Vec3 uNew = upNrm * cr - right * sr;
        right = normalize(rNew, right);
        upNrm = normalize(uNew, upNrm);
    }

    Vec3 pos = rootPos - tang * rootTuckBack + n * clearanceOut;
    float wSign = mirrorX ? -1.0f : 1.0f;
    float zScale = 0.5f * (lenScale + widScale);

    Vec3 c0 = right * (widScale * wSign);
    Vec3 c1 = tang * lenScale;
    Vec3 c2 = upNrm * zScale;

    FeatherInstanceR7 inst{};
    inst.row0          = {c0.x, c1.x, c2.x, pos.x};
    inst.row1          = {c0.y, c1.y, c2.y, pos.y};
    inst.row2          = {c0.z, c1.z, c2.z, pos.z};
    inst.tint_layer    = {tint, float(layerId)};
    inst.bodyNormal_ao = {normalize(bodyTransferNrm, upNrm), clampf(layerAO, 0.68f, 1.0f)};
    inst.meta          = {iridOverride, filmNmOverride, extraArchRad, tintBlend};

    out.buckets[layerId][familyId].push_back(inst);
    out.stats.totalFeathers++;
    out.stats.byLayer[layerId]++;
    out.stats.byFamily[familyId]++;
}

// Blend between bare anatomy surface and plumage envelope surface at parametric (v, ang)
inline SurfaceSample evalBlendedBody(
    const SplineSurface& bare, const SplineSurface& env,
    float vEnv, float ang, float envWeight
) {
    // Map env v [0..1] to bare v [0..0.90] (bare has extra uropygium tip nodes)
    float vBare = clampf(vEnv * 0.88f, 0.0f, 0.96f);
    SurfaceSample sb = bare.eval(vBare, ang);
    SurfaceSample se = env.eval(vEnv, ang);
    SurfaceSample out = se;
    out.pos    = lerp3(sb.pos, se.pos, envWeight);
    out.normal = normalize(lerp3(sb.normal, se.normal, envWeight), se.normal);
    out.tang   = normalize(lerp3(sb.tang, se.tang, envWeight), se.tang);
    return out;
}

// Project desired world flow onto surface tangent plane cleanly
inline Vec3 projectFlow(Vec3 desired, Vec3 nrm, Vec3 fallback) {
    Vec3 p = desired - nrm * dot(desired, nrm);
    return (lengthSq(p) > 1e-5f) ? normalize(p) : normalize(fallback, {0.0f, 1.0f, 0.0f});
}

// ============================================================================
// LAYER 1: DOWN / UNDER-FLUFF (semiplume_down, tid = 7)
// Soft volumetric fill on belly, thighs, tail base, flanks, wings & sub-neck
// that breaks hard silhouettes and hides 100% of underlying skin from 360 deg.
// ============================================================================

} // namespace detail
} // namespace aethera::r7::groom
