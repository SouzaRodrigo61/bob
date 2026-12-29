#pragma once
// Aethera Bio-Surface R7 — Onda 3 Integrated Core Meshes & Layer 2 Bridges (<= 180 LOC). License: MIT.

#include "../worker_a/anatomy_r7.h"
#include "../worker_b/feather_templates_r7.h"
#include "../worker_c/groom_r7_core.h"
#include "../worker_c/groom_r7_underlayers.h"
#include "../worker_e/head_extremities_r7.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace aethera::r7::integrated {

using aethera::r7::MeshR7;
using aethera::r7::Vec3;
using aethera::r7::Vec4;
using aethera::r7::VertexR7;
using aethera::r7::kPi;
using aethera::r7::kTwoPi;
using aethera::r7::groom::GroomDataR7;
using aethera::r7::groom::FeatherInstanceR7;
using aethera::r7::groom::detail::RngR7;
using aethera::r7::groom::detail::SplineSurface;
using aethera::r7::groom::detail::SurfaceSample;
using aethera::r7::groom::detail::makeBareBodySpline;
using aethera::r7::groom::detail::makeEnvelopeBodySpline;
using aethera::r7::groom::detail::makeWingSpline;
using aethera::r7::groom::detail::makeThighSpline;
using aethera::r7::groom::detail::evalBlendedBody;
using aethera::r7::groom::detail::projectFlow;
using aethera::r7::groom::detail::isBareFaceZone;
using aethera::r7::groom::detail::emitFeather;
using aethera::r7::detail::clampf;
using aethera::r7::detail::lerpf;
using aethera::r7::detail::lerp3;
using aethera::r7::detail::normalize;
using aethera::r7::detail::smoothstep;

struct IntegratedSceneR7 {
    MeshR7 opaqueMesh;   // Dermal torso + Worker E head/comb/wattles/beak/iris/legs/feet
    MeshR7 corneaMesh;   // Worker E transparent convex cornea domes
    MeshR7 groundMesh;   // Large natural/studio ground disc (Z = 0)
    GroomDataR7 groom;   // Soft gravity-draped 3-layer plumage
};

inline void appendDermalCoreOnly(MeshR7& dst) {
    MeshR7 bare = aethera::r7::build_rooster_bare_anatomy_r7();
    std::vector<int32_t> remap(bare.vertices.size(), -1);
    for (size_t i = 0; i + 2 < bare.indices.size(); i += 3) {
        uint32_t idx[3] = {bare.indices[i], bare.indices[i + 1], bare.indices[i + 2]};
        bool keep = true;
        for (int k = 0; k < 3; ++k) {
            const auto& v = bare.vertices[idx[k]];
            if (int(v.tangent_mat.w + 0.5f) != 0) { keep = false; break; }
            if (v.pos_u.y < -0.106f && v.pos_u.z > 0.448f) { keep = false; break; }
        }
        if (!keep) continue;
        for (int k = 0; k < 3; ++k) {
            if (remap[idx[k]] < 0) {
                remap[idx[k]] = int32_t(dst.vertices.size());
                VertexR7 nv = bare.vertices[idx[k]];
                nv.tangent_mat.w = 0.0f;
                nv.color_extra = {0.018f, 0.016f, 0.016f, 0.0f};
                nv.meta = {0.0f, 1.0f, 0.0f, 0.0f};
                dst.vertices.push_back(nv);
            }
            dst.indices.push_back(uint32_t(remap[idx[k]]));
        }
    }
}

inline MeshR7 buildGroundDiscR7() {
    MeshR7 m;
    const int rings = 32, segs = 64;
    const float maxR = 8.5f;
    m.vertices.push_back({{0, 0, 0, 0}, {0, 0, 1, 0}, {1, 0, 0, 8.0f}, {0.5f, 0.5f, 0.5f, 0.0f}, {0, 1, 0, 0}});
    for (int r = 1; r <= rings; ++r) {
        float t = float(r) / float(rings), rad = maxR * t * t;
        for (int s = 0; s < segs; ++s) {
            float a = (float(s) / float(segs)) * kTwoPi;
            float x = std::cos(a) * rad, y = std::sin(a) * rad;
            m.vertices.push_back({{x, y, 0.0f, x}, {0, 0, 1, y}, {1, 0, 0, 8.0f}, {0.5f, 0.5f, 0.5f, 0.0f}, {0, 1, 0, 0}});
        }
    }
    for (int s = 0; s < segs; ++s) {
        m.indices.push_back(0); m.indices.push_back(uint32_t(1 + s)); m.indices.push_back(uint32_t(1 + (s + 1) % segs));
    }
    for (int r = 1; r < rings; ++r) {
        uint32_t row0 = uint32_t(1 + (r - 1) * segs), row1 = uint32_t(1 + r * segs);
        for (int s = 0; s < segs; ++s) {
            uint32_t s1 = uint32_t((s + 1) % segs);
            m.indices.push_back(row0 + s); m.indices.push_back(row1 + s); m.indices.push_back(row1 + s1);
            m.indices.push_back(row0 + s); m.indices.push_back(row1 + s1); m.indices.push_back(row0 + s1);
        }
    }
    return m;
}

inline void populateSoftLayer2(
    GroomDataR7& out, const SplineSurface& bareBody, const SplineSurface& envBody, RngR7& rng
) {
    constexpr uint32_t L2 = 2, BREAST = 0, HACKLE = 1, COVERT = 3;
    for (int r = 0; r < 16; ++r) {
        float vr = lerpf(0.11f, 0.45f, float(r) / 15.0f);
        int count = (vr < 0.20f) ? 22 : 30;
        for (int j = 0; j < count; ++j) {
            float ang = ((float(j) + ((r & 1) ? 0.5f : 0.0f) + rng.range(-0.14f, 0.14f)) / float(count)) * kTwoPi;
            SurfaceSample s = evalBlendedBody(bareBody, envBody, vr, ang, 0.78f);
            if (isBareFaceZone(s.pos) || (vr > 0.36f && std::sin(ang) < -0.14f)) continue;
            Vec3 flow = projectFlow({0.0f, 0.30f, -0.95f}, s.normal, s.tang);
            float t = smoothstep(0.10f, 0.42f, vr);
            Vec3 tint = lerp3({0.95f, 0.34f, 0.08f}, {1.10f, 0.62f, 0.18f}, t);
            emitFeather(
                out, L2, HACKLE, s.pos, flow, s.normal, s.normal,
                lerpf(0.05f, 0.08f, t), rng.range(-0.05f, 0.05f),
                lerpf(0.32f, 0.88f, t) * rng.range(0.94f, 1.06f),
                lerpf(0.62f, 1.18f, t) * rng.range(0.94f, 1.06f),
                0.008f * lerpf(0.4f, 1.0f, t), -0.0055f * lerpf(0.5f, 1.0f, t),
                tint, 0.0f, 0.88f, -1.0f, 0.0f, +0.04f
            );
        }
    }
    for (int r = 0; r < 24; ++r) {
        float vr = lerpf(0.42f, 0.92f, float(r) / 23.0f);
        for (int j = 0; j < 34; ++j) {
            float ang = ((float(j) + ((r & 1) ? 0.5f : 0.0f) + rng.range(-0.12f, 0.12f)) / 34.0f) * kTwoPi;
            SurfaceSample s = evalBlendedBody(bareBody, envBody, vr, ang, 0.82f);
            float sa = std::sin(ang);
            bool isDorsal = (sa > 0.22f), isCollar = (vr < 0.54f && sa < 0.25f);
            Vec3 rawFlow = isDorsal ? Vec3{0.0f, 0.92f, -0.38f}
                         : (vr < 0.60f) ? Vec3{0.0f, 0.50f, -0.86f} : Vec3{0.0f, 0.86f, -0.50f};
            Vec3 flow = projectFlow(rawFlow, s.normal, s.tang);
            Vec3 tint = isDorsal ? Vec3{0.78f, 0.28f, 0.10f}
                      : isCollar ? Vec3{0.68f, 0.44f, 0.26f} : Vec3{0.28f, 0.30f, 0.34f};
            emitFeather(
                out, L2, isDorsal ? COVERT : BREAST, s.pos, flow, s.normal, s.normal,
                0.07f, rng.range(-0.05f, 0.05f),
                rng.range(0.96f, 1.16f), rng.range(1.16f, 1.38f),
                0.010f, -0.0055f, tint, 0.0f, 0.88f, 0.10f, 495.0f, +0.03f
            );
        }
    }
}

} // namespace aethera::r7::integrated
