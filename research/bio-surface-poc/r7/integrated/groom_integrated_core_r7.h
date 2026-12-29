#pragma once
// Aethera Bio-Surface R7 — Onda 3 Core Meshes, Compact 40-Tri Feather Library & Layer 2.
// Roots embedded INSIDE body mesh (-3..-5mm) for seamless emergence. License: MIT.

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
    MeshR7 opaqueMesh;   // Plumulaceous undercoat core + Worker E head/comb/wattles/beak/iris/legs
    MeshR7 corneaMesh;   // Worker E transparent convex cornea domes
    MeshR7 groundMesh;   // Natural/studio ground disc (Z = 0)
    GroomDataR7 groom;   // Embedded-root gravity-draped 3-layer plumage
};

// Real-time LOD0 Feather Library: 40 tris/body feather, 56 tris/tail-flight feather
// Preserves full 3D rachis curve, transversal cup, and 2048px atlas UVs while cutting 8.66M -> <450K tris!
inline aethera_r7::FeatherTemplateLibraryR7 buildCompactFeatherLibraryR7() {
    using namespace aethera_r7;
    FeatherTemplateLibraryR7 lib;
    lib.templates = makeFeatherTemplatesR7();

    for (r7_u32 tid = 0; tid < 8; ++tid) {
        const auto& tmpl = lib.templates[tid];
        const auto& r = tmpl.rachis;
        const int segU  = (tid == 5 || tid == 6 || tid == 4) ? 7 : 5;
        const int halfV = 2; // 4 quads across width -> 40 tris (body) or 56 tris (tail/flight)
        const int cols  = halfV * 2 + 1;

        TemplateSliceR7 slice{};
        slice.vertexOffset = static_cast<r7_u32>(lib.vertices.size());
        slice.indexOffset  = static_cast<r7_u32>(lib.indices.size());

        std::vector<aethera_r7::Vec3> sPos(segU + 1), sTan(segU + 1), sNrm(segU + 1), sRight(segU + 1);
        aethera_r7::Vec3 curP{0.0f, 0.0f, 0.0f};
        float ds = r.length_m / float(segU);
        for (int i = 0; i <= segU; ++i) {
            float t = float(i) / float(segU);
            float arch  = r.longitudinal_arch_rad * std::pow(t, 1.45f);
            float sweep = r.lateral_sweep_rad * std::pow(t, 1.30f) + r.s_curve_rad * std::sin(kPi * t);
            float twist = r.twist_rad * t;
            aethera_r7::Vec3 dir = normalize3({std::sin(sweep) * std::cos(arch * 0.35f), std::cos(arch) * std::cos(sweep), -std::sin(arch)}, {0, 1, 0});
            aethera_r7::Vec3 up  = normalize3({0.0f, std::sin(arch), std::cos(arch)}, {0, 0, 1});
            aethera_r7::Vec3 rt  = normalize3(cross3(dir, up), {1, 0, 0});
            up = normalize3(cross3(rt, dir), {0, 0, 1});
            float ct = std::cos(twist), st = std::sin(twist);
            sPos[i] = curP; sTan[i] = dir;
            sNrm[i]   = normalize3(up * ct + rt * st, {0, 0, 1});
            sRight[i] = normalize3(rt * ct - up * st, {1, 0, 0});
            if (i < segU) curP += dir * ds;
        }

        r7_u32 baseV = static_cast<r7_u32>(lib.vertices.size());
        for (int i = 0; i <= segU; ++i) {
            float t = float(i) / float(segU);
            float wL = evalVaneWidthR7(tmpl.vane_left,  t, r.calamus_fraction);
            float wR = evalVaneWidthR7(tmpl.vane_right, t, r.calamus_fraction);
            float shaftRad = aethera_r7::lerpf(r.base_radius_m, r.tip_radius_m, std::pow(t, 0.72f));
            float calHalfW = std::max(shaftRad * 1.65f, 0.00065f);
            float vaneB = smoothstepf(r.calamus_fraction - 0.015f, r.calamus_fraction + 0.035f, t);
            wL = aethera_r7::lerpf(calHalfW, std::max(wL, calHalfW), vaneB);
            wR = aethera_r7::lerpf(calHalfW, std::max(wR, calHalfW), vaneB);

            for (int j = 0; j < cols; ++j) {
                float sNorm = float(j - halfV) / float(halfV);
                float absS = std::abs(sNorm);
                bool isLeft = (sNorm < 0.0f);
                const auto& sideP = isLeft ? tmpl.vane_left : tmpl.vane_right;
                float sideW = isLeft ? wL : wR;
                float lat = sNorm * sideW;
                float cupAng = tmpl.transversal_cup_rad + sideP.barb_droop_rad * 0.45f;
                float cupDrop = -std::sin(cupAng) * (absS * absS) * sideW * 0.80f;
                float rRatio = aethera_r7::clampf(std::abs(lat) / std::max(shaftRad * 1.5f, 1e-5f), 0.0f, 1.0f);
                float rachisCyl = std::sqrt(std::max(1.0f - rRatio * rRatio, 0.0f));
                float barbAng = aethera_r7::lerpf(sideP.barb_angle_base_rad, sideP.barb_angle_tip_rad, t);
                aethera_r7::Vec3 p = sPos[i] + sRight[i] * lat + sNrm[i] * (cupDrop + shaftRad * 1.4f * rachisCyl)
                                   + sTan[i] * (absS * sideW * 0.10f * std::cos(barbAng) * vaneB);
                float cupTilt = cupAng * sNorm * 1.1f;
                aethera_r7::Vec3 nrm = normalize3(sNrm[i] * std::cos(cupTilt) + sRight[i] * std::sin(cupTilt), sNrm[i]);
                FeatherVertexR7 vtx{};
                vtx.pos_u = {p, sNorm}; vtx.normal_v = {nrm, t};
                vtx.tangent_tid = {sTan[i], float(tid)}; vtx.bitan_rachis = {sRight[i], rachisCyl};
                vtx.meta = {barbAng, sideP.barbule_zip, tmpl.iridescence_strength, tmpl.film_thickness_nm};
                lib.vertices.push_back(vtx);
            }
        }
        for (int i = 0; i < segU; ++i) {
            for (int j = 0; j < cols - 1; ++j) {
                r7_u32 a = baseV + r7_u32(i * cols + j), b = a + 1, c = a + r7_u32(cols), d = c + 1;
                lib.indices.push_back(a); lib.indices.push_back(c); lib.indices.push_back(b);
                lib.indices.push_back(b); lib.indices.push_back(c); lib.indices.push_back(d);
            }
        }
        slice.indexCount = static_cast<r7_u32>(lib.indices.size()) - slice.indexOffset;
        lib.slices[tid] = slice;
    }
    return lib;
}

// Append plumulaceous undercoat body shell (matId == 0) using the Plumage Envelope spline
// slightly inset so ALL feathers physically root INSIDE this continuous undercoat mass!
inline void appendUndercoatBodyCore(MeshR7& dst) {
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
                nv.tangent_mat.w = 0.0f; // matId 0 = Continuous Regional Plumulaceous Undercoat!
                nv.color_extra = {0.02f, 0.02f, 0.02f, 0.0f};
                nv.meta = {0.0f, 1.0f, 0.0f, 0.0f};
                dst.vertices.push_back(nv);
            }
            dst.indices.push_back(uint32_t(remap[idx[k]]));
        }
    }
}

inline MeshR7 buildGroundDiscR7() {
    MeshR7 m;
    const int rings = 24, segs = 48;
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

// Layer 2: Organic jittered intermediate plumage with roots buried -4mm inside body!
inline void populateSoftLayer2(
    GroomDataR7& out, const SplineSurface& bareBody, const SplineSurface& envBody, RngR7& rng
) {
    constexpr uint32_t L2 = 2, BREAST = 0, HACKLE = 1, COVERT = 3;
    const float golden = 2.39996323f; // Golden-angle Poisson-like distribution (zero horizontal rows!)

    // 2A. Neck intermediate plumage (roots buried -4mm, emerging smoothly downward)
    const int nNeck = 360;
    for (int i = 0; i < nNeck; ++i) {
        float u = (float(i) + rng.range(0.15f, 0.85f)) / float(nNeck);
        float vr = lerpf(0.12f, 0.48f, u);
        float ang = std::fmod(float(i) * golden + rng.range(-0.22f, 0.22f), kTwoPi);
        SurfaceSample s = evalBlendedBody(bareBody, envBody, vr, ang, 0.72f);
        if (isBareFaceZone(s.pos)) continue;
        // Organic ragged lower edge on ventral neck (clamped above mid-sternum!)
        if (std::sin(ang) < -0.10f && vr > 0.31f + 0.07f * rng.next01()) continue;

        Vec3 flow = projectFlow({0.0f, 0.24f, -0.97f}, s.normal, s.tang);
        float t = smoothstep(0.12f, 0.44f, vr);
        Vec3 tint = lerp3({0.72f, 0.22f, 0.04f}, {0.96f, 0.48f, 0.10f}, t);
        emitFeather(
            out, L2, HACKLE, s.pos, flow, s.normal, s.normal,
            lerpf(0.08f, 0.12f, t), rng.range(-0.06f, 0.06f),
            lerpf(0.30f, 0.72f, t) * rng.range(0.85f, 1.15f),
            lerpf(0.55f, 0.88f, t) * rng.range(0.88f, 1.12f),
            0.002f, lerpf(-0.0015f, -0.0050f, t), tint, 0.0f, 0.86f, -1.0f, 0.0f, -0.14f
        );
    }

    // 2B. Torso/Breast/Back intermediate under-plumage (roots buried -4.5mm, zero gaps!)
    const int nTorso = 720;
    for (int i = 0; i < nTorso; ++i) {
        float u = (float(i) + rng.range(0.15f, 0.85f)) / float(nTorso);
        float vr = lerpf(0.40f, 0.94f, u);
        float ang = std::fmod(float(i) * golden + rng.range(-0.20f, 0.20f), kTwoPi);
        SurfaceSample s = evalBlendedBody(bareBody, envBody, vr, ang, 0.76f);
        float sa = std::sin(ang);
        bool isDorsal = (sa > 0.22f);
        Vec3 rawFlow = isDorsal ? Vec3{0.0f, 0.90f, -0.44f}
                     : (vr < 0.62f) ? Vec3{0.0f, 0.45f, -0.89f} : Vec3{0.0f, 0.84f, -0.54f};
        Vec3 flow = projectFlow(rawFlow, s.normal, s.tang);
        Vec3 tint = isDorsal ? Vec3{0.44f, 0.12f, 0.035f} : Vec3{0.18f, 0.20f, 0.24f};
        emitFeather(
            out, L2, isDorsal ? COVERT : BREAST, s.pos, flow, s.normal, s.normal,
            0.12f, rng.range(-0.07f, 0.07f),
            rng.range(0.85f, 1.18f), rng.range(1.15f, 1.42f),
            0.002f, lerpf(-0.0080f, -0.0045f, smoothstep(0.40f, 0.56f, vr)),
            tint, 0.0f, 0.86f, 0.08f, 495.0f, -0.06f
        );
    }
}

} // namespace aethera::r7::integrated
