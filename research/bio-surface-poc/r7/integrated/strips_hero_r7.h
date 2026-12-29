#pragma once
// ============================================================================
// Aethera Bio-Surface R7 — AAA Layer 2 (Multi-Feather Strips) + Layer 3 (Hero Feathers)
// Replaces 6,000 loose single cards with:
//   - Layer 2: ~340 curved Multi-Feather Strip Cards (16 tris each = ~5.4K tris!)
//              ONLY where silhouette breaks & organic cascades happen (neck cape,
//              burnt-copper saddle, wing coverts/bar, thigh/belly fluff, crown/nape).
//   - Layer 3: 40 Hero Individual Curved Feathers (~1.7K tris!):
//              24 broad overlapping compact high-arched tail ribbons + 16 wing remiges.
// Grand Total (L1 + L2 + L3): ~35K-45K tris (target 25K-65K tris, <= 2.5ms M4 Pro!).
// License: MIT.
// ============================================================================

#include "head_legs_aaa_r7.h"

#include <array>

namespace aethera::r7::integrated {

using aethera::r7::groom::FeatherInstanceR7;
using aethera::r7::groom::detail::RngR7;
using aethera::r7::groom::detail::SplineSurface;
using aethera::r7::groom::detail::SurfaceSample;
using aethera::r7::groom::detail::makeEnvelopeBodySpline;
using aethera::r7::groom::detail::makeWingSpline;
using aethera::r7::groom::detail::makeThighSpline;
using aethera::r7::groom::detail::projectFlow;
using aethera::r7::groom::detail::isBareFaceZone;

struct alignas(16) StripVertexR7 {
    Vec4 pos_u;        // xyz local pos, w = u [-1..1]
    Vec4 normal_v;     // xyz local normal, w = v [0..1]
    Vec4 tangent_tid;  // xyz local shaft tangent, w = tileId [0..7]
    Vec4 bitan_rachis; // xyz local right axis, w = rachis/curve weight
    Vec4 meta;         // x = barbAng, y = zip, z = iridBase, w = filmNm
};

struct StripSliceR7 {
    uint32_t indexOffset = 0, indexCount = 0;
};

struct StripLibraryR7 {
    std::vector<StripVertexR7> vertices;
    std::vector<uint32_t> indices;
    std::array<StripSliceR7, 8> slices{};
};

struct IntegratedSceneR7 {
    MeshR7 opaqueMesh;   // Layer 1: Feathered Body + Head/Comb/Wattles/Earlobe/Eye/Beak/Angled Legs
    MeshR7 corneaMesh;   // Layer 1: Transparent Convex Cornea Domes
    MeshR7 groundMesh;   // Ground Disc (Z = 0)
    StripLibraryR7 stripLib;
    std::array<std::vector<FeatherInstanceR7>, 8> stripBuckets; // Indexed by tileId [0..7]
    uint32_t stripCount = 0, heroCount = 0;
};

// Build curved Multi-Feather Strip meshes (tiles 0..5: 16 tris each) & Hero Feathers (tiles 6..7: 48/32 tris)
inline StripLibraryR7 buildStripAndHeroLibraryR7() {
    StripLibraryR7 lib;
    for (int tid = 0; tid < 8; ++tid) {
        bool isHeroTail = (tid == 6);
        bool isHeroWing = (tid == 7);
        int segU = isHeroTail ? 8 : (isHeroWing ? 6 : 4); // along length v [0..1]
        int segW = (tid >= 6) ? 3 : 2;                    // across width u [-1..1] -> 16 tris/strip, 48 tris/hero tail!
        float lenM = isHeroTail ? 0.25f : (isHeroWing ? 0.16f : 0.085f);
        float halfW = isHeroTail ? 0.036f : (isHeroWing ? 0.020f : 0.042f);
        float cupRad = (tid >= 6) ? 0.24f : 0.28f;        // wraps gently around body curvature!
        float archRad = isHeroTail ? 0.42f : (isHeroWing ? 0.18f : 0.10f);

        StripSliceR7 sl{};
        sl.indexOffset = uint32_t(lib.indices.size());
        uint32_t baseV = uint32_t(lib.vertices.size());
        int cols = segW + 1;

        for (int i = 0; i <= segU; ++i) {
            float v = float(i) / float(segU);
            float th = archRad * v * v;
            Vec3 cP = {0.0f, lenM * v * std::cos(th * 0.5f), -lenM * v * std::sin(th * 0.5f) * 0.65f};
            Vec3 tan = normalize({0.0f, std::cos(th), -std::sin(th)});
            Vec3 nrm = normalize({0.0f, std::sin(th),  std::cos(th)});
            Vec3 rt  = {1.0f, 0.0f, 0.0f};
            for (int j = 0; j <= segW; ++j) {
                float u = (float(j) / float(segW)) * 2.0f - 1.0f;
                float lat = u * halfW;
                float cup = -std::sin(cupRad) * (u * u) * halfW * 0.65f;
                Vec3 p = cP + rt * lat + nrm * cup;
                Vec3 vn = normalize(nrm * std::cos(cupRad * u) + rt * std::sin(cupRad * u));
                StripVertexR7 vx{};
                vx.pos_u        = {p.x, p.y, p.z, u};
                vx.normal_v     = {vn.x, vn.y, vn.z, v};
                vx.tangent_tid  = {tan.x, tan.y, tan.z, float(tid)};
                vx.bitan_rachis = {rt.x, rt.y, rt.z, 1.0f - std::abs(u)};
                vx.meta         = {0.42f, 0.85f, isHeroTail ? 0.78f : 0.0f, isHeroTail ? 516.0f : 500.0f};
                lib.vertices.push_back(vx);
            }
        }
        for (int i = 0; i < segU; ++i)
            for (int j = 0; j < segW; ++j) {
                uint32_t a = baseV + i * cols + j, b = a + 1, c = a + cols, d = c + 1;
                lib.indices.push_back(a); lib.indices.push_back(c); lib.indices.push_back(b);
                lib.indices.push_back(b); lib.indices.push_back(c); lib.indices.push_back(d);
            }
        sl.indexCount = uint32_t(lib.indices.size()) - sl.indexOffset;
        lib.slices[tid] = sl;
    }
    return lib;
}

inline void emitStrip(
    IntegratedSceneR7& sc, int tid, Vec3 rootPos, Vec3 flowDir, Vec3 surfNrm, Vec3 bodyNrm,
    float liftRad, float rollRad, float lenS, float widS, float clrOut,
    Vec3 tint, float layerAO, float iridOv, float filmNm, float extraArch, bool mirrorX = false
) {
    Vec3 n = normalize(surfNrm, {0, 0, 1});
    Vec3 f = normalize(flowDir, {0, 1, 0});
    Vec3 tang = normalize(f * std::cos(liftRad) + n * std::sin(liftRad), f);
    Vec3 right = normalize(aethera::r7::detail::cross(tang, n), {1, 0, 0});
    Vec3 upNrm = normalize(aethera::r7::detail::cross(right, tang), n);
    if (std::abs(rollRad) > 1e-4f) {
        float cr = std::cos(rollRad), sr = std::sin(rollRad);
        Vec3 rn = right * cr + upNrm * sr, un = upNrm * cr - right * sr;
        right = normalize(rn, right); upNrm = normalize(un, upNrm);
    }
    Vec3 pos = rootPos + n * clrOut;
    float ws = mirrorX ? -widS : widS;
    float zs = 0.5f * (lenS + widS);
    Vec3 c0 = right * ws, c1 = tang * lenS, c2 = upNrm * zs;
    FeatherInstanceR7 inst{};
    inst.row0 = {c0.x, c1.x, c2.x, pos.x};
    inst.row1 = {c0.y, c1.y, c2.y, pos.y};
    inst.row2 = {c0.z, c1.z, c2.z, pos.z};
    inst.tint_layer = {tint.x, tint.y, tint.z, (tid >= 6) ? 3.0f : 2.0f};
    inst.bodyNormal_ao = {normalize(bodyNrm, upNrm), clampf(layerAO, 0.72f, 1.0f)};
    inst.meta = {iridOv, filmNm, extraArch, 0.0f};
    sc.stripBuckets[tid].push_back(inst);
    if (tid >= 6) sc.heroCount++; else sc.stripCount++;
}

inline void populateLayer2StripsAndLayer3Hero(IntegratedSceneR7& sc, RngR7& rng) {
    SplineSurface envBody   = makeEnvelopeBodySpline();
    SplineSurface envWingL  = makeWingSpline(-1, true);
    SplineSurface envWingR  = makeWingSpline( 1, true);
    SplineSurface envThighL = makeThighSpline(-1, true);
    SplineSurface envThighR = makeThighSpline( 1, true);

    // ========================================================================
    // LAYER 2: ~340 CURVED MULTI-FEATHER STRIP CARDS (16 tris each = ~5.4K tris!)
    // ========================================================================

    // 2A. Crown & Nape Micro-Hackle Strips (4 rings x 10 = ~36 strips hugging skull cleanly)
    for (int r = 0; r < 4; ++r) {
        float vr = lerpf(0.08f, 0.21f, float(r) / 3.0f);
        for (int j = 0; j < 10; ++j) {
            float ang = ((float(j) + ((r & 1) ? 0.5f : 0.0f) + rng.range(-0.15f, 0.15f)) / 10.0f) * kTwoPi;
            SurfaceSample s = envBody.eval(vr, ang);
            if (isBareFaceZone(s.pos)) continue;
            Vec3 flow = projectFlow({0.0f, 0.34f, -0.94f}, s.normal, s.tang);
            float t = float(r) / 3.0f;
            emitStrip(sc, 5, s.pos, flow, s.normal, s.normal,
                      0.07f, rng.range(-0.04f, 0.04f),
                      lerpf(0.38f, 0.62f, t) * rng.range(0.90f, 1.10f),
                      lerpf(0.42f, 0.65f, t), lerpf(-0.0010f, -0.0020f, t),
                      {1.0f, 0.96f, 0.90f}, 0.96f, -1.0f, 0.0f, -0.02f);
        }
    }

    // 2B. Neck Hackle Cape & Collar Multi-Feather Strips (golden-angle jittered, ZERO horizontal rows, wattles clear!)
    const float golden = 2.39996323f;
    const int nNeckStrips = 112;
    for (int i = 0; i < nNeckStrips; ++i) {
        float t = (float(i) + rng.range(0.1f, 0.9f)) / float(nNeckStrips);
        float vr = lerpf(0.18f, 0.43f, t);
        float ang = std::fmod(float(i) * golden + rng.range(-0.18f, 0.18f), kTwoPi);
        SurfaceSample s = envBody.eval(vr, ang);
        // Keep bare face & pendulous crimson wattles 100% clear of throat strips!
        if (isBareFaceZone(s.pos)) continue;
        if (s.pos.y < -0.092f && s.pos.z > 0.395f && std::abs(s.pos.x) < 0.032f) continue;
        float sa = std::sin(ang);
        if (sa < -0.15f && vr > 0.38f) continue;
        Vec3 rawFlow = (sa > 0.15f) ? Vec3{0.0f, 0.38f, -0.92f} : Vec3{0.0f, 0.20f, -0.98f};
        Vec3 flow = projectFlow(rawFlow, s.normal, s.tang);
        float lenS = lerpf(0.76f, 1.18f, t) * lerpf(0.86f, 1.16f, sa * 0.5f + 0.5f) * rng.range(0.90f, 1.10f);
        float widS = lerpf(0.76f, 1.20f, t);
        emitStrip(sc, 0, s.pos, flow, s.normal, s.normal,
                  lerpf(0.09f, 0.13f, t), rng.range(-0.05f, 0.05f),
                  lenS, widS, lerpf(0.0018f, -0.0004f, t),
                  {1.00f, 0.94f, 0.86f}, lerpf(0.94f, 1.0f, 1.0f - t * 0.15f), -1.0f, 0.0f, -0.09f);
    }

    // 2C. Burnt-Copper Saddle Cape Multi-Feather Strips (6 rings x 10 = 60 strips, hugged down with gravity!)
    for (int r = 0; r < 6; ++r) {
        float t = float(r) / 5.0f;
        float vr = lerpf(0.62f, 0.88f, t);
        for (int j = 0; j < 10; ++j) {
            float aFrac = (float(j) + ((r & 1) ? 0.5f : 0.0f) + rng.range(-0.12f, 0.12f)) / 10.0f;
            float ang = lerpf(0.08f * kPi, 0.92f * kPi, clampf(aFrac, 0.05f, 0.95f));
            SurfaceSample s = envBody.eval(vr, ang);
            float sideMag = std::abs(std::cos(ang));
            float sx = (std::cos(ang) >= 0.0f) ? 1.0f : -1.0f;
            Vec3 flow = projectFlow({-sx * 0.16f * sideMag, lerpf(0.72f, 0.34f, sideMag), lerpf(-0.68f, -0.92f, sideMag)}, s.normal, s.tang);
            emitStrip(sc, 1, s.pos, flow, s.normal, s.normal,
                      0.07f, rng.range(-0.04f, 0.04f),
                      lerpf(0.74f, 1.02f, t) * rng.range(0.92f, 1.08f), lerpf(0.88f, 1.05f, t),
                      -0.0022f, {0.96f, 0.88f, 0.82f}, 0.95f, -1.0f, 0.0f, +0.06f);
        }
    }

    // 2D. Wing Coverts + Iridescent Petrol-Teal Wing Bar Multi-Feather Strips (~68 strips both wings)
    for (int side : {-1, 1}) {
        float sx = float(side);
        const SplineSurface& wEnv = (side < 0) ? envWingL : envWingR;
        for (int r = 0; r < 6; ++r) {
            float rf = float(r) / 5.0f;
            float v = lerpf(0.14f, 0.78f, rf);
            for (int j = 0; j < 5; ++j) {
                float aFrac = (float(j) + ((r & 1) ? 0.45f : 0.0f)) / 5.0f;
                float ang = (side > 0) ? lerpf(-0.28f * kPi, 0.38f * kPi, aFrac) : lerpf(0.62f * kPi, 1.28f * kPi, aFrac);
                SurfaceSample s = wEnv.eval(v, ang);
                Vec3 flow = projectFlow({-sx * 0.24f, 0.93f, -0.25f}, s.normal, s.tang);
                bool isBar = (r >= 2 && r <= 4 && aFrac < 0.42f);
                // Hug front shoulder tightly in deep mahogany (ZERO orange shoulder step!)
                emitStrip(sc, isBar ? 3 : 2, s.pos, flow, s.normal, s.normal,
                          lerpf(0.055f, 0.085f, rf), rng.range(-0.04f, 0.04f),
                          lerpf(0.62f, 0.86f, v), lerpf(0.74f, 0.92f, v),
                          lerpf(-0.0046f, -0.0020f, rf),
                          isBar ? Vec3{0.95f, 0.96f, 1.00f} : Vec3{0.82f, 0.72f, 0.68f},
                          0.95f, isBar ? 0.72f : 0.08f, isBar ? 468.0f : 520.0f, +0.02f, side < 0);
            }
        }
    }

    // 2E. Breast/Belly/Thigh Fluff Multi-Feather Strips (~76 strips breaking lower silhouette softly!)
    for (int r = 0; r < 5; ++r) {
        float vr = lerpf(0.50f, 0.90f, float(r) / 4.0f);
        for (int j = 0; j < 8; ++j) {
            float aFrac = (float(j) + ((r & 1) ? 0.5f : 0.0f)) / 8.0f;
            float ang = lerpf(-0.95f * kPi, -0.05f * kPi, aFrac);
            SurfaceSample s = envBody.eval(vr, ang);
            Vec3 flow = projectFlow({0.0f, 0.78f, -0.62f}, s.normal, s.tang);
            emitStrip(sc, 4, s.pos, flow, s.normal, s.normal,
                      0.09f, rng.range(-0.05f, 0.05f),
                      rng.range(0.78f, 1.02f), rng.range(0.95f, 1.15f),
                      -0.0025f, {0.95f, 0.96f, 1.00f}, 0.90f, 0.14f, 495.0f, -0.02f);
        }
    }
    for (int side : {-1, 1}) {
        const SplineSurface& tEnv = (side < 0) ? envThighL : envThighR;
        for (int r = 0; r < 3; ++r) {
            float v = lerpf(0.22f, 0.88f, float(r) / 2.0f);
            for (int j = 0; j < 6; ++j) {
                float ang = ((float(j) + ((r & 1) ? 0.5f : 0.0f)) / 6.0f) * kTwoPi;
                SurfaceSample s = tEnv.eval(v, ang);
                Vec3 flow = projectFlow({0.0f, 0.18f, -0.98f}, s.normal, s.tang);
                float tap = lerpf(0.78f, 0.34f, v);
                emitStrip(sc, 4, s.pos, flow, s.normal, s.normal,
                          0.08f, rng.range(-0.05f, 0.05f),
                          tap, tap * 1.08f, -0.0020f, {0.90f, 0.92f, 0.96f}, 0.90f, 0.06f, 495.0f, 0.0f);
            }
        }
    }

    // ========================================================================
    // LAYER 3: 40 HERO INDIVIDUAL CURVED FEATHERS (24 Tail Ribbons + 16 Wing Remiges)
    // ========================================================================

    // 3A. Compact High-Arched Velvet Emerald-Black Tail (24 broad overlapping ribbons, stopping well above hock!)
    for (int side : {-1, 1}) {
        float sx = float(side);
        // 10 Main Rectrices (5/side)
        for (int k = 0; k < 5; ++k) {
            float u = float(k) / 4.0f;
            float pr = lerpf(58.0f, 22.0f, u) * kPi / 180.0f;
            float yr = sx * lerpf(2.0f, 10.0f, u) * kPi / 180.0f;
            Vec3 root = {sx * lerpf(0.003f, 0.018f, u), lerpf(0.138f, 0.128f, u), lerpf(0.326f, 0.292f, u)};
            Vec3 flow = normalize({std::sin(yr) * std::cos(pr), std::cos(yr) * std::cos(pr), std::sin(pr)});
            Vec3 nrm  = normalize({sx * 0.72f, -0.25f, lerpf(0.64f, 0.42f, u)});
            emitStrip(sc, 6, root, flow, nrm, nrm, 0.02f, sx * lerpf(0.08f, 0.02f, u),
                      lerpf(0.76f, 0.58f, u), lerpf(1.22f, 1.32f, u), -0.002f,
                      {0.92f, 1.00f, 0.98f}, 0.95f, 0.52f, 506.0f, lerpf(0.95f, 0.62f, u), side < 0);
        }
        // 10 Lesser Sickles (5/side)
        for (int k = 0; k < 5; ++k) {
            float u = float(k) / 4.0f;
            float pr = lerpf(74.0f, 40.0f, u) * kPi / 180.0f;
            float yr = sx * lerpf(1.8f, 10.5f, u) * kPi / 180.0f;
            Vec3 root = {sx * lerpf(0.003f, 0.016f, u), lerpf(0.136f, 0.124f, u), lerpf(0.326f, 0.298f, u)};
            Vec3 flow = normalize({std::sin(yr) * std::cos(pr), std::cos(yr) * std::cos(pr), std::sin(pr)});
            Vec3 nrm  = normalize({sx * lerpf(0.24f, 0.48f, u), -0.62f, lerpf(0.74f, 0.56f, u)});
            emitStrip(sc, 6, root, flow, nrm, nrm, 0.02f, sx * lerpf(0.06f, 0.12f, u),
                      lerpf(0.88f, 0.68f, u), lerpf(1.30f, 1.38f, u), -0.001f,
                      {0.95f, 1.05f, 1.02f}, 0.98f, 0.72f, 518.0f, lerpf(1.58f, 1.22f, u), side < 0);
        }
        // 4 Hero Crowning Sickles (2/side)
        for (int k = 0; k < 2; ++k) {
            float u = float(k);
            float pr = lerpf(82.0f, 68.0f, u) * kPi / 180.0f;
            float yr = sx * lerpf(1.2f, 5.5f, u) * kPi / 180.0f;
            Vec3 root = {sx * lerpf(0.002f, 0.008f, u), lerpf(0.138f, 0.132f, u), lerpf(0.330f, 0.322f, u)};
            Vec3 flow = normalize({std::sin(yr) * std::cos(pr), std::cos(yr) * std::cos(pr), std::sin(pr)});
            Vec3 nrm  = normalize({sx * 0.20f, -0.70f, 0.68f});
            emitStrip(sc, 6, root, flow, nrm, nrm, 0.01f, sx * 0.06f,
                      lerpf(1.00f, 0.88f, u), lerpf(1.36f, 1.28f, u), 0.000f,
                      {1.00f, 1.08f, 1.04f}, 1.00f, 0.82f, 524.0f, lerpf(1.86f, 1.64f, u), side < 0);
        }
    }

    // 3B. 16 Aligned Wing Remiges (8/side warm cinnamon-brown primaries tucked cleanly along wing rear!)
    for (int side : {-1, 1}) {
        float sx = float(side);
        const SplineSurface& wEnv = (side < 0) ? envWingL : envWingR;
        for (int k = 0; k < 8; ++k) {
            float u = float(k) / 7.0f;
            float v = lerpf(0.30f, 0.78f, u);
            float ang = (side > 0) ? (-0.28f * kPi) : (1.28f * kPi);
            SurfaceSample s = wEnv.eval(v, ang);
            Vec3 flow = normalize({-sx * lerpf(0.22f, 0.34f, u), 0.93f, lerpf(-0.22f, -0.04f, u)});
            Vec3 nrm  = normalize({sx * 0.92f, 0.10f, -0.35f});
            emitStrip(sc, 7, s.pos, flow, nrm, s.normal, 0.06f, sx * 0.04f,
                      lerpf(0.68f, 0.82f, u), lerpf(1.10f, 0.96f, u), -0.002f,
                      {1.05f, 0.96f, 0.88f}, 0.94f, 0.05f, 500.0f, +0.02f, side < 0);
        }
    }
}

inline IntegratedSceneR7 build_integrated_rooster_r7(uint32_t seed = 0xA7E2A707u) {
    IntegratedSceneR7 sc;
    appendFeatheredBodyAAA(sc.opaqueMesh);
    appendSculptedCombAAA(sc.opaqueMesh);
    appendFaceWattlesEarlobeAAA(sc.opaqueMesh);
    appendCornealEyeAAA(sc.opaqueMesh, sc.corneaMesh);
    appendRobustBeakAAA(sc.opaqueMesh);
    appendAngledLegAndFootAAA(sc.opaqueMesh, -1);
    appendAngledLegAndFootAAA(sc.opaqueMesh, +1);
    sc.groundMesh = buildGroundDiscR7();
    sc.stripLib   = buildStripAndHeroLibraryR7();
    RngR7 rng(seed);
    populateLayer2StripsAndLayer3Hero(sc, rng);
    return sc;
}

} // namespace aethera::r7::integrated
