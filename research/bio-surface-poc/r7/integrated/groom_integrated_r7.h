#pragma once
// ============================================================================
// Aethera Bio-Surface R7 — Onda 3 Integrated Geometry & Soft Gravity-Draped Groom
// Unifies Worker A (bare dermal torso), Worker B (8-family feather templates),
// Worker C (3-layer anatomical grooming — refined for soft drape, zero gray
// breast speckle, zero spiky saddle mohawk, lush curved tail) & Worker E
// (high-res sculpted head, corneal eye, beak/nostrils, comb/wattle, scaled legs).
// Zero external dependencies (C++23). License: MIT.
// ============================================================================

#include "groom_integrated_core_r7.h"

namespace aethera::r7::integrated {

inline void populateSoftLayer3(
    GroomDataR7& out,
    const SplineSurface& envBody,
    const SplineSurface& envWingL, const SplineSurface& envWingR,
    const SplineSurface& envThighL, const SplineSurface& envThighR,
    RngR7& rng
) {
    constexpr uint32_t L3 = 3;
    constexpr uint32_t BREAST = 0, HACKLE = 1, SADDLE = 2, COVERT = 3;
    constexpr uint32_t PRIMARY = 4, SICKLE = 5, RECTRIX = 6;

    // --- Layer 3A: Soft Crown, Nape & Cheek Micro-Feathers (hug skull smoothly, zero halo!) ---
    for (int r = 0; r < 14; ++r) {
        float vr = lerpf(0.055f, 0.21f, float(r) / 13.0f);
        int count = 30;
        for (int j = 0; j < count; ++j) {
            float ang = ((float(j) + ((r & 1) ? 0.5f : 0.0f)) / float(count)) * kTwoPi;
            SurfaceSample s = envBody.eval(vr, ang);
            if (isBareFaceZone(s.pos)) continue;

            float tHead = smoothstep(0.05f, 0.21f, vr);
            float cheekTight = 1.0f - 0.30f * std::abs(std::cos(ang)) * (1.0f - tHead);
            Vec3 rawFlow = (std::sin(ang) > 0.0f) ? Vec3{0.0f, 0.72f, -0.69f} : Vec3{0.0f, 0.36f, -0.93f};
            Vec3 flow = projectFlow(rawFlow, s.normal, s.tang);

            float lenS = lerpf(0.20f, 0.46f, tHead) * cheekTight * rng.range(0.93f, 1.07f);
            float widS = lerpf(0.52f, 0.92f, tHead) * rng.range(0.93f, 1.07f);
            Vec3 tint = lerp3({0.94f, 0.28f, 0.06f}, {1.08f, 0.54f, 0.14f}, tHead);
            emitFeather(
                out, L3, HACKLE, s.pos, flow, s.normal, s.normal,
                0.045f, rng.range(-0.04f, 0.04f),
                lenS, widS, 0.005f, +0.0015f, tint, 0.0f, 0.96f, -1.0f, 0.0f, +0.02f
            );
        }
    }

    // --- Layer 3B: Silky Gravity-Draped Neck Hackle Cape (<= 5 deg lift, soft downward drape!) ---
    for (int r = 0; r < 28; ++r) {
        float vr = lerpf(0.14f, 0.48f, float(r) / 27.0f);
        float neckT = (vr - 0.14f) / (0.48f - 0.14f);
        int count = int(lerpf(36.0f, 54.0f, neckT));
        for (int j = 0; j < count; ++j) {
            float ang = ((float(j) + ((r & 1) ? 0.5f : 0.0f) + rng.range(-0.12f, 0.12f)) / float(count)) * kTwoPi;
            SurfaceSample s = envBody.eval(vr, ang);
            if (isBareFaceZone(s.pos)) continue;

            float sa = std::sin(ang);
            if (vr > 0.39f && sa < -0.15f) continue;

            Vec3 rawFlow = (sa > 0.15f) ? Vec3{0.0f, 0.42f, -0.91f}
                         : (sa < -0.25f) ? Vec3{0.0f, 0.14f, -0.99f}
                         : Vec3{0.0f, 0.28f, -0.96f};
            Vec3 flow = projectFlow(rawFlow, s.normal, s.tang);

            float dorsalBoost = lerpf(0.78f, 1.18f, clampf(sa * 0.5f + 0.5f, 0.0f, 1.0f));
            float lenS = lerpf(0.46f, 1.05f, smoothstep(0.0f, 0.88f, neckT)) * dorsalBoost * rng.range(0.94f, 1.06f);
            float widS = lerpf(0.92f, 1.28f, neckT) * rng.range(0.94f, 1.06f);

            float jv = rng.range(-0.04f, 0.04f);
            Vec3 cUpper = {0.96f, 0.34f, 0.08f};
            Vec3 cMid   = {1.12f, 0.64f, 0.16f};
            Vec3 cLower = {1.00f, 0.40f, 0.09f};
            Vec3 tint = (neckT < 0.55f) ? lerp3(cUpper, cMid, neckT / 0.55f)
                                        : lerp3(cMid, cLower, (neckT - 0.55f) / 0.45f);
            tint += Vec3{jv, jv * 0.45f, jv * 0.10f};

            // Smooth gravity drape: gentle lift (3.5..5.5 deg), slight positive clearance so golden tips cascade cleanly outside!
            float lift = lerpf(0.062f, 0.098f, neckT);
            float arch = lerpf(0.02f, 0.05f, neckT);
            float clr  = lerpf(0.0035f, 0.0010f, neckT);
            emitFeather(
                out, L3, HACKLE, s.pos, flow, s.normal, s.normal,
                lift, rng.range(-0.05f, 0.05f),
                lenS, widS, 0.010f * lerpf(0.5f, 1.0f, neckT), clr,
                tint, 0.0f, lerpf(0.94f, 1.00f, 1.0f - neckT * 0.14f), -1.0f, 0.0f, arch
            );
        }
    }

    // --- Layer 3C: Silky Obsidian-Petrol Breast & Belly Contour (ZERO gray speckle!) ---
    for (int r = 0; r < 30; ++r) {
        float vr = lerpf(0.43f, 0.94f, float(r) / 29.0f);
        int count = 42;
        for (int j = 0; j < count; ++j) {
            float ang = ((float(j) + ((r & 1) ? 0.5f : 0.0f) + rng.range(-0.10f, 0.10f)) / float(count)) * kTwoPi;
            float sa = std::sin(ang);
            if (sa > 0.22f) continue;

            SurfaceSample s = envBody.eval(vr, ang);
            Vec3 rawFlow = (vr < 0.62f)
                ? Vec3{0.0f, lerpf(0.38f, 0.76f, (vr - 0.43f) / 0.19f), lerpf(-0.92f, -0.64f, (vr - 0.43f) / 0.19f)}
                : Vec3{0.0f, 0.88f, lerpf(-0.46f, 0.08f, smoothstep(0.68f, 0.94f, vr))};
            Vec3 flow = projectFlow(rawFlow, s.normal, s.tang);

            float upperBreast = smoothstep(0.64f, 0.44f, vr) * smoothstep(-0.95f, -0.10f, sa);
            float jv = rng.range(-0.025f, 0.025f);
            // Rich silky charcoal-petrol with warm bronze-copper upper-breast lacing
            Vec3 darkSilk  = {0.26f + jv, 0.30f + jv, 0.36f + jv};
            Vec3 warmLaced = {0.74f + jv, 0.48f + jv * 0.4f, 0.28f};
            Vec3 tint = lerp3(darkSilk, warmLaced, upperBreast);

            float lenS = lerpf(0.96f, 1.18f, smoothstep(0.43f, 0.75f, vr)) * rng.range(0.94f, 1.06f);
            float widS = lerpf(1.22f, 1.42f, smoothstep(0.43f, 0.75f, vr)) * rng.range(0.94f, 1.06f);
            float ao = lerpf(0.86f, 0.99f, clampf(sa * 0.5f + 0.75f, 0.0f, 1.0f));
            emitFeather(
                out, L3, BREAST, s.pos, flow, s.normal, s.normal,
                0.085f, rng.range(-0.04f, 0.04f),
                lenS, widS, 0.010f, +0.0035f,
                tint, 0.0f, ao, lerpf(0.18f, 0.28f, upperBreast), 495.0f, +0.02f
            );
        }
    }

    // --- Layer 3D: Upper Back (Deep Mahogany) & Gravity-Draped Saddle Hackles (ZERO mohawk!) ---
    for (int r = 0; r < 12; ++r) {
        float vr = lerpf(0.46f, 0.68f, float(r) / 11.0f);
        int count = 22;
        for (int j = 0; j < count; ++j) {
            float aFrac = (float(j) + ((r & 1) ? 0.5f : 0.0f)) / float(count);
            float ang = lerpf(0.12f * kPi, 0.88f * kPi, aFrac);
            SurfaceSample s = envBody.eval(vr, ang);
            Vec3 flow = projectFlow({0.0f, 0.95f, -0.30f}, s.normal, s.tang);
            float jv = rng.range(-0.04f, 0.04f);
            Vec3 tint = {0.76f + jv, 0.26f + jv * 0.2f, 0.09f};
            emitFeather(
                out, L3, COVERT, s.pos, flow, s.normal, s.normal,
                0.082f, rng.range(-0.04f, 0.04f),
                rng.range(0.95f, 1.15f), rng.range(1.14f, 1.32f),
                0.010f, +0.0020f, tint, 0.0f, 0.96f, 0.10f, 520.0f, +0.03f
            );
        }
    }

    // Gravity-draped saddle hackles: low lift (0.065 rad = 3.7 deg) + POSITIVE drape arch (+0.38)
    // curving smoothly DOWNWARD over the flanks — ZERO upward spike behind the back!
    for (int r = 0; r < 18; ++r) {
        float vr = lerpf(0.64f, 0.90f, float(r) / 17.0f);
        float sadT = (vr - 0.64f) / (0.90f - 0.64f);
        int count = 30;
        for (int j = 0; j < count; ++j) {
            float aFrac = (float(j) + ((r & 1) ? 0.5f : 0.0f)) / float(count);
            float ang = lerpf(0.08f * kPi, 0.92f * kPi, aFrac);
            SurfaceSample s = envBody.eval(vr, ang);

            float sideMag = std::abs(std::cos(ang));
            float sx = (std::cos(ang) >= 0.0f) ? 1.0f : -1.0f;
            Vec3 rawFlow = {
                -sx * 0.16f * sideMag,
                lerpf(0.80f, 0.42f, sideMag),
                lerpf(-0.60f, -0.90f, sideMag)
            };
            Vec3 flow = projectFlow(rawFlow, s.normal, s.tang);

            float jv = rng.range(-0.04f, 0.04f);
            Vec3 tint = lerp3({0.84f, 0.24f, 0.05f}, {0.98f, 0.38f, 0.08f}, sadT) + Vec3{jv, jv * 0.25f, 0.0f};
            float lenS = lerpf(0.76f, 0.96f, sadT) * rng.range(0.94f, 1.06f);
            float widS = rng.range(1.06f, 1.26f);

            emitFeather(
                out, L3, SADDLE, s.pos, flow, s.normal, s.normal,
                0.068f, rng.range(-0.04f, 0.04f),
                lenS, widS, 0.012f, +0.0020f,
                tint, 0.0f, 0.96f, -1.0f, 0.0f, +0.12f
            );
        }
    }

    // --- Layer 3E: Folded Wings (Rich Mahogany Bow + Deep Iridescent Teal Bar + Russet Flights) ---
    for (int side : {-1, 1}) {
        float sx = float(side);
        const SplineSurface& wEnv = (side < 0) ? envWingL : envWingR;
        for (int r = 0; r < 15; ++r) {
            float v = lerpf(0.05f, 0.78f, float(r) / 14.0f);
            int count = 14;
            for (int j = 0; j < count; ++j) {
                float aFrac = (float(j) + ((r & 1) ? 0.5f : 0.0f)) / float(count);
                float ang = (side > 0)
                    ? lerpf(-0.32f * kPi, 0.42f * kPi, aFrac)
                    : lerpf( 0.58f * kPi, 1.32f * kPi, aFrac);
                SurfaceSample s = wEnv.eval(v, ang);
                Vec3 flow = projectFlow({-sx * 0.26f, 0.93f, -0.25f}, s.normal, s.tang);

                bool isWingBar = (v > 0.36f && v < 0.72f && aFrac < 0.45f);
                Vec3 tint;
                float tintBlend = 0.0f, iridOv = 0.14f, filmNm = 520.0f, extraOut = 0.0f;
                if (isWingBar) {
                    tint = {0.010f, 0.036f, 0.072f};
                    tintBlend = 0.84f;
                    iridOv = 0.82f;
                    filmNm = 462.0f;
                    extraOut = 0.0020f;
                } else {
                    float jv = rng.range(-0.04f, 0.04f);
                    tint = {0.72f + jv, 0.22f + jv * 0.18f, 0.08f};
                }
                emitFeather(
                    out, L3, COVERT, s.pos, flow, s.normal, s.normal,
                    0.088f, rng.range(-0.03f, 0.03f),
                    lerpf(0.76f, 1.02f, v) * rng.range(0.94f, 1.06f),
                    lerpf(0.98f, 1.20f, v) * rng.range(0.94f, 1.06f),
                    0.010f, +0.0015f + extraOut,
                    tint, tintBlend, 0.95f, iridOv, filmNm, +0.02f, side < 0
                );
            }
        }
        for (int k = 0; k < 11; ++k) {
            float u = float(k) / 10.0f;
            float v = lerpf(0.28f, 0.74f, u);
            float ang = (side > 0) ? (-0.28f * kPi) : (1.28f * kPi);
            SurfaceSample s = wEnv.eval(v, ang);
            Vec3 flow = normalize({-sx * lerpf(0.24f, 0.36f, u), 0.93f, lerpf(-0.20f, -0.02f, u)});
            Vec3 nrm  = normalize({sx * 0.92f, 0.10f, -0.35f});
            Vec3 tint = lerp3({1.02f, 0.56f, 0.22f}, {0.74f, 0.40f, 0.16f}, u);
            emitFeather(
                out, L3, PRIMARY, s.pos, flow, nrm, s.normal,
                0.055f, sx * 0.05f,
                lerpf(0.60f, 0.76f, u), lerpf(1.04f, 0.92f, u),
                0.024f, +0.0005f, tint, 0.0f, 0.94f, 0.05f, 500.0f, +0.02f, side < 0
            );
        }
    }

    // --- Layer 3F: Soft Thigh Contour ("Pantaloons") + Organic Feathered Hock Cuff ---
    for (int side : {-1, 1}) {
        const SplineSurface& tEnv = (side < 0) ? envThighL : envThighR;
        for (int r = 0; r < 11; ++r) {
            float v = lerpf(0.08f, 0.94f, float(r) / 10.0f);
            int count = (r < 6) ? 20 : 16;
            for (int j = 0; j < count; ++j) {
                float ang = ((float(j) + ((r & 1) ? 0.5f : 0.0f)) / float(count)) * kTwoPi;
                SurfaceSample s = tEnv.eval(v, ang);
                Vec3 flow = projectFlow({0.0f, 0.20f, -0.98f}, s.normal, s.tang);
                float taper = lerpf(0.94f, 0.38f, v);
                Vec3 tint = {0.26f, 0.28f, 0.32f};
                emitFeather(
                    out, L3, BREAST, s.pos, flow, s.normal, s.normal,
                    lerpf(0.088f, 0.055f, v), rng.range(-0.04f, 0.04f),
                    taper * rng.range(0.92f, 1.06f), taper * rng.range(1.16f, 1.30f),
                    0.007f * taper, +0.0025f * taper, tint, 0.0f, 0.92f, 0.08f, 495.0f, +0.02f
                );
            }
        }
    }

    // --- Layer 3G: Lush, Fluid Overlapping Crescent Tail (Broad Soft Plumes, ZERO Needles!) ---
    for (int side : {-1, 1}) {
        float sx = float(side);
        for (int k = 0; k < 10; ++k) {
            float u = float(k) / 9.0f;
            float pr = lerpf(46.0f, -4.0f, u) * kPi / 180.0f;
            float yr = sx * lerpf(2.5f, 14.0f, u) * kPi / 180.0f;
            Vec3 root = {sx * lerpf(0.003f, 0.028f, u), lerpf(0.148f, 0.135f, u), lerpf(0.332f, 0.282f, u)};
            Vec3 flow = normalize({std::sin(yr) * std::cos(pr), std::cos(yr) * std::cos(pr), std::sin(pr)});
            Vec3 tentNrm = normalize({sx * 0.72f, -0.25f, lerpf(0.64f, 0.35f, u)});
            Vec3 bodyNrm = normalize({sx * 0.68f, -0.18f, lerpf(0.70f, 0.20f, u)});
            emitFeather(
                out, L3, RECTRIX, root, flow, tentNrm, bodyNrm,
                0.02f, sx * lerpf(0.10f, 0.02f, u),
                lerpf(1.02f, 0.82f, u) * rng.range(0.96f, 1.04f), lerpf(1.66f, 1.78f, u),
                0.022f, 0.001f, {0.42f, 0.56f, 0.58f}, 0.0f, 0.96f, 0.50f,
                502.0f + rng.range(-14.0f, 14.0f), lerpf(0.58f, 0.32f, u), side < 0
            );
        }
        for (int k = 0; k < 18; ++k) {
            float u = float(k) / 17.0f;
            float pr = lerpf(64.0f, 16.0f, u) * kPi / 180.0f;
            float yr = sx * lerpf(2.2f, 15.5f, u) * kPi / 180.0f;
            Vec3 root = {sx * lerpf(0.003f, 0.026f, u), lerpf(0.144f, 0.130f, u), lerpf(0.332f, 0.288f, u)};
            Vec3 flow = normalize({std::sin(yr) * std::cos(pr), std::cos(yr) * std::cos(pr), std::sin(pr)});
            Vec3 archNrm = normalize({sx * lerpf(0.28f, 0.56f, u), -0.58f, lerpf(0.76f, 0.56f, u)});
            Vec3 bodyNrm = normalize({sx * 0.52f, -0.25f, 0.80f});
            emitFeather(
                out, L3, SICKLE, root, flow, archNrm, bodyNrm,
                0.02f, sx * lerpf(0.08f, 0.18f, u),
                lerpf(1.08f, 0.78f, u) * rng.range(0.94f, 1.05f), lerpf(1.78f, 1.88f, u),
                0.022f, 0.002f, {0.44f, 0.60f, 0.62f}, 0.0f, 0.98f, 0.78f,
                516.0f + rng.range(-18.0f, 18.0f), lerpf(0.98f, 0.68f, u), side < 0
            );
        }
        for (int k = 0; k < 10; ++k) {
            float u = float(k) / 9.0f;
            float pr = lerpf(72.0f, 48.0f, u) * kPi / 180.0f;
            float yr = sx * lerpf(1.0f, 9.0f, u) * kPi / 180.0f;
            Vec3 root = {sx * lerpf(0.002f, 0.013f, u), lerpf(0.146f, 0.140f, u), lerpf(0.336f, 0.324f, u)};
            Vec3 flow = normalize({std::sin(yr) * std::cos(pr), std::cos(yr) * std::cos(pr), std::sin(pr)});
            Vec3 archNrm = normalize({sx * lerpf(0.16f, 0.34f, u), -0.68f, 0.70f});
            Vec3 bodyNrm = normalize({sx * 0.32f, -0.30f, 0.88f});
            emitFeather(
                out, L3, SICKLE, root, flow, archNrm, bodyNrm,
                0.01f, sx * lerpf(0.05f, 0.12f, u),
                lerpf(1.30f, 1.06f, u), lerpf(1.84f, 1.76f, u),
                0.024f, 0.003f, {0.46f, 0.64f, 0.66f}, 0.0f, 1.00f, 0.88f,
                522.0f + rng.range(-16.0f, 16.0f), lerpf(1.24f, 1.00f, u), side < 0
            );
        }
    }
}

inline IntegratedSceneR7 build_integrated_rooster_r7(uint32_t seed = 0xA7E2A707u) {
    IntegratedSceneR7 scene;
    // 1. Bare dermal core (torso/neck/wings/thighs only)
    appendDermalCoreOnly(scene.opaqueMesh);
    // 2. Worker E high-fidelity head, comb, wattles, corneal eye, beak/nostrils, facial micro-feathers, scaled legs/feet
    aethera::r7::worker_e::detail::appendHighResComb(scene.opaqueMesh);
    aethera::r7::worker_e::detail::appendHeadSkinAndWattles(scene.opaqueMesh);
    aethera::r7::worker_e::detail::appendRealEyeAndEyelids(scene.opaqueMesh, scene.corneaMesh);
    aethera::r7::worker_e::detail::appendSculptedBeakWithNostrils(scene.opaqueMesh);
    aethera::r7::worker_e::detail::appendHeadPlumageTransition(scene.opaqueMesh);
    aethera::r7::worker_e::detail::appendDetailedLegAndFoot(scene.opaqueMesh, -1);
    aethera::r7::worker_e::detail::appendDetailedLegAndFoot(scene.opaqueMesh, +1);
    // 3. Ground disc
    scene.groundMesh = buildGroundDiscR7();
    // 4. Soft gravity-draped 3-layer plumage
    RngR7 rng(seed);
    SplineSurface bareBody   = makeBareBodySpline();
    SplineSurface envBody    = makeEnvelopeBodySpline();
    SplineSurface envWingL   = makeWingSpline(-1, true);
    SplineSurface envWingR   = makeWingSpline( 1, true);
    SplineSurface bareThighL = makeThighSpline(-1, false);
    SplineSurface bareThighR = makeThighSpline( 1, false);
    SplineSurface envThighL  = makeThighSpline(-1, true);
    SplineSurface envThighR  = makeThighSpline( 1, true);
    aethera::r7::groom::detail::populateLayer1Down(
        scene.groom, bareBody, envBody, envWingL, envWingR,
        bareThighL, bareThighR, envThighL, envThighR, rng
    );
    populateSoftLayer2(scene.groom, bareBody, envBody, rng);
    populateSoftLayer3(scene.groom, envBody, envWingL, envWingR, envThighL, envThighR, rng);
    return scene;
}

} // namespace aethera::r7::integrated
