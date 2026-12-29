#pragma once
// Aethera Bio-Surface R7 — Onda 3 Integrated Layer 3 Soft Embedded-Root Plumage
// Proper upper-over-lower shingling along widening neck/chest, compact erect velvet tail,
// hugged burnt-copper saddle, deep mahogany wings, and seamless crown-to-cheek transition.
// License: MIT.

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
    const float golden = 2.39996323f;

    // 3A. Seamless Crown, Nape & Cheek Micro-Feathers (curved smoothly along skull, ZERO flat brown patch!)
    const int nHead = 520;
    for (int i = 0; i < nHead; ++i) {
        float u = (float(i) + rng.range(0.1f, 0.9f)) / float(nHead);
        float vr = lerpf(0.035f, 0.21f, u);
        float ang = std::fmod(float(i) * golden + rng.range(-0.18f, 0.18f), kTwoPi);
        SurfaceSample s = envBody.eval(vr, ang);
        if (s.pos.y < -0.120f && s.pos.z > 0.445f) continue;
        if (s.pos.y < -0.105f && s.pos.z > 0.415f && s.pos.z < 0.474f && std::abs(s.pos.x) < 0.020f) continue;
        if (s.pos.y < -0.102f && s.pos.z > 0.466f && s.pos.z < 0.487f && std::abs(s.pos.x) > 0.011f) continue;
        if (s.pos.y < -0.068f && s.pos.z > 0.496f && std::abs(s.pos.x) < 0.008f) continue;

        float tHead = smoothstep(0.035f, 0.21f, vr);
        float faceDist = clampf((s.pos.y + 0.120f) / 0.055f, 0.0f, 1.0f);
        float scaleGrad = lerpf(0.10f, 0.42f, smoothstep(0.0f, 1.0f, tHead * 0.65f + faceDist * 0.35f));
        // Hug skull contour downward/back smoothly — ZERO straight-back nape spikes!
        Vec3 rawFlow = (std::sin(ang) > 0.1f) ? Vec3{0.0f, 0.40f, -0.91f} : Vec3{0.0f, 0.22f, -0.97f};
        Vec3 flow = projectFlow(rawFlow, s.normal, s.tang);

        float lenS = scaleGrad * rng.range(0.84f, 1.16f);
        float widS = lerpf(0.26f, 0.64f, tHead) * rng.range(0.88f, 1.12f);
        Vec3 tint = lerp3({0.78f, 0.24f, 0.042f}, {0.98f, 0.44f, 0.082f}, tHead);
        emitFeather(
            out, L3, HACKLE, s.pos, flow, s.normal, s.normal,
            lerpf(0.06f, 0.09f, tHead), rng.range(-0.06f, 0.06f),
            lenS, widS, 0.001f, lerpf(-0.0010f, -0.0022f, tHead),
            tint, 0.0f, 0.96f, -1.0f, 0.0f, -0.06f
        );
    }

    // 3B. Silky Cascading Neck Hackle Cape (tips point STRICTLY DOWNWARD over lower rows!)
    // Negative extraArch (-0.14..-0.22) cancels template's inward curl so golden tips ride cleanly OUTSIDE lower rows!
    // Ventral length clamped cleanly above mid-sternum -> ZERO stray orange knives in black lower chest!
    const int nHackles = 1360;
    for (int i = 0; i < nHackles; ++i) {
        float u = (float(i) + rng.range(0.1f, 0.9f)) / float(nHackles);
        float vr = lerpf(0.14f, 0.46f, u);
        float neckT = (vr - 0.14f) / (0.46f - 0.14f);
        float ang = std::fmod(float(i) * golden + rng.range(-0.18f, 0.18f), kTwoPi);
        SurfaceSample s = envBody.eval(vr, ang);
        if (isBareFaceZone(s.pos)) continue;

        float sa = std::sin(ang);
        // Smooth, dense, scalloped lower cape ending cleanly over upper breast (ZERO isolated long knives!)
        if (sa < -0.08f) {
            float keepProb = 1.0f - smoothstep(0.30f, 0.40f, vr);
            if (rng.next01() > keepProb) continue;
        }

        Vec3 rawFlow = (sa > 0.15f) ? Vec3{0.0f, 0.36f, -0.93f}
                     : (sa < -0.25f) ? Vec3{0.0f, 0.14f, -0.99f} : Vec3{0.0f, 0.24f, -0.97f};
        Vec3 flow = projectFlow(rawFlow, s.normal, s.tang);

        float dorsalBoost = lerpf(0.72f, 1.12f, clampf(sa * 0.5f + 0.5f, 0.0f, 1.0f));
        float lenS = lerpf(0.40f, 0.88f, smoothstep(0.0f, 0.85f, neckT)) * dorsalBoost * rng.range(0.86f, 1.14f);
        float widS = lerpf(0.58f, 0.86f, neckT) * rng.range(0.86f, 1.14f);

        float jv = rng.range(-0.045f, 0.045f);
        Vec3 cUpper = {0.82f, 0.25f, 0.045f};
        Vec3 cMid   = {1.06f, 0.56f, 0.110f};
        Vec3 cLower = {0.92f, 0.36f, 0.065f};
        Vec3 tint = (neckT < 0.55f) ? lerp3(cUpper, cMid, neckT / 0.55f)
                                    : lerp3(cMid, cLower, (neckT - 0.55f) / 0.45f);
        tint += Vec3{jv, jv * 0.45f, jv * 0.10f};

        // Upper rows have slightly higher clearance than lower rows -> TRUE downward shingling!
        float clr  = lerpf(+0.0012f, -0.0032f, neckT);
        float lift = lerpf(0.08f, 0.14f, neckT);
        float arch = lerpf(-0.14f, -0.22f, neckT);
        emitFeather(
            out, L3, HACKLE, s.pos, flow, s.normal, s.normal,
            lift, rng.range(-0.06f, 0.06f),
            lenS, widS, 0.002f, clr,
            tint, 0.0f, lerpf(0.93f, 1.00f, 1.0f - neckT * 0.14f), -1.0f, 0.0f, arch
        );
    }

    // 3C. Organic Jittered Velvet Obsidian-Petrol Breast & Belly (upper rows tucked UNDER neck hackle cape!)
    const int nBreast = 1360;
    for (int i = 0; i < nBreast; ++i) {
        float u = (float(i) + rng.range(0.1f, 0.9f)) / float(nBreast);
        float vr = lerpf(0.41f, 0.94f, u);
        float ang = std::fmod(float(i) * golden + rng.range(-0.20f, 0.20f), kTwoPi);
        float sa = std::sin(ang);
        if (sa > 0.26f) continue;

        SurfaceSample s = envBody.eval(vr, ang);
        Vec3 rawFlow = (vr < 0.62f)
            ? Vec3{0.0f, lerpf(0.36f, 0.74f, (vr - 0.41f) / 0.21f), lerpf(-0.93f, -0.67f, (vr - 0.41f) / 0.21f)}
            : Vec3{0.0f, 0.86f, lerpf(-0.50f, 0.06f, smoothstep(0.68f, 0.94f, vr))};
        Vec3 flow = projectFlow(rawFlow, s.normal, s.tang);

        float upperBreast = smoothstep(0.62f, 0.42f, vr) * smoothstep(-0.95f, -0.10f, sa);
        float jv = rng.range(-0.025f, 0.025f);
        Vec3 darkSilk  = {0.18f + jv, 0.22f + jv, 0.28f + jv};
        Vec3 warmLaced = {0.56f + jv, 0.34f + jv * 0.4f, 0.18f};
        Vec3 tint = lerp3(darkSilk, warmLaced, upperBreast);

        float lenS = lerpf(0.86f, 1.14f, smoothstep(0.41f, 0.75f, vr)) * rng.range(0.84f, 1.18f);
        float widS = lerpf(1.20f, 1.44f, smoothstep(0.41f, 0.75f, vr)) * rng.range(0.88f, 1.14f);
        float ao = lerpf(0.86f, 0.99f, clampf(sa * 0.5f + 0.75f, 0.0f, 1.0f));
        // Upper breast tucked deeper (-6mm) under hackle cape -> ZERO black roots poking up over orange collar!
        float clr = lerpf(-0.0062f, -0.0024f, smoothstep(0.41f, 0.56f, vr));
        emitFeather(
            out, L3, BREAST, s.pos, flow, s.normal, s.normal,
            0.12f, rng.range(-0.06f, 0.06f),
            lenS, widS, 0.002f, clr,
            tint, 0.0f, ao, lerpf(0.16f, 0.26f, upperBreast), 495.0f, -0.06f
        );
    }

    // 3D. Upper Back (Deep Mahogany) & Compact Hugged Burnt-Copper Saddle Hackles (~40% shorter, ZERO porcupine fan!)
    const int nBack = 260;
    for (int i = 0; i < nBack; ++i) {
        float u = (float(i) + rng.range(0.1f, 0.9f)) / float(nBack);
        float vr = lerpf(0.45f, 0.68f, u);
        float ang = lerpf(0.10f * kPi, 0.90f * kPi, rng.next01());
        SurfaceSample s = envBody.eval(vr, ang);
        Vec3 flow = projectFlow({0.0f, 0.92f, -0.38f}, s.normal, s.tang);
        float jv = rng.range(-0.03f, 0.03f);
        Vec3 tint = {0.36f + jv, 0.088f + jv * 0.2f, 0.024f};
        emitFeather(
            out, L3, COVERT, s.pos, flow, s.normal, s.normal,
            0.10f, rng.range(-0.06f, 0.06f),
            rng.range(0.85f, 1.15f), rng.range(1.05f, 1.28f),
            0.002f, -0.0030f, tint, 0.0f, 0.96f, 0.08f, 520.0f, -0.04f
        );
    }

    // Compact burnt-copper/mahogany saddle hackles hugged tightly against flank curve (ref_rooster_adult.jpg!)
    const int nSaddle = 520;
    for (int i = 0; i < nSaddle; ++i) {
        float u = (float(i) + rng.range(0.1f, 0.9f)) / float(nSaddle);
        float vr = lerpf(0.64f, 0.89f, u);
        float sadT = (vr - 0.64f) / (0.89f - 0.64f);
        float ang = lerpf(0.08f * kPi, 0.92f * kPi, std::fmod(float(i) * 0.6180339f + rng.range(-0.07f, 0.07f) + 1.0f, 1.0f));
        SurfaceSample s = envBody.eval(vr, ang);

        float sideMag = std::abs(std::cos(ang));
        float sx = (std::cos(ang) >= 0.0f) ? 1.0f : -1.0f;
        Vec3 rawFlow = {
            -sx * 0.18f * sideMag,
            lerpf(0.70f, 0.34f, sideMag),
            lerpf(-0.71f, -0.92f, sideMag)
        };
        Vec3 flow = projectFlow(rawFlow, s.normal, s.tang);

        float jv = rng.range(-0.03f, 0.03f);
        // Deep burnt-copper / mahogany (ZERO neon orange!)
        Vec3 tint = lerp3({0.38f, 0.085f, 0.016f}, {0.56f, 0.165f, 0.024f}, sadT) + Vec3{jv, jv * 0.25f, 0.0f};
        float lenS = lerpf(0.50f, 0.72f, sadT) * rng.range(0.84f, 1.16f); // ~40% shorter than before!
        float widS = rng.range(0.56f, 0.76f);
        emitFeather(
            out, L3, SADDLE, s.pos, flow, s.normal, s.normal,
            0.075f, rng.range(-0.05f, 0.05f),
            lenS, widS, 0.002f, -0.0032f,
            tint, 0.0f, 0.95f, -1.0f, 0.0f, +0.08f
        );
    }

    // 3E. Folded Wings: Deep Mahogany Coverts (zero white top facets) + Organic Petrol-Teal Bar + Cinnamon Primaries
    for (int side : {-1, 1}) {
        float sx = float(side);
        const SplineSurface& wEnv = (side < 0) ? envWingL : envWingR;
        const int nCov = 250;
        for (int i = 0; i < nCov; ++i) {
            float u = (float(i) + rng.range(0.1f, 0.9f)) / float(nCov);
            float v = lerpf(0.05f, 0.80f, u);
            float aFrac = std::fmod(float(i) * 0.6180339f + rng.range(-0.06f, 0.06f) + 1.0f, 1.0f);
            float ang = (side > 0) ? lerpf(-0.34f * kPi, 0.44f * kPi, aFrac) : lerpf(0.56f * kPi, 1.34f * kPi, aFrac);
            SurfaceSample s = wEnv.eval(v, ang);
            Vec3 flow = projectFlow({-sx * 0.24f, 0.93f, -0.26f}, s.normal, s.tang);

            float barProb = smoothstep(0.32f, 0.44f, v) * (1.0f - smoothstep(0.64f, 0.76f, v))
                          * (1.0f - smoothstep(0.32f, 0.52f, aFrac));
            bool isWingBar = (barProb > rng.range(0.25f, 0.78f));
            Vec3 tint;
            float tintBlend = 0.0f, iridOv = 0.08f, filmNm = 520.0f;
            if (isWingBar) {
                tint = {0.008f, 0.024f, 0.038f};
                tintBlend = 0.74f; iridOv = 0.64f; filmNm = 468.0f;
            } else {
                float jv = rng.range(-0.025f, 0.025f);
                tint = {0.30f + jv, 0.068f + jv * 0.16f, 0.020f}; // Deep dark mahogany-chestnut!
            }
            emitFeather(
                out, L3, COVERT, s.pos, flow, s.normal, s.normal,
                0.11f, rng.range(-0.05f, 0.05f),
                lerpf(0.72f, 1.00f, v) * rng.range(0.86f, 1.14f),
                lerpf(0.96f, 1.20f, v) * rng.range(0.88f, 1.14f),
                0.002f, -0.0032f, tint, tintBlend, 0.95f, iridOv, filmNm, -0.04f, side < 0
            );
        }
        for (int k = 0; k < 12; ++k) {
            float u = float(k) / 11.0f;
            float v = lerpf(0.26f, 0.76f, u);
            float ang = (side > 0) ? (-0.28f * kPi) : (1.28f * kPi);
            SurfaceSample s = wEnv.eval(v, ang);
            Vec3 flow = normalize({-sx * lerpf(0.22f, 0.34f, u), 0.93f, lerpf(-0.22f, -0.04f, u)});
            Vec3 nrm  = normalize({sx * 0.92f, 0.10f, -0.35f});
            Vec3 tint = lerp3({0.52f, 0.22f, 0.072f}, {0.38f, 0.16f, 0.054f}, u);
            emitFeather(
                out, L3, PRIMARY, s.pos, flow, nrm, s.normal,
                0.08f, sx * 0.05f,
                lerpf(0.60f, 0.74f, u), lerpf(1.06f, 0.94f, u),
                0.010f, -0.0025f, tint, 0.0f, 0.94f, 0.05f, 500.0f, +0.02f, side < 0
            );
        }
    }

    // 3F. Soft Dark-Charcoal Thigh Pantaloons + Continuous Scale-Gradient Hock Cuff
    for (int side : {-1, 1}) {
        const SplineSurface& tEnv = (side < 0) ? envThighL : envThighR;
        const int nThigh = 210;
        for (int i = 0; i < nThigh; ++i) {
            float u = (float(i) + rng.range(0.1f, 0.9f)) / float(nThigh);
            float v = lerpf(0.06f, 0.96f, u);
            float ang = std::fmod(float(i) * golden + rng.range(-0.20f, 0.20f), kTwoPi);
            SurfaceSample s = tEnv.eval(v, ang);
            Vec3 flow = projectFlow({0.0f, 0.18f, -0.98f}, s.normal, s.tang);
            float taper = lerpf(0.94f, 0.22f, smoothstep(0.10f, 0.96f, v));
            Vec3 tint = {0.16f, 0.17f, 0.20f};
            emitFeather(
                out, L3, BREAST, s.pos, flow, s.normal, s.normal,
                lerpf(0.11f, 0.08f, v), rng.range(-0.06f, 0.06f),
                taper * rng.range(0.86f, 1.14f), taper * rng.range(1.10f, 1.26f),
                0.002f * taper, -0.0028f * taper, tint, 0.0f, 0.92f, 0.06f, 495.0f, -0.04f
            );
        }
    }

    // 3G. Compact, Erect, Tightly Arched Velvet Emerald-Black Tail (ref_rooster_adult.jpg!)
    // 32 broad overlapping ribbons curving up and over in a tight cohesive crescent, stopping well above tarsus!
    for (int side : {-1, 1}) {
        float sx = float(side);
        for (int k = 0; k < 5; ++k) {
            float u = float(k) / 4.0f;
            float pr = lerpf(56.0f, 18.0f, u) * kPi / 180.0f;
            float yr = sx * lerpf(2.0f, 9.5f, u) * kPi / 180.0f;
            Vec3 root = {sx * lerpf(0.003f, 0.020f, u), lerpf(0.140f, 0.130f, u), lerpf(0.326f, 0.288f, u)};
            Vec3 flow = normalize({std::sin(yr) * std::cos(pr), std::cos(yr) * std::cos(pr), std::sin(pr)});
            Vec3 tentNrm = normalize({sx * 0.72f, -0.25f, lerpf(0.64f, 0.42f, u)});
            Vec3 bodyNrm = normalize({sx * 0.68f, -0.18f, lerpf(0.70f, 0.30f, u)});
            emitFeather(
                out, L3, RECTRIX, root, flow, tentNrm, bodyNrm,
                0.02f, sx * lerpf(0.08f, 0.02f, u),
                lerpf(0.56f, 0.44f, u) * rng.range(0.96f, 1.04f), lerpf(2.85f, 3.15f, u),
                0.018f, -0.002f, {0.20f, 0.30f, 0.32f}, 0.0f, 0.95f, 0.42f,
                504.0f + rng.range(-10.0f, 10.0f), lerpf(0.92f, 0.58f, u), side < 0
            );
        }
        for (int k = 0; k < 7; ++k) {
            float u = float(k) / 6.0f;
            float pr = lerpf(74.0f, 38.0f, u) * kPi / 180.0f;
            float yr = sx * lerpf(1.8f, 10.5f, u) * kPi / 180.0f;
            Vec3 root = {sx * lerpf(0.003f, 0.018f, u), lerpf(0.138f, 0.126f, u), lerpf(0.326f, 0.294f, u)};
            Vec3 flow = normalize({std::sin(yr) * std::cos(pr), std::cos(yr) * std::cos(pr), std::sin(pr)});
            Vec3 archNrm = normalize({sx * lerpf(0.24f, 0.48f, u), -0.62f, lerpf(0.74f, 0.56f, u)});
            Vec3 bodyNrm = normalize({sx * 0.50f, -0.25f, 0.82f});
            emitFeather(
                out, L3, SICKLE, root, flow, archNrm, bodyNrm,
                0.02f, sx * lerpf(0.06f, 0.14f, u),
                lerpf(0.62f, 0.48f, u) * rng.range(0.95f, 1.05f), lerpf(3.15f, 3.40f, u),
                0.018f, -0.001f, {0.20f, 0.32f, 0.34f}, 0.0f, 0.97f, 0.62f,
                516.0f + rng.range(-14.0f, 14.0f), lerpf(1.62f, 1.24f, u), side < 0
            );
        }
        for (int k = 0; k < 4; ++k) {
            float u = float(k) / 3.0f;
            float pr = lerpf(82.0f, 62.0f, u) * kPi / 180.0f;
            float yr = sx * lerpf(1.0f, 7.0f, u) * kPi / 180.0f;
            Vec3 root = {sx * lerpf(0.002f, 0.010f, u), lerpf(0.140f, 0.134f, u), lerpf(0.330f, 0.318f, u)};
            Vec3 flow = normalize({std::sin(yr) * std::cos(pr), std::cos(yr) * std::cos(pr), std::sin(pr)});
            Vec3 archNrm = normalize({sx * lerpf(0.14f, 0.28f, u), -0.70f, 0.68f});
            Vec3 bodyNrm = normalize({sx * 0.30f, -0.30f, 0.88f});
            emitFeather(
                out, L3, SICKLE, root, flow, archNrm, bodyNrm,
                0.01f, sx * lerpf(0.04f, 0.09f, u),
                lerpf(0.74f, 0.62f, u), lerpf(3.45f, 3.25f, u),
                0.020f, 0.000f, {0.22f, 0.34f, 0.36f}, 0.0f, 0.99f, 0.72f,
                522.0f + rng.range(-12.0f, 12.0f), lerpf(1.82f, 1.52f, u), side < 0
            );
        }
    }
}

inline IntegratedSceneR7 build_integrated_rooster_r7(uint32_t seed = 0xA7E2A707u) {
    IntegratedSceneR7 scene;
    appendUndercoatBodyCore(scene.opaqueMesh);
    aethera::r7::worker_e::detail::appendHighResComb(scene.opaqueMesh);
    aethera::r7::worker_e::detail::appendHeadSkinAndWattles(scene.opaqueMesh);
    aethera::r7::worker_e::detail::appendRealEyeAndEyelids(scene.opaqueMesh, scene.corneaMesh);
    aethera::r7::worker_e::detail::appendSculptedBeakWithNostrils(scene.opaqueMesh);
    aethera::r7::worker_e::detail::appendDetailedLegAndFoot(scene.opaqueMesh, -1);
    aethera::r7::worker_e::detail::appendDetailedLegAndFoot(scene.opaqueMesh, +1);
    scene.groundMesh = buildGroundDiscR7();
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
