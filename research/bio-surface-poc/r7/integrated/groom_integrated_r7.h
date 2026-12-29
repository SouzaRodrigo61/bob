#pragma once
// Aethera Bio-Surface R7 — Onda 3 Integrated Layer 3 Soft Embedded-Root Plumage
// Golden-angle jittered placement (ZERO horizontal grids/rows!), roots buried -3..-5mm
// INSIDE the body mesh emerging at 8..16 deg following gravity & anatomical flow.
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
    const float golden = 2.39996323f; // Golden-angle phyllotaxis -> zero horizontal grid lines!

    // 3A. Continuous Scale-Gradient Crown, Nape & Cheek Micro-Feathers (8% -> 18% -> 45% -> 100%)
    // Wraps organically around comb front/back base & cheek (ZERO beige sticker, ZERO vertical wall!)
    const int nHead = 460;
    for (int i = 0; i < nHead; ++i) {
        float u = (float(i) + rng.range(0.1f, 0.9f)) / float(nHead);
        float vr = lerpf(0.035f, 0.22f, u);
        float ang = std::fmod(float(i) * golden + rng.range(-0.18f, 0.18f), kTwoPi);
        SurfaceSample s = envBody.eval(vr, ang);
        // Tighter facial clearance around eye/beak/wattle, allowing micro-feathers right up to comb & cheek!
        if (s.pos.y < -0.120f && s.pos.z > 0.445f) continue;
        if (s.pos.y < -0.105f && s.pos.z > 0.415f && s.pos.z < 0.474f && std::abs(s.pos.x) < 0.020f) continue;
        if (s.pos.y < -0.102f && s.pos.z > 0.466f && s.pos.z < 0.487f && std::abs(s.pos.x) > 0.011f) continue;
        if (s.pos.y < -0.068f && s.pos.z > 0.496f && std::abs(s.pos.x) < 0.008f) continue;

        float tHead = smoothstep(0.035f, 0.22f, vr);
        // Continuous biological scale gradient from 8% filoplumes near face to 48% crown/nape feathers
        float faceDist = clampf((s.pos.y + 0.120f) / 0.055f, 0.0f, 1.0f);
        float scaleGrad = lerpf(0.09f, 0.48f, smoothstep(0.0f, 1.0f, tHead * 0.65f + faceDist * 0.35f));
        Vec3 rawFlow = (std::sin(ang) > 0.0f) ? Vec3{0.0f, 0.68f, -0.73f} : Vec3{0.0f, 0.32f, -0.95f};
        Vec3 flow = projectFlow(rawFlow, s.normal, s.tang);

        float lenS = scaleGrad * rng.range(0.68f, 1.12f);
        float widS = lerpf(0.22f, 0.66f, tHead) * rng.range(0.85f, 1.15f);
        Vec3 tint = lerp3({0.46f, 0.11f, 0.020f}, {0.88f, 0.34f, 0.065f}, tHead);
        emitFeather(
            out, L3, HACKLE, s.pos, flow, s.normal, s.normal,
            lerpf(0.11f, 0.16f, tHead), rng.range(-0.07f, 0.07f),
            lenS, widS, 0.001f, -0.0024f, tint, 0.0f, 0.96f, -1.0f, 0.0f, +0.09f
        );
    }

    // 3B. Silky Lanceolate Neck Hackle Cape (ZERO horizontal collar, +-35% length jitter!)
    // Roots buried -3.5mm inside neck, emerging at 9..14 deg and interleaving organically over upper chest!
    const int nHackles = 1280;
    for (int i = 0; i < nHackles; ++i) {
        float u = (float(i) + rng.range(0.1f, 0.9f)) / float(nHackles);
        float vr = lerpf(0.14f, 0.50f, u);
        float neckT = (vr - 0.14f) / (0.50f - 0.14f);
        float ang = std::fmod(float(i) * golden + rng.range(-0.20f, 0.20f), kTwoPi);
        SurfaceSample s = envBody.eval(vr, ang);
        if (isBareFaceZone(s.pos)) continue;

        float sa = std::sin(ang);
        // Organic ragged interleaving collar: ventral hackles taper probabilistically over vr=0.33..0.48!
        if (sa < -0.10f) {
            float keepProb = 1.0f - smoothstep(0.32f, 0.48f, vr);
            if (rng.next01() > keepProb) continue;
        }

        Vec3 rawFlow = (sa > 0.15f) ? Vec3{0.0f, 0.40f, -0.92f}
                     : (sa < -0.25f) ? Vec3{0.0f, 0.16f, -0.98f} : Vec3{0.0f, 0.28f, -0.96f};
        Vec3 flow = projectFlow(rawFlow, s.normal, s.tang);

        float dorsalBoost = lerpf(0.82f, 1.24f, clampf(sa * 0.5f + 0.5f, 0.0f, 1.0f));
        // Strong +-35% length jitter so golden tips cascade raggedly over the dark breast (ref_rooster_adult.jpg!)
        float lenS = lerpf(0.42f, 1.12f, smoothstep(0.0f, 0.85f, neckT)) * dorsalBoost * rng.range(0.66f, 1.34f);
        float widS = lerpf(0.56f, 0.84f, neckT) * rng.range(0.82f, 1.18f);

        float jv = rng.range(-0.05f, 0.05f);
        Vec3 cUpper = {0.82f, 0.24f, 0.045f};
        Vec3 cMid   = {1.06f, 0.56f, 0.115f};
        Vec3 cLower = {0.92f, 0.34f, 0.065f};
        Vec3 tint = (neckT < 0.55f) ? lerp3(cUpper, cMid, neckT / 0.55f)
                                    : lerp3(cMid, cLower, (neckT - 0.55f) / 0.45f);
        tint += Vec3{jv, jv * 0.45f, jv * 0.10f};

        float lift = lerpf(0.15f, 0.22f, neckT); // 8.5..12.6 deg smooth emergence from buried root!
        emitFeather(
            out, L3, HACKLE, s.pos, flow, s.normal, s.normal,
            lift, rng.range(-0.08f, 0.08f),
            lenS, widS, 0.002f, -0.0024f,
            tint, 0.0f, lerpf(0.93f, 1.00f, 1.0f - neckT * 0.14f), -1.0f, 0.0f, lerpf(0.08f, 0.14f, neckT)
        );
    }

    // 3C. Organic Jittered Velvet Obsidian-Petrol Breast & Belly (ZERO grid rows, ZERO gray hole, ZERO sawtooth!)
    const int nBreast = 1320;
    for (int i = 0; i < nBreast; ++i) {
        float u = (float(i) + rng.range(0.1f, 0.9f)) / float(nBreast);
        float vr = lerpf(0.40f, 0.94f, u);
        float ang = std::fmod(float(i) * golden + rng.range(-0.22f, 0.22f), kTwoPi);
        float sa = std::sin(ang);
        if (sa > 0.26f) continue;

        SurfaceSample s = envBody.eval(vr, ang);
        Vec3 rawFlow = (vr < 0.62f)
            ? Vec3{0.0f, lerpf(0.36f, 0.74f, (vr - 0.40f) / 0.22f), lerpf(-0.93f, -0.67f, (vr - 0.40f) / 0.22f)}
            : Vec3{0.0f, 0.86f, lerpf(-0.50f, 0.06f, smoothstep(0.68f, 0.94f, vr))};
        Vec3 flow = projectFlow(rawFlow, s.normal, s.tang);

        float upperBreast = smoothstep(0.62f, 0.42f, vr) * smoothstep(-0.95f, -0.10f, sa);
        float jv = rng.range(-0.025f, 0.025f);
        Vec3 darkSilk  = {0.20f + jv, 0.24f + jv, 0.30f + jv};
        Vec3 warmLaced = {0.62f + jv, 0.38f + jv * 0.4f, 0.20f};
        Vec3 tint = lerp3(darkSilk, warmLaced, upperBreast);

        float lenS = lerpf(0.88f, 1.18f, smoothstep(0.40f, 0.75f, vr)) * rng.range(0.78f, 1.24f);
        float widS = lerpf(1.18f, 1.44f, smoothstep(0.40f, 0.75f, vr)) * rng.range(0.86f, 1.18f);
        float ao = lerpf(0.86f, 0.99f, clampf(sa * 0.5f + 0.75f, 0.0f, 1.0f));
        // Root buried -2.4mm inside body; emerges smoothly at 10 deg -> ZERO upward calamus spikes & hides Layer 1 down!
        emitFeather(
            out, L3, BREAST, s.pos, flow, s.normal, s.normal,
            0.18f, rng.range(-0.07f, 0.07f),
            lenS, widS, 0.002f, -0.0024f,
            tint, 0.0f, ao, lerpf(0.16f, 0.26f, upperBreast), 495.0f, +0.08f
        );
    }

    // 3D. Upper Back (Deep Mahogany) & Long Silky Gravity-Draped Saddle Hackles (ZERO spiky comb!)
    const int nBack = 260;
    for (int i = 0; i < nBack; ++i) {
        float u = (float(i) + rng.range(0.1f, 0.9f)) / float(nBack);
        float vr = lerpf(0.45f, 0.68f, u);
        float ang = lerpf(0.10f * kPi, 0.90f * kPi, rng.next01());
        SurfaceSample s = envBody.eval(vr, ang);
        Vec3 flow = projectFlow({0.0f, 0.92f, -0.38f}, s.normal, s.tang);
        float jv = rng.range(-0.03f, 0.03f);
        Vec3 tint = {0.42f + jv, 0.11f + jv * 0.2f, 0.032f};
        emitFeather(
            out, L3, COVERT, s.pos, flow, s.normal, s.normal,
            0.17f, rng.range(-0.07f, 0.07f),
            rng.range(0.85f, 1.22f), rng.range(1.05f, 1.32f),
            0.002f, -0.0035f, tint, 0.0f, 0.96f, 0.08f, 520.0f, +0.08f
        );
    }

    // Saddle hackles: long, slender, silky burnt-copper strands draping DOWNWARD with gravity over rear flanks!
    const int nSaddle = 640;
    for (int i = 0; i < nSaddle; ++i) {
        float u = (float(i) + rng.range(0.1f, 0.9f)) / float(nSaddle);
        float vr = lerpf(0.62f, 0.90f, u);
        float sadT = (vr - 0.62f) / (0.90f - 0.62f);
        float ang = lerpf(0.06f * kPi, 0.94f * kPi, std::fmod(float(i) * 0.6180339f + rng.range(-0.08f, 0.08f) + 1.0f, 1.0f));
        SurfaceSample s = envBody.eval(vr, ang);

        float sideMag = std::abs(std::cos(ang));
        float sx = (std::cos(ang) >= 0.0f) ? 1.0f : -1.0f;
        // Strong downward gravity drape over rear flank & upper thigh!
        Vec3 rawFlow = {
            -sx * 0.10f * sideMag,
            lerpf(0.68f, 0.28f, sideMag),
            lerpf(-0.73f, -0.95f, sideMag)
        };
        Vec3 flow = projectFlow(rawFlow, s.normal, s.tang);

        float jv = rng.range(-0.04f, 0.04f);
        Vec3 tint = lerp3({0.64f, 0.16f, 0.028f}, {0.82f, 0.28f, 0.048f}, sadT) + Vec3{jv, jv * 0.25f, 0.0f};
        float lenS = lerpf(0.88f, 1.28f, sadT) * rng.range(0.72f, 1.30f);
        float widS = rng.range(0.54f, 0.74f); // Slender silky strands, NOT chunky orange spikes!
        emitFeather(
            out, L3, SADDLE, s.pos, flow, s.normal, s.normal,
            0.16f, rng.range(-0.07f, 0.07f),
            lenS, widS, 0.002f, -0.0035f,
            tint, 0.0f, 0.96f, -1.0f, 0.0f, +0.20f
        );
    }

    // 3E. Folded Wings: Deep Mahogany Coverts + Organic Iridescent Petrol-Teal Bar + Cinnamon Primaries
    for (int side : {-1, 1}) {
        float sx = float(side);
        const SplineSurface& wEnv = (side < 0) ? envWingL : envWingR;
        const int nCov = 240;
        for (int i = 0; i < nCov; ++i) {
            float u = (float(i) + rng.range(0.1f, 0.9f)) / float(nCov);
            float v = lerpf(0.05f, 0.80f, u);
            float aFrac = std::fmod(float(i) * 0.6180339f + rng.range(-0.06f, 0.06f) + 1.0f, 1.0f);
            float ang = (side > 0) ? lerpf(-0.34f * kPi, 0.44f * kPi, aFrac) : lerpf(0.56f * kPi, 1.34f * kPi, aFrac);
            SurfaceSample s = wEnv.eval(v, ang);
            Vec3 flow = projectFlow({-sx * 0.24f, 0.93f, -0.26f}, s.normal, s.tang);

            // Organic feathered iridescent petrol-teal wing bar (soft jittered band, NEVER flat blue oval!)
            float barProb = smoothstep(0.32f, 0.44f, v) * (1.0f - smoothstep(0.64f, 0.76f, v))
                          * (1.0f - smoothstep(0.32f, 0.52f, aFrac));
            bool isWingBar = (barProb > rng.range(0.25f, 0.78f));
            Vec3 tint;
            float tintBlend = 0.0f, iridOv = 0.10f, filmNm = 520.0f;
            if (isWingBar) {
                tint = {0.008f, 0.024f, 0.038f}; // Deep dark petrol-teal matching ref_rooster_adult.jpg
                tintBlend = 0.74f;
                iridOv = 0.66f;
                filmNm = 468.0f;
            } else {
                float jv = rng.range(-0.03f, 0.03f);
                tint = {0.36f + jv, 0.088f + jv * 0.18f, 0.026f}; // Deep rich mahogany-chestnut!
            }
            emitFeather(
                out, L3, COVERT, s.pos, flow, s.normal, s.normal,
                0.17f, rng.range(-0.06f, 0.06f),
                lerpf(0.72f, 1.04f, v) * rng.range(0.84f, 1.18f),
                lerpf(0.92f, 1.18f, v) * rng.range(0.86f, 1.16f),
                0.002f, -0.0038f, tint, tintBlend, 0.95f, iridOv, filmNm, +0.07f, side < 0
            );
        }
        for (int k = 0; k < 12; ++k) {
            float u = float(k) / 11.0f;
            float v = lerpf(0.26f, 0.76f, u);
            float ang = (side > 0) ? (-0.28f * kPi) : (1.28f * kPi);
            SurfaceSample s = wEnv.eval(v, ang);
            Vec3 flow = normalize({-sx * lerpf(0.22f, 0.34f, u), 0.93f, lerpf(-0.22f, -0.04f, u)});
            Vec3 nrm  = normalize({sx * 0.92f, 0.10f, -0.35f});
            Vec3 tint = lerp3({0.58f, 0.25f, 0.085f}, {0.42f, 0.18f, 0.062f}, u); // Warm cinnamon-brown primaries
            emitFeather(
                out, L3, PRIMARY, s.pos, flow, nrm, s.normal,
                0.10f, sx * 0.05f,
                lerpf(0.62f, 0.78f, u), lerpf(1.06f, 0.94f, u),
                0.012f, -0.0025f, tint, 0.0f, 0.94f, 0.05f, 500.0f, +0.06f, side < 0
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
            // Continuous scale gradient down to tiny hock cuff feathers (100% -> 22%)
            float taper = lerpf(0.95f, 0.22f, smoothstep(0.10f, 0.96f, v));
            Vec3 tint = {0.18f, 0.19f, 0.22f};
            emitFeather(
                out, L3, BREAST, s.pos, flow, s.normal, s.normal,
                lerpf(0.17f, 0.12f, v), rng.range(-0.07f, 0.07f),
                taper * rng.range(0.84f, 1.18f), taper * rng.range(1.08f, 1.28f),
                0.002f * taper, -0.0032f * taper, tint, 0.0f, 0.92f, 0.06f, 495.0f, +0.08f
            );
        }
    }

    // 3G. Lush Broad Overlapping Velvet Emerald-Black Tail Ribbons (2.5x-3.2x wider, ZERO broom needles!)
    for (int side : {-1, 1}) {
        float sx = float(side);
        for (int k = 0; k < 10; ++k) {
            float u = float(k) / 9.0f;
            float pr = lerpf(48.0f, -2.0f, u) * kPi / 180.0f;
            float yr = sx * lerpf(2.2f, 12.5f, u) * kPi / 180.0f;
            Vec3 root = {sx * lerpf(0.003f, 0.025f, u), lerpf(0.146f, 0.134f, u), lerpf(0.332f, 0.284f, u)};
            Vec3 flow = normalize({std::sin(yr) * std::cos(pr), std::cos(yr) * std::cos(pr), std::sin(pr)});
            Vec3 tentNrm = normalize({sx * 0.72f, -0.25f, lerpf(0.64f, 0.35f, u)});
            Vec3 bodyNrm = normalize({sx * 0.68f, -0.18f, lerpf(0.70f, 0.20f, u)});
            emitFeather(
                out, L3, RECTRIX, root, flow, tentNrm, bodyNrm,
                0.02f, sx * lerpf(0.10f, 0.02f, u),
                lerpf(1.02f, 0.82f, u) * rng.range(0.96f, 1.04f), lerpf(2.65f, 2.85f, u),
                0.022f, -0.002f, {0.22f, 0.32f, 0.34f}, 0.0f, 0.95f, 0.45f,
                504.0f + rng.range(-12.0f, 12.0f), lerpf(0.62f, 0.34f, u), side < 0
            );
        }
        for (int k = 0; k < 14; ++k) {
            float u = float(k) / 13.0f;
            float pr = lerpf(64.0f, 16.0f, u) * kPi / 180.0f;
            float yr = sx * lerpf(2.0f, 14.0f, u) * kPi / 180.0f;
            Vec3 root = {sx * lerpf(0.003f, 0.022f, u), lerpf(0.142f, 0.128f, u), lerpf(0.330f, 0.288f, u)};
            Vec3 flow = normalize({std::sin(yr) * std::cos(pr), std::cos(yr) * std::cos(pr), std::sin(pr)});
            Vec3 archNrm = normalize({sx * lerpf(0.28f, 0.54f, u), -0.58f, lerpf(0.76f, 0.56f, u)});
            Vec3 bodyNrm = normalize({sx * 0.52f, -0.25f, 0.80f});
            emitFeather(
                out, L3, SICKLE, root, flow, archNrm, bodyNrm,
                0.02f, sx * lerpf(0.08f, 0.16f, u),
                lerpf(1.10f, 0.80f, u) * rng.range(0.95f, 1.05f), lerpf(2.90f, 3.10f, u),
                0.022f, -0.001f, {0.22f, 0.34f, 0.36f}, 0.0f, 0.97f, 0.68f,
                516.0f + rng.range(-16.0f, 16.0f), lerpf(1.04f, 0.72f, u), side < 0
            );
        }
        for (int k = 0; k < 8; ++k) {
            float u = float(k) / 7.0f;
            float pr = lerpf(72.0f, 48.0f, u) * kPi / 180.0f;
            float yr = sx * lerpf(1.0f, 8.5f, u) * kPi / 180.0f;
            Vec3 root = {sx * lerpf(0.002f, 0.012f, u), lerpf(0.144f, 0.138f, u), lerpf(0.334f, 0.322f, u)};
            Vec3 flow = normalize({std::sin(yr) * std::cos(pr), std::cos(yr) * std::cos(pr), std::sin(pr)});
            Vec3 archNrm = normalize({sx * lerpf(0.16f, 0.32f, u), -0.68f, 0.70f});
            Vec3 bodyNrm = normalize({sx * 0.32f, -0.30f, 0.88f});
            emitFeather(
                out, L3, SICKLE, root, flow, archNrm, bodyNrm,
                0.01f, sx * lerpf(0.05f, 0.11f, u),
                lerpf(1.32f, 1.08f, u), lerpf(3.20f, 2.95f, u),
                0.024f, 0.000f, {0.24f, 0.36f, 0.38f}, 0.0f, 0.99f, 0.78f,
                522.0f + rng.range(-14.0f, 14.0f), lerpf(1.28f, 1.02f, u), side < 0
            );
        }
    }
}

inline IntegratedSceneR7 build_integrated_rooster_r7(uint32_t seed = 0xA7E2A707u) {
    IntegratedSceneR7 scene;
    // 1. Continuous plumulaceous undercoat body core (torso/neck/wings/thighs)
    appendUndercoatBodyCore(scene.opaqueMesh);
    // 2. Worker E high-res head/comb/wattles/corneal eye/beak/nostrils/scaled legs (NO beige cheek sticker!)
    aethera::r7::worker_e::detail::appendHighResComb(scene.opaqueMesh);
    aethera::r7::worker_e::detail::appendHeadSkinAndWattles(scene.opaqueMesh);
    aethera::r7::worker_e::detail::appendRealEyeAndEyelids(scene.opaqueMesh, scene.corneaMesh);
    aethera::r7::worker_e::detail::appendSculptedBeakWithNostrils(scene.opaqueMesh);
    aethera::r7::worker_e::detail::appendDetailedLegAndFoot(scene.opaqueMesh, -1);
    aethera::r7::worker_e::detail::appendDetailedLegAndFoot(scene.opaqueMesh, +1);
    // 3. Ground disc
    scene.groundMesh = buildGroundDiscR7();
    // 4. Embedded-root gravity-draped 3-layer plumage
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
