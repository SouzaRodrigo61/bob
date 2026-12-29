#pragma once
// Aethera Bio-Surface R7 — Worker C: Layered Anatomical Grooming (Gate G3)
// Public entrypoint header (includes groom_r7_core.h & groom_r7_underlayers.h).
// License: MIT
#include "groom_r7_underlayers.h"

namespace aethera::r7::groom {
namespace detail {

inline void populateLayer3Outer(
    GroomDataR7& out, const SplineSurface& envBody,
    const SplineSurface& envWingL, const SplineSurface& envWingR,
    const SplineSurface& envThighL, const SplineSurface& envThighR,
    RngR7& rng
) {
    constexpr uint32_t L3 = 3;
    constexpr uint32_t BREAST  = 0;
    constexpr uint32_t HACKLE  = 1;
    constexpr uint32_t SADDLE  = 2;
    constexpr uint32_t COVERT  = 3;
    constexpr uint32_t PRIMARY = 4;
    constexpr uint32_t SICKLE  = 5;
    constexpr uint32_t RECTRIX = 6;

    // ------------------------------------------------------------------------
    // 3A. Head Crown, Nape & Cheek Micro-Feathers (tightly hugging skull around comb/eyes)
    // ------------------------------------------------------------------------
    const int headRings = 12;
    for (int r = 0; r < headRings; ++r) {
        float vr = lerpf(0.055f, 0.21f, float(r) / float(headRings - 1));
        int count = 26;
        for (int j = 0; j < count; ++j) {
            float ang = ((float(j) + ((r & 1) ? 0.5f : 0.0f)) / float(count)) * kTwoPi;
            SurfaceSample s = envBody.eval(vr, ang);
            if (isBareFaceZone(s.pos)) continue;

            float tHead = smoothstep(0.05f, 0.21f, vr);
            float cheekTight = 1.0f - 0.32f * std::abs(std::cos(ang)) * (1.0f - tHead);
            Vec3 rawFlow = (std::sin(ang) > 0.0f) ? Vec3{0.0f, 0.82f, -0.57f} : Vec3{0.0f, 0.48f, -0.88f};
            Vec3 flow = projectFlow(rawFlow, s.normal, s.tang);

            float lenS = lerpf(0.22f, 0.46f, tHead) * cheekTight * rng.range(0.92f, 1.08f);
            float widS = lerpf(0.46f, 0.86f, tHead) * rng.range(0.92f, 1.08f);
            Vec3 tint = lerp3({1.02f, 0.34f, 0.08f}, {1.10f, 0.58f, 0.16f}, tHead);
            emitFeather(
                out, L3, HACKLE, s.pos, flow, s.normal, s.normal,
                0.065f, rng.range(-0.05f, 0.05f),
                lenS, widS, 0.005f, -0.0015f, tint, 0.0f, 0.96f, -1.0f, 0.0f, -0.22f
            );
        }
    }

    // ------------------------------------------------------------------------
    // 3B. Neck Hackle Cape (cascading golden-copper lanceolate plumes, 360 deg!)
    // Negative extraArch (-0.28) keeps tips riding cleanly outside lower rows
    // with ZERO exposed gray roots and ZERO stray spikes piercing the chest!
    // ------------------------------------------------------------------------
    const int hackleRings = 26;
    for (int r = 0; r < hackleRings; ++r) {
        float vr = lerpf(0.15f, 0.48f, float(r) / float(hackleRings - 1));
        float neckT = (vr - 0.15f) / (0.48f - 0.15f);
        int count = int(lerpf(32.0f, 48.0f, neckT));
        for (int j = 0; j < count; ++j) {
            float ang = ((float(j) + ((r & 1) ? 0.5f : 0.0f) + rng.range(-0.14f, 0.14f)) / float(count)) * kTwoPi;
            SurfaceSample s = envBody.eval(vr, ang);
            if (isBareFaceZone(s.pos)) continue;

            float sa = std::sin(ang);
            // Stop anterior-ventral hackles cleanly at the golden collar so ZERO spikes poke into mid-chest!
            if (vr > 0.39f && sa < -0.15f) continue;

            Vec3 rawFlow = (sa > 0.15f) ? Vec3{0.0f, 0.48f, -0.88f}
                         : (sa < -0.25f) ? Vec3{0.0f, 0.16f, -0.98f}
                         : Vec3{0.0f, 0.32f, -0.95f};
            Vec3 flow = projectFlow(rawFlow, s.normal, s.tang);

            float dorsalBoost = lerpf(0.76f, 1.16f, clampf(sa * 0.5f + 0.5f, 0.0f, 1.0f));
            float lenS = lerpf(0.48f, 1.02f, smoothstep(0.0f, 0.88f, neckT)) * dorsalBoost * rng.range(0.93f, 1.07f);
            float widS = lerpf(0.88f, 1.24f, neckT) * rng.range(0.92f, 1.08f);

            // Authentic ref_rooster_adult.jpg rich golden-copper hackle gradient!
            float jv = rng.range(-0.04f, 0.04f);
            Vec3 cUpper = {1.06f, 0.40f, 0.10f};
            Vec3 cMid   = {1.16f, 0.72f, 0.20f};
            Vec3 cLower = {1.04f, 0.44f, 0.11f};
            Vec3 tint = (neckT < 0.55f) ? lerp3(cUpper, cMid, neckT / 0.55f)
                                        : lerp3(cMid, cLower, (neckT - 0.55f) / 0.45f);
            tint += Vec3{jv, jv * 0.45f, jv * 0.10f};

            // Upper rows ride slightly outside lower rows; negative extraArch keeps tips flush on outside!
            float lift = lerpf(0.09f, 0.13f, neckT);
            float tuck = lerpf(0.0015f, -0.0045f, neckT);
            float ao   = lerpf(0.94f, 1.00f, 1.0f - neckT * 0.18f);

            emitFeather(
                out, L3, HACKLE, s.pos, flow, s.normal, s.normal,
                lift, rng.range(-0.06f, 0.06f),
                lenS, widS, 0.011f * lerpf(0.5f, 1.0f, neckT), tuck,
                tint, 0.0f, ao, -1.0f, 0.0f, -0.28f
            );
        }
    }

    // ------------------------------------------------------------------------
    // 3C. Outer Breast, Belly & Underbody Contour Feathers (deep velvet charcoal-black
    //     with warm bronze-copper upper-breast lacing matching ref_rooster_adult.jpg!)
    // ------------------------------------------------------------------------
    const int breastRings = 28;
    for (int r = 0; r < breastRings; ++r) {
        float vr = lerpf(0.43f, 0.94f, float(r) / float(breastRings - 1));
        int count = 38;
        for (int j = 0; j < count; ++j) {
            float ang = ((float(j) + ((r & 1) ? 0.5f : 0.0f) + rng.range(-0.12f, 0.12f)) / float(count)) * kTwoPi;
            float sa = std::sin(ang);
            if (sa > 0.20f) continue;

            SurfaceSample s = envBody.eval(vr, ang);
            Vec3 rawFlow = (vr < 0.62f)
                ? Vec3{0.0f, lerpf(0.42f, 0.78f, (vr - 0.43f) / 0.19f), lerpf(-0.90f, -0.62f, (vr - 0.43f) / 0.19f)}
                : Vec3{0.0f, 0.90f, lerpf(-0.42f, 0.10f, smoothstep(0.68f, 0.94f, vr))};
            Vec3 flow = projectFlow(rawFlow, s.normal, s.tang);

            float upperBreast = smoothstep(0.66f, 0.45f, vr) * smoothstep(-0.95f, -0.15f, sa);
            float jv = rng.range(-0.03f, 0.03f);
            Vec3 darkCharcoal = {0.42f + jv, 0.44f + jv, 0.50f + jv};
            Vec3 warmLaced    = {0.94f + jv, 0.68f + jv * 0.4f, 0.44f};
            Vec3 tint = lerp3(darkCharcoal, warmLaced, upperBreast);

            float lenS = lerpf(0.95f, 1.18f, smoothstep(0.43f, 0.75f, vr)) * rng.range(0.92f, 1.08f);
            float widS = lerpf(1.16f, 1.36f, smoothstep(0.43f, 0.75f, vr)) * rng.range(0.92f, 1.08f);

            float ao = lerpf(0.84f, 0.99f, clampf(sa * 0.5f + 0.75f, 0.0f, 1.0f));
            emitFeather(
                out, L3, BREAST, s.pos, flow, s.normal, s.normal,
                0.12f, rng.range(-0.05f, 0.05f),
                lenS, widS, 0.011f, -0.0035f,
                tint, 0.0f, ao, lerpf(0.12f, 0.24f, upperBreast), 495.0f, -0.20f
            );
        }
    }

    // ------------------------------------------------------------------------
    // 3D. Upper Back (Deep Mahogany) & Cascading Fiery Copper Saddle Hackles
    // ------------------------------------------------------------------------
    const int backRings = 12;
    for (int r = 0; r < backRings; ++r) {
        float vr = lerpf(0.46f, 0.68f, float(r) / float(backRings - 1));
        int count = 20;
        for (int j = 0; j < count; ++j) {
            float aFrac = (float(j) + ((r & 1) ? 0.5f : 0.0f)) / float(count);
            float ang = lerpf(0.12f * kPi, 0.88f * kPi, aFrac);
            SurfaceSample s = envBody.eval(vr, ang);
            Vec3 flow = projectFlow({0.0f, 0.95f, -0.30f}, s.normal, s.tang);

            float jv = rng.range(-0.04f, 0.04f);
            Vec3 tint = {0.86f + jv, 0.34f + jv * 0.25f, 0.14f};
            emitFeather(
                out, L3, COVERT, s.pos, flow, s.normal, s.normal,
                0.12f, rng.range(-0.05f, 0.05f),
                rng.range(0.95f, 1.15f), rng.range(1.10f, 1.28f),
                0.011f, -0.0040f, tint, 0.0f, 0.96f, 0.10f, 520.0f, -0.22f
            );
        }
    }

    // Cascading Saddle Hackles (rich fiery burnt-copper, sleekly hugging flank — zero tutu flare!)
    const int saddleRings = 16;
    for (int r = 0; r < saddleRings; ++r) {
        float vr = lerpf(0.64f, 0.91f, float(r) / float(saddleRings - 1));
        float sadT = (vr - 0.64f) / (0.91f - 0.64f);
        int count = 26;
        for (int j = 0; j < count; ++j) {
            float aFrac = (float(j) + ((r & 1) ? 0.5f : 0.0f)) / float(count);
            float ang = lerpf(0.10f * kPi, 0.90f * kPi, aFrac);
            SurfaceSample s = envBody.eval(vr, ang);

            float sideMag = std::abs(std::cos(ang));
            float sx = (std::cos(ang) >= 0.0f) ? 1.0f : -1.0f;
            Vec3 rawFlow = {
                -sx * 0.24f * sideMag,
                lerpf(0.84f, 0.48f, sideMag),
                lerpf(-0.54f, -0.84f, sideMag)
            };
            Vec3 flow = projectFlow(rawFlow, s.normal, s.tang);

            float jv = rng.range(-0.04f, 0.04f);
            Vec3 tint = lerp3({0.90f, 0.28f, 0.06f}, {1.00f, 0.42f, 0.09f}, sadT) + Vec3{jv, jv * 0.30f, 0.0f};
            float lenS = lerpf(0.74f, 0.92f, sadT) * rng.range(0.93f, 1.07f);
            float widS = rng.range(1.02f, 1.22f);

            // Hug flank tightly: low lift (0.10) + negative extraArch (-0.36) eliminates upward tuft at tail base!
            emitFeather(
                out, L3, SADDLE, s.pos, flow, s.normal, s.normal,
                0.10f, rng.range(-0.05f, 0.05f),
                lenS, widS, 0.014f, -0.0055f,
                tint, 0.0f, 0.96f, -1.0f, 0.0f, -0.36f
            );
        }
    }

    // ------------------------------------------------------------------------
    // 3E. Outer Folded Wings (Mahogany Bow + Iridescent Teal Wing Bar + Chestnut Primaries)
    // Sleekly tucked against flank — ZERO lateral bulge in front view!
    // ------------------------------------------------------------------------
    for (int side : {-1, 1}) {
        float sx = float(side);
        const SplineSurface& wEnv = (side < 0) ? envWingL : envWingR;

        const int covRings = 14;
        for (int r = 0; r < covRings; ++r) {
            float v = lerpf(0.05f, 0.78f, float(r) / float(covRings - 1));
            int count = 13;
            for (int j = 0; j < count; ++j) {
                float aFrac = (float(j) + ((r & 1) ? 0.5f : 0.0f)) / float(count);
                float ang = (side > 0)
                    ? lerpf(-0.32f * kPi, 0.42f * kPi, aFrac)
                    : lerpf( 0.58f * kPi, 1.32f * kPi, aFrac);
                SurfaceSample s = wEnv.eval(v, ang);

                Vec3 flow = projectFlow({-sx * 0.28f, 0.93f, -0.24f}, s.normal, s.tang);

                // Crisp iridescent blue-teal secondary covert wing bar (matches ref_rooster_adult.jpg!)
                bool isWingBar = (v > 0.36f && v < 0.72f && aFrac < 0.44f);
                Vec3 tint;
                float tintBlend = 0.0f;
                float iridOv = 0.12f;
                float filmNm = 520.0f;
                float extraOut = 0.0f;
                if (isWingBar) {
                    tint = {0.014f, 0.046f, 0.095f};
                    tintBlend = 0.82f;
                    iridOv = 0.78f;
                    filmNm = 458.0f;
                    extraOut = 0.0025f;
                } else {
                    float jv = rng.range(-0.04f, 0.04f);
                    tint = {0.86f + jv, 0.32f + jv * 0.22f, 0.12f};
                }

                float lenS = lerpf(0.72f, 0.98f, v) * rng.range(0.94f, 1.06f);
                float widS = lerpf(0.92f, 1.12f, v) * rng.range(0.94f, 1.06f);
                emitFeather(
                    out, L3, COVERT, s.pos, flow, s.normal, s.normal,
                    0.12f, rng.range(-0.04f, 0.04f),
                    lenS, widS, 0.011f, -0.0070f + extraOut,
                    tint, tintBlend, 0.95f, iridOv, filmNm, -0.20f, side < 0
                );
            }
        }

        const int numFlights = 11;
        for (int k = 0; k < numFlights; ++k) {
            float u = float(k) / float(numFlights - 1);
            float v = lerpf(0.28f, 0.74f, u);
            float ang = (side > 0) ? (-0.28f * kPi) : (1.28f * kPi);
            SurfaceSample s = wEnv.eval(v, ang);

            Vec3 flow = normalize({-sx * lerpf(0.26f, 0.38f, u), 0.93f, lerpf(-0.18f, 0.02f, u)});
            Vec3 nrm  = normalize({sx * 0.92f, 0.10f, -0.35f});
            Vec3 tint = lerp3({1.22f, 0.72f, 0.34f}, {0.86f, 0.50f, 0.24f}, u);

            emitFeather(
                out, L3, PRIMARY, s.pos, flow, nrm, s.normal,
                0.06f, sx * 0.06f,
                lerpf(0.58f, 0.74f, u), lerpf(1.00f, 0.88f, u),
                0.028f, -0.006f, tint, 0.0f, 0.94f, 0.05f, 500.0f, -0.10f, side < 0
            );
        }
    }

    // ------------------------------------------------------------------------
    // 3F. Outer Thigh Contour ("Pantaloons" down to hock cuff)
    // ------------------------------------------------------------------------
    for (int side : {-1, 1}) {
        const SplineSurface& tEnv = (side < 0) ? envThighL : envThighR;
        const int rings = 9;
        for (int r = 0; r < rings; ++r) {
            float v = lerpf(0.10f, 0.86f, float(r) / float(rings - 1));
            int count = (r < 5) ? 18 : 14;
            for (int j = 0; j < count; ++j) {
                float ang = ((float(j) + ((r & 1) ? 0.5f : 0.0f)) / float(count)) * kTwoPi;
                SurfaceSample s = tEnv.eval(v, ang);
                Vec3 flow = projectFlow({0.0f, 0.24f, -0.97f}, s.normal, s.tang);
                float taper = lerpf(0.92f, 0.46f, v);
                Vec3 tint = {0.42f, 0.44f, 0.48f};
                emitFeather(
                    out, L3, BREAST, s.pos, flow, s.normal, s.normal,
                    0.12f, rng.range(-0.05f, 0.05f),
                    taper * rng.range(0.92f, 1.06f), taper * rng.range(1.04f, 1.18f),
                    0.008f * taper, -0.0035f * taper, tint, 0.0f, 0.92f, 0.08f, 495.0f, -0.18f
                );
            }
        }
    }

    // ------------------------------------------------------------------------
    // 3G. Volumetric Inverted-V Tail (Main Rectrices + Lush Overlapping Crescent Sickles!)
    // Matches ref_rooster_adult.jpg & Target Plumage Silhouette Envelope:
    //   Dense velvety dark iridescent blue-green plume arching gracefully up, back & down!
    // ------------------------------------------------------------------------
    // 1) Main Tail Rectrices (18 broad stiff feathers = 9 per side in clean inverted-V tent!)
    for (int side : {-1, 1}) {
        float sx = float(side);
        const int nRect = 9;
        for (int k = 0; k < nRect; ++k) {
            float u = float(k) / float(nRect - 1);
            float pitchDeg = lerpf(46.0f, -4.0f, u);
            float yawDeg   = sx * lerpf(2.5f, 14.0f, u);
            float pr = pitchDeg * kPi / 180.0f;
            float yr = yawDeg * kPi / 180.0f;

            Vec3 root = {
                sx * lerpf(0.003f, 0.028f, u),
                lerpf(0.150f, 0.136f, u),
                lerpf(0.334f, 0.282f, u)
            };
            Vec3 flow = normalize({std::sin(yr) * std::cos(pr), std::cos(yr) * std::cos(pr), std::sin(pr)});
            Vec3 tentNrm = normalize({sx * 0.72f, -0.25f, lerpf(0.64f, 0.35f, u)});
            Vec3 bodyNrm = normalize({sx * 0.68f, -0.18f, lerpf(0.70f, 0.20f, u)});

            float lenS = lerpf(1.00f, 0.80f, u) * rng.range(0.96f, 1.04f);
            float widS = lerpf(1.38f, 1.48f, u);

            emitFeather(
                out, L3, RECTRIX, root, flow, tentNrm, bodyNrm,
                0.02f, sx * lerpf(0.10f, 0.02f, u),
                lenS, widS, 0.022f, 0.001f,
                {0.62f, 0.70f, 0.72f}, 0.0f, 0.96f, 0.40f, 495.0f + rng.range(-12.0f, 12.0f),
                lerpf(0.48f, 0.25f, u), side < 0
            );
        }
    }

    // 2) Lesser Sickles (28 broad lush arching plumes layering densely over the rectrix fan)
    for (int side : {-1, 1}) {
        float sx = float(side);
        const int nLesser = 14;
        for (int k = 0; k < nLesser; ++k) {
            float u = float(k) / float(nLesser - 1);
            float launchPitchDeg = lerpf(64.0f, 16.0f, u);
            float launchYawDeg   = sx * lerpf(2.5f, 16.0f, u);
            float pr = launchPitchDeg * kPi / 180.0f;
            float yr = launchYawDeg * kPi / 180.0f;

            Vec3 root = {
                sx * lerpf(0.003f, 0.026f, u),
                lerpf(0.144f, 0.130f, u),
                lerpf(0.332f, 0.288f, u)
            };
            Vec3 flow = normalize({std::sin(yr) * std::cos(pr), std::cos(yr) * std::cos(pr), std::sin(pr)});
            Vec3 archNrm = normalize({sx * lerpf(0.28f, 0.56f, u), -0.58f, lerpf(0.76f, 0.56f, u)});
            Vec3 bodyNrm = normalize({sx * 0.52f, -0.25f, 0.80f});

            float lenS = lerpf(1.06f, 0.76f, u) * rng.range(0.92f, 1.06f);
            float widS = lerpf(1.52f, 1.58f, u);
            float extraArch = lerpf(0.92f, 0.62f, u);

            emitFeather(
                out, L3, SICKLE, root, flow, archNrm, bodyNrm,
                0.02f, sx * lerpf(0.08f, 0.18f, u),
                lenS, widS, 0.022f, 0.002f,
                {0.65f, 0.74f, 0.76f}, 0.0f, 0.98f, 0.65f, 512.0f + rng.range(-18.0f, 18.0f),
                extraArch, side < 0
            );
        }
    }

    // 3) Greater Hero Sickles (14 broad dramatic crowning crescent plumes!)
    for (int side : {-1, 1}) {
        float sx = float(side);
        const int nHero = 7;
        for (int k = 0; k < nHero; ++k) {
            float u = float(k) / float(std::max(1, nHero - 1));
            float launchPitchDeg = lerpf(72.0f, 50.0f, u);
            float launchYawDeg   = sx * lerpf(1.2f, 9.5f, u);
            float pr = launchPitchDeg * kPi / 180.0f;
            float yr = launchYawDeg * kPi / 180.0f;

            Vec3 root = {
                sx * lerpf(0.002f, 0.012f, u),
                lerpf(0.146f, 0.140f, u),
                lerpf(0.336f, 0.324f, u)
            };
            Vec3 flow = normalize({std::sin(yr) * std::cos(pr), std::cos(yr) * std::cos(pr), std::sin(pr)});
            Vec3 archNrm = normalize({sx * lerpf(0.16f, 0.34f, u), -0.68f, 0.70f});
            Vec3 bodyNrm = normalize({sx * 0.32f, -0.30f, 0.88f});

            float lenS = lerpf(1.30f, 1.06f, u);
            float widS = lerpf(1.56f, 1.48f, u);
            float extraArch = lerpf(1.16f, 0.94f, u);

            emitFeather(
                out, L3, SICKLE, root, flow, archNrm, bodyNrm,
                0.01f, sx * lerpf(0.05f, 0.12f, u),
                lenS, widS, 0.024f, 0.003f,
                {0.68f, 0.78f, 0.80f}, 0.0f, 1.00f, 0.76f, 518.0f + rng.range(-15.0f, 15.0f),
                extraArch, side < 0
            );
        }
    }
}

} // namespace detail

// ============================================================================
// Main Entry Point: Build Full 3-Layer Anatomical Groom for R7 Rooster
// ============================================================================
inline GroomDataR7 build_rooster_groom_r7(uint32_t seed = 0xA7E2A707u) {
    using namespace detail;
    GroomDataR7 out;
    RngR7 rng(seed);

    SplineSurface bareBody   = makeBareBodySpline();
    SplineSurface envBody    = makeEnvelopeBodySpline();
    SplineSurface envWingL   = makeWingSpline(-1, true);
    SplineSurface envWingR   = makeWingSpline( 1, true);
    SplineSurface bareThighL = makeThighSpline(-1, false);
    SplineSurface bareThighR = makeThighSpline( 1, false);
    SplineSurface envThighL  = makeThighSpline(-1, true);
    SplineSurface envThighR  = makeThighSpline( 1, true);

    populateLayer1Down(out, bareBody, envBody, envWingL, envWingR, bareThighL, bareThighR, envThighL, envThighR, rng);
    populateLayer2Intermediate(out, bareBody, envBody, envWingL, envWingR, envThighL, envThighR, rng);
    populateLayer3Outer(out, envBody, envWingL, envWingR, envThighL, envThighR, rng);

    return out;
}

} // namespace aethera::r7::groom
