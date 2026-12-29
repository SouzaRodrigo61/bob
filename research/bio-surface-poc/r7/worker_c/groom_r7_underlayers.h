#pragma once
// Aethera Bio-Surface R7 — Worker C: Layer 1 (Down) & Layer 2 (Intermediate)
#include "groom_r7_core.h"

namespace aethera::r7::groom {
namespace detail {

inline void populateLayer1Down(
    GroomDataR7& out, const SplineSurface& bareBody, const SplineSurface& envBody,
    const SplineSurface& envWingL, const SplineSurface& envWingR,
    const SplineSurface& bareThighL, const SplineSurface& bareThighR,
    const SplineSurface& envThighL, const SplineSurface& envThighR,
    RngR7& rng
) {
    constexpr uint32_t L1 = 1;
    constexpr uint32_t DOWN = 7;

    // 1A. Sub-neck, chest, belly, back & tail-base volumetric down rings
    const int bodyRings = 36;
    for (int r = 0; r < bodyRings; ++r) {
        float vr = lerpf(0.14f, 0.97f, float(r) / float(bodyRings - 1));
        bool isNeck    = (vr < 0.44f);
        bool isBelly   = (vr >= 0.44f && vr < 0.84f);
        bool isTailB   = (vr >= 0.84f);
        int ringCount  = isNeck ? 22 : (isBelly ? 30 : 24);

        for (int j = 0; j < ringCount; ++j) {
            float stagger = (r & 1) ? 0.5f : 0.0f;
            float ang = ((float(j) + stagger + rng.range(-0.18f, 0.18f)) / float(ringCount)) * kTwoPi;
            float vJit = clampf(vr + rng.range(-0.012f, 0.012f), 0.13f, 0.98f);

            float envW = isNeck ? 0.48f : (isBelly ? 0.58f : 0.56f);
            SurfaceSample s = evalBlendedBody(bareBody, envBody, vJit, ang, envW);
            if (isBareFaceZone(s.pos)) continue;

            float sa = std::sin(ang);
            bool ventral = (sa < -0.15f);

            Vec3 rawFlow = isNeck ? Vec3{0.0f, 0.25f, -0.96f}
                         : isTailB ? Vec3{0.0f, 0.72f, 0.48f}
                         : Vec3{0.0f, 0.78f, ventral ? -0.45f : -0.35f};
            Vec3 flow = projectFlow(rawFlow, s.normal, s.tang);

            float jv = rng.range(-0.006f, 0.006f);
            Vec3 downTint;
            if (isNeck) {
                // Deep warm copper-umber sub-neck under-fluff matching hackle roots
                downTint = {0.14f + jv, 0.048f + jv * 0.4f, 0.014f};
            } else if (ventral || isTailB) {
                // Plush deep charcoal-black belly/vent/tail-base fluff (hides skin 100%)
                downTint = {0.020f + jv * 0.3f, 0.019f + jv * 0.3f, 0.021f + jv * 0.3f};
            } else if (sa > 0.25f && vr > 0.46f && vr < 0.82f) {
                // Deep mahogany-umber dorsal under-fluff
                downTint = {0.075f + jv, 0.026f + jv * 0.3f, 0.012f};
            } else {
                downTint = {0.024f + jv * 0.3f, 0.022f + jv * 0.3f, 0.024f + jv * 0.3f};
            }

            float lenS = isNeck ? rng.range(0.68f, 0.90f)
                       : (ventral ? rng.range(1.12f, 1.40f) : rng.range(0.90f, 1.15f));
            float widS = ventral ? rng.range(1.24f, 1.50f) : rng.range(1.06f, 1.34f);
            float lift = ventral ? rng.range(0.20f, 0.30f) : rng.range(0.16f, 0.24f);

            emitFeather(
                out, L1, DOWN,
                s.pos, flow, s.normal, s.normal,
                lift, rng.range(-0.18f, 0.18f),
                lenS, widS,
                /*rootTuckBack=*/0.005f, /*clearanceOut=*/-0.003f,
                downTint, /*tintBlend=*/0.92f,
                /*layerAO=*/lerpf(0.76f, 0.86f, ventral ? 0.8f : 0.4f),
                0.0f, 0.0f, 0.0f
            );
        }
    }

    // 1B. Wing under-down (hides bare wing skin 100% even in Layer 1 breakdown)
    for (int side : {-1, 1}) {
        float sx = float(side);
        const SplineSurface& wEnv = (side < 0) ? envWingL : envWingR;
        const int wRings = 8;
        for (int r = 0; r < wRings; ++r) {
            float v = lerpf(0.06f, 0.90f, float(r) / float(wRings - 1));
            int count = 10;
            for (int j = 0; j < count; ++j) {
                float aFrac = float(j) / float(count - 1);
                float ang = (side > 0)
                    ? lerpf(-0.45f * kPi, 0.55f * kPi, aFrac)
                    : lerpf( 0.45f * kPi, 1.45f * kPi, aFrac);
                SurfaceSample s = wEnv.eval(v, ang);
                Vec3 flow = projectFlow({-sx * 0.12f, 0.95f, -0.28f}, s.normal, s.tang);
                Vec3 tint = {0.065f, 0.025f, 0.012f};
                emitFeather(
                    out, L1, DOWN, s.pos, flow, s.normal, s.normal,
                    0.18f, rng.range(-0.12f, 0.12f),
                    0.82f, 1.08f, 0.005f, -0.004f, tint, 0.92f, 0.78f, 0.0f, 0.0f, 0.0f
                );
            }
        }
    }

    // 1C. Fluffy thigh / crural ("pantaloons") down wrapping 360 deg down to just above hock
    for (int side : {-1, 1}) {
        const SplineSurface& bThigh = (side < 0) ? bareThighL : bareThighR;
        const SplineSurface& eThigh = (side < 0) ? envThighL  : envThighR;
        const int rings = 11;
        for (int r = 0; r < rings; ++r) {
            float v = lerpf(0.05f, 0.92f, float(r) / float(rings - 1));
            int count = (r < 6) ? 18 : 14;
            for (int j = 0; j < count; ++j) {
                float ang = ((float(j) + ((r & 1) ? 0.5f : 0.0f) + rng.range(-0.15f, 0.15f)) / float(count)) * kTwoPi;
                SurfaceSample sb = bThigh.eval(v, ang);
                SurfaceSample se = eThigh.eval(v, ang);
                Vec3 pos = lerp3(sb.pos, se.pos, 0.55f);
                Vec3 nrm = normalize(lerp3(sb.normal, se.normal, 0.55f), se.normal);
                Vec3 flow = projectFlow({0.0f, 0.22f, -0.97f}, nrm, se.tang);

                float taper = lerpf(1.05f, 0.58f, v);
                float jv = rng.range(-0.004f, 0.004f);
                Vec3 tint = {0.022f + jv, 0.020f + jv, 0.022f + jv};
                emitFeather(
                    out, L1, DOWN,
                    pos, flow, nrm, nrm,
                    rng.range(0.18f, 0.26f), rng.range(-0.15f, 0.15f),
                    taper * rng.range(0.85f, 1.08f), taper * rng.range(1.05f, 1.28f),
                    0.004f, -0.003f, tint, 0.92f, 0.78f, 0.0f, 0.0f, 0.0f
                );
            }
        }
    }

    // 1D. Dense tail-base / vent & pygostyle-tip cushion fluff (hides 100% of uropygium from rear!)
    for (int r = 0; r < 7; ++r) {
        float t = float(r) / 6.0f;
        Vec3 center = lerp3({0.0f, 0.115f, 0.278f}, {0.0f, 0.168f, 0.336f}, t);
        float rx = lerpf(0.044f, 0.014f, t);
        float rz = lerpf(0.046f, 0.020f, t);
        int count = 16;
        for (int j = 0; j < count; ++j) {
            float ang = ((float(j) + ((r & 1) ? 0.5f : 0.0f)) / float(count)) * kTwoPi;
            Vec3 radial = {std::cos(ang) * rx, 0.0f, std::sin(ang) * rz};
            Vec3 pos = center + radial;
            Vec3 nrm = normalize({std::cos(ang), 0.35f, std::sin(ang)}, {0, 1, 0});
            Vec3 flow = normalize({std::cos(ang) * 0.20f, 0.86f, lerpf(-0.35f, 0.55f, std::sin(ang) * 0.5f + 0.5f)});
            Vec3 tint = {0.018f, 0.019f, 0.022f};
            emitFeather(
                out, L1, DOWN, pos, flow, nrm, nrm,
                0.20f, rng.range(-0.15f, 0.15f),
                rng.range(0.95f, 1.22f), rng.range(1.10f, 1.35f),
                0.005f, -0.002f, tint, 0.92f, 0.78f, 0.0f, 0.0f, 0.0f
            );
        }
    }
}

// ============================================================================
// LAYER 2: INTERMEDIATE / SEMIPLUMES & TRANSITION COVERTS
// Seamless anatomical bridges: crown->neck, neck->breast, shoulder->wing,
// back->saddle, flank->thigh->hock, and rump->tail base. Zero bald rings!
// ============================================================================
inline void populateLayer2Intermediate(
    GroomDataR7& out, const SplineSurface& bareBody, const SplineSurface& envBody,
    const SplineSurface& envWingL, const SplineSurface& envWingR,
    const SplineSurface& envThighL, const SplineSurface& envThighR,
    RngR7& rng
) {
    constexpr uint32_t L2 = 2;
    constexpr uint32_t BREAST = 0;
    constexpr uint32_t HACKLE = 1;
    constexpr uint32_t COVERT = 3;
    constexpr uint32_t RECTRIX = 6;

    // 2A. Upper-crown -> Occiput -> Mid-Neck transition cape (root tucked inward, tips shingle outward!)
    const int neckRings = 16;
    for (int r = 0; r < neckRings; ++r) {
        float vr = lerpf(0.11f, 0.46f, float(r) / float(neckRings - 1));
        int count = (vr < 0.20f) ? 20 : 28;
        for (int j = 0; j < count; ++j) {
            float ang = ((float(j) + ((r & 1) ? 0.5f : 0.0f) + rng.range(-0.15f, 0.15f)) / float(count)) * kTwoPi;
            SurfaceSample s = evalBlendedBody(bareBody, envBody, vr, ang, 0.80f);
            if (isBareFaceZone(s.pos)) continue;
            // Keep ventral neck transition above breast collar so ZERO golden tips poke through mid-chest!
            if (vr > 0.37f && std::sin(ang) < -0.12f) continue;

            Vec3 flow = projectFlow({0.0f, 0.34f, -0.94f}, s.normal, s.tang);
            float scaleT = smoothstep(0.10f, 0.42f, vr);
            float lenS = lerpf(0.34f, 0.90f, scaleT) * rng.range(0.92f, 1.08f);
            float widS = lerpf(0.58f, 1.15f, scaleT) * rng.range(0.92f, 1.08f);

            float jv = rng.range(-0.06f, 0.06f);
            Vec3 tint = lerp3({1.00f, 0.36f, 0.09f}, {1.08f, 0.64f, 0.20f}, scaleT) + Vec3{jv, jv * 0.35f, 0.0f};
            emitFeather(
                out, L2, HACKLE, s.pos, flow, s.normal, s.normal,
                lerpf(0.10f, 0.14f, scaleT), rng.range(-0.07f, 0.07f),
                lenS, widS, 0.008f * lerpf(0.4f, 1.0f, scaleT), -0.0045f * lerpf(0.5f, 1.0f, scaleT),
                tint, 0.0f, 0.86f, -1.0f, 0.0f, -0.22f
            );
        }
    }

    // 2B. Neck -> Breast & Shoulder -> Torso full intermediate contour under-shell
    const int torsoRings = 24;
    for (int r = 0; r < torsoRings; ++r) {
        float vr = lerpf(0.42f, 0.92f, float(r) / float(torsoRings - 1));
        int count = 32;
        for (int j = 0; j < count; ++j) {
            float ang = ((float(j) + ((r & 1) ? 0.5f : 0.0f) + rng.range(-0.14f, 0.14f)) / float(count)) * kTwoPi;
            SurfaceSample s = evalBlendedBody(bareBody, envBody, vr, ang, 0.82f);
            float sa = std::sin(ang);

            bool isDorsal = (sa > 0.22f);
            bool isCollar = (vr < 0.54f && sa < 0.25f);

            Vec3 rawFlow = isDorsal ? Vec3{0.0f, 0.92f, -0.38f}
                         : (vr < 0.60f) ? Vec3{0.0f, 0.54f, -0.84f}
                         : Vec3{0.0f, 0.86f, -0.50f};
            Vec3 flow = projectFlow(rawFlow, s.normal, s.tang);

            uint32_t fam = isDorsal ? COVERT : BREAST;
            Vec3 tint = isDorsal ? Vec3{0.82f, 0.36f, 0.14f}
                      : isCollar ? Vec3{0.88f, 0.62f, 0.44f}
                      : Vec3{0.44f, 0.46f, 0.52f};

            float lenS = rng.range(0.95f, 1.18f);
            float widS = rng.range(1.12f, 1.36f);
            emitFeather(
                out, L2, fam, s.pos, flow, s.normal, s.normal,
                0.12f, rng.range(-0.07f, 0.07f),
                lenS, widS, 0.010f, -0.0040f,
                tint, 0.0f, 0.86f, 0.08f, 495.0f, -0.18f
            );
        }
    }

    // 2C. Shoulder -> Wing Bow seamless covert bridge (sleekly hugged, zero bulge)
    for (int side : {-1, 1}) {
        float sx = float(side);
        const SplineSurface& wEnv = (side < 0) ? envWingL : envWingR;
        const int wRings = 10;
        for (int r = 0; r < wRings; ++r) {
            float v = lerpf(0.04f, 0.86f, float(r) / float(wRings - 1));
            int count = 12;
            for (int j = 0; j < count; ++j) {
                float aFrac = float(j) / float(count - 1);
                float ang = (side > 0)
                    ? lerpf(-0.40f * kPi, 0.54f * kPi, aFrac)
                    : lerpf( 0.46f * kPi, 1.40f * kPi, aFrac);
                SurfaceSample s = wEnv.eval(v, ang);
                Vec3 flow = projectFlow({-sx * 0.20f, 0.94f, -0.28f}, s.normal, s.tang);

                Vec3 tint = {0.82f, 0.40f, 0.18f};
                emitFeather(
                    out, L2, COVERT, s.pos, flow, s.normal, s.normal,
                    0.18f, rng.range(-0.06f, 0.06f),
                    lerpf(0.84f, 1.02f, v), lerpf(1.02f, 1.15f, v),
                    0.010f, -0.0065f, tint, 0.0f, 0.86f, 0.08f, 520.0f, 0.0f, side < 0
                );
            }
        }
    }

    // 2D. Thigh -> Hock intermediate contour feathers (smooth rounded dark charcoal drumstick)
    for (int side : {-1, 1}) {
        const SplineSurface& tEnv = (side < 0) ? envThighL : envThighR;
        const int rings = 9;
        for (int r = 0; r < rings; ++r) {
            float v = lerpf(0.08f, 0.88f, float(r) / float(rings - 1));
            int count = (r < 5) ? 18 : 14;
            for (int j = 0; j < count; ++j) {
                float ang = ((float(j) + ((r & 1) ? 0.5f : 0.0f)) / float(count)) * kTwoPi;
                SurfaceSample s = tEnv.eval(v, ang);
                Vec3 flow = projectFlow({0.0f, 0.25f, -0.96f}, s.normal, s.tang);
                float taper = lerpf(0.95f, 0.48f, v);
                Vec3 tint = {0.42f, 0.44f, 0.48f};
                emitFeather(
                    out, L2, BREAST, s.pos, flow, s.normal, s.normal,
                    0.19f, rng.range(-0.08f, 0.08f),
                    taper * rng.range(0.90f, 1.08f), taper * rng.range(1.05f, 1.22f),
                    0.008f * taper, -0.0045f * taper, tint, 0.0f, 0.85f, 0.06f, 495.0f, 0.0f
                );
            }
        }
    }

    // 2E. Rump / Tail Base intermediate coverts (wraps uropygium + midline completely!)
    for (int side : {-1, 1}) {
        float sx = float(side);
        for (int k = 0; k < 14; ++k) {
            float u = float(k) / 13.0f;
            float pitchDeg = lerpf(48.0f, -8.0f, u);
            float yawDeg   = sx * lerpf(2.0f, 18.0f, u);
            float pr = pitchDeg * kPi / 180.0f;
            float yr = yawDeg * kPi / 180.0f;

            Vec3 root = {
                sx * lerpf(0.004f, 0.032f, u),
                lerpf(0.132f, 0.120f, u),
                lerpf(0.324f, 0.270f, u)
            };
            Vec3 flow = normalize({std::sin(yr) * std::cos(pr), std::cos(yr) * std::cos(pr), std::sin(pr)});
            Vec3 tentNrm = normalize({sx * 0.85f, -0.15f, 0.48f - 0.55f * u});
            emitFeather(
                out, L2, RECTRIX, root, flow, tentNrm, tentNrm,
                0.08f, sx * lerpf(0.08f, -0.05f, u),
                lerpf(0.60f, 0.46f, u), lerpf(1.05f, 1.15f, u),
                0.018f, 0.000f, {0.72f, 0.78f, 0.78f}, 0.0f, 0.86f, 0.38f, 505.0f, 0.22f, side < 0
            );
        }
    }
}

// ============================================================================
// LAYER 3: OUTER CONTOUR, HACKLES, SADDLE, FLIGHT & INVERTED-V VOLUMETRIC TAIL
// Follows exact tile-over-tile shingling & Target Plumage Silhouette Envelope.
// ============================================================================

} // namespace detail
} // namespace aethera::r7::groom
