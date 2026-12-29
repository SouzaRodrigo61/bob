#pragma once
// ============================================================================
// Aethera Bio-Surface R7 — Onda 5: 100% Procedural 3D Smooth-Min (smin) Rooster SDF
// Unifies head, concave eye sockets, sculpted eyelids, organic asymmetric comb,
// two fleshy wattles, pale earlobe, robust curved beak + nostrils, S-neck, full
// chest/belly, folded wings, and shorter naturally-angled legs + dual spurs + 4 toes
// into ONE seamless, watertight organic surface (ZERO disconnected primitives!).
// Coordinate convention: Z-up, -Y anterior (beak), +Y posterior (tail), Z=0 ground.
// License: MIT.
// ============================================================================

#include "../worker_a/anatomy_r7_loft.h"
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace aethera::r7::integrated {

using aethera::r7::Vec3;
using aethera::r7::Vec4;
using aethera::r7::kPi;
using aethera::r7::kTwoPi;
using aethera::r7::detail::clampf;
using aethera::r7::detail::dot;
using aethera::r7::detail::length;
using aethera::r7::detail::lerpf;
using aethera::r7::detail::lerp3;
using aethera::r7::detail::normalize;
using aethera::r7::detail::smoothstep;

struct SdfEvalR7 {
    float dist = 1e6f;
    int   matId = 0;      // 0=plumage_body, 1=comb/wattle/face, 2=beak, 3=leg/toe, 7=spur/claw, 10=earlobe
    float thinness = 0.0f; // [0..1] thin tissue for backlit ruby SSS
    float partId = 0.0f;   // sub-region hint for clean shading
};

namespace sdf {

inline float smin(float a, float b, float k) {
    float h = clampf(0.5f + 0.5f * (b - a) / k, 0.0f, 1.0f);
    return lerpf(b, a, h) - k * h * (1.0f - h);
}

inline float smax(float a, float b, float k) {
    return -smin(-a, -b, k);
}

inline float sdSphere(Vec3 p, Vec3 c, float r) {
    return length(p - c) - r;
}

inline float sdEllipsoid(Vec3 p, Vec3 c, Vec3 r) {
    Vec3 q = p - c;
    Vec3 qr = {q.x / r.x, q.y / r.y, q.z / r.z};
    Vec3 qr2 = {q.x / (r.x * r.x), q.y / (r.y * r.y), q.z / (r.z * r.z)};
    float k0 = length(qr);
    float k1 = length(qr2);
    return (k0 > 1e-6f && k1 > 1e-6f) ? k0 * (k0 - 1.0f) / k1 : -std::min({r.x, r.y, r.z});
}

// Tapered smooth capsule from A (rA) to B (rB)
inline float sdConeCap(Vec3 p, Vec3 a, Vec3 b, float rA, float rB) {
    Vec3 ba = b - a, pa = p - a;
    float ba2 = std::max(dot(ba, ba), 1e-8f);
    float h = clampf(dot(pa, ba) / ba2, 0.0f, 1.0f);
    return length(pa - ba * h) - lerpf(rA, rB, h);
}

// Evaluates the unified organic 3D Rooster SDF + material/thinness classification
inline SdfEvalR7 evalRoosterSDF(Vec3 p) {
    // Symmetry coordinate for bilateral features (wings, eyes, wattles, earlobes, spurs)
    Vec3 ps = {std::abs(p.x), p.y, p.z};

    // ------------------------------------------------------------------------
    // 1. BODY CORE: Full Proud Chest + S-Neck + Skull + Rump + Folded Wings + Thighs
    // Proportions calibrated to ref_rooster_adult.jpg (shorter sturdy legs, full round breast!)
    // ------------------------------------------------------------------------
    float dSkull = sdEllipsoid(p, {0.0f, -0.112f, 0.448f}, {0.023f, 0.032f, 0.026f});
    float dNeck1 = sdConeCap(p, {0.0f, -0.104f, 0.442f}, {0.0f, -0.078f, 0.382f}, 0.024f, 0.044f);
    float dNeck2 = sdConeCap(p, {0.0f, -0.078f, 0.382f}, {0.0f, -0.060f, 0.315f}, 0.045f, 0.072f);
    float dChest = sdEllipsoid(p, {0.0f, -0.038f, 0.266f}, {0.088f, 0.094f, 0.094f});
    float dBelly = sdEllipsoid(p, {0.0f,  0.032f, 0.244f}, {0.084f, 0.102f, 0.084f});
    float dRump  = sdConeCap(p, {0.0f,  0.068f, 0.258f}, {0.0f,  0.146f, 0.304f}, 0.066f, 0.030f);

    float dBody = smin(dSkull, dNeck1, 0.014f);
    dBody = smin(dBody, dNeck2, 0.020f);
    dBody = smin(dBody, dChest, 0.028f);
    dBody = smin(dBody, dBelly, 0.030f);
    dBody = smin(dBody, dRump,  0.024f);

    // Sculpted folded wing volumes seamlessly fused to flanks
    float dWing = sdEllipsoid(ps, {0.078f, 0.026f, 0.258f}, {0.028f, 0.088f, 0.048f});
    dWing = smin(dWing, sdConeCap(ps, {0.076f, 0.062f, 0.252f}, {0.048f, 0.132f, 0.262f}, 0.034f, 0.012f), 0.016f);
    dBody = smin(dBody, dWing, 0.016f);

    // Feathered Thighs ("pantaloons") with fuller drumstick & natural avian stance width / hock bend
    Vec3 hockR = {-0.049f,  0.046f, 0.122f};
    Vec3 hockL = { 0.049f,  0.024f, 0.122f};
    float dThighR = sdConeCap(p, {-0.044f, 0.008f, 0.228f}, hockR, 0.052f, 0.0205f);
    float dThighL = sdConeCap(p, { 0.044f, 0.000f, 0.228f}, hockL, 0.052f, 0.0205f);
    dBody = smin(dBody, dThighR, 0.020f);
    dBody = smin(dBody, dThighL, 0.020f);

    // ------------------------------------------------------------------------
    // 2. CONCAVE EYE SOCKETS + DELICATE SCULPTED EYELIDS (Calm, alert noble gaze — ZERO thick clay ring!)
    // ------------------------------------------------------------------------
    Vec3 eyeC = {0.0182f, -0.120f, 0.453f};
    float dSocket = sdSphere(ps, eyeC + Vec3{0.0035f, -0.001f, -0.0008f}, 0.0076f);
    float dCarved = smax(dBody, -dSocket, 0.0018f);
    float dLidTop = sdConeCap(ps, eyeC + Vec3{0.0038f, -0.0056f, 0.0040f}, eyeC + Vec3{0.0036f, 0.0056f, 0.0048f}, 0.0024f, 0.0022f);
    float dLidBot = sdConeCap(ps, eyeC + Vec3{0.0024f, -0.0048f, -0.0054f}, eyeC + Vec3{0.0024f, 0.0048f, -0.0050f}, 0.0018f, 0.0018f);
    dBody = smin(dCarved, smin(dLidTop, dLidBot, 0.0020f), 0.0024f);

    // ------------------------------------------------------------------------
    // 3. ORGANIC SWEPT-BACK SINGLE COMB (thick fleshy base + asymmetric backward-swept lobes!)
    // ------------------------------------------------------------------------
    float dComb = sdEllipsoid(p, {0.0f, -0.102f, 0.476f}, {0.0078f, 0.046f, 0.019f});
    const float lobeY[6] = {-0.133f, -0.121f, -0.107f, -0.093f, -0.079f, -0.066f};
    const float lobeZ[6] = { 0.493f,  0.506f,  0.515f,  0.517f,  0.511f,  0.498f};
    const float lobeR[6] = { 0.0052f, 0.0058f, 0.0063f, 0.0065f, 0.0061f, 0.0055f};
    for (int k = 0; k < 6; ++k) {
        float waveX = 0.0014f * std::sin(float(k) * 1.25f + 0.3f);
        float sweep = 0.0045f + 0.0010f * float(k); // Natural backward sweep of comb points
        float dl = sdConeCap(p, {waveX * 0.35f, lobeY[k], 0.473f}, {waveX, lobeY[k] + sweep, lobeZ[k]}, lobeR[k] * 1.18f, lobeR[k] * 0.62f);
        dComb = smin(dComb, dl, 0.0058f);
    }
    dComb = smin(dComb, sdEllipsoid(p, {0.0f, -0.064f, 0.482f}, {0.0062f, 0.015f, 0.012f}), 0.0065f);

    // ------------------------------------------------------------------------
    // 4. TWO CLEARLY SEPARATED PENDULOUS WATTLES + SUBTLE SCULPTED EARLOBE
    // ------------------------------------------------------------------------
    float dWattle = sdEllipsoid(ps, {0.0192f, -0.128f, 0.411f}, {0.0056f, 0.0178f, 0.0268f});
    dWattle = smin(dWattle, sdConeCap(ps, {0.0138f, -0.126f, 0.436f}, {0.0202f, -0.130f, 0.394f}, 0.0050f, 0.0086f), 0.0045f);
    float dWattleCleft = sdConeCap(p, {0.0f, -0.128f, 0.436f}, {0.0f, -0.134f, 0.384f}, 0.0096f, 0.0124f);
    dWattle = smax(dWattle, -dWattleCleft, 0.0020f);
    float dEarlobe = sdEllipsoid(ps, {0.0212f, -0.106f, 0.437f}, {0.0044f, 0.0072f, 0.0092f});

    // ------------------------------------------------------------------------
    // 5. CERE BASE (High-resolution parametric curved keratin beak is appended cleanly in sdf_mesher_r7.h!)
    // ------------------------------------------------------------------------
    float dBeak = sdEllipsoid(p, {0.0f, -0.132f, 0.448f}, {0.0088f, 0.0095f, 0.0086f});

    // ------------------------------------------------------------------------
    // 6. SHORTER NATURALLY-ANGLED LEGS (Clear Hock Bend -> Forward-Sloping Tarsus) + SMOOTH CONICAL SPURS
    // ------------------------------------------------------------------------
    Vec3 ankleR = {-0.047f,  0.004f, 0.018f};
    Vec3 ankleL = { 0.047f, -0.022f, 0.018f};
    float dLegR = sdConeCap(p, hockR, ankleR, 0.0130f, 0.0114f);
    float dLegL = sdConeCap(p, hockL, ankleL, 0.0130f, 0.0114f);
    float dLegs = std::min(dLegR, dLegL);

    // Smooth conical posteromedial spurs (tip radius >= 0.0024m prevents voxel pinching!)
    Vec3 spR0 = lerp3(hockR, ankleR, 0.56f) + Vec3{ 0.004f, 0.007f, 0.0f};
    Vec3 spR1 = spR0 + Vec3{ 0.017f, 0.025f, 0.008f};
    Vec3 spL0 = lerp3(hockL, ankleL, 0.56f) + Vec3{-0.004f, 0.007f, 0.0f};
    Vec3 spL1 = spL0 + Vec3{-0.017f, 0.025f, 0.008f};
    float dSpurs = std::min(sdConeCap(p, spR0, spR1, 0.0064f, 0.0024f),
                            sdConeCap(p, spL0, spL1, 0.0064f, 0.0024f));

    // 4 Articulated Toes per foot touching Z=0 + curved claws
    float dToes = 1e6f, dClaws = 1e6f;
    for (int side : {-1, 1}) {
        float sx = float(side);
        Vec3 ank = (side < 0) ? ankleR : ankleL;
        const float yaws[4] = {sx * 28.0f, sx * 2.0f, -sx * 26.0f, -sx * 148.0f};
        const float lens[4] = {0.056f, 0.072f, 0.052f, 0.032f};
        const float rads[4] = {0.0062f, 0.0068f, 0.0060f, 0.0054f};
        for (int k = 0; k < 4; ++k) {
            float yr = yaws[k] * kPi / 180.0f;
            Vec3 dir = {std::sin(yr), -std::cos(yr), 0.0f};
            Vec3 t0 = {ank.x + dir.x * 0.006f, ank.y + dir.y * 0.006f, (k == 3) ? 0.017f : 0.013f};
            Vec3 t1 = {t0.x + dir.x * lens[k], t0.y + dir.y * lens[k], 0.0065f};
            Vec3 c1 = {t1.x + dir.x * 0.013f, t1.y + dir.y * 0.013f, 0.0020f};
            dToes  = smin(dToes,  sdConeCap(p, t0, t1, rads[k], rads[k] * 0.68f), 0.004f);
            dClaws = std::min(dClaws, sdConeCap(p, t1, c1, rads[k] * 0.56f, 0.0012f));
        }
    }
    dLegs = smin(dLegs, dToes, 0.005f);

    // ------------------------------------------------------------------------
    // 7. GLOBAL SMOOTH-MIN UNION (100% Watertight, Organic, Zero Disconnected Primitives!)
    // ------------------------------------------------------------------------
    float dSkin = smin(dComb, smin(dWattle, dEarlobe, 0.005f), 0.006f);
    float dAll  = smin(dBody, dSkin, 0.008f);
    dAll = smin(dAll, dBeak, 0.003f);
    dAll = smin(dAll, dLegs, 0.009f);
    dAll = smin(dAll, dSpurs, 0.003f);
    dAll = smin(dAll, dClaws, 0.002f);

    // Classify dominant material cleanly at surface point
    SdfEvalR7 out;
    out.dist = dAll;
    bool isBareFace = (p.y < -0.104f && p.z > 0.432f && p.z < 0.474f && std::abs(p.x) < 0.026f);

    float dMin = dBody;
    out.matId = isBareFace ? 1 : 0;
    out.partId = isBareFace ? 2.0f : ((dWing < dChest && dWing < dBelly) ? 1.0f : ((std::min(dThighR, dThighL) < dBelly) ? 2.0f : 0.0f));

    if (dComb < dMin + 0.003f)    { dMin = dComb;    out.matId = 1;  out.partId = 1.0f; out.thinness = smoothstep(0.474f, 0.514f, p.z); }
    if (dWattle < dMin + 0.003f)  { dMin = dWattle;  out.matId = 1;  out.partId = 1.0f; out.thinness = smoothstep(0.438f, 0.394f, p.z) * 0.85f; }
    if (dEarlobe < dMin + 0.002f) { dMin = dEarlobe; out.matId = 10; out.partId = 3.0f; out.thinness = 0.25f; }
    if (dBeak < dMin + 0.002f)    { dMin = dBeak;    out.matId = 2;  out.partId = 0.0f; out.thinness = 0.10f; }
    if (dLegs < dMin + 0.003f)    { dMin = dLegs;    out.matId = 3;  out.partId = (p.z < 0.024f) ? 14.0f : 10.0f; out.thinness = 0.0f; }
    if (dSpurs < dMin + 0.002f)   { dMin = dSpurs;   out.matId = 7;  out.partId = 0.0f; out.thinness = 0.0f; }
    if (dClaws < dMin + 0.002f)   { dMin = dClaws;   out.matId = 7;  out.partId = 1.0f; out.thinness = 0.0f; }
    return out;
}

inline Vec3 evalRoosterGrad(Vec3 p) {
    const float e = 0.0012f;
    float dx = evalRoosterSDF({p.x + e, p.y, p.z}).dist - evalRoosterSDF({p.x - e, p.y, p.z}).dist;
    float dy = evalRoosterSDF({p.x, p.y + e, p.z}).dist - evalRoosterSDF({p.x, p.y - e, p.z}).dist;
    float dz = evalRoosterSDF({p.x, p.y, p.z + e}).dist - evalRoosterSDF({p.x, p.y, p.z - e}).dist;
    return normalize({dx, dy, dz}, {0, 0, 1});
}

} // namespace sdf
} // namespace aethera::r7::integrated
