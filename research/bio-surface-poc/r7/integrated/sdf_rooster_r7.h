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

    // Feathered Thighs ("pantaloons") with organic stride stance (right leg slightly back, left leg forward)
    // Shorter, natural avian proportions: hock sits at Z = 0.122 (NOT overly tall stilts!)
    Vec3 hockR = {-0.045f,  0.038f, 0.122f};
    Vec3 hockL = { 0.045f,  0.018f, 0.122f};
    float dThighR = sdConeCap(p, {-0.042f, 0.006f, 0.228f}, hockR, 0.048f, 0.0165f);
    float dThighL = sdConeCap(p, { 0.042f, -0.002f, 0.228f}, hockL, 0.048f, 0.0165f);
    dBody = smin(dBody, dThighR, 0.020f);
    dBody = smin(dBody, dThighL, 0.020f);

    // ------------------------------------------------------------------------
    // 2. CONCAVE EYE SOCKETS + HOODED UPPER EYELID (Calm, alert noble gaze — ZERO startled wide circle!)
    // ------------------------------------------------------------------------
    Vec3 eyeC = {0.0182f, -0.120f, 0.453f};
    float dSocket = sdSphere(ps, eyeC + Vec3{0.0035f, -0.001f, -0.0008f}, 0.0078f);
    float dCarved = smax(dBody, -dSocket, 0.0020f);
    // Upper eyelid hood added AFTER socket carve so it genuinely hoods the top ~24% of the iris!
    float dLidTop = sdConeCap(ps, eyeC + Vec3{0.0040f, -0.0058f, 0.0044f}, eyeC + Vec3{0.0038f, 0.0058f, 0.0054f}, 0.0034f, 0.0032f);
    float dLidBot = sdConeCap(ps, eyeC + Vec3{0.0026f, -0.0050f, -0.0058f}, eyeC + Vec3{0.0026f, 0.0050f, -0.0054f}, 0.0025f, 0.0025f);
    dBody = smin(dCarved, smin(dLidTop, dLidBot, 0.0024f), 0.0028f);

    // ------------------------------------------------------------------------
    // 3. ORGANIC ASYMMETRIC SINGLE COMB (6 rounded fleshy lobes fused into crown — ZERO square rear wall!)
    // ------------------------------------------------------------------------
    float dComb = sdEllipsoid(p, {0.0f, -0.104f, 0.478f}, {0.0068f, 0.044f, 0.018f});
    const float lobeY[6] = {-0.134f, -0.122f, -0.108f, -0.094f, -0.080f, -0.067f};
    const float lobeZ[6] = { 0.494f,  0.506f,  0.514f,  0.516f,  0.510f,  0.498f};
    const float lobeR[6] = { 0.0052f, 0.0058f, 0.0062f, 0.0064f, 0.0060f, 0.0054f};
    for (int k = 0; k < 6; ++k) {
        float waveX = 0.0012f * std::sin(float(k) * 1.15f);
        float dl = sdConeCap(p, {waveX * 0.4f, lobeY[k], 0.474f}, {waveX, lobeY[k] + 0.002f, lobeZ[k]}, lobeR[k] * 1.15f, lobeR[k] * 0.65f);
        dComb = smin(dComb, dl, 0.0055f);
    }
    // Smoothly taper rear blade of comb down into crown
    dComb = smin(dComb, sdEllipsoid(p, {0.0f, -0.068f, 0.482f}, {0.0055f, 0.014f, 0.012f}), 0.006f);

    // ------------------------------------------------------------------------
    // 4. TWO SEPARATED PENDULOUS WATTLES (with real central cleft) + SUBTLE SCULPTED EARLOBE
    // ------------------------------------------------------------------------
    float dWattle = sdEllipsoid(ps, {0.0155f, -0.128f, 0.413f}, {0.0056f, 0.0172f, 0.0255f});
    dWattle = smin(dWattle, sdConeCap(ps, {0.0115f, -0.126f, 0.436f}, {0.0165f, -0.130f, 0.398f}, 0.0052f, 0.0085f), 0.005f);
    // Central vertical cleft separating left & right wattles cleanly!
    float dWattleCleft = sdConeCap(p, {0.0f, -0.128f, 0.436f}, {0.0f, -0.132f, 0.392f}, 0.0062f, 0.0088f);
    dWattle = smax(dWattle, -dWattleCleft, 0.0028f);
    // Subtle organic earlobe fold (NOT a protruding painted pink disc!)
    float dEarlobe = sdEllipsoid(ps, {0.0202f, -0.106f, 0.438f}, {0.0038f, 0.0068f, 0.0088f});

    // ------------------------------------------------------------------------
    // 5. SLEEK CURVED KERATIN BEAK (hooked upper mandible over lower + crisp tomia + oval naris)
    // ------------------------------------------------------------------------
    float dBeakU = sdConeCap(p, {0.0f, -0.133f, 0.450f}, {0.0f, -0.157f, 0.446f}, 0.0094f, 0.0046f);
    dBeakU = smin(dBeakU, sdConeCap(p, {0.0f, -0.155f, 0.446f}, {0.0f, -0.173f, 0.434f}, 0.0046f, 0.0022f), 0.0042f);
    float dBeakL = sdConeCap(p, {0.0f, -0.134f, 0.440f}, {0.0f, -0.162f, 0.436f}, 0.0072f, 0.0024f);
    float dBeak  = smin(dBeakU, dBeakL, 0.0022f);
    // Crisp tomia (mouth-line) crease & cleanly carved oval naris
    float dTomia = sdConeCap(ps, {0.0055f, -0.138f, 0.442f}, {0.0032f, -0.166f, 0.436f}, 0.0014f, 0.0010f);
    float dNaris = sdEllipsoid(ps, {0.0065f, -0.145f, 0.451f}, {0.0024f, 0.0038f, 0.0020f});
    dBeak = smax(dBeak, -std::min(dNaris, dTomia), 0.0010f);

    // ------------------------------------------------------------------------
    // 6. SHORTER NATURALLY-ANGLED LEGS (Hock -> Forward-Sloping Tarsus) + DUAL SPURS + 4 TOES
    // ------------------------------------------------------------------------
    Vec3 ankleR = {-0.044f,  0.006f, 0.018f}; // Forward slope from hockR (y=0.038 -> 0.006)!
    Vec3 ankleL = { 0.044f, -0.018f, 0.018f}; // Forward slope from hockL (y=0.018 -> -0.018)!
    float dLegR = sdConeCap(p, hockR, ankleR, 0.0128f, 0.0112f);
    float dLegL = sdConeCap(p, hockL, ankleL, 0.0128f, 0.0112f);
    float dLegs = std::min(dLegR, dLegL);

    // Robust conical posteromedial spurs smoothly fused onto BOTH legs
    Vec3 spR0 = lerp3(hockR, ankleR, 0.56f) + Vec3{ 0.004f, 0.007f, 0.0f};
    Vec3 spR1 = spR0 + Vec3{ 0.015f, 0.023f, 0.007f};
    Vec3 spL0 = lerp3(hockL, ankleL, 0.56f) + Vec3{-0.004f, 0.007f, 0.0f};
    Vec3 spL1 = spL0 + Vec3{-0.015f, 0.023f, 0.007f};
    float dSpurs = std::min(sdConeCap(p, spR0, spR1, 0.0056f, 0.0013f),
                            sdConeCap(p, spL0, spL1, 0.0056f, 0.0013f));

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
    if (dBeak < dMin + 0.002f)    { dMin = dBeak;    out.matId = 2;  out.partId = (dNaris < 0.0025f) ? 1.0f : 0.0f; out.thinness = 0.10f; }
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
