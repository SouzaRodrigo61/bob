#pragma once
// Aethera Bio-Surface R7 — Gate G1: Rooster Bare Anatomy & Target Plumage Envelope
// Zero external dependencies (C++23), Metal/D3D12 compatible 80-byte GPU vertices.
// Coordinate convention: Z-up, -Y anterior (head/beak), +Y posterior (tail), Z=0 ground.
// License: MIT

#include "anatomy_r7_loft.h"

namespace aethera::r7 {
namespace detail {

// Sculpted single comb matching Black-Breasted Red Rooster (proud upright blade,
// 6 bold, deep, fleshy serrated points taller in middle-rear + overhanging rear heel).
inline void appendCombR7(MeshR7& mesh, Vec3 color) {
    const int segsY = 96;
    const int segsZ = 24;
    uint32_t baseV   = static_cast<uint32_t>(mesh.vertices.size());
    uint32_t baseIdx = static_cast<uint32_t>(mesh.indices.size());

    auto combProfileTopZ = [](float u) -> float {
        // u=0 front (above nostril), u=1 rear heel (overhanging occiput)
        // Fleshy blade base with 6 softly rounded biological comb lobes (matching ref_rooster_adult.jpg)
        float baseArch = 0.514f + 0.020f * std::sin(std::pow(u, 0.85f) * kPi)
                       + 0.010f * smoothstep(0.65f, 0.94f, u) * (1.0f - smoothstep(0.94f, 1.0f, u));
        const float centers[6] = {0.14f, 0.28f, 0.43f, 0.58f, 0.72f, 0.85f};
        const float heights[6] = {0.015f, 0.024f, 0.031f, 0.033f, 0.028f, 0.019f};
        const float widths[6]  = {0.046f, 0.048f, 0.050f, 0.050f, 0.048f, 0.050f};
        float points = 0.0f;
        for (int k = 0; k < 6; ++k) {
            float d = (u - centers[k]) / widths[k];
            // Softly rounded fleshy lobe (never spiky needles!)
            float bump = heights[k] * std::exp(-d * d * 1.35f);
            points = std::max(points, bump);
        }
        return baseArch + points * smoothstep(0.0f, 0.05f, u) * smoothstep(1.0f, 0.92f, u);
    };

    for (int iy = 0; iy <= segsY; ++iy) {
        float u = float(iy) / float(segsY);
        float y = lerpf(-0.152f, -0.056f, u);
        // Base follows skull crown curvature cleanly and lifts slightly at rear heel
        float zBot = 0.486f + 0.010f * std::sin(u * kPi) + 0.014f * smoothstep(0.72f, 1.0f, u);
        float zTop = combProfileTopZ(u);
        float halfThick = (0.0058f * std::sin(u * kPi) + 0.0020f);

        for (int iz = 0; iz <= segsZ; ++iz) {
            float ang = (float(iz) / float(segsZ)) * kTwoPi;
            float hFrac = 0.5f - 0.5f * std::cos(ang); // 0 at base, 1 at serrated crest
            float side  = std::sin(ang);               // -1..+1
            float z     = lerpf(zBot, zTop, hFrac);
            float tScale = (1.0f - 0.45f * std::pow(hFrac, 1.25f));
            float x = side * halfThick * tScale;
            x += 0.0007f * std::sin(u * 8.0f) * hFrac;

            Vec3 nrm = normalize({side, 0.0f, -std::cos(ang) * 0.5f}, {1, 0, 0});
            mesh.vertices.push_back({
                {{x, y, z}, u}, {nrm, hFrac}, {{0, 1, 0}, 1.0f}, {color, 0.20f}, {0.0f, 1.0f, 11.0f, 0.0f}
            });
        }
    }
    int stride = segsZ + 1;
    for (int iy = 0; iy < segsY; ++iy) {
        for (int iz = 0; iz < segsZ; ++iz) {
            uint32_t a = baseV + uint32_t(iy * stride + iz);
            uint32_t b = a + 1;
            uint32_t c = a + uint32_t(stride);
            uint32_t d = c + 1;
            mesh.indices.push_back(a); mesh.indices.push_back(c); mesh.indices.push_back(b);
            mesh.indices.push_back(b); mesh.indices.push_back(c); mesh.indices.push_back(d);
        }
    }
    recomputeSubmeshNormals(mesh, baseV, baseIdx, segsY + 1, stride);
}

// Sculpted paired broad leaf/teardrop wattles (thin laterally, wide fore-to-aft, firmly attached to jaw)
inline void appendWattlesR7(MeshR7& mesh, Vec3 color) {
    // Smooth inter-mandibular throat bridge firmly connecting beak/jaw to wattles
    appendEllipsoidR7(mesh, {0.0f, -0.136f, 0.464f}, {0.0125f, 0.0165f, 0.0105f}, 12, 18, 1.0f, 11.0f, color);

    for (int side : {-1, 1}) {
        float sx = float(side);
        std::vector<LoftNode> wattle = {
            {{sx * 0.0095f, -0.134f, 0.468f}, 0.0040f, 0.0110f, 0.0110f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
            {{sx * 0.0124f, -0.132f, 0.452f}, 0.0046f, 0.0165f, 0.0165f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
            {{sx * 0.0126f, -0.129f, 0.436f}, 0.0042f, 0.0170f, 0.0170f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
            {{sx * 0.0105f, -0.127f, 0.423f}, 0.0028f, 0.0115f, 0.0115f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
            {{sx * 0.0085f, -0.126f, 0.417f}, 0.0012f, 0.0048f, 0.0048f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
        };
        appendSculptedLoft(mesh, wattle, 5, 24, 1.0f, 11.0f, color, true, {1, 0, 0}, true, true);

        // Subtle sculpted earlobe tucked neatly into cheek
        appendEllipsoidR7(mesh, {sx * 0.0185f, -0.104f, 0.471f}, {0.0032f, 0.0064f, 0.0078f}, 10, 14, 1.0f, 11.0f, color);
    }
}

// Sculpted stout hooked keratin beak (compact rooster proportions, zero gap between mandibles)
inline void appendBeakR7(MeshR7& mesh, Vec3 color) {
    // Basal cere / nostril bridge blending smoothly into anterior skull
    appendEllipsoidR7(mesh, {0.0f, -0.144f, 0.479f}, {0.0098f, 0.0082f, 0.0086f}, 10, 16, 2.0f, 12.0f, color);

    // Upper mandible: stout conical base, gothic-arch keeled dorsal culmen, compact curved tip
    std::vector<LoftNode> upperBeak = {
        {{0.0f, -0.142f, 0.478f}, 0.0102f, 0.0108f, 0.0064f, -0.50f, -0.50f, 0.0f, 0.0f, 0.0f},
        {{0.0f, -0.155f, 0.476f}, 0.0082f, 0.0092f, 0.0052f, -0.55f, -0.60f, 0.0f, 0.0f, 0.0f},
        {{0.0f, -0.167f, 0.471f}, 0.0050f, 0.0062f, 0.0034f, -0.55f, -0.65f, 0.0f, 0.0f, 0.0f},
        {{0.0f, -0.176f, 0.463f}, 0.0020f, 0.0026f, 0.0014f, -0.45f, -0.60f, 0.0f, 0.0f, 0.0f},
        {{0.0f, -0.180f, 0.457f}, 0.0006f, 0.0008f, 0.0006f,  0.00f,  0.00f, 0.0f, 0.0f, 0.0f},
    };
    appendSculptedLoft(mesh, upperBeak, 5, 24, 2.0f, 12.0f, color, true, {1, 0, 0}, true, true);

    // Lower mandible: closes snugly against upper tomium (zero gap!)
    std::vector<LoftNode> lowerBeak = {
        {{0.0f, -0.142f, 0.471f}, 0.0080f, 0.0046f, 0.0058f, 0.30f, 0.45f, 0.0f, 0.0f, 0.0f},
        {{0.0f, -0.155f, 0.470f}, 0.0060f, 0.0038f, 0.0046f, 0.35f, 0.45f, 0.0f, 0.0f, 0.0f},
        {{0.0f, -0.166f, 0.467f}, 0.0032f, 0.0022f, 0.0028f, 0.30f, 0.35f, 0.0f, 0.0f, 0.0f},
        {{0.0f, -0.173f, 0.464f}, 0.0010f, 0.0009f, 0.0010f, 0.00f, 0.00f, 0.0f, 0.0f, 0.0f},
    };
    appendSculptedLoft(mesh, lowerBeak, 4, 20, 2.0f, 12.0f, color, true, {1, 0, 0}, true, true);
}

// Sculpted eyes + upper/lower eyelids integrated into the tapered skull
inline void appendEyesR7(MeshR7& mesh, Vec3 skinCol, Vec3 eyeCol) {
    for (int side : {-1, 1}) {
        float sx = float(side);
        Vec3 eyeC = {sx * 0.0176f, -0.125f, 0.479f};
        appendEllipsoidR7(mesh, {sx * 0.0160f, -0.125f, 0.4834f}, {0.0050f, 0.0076f, 0.0032f}, 10, 16, 1.0f, 11.0f, skinCol);
        appendEllipsoidR7(mesh, {sx * 0.0160f, -0.125f, 0.4748f}, {0.0048f, 0.0072f, 0.0030f}, 10, 16, 1.0f, 11.0f, skinCol);
        appendEllipsoidR7(mesh, eyeC, {0.0052f, 0.0054f, 0.0052f}, 14, 20, 4.0f, 11.0f, eyeCol);
    }
}

// Shared anatomical legs: SINGLE continuous Catmull-Rom loft from upper thigh -> sculpted hock -> oval tarsus!
// Eliminates BOTH the top-of-thigh crease AND the hock joint seam!
inline void appendLowerLegsAndFeetR7(MeshR7& mesh, Vec3 legCol, Vec3 hornCol, bool includeThigh) {
    for (int side : {-1, 1}) {
        float sx = float(side);
        float hipX  = sx * 0.044f;
        float hockX = sx * 0.046f;
        float hockY = (side < 0) ? 0.040f : 0.030f;
        float hockZ = 0.136f;

        float footX = sx * 0.047f;
        float footY = (side < 0) ? 0.014f : -0.026f;

        if (includeThigh) {
            // SINGLE unbroken mesh: pelvic origin (tucked cleanly inside torso!) -> muscular tibiotarsus
            // -> sculpted intertarsal hock condyle -> oval tarsometatarsus -> metatarsal flare!
            std::vector<LoftNode> fullLeg = {
                // Pelvic origin tucked inside torso/flank so zero horizontal step shows!
                {{hipX * 0.72f,  0.006f, 0.268f}, 0.036f, 0.044f, 0.042f, 0.0f, 0.0f, sx * 0.25f, 0.0f, 0.0f},
                // Muscular upper drumstick emerging seamlessly from lower flank
                {{hipX * 0.96f,  0.016f, 0.232f}, 0.032f, 0.039f, 0.037f, 0.0f, 0.0f, sx * 0.18f, 0.0f, 0.0f},
                // Gastrocnemius / peroneus belly tapering gracefully down-back
                {{hipX * 1.01f,  0.026f, 0.194f}, 0.023f, 0.028f, 0.026f, 0.0f, 0.0f, sx * 0.08f, 0.0f, 0.0f},
                // Distal tibiotarsus tendinous taper
                {{hockX, lerpf(0.026f, hockY, 0.72f), 0.160f}, 0.0140f, 0.0168f, 0.0155f, 0.0f, 0.0f, 0.0f, 0.18f, 0.0f},
                // Sculpted intertarsal (hock) joint condyle + posterior hypotarsus heel
                {{hockX, hockY + 0.002f, hockZ}, 0.0114f, 0.0152f, 0.0124f, 0.0f, 0.0f, 0.0f, 0.45f, 0.0f},
                // Proximal tarsometatarsus (antero-posteriorly oval with posterior flexor tendon ridge)
                {{lerpf(hockX, footX, 0.20f), lerpf(hockY, footY, 0.18f), 0.112f}, 0.0080f, 0.0114f, 0.0094f, 0.0f, 0.0f, 0.0f, 0.55f, 0.0f},
                // Mid tarsometatarsus
                {{lerpf(hockX, footX, 0.50f), lerpf(hockY, footY, 0.48f), 0.076f}, 0.0074f, 0.0104f, 0.0088f, 0.0f, 0.0f, 0.0f, 0.55f, 0.0f},
                // Distal tarsometatarsus
                {{lerpf(hockX, footX, 0.80f), lerpf(hockY, footY, 0.78f), 0.038f}, 0.0082f, 0.0108f, 0.0096f, 0.0f, 0.0f, 0.0f, 0.38f, 0.0f},
                // Metatarsal trochleae flare
                {{footX, footY + 0.002f, 0.018f}, 0.0118f, 0.0124f, 0.0120f, 0.0f, 0.0f, 0.0f, 0.15f, 0.0f},
                {{footX, footY - 0.002f, 0.008f}, 0.0145f, 0.0142f, 0.0148f, 0.0f, 0.0f, 0.0f, 0.00f, 0.0f},
            };
            appendSculptedLoft(mesh, fullLeg, 5, 28, 3.0f, 13.0f, legCol, true, {1, 0, 0}, true, true, 0.0f);
        } else {
            // Envelope mode: feathered thigh cuff overlaps hock cleanly, expose hock -> oval tarsus
            std::vector<LoftNode> tarsus = {
                {{hockX, hockY + 0.001f, hockZ + 0.010f}, 0.0116f, 0.0145f, 0.0125f, 0.0f, 0.0f, 0.0f, 0.35f, 0.0f},
                {{hockX, hockY + 0.002f, hockZ},          0.0112f, 0.0148f, 0.0122f, 0.0f, 0.0f, 0.0f, 0.45f, 0.0f},
                {{lerpf(hockX, footX, 0.20f), lerpf(hockY, footY, 0.18f), 0.112f}, 0.0080f, 0.0114f, 0.0094f, 0.0f, 0.0f, 0.0f, 0.55f, 0.0f},
                {{lerpf(hockX, footX, 0.50f), lerpf(hockY, footY, 0.48f), 0.076f}, 0.0074f, 0.0104f, 0.0088f, 0.0f, 0.0f, 0.0f, 0.55f, 0.0f},
                {{lerpf(hockX, footX, 0.80f), lerpf(hockY, footY, 0.78f), 0.038f}, 0.0082f, 0.0108f, 0.0096f, 0.0f, 0.0f, 0.0f, 0.38f, 0.0f},
                {{footX, footY + 0.002f, 0.018f},         0.0118f, 0.0124f, 0.0120f, 0.0f, 0.0f, 0.0f, 0.15f, 0.0f},
                {{footX, footY - 0.002f, 0.008f},         0.0145f, 0.0142f, 0.0148f, 0.0f, 0.0f, 0.0f, 0.00f, 0.0f},
            };
            appendSculptedLoft(mesh, tarsus, 6, 28, 3.0f, 13.0f, legCol, true, {1, 0, 0}, true, true, 0.0f);
        }

        // Metatarsal plantar pad resting flush on Z = 0
        appendEllipsoidR7(mesh, {footX, footY - 0.002f, 0.0085f}, {0.0148f, 0.0168f, 0.0092f}, 12, 18, 3.0f, 13.0f, legCol, 0.0f);

        // 3. Posteromedial Curved Spur (lower third of tarsus, curving medially, posteriorly & slightly upward)
        // Medial direction is -sx (toward X = 0); posterior is +Y.
        float spurT = 0.64f; // ~36% up from ground (~0.056m)
        Vec3 spurBase = {
            lerpf(hockX, footX, spurT) - sx * 0.0045f,
            lerpf(hockY, footY, spurT) + 0.0055f,
            lerpf(hockZ, 0.016f, spurT)
        };
        std::vector<LoftNode> spur = {
            {spurBase,                                       0.0058f, 0.0062f, 0.0062f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
            {spurBase + Vec3{-sx * 0.009f, 0.008f, 0.001f},  0.0042f, 0.0044f, 0.0044f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
            {spurBase + Vec3{-sx * 0.018f, 0.015f, 0.005f},  0.0026f, 0.0028f, 0.0028f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
            {spurBase + Vec3{-sx * 0.025f, 0.021f, 0.013f},  0.0007f, 0.0008f, 0.0008f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
        };
        appendSculptedLoft(mesh, spur, 4, 16, 2.0f, 12.0f, hornCol, false, {0, 0, 1}, true, true);

        // 4. Four Articulated Toes (II medial, III middle, IV lateral, I hallux posteromedial)
        // With articulated phalangeal knuckles, plantar pads flush at Z = 0, and curved non-crossing claws.
        struct ToeDef {
            float angleDeg; // 0 = straight anterior (-Y); positive = lateral (+sx); negative = medial (-sx)
            float length;
            float baseR;
            bool  isHallux;
        };
        const ToeDef toes[4] = {
            { -31.0f, 0.052f, 0.0074f, false }, // Toe II (inner / medial)
            {   0.0f, 0.070f, 0.0082f, false }, // Toe III (middle / longest)
            {  35.0f, 0.055f, 0.0075f, false }, // Toe IV (outer / lateral)
            {-152.0f, 0.030f, 0.0068f, true  }, // Toe I (Hallux, posteromedial)
        };

        for (const auto& toe : toes) {
            float rad = toe.angleDeg * (kPi / 180.0f);
            Vec3 dir  = normalize({sx * std::sin(rad), -std::cos(rad), 0.0f}, {0, -1, 0});
            Vec3 sideAxis = normalize(cross(dir, {0.0f, 0.0f, 1.0f}), {1, 0, 0});

            std::vector<LoftNode> tNodes;
            if (!toe.isHallux) {
                // 3 forward toes: articulated phalanges + plantar pads resting flush on Z = 0
                float r0 = toe.baseR;
                Vec3 p0 = {footX + dir.x * 0.004f, footY + dir.y * 0.004f, 0.0115f};
                Vec3 p1 = p0 + dir * (toe.length * 0.25f); p1.z = 0.0082f; // phalanx 1
                Vec3 p2 = p0 + dir * (toe.length * 0.42f); p2.z = 0.0088f; // knuckle 1 swell
                Vec3 p3 = p0 + dir * (toe.length * 0.62f); p3.z = 0.0074f; // phalanx 2
                Vec3 p4 = p0 + dir * (toe.length * 0.78f); p4.z = 0.0078f; // knuckle 2 swell
                Vec3 p5 = p0 + dir * (toe.length * 1.00f); p5.z = 0.0062f; // distal phalanx tip

                // keelSharp = -0.65 flattens ventral plantar pads onto Z=0!
                tNodes = {
                    {p0, r0 * 1.12f, r0 * 0.96f, r0 * 0.95f, -0.50f, 0.15f, 0.0f, 0.0f, 0.0f},
                    {p1, r0 * 0.94f, r0 * 0.84f, r0 * 0.94f, -0.65f, 0.10f, 0.0f, 0.0f, 0.0f},
                    {p2, r0 * 1.02f, r0 * 0.94f, r0 * 0.98f, -0.65f, 0.05f, 0.0f, 0.0f, 0.0f},
                    {p3, r0 * 0.84f, r0 * 0.76f, r0 * 0.86f, -0.65f, 0.10f, 0.0f, 0.0f, 0.0f},
                    {p4, r0 * 0.88f, r0 * 0.80f, r0 * 0.86f, -0.65f, 0.05f, 0.0f, 0.0f, 0.0f},
                    {p5, r0 * 0.64f, r0 * 0.58f, r0 * 0.64f, -0.40f, 0.00f, 0.0f, 0.0f, 0.0f},
                };
            } else {
                // Hallux (Toe I): attaches slightly elevated on posteromedial metatarsus, descends to ground
                float r0 = toe.baseR;
                Vec3 p0 = {footX - sx * 0.004f, footY + 0.005f, 0.020f};
                Vec3 p1 = p0 + dir * (toe.length * 0.45f); p1.z = 0.0115f;
                Vec3 p2 = p0 + dir * (toe.length * 0.78f); p2.z = 0.0074f;
                Vec3 p3 = p0 + dir * (toe.length * 1.00f); p3.z = 0.0058f;
                tNodes = {
                    {p0, r0 * 1.08f, r0 * 0.96f, r0 * 0.96f, -0.25f, 0.0f, 0.0f, 0.0f, 0.0f},
                    {p1, r0 * 0.92f, r0 * 0.84f, r0 * 0.88f, -0.45f, 0.0f, 0.0f, 0.0f, 0.0f},
                    {p2, r0 * 0.84f, r0 * 0.78f, r0 * 0.82f, -0.55f, 0.0f, 0.0f, 0.0f, 0.0f},
                    {p3, r0 * 0.62f, r0 * 0.56f, r0 * 0.60f, -0.35f, 0.0f, 0.0f, 0.0f, 0.0f},
                };
            }
            // Use sideAxis as initRight so up = cross(sideAxis, dir) points +Z!
            appendSculptedLoft(mesh, tNodes, 4, 18, 3.0f, 13.0f, legCol, false, sideAxis, true, true, 0.0f);

            // Curved keratin claw emerging cleanly from distal phalanx, arching to Z = 0.0005
            Vec3 tip = tNodes.back().pos;
            float cr = toe.baseR * 0.52f;
            Vec3 c1  = tip + dir * 0.0065f; c1.z = 0.0052f;
            Vec3 c2  = tip + dir * 0.0125f; c2.z = 0.0026f;
            Vec3 c3  = tip + dir * 0.0165f; c3.z = 0.0006f;
            std::vector<LoftNode> claw = {
                {tip, cr * 1.00f, cr * 1.05f, cr * 0.85f, 0.0f, -0.45f, 0.0f, 0.0f, 0.0f},
                {c1,  cr * 0.74f, cr * 0.82f, cr * 0.62f, 0.0f, -0.50f, 0.0f, 0.0f, 0.0f},
                {c2,  cr * 0.42f, cr * 0.48f, cr * 0.36f, 0.0f, -0.40f, 0.0f, 0.0f, 0.0f},
                {c3,  0.0007f,    0.0008f,    0.0007f,    0.0f,  0.00f, 0.0f, 0.0f, 0.0f},
            };
            appendSculptedLoft(mesh, claw, 3, 14, 2.0f, 12.0f, hornCol, false, sideAxis, true, true, 0.0003f);
        }
    }
}

} // namespace detail

// ============================================================================
// 1. Bare Rooster Anatomy Mesh (R7 Gate G1)
// ============================================================================
inline MeshR7 build_rooster_bare_anatomy_r7() {
    using namespace detail;
    MeshR7 mesh;

    // Neutral clay palette hints (overridden by studio clay shader in clay mode)
    const Vec3 dermalCol = {0.64f, 0.60f, 0.56f};
    const Vec3 combCol   = {0.60f, 0.56f, 0.53f};
    const Vec3 beakCol   = {0.68f, 0.65f, 0.60f};
    const Vec3 legCol    = {0.65f, 0.62f, 0.57f};
    const Vec3 eyeCol    = {0.35f, 0.33f, 0.31f};

    // 1. Unified Skull -> Slender S-Neck -> Carinate Pectoral Torso -> Sloped Dorsum -> Firm Uropygium
    // Frame along spine: tang runs anterior(-Y) -> posterior(+Y); right = +X; up = cross(+X, tang) ~ +Z (dorsal)
    // Wait: check vertical neck section! When spine goes downward (-Z), tang = (0, +, -), right = +X:
    //   up = cross((1,0,0), (0, ty, tz)) = (0, -tz, ty).
    //   When tz < 0 (going down), -tz > 0 => up points +Y (posterior/nape)!
    //   When going horizontal (+Y), ty > 0, tz ~ 0 => up points +Z (dorsal/back)!
    //   That is continuous and twist-free along the ENTIRE head-neck-torso-tail curve!
    std::vector<LoftNode> bodySpine = {
        // Anterior skull / cere junction (tapered, laterally compressed — NOT a ball!)
        {{0.0f, -0.143f, 0.476f}, 0.0115f, 0.0115f, 0.0105f,  0.00f, -0.20f, 0.0f, 0.0f,  0.0f},
        // Orbital / brow region (narrow cheek, distinct crown)
        {{0.0f, -0.125f, 0.483f}, 0.0180f, 0.0190f, 0.0175f,  0.05f,  0.10f, 0.0f, 0.0f,  0.1f},
        // Cranial vault / occiput
        {{0.0f, -0.101f, 0.481f}, 0.0205f, 0.0215f, 0.0195f,  0.00f,  0.12f, 0.0f, 0.0f,  0.0f},
        // Occipital-cervical junction (strong, muscular rooster nape — not goose-thin!)
        {{0.0f, -0.083f, 0.464f}, 0.0195f, 0.0205f, 0.0195f,  0.00f,  0.05f, 0.0f, 0.0f,  0.0f},
        // Upper S-curve of bare neck (sweeping gracefully back and down)
        {{0.0f, -0.072f, 0.432f}, 0.0220f, 0.0230f, 0.0225f,  0.00f,  0.00f, 0.0f, 0.0f,  0.0f},
        // Mid-lower S-curve of bare neck (curving forward toward crop / thoracic inlet)
        {{0.0f, -0.078f, 0.392f}, 0.0270f, 0.0280f, 0.0295f,  0.04f,  0.02f, 0.0f, 0.0f,  0.0f},
        // Lower neck / crop / clavicular hollow entering proud chest
        {{0.0f, -0.085f, 0.350f}, 0.0380f, 0.0360f, 0.0440f,  0.14f,  0.10f, 0.0f, 0.0f,  0.0f},
        // Anterior pectoral prominence (proud projecting breast & sternal keel!)
        {{0.0f, -0.058f, 0.304f}, 0.0620f, 0.0500f, 0.0760f,  0.38f,  0.26f, 0.0f, 0.0f,  0.25f},
        // Deepest chest / sternal keel apex (carinate V-heart section, broad scapular dorsum)
        {{0.0f, -0.012f, 0.276f}, 0.0680f, 0.0520f, 0.0800f,  0.42f,  0.34f, 0.0f, 0.0f,  0.30f},
        // Mid-ribcage / gentle dorsal saddle slope
        {{0.0f,  0.038f, 0.264f}, 0.0620f, 0.0460f, 0.0680f,  0.24f,  0.32f, 0.0f, 0.0f,  0.20f},
        // Pelvis / tucked abdomen between thighs
        {{0.0f,  0.086f, 0.266f}, 0.0470f, 0.0380f, 0.0520f,  0.08f,  0.28f, 0.0f, 0.0f,  0.10f},
        // Tail base / uropygium root (curving firmly upward ~44 deg!)
        {{0.0f,  0.124f, 0.286f}, 0.0310f, 0.0280f, 0.0300f,  0.05f,  0.15f, 0.0f, 0.0f,  0.0f},
        // Mid uropygium (laterally compressed muscular wedge)
        {{0.0f,  0.152f, 0.316f}, 0.0170f, 0.0200f, 0.0200f,  0.05f,  0.05f, 0.0f, 0.0f,  0.0f},
        // Pygostyle tip
        {{0.0f,  0.170f, 0.342f}, 0.0065f, 0.0095f, 0.0095f,  0.00f,  0.00f, 0.0f, 0.0f,  0.0f},
    };
    appendSculptedLoft(mesh, bodySpine, 6, 44, 0.0f, 2.0f, dermalCol, true, {1, 0, 0}, true, true);

    // 2. Anatomical Folded Wings (humerus -> wing bow/carpus -> radius/ulna -> manus tip)
    // Tucked deeply into upper chest wall at node 0 so ZERO shoulder cap seam shows from top/front/side!
    for (int side : {-1, 1}) {
        float sx = float(side);
        std::vector<LoftNode> wing = {
            // Humeral shoulder tucked cleanly inside upper-lateral chest wall
            {{sx * 0.034f, -0.046f, 0.304f}, 0.012f, 0.016f, 0.018f, 0.0f, 0.15f, sx * 0.55f, 0.0f, 0.0f},
            // Wing bow (carpal wrist joint — proud anterior-lateral shoulder contour)
            {{sx * 0.062f, -0.042f, 0.290f}, 0.019f, 0.026f, 0.028f, 0.15f, 0.22f, sx * 0.75f, 0.0f, 0.15f},
            // Mid forearm (radius/ulna hugging ribcage in sleek airfoil shield)
            {{sx * 0.068f,  0.006f, 0.276f}, 0.019f, 0.030f, 0.030f, 0.22f, 0.24f, sx * 0.80f, 0.0f, 0.20f},
            // Distal forearm / carpometacarpus
            {{sx * 0.060f,  0.060f, 0.264f}, 0.015f, 0.024f, 0.024f, 0.22f, 0.18f, sx * 0.75f, 0.0f, 0.15f},
            // Manus tapering cleanly along rear flank
            {{sx * 0.045f,  0.106f, 0.264f}, 0.010f, 0.015f, 0.014f, 0.15f, 0.10f, sx * 0.65f, 0.0f, 0.0f},
            // Folded wing tip
            {{sx * 0.028f,  0.134f, 0.271f}, 0.0040f, 0.0065f, 0.0055f, 0.0f, 0.0f, sx * 0.40f, 0.0f, 0.0f},
        };
        appendSculptedLoft(mesh, wing, 5, 28, 0.0f, 5.0f, dermalCol, true, {1, 0, 0}, true, true);
    }

    // 3. Head Features: Comb, Broad Pendulous Wattles, Hooked Keeled Beak, Eyes/Eyelids
    appendCombR7(mesh, combCol);
    appendWattlesR7(mesh, combCol);
    appendBeakR7(mesh, beakCol);
    appendEyesR7(mesh, combCol, eyeCol);

    // 4. Bare Thighs (Tibiotarsus), Sculpted Hock, Oval Tarsus, Spurs & 4 Articulated Toes (Z = 0)
    appendLowerLegsAndFeetR7(mesh, legCol, beakCol, /*includeThigh=*/true);

    return mesh;
}

// ============================================================================
// 2. Target Plumage Silhouette Envelope (R7 Gate G1)
// Represents the real external feathered volume of an adult Black-Breasted Red
// Rooster (ref_rooster_adult.jpg): thick hackle cape, full rounded chest,
// dorsal saddle drape, fluffy belly & thigh contour, feathered wing bow,
// and proud arched sickle/rectrix tail envelope — over exposed hock/tarsus/feet.
// ============================================================================
inline MeshR7 build_plumage_envelope() {
    using namespace detail;
    MeshR7 mesh;

    const Vec3 envCol  = {0.66f, 0.64f, 0.60f};
    const Vec3 combCol = {0.60f, 0.56f, 0.53f};
    const Vec3 beakCol = {0.68f, 0.65f, 0.60f};
    const Vec3 legCol  = {0.65f, 0.62f, 0.57f};
    const Vec3 eyeCol  = {0.35f, 0.33f, 0.31f};

    // 1. Feathered Head Crown -> Silky Hackle Cape -> Full Rounded Chest -> Saddle Back -> Fluffy Belly -> Tail Base
    std::vector<LoftNode> plumageSpine = {
        // Face/cere (stays tight on bare face skin)
        {{0.0f, -0.143f, 0.476f}, 0.0120f, 0.0120f, 0.0110f,  0.00f, -0.15f, 0.0f, 0.0f,  0.0f},
        // Orbital / feathered crown
        {{0.0f, -0.123f, 0.484f}, 0.0195f, 0.0215f, 0.0185f,  0.00f,  0.10f, 0.0f, 0.0f,  0.0f},
        // Feathered occiput / upper nape hackles starting to sweep back smoothly
        {{0.0f, -0.095f, 0.481f}, 0.0265f, 0.0285f, 0.0265f,  0.00f,  0.10f, 0.0f, 0.0f,  0.0f},
        // Upper hackle cape (smooth unbroken conical drape over slender S-neck)
        {{0.0f, -0.080f, 0.438f}, 0.0440f, 0.0480f, 0.0460f,  0.00f,  0.10f, 0.0f, 0.0f,  0.0f},
        // Mid hackle cape flaring seamlessly toward shoulders and upper breast
        {{0.0f, -0.078f, 0.390f}, 0.0620f, 0.0640f, 0.0640f,  0.05f,  0.14f, 0.0f, 0.0f,  0.0f},
        // Lower hackle skirt flowing seamlessly onto full pectoral chest & upper back
        {{0.0f, -0.068f, 0.342f}, 0.0790f, 0.0700f, 0.0800f,  0.10f,  0.18f, 0.0f, 0.0f,  0.10f},
        // Full rounded breast (pectoral plumage contour — proud & convex!)
        {{0.0f, -0.036f, 0.296f}, 0.0920f, 0.0700f, 0.0980f,  0.12f,  0.22f, 0.0f, 0.0f,  0.15f},
        // Mid-torso with saddle back + deep fluffy lower chest/belly
        {{0.0f,  0.018f, 0.274f}, 0.0900f, 0.0660f, 0.0960f,  0.06f,  0.26f, 0.0f, 0.0f,  0.10f},
        // Dorsal saddle drape + fluffy posterior abdomen
        {{0.0f,  0.076f, 0.274f}, 0.0760f, 0.0620f, 0.0860f,  0.00f,  0.22f, 0.0f, 0.0f,  0.05f},
        // Rear saddle / fluffy vent & tail root transition
        {{0.0f,  0.124f, 0.294f}, 0.0560f, 0.0540f, 0.0680f,  0.00f,  0.14f, 0.0f, 0.0f,  0.0f},
        // Smooth transition into arched tail plume
        {{0.0f,  0.156f, 0.330f}, 0.0340f, 0.0440f, 0.0460f,  0.00f,  0.08f, 0.0f, 0.0f,  0.0f},
    };
    appendSculptedLoft(mesh, plumageSpine, 6, 48, 5.0f, 2.0f, envCol, true, {1, 0, 0}, true, true);

    // 2. Feathered Folded Wing Envelope (flush covert/primary silhouette hugging flank, zero shoulder seam)
    for (int side : {-1, 1}) {
        float sx = float(side);
        std::vector<LoftNode> wingEnv = {
            {{sx * 0.052f, -0.042f, 0.304f}, 0.014f, 0.022f, 0.024f, 0.0f, 0.15f, sx * 0.65f, 0.0f, 0.0f},
            {{sx * 0.080f, -0.020f, 0.288f}, 0.022f, 0.040f, 0.042f, 0.10f, 0.20f, sx * 0.78f, 0.0f, 0.10f},
            {{sx * 0.084f,  0.028f, 0.274f}, 0.022f, 0.044f, 0.044f, 0.15f, 0.20f, sx * 0.80f, 0.0f, 0.12f},
            {{sx * 0.072f,  0.086f, 0.266f}, 0.017f, 0.036f, 0.034f, 0.15f, 0.15f, sx * 0.75f, 0.0f, 0.08f},
            {{sx * 0.046f,  0.136f, 0.272f}, 0.008f, 0.018f, 0.016f, 0.08f, 0.08f, sx * 0.55f, 0.0f, 0.0f},
        };
        appendSculptedLoft(mesh, wingEnv, 5, 28, 5.0f, 5.0f, envCol, true, {1, 0, 0}, true, true);
    }

    // 3. Feathered Thigh / Crural Contour ("pantaloons" blending from inside flank down to exposed hock)
    for (int side : {-1, 1}) {
        float sx = float(side);
        float hipX  = sx * 0.044f;
        float hockX = sx * 0.046f;
        float hockY = (side < 0) ? 0.040f : 0.030f;
        std::vector<LoftNode> thighEnv = {
            {{hipX * 0.76f,  0.008f, 0.264f}, 0.046f, 0.056f, 0.054f, 0.0f, 0.0f, sx * 0.25f, 0.0f, 0.0f},
            {{hipX * 0.98f,  0.020f, 0.214f}, 0.038f, 0.046f, 0.044f, 0.0f, 0.0f, sx * 0.10f, 0.0f, 0.0f},
            {{hockX, lerpf(0.024f, hockY, 0.72f), 0.166f}, 0.024f, 0.028f, 0.026f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
            {{hockX, hockY, 0.144f}, 0.0126f, 0.0150f, 0.0135f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
        };
        appendSculptedLoft(mesh, thighEnv, 5, 28, 5.0f, 4.0f, envCol, true, {1, 0, 0}, true, true);
    }

    // 4. Target Tail Plume Silhouette Envelope (unified sweeping sickle + rectrix fan matching ref_rooster_adult.jpg)
    {
        std::vector<LoftNode> tailPlume = {
            {{0.0f, 0.114f, 0.296f}, 0.042f, 0.044f, 0.056f, 0.0f, 0.10f, 0.0f, 0.0f, 0.0f},
            {{0.0f, 0.168f, 0.362f}, 0.034f, 0.052f, 0.092f, 0.0f, 0.12f, 0.0f, 0.0f, 0.0f},
            {{0.0f, 0.228f, 0.408f}, 0.024f, 0.044f, 0.098f, 0.0f, 0.10f, 0.0f, 0.0f, 0.0f},
            {{0.0f, 0.286f, 0.398f}, 0.016f, 0.030f, 0.078f, 0.0f, 0.08f, 0.0f, 0.0f, 0.0f},
            {{0.0f, 0.330f, 0.346f}, 0.009f, 0.015f, 0.042f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f},
            {{0.0f, 0.352f, 0.286f}, 0.002f, 0.003f, 0.006f, 0.0f, 0.00f, 0.0f, 0.0f, 0.0f},
        };
        appendSculptedLoft(mesh, tailPlume, 6, 36, 5.0f, 10.0f, envCol, true, {1, 0, 0}, true, true);
    }

    // 5. Exposed Head Features & Exposed Lower Legs (Hock, Oval Tarsus, Spurs, 4 Articulated Toes)
    appendCombR7(mesh, combCol);
    appendWattlesR7(mesh, combCol);
    appendBeakR7(mesh, beakCol);
    appendEyesR7(mesh, combCol, eyeCol);
    appendLowerLegsAndFeetR7(mesh, legCol, beakCol, /*includeThigh=*/false);

    return mesh;
}

inline void exportMeshOBJ(const MeshR7& mesh, const std::string& path) {
    std::ofstream out(path);
    if (!out) return;
    out << "# Aethera Bio-Surface R7 Gate G1 Mesh (Z-up, -Y anterior)\n";
    for (const auto& v : mesh.vertices)
        out << "v " << v.pos_u.x << " " << v.pos_u.y << " " << v.pos_u.z << "\n";
    for (const auto& v : mesh.vertices)
        out << "vn " << v.normal_v.x << " " << v.normal_v.y << " " << v.normal_v.z << "\n";
    for (size_t i = 0; i + 2 < mesh.indices.size(); i += 3) {
        uint32_t a = mesh.indices[i] + 1;
        uint32_t b = mesh.indices[i + 1] + 1;
        uint32_t c = mesh.indices[i + 2] + 1;
        out << "f " << a << "//" << a << " " << b << "//" << b << " " << c << "//" << c << "\n";
    }
}

} // namespace aethera::r7
