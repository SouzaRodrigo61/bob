#pragma once
// Aethera Bio-Surface Arena — Sculptural High-Res Bare Rooster Anatomy Mesh Generator (R4)
// Coordinate convention: Z-up, -Y anterior (head/beak), +Y posterior (tail), +X right.
// Adult rooster height ~0.58m (ground Z=0 to top of comb Z~0.58m).
// License: MIT

#include "math_types.hpp"
#include <fstream>
#include <string>
#include <vector>

namespace arena {

struct BareMesh {
    std::vector<ArenaVertex> vertices;
    std::vector<uint32_t> indices;
    std::vector<uint32_t> triTract;
    std::vector<float> triArea;
};

struct SpineNode {
    Vec3 pos;
    float rx;
    float rz;
    float zOffset;
};

inline uint32_t classifyRoosterTract(Vec3 p, Vec3 n, int partTag) {
    if (partTag == 1) return 11; // comb/wattle/face
    if (partTag == 2) return 12; // beak
    if (partTag == 3) return 13; // tarsus/feet/spurs
    if (partTag == 4) return 11; // eye
    if (partTag == 5) return (p.z > 0.258f || p.y < 0.04f) ? 6u : 5u;
    if (partTag == 6) return 4;  // femoral_crural_flank
    if (p.z > 0.460f && p.y < -0.075f) return 3; // capital_crown_nape
    if (p.z > 0.342f && p.y < -0.015f) return 8; // cervical_hackles
    if (p.y > 0.115f && p.z > 0.295f) return 10; // caudal_sickles_plume
    if (p.y > 0.115f) return 7;                  // caudal_rectrices
    if (p.y > 0.020f && n.z > 0.18f) return 9;   // dorsal_saddle_drape
    if (p.y < 0.035f && (n.y < 0.25f || n.z < 0.15f)) return 2; // pectoral_ventral_contour
    if (p.z < 0.235f) return 4;                  // femoral_crural_flank
    return 2;
}

inline void appendTubeLoft(
    BareMesh& mesh, const std::vector<SpineNode>& spine,
    int ringsPerSeg, int segsAround, int partTag, float matId,
    Vec3 baseColor, float extraParam, bool closeStart = true, bool closeEnd = true,
    float scuteReliefM = 0.0f
) {
    std::vector<SpineNode> samples;
    for (size_t i = 0; i + 1 < spine.size(); ++i) {
        const auto& a = spine[i];
        const auto& b = spine[i + 1];
        int steps = (i + 2 == spine.size()) ? ringsPerSeg + 1 : ringsPerSeg;
        for (int s = 0; s < steps; ++s) {
            float t = float(s) / float(ringsPerSeg);
            samples.push_back({lerp3(a.pos, b.pos, t), lerpf(a.rx, b.rx, t),
                               lerpf(a.rz, b.rz, t), lerpf(a.zOffset, b.zOffset, t)});
        }
    }

    uint32_t baseV = static_cast<uint32_t>(mesh.vertices.size());
    size_t nRings = samples.size();
    Vec3 prevRight = {1.0f, 0.0f, 0.0f};

    for (size_t r = 0; r < nRings; ++r) {
        Vec3 tang = (r == 0) ? normalize(samples[1].pos - samples[0].pos, {0, 1, 0})
                  : (r + 1 == nRings) ? normalize(samples[r].pos - samples[r - 1].pos, {0, 1, 0})
                  : normalize(samples[r + 1].pos - samples[r - 1].pos, {0, 1, 0});

        Vec3 right;
        if (r == 0) {
            Vec3 ref = (std::abs(tang.z) > 0.85f) ? Vec3{0, 1, 0} : Vec3{0, 0, 1};
            right = normalize(cross(tang, ref), {1, 0, 0});
        } else {
            Vec3 proj = prevRight - tang * dot(prevRight, tang);
            right = (lengthSq(proj) > 1e-6f) ? normalize(proj) : Vec3{1, 0, 0};
        }
        prevRight = right;
        Vec3 up = normalize(cross(right, tang), {0, 0, 1});
        float vFrac = float(r) / float(std::max<size_t>(1, nRings - 1));

        for (int j = 0; j <= segsAround; ++j) {
            float uFrac = float(j) / float(segsAround);
            float ang = uFrac * kTwoPi;
            float ca = std::cos(ang), sa = std::sin(ang);

            Vec3 pos = samples[r].pos + right * (ca * samples[r].rx)
                     + up * (sa * samples[r].rz + samples[r].zOffset);
            Vec3 nrm = normalize(right * (ca / std::max(samples[r].rx, 1e-4f))
                               + up * (sa / std::max(samples[r].rz, 1e-4f)), up);

            // Physical 3D scute relief on tarsus/toes or micro-papillae relief on wattles
            if (scuteReliefM > 0.0f) {
                float arch = 0.35f * std::sin(uFrac * 4.0f * kTwoPi);
                float rowF = std::fmod(std::abs(pos.z * 76.0f + vFrac * 10.0f + arch), 1.0f);
                float bump = smoothstep(0.0f, 0.25f, rowF) * smoothstep(1.0f, 0.72f, rowF);
                pos += nrm * (scuteReliefM * (bump - 0.35f));
            } else if (partTag == 1) {
                float pap = valueNoise3(pos * 175.0f) - 0.5f;
                pos += nrm * (0.00055f * pap);
            }

            uint32_t tract = classifyRoosterTract(pos, nrm, partTag);
            float vMat = matId;
            Vec3 vCol = baseColor;
            float vExtra = extraParam;

            if (partTag == 0 && pos.z > 0.456f && pos.z < 0.518f && pos.y < -0.095f) {
                vMat = 1.0f;
                vCol = {0.72f, 0.085f, 0.085f};
                vExtra = 0.22f;
                tract = 11;
            }

            mesh.vertices.push_back({{pos, uFrac}, {nrm, vFrac}, {tang, vMat},
                                     {vCol, vExtra}, {0.5f, 0.9f, float(tract), 0.0f}});
        }
    }

    int stride = segsAround + 1;
    for (size_t r = 0; r + 1 < nRings; ++r) {
        for (int j = 0; j < segsAround; ++j) {
            uint32_t i0 = baseV + uint32_t(r * stride + j), i1 = i0 + 1;
            uint32_t i2 = i0 + stride, i3 = i2 + 1;
            mesh.indices.push_back(i0); mesh.indices.push_back(i2); mesh.indices.push_back(i1);
            mesh.indices.push_back(i1); mesh.indices.push_back(i2); mesh.indices.push_back(i3);
        }
    }

    if (closeStart) {
        uint32_t cIdx = static_cast<uint32_t>(mesh.vertices.size());
        Vec3 tang = normalize(samples[0].pos - samples[1].pos, {0, -1, 0});
        float vMat = (partTag == 0 && samples[0].pos.z > 0.456f) ? 1.0f : matId;
        Vec3 vCol = (vMat == 1.0f) ? Vec3{0.72f, 0.085f, 0.085f} : baseColor;
        mesh.vertices.push_back({{samples[0].pos, 0.5f}, {tang, 0.0f}, {{1, 0, 0}, vMat}, {vCol, extraParam},
                                 {0.5f, 0.9f, float(vMat == 1.0f ? 11 : classifyRoosterTract(samples[0].pos, tang, partTag)), 0.0f}});
        for (int j = 0; j < segsAround; ++j) {
            mesh.indices.push_back(cIdx); mesh.indices.push_back(baseV + j); mesh.indices.push_back(baseV + j + 1);
        }
    }
    if (closeEnd) {
        uint32_t cIdx = static_cast<uint32_t>(mesh.vertices.size());
        Vec3 tang = normalize(samples.back().pos - samples[nRings - 2].pos, {0, 1, 0});
        mesh.vertices.push_back({{samples.back().pos, 0.5f}, {tang, 1.0f}, {{1, 0, 0}, matId}, {baseColor, extraParam},
                                 {0.5f, 0.9f, float(classifyRoosterTract(samples.back().pos, tang, partTag)), 0.0f}});
        uint32_t lastRing = baseV + uint32_t((nRings - 1) * stride);
        for (int j = 0; j < segsAround; ++j) {
            mesh.indices.push_back(cIdx); mesh.indices.push_back(lastRing + j + 1); mesh.indices.push_back(lastRing + j);
        }
    }
}

inline void appendEllipsoid(
    BareMesh& mesh, Vec3 center, Vec3 radii, int stacks, int slices,
    int partTag, float matId, Vec3 color, float extraParam
) {
    uint32_t baseV = static_cast<uint32_t>(mesh.vertices.size());
    for (int i = 0; i <= stacks; ++i) {
        float v = float(i) / float(stacks), phi = v * kPi;
        float sp = std::sin(phi), cp = std::cos(phi);
        for (int j = 0; j <= slices; ++j) {
            float u = float(j) / float(slices), theta = u * kTwoPi;
            float st = std::sin(theta), ct = std::cos(theta);
            Vec3 unit = {sp * ct, sp * st, cp};
            Vec3 pos = center + Vec3{unit.x * radii.x, unit.y * radii.y, unit.z * radii.z};
            Vec3 nrm = normalize({unit.x / radii.x, unit.y / radii.y, unit.z / radii.z}, {0, 0, 1});
            Vec3 tang = normalize({-st, ct, 0.0f}, {1, 0, 0});
            mesh.vertices.push_back({{pos, u}, {nrm, v}, {tang, matId}, {color, extraParam},
                                     {0.5f, 0.9f, float(classifyRoosterTract(pos, nrm, partTag)), 0.0f}});
        }
    }
    int stride = slices + 1;
    for (int i = 0; i < stacks; ++i) {
        for (int j = 0; j < slices; ++j) {
            uint32_t a = baseV + i * stride + j, b = a + 1, c = a + stride, d = c + 1;
            mesh.indices.push_back(a); mesh.indices.push_back(c); mesh.indices.push_back(b);
            mesh.indices.push_back(b); mesh.indices.push_back(c); mesh.indices.push_back(d);
        }
    }
}

// Sculpted high-res organic serrated comb with 3D granular micro-papillae relief
inline void appendSculptedComb(BareMesh& mesh, Vec3 combCol) {
    const int segsY = 64, segsZ = 20;
    uint32_t baseV = static_cast<uint32_t>(mesh.vertices.size());

    auto combTopZ = [](float u) -> float {
        float arch = 0.526f + 0.024f * std::sin(u * kPi);
        float lobes = 0.0f;
        // 6 fleshy, softly rounded biological comb lobes (NO sharp sawtooth triangles!)
        const float centers[6] = {0.15f, 0.30f, 0.45f, 0.60f, 0.75f, 0.88f};
        const float heights[6] = {0.020f, 0.030f, 0.034f, 0.031f, 0.025f, 0.017f};
        const float widths[6]  = {0.072f, 0.076f, 0.078f, 0.076f, 0.074f, 0.072f};
        for (int k = 0; k < 6; ++k) {
            float d = (u - centers[k]) / widths[k];
            lobes = std::max(lobes, heights[k] * std::exp(-d * d * 0.82f));
        }
        return arch + lobes * std::sin(u * kPi);
    };

    for (int iy = 0; iy <= segsY; ++iy) {
        float u = float(iy) / float(segsY);
        float y = lerpf(-0.156f, -0.058f, u);
        float zBot = lerpf(0.506f, 0.504f, u) + 0.008f * std::sin(u * kPi);
        float zTop = combTopZ(u);
        float maxHalfT = (0.0068f * std::sin(u * kPi) + 0.0024f);

        for (int iz = 0; iz <= segsZ; ++iz) {
            float ang = (float(iz) / float(segsZ)) * kTwoPi;
            float hFrac = 0.5f - 0.5f * std::cos(ang);
            float sideSign = std::sin(ang);
            float z = lerpf(zBot, zTop, hFrac);
            float thickness = maxHalfT * (1.0f - 0.36f * hFrac) * std::abs(sideSign);
            float x = (sideSign >= 0.0f ? 1.0f : -1.0f) * thickness + 0.0012f * std::sin(u * 9.5f) * hFrac;

            Vec3 nrm = normalize({sideSign * 1.4f, 0.0f, -std::cos(ang) * 0.65f}, {1, 0, 0});
            Vec3 pos = {x, y, z};
            // Real 3D granular micro-papillae displacement
            float pap = (valueNoise3(pos * 220.0f) - 0.5f) * 0.00075f + (valueNoise3(pos * 440.0f) - 0.5f) * 0.00035f;
            pos += nrm * pap;

            float tissueThick = lerpf(0.30f, 0.09f, hFrac);
            mesh.vertices.push_back({{pos, u}, {nrm, hFrac}, {{0, 1, 0}, 1.0f},
                                     {combCol, tissueThick}, {0.5f, 0.9f, 11.0f, 0.0f}});
        }
    }
    int stride = segsZ + 1;
    for (int iy = 0; iy < segsY; ++iy) {
        for (int iz = 0; iz < segsZ; ++iz) {
            uint32_t a = baseV + iy * stride + iz, b = a + 1, c = a + stride, d = c + 1;
            mesh.indices.push_back(a); mesh.indices.push_back(c); mesh.indices.push_back(b);
            mesh.indices.push_back(b); mesh.indices.push_back(c); mesh.indices.push_back(d);
        }
    }
}

inline BareMesh buildRoosterBareAnatomy() {
    BareMesh mesh;
    const Vec3 dermalCol = {0.58f, 0.44f, 0.36f};
    const Vec3 combCol   = {0.58f, 0.045f, 0.045f}; // rich deep blood-crimson under AgX Punchy!
    const Vec3 beakCol   = {0.66f, 0.53f, 0.30f};
    const Vec3 legCol    = {0.74f, 0.56f, 0.22f};

    // 1. Main Torso + Neck + Head + Tail Uropygium
    std::vector<SpineNode> bodySpine = {
        {{0.0f, -0.148f, 0.494f}, 0.015f, 0.017f, 0.0f},
        {{0.0f, -0.125f, 0.502f}, 0.025f, 0.026f, 0.0f},
        {{0.0f, -0.098f, 0.492f}, 0.025f, 0.026f, 0.0f},
        {{0.0f, -0.088f, 0.455f}, 0.027f, 0.028f, 0.0f},
        {{0.0f, -0.092f, 0.415f}, 0.036f, 0.038f, 0.0f},
        {{0.0f, -0.095f, 0.375f}, 0.050f, 0.050f, 0.0f},
        {{0.0f, -0.078f, 0.320f}, 0.074f, 0.078f, -0.008f},
        {{0.0f, -0.032f, 0.285f}, 0.085f, 0.087f, -0.010f},
        {{0.0f,  0.025f, 0.275f}, 0.080f, 0.080f, -0.006f},
        {{0.0f,  0.085f, 0.285f}, 0.062f, 0.064f,  0.004f},
        {{0.0f,  0.130f, 0.308f}, 0.040f, 0.044f,  0.006f},
        {{0.0f,  0.155f, 0.330f}, 0.018f, 0.022f,  0.004f},
    };
    appendTubeLoft(mesh, bodySpine, 5, 36, 0, 0.0f, dermalCol, 0.55f, true, true);

    // 2. Folded Wings (shifted slightly aft/outward so zero wing feathers clip into breast!)
    for (int side : {-1, 1}) {
        float sx = float(side);
        std::vector<SpineNode> wingSpine = {
            {{sx * 0.076f, -0.026f, 0.310f}, 0.016f, 0.022f, 0.0f},
            {{sx * 0.087f,  0.004f, 0.294f}, 0.024f, 0.041f, 0.0f},
            {{sx * 0.088f,  0.048f, 0.278f}, 0.023f, 0.043f, 0.0f},
            {{sx * 0.073f,  0.098f, 0.268f}, 0.017f, 0.031f, 0.0f},
            {{sx * 0.046f,  0.134f, 0.272f}, 0.008f, 0.014f, 0.0f},
        };
        appendTubeLoft(mesh, wingSpine, 3, 22, 5, 0.0f, dermalCol, 0.45f, true, true);
    }

    // 3. Sculpted Organic Serrated Comb (high-res with 3D papillae)
    appendSculptedComb(mesh, combCol);

    // 4. Paired Fleshy Wattles, Chin/Throat Bridge (closes beak/wattle gap!), Earlobes, Eyelids & Eyes
    appendEllipsoid(mesh, {0.0f, -0.140f, 0.477f}, {0.0155f, 0.0165f, 0.0135f}, 12, 16, 1, 1.0f, combCol * 0.94f, 0.22f);
    for (int side : {-1, 1}) {
        float sx = float(side);
        std::vector<SpineNode> wattle = {
            {{sx * 0.010f, -0.142f, 0.476f}, 0.0042f, 0.0078f, 0.0f},
            {{sx * 0.015f, -0.137f, 0.458f}, 0.0050f, 0.0148f, 0.0f},
            {{sx * 0.015f, -0.131f, 0.438f}, 0.0044f, 0.0162f, 0.0f},
            {{sx * 0.012f, -0.127f, 0.422f}, 0.0024f, 0.0098f, 0.0f},
        };
        appendTubeLoft(mesh, wattle, 5, 22, 1, 1.0f, combCol, 0.14f, true, true);
        // Subtle organic earlobe tucked smoothly into cheek (removed protruding pink disk!)
        appendEllipsoid(mesh, {sx * 0.0195f, -0.106f, 0.484f}, {0.0032f, 0.0062f, 0.0072f}, 10, 14, 1, 1.0f, combCol * 0.96f, 0.18f);

        // Sculpted upper & lower fleshy eyelids framing the eye socket cleanly
        appendEllipsoid(mesh, {sx * 0.0205f, -0.127f, 0.5022f}, {0.0058f, 0.0084f, 0.0038f}, 10, 16, 1, 1.0f, combCol * 0.84f, 0.18f);
        appendEllipsoid(mesh, {sx * 0.0205f, -0.127f, 0.4936f}, {0.0055f, 0.0080f, 0.0034f}, 10, 16, 1, 1.0f, combCol * 0.88f, 0.18f);

        uint32_t eyeStart = static_cast<uint32_t>(mesh.vertices.size());
        Vec3 eyeC = {sx * 0.0228f, -0.127f, 0.498f};
        appendEllipsoid(mesh, eyeC, {0.0058f, 0.0058f, 0.0058f}, 14, 20, 4, 4.0f, {0.9f, 0.45f, 0.05f}, 0.5f);
        for (size_t vi = eyeStart; vi < mesh.vertices.size(); ++vi) {
            Vec3 rel = normalize(mesh.vertices[vi].pos_u.xyz() - eyeC, {sx, 0, 0});
            float eu = (rel.x * sx >= 0.0f) ? (0.5f + 0.5f * (rel.y * sx)) : 0.0f;
            float ev = (rel.x * sx >= 0.0f) ? (0.5f + 0.5f * rel.z) : 0.0f;
            mesh.vertices[vi].pos_u.w = eu;
            mesh.vertices[vi].normal_v.w = ev;
        }
    }

    // 5. Sculpted Organic Hooked Keratin Beak (with basal cere/nostril ridge & clean tomia cleft)
    {
        appendEllipsoid(mesh, {0.0f, -0.148f, 0.498f}, {0.0102f, 0.0068f, 0.0085f}, 10, 16, 2, 2.0f, beakCol * 0.78f, 0.25f);
        std::vector<SpineNode> upperBeak = {
            {{0.0f, -0.146f, 0.495f}, 0.0098f, 0.0102f, 0.0f},
            {{0.0f, -0.160f, 0.494f}, 0.0078f, 0.0086f, 0.0f},
            {{0.0f, -0.174f, 0.489f}, 0.0050f, 0.0058f, 0.0f},
            {{0.0f, -0.185f, 0.480f}, 0.0022f, 0.0026f, 0.0f},
            {{0.0f, -0.191f, 0.471f}, 0.0006f, 0.0008f, 0.0f},
        };
        appendTubeLoft(mesh, upperBeak, 5, 24, 2, 2.0f, beakCol, 0.60f, true, true);
        std::vector<SpineNode> lowerBeak = {
            {{0.0f, -0.145f, 0.484f}, 0.0074f, 0.0052f, 0.0f},
            {{0.0f, -0.162f, 0.482f}, 0.0052f, 0.0040f, 0.0f},
            {{0.0f, -0.176f, 0.479f}, 0.0026f, 0.0022f, 0.0f},
            {{0.0f, -0.183f, 0.476f}, 0.0010f, 0.0010f, 0.0f},
        };
        appendTubeLoft(mesh, lowerBeak, 4, 18, 2, 2.0f, beakCol * 0.88f, 0.50f, true, true);
    }

    // 6. Sculpted Thighs, 3D-Scuted Organic Tarsus, Curved Spurs & Plump Articulated 4-Toed Feet
    for (int side : {-1, 1}) {
        float sx = float(side);
        float footY = (side < 0) ? -0.025f : 0.015f;
        float footX = sx * 0.048f;

        std::vector<SpineNode> thigh = {
            {{sx * 0.048f,  0.010f, 0.248f}, 0.038f, 0.042f, 0.0f},
            {{sx * 0.048f,  0.015f, 0.192f}, 0.027f, 0.030f, 0.0f},
            {{sx * 0.048f,  0.018f, 0.142f}, 0.014f, 0.016f, 0.0f},
        };
        appendTubeLoft(mesh, thigh, 3, 18, 6, 0.0f, dermalCol, 0.50f, true, true);

        // Organic tarsus with real 3D scute relief + flared metatarsal ankle joint smoothly blending into toes
        std::vector<SpineNode> tarsus = {
            {{sx * 0.048f, 0.019f, 0.150f}, 0.0122f, 0.0134f, 0.0f},
            {{sx * 0.048f, 0.017f, 0.125f}, 0.0098f, 0.0112f, 0.0f},
            {{footX, lerpf(0.016f, footY, 0.45f) + 0.003f, 0.082f}, 0.0090f, 0.0106f, 0.0f},
            {{footX, lerpf(0.016f, footY, 0.80f), 0.040f}, 0.0098f, 0.0112f, 0.0f},
            {{footX, footY, 0.018f}, 0.0128f, 0.0138f, 0.0f},
            {{footX, footY - 0.003f, 0.010f}, 0.0152f, 0.0168f, 0.0f},
        };
        appendTubeLoft(mesh, tarsus, 7, 24, 3, 3.0f, legCol, 0.25f, true, true, 0.00075f);
        // Sculpted metatarsal ankle/plantar heel pad bridging tarsus organically into all 4 toes
        appendEllipsoid(mesh, {footX, footY - 0.003f, 0.012f}, {0.0155f, 0.0185f, 0.0110f}, 12, 18, 3, 3.0f, legCol * 0.94f, 0.25f);

        // Curved horn spur
        Vec3 spurBase = {footX - sx * 0.007f, lerpf(0.016f, footY, 0.65f) + 0.006f, 0.056f};
        std::vector<SpineNode> spur = {
            {spurBase, 0.0054f, 0.0054f, 0.0f},
            {spurBase + Vec3{-sx * 0.010f, 0.007f, 0.002f}, 0.0042f, 0.0042f, 0.0f},
            {spurBase + Vec3{-sx * 0.019f, 0.013f, 0.007f}, 0.0026f, 0.0026f, 0.0f},
            {spurBase + Vec3{-sx * 0.026f, 0.018f, 0.015f}, 0.0008f, 0.0008f, 0.0f},
        };
        appendTubeLoft(mesh, spur, 3, 14, 2, 2.0f, beakCol * 0.96f, 0.70f, true, true);

        // Articulated 4 toes with 3D scute relief, rounded plantar pads, and curved talons
        struct ToeSpec { float dx, dy, len, r; };
        const ToeSpec toes[4] = {
            { 0.000f, -1.00f, 0.068f, 0.0086f},
            {-sx * 0.44f, -0.89f, 0.052f, 0.0078f},
            { sx * 0.46f, -0.88f, 0.054f, 0.0078f},
            {-sx * 0.14f,  0.98f, 0.032f, 0.0072f},
        };
        for (const auto& toe : toes) {
            Vec3 dir = normalize({toe.dx, toe.dy, 0.0f}, {0, -1, 0});
            Vec3 t0 = {footX, footY, 0.016f}; // merges smoothly up into metatarsal ankle joint!
            Vec3 t1 = t0 + dir * (toe.len * 0.28f); t1.z = 0.0112f;
            Vec3 t2 = t0 + dir * (toe.len * 0.56f); t2.z = 0.0095f;
            Vec3 t3 = t0 + dir * (toe.len * 0.82f); t3.z = 0.0085f;
            Vec3 t4 = t0 + dir * toe.len;           t4.z = 0.0074f;
            std::vector<SpineNode> toeNodes = {
                {t0, toe.r * 1.15f, toe.r * 0.98f, 0.0f},
                {t1, toe.r * 0.96f, toe.r * 0.86f, 0.0f},
                {t2, toe.r * 1.04f, toe.r * 0.88f, 0.0f},
                {t3, toe.r * 0.84f, toe.r * 0.74f, 0.0f},
                {t4, toe.r * 0.66f, toe.r * 0.60f, 0.0f},
            };
            appendTubeLoft(mesh, toeNodes, 5, 18, 3, 3.0f, legCol * 0.96f, 0.25f, true, true, 0.00050f);

            Vec3 c1 = t4 + dir * 0.007f; c1.z = 0.0062f;
            Vec3 c2 = t4 + dir * 0.014f; c2.z = 0.0015f;
            std::vector<SpineNode> clawNodes = {
                {t4, toe.r * 0.54f, toe.r * 0.52f, 0.0f},
                {c1, toe.r * 0.36f, toe.r * 0.38f, 0.0f},
                {c2, 0.0009f, 0.0009f, 0.0f},
            };
            appendTubeLoft(mesh, clawNodes, 3, 12, 2, 2.0f, beakCol * 0.72f, 0.65f, true, true);
        }
    }

    size_t nTris = mesh.indices.size() / 3;
    mesh.triTract.resize(nTris);
    mesh.triArea.resize(nTris);
    for (size_t t = 0; t < nTris; ++t) {
        const auto& v0 = mesh.vertices[mesh.indices[t * 3 + 0]];
        const auto& v1 = mesh.vertices[mesh.indices[t * 3 + 1]];
        const auto& v2 = mesh.vertices[mesh.indices[t * 3 + 2]];
        mesh.triArea[t] = 0.5f * length(cross(v1.pos_u.xyz() - v0.pos_u.xyz(), v2.pos_u.xyz() - v0.pos_u.xyz()));
        mesh.triTract[t] = static_cast<uint32_t>(v0.meta.z + 0.5f);
    }
    return mesh;
}

inline void exportBareMeshOBJ(const BareMesh& mesh, const std::string& path) {
    std::ofstream out(path);
    if (!out) return;
    out << "# Aethera Procedural Rooster Bare Anatomy R4 (Z-up, -Y anterior)\n";
    for (const auto& v : mesh.vertices) out << "v " << v.pos_u.x << " " << v.pos_u.y << " " << v.pos_u.z << "\n";
    for (const auto& v : mesh.vertices) out << "vn " << v.normal_v.x << " " << v.normal_v.y << " " << v.normal_v.z << "\n";
    for (size_t i = 0; i + 2 < mesh.indices.size(); i += 3) {
        uint32_t a = mesh.indices[i] + 1, b = mesh.indices[i + 1] + 1, c = mesh.indices[i + 2] + 1;
        out << "f " << a << "//" << a << " " << b << "//" << b << " " << c << "//" << c << "\n";
    }
}

} // namespace arena
