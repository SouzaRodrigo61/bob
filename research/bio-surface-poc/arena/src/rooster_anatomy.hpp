#pragma once
// Aethera Bio-Surface Arena — Procedural Bare Rooster Anatomy Mesh Generator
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
    // Per-triangle tract classification for deterministic pterylography
    std::vector<uint32_t> triTract;
    std::vector<float> triArea;
};

struct SpineNode {
    Vec3 pos;
    float rx; // lateral half-width
    float rz; // dorsoventral half-height
    float zOffset; // asymmetry shift
};

// Classify a bare surface point into one of the rooster's anatomical tracts (0..13)
// 0..10 match rooster_tract_defaults in feather_templates.json
// 11 = comb/wattle, 12 = beak, 13 = tarsus/feet
inline uint32_t classifyRoosterTract(Vec3 p, Vec3 n, int partTag) {
    if (partTag == 1) return 11; // comb/wattle/face
    if (partTag == 2) return 12; // beak
    if (partTag == 3) return 13; // tarsus/feet/spurs
    if (partTag == 4) return 11; // eye
    if (partTag == 5) {
        // Folded wing: upper half = coverts (6), lower/rear = flight remiges (5)
        if (p.z > 0.255f || p.y < 0.04f) return 6;
        return 5;
    }
    if (partTag == 6) {
        // Thigh / drumstick
        return 4; // femoral_crural_flank
    }
    // Main body + neck + head + tail base
    if (p.z > 0.455f && p.y < -0.075f) return 3; // capital_crown_nape
    if (p.z > 0.345f && p.y < -0.020f) return 8; // cervical_hackles
    if (p.y > 0.115f && p.z > 0.295f) return 10; // caudal_sickles_plume
    if (p.y > 0.115f) return 7; // caudal_rectrices
    if (p.y > 0.025f && n.z > 0.20f) return 9; // dorsal_saddle_drape
    if (p.y < 0.03f && (n.y < 0.25f || n.z < 0.15f)) return 2; // pectoral_ventral_contour
    if (p.z < 0.23f) return 4; // femoral_crural_flank
    return 2; // pectoral_ventral_contour default
}

inline void appendTubeLoft(
    BareMesh& mesh,
    const std::vector<SpineNode>& spine,
    int ringsPerSeg,
    int segsAround,
    int partTag,
    float matId,
    Vec3 baseColor,
    float extraParam,
    bool closeStart = true,
    bool closeEnd = true,
    float lateralFlattening = 1.0f
) {
    // Catmull-Rom / linear interpolated spine samples
    std::vector<SpineNode> samples;
    for (size_t i = 0; i + 1 < spine.size(); ++i) {
        const auto& a = spine[i];
        const auto& b = spine[i + 1];
        int steps = (i + 2 == spine.size()) ? ringsPerSeg + 1 : ringsPerSeg;
        for (int s = 0; s < steps; ++s) {
            float t = float(s) / float(ringsPerSeg);
            SpineNode sn;
            sn.pos = lerp3(a.pos, b.pos, t);
            sn.rx = lerpf(a.rx, b.rx, t);
            sn.rz = lerpf(a.rz, b.rz, t);
            sn.zOffset = lerpf(a.zOffset, b.zOffset, t);
            samples.push_back(sn);
        }
    }

    uint32_t baseV = static_cast<uint32_t>(mesh.vertices.size());
    size_t nRings = samples.size();

    Vec3 prevRight = {1.0f, 0.0f, 0.0f};
    for (size_t r = 0; r < nRings; ++r) {
        Vec3 tang;
        if (r == 0) tang = normalize(samples[1].pos - samples[0].pos, {0, 1, 0});
        else if (r + 1 == nRings) tang = normalize(samples[r].pos - samples[r - 1].pos, {0, 1, 0});
        else tang = normalize(samples[r + 1].pos - samples[r - 1].pos, {0, 1, 0});

        Vec3 right;
        if (r == 0) {
            Vec3 ref = (std::abs(tang.z) > 0.85f) ? Vec3{0, 1, 0} : Vec3{0, 0, 1};
            right = normalize(cross(tang, ref), {1, 0, 0});
        } else {
            // Parallel transport to guarantee zero twist/pinch on vertical legs/neck
            Vec3 proj = prevRight - tang * dot(prevRight, tang);
            right = (lengthSq(proj) > 1e-6f) ? normalize(proj) : Vec3{1, 0, 0};
        }
        prevRight = right;
        Vec3 up = normalize(cross(right, tang), {0, 0, 1});

        float vFrac = float(r) / float(std::max<size_t>(1, nRings - 1));
        for (int j = 0; j <= segsAround; ++j) {
            float uFrac = float(j) / float(segsAround);
            float ang = uFrac * kTwoPi;
            float ca = std::cos(ang);
            float sa = std::sin(ang);

            Vec3 localOff = right * (ca * samples[r].rx * lateralFlattening)
                          + up * (sa * samples[r].rz + samples[r].zOffset);
            Vec3 pos = samples[r].pos + localOff;
            Vec3 nrm = normalize(right * (ca / std::max(samples[r].rx, 1e-4f))
                               + up * (sa / std::max(samples[r].rz, 1e-4f)), up);

            uint32_t tract = classifyRoosterTract(pos, nrm, partTag);
            float vMat = matId;
            Vec3 vCol = baseColor;
            float vExtra = extraParam;
            // Bare crimson facial mask around eyes on head sides
            if (partTag == 0 && pos.z > 0.472f && pos.z < 0.514f && pos.y < -0.105f && std::abs(pos.x) > 0.013f) {
                vMat = 1.0f;
                vCol = {0.70f, 0.09f, 0.09f};
                vExtra = 0.20f;
                tract = 11;
            }

            ArenaVertex vtx{};
            vtx.pos_u = {pos, uFrac};
            vtx.normal_v = {nrm, vFrac};
            vtx.tangent_mat = {tang, vMat};
            vtx.color_extra = {vCol, vExtra};
            vtx.meta = {0.5f, 0.9f, float(tract), 0.0f};
            mesh.vertices.push_back(vtx);
        }
    }

    int stride = segsAround + 1;
    for (size_t r = 0; r + 1 < nRings; ++r) {
        for (int j = 0; j < segsAround; ++j) {
            uint32_t i0 = baseV + uint32_t(r * stride + j);
            uint32_t i1 = baseV + uint32_t(r * stride + j + 1);
            uint32_t i2 = baseV + uint32_t((r + 1) * stride + j);
            uint32_t i3 = baseV + uint32_t((r + 1) * stride + j + 1);
            mesh.indices.push_back(i0); mesh.indices.push_back(i2); mesh.indices.push_back(i1);
            mesh.indices.push_back(i1); mesh.indices.push_back(i2); mesh.indices.push_back(i3);
        }
    }

    if (closeStart) {
        uint32_t cIdx = static_cast<uint32_t>(mesh.vertices.size());
        Vec3 tang = normalize(samples[0].pos - samples[1].pos, {0, -1, 0});
        ArenaVertex cv{};
        cv.pos_u = {samples[0].pos, 0.5f};
        cv.normal_v = {tang, 0.0f};
        cv.tangent_mat = {{1, 0, 0}, matId};
        cv.color_extra = {baseColor, extraParam};
        cv.meta = {0.5f, 0.9f, float(classifyRoosterTract(samples[0].pos, tang, partTag)), 0.0f};
        mesh.vertices.push_back(cv);
        for (int j = 0; j < segsAround; ++j) {
            mesh.indices.push_back(cIdx);
            mesh.indices.push_back(baseV + j);
            mesh.indices.push_back(baseV + j + 1);
        }
    }
    if (closeEnd) {
        uint32_t cIdx = static_cast<uint32_t>(mesh.vertices.size());
        Vec3 tang = normalize(samples.back().pos - samples[nRings - 2].pos, {0, 1, 0});
        ArenaVertex cv{};
        cv.pos_u = {samples.back().pos, 0.5f};
        cv.normal_v = {tang, 1.0f};
        cv.tangent_mat = {{1, 0, 0}, matId};
        cv.color_extra = {baseColor, extraParam};
        cv.meta = {0.5f, 0.9f, float(classifyRoosterTract(samples.back().pos, tang, partTag)), 0.0f};
        mesh.vertices.push_back(cv);
        uint32_t lastRing = baseV + uint32_t((nRings - 1) * stride);
        for (int j = 0; j < segsAround; ++j) {
            mesh.indices.push_back(cIdx);
            mesh.indices.push_back(lastRing + j + 1);
            mesh.indices.push_back(lastRing + j);
        }
    }
}

inline void appendEllipsoid(
    BareMesh& mesh,
    Vec3 center,
    Vec3 radii,
    int stacks,
    int slices,
    int partTag,
    float matId,
    Vec3 color,
    float extraParam
) {
    uint32_t baseV = static_cast<uint32_t>(mesh.vertices.size());
    for (int i = 0; i <= stacks; ++i) {
        float v = float(i) / float(stacks);
        float phi = v * kPi;
        float sp = std::sin(phi), cp = std::cos(phi);
        for (int j = 0; j <= slices; ++j) {
            float u = float(j) / float(slices);
            float theta = u * kTwoPi;
            float st = std::sin(theta), ct = std::cos(theta);
            Vec3 unit = {sp * ct, sp * st, cp};
            Vec3 pos = center + Vec3{unit.x * radii.x, unit.y * radii.y, unit.z * radii.z};
            Vec3 nrm = normalize({unit.x / radii.x, unit.y / radii.y, unit.z / radii.z}, {0, 0, 1});
            Vec3 tang = normalize({-st, ct, 0.0f}, {1, 0, 0});
            ArenaVertex vtx{};
            vtx.pos_u = {pos, u};
            vtx.normal_v = {nrm, v};
            vtx.tangent_mat = {tang, matId};
            vtx.color_extra = {color, extraParam};
            vtx.meta = {0.5f, 0.9f, float(classifyRoosterTract(pos, nrm, partTag)), 0.0f};
            mesh.vertices.push_back(vtx);
        }
    }
    int stride = slices + 1;
    for (int i = 0; i < stacks; ++i) {
        for (int j = 0; j < slices; ++j) {
            uint32_t a = baseV + i * stride + j;
            uint32_t b = a + 1;
            uint32_t c = a + stride;
            uint32_t d = c + 1;
            mesh.indices.push_back(a); mesh.indices.push_back(c); mesh.indices.push_back(b);
            mesh.indices.push_back(b); mesh.indices.push_back(c); mesh.indices.push_back(d);
        }
    }
}

// Build complete anatomically proportional bare rooster mesh (Z-up, -Y front, +Y tail)
inline BareMesh buildRoosterBareAnatomy() {
    BareMesh mesh;
    const Vec3 dermalCol = {0.58f, 0.44f, 0.36f};
    const Vec3 combCol   = {0.72f, 0.09f, 0.09f};
    const Vec3 beakCol   = {0.68f, 0.56f, 0.32f};
    const Vec3 legCol    = {0.76f, 0.58f, 0.22f};

    // 1. Main Torso + Neck + Head + Tail Uropygium (continuous smooth anatomical loft)
    std::vector<SpineNode> bodySpine = {
        // Head front -> crown -> nape
        {{0.0f, -0.145f, 0.495f}, 0.016f, 0.018f, 0.0f},
        {{0.0f, -0.125f, 0.502f}, 0.025f, 0.026f, 0.0f},
        {{0.0f, -0.100f, 0.492f}, 0.024f, 0.025f, 0.0f},
        // Graceful S-curved neck
        {{0.0f, -0.088f, 0.455f}, 0.026f, 0.027f, 0.0f},
        {{0.0f, -0.092f, 0.415f}, 0.034f, 0.036f, 0.0f},
        {{0.0f, -0.096f, 0.375f}, 0.048f, 0.048f, 0.0f},
        // Proud projecting breast & broad chest
        {{0.0f, -0.080f, 0.320f}, 0.072f, 0.076f, -0.008f},
        {{0.0f, -0.035f, 0.285f}, 0.084f, 0.086f, -0.010f},
        {{0.0f,  0.025f, 0.275f}, 0.080f, 0.080f, -0.006f},
        // Saddle / lower back tapering toward tail base
        {{0.0f,  0.085f, 0.285f}, 0.062f, 0.064f,  0.004f},
        {{0.0f,  0.130f, 0.308f}, 0.040f, 0.044f,  0.006f},
        // Uropygium (pygostyle tail base)
        {{0.0f,  0.155f, 0.330f}, 0.018f, 0.022f,  0.004f},
    };
    appendTubeLoft(mesh, bodySpine, 4, 32, 0, 0.0f, dermalCol, 0.55f, true, true);

    // 2. Folded Wings (Left & Right almond-shaped anatomical wing shells)
    for (int side : {-1, 1}) {
        float sx = float(side);
        std::vector<SpineNode> wingSpine = {
            {{sx * 0.068f, -0.045f, 0.312f}, 0.016f, 0.022f, 0.0f},
            {{sx * 0.084f, -0.010f, 0.295f}, 0.024f, 0.042f, 0.0f},
            {{sx * 0.086f,  0.040f, 0.278f}, 0.023f, 0.044f, 0.0f},
            {{sx * 0.072f,  0.095f, 0.268f}, 0.017f, 0.032f, 0.0f},
            {{sx * 0.046f,  0.132f, 0.272f}, 0.008f, 0.014f, 0.0f},
        };
        appendTubeLoft(mesh, wingSpine, 3, 20, 5, 0.0f, dermalCol, 0.45f, true, true);
    }

    // 3. Single Serrated Comb (5 distinct fleshy points with thin translucent tips)
    {
        // Comb base ridge along crown
        std::vector<SpineNode> combBase = {
            {{0.0f, -0.150f, 0.514f}, 0.0045f, 0.008f, 0.0f},
            {{0.0f, -0.132f, 0.528f}, 0.0055f, 0.013f, 0.0f},
            {{0.0f, -0.106f, 0.530f}, 0.0060f, 0.015f, 0.0f},
            {{0.0f, -0.076f, 0.522f}, 0.0052f, 0.013f, 0.0f},
            {{0.0f, -0.056f, 0.514f}, 0.0038f, 0.008f, 0.0f},
        };
        appendTubeLoft(mesh, combBase, 2, 14, 1, 1.0f, combCol, 0.20f, true, true);

        // 5 prominent comb serrations (matching ref_rooster_adult.jpg)
        struct CombPoint { float y; float zBase; float zTip; float yTilt; float r; };
        const CombPoint pts[5] = {
            {-0.140f, 0.524f, 0.556f, -0.005f, 0.0062f},
            {-0.122f, 0.530f, 0.574f, -0.002f, 0.0072f},
            {-0.102f, 0.531f, 0.578f,  0.003f, 0.0074f},
            {-0.082f, 0.526f, 0.568f,  0.008f, 0.0068f},
            {-0.064f, 0.518f, 0.550f,  0.014f, 0.0058f},
        };
        for (const auto& cp : pts) {
            std::vector<SpineNode> spike = {
                {{0.0f, cp.y, cp.zBase}, cp.r * 0.65f, cp.r * 1.15f, 0.0f},
                {{0.0f, cp.y + cp.yTilt * 0.5f, lerpf(cp.zBase, cp.zTip, 0.55f)}, cp.r * 0.48f, cp.r * 0.85f, 0.0f},
                {{0.0f, cp.y + cp.yTilt, cp.zTip}, cp.r * 0.22f, cp.r * 0.35f, 0.0f},
            };
            appendTubeLoft(mesh, spike, 2, 12, 1, 1.0f, combCol, 0.12f, true, true);
        }
    }

    // 4. Paired Fleshy Wattles & Facial Mask / Earlobes
    for (int side : {-1, 1}) {
        float sx = float(side);
        // Pendant wattle hanging below beak/throat
        std::vector<SpineNode> wattle = {
            {{sx * 0.011f, -0.140f, 0.474f}, 0.0045f, 0.008f, 0.0f},
            {{sx * 0.015f, -0.136f, 0.456f}, 0.0050f, 0.014f, 0.0f},
            {{sx * 0.014f, -0.130f, 0.436f}, 0.0042f, 0.015f, 0.0f},
            {{sx * 0.011f, -0.126f, 0.422f}, 0.0025f, 0.008f, 0.0f},
        };
        appendTubeLoft(mesh, wattle, 2, 14, 1, 1.0f, combCol, 0.14f, true, true);

        // Cheek / orbital bare red skin pad (neatly recessed behind eye)
        appendEllipsoid(mesh, {sx * 0.0175f, -0.126f, 0.495f}, {0.0065f, 0.018f, 0.012f}, 12, 16, 1, 1.0f, combCol * 0.92f, 0.22f);
        // Earlobe
        appendEllipsoid(mesh, {sx * 0.022f, -0.108f, 0.484f}, {0.0045f, 0.008f, 0.010f}, 8, 12, 1, 1.0f, combCol * 1.05f, 0.16f);

        // Eye (glossy amber iris + black pupil oriented cleanly along +/-X outward axis)
        {
            uint32_t eyeStart = static_cast<uint32_t>(mesh.vertices.size());
            Vec3 eyeC = {sx * 0.0225f, -0.127f, 0.498f};
            appendEllipsoid(mesh, eyeC, {0.0058f, 0.0058f, 0.0058f}, 12, 16, 4, 4.0f, {0.9f, 0.45f, 0.05f}, 0.5f);
            for (size_t vi = eyeStart; vi < mesh.vertices.size(); ++vi) {
                Vec3 rel = normalize(mesh.vertices[vi].pos_u.xyz() - eyeC, {sx, 0, 0});
                // Project onto lateral eye plane so UV (0.5, 0.5) is directly facing outward (+X / -X)
                float eu = 0.5f + 0.5f * (rel.y * sx);
                float ev = 0.5f + 0.5f * rel.z;
                // Back hemisphere gets outer iris color
                if (rel.x * sx < 0.0f) { eu = 0.0f; ev = 0.0f; }
                mesh.vertices[vi].pos_u.w = eu;
                mesh.vertices[vi].normal_v.w = ev;
            }
        }
    }

    // 5. Curved Keratin Beak (Upper maxilla hooked + Lower mandible)
    {
        std::vector<SpineNode> upperBeak = {
            {{0.0f, -0.148f, 0.494f}, 0.0095f, 0.0095f, 0.0f},
            {{0.0f, -0.168f, 0.490f}, 0.0062f, 0.0068f, 0.0f},
            {{0.0f, -0.184f, 0.481f}, 0.0024f, 0.0030f, 0.0f},
            {{0.0f, -0.190f, 0.474f}, 0.0007f, 0.0009f, 0.0f},
        };
        appendTubeLoft(mesh, upperBeak, 2, 14, 2, 2.0f, beakCol, 0.60f, true, true);

        std::vector<SpineNode> lowerBeak = {
            {{0.0f, -0.146f, 0.484f}, 0.0075f, 0.0055f, 0.0f},
            {{0.0f, -0.166f, 0.482f}, 0.0046f, 0.0038f, 0.0f},
            {{0.0f, -0.180f, 0.478f}, 0.0016f, 0.0015f, 0.0f},
        };
        appendTubeLoft(mesh, lowerBeak, 2, 12, 2, 2.0f, beakCol * 0.90f, 0.50f, true, true);
    }

    // 6. Thighs (feathered), Scaled Tarsus (Shanks), Curved Horn Spurs, and 4-Toed Feet
    for (int side : {-1, 1}) {
        float sx = float(side);
        // Slightly asymmetric proud stride (one foot slightly forward)
        float footY = (side < 0) ? -0.025f : 0.015f;
        float footX = sx * 0.048f;

        // Thigh / Drumstick (feathered crural tract)
        std::vector<SpineNode> thigh = {
            {{sx * 0.048f,  0.010f, 0.245f}, 0.036f, 0.040f, 0.0f},
            {{sx * 0.048f,  0.015f, 0.190f}, 0.025f, 0.028f, 0.0f},
            {{sx * 0.048f,  0.018f, 0.145f}, 0.014f, 0.016f, 0.0f},
        };
        appendTubeLoft(mesh, thigh, 2, 16, 6, 0.0f, dermalCol, 0.50f, true, true);

        // Scaled Tarsus (Shank)
        std::vector<SpineNode> tarsus = {
            {{sx * 0.048f,  0.018f, 0.148f}, 0.0110f, 0.0120f, 0.0f},
            {{footX,        lerpf(0.016f, footY, 0.5f), 0.082f}, 0.0092f, 0.0105f, 0.0f},
            {{footX,        footY, 0.016f}, 0.0105f, 0.0110f, 0.0f},
        };
        appendTubeLoft(mesh, tarsus, 4, 14, 3, 3.0f, legCol, 0.25f, true, true);

        // Sharp Curved Horn Spur (pointing inward & slightly backward/upward)
        Vec3 spurBase = {footX - sx * 0.007f, lerpf(0.016f, footY, 0.65f) + 0.006f, 0.056f};
        std::vector<SpineNode> spur = {
            {spurBase, 0.0048f, 0.0048f, 0.0f},
            {spurBase + Vec3{-sx * 0.014f, 0.010f, 0.005f}, 0.0032f, 0.0032f, 0.0f},
            {spurBase + Vec3{-sx * 0.025f, 0.016f, 0.014f}, 0.0010f, 0.0010f, 0.0f},
        };
        appendTubeLoft(mesh, spur, 2, 10, 2, 2.0f, beakCol * 0.96f, 0.70f, true, true);

        // 4 Toes + Keratin Claws
        struct ToeSpec { float dx; float dy; float len; float r; };
        const ToeSpec toes[4] = {
            { 0.000f, -1.00f, 0.068f, 0.0062f}, // middle forward
            {-sx * 0.42f, -0.90f, 0.052f, 0.0054f}, // inner forward
            { sx * 0.46f, -0.88f, 0.054f, 0.0054f}, // outer forward
            {-sx * 0.12f,  0.98f, 0.032f, 0.0050f}, // rear hallux
        };
        for (const auto& toe : toes) {
            Vec3 dir = normalize({toe.dx, toe.dy, 0.0f}, {0, -1, 0});
            Vec3 t0 = {footX, footY, 0.010f};
            Vec3 t1 = t0 + dir * (toe.len * 0.55f); t1.z = 0.008f;
            Vec3 t2 = t0 + dir * toe.len; t2.z = 0.006f;
            std::vector<SpineNode> toeNodes = {
                {t0, toe.r, toe.r, 0.0f},
                {t1, toe.r * 0.82f, toe.r * 0.80f, 0.0f},
                {t2, toe.r * 0.56f, toe.r * 0.56f, 0.0f},
            };
            appendTubeLoft(mesh, toeNodes, 2, 10, 3, 3.0f, legCol * 0.96f, 0.25f, true, true);

            // Claw at tip
            Vec3 c1 = t2 + dir * 0.012f; c1.z = 0.002f;
            std::vector<SpineNode> clawNodes = {
                {t2, toe.r * 0.46f, toe.r * 0.46f, 0.0f},
                {c1, 0.0008f, 0.0008f, 0.0f},
            };
            appendTubeLoft(mesh, clawNodes, 1, 8, 2, 2.0f, beakCol * 0.78f, 0.65f, true, true);
        }
    }

    // Recompute triangle tract IDs and areas for deterministic barycentric surface anchoring
    size_t nTris = mesh.indices.size() / 3;
    mesh.triTract.resize(nTris);
    mesh.triArea.resize(nTris);
    for (size_t t = 0; t < nTris; ++t) {
        const auto& v0 = mesh.vertices[mesh.indices[t * 3 + 0]];
        const auto& v1 = mesh.vertices[mesh.indices[t * 3 + 1]];
        const auto& v2 = mesh.vertices[mesh.indices[t * 3 + 2]];
        Vec3 e1 = v1.pos_u.xyz() - v0.pos_u.xyz();
        Vec3 e2 = v2.pos_u.xyz() - v0.pos_u.xyz();
        mesh.triArea[t] = 0.5f * length(cross(e1, e2));
        mesh.triTract[t] = static_cast<uint32_t>(v0.meta.z + 0.5f);
    }

    return mesh;
}

inline void exportBareMeshOBJ(const BareMesh& mesh, const std::string& path) {
    std::ofstream out(path);
    if (!out) return;
    out << "# Aethera Procedural Rooster Bare Anatomy (Z-up, -Y anterior)\n";
    for (const auto& v : mesh.vertices) {
        out << "v " << v.pos_u.x << " " << v.pos_u.y << " " << v.pos_u.z << "\n";
    }
    for (const auto& v : mesh.vertices) {
        out << "vn " << v.normal_v.x << " " << v.normal_v.y << " " << v.normal_v.z << "\n";
    }
    for (size_t i = 0; i + 2 < mesh.indices.size(); i += 3) {
        uint32_t a = mesh.indices[i] + 1;
        uint32_t b = mesh.indices[i + 1] + 1;
        uint32_t c = mesh.indices[i + 2] + 1;
        out << "f " << a << "//" << a << " " << b << "//" << b << " " << c << "//" << c << "\n";
    }
}

} // namespace arena
