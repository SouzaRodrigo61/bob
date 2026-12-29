#pragma once
// Aethera Bio-Surface Arena — Deterministic Pterylography Solver & Groom Guides
// Directly consumes Gate G0 contracts: bio_surface_types.h & feather_types.h
// License: MIT

#include "../../contracts/bio_surface_types.h"
#include "feather_templates.hpp"
#include "rooster_anatomy.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace arena {

struct PlumageStyle {
    Vec3 albedo;
    float iridMix = 0.0f;
    float filmNm = 515.0f;
};

inline PlumageStyle evaluateRoosterColor(uint32_t tractId, Vec3 pos, float seed01) {
    PlumageStyle s{};
    float v = (seed01 - 0.5f) * 0.14f;
    switch (tractId) {
        case 0:
            s.albedo = {0.09f + v * 0.2f, 0.07f + v * 0.15f, 0.06f + v * 0.12f};
            break;
        case 1:
            s.albedo = {0.14f + v * 0.25f, 0.09f + v * 0.15f, 0.06f + v * 0.1f};
            break;
        case 2: {
            // Calibrated against ref_rooster_adult.jpg: deep slate-obsidian breast with crisp sheen & bronze collar lacing
            float upperBlend = smoothstep(0.32f, 0.37f, pos.z) * smoothstep(-0.03f, -0.09f, pos.y);
            Vec3 darkBreast = {0.072f + v * 0.14f, 0.078f + v * 0.14f, 0.088f + v * 0.15f};
            Vec3 chestnutLace = {0.28f + v * 0.18f, 0.10f + v * 0.09f, 0.025f};
            s.albedo = lerp3(darkBreast, chestnutLace, upperBlend * 0.72f);
            break;
        }
        case 3:
            s.albedo = {0.58f + v * 0.3f, 0.18f + v * 0.18f, 0.04f};
            break;
        case 4:
            s.albedo = {0.08f + v * 0.15f, 0.065f + v * 0.12f, 0.055f + v * 0.10f};
            break;
        case 5:
            s.albedo = {0.50f + v * 0.3f, 0.20f + v * 0.15f, 0.05f};
            break;
        case 6:
            if (pos.z < 0.280f && pos.y > 0.005f && pos.y < 0.075f) {
                s.albedo = {0.022f, 0.052f, 0.095f};
                s.iridMix = 0.82f;
                s.filmNm = 455.0f;
            } else {
                // Deep rich mahogany-chestnut wing bow (calibrated to ref_rooster_adult.jpg)
                s.albedo = {0.34f + v * 0.20f, 0.065f + v * 0.07f, 0.018f};
            }
            break;
        case 7:
            s.albedo = {0.025f, 0.045f, 0.040f};
            s.iridMix = 0.65f;
            s.filmNm = 520.0f;
            break;
        case 8: {
            // Calibrated warm copper-gold hackles transitioning smoothly into dark bronze at breast collar (no stray bright spikes!)
            float neckT = clampf((0.49f - pos.z) / 0.155f, 0.0f, 1.0f);
            Vec3 upperCopper = {0.46f, 0.13f, 0.018f};
            Vec3 midGold     = {0.62f, 0.25f, 0.025f};
            Vec3 lowerBronze = {0.20f, 0.065f, 0.018f};
            Vec3 c = (neckT < 0.62f) ? lerp3(upperCopper, midGold, neckT / 0.62f)
                                     : lerp3(midGold, lowerBronze, (neckT - 0.62f) / 0.38f);
            s.albedo = {clampf(c.x + v * 0.20f, 0.03f, 0.85f),
                        clampf(c.y + v * 0.14f, 0.015f, 0.65f),
                        clampf(c.z + v * 0.03f, 0.01f, 0.18f)};
            break;
        }
        case 9:
            s.albedo = {0.46f + v * 0.20f, 0.13f + v * 0.10f, 0.018f};
            break;
        case 10:
            s.albedo = {0.02f, 0.05f, 0.04f};
            s.iridMix = 0.92f;
            s.filmNm = 515.0f + (seed01 - 0.5f) * 35.0f;
            break;
        default:
            s.albedo = {0.3f, 0.25f, 0.2f};
            break;
    }
    return s;
}

inline Vec3 evaluateDirectionField(uint32_t tractId, Vec3 pos, Vec3 nrm) {
    Vec3 rawFlow = {0.0f, 1.0f, -0.25f};
    switch (tractId) {
        case 3: rawFlow = {0.0f, 0.94f, -0.34f}; break; // crown flows strictly backward, never over eyes!
        case 8: { // neck hackles drape smoothly downward along gravity & neck tangent (zero horizontal flare!)
            rawFlow = {0.0f, 0.26f, -0.96f};
            break;
        }
        case 2: rawFlow = {0.0f, 0.55f, -0.83f}; break; // breast contour flows down & back
        case 4: rawFlow = {0.0f, 0.28f, -0.96f}; break; // thighs flow downward cleanly
        case 5: {
            float sx = (pos.x >= 0.0f) ? 1.0f : -1.0f;
            return normalize({-sx * 0.14f, 0.96f, -0.22f});
        }
        case 6: {
            // Strictly hug wing flank posteriorly (ZERO shoulder coverts sticking out sideways!)
            float sx = (pos.x >= 0.0f) ? 1.0f : -1.0f;
            return normalize({-sx * 0.12f, 0.92f, -0.36f});
        }
        case 9: { // saddle drapes strictly backward & downward hugging the flanks (zero straw-skirt flare!)
            float sx = (pos.x >= 0.0f) ? 1.0f : -1.0f;
            return normalize({-sx * 0.06f, 0.52f, -0.85f});
        }
        case 7: rawFlow = {pos.x * 0.45f, 0.72f, 0.68f}; break;
        case 10: rawFlow = {pos.x * 0.30f, 0.55f, 0.82f}; break;
        default: rawFlow = {0.0f, 0.8f, -0.4f}; break;
    }
    if (tractId != 7 && tractId != 10) {
        Vec3 proj = rawFlow - nrm * dot(rawFlow, nrm);
        if (lengthSq(proj) > 1e-6f) return normalize(proj);
    }
    return normalize(rawFlow, {0, 1, 0});
}

inline ArenaInstance makeFeatherGPUInstance(
    Vec3 rootPos, Vec3 flowDir, Vec3 surfaceNrm, float liftRad,
    float lenScale, float widthScale, float clearanceOffset,
    float layerDepth, float overlapHeight, const PlumageStyle& style, float seed01
) {
    Vec3 tang = normalize(flowDir * std::cos(liftRad) + surfaceNrm * std::sin(liftRad), flowDir);
    Vec3 right = normalize(cross(tang, surfaceNrm), {1, 0, 0});
    Vec3 nrm = normalize(cross(right, tang), surfaceNrm);
    Vec3 pos = rootPos + surfaceNrm * clearanceOffset;

    float zScale = 0.5f * (lenScale + widthScale);
    Vec3 c0 = right * widthScale;
    Vec3 c1 = tang * lenScale;
    Vec3 c2 = nrm * zScale;

    ArenaInstance inst{};
    inst.row0 = {c0.x, c1.x, c2.x, pos.x};
    inst.row1 = {c0.y, c1.y, c2.y, pos.y};
    inst.row2 = {c0.z, c1.z, c2.z, pos.z};
    inst.tint_layer = {style.albedo, layerDepth};
    inst.feather_meta = {overlapHeight, style.iridMix, style.filmNm, seed01};
    // Custom Normal Transfer (smooth bare body normal) + Layer AO (0.48 inner .. 1.0 outer)
    float layerAO = clampf(1.0f - layerDepth * 0.55f, 0.48f, 1.0f);
    inst.bodyNormal_ao = {surfaceNrm, layerAO};
    return inst;
}

struct RoosterPlumageData {
    std::vector<aethera::bio::SurfaceAnchor> anchors;
    std::vector<aethera::FeatherInstance> cpuInstances;
    std::array<std::vector<ArenaInstance>, 8> gpuInstancesByTemplate;
    std::vector<ArenaVertex> guideVertices;
    std::vector<uint32_t> guideIndices;
    uint32_t totalFeathers = 0;
};

inline void appendGuideLine(
    RoosterPlumageData& out, Vec3 start, Vec3 dir, Vec3 nrm,
    float len, float archRad, Vec3 color
) {
    const int steps = 8;
    const float halfW = 0.0014f;
    Vec3 side = normalize(cross(dir, nrm), {1, 0, 0});
    uint32_t baseV = static_cast<uint32_t>(out.guideVertices.size());

    Vec3 cur = start + nrm * 0.0035f;
    float ds = len / float(steps);
    for (int i = 0; i <= steps; ++i) {
        float t = float(i) / float(steps);
        float a = archRad * t * t;
        Vec3 d = normalize(dir * std::cos(a) - nrm * std::sin(a), dir);
        Vec3 c = lerp3(color, {1.0f, 0.96f, 0.80f}, t * 0.45f);
        for (float s : {-1.0f, 1.0f}) {
            ArenaVertex v{};
            v.pos_u = {cur + side * (s * halfW), s};
            v.normal_v = {nrm, t};
            v.tangent_mat = {d, 7.0f};
            v.color_extra = {c, 0.0f};
            v.meta = {0.0f, 1.0f, 0.0f, 0.0f};
            out.guideVertices.push_back(v);
        }
        cur += d * ds;
    }
    for (int i = 0; i < steps; ++i) {
        uint32_t a = baseV + i * 2, b = a + 1, c = a + 2, d = a + 3;
        out.guideIndices.push_back(a); out.guideIndices.push_back(c); out.guideIndices.push_back(b);
        out.guideIndices.push_back(b); out.guideIndices.push_back(c); out.guideIndices.push_back(d);
    }
}

inline RoosterPlumageData generateRoosterPlumage(const BareMesh& bare, uint32_t globalSeed = 0xA37E2A01u) {
    RoosterPlumageData out;
    Rng rng(globalSeed);

    struct TractBudget {
        uint32_t tractId, templateId, layerPriority, budget;
        float baseLift, minClearance, lenScale, widthScale;
    };
    const TractBudget tracts[11] = {
        {0, 7, 0,  800, 0.14f, 0.0014f, 1.30f, 1.30f},
        {1, 6, 1,  650, 0.12f, 0.0024f, 1.20f, 1.20f},
        {2, 0, 2, 2400, 0.11f, 0.0038f, 1.24f, 1.34f},
        {3, 0, 2,  460, 0.09f, 0.0022f, 0.44f, 0.52f},
        {4, 0, 2,  720, 0.11f, 0.0036f, 1.08f, 1.24f},
        {5, 2, 3,   44, 0.08f, 0.0040f, 0.92f, 1.05f},
        {6, 1, 4,  680, 0.10f, 0.0054f, 1.08f, 1.24f},
        {7, 3, 3,   24, 0.12f, 0.0030f, 0.66f, 1.08f},
        {8, 4, 4, 1550, 0.10f, 0.0048f, 1.04f, 1.28f},
        {9, 5, 4,  680, 0.04f, 0.0044f, 0.86f, 1.24f},
        {10,3, 5,   28, 0.12f, 0.0042f, 1.08f, 1.14f},
    };

    std::array<std::vector<uint32_t>, 11> tractTris;
    std::array<std::vector<float>, 11> tractCdf;
    for (size_t t = 0; t < bare.triTract.size(); ++t) {
        uint32_t tid = bare.triTract[t];
        if (tid >= 11 || bare.triArea[t] < 1e-8f) continue;
        tractTris[tid].push_back(uint32_t(t));
        if (tid == 2 || tid == 4) {
            tractTris[0].push_back(uint32_t(t));
            tractTris[1].push_back(uint32_t(t));
        }
    }
    for (int tid = 0; tid < 11; ++tid) {
        float acc = 0.0f;
        tractCdf[tid].reserve(tractTris[tid].size());
        for (uint32_t triIdx : tractTris[tid]) {
            acc += bare.triArea[triIdx];
            tractCdf[tid].push_back(acc);
        }
    }

    auto emitInstance = [&](uint32_t tractId, uint32_t templateId, uint32_t layerPrio,
                            uint32_t triId, float bu, float bv, Vec3 pos, Vec3 nrm, Vec3 flow,
                            float lift, float lenS, float widS, float clearance, float seed01,
                            bool emitGuide) {
        uint32_t localIdx = out.totalFeathers++;
        uint64_t rootId = aethera::bio::derive_root_id(globalSeed, tractId, triId, localIdx);
        Vec3 right = normalize(cross(flow, nrm), {1, 0, 0});

        aethera::bio::SurfaceAnchor anchor{};
        anchor.root_id = rootId;
        anchor.tri_id = triId;
        anchor.region_id = tractId;
        anchor.bary_u = bu;
        anchor.bary_v = bv;
        anchor.seed = uint32_t(rootId & 0xFFFFFFFFu);
        anchor.tract_index = tractId;
        anchor.rest_tangent = {flow.x, flow.y, flow.z, 1.0f};
        anchor.rest_bitangent = {right.x, right.y, right.z, 0.0f};
        anchor.rest_normal = {nrm.x, nrm.y, nrm.z, clearance};
        out.anchors.push_back(anchor);

        aethera::FeatherInstance fi{};
        fi.follicle_pos = {pos.x, pos.y, pos.z};
        fi.length_scale = lenS;
        fi.surface_normal = {nrm.x, nrm.y, nrm.z};
        fi.lift_angle_rad = lift;
        fi.flow_tangent = {flow.x, flow.y, flow.z};
        fi.width_scale = widS;
        fi.template_id = templateId;
        fi.tract_id = tractId;
        fi.layer_index = layerPrio;
        fi.shingle_order = localIdx;
        fi.clearance_offset = clearance;
        fi.seed = anchor.seed;
        out.cpuInstances.push_back(fi);

        PlumageStyle style = evaluateRoosterColor(tractId, pos, seed01);
        float layerDepth = clampf(1.0f - float(layerPrio) * 0.16f, 0.15f, 0.85f);
        float overlapH = clampf(0.20f + float(layerPrio) * 0.08f, 0.2f, 0.65f);
        out.gpuInstancesByTemplate[templateId].push_back(makeFeatherGPUInstance(
            pos, flow, nrm, lift, lenS, widS, clearance, layerDepth, overlapH, style, seed01));

        if (emitGuide) {
            Vec3 gcol = (tractId == 8) ? Vec3{1.0f, 0.72f, 0.15f}
                      : (tractId == 9) ? Vec3{0.95f, 0.28f, 0.45f}
                      : (tractId == 10 || tractId == 7) ? Vec3{0.12f, 0.92f, 0.68f}
                      : (tractId == 5 || tractId == 6) ? Vec3{0.96f, 0.48f, 0.14f}
                      : Vec3{0.25f, 0.65f, 0.98f};
            float gLen = (tractId == 10) ? 0.26f : (tractId == 7) ? 0.18f : (tractId == 5) ? 0.12f : 0.055f;
            float gArch = (tractId == 10) ? 1.85f : (tractId == 9) ? 0.85f : 0.35f;
            appendGuideLine(out, pos, flow, nrm, gLen, gArch, gcol);
        }
    };

    for (const auto& tb : tracts) {
        if (tb.tractId == 5 || tb.tractId == 7 || tb.tractId == 10) continue;
        const auto& tris = tractTris[tb.tractId];
        const auto& cdf = tractCdf[tb.tractId];
        if (tris.empty() || cdf.empty()) continue;
        float totalArea = cdf.back();

        for (uint32_t k = 0; k < tb.budget; ++k) {
            float uArea = (float(k) + rng.range(0.15f, 0.85f)) / float(tb.budget) * totalArea;
            auto it = std::lower_bound(cdf.begin(), cdf.end(), uArea);
            uint32_t triId = tris[std::min<size_t>(std::distance(cdf.begin(), it), tris.size() - 1)];

            float r1 = std::sqrt(rng.next01()), r2 = rng.next01();
            float bu = 1.0f - r1, bv = r1 * (1.0f - r2), bw = r1 * r2;
            const auto& v0 = bare.vertices[bare.indices[triId * 3 + 0]];
            const auto& v1 = bare.vertices[bare.indices[triId * 3 + 1]];
            const auto& v2 = bare.vertices[bare.indices[triId * 3 + 2]];

            Vec3 pos = v0.pos_u.xyz() * bu + v1.pos_u.xyz() * bv + v2.pos_u.xyz() * bw;
            Vec3 nrm = normalize(v0.normal_v.xyz() * bu + v1.normal_v.xyz() * bv + v2.normal_v.xyz() * bw);

            // Strict 3D ocular, facial-mask, beak & comb exclusion (zero feathers covering eye or red cheek!)
            Vec3 eyeL{-0.022f, -0.127f, 0.498f}, eyeR{0.022f, -0.127f, 0.498f};
            if (length(pos - eyeL) < 0.024f || length(pos - eyeR) < 0.024f) continue;
            if (pos.z > 0.460f && pos.y < -0.100f && pos.z < 0.514f) continue;
            if (pos.z > 0.480f && pos.y < -0.132f) continue;
            // Keep anterior wing bow filled while preventing clipping into sternum (tight posterior flow keeps shoulders sleek)
            if (tb.tractId == 6 && pos.y < -0.032f) continue;

            Vec3 flow = evaluateDirectionField(tb.tractId, pos, nrm);
            Vec3 side = normalize(cross(flow, nrm), {1, 0, 0});
            flow = normalize(flow + side * rng.range(-0.08f, 0.08f), flow);

            float lenMod = tb.lenScale * rng.range(0.86f, 1.14f);
            float widMod = tb.widthScale * rng.range(0.88f, 1.12f);
            if (tb.tractId == 8) {
                float neckFrac = clampf((0.48f - pos.z) / 0.13f, 0.0f, 1.0f);
                // Shorten lowest hackles near breast so zero stray orange tips pierce the dark lower breast
                float bottomTrim = smoothstep(0.340f, 0.375f, pos.z);
                lenMod *= lerpf(0.50f, 1.22f, neckFrac) * lerpf(0.58f, 1.0f, bottomTrim);
                widMod *= lerpf(0.75f, 1.16f, neckFrac);
            } else if (tb.tractId == 9) {
                float rearFrac = clampf((pos.y - 0.02f) / 0.11f, 0.0f, 1.0f);
                lenMod *= lerpf(0.78f, 1.24f, rearFrac);
            }

            float clearance = tb.minClearance + rng.range(0.0f, 0.0014f);
            float lift = tb.baseLift + rng.range(-0.02f, 0.03f);
            bool emitGuide = (tb.tractId >= 2) && (k % 36 == 0);
            emitInstance(tb.tractId, tb.templateId, tb.layerPriority, triId, bu, bv,
                         pos, nrm, flow, lift, lenMod, widMod, clearance, rng.next01(), emitGuide);
        }
    }

    // Folded wing flight remiges (Tract 5)
    for (int side : {-1, 1}) {
        float sx = float(side);
        for (int i = 0; i < 22; ++i) {
            float f = float(i) / 21.0f;
            Vec3 root = {sx * lerpf(0.088f, 0.068f, f), lerpf(-0.015f, 0.085f, f), lerpf(0.278f, 0.256f, f)};
            Vec3 nrm = normalize({sx * 0.92f, 0.12f, lerpf(0.25f, -0.15f, f)});
            Vec3 flow = normalize({-sx * 0.16f, 0.96f, lerpf(-0.24f, -0.05f, f)});
            emitInstance(5, 2, 3, 0, 0.33f, 0.33f, root, nrm, flow, 0.06f,
                         lerpf(0.72f, 1.06f, std::sin(f * kPi * 0.85f + 0.2f)),
                         lerpf(1.05f, 0.85f, f), 0.0018f + f * 0.0020f, rng.next01(), (i % 4 == 0));
        }
    }

    // Facial micro-feather transition ring (4-8mm micro-feathers around organic curved cheek/earlobe/brow border!)
    for (int side : {-1, 1}) {
        float sx = float(side);
        for (int k = 0; k < 180; ++k) {
            float t = float(k) / 179.0f;
            float ang = lerpf(-0.62f * kPi, 0.58f * kPi, t); // wraps rear & bottom & top brow of facial mask
            float radY = 0.024f + rng.range(0.0f, 0.013f);
            float radZ = 0.020f + rng.range(0.0f, 0.012f);
            Vec3 pos = {sx * lerpf(0.022f, 0.025f, rng.next01()),
                        -0.118f + std::cos(ang) * radY,
                        0.492f + std::sin(ang) * radZ};
            if (pos.y < -0.112f && pos.z > 0.474f && pos.z < 0.508f) continue; // keep eye & red cheek 100% clear
            Vec3 nrm = normalize({sx * 0.90f, std::cos(ang) * 0.35f, std::sin(ang) * 0.35f});
            Vec3 flow = normalize({sx * 0.08f, 0.55f, -0.82f});
            if (pos.z > 0.506f) flow = normalize({sx * 0.05f, 0.96f, -0.25f}); // brow flows strictly back
            float distGrow = smoothstep(0.022f, 0.036f, std::hypot(pos.y + 0.122f, pos.z - 0.494f));
            float lenS = lerpf(0.14f, 0.34f, distGrow) * rng.range(0.85f, 1.15f);
            float widS = lerpf(0.18f, 0.36f, distGrow) * rng.range(0.85f, 1.15f);
            emitInstance(8, 0, 3, 0, 0.33f, 0.33f, pos, nrm, flow, 0.06f, lenS, widS, 0.0014f, rng.next01(), false);
        }
    }

    // Cervical-pectoral collar & dorsal cape mantle (100% closes dorsal neck-base bald ring seen in top view!)
    for (int k = 0; k < 420; ++k) {
        float ang = (float(k) / 420.0f) * kTwoPi + rng.range(-0.04f, 0.04f);
        float z = rng.range(0.312f, 0.392f);
        float rX = lerpf(0.072f, 0.044f, (z - 0.312f) / 0.080f);
        float rY = lerpf(0.070f, 0.044f, (z - 0.312f) / 0.080f);
        Vec3 pos = {std::cos(ang) * rX, -0.076f + std::sin(ang) * rY, z};
        Vec3 nrm = normalize({std::cos(ang), std::sin(ang), 0.18f});
        Vec3 flow = normalize({std::cos(ang) * 0.08f, 0.36f, -0.92f});
        uint32_t tr = (z > 0.358f) ? 8u : 2u;
        emitInstance(tr, 0, 3, 0, 0.33f, 0.33f, pos, nrm, flow, 0.07f,
                     rng.range(0.84f, 1.10f), rng.range(1.02f, 1.28f), 0.0034f, rng.next01(), false);
    }
    // Dedicated dorsal cape & upper-back mantle sweeping posteriorly across neck-base -> back -> saddle -> tail base!
    for (int k = 0; k < 380; ++k) {
        float u = rng.next01();
        float y = lerpf(-0.088f, 0.135f, u);
        float maxX = lerpf(0.048f, 0.068f, std::sin(u * kPi * 0.85f + 0.15f));
        float x = rng.range(-maxX, maxX);
        float archZ = lerpf(0.395f, 0.348f, smoothstep(-0.088f, -0.020f, y))
                    - 0.012f * (x * x) / std::max(maxX * maxX, 1e-4f);
        if (y > 0.01f) archZ = lerpf(0.350f, 0.336f, (y - 0.01f) / 0.125f)
                             - 0.014f * (x * x) / std::max(maxX * maxX, 1e-4f);
        Vec3 pos = {x, y, archZ};
        Vec3 nrm = normalize({x * 6.0f, -0.10f, 1.0f});
        Vec3 flow = normalize({x * 1.2f, 0.94f, -0.32f});
        uint32_t tr = (y < -0.010f) ? 8u : 9u;
        emitInstance(tr, 4, 4, 0, 0.33f, 0.33f, pos, nrm, flow, 0.05f,
                     rng.range(0.85f, 1.15f), rng.range(1.15f, 1.45f), 0.0036f, rng.next01(), false);
    }

    // Tapered tibiotarsal hock cuff (soft overlapping feathers tapering into yellow shank — ZERO square trouser cut!)
    for (int side : {-1, 1}) {
        float sx = float(side);
        for (int k = 0; k < 120; ++k) {
            float ang = (float(k) / 120.0f) * kTwoPi + rng.range(-0.05f, 0.05f);
            float t = rng.next01(); // 0 = upper knee, 1 = lower hock taper
            float z = lerpf(0.172f, 0.136f, t);
            float rad = lerpf(0.023f, 0.0125f, t);
            Vec3 pos = {sx * 0.048f + std::cos(ang) * rad, 0.017f + std::sin(ang) * rad, z};
            Vec3 nrm = normalize({std::cos(ang), std::sin(ang), -0.15f});
            Vec3 flow = normalize({-std::cos(ang) * 0.14f, -std::sin(ang) * 0.14f, -0.98f}); // hugs inward onto hock!
            float lenS = lerpf(0.72f, 0.36f, t) * rng.range(0.85f, 1.15f);
            float widS = lerpf(0.82f, 0.44f, t) * rng.range(0.85f, 1.15f);
            emitInstance(4, 0, 2, 0, 0.33f, 0.33f, pos, nrm, flow, 0.04f, lenS, widS, 0.0018f, rng.next01(), false);
        }
    }

    // Tail rectrices (Tract 7) & sweeping iridescent sickles (Tract 10):
    // Volumetric layered inverted-V fan (broad inner rectrices + arched sickles — real 3D volume from rear!)
    for (int i = 0; i < 28; ++i) {
        float sx = (i % 2 == 0) ? -1.0f : 1.0f;
        float rank = float(i / 2) / 13.0f;
        Vec3 root = {sx * lerpf(0.005f, 0.024f, rank), lerpf(0.145f, 0.130f, rank), lerpf(0.326f, 0.292f, rank)};
        Vec3 flow = normalize({sx * lerpf(0.06f, 0.22f, rank), lerpf(0.58f, 0.86f, rank), lerpf(0.80f, 0.28f, rank)});
        Vec3 nrm = normalize({sx * lerpf(0.24f, 0.46f, rank), -0.62f, 0.64f});
        emitInstance(7, 3, 3, 0, 0.33f, 0.33f, root, nrm, flow, 0.07f,
                     lerpf(0.76f, 0.56f, rank) * rng.range(0.95f, 1.05f),
                     lerpf(1.38f, 1.10f, rank), 0.002f + rank * 0.0015f, rng.next01(), (i % 4 == 0));
    }
    for (int i = 0; i < 32; ++i) {
        float sx = (i % 2 == 0) ? -1.0f : 1.0f;
        float rank = float(i / 2) / 15.0f;
        Vec3 root = {sx * lerpf(0.003f, 0.020f, rank), lerpf(0.140f, 0.128f, rank), lerpf(0.334f, 0.302f, rank)};
        Vec3 flow = normalize({sx * lerpf(0.04f, 0.18f, rank), lerpf(0.38f, 0.70f, rank), lerpf(0.92f, 0.62f, rank)});
        Vec3 nrm = normalize({sx * lerpf(0.12f, 0.32f, rank), -0.80f, 0.54f});
        emitInstance(10, 3, 5, 0, 0.33f, 0.33f, root, nrm, flow, 0.05f,
                     lerpf(1.18f, 0.74f, rank) * rng.range(0.94f, 1.06f),
                     lerpf(1.24f, 0.96f, rank), 0.003f + (1.0f - rank) * 0.0025f, rng.next01(), (i % 4 == 0));
    }
    return out;
}

} // namespace arena
