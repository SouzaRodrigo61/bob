#pragma once
// Aethera Bio-Surface Arena — 8 Canonical Parametric Feather Templates & 3D Volumetric LOD Builder
// Directly consumes Gate G0 contract: feather_types.h
// License: MIT

#include "../../contracts/feather_types.h"
#include "math_types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace arena {

inline std::array<aethera::FeatherTemplate, 8> makeCanonicalTemplates() {
    using namespace aethera;
    std::array<FeatherTemplate, 8> t{};

    // 0: contour (soft rounded teardrop breast/thigh feathers with full lush overlap)
    t[0] = FeatherTemplate{
        0u, 1u, 2.05f, 0.20f,
        {0.052f, 0.08f, 0.00050f, 0.00007f, 0.14f, 0.02f, 0.62f, 0.02f},
        {0.0205f, 0.50f, 0.18f, 1.6f, 0.72f, 0.44f, 34.0f, 0.14f, 0.0f, 0.0f, 0.0f, 0.92f},
        {0.0195f, 0.50f, 0.18f, 1.6f, 0.70f, 0.42f, 34.0f, 0.14f, 0.0f, 0.0f, 0.0f, 0.92f},
        {0.30f, 0.0032f, 0.24f, 0.72f}
    };
    // 1: coverts
    t[1] = FeatherTemplate{
        1u, 1u, 2.10f, 0.18f,
        {0.054f, 0.11f, 0.00072f, 0.00010f, 0.14f, 0.06f, 0.78f, 0.04f},
        {0.0130f, 0.54f, 0.26f, 2.0f, 0.66f, 0.38f, 38.0f, 0.14f, 0.0f, 0.0f, 0.0f, 0.94f},
        {0.0155f, 0.54f, 0.28f, 2.0f, 0.68f, 0.40f, 38.0f, 0.14f, 0.0f, 0.0f, 0.0f, 0.94f},
        {0.22f, 0.0024f, 0.16f, 0.55f}
    };
    // 2: flight (strong aerodynamic asymmetry + distal notch)
    t[2] = FeatherTemplate{
        2u, 2u, 1.65f, 0.16f,
        {0.145f, 0.20f, 0.00180f, 0.00022f, 0.22f, 0.16f, 0.96f, 0.09f},
        {0.0072f, 0.48f, 0.52f, 2.4f, 0.52f, 0.28f, 44.0f, 0.10f, 0.62f, 0.96f, 0.28f, 0.99f},
        {0.0182f, 0.50f, 0.44f, 2.2f, 0.60f, 0.34f, 42.0f, 0.12f, 0.72f, 0.95f, 0.12f, 0.98f},
        {0.10f, 0.0015f, 0.08f, 0.30f}
    };
    // 3: tail (rectrices & arched rooster sickles)
    t[3] = FeatherTemplate{
        3u, 2u, 1.90f, 0.22f,
        {0.310f, 0.12f, 0.00165f, 0.00016f, 2.25f, 0.12f, 0.86f, 0.14f},
        {0.0160f, 0.54f, 0.72f, 2.3f, 0.58f, 0.26f, 36.0f, 0.16f, 0.0f, 0.0f, 0.0f, 0.95f},
        {0.0180f, 0.54f, 0.72f, 2.3f, 0.60f, 0.28f, 36.0f, 0.16f, 0.0f, 0.0f, 0.0f, 0.95f},
        {0.14f, 0.0020f, 0.14f, 0.35f}
    };
    // 4: hackles (silky lanceolate neck/cape plumes hugging neck smoothly, zero spikes)
    t[4] = FeatherTemplate{
        4u, 1u, 2.40f, 0.14f,
        {0.082f, 0.08f, 0.00045f, 0.00005f, 0.16f, 0.02f, 0.52f, 0.02f},
        {0.0102f, 0.82f, 0.74f, 1.50f, 0.54f, 0.26f, 32.0f, 0.14f, 0.55f, 0.98f, 0.10f, 0.80f},
        {0.0102f, 0.82f, 0.74f, 1.50f, 0.54f, 0.26f, 32.0f, 0.14f, 0.55f, 0.98f, 0.10f, 0.80f},
        {0.20f, 0.0020f, 0.18f, 0.60f}
    };
    // 5: saddle (gravity-draping lower-back plumes curving smoothly down along flanks, zero straw-skirt flare!)
    t[5] = FeatherTemplate{
        5u, 1u, 2.30f, 0.16f,
        {0.095f, 0.08f, 0.00050f, 0.00005f, 0.62f, 0.03f, 0.48f, 0.04f},
        {0.0108f, 0.80f, 0.72f, 1.50f, 0.56f, 0.24f, 30.0f, 0.18f, 0.60f, 0.98f, 0.10f, 0.78f},
        {0.0108f, 0.80f, 0.72f, 1.50f, 0.56f, 0.24f, 30.0f, 0.18f, 0.60f, 0.98f, 0.10f, 0.78f},
        {0.22f, 0.0022f, 0.20f, 0.65f}
    };
    // 6: semiplumes (fluffy transitional)
    t[6] = FeatherTemplate{
        6u, 0u, 1.75f, 0.30f,
        {0.036f, 0.14f, 0.00028f, 0.00003f, 0.48f, 0.02f, 0.18f, 0.12f},
        {0.0135f, 0.72f, 0.42f, 1.30f, 0.92f, 0.64f, 24.0f, 0.42f, 0.0f, 0.0f, 0.0f, 0.12f},
        {0.0135f, 0.72f, 0.42f, 1.30f, 0.92f, 0.64f, 24.0f, 0.42f, 0.0f, 0.0f, 0.0f, 0.12f},
        {0.82f, 0.0075f, 0.56f, 0.90f}
    };
    // 7: down (plumulaceous insulating fluff)
    t[7] = FeatherTemplate{
        7u, 0u, 1.50f, 0.45f,
        {0.020f, 0.18f, 0.00014f, 0.00000f, 0.25f, 0.00f, 0.02f, 0.20f},
        {0.0130f, 0.50f, 0.15f, 1.10f, 1.22f, 0.98f, 20.0f, 0.65f, 0.0f, 0.0f, 0.0f, 0.00f},
        {0.0130f, 0.50f, 0.15f, 1.10f, 1.22f, 0.98f, 20.0f, 0.65f, 0.0f, 0.0f, 0.0f, 0.00f},
        {1.00f, 0.0105f, 0.85f, 0.98f}
    };
    return t;
}

inline float evalVaneWidth(const aethera::VaneSideParams& v, float t, float calFrac) {
    if (t <= calFrac) return 0.0f;
    float u = clampf((t - calFrac) / std::max(1.0f - calFrac, 1e-4f), 0.0f, 1.0f);
    float s = std::sin(kPi * std::pow(u, 0.88f));
    float env = v.max_width_m * std::pow(std::max(s, 0.0f), v.width_power)
              * (1.0f - v.tip_taper * std::pow(u, v.tip_power));
    if (v.notch_end_t > v.notch_start_t && v.notch_depth > 0.0f) {
        float n0 = smoothstep(v.notch_start_t - 0.04f, v.notch_start_t + 0.04f, t);
        float n1 = 1.0f - smoothstep(v.notch_end_t - 0.03f, v.notch_end_t + 0.03f, t);
        env *= (1.0f - v.notch_depth * n0 * n1);
    }
    return std::max(env, 0.0f);
}

struct TemplateMeshSlice {
    uint32_t vertexOffset = 0;
    uint32_t indexOffset = 0;
    uint32_t indexCount = 0;
};

struct FeatherTemplateLibrary {
    std::array<aethera::FeatherTemplate, 8> templates;
    TemplateMeshSlice slices[8][3]{}; // [templateId][lod] (0=Hero, 1=Mid, 2=Far)
    std::vector<ArenaVertex> vertices;
    std::vector<uint32_t> indices;
};

inline void appendFeatherTemplateLOD(
    FeatherTemplateLibrary& lib,
    uint32_t tid,
    int lod,
    float matId = 5.0f
) {
    const auto& tmpl = lib.templates[tid];
    const auto& r = tmpl.rachis;

    int segU = (lod == 0) ? ((tid == 3 || tid == 2) ? 18 : 12)
             : (lod == 1) ? ((tid == 3 || tid == 2) ? 8 : 6)
             : 3;
    int halfV = (lod == 0) ? 3 : 1;
    int cols = halfV * 2 + 1;
    float widthBoost = (lod == 2) ? 1.18f : (lod == 1 ? 1.06f : 1.0f);

    TemplateMeshSlice slice{};
    slice.vertexOffset = static_cast<uint32_t>(lib.vertices.size());
    slice.indexOffset = static_cast<uint32_t>(lib.indices.size());

    std::vector<Vec3> spinePos(segU + 1), spineTan(segU + 1), spineNrm(segU + 1), spineRight(segU + 1);
    Vec3 curP = {0.0f, 0.0f, 0.0f};
    float ds = r.length_m / float(segU);
    for (int i = 0; i <= segU; ++i) {
        float t = float(i) / float(segU);
        float arch = r.longitudinal_arch_rad * std::pow(t, 1.35f);
        float sweep = r.lateral_sweep_rad * std::pow(t, 1.25f);
        float twist = r.twist_rad * t;

        Vec3 dir = normalize({std::sin(sweep) * std::cos(arch * 0.4f),
                              std::cos(arch) * std::cos(sweep),
                              -std::sin(arch)}, {0, 1, 0});
        Vec3 baseUp = normalize({0.0f, std::sin(arch), std::cos(arch)}, {0, 0, 1});
        Vec3 baseRight = normalize(cross(dir, baseUp), {1, 0, 0});
        float ct = std::cos(twist), st = std::sin(twist);
        spinePos[i] = curP;
        spineTan[i] = dir;
        spineNrm[i] = normalize(baseUp * ct + baseRight * st, {0, 0, 1});
        spineRight[i] = normalize(baseRight * ct - baseUp * st, {1, 0, 0});
        if (i < segU) curP += dir * ds;
    }

    uint32_t baseV = static_cast<uint32_t>(lib.vertices.size());
    for (int i = 0; i <= segU; ++i) {
        float t = float(i) / float(segU);
        float wL = evalVaneWidth(tmpl.vane_left, t, r.calamus_fraction) * widthBoost;
        float wR = evalVaneWidth(tmpl.vane_right, t, r.calamus_fraction) * widthBoost;
        float shaftRad = lerpf(r.base_radius_m, r.tip_radius_m, t);
        float minHalfW = std::max(shaftRad * 1.4f, 0.00045f);
        if (t <= r.calamus_fraction) { wL = minHalfW; wR = minHalfW; }

        float plumWeight = smoothstep(tmpl.plumulaceous.fraction + 0.08f,
                                      std::max(tmpl.plumulaceous.fraction - 0.15f, 0.0f), t);

        for (int j = 0; j < cols; ++j) {
            float sNorm = float(j - halfV) / float(halfV);
            float absS = std::abs(sNorm);
            bool isLeft = (sNorm < 0.0f);
            const auto& sideP = isLeft ? tmpl.vane_left : tmpl.vane_right;
            float sideW = isLeft ? wL : wR;

            float lat = sNorm * sideW;
            float cupDrop = -std::sin(tmpl.transversal_cup_rad + sideP.barb_droop_rad * 0.5f)
                          * (absS * absS) * sideW;
            float rachisMask = (t <= r.calamus_fraction) ? 1.0f : std::exp(-absS * absS * 14.0f);
            float ridgeLift = shaftRad * 1.85f * rachisMask;

            float fluffWave = 0.0f;
            if (plumWeight > 0.01f && absS > 0.05f) {
                float phase = t * 23.0f + sNorm * 9.0f + float(tid) * 3.1f;
                fluffWave = std::sin(phase) * tmpl.plumulaceous.loft_thickness_m * plumWeight * absS * 0.55f;
            }

            float barbAng = lerpf(sideP.barb_angle_base_rad, sideP.barb_angle_tip_rad, t);
            float axialSkew = absS * sideW * 0.18f * std::cos(barbAng);

            Vec3 p = spinePos[i] + spineRight[i] * lat
                   + spineNrm[i] * (cupDrop + ridgeLift + fluffWave)
                   + spineTan[i] * axialSkew;
            float tiltAngle = (tmpl.transversal_cup_rad + sideP.barb_droop_rad * 0.5f) * sNorm;
            Vec3 nrm = normalize(spineNrm[i] * std::cos(tiltAngle) + spineRight[i] * std::sin(tiltAngle), spineNrm[i]);

            ArenaVertex vtx{};
            vtx.pos_u = {p, sNorm};
            vtx.normal_v = {nrm, t};
            vtx.tangent_mat = {spineTan[i], (tid == 3 || tid == 1) ? 6.0f : matId};
            vtx.color_extra = {{1.0f, 1.0f, 1.0f}, tmpl.plumulaceous.fraction};
            vtx.meta = {barbAng, sideP.barbule_zip, float(tid), rachisMask};
            lib.vertices.push_back(vtx);
        }
    }

    for (int i = 0; i < segU; ++i) {
        for (int j = 0; j < cols - 1; ++j) {
            uint32_t a = baseV + uint32_t(i * cols + j);
            uint32_t b = a + 1;
            uint32_t c = a + uint32_t(cols);
            uint32_t d = c + 1;
            lib.indices.push_back(a); lib.indices.push_back(c); lib.indices.push_back(b);
            lib.indices.push_back(b); lib.indices.push_back(c); lib.indices.push_back(d);
        }
    }
    slice.indexCount = static_cast<uint32_t>(lib.indices.size()) - slice.indexOffset;
    lib.slices[tid][lod] = slice;
}

inline FeatherTemplateLibrary buildFeatherTemplateLibrary() {
    FeatherTemplateLibrary lib;
    lib.templates = makeCanonicalTemplates();
    for (uint32_t tid = 0; tid < 8; ++tid) {
        for (int lod = 0; lod < 3; ++lod) appendFeatherTemplateLOD(lib, tid, lod);
    }
    return lib;
}

} // namespace arena
