#pragma once
// Aethera Bio-Surface R7 — AAA Layer 1: Natural Angled Legs, Dual Spurs & 4 Articulated Toes (<= 200 LOC).
// License: MIT.
#include "body_aaa_r7.h"

namespace aethera::r7::integrated {

inline void recomputeNormalsTangentsAAA(MeshR7& mesh, uint32_t baseV, uint32_t baseIdx) {
    size_t nV = mesh.vertices.size();
    std::vector<Vec3> acc(nV - baseV, {0, 0, 0});
    for (size_t i = baseIdx; i + 2 < mesh.indices.size(); i += 3) {
        uint32_t i0 = mesh.indices[i], i1 = mesh.indices[i + 1], i2 = mesh.indices[i + 2];
        if (i0 < baseV || i1 < baseV || i2 < baseV) continue;
        Vec3 fn = aethera::r7::detail::cross(
            mesh.vertices[i1].pos_u.xyz() - mesh.vertices[i0].pos_u.xyz(),
            mesh.vertices[i2].pos_u.xyz() - mesh.vertices[i0].pos_u.xyz());
        acc[i0 - baseV] += fn; acc[i1 - baseV] += fn; acc[i2 - baseV] += fn;
    }
    for (size_t v = baseV; v < nV; ++v) {
        Vec3 n = normalize(acc[v - baseV], mesh.vertices[v].normal_v.xyz());
        mesh.vertices[v].normal_v.x = n.x; mesh.vertices[v].normal_v.y = n.y; mesh.vertices[v].normal_v.z = n.z;
        Vec3 t = mesh.vertices[v].tangent_mat.xyz();
        t = t - n * aethera::r7::detail::dot(t, n);
        if (aethera::r7::detail::length(t) < 1e-5f)
            t = aethera::r7::detail::cross((std::abs(n.z) < 0.9f) ? Vec3{0, 0, 1} : Vec3{1, 0, 0}, n);
        t = normalize(t, {1, 0, 0});
        mesh.vertices[v].tangent_mat.x = t.x; mesh.vertices[v].tangent_mat.y = t.y; mesh.vertices[v].tangent_mat.z = t.z;
    }
}

inline void appendAngledLegAndFootAAA(MeshR7& mesh, int side) {
    float sx = float(side);
    Vec3 hock  = {sx * 0.046f, (side < 0) ? 0.044f : 0.026f, 0.148f};
    Vec3 ankle = {sx * 0.045f, (side < 0) ? 0.014f : -0.012f, 0.022f};

    // 1. Oval Scaled Tarsometatarsus (matId = 3)
    {
        uint32_t baseV = uint32_t(mesh.vertices.size()), baseIdx = uint32_t(mesh.indices.size());
        const int nV = 22, nA = 18;
        for (int iv = 0; iv <= nV; ++iv) {
            float v = float(iv) / float(nV);
            Vec3 c = lerp3(hock, ankle, v);
            float flare = 1.0f + 0.18f * std::exp(-v * 9.0f) + 0.16f * std::exp(-(1.0f - v) * 9.0f);
            float rx = 0.0102f * flare, ry = 0.0125f * flare;
            for (int ia = 0; ia <= nA; ++ia) {
                float u = float(ia) / float(nA), a = u * kTwoPi;
                float ca = std::cos(a), sa = std::sin(a);
                Vec3 p = {c.x + ca * rx, c.y + sa * ry, c.z};
                VertexR7 vx{};
                vx.pos_u = {p.x, p.y, p.z, u}; vx.normal_v = {ca, sa, 0.0f, v * 5.0f};
                vx.tangent_mat = {0, 0, -1, 3.0f};
                vx.color_extra = {0.72f, 0.56f, 0.24f, smoothstep(-0.15f, -0.65f, sa)};
                vx.meta = {0, 1, 10.0f, 0};
                mesh.vertices.push_back(vx);
            }
        }
        int cols = nA + 1;
        for (int iv = 0; iv < nV; ++iv)
            for (int ia = 0; ia < nA; ++ia) {
                uint32_t a = baseV + iv * cols + ia, b = a + 1, cc = a + cols, d = cc + 1;
                mesh.indices.push_back(a); mesh.indices.push_back(cc); mesh.indices.push_back(b);
                mesh.indices.push_back(b); mesh.indices.push_back(cc); mesh.indices.push_back(d);
            }
        recomputeNormalsTangentsAAA(mesh, baseV, baseIdx);
    }

    // 2. Sharp Curved Posteromedial Spur (visible on BOTH legs!)
    {
        uint32_t baseV = uint32_t(mesh.vertices.size()), baseIdx = uint32_t(mesh.indices.size());
        Vec3 sRoot = lerp3(hock, ankle, 0.62f) + Vec3{-sx * 0.005f, 0.009f, 0.0f};
        Vec3 sDir  = normalize({-sx * 0.58f, 0.78f, 0.24f});
        Vec3 sRt   = normalize(aethera::r7::detail::cross(sDir, {0, 0, 1}), {1, 0, 0});
        Vec3 sUp   = normalize(aethera::r7::detail::cross(sRt, sDir), {0, 0, 1});
        const int nU = 10, nA = 10;
        for (int iu = 0; iu <= nU; ++iu) {
            float u = float(iu) / float(nU);
            Vec3 c = sRoot + sDir * (0.026f * u) + sUp * (0.005f * u * u);
            float rad = 0.0044f * std::pow(1.0f - u, 0.85f) + 0.0004f;
            for (int ia = 0; ia <= nA; ++ia) {
                float a = (float(ia) / float(nA)) * kTwoPi;
                Vec3 n = sRt * std::cos(a) + sUp * std::sin(a);
                VertexR7 vx{};
                vx.pos_u = {c.x + n.x * rad, c.y + n.y * rad, c.z + n.z * rad, float(ia) / float(nA)};
                vx.normal_v = {n.x, n.y, n.z, u * 2.0f};
                vx.tangent_mat = {sDir.x, sDir.y, sDir.z, 7.0f};
                vx.color_extra = {0.66f, 0.58f, 0.42f, 0.0f}; vx.meta = {0, 1, 15.0f, 0};
                mesh.vertices.push_back(vx);
            }
        }
        int cols = nA + 1;
        for (int iu = 0; iu < nU; ++iu)
            for (int ia = 0; ia < nA; ++ia) {
                uint32_t a = baseV + iu * cols + ia, b = a + 1, cc = a + cols, d = cc + 1;
                mesh.indices.push_back(a); mesh.indices.push_back(cc); mesh.indices.push_back(b);
                mesh.indices.push_back(b); mesh.indices.push_back(cc); mesh.indices.push_back(d);
            }
        recomputeNormalsTangentsAAA(mesh, baseV, baseIdx);
    }

    // 3. 4 Articulated Toes touching Z=0 + Curved Claws
    struct ToeDef { float yawDeg, len, rad; bool isHallux; };
    const ToeDef toes[4] = {
        { sx * 30.0f, 0.062f, 0.0062f, false}, { sx * 2.0f, 0.078f, 0.0068f, false},
        {-sx * 28.0f, 0.058f, 0.0060f, false}, {-sx * 145.0f, 0.036f, 0.0054f, true},
    };
    for (const auto& td : toes) {
        float yr = td.yawDeg * kPi / 180.0f;
        Vec3 dir = normalize({std::sin(yr), -std::cos(yr), 0.0f});
        Vec3 rt  = normalize(aethera::r7::detail::cross(dir, {0, 0, 1}), {1, 0, 0});
        Vec3 tStart = {ankle.x + dir.x * 0.007f, ankle.y + dir.y * 0.007f, td.isHallux ? 0.020f : 0.014f};
        Vec3 tEnd   = {tStart.x + dir.x * td.len, tStart.y + dir.y * td.len, 0.0065f};
        {
            uint32_t baseV = uint32_t(mesh.vertices.size()), baseIdx = uint32_t(mesh.indices.size());
            const int nU = 10, nA = 10;
            for (int iu = 0; iu <= nU; ++iu) {
                float u = float(iu) / float(nU);
                Vec3 c = lerp3(tStart, tEnd, u);
                c.z = std::max(c.z - 0.004f * std::sin(u * kPi), 0.0055f);
                float r = td.rad * lerpf(1.05f, 0.68f, u) * (1.0f + 0.08f * std::sin(u * 3.0f * kPi));
                for (int ia = 0; ia <= nA; ++ia) {
                    float a = (float(ia) / float(nA)) * kTwoPi;
                    Vec3 n = rt * std::cos(a) + Vec3{0, 0, 1} * std::sin(a);
                    VertexR7 vx{};
                    vx.pos_u = {c.x + n.x * r, c.y + n.y * r, std::max(c.z + n.z * r, 0.0005f), float(ia) / float(nA)};
                    vx.normal_v = {n.x, n.y, n.z, u * 3.2f}; vx.tangent_mat = {dir.x, dir.y, dir.z, 3.0f};
                    vx.color_extra = {0.72f, 0.56f, 0.24f, smoothstep(0.05f, 0.55f, std::sin(a))};
                    vx.meta = {0, 1, 14.0f, 0};
                    mesh.vertices.push_back(vx);
                }
            }
            int cols = nA + 1;
            for (int iu = 0; iu < nU; ++iu)
                for (int ia = 0; ia < nA; ++ia) {
                    uint32_t a = baseV + iu * cols + ia, b = a + 1, cc = a + cols, d = cc + 1;
                    mesh.indices.push_back(a); mesh.indices.push_back(cc); mesh.indices.push_back(b);
                    mesh.indices.push_back(b); mesh.indices.push_back(cc); mesh.indices.push_back(d);
                }
            recomputeNormalsTangentsAAA(mesh, baseV, baseIdx);
        }
        {
            uint32_t baseV = uint32_t(mesh.vertices.size()), baseIdx = uint32_t(mesh.indices.size());
            const int nU = 6, nA = 8;
            for (int iu = 0; iu <= nU; ++iu) {
                float u = float(iu) / float(nU);
                Vec3 c = tEnd + dir * (0.015f * u) + Vec3{0, 0, -0.0055f * u * u};
                c.z = std::max(c.z, 0.0008f);
                float r = td.rad * 0.62f * std::pow(1.0f - u, 0.85f) + 0.0003f;
                for (int ia = 0; ia <= nA; ++ia) {
                    float a = (float(ia) / float(nA)) * kTwoPi;
                    Vec3 n = rt * std::cos(a) + Vec3{0, 0, 1} * std::sin(a);
                    VertexR7 vx{};
                    vx.pos_u = {c.x + n.x * r, c.y + n.y * r, std::max(c.z + n.z * r, 0.0002f), float(ia) / float(nA)};
                    vx.normal_v = {n.x, n.y, n.z, u * 1.5f}; vx.tangent_mat = {dir.x, dir.y, dir.z, 7.0f};
                    vx.color_extra = {0.32f, 0.26f, 0.18f, 1.0f}; vx.meta = {0, 1, 16.0f, 0};
                    mesh.vertices.push_back(vx);
                }
            }
            int cols = nA + 1;
            for (int iu = 0; iu < nU; ++iu)
                for (int ia = 0; ia < nA; ++ia) {
                    uint32_t a = baseV + iu * cols + ia, b = a + 1, cc = a + cols, d = cc + 1;
                    mesh.indices.push_back(a); mesh.indices.push_back(cc); mesh.indices.push_back(b);
                    mesh.indices.push_back(b); mesh.indices.push_back(cc); mesh.indices.push_back(d);
                }
            recomputeNormalsTangentsAAA(mesh, baseV, baseIdx);
        }
    }
}

} // namespace aethera::r7::integrated
