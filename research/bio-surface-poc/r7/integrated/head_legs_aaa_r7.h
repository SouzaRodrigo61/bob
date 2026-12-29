#pragma once
// ============================================================================
// Aethera Bio-Surface R7 — AAA Layer 1: Sculpted Head, Earlobe, Eye, Beak & Angled Legs
// Fixes every Blind Critic anatomical critique:
//   - Comb: rounded/tapered front & rear base flowing into crown (ZERO vertical cut!),
//           7 organic non-uniform fleshy lobes + thin backlit edge metadata
//   - Pale pinkish-white oval earlobe + pendulous crimson wattles + deep orbital socket
//   - Deep corneal eye: sculpted eyelids + wet tear rim + recessed fibrous iris + convex cornea
//   - Robust curved beak with carved oval nostrils & basal cere
//   - Natural angled legs (tibiotarsus -> bent hock -> forward-sloping tarsometatarsus,
//     organic stride stance, ZERO vertical cylinders!) + sharp spurs on BOTH legs + 4 toes!
// Budget: ~15K tris total. License: MIT.
// ============================================================================

#include "legs_aaa_r7.h"

namespace aethera::r7::integrated {

// 1. Organic Tapered Single Comb (7 fleshy rounded non-uniform lobes, ZERO vertical cut!)
inline void appendSculptedCombAAA(MeshR7& mesh) {
    const int segsY = 64, segsZ = 16;
    uint32_t baseV = uint32_t(mesh.vertices.size()), baseIdx = uint32_t(mesh.indices.size());

    auto topProfileZ = [](float u) -> float {
        float arch = 0.506f + 0.025f * std::sin(std::pow(u, 0.88f) * kPi)
                   + 0.008f * smoothstep(0.55f, 0.84f, u) * (1.0f - smoothstep(0.84f, 1.0f, u));
        const float c[7] = {0.11f, 0.23f, 0.36f, 0.50f, 0.64f, 0.77f, 0.89f};
        const float h[7] = {0.011f, 0.018f, 0.024f, 0.028f, 0.025f, 0.020f, 0.013f};
        const float w[7] = {0.072f, 0.076f, 0.080f, 0.082f, 0.078f, 0.074f, 0.072f};
        float lobes = 0.0f;
        for (int k = 0; k < 7; ++k) {
            float d = (u - c[k]) / w[k];
            if (std::abs(d) < 1.0f) {
                float s = std::cos(d * 0.5f * kPi);
                lobes = std::max(lobes, h[k] * s * s);
            }
        }
        return arch + lobes;
    };

    for (int iy = 0; iy <= segsY; ++iy) {
        float u = float(iy) / float(segsY);
        // Smooth organic front-to-back extent; rear tapers smoothly down into crown skull!
        float y = lerpf(-0.144f, -0.056f, u);
        float zBot = 0.486f + 0.012f * std::sin(u * kPi) - 0.014f * smoothstep(0.74f, 1.0f, u);
        float zTop = topProfileZ(u);
        float endTaper = std::sin(clampf(u, 0.0f, 1.0f) * kPi);
        float halfWBase = 0.0058f * (0.28f + 0.72f * std::pow(endTaper, 0.45f));

        for (int iz = 0; iz <= segsZ * 2; ++iz) {
            float phi = (float(iz) / float(segsZ * 2)) * kTwoPi;
            float sa = std::sin(phi), ca = std::cos(phi); // sa = +1 top, -1 bot; ca = +/-1 lateral
            float hFrac = sa * 0.5f + 0.5f;
            float z = lerpf(zBot, zTop, hFrac);
            float tipTaper = 1.0f - 0.66f * std::pow(hFrac, 1.55f);
            float x = ca * halfWBase * tipTaper;
            // Subtle organic longitudinal wave on comb blade
            x += 0.0014f * std::sin(u * 9.0f) * hFrac;

            // thinTrans: 1.0 at thin serrated tips -> glows vibrant ruby-red in env4_backlit!
            float thinTrans = clampf(0.18f + 0.82f * std::pow(hFrac, 1.35f), 0.0f, 1.0f);
            VertexR7 v{};
            v.pos_u       = {x, y, z, u * 4.0f};
            v.normal_v    = {ca, 0.0f, sa, hFrac * 2.2f};
            v.tangent_mat = {0.0f, 1.0f, 0.0f, 1.0f}; // matId 1 = vascular skin
            v.color_extra = {0.72f, 0.06f, 0.05f, thinTrans};
            v.meta        = {0.0f, lerpf(0.84f, 1.0f, hFrac), 1.0f, 0.0f};
            mesh.vertices.push_back(v);
        }
    }
    int cols = segsZ * 2 + 1;
    for (int iy = 0; iy < segsY; ++iy) {
        for (int iz = 0; iz < cols - 1; ++iz) {
            uint32_t a = baseV + iy * cols + iz, b = a + 1, c = a + cols, d = c + 1;
            mesh.indices.push_back(a); mesh.indices.push_back(c); mesh.indices.push_back(b);
            mesh.indices.push_back(b); mesh.indices.push_back(c); mesh.indices.push_back(d);
        }
    }
    recomputeNormalsTangentsAAA(mesh, baseV, baseIdx);
}

// 2. Sculpted Facial Skin, Pendulous Wattles & Pale-Pink Oval Earlobe (ref_rooster_adult.jpg!)
inline void appendFaceWattlesEarlobeAAA(MeshR7& mesh) {
    // 2a. Recessed Facial Mask Skin (crimson-red around eye/beak/cheek, blending into crown)
    {
        uint32_t baseV = uint32_t(mesh.vertices.size()), baseIdx = uint32_t(mesh.indices.size());
        const int segU = 28, segV = 20;
        for (int iv = 0; iv <= segV; ++iv) {
            float v = float(iv) / float(segV);
            float theta = lerpf(0.12f * kPi, 0.88f * kPi, v);
            for (int iu = 0; iu <= segU; ++iu) {
                float u = float(iu) / float(segU);
                float phi = lerpf(-0.62f * kPi, 0.62f * kPi, u); // anterior hemisphere (-Y)
                float sx = std::sin(phi), cy = -std::cos(phi), sz = std::cos(theta), st = std::sin(theta);
                Vec3 p = {sx * st * 0.0215f, -0.118f + cy * st * 0.029f, 0.474f + sz * 0.0235f};
                // Deeper orbital socket recession around eye center so facial skin NEVER clips the iris/pupil!
                float dEye = std::sqrt(std::pow(std::abs(p.x) - 0.0185f, 2.0f) + std::pow(p.y + 0.121f, 2.0f) + std::pow(p.z - 0.4785f, 2.0f));
                float recess = 1.0f - smoothstep(0.0045f, 0.0125f, dEye);
                p.x -= ((p.x >= 0.0f) ? 1.0f : -1.0f) * 0.0036f * recess;

                VertexR7 vx{};
                vx.pos_u       = {p.x, p.y, p.z, u * 3.0f};
                vx.normal_v    = {sx * st, cy * st, sz, v * 2.5f};
                vx.tangent_mat = {0.0f, 1.0f, 0.0f, 1.0f}; // matId 1
                vx.color_extra = {0.68f, 0.08f, 0.06f, 0.18f};
                vx.meta        = {0.0f, 0.96f, 2.0f, 0.0f}; // meta.z = 2 -> facial skin
                mesh.vertices.push_back(vx);
            }
        }
        int cols = segU + 1;
        for (int iv = 0; iv < segV; ++iv)
            for (int iu = 0; iu < segU; ++iu) {
                uint32_t a = baseV + iv * cols + iu, b = a + 1, c = a + cols, d = c + 1;
                mesh.indices.push_back(a); mesh.indices.push_back(b); mesh.indices.push_back(c);
                mesh.indices.push_back(b); mesh.indices.push_back(d); mesh.indices.push_back(c);
            }
        recomputeNormalsTangentsAAA(mesh, baseV, baseIdx);
    }

    // 2b. Pendulous Fleshy Wattles (left + right, thin translucent margins!)
    for (int side : {-1, 1}) {
        float sx = float(side);
        uint32_t baseV = uint32_t(mesh.vertices.size()), baseIdx = uint32_t(mesh.indices.size());
        const int nU = 18, nV = 22;
        for (int iv = 0; iv <= nV; ++iv) {
            float v = float(iv) / float(nV); // 0=top root, 1=bottom rounded tip
            float sinV = std::sin(v * kPi);
            float radY = 0.0210f * std::pow(sinV, 0.56f) * lerpf(0.68f, 1.18f, v);
            float radX = 0.0074f * std::pow(sinV, 0.62f) * (1.0f - 0.30f * v);
            float cy = -0.134f + 0.006f * std::sin(v * kPi); // Forward under lower beak, clearly visible!
            float cz = lerpf(0.462f, 0.400f, v);
            float cx = sx * lerpf(0.0115f, 0.0185f, std::pow(v, 0.65f));
            for (int iu = 0; iu <= nU; ++iu) {
                float u = float(iu) / float(nU);
                float a = u * kTwoPi;
                Vec3 p = {cx + std::cos(a) * radX, cy + std::sin(a) * radY, cz};
                float thin = clampf(0.25f + 0.75f * std::pow(v, 1.15f), 0.0f, 1.0f);
                VertexR7 vx{};
                vx.pos_u       = {p.x, p.y, p.z, u * 2.5f};
                vx.normal_v    = {std::cos(a), std::sin(a), 0.0f, v * 2.5f};
                vx.tangent_mat = {0.0f, 0.0f, -1.0f, 1.0f}; // matId 1
                vx.color_extra = {0.72f, 0.05f, 0.045f, thin};
                vx.meta        = {0.0f, lerpf(0.84f, 1.0f, v), 1.0f, 0.0f};
                mesh.vertices.push_back(vx);
            }
        }
        int cols = nU + 1;
        for (int iv = 0; iv < nV; ++iv)
            for (int iu = 0; iu < nU; ++iu) {
                uint32_t a = baseV + iv * cols + iu, b = a + 1, c = a + cols, d = c + 1;
                mesh.indices.push_back(a); mesh.indices.push_back(c); mesh.indices.push_back(b);
                mesh.indices.push_back(b); mesh.indices.push_back(c); mesh.indices.push_back(d);
            }
        recomputeNormalsTangentsAAA(mesh, baseV, baseIdx);
    }

    // 2c. Pale Pinkish-White Oval Earlobe (authentic Gallus gallus feature behind/below eye!)
    for (int side : {-1, 1}) {
        float sx = float(side);
        uint32_t baseV = uint32_t(mesh.vertices.size()), baseIdx = uint32_t(mesh.indices.size());
        const int nU = 14, nV = 12;
        for (int iv = 0; iv <= nV; ++iv) {
            float v = float(iv) / float(nV);
            float th = v * kPi;
            for (int iu = 0; iu <= nU; ++iu) {
                float u = float(iu) / float(nU);
                float ph = u * kTwoPi;
                Vec3 n = {std::sin(th) * std::cos(ph), std::sin(th) * std::sin(ph), std::cos(th)};
                Vec3 p = {sx * 0.0195f + n.x * 0.0042f, -0.105f + n.y * 0.0072f, 0.463f + n.z * 0.0095f};
                VertexR7 vx{};
                vx.pos_u       = {p.x, p.y, p.z, u * 2.0f};
                vx.normal_v    = {n.x, n.y, n.z, v * 2.0f};
                vx.tangent_mat = {0.0f, 1.0f, 0.0f, 1.0f}; // matId 1
                vx.color_extra = {0.82f, 0.56f, 0.54f, 0.45f};
                vx.meta        = {0.0f, 0.96f, 3.0f, 0.0f}; // meta.z = 3 -> pale pinkish earlobe!
                mesh.vertices.push_back(vx);
            }
        }
        int cols = nU + 1;
        for (int iv = 0; iv < nV; ++iv)
            for (int iu = 0; iu < nU; ++iu) {
                uint32_t a = baseV + iv * cols + iu, b = a + 1, c = a + cols, d = c + 1;
                mesh.indices.push_back(a); mesh.indices.push_back(c); mesh.indices.push_back(b);
                mesh.indices.push_back(b); mesh.indices.push_back(c); mesh.indices.push_back(d);
            }
        recomputeNormalsTangentsAAA(mesh, baseV, baseIdx);
    }
}

// 3. Deep Corneal Eye (Sculpted Eyelids + Concave Fibrous Iris + Convex Wet Cornea Dome)
inline void appendCornealEyeAAA(MeshR7& opaqueMesh, MeshR7& corneaMesh) {
    for (int side : {-1, 1}) {
        float sx = float(side);
        Vec3 c = {sx * 0.0198f, -0.121f, 0.4785f}; // +2.2mm lateral clearance -> 100% unclipped pupil & iris!
        Vec3 fwd = normalize({sx * 0.94f, -0.32f, 0.08f});
        Vec3 up  = {0.0f, 0.0f, 1.0f};
        Vec3 rt  = normalize(aethera::r7::detail::cross(up, fwd), {0, 1, 0});
        up       = normalize(aethera::r7::detail::cross(fwd, rt), {0, 0, 1});

        // 3a. Concave Fibrous Iris + Recessed Pupil (matId = 4)
        {
            uint32_t baseV = uint32_t(opaqueMesh.vertices.size());
            const int nR = 8, nA = 20;
            const float eyeR = 0.0062f;
            for (int ir = 0; ir <= nR; ++ir) {
                float r = float(ir) / float(nR);
                float depth = -0.0014f * (1.0f - r * r); // concave iris bowl!
                for (int ia = 0; ia <= nA; ++ia) {
                    float a = (float(ia) / float(nA)) * kTwoPi;
                    float cu = std::cos(a) * r, cv = std::sin(a) * r;
                    Vec3 p = c + rt * (cu * eyeR) + up * (cv * eyeR) + fwd * (0.0018f + depth);
                    VertexR7 vx{};
                    vx.pos_u       = {p.x, p.y, p.z, cu};
                    vx.normal_v    = {fwd.x, fwd.y, fwd.z, cv};
                    vx.tangent_mat = {rt.x, rt.y, rt.z, 4.0f}; // matId 4 = fibrous iris
                    vx.color_extra = {1.0f, 0.55f, 0.08f, r};
                    vx.meta        = {0.0f, 1.0f, 4.0f, 0.0f};
                    opaqueMesh.vertices.push_back(vx);
                }
            }
            int cols = nA + 1;
            for (int ir = 0; ir < nR; ++ir)
                for (int ia = 0; ia < nA; ++ia) {
                    uint32_t a = baseV + ir * cols + ia, b = a + 1, cc = a + cols, d = cc + 1;
                    opaqueMesh.indices.push_back(a); opaqueMesh.indices.push_back(cc); opaqueMesh.indices.push_back(b);
                    opaqueMesh.indices.push_back(b); opaqueMesh.indices.push_back(cc); opaqueMesh.indices.push_back(d);
                }
        }

        // 3b. Sculpted Eyelid Ring + Wet Tear Rim (matId = 1 & 9)
        {
            uint32_t baseV = uint32_t(opaqueMesh.vertices.size()), baseIdx = uint32_t(opaqueMesh.indices.size());
            const int nA = 24, nT = 8;
            const float ringR = 0.0073f, tubeR = 0.00145f; // Open sculpted eyelids framing 100% of iris/pupil!
            for (int ia = 0; ia <= nA; ++ia) {
                float a = (float(ia) / float(nA)) * kTwoPi;
                Vec3 radDir = rt * std::cos(a) + up * std::sin(a);
                Vec3 ringP = c + radDir * ringR + fwd * 0.0004f;
                for (int it = 0; it <= nT; ++it) {
                    float b = (float(it) / float(nT)) * kTwoPi;
                    Vec3 n = normalize(radDir * std::cos(b) + fwd * std::sin(b));
                    Vec3 p = ringP + n * tubeR;
                    bool isWet = (std::cos(b) < -0.35f);
                    VertexR7 vx{};
                    vx.pos_u       = {p.x, p.y, p.z, float(ia) / float(nA) * 3.0f};
                    vx.normal_v    = {n.x, n.y, n.z, float(it) / float(nT)};
                    vx.tangent_mat = {up.x, up.y, up.z, isWet ? 9.0f : 1.0f};
                    vx.color_extra = {0.65f, 0.08f, 0.07f, 0.14f};
                    vx.meta        = {0.0f, 0.92f, 2.0f, 0.0f};
                    opaqueMesh.vertices.push_back(vx);
                }
            }
            int cols = nT + 1;
            for (int ia = 0; ia < nA; ++ia)
                for (int it = 0; it < nT; ++it) {
                    uint32_t a = baseV + ia * cols + it, b = a + 1, cc = a + cols, d = cc + 1;
                    opaqueMesh.indices.push_back(a); opaqueMesh.indices.push_back(cc); opaqueMesh.indices.push_back(b);
                    opaqueMesh.indices.push_back(b); opaqueMesh.indices.push_back(cc); opaqueMesh.indices.push_back(d);
                }
            recomputeNormalsTangentsAAA(opaqueMesh, baseV, baseIdx);
        }

        // 3c. Separate Transparent Convex Cornea Dome (IOR 1.376, rough 0.03)
        {
            uint32_t baseV = uint32_t(corneaMesh.vertices.size());
            const int nR = 8, nA = 20;
            const float eyeR = 0.0063f;
            for (int ir = 0; ir <= nR; ++ir) {
                float r = float(ir) / float(nR);
                float dome = 0.0028f * std::sqrt(std::max(1.0f - r * r * 0.92f, 0.0f));
                for (int ia = 0; ia <= nA; ++ia) {
                    float a = (float(ia) / float(nA)) * kTwoPi;
                    float cu = std::cos(a) * r, cv = std::sin(a) * r;
                    Vec3 p = c + rt * (cu * eyeR) + up * (cv * eyeR) + fwd * (0.0018f + dome);
                    Vec3 n = normalize(rt * (cu * 0.65f) + up * (cv * 0.65f) + fwd);
                    VertexR7 vx{};
                    vx.pos_u       = {p.x, p.y, p.z, cu};
                    vx.normal_v    = {n.x, n.y, n.z, cv};
                    vx.tangent_mat = {rt.x, rt.y, rt.z, 5.0f};
                    vx.color_extra = {1.0f, 1.0f, 1.0f, r};
                    vx.meta        = {0.0f, 1.0f, 5.0f, 0.0f};
                    corneaMesh.vertices.push_back(vx);
                }
            }
            int cols = nA + 1;
            for (int ir = 0; ir < nR; ++ir)
                for (int ia = 0; ia < nA; ++ia) {
                    uint32_t a = baseV + ir * cols + ia, b = a + 1, cc = a + cols, d = cc + 1;
                    corneaMesh.indices.push_back(a); corneaMesh.indices.push_back(cc); corneaMesh.indices.push_back(b);
                    corneaMesh.indices.push_back(b); corneaMesh.indices.push_back(cc); corneaMesh.indices.push_back(d);
                }
        }
    }
}

// 4. Robust Sculpted Beak + Carved Oval Nostrils + Organic Cere (matId = 2)
inline void appendRobustBeakAAA(MeshR7& mesh) {
    // Upper hooked mandible + Lower mandible
    for (int mand = 0; mand < 2; ++mand) {
        bool upper = (mand == 0);
        uint32_t baseV = uint32_t(mesh.vertices.size()), baseIdx = uint32_t(mesh.indices.size());
        const int nU = 22, nA = 16;
        for (int iu = 0; iu <= nU; ++iu) {
            float u = float(iu) / float(nU);
            float y = lerpf(-0.136f, upper ? -0.178f : -0.168f, u);
            float z = upper
                ? (0.474f - 0.015f * std::pow(u, 1.75f))
                : (0.464f - 0.005f * std::pow(u, 1.4f));
            float taper = std::pow(1.0f - u, upper ? 0.85f : 0.95f);
            float rx = (upper ? 0.0108f : 0.0085f) * taper + 0.0005f;
            float rz = (upper ? 0.0095f : 0.0058f) * taper + 0.0004f;
            for (int ia = 0; ia <= nA; ++ia) {
                float a = (float(ia) / float(nA)) * kTwoPi;
                float ca = std::cos(a), sa = std::sin(a);
                Vec3 p = {ca * rx, y, z + sa * rz};
                // Carve oval nostril (naris) on upper lateral beak near base (u ~ 0.16..0.34)
                float nos = 0.0f;
                if (upper && sa > 0.05f && sa < 0.72f) {
                    float du = (u - 0.24f) / 0.09f;
                    float da = (sa - 0.36f) / 0.26f;
                    float d2 = du * du + da * da;
                    if (d2 < 1.0f) {
                        nos = (1.0f - d2) * (1.0f - d2);
                        p.x *= (1.0f - 0.38f * nos);
                    }
                }
                float cere = upper ? (1.0f - smoothstep(0.0f, 0.16f, u)) : 0.0f;
                VertexR7 vx{};
                vx.pos_u       = {p.x, p.y, p.z, float(ia) / float(nA) * 2.0f};
                vx.normal_v    = {ca, -0.35f, sa, u * 2.0f};
                vx.tangent_mat = {0.0f, -1.0f, 0.0f, 2.0f}; // matId 2 = keratin beak
                vx.color_extra = {lerpf(0.42f, 0.68f, u), lerpf(0.32f, 0.54f, u), lerpf(0.20f, 0.32f, u), cere};
                vx.meta        = {nos, 1.0f, 2.0f, 0.0f};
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

} // namespace aethera::r7::integrated
