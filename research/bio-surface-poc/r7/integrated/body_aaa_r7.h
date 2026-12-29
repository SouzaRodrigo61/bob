#pragma once
// ============================================================================
// Aethera Bio-Surface R7 — AAA Layer 1: Body-First Feathered Base Mesh
// Continuous sculpted feathered plumage silhouette (crown, S-neck hackle cape,
// full proud breast, folded wings, fluffy thighs tapering into angled hocks).
// Budget: ~18K tris (zero holes, zero bare carcass, 100% continuous plumage).
// License: MIT.
// ============================================================================

#include "../worker_a/anatomy_r7_loft.h"
#include "../worker_c/groom_r7_core.h"

#include <cmath>
#include <cstdint>
#include <vector>

namespace aethera::r7::integrated {

using aethera::r7::MeshR7;
using aethera::r7::Vec3;
using aethera::r7::Vec4;
using aethera::r7::VertexR7;
using aethera::r7::kPi;
using aethera::r7::kTwoPi;
using aethera::r7::detail::LoftNode;
using aethera::r7::detail::appendSculptedLoft;
using aethera::r7::detail::clampf;
using aethera::r7::detail::lerpf;
using aethera::r7::detail::lerp3;
using aethera::r7::detail::normalize;
using aethera::r7::detail::smoothstep;

// Build AAA Layer 1 Feathered Body Envelope (head/neck/breast/back/rump + wings + thighs)
// Encodes clean anatomical (u=circumference, v=spine) & partId in meta.z for continuous
// procedural imbricated plumage shading right on the base mesh!
inline void appendFeatheredBodyAAA(MeshR7& mesh) {
    // 1. Main Head -> S-Neck Hackle Cape -> Full Breast -> Back/Saddle -> Rump (~9.5K tris)
    {
        uint32_t vStart = uint32_t(mesh.vertices.size());
        std::vector<LoftNode> body = {
            {{0.0f, -0.126f, 0.478f}, 0.0135f, 0.0135f, 0.0120f, 0.00f, -0.10f, 0.0f, 0.0f, 0.0f},
            {{0.0f, -0.112f, 0.484f}, 0.0205f, 0.0220f, 0.0195f, 0.00f,  0.10f, 0.0f, 0.0f, 0.0f},
            {{0.0f, -0.094f, 0.481f}, 0.0285f, 0.0305f, 0.0280f, 0.00f,  0.10f, 0.0f, 0.0f, 0.0f},
            {{0.0f, -0.080f, 0.438f}, 0.0460f, 0.0490f, 0.0470f, 0.00f,  0.10f, 0.0f, 0.0f, 0.0f},
            {{0.0f, -0.078f, 0.390f}, 0.0640f, 0.0650f, 0.0660f, 0.05f,  0.14f, 0.0f, 0.0f, 0.0f},
            {{0.0f, -0.068f, 0.340f}, 0.0810f, 0.0710f, 0.0820f, 0.10f,  0.18f, 0.0f, 0.0f, 0.10f},
            {{0.0f, -0.034f, 0.295f}, 0.0930f, 0.0710f, 0.0990f, 0.12f,  0.22f, 0.0f, 0.0f, 0.15f},
            {{0.0f,  0.020f, 0.273f}, 0.0910f, 0.0670f, 0.0970f, 0.06f,  0.26f, 0.0f, 0.0f, 0.10f},
            {{0.0f,  0.076f, 0.274f}, 0.0770f, 0.0630f, 0.0870f, 0.00f,  0.22f, 0.0f, 0.0f, 0.05f},
            {{0.0f,  0.124f, 0.295f}, 0.0570f, 0.0550f, 0.0690f, 0.00f,  0.14f, 0.0f, 0.0f, 0.0f},
            {{0.0f,  0.156f, 0.330f}, 0.0340f, 0.0440f, 0.0460f, 0.00f,  0.08f, 0.0f, 0.0f, 0.0f},
        };
        appendSculptedLoft(mesh, body, 6, 44, 0.0f, 0.0f, {0.5f, 0.5f, 0.5f}, true, {1, 0, 0}, true, true);
        for (size_t i = vStart; i < mesh.vertices.size(); ++i) {
            auto& v = mesh.vertices[i];
            v.tangent_mat.w = 0.0f; // matId 0 = Continuous Body-First Imbricated Plumage
            v.meta = {0.0f, 1.0f, 0.0f, 0.0f}; // partId = 0 (torso/neck/head)
        }
    }

    // 2. Sculpted Folded Feathered Wings (left + right, flush against flanks, ~3.4K tris)
    for (int side : {-1, 1}) {
        float sx = float(side);
        uint32_t vStart = uint32_t(mesh.vertices.size());
        std::vector<LoftNode> wing = {
            {{sx * 0.054f, -0.042f, 0.304f}, 0.015f, 0.023f, 0.025f, 0.00f, 0.15f, sx * 0.65f, 0.0f, 0.0f},
            {{sx * 0.082f, -0.018f, 0.288f}, 0.023f, 0.042f, 0.044f, 0.10f, 0.20f, sx * 0.78f, 0.0f, 0.10f},
            {{sx * 0.086f,  0.030f, 0.273f}, 0.023f, 0.046f, 0.045f, 0.15f, 0.20f, sx * 0.80f, 0.0f, 0.12f},
            {{sx * 0.074f,  0.086f, 0.266f}, 0.018f, 0.037f, 0.035f, 0.15f, 0.15f, sx * 0.75f, 0.0f, 0.08f},
            {{sx * 0.048f,  0.138f, 0.272f}, 0.009f, 0.019f, 0.017f, 0.08f, 0.08f, sx * 0.55f, 0.0f, 0.0f},
        };
        appendSculptedLoft(mesh, wing, 5, 24, 0.0f, 0.0f, {0.5f, 0.5f, 0.5f}, true, {1, 0, 0}, true, true);
        for (size_t i = vStart; i < mesh.vertices.size(); ++i) {
            auto& v = mesh.vertices[i];
            v.tangent_mat.w = 0.0f;
            v.meta = {sx, 1.0f, 1.0f, 0.0f}; // partId = 1 (folded wing)
        }
    }

    // 3. Fluffy Feathered Thighs ("Pantaloons") angled backward to meet the natural hock joint (~2.6K tris)
    for (int side : {-1, 1}) {
        float sx = float(side);
        // Natural stride stance: right leg (-X) slightly further back, left leg (+X) slightly forward
        float hipX  = sx * 0.044f;
        float hockX = sx * 0.046f;
        float hockY = (side < 0) ? 0.044f : 0.026f;
        uint32_t vStart = uint32_t(mesh.vertices.size());
        std::vector<LoftNode> thigh = {
            {{hipX * 0.76f,  0.004f, 0.266f}, 0.048f, 0.058f, 0.056f, 0.0f, 0.0f, sx * 0.22f, 0.0f, 0.0f},
            {{hipX * 0.98f,  0.020f, 0.216f}, 0.040f, 0.048f, 0.046f, 0.0f, 0.0f, sx * 0.10f, 0.0f, 0.0f},
            {{hockX, lerpf(0.024f, hockY, 0.72f), 0.168f}, 0.025f, 0.029f, 0.027f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
            {{hockX, hockY, 0.145f}, 0.0132f, 0.0155f, 0.0142f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
        };
        appendSculptedLoft(mesh, thigh, 5, 22, 0.0f, 0.0f, {0.5f, 0.5f, 0.5f}, true, {1, 0, 0}, true, true);
        for (size_t i = vStart; i < mesh.vertices.size(); ++i) {
            auto& v = mesh.vertices[i];
            v.tangent_mat.w = 0.0f;
            v.meta = {sx, 1.0f, 2.0f, 0.0f}; // partId = 2 (feathered thigh)
        }
    }
}

inline MeshR7 buildGroundDiscR7() {
    MeshR7 m;
    const int rings = 20, segs = 40;
    const float maxR = 8.5f;
    m.vertices.push_back({{0, 0, 0, 0}, {0, 0, 1, 0}, {1, 0, 0, 8.0f}, {0.5f, 0.5f, 0.5f, 0.0f}, {0, 1, 0, 0}});
    for (int r = 1; r <= rings; ++r) {
        float t = float(r) / float(rings), rad = maxR * t * t;
        for (int s = 0; s < segs; ++s) {
            float a = (float(s) / float(segs)) * kTwoPi;
            float x = std::cos(a) * rad, y = std::sin(a) * rad;
            m.vertices.push_back({{x, y, 0.0f, x}, {0, 0, 1, y}, {1, 0, 0, 8.0f}, {0.5f, 0.5f, 0.5f, 0.0f}, {0, 1, 0, 0}});
        }
    }
    for (int s = 0; s < segs; ++s) {
        m.indices.push_back(0); m.indices.push_back(uint32_t(1 + s)); m.indices.push_back(uint32_t(1 + (s + 1) % segs));
    }
    for (int r = 1; r < rings; ++r) {
        uint32_t row0 = uint32_t(1 + (r - 1) * segs), row1 = uint32_t(1 + r * segs);
        for (int s = 0; s < segs; ++s) {
            uint32_t s1 = uint32_t((s + 1) % segs);
            m.indices.push_back(row0 + s); m.indices.push_back(row1 + s); m.indices.push_back(row1 + s1);
            m.indices.push_back(row0 + s); m.indices.push_back(row1 + s1); m.indices.push_back(row0 + s1);
        }
    }
    return m;
}

} // namespace aethera::r7::integrated
