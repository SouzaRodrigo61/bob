#pragma once
// ============================================================================
// AETHERA BIO-SURFACE R7 — Worker E (Gate G4):
// Head, Corneal Eye, Sculpted Eyelids, Beak & Nostrils, Micro-Papillated Comb/Wattle,
// Facial Micro-Feather Transition & Region-Specific Scaled Feet/Tarsus/Toes/Spur/Claws.
//
// Builds directly on Worker A (`anatomy_r7.h`) coordinate convention:
//   Z-up, -Y anterior (beak/head), +Y posterior (tail), +X left / -X right, Z=0 ground.
//   80-byte GPU-aligned `VertexR7` layout. Zero external dependencies (C++23).
// License: MIT
// ============================================================================

#include "../worker_a/anatomy_r7.h"

#include <cmath>
#include <cstdint>
#include <vector>

namespace aethera::r7::worker_e {

using aethera::r7::MeshR7;
using aethera::r7::Vec3;
using aethera::r7::Vec4;
using aethera::r7::VertexR7;
using aethera::r7::kPi;
using aethera::r7::kTwoPi;

// Material IDs stored in VertexR7::tangent_mat.w
enum MaterialIdR7E : int {
    kMatFacialSkin  = 1,  // Comb, wattle, earlobe, facial skin (2048px micro-papillae atlas + SSS)
    kMatBeakKeratin = 2,  // Beak rhamphotheca + cere + nostrils (2048px keratin atlas)
    kMatTarsusScale = 3,  // Tarsus + toes (regional blend: anterior scutella <-> lateral/rear reticulate)
    kMatEyeIris     = 4,  // Concave fibrous iris + recessed deep pupil + sclera
    kMatEyeCornea   = 5,  // Separate outer convex transparent cornea dome (IOR 1.376, rough 0.03)
    kMatFeatherCard = 6,  // Facial micro-feathers & hock cuff (samples Worker B feather_atlas_r7)
    kMatHornClaw    = 7,  // Claws & posteromedial spur (matte/waxy striated keratin)
    kMatGround      = 8,  // Neutral studio / earthy ground plinth
    kMatEyelidWet   = 9,  // Wet tear meniscus rim along inner eyelid margin
};

struct ExtremitySceneR7 {
    MeshR7 opaqueMesh;   // All opaque + alpha-tested feather cards
    MeshR7 corneaMesh;   // Separate transparent outer cornea domes (rendered in alpha pass)
};

namespace detail {

using aethera::r7::detail::clampf;
using aethera::r7::detail::cross;
using aethera::r7::detail::dot;
using aethera::r7::detail::length;
using aethera::r7::detail::lerp3;
using aethera::r7::detail::lerpf;
using aethera::r7::detail::normalize;
using aethera::r7::detail::smoothstep;

inline float hash11(float p) {
    p = std::fmod(std::abs(p * 0.1031f), 1.0f);
    p *= p + 33.33f;
    p *= p + p;
    return std::fmod(p, 1.0f);
}

inline float hash21(float x, float y) {
    float h = std::sin(x * 127.1f + y * 311.7f) * 43758.5453123f;
    return h - std::floor(h);
}

// Compute smooth normals & tangents for a submesh range
inline void recomputeNormalsAndTangents(MeshR7& mesh, uint32_t baseV, uint32_t baseIdx) {
    size_t vCount = mesh.vertices.size();
    std::vector<Vec3> nAcc(vCount - baseV, {0, 0, 0});
    for (size_t i = baseIdx; i + 2 < mesh.indices.size(); i += 3) {
        uint32_t i0 = mesh.indices[i];
        uint32_t i1 = mesh.indices[i + 1];
        uint32_t i2 = mesh.indices[i + 2];
        if (i0 < baseV || i1 < baseV || i2 < baseV) continue;
        Vec3 p0 = mesh.vertices[i0].pos_u.xyz();
        Vec3 p1 = mesh.vertices[i1].pos_u.xyz();
        Vec3 p2 = mesh.vertices[i2].pos_u.xyz();
        Vec3 fn = cross(p1 - p0, p2 - p0);
        nAcc[i0 - baseV] += fn;
        nAcc[i1 - baseV] += fn;
        nAcc[i2 - baseV] += fn;
    }
    for (size_t v = baseV; v < vCount; ++v) {
        Vec3 n = normalize(nAcc[v - baseV], mesh.vertices[v].normal_v.xyz());
        mesh.vertices[v].normal_v.x = n.x;
        mesh.vertices[v].normal_v.y = n.y;
        mesh.vertices[v].normal_v.z = n.z;
        // Gram-Schmidt orthogonalize tangent
        Vec3 t = mesh.vertices[v].tangent_mat.xyz();
        t = t - n * dot(t, n);
        if (length(t) < 1e-5f) {
            Vec3 ref = (std::abs(n.z) < 0.9f) ? Vec3{0, 0, 1} : Vec3{1, 0, 0};
            t = cross(ref, n);
        }
        t = normalize(t, {1, 0, 0});
        mesh.vertices[v].tangent_mat.x = t.x;
        mesh.vertices[v].tangent_mat.y = t.y;
        mesh.vertices[v].tangent_mat.z = t.z;
    }
}

// ----------------------------------------------------------------------------
// 1. High-Resolution Sculpted Single Comb (Organic fleshy lobes, zero sawtooth)
// ----------------------------------------------------------------------------
inline void appendHighResComb(MeshR7& mesh) {
    const int segsY = 128;
    const int segsZ = 32;
    uint32_t baseV   = static_cast<uint32_t>(mesh.vertices.size());
    uint32_t baseIdx = static_cast<uint32_t>(mesh.indices.size());

    auto combProfileTopZ = [](float u) -> float {
        // Biological 6-lobe single comb matching ref_rooster_adult.jpg
        float baseArch = 0.514f + 0.021f * std::sin(std::pow(u, 0.85f) * kPi)
                       + 0.011f * smoothstep(0.64f, 0.93f, u) * (1.0f - smoothstep(0.93f, 1.0f, u));
        const float centers[6] = {0.13f, 0.27f, 0.42f, 0.57f, 0.71f, 0.85f};
        const float heights[6] = {0.014f, 0.022f, 0.028f, 0.030f, 0.025f, 0.018f};
        const float widths[6]  = {0.062f, 0.065f, 0.068f, 0.068f, 0.065f, 0.066f};
        float points = 0.0f;
        for (int k = 0; k < 6; ++k) {
            float d = (u - centers[k]) / widths[k];
            // Softly rounded fleshy finger-like lobe (matching ref_rooster_adult.jpg)
            float bump = heights[k] * std::exp(-d * d * 1.15f);
            float h = clampf(0.5f + 0.5f * (bump - points) / 0.005f, 0.0f, 1.0f);
            points = lerpf(points, bump, h) + 0.005f * h * (1.0f - h);
        }
        return baseArch + points * smoothstep(0.0f, 0.05f, u) * smoothstep(1.0f, 0.92f, u);
    };

    for (int iy = 0; iy <= segsY; ++iy) {
        float u = float(iy) / float(segsY);
        float y = lerpf(-0.151f, -0.055f, u);
        float zBot = 0.485f + 0.011f * std::sin(u * kPi) + 0.014f * smoothstep(0.72f, 1.0f, u);
        float zTop = combProfileTopZ(u);
        float halfThick = (0.0064f * std::sin(u * kPi) + 0.0022f);

        for (int iz = 0; iz <= segsZ; ++iz) {
            float ang   = (float(iz) / float(segsZ)) * kTwoPi;
            float hFrac = 0.5f - 0.5f * std::cos(ang); // 0 at base, 1 at crest
            float side  = std::sin(ang);               // -1..+1
            float z     = lerpf(zBot, zTop, hFrac);

            // Subtle fleshy lateral undulation & basal ridge swelling (organic, not flat cardboard)
            float basalSwell = 1.0f + 0.25f * std::exp(-hFrac * 5.0f);
            float tScale = (1.0f - 0.48f * std::pow(hFrac, 1.20f)) * basalSwell;
            float macroRipple = 0.00055f * std::sin(u * 26.0f + hFrac * 4.5f) * smoothstep(0.15f, 0.85f, hFrac);
            float x = side * halfThick * tScale + macroRipple;
            x += 0.0008f * std::sin(u * 7.5f) * hFrac;

            // Metric UVs so papillae are uniform ~0.4-0.7mm across comb
            float uvU = u * 2.4f + (side < 0.0f ? 0.0f : 0.37f);
            float uvV = hFrac * 1.4f;

            // Thinness hint for backlit SSS: 1.0 at thin upper lobes, 0.25 at thick base
            float thinSSS = clampf(0.22f + 0.78f * std::pow(hFrac, 1.1f), 0.0f, 1.0f);
            // Crevice AO at skull junction
            float aoHint = clampf(0.55f + 0.45f * smoothstep(0.0f, 0.18f, hFrac), 0.0f, 1.0f);

            Vec3 nrm = normalize({side, 0.0f, -std::cos(ang) * 0.45f}, {1, 0, 0});
            mesh.vertices.push_back({
                {{x, y, z}, uvU},
                {nrm, uvV},
                {{0, 1, 0}, float(kMatFacialSkin)},
                {{0.78f, 0.09f, 0.08f}, thinSSS}, // carmine base tint, w = SSS thickness factor
                {0.0f, aoHint, 1.0f, hFrac}       // z=1.0 -> comb sub-region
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
    recomputeNormalsAndTangents(mesh, baseV, baseIdx);
}

// ----------------------------------------------------------------------------
// 2. Sculpted Facial Skin, Cheek, Ear Lobe & Pendulous Wattles (Zero cheek balls!)
// ----------------------------------------------------------------------------
inline void appendHeadSkinAndWattles(MeshR7& mesh) {
    // A. Sculpted skull/face/upper-neck bare skin base (tapered, orbital depression around eye)
    {
        const int segsS = 40;
        const int segsR = 48;
        uint32_t baseV   = static_cast<uint32_t>(mesh.vertices.size());
        uint32_t baseIdx = static_cast<uint32_t>(mesh.indices.size());

        // Spine from anterior cere (-0.146) through orbit (-0.125) to occiput/upper neck (-0.070)
        struct RingSpec { Vec3 c; float rx, rzTop, rzBot; };
        const RingSpec rings[] = {
            {{0.0f, -0.145f, 0.476f}, 0.0108f, 0.0105f, 0.0095f},
            {{0.0f, -0.135f, 0.480f}, 0.0155f, 0.0160f, 0.0148f},
            {{0.0f, -0.124f, 0.483f}, 0.0178f, 0.0195f, 0.0178f},
            {{0.0f, -0.110f, 0.483f}, 0.0198f, 0.0212f, 0.0192f},
            {{0.0f, -0.095f, 0.478f}, 0.0210f, 0.0215f, 0.0205f},
            {{0.0f, -0.082f, 0.460f}, 0.0215f, 0.0220f, 0.0215f},
            {{0.0f, -0.073f, 0.430f}, 0.0240f, 0.0245f, 0.0245f},
        };
        const int nR = int(sizeof(rings) / sizeof(rings[0]));

        auto sampleRing = [&](float t) -> RingSpec {
            float ft = clampf(t, 0.0f, 1.0f) * float(nR - 1);
            int i0 = std::min(int(ft), nR - 2);
            float f = ft - float(i0);
            float s = f * f * (3.0f - 2.0f * f);
            const auto& a = rings[i0];
            const auto& b = rings[i0 + 1];
            return {
                lerp3(a.c, b.c, s),
                lerpf(a.rx, b.rx, s),
                lerpf(a.rzTop, b.rzTop, s),
                lerpf(a.rzBot, b.rzBot, s)
            };
        };

        for (int is = 0; is <= segsS; ++is) {
            float t = float(is) / float(segsS);
            RingSpec rs = sampleRing(t);
            RingSpec rPrev = sampleRing(std::max(0.0f, t - 0.02f));
            RingSpec rNext = sampleRing(std::min(1.0f, t + 0.02f));
            Vec3 tang = normalize(rNext.c - rPrev.c, {0, 1, 0});
            Vec3 right = {1, 0, 0};
            Vec3 up = normalize(cross(right, tang), {0, 0, 1});

            for (int ir = 0; ir <= segsR; ++ir) {
                float ang = (float(ir) / float(segsR)) * kTwoPi;
                float ca = std::cos(ang); // +1 = right (+X), -1 = left (-X)
                float sa = std::sin(ang); // +1 = up (+Z), -1 = down (-Z)
                float rz = (sa >= 0.0f) ? rs.rzTop : rs.rzBot;
                Vec3 p = rs.c + right * (ca * rs.rx) + up * (sa * rz);

                // Sculpt genuine orbital socket recess around both eyes so eyelids/cornea sit naturally!
                float socketAO = 1.0f;
                for (int side : {-1, 1}) {
                    Vec3 eyeC = {float(side) * 0.0178f, -0.1255f, 0.4800f};
                    float dy = p.y - eyeC.y;
                    float dz = p.z - eyeC.z;
                    float distYZ = std::sqrt(dy * dy + dz * dz);
                    if (p.x * float(side) > 0.005f && distYZ < 0.0115f) {
                        float recess = smoothstep(0.0115f, 0.0038f, distYZ);
                        // Push socket inward slightly and raise brow ridge just above
                        p.x -= float(side) * 0.0024f * recess;
                        socketAO = std::min(socketAO, 1.0f - 0.25f * recess);
                    }
                    // Subtle ear-lobe fleshy pad smoothly sculpted into cheek (NOT a separate ball!)
                    float ey = p.y - (-0.105f);
                    float ez = p.z - 0.470f;
                    float earD = std::sqrt((ey / 0.0075f) * (ey / 0.0075f) + (ez / 0.0095f) * (ez / 0.0095f));
                    if (p.x * float(side) > 0.010f && earD < 1.25f) {
                        float swell = smoothstep(1.25f, 0.20f, earD);
                        p.x += float(side) * 0.0028f * swell;
                    }
                }

                // Subtle fleshy cheek fold / jaw contour
                float uvU = (float(ir) / float(segsR)) * 3.0f;
                float uvV = t * 2.8f;

                // Smooth color transition: deep rich crimson-carmine face -> warm dark skin under neck feathers
                float faceMask = smoothstep(0.58f, 0.25f, t);
                Vec3 skinTint = lerp3({0.42f, 0.14f, 0.09f}, {0.72f, 0.045f, 0.042f}, faceMask);

                Vec3 nrm = normalize(right * ca + up * sa, {0, 0, 1});
                mesh.vertices.push_back({
                    {p, uvU * 1.45f},
                    {nrm, uvV * 1.45f},
                    {tang, float(kMatFacialSkin)},
                    {skinTint, 0.42f},         // strong vascular SSS on face
                    {0.0f, socketAO, 2.0f, t}  // z=2.0 -> facial skin
                });
            }
        }
        int stride = segsR + 1;
        for (int is = 0; is < segsS; ++is) {
            for (int ir = 0; ir < segsR; ++ir) {
                uint32_t a = baseV + uint32_t(is * stride + ir);
                uint32_t b = a + 1;
                uint32_t c = a + uint32_t(stride);
                uint32_t d = c + 1;
                mesh.indices.push_back(a); mesh.indices.push_back(b); mesh.indices.push_back(c);
                mesh.indices.push_back(b); mesh.indices.push_back(d); mesh.indices.push_back(c);
            }
        }
        recomputeNormalsAndTangents(mesh, baseV, baseIdx);
    }

    // B. Sculpted Pendulous Leaf Wattles (organic folds, thin backlit margins, firmly fused to throat)
    for (int side : {-1, 1}) {
        float sx = float(side);
        const int segsV = 36; // top-to-bottom along wattle
        const int segsU = 32; // around cross-section
        uint32_t baseV   = static_cast<uint32_t>(mesh.vertices.size());
        uint32_t baseIdx = static_cast<uint32_t>(mesh.indices.size());

        for (int iv = 0; iv <= segsV; ++iv) {
            float v = float(iv) / float(segsV); // 0 = jaw attachment, 1 = rounded bottom tip
            float z = lerpf(0.470f, 0.415f, v);
            float yCenter = lerpf(-0.134f, -0.125f, v) - 0.0025f * std::sin(v * kPi);
            float xCenter = sx * (0.0085f + 0.0048f * std::sin(v * kPi * 0.85f));

            // Leaf-teardrop width (fore-to-aft) & thin lateral profile
            float leafProfile = std::sin(std::pow(v, 0.72f) * kPi);
            float halfY = 0.0045f + 0.0138f * leafProfile;
            float halfX = 0.0014f + 0.0036f * std::pow(leafProfile, 0.85f);
            if (iv == segsV) { halfY = 0.0004f; halfX = 0.0004f; }

            for (int iu = 0; iu <= segsU; ++iu) {
                float ang = (float(iu) / float(segsU)) * kTwoPi;
                float ca = std::cos(ang); // lateral X
                float sa = std::sin(ang); // fore-aft Y
                // Organic gentle wave along hanging wattle lobe
                float waveX = 0.0008f * std::sin(v * 9.0f + sa * 2.2f) * leafProfile;
                float x = xCenter + ca * halfX + waveX;
                float y = yCenter + sa * halfY;

                // Thin edges have strong backlit SSS!
                float edgeThin = clampf(0.30f + 0.70f * std::abs(sa) * leafProfile, 0.0f, 1.0f);
                float aoHint = clampf(0.65f + 0.35f * smoothstep(0.0f, 0.25f, v), 0.0f, 1.0f);

                Vec3 nrm = normalize({ca / std::max(halfX, 1e-4f), sa / std::max(halfY, 1e-4f), -0.15f * v}, {sx, 0, 0});
                mesh.vertices.push_back({
                    {{x, y, z}, (float(iu) / float(segsU)) * 1.8f},
                    {nrm, v * 1.8f},
                    {{0, 0, -1}, float(kMatFacialSkin)},
                    {{0.80f, 0.08f, 0.08f}, edgeThin},
                    {0.0f, aoHint, 3.0f, v} // z=3.0 -> wattle
                });
            }
        }
        int stride = segsU + 1;
        for (int iv = 0; iv < segsV; ++iv) {
            for (int iu = 0; iu < segsU; ++iu) {
                uint32_t a = baseV + uint32_t(iv * stride + iu);
                uint32_t b = a + 1;
                uint32_t c = a + uint32_t(stride);
                uint32_t d = c + 1;
                mesh.indices.push_back(a); mesh.indices.push_back(c); mesh.indices.push_back(b);
                mesh.indices.push_back(b); mesh.indices.push_back(c); mesh.indices.push_back(d);
            }
        }
        recomputeNormalsAndTangents(mesh, baseV, baseIdx);
    }
}

// ----------------------------------------------------------------------------
// 3. Real Multi-Layer Corneal Eye + Sculpted Fleshy Eyelids + Wet Tear Meniscus
} // namespace detail
} // namespace aethera::r7::worker_e
