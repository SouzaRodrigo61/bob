#pragma once
// AETHERA BIO-SURFACE R7 — Worker E: Region-Specific Scaled Tarsus, Toes, Spur, Claws & Ground
#include "head_eye_beak_r7.h"

namespace aethera::r7::worker_e::detail {

//      u in [-1..+1]: 0 = dead-center anterior front (broad overlapping scutella),
//                     ±0.5..±1.0 = lateral & posterior (pebbled reticulate scales)!
// ----------------------------------------------------------------------------
inline void appendDetailedLegAndFoot(MeshR7& mesh, int side) {
    float sx    = float(side);
    float hockX = sx * 0.046f;
    float hockY = (side < 0) ? 0.036f : 0.026f;
    float hockZ = 0.138f;
    float footX = sx * 0.047f;
    float footY = (side < 0) ? 0.012f : -0.022f;

    // A. Sculpted Tarsometatarsus (oval with posterior flexor ridge + subtle 3D anterior scute relief!)
    {
        const int segsZ = 64;
        const int segsA = 44;
        uint32_t baseV   = static_cast<uint32_t>(mesh.vertices.size());
        uint32_t baseIdx = static_cast<uint32_t>(mesh.indices.size());

        for (int iz = 0; iz <= segsZ; ++iz) {
            float v = float(iz) / float(segsZ); // 0 = hock top, 1 = metatarsal ground base
            float z = lerpf(hockZ + 0.012f, 0.0085f, v);
            float cx = lerpf(hockX, footX, v);
            float cy = lerpf(hockY, footY, v) + 0.0025f * std::sin(v * kPi);

            // Anatomical profile: hock condyle swell -> slender oval shaft -> metatarsal trochlea flare
            float hockSwell = 0.0036f * std::exp(-std::pow((v - 0.08f) / 0.10f, 2.0f));
            float baseFlare = 0.0055f * smoothstep(0.76f, 1.0f, v);
            float rx = 0.0076f + hockSwell * 0.85f + baseFlare * 1.05f;
            float ry = 0.0102f + hockSwell * 1.15f + baseFlare * 0.85f;

            for (int ia = 0; ia <= segsA; ++ia) {
                // u in [-1..+1]: 0 = anterior (-Y), ±0.5 = lateral/medial (±X), ±1.0 = posterior (+Y)
                float u = (float(ia) / float(segsA)) * 2.0f - 1.0f;
                float ang = u * kPi; // 0 = -Y (anterior), pi/2 = +X, pi = +Y (posterior)
                float sxDir = std::sin(ang);
                float syDir = -std::cos(ang); // -1 at u=0 (anterior!), +1 at u=±1 (posterior!)

                // Posterior flexor tendon ridge (+Y)
                float postRidge = 0.0018f * std::pow(std::max(0.0f, syDir), 3.0f) * smoothstep(1.0f, 0.72f, v);
                // Subtle geometric macro-undulation for anterior overlapping scutes (real 3D silhouette!)
                float frontMask = smoothstep(0.46f, 0.22f, std::abs(u)) * smoothstep(0.06f, 0.18f, v) * smoothstep(0.96f, 0.84f, v);
                float scutePhase = std::fmod(v * 18.0f + (u > 0.0f ? 0.5f : 0.0f), 1.0f);
                float scuteBump = 0.00048f * frontMask * std::sin(scutePhase * kPi);

                float x = cx + sxDir * (rx + scuteBump * 0.5f);
                float y = cy + syDir * (ry + postRidge + scuteBump);

                Vec3 nrm = normalize({sxDir / std::max(rx, 1e-4f), syDir / std::max(ry, 1e-4f), 0.0f}, {0, -1, 0});
                Vec3 tang = {0.0f, 0.0f, -1.0f}; // downward along tarsus

                // Regional scale type in meta.x: 1.0 = front broad scutella, 0.0 = lateral/posterior reticulate!
                float scuteRegion = smoothstep(0.44f, 0.24f, std::abs(u));
                float aoHint = clampf(0.82f + 0.18f * smoothstep(0.0f, 0.14f, v), 0.0f, 1.0f);

                mesh.vertices.push_back({
                    {{x, y, z}, u},                           // u in [-1..+1] (0 = front!)
                    {nrm, v * 2.2f},                          // v = metric height along tarsus
                    {tang, float(kMatTarsusScale)},
                    {{0.86f, 0.70f, 0.38f}, scuteRegion},     // warm yellow-ochre avian shank, w = scuteRegion
                    {scuteRegion, aoHint, 13.0f, v}           // z=13 -> tarsus
                });
            }
        }
        int stride = segsA + 1;
        for (int iz = 0; iz < segsZ; ++iz) {
            for (int ia = 0; ia < segsA; ++ia) {
                uint32_t a = baseV + uint32_t(iz * stride + ia);
                uint32_t b = a + 1;
                uint32_t c = a + uint32_t(stride);
                uint32_t d = c + 1;
                mesh.indices.push_back(a); mesh.indices.push_back(c); mesh.indices.push_back(b);
                mesh.indices.push_back(b); mesh.indices.push_back(c); mesh.indices.push_back(d);
            }
        }
        recomputeNormalsAndTangents(mesh, baseV, baseIdx);
    }

    // B. Metatarsal Plantar Cushion (pebbled reticulate skin resting flush on Z = 0)
    {
        const int segsR = 18;
        const int segsA = 24;
        uint32_t baseV   = static_cast<uint32_t>(mesh.vertices.size());
        uint32_t baseIdx = static_cast<uint32_t>(mesh.indices.size());
        Vec3 c = {footX, footY - 0.001f, 0.0092f};
        Vec3 rad = {0.0142f, 0.0158f, 0.0092f};
        for (int ir = 0; ir <= segsR; ++ir) {
            float v = float(ir) / float(segsR);
            float theta = v * kPi;
            float st = std::sin(theta), ct = std::cos(theta);
            for (int ia = 0; ia <= segsA; ++ia) {
                float u = float(ia) / float(segsA);
                float phi = u * kTwoPi;
                Vec3 p = {c.x + rad.x * st * std::cos(phi), c.y + rad.y * st * std::sin(phi), std::max(0.0f, c.z + rad.z * ct)};
                Vec3 n = normalize({st * std::cos(phi), st * std::sin(phi), ct}, {0, 0, 1});
                mesh.vertices.push_back({
                    {p, u * 2.0f - 1.0f}, {n, v * 1.2f},
                    {{1, 0, 0}, float(kMatTarsusScale)},
                    {{0.82f, 0.65f, 0.36f}, 0.0f}, // 0.0 = 100% pebbled reticulate
                    {0.0f, 0.85f, 15.0f, v}
                });
            }
        }
        int stride = segsA + 1;
        for (int ir = 0; ir < segsR; ++ir) {
            for (int ia = 0; ia < segsA; ++ia) {
                uint32_t a = baseV + uint32_t(ir * stride + ia);
                uint32_t b = a + 1;
                uint32_t cIdx = a + uint32_t(stride);
                uint32_t d = cIdx + 1;
                mesh.indices.push_back(a); mesh.indices.push_back(b); mesh.indices.push_back(cIdx);
                mesh.indices.push_back(b); mesh.indices.push_back(d); mesh.indices.push_back(cIdx);
            }
        }
        recomputeNormalsAndTangents(mesh, baseV, baseIdx);
    }

    // C. Posteromedial Curved Matte-Keratin Spur
    {
        float spurT = 0.62f;
        Vec3 s0 = {lerpf(hockX, footX, spurT) - sx * 0.0040f, lerpf(hockY, footY, spurT) + 0.0052f, lerpf(hockZ, 0.015f, spurT)};
        Vec3 s1 = s0 + Vec3{-sx * 0.0095f, 0.0075f, 0.0010f};
        Vec3 s2 = s0 + Vec3{-sx * 0.0190f, 0.0145f, 0.0055f};
        Vec3 s3 = s0 + Vec3{-sx * 0.0265f, 0.0205f, 0.0135f};

        const int segsL = 24;
        const int segsR = 20;
        uint32_t baseV   = static_cast<uint32_t>(mesh.vertices.size());
        uint32_t baseIdx = static_cast<uint32_t>(mesh.indices.size());

        auto evalSpur = [&](float t) -> Vec3 {
            float u = 1.0f - t;
            return s0 * (u * u * u) + s1 * (3.0f * u * u * t) + s2 * (3.0f * u * t * t) + s3 * (t * t * t);
        };
        for (int il = 0; il <= segsL; ++il) {
            float t = float(il) / float(segsL);
            Vec3 c = evalSpur(t);
            Vec3 tang = normalize(evalSpur(std::min(1.0f, t + 0.02f)) - evalSpur(std::max(0.0f, t - 0.02f)), {-sx, 1, 0});
            Vec3 up = normalize(Vec3{0, 0, 1} - tang * tang.z, {0, 0, 1});
            Vec3 right = normalize(cross(tang, up), {1, 0, 0});
            float r = lerpf(0.0060f, 0.0007f, std::pow(t, 0.85f));
            for (int ir = 0; ir <= segsR; ++ir) {
                float ang = (float(ir) / float(segsR)) * kTwoPi;
                Vec3 dir = right * std::cos(ang) + up * std::sin(ang);
                Vec3 p = c + dir * r;
                // Matte dusty horn base -> darker worn keratin tip
                Vec3 col = lerp3({0.72f, 0.63f, 0.45f}, {0.38f, 0.31f, 0.23f}, smoothstep(0.35f, 0.95f, t));
                mesh.vertices.push_back({
                    {p, t * 1.4f}, {dir, (float(ir) / float(segsR)) * 1.0f},
                    {tang, float(kMatHornClaw)},
                    {col, 0.0f}, // 0 = matte spur keratin
                    {0.0f, lerpf(0.70f, 1.0f, smoothstep(0.0f, 0.25f, t)), 1.0f, t}
                });
            }
        }
        int stride = segsR + 1;
        for (int il = 0; il < segsL; ++il) {
            for (int ir = 0; ir < segsR; ++ir) {
                uint32_t a = baseV + uint32_t(il * stride + ir);
                uint32_t b = a + 1;
                uint32_t cIdx = a + uint32_t(stride);
                uint32_t d = cIdx + 1;
                mesh.indices.push_back(a); mesh.indices.push_back(cIdx); mesh.indices.push_back(b);
                mesh.indices.push_back(b); mesh.indices.push_back(cIdx); mesh.indices.push_back(d);
            }
        }
        recomputeNormalsAndTangents(mesh, baseV, baseIdx);
    }

    // D. Four Articulated Toes (II medial, III middle, IV lateral, I hallux)
    //    Dorsal top: overlapping transverse scutella; sides & ventral plantar pads: pebbled reticulate!
    //    Plus articulated phalangeal knuckles & curved worn keratin claws!
    struct ToeDef { float angleDeg, length, baseR; bool isHallux; int numJoints; };
    const ToeDef toes[4] = {
        { -31.0f, 0.052f, 0.0074f, false, 2 }, // Toe II (inner)
        {   0.0f, 0.070f, 0.0084f, false, 3 }, // Toe III (middle)
        {  35.0f, 0.055f, 0.0075f, false, 3 }, // Toe IV (outer)
        {-150.0f, 0.030f, 0.0068f, true,  1 }, // Toe I (hallux)
    };

    for (const auto& toe : toes) {
        float rad = toe.angleDeg * (kPi / 180.0f);
        Vec3 dir  = normalize({sx * std::sin(rad), -std::cos(rad), 0.0f}, {0, -1, 0});
        Vec3 sideAxis = normalize(cross(dir, {0, 0, 1}), {1, 0, 0});

        const int segsL = 40;
        const int segsA = 32;
        uint32_t baseV   = static_cast<uint32_t>(mesh.vertices.size());
        uint32_t baseIdx = static_cast<uint32_t>(mesh.indices.size());

        Vec3 pStart = toe.isHallux
            ? Vec3{footX - sx * 0.004f, footY + 0.005f, 0.020f}
            : Vec3{footX + dir.x * 0.004f, footY + dir.y * 0.004f, 0.0112f};
        Vec3 tipPos = pStart;

        for (int il = 0; il <= segsL; ++il) {
            float t = float(il) / float(segsL);
            float dist = t * toe.length;
            // Articulated phalangeal knuckle swells + ventral plantar pads!
            float jointWave = std::sin(t * float(toe.numJoints) * kTwoPi);
            float knuckleSwell = 1.0f + 0.11f * std::max(0.0f, jointWave) * smoothstep(0.05f, 0.20f, t) * smoothstep(1.0f, 0.85f, t);
            float padBulge     = 1.0f + 0.16f * std::max(0.0f, -jointWave) * smoothstep(0.08f, 0.22f, t) * smoothstep(1.0f, 0.82f, t);

            float taper = lerpf(1.08f, 0.60f, std::pow(t, 0.85f));
            float rx = toe.baseR * taper * knuckleSwell;
            float rzTop = toe.baseR * taper * 0.94f * knuckleSwell;
            float rzBot = toe.baseR * taper * 0.96f * padBulge;

            float cz = toe.isHallux
                ? lerpf(0.020f, 0.0058f, std::pow(t, 0.72f))
                : lerpf(0.0108f, 0.0062f, t) + 0.0006f * std::max(0.0f, jointWave);

            Vec3 center = pStart + dir * dist;
            center.z = cz;
            if (il == segsL) tipPos = center;

            for (int ia = 0; ia <= segsA; ++ia) {
                // u in [-1..+1]: 0 = dorsal top (+Z, broad transverse scutella!), ±0.5 = sides, ±1.0 = plantar pad (-Z)
                float u = (float(ia) / float(segsA)) * 2.0f - 1.0f;
                float ang = u * kPi;
                float sSide = std::sin(ang);
                float cTop  = std::cos(ang); // +1 = dorsal top (+Z), -1 = ventral bottom (-Z)

                float zOff = (cTop >= 0.0f) ? (cTop * rzTop) : (cTop * rzBot);
                // Subtle geometric bump for dorsal toe scutes
                float topMask = smoothstep(0.45f, 0.22f, std::abs(u));
                float scuteStep = std::fmod(t * float(toe.isHallux ? 8 : 15), 1.0f);
                float scuteRelief = 0.00032f * topMask * std::sin(scuteStep * kPi);

                Vec3 p = center + sideAxis * (sSide * rx) + Vec3{0, 0, zOff + scuteRelief};
                p.z = std::max(0.0001f, p.z); // plantar pads rest cleanly flush on Z = 0!

                Vec3 nrm = normalize(sideAxis * (sSide / std::max(rx, 1e-4f)) + Vec3{0, 0, cTop / std::max(rzTop, 1e-4f)}, {0, 0, 1});
                float scuteRegion = smoothstep(0.42f, 0.22f, std::abs(u));
                float aoHint = clampf(0.85f + 0.15f * cTop, 0.65f, 1.0f);

                mesh.vertices.push_back({
                    {p, u},
                    {nrm, t * (toe.isHallux ? 0.9f : 1.75f)},
                    {dir, float(kMatTarsusScale)},
                    {{0.86f, 0.69f, 0.37f}, scuteRegion},
                    {scuteRegion, aoHint, 14.0f, t} // z=14 -> articulated toe
                });
            }
        }
        int stride = segsA + 1;
        for (int il = 0; il < segsL; ++il) {
            for (int ia = 0; ia < segsA; ++ia) {
                uint32_t a = baseV + uint32_t(il * stride + ia);
                uint32_t b = a + 1;
                uint32_t cIdx = a + uint32_t(stride);
                uint32_t d = cIdx + 1;
                // Outward-facing CCW winding so dorsal toe normals point +Z!
                mesh.indices.push_back(a); mesh.indices.push_back(b); mesh.indices.push_back(cIdx);
                mesh.indices.push_back(b); mesh.indices.push_back(d); mesh.indices.push_back(cIdx);
            }
        }
        recomputeNormalsAndTangents(mesh, baseV, baseIdx);

        // Curved Keratin Claw emerging cleanly from distal phalanx
        {
            const int cSegsL = 20;
            const int cSegsR = 16;
            uint32_t cBaseV   = static_cast<uint32_t>(mesh.vertices.size());
            uint32_t cBaseIdx = static_cast<uint32_t>(mesh.indices.size());
            float cr0 = toe.baseR * 0.50f;
            Vec3 c0 = tipPos - dir * 0.0015f;
            Vec3 c1 = tipPos + dir * 0.0068f; c1.z = 0.0054f;
            Vec3 c2 = tipPos + dir * 0.0132f; c2.z = 0.0024f;
            Vec3 c3 = tipPos + dir * 0.0172f; c3.z = 0.0005f;
            auto evalClaw = [&](float t) -> Vec3 {
                float u = 1.0f - t;
                return c0 * (u * u * u) + c1 * (3.0f * u * u * t) + c2 * (3.0f * u * t * t) + c3 * (t * t * t);
            };
            for (int il = 0; il <= cSegsL; ++il) {
                float t = float(il) / float(cSegsL);
                Vec3 pt = evalClaw(t);
                Vec3 tang = normalize(evalClaw(std::min(1.0f, t + 0.03f)) - evalClaw(std::max(0.0f, t - 0.03f)), dir);
                Vec3 up = normalize(cross(sideAxis, tang), {0, 0, 1});
                float r = lerpf(cr0, 0.00055f, std::pow(t, 0.80f));
                for (int ir = 0; ir <= cSegsR; ++ir) {
                    float ang = (float(ir) / float(cSegsR)) * kTwoPi;
                    float cs = std::cos(ang), ss = std::sin(ang);
                    // Slightly laterally compressed arched claw cross-section
                    Vec3 p = pt + sideAxis * (cs * r * 0.86f) + up * (ss * r * (ss > 0.0f ? 1.12f : 0.72f));
                    p.z = std::max(0.0002f, p.z);
                    Vec3 nrm = normalize(sideAxis * cs + up * ss, up);
                    // Natural horn claw color: translucent pale horn edge, darker brown-grey dorsal ridge & worn tip
                    Vec3 col = lerp3({0.58f, 0.49f, 0.37f}, {0.26f, 0.21f, 0.17f}, smoothstep(0.0f, 0.85f, ss) * 0.75f + 0.25f * t);
                    mesh.vertices.push_back({
                        {p, t * 1.2f}, {nrm, (float(ir) / float(cSegsR)) * 1.0f},
                        {tang, float(kMatHornClaw)},
                        {col, 1.0f}, // 1 = claw keratin
                        {0.0f, lerpf(0.68f, 1.0f, smoothstep(0.0f, 0.22f, t)), 2.0f, t}
                    });
                }
            }
            int cStride = cSegsR + 1;
            for (int il = 0; il < cSegsL; ++il) {
                for (int ir = 0; ir < cSegsR; ++ir) {
                    uint32_t a = cBaseV + uint32_t(il * cStride + ir);
                    uint32_t b = a + 1;
                    uint32_t cIdx = a + uint32_t(cStride);
                    uint32_t d = cIdx + 1;
                    mesh.indices.push_back(a); mesh.indices.push_back(cIdx); mesh.indices.push_back(b);
                    mesh.indices.push_back(b); mesh.indices.push_back(cIdx); mesh.indices.push_back(d);
                }
            }
            recomputeNormalsAndTangents(mesh, cBaseV, cBaseIdx);
        }
    }

    // E. Feathered Tibiotarsus Cuff overlapping the upper hock (matches ref_chicken_tarsus.jpg!)
    for (int row = 0; row < 5; ++row) {
        float rt = float(row) / 4.0f;
        float z = lerpf(hockZ + 0.055f, hockZ + 0.008f, rt);
        float rad = lerpf(0.025f, 0.0135f, rt);
        int cnt = 22;
        for (int i = 0; i < cnt; ++i) {
            float ang = (float(i) / float(cnt)) * kTwoPi + float(row) * 0.17f;
            float ca = std::cos(ang), sa = std::sin(ang);
            Vec3 root = {hockX + ca * rad, hockY + sa * rad, z};
            Vec3 nrm = normalize({ca, sa, -0.15f}, {1, 0, 0});
            Vec3 grow = normalize({ca * 0.25f, sa * 0.25f, -0.95f}, {0, 0, -1});
            float fLen = lerpf(0.036f, 0.022f, rt);
            float fWid = lerpf(0.017f, 0.012f, rt);
            // Rich dark warm chestnut-brown drumstick plumage (matching ref_chicken_tarsus.jpg & ref_rooster_adult.jpg!)
            Vec3 tint = lerp3({0.14f, 0.09f, 0.06f}, {0.22f, 0.13f, 0.07f}, hash21(float(row), float(i)));
            appendFeatherCard(mesh, root, grow, nrm, fLen, fWid, fLen * 0.08f, 3, tint, 0.58f);
        }
    }
}

// ----------------------------------------------------------------------------
// 7. Neutral Studio / Natural Ground Plinth (Z = 0)
// ----------------------------------------------------------------------------
inline void appendStudioGround(MeshR7& mesh) {
    const float R = 0.65f;
    const int N = 16;
    uint32_t baseV = static_cast<uint32_t>(mesh.vertices.size());
    for (int iy = 0; iy <= N; ++iy) {
        float ty = float(iy) / float(N);
        float y = lerpf(-R, R, ty);
        for (int ix = 0; ix <= N; ++ix) {
            float tx = float(ix) / float(N);
            float x = lerpf(-R, R, tx);
            mesh.vertices.push_back({
                {{x, y, 0.0f}, tx * 6.0f},
                {{0, 0, 1}, ty * 6.0f},
                {{1, 0, 0}, float(kMatGround)},
                {{0.42f, 0.38f, 0.33f}, 0.0f},
                {0.0f, 1.0f, 0.0f, 0.0f}
            });
        }
    }
    int stride = N + 1;
    for (int iy = 0; iy < N; ++iy) {
        for (int ix = 0; ix < N; ++ix) {
            uint32_t a = baseV + uint32_t(iy * stride + ix);
            uint32_t b = a + 1;
            uint32_t c = a + uint32_t(stride);
            uint32_t d = c + 1;
            mesh.indices.push_back(a); mesh.indices.push_back(b); mesh.indices.push_back(c);
            mesh.indices.push_back(b); mesh.indices.push_back(d); mesh.indices.push_back(c);
        }
    }
}

} // namespace aethera::r7::worker_e::detail
