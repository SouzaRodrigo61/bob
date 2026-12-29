#pragma once
// AETHERA BIO-SURFACE R7 — Worker E: Corneal Eye, Eyelids, Beak & Facial Micro-Feathers
#include "head_core_r7.h"

namespace aethera::r7::worker_e::detail {

// ----------------------------------------------------------------------------
inline void appendRealEyeAndEyelids(MeshR7& opaqueMesh, MeshR7& corneaMesh) {
    for (int side : {-1, 1}) {
        float sx = float(side);
        // Eye center and outward optical axis (angled slightly forward & outward like real rooster!)
        Vec3 eyeC   = {sx * 0.0168f, -0.1255f, 0.4800f};
        Vec3 eyeFwd = normalize({sx * 0.94f, -0.32f, 0.06f}, {sx, 0, 0});
        Vec3 eyeUp  = {0.0f, 0.0f, 1.0f};
        Vec3 eyeRt  = normalize(cross(eyeUp, eyeFwd), {0, 1, 0}); // along anterior/posterior
        eyeUp       = normalize(cross(eyeFwd, eyeRt), {0, 0, 1});

        const float R_ball = 0.0056f; // 11.2mm diameter realistic avian eyeball

        // A. Inner Eyeball: Sclera + Concave Fibrous Iris Dish + Deep Recessed Pupil (Opaque)
        {
            const int rings = 28;
            const int segs  = 40;
            uint32_t baseV   = static_cast<uint32_t>(opaqueMesh.vertices.size());
            uint32_t baseIdx = static_cast<uint32_t>(opaqueMesh.indices.size());

            for (int ir = 0; ir <= rings; ++ir) {
                // theta = 0 at optical axis (pupil center), pi at back of eyeball
                float t = float(ir) / float(rings);
                float theta = t * kPi;
                float st = std::sin(theta);
                float ct = std::cos(theta);

                // Iris occupies angular radius up to ~44 degrees (st <= 0.695)
                // Flattened/slightly concave iris dish + recessed pupil behind corneal dome!
                float rAxial = R_ball * ct;
                float rRad   = R_ball * st;
                if (theta < 0.78f) {
                    float irisR = theta / 0.78f; // 0 = pupil center, 1 = limbus
                    // Flat-to-slightly-concave iris dish recessed ~0.7mm behind sphere apex
                    float dishZ = R_ball * std::cos(0.78f) + 0.00055f * (1.0f - (1.0f - irisR) * (1.0f - irisR));
                    // Deep pupil recess at center (irisR < 0.44)
                    float pupilRecess = 0.00085f * smoothstep(0.46f, 0.25f, irisR);
                    rAxial = dishZ - pupilRecess;
                }

                for (int is = 0; is <= segs; ++is) {
                    float phi = (float(is) / float(segs)) * kTwoPi;
                    float cp = std::cos(phi);
                    float sp = std::sin(phi);

                    Vec3 localDir = eyeRt * (rRad * cp) + eyeUp * (rRad * sp) + eyeFwd * rAxial;
                    Vec3 p = eyeC + localDir;
                    // UV maps iris plane directly in [-1..1] normalized by limbus radius!
                    float irisNormR = (theta / 0.78f);
                    float uvU = irisNormR * cp;
                    float uvV = irisNormR * sp;

                    Vec3 nrm = (theta < 0.76f)
                        ? normalize(eyeFwd + (eyeRt * cp + eyeUp * sp) * (-0.18f * (theta / 0.76f)), eyeFwd)
                        : normalize(localDir, eyeFwd);

                    opaqueMesh.vertices.push_back({
                        {p, uvU},
                        {nrm, uvV},
                        {eyeRt, float(kMatEyeIris)},
                        {{0.88f, 0.42f, 0.05f}, irisNormR}, // amber-orange iris tint, w = radial dist
                        {phi, 1.0f, sx, 0.0f}
                    });
                }
            }
            int stride = segs + 1;
            for (int ir = 0; ir < rings; ++ir) {
                for (int is = 0; is < segs; ++is) {
                    uint32_t a = baseV + uint32_t(ir * stride + is);
                    uint32_t b = a + 1;
                    uint32_t c = a + uint32_t(stride);
                    uint32_t d = c + 1;
                    opaqueMesh.indices.push_back(a); opaqueMesh.indices.push_back(b); opaqueMesh.indices.push_back(c);
                    opaqueMesh.indices.push_back(b); opaqueMesh.indices.push_back(d); opaqueMesh.indices.push_back(c);
                }
            }
            recomputeNormalsAndTangents(opaqueMesh, baseV, baseIdx);
        }

        // B. Separate Transparent Outer Convex Cornea Dome (IOR 1.376, roughness 0.03!)
        // Bulges forward cleanly over the concave iris & pupil for crisp sky/studio specular catchlight.
        {
            const int rings = 20;
            const int segs  = 40;
            uint32_t baseV   = static_cast<uint32_t>(corneaMesh.vertices.size());
            uint32_t baseIdx = static_cast<uint32_t>(corneaMesh.indices.size());

            const float R_cornea = R_ball * 1.035f;
            for (int ir = 0; ir <= rings; ++ir) {
                float t = float(ir) / float(rings);
                float theta = t * 0.88f; // covers entire iris + limbus margin
                float st = std::sin(theta);
                float ct = std::cos(theta);
                // Steeper anatomical corneal bulge (prolate dome)
                float bulge = 0.00115f * std::pow(std::max(0.0f, ct - std::cos(0.88f)) / (1.0f - std::cos(0.88f)), 1.15f);

                for (int is = 0; is <= segs; ++is) {
                    float phi = (float(is) / float(segs)) * kTwoPi;
                    float cp = std::cos(phi);
                    float sp = std::sin(phi);
                    Vec3 radial = eyeRt * (st * cp) + eyeUp * (st * sp);
                    Vec3 p = eyeC + radial * R_cornea + eyeFwd * (R_cornea * ct + bulge);
                    Vec3 nrm = normalize(radial + eyeFwd * (ct + 0.35f), eyeFwd);

                    corneaMesh.vertices.push_back({
                        {p, t * cp},
                        {nrm, t * sp},
                        {eyeRt, float(kMatEyeCornea)},
                        {{1.0f, 1.0f, 1.0f}, t}, // w = radial frac (0 center, 1 limbus fade)
                        {phi, 1.0f, sx, 1.376f}  // w = IOR 1.376
                    });
                }
            }
            int stride = segs + 1;
            for (int ir = 0; ir < rings; ++ir) {
                for (int is = 0; is < segs; ++is) {
                    uint32_t a = baseV + uint32_t(ir * stride + is);
                    uint32_t b = a + 1;
                    uint32_t c = a + uint32_t(stride);
                    uint32_t d = c + 1;
                    corneaMesh.indices.push_back(a); corneaMesh.indices.push_back(b); corneaMesh.indices.push_back(c);
                    corneaMesh.indices.push_back(b); corneaMesh.indices.push_back(d); corneaMesh.indices.push_back(c);
                }
            }
            recomputeNormalsAndTangents(corneaMesh, baseV, baseIdx);
        }

        // C. Sculpted Fleshy Upper & Lower Eyelid Folds (smooth anatomical ring wrapping cornea)
        // Plus wet tear meniscus rim at the inner lid margin!
        {
            const int segsA = 44; // around eye aperture
            const int segsP = 16; // cross-section of fleshy eyelid roll
            uint32_t baseV   = static_cast<uint32_t>(opaqueMesh.vertices.size());
            uint32_t baseIdx = static_cast<uint32_t>(opaqueMesh.indices.size());

            for (int ia = 0; ia <= segsA; ++ia) {
                float u = float(ia) / float(segsA);
                float phi = u * kTwoPi; // 0 = anterior/posterior, pi/2 = upper lid, -pi/2 = lower lid
                float cp = std::cos(phi);
                float sp = std::sin(phi);

                // Slightly almond-shaped avian palpebral aperture (wider fore-aft, snug vertically)
                float apR_rt = 0.0064f;
                float apR_up = (sp >= 0.0f) ? 0.0056f : 0.0055f;
                // Eyelid ring center sits slightly anterior to eyeball equator
                Vec3 ringPt = eyeC + eyeRt * (cp * apR_rt) + eyeUp * (sp * apR_up)
                            + eyeFwd * (R_ball * 0.56f - 0.0005f * cp * cp);

                Vec3 outDir = normalize(eyeRt * cp + eyeUp * sp, eyeUp);
                float tubeR = lerpf(0.00155f, 0.00215f, std::abs(sp)); // thicker fleshy roll top & bottom

                for (int ip = 0; ip <= segsP; ++ip) {
                    float v = float(ip) / float(segsP);
                    float psi = v * kTwoPi;
                    float cpsi = std::cos(psi); // +1 = away from pupil, -1 = toward pupil
                    float spsi = std::sin(psi); // +1 = outward along eyeFwd, -1 = into socket

                    // Flatten outer side to blend into facial skin; crisp rounded lip on inner margin
                    float radOut = tubeR * ((cpsi > 0.0f) ? 1.45f : 0.85f);
                    float radFwd = tubeR * ((spsi > 0.0f) ? 0.92f : 1.15f);
                    // Subtle upper lid fold crease
                    float crease = (sp > 0.25f && cpsi > 0.2f && spsi > 0.0f)
                                 ? -0.00038f * std::exp(-std::pow((cpsi - 0.65f) / 0.22f, 2.0f)) * sp
                                 : 0.0f;

                    Vec3 p = ringPt + outDir * (cpsi * radOut) + eyeFwd * (spsi * radFwd + crease);
                    Vec3 nrm = normalize(outDir * cpsi + eyeFwd * spsi, eyeFwd);

                    // Inner margin close to cornea gets subtle wet meniscus sheen
                    float wetMask = smoothstep(-0.20f, -0.88f, cpsi) * smoothstep(-0.10f, 0.65f, spsi);
                    float matId = (wetMask > 0.55f) ? float(kMatEyelidWet) : float(kMatFacialSkin);
                    float aoHint = clampf(0.68f + 0.32f * smoothstep(-0.6f, 0.5f, spsi), 0.0f, 1.0f);

                    opaqueMesh.vertices.push_back({
                        {p, u * 2.2f},
                        {nrm, v * 0.6f},
                        {normalize(cross(eyeFwd, outDir), eyeRt), matId},
                        {{0.76f, 0.14f, 0.12f}, 0.42f},
                        {wetMask, aoHint, 4.0f, v}
                    });
                }
            }
            int stride = segsP + 1;
            for (int ia = 0; ia < segsA; ++ia) {
                for (int ip = 0; ip < segsP; ++ip) {
                    uint32_t a = baseV + uint32_t(ia * stride + ip);
                    uint32_t b = a + 1;
                    uint32_t c = a + uint32_t(stride);
                    uint32_t d = c + 1;
                    opaqueMesh.indices.push_back(a); opaqueMesh.indices.push_back(b); opaqueMesh.indices.push_back(c);
                    opaqueMesh.indices.push_back(b); opaqueMesh.indices.push_back(d); opaqueMesh.indices.push_back(c);
                }
            }
            recomputeNormalsAndTangents(opaqueMesh, baseV, baseIdx);
        }
    }
}

// ----------------------------------------------------------------------------
// 4. Sculpted Keratin Beak with Carved Nostrils (Nares), Operculum & Organic Cere
// ----------------------------------------------------------------------------
inline void appendSculptedBeakWithNostrils(MeshR7& mesh) {
    // Upper mandible (rhamphotheca): high-res parametric loft with carved oval nostrils on both sides!
    {
        const int segsL = 48; // base -> hooked tip
        const int segsR = 40; // around cross section
        uint32_t baseV   = static_cast<uint32_t>(mesh.vertices.size());
        uint32_t baseIdx = static_cast<uint32_t>(mesh.indices.size());

        for (int il = 0; il <= segsL; ++il) {
            float t = float(il) / float(segsL); // 0 = cere/face junction, 1 = curved tip
            // Stout hooked rooster culmen spine (matching ref_rooster_adult.jpg)
            float y = lerpf(-0.140f, -0.176f, t);
            float z = 0.4785f - 0.0018f * t - 0.0175f * std::pow(t, 2.30f);

            // Tapering width and dorsal/ventral thickness (stout, never needle-thin)
            float taper = std::pow(1.0f - t, 0.68f);
            float rx    = std::max(0.0009f, 0.0108f * taper);
            float rzTop = std::max(0.0009f, 0.0114f * std::pow(1.0f - t, 0.74f));
            float rzBot = std::max(0.0005f, 0.0052f * std::pow(1.0f - t, 0.80f));

            for (int ir = 0; ir <= segsR; ++ir) {
                float ang = (float(ir) / float(segsR)) * kTwoPi;
                float ca = std::cos(ang); // +1 = +X, -1 = -X
                float sa = std::sin(ang); // +1 = dorsal (+Z), -1 = ventral tomium (-Z)

                // Gothic-arch dorsal culmen ridge & flat ventral tomium
                float x = ca * rx;
                float zOff = (sa >= 0.0f)
                    ? std::pow(sa, 0.82f) * rzTop
                    : -std::pow(-sa, 0.65f) * rzBot;
                if (sa > 0.0f) x *= (1.0f - 0.24f * sa * sa); // keeled dorsal arch

                // Subtle tomium edge flare (clean sharp cutting edge overlapping lower mandible)
                float tomiumMask = smoothstep(-0.15f, -0.85f, sa);

                // CARVED OVAL NOSTRIL (NARIS) + RAISED OPERCULUM on both sides at t ~ 0.14..0.34, sa ~ 0.15..0.55!
                float nostrilDepth = 0.0f;
                float operculumLift = 0.0f;
                if (std::abs(ca) > 0.45f) {
                    float dt = (t - 0.21f) / 0.085f;
                    float ds = (sa - 0.28f) / 0.22f;
                    float d2 = dt * dt + ds * ds;
                    if (d2 < 1.0f) {
                        // Deep carved nostril slit
                        nostrilDepth = std::pow(1.0f - d2, 1.35f);
                        x -= (ca > 0.0f ? 1.0f : -1.0f) * 0.0022f * nostrilDepth;
                    }
                    // Subtle raised fleshy/keratin operculum ridge directly above the nostril
                    float odt = (t - 0.20f) / 0.105f;
                    float ods = (sa - 0.46f) / 0.15f;
                    float od2 = odt * odt + ods * ods;
                    if (od2 < 1.0f) {
                        operculumLift = std::pow(1.0f - od2, 1.4f);
                        x += (ca > 0.0f ? 1.0f : -1.0f) * 0.00075f * operculumLift;
                        zOff += 0.0005f * operculumLift;
                    }
                }

                Vec3 p = {x, y, z + zOff};
                Vec3 nrm = normalize({ca / std::max(rx, 1e-4f), -0.35f * t, sa / std::max(rzTop, 1e-4f)}, {0, -1, 0});

                // Cere blends organically into red facial skin at t < 0.12
                float cereBlend = smoothstep(0.16f, 0.02f, t);
                // Natural horn coloration: darker brownish-horn dorsal culmen, warm ivory-tan sides/tip
                Vec3 baseHorn = lerp3({0.78f, 0.68f, 0.49f}, {0.36f, 0.27f, 0.18f}, smoothstep(0.25f, 0.92f, sa) * (1.0f - 0.45f * t));
                // Subtle worn ivory tip
                baseHorn = lerp3(baseHorn, {0.86f, 0.79f, 0.64f}, smoothstep(0.72f, 0.98f, t) * 0.65f);
                // Deep dark nostril cavity interior
                baseHorn = lerp3(baseHorn, {0.04f, 0.03f, 0.03f}, smoothstep(0.15f, 0.75f, nostrilDepth));

                float aoHint = clampf(1.0f - 0.85f * nostrilDepth - 0.25f * tomiumMask, 0.08f, 1.0f);

                mesh.vertices.push_back({
                    {p, t * 1.4f},                       // u along beak length (keratin striations!)
                    {nrm, (float(ir) / float(segsR)) * 1.2f},
                    {{0, -1, -0.3f * t}, float(kMatBeakKeratin)},
                    {baseHorn, cereBlend},               // w = cere-to-face red blend
                    {nostrilDepth, aoHint, 1.0f, t}      // x = nostril cavity, y = AO, w = tip wear
                });
            }
        }
        int stride = segsR + 1;
        for (int il = 0; il < segsL; ++il) {
            for (int ir = 0; ir < segsR; ++ir) {
                uint32_t a = baseV + uint32_t(il * stride + ir);
                uint32_t b = a + 1;
                uint32_t c = a + uint32_t(stride);
                uint32_t d = c + 1;
                mesh.indices.push_back(a); mesh.indices.push_back(c); mesh.indices.push_back(b);
                mesh.indices.push_back(b); mesh.indices.push_back(c); mesh.indices.push_back(d);
            }
        }
        recomputeNormalsAndTangents(mesh, baseV, baseIdx);
    }

    // Lower mandible: closes snugly under upper tomium (clean mouth cleft, zero gap)
    {
        const int segsL = 32;
        const int segsR = 28;
        uint32_t baseV   = static_cast<uint32_t>(mesh.vertices.size());
        uint32_t baseIdx = static_cast<uint32_t>(mesh.indices.size());

        for (int il = 0; il <= segsL; ++il) {
            float t = float(il) / float(segsL);
            float y = lerpf(-0.141f, -0.171f, t);
            // Snug closure right against upper tomium (zero gap!)
            float z = 0.4730f - 0.0018f * t - 0.0082f * std::pow(t, 2.15f);
            float taper = std::pow(1.0f - t, 0.74f);
            float rx    = std::max(0.0008f, 0.0084f * taper);
            float rzTop = std::max(0.0006f, 0.0044f * taper);
            float rzBot = std::max(0.0006f, 0.0054f * taper);

            for (int ir = 0; ir <= segsR; ++ir) {
                float ang = (float(ir) / float(segsR)) * kTwoPi;
                float ca = std::cos(ang);
                float sa = std::sin(ang);
                float x = ca * rx;
                float zOff = (sa >= 0.0f) ? (sa * rzTop) : (sa * rzBot);
                Vec3 p = {x, y, z + zOff};
                Vec3 nrm = normalize({ca, -0.25f * t, sa}, {0, 0, -1});

                // Shadowed upper tomium contact seam
                float tomiumAO = clampf(1.0f - 0.50f * smoothstep(0.25f, 0.90f, sa), 0.35f, 1.0f);
                Vec3 baseHorn = lerp3({0.76f, 0.67f, 0.48f}, {0.85f, 0.78f, 0.63f}, smoothstep(0.6f, 1.0f, t) * 0.5f);

                mesh.vertices.push_back({
                    {p, t * 1.2f},
                    {nrm, (float(ir) / float(segsR)) * 1.0f},
                    {{0, -1, 0}, float(kMatBeakKeratin)},
                    {baseHorn, smoothstep(0.14f, 0.0f, t) * 0.7f},
                    {0.0f, tomiumAO, 2.0f, t}
                });
            }
        }
        int stride = segsR + 1;
        for (int il = 0; il < segsL; ++il) {
            for (int ir = 0; ir < segsR; ++ir) {
                uint32_t a = baseV + uint32_t(il * stride + ir);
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
// 5. Fine Facial Micro-Feathers + Upper Hackle Collar (Samples Worker B Atlas!)
// Smoothly blends the red facial skin border into golden-amber crown & neck plumage.
// ----------------------------------------------------------------------------
inline void appendFeatherCard(
    MeshR7& mesh, Vec3 root, Vec3 growDir, Vec3 surfNrm,
    float lengthM, float widthM, float archDrop, int atlasFamilyId,
    Vec3 tint, float aoBase
) {
    Vec3 fwd = normalize(growDir, {0, 1, -0.5f});
    Vec3 nrm = normalize(surfNrm - fwd * dot(surfNrm, fwd), {1, 0, 0});
    Vec3 right = normalize(cross(fwd, nrm), {0, 1, 0});
    nrm = normalize(cross(right, fwd), surfNrm);

    const int segsV = 5;
    const int segsU = 3;
    uint32_t baseV = static_cast<uint32_t>(mesh.vertices.size());

    for (int iv = 0; iv <= segsV; ++iv) {
        float v = float(iv) / float(segsV); // 0 = root, 1 = tip
        float arch = archDrop * v * v;
        float wScale = std::sin(std::pow(v, 0.55f) * kPi * 0.92f) * 0.85f + 0.15f * (1.0f - v);
        for (int iu = 0; iu <= segsU; ++iu) {
            float u = (float(iu) / float(segsU)) * 2.0f - 1.0f; // -1..+1
            float cup = -0.14f * widthM * (u * u); // subtle natural transverse barb cup
            Vec3 p = root + fwd * (v * lengthM) + right * (u * widthM * 0.5f * wScale) + nrm * (cup - arch);
            Vec3 vn = normalize(nrm + right * (u * 0.28f) + fwd * (-archDrop * 2.0f * v / std::max(lengthM, 1e-4f)), nrm);
            float ao = lerpf(aoBase, 1.0f, smoothstep(0.0f, 0.7f, v));

            mesh.vertices.push_back({
                {p, u},
                {vn, v},
                {fwd, float(kMatFeatherCard)},
                {tint, float(atlasFamilyId)}, // w = familyId in Worker B feather_atlas_r7!
                {0.0f, ao, float(atlasFamilyId), 0.0f}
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
            mesh.indices.push_back(a); mesh.indices.push_back(b); mesh.indices.push_back(c);
            mesh.indices.push_back(b); mesh.indices.push_back(d); mesh.indices.push_back(c);
        }
    }
}

inline void appendHeadPlumageTransition(MeshR7& mesh) {
    // 1. Crown & Post-Orbital Micro-Feathers (delicate 8-16mm transition feathers wrapping
    //    the dorsal crown behind the comb base, temple, and rear cheek/ear covert!)
    const int crownRows = 12;
    for (int r = 0; r < crownRows; ++r) {
        float rt = float(r) / float(crownRows - 1); // 0 = anterior crown edge, 1 = occiput
        float yC = lerpf(-0.122f, -0.088f, rt);
        float zC = lerpf(0.484f, 0.478f, rt);
        float rX = lerpf(0.0175f, 0.0218f, rt);
        float rZ = lerpf(0.0185f, 0.0215f, rt);

        int cnt = 28;
        for (int i = 0; i < cnt; ++i) {
            float ang = (float(i) / float(cnt)) * kTwoPi + float(r) * 0.19f;
            float ca = std::cos(ang); // X
            float sa = std::sin(ang); // Z
            // Keep bare red orbital eye mask, anterior cheek, and throat clean!
            if (rt < 0.55f && sa < 0.12f) continue;
            if (sa < -0.52f) continue;
            if (std::abs(ca) < 0.24f && sa > 0.65f && rt < 0.72f) continue; // comb base

            float j1 = (hash21(float(r) * 2.3f, float(i)) - 0.5f);
            float j2 = (hash21(float(i) * 4.1f, float(r) * 5.7f) - 0.5f);
            Vec3 root = {ca * rX * 1.02f, yC + j1 * 0.003f, zC + sa * rZ * 1.02f};
            if (root.y < -0.106f && root.z < 0.489f && root.z > 0.464f) continue; // clear around eye

            Vec3 surfNrm = normalize({ca, 0.15f, sa}, {1, 0, 0});
            Vec3 growDir = normalize({ca * 0.16f + j2 * 0.08f, 0.78f, -0.56f + 0.20f * sa + j1 * 0.08f}, {0, 1, -0.6f});

            float fLen = lerpf(0.010f, 0.024f, rt) * (0.88f + 0.24f * hash21(float(r), float(i) + 3.0f));
            float fWid = lerpf(0.0048f, 0.0095f, rt);
            Vec3 tint = lerp3({0.84f, 0.26f, 0.08f}, {1.05f, 0.62f, 0.22f}, rt);
            appendFeatherCard(mesh, root, growDir, surfNrm, fLen, fWid, fLen * 0.06f, 1, tint, 0.78f);
        }
    }

    // 2. Full Cylindrical Neck Hackle Cape (wraps cleanly 360 deg in X-Y around vertical S-neck!)
    const int neckRows = 18;
    for (int r = 0; r < neckRows; ++r) {
        float rt = float(r) / float(neckRows - 1); // 0 = occiput/upper nape, 1 = mid-lower hackle cape
        float zC = lerpf(0.476f, 0.398f, rt);
        float yC = lerpf(-0.088f, -0.074f, std::sin(rt * kPi * 0.65f));
        float rX = lerpf(0.0215f, 0.0355f, rt);
        float rY = lerpf(0.0215f, 0.0340f, rt);

        int cnt = int(lerpf(34.0f, 48.0f, rt));
        for (int i = 0; i < cnt; ++i) {
            float ang = (float(i) / float(cnt)) * kTwoPi + float(r) * 0.14f;
            float ca = std::cos(ang); // X
            float sa = std::sin(ang); // Y (-1 anterior throat, +1 posterior nape)
            // Keep upper anterior throat behind wattles uncluttered
            if (rt < 0.30f && sa < -0.58f) continue;

            float j1 = (hash21(float(r) + 17.0f, float(i)) - 0.5f);
            float j2 = (hash21(float(i) * 2.9f, float(r) + 11.0f) - 0.5f);
            Vec3 root = {ca * rX, yC + sa * rY, zC + j1 * 0.003f};
            Vec3 surfNrm = normalize({ca, sa, 0.12f}, {1, 0, 0});
            // Sweeping downward and slightly outward/back like real silky golden-amber rooster hackles!
            Vec3 growDir = normalize({ca * 0.22f + j2 * 0.08f, sa * 0.24f + 0.18f, -0.92f + j1 * 0.06f}, {0, 0.2f, -1});

            float fLen = lerpf(0.022f, 0.056f, rt) * (0.90f + 0.20f * hash21(float(r) + 5.0f, float(i)));
            float fWid = lerpf(0.0085f, 0.0155f, rt);
            Vec3 tint = lerp3({0.98f, 0.52f, 0.16f}, {1.14f, 0.82f, 0.36f}, smoothstep(0.05f, 0.80f, rt));
            appendFeatherCard(mesh, root, growDir, surfNrm, fLen, fWid, fLen * 0.10f, 1, tint, lerpf(0.75f, 0.62f, rt));
        }
    }
}

// ----------------------------------------------------------------------------
// 6. High-Resolution Anatomical Feet, Tarsus, Toes, Spur & Claws
//    With clean region-specific UVs:

} // namespace aethera::r7::worker_e::detail
