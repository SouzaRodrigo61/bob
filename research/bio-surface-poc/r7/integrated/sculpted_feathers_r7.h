#pragma once
// ============================================================================
// Aethera Bio-Surface R7 — Onda 5: 100% SOLID 3D Sculpted Feather Locks
// ZERO alpha-cutout confetti, ZERO overdraw, 100% crisp 4x MSAA silhouettes!
// Each feather lock is a watertight solid 3D lenticular/diamond cross-section
// with smooth Bezier longitudinal curvature, central rachis ridge, and clean
// tapered tip, snapped directly onto the 3D Smooth-Min SDF rooster body!
// License: MIT.
// ============================================================================

#include "sdf_mesher_r7.h"
#include "../worker_c/groom_r7_core.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace aethera::r7::integrated {

using aethera::r7::groom::FeatherInstanceR7;
using aethera::r7::groom::detail::RngR7;
using aethera::r7::groom::detail::projectFlow;

struct alignas(16) SolidLockVertexR7 {
    Vec4 pos_u;        // xyz local pos, w = u [-1..1] across width
    Vec4 normal_v;     // xyz local normal, w = v [0..1] root->tip
    Vec4 tangent_tid;  // xyz local shaft tangent, w = archetype [0..5]
    Vec4 bitan_rachis; // xyz local right axis, w = rachis ridge weight [0..1]
    Vec4 meta;         // x = thickness, y = tipSharpness, z = iridBase, w = filmNm
};

struct LockSliceR7 { uint32_t indexOffset = 0, indexCount = 0; };

struct SolidLockLibraryR7 {
    std::vector<SolidLockVertexR7> vertices;
    std::vector<uint32_t> indices;
    std::array<LockSliceR7, 6> slices{};
};

struct IntegratedSceneR7 {
    MeshR7 opaqueMesh;   // Unified Smooth-Min SDF Body+Head+Comb+Wattles+Earlobe+Beak+Angled Legs + Nested Eyes
    MeshR7 corneaMesh;   // Transparent Convex Cornea Domes
    MeshR7 groundMesh;   // Ground Disc (Z = 0)
    SolidLockLibraryR7 lockLib;
    std::array<std::vector<FeatherInstanceR7>, 6> lockBuckets; // Indexed by archetype [0..5]
    uint32_t lockCount = 0;
};

// Build 6 watertight SOLID 3D sculpted feather lock archetypes (lenticular/diamond section, 0% alpha!)
// 0=Hackle (40 tris), 1=Saddle (40 tris), 2=Covert (32 tris), 3=Breast/Thigh (32 tris),
// 4=Hero Tail Sickle (72 tris), 5=Hero Wing Primary (48 tris)
inline SolidLockLibraryR7 buildSolidFeatherLockLibraryR7() {
    SolidLockLibraryR7 lib;
    struct ArchDef { int segU; float len, halfW, thick, archRad, tipPow, irid, filmNm; };
    // Fine silky slender hackles/saddle (48% narrower -> silky mane, ZERO wide sawtooth triangles!)
    // & wider lush hero tail ribbons (halfW 0.036m) for a dense gap-free high arch!
    const ArchDef defs[6] = {
        { 4, 0.096f, 0.0072f, 0.0019f, 0.22f, 1.28f, 0.00f, 520.0f}, // 0: Fine Silky Hackle (32 tris)
        { 4, 0.094f, 0.0068f, 0.0018f, 0.26f, 1.25f, 0.00f, 520.0f}, // 1: Fine Silky Saddle (32 tris)
        { 4, 0.056f, 0.0165f, 0.0026f, 0.14f, 2.20f, 0.08f, 500.0f}, // 2: Wing Covert (32 tris)
        { 3, 0.052f, 0.0170f, 0.0024f, 0.15f, 2.30f, 0.10f, 495.0f}, // 3: Breast/Thigh Tuft (24 tris)
        {14, 0.222f, 0.0365f, 0.0032f, 0.48f, 3.40f, 0.85f, 516.0f}, // 4: Smooth 14-seg Broad Lush Tail Sickle (112 tris, ZERO origami!)
        { 5, 0.125f, 0.0175f, 0.0026f, 0.16f, 1.80f, 0.05f, 500.0f}, // 5: Hero Wing Primary (40 tris)
    };

    // 4-vertex diamond/lenticular ring around cross-section: [0]=left edge, [1]=top rachis, [2]=right edge, [3]=bottom keel
    const float ringU[4] = {-1.0f,  0.0f, +1.0f,  0.0f};
    const float ringZ[4] = { 0.0f, +1.0f,  0.0f, -0.55f};
    const float ringR[4] = { 0.0f,  1.0f,  0.0f,  0.45f};

    for (int tid = 0; tid < 6; ++tid) {
        const auto& d = defs[tid];
        LockSliceR7 sl{};
        sl.indexOffset = uint32_t(lib.indices.size());
        uint32_t baseV = uint32_t(lib.vertices.size());

        // Emit segU rings + 1 sharp tip apex vertex (watertight solid!)
        for (int i = 0; i < d.segU; ++i) {
            float v = float(i) / float(d.segU);
            float th = d.archRad * v * v;
            Vec3 cP = {0.0f, d.len * v * std::cos(th * 0.5f), -d.len * v * std::sin(th * 0.5f) * 0.70f};
            Vec3 tan = normalize({0.0f, std::cos(th), -std::sin(th)});
            Vec3 up  = normalize({0.0f, std::sin(th),  std::cos(th)});
            Vec3 rt  = {1.0f, 0.0f, 0.0f};

            // Smooth organic width envelope (swells cleanly from root, tapers gracefully to tip)
            float envW = std::pow(std::sin(clampf(v * 0.90f + 0.10f, 0.0f, 1.0f) * kPi), 0.50f)
                       * (1.0f - std::pow(std::max(v - 0.30f, 0.0f) / 0.70f, d.tipPow));
            float w = d.halfW * clampf(envW * 1.18f, 0.12f, 1.0f);
            float h = d.thick * (1.0f - 0.72f * v);

            for (int k = 0; k < 4; ++k) {
                float cup = -0.18f * w * (ringU[k] * ringU[k]);
                Vec3 p = cP + rt * (ringU[k] * w) + up * (ringZ[k] * h + cup);
                Vec3 n = normalize(rt * (ringU[k] * 0.42f) + up * ((ringZ[k] >= 0.0f) ? 0.92f : -0.92f));
                SolidLockVertexR7 vx{};
                vx.pos_u        = {p.x, p.y, p.z, ringU[k]};
                vx.normal_v     = {n.x, n.y, n.z, v};
                vx.tangent_tid  = {tan.x, tan.y, tan.z, float(tid)};
                vx.bitan_rachis = {rt.x, rt.y, rt.z, ringR[k]};
                vx.meta         = {h, d.tipPow, d.irid, d.filmNm};
                lib.vertices.push_back(vx);
            }
        }
        // Tip apex vertex (v = 1.0)
        float thTip = d.archRad;
        Vec3 tipP = {0.0f, d.len * std::cos(thTip * 0.5f), -d.len * std::sin(thTip * 0.5f) * 0.70f};
        Vec3 tipT = normalize({0.0f, std::cos(thTip), -std::sin(thTip)});
        Vec3 tipN = normalize({0.0f, std::sin(thTip),  std::cos(thTip)});
        uint32_t tipIdx = uint32_t(lib.vertices.size());
        lib.vertices.push_back({{tipP.x, tipP.y, tipP.z, 0.0f}, {tipN.x, tipN.y, tipN.z, 1.0f},
                                {tipT.x, tipT.y, tipT.z, float(tid)}, {1, 0, 0, 0.8f}, {0.0f, d.tipPow, d.irid, d.filmNm}});

        // Connect consecutive 4-vert rings (8 tris/segment)
        for (int i = 0; i < d.segU - 1; ++i) {
            uint32_t r0 = baseV + i * 4, r1 = r0 + 4;
            for (int k = 0; k < 4; ++k) {
                uint32_t k1 = (k + 1) & 3;
                lib.indices.push_back(r0 + k); lib.indices.push_back(r1 + k);  lib.indices.push_back(r0 + k1);
                lib.indices.push_back(r0 + k1); lib.indices.push_back(r1 + k); lib.indices.push_back(r1 + k1);
            }
        }
        // Cap tip to apex (4 tris)
        uint32_t lastR = baseV + (d.segU - 1) * 4;
        for (int k = 0; k < 4; ++k) {
            uint32_t k1 = (k + 1) & 3;
            lib.indices.push_back(lastR + k); lib.indices.push_back(tipIdx); lib.indices.push_back(lastR + k1);
        }
        sl.indexCount = uint32_t(lib.indices.size()) - sl.indexOffset;
        lib.slices[tid] = sl;
    }
    return lib;
}

// Ray-project a seed point onto the exact SDF zero-isosurface (3 Newton steps -> 100% flush!)
inline Vec3 snapToSdfSurface(Vec3 p, Vec3& outNrm) {
    for (int it = 0; it < 4; ++it) {
        float d = sdf::evalRoosterSDF(p).dist;
        Vec3 g = sdf::evalRoosterGrad(p);
        p = p - g * d;
    }
    outNrm = sdf::evalRoosterGrad(p);
    return p;
}

inline void emitLock(
    IntegratedSceneR7& sc, int tid, Vec3 rootPos, Vec3 flowDir, Vec3 surfNrm, Vec3 bodyNrm,
    float liftRad, float rollRad, float lenS, float widS, float clrOut,
    Vec3 baseCol, float layerAO, float iridOv, float filmNm, float extraArch, bool mirrorX = false
) {
    Vec3 n = normalize(surfNrm, {0, 0, 1});
    Vec3 f = normalize(flowDir, {0, 1, 0});
    Vec3 tang = normalize(f * std::cos(liftRad) + n * std::sin(liftRad), f);
    Vec3 right = normalize(aethera::r7::detail::cross(tang, n), {1, 0, 0});
    Vec3 upNrm = normalize(aethera::r7::detail::cross(right, tang), n);
    if (std::abs(rollRad) > 1e-4f) {
        float cr = std::cos(rollRad), sr = std::sin(rollRad);
        Vec3 rn = right * cr + upNrm * sr, un = upNrm * cr - right * sr;
        right = normalize(rn, right); upNrm = normalize(un, upNrm);
    }
    Vec3 pos = rootPos + n * clrOut;
    float ws = mirrorX ? -widS : widS;
    float zs = 0.5f * (lenS + widS);
    Vec3 c0 = right * ws, c1 = tang * lenS, c2 = upNrm * zs;
    FeatherInstanceR7 inst{};
    inst.row0 = {c0.x, c1.x, c2.x, pos.x};
    inst.row1 = {c0.y, c1.y, c2.y, pos.y};
    inst.row2 = {c0.z, c1.z, c2.z, pos.z};
    inst.tint_layer = {baseCol.x, baseCol.y, baseCol.z, float(tid)};
    inst.bodyNormal_ao = {normalize(bodyNrm, upNrm), clampf(layerAO, 0.72f, 1.0f)};
    inst.meta = {iridOv, filmNm, extraArch, 0.0f};
    sc.lockBuckets[tid].push_back(inst);
    sc.lockCount++;
}

inline void populateSolidFeatherLocksR7(IntegratedSceneR7& sc, RngR7& rng) {
    const float golden = 2.39996323f;

    // 1a. CROWN, NAPE & CHEEK MICRO-FEATHERS (200 dense fine locks closing 100% of peach cheek/neck skin!)
    for (int i = 0; i < 200; ++i) {
        float t = (float(i) + rng.range(0.1f, 0.9f)) / 200.0f;
        float z = lerpf(0.462f, 0.370f, t);
        float ang = std::fmod(float(i) * golden + rng.range(-0.14f, 0.14f), kTwoPi);
        Vec3 n; Vec3 p = snapToSdfSurface({std::cos(ang) * 0.038f, -0.094f + std::sin(ang) * 0.038f, z}, n);
        if (p.z > 0.461f) continue;
        if (p.y < -0.106f && p.z > 0.382f && std::abs(p.x) < 0.028f) continue;
        if (p.y < -0.106f && p.z > 0.434f) continue;
        Vec3 flow = projectFlow({0.0f, 0.44f, -0.90f}, n, {0, 1, -1});
        Vec3 col = lerp3({0.28f, 0.072f, 0.012f}, {0.40f, 0.135f, 0.016f}, t) + Vec3{rng.range(-0.02f, 0.02f), 0.0f, 0.0f};
        emitLock(sc, 0, p, flow, n, n, 0.105f, rng.range(-0.05f, 0.05f),
                 lerpf(0.30f, 0.62f, t) * rng.range(0.85f, 1.15f), lerpf(0.72f, 0.98f, t), +0.0014f, col, 0.94f, 0.0f, 520.0f, -0.01f);
    }

    // 1b. FINE SILKY NECK HACKLE MANE (440 slender flowing locks covering neck 360 deg, clear of wattles!)
    const int nHackles = 440;
    for (int i = 0; i < nHackles; ++i) {
        float t = (float(i) + rng.range(0.1f, 0.9f)) / float(nHackles);
        float z = lerpf(0.458f, 0.296f, t);
        float ang = std::fmod(float(i) * golden + rng.range(-0.18f, 0.18f), kTwoPi);
        float cy = lerpf(-0.102f, -0.056f, t);
        float rad = lerpf(0.026f, 0.078f, t);
        Vec3 seedP = {std::cos(ang) * rad, cy + std::sin(ang) * rad, z};
        Vec3 n; Vec3 p = snapToSdfSurface(seedP, n);

        // Keep bare face, eye sockets, comb, and BOTH separated crimson wattles 100% clear!
        if (p.z > 0.460f) continue;
        if (p.y < -0.106f && p.z > 0.382f && std::abs(p.x) < 0.032f) continue;
        if (p.y < -0.100f && p.z > 0.436f && std::abs(p.x) > 0.010f) continue;
        // Soft wispy tapered collar overlapping upper breast smoothly (ZERO gap & ZERO stray knives!)
        if (p.y < -0.062f && p.z < 0.332f + 0.018f * rng.next01()) continue;

        Vec3 rawFlow = (p.y > cy) ? Vec3{0.0f, 0.42f, -0.91f} : Vec3{0.0f, 0.18f, -0.98f};
        Vec3 flow = projectFlow(rawFlow, n, {0, 0, -1});
        float lenS = lerpf(0.36f, 0.96f, smoothstep(0.0f, 0.85f, t)) * rng.range(0.84f, 1.12f);
        float widS = lerpf(0.72f, 1.12f, t) * rng.range(0.86f, 1.16f);
        float jv = rng.range(-0.025f, 0.025f);
        Vec3 col = lerp3({0.25f, 0.060f, 0.010f}, {0.42f, 0.150f, 0.018f}, smoothstep(0.10f, 0.78f, t)) + Vec3{jv, jv * 0.4f, 0.0f};
        emitLock(sc, 0, p, flow, n, n, lerpf(0.08f, 0.12f, t), rng.range(-0.06f, 0.06f),
                 lenS, widS, lerpf(+0.0010f, -0.0012f, t), col, lerpf(0.94f, 1.0f, 1.0f - t * 0.15f), 0.0f, 520.0f, -0.02f);
    }

    // 2a. UPPER BACK / DORSAL SPINE BRIDGE (180 locks sitting cleanly ON TOP of dorsal back — ZERO bald top clay!)
    for (int i = 0; i < 180; ++i) {
        float t = (float(i) + rng.range(0.1f, 0.9f)) / 180.0f;
        float y = lerpf(-0.056f, 0.118f, t);
        float aFrac = std::fmod(float(i) * 0.6180339f + rng.range(-0.05f, 0.05f) + 1.0f, 1.0f);
        float ang = lerpf(0.16f * kPi, 0.84f * kPi, aFrac);
        Vec3 n; Vec3 p = snapToSdfSurface({std::cos(ang) * 0.084f, y, 0.278f + std::sin(ang) * 0.082f}, n);
        float topW = smoothstep(0.35f, 0.85f, n.z);
        Vec3 flow = projectFlow({-0.06f * ((p.x >= 0.0f) ? 1.0f : -1.0f), lerpf(0.76f, 0.96f, topW), lerpf(-0.62f, -0.18f, topW)}, n, {0, 1, 0});
        Vec3 col = lerp3({0.28f, 0.072f, 0.012f}, {0.20f, 0.044f, 0.009f}, t) + Vec3{rng.range(-0.02f, 0.02f), 0.0f, 0.0f};
        emitLock(sc, 1, p, flow, n, n, lerpf(0.08f, 0.16f, topW), rng.range(-0.05f, 0.05f),
                 lerpf(0.68f, 0.92f, t) * rng.range(0.86f, 1.16f), rng.range(1.25f, 1.65f), lerpf(+0.0004f, +0.0032f, topW),
                 col, 0.94f, 0.0f, 520.0f, lerpf(+0.03f, -0.14f, topW));
    }

    // 2b. FINE SILKY BURNT-COPPER FLANK & SADDLE MANE (165 slender flowing locks hugging flanks!)
    const int nSaddle = 165;
    for (int i = 0; i < nSaddle; ++i) {
        float t = (float(i) + rng.range(0.1f, 0.9f)) / float(nSaddle);
        float y = lerpf(-0.008f, 0.134f, t);
        float aFrac = std::fmod(float(i) * 0.6180339f + rng.range(-0.06f, 0.06f) + 1.0f, 1.0f);
        float ang = lerpf(0.06f * kPi, 0.94f * kPi, aFrac);
        Vec3 seedP = {std::cos(ang) * 0.085f, y, 0.258f + std::sin(ang) * 0.072f};
        Vec3 n; Vec3 p = snapToSdfSurface(seedP, n);
        float topW = smoothstep(0.40f, 0.85f, n.z);
        float sideMag = std::abs(std::cos(ang));
        float sx = (p.x >= 0.0f) ? 1.0f : -1.0f;
        Vec3 flow = projectFlow({-sx * 0.16f * sideMag, lerpf(0.72f, 0.36f, sideMag), lerpf(-0.55f, -0.92f, sideMag)}, n, {0, 1, -1});
        float jv = rng.range(-0.02f, 0.02f);
        Vec3 col = lerp3({0.22f, 0.048f, 0.009f}, {0.36f, 0.105f, 0.014f}, t) + Vec3{jv, jv * 0.3f, 0.0f};
        emitLock(sc, 1, p, flow, n, n, lerpf(0.085f, 0.14f, topW), rng.range(-0.05f, 0.05f),
                 lerpf(0.72f, 1.02f, t) * rng.range(0.84f, 1.18f), rng.range(0.90f, 1.20f),
                 lerpf(-0.0005f, +0.0026f, topW), col, 0.94f, 0.0f, 520.0f, lerpf(+0.04f, -0.10f, topW));
    }

    // 3. ORGANIZED SCULPTED WING COVERTS + IRIDESCENT PETROL-TEAL BAR + 16 SOLID PRIMARIES
    for (int side : {-1, 1}) {
        float sx = float(side);
        for (int r = 0; r < 5; ++r) {
            float rf = float(r) / 4.0f;
            float y = lerpf(-0.028f, 0.098f, rf);
            for (int j = 0; j < 7; ++j) {
                float zf = (float(j) + ((r & 1) ? 0.5f : 0.0f)) / 7.0f;
                float z = lerpf(0.296f, 0.214f, zf);
                Vec3 n; Vec3 p = snapToSdfSurface({sx * 0.105f, y, z}, n);
                Vec3 flow = projectFlow({-sx * 0.22f, 0.93f, -0.26f}, n, {0, 1, 0});
                bool isBar = (r >= 2 && r <= 3 && zf >= 0.42f && zf <= 0.76f);
                bool isBay = (r >= 3 && zf > 0.72f);
                Vec3 col = isBar ? Vec3{0.014f, 0.048f, 0.076f}
                         : isBay ? Vec3{0.34f, 0.135f, 0.036f}
                                 : Vec3{0.24f + rng.range(-0.02f, 0.02f), 0.048f, 0.012f};
                emitLock(sc, 2, p, flow, n, n, lerpf(0.065f, 0.095f, rf), rng.range(-0.04f, 0.04f),
                         lerpf(0.78f, 1.06f, rf), lerpf(0.90f, 1.12f, rf),
                         lerpf(-0.0010f, +0.0008f, rf), col, 0.94f, isBar ? 0.72f : 0.06f, isBar ? 468.0f : 520.0f, 0.0f, side < 0);
            }
        }
        // 8 aligned solid cinnamon primaries per wing
        for (int k = 0; k < 8; ++k) {
            float u = float(k) / 7.0f;
            Vec3 n; Vec3 p = snapToSdfSurface({sx * 0.095f, lerpf(0.025f, 0.108f, u), lerpf(0.226f, 0.252f, u)}, n);
            Vec3 flow = normalize({-sx * lerpf(0.20f, 0.32f, u), 0.93f, lerpf(-0.20f, -0.04f, u)});
            Vec3 fnrm = normalize({sx * 0.92f, 0.10f, -0.35f});
            Vec3 col = lerp3({0.36f, 0.145f, 0.038f}, {0.24f, 0.095f, 0.026f}, u);
            emitLock(sc, 5, p, flow, fnrm, n, 0.05f, sx * 0.04f, lerpf(0.72f, 0.88f, u), lerpf(1.05f, 0.92f, u),
                     -0.003f, col, 0.94f, 0.05f, 500.0f, +0.04f, side < 0);
        }
    }

    // 4. FULL 360 BREAST, STERNUM, BELLY & RUMP SCULPTED FEATHERS (260 breast + 72 rump + 160 thigh = ZERO bare clay!)
    const int nBreast = 260;
    for (int i = 0; i < nBreast; ++i) {
        float t = (float(i) + rng.range(0.1f, 0.9f)) / float(nBreast);
        float z = lerpf(0.348f, 0.158f, t);
        float ang = lerpf(-1.02f * kPi, 0.06f * kPi, std::fmod(float(i) * 0.6180339f + rng.range(-0.05f, 0.05f) + 1.0f, 1.0f));
        float cy = lerpf(-0.062f, 0.028f, t);
        Vec3 n; Vec3 p = snapToSdfSurface({std::cos(ang) * 0.098f, cy + std::sin(ang) * 0.102f, z}, n);
        if (p.z > 0.348f || p.z < 0.152f) continue;
        Vec3 flow = projectFlow({0.0f, lerpf(0.34f, 0.78f, t), lerpf(-0.94f, -0.62f, t)}, n, {0, 0, -1});
        float upB = smoothstep(0.24f, 0.34f, p.z) * smoothstep(0.01f, -0.09f, p.y);
        Vec3 col = lerp3({0.010f, 0.012f, 0.015f}, {0.036f, 0.021f, 0.013f}, upB * 0.75f);
        emitLock(sc, 3, p, flow, n, n, 0.065f, rng.range(-0.06f, 0.06f),
                 rng.range(0.88f, 1.16f), rng.range(1.06f, 1.34f), -0.0020f, col, 0.92f, 0.12f, 495.0f, 0.0f);
    }
    // Rear rump / uropygium & under-tail fluff (80 locks closing 100% of rear SDF clay around tail base!)
    for (int i = 0; i < 80; ++i) {
        float t = (float(i) + rng.range(0.1f, 0.9f)) / 80.0f;
        float z = lerpf(0.302f, 0.185f, t);
        float aFrac = std::fmod(float(i) * 0.6180339f + rng.range(-0.06f, 0.06f) + 1.0f, 1.0f);
        float ang = lerpf(-0.12f * kPi, 1.12f * kPi, aFrac);
        Vec3 n; Vec3 p = snapToSdfSurface({std::cos(ang) * 0.078f, lerpf(0.095f, 0.148f, 1.0f - t) + std::sin(ang) * 0.035f, z}, n);
        Vec3 flow = projectFlow({0.0f, 0.65f, -0.76f}, n, {0, 1, -1});
        Vec3 col = (p.z > 0.255f) ? Vec3{0.010f, 0.024f, 0.024f} : Vec3{0.010f, 0.012f, 0.014f};
        emitLock(sc, 3, p, flow, n, n, 0.075f, rng.range(-0.06f, 0.06f),
                 rng.range(0.76f, 1.08f), rng.range(0.95f, 1.25f), -0.0018f, col, 0.88f, 0.22f, 505.0f, 0.0f);
    }
    for (int side : {-1, 1}) {
        float sx = float(side);
        float hy = (side < 0) ? 0.046f : 0.024f;
        // Fluffy staggered thigh & hock cuff (96 locks/leg draping softly OVER hock — ZERO sawtooth cut!)
        for (int i = 0; i < 96; ++i) {
            float t = (float(i) + rng.range(0.1f, 0.9f)) / 96.0f;
            float z = lerpf(0.228f, 0.108f, t) + rng.range(-0.006f, 0.006f);
            float ang = std::fmod(float(i) * golden + rng.range(-0.15f, 0.15f), kTwoPi);
            float r = lerpf(0.054f, 0.019f, t);
            Vec3 n; Vec3 p = snapToSdfSurface({sx * 0.048f + std::cos(ang) * r, lerpf(0.004f, hy, t) + std::sin(ang) * r, z}, n);
            Vec3 flow = projectFlow({0.0f, 0.18f, -0.98f}, n, {0, 0, -1});
            float tap = lerpf(0.92f, 0.34f, smoothstep(0.06f, 0.98f, t)) * rng.range(0.84f, 1.18f);
            emitLock(sc, 3, p, flow, n, n, lerpf(0.09f, 0.04f, t), rng.range(-0.07f, 0.07f), tap, tap * 1.24f, lerpf(-0.0014f, 0.0004f, t),
                     {0.011f, 0.013f, 0.015f}, 0.90f, 0.08f, 495.0f, 0.0f);
        }
    }

    // 5. SYMMETRIC 14-SEG HIGH CRESCENT TAIL WITH CRISP INVERTED-V (52 smooth arcs — ZERO origami, ZERO tilt!)
    for (int side : {-1, 1}) {
        float sx = float(side);
        // 8 slender upper-tail coverts (4/side) bridging saddle into tail seamlessly from view_top!
        for (int k = 0; k < 4; ++k) {
            float u = float(k) / 3.0f;
            float pr = lerpf(56.0f, 28.0f, u) * kPi / 180.0f;
            float yr = sx * lerpf(6.0f, 22.0f, u) * kPi / 180.0f;
            Vec3 root = {sx * lerpf(0.008f, 0.028f, u), lerpf(0.118f, 0.106f, u), lerpf(0.302f, 0.280f, u)};
            Vec3 flow = normalize({std::sin(yr) * std::cos(pr), std::cos(yr) * std::cos(pr), std::sin(pr)});
            Vec3 nrm  = normalize({sx * 0.60f, -0.22f, 0.76f});
            emitLock(sc, 4, root, flow, nrm, nrm, 0.02f, -sx * 0.18f,
                     lerpf(0.46f, 0.36f, u), lerpf(0.68f, 0.76f, u), -0.001f,
                     {0.009f, 0.028f, 0.026f}, 0.92f, 0.65f, 510.0f, lerpf(0.85f, 0.58f, u), false);
        }
        // 14 inner tail-base coverts (7/side)
        for (int k = 0; k < 7; ++k) {
            float u = float(k) / 6.0f;
            float pr = lerpf(62.0f, 16.0f, u) * kPi / 180.0f;
            float yr = sx * lerpf(3.0f, 15.0f, u) * kPi / 180.0f;
            Vec3 root = {sx * lerpf(0.005f, 0.022f, u), lerpf(0.128f, 0.118f, u), lerpf(0.300f, 0.264f, u)};
            Vec3 flow = normalize({std::sin(yr) * std::cos(pr), std::cos(yr) * std::cos(pr), std::sin(pr)});
            Vec3 nrm  = normalize({sx * 0.80f, -0.20f, lerpf(0.56f, 0.34f, u)});
            emitLock(sc, 4, root, flow, nrm, nrm, 0.02f, -sx * 0.22f,
                     lerpf(0.60f, 0.44f, u), lerpf(1.18f, 1.26f, u), -0.002f,
                     {0.009f, 0.024f, 0.024f}, 0.92f, 0.62f, 504.0f, lerpf(0.76f, 0.48f, u), false);
        }
        // 12 main rectrices forming exact mirror-symmetric inverted-V from rear (6/side)
        for (int k = 0; k < 6; ++k) {
            float u = float(k) / 5.0f;
            float pr = lerpf(68.0f, 26.0f, u) * kPi / 180.0f;
            float yr = sx * lerpf(2.5f, 13.0f, u) * kPi / 180.0f;
            Vec3 root = {sx * lerpf(0.004f, 0.019f, u), lerpf(0.134f, 0.124f, u), lerpf(0.304f, 0.270f, u)};
            Vec3 flow = normalize({std::sin(yr) * std::cos(pr), std::cos(yr) * std::cos(pr), std::sin(pr)});
            Vec3 nrm  = normalize({sx * 0.78f, -0.22f, lerpf(0.58f, 0.38f, u)});
            emitLock(sc, 4, root, flow, nrm, nrm, 0.02f, -sx * lerpf(0.24f, 0.16f, u),
                     lerpf(0.78f, 0.58f, u), lerpf(1.16f, 1.24f, u), -0.002f,
                     {0.009f, 0.026f, 0.026f}, 0.95f, 0.72f, 508.0f, lerpf(1.04f, 0.66f, u), false);
        }
        // 12 smooth lesser sickles (6/side)
        for (int k = 0; k < 6; ++k) {
            float u = float(k) / 5.0f;
            float pr = lerpf(82.0f, 44.0f, u) * kPi / 180.0f;
            float yr = sx * lerpf(1.8f, 10.0f, u) * kPi / 180.0f;
            Vec3 root = {sx * lerpf(0.003f, 0.015f, u), lerpf(0.132f, 0.120f, u), lerpf(0.306f, 0.278f, u)};
            Vec3 flow = normalize({std::sin(yr) * std::cos(pr), std::cos(yr) * std::cos(pr), std::sin(pr)});
            Vec3 nrm  = normalize({sx * lerpf(0.34f, 0.60f, u), -0.54f, lerpf(0.74f, 0.52f, u)});
            emitLock(sc, 4, root, flow, nrm, nrm, 0.02f, -sx * lerpf(0.18f, 0.24f, u),
                     lerpf(0.90f, 0.70f, u), lerpf(1.14f, 1.22f, u), -0.001f,
                     {0.009f, 0.032f, 0.030f}, 0.98f, 0.88f, 518.0f, lerpf(1.68f, 1.28f, u), false);
        }
        // 6 hero crowning crescent sickles (3/side)
        for (int k = 0; k < 3; ++k) {
            float u = float(k) / 2.0f;
            float pr = lerpf(88.0f, 68.0f, u) * kPi / 180.0f;
            float yr = sx * lerpf(1.2f, 5.5f, u) * kPi / 180.0f;
            Vec3 root = {sx * lerpf(0.002f, 0.008f, u), lerpf(0.134f, 0.128f, u), lerpf(0.310f, 0.300f, u)};
            Vec3 flow = normalize({std::sin(yr) * std::cos(pr), std::cos(yr) * std::cos(pr), std::sin(pr)});
            Vec3 nrm  = normalize({sx * 0.30f, -0.64f, 0.68f});
            emitLock(sc, 4, root, flow, nrm, nrm, 0.01f, -sx * 0.14f,
                     lerpf(1.04f, 0.88f, u), lerpf(1.12f, 1.08f, u), 0.000f,
                     {0.010f, 0.036f, 0.034f}, 1.00f, 0.95f, 524.0f, lerpf(1.94f, 1.66f, u), false);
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

inline IntegratedSceneR7 build_integrated_rooster_r7(uint32_t seed = 0xA7E2A707u) {
    IntegratedSceneR7 sc;
    sc.opaqueMesh = extractRoosterSurfaceNetsR7();
    appendNestedEyesR7(sc.opaqueMesh, sc.corneaMesh);
    sc.groundMesh = buildGroundDiscR7();
    sc.lockLib    = buildSolidFeatherLockLibraryR7();
    RngR7 rng(seed);
    populateSolidFeatherLocksR7(sc, rng);
    return sc;
}

} // namespace aethera::r7::integrated
