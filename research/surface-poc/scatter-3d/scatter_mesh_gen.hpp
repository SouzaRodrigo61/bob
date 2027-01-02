// Plumb Layer 4 — Procedural 3D Botanical Clutter Mesh Generator (100% MIT, 0 PNGs)
// Generates genuine multi-triangle 3D meshes: smooth-lobed oak leaves, ovate beech leaves,
// curved forked twigs with bark knots, and cleavage-plane fractured pebbles.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <simd/simd.h>
#include <vector>

struct ScatterVertGPU {
    simd::float4 pos_u;   // xyz = local pos (m), w = u [0..1]
    simd::float4 nrm_v;   // xyz = local normal,  w = v [-1..1] or angle
    simd::float4 aux;     // x = kind (0=oak,1=beech,2=twig,3=pebble), y = self_ao, z = curl_w, w = detail
};

struct ScatterInstanceGPU {
    simd::float4 pos_yaw;     // x,z = world pos (m), y = sink_m (negative = embed), w = yaw (rad)
    simd::float4 scale_curl;  // x = scale_m, y = curl, z = fold, w = twist
    simd::float4 tilt_seed;   // x = pitch, y = roll, z = hue_seed [0..1], w = dryness [0..1]
    simd::float4 extra;       // x = kind, y = variant_seed, z = bend_amp, w = height_lift (stacking)
};

struct MeshSlice {
    uint32_t indexStart;
    uint32_t indexCount;
    int32_t  baseVertex;
};

struct ScatterMeshLib {
    std::vector<ScatterVertGPU> verts;
    std::vector<uint32_t> indices;
    MeshSlice slices[4]; // 0=oak leaf, 1=beech leaf, 2=curved forked twig, 3=fractured pebble
};

namespace scatter_gen {

static constexpr float kPi  = 3.14159265358979323846f;
static constexpr float kTau = 6.28318530717958647692f;

static inline uint32_t pcg32(uint32_t v) noexcept {
    uint32_t s = v * 747796405u + 2891336453u;
    uint32_t w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

static inline float rand01(uint32_t& st) noexcept {
    st = pcg32(st);
    return static_cast<float>(st & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

static void recompute_normals(std::vector<ScatterVertGPU>& vs, const std::vector<uint32_t>& idx,
                              uint32_t vStart, uint32_t vEnd, uint32_t iStart, uint32_t iEnd) {
    std::vector<simd::float3> acc(vEnd - vStart, simd::make_float3(0.0f, 0.0f, 0.0f));
    for (uint32_t i = iStart; i + 2u < iEnd; i += 3u) {
        uint32_t a = idx[i] - vStart, b = idx[i + 1u] - vStart, c = idx[i + 2u] - vStart;
        simd::float3 pa = vs[vStart + a].pos_u.xyz;
        simd::float3 pb = vs[vStart + b].pos_u.xyz;
        simd::float3 pc = vs[vStart + c].pos_u.xyz;
        simd::float3 fn = simd::cross(pb - pa, pc - pa);
        acc[a] += fn; acc[b] += fn; acc[c] += fn;
    }
    for (uint32_t v = vStart; v < vEnd; ++v) {
        simd::float3 n = acc[v - vStart];
        float l = simd::length(n);
        vs[v].nrm_v.xyz = (l > 1e-7f) ? (n / l) : simd::make_float3(0.0f, 1.0f, 0.0f);
    }
}

static MeshSlice build_leaf_mesh(std::vector<ScatterVertGPU>& vs, std::vector<uint32_t>& idx, bool isOak) {
    const uint32_t segU = isOak ? 12u : 8u;
    const uint32_t segV = isOak ? 5u : 4u;
    const uint32_t cols = segV + 1u;
    const uint32_t vStart = static_cast<uint32_t>(vs.size());
    const uint32_t iStart = static_cast<uint32_t>(idx.size());

    for (uint32_t iu = 0u; iu <= segU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(segU);
        float halfW = 0.010f;
        if (u > 0.10f) {
            const float t = (u - 0.10f) / 0.90f;
            if (isOak) {
                // Graceful rounded oak silhouette (smooth organic lobes, zero origami zigzags)
                const float env = std::pow(std::sin(kPi * t), 0.78f) * (0.55f + 0.48f * std::pow(t, 0.50f));
                const float lobes = 1.0f + 0.16f * std::sin(t * 2.5f * kTau - 0.6f);
                halfW = std::max(0.008f, 0.34f * env * lobes);
            } else {
                // Smooth botanical beech/birch ovate leaf tapering cleanly to tip
                const float env = std::pow(std::sin(kPi * t), 0.86f) * (0.94f + 0.18f * (1.0f - t));
                halfW = std::max(0.007f, 0.32f * env);
            }
        }
        const float x = (u - 0.45f) * 1.0f;
        for (uint32_t iv = 0u; iv <= segV; ++iv) {
            const float v = (static_cast<float>(iv) / static_cast<float>(segV)) * 2.0f - 1.0f;
            const float av = std::fabs(v);
            const float z = v * halfW;
            const float midribY = 0.014f * std::pow(av, 1.5f) * (u > 0.10f ? 1.0f : 0.12f);
            const float pleat = (u > 0.12f) ? (0.003f * av * std::sin(u * 18.0f - av * 4.0f)) : 0.0f;
            const float y = midribY + pleat;
            const float curlW = std::clamp((u > 0.10f ? (0.25f + 0.75f * av) : 0.05f) * (0.4f + 0.6f * u), 0.0f, 1.0f);
            const float ao = 0.74f + 0.26f * av;
            vs.push_back({
                simd::make_float4(x, y, z, u),
                simd::make_float4(0.0f, 1.0f, 0.0f, v),
                simd::make_float4(isOak ? 0.0f : 1.0f, ao, curlW, 0.0f)
            });
        }
    }
    for (uint32_t iu = 0u; iu < segU; ++iu) {
        for (uint32_t iv = 0u; iv < segV; ++iv) {
            uint32_t a = vStart + iu * cols + iv, b = a + 1u, c = a + cols, d = c + 1u;
            idx.push_back(a); idx.push_back(c); idx.push_back(b);
            idx.push_back(b); idx.push_back(c); idx.push_back(d);
        }
    }
    recompute_normals(vs, idx, vStart, static_cast<uint32_t>(vs.size()), iStart, static_cast<uint32_t>(idx.size()));
    return {iStart, static_cast<uint32_t>(idx.size()) - iStart, 0};
}

static void add_curved_tube(std::vector<ScatterVertGPU>& vs, std::vector<uint32_t>& idx,
                            const std::vector<simd::float3>& pts, const std::vector<float>& rads,
                            uint32_t sides, float uBase, float uSpan) {
    const uint32_t rings = static_cast<uint32_t>(pts.size());
    const uint32_t base = static_cast<uint32_t>(vs.size());
    for (uint32_t r = 0u; r < rings; ++r) {
        const float t = static_cast<float>(r) / static_cast<float>(rings - 1u);
        simd::float3 tang = (r == 0u) ? (pts[1] - pts[0])
                          : (r + 1u == rings) ? (pts[r] - pts[r - 1u])
                          : (pts[r + 1u] - pts[r - 1u]);
        tang = simd::normalize(tang + simd::make_float3(1e-6f, 0.0f, 0.0f));
        simd::float3 upRef = (std::fabs(tang.y) < 0.9f) ? simd::make_float3(0.0f, 1.0f, 0.0f) : simd::make_float3(1.0f, 0.0f, 0.0f);
        simd::float3 axU = simd::normalize(simd::cross(upRef, tang));
        simd::float3 axV = simd::normalize(simd::cross(tang, axU));
        for (uint32_t s = 0u; s < sides; ++s) {
            const float ang = (static_cast<float>(s) / static_cast<float>(sides)) * kTau;
            const float knot = 1.0f + 0.16f * std::sin(t * 17.0f + ang * 2.0f) * std::sin(t * kPi);
            simd::float3 nrm = axU * std::cos(ang) + axV * std::sin(ang);
            simd::float3 p = pts[r] + nrm * (rads[r] * knot);
            const float ao = 0.52f + 0.48f * std::clamp(nrm.y * 0.5f + 0.5f, 0.0f, 1.0f);
            vs.push_back({
                simd::make_float4(p.x, p.y, p.z, uBase + t * uSpan),
                simd::make_float4(nrm.x, nrm.y, nrm.z, ang / kTau),
                simd::make_float4(2.0f, ao, t, knot - 1.0f)
            });
        }
    }
    for (uint32_t r = 0u; r + 1u < rings; ++r) {
        for (uint32_t s = 0u; s < sides; ++s) {
            uint32_t sn = (s + 1u) % sides;
            uint32_t a = base + r * sides + s, b = base + r * sides + sn;
            uint32_t c = base + (r + 1u) * sides + s, d = base + (r + 1u) * sides + sn;
            idx.push_back(a); idx.push_back(b); idx.push_back(c);
            idx.push_back(b); idx.push_back(d); idx.push_back(c);
        }
    }
}

static MeshSlice build_twig_mesh(std::vector<ScatterVertGPU>& vs, std::vector<uint32_t>& idx) {
    const uint32_t iStart = static_cast<uint32_t>(idx.size());
    std::vector<simd::float3> pts;
    std::vector<float> rads;
    const uint32_t rings = 10u;
    for (uint32_t r = 0u; r < rings; ++r) {
        const float t = static_cast<float>(r) / static_cast<float>(rings - 1u);
        const float x = (t - 0.5f) * 1.0f;
        const float z = 0.09f * std::sin(t * kPi * 1.35f + 0.3f) + 0.035f * std::cos(t * kPi * 2.4f);
        const float y = 0.014f + 0.016f * std::sin(t * kPi) + 0.004f * std::sin(t * kPi * 3.0f);
        pts.push_back(simd::make_float3(x, y, z));
        rads.push_back(0.016f * (1.0f - 0.58f * t));
    }
    add_curved_tube(vs, idx, pts, rads, 5u, 0.0f, 1.0f);
    const simd::float3 forkRoot = pts[6];
    std::vector<simd::float3> fPts;
    std::vector<float> fRads;
    for (uint32_t r = 0u; r < 5u; ++r) {
        const float t = static_cast<float>(r) / 4.0f;
        fPts.push_back(forkRoot + simd::make_float3(0.22f * t, 0.022f * t + 0.006f * std::sin(t * kPi), 0.15f * t + 0.018f * std::sin(t * 4.0f)));
        fRads.push_back(0.010f * (1.0f - 0.60f * t));
    }
    add_curved_tube(vs, idx, fPts, fRads, 4u, 0.55f, 0.45f);
    return {iStart, static_cast<uint32_t>(idx.size()) - iStart, 0};
}

static MeshSlice build_pebble_mesh(std::vector<ScatterVertGPU>& vs, std::vector<uint32_t>& idx) {
    const uint32_t vStart = static_cast<uint32_t>(vs.size());
    const uint32_t iStart = static_cast<uint32_t>(idx.size());
    const uint32_t stacks = 7u, slices = 10u;
    struct Plane { simd::float3 n; float d; };
    const std::array<Plane, 6> cuts = {{
        {simd::normalize(simd::make_float3( 0.85f,  0.42f,  0.30f)), 0.70f},
        {simd::normalize(simd::make_float3(-0.78f,  0.50f,  0.38f)), 0.66f},
        {simd::normalize(simd::make_float3( 0.25f,  0.75f, -0.61f)), 0.60f},
        {simd::normalize(simd::make_float3(-0.40f,  0.35f, -0.84f)), 0.72f},
        {simd::normalize(simd::make_float3( 0.15f, -0.95f,  0.25f)), 0.46f},
        {simd::normalize(simd::make_float3(-0.62f, -0.30f,  0.72f)), 0.74f},
    }};
    float minY = 1e9f;
    for (uint32_t st = 0u; st <= stacks; ++st) {
        const float v = static_cast<float>(st) / static_cast<float>(stacks);
        const float phi = v * kPi;
        for (uint32_t sl = 0u; sl <= slices; ++sl) {
            const float u = static_cast<float>(sl) / static_cast<float>(slices);
            const float th = u * kTau;
            simd::float3 dir = simd::make_float3(std::sin(phi) * std::cos(th), std::cos(phi), std::sin(phi) * std::sin(th));
            simd::float3 p = simd::make_float3(dir.x * 1.18f, dir.y * 0.48f, dir.z * 0.90f);
            for (const auto& pl : cuts) {
                float proj = simd::dot(p, pl.n);
                if (proj > pl.d) p -= pl.n * ((proj - pl.d) * 0.90f);
            }
            p += dir * (0.04f * std::sin(dir.x * 7.3f + dir.z * 5.1f) * std::cos(dir.y * 6.4f));
            minY = std::min(minY, p.y);
            vs.push_back({
                simd::make_float4(p.x, p.y, p.z, u),
                simd::make_float4(dir.x, dir.y, dir.z, v),
                simd::make_float4(3.0f, 0.62f + 0.38f * std::clamp(dir.y * 0.5f + 0.5f, 0.0f, 1.0f), 0.0f, 0.0f)
            });
        }
    }
    const uint32_t vEnd = static_cast<uint32_t>(vs.size());
    for (uint32_t v = vStart; v < vEnd; ++v) vs[v].pos_u.y -= minY;
    const uint32_t cols = slices + 1u;
    for (uint32_t st = 0u; st < stacks; ++st) {
        for (uint32_t sl = 0u; sl < slices; ++sl) {
            uint32_t a = vStart + st * cols + sl, b = a + 1u, c = a + cols, d = c + 1u;
            idx.push_back(a); idx.push_back(b); idx.push_back(c);
            idx.push_back(b); idx.push_back(d); idx.push_back(c);
        }
    }
    recompute_normals(vs, idx, vStart, vEnd, iStart, static_cast<uint32_t>(idx.size()));
    return {iStart, static_cast<uint32_t>(idx.size()) - iStart, 0};
}

static inline ScatterMeshLib build_all_meshes() {
    ScatterMeshLib lib;
    lib.slices[0] = build_leaf_mesh(lib.verts, lib.indices, true);
    lib.slices[1] = build_leaf_mesh(lib.verts, lib.indices, false);
    lib.slices[2] = build_twig_mesh(lib.verts, lib.indices);
    lib.slices[3] = build_pebble_mesh(lib.verts, lib.indices);
    return lib;
}

} // namespace scatter_gen
