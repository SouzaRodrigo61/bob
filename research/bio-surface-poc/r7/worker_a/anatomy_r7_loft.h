#pragma once
// ============================================================================
// Aethera Bio-Surface R7 — Gate G1: High-Quality Anatomical Reconstruction
// Black-Breasted Red Rooster (Gallus gallus domesticus, adult male ~0.58m)
//
// Features:
//   - Zero external dependencies (C++23 standard library only)
//   - Metal & D3D12 compatible 16-byte aligned GPU vertex layout (80 bytes)
//   - Coordinate convention: Z-up, -Y anterior (beak/head), +Y posterior (tail),
//     +X left / -X right (right-handed; viewing from -X places head on right,
//     matching ref_rooster_adult.jpg). Ground contact plane: Z = 0.0.
//   - build_rooster_bare_anatomy_r7(): sculpted bare anatomy (tapered skull,
//     true avian S-neck, carinate pectoral keel, sloped dorsum, firm uropygium,
//     Z-folded wings hugging flank, tapered tibiotarsus -> sculpted hock joint,
//     antero-posteriorly oval tarsometatarsus with posterior flexor ridge,
//     posteromedial spurs, 4 articulated phalangeal toes with Z=0 plantar pads
//     and non-crossing curved claws).
//   - build_plumage_envelope(): Target Plumage Silhouette Envelope representing
//     the external feathered volume (hackle cape, full breast, dorsal saddle,
//     fluffy abdomen/thighs, feathered wing contour, arched tail silhouette).
//
// License: MIT
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace aethera::r7 {

inline constexpr float kPi    = 3.14159265358979323846f;
inline constexpr float kTwoPi = 6.28318530717958647692f;

struct Vec3 {
    float x = 0.0f, y = 0.0f, z = 0.0f;
    constexpr Vec3() = default;
    constexpr Vec3(float v) : x(v), y(v), z(v) {}
    constexpr Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    constexpr Vec3 operator+(Vec3 b) const { return {x + b.x, y + b.y, z + b.z}; }
    constexpr Vec3 operator-(Vec3 b) const { return {x - b.x, y - b.y, z - b.z}; }
    constexpr Vec3 operator-() const { return {-x, -y, -z}; }
    constexpr Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    constexpr Vec3 operator*(Vec3 b) const { return {x * b.x, y * b.y, z * b.z}; }
    Vec3& operator+=(Vec3 b) { x += b.x; y += b.y; z += b.z; return *this; }
};

inline constexpr Vec3 operator*(float s, Vec3 v) { return {v.x * s, v.y * s, v.z * s}; }

struct alignas(16) Vec4 {
    float x = 0.0f, y = 0.0f, z = 0.0f, w = 0.0f;
    constexpr Vec4() = default;
    constexpr Vec4(float x_, float y_, float z_, float w_) : x(x_), y(y_), z(z_), w(w_) {}
    constexpr Vec4(Vec3 v, float w_) : x(v.x), y(v.y), z(v.z), w(w_) {}
    constexpr Vec3 xyz() const { return {x, y, z}; }
};

// Binary-compatible with Metal/D3D12 structured vertex buffers and ArenaVertex (80 bytes, 16-byte aligned)
struct alignas(16) VertexR7 {
    Vec4 pos_u;        // xyz position (meters), w = u
    Vec4 normal_v;     // xyz smooth unit normal, w = v
    Vec4 tangent_mat;  // xyz tangent, w = materialId (0=dermal, 1=comb/wattle, 2=beak/claw/spur, 3=tarsus/toe, 4=eye, 5=envelope)
    Vec4 color_extra;  // rgb clay/base tint, w = extra param
    Vec4 meta;         // x = curvature/param, y = AO hint, z = anatomical part/tract id, w = reserved
};
static_assert(sizeof(VertexR7) == 80 && alignof(VertexR7) == 16);

struct MeshR7 {
    std::vector<VertexR7> vertices;
    std::vector<uint32_t> indices;
};

namespace detail {

inline float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float lengthSq(Vec3 v) { return dot(v, v); }
inline float length(Vec3 v) { return std::sqrt(lengthSq(v)); }
inline Vec3 normalize(Vec3 v, Vec3 fb = {0.0f, 0.0f, 1.0f}) {
    float l2 = lengthSq(v);
    return (l2 > 1e-12f) ? (v * (1.0f / std::sqrt(l2))) : fb;
}
inline float clampf(float v, float lo, float hi) { return std::max(lo, std::min(hi, v)); }
inline float lerpf(float a, float b, float t) { return a + (b - a) * t; }
inline Vec3 lerp3(Vec3 a, Vec3 b, float t) { return a + (b - a) * t; }
inline float smoothstep(float e0, float e1, float x) {
    float denom = e1 - e0;
    if (std::abs(denom) < 1e-6f) return (x >= e0) ? 1.0f : 0.0f;
    float t = clampf((x - e0) / denom, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Catmull-Rom interpolation (uniform, centripetal-like damping on overshoot)
inline float catmullRom(float p0, float p1, float p2, float p3, float t) {
    float t2 = t * t;
    float t3 = t2 * t;
    return 0.5f * ((2.0f * p1)
                 + (-p0 + p2) * t
                 + (2.0f * p0 - 5.0f * p1 + 4.0f * p2 - p3) * t2
                 + (-p0 + 3.0f * p1 - 3.0f * p2 + p3) * t3);
}

inline Vec3 catmullRom3(Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3, float t) {
    return {
        catmullRom(p0.x, p1.x, p2.x, p3.x, t),
        catmullRom(p0.y, p1.y, p2.y, p3.y, t),
        catmullRom(p0.z, p1.z, p2.z, p3.z, t),
    };
}

struct LoftNode {
    Vec3  pos;
    float rx          = 0.02f; // lateral half-width (along frame right)
    float rzTop       = 0.02f; // +up half-radius
    float rzBot       = 0.02f; // -up half-radius
    float keelSharp   = 0.0f;  // >0 carinate keel on -up (ventral), <0 flattened ventral
    float dorsalFlat  = 0.0f;  // >0 flattened +up (dorsal back)
    float medialFlat  = 0.0f;  // sideSign (+1/-1) * strength: flattens medial face
    float tendonRidge = 0.0f;  // >0 posterior flexor tendon ridge on +up or -up
    float bulgeShift  = 0.0f;  // shifts widest X point vertically (-1 ventral, +1 dorsal)
};

inline LoftNode evalNodeCR(const std::vector<LoftNode>& pts, size_t seg, float t) {
    size_t n = pts.size();
    size_t i0 = (seg == 0) ? 0 : seg - 1;
    size_t i1 = seg;
    size_t i2 = std::min(n - 1, seg + 1);
    size_t i3 = std::min(n - 1, seg + 2);
    const auto& a = pts[i0];
    const auto& b = pts[i1];
    const auto& c = pts[i2];
    const auto& d = pts[i3];
    LoftNode r;
    r.pos         = catmullRom3(a.pos, b.pos, c.pos, d.pos, t);
    r.rx          = std::max(0.0005f, lerpf(b.rx, c.rx, smoothstep(0.0f, 1.0f, t)));
    r.rzTop       = std::max(0.0005f, lerpf(b.rzTop, c.rzTop, smoothstep(0.0f, 1.0f, t)));
    r.rzBot       = std::max(0.0005f, lerpf(b.rzBot, c.rzBot, smoothstep(0.0f, 1.0f, t)));
    r.keelSharp   = lerpf(b.keelSharp, c.keelSharp, t);
    r.dorsalFlat  = lerpf(b.dorsalFlat, c.dorsalFlat, t);
    r.medialFlat  = lerpf(b.medialFlat, c.medialFlat, t);
    r.tendonRidge = lerpf(b.tendonRidge, c.tendonRidge, t);
    r.bulgeShift  = lerpf(b.bulgeShift, c.bulgeShift, t);
    return r;
}

// Recompute smooth area-weighted vertex normals for a newly appended submesh [baseV..endV)
// Optionally welds seam normals across rings of stride `ringStride` (j==0 and j==ringStride-1).
inline void recomputeSubmeshNormals(
    MeshR7& mesh, uint32_t baseV, uint32_t baseIdx,
    int ringCount = 0, int ringStride = 0
) {
    size_t vCount = mesh.vertices.size() - baseV;
    std::vector<Vec3> acc(vCount, {0.0f, 0.0f, 0.0f});

    for (size_t i = baseIdx; i + 2 < mesh.indices.size(); i += 3) {
        uint32_t ia = mesh.indices[i + 0];
        uint32_t ib = mesh.indices[i + 1];
        uint32_t ic = mesh.indices[i + 2];
        Vec3 pa = mesh.vertices[ia].pos_u.xyz();
        Vec3 pb = mesh.vertices[ib].pos_u.xyz();
        Vec3 pc = mesh.vertices[ic].pos_u.xyz();
        Vec3 fn = cross(pb - pa, pc - pa); // area-weighted (magnitude = 2 * area)
        if (ia >= baseV) acc[ia - baseV] += fn;
        if (ib >= baseV) acc[ib - baseV] += fn;
        if (ic >= baseV) acc[ic - baseV] += fn;
    }

    // Weld periodic UV seam (j == 0 and j == ringStride - 1)
    if (ringCount > 0 && ringStride > 1) {
        for (int r = 0; r < ringCount; ++r) {
            size_t iFirst = size_t(r) * size_t(ringStride);
            size_t iLast  = iFirst + size_t(ringStride - 1);
            if (iLast < vCount) {
                Vec3 sum = acc[iFirst] + acc[iLast];
                acc[iFirst] = sum;
                acc[iLast]  = sum;
            }
        }
    }

    for (size_t k = 0; k < vCount; ++k) {
        Vec3 n = normalize(acc[k], mesh.vertices[baseV + k].normal_v.xyz());
        mesh.vertices[baseV + k].normal_v.x = n.x;
        mesh.vertices[baseV + k].normal_v.y = n.y;
        mesh.vertices[baseV + k].normal_v.z = n.z;
    }
}

// Sculpted Catmull-Rom loft with biological cross-section shaping.
// Frame convention:
//   - If `lockRightX` is true, right axis is anchored to +X (ideal for symmetric body/head/beak/tail).
//   - Otherwise, parallel transport from `initRight`.
//   - `clampGroundZ`: if >= 0, clamps vertex Z >= clampGroundZ (creates flat plantar contact on toes).
inline void appendSculptedLoft(
    MeshR7& mesh,
    const std::vector<LoftNode>& spine,
    int ringsPerSeg,
    int segsAround,
    float matId,
    float partId,
    Vec3 color,
    bool lockRightX = true,
    Vec3 initRight = {1.0f, 0.0f, 0.0f},
    bool closeStart = true,
    bool closeEnd = true,
    float clampGroundZ = -1.0f
) {
    if (spine.size() < 2) return;

    std::vector<LoftNode> samples;
    samples.reserve((spine.size() - 1) * ringsPerSeg + 1);
    for (size_t seg = 0; seg + 1 < spine.size(); ++seg) {
        int steps = (seg + 2 == spine.size()) ? (ringsPerSeg + 1) : ringsPerSeg;
        for (int s = 0; s < steps; ++s) {
            float t = float(s) / float(ringsPerSeg);
            samples.push_back(evalNodeCR(spine, seg, t));
        }
    }

    uint32_t baseV   = static_cast<uint32_t>(mesh.vertices.size());
    uint32_t baseIdx = static_cast<uint32_t>(mesh.indices.size());
    int nRings = static_cast<int>(samples.size());
    int stride = segsAround + 1;
    Vec3 prevRight = normalize(initRight, {1.0f, 0.0f, 0.0f});

    for (int r = 0; r < nRings; ++r) {
        Vec3 tang = (r == 0)
            ? normalize(samples[1].pos - samples[0].pos, {0, 1, 0})
            : (r + 1 == nRings)
                ? normalize(samples[r].pos - samples[r - 1].pos, {0, 1, 0})
                : normalize(samples[r + 1].pos - samples[r - 1].pos, {0, 1, 0});

        Vec3 right;
        if (lockRightX) {
            Vec3 proj = Vec3{1.0f, 0.0f, 0.0f} - tang * tang.x;
            right = (lengthSq(proj) > 1e-6f) ? normalize(proj) : Vec3{1.0f, 0.0f, 0.0f};
        } else {
            Vec3 proj = prevRight - tang * dot(prevRight, tang);
            right = (lengthSq(proj) > 1e-6f) ? normalize(proj) : prevRight;
            prevRight = right;
        }
        // Up vector: cross(right, tang) points +Z when tang is +Y and right is +X.
        Vec3 up = normalize(cross(right, tang), {0.0f, 0.0f, 1.0f});

        float vFrac = float(r) / float(std::max(1, nRings - 1));
        const auto& nd = samples[r];

        for (int j = 0; j <= segsAround; ++j) {
            float uFrac = float(j) / float(segsAround);
            float ang   = uFrac * kTwoPi;
            float ca    = std::cos(ang); // +1 along right, -1 along -right
            float sa    = std::sin(ang); // +1 along up (dorsal), -1 along -up (ventral)

            // Asymmetric dorsal/ventral vertical radius
            float ry = (sa >= 0.0f) ? nd.rzTop : nd.rzBot;
            float rx = nd.rx;

            // Vertical shift of maximum lateral width (e.g., fuller upper chest or narrower ventral keel)
            rx *= (1.0f + nd.bulgeShift * sa * 0.18f);

            // Carinate ventral keel (heart/V-shaped sternum) or ventral flattening
            float localX = ca * rx;
            float localZ = sa * ry;

            if (sa < 0.0f && nd.keelSharp != 0.0f) {
                float ventFactor = -sa; // 0..1
                if (nd.keelSharp > 0.0f) {
                    // Narrow sides smoothly toward the keel ridge while projecting keel slightly down
                    float pinch = 1.0f - nd.keelSharp * 0.42f * std::pow(ventFactor, 1.4f);
                    localX *= pinch;
                    localZ -= ry * nd.keelSharp * 0.14f * std::pow(ventFactor, 2.2f);
                } else {
                    // Flatten ventral surface (e.g., plantar toe sole)
                    float flat = -nd.keelSharp;
                    localZ = lerpf(localZ, -ry * 0.65f, flat * std::pow(ventFactor, 1.6f));
                }
            }

            // Dorsal flattening (broad avian notarium / pelvis / beak culmen)
            if (sa > 0.0f && nd.dorsalFlat != 0.0f) {
                float dorsFactor = sa;
                if (nd.dorsalFlat > 0.0f) {
                    // Broaden upper shoulders slightly and gently flatten crown of back
                    localZ -= ry * nd.dorsalFlat * 0.22f * std::pow(dorsFactor, 2.5f);
                    localX *= (1.0f + nd.dorsalFlat * 0.12f * std::sin(dorsFactor * kPi));
                } else {
                    // Negative dorsalFlat => sharp dorsal ridge (beak culmen!)
                    float sharp = -nd.dorsalFlat;
                    localX *= (1.0f - sharp * 0.55f * std::pow(dorsFactor, 1.3f));
                    localZ += ry * sharp * 0.18f * std::pow(dorsFactor, 2.0f);
                }
            }

            // Medial flattening for folded wings hugging the flank without step
            if (nd.medialFlat != 0.0f) {
                // If medialFlat > 0, medial is -right (for +X wing); if < 0, medial is +right (for -X wing)
                float medialMask = (nd.medialFlat > 0.0f) ? std::max(0.0f, -ca) : std::max(0.0f, ca);
                float strength   = std::abs(nd.medialFlat);
                localX *= (1.0f - strength * 0.58f * medialMask);
            }

            // Posterior flexor tendon ridge (on tarsometatarsus: along +up when tang points downward)
            if (nd.tendonRidge > 0.0f && sa > 0.0f) {
                float ridge = std::pow(sa, 3.2f);
                localZ += ry * nd.tendonRidge * 0.26f * ridge;
                localX *= (1.0f - nd.tendonRidge * 0.28f * ridge);
            }

            Vec3 pos = nd.pos + right * localX + up * localZ;
            if (clampGroundZ >= 0.0f && pos.z < clampGroundZ) {
                pos.z = clampGroundZ;
            }
            Vec3 approxN = normalize(right * ca + up * sa, up);

            mesh.vertices.push_back({
                {pos, uFrac},
                {approxN, vFrac},
                {tang, matId},
                {color, 0.5f},
                {0.0f, 1.0f, partId, 0.0f}
            });
        }
    }

    // Winding: outward normals for right-handed (right, up, tang) frame
    for (int r = 0; r + 1 < nRings; ++r) {
        for (int j = 0; j < segsAround; ++j) {
            uint32_t i0 = baseV + uint32_t(r * stride + j);
            uint32_t i1 = i0 + 1;
            uint32_t i2 = i0 + uint32_t(stride);
            uint32_t i3 = i2 + 1;
            mesh.indices.push_back(i0);
            mesh.indices.push_back(i2);
            mesh.indices.push_back(i1);
            mesh.indices.push_back(i1);
            mesh.indices.push_back(i2);
            mesh.indices.push_back(i3);
        }
    }

    if (closeStart) {
        uint32_t cIdx = static_cast<uint32_t>(mesh.vertices.size());
        Vec3 tang = normalize(samples[0].pos - samples[1].pos, {0, -1, 0});
        Vec3 cPos = samples[0].pos;
        if (clampGroundZ >= 0.0f && cPos.z < clampGroundZ) cPos.z = clampGroundZ;
        mesh.vertices.push_back({
            {cPos, 0.5f}, {tang, 0.0f}, {{1, 0, 0}, matId}, {color, 0.5f}, {0.0f, 1.0f, partId, 0.0f}
        });
        for (int j = 0; j < segsAround; ++j) {
            mesh.indices.push_back(cIdx);
            mesh.indices.push_back(baseV + uint32_t(j));
            mesh.indices.push_back(baseV + uint32_t(j + 1));
        }
    }
    if (closeEnd) {
        uint32_t cIdx = static_cast<uint32_t>(mesh.vertices.size());
        Vec3 tang = normalize(samples.back().pos - samples[nRings - 2].pos, {0, 1, 0});
        Vec3 cPos = samples.back().pos;
        if (clampGroundZ >= 0.0f && cPos.z < clampGroundZ) cPos.z = clampGroundZ;
        mesh.vertices.push_back({
            {cPos, 0.5f}, {tang, 1.0f}, {{1, 0, 0}, matId}, {color, 0.5f}, {0.0f, 1.0f, partId, 0.0f}
        });
        uint32_t lastRing = baseV + uint32_t((nRings - 1) * stride);
        for (int j = 0; j < segsAround; ++j) {
            mesh.indices.push_back(cIdx);
            mesh.indices.push_back(lastRing + uint32_t(j + 1));
            mesh.indices.push_back(lastRing + uint32_t(j));
        }
    }

    recomputeSubmeshNormals(mesh, baseV, baseIdx, nRings, stride);
}

inline void appendEllipsoidR7(
    MeshR7& mesh, Vec3 center, Vec3 radii, int stacks, int slices,
    float matId, float partId, Vec3 color, float clampGroundZ = -1.0f
) {
    uint32_t baseV   = static_cast<uint32_t>(mesh.vertices.size());
    uint32_t baseIdx = static_cast<uint32_t>(mesh.indices.size());

    for (int i = 0; i <= stacks; ++i) {
        float v = float(i) / float(stacks);
        float phi = v * kPi;
        float sp = std::sin(phi), cp = std::cos(phi);
        for (int j = 0; j <= slices; ++j) {
            float u = float(j) / float(slices);
            float theta = u * kTwoPi;
            float st = std::sin(theta), ct = std::cos(theta);
            Vec3 unit = {sp * ct, sp * st, cp};
            Vec3 pos  = center + Vec3{unit.x * radii.x, unit.y * radii.y, unit.z * radii.z};
            if (clampGroundZ >= 0.0f && pos.z < clampGroundZ) pos.z = clampGroundZ;
            Vec3 nrm  = normalize({unit.x / std::max(radii.x, 1e-4f),
                                   unit.y / std::max(radii.y, 1e-4f),
                                   unit.z / std::max(radii.z, 1e-4f)}, {0, 0, 1});
            Vec3 tang = normalize({-st, ct, 0.0f}, {1, 0, 0});
            mesh.vertices.push_back({{pos, u}, {nrm, v}, {tang, matId}, {color, 0.5f}, {0.0f, 1.0f, partId, 0.0f}});
        }
    }
    int stride = slices + 1;
    for (int i = 0; i < stacks; ++i) {
        for (int j = 0; j < slices; ++j) {
            uint32_t a = baseV + uint32_t(i * stride + j);
            uint32_t b = a + 1;
            uint32_t c = a + uint32_t(stride);
            uint32_t d = c + 1;
            mesh.indices.push_back(a); mesh.indices.push_back(c); mesh.indices.push_back(b);
            mesh.indices.push_back(b); mesh.indices.push_back(c); mesh.indices.push_back(d);
        }
    }
    if (clampGroundZ >= 0.0f) {
        recomputeSubmeshNormals(mesh, baseV, baseIdx, stacks + 1, stride);
    }
}

} // namespace detail
} // namespace aethera::r7
