// Bob Dense Closed-Canopy Forest PoC — Procedural 3D Tree & Shrub Mesh Library
// 4 Archetypes x 3 LODs: Hero Oak (organic sculpted buttress roots + gnarled crown),
// Secondary Oak, True Conifer/Pine (single straight central leader + dense tiered whorls),
// Understory Sapling/Shrub. 3D curved/domed leaf sprig cards (no flat paper cutouts).
// License: MIT / Apache-2.0. Zero external meshes.
#pragma once

#include "forest_math.hpp"
#include <cmath>
#include <cstdint>
#include <vector>

struct MeshBuffer {
    std::vector<ForestVertex> verts;
    std::vector<uint32_t>     indices;
    MeshSlice slices[kNumBuckets];
};

struct ForestMeshLibrary { MeshBuffer trunk; MeshBuffer canopy; };

static inline void ortho_basis(simd::float3 dir, simd::float3& out_r, simd::float3& out_f) {
    simd::float3 up = (std::abs(dir.y) < 0.92f) ? simd::make_float3(0, 1, 0) : simd::make_float3(1, 0, 0);
    out_r = simd::normalize(simd::cross(up, dir));
    out_f = simd::cross(dir, out_r);
}

// Emits a tapered tube with organic lower-trunk buttress root fluting & continuous seamless bark UVs
static inline void emit_branch_tube(
    MeshBuffer& dst, const std::vector<simd::float3>& pts, const std::vector<float>& radii,
    int radial_segs, float v_start, float bark_tile_m, float tree_h,
    float root_flute_amp, int root_flute_count, float flute_phase, float ao_base, float flutter_w
) {
    if (pts.size() < 2) return;
    const uint32_t base_v = (uint32_t)dst.verts.size();
    const int ring_v = radial_segs + 1;
    const float u_scale = std::max(1.0f, std::round((6.283185f * std::max(radii[0], 0.08f)) / bark_tile_m));
    float arc_len = 0.0f;
    simd::float3 prev_r = simd::make_float3(1, 0, 0);

    for (size_t i = 0; i < pts.size(); ++i) {
        if (i > 0) arc_len += simd::length(pts[i] - pts[i - 1]);
        simd::float3 tan_dir = (i == 0) ? simd::normalize(pts[1] - pts[0])
                             : ((i + 1 == pts.size()) ? simd::normalize(pts[i] - pts[i - 1])
                                                      : simd::normalize(pts[i + 1] - pts[i - 1]));
        simd::float3 r_ax, f_ax;
        if (i == 0) ortho_basis(tan_dir, r_ax, f_ax);
        else {
            r_ax = prev_r - tan_dir * simd::dot(prev_r, tan_dir);
            if (simd::length(r_ax) < 1e-4f) ortho_basis(tan_dir, r_ax, f_ax);
            else { r_ax = simd::normalize(r_ax); f_ax = simd::cross(tan_dir, r_ax); }
        }
        prev_r = r_ax;

        float r0 = radii[i], y_h = pts[i].y;
        // Smooth organic buttress flare widening exponentially toward the soil
        float flare_env = (root_flute_amp > 0.0f) ? std::exp(-std::max(y_h + 0.12f, 0.0f) / 0.72f) : 0.0f;
        float v_coord = (v_start + arc_len) / bark_tile_m;
        // Root lock: strictly 0.0 below y = 0.65m so trunk base + buttress roots stay grounded
        float sway = (y_h <= 0.65f) ? 0.0f : std::pow(std::clamp((y_h - 0.65f) / std::max(tree_h - 0.65f, 1.0f), 0.0f, 1.0f), 1.55f);
        float ao_ring = std::clamp(ao_base + 0.36f * std::clamp(y_h / 2.2f, 0.0f, 1.0f), 0.24f, 1.0f);

        for (int s = 0; s <= radial_segs; ++s) {
            float u01 = (float)s / (float)radial_segs;
            float ang = u01 * 6.2831853f;
            float flute = 0.0f;
            if (flare_env > 0.002f) {
                float lobe = 0.5f + 0.5f * std::cos((float)root_flute_count * ang + flute_phase + y_h * 0.55f);
                float lobe2 = 0.5f + 0.5f * std::cos((float)(root_flute_count + 2) * ang - flute_phase * 0.8f);
                flute = flare_env * root_flute_amp * (0.28f + 0.54f * lobe * lobe + 0.18f * lobe2);
            }
            float rad = r0 * (1.0f + flute);
            simd::float3 rad_dir = r_ax * std::cos(ang) + f_ax * std::sin(ang);
            simd::float3 p = pts[i] + rad_dir * rad;
            simd::float3 t_vec = simd::normalize(-r_ax * std::sin(ang) + f_ax * std::cos(ang));
            float root_ao = (y_h < 0.7f) ? (0.44f + 0.56f * std::clamp((y_h + 0.1f) / 0.8f, 0.0f, 1.0f)) : 1.0f;
            float flute_ao = 1.0f - 0.28f * flare_env * (1.0f - std::min(flute / std::max(root_flute_amp, 0.01f), 1.0f));
            ForestVertex fv;
            fv.pos_u   = simd::make_float4(p.x, p.y, p.z, u01 * u_scale);
            fv.norm_v  = simd::make_float4(rad_dir.x, rad_dir.y, rad_dir.z, v_coord);
            fv.tang_ao = simd::make_float4(t_vec.x, t_vec.y, t_vec.z, ao_ring * root_ao * flute_ao);
            fv.color0  = simd::make_float4(sway, sway * flutter_w, 0.0f, 0.0f);
            dst.verts.push_back(fv);
        }
    }
    for (size_t i = 0; i + 1 < pts.size(); ++i) {
        uint32_t r0 = base_v + (uint32_t)(i * ring_v), r1 = base_v + (uint32_t)((i + 1) * ring_v);
        for (int s = 0; s < radial_segs; ++s) {
            dst.indices.push_back(r0 + s); dst.indices.push_back(r1 + s); dst.indices.push_back(r1 + s + 1);
            dst.indices.push_back(r0 + s); dst.indices.push_back(r1 + s + 1); dst.indices.push_back(r0 + s + 1);
        }
    }
}

// Emits low-hugging, organically curved buttress roots emerging smoothly from trunk flare into soil
static inline void emit_buttress_roots(
    MeshBuffer& dst, float trunk_r, int root_count, float flute_phase, int radial_segs, ForestRng& rng
) {
    for (int k = 0; k < root_count; ++k) {
        float base_ang = (6.2831853f * (float)k - flute_phase) / (float)root_count + rng.range(-0.18f, 0.18f);
        float reach = trunk_r * rng.range(2.6f, 3.9f);
        float start_y = trunk_r * rng.range(0.85f, 1.25f); // Low organic flare, never high spider-legs!
        simd::float3 dir = simd::make_float3(std::cos(base_ang), 0.0f, std::sin(base_ang));
        simd::float3 perp = simd::make_float3(-dir.z, 0.0f, dir.x);
        float s_curve = rng.range(-0.55f, 0.55f);

        std::vector<simd::float3> pts;
        std::vector<float> rads;
        const int segs = 8;
        for (int s = 0; s <= segs; ++s) {
            float t = (float)s / (float)segs;
            float r_out = trunk_r * 0.22f + reach * std::pow(t, 0.88f);
            // Steep exponential drop out of trunk flare, then hugs soil contour and buries below -0.34m
            float y = start_y * std::pow(1.0f - t, 3.1f) + 0.08f * std::sin(t * 4.2f) * (1.0f - t) - 0.36f * t * t;
            float lat = s_curve * reach * 0.26f * std::sin(t * 3.8f);
            pts.push_back(dir * r_out + perp * lat + simd::make_float3(0.0f, y, 0.0f));
            float rad = trunk_r * (0.56f * std::pow(1.0f - 0.72f * t, 1.10f));
            rads.push_back(std::max(rad, 0.065f));
        }
        emit_branch_tube(dst, pts, rads, radial_segs, 0.0f, 1.85f, 12.0f, 0.0f, 0, 0.0f, 0.42f, 0.0f);
    }
}

// Emits a 3D CURVED/DOMED leaf cluster sprig card (9 verts, 8 tris) — arched along midrib & cupped
static inline void emit_curved_leaf_card(
    MeshBuffer& dst, simd::float3 center, simd::float3 forward, simd::float3 up_hint,
    float width, float length, float arch_h, float cup_h, float ao,
    float sway_w, float flutter_w, float cluster_id01, int atlas_quad
) {
    simd::float3 f = simd::normalize(forward);
    simd::float3 r = simd::cross(f, up_hint);
    r = (simd::length(r) < 1e-4f) ? simd::make_float3(1, 0, 0) : simd::normalize(r);
    simd::float3 u = simd::normalize(simd::cross(r, f));

    float u0 = (atlas_quad & 1) ? 0.505f : 0.005f, u1 = (atlas_quad & 1) ? 0.995f : 0.495f;
    float v0 = (atlas_quad >= 2) ? 0.505f : 0.005f, v1 = (atlas_quad >= 2) ? 0.995f : 0.495f;
    uint32_t base_v = (uint32_t)dst.verts.size();
    const float xs[3] = { -0.5f, 0.0f, 0.5f }, ys[3] = { 0.0f, 0.5f, 1.0f };
    for (int iy = 0; iy < 3; ++iy) {
        float ty = ys[iy];
        float arch = arch_h * std::sin(ty * 3.1415926f) - arch_h * 0.48f * ty * ty;
        for (int ix = 0; ix < 3; ++ix) {
            float tx = xs[ix], cup = -cup_h * (tx * tx * 4.0f);
            simd::float3 p = center + f * ((ty - 0.15f) * length) + r * (tx * width) + u * (arch + cup);
            simd::float3 n = simd::normalize(u + r * (tx * 0.55f) - f * ((ty - 0.45f) * 0.45f));
            ForestVertex fv;
            fv.pos_u   = simd::make_float4(p.x, p.y, p.z, u0 + (u1 - u0) * (tx + 0.5f));
            fv.norm_v  = simd::make_float4(n.x, n.y, n.z, v0 + (v1 - v0) * ty);
            fv.tang_ao = simd::make_float4(r.x, r.y, r.z, std::clamp(ao * (0.85f + 0.20f * ty), 0.16f, 1.0f));
            fv.color0  = simd::make_float4(sway_w, flutter_w * (0.45f + 0.55f * ty), cluster_id01, (float)atlas_quad);
            dst.verts.push_back(fv);
        }
    }
    for (int iy = 0; iy < 2; ++iy)
        for (int ix = 0; ix < 2; ++ix) {
            uint32_t a = base_v + iy * 3 + ix, b = a + 1, c = a + 3, d = c + 1;
            dst.indices.push_back(a); dst.indices.push_back(c); dst.indices.push_back(d);
            dst.indices.push_back(a); dst.indices.push_back(d); dst.indices.push_back(b);
        }
}

static inline void emit_leaf_cluster(
    MeshBuffer& dst, simd::float3 pos, simd::float3 crown_ctr, float crown_r, float tree_h,
    float card_size, int cards_per_cluster, int atlas_quad, ForestRng& rng
) {
    simd::float3 out_dir = pos - crown_ctr;
    float dist = simd::length(out_dir);
    simd::float3 radial = (dist > 0.1f) ? (out_dir / dist) : simd::make_float3(0, 1, 0);
    float shell01 = std::clamp(dist / std::max(crown_r, 0.8f), 0.0f, 1.0f);
    float ao = 0.22f + 0.78f * std::pow(shell01, 0.80f);
    float sway = (pos.y <= 0.65f) ? 0.0f : std::pow(std::clamp((pos.y - 0.65f) / std::max(tree_h - 0.65f, 1.0f), 0.0f, 1.0f), 1.45f);
    float cid = rng.next_f();
    for (int k = 0; k < cards_per_cluster; ++k) {
        float yaw = rng.range(0.0f, 6.283185f), pitch = rng.range(-0.38f, 0.52f);
        simd::float3 rnd_dir = simd::make_float3(std::cos(yaw) * std::cos(pitch), std::sin(pitch), std::sin(yaw) * std::cos(pitch));
        simd::float3 fwd = simd::normalize(radial * 0.52f + rnd_dir * 0.68f);
        simd::float3 up_h = simd::normalize(simd::make_float3(rng.range(-0.38f, 0.38f), 1.0f, rng.range(-0.38f, 0.38f)));
        simd::float3 jit = simd::make_float3(rng.range(-0.36f, 0.36f), rng.range(-0.24f, 0.26f), rng.range(-0.36f, 0.36f)) * card_size;
        float w = card_size * rng.range(0.86f, 1.22f), l = card_size * rng.range(0.92f, 1.28f);
        int q = (atlas_quad <= 1) ? ((rng.next_u() & 1u) ? 1 : 0) : atlas_quad;
        emit_curved_leaf_card(dst, pos + jit, fwd, up_h, w, l, l * 0.24f, w * 0.18f, ao, sway, 0.65f + 0.35f * shell01, cid, q);
    }
}

// Archetype 0 & 1: Gnarled Mature Oak with organic buttress roots & spreading layered crown
static inline void build_oak_archetype(ForestMeshLibrary& lib, int arch, int lod, uint32_t seed) {
    ForestRng rng(seed + arch * 977u + lod * 17u);
    const int b = arch * kNumLods + lod;
    lib.trunk.slices[b].idx_offset = (uint32_t)lib.trunk.indices.size();
    lib.trunk.slices[b].vert_offset = (uint32_t)lib.trunk.verts.size();
    lib.canopy.slices[b].idx_offset = (uint32_t)lib.canopy.indices.size();
    lib.canopy.slices[b].vert_offset = (uint32_t)lib.canopy.verts.size();

    const float tree_h = (arch == 0) ? 13.0f : 11.6f, trunk_r = (arch == 0) ? 0.54f : 0.45f;
    const float fork_y = (arch == 0) ? 3.80f : 3.30f, flute_ph = rng.range(0.0f, 6.283f);
    const simd::float3 crown_ctr = simd::make_float3(0.0f, tree_h * 0.64f, 0.0f);
    const float crown_r = (arch == 0) ? 5.4f : 4.8f;

    if (lod == 2) {
        std::vector<simd::float3> tp = { simd::make_float3(0, -0.45f, 0), simd::make_float3(0.1f, fork_y, 0.05f), simd::make_float3(0, tree_h * 0.68f, 0) };
        emit_branch_tube(lib.trunk, tp, { trunk_r * 1.30f, trunk_r * 0.58f, trunk_r * 0.14f }, 5, 0.0f, 1.85f, tree_h, 0.0f, 0, 0.0f, 0.55f, 0.0f);
        for (int p = 0; p < 5; ++p) {
            float ang = p * 1.2566f + 0.3f;
            emit_curved_leaf_card(lib.canopy, crown_ctr + simd::make_float3(0, -1.6f + p * 0.45f, 0),
                                  simd::make_float3(std::cos(ang), 0.15f, std::sin(ang)), simd::make_float3(0, 1, 0),
                                  crown_r * 1.85f, crown_r * 1.70f, 1.1f, 0.75f, 0.72f, 0.65f, 0.5f, rng.next_f(), p & 1);
        }
    } else {
        std::vector<simd::float3> tpts; std::vector<float> trads;
        for (int i = 0; i <= 10; ++i) {
            float t = (float)i / 10.0f, y = -0.45f + (fork_y + 0.45f) * t;
            tpts.push_back(simd::make_float3(0.20f * std::sin(t * 3.1f + arch * 1.4f), y, 0.16f * std::cos(t * 2.6f + arch * 0.9f) - 0.16f * (1.0f - t)));
            trads.push_back(trunk_r * (1.16f - 0.36f * t));
        }
        emit_branch_tube(lib.trunk, tpts, trads, (lod == 0) ? 18 : 8, 0.0f, 1.85f, tree_h, (lod == 0) ? 0.68f : 0.35f, 6, flute_ph, 0.50f, 0.08f);
        if (lod == 0) emit_buttress_roots(lib.trunk, trunk_r, 6, flute_ph, 8, rng);

        const int n_boughs = (arch == 0) ? 5 : 4;
        simd::float3 fork_pt = tpts.back();
        for (int i = 0; i < n_boughs; ++i) {
            float az = (6.283185f * (float)i / (float)n_boughs) + rng.range(-0.26f, 0.26f);
            float elev = rng.range(0.38f, 0.85f), len = rng.range(4.4f, 5.8f) * ((arch == 0) ? 1.0f : 0.92f);
            simd::float3 bdir = simd::normalize(simd::make_float3(std::cos(az) * std::cos(elev), std::sin(elev), std::sin(az) * std::cos(elev)));
            std::vector<simd::float3> bpts; std::vector<float> brads;
            for (int s = 0; s <= 6; ++s) {
                float t = (float)s / 6.0f;
                bpts.push_back(fork_pt + bdir * (len * t) + simd::make_float3(std::sin(t * 4.0f + i) * 0.22f, 0.52f * std::sin(t * 3.14f), std::cos(t * 3.5f + i) * 0.22f));
                brads.push_back(trunk_r * (0.50f * (1.0f - 0.68f * t)));
            }
            emit_branch_tube(lib.trunk, bpts, brads, (lod == 0) ? 8 : 5, 3.2f, 1.85f, tree_h, 0.0f, 0, 0.0f, 0.60f, 0.35f);

            int n_sec = (lod == 0) ? 4 : 2;
            for (int j = 0; j < n_sec; ++j) {
                size_t idx = std::min((size_t)((0.36f + 0.56f * ((float)j / (float)std::max(n_sec - 1, 1))) * 6.0f), bpts.size() - 1);
                float saz = az + rng.range(-1.05f, 1.05f), selev = rng.range(0.08f, 0.68f), slen = rng.range(2.0f, 3.3f);
                simd::float3 sdir = simd::normalize(simd::make_float3(std::cos(saz) * std::cos(selev), std::sin(selev), std::sin(saz) * std::cos(selev)));
                std::vector<simd::float3> spts = { bpts[idx], bpts[idx] + sdir * (slen * 0.55f) + simd::make_float3(0, 0.18f, 0), bpts[idx] + sdir * slen };
                emit_branch_tube(lib.trunk, spts, { brads[idx] * 0.70f, brads[idx] * 0.42f, 0.032f }, (lod == 0) ? 5 : 4, 6.0f, 1.85f, tree_h, 0.0f, 0, 0.0f, 0.68f, 0.60f);
                float csz = (lod == 0) ? 1.75f : 2.45f;
                int cpc = (lod == 0) ? 4 : 2;
                emit_leaf_cluster(lib.canopy, spts[1], crown_ctr, crown_r, tree_h, csz, cpc, 0, rng);
                emit_leaf_cluster(lib.canopy, spts[2], crown_ctr, crown_r, tree_h, csz * 1.12f, cpc, 0, rng);
            }
            emit_leaf_cluster(lib.canopy, bpts.back(), crown_ctr, crown_r, tree_h, (lod == 0) ? 1.95f : 2.6f, (lod == 0) ? 4 : 2, 0, rng);
        }
        int n_top = (lod == 0) ? 16 : 7;
        for (int k = 0; k < n_top; ++k) {
            float a = rng.range(0.0f, 6.283185f), rr = rng.range(0.4f, crown_r * 0.88f), yy = crown_ctr.y + rng.range(-1.1f, crown_r * 0.75f);
            emit_leaf_cluster(lib.canopy, simd::make_float3(std::cos(a) * rr, yy, std::sin(a) * rr), crown_ctr, crown_r, tree_h, (lod == 0) ? 1.85f : 2.5f, (lod == 0) ? 3 : 2, 0, rng);
        }
    }
    lib.trunk.slices[b].idx_count   = (uint32_t)lib.trunk.indices.size() - lib.trunk.slices[b].idx_offset;
    lib.trunk.slices[b].vert_count  = (uint32_t)lib.trunk.verts.size() - lib.trunk.slices[b].vert_offset;
    lib.canopy.slices[b].idx_count  = (uint32_t)lib.canopy.indices.size() - lib.canopy.slices[b].idx_offset;
    lib.canopy.slices[b].vert_count = (uint32_t)lib.canopy.verts.size() - lib.canopy.slices[b].vert_offset;
}

// Archetype 2: True Conifer / Pine — SINGLE straight central leader + dense conical whorls (ZERO Y-bifurcation!)
static inline void build_pine_archetype(ForestMeshLibrary& lib, int lod, uint32_t seed) {
    ForestRng rng(seed + 4099u + lod * 31u);
    const int b = 2 * kNumLods + lod;
    lib.trunk.slices[b].idx_offset = (uint32_t)lib.trunk.indices.size();
    lib.trunk.slices[b].vert_offset = (uint32_t)lib.trunk.verts.size();
    lib.canopy.slices[b].idx_offset = (uint32_t)lib.canopy.indices.size();
    lib.canopy.slices[b].vert_offset = (uint32_t)lib.canopy.verts.size();

    const float tree_h = 16.0f, trunk_r = 0.34f;
    const simd::float3 crown_ctr = simd::make_float3(0.0f, tree_h * 0.56f, 0.0f);

    if (lod == 2) {
        std::vector<simd::float3> tp = { simd::make_float3(0, -0.45f, 0), simd::make_float3(0, tree_h * 0.40f, 0), simd::make_float3(0, tree_h * 0.70f, 0) };
        emit_branch_tube(lib.trunk, tp, { trunk_r * 1.15f, trunk_r * 0.42f, 0.04f }, 5, 0.0f, 1.85f, tree_h, 0.0f, 0, 0.0f, 0.55f, 0.0f);
        // Full continuous conical evergreen skirt (8 overlapping drooping bough tiers + spire, ZERO bare poles!)
        for (int tier = 0; tier < 8; ++tier) {
            float tt = (float)tier / 7.0f;
            float y = tree_h * (0.20f + 0.78f * tt);
            float w = 5.2f * (1.0f - 0.76f * tt) + 0.85f;
            for (int p = 0; p < 4; ++p) {
                float ang = p * 1.5708f + tier * 0.65f;
                emit_curved_leaf_card(lib.canopy, simd::make_float3(0, y, 0), simd::make_float3(std::cos(ang), -0.52f, std::sin(ang)),
                                      simd::make_float3(0, 1, 0), w, w * 1.05f, 0.55f, 0.42f, 0.45f + 0.48f * tt, 0.55f, 0.4f, rng.next_f(), 2);
            }
        }
    } else {
        std::vector<simd::float3> tpts; std::vector<float> trads;
        for (int i = 0; i <= 12; ++i) {
            float t = (float)i / 12.0f, y = -0.45f + (tree_h + 0.45f) * t;
            tpts.push_back(simd::make_float3(0.05f * std::sin(t * 2.4f), y, 0.04f * std::cos(t * 2.1f)));
            trads.push_back(std::max(trunk_r * std::pow(1.0f - t, 0.88f), 0.022f));
        }
        emit_branch_tube(lib.trunk, tpts, trads, (lod == 0) ? 10 : 6, 0.0f, 1.85f, tree_h, (lod == 0) ? 0.32f : 0.16f, 5, 0.5f, 0.54f, 0.10f);
        if (lod == 0) emit_buttress_roots(lib.trunk, trunk_r, 5, 0.5f, 6, rng);

        const int n_tiers = (lod == 0) ? 13 : 10;
        for (int ti = 0; ti < n_tiers; ++ti) {
            float tt = (float)ti / (float)(n_tiers - 1);
            float y = tree_h * (0.20f + 0.78f * tt);
            float tier_len = (3.6f * (1.0f - 0.82f * tt) + 0.45f) * rng.range(0.92f, 1.10f);
            int n_br = (lod == 0) ? (6 - (int)(tt * 2.0f)) : 5;
            float base_az = ti * 1.18f;
            for (int bi = 0; bi < n_br; ++bi) {
                float az = base_az + (6.283185f * (float)bi / (float)n_br) + rng.range(-0.16f, 0.16f);
                simd::float3 rdir = simd::make_float3(std::cos(az), 0.0f, std::sin(az));
                float droop = -0.32f * (1.0f - tt) + 0.18f * tt;
                simd::float3 p0 = simd::make_float3(0.0f, y, 0.0f);
                simd::float3 p1 = p0 + rdir * (tier_len * 0.52f) + simd::make_float3(0.0f, droop * tier_len * 0.35f, 0.0f);
                simd::float3 p2 = p0 + rdir * tier_len + simd::make_float3(0.0f, droop * tier_len * 0.40f + 0.12f, 0.0f);
                emit_branch_tube(lib.trunk, { p0, p1, p2 }, { 0.072f * (1.0f - 0.5f * tt), 0.040f, 0.016f }, (lod == 0) ? 5 : 4, y, 1.85f, tree_h, 0.0f, 0, 0.0f, 0.65f, 0.45f);

                float csz = ((lod == 0) ? 1.65f : 2.15f) * (1.0f - 0.42f * tt);
                emit_leaf_cluster(lib.canopy, p1, crown_ctr, 3.6f, tree_h, csz, (lod == 0) ? 3 : 2, 2, rng);
                emit_leaf_cluster(lib.canopy, p2, crown_ctr, 3.6f, tree_h, csz * 1.12f, (lod == 0) ? 3 : 2, 2, rng);
            }
        }
        emit_leaf_cluster(lib.canopy, simd::make_float3(0, tree_h - 1.2f, 0), crown_ctr, 3.6f, tree_h, 1.75f, 4, 2, rng);
        emit_leaf_cluster(lib.canopy, simd::make_float3(0, tree_h - 0.4f, 0), crown_ctr, 3.6f, tree_h, 1.35f, 4, 2, rng);
    }
    lib.trunk.slices[b].idx_count   = (uint32_t)lib.trunk.indices.size() - lib.trunk.slices[b].idx_offset;
    lib.trunk.slices[b].vert_count  = (uint32_t)lib.trunk.verts.size() - lib.trunk.slices[b].vert_offset;
    lib.canopy.slices[b].idx_count  = (uint32_t)lib.canopy.indices.size() - lib.canopy.slices[b].idx_offset;
    lib.canopy.slices[b].vert_count = (uint32_t)lib.canopy.verts.size() - lib.canopy.slices[b].vert_offset;
}

// Archetype 3: Understory Sapling / Woodland Shrub
static inline void build_understory_archetype(ForestMeshLibrary& lib, int lod, uint32_t seed) {
    ForestRng rng(seed + 8111u + lod * 43u);
    const int b = 3 * kNumLods + lod;
    lib.trunk.slices[b].idx_offset = (uint32_t)lib.trunk.indices.size();
    lib.trunk.slices[b].vert_offset = (uint32_t)lib.trunk.verts.size();
    lib.canopy.slices[b].idx_offset = (uint32_t)lib.canopy.indices.size();
    lib.canopy.slices[b].vert_offset = (uint32_t)lib.canopy.verts.size();

    const float tree_h = 1.65f;
    const simd::float3 crown_ctr = simd::make_float3(0.0f, 0.65f, 0.0f);
    int n_stems = (lod == 0) ? 7 : ((lod == 1) ? 4 : 2);
    for (int i = 0; i < n_stems; ++i) {
        float az = (6.283185f * (float)i / (float)n_stems) + rng.range(-0.28f, 0.28f), spread = rng.range(0.75f, 1.35f), sh = rng.range(0.75f, 1.45f);
        simd::float3 d = simd::make_float3(std::cos(az), 0.0f, std::sin(az));
        std::vector<simd::float3> pts = { simd::make_float3(0, -0.18f, 0), d * (spread * 0.55f) + simd::make_float3(0, sh * 0.72f, 0), d * spread + simd::make_float3(0, sh * 0.85f, 0) };
        emit_branch_tube(lib.trunk, pts, { 0.028f, 0.016f, 0.008f }, (lod == 0) ? 4 : 3, 0.0f, 1.85f, tree_h, 0.0f, 0, 0.0f, 0.44f, 0.5f);
        emit_leaf_cluster(lib.canopy, pts[1], crown_ctr, 1.35f, tree_h, (lod == 0) ? 0.78f : 1.02f, (lod == 0) ? 3 : 2, 3, rng);
        emit_leaf_cluster(lib.canopy, pts[2], crown_ctr, 1.35f, tree_h, (lod == 0) ? 0.82f : 1.08f, (lod == 0) ? 2 : 1, 3, rng);
    }
    lib.trunk.slices[b].idx_count   = (uint32_t)lib.trunk.indices.size() - lib.trunk.slices[b].idx_offset;
    lib.trunk.slices[b].vert_count  = (uint32_t)lib.trunk.verts.size() - lib.trunk.slices[b].vert_offset;
    lib.canopy.slices[b].idx_count  = (uint32_t)lib.canopy.indices.size() - lib.canopy.slices[b].idx_offset;
    lib.canopy.slices[b].vert_count = (uint32_t)lib.canopy.verts.size() - lib.canopy.slices[b].vert_offset;
}

static inline ForestMeshLibrary build_forest_mesh_library(uint32_t seed) {
    ForestMeshLibrary lib;
    for (int lod = 0; lod < (int)kNumLods; ++lod) {
        build_oak_archetype(lib, 0, lod, seed);
        build_oak_archetype(lib, 1, lod, seed + 1337u);
        build_pine_archetype(lib, lod, seed + 2671u);
        build_understory_archetype(lib, lod, seed + 5113u);
    }
    return lib;
}
