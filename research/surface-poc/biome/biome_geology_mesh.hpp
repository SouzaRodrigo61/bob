// Bob Procedural Biome Generation — Onda 5B: 4 New GPU Procedural Rock Families (0 files on disk)
// Generates ROCK_STRATIFIED (8), ROCK_BASALT_COL (9), ROCK_RIVER_COBBLE (10), ROCK_TALUS_SLAB (11)
// x 3 LODs with crisp faceted normals, grounded bases for ground_skirt_blend, and Shadow Map support.
// License: MIT / Apache-2.0.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <simd/simd.h>
#include <vector>

namespace propgen {

// Helper: build a single polygonal prism column with clean horizontal fracture joints & beveled edges
static void add_basalt_prism(
    std::vector<PropVertex>& vs, std::vector<uint32_t>& idx,
    simd::float3 base_ctr, uint32_t sides, float radius, float height,
    float yaw, float tilt_x, float tilt_z, uint32_t lod, uint32_t& rng
) {
    // 2-3 vertical tiers separated by subtle horizontal colonnade fracture indents
    const uint32_t tiers = (lod == 0) ? 4u : ((lod == 1) ? 3u : 2u);
    const uint32_t v_start = (uint32_t)vs.size();
    const uint32_t i_start = (uint32_t)idx.size();

    // Precompute slightly irregular polygon vertices & exact top-ring points (zero cap-rim gap!)
    std::vector<float> angs(sides), rads(sides);
    for (uint32_t s = 0; s < sides; ++s) {
        angs[s] = yaw + kTau * ((float)s / (float)sides) + (h01(rng) - 0.5f) * 0.14f;
        rads[s] = radius * (0.90f + 0.20f * h01(rng));
    }

    struct RingSpec { float y; float r_mult; float ao; };
    std::vector<RingSpec> rspecs;
    rspecs.push_back({ -0.18f, 1.07f, 0.24f });
    for (uint32_t t = 0; t < tiers; ++t) {
        float f0 = (float)t / (float)tiers;
        float f1 = (float)(t + 1) / (float)tiers;
        float y0 = f0 * height, y1 = f1 * height;
        float taper0 = 1.02f - 0.08f * f0, taper1 = 1.02f - 0.08f * f1;
        if (t > 0) {
            rspecs.push_back({ y0 - 0.010f, taper0 * 0.99f, 0.44f + 0.36f * f0 });
            rspecs.push_back({ y0,          taper0 * 0.94f, 0.32f + 0.24f * f0 });
            rspecs.push_back({ y0 + 0.012f, taper0 * 0.99f, 0.48f + 0.36f * f0 });
        } else {
            rspecs.push_back({ y0 + 0.02f, taper0, 0.38f });
        }
        if (t == tiers - 1) {
            rspecs.push_back({ y1 - 0.020f, taper1 * 0.99f, 0.88f });
            rspecs.push_back({ y1,          taper1 * 0.95f, 0.96f });
        }
    }

    uint32_t n_rings = (uint32_t)rspecs.size();
    auto ring_pt = [&](uint32_t r, uint32_t s) -> simd::float3 {
        float y = rspecs[r].y, rm = rspecs[r].r_mult;
        float px = std::cos(angs[s]) * rads[s] * rm, pz = std::sin(angs[s]) * rads[s] * rm;
        float chip = (r == n_rings - 1) ? 0.0f : (0.010f * std::sin(y * 7.5f + angs[s] * 3.0f));
        float cap_t = (r == n_rings - 1) ? (px * 0.16f + pz * 0.10f) : 0.0f;
        return base_ctr + simd::make_float3(px + tilt_x * y + chip, y + cap_t, pz + tilt_z * y);
    };

    for (uint32_t s = 0; s < sides; ++s) {
        uint32_t sn = (s + 1) % sides;
        simd::float2 p0_2d = simd::make_float2(std::cos(angs[s]) * rads[s], std::sin(angs[s]) * rads[s]);
        simd::float2 p1_2d = simd::make_float2(std::cos(angs[sn]) * rads[sn], std::sin(angs[sn]) * rads[sn]);
        simd::float2 edge  = p1_2d - p0_2d;
        simd::float3 face_n = simd::normalize(simd::make_float3(edge.y, 0.0f, -edge.x));
        if (simd::dot(face_n, simd::make_float3(p0_2d.x + p1_2d.x, 0.0f, p0_2d.y + p1_2d.y)) < 0.0f) face_n = -face_n;

        uint32_t f_base = (uint32_t)vs.size();
        for (uint32_t r = 0; r < n_rings; ++r) {
            float yn = std::clamp((rspecs[r].y + 0.18f) / (height + 0.18f), 0.0f, 1.0f);
            // Soften top bevel normal slightly so rim catches sunlight naturally (zero dark seam!)
            simd::float3 vn = (r == n_rings - 1) ? simd::normalize(face_n * 0.72f + simd::make_float3(0.0f, 0.69f, 0.0f)) : face_n;
            add_v(vs, ring_pt(r, s),  0.0f, vn, rspecs[r].ao, 5.0f, (float)s / (float)sides, yn, 0.0f);
            add_v(vs, ring_pt(r, sn), 0.0f, vn, rspecs[r].ao, 5.0f, (float)(s + 1) / (float)sides, yn, 0.0f);
        }
        for (uint32_t r = 0; r < n_rings - 1; ++r) {
            uint32_t a = f_base + r * 2u;
            add_quad(idx, a, a + 1u, a + 3u, a + 2u);
        }
    }

    // Watertight fractured polygonal top cap sharing exact top-ring coordinates (zero black outline gap!)
    simd::float3 top_n = simd::normalize(simd::make_float3(-0.16f, 1.0f, -0.10f));
    simd::float3 top_c = base_ctr + simd::make_float3(tilt_x * height, height + 0.006f, tilt_z * height);
    uint32_t c_vid = add_v(vs, top_c, 0.0f, top_n, 0.98f, 5.0f, 0.5f, 1.0f, 1.0f);
    uint32_t rim_base = (uint32_t)vs.size();
    for (uint32_t s = 0; s < sides; ++s) {
        add_v(vs, ring_pt(n_rings - 1, s), 0.0f, top_n, 0.94f, 5.0f, 0.5f + 0.45f * std::cos(angs[s]), 1.0f, 1.0f);
    }
    for (uint32_t s = 0; s < sides; ++s) {
        add_tri(idx, c_vid, rim_base + (s + 1) % sides, rim_base + s);
    }
    (void)v_start; (void)i_start;
}

// 8. ROCK_STRATIFIED (Arenito / Calcario Estratificado):
// Blocky cliff outcrops with inclined alternating hard/soft sedimentary beds + orthogonal vertical joints + dust ledges.
static void build_rock_stratified(uint32_t lod, std::vector<PropVertex>& vs, std::vector<uint32_t>& idx) {
    uint32_t rng = 0x578A7101u + lod * 113u;
    const uint32_t rings = (lod == 0) ? 14u : ((lod == 1) ? 9u : 6u);
    const uint32_t segs  = (lod == 0) ? 18u : ((lod == 1) ? 12u : 8u);

    // Blocky sandstone cliff buttress (~1.15m wide x 0.95m tall x 0.85m deep)
    const simd::float3 ext = simd::make_float3(0.58f, 0.52f, 0.44f);
    const float tilt = 0.14f; // sedimentary bedding dip (~8 deg)

    // Orthogonal vertical joints + stepped top cleavage planes
    struct Plane { simd::float3 n; float d; };
    const Plane planes[7] = {
        { simd::normalize(simd::make_float3( 0.96f,  0.14f,  0.24f)), 0.78f },
        { simd::normalize(simd::make_float3(-0.95f,  0.18f, -0.25f)), 0.76f },
        { simd::normalize(simd::make_float3( 0.22f,  0.16f,  0.96f)), 0.76f },
        { simd::normalize(simd::make_float3(-0.24f,  0.12f, -0.96f)), 0.74f },
        { simd::normalize(simd::make_float3( 0.12f,  0.98f,  0.14f)), 0.82f },
        { simd::normalize(simd::make_float3( 0.65f,  0.55f, -0.52f)), 0.84f },
        { simd::normalize(simd::make_float3(-0.62f,  0.60f,  0.50f)), 0.86f },
    };

    auto deform = [&](simd::float3 d, float& out_ledge) -> simd::float3 {
        float r = 1.12f;
        for (int p = 0; p < 7; ++p) {
            float proj = simd::dot(d, planes[p].n);
            if (proj > 0.12f) {
                float r_cut = planes[p].d / proj;
                float k = 0.068f; // crisper sedimentary joint corners than granite!
                float h = std::clamp(0.5f + 0.5f * (r_cut - r) / k, 0.0f, 1.0f);
                r = r_cut * (1.0f - h) + r * h - k * h * (1.0f - h);
            }
        }
        // Inclined alternating hard bed (protruding) vs soft bed (recessed)
        float bed_coord = (d.y * std::cos(tilt) + d.x * std::sin(tilt) + 0.06f * std::sin(d.z * 3.2f)) * 4.8f;
        float bed_phase = bed_coord - std::floor(bed_coord);
        // Hard bed plateau [0.22..0.72] protrudes +11%, soft recessed shale seam [0.0..0.18] indents -10%
        float hard_bed = std::clamp((bed_phase - 0.14f) * 6.0f, 0.0f, 1.0f) * std::clamp((0.86f - bed_phase) * 6.0f, 0.0f, 1.0f);
        float bed_scale = 0.90f + 0.20f * hard_bed;
        // Orthogonal vertical fracture notch
        float v_joint = 1.0f - 0.085f * std::exp(-std::pow((d.x - 0.22f) * 11.0f, 2.0f))
                             - 0.070f * std::exp(-std::pow((d.z + 0.18f) * 10.0f, 2.0f));
        out_ledge = hard_bed;

        float horz = bed_scale * v_joint;
        simd::float3 pos = simd::make_float3(d.x * ext.x * horz, d.y * ext.y + 0.34f, d.z * ext.z * horz) * r;
        // Flared grounded base for seamless ground_skirt_blend
        if (d.y < -0.25f) { pos.x *= 1.12f; pos.z *= 1.12f; }
        if (pos.y < -0.14f) pos.y = -0.14f + (pos.y + 0.14f) * 0.10f;
        return pos;
    };

    uint32_t v_start = (uint32_t)vs.size(), i_start = (uint32_t)idx.size();
    for (uint32_t r = 0; r <= rings; ++r) {
        float phi = kPi * (float)r / (float)rings;
        float sp = std::sin(phi), cp = std::cos(phi);
        for (uint32_t s = 0; s < segs; ++s) {
            float th = kTau * (float)s / (float)segs;
            simd::float3 d = simd::make_float3(sp * std::cos(th), cp, sp * std::sin(th));
            float ledge = 0.0f;
            simd::float3 pos = deform(d, ledge);
            float y_norm = std::clamp((pos.y + 0.14f) / (ext.y * 2.0f), 0.0f, 1.0f);
            float ao = (0.26f + 0.74f * std::pow(y_norm, 0.65f)) * (0.76f + 0.24f * ledge);
            add_v(vs, pos, 0.0f, d, ao, 4.0f, (float)s / (float)segs, y_norm, ledge);
        }
    }
    for (uint32_t r = 0; r < rings; ++r) {
        for (uint32_t s = 0; s < segs; ++s) {
            uint32_t sn = (s + 1) % segs;
            add_quad(idx, v_start + r * segs + s, v_start + r * segs + sn,
                     v_start + (r + 1) * segs + sn, v_start + (r + 1) * segs + s);
        }
    }
    recompute_vertex_normals(vs, idx, v_start, i_start);

    // Secondary stepped lower shelf block wedged beside main buttress (LOD 0/1)
    if (lod < 2) {
        uint32_t v2 = (uint32_t)vs.size(), i2 = (uint32_t)idx.size();
        uint32_t r2 = 6u, s2 = 10u;
        simd::float3 ctr2 = simd::make_float3(0.42f, 0.14f, 0.22f);
        simd::float3 ext2 = simd::make_float3(0.30f, 0.22f, 0.25f);
        for (uint32_t r = 0; r <= r2; ++r) {
            float phi = kPi * (float)r / (float)r2;
            for (uint32_t s = 0; s < s2; ++s) {
                float th = kTau * (float)s / (float)s2;
                simd::float3 d = simd::make_float3(std::sin(phi) * std::cos(th), std::cos(phi), std::sin(phi) * std::sin(th));
                float step_b = 0.90f + 0.16f * std::sin(d.y * 9.0f + 0.8f);
                simd::float3 p = ctr2 + simd::make_float3(d.x * ext2.x * step_b, d.y * ext2.y, d.z * ext2.z * step_b);
                if (p.y < -0.10f) p.y = -0.10f;
                float yn = std::clamp((p.y + 0.10f) / 0.48f, 0.0f, 1.0f);
                add_v(vs, p, 0.0f, d, 0.28f + 0.70f * yn, 4.0f, (float)s / (float)s2, yn, 0.65f);
            }
        }
        for (uint32_t r = 0; r < r2; ++r)
            for (uint32_t s = 0; s < s2; ++s)
                add_quad(idx, v2 + r * s2 + s, v2 + r * s2 + (s + 1) % s2,
                         v2 + (r + 1) * s2 + (s + 1) % s2, v2 + (r + 1) * s2 + s);
        recompute_vertex_normals(vs, idx, v2, i2);
    }
    (void)rng;
}

// 9. ROCK_BASALT_COL (Basalto Colunar):
// Tightly packed hexagonal/pentagonal prism colonnade at stepped heights with clean horizontal fractures.
static void build_rock_basalt_col(uint32_t lod, std::vector<PropVertex>& vs, std::vector<uint32_t>& idx) {
    uint32_t rng = 0xB45A1701u + lod * 149u;
    struct ColSpec { float x, z, r, h; uint32_t sides; float yaw, tx, tz; };
    const ColSpec cols[7] = {
        {  0.00f,  0.00f, 0.215f, 1.32f, 6u, 0.12f,  0.032f, -0.020f }, // tall center hex column
        {  0.35f,  0.07f, 0.175f, 0.96f, 6u, 0.52f,  0.044f,  0.026f }, // right-front stepped column
        { -0.34f,  0.09f, 0.190f, 0.78f, 5u, 0.85f, -0.038f,  0.022f }, // left pentagonal column
        {  0.17f, -0.31f, 0.205f, 1.56f, 6u, 0.25f,  0.024f, -0.036f }, // rear-right tallest colonnade
        { -0.19f, -0.30f, 0.165f, 1.12f, 6u, 0.64f, -0.028f, -0.030f }, // rear-left column
        {  0.03f,  0.34f, 0.185f, 0.48f, 5u, 1.08f,  0.035f,  0.042f }, // low foreground step
        { -0.44f, -0.23f, 0.155f, 0.62f, 6u, 0.37f, -0.048f, -0.022f }, // flank low column
    };
    uint32_t count = (lod == 0) ? 7u : ((lod == 1) ? 5u : 4u);
    for (uint32_t c = 0; c < count; ++c) {
        add_basalt_prism(vs, idx, simd::make_float3(cols[c].x, 0.0f, cols[c].z),
                         cols[c].sides, cols[c].r, cols[c].h, cols[c].yaw, cols[c].tx, cols[c].tz, lod, rng);
    }
}

// 10. ROCK_RIVER_COBBLE (Seixo Rolado de Rio):
// Water-smoothed asymmetric flattened ellipsoids (scale_y = 0.35-0.55) elongated along +Z (flow vector).
static void build_rock_river_cobble(uint32_t lod, std::vector<PropVertex>& vs, std::vector<uint32_t>& idx) {
    uint32_t rng = 0x81FE8C01u + lod * 97u;
    const uint32_t count = (lod == 0) ? 3u : ((lod == 1) ? 2u : 1u);
    const uint32_t rings = (lod == 0) ? 8u : ((lod == 1) ? 6u : 4u);
    const uint32_t segs  = (lod == 0) ? 14u : ((lod == 1) ? 10u : 7u);

    struct CobSpec { simd::float3 ctr; simd::float3 ext; float yaw; float asym; };
    const CobSpec cobs[3] = {
        { simd::make_float3( 0.00f, 0.030f,  0.00f), simd::make_float3(0.088f, 0.040f, 0.125f),  0.05f,  0.14f }, // main flow-aligned cobble (sy/sz ~ 0.32..0.45)
        { simd::make_float3( 0.125f, 0.022f, -0.045f), simd::make_float3(0.064f, 0.032f, 0.088f), -0.18f, -0.12f }, // companion cobble imbricated beside
        { simd::make_float3(-0.105f, 0.018f,  0.062f), simd::make_float3(0.052f, 0.024f, 0.072f),  0.22f,  0.10f }, // smaller downstream cobble
    };

    for (uint32_t c = 0; c < count; ++c) {
        uint32_t v_start = (uint32_t)vs.size(), i_start = (uint32_t)idx.size();
        float cy = std::cos(cobs[c].yaw), sy = std::sin(cobs[c].yaw);
        for (uint32_t r = 0; r <= rings; ++r) {
            float phi = kPi * (float)r / (float)rings;
            float sp = std::sin(phi), cp = std::cos(phi);
            for (uint32_t s = 0; s < segs; ++s) {
                float th = kTau * (float)s / (float)segs;
                simd::float3 d = simd::make_float3(sp * std::cos(th), cp, sp * std::sin(th));
                // Smooth water-tumbled ovoid asymmetry (narrower upstream nose, broader downstream belly)
                float ovoid = 1.0f + cobs[c].asym * d.z + 0.06f * std::sin(d.x * 3.1f + (float)c * 2.1f) * std::cos(d.z * 2.7f);
                // Slightly flatter resting underside so cobbles sit naturally on gravel bed
                float y_flat = (d.y < 0.0f) ? (0.72f * d.y) : d.y;
                float lx = d.x * cobs[c].ext.x * ovoid;
                float ly = y_flat * cobs[c].ext.y * (1.0f + 0.05f * std::cos(d.z * 2.4f));
                float lz = d.z * cobs[c].ext.z;
                simd::float3 p = cobs[c].ctr + simd::make_float3(lx * cy - lz * sy, ly, lx * sy + lz * cy);
                if (p.y < -0.020f) p.y = -0.020f;
                float yn = std::clamp((p.y + 0.020f) / (cobs[c].ext.y * 2.0f), 0.0f, 1.0f);
                float ao = 0.34f + 0.66f * std::pow(yn, 0.65f);
                add_v(vs, p, 0.0f, d, ao, 6.0f, (float)s / (float)segs, yn, (float)c * 0.33f);
            }
        }
        for (uint32_t r = 0; r < rings; ++r)
            for (uint32_t s = 0; s < segs; ++s)
                add_quad(idx, v_start + r * segs + s, v_start + r * segs + (s + 1) % segs,
                         v_start + (r + 1) * segs + (s + 1) % segs, v_start + (r + 1) * segs + s);
        recompute_vertex_normals(vs, idx, v_start, i_start);
    }
    (void)rng;
}

// 11. ROCK_TALUS_SLAB (Talus / Lascas Graduadas):
// Angular flattened 2:1 fractured rock slabs with sharp cleavage planes; scaled 0.45m -> 0.06m on talus apron.
static void build_rock_talus_slab(uint32_t lod, std::vector<PropVertex>& vs, std::vector<uint32_t>& idx) {
    uint32_t rng = 0x7A105101u + lod * 163u;
    const uint32_t rings = (lod == 0) ? 7u : ((lod == 1) ? 5u : 4u);
    const uint32_t segs  = (lod == 0) ? 12u : ((lod == 1) ? 8u : 6u);

    // Flattened 2:1 angular slab (~0.42m x 0.16m x 0.24m at scale 1.0 -> scaled 0.15..1.10 by talus grading!)
    const simd::float3 ext = simd::make_float3(0.22f, 0.092f, 0.135f);
    struct Plane { simd::float3 n; float d; };
    const Plane planes[6] = {
        { simd::normalize(simd::make_float3( 0.80f,  0.48f,  0.36f)), 0.72f },
        { simd::normalize(simd::make_float3(-0.76f,  0.52f, -0.38f)), 0.70f },
        { simd::normalize(simd::make_float3( 0.18f,  0.94f, -0.28f)), 0.74f },
        { simd::normalize(simd::make_float3(-0.34f,  0.22f,  0.91f)), 0.74f },
        { simd::normalize(simd::make_float3( 0.42f, -0.18f, -0.88f)), 0.72f },
        { simd::normalize(simd::make_float3(-0.88f, -0.16f,  0.44f)), 0.76f },
    };

    uint32_t v_start = (uint32_t)vs.size(), i_start = (uint32_t)idx.size();
    for (uint32_t r = 0; r <= rings; ++r) {
        float phi = kPi * (float)r / (float)rings;
        float sp = std::sin(phi), cp = std::cos(phi);
        for (uint32_t s = 0; s < segs; ++s) {
            float th = kTau * (float)s / (float)segs;
            simd::float3 d = simd::make_float3(sp * std::cos(th), cp, sp * std::sin(th));
            float rad = 1.06f;
            for (int p = 0; p < 6; ++p) {
                float proj = simd::dot(d, planes[p].n);
                if (proj > 0.14f) {
                    float r_cut = planes[p].d / proj;
                    float k = 0.055f; // crisp fractured rock edges (never smooth potato!)
                    float h = std::clamp(0.5f + 0.5f * (r_cut - rad) / k, 0.0f, 1.0f);
                    rad = r_cut * (1.0f - h) + rad * h - k * h * (1.0f - h);
                }
            }
            rad *= 0.96f + 0.08f * std::sin(d.x * 6.5f - d.z * 5.2f);
            simd::float3 pos = simd::make_float3(d.x * ext.x, d.y * ext.y + 0.045f, d.z * ext.z) * rad;
            if (pos.y < -0.055f) pos.y = -0.055f;
            float yn = std::clamp((pos.y + 0.055f) / (ext.y * 2.1f), 0.0f, 1.0f);
            float ao = 0.30f + 0.70f * std::pow(yn, 0.65f);
            add_v(vs, pos, 0.0f, d, ao, 7.0f, (float)s / (float)segs, yn, 0.0f);
        }
    }
    for (uint32_t r = 0; r < rings; ++r)
        for (uint32_t s = 0; s < segs; ++s)
            add_quad(idx, v_start + r * segs + s, v_start + r * segs + (s + 1) % segs,
                     v_start + (r + 1) * segs + (s + 1) % segs, v_start + (r + 1) * segs + s);
    recompute_vertex_normals(vs, idx, v_start, i_start);
    (void)rng;
}

} // namespace propgen
