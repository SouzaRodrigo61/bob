// Plumb GPU Groom — Heritage Adult Hen & 3-Day Golden Chick Variants (Avian Family)
// Reuses the exact Slang GPU Groom engine (groom_gpu.slang + feather_atlas.slang).
// Bounds-checked, NaN-safe, zero external deps. License: MIT / Apache-2.0.
#pragma once

#include "groom_v3_geom.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <simd/simd.h>
#include <vector>

static inline uint32_t av_pcg32(uint32_t x) {
    uint32_t s = x * 747796405u + 2891336453u;
    uint32_t w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}
static inline float av_hash01(uint32_t a, uint32_t b) {
    return (float)(av_pcg32(a ^ av_pcg32(b)) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

// --- 1. Heritage Adult Hen Silhouette (1:1 heritage_hen_reference_1798488886962.jpg) ---

template <typename VertT>
static inline void apply_hen_silhouette_v3(std::vector<VertT>& verts, const std::vector<uint8_t>& groups,
                                           const std::vector<uint32_t>& indices, uint32_t p0_off, uint32_t p0_cnt) {
    const size_t nv = verts.size();
    std::vector<simd::float3> bl(nv);
    float zmin = 1e9f;
    for (size_t i = 0; i < nv; ++i) {
        // glTF (x, y, z) -> Blender (x, -z, y)
        float vx = verts[i].pos_u.x, vy = -verts[i].pos_u.z, vz = verts[i].pos_u.y;
        float x = vx, y = vy, z = vz;
        uint8_t g = (i < groups.size()) ? groups[i] : BG_OTHER;
        bool is_eye = (verts[i].col_mat.w > 1.5f);
        bool is_head = (g == BG_HEAD);
        bool is_wing = (g == BG_WING_L || g == BG_WING_R);
        bool is_leg_l = (g == BG_LEG_L || g == BG_TOE_L);
        bool is_leg_r = (g == BG_LEG_R || g == BG_TOE_R);
        bool is_toe = (g == BG_TOE_L || g == BG_TOE_R);
        bool is_thigh = (g == BG_THIGH_L || g == BG_THIGH_R);

        // 1. Legs: grounded sturdy straw-beige tarsi, NO long spur
        if ((is_leg_l || is_leg_r) && !is_toe && vz > 0.006f && vz < 0.105f) {
            float ss = is_leg_l ? 1.0f : -1.0f;
            float cx = ss * 0.039f, cy = 0.012f;
            x = cx + (x - cx) * 1.12f;
            y = cy + (y - cy) * 1.10f;
        }
        if (is_toe) {
            float ss = is_leg_l ? 1.0f : -1.0f;
            z *= 1.15f;
            x = ss * 0.040f + (x - ss * 0.040f) * 1.08f;
        }

        // 2. Body: low, compact, full rounded belly & soft breast (classic heritage laying hen!)
        if (!is_head) {
            float w_ch = v3_smoothstep(0.02f, -0.12f, vy) * v3_gauss(vz, 0.220f, 0.068f);
            y -= 0.016f * w_ch;
            x *= (1.0f + 0.14f * w_ch);
            float w_bl = v3_gauss(vy, -0.020f, 0.105f) * v3_smoothstep(0.260f, 0.145f, vz) * v3_smoothstep(0.098f, 0.138f, vz);
            z -= 0.022f * w_bl;
            x *= (1.0f + 0.16f * w_bl);
            if (is_thigh) {
                float w_th = v3_smoothstep(0.100f, 0.165f, vz);
                float cx_t = (x >= 0.0f ? 1.0f : -1.0f) * 0.044f;
                x = cx_t + (x - cx_t) * (1.0f + 0.22f * w_th);
                y = 0.012f + (y - 0.012f) * (1.0f + 0.18f * w_th);
                z -= 0.010f * w_th;
            }
            float w_nk = v3_gauss(vz, 0.295f, 0.042f) * v3_smoothstep(0.365f, 0.335f, vz) * v3_smoothstep(-0.02f, -0.09f, vy);
            x *= (1.0f + 0.16f * w_nk);
            y = -0.115f + (y + 0.115f) * (1.0f + 0.14f * w_nk);
        }

        // 3. Wings: 100% flush, rounded, compact against torso
        if (is_wing) {
            float wy_r = v3_smoothstep(0.005f, 0.165f, vy);
            float w_sh = v3_smoothstep(0.025f, -0.075f, vy);
            y -= 0.048f * std::pow(wy_r, 1.15f);
            x *= (0.86f - 0.06f * w_sh - 0.10f * wy_r);
            z -= 0.016f * v3_smoothstep(0.225f, 0.275f, vz) + 0.014f * std::pow(wy_r, 1.2f);
        }

        // 4. Head: small delicate comb & wattles, short closed curved beak, recessed eye
        if (is_head) {
            float w_bz = v3_smoothstep(0.340f, 0.354f, vz) * v3_smoothstep(0.382f, 0.370f, vz);
            float wb = v3_smoothstep(-0.148f, -0.186f, vy) * w_bz;
            if (wb > 1e-4f) {
                y += 0.014f * wb;
                x *= (1.0f + 0.18f * wb);
                float lower_pull = v3_smoothstep(0.360f, 0.352f, vz) * v3_smoothstep(-0.150f, -0.172f, vy);
                z += 0.0020f * lower_pull - 0.0016f * wb;
            }
            // Keep hen comb compact & delicate
            float wc = v3_smoothstep(0.376f, 0.392f, vz);
            if (wc > 1e-4f) {
                x *= (1.0f + 0.18f * wc);
                z -= 0.0045f * wc;
            }
            // Small delicate rounded wattles
            float ww = v3_smoothstep(0.352f, 0.334f, vz) * v3_smoothstep(-0.125f, -0.142f, vy);
            if (ww > 1e-4f) {
                x *= (1.0f + 0.16f * ww);
            }
            if (is_eye) {
                x -= (x >= 0.0f ? 1.0f : -1.0f) * 0.0020f;
            } else {
                float de = std::hypot(vy + 0.136f, vz - 0.370f);
                float ring = v3_gauss(de, 0.0075f, 0.0030f) * v3_smoothstep(0.010f, 0.018f, std::fabs(vx));
                x += (vx >= 0.0f ? 1.0f : -1.0f) * (0.0014f * ring);
            }
            y -= 0.005f;
        }
        bl[i] = simd::make_float3(x, y, z);
        if (z < zmin) zmin = z;
    }
    for (size_t i = 0; i < nv; ++i) {
        verts[i].pos_u.x = bl[i].x;
        verts[i].pos_u.y = bl[i].z - zmin;
        verts[i].pos_u.z = -bl[i].y;
    }
    // Recompute smooth area-weighted vertex normals for prim 0 (bounds-checked)
    std::vector<simd::float3> acc(nv, simd::make_float3(0, 0, 0));
    const size_t nidx = indices.size();
    for (uint32_t t = 0; t + 2 < p0_cnt && (size_t)p0_off + t + 2 < nidx; t += 3) {
        uint32_t i0 = indices[p0_off + t], i1 = indices[p0_off + t + 1], i2 = indices[p0_off + t + 2];
        if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
        simd::float3 fn = simd::cross(verts[i1].pos_u.xyz - verts[i0].pos_u.xyz,
                                      verts[i2].pos_u.xyz - verts[i0].pos_u.xyz);
        acc[i0] += fn; acc[i1] += fn; acc[i2] += fn;
    }
    for (size_t i = 0; i < nv; ++i) {
        if (simd::length(acc[i]) > 1e-8f) {
            simd::float3 n = simd::normalize(acc[i]);
            verts[i].nrm_v.x = n.x; verts[i].nrm_v.y = n.y; verts[i].nrm_v.z = n.z;
        }
    }
}

// --- 2. Compact Upright Hen Fan Tail (38 soft rounded overlapping feathers, ZERO rooster sickles!) ---

template <typename VertT>
static inline void append_hen_fan_tail_v3(std::vector<VertT>& verts, std::vector<uint32_t>& indices,
                                          uint32_t& out_idx_off, uint32_t& out_idx_cnt) {
    out_idx_off = (uint32_t)indices.size();
    const simd::float3 rump = simd::make_float3(0.0f, 0.092f, 0.224f); // Blender Z-up

    auto add_blade = [&](simd::float3 root, float length, float pitch_deg, float yaw_deg,
                         float droop, float splay_x, float side_sign, float width, float camber, int n_seg, float layer_ao) {
        float pitch = pitch_deg * 0.0174532925f, yaw = yaw_deg * 0.0174532925f;
        float dy = std::cos(pitch) * std::cos(yaw), dz = std::sin(pitch), dx = std::cos(pitch) * std::sin(yaw);
        std::vector<simd::float3> pts(n_seg), tang(n_seg), side(n_seg), up(n_seg);
        for (int s = 0; s < n_seg; ++s) {
            float t = (float)s / (float)(n_seg - 1);
            pts[s] = simd::make_float3(
                root.x + length * (dx * t + splay_x * std::pow(t, 1.35f)),
                root.y + length * (dy * t + 0.14f * droop * std::pow(t, 1.4f)),
                root.z + length * (dz * t - 0.55f * droop * std::pow(t, 1.9f)));
        }
        simd::float3 pn = v3_norm(simd::make_float3(side_sign * std::cos(yaw), -side_sign * std::sin(yaw), 0.18f));
        simd::float3 out_h = v3_norm(simd::make_float3(side_sign * 0.88f, 0.10f, 0.46f));
        float dot_sum = 0.0f;
        for (int s = 0; s < n_seg; ++s) {
            tang[s] = v3_norm((s + 1 < n_seg) ? (pts[s + 1] - pts[s]) : (pts[s] - pts[s - 1]));
            side[s] = v3_norm(simd::cross(pn, tang[s]));
            up[s]   = v3_norm(simd::cross(tang[s], side[s]));
            dot_sum += simd::dot(up[s], out_h);
        }
        if (dot_sum < 0.0f) for (int s = 0; s < n_seg; ++s) { side[s] = -side[s]; up[s] = -up[s]; }

        uint32_t vbase = (uint32_t)verts.size();
        const float kLat[5] = { -1.0f, -0.5f, 0.0f, 0.5f, 1.0f };
        const float kArc[5] = {  0.0f,  0.75f, 1.0f, 0.75f, 0.0f };
        const float kThk[5] = {  0.35f, 1.0f, 1.0f, 1.0f, 0.35f };
        for (int face = 0; face < 2; ++face) {
            for (int s = 0; s < n_seg; ++s) {
                float t = (float)s / (float)(n_seg - 1);
                // Broad softly rounded hen rectrix tip
                float prof = std::pow(std::max(std::sin(3.14159265f * t), 0.0f), 0.34f);
                if (s == 0) prof = 0.58f; else if (s == n_seg - 1) prof = 0.12f;
                float hw = 0.5f * width * prof, rh = width * camber * prof, th = 0.0020f * (0.35f + 0.65f * prof);
                for (int k = 0; k < 5; ++k) {
                    simd::float3 p = pts[s] + side[s] * (kLat[k] * hw) + up[s] * (kArc[k] * rh - (face ? kThk[k] * th : 0.0f));
                    simd::float3 loc_n = v3_norm(up[s] + side[s] * (kLat[k] * 0.44f));
                    simd::float3 n = v3_norm(up[s] * 0.65f + loc_n * 0.35f) * (face ? -1.0f : 1.0f);
                    VertT mv;
                    mv.pos_u = simd::make_float4(p.x, p.z, -p.y, (float)k * 0.25f);
                    mv.nrm_v = simd::make_float4(n.x, n.z, -n.y, t);
                    mv.col_mat = simd::make_float4(layer_ao, 1.0f, 1.0f, 1.0f);
                    verts.push_back(mv);
                }
            }
        }
        uint32_t off = (uint32_t)(n_seg * 5);
        for (int s = 0; s + 1 < n_seg; ++s) {
            uint32_t b = vbase + (uint32_t)(s * 5);
            for (uint32_t k = 0; k < 4; ++k) {
                indices.push_back(b+k); indices.push_back(b+k+5); indices.push_back(b+k+6);
                indices.push_back(b+k); indices.push_back(b+k+6); indices.push_back(b+k+1);
                uint32_t bb = b + off;
                indices.push_back(bb+k); indices.push_back(bb+k+1); indices.push_back(bb+k+6);
                indices.push_back(bb+k); indices.push_back(bb+k+6); indices.push_back(bb+k+5);
            }
        }
    };

    // 1. 14 Broad Rounded Upright Rectrices (compact hen fan: 10-14 cm, 54..18 deg pitch)
    for (int l = 0; l < 2; ++l) {
        int nk = l ? 3 : 4;
        for (float side : { -1.0f, 1.0f }) for (int k = 0; k < nk; ++k) {
            float u = (nk > 1) ? ((float)k / (float)(nk - 1)) : 0.0f;
            simd::float3 r = rump + simd::make_float3(side*(0.005f+0.015f*u), 0.006f*l + 0.005f*u, 0.018f*(1-u) - 0.022f*u);
            add_blade(r, (0.138f - 0.032f*u) * (l ? 0.90f : 1.0f), 54.0f - 32.0f*u - 3.0f*l,
                      side*(5.0f + 8.5f*u + 2.0f*l), 0.16f + 0.06f*(1-u), side*0.022f, side, 0.044f, 0.11f, 8, l ? 0.86f : 0.68f);
        }
    }
    // 2. 24 Soft Rounded Tail-Base Coverts bridging rump smoothly into fan
    for (int row = 0; row < 2; ++row) for (float side : { -1.0f, 1.0f }) for (int k = 0; k < 6; ++k) {
        float u = (float)k / 5.0f, ang = (-48.0f + 105.0f * u) * 0.0174532925f, rr = 0.034f + 0.007f * row;
        simd::float3 r = rump + simd::make_float3(side*(rr*std::cos(ang)*0.82f+0.004f), -0.020f+0.014f*row, rr*std::sin(ang)*0.78f);
        add_blade(r, 0.072f - 0.010f*row, 34.0f*std::sin(ang) + 20.0f, side*(9.0f+10.0f*std::cos(ang)),
                  0.18f, side*0.020f, side, 0.028f, 0.11f, 6, row ? 0.92f : 0.78f);
    }
    out_idx_cnt = (uint32_t)indices.size() - out_idx_off;
}

template <typename VertT, typename AnchorT>
static inline bool eval_hen_siren_preds(const std::string& weightsBinPath, const std::vector<VertT>& verts,
                                        const std::vector<uint32_t>& indices, const std::vector<AnchorT>& anchors,
                                        std::vector<SirenAnchorPred>& out_preds) {
    if (!eval_siren_mlp_v3(weightsBinPath, verts, indices, anchors, out_preds)) return false;
    // Soft rounded hen contour widths & lengths (NO spiky rooster hackles or long saddle cascade!)
    static const float kHenLen[7] = { 0.026f, 0.032f, 0.034f, 0.036f, 0.034f, 0.030f, 0.032f };
    static const float kHenWid[7] = { 0.0140f, 0.0215f, 0.0200f, 0.0205f, 0.0185f, 0.0230f, 0.0180f };
    for (size_t i = 0; i < out_preds.size() && i < anchors.size(); ++i) {
        uint32_t z = std::min(anchors[i].zone_id, 6u);
        out_preds[i].flow_len.w = std::clamp(out_preds[i].flow_len.w * 0.72f, 0.016f, kHenLen[z]);
        out_preds[i].lay_curv_wid_c.z = kHenWid[z];
        out_preds[i].lay_curv_wid_c.x = std::clamp(out_preds[i].lay_curv_wid_c.x, 0.034f, 0.082f);
    }
    return true;
}

// --- 3. 3-Day Golden Chick Procedural Mesh + 14K Stratified Down Anchors (1:1 golden_chick_3day_final) ---

template <typename VertT, typename AnchorT>
static inline void build_chick_procedural_mesh(
    std::vector<VertT>& verts, std::vector<uint32_t>& indices,
    uint32_t prim_off[3], uint32_t prim_cnt[3],
    std::vector<AnchorT>& out_anchors, std::vector<SirenAnchorPred>& out_preds,
    uint32_t& out_n0, uint32_t& out_n1, uint32_t target_n0 = 14000u, uint32_t target_n1 = 3500u
) {
    verts.clear(); indices.clear();
    struct TriRec { uint32_t tri_id; float area; uint32_t zone; };
    std::vector<TriRec> down_tris;

    auto push_v = [&](simd::float3 p, simd::float3 n, float u, float v, float ao, float mat) {
        VertT mv;
        mv.pos_u = simd::make_float4(p.x, p.y, p.z, u);
        mv.nrm_v = simd::make_float4(n.x, n.y, n.z, v);
        mv.col_mat = simd::make_float4(ao, 1.0f, 1.0f, mat);
        verts.push_back(mv);
    };

    auto add_ellipsoid = [&](simd::float3 ctr, simd::float3 rad, int nu, int nv,
                             float u_code, float mat, bool feathered, uint32_t force_zone,
                             float pitch_rad = 0.0f, bool is_body = false) {
        uint32_t vb = (uint32_t)verts.size();
        float cp = std::cos(pitch_rad), sp = std::sin(pitch_rad);
        for (int j = 0; j <= nv; ++j) {
            float vf = (float)j / (float)nv;
            float phi = vf * 3.14159265f;
            float s_phi = std::sin(phi), c_phi = std::cos(phi);
            for (int i = 0; i <= nu; ++i) {
                float uf = (float)i / (float)nu;
                float th = uf * 6.28318530f;
                simd::float3 d = simd::make_float3(s_phi * std::sin(th), c_phi, s_phi * std::cos(th));
                simd::float3 lp = d * rad;
                if (is_body) {
                    // Plump pear/cotton-ball belly + cute slightly upturned rump + full chest
                    if (d.y < 0.0f) lp.x *= (1.0f + 0.14f * (-d.y));
                    if (d.z < -0.35f) lp.y += 0.0055f * (-d.z - 0.35f);
                    if (d.z > 0.20f && d.y < 0.15f) lp.z += 0.0045f * d.z;
                }
                simd::float3 rp = simd::make_float3(lp.x, lp.y * cp - lp.z * sp, lp.y * sp + lp.z * cp);
                simd::float3 ln = v3_norm(simd::make_float3(d.x / std::max(rad.x, 1e-4f), d.y / std::max(rad.y, 1e-4f), d.z / std::max(rad.z, 1e-4f)));
                simd::float3 rn = v3_norm(simd::make_float3(ln.x, ln.y * cp - ln.z * sp, ln.y * sp + ln.z * cp));
                float shade_v = std::clamp((ctr.y + rp.y) / 0.122f, 0.0f, 1.0f);
                push_v(ctr + rp, rn, u_code, shade_v, 0.85f + 0.15f * std::max(rn.y, 0.0f), mat);
            }
        }
        uint32_t stride = (uint32_t)(nu + 1);
        for (int j = 0; j < nv; ++j) for (int i = 0; i < nu; ++i) {
            uint32_t a = vb + j * stride + i, b = a + 1, c = a + stride, d = c + 1;
            uint32_t tris[2][3] = { { a, c, b }, { b, c, d } };
            for (int k = 0; k < 2; ++k) {
                uint32_t t_id = (uint32_t)(indices.size() / 3);
                indices.push_back(tris[k][0]); indices.push_back(tris[k][1]); indices.push_back(tris[k][2]);
                if (!feathered) continue;
                simd::float3 p0 = verts[tris[k][0]].pos_u.xyz, p1 = verts[tris[k][1]].pos_u.xyz, p2 = verts[tris[k][2]].pos_u.xyz;
                simd::float3 pc = (p0 + p1 + p2) * (1.0f / 3.0f);
                // Keep small bare zone strictly around eyes and beak root
                float d_eye = simd::length(simd::make_float3(std::fabs(pc.x) - 0.0190f, pc.y - 0.0970f, pc.z - 0.0360f));
                float d_beak = simd::length(simd::make_float3(pc.x, pc.y - 0.0915f, pc.z - 0.0485f));
                if (d_eye < 0.0044f || d_beak < 0.0062f) continue;
                float area = 0.5f * simd::length(simd::cross(p1 - p0, p2 - p0));
                if (area <= 1e-10f) continue;
                uint32_t z = force_zone;
                if (force_zone == 99u) {
                    if (pc.y > 0.084f) z = (pc.y > 0.100f || pc.z < 0.024f) ? 0u : 1u;
                    else if (pc.y < 0.062f || pc.z > 0.008f) z = 2u;
                    else z = 3u;
                }
                down_tris.push_back({ t_id, area, z });
            }
        }
    };

    auto add_tube = [&](simd::float3 p0, simd::float3 p1, float r0, float r1, int ns, float u_code) {
        simd::float3 axis = v3_norm(p1 - p0);
        simd::float3 ref = (std::fabs(axis.y) < 0.9f) ? simd::make_float3(0, 1, 0) : simd::make_float3(1, 0, 0);
        simd::float3 tx = v3_norm(simd::cross(ref, axis)), ty = v3_norm(simd::cross(axis, tx));
        uint32_t vb = (uint32_t)verts.size();
        for (int j = 0; j <= 4; ++j) {
            float t = (float)j / 4.0f;
            simd::float3 c = p0 + (p1 - p0) * t;
            float r = r0 + (r1 - r0) * t;
            for (int i = 0; i <= ns; ++i) {
                float ang = (float)i / (float)ns * 6.28318530f;
                simd::float3 n = v3_norm(tx * std::cos(ang) + ty * std::sin(ang));
                push_v(c + n * r, n, u_code, t, 0.92f, 0.0f);
            }
        }
        uint32_t st = (uint32_t)(ns + 1);
        for (int j = 0; j < 4; ++j) for (int i = 0; i < ns; ++i) {
            uint32_t a = vb + j * st + i, b = a + 1, c = a + st, d = c + 1;
            indices.push_back(a); indices.push_back(c); indices.push_back(b);
            indices.push_back(b); indices.push_back(c); indices.push_back(d);
        }
    };

    // --- PRIM 0: Chick Body + Head + Neck + Wing Buds + Beak + Slender Pinkish-Beige Legs/Toes ---
    prim_off[0] = 0u;
    // Plump cotton-ball torso
    add_ellipsoid(simd::make_float3(0.0f, 0.058f, -0.009f), simd::make_float3(0.032f, 0.029f, 0.041f), 28, 20, 0.20f, 0.0f, true, 99u, -0.14f, true);
    // Smooth plump neck bridge
    add_ellipsoid(simd::make_float3(0.0f, 0.079f,  0.015f), simd::make_float3(0.019f, 0.018f, 0.019f), 20, 14, 0.20f, 0.0f, true, 1u);
    // Large round fluffy head (NO comb, NO wattles!)
    add_ellipsoid(simd::make_float3(0.0f, 0.096f,  0.024f), simd::make_float3(0.0225f, 0.0225f, 0.0245f), 28, 20, 0.20f, 0.0f, true, 0u);
    // Tiny tucked wing buds on left & right flanks
    for (float s : { -1.0f, 1.0f }) {
        add_ellipsoid(simd::make_float3(s * 0.029f, 0.064f, -0.013f), simd::make_float3(0.010f, 0.014f, 0.023f), 16, 12, 0.20f, 0.0f, true, 4u, 0.28f);
    }
    // Cute short triangular pinkish-cream beak (single smooth upper culmen + closed lower mandible, ZERO seam!)
    add_tube(simd::make_float3(0.0f, 0.0928f, 0.0445f), simd::make_float3(0.0f, 0.0890f, 0.0568f), 0.0052f, 0.0007f, 14, 0.62f);
    add_tube(simd::make_float3(0.0f, 0.0895f, 0.0445f), simd::make_float3(0.0f, 0.0884f, 0.0548f), 0.0038f, 0.0006f, 10, 0.62f);
    // Delicate pinkish-beige legs & 3 front + 1 rear toes with rounded ankle/hock joints resting cleanly at y = 0.0
    for (float s : { -1.0f, 1.0f }) {
        simd::float3 hip = simd::make_float3(s * 0.017f, 0.040f, -0.009f);
        simd::float3 hock = simd::make_float3(s * 0.017f, 0.024f, -0.013f);
        simd::float3 ank = simd::make_float3(s * 0.016f, 0.0032f, -0.003f);
        add_tube(hip, hock, 0.0040f, 0.0028f, 10, 0.85f);
        add_tube(hock, ank, 0.0028f, 0.0025f, 10, 0.85f);
        add_ellipsoid(hock, simd::make_float3(0.0030f, 0.0030f, 0.0030f), 8, 6, 0.85f, 0.0f, false, 0u);
        add_ellipsoid(ank,  simd::make_float3(0.0028f, 0.0024f, 0.0028f), 8, 6, 0.85f, 0.0f, false, 0u);
        // 3 front toes + 1 rear hallux grounded on y = 0.0016
        add_tube(ank, simd::make_float3(s * 0.016f, 0.0016f,  0.020f), 0.0021f, 0.0010f, 8, 0.85f);
        add_tube(ank, simd::make_float3(s * 0.026f, 0.0016f,  0.014f), 0.0019f, 0.0009f, 8, 0.85f);
        add_tube(ank, simd::make_float3(s * 0.007f, 0.0016f,  0.013f), 0.0019f, 0.0009f, 8, 0.85f);
        add_tube(ank, simd::make_float3(s * 0.015f, 0.0018f, -0.013f), 0.0017f, 0.0008f, 8, 0.85f);
    }
    prim_cnt[0] = (uint32_t)indices.size() - prim_off[0];

    // --- PRIM 1: Empty (chicks have ZERO adult tail blades!) ---
    prim_off[1] = (uint32_t)indices.size();
    prim_cnt[1] = 0u;

    // --- PRIM 2: Cute Glossy Jet-Black Expressive Chick Eyes (recessed with natural proportion) ---
    prim_off[2] = (uint32_t)indices.size();
    for (float s : { -1.0f, 1.0f }) {
        add_ellipsoid(simd::make_float3(s * 0.0188f, 0.0970f, 0.0360f), simd::make_float3(0.0038f, 0.0038f, 0.0038f), 16, 12, 0.50f, 2.0f, false, 0u);
    }
    prim_cnt[2] = (uint32_t)indices.size() - prim_off[2];

    // --- 4. Stratified Area-Weighted 14,000 LOD0 + 3,500 LOD1 Golden Down Anchors & Preds ---
    out_anchors.clear(); out_preds.clear();
    if (down_tris.empty()) { out_n0 = out_n1 = 0u; return; }
    std::vector<float> cdf(down_tris.size());
    float acc = 0.0f;
    for (size_t i = 0; i < down_tris.size(); ++i) { acc += down_tris[i].area; cdf[i] = acc; }

    auto sample_down = [&](uint32_t count, uint32_t seed_base, float scale_m) {
        for (uint32_t k = 0; k < count; ++k) {
            float rt = ((float)k + av_hash01(k * 73u + 17u, seed_base)) / (float)count * acc;
            auto it = std::lower_bound(cdf.begin(), cdf.end(), rt);
            size_t ti = (size_t)std::min<ptrdiff_t>(std::max<ptrdiff_t>(0, it - cdf.begin()), (ptrdiff_t)down_tris.size() - 1);
            const auto& tr = down_tris[ti];
            float r1 = av_hash01(k * 131u + 19u, seed_base ^ 0x9E3779B9u);
            float r2 = av_hash01(k * 197u + 41u, seed_base ^ 0x85EBCA6Bu);
            float sq = std::sqrt(r1), bu = 1.0f - sq, bv = r2 * sq, bw = std::max(0.0f, 1.0f - bu - bv);
            uint32_t i0 = indices[tr.tri_id * 3u + 0u], i1 = indices[tr.tri_id * 3u + 1u], i2 = indices[tr.tri_id * 3u + 2u];
            simd::float3 p = verts[i0].pos_u.xyz * bw + verts[i1].pos_u.xyz * bu + verts[i2].pos_u.xyz * bv;
            simd::float3 n = v3_norm(verts[i0].nrm_v.xyz * bw + verts[i1].nrm_v.xyz * bu + verts[i2].nrm_v.xyz * bv);

            // Soft natural backward-downward flow + fluffy outward lift (higher on silhouette halo)
            simd::float3 flow_d = (tr.zone == 4u) ? simd::make_float3(0.0f, -0.35f, -0.92f)
                                : ((p.y > 0.086f) ? simd::make_float3(0.0f, -0.25f, -0.95f) : simd::make_float3(0.0f, -0.45f, -0.88f));
            simd::float3 tang = v3_norm(flow_d - n * simd::dot(flow_d, n));
            bool is_halo = (av_hash01(k * 257u + 5u, seed_base + 99u) < 0.14f);
            uint32_t zone_out = is_halo ? 5u : tr.zone;
            float base_len = (p.y > 0.086f) ? 0.0092f : 0.0124f;
            float base_wid = (p.y > 0.086f) ? 0.0080f : 0.0105f;
            if (is_halo) { base_len *= 1.15f; base_wid *= 1.05f; }
            float lift_v = (tr.zone == 4u) ? 0.36f : (is_halo ? 0.92f : (0.56f + 0.24f * av_hash01(k * 311u, seed_base + 3u)));

            AnchorT a;
            a.tri_id = tr.tri_id; a.bary_u = bu; a.bary_v = bv;
            a.scale = (0.85f + 0.30f * av_hash01(k * 251u + 83u, seed_base + 7u)) * scale_m;
            a.pitch = lift_v;
            a.yaw = (av_hash01(k * 389u + 29u, seed_base + 37u) * 2.0f - 1.0f) * 0.45f;
            a.zone_id = zone_out;
            a.seed = av_pcg32(k * 1664525u + zone_out * 1013904223u + seed_base);
            out_anchors.push_back(a);
            out_preds.push_back({ simd::make_float4(tang.x, tang.y, tang.z, base_len),
                                  simd::make_float4(lift_v, 0.22f, base_wid, 0.28f) });
        }
    };
    sample_down(target_n0, 2026u, 1.0f);
    sample_down(target_n1, 2026u ^ 0x517CC1B7u, 1.55f);
    out_n0 = target_n0;
    out_n1 = target_n1;
}
