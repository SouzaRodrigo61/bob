// Plumb GPU Groom v3 — 1:1 Silhouette Deformation + 86-Plume Dense Tail + SIREN Micro-MLP (229 KB CC0)
// Exact C++23 port of approved Clay V2.3 (rooster_silhouette.py, rooster_tail_v2.py, approach_c_neural_mlp.py).
// Runs in < 15 ms at startup; zero runtime GPU overhead. License: MIT / Apache-2.0.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <simd/simd.h>
#include <string>
#include <vector>

struct SirenAnchorPred {
    simd::float4 flow_len;       // xyz = glTF Y-up tangent flow, w = length_m
    simd::float4 lay_curv_wid_c; // x = laydown_rad, y = curv, z = width_m, w = clump
};

static inline float v3_smoothstep(float e0, float e1, float x) {
    float sp = (std::fabs(e1 - e0) < 1e-8f) ? 1e-8f : (e1 - e0);
    float t = std::clamp((x - e0) / sp, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
static inline float v3_gauss(float x, float mu, float sig) {
    float d = (x - mu) / std::max(sig, 1e-8f);
    return std::exp(-0.5f * d * d);
}
static inline simd::float3 v3_norm(simd::float3 v) {
    float l = simd::length(v);
    return (l > 1e-8f) ? (v / l) : simd::make_float3(0, 1, 0);
}

// Group IDs matching GLB skin joint names
enum RoosterBoneGroup : uint8_t {
    BG_OTHER = 0, BG_HEAD = 1, BG_NECK = 2, BG_WING_L = 3, BG_WING_R = 4,
    BG_THIGH_L = 5, BG_THIGH_R = 6, BG_LEG_L = 7, BG_LEG_R = 8, BG_TOE_L = 9, BG_TOE_R = 10,
    BG_SPINE = 11, BG_TAIL = 12
};

static inline uint8_t classify_joint_name(const std::string& n) {
    if (n == "head") return BG_HEAD;
    if (n == "neck_01" || n == "neck_02") return BG_NECK;
    if (n == "wing_l_shoulder" || n == "wing_l_elbow" || n == "wing_l_wrist") return BG_WING_L;
    if (n == "wing_r_shoulder" || n == "wing_r_elbow" || n == "wing_r_wrist") return BG_WING_R;
    if (n == "leg_l_thigh") return BG_THIGH_L;
    if (n == "leg_r_thigh") return BG_THIGH_R;
    if (n == "leg_l_toe") return BG_TOE_L;
    if (n == "leg_r_toe") return BG_TOE_R;
    if (n == "leg_l_tarsus" || n == "leg_l_shin") return BG_LEG_L;
    if (n == "leg_r_tarsus" || n == "leg_r_shin") return BG_LEG_R;
    if (n == "spine_01" || n == "spine_02" || n == "pelvis") return BG_SPINE;
    if (n == "tail_01" || n == "tail_02") return BG_TAIL;
    return BG_OTHER;
}

// Exact port of apply_rooster_silhouette_v2 (operates in Blender Z-up: x=x, y=-z, z=y, then converts back!)
template <typename VertT>
static inline void apply_rooster_silhouette_v3(std::vector<VertT>& verts, const std::vector<uint8_t>& groups,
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

        // 1. Legs: shorten ~20%, thicken ~28%
        const float leg_shorten = 0.024f;
        z -= leg_shorten * v3_smoothstep(0.012f, 0.128f, vz);
        if ((is_leg_l || is_leg_r) && !is_toe && vz > 0.008f && vz < 0.125f) {
            float ss = is_leg_l ? 1.0f : -1.0f;
            float cx = ss * 0.041f, cy = 0.019f;
            // Smooth uniform radial thickening (keeps spur base 100% welded, ZERO hole behind tarsus!)
            float sc = 1.24f;
            x = cx + (x - cx) * sc; y = cy + (y - cy) * sc;
        }
        if (is_toe) {
            float ss = is_leg_l ? 1.0f : -1.0f;
            z *= 1.24f; x = ss * 0.042f + (x - ss * 0.042f) * 1.14f;
        }

        // 2. Body: barrel chest + deep rounded belly + plump thighs
        if (!is_head) {
            float w_ch = v3_smoothstep(0.02f, -0.14f, vy) * v3_gauss(vz, 0.250f, 0.072f);
            y -= 0.020f * w_ch; x *= (1.0f + 0.18f * w_ch);
            float w_bl = v3_gauss(vy, -0.040f, 0.105f) * v3_smoothstep(0.285f, 0.165f, vz) * v3_smoothstep(0.112f, 0.152f, vz);
            z -= 0.024f * w_bl; x *= (1.0f + 0.16f * w_bl);
            if (is_thigh) {
                float w_th = v3_smoothstep(0.115f, 0.185f, vz);
                float cx_t = (x >= 0.0f ? 1.0f : -1.0f) * 0.046f;
                x = cx_t + (x - cx_t) * (1.0f + 0.24f * w_th);
                y = 0.010f + (y - 0.010f) * (1.0f + 0.22f * w_th);
                z -= 0.010f * w_th;
            }
            // 3. Neck: +24% thicker base, soft nape bridge
            float w_nk = v3_gauss(vz, 0.335f, 0.048f) * v3_smoothstep(0.415f, 0.380f, vz) * v3_smoothstep(-0.02f, -0.10f, vy);
            x *= (1.0f + 0.24f * w_nk); y = -0.130f + (y + 0.130f) * (1.0f + 0.20f * w_nk);
            float w_np = v3_gauss(vz, 0.315f, 0.036f) * v3_gauss(vy, -0.085f, 0.045f);
            z += 0.018f * w_np; y += 0.012f * w_np;
        }

        // 4. Wings: compact, 100% flush against torso
        if (is_wing) {
            float wy_r = v3_smoothstep(0.005f, 0.195f, vy);
            float w_sh = v3_smoothstep(0.030f, -0.085f, vy);
            y -= 0.084f * std::pow(wy_r, 1.12f);
            x *= (0.84f - 0.07f * w_sh - 0.12f * wy_r);
            z -= 0.024f * v3_smoothstep(0.250f, 0.312f, vz) + 0.022f * std::pow(wy_r, 1.2f);
        }

        // 5. Head: stout curved beak, meatier comb, teardrop wattles, recessed eye + lid rim
        if (is_head) {
            float w_bz = v3_smoothstep(0.398f, 0.412f, vz) * v3_smoothstep(0.448f, 0.436f, vz);
            float wb = v3_smoothstep(-0.166f, -0.215f, vy) * w_bz;
            if (wb > 1e-4f) {
                y += 0.0235f * wb;
                float w_base = (1.0f - 0.35f * wb) * w_bz * v3_smoothstep(-0.164f, -0.178f, vy);
                x *= (1.0f + 0.34f * w_base);
                float zm = 0.422f - leg_shorten;
                // Gently close lower mandible into upper mandible -> stout, cleanly closed curved beak!
                float lower_pull = v3_smoothstep(0.421f, 0.413f, vz) * v3_smoothstep(-0.168f, -0.192f, vy);
                z = zm + (z - zm) * (1.0f + 0.18f * w_base) - 0.0046f * std::pow(wb, 1.8f) + 0.0028f * lower_pull;
            }
            float wc = v3_smoothstep(0.442f, 0.456f, vz);
            if (wc > 1e-4f) {
                float tc = std::clamp((vz - 0.446f) / 0.060f, 0.0f, 1.0f);
                x *= (1.0f + wc * (0.55f - 0.25f * tc));
                z -= 0.0040f * wc * (0.4f + 0.6f * tc);
            }
            float ww = v3_smoothstep(0.410f, 0.388f, vz) * v3_smoothstep(-0.140f, -0.154f, vy);
            if (ww > 1e-4f) {
                float td = std::clamp((0.408f - vz) / 0.040f, 0.08f, 0.92f);
                x *= (1.0f + 0.46f * ww * std::sin(3.14159265f * td));
                y = -0.160f + (y + 0.160f) * (1.0f + 0.28f * ww);
                z -= 0.0045f * std::pow(ww, 1.3f);
            }
            if (is_eye) x -= (x >= 0.0f ? 1.0f : -1.0f) * 0.0028f;
            else {
                float de = std::hypot(vy + 0.155f, vz - 0.432f);
                float ring = v3_gauss(de, 0.0085f, 0.0035f) * v3_smoothstep(0.012f, 0.020f, std::fabs(vx));
                x += (vx >= 0.0f ? 1.0f : -1.0f) * (0.0018f * ring);
            }
            y -= 0.008f;
        }
        bl[i] = simd::make_float3(x, y, z);
        if (z < zmin) zmin = z;
    }
    for (size_t i = 0; i < nv; ++i) {
        float zb = bl[i].z - zmin;
        // Blender (x, y, z) -> glTF (x, z, -y)
        verts[i].pos_u.x = bl[i].x;
        verts[i].pos_u.y = zb;
        verts[i].pos_u.z = -bl[i].y;
    }
    // Recompute smooth area-weighted vertex normals for prim 0 (body) with strict bounds checks
    std::vector<simd::float3> acc(nv, simd::make_float3(0, 0, 0));
    const size_t nidx = indices.size();
    for (uint32_t t = 0; t + 2 < p0_cnt && (size_t)p0_off + t + 2 < nidx; t += 3) {
        uint32_t i0 = indices[p0_off + t], i1 = indices[p0_off + t + 1], i2 = indices[p0_off + t + 2];
        if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
        simd::float3 p0 = verts[i0].pos_u.xyz, p1 = verts[i1].pos_u.xyz, p2 = verts[i2].pos_u.xyz;
        simd::float3 fn = simd::cross(p1 - p0, p2 - p0);
        acc[i0] += fn; acc[i1] += fn; acc[i2] += fn;
    }
    for (size_t i = 0; i < nv; ++i) {
        if (simd::length(acc[i]) > 1e-8f) {
            simd::float3 n = simd::normalize(acc[i]);
            verts[i].nrm_v.x = n.x; verts[i].nrm_v.y = n.y; verts[i].nrm_v.z = n.z;
        }
    }
}

// Exact port of build_full_rooster_tail_v2: 18 rectrices + 20 sickles + 48 coverts = 86 wide cambered blades!
template <typename VertT>
static inline void append_dense_tail_v3(std::vector<VertT>& verts, std::vector<uint32_t>& indices,
                                        uint32_t& out_idx_off, uint32_t& out_idx_cnt) {
    out_idx_off = (uint32_t)indices.size();
    const simd::float3 rump = simd::make_float3(0.0f, 0.095f, 0.245f); // Blender Z-up

    auto add_blade = [&](simd::float3 root, float length, float pitch_deg, float yaw_deg,
                         float droop, float splay_x, float side_sign, float width, float camber, int n_seg, float layer_ao) {
        float pitch = pitch_deg * 0.0174532925f, yaw = yaw_deg * 0.0174532925f;
        float dy = std::cos(pitch) * std::cos(yaw), dz = std::sin(pitch), dx = std::cos(pitch) * std::sin(yaw);
        std::vector<simd::float3> pts(n_seg), tang(n_seg), side(n_seg), up(n_seg);
        for (int s = 0; s < n_seg; ++s) {
            float t = (float)s / (float)(n_seg - 1);
            pts[s] = simd::make_float3(
                root.x + length * (dx * t + splay_x * std::pow(t, 1.40f)),
                root.y + length * (dy * t + 0.20f * droop * std::pow(t, 1.45f) - 0.12f * droop * t * t * t),
                root.z + length * (dz * t - 1.24f * droop * std::pow(t, 2.05f)));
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
        auto push_v = [&](simd::float3 p_bl, simd::float3 n_bl, float u, float v, float ao_v) {
            VertT mv;
            mv.pos_u = simd::make_float4(p_bl.x, p_bl.z, -p_bl.y, u);
            mv.nrm_v = simd::make_float4(n_bl.x, n_bl.z, -n_bl.y, v);
            mv.col_mat = simd::make_float4(ao_v, 1.0f, 1.0f, 1.0f);
            verts.push_back(mv);
        };
        const float kLat[5] = { -1.0f, -0.5f, 0.0f, 0.5f, 1.0f };
        const float kArc[5] = {  0.0f,  0.75f, 1.0f, 0.75f, 0.0f };
        const float kThk[5] = {  0.35f, 1.0f, 1.0f, 1.0f, 0.35f };
        for (int face = 0; face < 2; ++face) {
            for (int s = 0; s < n_seg; ++s) {
                float t = (float)s / (float)(n_seg - 1);
                // Smoothly rounded broad feather silhouette (eliminates sawtooth triangular tips!)
                float prof = std::pow(std::max(std::sin(3.14159265f * t), 0.0f), 0.42f);
                if (s == 0) prof = 0.52f; else if (s == 1) prof = std::max(prof, 0.78f); else if (s == n_seg - 1) prof = 0.06f;
                float hw = 0.5f * width * prof, rh = width * camber * prof, th = 0.0022f * (0.35f + 0.65f * prof);
                for (int k = 0; k < 5; ++k) {
                    simd::float3 p = pts[s] + side[s] * (kLat[k] * hw) + up[s] * (kArc[k] * rh - (face ? kThk[k] * th : 0.0f));
                    simd::float3 loc_n = v3_norm(up[s] + side[s] * (kLat[k] * 0.48f));
                    simd::float3 n = v3_norm(up[s] * 0.62f + loc_n * 0.38f) * (face ? -1.0f : 1.0f);
                    push_v(p, n, (float)k * 0.25f, t, layer_ao);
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

    // 1. 18 Broad Rounded Rectrices (inner layer_ao = 0.48..0.60)
    for (int l = 0; l < 2; ++l) {
        float yo = l ? 0.009f : 0.0f, zo = l ? -0.008f : 0.004f, ls = l ? 0.94f : 1.0f, wd = l ? 0.046f : 0.048f;
        int nk = l ? 4 : 5;
        for (float side : { -1.0f, 1.0f }) for (int k = 0; k < nk; ++k) {
            float u = (float)k / (float)(nk - 1);
            simd::float3 r = rump + simd::make_float3(side*(0.005f+0.018f*u), yo+0.006f*u, zo+0.022f*(1-u)-0.020f*u);
            add_blade(r, (0.188f-0.042f*u)*ls, 54.0f-26.0f*u-3.0f*l, side*(6.0f+9.0f*u+2.5f*l), 0.42f+0.14f*(1-u), side*0.028f, side, wd, 0.12f, 9, l ? 0.58f : 0.48f);
        }
    }
    // 2. 20 Tall Wide Parabolic Sickles (outer hero sickles layer_ao = 0.78..1.00 for clear separation!)
    for (float side : { -1.0f, 1.0f }) {
        add_blade(rump + simd::make_float3(side*0.004f, -0.006f, 0.024f), 0.305f, 75.0f, side*3.0f, 1.02f, side*0.024f, side, 0.046f, 0.16f, 13, 1.00f);
        for (int k = 0; k < 4; ++k) {
            float u = (float)k / 3.0f;
            add_blade(rump + simd::make_float3(side*(0.008f+0.015f*u), -0.008f+0.009f*u, 0.022f-0.014f*u),
                      0.278f-0.042f*u, 69.0f-14.0f*u, side*(6.0f+7.0f*u), 0.92f-0.10f*u, side*(0.026f+0.012f*u), side, 0.042f-0.002f*u, 0.15f, 12, 0.94f - 0.12f * u);
        }
        for (int k = 0; k < 5; ++k) {
            float u = (float)k / 4.0f;
            add_blade(rump + simd::make_float3(side*(0.014f+0.020f*u), -0.010f+0.012f*u, 0.014f-0.022f*u),
                      0.200f-0.040f*u, 54.0f-20.0f*u, side*(8.5f+8.0f*u), 0.72f-0.08f*u, side*(0.028f+0.012f*u), side, 0.038f-0.002f*u, 0.14f, 10, 0.80f - 0.14f * u);
        }
    }
    // 3. 48 Tail-Base Coverts bridging rump into tail arch
    for (int row = 0; row < 2; ++row) for (float side : { -1.0f, 1.0f }) for (int k = 0; k < 12; ++k) {
        float u = (float)k / 11.0f, ang = (-58.0f + 120.0f * u) * 0.0174532925f, rr = 0.038f + 0.007f * row;
        simd::float3 r = rump + simd::make_float3(side*(rr*std::cos(ang)*0.85f+0.004f), -0.022f+0.014f*row, rr*std::sin(ang)*0.80f);
        add_blade(r, 0.104f-0.014f*row+0.014f*std::sin(3.14159265f*u), 42.0f*std::sin(ang)+22.0f, side*(10.0f+12.0f*std::cos(ang)),
                  0.50f+0.10f*(1-u), side*0.028f, side, 0.024f, 0.13f, 6, row ? 0.72f : 0.62f);
    }
    out_idx_cnt = (uint32_t)indices.size() - out_idx_off;
}

// Exact SIREN Micro-MLP (34 -> 160 -> 160 -> 160 -> 7, w0=1.8, 229 KB CC0) forward pass on all anchors!
template <typename VertT, typename AnchorT>
static inline bool eval_siren_mlp_v3(const std::string& weightsBinPath, const std::vector<VertT>& verts,
                                     const std::vector<uint32_t>& indices, const std::vector<AnchorT>& anchors,
                                     std::vector<SirenAnchorPred>& out_preds) {
    std::ifstream f(weightsBinPath, std::ios::binary);
    if (!f) return false;
    // Flat layout: W0(34*160) b0(160) W1(160*160) b1(160) W2(160*160) b2(160) W3(160*7) b3(7)
    std::vector<float> W0(34*160), b0(160), W1(160*160), b1(160), W2(160*160), b2(160), W3(160*7), b3(7);
    f.read((char*)W0.data(), W0.size()*4); f.read((char*)b0.data(), b0.size()*4);
    f.read((char*)W1.data(), W1.size()*4); f.read((char*)b1.data(), b1.size()*4);
    f.read((char*)W2.data(), W2.size()*4); f.read((char*)b2.data(), b2.size()*4);
    f.read((char*)W3.data(), W3.size()*4); f.read((char*)b3.data(), b3.size()*4);
    if (!f) return false;

    // Sleeker wing coverts (0 thick petals!) + plush overlapping chest/belly + fine hackles/saddle
    static const float kZoneWid[7] = { 0.0118f, 0.0235f, 0.0160f, 0.0128f, 0.0146f, 0.0225f, 0.0165f };
    const float w0 = 1.8f;
    out_preds.resize(anchors.size());
    float x[34], h0[160], h1[160], h2[160], out7[7];

    const size_t nv = verts.size(), nidx = indices.size();
    for (size_t i = 0; i < anchors.size(); ++i) {
        const auto& a = anchors[i];
        uint32_t z = std::min(a.zone_id, 6u);
        if ((size_t)a.tri_id * 3 + 2 >= nidx) {
            out_preds[i] = { simd::make_float4(0, -1, 0, 0.03f), simd::make_float4(0.05f, 0.10f, kZoneWid[z], 0.20f) };
            continue;
        }
        uint32_t i0 = indices[a.tri_id * 3 + 0], i1 = indices[a.tri_id * 3 + 1], i2 = indices[a.tri_id * 3 + 2];
        if (i0 >= nv || i1 >= nv || i2 >= nv) {
            out_preds[i] = { simd::make_float4(0, -1, 0, 0.03f), simd::make_float4(0.05f, 0.10f, kZoneWid[z], 0.20f) };
            continue;
        }
        float bw = std::max(0.0f, 1.0f - a.bary_u - a.bary_v);
        simd::float3 p_gl = verts[i0].pos_u.xyz * bw + verts[i1].pos_u.xyz * a.bary_u + verts[i2].pos_u.xyz * a.bary_v;
        simd::float3 n_gl = v3_norm(verts[i0].nrm_v.xyz * bw + verts[i1].nrm_v.xyz * a.bary_u + verts[i2].nrm_v.xyz * a.bary_v);
        // glTF Y-up -> Blender Z-up for exact SIREN feature encoding
        float pb[3] = { p_gl.x / 0.25f, (-p_gl.z) / 0.25f, (p_gl.y - 0.24f) / 0.25f };
        int idx = 0;
        for (int k = 0; k < 4; ++k) {
            float fr = (float)(1 << k) * 3.14159265f;
            x[idx++] = std::sin(fr * pb[0]); x[idx++] = std::sin(fr * pb[1]); x[idx++] = std::sin(fr * pb[2]);
            x[idx++] = std::cos(fr * pb[0]); x[idx++] = std::cos(fr * pb[1]); x[idx++] = std::cos(fr * pb[2]);
        }
        x[idx++] = n_gl.x; x[idx++] = -n_gl.z; x[idx++] = n_gl.y;
        for (uint32_t k = 0; k < 7; ++k) x[idx++] = (k == z) ? 1.0f : 0.0f;

        for (int j = 0; j < 160; ++j) { float s = b0[j]; for (int k = 0; k < 34; ++k) s += x[k] * W0[k*160 + j]; h0[j] = std::sin(s * w0); }
        for (int j = 0; j < 160; ++j) { float s = b1[j]; for (int k = 0; k < 160; ++k) s += h0[k] * W1[k*160 + j]; h1[j] = std::sin(s * w0); }
        for (int j = 0; j < 160; ++j) { float s = b2[j]; for (int k = 0; k < 160; ++k) s += h1[k] * W2[k*160 + j]; h2[j] = std::sin(s * w0); }
        for (int j = 0; j < 7; ++j)   { float s = b3[j]; for (int k = 0; k < 160; ++k) s += h2[k] * W3[k*7 + j]; out7[j] = s; }

        // Convert predicted Blender flow (fx, fy, fz) -> glTF Y-up (fx, fz, -fy), project tangent to n_gl
        simd::float3 fl = simd::make_float3(out7[0], out7[2], -out7[1]);
        fl = v3_norm(fl - n_gl * simd::dot(fl, n_gl));
        float lay = std::clamp(out7[3] * 0.25f, 0.035f, 0.095f); // 2.0 - 5.4 deg conformal laydown
        float crv = std::clamp(out7[4] * 0.50f, 0.06f, 0.16f);
        float len = std::clamp(out7[5] / 14.0f, 0.016f, 0.068f);
        float clm = std::clamp(out7[6] * 0.50f, 0.15f, 0.30f);
        out_preds[i] = { simd::make_float4(fl.x, fl.y, fl.z, len), simd::make_float4(lay, crv, kZoneWid[z], clm) };
    }
    return true;
}
