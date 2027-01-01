// =============================================================================
// FaunaForm-DL + Neural Groom v3 — Unified Binary Loader & GPU Structs
// Direct reuse of faunaform_host_io.hpp (zero struct duplication).
// Strict header bounds, exact file-size check, index bounds, and std::isfinite.
// License: MIT / Apache-2.0.
// =============================================================================
#pragma once

#include "faunaform_host_io.hpp"
#include <cstring>

static constexpr uint32_t kGroomUnifiedMagic = 0x55475633u; // "UGV3"
static constexpr uint32_t kMinGroomWeights   = 11550u;
static constexpr uint32_t kMaxGroomWeights   = 250000u;
static constexpr uint32_t kMaxUnifiedTracts  = 16384u;

static constexpr uint32_t kGroomFlagNeuralV3    = 4u;
static constexpr uint32_t kGroomFlagNeuralField = 8u;
static constexpr uint32_t kGroomFlagNeuralDyn   = 16u;
static constexpr uint32_t kGroomFlagNeuralLight = 32u;
static constexpr uint32_t kGroomFlagBuriedRoot  = 64u;
static constexpr uint32_t kGroomFlagNnetDetail  = 128u;

static constexpr uint32_t kNnetMagic       = 0x54454E4Eu; // "NNET"
static constexpr uint32_t kNnetVersion     = 1u;
static constexpr uint32_t kNnetTotalWords  = 712u;
static constexpr uint32_t kNnetBundleBytes = kNnetTotalWords * 4u; // 2,848 B
static constexpr uint32_t kNnetSlotCount   = 3u;

struct LoadedNnetBank {
    std::vector<uint32_t> words; // 3 * 712 = 2,136 u32 (8,544 B = 8.34 KB)
};

static inline uint32_t nnet_crc32_ieee(const uint8_t* data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc & 1u) ? ((crc >> 1u) ^ 0xEDB88320u) : (crc >> 1u);
        }
    }
    return ~crc;
}

static inline bool nnet_fp16_is_finite(uint16_t h) {
    return (h & 0x7C00u) != 0x7C00u;
}

static inline bool load_single_nnet_bin(const std::string& path, uint32_t* dst_words) {
    std::error_code ec;
    const uint64_t sz = std::filesystem::file_size(path, ec);
    if (ec || sz != kNnetBundleBytes) {
        std::cerr << "Invalid .nnet size (" << sz << " != " << kNnetBundleBytes << "): " << path << "\n";
        return false;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::cerr << "Cannot open .nnet: " << path << "\n"; return false; }
    std::vector<uint8_t> raw(kNnetBundleBytes);
    f.read(reinterpret_cast<char*>(raw.data()), kNnetBundleBytes);
    if (!f) { std::cerr << "Truncated .nnet read: " << path << "\n"; return false; }

    uint32_t w[kNnetTotalWords];
    std::memcpy(w, raw.data(), kNnetBundleBytes);
    if (w[0] != kNnetMagic || w[1] != kNnetVersion) {
        std::cerr << "Invalid .nnet magic/version: " << path << "\n";
        return false;
    }
    const uint32_t calc_crc = nnet_crc32_ieee(raw.data() + 16u, kNnetBundleBytes - 16u);
    if (w[3] != calc_crc) {
        std::cerr << "Invalid .nnet CRC32: " << path << "\n";
        return false;
    }
    if (w[4] != 16u || w[5] != 32u || w[6] != 8u || w[7] < 2u || w[7] > 3u ||
        w[8] != 112u || w[9] != 684u || w[10] != 520u || w[11] != kNnetTotalWords) {
        std::cerr << "Invalid .nnet header geometry bounds: " << path << "\n";
        return false;
    }
    for (uint32_t i = 12u; i < 16u; ++i) {
        float fv = 0.0f;
        std::memcpy(&fv, &w[i], sizeof(float));
        if (!std::isfinite(fv)) { std::cerr << "Non-finite .nnet header float: " << path << "\n"; return false; }
    }
    for (uint32_t i = 464u; i < kNnetTotalWords; ++i) {
        if (!nnet_fp16_is_finite((uint16_t)(w[i] & 0xFFFFu)) ||
            !nnet_fp16_is_finite((uint16_t)(w[i] >> 16u))) {
            std::cerr << "Non-finite .nnet FP16 payload word " << i << ": " << path << "\n";
            return false;
        }
    }
    std::memcpy(dst_words, w, kNnetBundleBytes);
    return true;
}

static inline bool load_nnet_bank_bin(
    const std::string& skin_p, const std::string& feather_p, const std::string& podo_p, LoadedNnetBank& out
) {
    out.words.assign(kNnetSlotCount * kNnetTotalWords, 0u);
    return load_single_nnet_bin(skin_p,    out.words.data() + 0u * kNnetTotalWords) &&
           load_single_nnet_bin(feather_p, out.words.data() + 1u * kNnetTotalWords) &&
           load_single_nnet_bin(podo_p,    out.words.data() + 2u * kNnetTotalWords);
}

struct UnifiedTractAnchorGPU {
    simd::uint4  tri_verts_layer;
    simd::float4 bary_bury;
    simd::float4 local_dir_arch;
    simd::float4 len_wid_flex_jit;
    simd::float4 canon_u;
    simd::float4 uv_v_meta;
};

struct UnifiedTractOutGPU {
    simd::float4 root_len;
    simd::float4 spine_wid;
    simd::float4 bn_arch;
    simd::float4 disp_bury;
    simd::float4 canon_u;
    simd::float4 uv_v_meta;
    simd::float4 light_res_en;
    simd::float4 pad0;
};

struct UnifiedGroomUniformsGPU {
    simd::float4x4 view_proj;
    simd::float4   cam_pos_exp;
    simd::float4   light_dir_sun;
    simd::float4   fill_dir_amb;
    simd::float4   wind_time;
    simd::float4   bone_vel_rot;
    simd::float4   eye_left;
    simd::float4   eye_right;
    simd::float4   shell_ctrl;
    simd::float4   neural_gains;
    simd::uint4    counts;
};

struct GroomUnifiedHeader {
    uint32_t magic, version, num_groom_weights, num_tracts;
    uint32_t shell_count, pad0, pad1, pad2;
    float    eye_left[4];
    float    eye_right[4];
    float    shell_params[4];
    float    tract_gains[4];
};

struct LoadedGroomUnified {
    GroomUnifiedHeader hdr{};
    std::vector<float> groom_weights;
    std::vector<UnifiedTractAnchorGPU> anchors;
};

static inline bool load_groom_unified_bin(
    const std::string& path, uint32_t max_adult_verts, LoadedGroomUnified& out
) {
    std::error_code ec;
    const uint64_t actual_size = std::filesystem::file_size(path, ec);
    if (ec || actual_size < sizeof(GroomUnifiedHeader) || actual_size > kMaxSceneBytes) {
        std::cerr << "Invalid groom unified binary size: " << path << "\n";
        return false;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::cerr << "Cannot open groom unified binary: " << path << "\n"; return false; }

    GroomUnifiedHeader& h = out.hdr;
    f.read(reinterpret_cast<char*>(&h), sizeof(GroomUnifiedHeader));
    if (!f || h.magic != kGroomUnifiedMagic || h.version != 1u) {
        std::cerr << "Invalid GroomUnified magic/version\n";
        return false;
    }
    if (h.num_groom_weights < kMinGroomWeights || h.num_groom_weights > kMaxGroomWeights ||
        h.num_tracts == 0u || h.num_tracts > kMaxUnifiedTracts || h.shell_count == 0u || h.shell_count > 32u) {
        std::cerr << "GroomUnified header counts out of bounds\n";
        return false;
    }
    const uint64_t expected_bytes =
        sizeof(GroomUnifiedHeader) +
        (uint64_t)h.num_groom_weights * sizeof(float) +
        (uint64_t)h.num_tracts * sizeof(UnifiedTractAnchorGPU);
    if (expected_bytes != actual_size) {
        std::cerr << "GroomUnified size mismatch: expected " << expected_bytes << " got " << actual_size << "\n";
        return false;
    }

    out.groom_weights.resize(h.num_groom_weights);
    out.anchors.resize(h.num_tracts);
    f.read(reinterpret_cast<char*>(out.groom_weights.data()), out.groom_weights.size() * sizeof(float));
    f.read(reinterpret_cast<char*>(out.anchors.data()), out.anchors.size() * sizeof(UnifiedTractAnchorGPU));
    if (!f) { std::cerr << "Truncated GroomUnified binary read\n"; return false; }

    for (float w : out.groom_weights) {
        if (!std::isfinite(w)) { std::cerr << "Non-finite Groom v3 weight\n"; return false; }
    }
    for (int k = 0; k < 4; ++k) {
        if (!std::isfinite(h.eye_left[k]) || !std::isfinite(h.eye_right[k]) ||
            !std::isfinite(h.shell_params[k]) || !std::isfinite(h.tract_gains[k])) {
            std::cerr << "Non-finite GroomUnified header float\n";
            return false;
        }
    }
    for (const auto& a : out.anchors) {
        if (a.tri_verts_layer.x >= max_adult_verts ||
            a.tri_verts_layer.y >= max_adult_verts ||
            a.tri_verts_layer.z >= max_adult_verts) {
            std::cerr << "UnifiedTractAnchor triangle vertex out of bounds\n";
            return false;
        }
        if (!is_finite_f4(a.bary_bury) || !is_finite_f4(a.local_dir_arch) ||
            !is_finite_f4(a.len_wid_flex_jit) || !is_finite_f4(a.canon_u) ||
            !is_finite_f4(a.uv_v_meta)) {
            std::cerr << "Non-finite UnifiedTractAnchor field\n";
            return false;
        }
    }
    return true;
}

static inline simd::float4x4 ug_look_at(simd::float3 eye, simd::float3 center, simd::float3 up) {
    simd::float3 f = simd::normalize(center - eye);
    simd::float3 s = simd::normalize(simd::cross(f, up));
    simd::float3 u = simd::cross(s, f);
    simd::float4x4 m = matrix_identity_float4x4;
    m.columns[0] = simd::make_float4(s.x, u.x, -f.x, 0.0f);
    m.columns[1] = simd::make_float4(s.y, u.y, -f.y, 0.0f);
    m.columns[2] = simd::make_float4(s.z, u.z, -f.z, 0.0f);
    m.columns[3] = simd::make_float4(-simd::dot(s, eye), -simd::dot(u, eye), simd::dot(f, eye), 1.0f);
    return m;
}

static inline simd::float4x4 ug_perspective(float fov_y_rad, float aspect, float zn, float zf) {
    float ys = 1.0f / std::tan(fov_y_rad * 0.5f);
    float xs = ys / aspect;
    float zs = zf / (zn - zf);
    simd::float4x4 m{};
    m.columns[0] = simd::make_float4(xs, 0.0f, 0.0f, 0.0f);
    m.columns[1] = simd::make_float4(0.0f, ys, 0.0f, 0.0f);
    m.columns[2] = simd::make_float4(0.0f, 0.0f, zs, -1.0f);
    m.columns[3] = simd::make_float4(0.0f, 0.0f, zn * zs, 0.0f);
    return m;
}

static inline void ug_blit_rgba(
    std::vector<uint8_t>& dst, uint32_t dw, uint32_t dh,
    const std::vector<uint8_t>& src, uint32_t sw, uint32_t sh,
    uint32_t ox, uint32_t oy, bool border
) {
    if (src.size() < (size_t)sw * sh * 4u || dst.size() < (size_t)dw * dh * 4u) return;
    for (uint32_t y = 0; y < sh && oy + y < dh; ++y) {
        for (uint32_t x = 0; x < sw && ox + x < dw; ++x) {
            bool is_b = border && (x < 2u || y < 2u || x + 2u >= sw || y + 2u >= sh);
            size_t di = ((size_t)(oy + y) * dw + (ox + x)) * 4u;
            size_t si = ((size_t)y * sw + x) * 4u;
            if (is_b) { dst[di] = 220; dst[di+1] = 215; dst[di+2] = 205; dst[di+3] = 255; }
            else { std::memcpy(&dst[di], &src[si], 4u); }
        }
    }
}

struct UnifiedDraw {
    uint32_t     species_idx, enable_shape_dna, enable_psd, enable_skinning;
    float        world_x, viz_mode, shadow_radius, tract_scale;
    uint32_t     use_chick_base, groom_flags;
    simd::float4 pose0, pose1, pose2;
    simd::float4 wind_time;
    simd::float4 bone_vel_rot;
    float        nnet_strength, nnet_mip_fade;
};
