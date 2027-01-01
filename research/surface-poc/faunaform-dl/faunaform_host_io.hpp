// =============================================================================
// FaunaForm-DL v1 — Validated Binary Scene Loader & GPU Structs (C++23 / ObjC++)
// Strict header bounds, exact file-size check, index/joint bounds, and
// std::isfinite verification on all MLP weights, vertices, and skin matrices.
// License: MIT / Apache-2.0.
// =============================================================================
#pragma once

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <simd/simd.h>
#include <string>
#include <vector>

static constexpr uint32_t kShotW = 1280u;
static constexpr uint32_t kShotH = 960u;
static constexpr uint32_t kSceneMagic = 0x46465343u; // "FFSC"
static constexpr uint32_t kMinMlpWeights = 9052u;
static constexpr uint32_t kMaxMlpWeights = 1000000u;
static constexpr uint32_t kMaxVerts = 2000000u;
static constexpr uint32_t kMaxIndices = 6000000u;
static constexpr uint32_t kMaxChickVerts = 500000u;
static constexpr uint32_t kMaxChickIndices = 1500000u;
static constexpr uint32_t kMaxBones = 256u;
static constexpr uint32_t kMaxSpecies = 64u;
static constexpr uint64_t kMaxSceneBytes = 512ull * 1024ull * 1024ull;

struct CanonicalVertGPU {
    simd::float4 pos_u, nrm_v, zone_prim, region_mask;
    simd::uint4  joints;
    simd::float4 weights;
};

struct DeformedVertGPU {
    simd::float4 pos_u, nrm_v, color0_prim, canon_psdmag;
};

struct NeuralEvalUniformsGPU {
    uint32_t     num_verts, enable_shape_dna, enable_psd, enable_skinning;
    simd::float4 dna0, dna1, dna2;
    simd::float4 pose0, pose1, pose2, psd_gains;
};

struct RenderUniformsGPU {
    simd::float4x4 view_proj;
    simd::float4x4 inv_view_proj;
    simd::float4   cam_pos_exp;
    simd::float4   light_dir_sun;
    simd::float4   fill_dir_amb;
    simd::float4   mat_tint_scale;
    simd::float4   optics_params;
    simd::float4   viz_params;
    simd::float4   shadow0, shadow1, shadow2, shadow3;
};

struct SpeciesSceneSpec {
    simd::float4 dna0, dna1, dna2, psd_gains, mat_tint_scale, optics_params;
};

struct SceneHeader {
    uint32_t magic, version, num_verts, num_indices;
    uint32_t num_weights, num_bones, num_species, chick_verts;
    uint32_t chick_indices, pad0, pad1, pad2;
};

struct LoadedFaunaScene {
    SceneHeader hdr{};
    std::vector<SpeciesSceneSpec> specs;
    std::vector<CanonicalVertGPU> verts;
    std::vector<uint32_t> indices;
    std::vector<float> weights;
    std::vector<simd::float4x4> skin_idle;
    std::vector<simd::float4x4> skin_atk;
    std::vector<CanonicalVertGPU> chick_verts;
    std::vector<uint32_t> chick_indices;
};

static inline bool is_finite_f4(simd::float4 v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) && std::isfinite(v.w);
}

static inline bool is_finite_mat4(const simd::float4x4& m) {
    return is_finite_f4(m.columns[0]) && is_finite_f4(m.columns[1]) &&
           is_finite_f4(m.columns[2]) && is_finite_f4(m.columns[3]);
}

static inline bool validate_verts(const std::vector<CanonicalVertGPU>& vs, uint32_t num_bones, bool check_joints) {
    for (const auto& v : vs) {
        if (!is_finite_f4(v.pos_u) || !is_finite_f4(v.nrm_v) ||
            !is_finite_f4(v.zone_prim) || !is_finite_f4(v.region_mask) ||
            !is_finite_f4(v.weights)) {
            return false;
        }
        if (check_joints) {
            if (v.joints.x >= num_bones || v.joints.y >= num_bones ||
                v.joints.z >= num_bones || v.joints.w >= num_bones) {
                return false;
            }
        }
    }
    return true;
}

static inline bool load_fauna_scene_bin(const std::string& path, LoadedFaunaScene& out) {
    std::error_code ec;
    const uint64_t actual_size = std::filesystem::file_size(path, ec);
    if (ec || actual_size < sizeof(SceneHeader) || actual_size > kMaxSceneBytes) {
        std::cerr << "Invalid scene file size: " << path << "\n";
        return false;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::cerr << "Cannot open scene binary: " << path << "\n"; return false; }

    SceneHeader& h = out.hdr;
    f.read(reinterpret_cast<char*>(&h), sizeof(SceneHeader));
    if (!f || h.magic != kSceneMagic || h.version != 1u) {
        std::cerr << "Invalid FaunaForm scene magic/version\n";
        return false;
    }
    if (h.num_species < 4u || h.num_species > kMaxSpecies ||
        h.num_verts == 0u || h.num_verts > kMaxVerts ||
        h.num_indices < 3u || h.num_indices > kMaxIndices || (h.num_indices % 3u) != 0u ||
        h.chick_verts == 0u || h.chick_verts > kMaxChickVerts ||
        h.chick_indices < 3u || h.chick_indices > kMaxChickIndices || (h.chick_indices % 3u) != 0u ||
        h.num_bones == 0u || h.num_bones > kMaxBones ||
        h.num_weights < kMinMlpWeights || h.num_weights > kMaxMlpWeights) {
        std::cerr << "Scene header counts out of valid bounds\n";
        return false;
    }

    const uint64_t expected_bytes =
        sizeof(SceneHeader) +
        (uint64_t)h.num_species * sizeof(SpeciesSceneSpec) +
        (uint64_t)h.num_verts * sizeof(CanonicalVertGPU) +
        (uint64_t)h.num_indices * sizeof(uint32_t) +
        (uint64_t)h.num_weights * sizeof(float) +
        (uint64_t)h.num_bones * sizeof(simd::float4x4) * 2ull +
        (uint64_t)h.chick_verts * sizeof(CanonicalVertGPU) +
        (uint64_t)h.chick_indices * sizeof(uint32_t);
    if (expected_bytes != actual_size) {
        std::cerr << "Scene file size mismatch: expected " << expected_bytes << " got " << actual_size << "\n";
        return false;
    }

    out.specs.resize(h.num_species);
    out.verts.resize(h.num_verts);
    out.indices.resize(h.num_indices);
    out.weights.resize(h.num_weights);
    out.skin_idle.resize(h.num_bones);
    out.skin_atk.resize(h.num_bones);
    out.chick_verts.resize(h.chick_verts);
    out.chick_indices.resize(h.chick_indices);

    f.read(reinterpret_cast<char*>(out.specs.data()), out.specs.size() * sizeof(SpeciesSceneSpec));
    f.read(reinterpret_cast<char*>(out.verts.data()), out.verts.size() * sizeof(CanonicalVertGPU));
    f.read(reinterpret_cast<char*>(out.indices.data()), out.indices.size() * sizeof(uint32_t));
    f.read(reinterpret_cast<char*>(out.weights.data()), out.weights.size() * sizeof(float));
    f.read(reinterpret_cast<char*>(out.skin_idle.data()), out.skin_idle.size() * sizeof(simd::float4x4));
    f.read(reinterpret_cast<char*>(out.skin_atk.data()), out.skin_atk.size() * sizeof(simd::float4x4));
    f.read(reinterpret_cast<char*>(out.chick_verts.data()), out.chick_verts.size() * sizeof(CanonicalVertGPU));
    f.read(reinterpret_cast<char*>(out.chick_indices.data()), out.chick_indices.size() * sizeof(uint32_t));
    if (!f) { std::cerr << "Truncated scene binary read\n"; return false; }

    for (const auto& sp : out.specs) {
        if (!is_finite_f4(sp.dna0) || !is_finite_f4(sp.dna1) || !is_finite_f4(sp.dna2) ||
            !is_finite_f4(sp.psd_gains) || !is_finite_f4(sp.mat_tint_scale) || !is_finite_f4(sp.optics_params)) {
            std::cerr << "Non-finite value in SpeciesSceneSpec\n";
            return false;
        }
    }
    for (float w : out.weights) {
        if (!std::isfinite(w)) { std::cerr << "Non-finite MLP weight in scene\n"; return false; }
    }
    for (uint32_t idx : out.indices) {
        if (idx >= h.num_verts) { std::cerr << "Adult triangle index out of bounds\n"; return false; }
    }
    for (uint32_t idx : out.chick_indices) {
        if (idx >= h.chick_verts) { std::cerr << "Chick triangle index out of bounds\n"; return false; }
    }
    for (const auto& m : out.skin_idle) { if (!is_finite_mat4(m)) { std::cerr << "Non-finite idle skin mat\n"; return false; } }
    for (const auto& m : out.skin_atk)  { if (!is_finite_mat4(m)) { std::cerr << "Non-finite atk skin mat\n"; return false; } }
    if (!validate_verts(out.verts, h.num_bones, true) || !validate_verts(out.chick_verts, h.num_bones, false)) {
        std::cerr << "Invalid vertex float or out-of-bounds joint index\n";
        return false;
    }
    return true;
}
