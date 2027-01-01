#pragma once
// Bob Neural Engine (.nnet v1) — Host Binary I/O, Strict Validation & CLI Parsing
// License: MIT / Apache-2.0. Header-only C++23 utility for nnet_bench_main.mm.

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace bob_nnet {

constexpr uint64_t kMaxBinaryFileBytes = 64ULL * 1024ULL * 1024ULL;
constexpr uint32_t kNNetMagicU32 = 0x54454E4Eu;
constexpr uint32_t kNNetVersion = 1u;
constexpr uint32_t kNNetHeaderBytes = 64u;
constexpr uint32_t kNNetHeaderU32 = 16u;
constexpr uint32_t kNNetMaxBytes = 65536u;

constexpr uint32_t kFlagBlock16Int8 = 1u << 0;
constexpr uint32_t kFlagHasHashGrid = 1u << 1;
constexpr uint32_t kFlagLoopedResidual = 1u << 2;
constexpr uint32_t kValidFlagsMask = kFlagBlock16Int8 | kFlagHasHashGrid | kFlagLoopedResidual;

constexpr uint32_t kExpectedInDim = 16u;
constexpr uint32_t kExpectedHiddenDim = 32u;
constexpr uint32_t kExpectedOutDim = 8u;
constexpr uint32_t kExpectedHashLevels = 4u;
constexpr uint32_t kExpectedHashEntries = 512u;
constexpr uint32_t kExpectedHashFeat = 2u;

constexpr size_t kExpectedFp32WeightBytes = 24096u;
constexpr size_t kExpectedFp16WeightBytes = 12048u;

inline uint32_t read_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8u)
         | (static_cast<uint32_t>(p[2]) << 16u)
         | (static_cast<uint32_t>(p[3]) << 24u);
}

inline uint32_t crc32_ieee(const uint8_t* data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = -(crc & 1u);
            crc = (crc >> 1u) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

inline uint32_t block16_u32_words(uint32_t rows, uint32_t cols) {
    const uint32_t num_blocks = (rows * cols) / 16u;
    return num_blocks * 4u + ((num_blocks + 1u) / 2u);
}

inline std::vector<uint8_t> read_binary_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::cerr << "ERROR: cannot open " << path << "\n";
        std::exit(1);
    }
    const std::streampos sz = f.tellg();
    if (sz == std::streampos(-1)) {
        std::cerr << "ERROR: tellg() failed for " << path << "\n";
        std::exit(1);
    }
    const long long sz_ll = static_cast<long long>(sz);
    if (sz_ll <= 0 || static_cast<uint64_t>(sz_ll) > kMaxBinaryFileBytes) {
        std::cerr << "ERROR: invalid file size (" << sz_ll << " B) for " << path
                  << " (expected 1.." << kMaxBinaryFileBytes << " B)\n";
        std::exit(1);
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz_ll));
    f.seekg(0, std::ios::beg);
    if (!f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz_ll))
        || !f.good()
        || f.gcount() != static_cast<std::streamsize>(sz_ll)) {
        std::cerr << "ERROR: failed reading " << sz_ll << " bytes from " << path << "\n";
        std::exit(1);
    }
    return buf;
}

inline void validate_nnet_blob(const std::vector<uint8_t>& blob, const std::string& path) {
    if (blob.size() < kNNetHeaderBytes || blob.size() > kNNetMaxBytes || (blob.size() % 4u) != 0u) {
        std::cerr << "ERROR: invalid .nnet size (" << blob.size() << " B) in " << path << "\n";
        std::exit(1);
    }
    const uint32_t magic          = read_u32_le(blob.data() + 0);
    const uint32_t version        = read_u32_le(blob.data() + 4);
    const uint32_t flags          = read_u32_le(blob.data() + 8);
    const uint32_t stored_crc     = read_u32_le(blob.data() + 12);
    const uint32_t in_dim         = read_u32_le(blob.data() + 16);
    const uint32_t hidden_dim     = read_u32_le(blob.data() + 20);
    const uint32_t out_dim        = read_u32_le(blob.data() + 24);
    const uint32_t loop_k         = read_u32_le(blob.data() + 28);
    const uint32_t hash_levels    = read_u32_le(blob.data() + 32);
    const uint32_t hash_entries   = read_u32_le(blob.data() + 36);
    const uint32_t hash_feat      = read_u32_le(blob.data() + 40);
    const uint32_t hash_base_res  = read_u32_le(blob.data() + 44);
    const uint32_t payload_bytes  = read_u32_le(blob.data() + 48);
    const uint32_t hash_u32_off   = read_u32_le(blob.data() + 52);
    const uint32_t mlp_u32_off    = read_u32_le(blob.data() + 56);
    const uint32_t reserved       = read_u32_le(blob.data() + 60);

    if (magic != kNNetMagicU32) {
        std::cerr << "ERROR: invalid .nnet magic 0x" << std::hex << magic << std::dec << " in " << path << "\n";
        std::exit(1);
    }
    if (version != kNNetVersion) {
        std::cerr << "ERROR: unsupported .nnet version " << version << " in " << path << "\n";
        std::exit(1);
    }
    if ((flags & ~kValidFlagsMask) != 0u
        || (flags & kFlagBlock16Int8) == 0u
        || (flags & kFlagHasHashGrid) == 0u
        || (flags & kFlagLoopedResidual) == 0u) {
        std::cerr << "ERROR: invalid .nnet flags 0x" << std::hex << flags << std::dec << " in " << path << "\n";
        std::exit(1);
    }
    const uint32_t calc_crc = crc32_ieee(blob.data() + 16, blob.size() - 16);
    if (calc_crc != stored_crc) {
        std::cerr << "ERROR: .nnet CRC32 mismatch in " << path << " (stored=0x" << std::hex << stored_crc
                  << ", calc=0x" << calc_crc << std::dec << ")\n";
        std::exit(1);
    }
    if (reserved != 0u) {
        std::cerr << "ERROR: non-zero reserved header field (" << reserved << ") in " << path << "\n";
        std::exit(1);
    }
    if (in_dim != kExpectedInDim || hidden_dim != kExpectedHiddenDim || out_dim != kExpectedOutDim
        || loop_k < 1u || loop_k > 4u
        || hash_levels != kExpectedHashLevels || hash_entries != kExpectedHashEntries
        || hash_feat != kExpectedHashFeat || hash_base_res == 0u) {
        std::cerr << "ERROR: unsupported .nnet dims in " << path
                  << " (in=" << in_dim << ", hid=" << hidden_dim << ", out=" << out_dim
                  << ", k=" << loop_k << ", L=" << hash_levels << ", T=" << hash_entries
                  << ", F=" << hash_feat << ", base=" << hash_base_res << ")\n";
        std::exit(1);
    }
    if (payload_bytes != blob.size() - kNNetHeaderBytes) {
        std::cerr << "ERROR: .nnet payload_bytes mismatch (" << payload_bytes
                  << " vs " << (blob.size() - kNNetHeaderBytes) << ") in " << path << "\n";
        std::exit(1);
    }
    const uint32_t total_u32 = static_cast<uint32_t>(blob.size() / 4u);
    const uint32_t hash_u32 = block16_u32_words(hash_levels * hash_entries, hash_feat);
    const uint32_t mlp_u32 = block16_u32_words(hidden_dim, in_dim)
                           + (hidden_dim / 2u) * 3u
                           + block16_u32_words(hidden_dim, hidden_dim)
                           + (hidden_dim / 2u)
                           + block16_u32_words(out_dim, hidden_dim)
                           + (out_dim / 2u);
    if (hash_u32_off != kNNetHeaderU32
        || hash_u32_off >= total_u32
        || mlp_u32_off != hash_u32_off + hash_u32
        || mlp_u32_off >= total_u32
        || mlp_u32_off + mlp_u32 != total_u32) {
        std::cerr << "ERROR: .nnet offset/bounds mismatch in " << path
                  << " (hash_off=" << hash_u32_off << ", mlp_off=" << mlp_u32_off
                  << ", total_u32=" << total_u32 << ")\n";
        std::exit(1);
    }
}

inline void validate_fp32_weights(const std::vector<uint8_t>& raw, const std::string& path) {
    if (raw.size() != kExpectedFp32WeightBytes) {
        std::cerr << "ERROR: invalid FP32 weight size (" << raw.size() << " B, expected "
                  << kExpectedFp32WeightBytes << " B) in " << path << "\n";
        std::exit(1);
    }
    const size_t count = raw.size() / sizeof(float);
    for (size_t i = 0; i < count; ++i) {
        float v = 0.0f;
        std::memcpy(&v, raw.data() + i * sizeof(float), sizeof(float));
        if (!std::isfinite(v)) {
            std::cerr << "ERROR: non-finite FP32 weight at index " << i << " in " << path << "\n";
            std::exit(1);
        }
    }
}

inline void validate_fp16_weights(const std::vector<uint8_t>& raw, const std::string& path) {
    if (raw.size() != kExpectedFp16WeightBytes) {
        std::cerr << "ERROR: invalid FP16 weight size (" << raw.size() << " B, expected "
                  << kExpectedFp16WeightBytes << " B) in " << path << "\n";
        std::exit(1);
    }
    const size_t count = raw.size() / sizeof(uint16_t);
    for (size_t i = 0; i < count; ++i) {
        const uint16_t h = static_cast<uint16_t>(raw[i * 2u])
                         | static_cast<uint16_t>(static_cast<uint16_t>(raw[i * 2u + 1u]) << 8u);
        if ((h & 0x7C00u) == 0x7C00u) {
            std::cerr << "ERROR: non-finite FP16 weight at index " << i << " in " << path << "\n";
            std::exit(1);
        }
    }
}

inline int parse_iters_arg(const char* arg) {
    if (!arg || *arg == '\0') {
        std::cerr << "ERROR: empty --iters value\n";
        std::exit(1);
    }
    errno = 0;
    char* end = nullptr;
    const long val = std::strtol(arg, &end, 10);
    if (end == arg || *end != '\0' || errno == ERANGE || val < 5 || val > 10000) {
        std::cerr << "ERROR: invalid --iters value '" << arg << "' (expected integer in [5, 10000])\n";
        std::exit(1);
    }
    return static_cast<int>(val);
}

} // namespace bob_nnet
