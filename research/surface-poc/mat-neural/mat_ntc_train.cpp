// Bare-Metal C++23 NTC .nnet v1 Trainer (4-Level Block-16 INT8 Feature Pyramid + 16->32->32->8 Residual MLP)
// 100% MIT, zero external dependencies, zero warnings under clang++ -O3 -std=c++23 -Wall -Wextra.
// Binary wire format matches aethera-engine nnet_ntc_material.hpp (64-byte "ANET" v1 header + payload).
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {
constexpr uint32_t kNnetVersion = 1u, kNumLevels = 4u, kDecIn = 16u, kDecHid = 32u, kDecOut = 8u, kBlkSize = 16u;
constexpr std::array<uint32_t, 4> kPyrCh{2u, 4u, 4u, 6u}, kPyrChOff{0u, 2u, 6u, 10u};

inline float sigmoidf(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }
inline float siluf(float x) noexcept { return x * sigmoidf(x); }
inline float dsiluf(float x) noexcept { const float s = sigmoidf(x); return s * (1.0f + x * (1.0f - s)); }
inline float smooth_l1_grad(float d, float b) noexcept { return (std::fabs(d) < b) ? (d / b) : (d > 0.0f ? 1.0f : -1.0f); }

uint16_t float_to_fp16(float f) noexcept {
    uint32_t x = 0u; std::memcpy(&x, &f, 4u);
    const uint32_t sign = (x >> 16u) & 0x8000u, mant = x & 0x007FFFFFu;
    const int32_t exp = static_cast<int32_t>((x >> 23u) & 0xFFu) - 127;
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7BFFu);
    if (exp < -24) return static_cast<uint16_t>(sign);
    if (exp < -14) return static_cast<uint16_t>(sign | ((mant | 0x00800000u) >> static_cast<uint32_t>(-14 - exp + 13)));
    const uint32_t h_mant = (mant + 0x00001000u) >> 13u;
    if (h_mant >= 0x0400u) return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 16) << 10u));
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 15) << 10u) | h_mant);
}

float fp16_to_float(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u, exp = (h >> 10u) & 0x1Fu, mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) { float z = 0.0f; std::memcpy(&z, &sign, 4u); return z; }
        const float sub = static_cast<float>(mant) * (1.0f / 16777216.0f);
        return (sign != 0u) ? -sub : sub;
    }
    if (exp == 31u) return 0.0f;
    const uint32_t f32 = sign | ((exp + 112u) << 23u) | (mant << 13u);
    float out = 0.0f; std::memcpy(&out, &f32, 4u); return out;
}

uint32_t crc32_ieee(const uint8_t* data, size_t len) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) crc = (crc >> 1u) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

struct XorShift32 {
    uint32_t s;
    explicit XorShift32(uint32_t seed) noexcept : s(seed ? seed : 0x9E3779B9u) {}
    uint32_t next() noexcept { s ^= s << 13u; s ^= s >> 17u; s ^= s << 5u; return s; }
    float uniform() noexcept { return static_cast<float>(next() & 0xFFFFFFu) * (1.0f / 16777216.0f); }
};

struct NtcModel {
    std::array<uint32_t, 4> grids{256u, 128u, 64u, 32u};
    std::array<size_t, 4> pyr_off{};
    size_t off_w1 = 0, off_w2 = 0, off_w3 = 0, off_b1 = 0, off_b2 = 0, off_b3 = 0, n_params = 0;
    std::vector<float> p, q, m, v;

    void init(std::array<uint32_t, 4> g, uint32_t seed) {
        grids = g; size_t cur = 0;
        for (size_t l = 0; l < 4; ++l) { pyr_off[l] = cur; cur += static_cast<size_t>(grids[l]) * grids[l] * kPyrCh[l]; }
        off_w1 = cur; cur += kDecHid * kDecIn; off_w2 = cur; cur += kDecHid * kDecHid; off_w3 = cur; cur += kDecOut * kDecHid;
        off_b1 = cur; cur += kDecHid; off_b2 = cur; cur += kDecHid; off_b3 = cur; cur += kDecOut; n_params = cur;
        p.assign(n_params, 0.0f); q.assign(n_params, 0.0f); m.assign(n_params, 0.0f); v.assign(n_params, 0.0f);
        XorShift32 rng(seed);
        for (size_t i = 0; i < off_w1; ++i) p[i] = (rng.uniform() * 2.0f - 1.0f) * 0.05f;
        auto init_m = [&](size_t off, size_t cnt, float lim) {
            for (size_t i = 0; i < cnt; ++i) p[off + i] = (rng.uniform() * 2.0f - 1.0f) * lim;
        };
        init_m(off_w1, kDecHid * kDecIn, std::sqrt(6.0f / (kDecIn + kDecHid)));
        init_m(off_w2, kDecHid * kDecHid, std::sqrt(6.0f / (kDecHid + kDecHid)) * 0.5f);
        init_m(off_w3, kDecOut * kDecHid, std::sqrt(6.0f / (kDecHid + kDecOut)) * 0.5f);
    }

    void quantize_shadow(bool use_qat) noexcept {
        if (!use_qat) { q = p; return; }
        auto q_blk = [&](size_t off, size_t cnt) {
            for (size_t b = 0; b < cnt / kBlkSize; ++b) {
                const size_t base = off + b * kBlkSize; float amax = 0.0f;
                for (size_t k = 0; k < kBlkSize; ++k) amax = std::max(amax, std::fabs(p[base + k]));
                const float s = fp16_to_float(float_to_fp16(std::max(amax / 127.0f, 1e-7f)));
                const float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;
                for (size_t k = 0; k < kBlkSize; ++k) q[base + k] = std::clamp(std::round(p[base + k] * inv_s), -127.0f, 127.0f) * s;
            }
        };
        for (size_t l = 0; l < 4; ++l) q_blk(pyr_off[l], static_cast<size_t>(grids[l]) * grids[l] * kPyrCh[l]);
        q_blk(off_w1, kDecHid * kDecIn); q_blk(off_w2, kDecHid * kDecHid); q_blk(off_w3, kDecOut * kDecHid);
        for (size_t i = off_b1; i < n_params; ++i) q[i] = fp16_to_float(float_to_fp16(p[i]));
    }
};

struct BilinTap { std::array<uint32_t, 4> idx{}; std::array<float, 4> w{}; };

inline BilinTap make_tap(float u, float v, uint32_t g, uint32_t c) noexcept {
    const float mc = static_cast<float>(g - 1u);
    const float fx = std::clamp(u * static_cast<float>(g) - 0.5f, 0.0f, mc);
    const float fy = std::clamp(v * static_cast<float>(g) - 0.5f, 0.0f, mc);
    const uint32_t x0 = std::min(static_cast<uint32_t>(std::floor(fx)), g - 1u), y0 = std::min(static_cast<uint32_t>(std::floor(fy)), g - 1u);
    const uint32_t x1 = std::min(x0 + 1u, g - 1u), y1 = std::min(y0 + 1u, g - 1u);
    const float wx = fx - static_cast<float>(x0), wy = fy - static_cast<float>(y0);
    return {{(y0 * g + x0) * c, (y0 * g + x1) * c, (y1 * g + x0) * c, (y1 * g + x1) * c},
            {(1.0f - wx) * (1.0f - wy), wx * (1.0f - wy), (1.0f - wx) * wy, wx * wy}};
}

struct FwdCache {
    std::array<BilinTap, 4> taps{}; std::array<float, kDecIn> z{};
    std::array<float, kDecHid> a1{}, h1{}, a2{}, h2{}; std::array<float, kDecOut> raw{}, pred{};
};

void forward_pixel(const NtcModel& mdl, const float* w, float u, float v, FwdCache& fc) noexcept {
    for (size_t l = 0; l < 4; ++l) {
        const uint32_t c = kPyrCh[l], ch_off = kPyrChOff[l]; const float* base = w + mdl.pyr_off[l];
        fc.taps[l] = make_tap(u, v, mdl.grids[l], c); const auto& t = fc.taps[l];
        for (uint32_t k = 0; k < c; ++k)
            fc.z[ch_off + k] = t.w[0] * base[t.idx[0] + k] + t.w[1] * base[t.idx[1] + k] + t.w[2] * base[t.idx[2] + k] + t.w[3] * base[t.idx[3] + k];
    }
    const float *w1 = w + mdl.off_w1, *b1 = w + mdl.off_b1, *w2 = w + mdl.off_w2, *b2 = w + mdl.off_b2, *w3 = w + mdl.off_w3, *b3 = w + mdl.off_b3;
    for (uint32_t o = 0; o < kDecHid; ++o) {
        float acc = b1[o]; const float* row = w1 + o * kDecIn;
        for (uint32_t k = 0; k < kDecIn; ++k) acc += row[k] * fc.z[k];
        fc.a1[o] = acc; fc.h1[o] = siluf(acc);
    }
    for (uint32_t o = 0; o < kDecHid; ++o) {
        float acc = b2[o]; const float* row = w2 + o * kDecHid;
        for (uint32_t k = 0; k < kDecHid; ++k) acc += row[k] * fc.h1[k];
        fc.a2[o] = acc; fc.h2[o] = siluf(acc) + fc.h1[o];
    }
    for (uint32_t o = 0; o < kDecOut; ++o) {
        float acc = b3[o]; const float* row = w3 + o * kDecHid;
        for (uint32_t k = 0; k < kDecHid; ++k) acc += row[k] * fc.h2[k];
        fc.raw[o] = acc;
    }
    for (uint32_t c = 0; c < 3; ++c) fc.pred[c] = 0.92f * sigmoidf(fc.raw[c]);
    fc.pred[3] = 0.96f * std::tanh(fc.raw[3]); fc.pred[4] = 0.96f * std::tanh(fc.raw[4]);
    fc.pred[5] = 0.04f + 0.96f * sigmoidf(fc.raw[5]); fc.pred[6] = sigmoidf(fc.raw[6]); fc.pred[7] = sigmoidf(fc.raw[7]);
}

void backward_pixel(const NtcModel& mdl, const float* w, const FwdCache& fc,
                    const std::array<float, kDecOut>& dpred, std::vector<float>& grad) noexcept {
    std::array<float, kDecOut> draw{};
    for (uint32_t c = 0; c < 3; ++c) { const float s = fc.pred[c] * (1.0f / 0.92f); draw[c] = dpred[c] * 0.92f * s * (1.0f - s); }
    for (uint32_t c = 3; c < 5; ++c) { const float t = fc.pred[c] * (1.0f / 0.96f); draw[c] = dpred[c] * 0.96f * (1.0f - t * t); }
    const float s5 = (fc.pred[5] - 0.04f) * (1.0f / 0.96f);
    draw[5] = dpred[5] * 0.96f * s5 * (1.0f - s5);
    draw[6] = dpred[6] * fc.pred[6] * (1.0f - fc.pred[6]);
    draw[7] = dpred[7] * fc.pred[7] * (1.0f - fc.pred[7]);

    std::array<float, kDecHid> dh2{};
    const float* w3 = w + mdl.off_w3; float *gw3 = grad.data() + mdl.off_w3, *gb3 = grad.data() + mdl.off_b3;
    for (uint32_t o = 0; o < kDecOut; ++o) {
        const float g = draw[o]; gb3[o] += g; const float* row = w3 + o * kDecHid; float* grow = gw3 + o * kDecHid;
        for (uint32_t k = 0; k < kDecHid; ++k) { grow[k] += g * fc.h2[k]; dh2[k] += g * row[k]; }
    }
    std::array<float, kDecHid> dh1 = dh2;
    const float* w2 = w + mdl.off_w2; float *gw2 = grad.data() + mdl.off_w2, *gb2 = grad.data() + mdl.off_b2;
    for (uint32_t o = 0; o < kDecHid; ++o) {
        const float da = dh2[o] * dsiluf(fc.a2[o]); gb2[o] += da; const float* row = w2 + o * kDecHid; float* grow = gw2 + o * kDecHid;
        for (uint32_t k = 0; k < kDecHid; ++k) { grow[k] += da * fc.h1[k]; dh1[k] += da * row[k]; }
    }
    std::array<float, kDecIn> dz{};
    const float* w1 = w + mdl.off_w1; float *gw1 = grad.data() + mdl.off_w1, *gb1 = grad.data() + mdl.off_b1;
    for (uint32_t o = 0; o < kDecHid; ++o) {
        const float da = dh1[o] * dsiluf(fc.a1[o]); gb1[o] += da; const float* row = w1 + o * kDecIn; float* grow = gw1 + o * kDecIn;
        for (uint32_t k = 0; k < kDecIn; ++k) { grow[k] += da * fc.z[k]; dz[k] += da * row[k]; }
    }
    for (size_t l = 0; l < 4; ++l) {
        const uint32_t c = kPyrCh[l], ch_off = kPyrChOff[l]; float* gbase = grad.data() + mdl.pyr_off[l]; const auto& t = fc.taps[l];
        for (uint32_t k = 0; k < c; ++k) {
            const float g = dz[ch_off + k];
            gbase[t.idx[0] + k] += g * t.w[0]; gbase[t.idx[1] + k] += g * t.w[1];
            gbase[t.idx[2] + k] += g * t.w[2]; gbase[t.idx[3] + k] += g * t.w[3];
        }
    }
}

std::vector<uint8_t> serialize_nnet_v1(const NtcModel& mdl) {
    std::vector<uint8_t> payload; payload.reserve(262144);
    auto push_u16 = [&](uint16_t v) { payload.push_back(static_cast<uint8_t>(v & 0xFFu)); payload.push_back(static_cast<uint8_t>(v >> 8u)); };
    auto push_blk16 = [&](size_t off, size_t cnt) {
        const size_t nb = cnt / kBlkSize; std::vector<uint16_t> scales(nb);
        for (size_t b = 0; b < nb; ++b) {
            const size_t base = off + b * kBlkSize; float amax = 0.0f;
            for (size_t k = 0; k < kBlkSize; ++k) amax = std::max(amax, std::fabs(mdl.p[base + k]));
            const uint16_t sh = float_to_fp16(std::max(amax / 127.0f, 1e-7f)); scales[b] = sh;
            const float s = fp16_to_float(sh), inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;
            for (size_t k = 0; k < kBlkSize; ++k)
                payload.push_back(static_cast<uint8_t>(static_cast<int8_t>(std::clamp(std::round(mdl.p[base + k] * inv_s), -127.0f, 127.0f))));
        }
        for (uint16_t sh : scales) push_u16(sh);
    };
    for (size_t l = 0; l < 4; ++l) push_blk16(mdl.pyr_off[l], static_cast<size_t>(mdl.grids[l]) * mdl.grids[l] * kPyrCh[l]);
    push_blk16(mdl.off_w1, kDecHid * kDecIn); push_blk16(mdl.off_w2, kDecHid * kDecHid); push_blk16(mdl.off_w3, kDecOut * kDecHid);
    for (size_t i = mdl.off_b1; i < mdl.n_params; ++i) push_u16(float_to_fp16(mdl.p[i]));

    const uint32_t total_bytes = static_cast<uint32_t>(64u + payload.size());
    std::vector<uint8_t> out(64u, 0u);
    auto put_u32 = [&](size_t pos, uint32_t v) {
        out[pos] = static_cast<uint8_t>(v & 0xFFu); out[pos + 1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
        out[pos + 2] = static_cast<uint8_t>((v >> 16u) & 0xFFu); out[pos + 3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
    };
    out[0] = 'A'; out[1] = 'N'; out[2] = 'E'; out[3] = 'T';
    put_u32(4, kNnetVersion); put_u32(8, kNumLevels);
    for (size_t l = 0; l < 4; ++l) { put_u32(12 + l * 4, mdl.grids[l]); put_u32(28 + l * 4, kPyrCh[l]); }
    put_u32(44, kDecIn); put_u32(48, kDecHid); put_u32(52, kDecOut); put_u32(56, kBlkSize); put_u32(60, total_bytes);
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}
} // namespace

int main(int argc, char** argv) {
    std::string in_path, out_path;
    uint32_t steps = 3200u, batch_quads = 8192u, seed = 42u, n_threads = std::max(1u, std::thread::hardware_concurrency());
    std::array<uint32_t, 4> grids{256u, 128u, 64u, 32u};
    float lr_pyr = 0.022f, lr_mlp = 0.008f, sobel_w = 0.55f;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--input") in_path = argv[i + 1]; else if (a == "--out") out_path = argv[i + 1];
        else if (a == "--steps") steps = static_cast<uint32_t>(std::stoul(argv[i + 1]));
        else if (a == "--batch") batch_quads = static_cast<uint32_t>(std::stoul(argv[i + 1]));
        else if (a == "--threads") n_threads = std::max(1u, static_cast<uint32_t>(std::stoul(argv[i + 1])));
        else if (a == "--seed") seed = static_cast<uint32_t>(std::stoul(argv[i + 1]));
        else if (a == "--g0") { const uint32_t g0 = static_cast<uint32_t>(std::stoul(argv[i + 1])); grids = {g0, g0 / 2u, g0 / 4u, g0 / 8u}; }
    }
    if (in_path.empty() || out_path.empty()) { std::cerr << "Usage: mat_ntc_train --input <target.pbr8> --out <out.nnet>\n"; return 2; }
    std::ifstream ifs(in_path, std::ios::binary); uint32_t hdr[4]{};
    if (!ifs || !ifs.read(reinterpret_cast<char*>(hdr), 16) || hdr[0] != 0x38524250u || hdr[3] != 8u || hdr[1] < 16u || hdr[2] < 16u) return 1;
    const uint32_t W = hdr[1], H = hdr[2];
    std::vector<float> img(static_cast<size_t>(W) * H * 8u);
    if (!ifs.read(reinterpret_cast<char*>(img.data()), static_cast<std::streamsize>(img.size() * sizeof(float)))) return 1;

    const auto t0 = std::chrono::steady_clock::now();
    NtcModel mdl; mdl.init(grids, seed);
    std::vector<std::vector<float>> t_grads(n_threads, std::vector<float>(mdl.n_params, 0.0f));
    constexpr std::array<float, 8> kChW{4.2f, 4.2f, 4.2f, 3.2f, 3.2f, 1.0f, 1.2f, 1.8f};
    const uint32_t qat_start = (steps * 3u) / 4u;
    const float inv_w = 1.0f / static_cast<float>(W), inv_h = 1.0f / static_cast<float>(H), norm_scale = 1.0f / static_cast<float>(batch_quads * 3u);

    for (uint32_t step = 0; step < steps; ++step) {
        mdl.quantize_shadow(step >= qat_start);
        const float* w_eval = mdl.q.data();
        std::vector<std::thread> workers; workers.reserve(n_threads);
        for (uint32_t tid = 0; tid < n_threads; ++tid) {
            workers.emplace_back([&, tid]() {
                auto& gbuf = t_grads[tid]; std::fill(gbuf.begin(), gbuf.end(), 0.0f);
                XorShift32 rng(seed ^ (step * 747796405u + tid * 2891336453u + 1u));
                const uint32_t q0 = (batch_quads * tid) / n_threads, q1 = (batch_quads * (tid + 1u)) / n_threads;
                FwdCache f00, f10, f01;
                for (uint32_t q = q0; q < q1; ++q) {
                    const uint32_t x = rng.next() % W, y = rng.next() % H, xp = (x + 1u) % W, yp = (y + 1u) % H;
                    const float u0 = (static_cast<float>(x) + 0.5f) * inv_w, v0 = (static_cast<float>(y) + 0.5f) * inv_h;
                    const float u1 = (static_cast<float>(xp) + 0.5f) * inv_w, v1 = (static_cast<float>(yp) + 0.5f) * inv_h;
                    forward_pixel(mdl, w_eval, u0, v0, f00); forward_pixel(mdl, w_eval, u1, v0, f10); forward_pixel(mdl, w_eval, u0, v1, f01);
                    const float *t00 = img.data() + (static_cast<size_t>(y) * W + x) * 8u;
                    const float *t10 = img.data() + (static_cast<size_t>(y) * W + xp) * 8u;
                    const float *t01 = img.data() + (static_cast<size_t>(yp) * W + x) * 8u;
                    std::array<float, 8> g00{}, g10{}, g01{};
                    for (uint32_t c = 0; c < 8; ++c) {
                        const float cw = kChW[c] * norm_scale;
                        g00[c] = cw * smooth_l1_grad(f00.pred[c] - t00[c], 0.015f);
                        g10[c] = cw * smooth_l1_grad(f10.pred[c] - t10[c], 0.015f);
                        g01[c] = cw * smooth_l1_grad(f01.pred[c] - t01[c], 0.015f);
                        if (c < 5u || c == 6u) {
                            const float sw = cw * sobel_w;
                            const float gx = sw * smooth_l1_grad((f10.pred[c] - f00.pred[c]) - (t10[c] - t00[c]), 0.015f);
                            const float gy = sw * smooth_l1_grad((f01.pred[c] - f00.pred[c]) - (t01[c] - t00[c]), 0.015f);
                            g10[c] += gx; g00[c] -= gx; g01[c] += gy; g00[c] -= gy;
                        }
                    }
                    backward_pixel(mdl, w_eval, f00, g00, gbuf); backward_pixel(mdl, w_eval, f10, g10, gbuf); backward_pixel(mdl, w_eval, f01, g01, gbuf);
                }
            });
        }
        for (auto& th : workers) th.join();
        const float prog = static_cast<float>(step) / static_cast<float>(std::max(steps, 1u));
        const float cos_dec = 0.05f + 0.95f * 0.5f * (1.0f + std::cos(3.14159265f * prog));
        const float cur_lr_pyr = lr_pyr * cos_dec, cur_lr_mlp = lr_mlp * cos_dec, b1 = 0.9f, b2 = 0.999f;
        const float bc1 = 1.0f / (1.0f - std::pow(b1, static_cast<float>(step + 1u))), bc2 = 1.0f / (1.0f - std::pow(b2, static_cast<float>(step + 1u)));
        workers.clear();
        for (uint32_t tid = 0; tid < n_threads; ++tid) {
            workers.emplace_back([&, tid]() {
                const size_t i0 = (mdl.n_params * tid) / n_threads, i1 = (mdl.n_params * (tid + 1u)) / n_threads;
                for (size_t i = i0; i < i1; ++i) {
                    float g = 0.0f; for (uint32_t t = 0; t < n_threads; ++t) g += t_grads[t][i];
                    mdl.m[i] = b1 * mdl.m[i] + (1.0f - b1) * g; mdl.v[i] = b2 * mdl.v[i] + (1.0f - b2) * g * g;
                    const float lr = (i < mdl.off_w1) ? cur_lr_pyr : cur_lr_mlp;
                    const float wd = (i >= mdl.off_w1 && i < mdl.off_b1) ? 1e-4f : 0.0f;
                    mdl.p[i] = mdl.p[i] * (1.0f - lr * wd) - lr * (mdl.m[i] * bc1) / (std::sqrt(mdl.v[i] * bc2) + 1e-8f);
                }
            });
        }
        for (auto& th : workers) th.join();
    }

    mdl.quantize_shadow(true);
    const std::vector<uint8_t> blob = serialize_nnet_v1(mdl);
    std::ofstream ofs(out_path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
    if (!ofs) return 1;

    std::array<double, 5> sse{}; uint64_t nan_inf = 0; FwdCache fc;
    for (uint32_t y = 0; y < H; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) * inv_h;
        for (uint32_t x = 0; x < W; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) * inv_w;
            forward_pixel(mdl, mdl.q.data(), u, v, fc);
            const float* tgt = img.data() + (static_cast<size_t>(y) * W + x) * 8u;
            for (uint32_t c = 0; c < 8; ++c) if (!std::isfinite(fc.pred[c])) ++nan_inf;
            for (uint32_t c = 0; c < 3; ++c) { const double d = fc.pred[c] - tgt[c]; sse[0] += d * d; }
            for (uint32_t c = 3; c < 5; ++c) { const double d = (fc.pred[c] - tgt[c]) * 0.5; sse[1] += d * d; }
            sse[2] += static_cast<double>(fc.pred[5] - tgt[5]) * (fc.pred[5] - tgt[5]);
            sse[3] += static_cast<double>(fc.pred[6] - tgt[6]) * (fc.pred[6] - tgt[6]);
            sse[4] += static_cast<double>(fc.pred[7] - tgt[7]) * (fc.pred[7] - tgt[7]);
        }
    }
    const double npix = static_cast<double>(W) * static_cast<double>(H);
    auto psnr = [](double mse) { return (mse <= 1e-12) ? 99.0 : (10.0 * std::log10(1.0 / mse)); };
    const double p_alb = psnr(sse[0] / (npix * 3.0)), p_nrm = psnr(sse[1] / (npix * 2.0));
    const double p_rgh = psnr(sse[2] / npix), p_hgt = psnr(sse[3] / npix), p_ao = psnr(sse[4] / npix);
    const double train_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << std::fixed << std::setprecision(3)
              << "{\"bytes\":" << blob.size() << ",\"kb\":" << (blob.size() / 1024.0)
              << ",\"train_s\":" << train_s << ",\"steps\":" << steps << ",\"threads\":" << n_threads
              << ",\"psnr_albedo_db\":" << p_alb << ",\"psnr_normal_db\":" << p_nrm
              << ",\"psnr_rough_db\":" << p_rgh << ",\"psnr_height_db\":" << p_hgt << ",\"psnr_ao_db\":" << p_ao
              << ",\"psnr_mean_db\":" << ((p_alb + p_nrm + p_rgh + p_hgt + p_ao) / 5.0)
              << ",\"nan_inf\":" << nan_inf << ",\"crc32\":\"0x" << std::hex << std::setw(8) << std::setfill('0') << crc32_ieee(blob.data(), blob.size()) << "\"}\n";
    return 0;
}
