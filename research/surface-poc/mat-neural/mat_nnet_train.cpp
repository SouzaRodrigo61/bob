// Plumb Bare-Metal C++23 .nnet Trainer — Looped Residual MLP Pre-LN + OpticsBRDF (MIT)
// Zero external deps. Compiles with 0 warnings: clang++ -O3 -std=c++23 -Wall -Wextra
// Forward + analytical backward + AdamW + QAT Block-16 INT8 + L1/Angular/Sobel/SSIM -> 2,848 B .nnet.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kDatasetMagic = 0x444E4E42u, kNnetMagic = 0x54454E4Eu, kNnetVersion = 1u, kNnetFlags = 3u;
constexpr int kDIn = 16, kDH = 32, kDOut = 8, kMaxK = 3, kBlk = 16;
constexpr int kBlocksIn = (kDH * kDIn) / kBlk, kBlocksLoop = (kDH * kDH) / kBlk, kBlocksOut = (kDOut * kDH) / kBlk;
constexpr int kNumBlocks = kBlocksIn + kBlocksLoop + kBlocksOut;       // 112
constexpr int kAuxFp16 = kDH + kMaxK * 3 * kDH + kDOut;                // 328
constexpr int kOptParams = 56;
constexpr uint32_t kScaleOff = 16u + kNumBlocks * 4u;                  // 464
constexpr uint32_t kAuxOff = kScaleOff + kNumBlocks / 2u;              // 520
constexpr uint32_t kOpticsOff = kAuxOff + kAuxFp16 / 2u;               // 684
constexpr uint32_t kTotalWords = kOpticsOff + kOptParams / 2u;         // 712
constexpr size_t kBundleBytes = kTotalWords * 4u;                      // 2,848 B

inline float tanh_fast(float x) { return x / (1.0f + std::fabs(x)); }

uint16_t f32_to_f16(float v) {
    if (!std::isfinite(v)) return 0u;
    v = std::clamp(v, -65000.0f, 65000.0f);
    uint32_t bits = 0u; std::memcpy(&bits, &v, 4);
    uint32_t sign = (bits >> 16) & 0x8000u, mant = bits & 0x7FFFFFu;
    int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127 + 15;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x1000u + ((mant >> 13) & 1u)) >> 13));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    uint32_t r = mant + 0x0FFFu + ((mant >> 13) & 1u);
    if (r & 0x800000u) { r = 0u; ++exp; }
    return (exp >= 31) ? static_cast<uint16_t>(sign | 0x7BFFu) : static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (r >> 13));
}

float f16_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16, exp = (h >> 10) & 0x1Fu, mant = h & 0x3FFu, bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) bits = sign;
        else { exp = 113u; while ((mant & 0x400u) == 0u) { mant <<= 1; --exp; } bits = sign | (exp << 23) | ((mant & 0x3FFu) << 13); }
    } else if (exp == 31u) { bits = sign | 0x7F800000u | (mant << 13); }
    else { bits = sign | ((exp + 112u) << 23) | (mant << 13); }
    float out = 0.0f; std::memcpy(&out, &bits, 4); return out;
}

uint32_t crc32_ieee(const uint8_t* data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint32_t next_u32() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return static_cast<uint32_t>((z ^ (z >> 31)) >> 32);
    }
    float uniform(float lo, float hi) { return lo + (hi - lo) * (static_cast<float>(next_u32() & 0xFFFFFFu) / 16777216.0f); }
};

void quantize_block16(const float* src, int8_t* q_out, uint16_t& scale_f16, float& scale_f32) {
    float amax = 1e-6f;
    for (int i = 0; i < kBlk; ++i) amax = std::max(amax, std::isfinite(src[i]) ? std::fabs(src[i]) : 0.0f);
    scale_f16 = f32_to_f16(amax / 127.0f); scale_f32 = f16_to_f32(scale_f16);
    if (scale_f32 <= 0.0f) { scale_f16 = f32_to_f16(1e-5f); scale_f32 = f16_to_f32(scale_f16); }
    float inv_s = 1.0f / scale_f32;
    for (int i = 0; i < kBlk; ++i) {
        float v = std::isfinite(src[i]) ? src[i] : 0.0f;
        q_out[i] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lround(v * inv_s)), -127, 127));
    }
}

void fake_quant_block16(const float* src, float* dst, int n) {
    for (int off = 0; off < n; off += kBlk) {
        int8_t q[kBlk]; uint16_t sf16 = 0u; float sf32 = 0.0f;
        quantize_block16(src + off, q, sf16, sf32);
        for (int i = 0; i < kBlk; ++i) dst[off + i] = static_cast<float>(q[i]) * sf32;
    }
}

void fake_quant_act16(const float* src, float* dst) {
    float amax = 1e-6f;
    for (int i = 0; i < kBlk; ++i) amax = std::max(amax, std::fabs(src[i]));
    float sc = amax / 127.0f, inv = 127.0f / amax;
    for (int i = 0; i < kBlk; ++i) dst[i] = static_cast<float>(std::clamp(static_cast<int>(std::lround(src[i] * inv)), -127, 127)) * sc;
}

struct Dataset {
    uint32_t grid_n = 0, n_optics = 0, loop_k = 3;
    float siren_w0 = 6.0f, mat_id = 0.5f;
    std::vector<float> relief_x, relief_y, optics_x, optics_y;
};

bool load_dataset(const std::string& path, Dataset& ds) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t hdr[8]{}; f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!f || hdr[0] != kDatasetMagic || hdr[1] != 1u) return false;
    ds.grid_n = hdr[2]; ds.n_optics = hdr[3]; ds.loop_k = std::clamp(hdr[4], 2u, static_cast<uint32_t>(kMaxK));
    std::memcpy(&ds.siren_w0, &hdr[6], 4); std::memcpy(&ds.mat_id, &hdr[7], 4);
    size_t nr = static_cast<size_t>(ds.grid_n) * ds.grid_n;
    ds.relief_x.resize(nr * kDIn); ds.relief_y.resize(nr * 7);
    ds.optics_x.resize(static_cast<size_t>(ds.n_optics) * 8); ds.optics_y.resize(static_cast<size_t>(ds.n_optics) * 4);
    f.read(reinterpret_cast<char*>(ds.relief_x.data()), static_cast<std::streamsize>(ds.relief_x.size() * 4));
    f.read(reinterpret_cast<char*>(ds.relief_y.data()), static_cast<std::streamsize>(ds.relief_y.size() * 4));
    f.read(reinterpret_cast<char*>(ds.optics_x.data()), static_cast<std::streamsize>(ds.optics_x.size() * 4));
    f.read(reinterpret_cast<char*>(ds.optics_y.data()), static_cast<std::streamsize>(ds.optics_y.size() * 4));
    return static_cast<bool>(f);
}

struct ReliefParams {
    std::array<float, kDH * kDIn> w_in{};
    std::array<float, kDH> b_in{};
    std::array<float, kDH * kDH> w_lp{};
    std::array<std::array<float, kDH>, kMaxK> ln_g{}, ln_b{}, b_lp{};
    std::array<float, kDOut * kDH> w_ou{};
    std::array<float, kDOut> b_ou{};
};

struct AdamW {
    std::vector<float> m, v;
    explicit AdamW(size_t n) : m(n, 0.0f), v(n, 0.0f) {}
    void step(float* p, const float* g, size_t n, float lr, float wd, float b1t, float b2t) {
        for (size_t i = 0; i < n; ++i) {
            float gi = std::clamp(g[i], -1.0f, 1.0f);
            m[i] = 0.9f * m[i] + 0.1f * gi; v[i] = 0.999f * v[i] + 0.001f * gi * gi;
            p[i] = p[i] * (1.0f - lr * wd) - lr * ((m[i] / b1t) / (std::sqrt(v[i] / b2t) + 1e-8f));
        }
    }
};

struct FwdCache {
    alignas(32) float x0[kDIn], z0[kDH], xh[kMaxK][kDH], nhq[kMaxK][kDH], zk[kMaxK][kDH], hq[kDH];
    float inv_std[kMaxK];
};

void forward_relief(
    const float* x, const float* w_in, const float* b_in, const float* w_lp,
    const std::array<std::array<float, kDH>, kMaxK>& ln_g, const std::array<std::array<float, kDH>, kMaxK>& ln_b,
    const std::array<std::array<float, kDH>, kMaxK>& b_lp, const float* w_ou, const float* b_ou,
    int loop_k, float w0, bool qact, float* out, FwdCache& c
) {
    float isrk = 1.0f / std::sqrt(static_cast<float>(loop_k));
    if (qact) fake_quant_act16(x, c.x0); else std::memcpy(c.x0, x, sizeof(c.x0));
    alignas(32) float h[kDH];
    for (int j = 0; j < kDH; ++j) {
        float acc = b_in[j]; const float* row = w_in + j * kDIn;
        for (int i = 0; i < kDIn; ++i) acc += c.x0[i] * row[i];
        c.z0[j] = acc; h[j] = std::sin(w0 * acc);
    }
    for (int k = 0; k < loop_k; ++k) {
        float mean = 0.0f, var = 0.0f;
        for (int i = 0; i < kDH; ++i) mean += h[i];
        mean *= (1.0f / kDH);
        for (int i = 0; i < kDH; ++i) { float d = h[i] - mean; var += d * d; }
        float istd = 1.0f / std::sqrt(var * (1.0f / kDH) + 1e-5f); c.inv_std[k] = istd;
        alignas(32) float nh[kDH];
        for (int i = 0; i < kDH; ++i) { c.xh[k][i] = (h[i] - mean) * istd; nh[i] = c.xh[k][i] * ln_g[k][i] + ln_b[k][i]; }
        if (qact) { fake_quant_act16(nh, c.nhq[k]); fake_quant_act16(nh + 16, c.nhq[k] + 16); }
        else std::memcpy(c.nhq[k], nh, sizeof(nh));
        for (int j = 0; j < kDH; ++j) {
            float acc = b_lp[k][j]; const float* row = w_lp + j * kDH;
            for (int i = 0; i < kDH; ++i) acc += c.nhq[k][i] * row[i];
            c.zk[k][j] = acc; h[j] += isrk * std::sin(acc);
        }
    }
    if (qact) { fake_quant_act16(h, c.hq); fake_quant_act16(h + 16, c.hq + 16); } else std::memcpy(c.hq, h, sizeof(h));
    for (int o = 0; o < kDOut; ++o) {
        float acc = b_ou[o]; const float* row = w_ou + o * kDH;
        for (int i = 0; i < kDH; ++i) acc += c.hq[i] * row[i];
        out[o] = acc;
    }
}

float composite_loss_grad(
    const std::vector<std::array<float, kDOut>>& preds, const std::vector<const float*>& targs,
    int pw, std::vector<std::array<float, kDOut>>& grads
) {
    int n = static_cast<int>(preds.size()); grads.assign(n, {});
    float l1_s = 0.0f, ang_s = 0.0f, sob_s = 0.0f, inv_nd = 1.0f / static_cast<float>(n * 7), w_ang = 0.35f / static_cast<float>(n);
    for (int i = 0; i < n; ++i) {
        const auto& p = preds[i]; const float* t = targs[i];
        for (int c = 0; c < 7; ++c) {
            float diff = p[c] - t[c]; l1_s += std::fabs(diff);
            grads[i][c] += (diff > 0.0f ? 1.0f : (diff < 0.0f ? -1.0f : 0.0f)) * inv_nd;
        }
        float px = p[3] * 0.85f, py = p[4] * 0.85f, tx = t[3] * 0.85f, ty = t[4] * 0.85f;
        float pn = std::sqrt(px * px + py * py + 1.0f), tn = std::sqrt(tx * tx + ty * ty + 1.0f);
        float dot_nt = (px * tx + py * ty + 1.0f) / (pn * tn); ang_s += 1.0f - dot_nt;
        grads[i][3] += -w_ang * 0.85f * ((tx / (pn * tn)) - dot_nt * (px / (pn * pn)));
        grads[i][4] += -w_ang * 0.85f * ((ty / (pn * tn)) - dot_nt * (py / (pn * pn)));
    }
    int sob_cnt = std::max(1, (pw - 1) * (pw - 1) * 5); float w_sob = 0.25f / static_cast<float>(sob_cnt);
    for (int y = 0; y < pw - 1; ++y) {
        for (int x = 0; x < pw - 1; ++x) {
            int i0 = y * pw + x, ix = i0 + 1, iy = i0 + pw;
            for (int c = 0; c < 5; ++c) {
                float gx = (preds[ix][c] - preds[i0][c]) - (targs[ix][c] - targs[i0][c]);
                float gy = (preds[iy][c] - preds[i0][c]) - (targs[iy][c] - targs[i0][c]);
                sob_s += gx * gx + gy * gy;
                grads[ix][c] += 2.0f * w_sob * gx; grads[i0][c] -= 2.0f * w_sob * (gx + gy); grads[iy][c] += 2.0f * w_sob * gy;
            }
        }
    }
    std::vector<float> lp(n), lt(n); float mp = 0.0f, mt = 0.0f, vp = 0.0f, vt = 0.0f, cov = 0.0f;
    for (int i = 0; i < n; ++i) {
        lp[i] = (preds[i][0] + preds[i][1] + preds[i][2]) * (1.0f / 3.0f);
        lt[i] = (targs[i][0] + targs[i][1] + targs[i][2]) * (1.0f / 3.0f);
        mp += lp[i]; mt += lt[i];
    }
    float inv_n = 1.0f / static_cast<float>(n); mp *= inv_n; mt *= inv_n;
    for (int i = 0; i < n; ++i) { float dp = lp[i] - mp, dt = lt[i] - mt; vp += dp * dp; vt += dt * dt; cov += dp * dt; }
    vp *= inv_n; vt *= inv_n; cov *= inv_n;
    constexpr float c1 = 0.01f, c2 = 0.03f, w_ss = 0.25f;
    float num = (2.0f * mp * mt + c1) * (2.0f * cov + c2), den = std::max((mp * mp + mt * mt + c1) * (vp + vt + c2), 1e-8f);
    for (int i = 0; i < n; ++i) {
        float dnum = (2.0f * mt * inv_n) * (2.0f * cov + c2) + (2.0f * mp * mt + c1) * (2.0f * (lt[i] - mt) * inv_n);
        float dden = (2.0f * mp * inv_n) * (vp + vt + c2) + (mp * mp + mt * mt + c1) * (2.0f * (lp[i] - mp) * inv_n);
        float gl = -w_ss * (dnum * den - num * dden) / std::max(den * den, 1e-10f) * (1.0f / 3.0f);
        grads[i][0] += gl; grads[i][1] += gl; grads[i][2] += gl;
    }
    return l1_s * inv_nd + 0.35f * (ang_s * inv_n) + 0.25f * (sob_s / static_cast<float>(sob_cnt)) + w_ss * (1.0f - num / den);
}

void train_optics(const Dataset& ds, int steps, float lr, float wd, uint64_t seed,
                  std::array<float, kOptParams>& w, float& l0, float& l1) {
    Rng rng(seed + 55); w.fill(0.0f);
    float b1 = std::sqrt(6.0f / 8.0f) * 0.8f, b2 = std::sqrt(6.0f / 4.0f) * 0.4f;
    for (int i = 0; i < 32; ++i) w[i] = rng.uniform(-b1, b1);
    for (int i = 36; i < 52; ++i) w[i] = rng.uniform(-b2, b2);
    AdamW st(kOptParams); int n = static_cast<int>(ds.n_optics); l0 = l1 = 0.0f;
    for (int step = 1; step <= steps; ++step) {
        std::array<float, kOptParams> g{}; float loss = 0.0f, inv = 2.0f / static_cast<float>(std::max(1, n * 4));
        for (int s = 0; s < n; ++s) {
            const float *x = ds.optics_x.data() + s * 8, *y = ds.optics_y.data() + s * 4;
            float z1[4], h[4], d2[4];
            for (int j = 0; j < 4; ++j) {
                float a = w[32 + j]; for (int i = 0; i < 8; ++i) a += x[i] * w[j * 8 + i];
                z1[j] = a; h[j] = a > 0.0f ? a : 0.10f * a;
            }
            for (int j = 0; j < 4; ++j) {
                float a = w[52 + j]; for (int i = 0; i < 4; ++i) a += h[i] * w[36 + j * 4 + i];
                float df = a - y[j]; loss += df * df; d2[j] = df * inv; g[52 + j] += d2[j];
                for (int i = 0; i < 4; ++i) g[36 + j * 4 + i] += d2[j] * h[i];
            }
            for (int i = 0; i < 4; ++i) {
                float sd = 0.0f; for (int j = 0; j < 4; ++j) sd += d2[j] * w[36 + j * 4 + i];
                float d1 = sd * (z1[i] > 0.0f ? 1.0f : 0.10f); g[32 + i] += d1;
                for (int k = 0; k < 8; ++k) g[i * 8 + k] += d1 * x[k];
            }
        }
        loss /= static_cast<float>(std::max(1, n * 4)); if (step == 1) l0 = loss; l1 = loss;
        st.step(w.data(), g.data(), kOptParams, lr, wd, 1.0f - std::pow(0.9f, static_cast<float>(step)), 1.0f - std::pow(0.999f, static_cast<float>(step)));
    }
}

bool write_nnet(const std::string& out_path, const ReliefParams& rp, const std::array<float, kOptParams>& opt,
                uint32_t loop_k, float w0, float strength, float mip_fade, float mat_id, uint32_t& crc_out, int& nan_cnt) {
    std::vector<uint8_t> blob(kBundleBytes, 0u);
    auto put_u32 = [&](size_t off, uint32_t v) { std::memcpy(blob.data() + off, &v, 4); };
    auto put_f32 = [&](size_t off, float v) { std::memcpy(blob.data() + off, &v, 4); };
    auto put_f16 = [&](size_t off, float v) { if (!std::isfinite(v)) ++nan_cnt; uint16_t h = f32_to_f16(v); std::memcpy(blob.data() + off, &h, 2); };
    size_t w_off = 64u, s_off = kScaleOff * 4u, a_off = kAuxOff * 4u, o_off = kOpticsOff * 4u;
    auto pack_mat = [&](const float* mat, int count) {
        for (int off = 0; off < count; off += kBlk) {
            int8_t q[kBlk]; uint16_t sf16 = 0u; float sf32 = 0.0f;
            quantize_block16(mat + off, q, sf16, sf32); if (!std::isfinite(sf32)) ++nan_cnt;
            std::memcpy(blob.data() + w_off, q, kBlk); w_off += kBlk; std::memcpy(blob.data() + s_off, &sf16, 2); s_off += 2;
        }
    };
    pack_mat(rp.w_in.data(), kDH * kDIn); pack_mat(rp.w_lp.data(), kDH * kDH); pack_mat(rp.w_ou.data(), kDOut * kDH);
    for (int i = 0; i < kDH; ++i) { put_f16(a_off, rp.b_in[i]); a_off += 2; }
    for (int k = 0; k < kMaxK; ++k) {
        for (int i = 0; i < kDH; ++i) { put_f16(a_off, rp.ln_g[k][i]); a_off += 2; }
        for (int i = 0; i < kDH; ++i) { put_f16(a_off, rp.ln_b[k][i]); a_off += 2; }
        for (int i = 0; i < kDH; ++i) { put_f16(a_off, rp.b_lp[k][i]); a_off += 2; }
    }
    for (int i = 0; i < kDOut; ++i) { put_f16(a_off, rp.b_ou[i]); a_off += 2; }
    for (int i = 0; i < kOptParams; ++i) { put_f16(o_off, opt[i]); o_off += 2; }
    put_u32(16, kDIn); put_u32(20, kDH); put_u32(24, kDOut); put_u32(28, loop_k);
    put_u32(32, kNumBlocks); put_u32(36, kOpticsOff); put_u32(40, kAuxOff); put_u32(44, kTotalWords);
    put_f32(48, w0); put_f32(52, strength); put_f32(56, mip_fade); put_f32(60, mat_id);
    crc_out = crc32_ieee(blob.data() + 16, kBundleBytes - 16);
    put_u32(0, kNnetMagic); put_u32(4, kNnetVersion); put_u32(8, kNnetFlags); put_u32(12, crc_out);
    std::ofstream out(out_path, std::ios::binary);
    return out && static_cast<bool>(out.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size())));
}

}  // namespace

int main(int argc, char** argv) {
    std::string ds_path, out_path;
    int steps = 160, loop_k_ovr = 0;
    float lr = 4e-3f, wd = 1e-4f, strength = 0.85f, mip_fade = 0.45f;
    uint64_t seed = 77;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        if (a == "--dataset") ds_path = argv[i + 1]; else if (a == "--out") out_path = argv[i + 1];
        else if (a == "--steps") steps = std::max(1, std::atoi(argv[i + 1])); else if (a == "--lr") lr = std::strtof(argv[i + 1], nullptr);
        else if (a == "--wd") wd = std::strtof(argv[i + 1], nullptr); else if (a == "--seed") seed = static_cast<uint64_t>(std::strtoull(argv[i + 1], nullptr, 10));
        else if (a == "--loop-k") loop_k_ovr = std::atoi(argv[i + 1]); else if (a == "--strength") strength = std::strtof(argv[i + 1], nullptr);
        else if (a == "--mip-fade") mip_fade = std::strtof(argv[i + 1], nullptr);
    }
    if (ds_path.empty() || out_path.empty()) { std::fprintf(stderr, "Usage: mat_nnet_train --dataset <in.bin> --out <out.nnet>\n"); return 2; }
    Dataset ds;
    if (!load_dataset(ds_path, ds)) { std::fprintf(stderr, "Failed to load dataset: %s\n", ds_path.c_str()); return 1; }
    int loop_k = loop_k_ovr ? std::clamp(loop_k_ovr, 2, kMaxK) : static_cast<int>(ds.loop_k);
    float isrk = 1.0f / std::sqrt(static_cast<float>(loop_k));
    auto t0 = std::chrono::steady_clock::now();

    Rng rng(seed); ReliefParams rp;
    for (float& v : rp.w_in) v = rng.uniform(-1.0f / 16.0f, 1.0f / 16.0f);
    float lp_b = std::sqrt(6.0f / kDH) * 0.45f, ou_b = std::sqrt(6.0f / kDH) * 0.25f;
    for (float& v : rp.w_lp) v = rng.uniform(-lp_b, lp_b);
    for (float& v : rp.w_ou) v = rng.uniform(-ou_b, ou_b);
    for (int k = 0; k < kMaxK; ++k) rp.ln_g[k].fill(1.0f);

    AdamW s_wi(rp.w_in.size()), s_bi(rp.b_in.size()), s_wl(rp.w_lp.size()), s_wo(rp.w_ou.size()), s_bo(rp.b_ou.size());
    std::array<AdamW, kMaxK> s_lg{AdamW(kDH), AdamW(kDH), AdamW(kDH)}, s_lb{AdamW(kDH), AdamW(kDH), AdamW(kDH)}, s_bl{AdamW(kDH), AdamW(kDH), AdamW(kDH)};

    int gn = static_cast<int>(ds.grid_n), pw = std::min(8, gn), pn = pw * pw;
    std::vector<int> eval_idx(pn), idxs(pn);
    for (int y = 0; y < pw; ++y) for (int x = 0; x < pw; ++x) eval_idx[y * pw + x] = y * gn + x;
    std::vector<std::array<float, kDOut>> preds(pn), g_outs(pn);
    std::vector<const float*> targs(pn); std::vector<FwdCache> caches(pn);
    std::array<float, kDH * kDIn> q_wi; std::array<float, kDH * kDH> q_wl; std::array<float, kDOut * kDH> q_wo;

    auto eval_patch = [&](const std::vector<int>& idx, bool qat) {
        if (qat) {
            fake_quant_block16(rp.w_in.data(), q_wi.data(), static_cast<int>(q_wi.size()));
            fake_quant_block16(rp.w_lp.data(), q_wl.data(), static_cast<int>(q_wl.size()));
            fake_quant_block16(rp.w_ou.data(), q_wo.data(), static_cast<int>(q_wo.size()));
        }
        const float *wi = qat ? q_wi.data() : rp.w_in.data(), *wl = qat ? q_wl.data() : rp.w_lp.data(), *wo = qat ? q_wo.data() : rp.w_ou.data();
        for (int i = 0; i < pn; ++i) {
            forward_relief(ds.relief_x.data() + idx[i] * kDIn, wi, rp.b_in.data(), wl, rp.ln_g, rp.ln_b, rp.b_lp, wo, rp.b_ou.data(), loop_k, ds.siren_w0, qat, preds[i].data(), caches[i]);
            targs[i] = ds.relief_y.data() + idx[i] * 7;
        }
        return composite_loss_grad(preds, targs, pw, g_outs);
    };

    float l_rel0 = eval_patch(eval_idx, false);
    for (int step = 1; step <= steps; ++step) {
        bool qat = step > std::max(1, steps / 3);
        int sx = (gn > pw) ? static_cast<int>(rng.next_u32() % static_cast<uint32_t>(gn - pw + 1)) : 0;
        int sy = (gn > pw) ? static_cast<int>(rng.next_u32() % static_cast<uint32_t>(gn - pw + 1)) : 0;
        for (int dy = 0; dy < pw; ++dy) for (int dx = 0; dx < pw; ++dx) idxs[dy * pw + dx] = (sy + dy) * gn + (sx + dx);
        eval_patch(idxs, qat);
        const float *wl = qat ? q_wl.data() : rp.w_lp.data(), *wo = qat ? q_wo.data() : rp.w_ou.data();
        ReliefParams g{};
        for (int si = 0; si < pn; ++si) {
            const auto& c = caches[si]; const auto& go = g_outs[si]; float dh[kDH]{};
            for (int o = 0; o < kDOut; ++o) {
                g.b_ou[o] += go[o];
                for (int i = 0; i < kDH; ++i) { g.w_ou[o * kDH + i] += go[o] * c.hq[i]; dh[i] += go[o] * wo[o * kDH + i]; }
            }
            for (int k = loop_k - 1; k >= 0; --k) {
                float dz[kDH], dnh[kDH]{}, dxh[kDH], m1 = 0.0f, m2 = 0.0f;
                for (int j = 0; j < kDH; ++j) {
                    dz[j] = dh[j] * isrk * std::cos(c.zk[k][j]); g.b_lp[k][j] += dz[j];
                    for (int i = 0; i < kDH; ++i) { g.w_lp[j * kDH + i] += dz[j] * c.nhq[k][i]; dnh[i] += dz[j] * wl[j * kDH + i]; }
                }
                for (int i = 0; i < kDH; ++i) { g.ln_g[k][i] += dnh[i] * c.xh[k][i]; g.ln_b[k][i] += dnh[i]; dxh[i] = dnh[i] * rp.ln_g[k][i]; m1 += dxh[i]; m2 += dxh[i] * c.xh[k][i]; }
                m1 *= (1.0f / kDH); m2 *= (1.0f / kDH);
                for (int i = 0; i < kDH; ++i) dh[i] += (dxh[i] - m1 - c.xh[k][i] * m2) * c.inv_std[k];
            }
            for (int j = 0; j < kDH; ++j) {
                float dz0 = dh[j] * ds.siren_w0 * std::cos(ds.siren_w0 * c.z0[j]); g.b_in[j] += dz0;
                for (int i = 0; i < kDIn; ++i) g.w_in[j * kDIn + i] += dz0 * c.x0[i];
            }
        }
        float prog = static_cast<float>(step) / static_cast<float>(steps);
        float cos_d = 0.15f + 0.85f * 0.5f * (1.0f + std::cos(3.14159265f * prog));
        float b1t = 1.0f - std::pow(0.9f, static_cast<float>(step)), b2t = 1.0f - std::pow(0.999f, static_cast<float>(step)), lr_s = lr * cos_d * (qat ? 0.55f : 0.85f);
        s_wi.step(rp.w_in.data(), g.w_in.data(), rp.w_in.size(), lr_s * 0.25f, wd, b1t, b2t);
        s_bi.step(rp.b_in.data(), g.b_in.data(), rp.b_in.size(), lr_s, 0.0f, b1t, b2t);
        s_wl.step(rp.w_lp.data(), g.w_lp.data(), rp.w_lp.size(), lr_s, wd, b1t, b2t);
        s_wo.step(rp.w_ou.data(), g.w_ou.data(), rp.w_ou.size(), lr_s, wd, b1t, b2t);
        s_bo.step(rp.b_ou.data(), g.b_ou.data(), rp.b_ou.size(), lr_s, 0.0f, b1t, b2t);
        for (int k = 0; k < loop_k; ++k) {
            s_lg[k].step(rp.ln_g[k].data(), g.ln_g[k].data(), kDH, lr_s, 0.0f, b1t, b2t);
            s_lb[k].step(rp.ln_b[k].data(), g.ln_b[k].data(), kDH, lr_s, 0.0f, b1t, b2t);
            s_bl[k].step(rp.b_lp[k].data(), g.b_lp[k].data(), kDH, lr_s, 0.0f, b1t, b2t);
        }
    }
    float l_rel1 = eval_patch(eval_idx, true);
    double sq_err = 0.0; int cnt = 0, total_r = gn * gn, stride = std::max(1, total_r / 64);
    for (int i = 0; i < total_r; i += stride) {
        float ofp[kDOut], oq[kDOut]; FwdCache c0, c1;
        forward_relief(ds.relief_x.data() + i * kDIn, rp.w_in.data(), rp.b_in.data(), rp.w_lp.data(), rp.ln_g, rp.ln_b, rp.b_lp, rp.w_ou.data(), rp.b_ou.data(), loop_k, ds.siren_w0, false, ofp, c0);
        forward_relief(ds.relief_x.data() + i * kDIn, q_wi.data(), rp.b_in.data(), q_wl.data(), rp.ln_g, rp.ln_b, rp.b_lp, q_wo.data(), rp.b_ou.data(), loop_k, ds.siren_w0, true, oq, c1);
        for (int c = 0; c < 7; ++c) { double e = tanh_fast(oq[c]) - tanh_fast(ofp[c]); sq_err += e * e; ++cnt; }
    }
    float q_rmse = static_cast<float>(std::sqrt(sq_err / std::max(1, cnt)));
    std::array<float, kOptParams> opt_w{}; float l_opt0 = 0.0f, l_opt1 = 0.0f;
    train_optics(ds, std::max(steps, 80), lr * 1.2f, wd, seed, opt_w, l_opt0, l_opt1);
    uint32_t crc = 0u; int nan_cnt = 0;
    if (!write_nnet(out_path, rp, opt_w, static_cast<uint32_t>(loop_k), ds.siren_w0, strength, mip_fade, ds.mat_id, crc, nan_cnt)) {
        std::fprintf(stderr, "Failed to write .nnet: %s\n", out_path.c_str()); return 1;
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf(
        "{\"bytes\":%zu,\"crc32\":\"0x%08x\",\"loop_k\":%d,\"steps\":%d,\"wall_time_ms\":%.3f,\"steps_per_sec\":%.1f,"
        "\"quant_rmse_vs_fp32\":%.6f,\"relief_loss_init\":%.6f,\"relief_loss_final\":%.6f,"
        "\"optics_loss_init\":%.6f,\"optics_loss_final\":%.6f,\"nan_count\":%d}\n",
        kBundleBytes, crc, loop_k, steps, ms, static_cast<double>(steps) / std::max(ms * 1e-3, 1e-6), q_rmse, l_rel0, l_rel1, l_opt0, l_opt1, nan_cnt);
    return 0;
}
