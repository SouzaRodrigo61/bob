// Bob Neural Engine (.nnet v1) — Portable GPU Decoder in Slang (ZERO #if!)
// Block-16 INT8 + FP16 scale, 1x per-threadgroup groupshared load, dot4add_i8packed (dp4a),
// Looped Residual MLP (16->32, K=2..3 Pre-LayerNorm, 1/sqrt(K), 32->8) + 4-level HashGrid.
// License: MIT / Apache-2.0. Zero platform #if/#ifdef. Compiles to Metal 3.2, HLSL SM 6.6, SPIR-V.

static const uint NNET_MAGIC_U32  = 0x54454E4Eu;
static const uint NNET_IN_DIM     = 16u;
static const uint NNET_HID_DIM    = 32u;
static const uint NNET_OUT_DIM    = 8u;
static const uint NNET_HASH_LVLS  = 4u;
static const uint NNET_HASH_ENT   = 512u;
static const uint NNET_HASH_Q_U32 = 1024u;
static const uint NNET_WIN_Q_U32  = 128u; // 32 * 16 / 4
static const uint NNET_WIN_S_U32  = 16u;  // 32 fp16 scales / 2
static const uint NNET_WLP_Q_U32  = 256u; // 32 * 32 / 4
static const uint NNET_WLP_S_U32  = 32u;  // 64 fp16 scales / 2
static const uint NNET_WOUT_Q_U32 = 64u;  // 8 * 32 / 4
static const uint NNET_WOUT_S_U32 = 8u;   // 16 fp16 scales / 2
static const float NNET_TWO_PI    = 6.28318530718f;

struct NNetDispatchArgs {
    uint  width;
    uint  height;
    uint  loop_k;
    uint  hash_base_res;
    float tile_m;
    float strength;
    float seed_phase;
    float _pad0;
};

struct NNetPbrOut {
    float4 alb_rough; // xyz = delta_albedo, w = delta_roughness
    float4 nxy_h_ao;  // xy = delta_normal_xy, z = delta_height, w = delta_ao
};

// Threadgroup-shared .nnet weights (HashGrid + MLP loaded ONCE per 16x16 threadgroup -> 0 VRAM misses)
groupshared uint  gs_hash_q[NNET_HASH_Q_U32];
groupshared uint  gs_hash_s[128];
groupshared uint  gs_win_q[NNET_WIN_Q_U32];
groupshared float gs_win_s[32];
groupshared float gs_bin[NNET_HID_DIM];
groupshared float gs_lng[NNET_HID_DIM];
groupshared float gs_lnb[NNET_HID_DIM];
groupshared uint  gs_wlp_q[NNET_WLP_Q_U32];
groupshared float gs_wlp_s[64];
groupshared float gs_blp[NNET_HID_DIM];
groupshared uint  gs_wout_q[NNET_WOUT_Q_U32];
groupshared float gs_wout_s[16];
groupshared float gs_bout[NNET_OUT_DIM];

float nn_unpack_f16(uint word, uint lane) {
    return f16tof32((lane == 0u) ? (word & 0xFFFFu) : (word >> 16u));
}

float nn_silu(float x) {
    return x / (1.0f + exp(-clamp(x, -16.0f, 16.0f)));
}

float nn_tanh_fast(float x) {
    return x / (1.0f + abs(x));
}

uint nn_pack_i8x4(float a, float b, float c, float d, float inv_scale) {
    int i0 = clamp(int(round(a * inv_scale)), -127, 127);
    int i1 = clamp(int(round(b * inv_scale)), -127, 127);
    int i2 = clamp(int(round(c * inv_scale)), -127, 127);
    int i3 = clamp(int(round(d * inv_scale)), -127, 127);
    return (uint(i0) & 0xFFu)
         | ((uint(i1) & 0xFFu) << 8u)
         | ((uint(i2) & 0xFFu) << 16u)
         | ((uint(i3) & 0xFFu) << 24u);
}

uint nn_spatial_hash(int2 p, uint level) {
    uint hx = uint(p.x) * 1u;
    uint hy = uint(p.y) * 2654435761u;
    uint hl = (level + 1u) * 805459861u;
    return (hx ^ hy ^ hl) & (NNET_HASH_ENT - 1u);
}

float2 nn_fetch_hash_gs(uint level, int2 cell) {
    uint entry = nn_spatial_hash(cell, level);
    uint idx = (level * NNET_HASH_ENT + entry) * 2u;
    uint blk = idx >> 4u;
    uint in_blk = idx & 15u;
    uint word = gs_hash_q[(blk << 2u) + (in_blk >> 2u)];
    uint shift = (in_blk & 3u) << 3u;
    int q0 = int((word >> shift) << 24u) >> 24;
    int q1 = int((word >> (shift + 8u)) << 24u) >> 24;
    float sc = nn_unpack_f16(gs_hash_s[blk >> 1u], blk & 1u);
    return float2(float(q0) * sc, float(q1) * sc);
}

float2 nn_sample_hash_gs(uint level, float2 uv, float res) {
    float2 p = uv * res;
    int2 c0 = int2(floor(p));
    float2 f = frac(p);
    float2 v00 = nn_fetch_hash_gs(level, c0);
    float2 v10 = nn_fetch_hash_gs(level, c0 + int2(1, 0));
    float2 v01 = nn_fetch_hash_gs(level, c0 + int2(0, 1));
    float2 v11 = nn_fetch_hash_gs(level, c0 + int2(1, 1));
    return lerp(lerp(v00, v10, f.x), lerp(v01, v11, f.x), f.y);
}

void nn_fill_fourier8(float2 uv, out float f8[8]) {
    float2 p = frac(uv * float2(0.371f, 0.293f) + float2(0.13f, 0.41f)) - 0.5f;
    float2 w = p * (0.25f - p * p) * 0.28f;
    float2 uvw = uv + float2(w.y, -w.x);
    f8[0] = frac(uvw.x) * 2.0f - 1.0f;
    f8[1] = frac(uvw.y) * 2.0f - 1.0f;
    f8[2] = sin(NNET_TWO_PI * 2.0f * uvw.x);
    f8[3] = cos(NNET_TWO_PI * 2.0f * uvw.y);
    f8[4] = sin(NNET_TWO_PI * 7.19f * (uvw.x + 0.31f * uvw.y));
    f8[5] = cos(NNET_TWO_PI * 7.19f * (uvw.y - 0.27f * uvw.x));
    f8[6] = uv.x * 2.0f - 1.0f;
    f8[7] = uv.y * 2.0f - 1.0f;
}

void nn_quantize_act16(float v[16], out uint ap[4], out float asc) {
    float amax = 0.0f;
    [unroll] for (uint i = 0u; i < 16u; ++i) amax = max(amax, abs(v[i]));
    float sc = max(amax * (1.0f / 127.0f), 1e-6f);
    float inv = 1.0f / sc;
    asc = sc;
    ap[0] = nn_pack_i8x4(v[0],  v[1],  v[2],  v[3],  inv);
    ap[1] = nn_pack_i8x4(v[4],  v[5],  v[6],  v[7],  inv);
    ap[2] = nn_pack_i8x4(v[8],  v[9],  v[10], v[11], inv);
    ap[3] = nn_pack_i8x4(v[12], v[13], v[14], v[15], inv);
}

void nn_quantize_ln32(float h[32], float mean, float inv_std, out uint ap[8], out float asc[2]) {
    [unroll]
    for (uint b = 0u; b < 2u; ++b) {
        uint o = b * 16u;
        float v[16];
        float amax = 0.0f;
        [unroll]
        for (uint i = 0u; i < 16u; ++i) {
            float val = ((h[o + i] - mean) * inv_std) * gs_lng[o + i] + gs_lnb[o + i];
            v[i] = val;
            amax = max(amax, abs(val));
        }
        float sc = max(amax * (1.0f / 127.0f), 1e-6f);
        float inv = 1.0f / sc;
        asc[b] = sc;
        ap[b * 4u + 0u] = nn_pack_i8x4(v[0],  v[1],  v[2],  v[3],  inv);
        ap[b * 4u + 1u] = nn_pack_i8x4(v[4],  v[5],  v[6],  v[7],  inv);
        ap[b * 4u + 2u] = nn_pack_i8x4(v[8],  v[9],  v[10], v[11], inv);
        ap[b * 4u + 3u] = nn_pack_i8x4(v[12], v[13], v[14], v[15], inv);
    }
}

void nn_quantize_act32(float v[32], out uint ap[8], out float asc[2]) {
    [unroll]
    for (uint b = 0u; b < 2u; ++b) {
        uint o = b * 16u;
        float amax = 0.0f;
        [unroll] for (uint i = 0u; i < 16u; ++i) amax = max(amax, abs(v[o + i]));
        float sc = max(amax * (1.0f / 127.0f), 1e-6f);
        float inv = 1.0f / sc;
        asc[b] = sc;
        ap[b * 4u + 0u] = nn_pack_i8x4(v[o + 0u],  v[o + 1u],  v[o + 2u],  v[o + 3u],  inv);
        ap[b * 4u + 1u] = nn_pack_i8x4(v[o + 4u],  v[o + 5u],  v[o + 6u],  v[o + 7u],  inv);
        ap[b * 4u + 2u] = nn_pack_i8x4(v[o + 8u],  v[o + 9u],  v[o + 10u], v[o + 11u], inv);
        ap[b * 4u + 3u] = nn_pack_i8x4(v[o + 12u], v[o + 13u], v[o + 14u], v[o + 15u], inv);
    }
}

void nn_load_mlp_groupshared(StructuredBuffer<uint> nn_buf, uint lid) {
    uint h_off = nn_buf[13u];
    for (uint i = lid; i < NNET_HASH_Q_U32; i += 256u) gs_hash_q[i] = nn_buf[h_off + i];
    if (lid < 128u) gs_hash_s[lid] = nn_buf[h_off + NNET_HASH_Q_U32 + lid];
    uint p = nn_buf[14u];
    if (lid < NNET_WIN_Q_U32) gs_win_q[lid] = nn_buf[p + lid];
    p += NNET_WIN_Q_U32;
    if (lid < 32u) gs_win_s[lid] = nn_unpack_f16(nn_buf[p + (lid >> 1u)], lid & 1u);
    p += NNET_WIN_S_U32;
    if (lid < 32u) gs_bin[lid] = nn_unpack_f16(nn_buf[p + (lid >> 1u)], lid & 1u);
    p += 16u;
    if (lid < 32u) gs_lng[lid] = nn_unpack_f16(nn_buf[p + (lid >> 1u)], lid & 1u);
    p += 16u;
    if (lid < 32u) gs_lnb[lid] = nn_unpack_f16(nn_buf[p + (lid >> 1u)], lid & 1u);
    p += 16u;

    gs_wlp_q[lid] = nn_buf[p + lid];
    p += NNET_WLP_Q_U32;
    if (lid < 64u) gs_wlp_s[lid] = nn_unpack_f16(nn_buf[p + (lid >> 1u)], lid & 1u);
    p += NNET_WLP_S_U32;
    if (lid < 32u) gs_blp[lid] = nn_unpack_f16(nn_buf[p + (lid >> 1u)], lid & 1u);
    p += 16u;

    if (lid < NNET_WOUT_Q_U32) gs_wout_q[lid] = nn_buf[p + lid];
    p += NNET_WOUT_Q_U32;
    if (lid < 16u) gs_wout_s[lid] = nn_unpack_f16(nn_buf[p + (lid >> 1u)], lid & 1u);
    p += NNET_WOUT_S_U32;
    if (lid < 8u) gs_bout[lid] = nn_unpack_f16(nn_buf[p + (lid >> 1u)], lid & 1u);

    GroupMemoryBarrierWithGroupSync();
}

NNetPbrOut nn_pack_pbr_out(float outv[8], float strength) {
    NNetPbrOut r;
    float s = saturate(strength);
    r.alb_rough = float4(
        nn_tanh_fast(outv[0]) * 0.30f * s,
        nn_tanh_fast(outv[1]) * 0.30f * s,
        nn_tanh_fast(outv[2]) * 0.30f * s,
        nn_tanh_fast(outv[5]) * 0.24f * s
    );
    r.nxy_h_ao = float4(
        nn_tanh_fast(outv[3]) * 0.85f * s,
        nn_tanh_fast(outv[4]) * 0.85f * s,
        nn_tanh_fast(outv[7]) * 0.35f * s,
        nn_tanh_fast(outv[6]) * 0.28f * s
    );
    return r;
}

// =============================================================================
// 1. STAR KERNEL: .nnet Block-16 INT8 + groupshared + dot4add_i8packed (dp4a)
// =============================================================================
[shader("compute")]
[numthreads(16, 16, 1)]
void cs_nnet_eval_int8_dp4a(
    uint3 tid : SV_DispatchThreadID,
    uint  lid : SV_GroupIndex,
    ConstantBuffer<NNetDispatchArgs> args,
    StructuredBuffer<uint> nn_buf,
    RWStructuredBuffer<NNetPbrOut> out_buf
) {
    nn_load_mlp_groupshared(nn_buf, lid);
    if (tid.x >= args.width || tid.y >= args.height) return;

    float2 uv = (float2(tid.xy) + 0.5f) / float2(float(args.width), float(args.height));
    float feat[NNET_IN_DIM];
    float res = float(max(args.hash_base_res, 8u));
    [unroll]
    for (uint l = 0u; l < NNET_HASH_LVLS; ++l) {
        float2 hf = nn_sample_hash_gs(l, uv, res);
        feat[l * 2u + 0u] = hf.x;
        feat[l * 2u + 1u] = hf.y;
        res *= 2.0f;
    }
    float f8[8];
    nn_fill_fourier8(uv, f8);
    [unroll] for (uint i = 0u; i < 8u; ++i) feat[8u + i] = f8[i];

    uint ap16[4];
    float asc16;
    nn_quantize_act16(feat, ap16, asc16);

    // Input projection: 16 -> 32 via dp4a + SiLU
    float h[NNET_HID_DIM];
    for (uint r = 0u; r < NNET_HID_DIM; ++r) {
        uint wq0 = r * 4u;
        int acc = dot4add_i8packed(ap16[3], gs_win_q[wq0 + 3u], dot4add_i8packed(ap16[2], gs_win_q[wq0 + 2u],
                  dot4add_i8packed(ap16[1], gs_win_q[wq0 + 1u], dot4add_i8packed(ap16[0], gs_win_q[wq0 + 0u], 0))));
        h[r] = nn_silu(gs_bin[r] + float(acc) * (asc16 * gs_win_s[r]));
    }

    // Looped Residual MLP: K iterations (Pre-LayerNorm + shared W_loop dp4a + 1/sqrt(K))
    uint loop_k = clamp(args.loop_k, 1u, 4u);
    float res_scale = rsqrt(float(loop_k));
    uint ap[8];
    float asc[2];
    for (uint k = 0u; k < loop_k; ++k) {
        float mean = 0.0f, var = 0.0f;
        [unroll] for (uint i = 0u; i < NNET_HID_DIM; ++i) mean += h[i];
        mean *= (1.0f / float(NNET_HID_DIM));
        [unroll] for (uint i = 0u; i < NNET_HID_DIM; ++i) { float d = h[i] - mean; var += d * d; }
        float inv_std = rsqrt(var * (1.0f / float(NNET_HID_DIM)) + 1e-5f);
        nn_quantize_ln32(h, mean, inv_std, ap, asc);
        for (uint r = 0u; r < NNET_HID_DIM; ++r) {
            uint wb0 = r * 2u, wq0 = wb0 * 4u;
            int acc0 = dot4add_i8packed(ap[3], gs_wlp_q[wq0 + 3u], dot4add_i8packed(ap[2], gs_wlp_q[wq0 + 2u],
                       dot4add_i8packed(ap[1], gs_wlp_q[wq0 + 1u], dot4add_i8packed(ap[0], gs_wlp_q[wq0 + 0u], 0))));
            int acc1 = dot4add_i8packed(ap[7], gs_wlp_q[wq0 + 7u], dot4add_i8packed(ap[6], gs_wlp_q[wq0 + 6u],
                       dot4add_i8packed(ap[5], gs_wlp_q[wq0 + 5u], dot4add_i8packed(ap[4], gs_wlp_q[wq0 + 4u], 0))));
            h[r] += res_scale * nn_silu(gs_blp[r] + float(acc0) * (asc[0] * gs_wlp_s[wb0]) + float(acc1) * (asc[1] * gs_wlp_s[wb0 + 1u]));
        }
    }

    // Output projection: 32 -> 8 via dp4a
    nn_quantize_act32(h, ap, asc);
    float outv[NNET_OUT_DIM];
    [unroll]
    for (uint r = 0u; r < NNET_OUT_DIM; ++r) {
        uint wb0 = r * 2u, wq0 = wb0 * 4u;
        int acc0 = dot4add_i8packed(ap[3], gs_wout_q[wq0 + 3u], dot4add_i8packed(ap[2], gs_wout_q[wq0 + 2u],
                   dot4add_i8packed(ap[1], gs_wout_q[wq0 + 1u], dot4add_i8packed(ap[0], gs_wout_q[wq0 + 0u], 0))));
        int acc1 = dot4add_i8packed(ap[7], gs_wout_q[wq0 + 7u], dot4add_i8packed(ap[6], gs_wout_q[wq0 + 6u],
                   dot4add_i8packed(ap[5], gs_wout_q[wq0 + 5u], dot4add_i8packed(ap[4], gs_wout_q[wq0 + 4u], 0))));
        outv[r] = gs_bout[r] + float(acc0) * (asc[0] * gs_wout_s[wb0]) + float(acc1) * (asc[1] * gs_wout_s[wb0 + 1u]);
    }

    out_buf[tid.y * args.width + tid.x] = nn_pack_pbr_out(outv, args.strength);
}

// =============================================================================
// 2. BASELINE KERNELS (FP32 & FP16 from VRAM) for Apple M4 Pro Benchmark
// Flat layout: hash[4096], win[512], bin[32], lng[32], lnb[32], wlp[1024], blp[32], wout[256], bout[8]
// =============================================================================
float2 nn_sample_hash_fp32(StructuredBuffer<float> buf, uint level, float2 uv, float res) {
    float2 p = uv * res;
    int2 c0 = int2(floor(p));
    float2 f = frac(p);
    uint e00 = (level * NNET_HASH_ENT + nn_spatial_hash(c0, level)) * 2u;
    uint e10 = (level * NNET_HASH_ENT + nn_spatial_hash(c0 + int2(1, 0), level)) * 2u;
    uint e01 = (level * NNET_HASH_ENT + nn_spatial_hash(c0 + int2(0, 1), level)) * 2u;
    uint e11 = (level * NNET_HASH_ENT + nn_spatial_hash(c0 + int2(1, 1), level)) * 2u;
    return lerp(lerp(float2(buf[e00], buf[e00 + 1u]), float2(buf[e10], buf[e10 + 1u]), f.x),
                lerp(float2(buf[e01], buf[e01 + 1u]), float2(buf[e11], buf[e11 + 1u]), f.x), f.y);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void cs_nnet_eval_fp32(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<NNetDispatchArgs> args,
    StructuredBuffer<float> fp32_buf,
    RWStructuredBuffer<NNetPbrOut> out_buf
) {
    if (tid.x >= args.width || tid.y >= args.height) return;
    float2 uv = (float2(tid.xy) + 0.5f) / float2(float(args.width), float(args.height));
    float feat[NNET_IN_DIM];
    float res = float(max(args.hash_base_res, 8u));
    [unroll]
    for (uint l = 0u; l < NNET_HASH_LVLS; ++l) {
        float2 hf = nn_sample_hash_fp32(fp32_buf, l, uv, res);
        feat[l * 2u + 0u] = hf.x; feat[l * 2u + 1u] = hf.y; res *= 2.0f;
    }
    float f8[8];
    nn_fill_fourier8(uv, f8);
    [unroll] for (uint i = 0u; i < 8u; ++i) feat[8u + i] = f8[i];

    float h[NNET_HID_DIM];
    for (uint r = 0u; r < NNET_HID_DIM; ++r) {
        float acc = fp32_buf[4608u + r];
        uint row = 4096u + r * NNET_IN_DIM;
        for (uint i = 0u; i < NNET_IN_DIM; ++i) acc += feat[i] * fp32_buf[row + i];
        h[r] = nn_silu(acc);
    }
    uint loop_k = clamp(args.loop_k, 1u, 4u);
    float res_scale = rsqrt(float(loop_k));
    for (uint k = 0u; k < loop_k; ++k) {
        float mean = 0.0f, var = 0.0f;
        for (uint i = 0u; i < NNET_HID_DIM; ++i) mean += h[i];
        mean *= (1.0f / float(NNET_HID_DIM));
        for (uint i = 0u; i < NNET_HID_DIM; ++i) { float d = h[i] - mean; var += d * d; }
        float inv_std = rsqrt(var * (1.0f / float(NNET_HID_DIM)) + 1e-5f);
        float hn[NNET_HID_DIM];
        for (uint i = 0u; i < NNET_HID_DIM; ++i) hn[i] = ((h[i] - mean) * inv_std) * fp32_buf[4640u + i] + fp32_buf[4672u + i];
        for (uint r = 0u; r < NNET_HID_DIM; ++r) {
            float acc = fp32_buf[5728u + r];
            uint row = 4704u + r * NNET_HID_DIM;
            for (uint i = 0u; i < NNET_HID_DIM; ++i) acc += hn[i] * fp32_buf[row + i];
            h[r] += res_scale * nn_silu(acc);
        }
    }
    float outv[NNET_OUT_DIM];
    for (uint r = 0u; r < NNET_OUT_DIM; ++r) {
        float acc = fp32_buf[6016u + r];
        uint row = 5760u + r * NNET_HID_DIM;
        for (uint i = 0u; i < NNET_HID_DIM; ++i) acc += h[i] * fp32_buf[row + i];
        outv[r] = acc;
    }
    out_buf[tid.y * args.width + tid.x] = nn_pack_pbr_out(outv, args.strength);
}

float nn_load_fp16(StructuredBuffer<uint> buf, uint idx) {
    return nn_unpack_f16(buf[idx >> 1u], idx & 1u);
}

float2 nn_sample_hash_fp16(StructuredBuffer<uint> buf, uint level, float2 uv, float res) {
    float2 p = uv * res;
    int2 c0 = int2(floor(p));
    float2 f = frac(p);
    uint e00 = (level * NNET_HASH_ENT + nn_spatial_hash(c0, level)) * 2u;
    uint e10 = (level * NNET_HASH_ENT + nn_spatial_hash(c0 + int2(1, 0), level)) * 2u;
    uint e01 = (level * NNET_HASH_ENT + nn_spatial_hash(c0 + int2(0, 1), level)) * 2u;
    uint e11 = (level * NNET_HASH_ENT + nn_spatial_hash(c0 + int2(1, 1), level)) * 2u;
    return lerp(lerp(float2(nn_load_fp16(buf, e00), nn_load_fp16(buf, e00 + 1u)),
                     float2(nn_load_fp16(buf, e10), nn_load_fp16(buf, e10 + 1u)), f.x),
                lerp(float2(nn_load_fp16(buf, e01), nn_load_fp16(buf, e01 + 1u)),
                     float2(nn_load_fp16(buf, e11), nn_load_fp16(buf, e11 + 1u)), f.x), f.y);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void cs_nnet_eval_fp16(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<NNetDispatchArgs> args,
    StructuredBuffer<uint> fp16_buf,
    RWStructuredBuffer<NNetPbrOut> out_buf
) {
    if (tid.x >= args.width || tid.y >= args.height) return;
    float2 uv = (float2(tid.xy) + 0.5f) / float2(float(args.width), float(args.height));
    float feat[NNET_IN_DIM];
    float res = float(max(args.hash_base_res, 8u));
    [unroll]
    for (uint l = 0u; l < NNET_HASH_LVLS; ++l) {
        float2 hf = nn_sample_hash_fp16(fp16_buf, l, uv, res);
        feat[l * 2u + 0u] = hf.x; feat[l * 2u + 1u] = hf.y; res *= 2.0f;
    }
    float f8[8];
    nn_fill_fourier8(uv, f8);
    [unroll] for (uint i = 0u; i < 8u; ++i) feat[8u + i] = f8[i];

    float h[NNET_HID_DIM];
    for (uint r = 0u; r < NNET_HID_DIM; ++r) {
        float acc = nn_load_fp16(fp16_buf, 4608u + r);
        uint row = 4096u + r * NNET_IN_DIM;
        for (uint i = 0u; i < NNET_IN_DIM; ++i) acc += feat[i] * nn_load_fp16(fp16_buf, row + i);
        h[r] = nn_silu(acc);
    }
    uint loop_k = clamp(args.loop_k, 1u, 4u);
    float res_scale = rsqrt(float(loop_k));
    for (uint k = 0u; k < loop_k; ++k) {
        float mean = 0.0f, var = 0.0f;
        for (uint i = 0u; i < NNET_HID_DIM; ++i) mean += h[i];
        mean *= (1.0f / float(NNET_HID_DIM));
        for (uint i = 0u; i < NNET_HID_DIM; ++i) { float d = h[i] - mean; var += d * d; }
        float inv_std = rsqrt(var * (1.0f / float(NNET_HID_DIM)) + 1e-5f);
        float hn[NNET_HID_DIM];
        for (uint i = 0u; i < NNET_HID_DIM; ++i) hn[i] = ((h[i] - mean) * inv_std) * nn_load_fp16(fp16_buf, 4640u + i) + nn_load_fp16(fp16_buf, 4672u + i);
        for (uint r = 0u; r < NNET_HID_DIM; ++r) {
            float acc = nn_load_fp16(fp16_buf, 5728u + r);
            uint row = 4704u + r * NNET_HID_DIM;
            for (uint i = 0u; i < NNET_HID_DIM; ++i) acc += hn[i] * nn_load_fp16(fp16_buf, row + i);
            h[r] += res_scale * nn_silu(acc);
        }
    }
    float outv[NNET_OUT_DIM];
    for (uint r = 0u; r < NNET_OUT_DIM; ++r) {
        float acc = nn_load_fp16(fp16_buf, 6016u + r);
        uint row = 5760u + r * NNET_HID_DIM;
        for (uint i = 0u; i < NNET_HID_DIM; ++i) acc += h[i] * nn_load_fp16(fp16_buf, row + i);
        outv[r] = acc;
    }
    out_buf[tid.y * args.width + tid.x] = nn_pack_pbr_out(outv, args.strength);
}
