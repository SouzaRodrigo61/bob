// Plumb Compact Neural Runtime — .nnet Block-16 INT8 + groupshared + dp4a (MIT)
// Zero PNGs, ZERO #if/#ifdef/#elif directives, 100% portable Slang:
//   Metal 3.2 (metallib_3_2 + AIR), DXIL/HLSL SM 6.6, Vulkan SPIR-V 1.5, CPU sharedlib.
// Architecture: Looped Residual MLP (16->32->[Pre-LN + 32->32 SIREN]*K->8, K=2..3, 1/sqrt(K))
//   + Block-16 INT8 weights (18 B / 16 weights = -71.9% vs FP32) + dot4add_i8packed (dp4a)
//   + cooperative groupshared load + GroupMemoryBarrierWithGroupSync() + OpticsBRDF (112 B FP16).

static const uint  NNET_MAGIC_U32    = 0x54454E4Eu; // "NNET" little-endian
static const uint  NNET_VERSION_U32  = 1u;
static const uint  NNET_HEADER_WORDS = 16u;         // 64-byte header
static const uint  NNET_D_IN         = 16u;
static const uint  NNET_D_H          = 32u;
static const uint  NNET_D_OUT        = 8u;
static const uint  NNET_MAX_K        = 3u;
static const uint  NNET_BLOCKS_IN    = 32u;         // 32 * 1
static const uint  NNET_BLOCKS_LOOP  = 64u;         // 32 * 2
static const uint  NNET_NUM_BLOCKS   = 112u;        // 1,792 weights
static const uint  NNET_SCALE_OFF    = 464u;        // 16 + 112*4
static const uint  NNET_AUX_OFF      = 520u;        // 464 + 56
static const uint  NNET_OPTICS_OFF   = 684u;        // 520 + 164
static const uint  NNET_TOTAL_WORDS  = 712u;        // 2,848 B (2.78 KB << 16 KB)
static const float NNET_TWO_PI       = 6.28318530718f;

groupshared uint gs_nnet_words[NNET_TOTAL_WORDS];

interface INnetStore {
    uint load_u32(uint word_idx);
}
struct NnetGsStore : INnetStore {
    uint load_u32(uint word_idx) { return gs_nnet_words[word_idx]; }
};
struct NnetBufStore : INnetStore {
    StructuredBuffer<uint> buf;
    uint load_u32(uint word_idx) { return buf[word_idx]; }
};

struct NnetMicroReliefOut {
    float3 delta_albedo;
    float2 delta_normal_xy;
    float  delta_roughness;
    float  delta_ao;
};

struct NnetOpticsOut {
    float3 delta_spec;
    float  delta_sheen;
};

float nnet_tanh_fast(float x) { return x / (1.0f + abs(x)); }

float2 nnet_warp_uv(float2 uv_m) {
    float2 p = frac(uv_m * float2(0.371f, 0.293f) + float2(0.13f, 0.41f)) - 0.5f;
    float2 w = p * (0.25f - p * p) * 0.32f;
    return uv_m + float2(w.y, -w.x);
}

uint nnet_pack_i8x4(int a, int b, int c, int d) {
    return (uint(clamp(a, -127, 127)) & 0xFFu)
         | ((uint(clamp(b, -127, 127)) & 0xFFu) << 8u)
         | ((uint(clamp(c, -127, 127)) & 0xFFu) << 16u)
         | ((uint(clamp(d, -127, 127)) & 0xFFu) << 24u);
}

uint4 nnet_quantize16(float x[16], out float scale) {
    float amax = 1e-6f;
    [unroll] for (uint i = 0u; i < 16u; ++i) amax = max(amax, abs(x[i]));
    scale = amax * (1.0f / 127.0f);
    float inv_s = 127.0f / amax;
    return uint4(
        nnet_pack_i8x4(int(round(x[0] * inv_s)), int(round(x[1] * inv_s)), int(round(x[2] * inv_s)), int(round(x[3] * inv_s))),
        nnet_pack_i8x4(int(round(x[4] * inv_s)), int(round(x[5] * inv_s)), int(round(x[6] * inv_s)), int(round(x[7] * inv_s))),
        nnet_pack_i8x4(int(round(x[8] * inv_s)), int(round(x[9] * inv_s)), int(round(x[10] * inv_s)), int(round(x[11] * inv_s))),
        nnet_pack_i8x4(int(round(x[12] * inv_s)), int(round(x[13] * inv_s)), int(round(x[14] * inv_s)), int(round(x[15] * inv_s)))
    );
}

float2 nnet_load_f16x2<S : INnetStore>(S store, uint word_idx) {
    uint w = store.load_u32(word_idx);
    return float2(f16tof32(w & 0xFFFFu), f16tof32(w >> 16u));
}

float nnet_load_f16<S : INnetStore>(S store, uint base_word, uint idx) {
    uint w = store.load_u32(base_word + (idx >> 1u));
    return f16tof32(((idx & 1u) == 0u) ? (w & 0xFFFFu) : (w >> 16u));
}

int nnet_dp4a_raw<S : INnetStore>(S store, uint block_idx, uint4 qx) {
    uint w_off = NNET_HEADER_WORDS + (block_idx << 2u);
    int idot = 0;
    idot = dot4add_i8packed(qx.x, store.load_u32(w_off + 0u), idot);
    idot = dot4add_i8packed(qx.y, store.load_u32(w_off + 1u), idot);
    idot = dot4add_i8packed(qx.z, store.load_u32(w_off + 2u), idot);
    idot = dot4add_i8packed(qx.w, store.load_u32(w_off + 3u), idot);
    return idot;
}

float nnet_dp4a_pair<S : INnetStore>(S store, uint blk_even, uint4 q0, float s0, uint4 q1, float s1) {
    float2 sw = nnet_load_f16x2(store, NNET_SCALE_OFF + (blk_even >> 1u));
    return float(nnet_dp4a_raw(store, blk_even, q0)) * (s0 * sw.x)
         + float(nnet_dp4a_raw(store, blk_even + 1u, q1)) * (s1 * sw.y);
}

void nnet_build_input(
    float2 uv_m, float base_height, float mip_lod, float mat_id, float base_rough, out float inp[16]
) {
    float ml = max(mip_lod, 0.0f);
    float ipe1 = 1.0f / (1.0f + ml * 0.35f), ipe2 = 1.0f / (1.0f + ml * 0.65f), ipe3 = 1.0f / (1.0f + ml * 1.05f);
    float2 uvw = nnet_warp_uv(uv_m);
    inp[0] = frac(uvw.x) * 2.0f - 1.0f; inp[1] = frac(uvw.y) * 2.0f - 1.0f;
    inp[2] = sin(NNET_TWO_PI * 1.0f * uvw.x) * ipe1; inp[3] = cos(NNET_TWO_PI * 1.0f * uvw.y) * ipe1;
    inp[4] = sin(NNET_TWO_PI * 2.0f * uvw.x) * ipe1; inp[5] = cos(NNET_TWO_PI * 2.0f * uvw.y) * ipe1;
    inp[6] = sin(NNET_TWO_PI * 3.73f * (uvw.x + 0.31f * uvw.y)) * ipe2;
    inp[7] = cos(NNET_TWO_PI * 3.73f * (uvw.y - 0.27f * uvw.x)) * ipe2;
    inp[8] = sin(NNET_TWO_PI * 7.19f * uvw.x) * ipe2; inp[9] = cos(NNET_TWO_PI * 7.19f * uvw.y) * ipe2;
    inp[10] = sin(NNET_TWO_PI * 13.73f * (uvw.x + 0.618f * uvw.y)) * ipe3;
    inp[11] = cos(NNET_TWO_PI * 17.41f * (uvw.y - 0.382f * uvw.x)) * ipe3;
    inp[12] = clamp(base_height, -1.0f, 1.0f); inp[13] = clamp(mip_lod * 0.25f, 0.0f, 2.0f);
    inp[14] = clamp(mat_id, 0.0f, 1.0f); inp[15] = clamp(base_rough, 0.0f, 1.0f);
}

void nnet_load_groupshared(StructuredBuffer<uint> nn_buf, uint local_tid, uint group_size) {
    for (uint i = local_tid; i < NNET_TOTAL_WORDS; i += group_size) gs_nnet_words[i] = nn_buf[i];
    GroupMemoryBarrierWithGroupSync();
}

// Generic Looped Residual MLP (Pre-LayerNorm + 1/sqrt(K) + Block-16 INT8 dp4a)
NnetMicroReliefOut nnet_eval_micro_relief<S : INnetStore>(
    S store, float2 uv_m, float base_height, float mip_lod, float mat_id, float base_rough,
    float strength, float mip_fade
) {
    NnetMicroReliefOut zero_out = { float3(0.0f), float2(0.0f), 0.0f, 0.0f };
    if (strength <= 1e-4f || store.load_u32(0u) != NNET_MAGIC_U32) return zero_out;
    float att = saturate(strength) * exp(-max(mip_lod, 0.0f) * max(mip_fade, 0.0f));
    if (att <= 1e-4f) return zero_out;

    float inp[16];
    nnet_build_input(uv_m, base_height, mip_lod, mat_id, base_rough, inp);
    float sx_in;
    uint4 qin = nnet_quantize16(inp, sx_in);

    float w0 = max(asfloat(store.load_u32(12u)), 1.0f);
    uint loop_k = clamp(store.load_u32(7u), 2u, NNET_MAX_K);
    float inv_sqrt_k = rsqrt(float(loop_k));

    float h0[16], h1[16];
    for (uint p = 0u; p < 16u; ++p) {
        uint j0 = p * 2u;
        float2 bs = nnet_load_f16x2(store, NNET_AUX_OFF + p);
        float2 sw = nnet_load_f16x2(store, NNET_SCALE_OFF + p);
        float v0 = sin(w0 * (bs.x + float(nnet_dp4a_raw(store, j0, qin)) * (sx_in * sw.x)));
        float v1 = sin(w0 * (bs.y + float(nnet_dp4a_raw(store, j0 + 1u, qin)) * (sx_in * sw.y)));
        if (p < 8u) { h0[j0] = v0; h0[j0 + 1u] = v1; } else { h1[j0 - 16u] = v0; h1[j0 - 15u] = v1; }
    }

    for (uint k = 0u; k < loop_k; ++k) {
        float mean = 0.0f, var = 0.0f;
        [unroll] for (uint i = 0u; i < 16u; ++i) mean += h0[i] + h1[i];
        mean *= (1.0f / 32.0f);
        [unroll] for (uint i = 0u; i < 16u; ++i) { float d0 = h0[i] - mean, d1 = h1[i] - mean; var += d0 * d0 + d1 * d1; }
        float inv_std = rsqrt(var * (1.0f / 32.0f) + 1e-5f);

        uint ln_w = NNET_AUX_OFF + 16u + k * 48u;
        float n0[16], n1[16];
        for (uint p = 0u; p < 8u; ++p) {
            uint i0 = p * 2u;
            float2 g0 = nnet_load_f16x2(store, ln_w + p), b0 = nnet_load_f16x2(store, ln_w + 16u + p);
            n0[i0] = (h0[i0] - mean) * inv_std * g0.x + b0.x; n0[i0 + 1u] = (h0[i0 + 1u] - mean) * inv_std * g0.y + b0.y;
            float2 g1 = nnet_load_f16x2(store, ln_w + 8u + p), b1 = nnet_load_f16x2(store, ln_w + 24u + p);
            n1[i0] = (h1[i0] - mean) * inv_std * g1.x + b1.x; n1[i0 + 1u] = (h1[i0 + 1u] - mean) * inv_std * g1.y + b1.y;
        }
        float s0, s1;
        uint4 q0 = nnet_quantize16(n0, s0), q1 = nnet_quantize16(n1, s1);

        for (uint p = 0u; p < 8u; ++p) {
            uint i0 = p * 2u;
            float2 bl0 = nnet_load_f16x2(store, ln_w + 32u + p);
            h0[i0]      += inv_sqrt_k * sin(bl0.x + nnet_dp4a_pair(store, NNET_BLOCKS_IN + (i0) * 2u, q0, s0, q1, s1));
            h0[i0 + 1u] += inv_sqrt_k * sin(bl0.y + nnet_dp4a_pair(store, NNET_BLOCKS_IN + (i0 + 1u) * 2u, q0, s0, q1, s1));
            float2 bl1 = nnet_load_f16x2(store, ln_w + 40u + p);
            h1[i0]      += inv_sqrt_k * sin(bl1.x + nnet_dp4a_pair(store, NNET_BLOCKS_IN + (16u + i0) * 2u, q0, s0, q1, s1));
            h1[i0 + 1u] += inv_sqrt_k * sin(bl1.y + nnet_dp4a_pair(store, NNET_BLOCKS_IN + (17u + i0) * 2u, q0, s0, q1, s1));
        }
    }

    float sh0, sh1;
    uint4 qh0 = nnet_quantize16(h0, sh0), qh1 = nnet_quantize16(h1, sh1);
    float outv[8];
    uint bout_w = NNET_AUX_OFF + 16u + NNET_MAX_K * 48u;
    for (uint p = 0u; p < 4u; ++p) {
        uint o0 = p * 2u;
        float2 bo = nnet_load_f16x2(store, bout_w + p);
        outv[o0]      = bo.x + nnet_dp4a_pair(store, NNET_BLOCKS_IN + NNET_BLOCKS_LOOP + o0 * 2u, qh0, sh0, qh1, sh1);
        outv[o0 + 1u] = bo.y + nnet_dp4a_pair(store, NNET_BLOCKS_IN + NNET_BLOCKS_LOOP + (o0 + 1u) * 2u, qh0, sh0, qh1, sh1);
    }
    NnetMicroReliefOut ev;
    ev.delta_albedo    = float3(nnet_tanh_fast(outv[0]), nnet_tanh_fast(outv[1]), nnet_tanh_fast(outv[2])) * (0.28f * att);
    ev.delta_normal_xy = float2(nnet_tanh_fast(outv[3]), nnet_tanh_fast(outv[4])) * (0.85f * att);
    ev.delta_roughness = nnet_tanh_fast(outv[5]) * (0.22f * att);
    ev.delta_ao        = nnet_tanh_fast(outv[6]) * (0.28f * att);
    return ev;
}

NnetOpticsOut nnet_eval_optics<S : INnetStore>(
    S store, float NdotV, float NdotL, float HdotT, float base_rough, float sheen_id, float strength
) {
    NnetOpticsOut zero_out = { float3(0.0f), 0.0f };
    if (strength <= 1e-4f || store.load_u32(0u) != NNET_MAGIC_U32) return zero_out;
    float nv = saturate(NdotV), nl = saturate(NdotL), r = clamp(base_rough, 0.04f, 0.99f);
    float grazing = (1.0f - nv) * (1.0f - nv) * (1.0f - nv);
    float inp[8] = { nv, nl, clamp(HdotT, -1.0f, 1.0f), r, clamp(sheen_id, 0.0f, 1.0f), grazing, nv * nl, 1.0f - r };
    float h[4], ov[4];
    for (uint j = 0u; j < 4u; ++j) {
        float acc = nnet_load_f16(store, NNET_OPTICS_OFF, 32u + j);
        for (uint i = 0u; i < 8u; ++i) acc += inp[i] * nnet_load_f16(store, NNET_OPTICS_OFF, j * 8u + i);
        h[j] = max(acc, acc * 0.10f);
    }
    for (uint j = 0u; j < 4u; ++j) {
        float acc = nnet_load_f16(store, NNET_OPTICS_OFF, 52u + j);
        for (uint i = 0u; i < 4u; ++i) acc += h[i] * nnet_load_f16(store, NNET_OPTICS_OFF, 36u + j * 4u + i);
        ov[j] = acc;
    }
    float g_scale = saturate(strength) * (0.25f + 0.75f * grazing);
    NnetOpticsOut ev;
    ev.delta_spec  = float3(nnet_tanh_fast(ov[0]), nnet_tanh_fast(ov[1]), nnet_tanh_fast(ov[2])) * (0.14f * g_scale);
    ev.delta_sheen = saturate(nnet_tanh_fast(ov[3]) * 0.5f + 0.5f) * (0.16f * g_scale);
    return ev;
}

struct NnetEvalArgs { uint count; float strength, mip_fade, mat_id, sheen_id, _p0, _p1, _p2; };
struct NnetQuery { float4 uv_h_mip, nv_nl_ht_r; };
struct NnetEvalResult { float4 delta_alb_rough, delta_nxy_ao_sh, delta_spec_pad; };

[shader("compute")] [numthreads(64, 1, 1)]
void cs_nnet_eval(
    uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID,
    ConstantBuffer<NnetEvalArgs> args, StructuredBuffer<uint> nn_buf,
    StructuredBuffer<NnetQuery> queries, RWStructuredBuffer<NnetEvalResult> results
) {
    nnet_load_groupshared(nn_buf, gtid.x, 64u);
    if (tid.x >= args.count) return;
    NnetGsStore gs;
    NnetQuery q = queries[tid.x];
    NnetMicroReliefOut mr = nnet_eval_micro_relief(gs, q.uv_h_mip.xy, q.uv_h_mip.z, q.uv_h_mip.w, args.mat_id, q.nv_nl_ht_r.w, args.strength, args.mip_fade);
    NnetOpticsOut op = nnet_eval_optics(gs, q.nv_nl_ht_r.x, q.nv_nl_ht_r.y, q.nv_nl_ht_r.z, q.nv_nl_ht_r.w, args.sheen_id, args.strength);
    NnetEvalResult res = { float4(mr.delta_albedo, mr.delta_roughness), float4(mr.delta_normal_xy, mr.delta_ao, op.delta_sheen), float4(op.delta_spec, 0.0f) };
    results[tid.x] = res;
}

[shader("compute")] [numthreads(64, 1, 1)]
void cs_nnet_eval_cpu(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<NnetEvalArgs> args, StructuredBuffer<uint> nn_buf,
    StructuredBuffer<NnetQuery> queries, RWStructuredBuffer<NnetEvalResult> results
) {
    if (tid.x >= args.count) return;
    NnetBufStore bs = { nn_buf };
    NnetQuery q = queries[tid.x];
    NnetMicroReliefOut mr = nnet_eval_micro_relief(bs, q.uv_h_mip.xy, q.uv_h_mip.z, q.uv_h_mip.w, args.mat_id, q.nv_nl_ht_r.w, args.strength, args.mip_fade);
    NnetOpticsOut op = nnet_eval_optics(bs, q.nv_nl_ht_r.x, q.nv_nl_ht_r.y, q.nv_nl_ht_r.z, q.nv_nl_ht_r.w, args.sheen_id, args.strength);
    NnetEvalResult res = { float4(mr.delta_albedo, mr.delta_roughness), float4(mr.delta_normal_xy, mr.delta_ao, op.delta_sheen), float4(op.delta_spec, 0.0f) };
    results[tid.x] = res;
}

[shader("compute")] [numthreads(8, 8, 1)]
void cs_nnet_micro_relief(
    uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID,
    ConstantBuffer<float4> nn_cfg, StructuredBuffer<uint> nn_buf,
    Texture2D<float4> in_lin, Texture2D<float> in_h,
    RWTexture2D<float4> out_na, RWTexture2D<float4> out_nn
) {
    nnet_load_groupshared(nn_buf, gtid.y * 8u + gtid.x, 64u);
    uint ow, oh; out_na.GetDimensions(ow, oh);
    if (tid.x >= ow || tid.y >= oh) return;
    float2 uv = (float2(tid.xy) + 0.5f) / float2(float(ow), float(oh));
    uint tw, th; in_lin.GetDimensions(tw, th);
    int2 sxy = int2(uv * float2(float(tw), float(th)));
    float4 ar = in_lin.Load(int3(sxy, 0));
    float bh = in_h.Load(int3(sxy, 0)) * 2.0f - 1.0f;
    NnetGsStore gs;
    NnetMicroReliefOut mr = nnet_eval_micro_relief(gs, uv, bh, 0.0f, nn_cfg.z, ar.a, 1.0f, nn_cfg.y);
    out_na[tid.xy] = float4(mr.delta_albedo, mr.delta_roughness);
    out_nn[tid.xy] = float4(mr.delta_normal_xy, mr.delta_ao, 0.0f);
}
