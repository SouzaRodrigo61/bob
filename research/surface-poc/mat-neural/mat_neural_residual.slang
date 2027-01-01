// Plumb MatDetail-MLP — Universal Residual Neural Material Shader (MIT)
// Zero PNGs, 100% .slang + .mat.nn (<= 64 KB CC0 FP16 weights, exact: 15,648 B = 15.28 KB).
// Implements 2 expressive GPU Micro-MLPs packed in a single .mat.nn binary:
//   1. MicroRelief-MLP (16->56->56->56->7 SIREN, 7,735 params, 15.11 KB FP16 <= 48 KB)
//      Inputs: multi-scale Fourier + irrational harmonics of uv_warped, base_height, mip_lod, mat_id
//      Outputs: bounded mip-attenuated (delta_albedo, delta_normal_xy, delta_roughness, delta_ao)
//   2. OpticsBRDF-MLP  (8->8->4 LeakyReLU, 56 params, 112 B FP16 <= 16 KB)
//      Inputs: (NdotV, NdotL, HdotT, base_rough, sheen_id, grazing, NdotV*NdotL, 1-base_rough)
//      Outputs: bounded grazing-angle (delta_spec_rgb, delta_sheen)
// Targets: Metal MSL+AIR, Vulkan SPIR-V 1.5, D3D12 HLSL SM 6.0, CPU sharedlib.
// License: MIT / Apache-2.0 (shader), CC0-1.0 (weights).

#ifndef MAT_NEURAL_RESIDUAL_SLANG
#define MAT_NEURAL_RESIDUAL_SLANG

static const uint  MN_MAGIC_U32     = 0x4E4E544Du; // "MTNN" little-endian
static const uint  MN_VERSION_U32   = 1u;
static const uint  MN_HEADER_U32    = 16u;         // 64-byte header
static const uint  MN_RELIEF_IN     = 16u;
static const uint  MN_RELIEF_H      = 56u;
static const uint  MN_RELIEF_OUT    = 7u;
static const uint  MN_RELIEF_PARAMS = 7735u;       // 16*56+56 + 56*56+56 + 56*56+56 + 56*7+7
static const uint  MN_OPTICS_OFFSET = 7736u;       // even-aligned FP16 index after 7,735 relief weights
static const uint  MN_OPTICS_IN     = 8u;
static const uint  MN_OPTICS_H      = 4u;
static const uint  MN_OPTICS_OUT    = 4u;
static const uint  MN_OPTICS_PARAMS = 56u;         // 8*4+4 + 4*4+4
static const uint  MN_TOTAL_PARAMS  = 7791u;
static const float MN_TWO_PI        = 6.28318530718f;
static const float MN_PHI           = 1.61803398875f;

// Tiny 128-byte ConstantBuffer for live per-fragment OpticsBRDF-MLP (1-cycle constant cache)
struct MatOpticsCB {
    uint4 hdr;    // x=magic, y=version, z=flags, w=reserved
    uint  w[28];  // 56 FP16 weights packed as 28 uint32 (112 B)
};

struct MatMicroReliefOut {
    float3 delta_albedo;
    float2 delta_normal_xy;
    float  delta_roughness;
    float  delta_ao;
};

struct MatOpticsResidualOut {
    float3 delta_spec;
    float  delta_sheen;
};

float mn_load_buf(StructuredBuffer<uint> buf, uint idx) {
    uint word = buf[MN_HEADER_U32 + (idx >> 1u)];
    return f16tof32(((idx & 1u) == 0u) ? (word & 0xFFFFu) : (word >> 16u));
}

float4 mn_load4_opt(MatOpticsCB cb, uint idx_even) {
    uint wi = idx_even >> 1u;
    uint a = cb.w[wi], b = cb.w[wi + 1u];
    return float4(f16tof32(a & 0xFFFFu), f16tof32(a >> 16u), f16tof32(b & 0xFFFFu), f16tof32(b >> 16u));
}

float4 mn_lrelu4(float4 x) { return max(x, x * 0.10f); }

float mn_tanh_fast(float x) {
    return x / (1.0f + abs(x));
}

float2 mn_warp_uv_nonperiodic(float2 uv_m) {
    float2 p = frac(uv_m * float2(0.371f, 0.293f) + float2(0.13f, 0.41f)) - 0.5f;
    float2 w = p * (0.25f - p * p) * 0.32f;
    return uv_m + float2(w.y, -w.x);
}

// --- 1. MicroRelief-MLP (16->56->56->56->7 SIREN, 15.11 KB FP16, NeuMIP IPE) ---
MatMicroReliefOut mn_eval_micro_relief_mlp(
    StructuredBuffer<uint> nn_buf,
    float2 uv_m,
    float  base_height,
    float  mip_lod,
    float  mat_id,
    float  base_rough,
    float  strength,
    float  mip_fade
) {
    MatMicroReliefOut zero_out = { float3(0.0f), float2(0.0f), 0.0f, 0.0f };
    if (strength <= 1e-4f || nn_buf[0u] != MN_MAGIC_U32) return zero_out;

    float att = saturate(strength) * exp(-max(mip_lod, 0.0f) * max(mip_fade, 0.0f));
    if (att <= 1e-4f) return zero_out;

    float ipe1 = 1.0f / (1.0f + max(mip_lod, 0.0f) * 0.35f);
    float ipe2 = 1.0f / (1.0f + max(mip_lod, 0.0f) * 0.65f);
    float ipe3 = 1.0f / (1.0f + max(mip_lod, 0.0f) * 1.05f);
    float2 uvw = mn_warp_uv_nonperiodic(uv_m);

    float inp[MN_RELIEF_IN] = {
        frac(uvw.x) * 2.0f - 1.0f,
        frac(uvw.y) * 2.0f - 1.0f,
        sin(MN_TWO_PI * 1.0f * uvw.x) * ipe1,
        cos(MN_TWO_PI * 1.0f * uvw.y) * ipe1,
        sin(MN_TWO_PI * 2.0f * uvw.x) * ipe1,
        cos(MN_TWO_PI * 2.0f * uvw.y) * ipe1,
        sin(MN_TWO_PI * 3.73f * (uvw.x + 0.31f * uvw.y)) * ipe2,
        cos(MN_TWO_PI * 3.73f * (uvw.y - 0.27f * uvw.x)) * ipe2,
        sin(MN_TWO_PI * 7.19f * uvw.x) * ipe2,
        cos(MN_TWO_PI * 7.19f * uvw.y) * ipe2,
        sin(MN_TWO_PI * 13.73f * (uvw.x + 0.618f * uvw.y)) * ipe3,
        cos(MN_TWO_PI * 17.41f * (uvw.y - 0.382f * uvw.x)) * ipe3,
        clamp(base_height, -1.0f, 1.0f),
        clamp(mip_lod * 0.25f, 0.0f, 2.0f),
        clamp(mat_id, 0.0f, 1.0f),
        clamp(base_rough, 0.0f, 1.0f)
    };

    float w0 = max(asfloat(nn_buf[12u]), 1.0f);
    uint off = 0u;

    // Layer 0: 16 -> 56 (SIREN sin(w0 * z))
    float h0[MN_RELIEF_H];
    for (uint j = 0u; j < MN_RELIEF_H; ++j) {
        uint row = off + j * MN_RELIEF_IN;
        float acc = mn_load_buf(nn_buf, off + MN_RELIEF_H * MN_RELIEF_IN + j);
        for (uint i = 0u; i < MN_RELIEF_IN; ++i) acc += inp[i] * mn_load_buf(nn_buf, row + i);
        h0[j] = sin(w0 * acc);
    }
    off += MN_RELIEF_H * (MN_RELIEF_IN + 1u);

    // Layer 1: 56 -> 56 (SIREN sin(z))
    float h1[MN_RELIEF_H];
    for (uint j = 0u; j < MN_RELIEF_H; ++j) {
        uint row = off + j * MN_RELIEF_H;
        float acc = mn_load_buf(nn_buf, off + MN_RELIEF_H * MN_RELIEF_H + j);
        for (uint i = 0u; i < MN_RELIEF_H; ++i) acc += h0[i] * mn_load_buf(nn_buf, row + i);
        h1[j] = sin(acc);
    }
    off += MN_RELIEF_H * (MN_RELIEF_H + 1u);

    // Layer 2: 56 -> 56 (SIREN sin(z))
    float h2[MN_RELIEF_H];
    for (uint j = 0u; j < MN_RELIEF_H; ++j) {
        uint row = off + j * MN_RELIEF_H;
        float acc = mn_load_buf(nn_buf, off + MN_RELIEF_H * MN_RELIEF_H + j);
        for (uint i = 0u; i < MN_RELIEF_H; ++i) acc += h1[i] * mn_load_buf(nn_buf, row + i);
        h2[j] = sin(acc);
    }
    off += MN_RELIEF_H * (MN_RELIEF_H + 1u);

    // Output layer: 56 -> 7
    float outv[MN_RELIEF_OUT];
    for (uint k = 0u; k < MN_RELIEF_OUT; ++k) {
        uint row = off + k * MN_RELIEF_H;
        float acc = mn_load_buf(nn_buf, off + MN_RELIEF_OUT * MN_RELIEF_H + k);
        for (uint i = 0u; i < MN_RELIEF_H; ++i) acc += h2[i] * mn_load_buf(nn_buf, row + i);
        outv[k] = acc;
    }

    MatMicroReliefOut ev;
    ev.delta_albedo    = float3(mn_tanh_fast(outv[0]), mn_tanh_fast(outv[1]), mn_tanh_fast(outv[2])) * (0.28f * att);
    ev.delta_normal_xy = float2(mn_tanh_fast(outv[3]), mn_tanh_fast(outv[4])) * (0.85f * att);
    ev.delta_roughness = mn_tanh_fast(outv[5]) * (0.22f * att);
    ev.delta_ao        = mn_tanh_fast(outv[6]) * (0.28f * att);
    return ev;
}

// --- 2. OpticsBRDF-MLP (8->4->4 LeakyReLU, register-resident float4 SIMD in 128B CB) ---
MatOpticsResidualOut mn_eval_optics_brdf_cb(
    MatOpticsCB cb,
    float NdotV,
    float NdotL,
    float HdotT,
    float base_rough,
    float sheen_id,
    float strength
) {
    MatOpticsResidualOut zero_out = { float3(0.0f), 0.0f };
    if (strength <= 1e-4f || cb.hdr.x != MN_MAGIC_U32) return zero_out;

    float nv = saturate(NdotV), nl = saturate(NdotL);
    float grazing = (1.0f - nv) * (1.0f - nv) * (1.0f - nv);
    float r = clamp(base_rough, 0.04f, 0.99f);
    float4 o0 = float4(nv, nl, clamp(HdotT, -1.0f, 1.0f), r);
    float4 o1 = float4(clamp(sheen_id, 0.0f, 1.0f), grazing, nv * nl, 1.0f - r);

    float4 h = mn_lrelu4(mn_load4_opt(cb, 32u) + float4(
        dot(o0, mn_load4_opt(cb,  0u)) + dot(o1, mn_load4_opt(cb,  4u)),
        dot(o0, mn_load4_opt(cb,  8u)) + dot(o1, mn_load4_opt(cb, 12u)),
        dot(o0, mn_load4_opt(cb, 16u)) + dot(o1, mn_load4_opt(cb, 20u)),
        dot(o0, mn_load4_opt(cb, 24u)) + dot(o1, mn_load4_opt(cb, 28u))
    ));
    float4 ov = mn_load4_opt(cb, 52u) + float4(
        dot(h, mn_load4_opt(cb, 36u)),
        dot(h, mn_load4_opt(cb, 40u)),
        dot(h, mn_load4_opt(cb, 44u)),
        dot(h, mn_load4_opt(cb, 48u))
    );

    float g_scale = saturate(strength) * (0.25f + 0.75f * grazing);
    MatOpticsResidualOut ev;
    ev.delta_spec  = float3(mn_tanh_fast(ov.x), mn_tanh_fast(ov.y), mn_tanh_fast(ov.z)) * (0.14f * g_scale);
    ev.delta_sheen = saturate(mn_tanh_fast(ov.w) * 0.5f + 0.5f) * (0.16f * g_scale);
    return ev;
}

// Helper: evaluate OpticsBRDF-MLP directly from full .mat.nn StructuredBuffer<uint>
MatOpticsResidualOut mn_eval_optics_brdf_buf(
    StructuredBuffer<uint> nn_buf,
    float NdotV, float NdotL, float HdotT, float base_rough, float sheen_id, float strength
) {
    MatOpticsCB cb;
    cb.hdr = uint4(nn_buf[0u], nn_buf[1u], nn_buf[2u], nn_buf[3u]);
    uint base_w = MN_HEADER_U32 + (MN_OPTICS_OFFSET >> 1u);
    [unroll]
    for (uint i = 0u; i < 28u; ++i) cb.w[i] = nn_buf[base_w + i];
    return mn_eval_optics_brdf_cb(cb, NdotV, NdotL, HdotT, base_rough, sheen_id, strength);
}

#ifndef MAT_NEURAL_NO_ENTRY
struct MatNeuralEvalArgs {
    uint  count;
    float strength;
    float mip_fade;
    float mat_id;
    float sheen_id;
    float _p0, _p1, _p2;
};

struct MatNeuralQuery {
    float4 uv_h_mip;     // xy=uv_m, z=base_height, w=mip_lod
    float4 nv_nl_ht_r;   // x=NdotV, y=NdotL, z=HdotT, w=base_rough
};

struct MatNeuralEvalResult {
    float4 delta_alb_rough; // xyz=delta_albedo, w=delta_roughness
    float4 delta_nxy_ao_sh; // xy=delta_normal_xy, z=delta_ao, w=delta_sheen
    float4 delta_spec_pad;  // xyz=delta_spec, w=0
};

[shader("compute")]
[numthreads(64, 1, 1)]
void cs_mat_neural_eval(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<MatNeuralEvalArgs> args,
    StructuredBuffer<uint> nn_buf,
    StructuredBuffer<MatNeuralQuery> queries,
    RWStructuredBuffer<MatNeuralEvalResult> results
) {
    uint i = tid.x;
    if (i >= args.count) return;
    MatNeuralQuery q = queries[i];
    MatMicroReliefOut mr = mn_eval_micro_relief_mlp(
        nn_buf, q.uv_h_mip.xy, q.uv_h_mip.z, q.uv_h_mip.w,
        args.mat_id, q.nv_nl_ht_r.w, args.strength, args.mip_fade
    );
    MatOpticsResidualOut op = mn_eval_optics_brdf_buf(
        nn_buf, q.nv_nl_ht_r.x, q.nv_nl_ht_r.y, q.nv_nl_ht_r.z,
        q.nv_nl_ht_r.w, args.sheen_id, args.strength
    );
    MatNeuralEvalResult res;
    res.delta_alb_rough = float4(mr.delta_albedo, mr.delta_roughness);
    res.delta_nxy_ao_sh = float4(mr.delta_normal_xy, mr.delta_ao, op.delta_sheen);
    res.delta_spec_pad  = float4(op.delta_spec, 0.0f);
    results[i] = res;
}
#endif

#endif // MAT_NEURAL_RESIDUAL_SLANG
