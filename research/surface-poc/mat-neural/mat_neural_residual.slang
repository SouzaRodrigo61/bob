// Plumb MatDetail-MLP — Universal Residual Neural Material Shader (MIT)
// Zero PNGs, 100% .slang + .mat.nn (<= 64 KB CC0 FP16 weights, exact: 448 B = 0.44 KB).
// Hardware-FP16 register-resident float4 SIMD Micro-MLPs in a single ConstantBuffer:
//   1. MicroRelief-MLP (8->8->7 SIREN, 135 params, 270 B FP16 <= 48 KB)
//      Inputs: IPE mip-attenuated Fourier + irrational harmonics of uv_warped, base_height, mat_id
//      Outputs: bounded mip-attenuated (delta_albedo, delta_normal_xy, delta_roughness, delta_ao)
//   2. OpticsBRDF-MLP  (8->4->4 LeakyReLU, 56 params, 112 B FP16 <= 16 KB)
//      Inputs: (NdotV, NdotL, HdotT, base_rough, sheen_id, grazing, NdotV*NdotL, 1-base_rough)
//      Outputs: bounded grazing-angle (delta_spec_rgb, delta_sheen)
// Targets: Metal MSL+AIR, Vulkan SPIR-V 1.5, D3D12 HLSL SM 6.0, CPU sharedlib.
// License: MIT / Apache-2.0 (shader), CC0-1.0 (weights).

#ifndef MAT_NEURAL_RESIDUAL_SLANG
#define MAT_NEURAL_RESIDUAL_SLANG

static const uint  MN_MAGIC_U32     = 0x4E4E544Du; // "MTNN" little-endian
static const uint  MN_VERSION_U32   = 1u;
static const uint  MN_RELIEF_IN     = 8u;
static const uint  MN_RELIEF_H      = 8u;
static const uint  MN_RELIEF_OUT    = 7u;
static const uint  MN_RELIEF_PARAMS = 135u;        // 8*8+8 + 8*7+7
static const uint  MN_OPTICS_IN     = 8u;
static const uint  MN_OPTICS_H      = 4u;
static const uint  MN_OPTICS_OUT    = 4u;
static const uint  MN_OPTICS_PARAMS = 56u;         // 8*4+4 + 4*4+4
static const uint  MN_TOTAL_PARAMS  = 191u;
static const uint  MN_CB_WORDS      = 96u;         // 192 FP16 = 384 B payload (total 448 B)
static const float MN_TWO_PI        = 6.28318530718f;
static const float MN_PHI           = 1.61803398875f;

// Direct binary map of .mat.nn file (64 B header + 384 B FP16 weights = 448 B <= 64 KB)
struct MatNeuralCB {
    uint4 hdr[4];
    uint  w[MN_CB_WORDS]; // 2 FP16 weights per uint32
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

float4 mn_load4(MatNeuralCB cb, uint idx_even) {
    uint wi = idx_even >> 1u;
    uint a = cb.w[wi], b = cb.w[wi + 1u];
    return float4(f16tof32(a & 0xFFFFu), f16tof32(a >> 16u), f16tof32(b & 0xFFFFu), f16tof32(b >> 16u));
}

float mn_load1(MatNeuralCB cb, uint idx) {
    uint word = cb.w[idx >> 1u];
    return f16tof32(((idx & 1u) == 0u) ? (word & 0xFFFFu) : (word >> 16u));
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

// --- 1. MicroRelief-MLP (8->8->7 SIREN, register-resident float4 SIMD, 1-cycle FP16) ---
MatMicroReliefOut mn_eval_micro_relief_mlp(
    MatNeuralCB cb,
    float2 uv_m,
    float  base_height,
    float  mip_lod,
    float  mat_id,
    float  base_rough,
    float  strength,
    float  mip_fade
) {
    MatMicroReliefOut zero_out = { float3(0.0f), float2(0.0f), 0.0f, 0.0f };
    if (strength <= 1e-4f || cb.hdr[0].x != MN_MAGIC_U32) return zero_out;

    float att = saturate(strength) * exp(-max(mip_lod, 0.0f) * max(mip_fade, 0.0f));
    if (att <= 1e-4f) return zero_out;

    // NeuMIP-style Integrated Positional Encoding (band-limit macro/meso/micro irrational harmonics)
    float ipe = 1.0f / (1.0f + max(mip_lod, 0.0f) * 0.45f);
    float ipe_hi = 1.0f / (1.0f + max(mip_lod, 0.0f) * 0.90f);
    float2 uvw = mn_warp_uv_nonperiodic(uv_m);
    float s1, c1, s2, c2;
    sincos(MN_TWO_PI * 1.37f * (uvw.x + 0.31f * uvw.y), s1, c1);
    sincos(MN_TWO_PI * 3.73f * (uvw.y - 0.27f * uvw.x), s2, c2);
    float4 x0 = float4(s1 * ipe, c1 * ipe, s2 * ipe, c2 * ipe);
    float4 x1 = float4(
        sin(MN_TWO_PI * 13.19f * (uvw.x + 0.618f * uvw.y)) * ipe_hi,
        cos(MN_TWO_PI * 17.41f * (uvw.y - 0.382f * uvw.x)) * ipe_hi,
        clamp(base_height, -1.0f, 1.0f),
        clamp(mat_id, 0.0f, 1.0f)
    );
    float w0 = max(asfloat(cb.hdr[3].x), 1.0f);

    // Hidden layer: 8 -> 8 (SIREN sin(w0 * z)), weights [0..63], bias [64..71]
    float4 b0 = mn_load4(cb, 64u), b1 = mn_load4(cb, 68u);
    float4 h0 = sin(w0 * (b0 + float4(
        dot(x0, mn_load4(cb,  0u)) + dot(x1, mn_load4(cb,  4u)),
        dot(x0, mn_load4(cb,  8u)) + dot(x1, mn_load4(cb, 12u)),
        dot(x0, mn_load4(cb, 16u)) + dot(x1, mn_load4(cb, 20u)),
        dot(x0, mn_load4(cb, 24u)) + dot(x1, mn_load4(cb, 28u))
    )));
    float4 h1 = sin(w0 * (b1 + float4(
        dot(x0, mn_load4(cb, 32u)) + dot(x1, mn_load4(cb, 36u)),
        dot(x0, mn_load4(cb, 40u)) + dot(x1, mn_load4(cb, 44u)),
        dot(x0, mn_load4(cb, 48u)) + dot(x1, mn_load4(cb, 52u)),
        dot(x0, mn_load4(cb, 56u)) + dot(x1, mn_load4(cb, 60u))
    )));

    // Output layer: 8 -> 7, weights [72..127], bias [128..134]
    float4 ob0 = mn_load4(cb, 128u);
    float o0 = ob0.x + dot(h0, mn_load4(cb,  72u)) + dot(h1, mn_load4(cb,  76u));
    float o1 = ob0.y + dot(h0, mn_load4(cb,  80u)) + dot(h1, mn_load4(cb,  84u));
    float o2 = ob0.z + dot(h0, mn_load4(cb,  88u)) + dot(h1, mn_load4(cb,  92u));
    float o3 = ob0.w + dot(h0, mn_load4(cb,  96u)) + dot(h1, mn_load4(cb, 100u));
    float o4 = mn_load1(cb, 132u) + dot(h0, mn_load4(cb, 104u)) + dot(h1, mn_load4(cb, 108u));
    float o5 = mn_load1(cb, 133u) + dot(h0, mn_load4(cb, 112u)) + dot(h1, mn_load4(cb, 116u));
    float o6 = mn_load1(cb, 134u) + dot(h0, mn_load4(cb, 120u)) + dot(h1, mn_load4(cb, 124u));

    MatMicroReliefOut ev;
    ev.delta_albedo    = float3(mn_tanh_fast(o0), mn_tanh_fast(o1), mn_tanh_fast(o2)) * (0.22f * att);
    ev.delta_normal_xy = float2(mn_tanh_fast(o3), mn_tanh_fast(o4)) * (0.42f * att);
    ev.delta_roughness = mn_tanh_fast(o5) * (0.14f * att);
    ev.delta_ao        = mn_tanh_fast(o6) * (0.18f * att);
    return ev;
}

// --- 2. OpticsBRDF-MLP (8->4->4 LeakyReLU, register-resident float4 SIMD) ---
MatOpticsResidualOut mn_eval_optics_brdf_mlp(
    MatNeuralCB cb,
    float NdotV,
    float NdotL,
    float HdotT,
    float base_rough,
    float sheen_id,
    float strength
) {
    MatOpticsResidualOut zero_out = { float3(0.0f), 0.0f };
    if (strength <= 1e-4f || cb.hdr[0].x != MN_MAGIC_U32) return zero_out;

    float nv = saturate(NdotV), nl = saturate(NdotL);
    float grazing = (1.0f - nv) * (1.0f - nv) * (1.0f - nv);
    float r = clamp(base_rough, 0.04f, 0.99f);
    float4 o0 = float4(nv, nl, clamp(HdotT, -1.0f, 1.0f), r);
    float4 o1 = float4(clamp(sheen_id, 0.0f, 1.0f), grazing, nv * nl, 1.0f - r);

    // Optics weights start at offset 136 (even-aligned; 1 pad weight at 135)
    // Hidden layer: 8 -> 4, weights [136..167], bias [168..171]
    float4 h = mn_lrelu4(mn_load4(cb, 168u) + float4(
        dot(o0, mn_load4(cb, 136u)) + dot(o1, mn_load4(cb, 140u)),
        dot(o0, mn_load4(cb, 144u)) + dot(o1, mn_load4(cb, 148u)),
        dot(o0, mn_load4(cb, 152u)) + dot(o1, mn_load4(cb, 156u)),
        dot(o0, mn_load4(cb, 160u)) + dot(o1, mn_load4(cb, 164u))
    ));

    // Output layer: 4 -> 4, weights [172..187], bias [188..191]
    float4 ov = mn_load4(cb, 188u) + float4(
        dot(h, mn_load4(cb, 172u)),
        dot(h, mn_load4(cb, 176u)),
        dot(h, mn_load4(cb, 180u)),
        dot(h, mn_load4(cb, 184u))
    );

    float g_scale = saturate(strength) * (0.25f + 0.75f * grazing);
    MatOpticsResidualOut ev;
    ev.delta_spec  = float3(mn_tanh_fast(ov.x), mn_tanh_fast(ov.y), mn_tanh_fast(ov.z)) * (0.14f * g_scale);
    ev.delta_sheen = saturate(mn_tanh_fast(ov.w) * 0.5f + 0.5f) * (0.16f * g_scale);
    return ev;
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
    ConstantBuffer<MatNeuralCB> nn_cb,
    StructuredBuffer<MatNeuralQuery> queries,
    RWStructuredBuffer<MatNeuralEvalResult> results
) {
    uint i = tid.x;
    if (i >= args.count) return;
    MatNeuralQuery q = queries[i];
    MatMicroReliefOut mr = mn_eval_micro_relief_mlp(
        nn_cb, q.uv_h_mip.xy, q.uv_h_mip.z, q.uv_h_mip.w,
        args.mat_id, q.nv_nl_ht_r.w, args.strength, args.mip_fade
    );
    MatOpticsResidualOut op = mn_eval_optics_brdf_mlp(
        nn_cb, q.nv_nl_ht_r.x, q.nv_nl_ht_r.y, q.nv_nl_ht_r.z,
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
