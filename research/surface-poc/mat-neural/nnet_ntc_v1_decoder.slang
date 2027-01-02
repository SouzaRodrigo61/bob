// Bob NTC Block-16 INT8 (.nnet v1) Single-Source Zero-#if Slang Compute Decoder (100% MIT).
// 1:1 binary-aligned with aethera-engine nnet_ntc_material.hpp & terrain_ntc_decode_cs.slang:
//   - 4-level Block-16 symmetric INT8 Feature Pyramid (L0:2ch, L1:4ch, L2:4ch, L3:6ch = 16ch)
//   - Tiny Residual MLP Decoder (16 -> 32 -> 32 -> 8, SiLU + skip, Block-16 INT8 weights, FP16 biases)
//   - Cooperative threadgroup staging (~7.3 KB LDS) + GroupMemoryBarrierWithGroupSync()
//   - Compiles cleanly with ZERO #if directives to Metal 3.2 + AIR, HLSL SM 6.6, SPIR-V 1.5, and CPU sharedlib.

static const uint kGroupDim = 16u, kDecInVec4 = 4u, kDecHidden = 32u, kDecHiddenVec4 = 8u, kDecOut = 8u;

struct NtcDecodeParams {
    float4 tileUvRect;      // xy: uvOrigin, zw: uvSpan
    uint4 tileDims;         // x: width, y: height, z: gutterPx, w: flags (bit0: wrap UV)
    uint4 pyrGrids;         // x: G0 (256), y: G1 (128), z: G2 (64), w: G3 (32)
    uint4 pyrQWordOffsets;  // uint word offsets in ntcBlob for qL0..qL3
    uint4 pyrSWordOffsets;  // uint word offsets in ntcBlob for sL0..sL3
    uint4 mlpQWordOffsets;  // x: qW1, y: qW2, z: qW3, w: b1
    uint4 mlpSWordOffsets;  // x: sW1, y: sW2, z: sW3, w: b2
    uint4 mlpExtraOffsets;  // x: b3, y: queryCount (CPU batch), z: reserved, w: reserved
};

struct NtcTexelOut { float4 albedoRough; float4 normalHeight; float ao; };

groupshared float4 gsW1[kDecHidden * kDecInVec4];
groupshared float4 gsW2[kDecHidden * kDecHiddenVec4];
groupshared float4 gsW3[kDecOut * kDecHiddenVec4];
groupshared float gsB1[kDecHidden];
groupshared float gsB2[kDecHidden];
groupshared float gsB3[kDecOut];

static float halfBitsToFloat(uint h) {
    const uint sign = (h & 0x8000u) << 16u, exp = (h >> 10u) & 0x1Fu, mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return asfloat(sign);
        const float sub = float(mant) * (1.0f / 16777216.0f);
        return (sign != 0u) ? -sub : sub;
    }
    if (exp == 31u) return 0.0f;
    return asfloat(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

static float readHalfScalar(StructuredBuffer<uint> blob, uint baseWordOff, uint idx) {
    const uint packed = blob[baseWordOff + (idx >> 1u)];
    return halfBitsToFloat(((idx & 1u) == 0u) ? (packed & 0xFFFFu) : ((packed >> 16u) & 0xFFFFu));
}

static float4 unpackInt8x4(uint word) {
    const uint4 u = uint4(word & 0xFFu, (word >> 8u) & 0xFFu, (word >> 16u) & 0xFFu, (word >> 24u) & 0xFFu);
    return float4(int4(u) - int4((u & uint4(0x80u)) << 1u));
}

static float sigmoidSafe(float x) { return 1.0f / (1.0f + exp(-x)); }
static float silu(float x) { return x * sigmoidSafe(x); }

static void stageMlpWeightsToLds(uint flatTid, NtcDecodeParams p, StructuredBuffer<uint> blob) {
    gsW2[flatTid] = unpackInt8x4(blob[p.mlpQWordOffsets.y + flatTid]) * readHalfScalar(blob, p.mlpSWordOffsets.y, flatTid >> 2u);
    if (flatTid < 128u) gsW1[flatTid] = unpackInt8x4(blob[p.mlpQWordOffsets.x + flatTid]) * readHalfScalar(blob, p.mlpSWordOffsets.x, flatTid >> 2u);
    if (flatTid < 64u) gsW3[flatTid] = unpackInt8x4(blob[p.mlpQWordOffsets.z + flatTid]) * readHalfScalar(blob, p.mlpSWordOffsets.z, flatTid >> 2u);
    if (flatTid < kDecHidden) {
        gsB1[flatTid] = readHalfScalar(blob, p.mlpQWordOffsets.w, flatTid);
        gsB2[flatTid] = readHalfScalar(blob, p.mlpSWordOffsets.w, flatTid);
    }
    if (flatTid < kDecOut) gsB3[flatTid] = readHalfScalar(blob, p.mlpExtraOffsets.x, flatTid);
}

static float2 fetchLevel2(StructuredBuffer<uint> blob, uint qBase, uint sBase, uint texelIdx) {
    const uint elemBase = texelIdx << 1u;
    const float4 q4 = unpackInt8x4(blob[qBase + (elemBase >> 2u)]);
    const float s = readHalfScalar(blob, sBase, elemBase >> 4u);
    return ((elemBase & 2u) == 0u) ? (q4.xy * s) : (q4.zw * s);
}

static float4 fetchLevel4(StructuredBuffer<uint> blob, uint qBase, uint sBase, uint texelIdx) {
    return unpackInt8x4(blob[qBase + texelIdx]) * readHalfScalar(blob, sBase, texelIdx >> 2u);
}

static void fetchLevel6(StructuredBuffer<uint> blob, uint qBase, uint sBase, uint texelIdx, out float2 out01, out float4 out25) {
    const uint elemBase = texelIdx * 6u, wordIdx = elemBase >> 2u;
    const float4 qLo = unpackInt8x4(blob[qBase + wordIdx]), qHi = unpackInt8x4(blob[qBase + wordIdx + 1u]);
    const bool aligned4 = ((elemBase & 2u) == 0u);
    const float2 raw01 = aligned4 ? qLo.xy : qLo.zw;
    const float4 raw25 = aligned4 ? float4(qLo.z, qLo.w, qHi.x, qHi.y) : qHi;
    const uint b0 = elemBase >> 4u, b1 = (elemBase + 5u) >> 4u;
    const float s0 = readHalfScalar(blob, sBase, b0), s1 = (b1 == b0) ? s0 : readHalfScalar(blob, sBase, b1);
    const float sc1 = (((elemBase + 1u) >> 4u) == b0) ? s0 : s1, sc2 = (((elemBase + 2u) >> 4u) == b0) ? s0 : s1;
    const float sc3 = (((elemBase + 3u) >> 4u) == b0) ? s0 : s1, sc4 = (((elemBase + 4u) >> 4u) == b0) ? s0 : s1;
    out01 = raw01 * float2(s0, sc1);
    out25 = raw25 * float4(sc2, sc3, sc4, s1);
}

static void computeBilinearCoords(float2 uv, uint grid, bool wrapUv, out uint x0, out uint y0, out uint x1, out uint y1, out float4 weights) {
    const float2 u = wrapUv ? frac(uv) : uv;
    const float mc = float(grid - 1u), fx = clamp(u.x * float(grid) - 0.5f, 0.0f, mc), fy = clamp(u.y * float(grid) - 0.5f, 0.0f, mc);
    x0 = min(uint(floor(fx)), grid - 1u); y0 = min(uint(floor(fy)), grid - 1u);
    x1 = min(x0 + 1u, grid - 1u); y1 = min(y0 + 1u, grid - 1u);
    const float wx = fx - float(x0), wy = fy - float(y0);
    weights = float4((1.0f - wx) * (1.0f - wy), wx * (1.0f - wy), (1.0f - wx) * wy, wx * wy);
}

static void samplePyramid16(NtcDecodeParams p, StructuredBuffer<uint> blob, float2 uv,
                            out float4 z0, out float4 z1, out float4 z2, out float4 z3) {
    const bool wrapUv = (p.tileDims.w & 1u) != 0u;
    uint x0, y0, x1, y1; float4 w;
    computeBilinearCoords(uv, p.pyrGrids.x, wrapUv, x0, y0, x1, y1, w);
    const uint g0 = p.pyrGrids.x;
    const float2 l0 = w.x * fetchLevel2(blob, p.pyrQWordOffsets.x, p.pyrSWordOffsets.x, y0 * g0 + x0)
                    + w.y * fetchLevel2(blob, p.pyrQWordOffsets.x, p.pyrSWordOffsets.x, y0 * g0 + x1)
                    + w.z * fetchLevel2(blob, p.pyrQWordOffsets.x, p.pyrSWordOffsets.x, y1 * g0 + x0)
                    + w.w * fetchLevel2(blob, p.pyrQWordOffsets.x, p.pyrSWordOffsets.x, y1 * g0 + x1);
    computeBilinearCoords(uv, p.pyrGrids.y, wrapUv, x0, y0, x1, y1, w);
    const uint g1 = p.pyrGrids.y;
    const float4 l1 = w.x * fetchLevel4(blob, p.pyrQWordOffsets.y, p.pyrSWordOffsets.y, y0 * g1 + x0)
                    + w.y * fetchLevel4(blob, p.pyrQWordOffsets.y, p.pyrSWordOffsets.y, y0 * g1 + x1)
                    + w.z * fetchLevel4(blob, p.pyrQWordOffsets.y, p.pyrSWordOffsets.y, y1 * g1 + x0)
                    + w.w * fetchLevel4(blob, p.pyrQWordOffsets.y, p.pyrSWordOffsets.y, y1 * g1 + x1);
    computeBilinearCoords(uv, p.pyrGrids.z, wrapUv, x0, y0, x1, y1, w);
    const uint g2 = p.pyrGrids.z;
    const float4 l2 = w.x * fetchLevel4(blob, p.pyrQWordOffsets.z, p.pyrSWordOffsets.z, y0 * g2 + x0)
                    + w.y * fetchLevel4(blob, p.pyrQWordOffsets.z, p.pyrSWordOffsets.z, y0 * g2 + x1)
                    + w.z * fetchLevel4(blob, p.pyrQWordOffsets.z, p.pyrSWordOffsets.z, y1 * g2 + x0)
                    + w.w * fetchLevel4(blob, p.pyrQWordOffsets.z, p.pyrSWordOffsets.z, y1 * g2 + x1);
    computeBilinearCoords(uv, p.pyrGrids.w, wrapUv, x0, y0, x1, y1, w);
    const uint g3 = p.pyrGrids.w;
    float2 a00, a10, a01, a11; float4 b00, b10, b01, b11;
    fetchLevel6(blob, p.pyrQWordOffsets.w, p.pyrSWordOffsets.w, y0 * g3 + x0, a00, b00);
    fetchLevel6(blob, p.pyrQWordOffsets.w, p.pyrSWordOffsets.w, y0 * g3 + x1, a10, b10);
    fetchLevel6(blob, p.pyrQWordOffsets.w, p.pyrSWordOffsets.w, y1 * g3 + x0, a01, b01);
    fetchLevel6(blob, p.pyrQWordOffsets.w, p.pyrSWordOffsets.w, y1 * g3 + x1, a11, b11);
    const float2 l3a = w.x * a00 + w.y * a10 + w.z * a01 + w.w * a11;
    const float4 l3b = w.x * b00 + w.y * b10 + w.z * b01 + w.w * b11;
    z0 = float4(l0.x, l0.y, l1.x, l1.y); z1 = float4(l1.z, l1.w, l2.x, l2.y); z2 = float4(l2.z, l2.w, l3a.x, l3a.y); z3 = l3b;
}

static NtcTexelOut activatePbr(float raw[kDecOut]) {
    const float3 alb = float3(0.92f * sigmoidSafe(raw[0]), 0.92f * sigmoidSafe(raw[1]), 0.92f * sigmoidSafe(raw[2]));
    float nx = 0.96f * tanh(raw[3]), ny = 0.96f * tanh(raw[4]);
    const float xy2 = nx * nx + ny * ny;
    if (xy2 > 0.9999f) { const float ir = 0.99995f * rsqrt(xy2); nx *= ir; ny *= ir; }
    const float nz = sqrt(max(1.0e-4f, 1.0f - nx * nx - ny * ny));
    const float3 nrm = float3(nx, ny, nz) * rsqrt(nx * nx + ny * ny + nz * nz);
    NtcTexelOut o = { float4(alb, 0.04f + 0.96f * sigmoidSafe(raw[5])), float4(nrm, sigmoidSafe(raw[6])), sigmoidSafe(raw[7]) };
    return o;
}

static float evalDotW1Lds(uint row, float4 z0, float4 z1, float4 z2, float4 z3) {
    const uint b = row * kDecInVec4;
    return silu(gsB1[row] + dot(gsW1[b], z0) + dot(gsW1[b + 1u], z1) + dot(gsW1[b + 2u], z2) + dot(gsW1[b + 3u], z3));
}
static float evalDotW2Lds(uint row, float4 h[kDecHiddenVec4]) {
    const uint b = row * kDecHiddenVec4; float acc = gsB2[row];
    [unroll] for (uint v = 0u; v < kDecHiddenVec4; ++v) acc += dot(gsW2[b + v], h[v]);
    return silu(acc);
}
static float evalDotW3Lds(uint row, float4 h[kDecHiddenVec4]) {
    const uint b = row * kDecHiddenVec4; float acc = gsB3[row];
    [unroll] for (uint v = 0u; v < kDecHiddenVec4; ++v) acc += dot(gsW3[b + v], h[v]);
    return acc;
}

[shader("compute")] [numthreads(16, 16, 1)]
void cs_ntc_decode_tile(uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID,
                        ConstantBuffer<NtcDecodeParams> params, StructuredBuffer<uint> ntcBlob,
                        RWTexture2D<float4> outAlbedoRough, RWTexture2D<float4> outNormalHeight, RWTexture2D<float> outAo) {
    stageMlpWeightsToLds(gtid.y * kGroupDim + gtid.x, params, ntcBlob);
    GroupMemoryBarrierWithGroupSync();
    if (dtid.x >= params.tileDims.x || dtid.y >= params.tileDims.y) return;
    const float gtr = float(params.tileDims.z);
    const float2 uLoc = (float2(dtid.xy) + 0.5f - gtr) / float2(max(float(params.tileDims.x) - 2.0f * gtr, 1.0f), max(float(params.tileDims.y) - 2.0f * gtr, 1.0f));
    float4 z0, z1, z2, z3; samplePyramid16(params, ntcBlob, params.tileUvRect.xy + uLoc * params.tileUvRect.zw, z0, z1, z2, z3);
    float4 h1[kDecHiddenVec4], h2[kDecHiddenVec4];
    [unroll] for (uint g = 0u; g < kDecHiddenVec4; ++g) {
        const uint r = g << 2u;
        h1[g] = float4(evalDotW1Lds(r, z0, z1, z2, z3), evalDotW1Lds(r + 1u, z0, z1, z2, z3), evalDotW1Lds(r + 2u, z0, z1, z2, z3), evalDotW1Lds(r + 3u, z0, z1, z2, z3));
    }
    [unroll] for (uint g = 0u; g < kDecHiddenVec4; ++g) {
        const uint r = g << 2u;
        h2[g] = h1[g] + float4(evalDotW2Lds(r, h1), evalDotW2Lds(r + 1u, h1), evalDotW2Lds(r + 2u, h1), evalDotW2Lds(r + 3u, h1));
    }
    float raw[kDecOut]; [unroll] for (uint o = 0u; o < kDecOut; ++o) raw[o] = evalDotW3Lds(o, h2);
    const NtcTexelOut tex = activatePbr(raw);
    outAlbedoRough[dtid.xy] = tex.albedoRough; outNormalHeight[dtid.xy] = tex.normalHeight; outAo[dtid.xy] = tex.ao;
}

static float4 fetchWeight4(StructuredBuffer<uint> blob, uint qBase, uint sBase, uint vecIdx) {
    return unpackInt8x4(blob[qBase + vecIdx]) * readHalfScalar(blob, sBase, vecIdx >> 2u);
}

[shader("compute")] [numthreads(1, 1, 1)]
void cs_ntc_eval_cpu(uint3 dtid : SV_DispatchThreadID, ConstantBuffer<NtcDecodeParams> params, StructuredBuffer<uint> ntcBlob,
                     StructuredBuffer<float2> queries, RWStructuredBuffer<float4> outAlbedoRough,
                     RWStructuredBuffer<float4> outNormalHeight, RWStructuredBuffer<float> outAo) {
    const uint idx = dtid.x; if (idx >= params.mlpExtraOffsets.y) return;
    float4 z0, z1, z2, z3; samplePyramid16(params, ntcBlob, queries[idx], z0, z1, z2, z3);
    float4 h1[kDecHiddenVec4], h2[kDecHiddenVec4];
    for (uint g = 0u; g < kDecHiddenVec4; ++g) {
        float v4[4];
        for (uint l = 0u; l < 4u; ++l) {
            const uint r = (g << 2u) + l, b = r * kDecInVec4;
            float acc = readHalfScalar(ntcBlob, params.mlpQWordOffsets.w, r);
            acc += dot(fetchWeight4(ntcBlob, params.mlpQWordOffsets.x, params.mlpSWordOffsets.x, b), z0);
            acc += dot(fetchWeight4(ntcBlob, params.mlpQWordOffsets.x, params.mlpSWordOffsets.x, b + 1u), z1);
            acc += dot(fetchWeight4(ntcBlob, params.mlpQWordOffsets.x, params.mlpSWordOffsets.x, b + 2u), z2);
            acc += dot(fetchWeight4(ntcBlob, params.mlpQWordOffsets.x, params.mlpSWordOffsets.x, b + 3u), z3);
            v4[l] = silu(acc);
        }
        h1[g] = float4(v4[0], v4[1], v4[2], v4[3]);
    }
    for (uint g = 0u; g < kDecHiddenVec4; ++g) {
        float v4[4];
        for (uint l = 0u; l < 4u; ++l) {
            const uint r = (g << 2u) + l, b = r * kDecHiddenVec4;
            float acc = readHalfScalar(ntcBlob, params.mlpSWordOffsets.w, r);
            for (uint v = 0u; v < kDecHiddenVec4; ++v) acc += dot(fetchWeight4(ntcBlob, params.mlpQWordOffsets.y, params.mlpSWordOffsets.y, b + v), h1[v]);
            v4[l] = silu(acc);
        }
        h2[g] = h1[g] + float4(v4[0], v4[1], v4[2], v4[3]);
    }
    float raw[kDecOut];
    for (uint o = 0u; o < kDecOut; ++o) {
        const uint b = o * kDecHiddenVec4; float acc = readHalfScalar(ntcBlob, params.mlpExtraOffsets.x, o);
        for (uint v = 0u; v < kDecHiddenVec4; ++v) acc += dot(fetchWeight4(ntcBlob, params.mlpQWordOffsets.z, params.mlpSWordOffsets.z, b + v), h2[v]);
        raw[o] = acc;
    }
    const NtcTexelOut tex = activatePbr(raw);
    outAlbedoRough[idx] = tex.albedoRough; outNormalHeight[idx] = tex.normalHeight; outAo[idx] = tex.ao;
}
