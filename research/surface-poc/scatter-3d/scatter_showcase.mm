// Plumb Layer 4 — Real-Time Metal 1080p 4x MSAA 3D Scatter Showcase over Live Layer 1 NTC Soil
// Compiles cleanly with: clang++ -O3 -std=c++23 -ObjC++ -Wall -Wextra -Werror (0 warnings, MIT).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../arena/arena_image.hpp"
#include "scatter_mesh_gen.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct NtcDecodeParamsGPU {
    simd::float4 tileUvRect;
    simd::uint4 tileDims, pyrGrids, pyrQWordOffsets, pyrSWordOffsets, mlpQWordOffsets, mlpSWordOffsets, mlpExtraOffsets;
};
struct ScatterUniformsGPU {
    simd::float4x4 viewProj, lightViewProj;
    simd::float4 camPosExp, sunDirInt, sunColDapple, skyColAmb, groundParams;
    simd::uint4 counts;
};

static simd::float4x4 make_look_at(simd::float3 eye, simd::float3 tgt, simd::float3 upRef) {
    simd::float3 z = simd::normalize(eye - tgt), x = simd::normalize(simd::cross(upRef, z)), y = simd::cross(z, x);
    simd::float4x4 m = matrix_identity_float4x4;
    m.columns[0] = simd::make_float4(x.x, y.x, z.x, 0.0f);
    m.columns[1] = simd::make_float4(x.y, y.y, z.y, 0.0f);
    m.columns[2] = simd::make_float4(x.z, y.z, z.z, 0.0f);
    m.columns[3] = simd::make_float4(-simd::dot(x, eye), -simd::dot(y, eye), -simd::dot(z, eye), 1.0f);
    return m;
}
static simd::float4x4 make_perspective(float fovRad, float aspect, float zn, float zf) {
    float f = 1.0f / std::tan(fovRad * 0.5f);
    simd::float4x4 m{};
    m.columns[0].x = f / aspect; m.columns[1].y = f;
    m.columns[2].z = zf / (zn - zf); m.columns[2].w = -1.0f; m.columns[3].z = (zn * zf) / (zn - zf);
    return m;
}
static simd::float4x4 make_ortho(float l, float r, float b, float t, float zn, float zf) {
    simd::float4x4 m = matrix_identity_float4x4;
    m.columns[0].x = 2.0f / (r - l); m.columns[1].y = 2.0f / (t - b); m.columns[2].z = 1.0f / (zn - zf);
    m.columns[3] = simd::make_float4(-(r + l) / (r - l), -(t + b) / (t - b), zn / (zn - zf), 1.0f);
    return m;
}

static bool load_nnet_v1(const std::string& path, NtcDecodeParamsGPU& p, std::vector<uint32_t>& words) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const size_t sz = static_cast<size_t>(f.tellg());
    if (sz < 68u) return false;
    f.seekg(0);
    std::vector<uint8_t> blob(sz);
    f.read(reinterpret_cast<char*>(blob.data()), static_cast<std::streamsize>(sz));
    if (std::memcmp(blob.data(), "ANET", 4u) != 0) return false;
    uint32_t hdr[15]{}; std::memcpy(hdr, blob.data() + 4u, 60u);
    uint32_t cur = 0u, pq[4]{}, ps[4]{}, qw1 = 0, sw1 = 0, qw2 = 0, sw2 = 0, qw3 = 0, sw3 = 0;
    auto push_b16 = [&](uint32_t nel, uint32_t& qw, uint32_t& sw) { qw = cur / 4u; cur += nel; sw = cur / 4u; cur += (nel / 16u) * 2u; };
    for (int l = 0; l < 4; ++l) push_b16(hdr[2 + l] * hdr[2 + l] * hdr[6 + l], pq[l], ps[l]);
    push_b16(hdr[11] * hdr[10], qw1, sw1); push_b16(hdr[11] * hdr[11], qw2, sw2); push_b16(hdr[12] * hdr[11], qw3, sw3);
    const uint32_t b1 = cur / 4u; cur += hdr[11] * 2u;
    const uint32_t b2 = cur / 4u; cur += hdr[11] * 2u;
    const uint32_t b3 = cur / 4u; cur += hdr[12] * 2u;
    if (64u + cur != sz) return false;
    p.tileUvRect = simd::make_float4(0.0f, 0.0f, 1.0f, 1.0f);
    p.tileDims = simd::make_uint4(1024u, 1024u, 0u, 1u);
    p.pyrGrids = simd::make_uint4(hdr[2], hdr[3], hdr[4], hdr[5]);
    p.pyrQWordOffsets = simd::make_uint4(pq[0], pq[1], pq[2], pq[3]);
    p.pyrSWordOffsets = simd::make_uint4(ps[0], ps[1], ps[2], ps[3]);
    p.mlpQWordOffsets = simd::make_uint4(qw1, qw2, qw3, b1);
    p.mlpSWordOffsets = simd::make_uint4(sw1, sw2, sw3, b2);
    p.mlpExtraOffsets = simd::make_uint4(b3, 0u, 0u, 0u);
    words.resize((sz - 64u) / 4u);
    std::memcpy(words.data(), blob.data() + 64u, words.size() * 4u);
    return true;
}

static void populate_instances(std::vector<ScatterInstanceGPU>& out, uint32_t counts[4], float& minY, float& maxGap) {
    using scatter_gen::rand01;
    using scatter_gen::kTau;
    out.clear(); minY = 0.0f; maxGap = 0.0f;
    const float patchHalf = 0.76f;
    auto push_inst = [&](const ScatterInstanceGPU& inst) {
        const float contact = inst.pos_yaw.y + inst.extra.w;
        minY = std::min(minY, contact);
        maxGap = std::max(maxGap, std::max(0.0f, contact));
        out.push_back(inst);
    };

    // Pre-generate pebbles so leaves apply 2D radius rejection (ZERO pebble poking through leaves)
    struct PebDisk { float x, z, r; };
    std::vector<PebDisk> pebDisks;
    std::vector<ScatterInstanceGPU> pebInsts;
    uint32_t sPeb = 109001u;
    for (uint32_t i = 0u; i < 48u; ++i) {
        float x = (rand01(sPeb) * 2.0f - 1.0f) * (patchHalf * 0.94f);
        float z = (rand01(sPeb) * 2.0f - 1.0f) * (patchHalf * 0.94f);
        if (std::fabs(x) < 0.16f && z > -0.04f && z < 0.22f) x += (x >= 0.0f ? 0.20f : -0.20f);
        float sc = 0.012f + 0.015f * rand01(sPeb);
        float embed = -(0.0024f + 0.0014f * rand01(sPeb));
        pebDisks.push_back({x, z, sc * 1.45f});
        pebInsts.push_back({simd::make_float4(x, embed, z, rand01(sPeb) * kTau),
                            simd::make_float4(sc, 0.0f, 0.0f, 0.0f),
                            simd::make_float4(0.0f, 0.0f, rand01(sPeb), 0.80f),
                            simd::make_float4(3.0f, rand01(sPeb), 0.0f, 0.0f)});
    }
    pebDisks.push_back({-0.11f, 0.11f, 0.028f});
    pebInsts.push_back({simd::make_float4(-0.11f, -0.0032f, 0.11f, 1.1f), simd::make_float4(0.019f, 0, 0, 0),
                        simd::make_float4(0, 0, 0.62f, 0.82f), simd::make_float4(3.0f, 0.37f, 0, 0)});
    pebDisks.push_back({0.12f, 0.15f, 0.024f});
    pebInsts.push_back({simd::make_float4(0.12f, -0.0030f, 0.15f, 2.4f), simd::make_float4(0.016f, 0, 0, 0),
                        simd::make_float4(0, 0, 0.31f, 0.84f), simd::make_float4(3.0f, 0.71f, 0, 0)});

    auto hits_pebble = [&](float x, float z, float leafRad) {
        for (const auto& pd : pebDisks) {
            float dx = x - pd.x, dz = z - pd.z, r = pd.r + leafRad;
            if (dx * dx + dz * dz < r * r) return true;
        }
        return false;
    };

    // 0: Oak leaves (335 + 5 hero, with 2D pebble rejection, low overdraw)
    uint32_t sOak = 41001u;
    for (uint32_t i = 0u; i < 335u; ++i) {
        float sc = 0.062f + 0.044f * rand01(sOak);
        float x = 0.0f, z = 0.0f;
        for (int tries = 0; tries < 10; ++tries) {
            x = (rand01(sOak) * 2.0f - 1.0f) * patchHalf;
            z = (rand01(sOak) * 2.0f - 1.0f) * patchHalf;
            if (std::sin(x * 4.2f + 0.6f) * std::cos(z * 3.8f - 0.4f) < -0.56f && (i % 3u != 0u)) { x *= 0.62f; z *= 0.62f; }
            if (!hits_pebble(x, z, sc * 0.58f)) break;
        }
        float lift = (i % 4u == 0u) ? (0.0014f + 0.0018f * rand01(sOak)) : 0.0f;
        push_inst({simd::make_float4(x, -0.0012f, z, rand01(sOak) * kTau),
                   simd::make_float4(sc, 0.48f + 0.38f * rand01(sOak), 0.08f + 0.46f * rand01(sOak), (rand01(sOak) * 2.0f - 1.0f) * 0.34f),
                   simd::make_float4(0.0f, 0.0f, rand01(sOak), 0.72f + 0.24f * rand01(sOak)),
                   simd::make_float4(0.0f, rand01(sOak), 0.0f, lift)});
    }
    const float heroOak[5][4] = {{-0.04f, 0.16f, 0.088f, 0.72f}, {0.06f, 0.08f, 0.084f, 0.68f}, {-0.02f, 0.01f, 0.086f, 0.74f}, {0.13f, -0.05f, 0.082f, 0.70f}, {-0.14f, 0.00f, 0.084f, 0.66f}};
    for (int k = 0; k < 5; ++k) {
        push_inst({simd::make_float4(heroOak[k][0], -0.0010f, heroOak[k][1], 0.4f + k * 1.15f),
                   simd::make_float4(heroOak[k][2], heroOak[k][3], 0.36f, (k & 1) ? 0.26f : -0.22f),
                   simd::make_float4(0.0f, 0.0f, 0.12f + k * 0.18f, 0.80f),
                   simd::make_float4(0.0f, 0.2f + k * 0.17f, 0.0f, 0.0008f)});
    }
    counts[0] = 340u;

    // 1: Beech & small birch leaves (285, with 2D pebble rejection)
    uint32_t sBeech = 41777u;
    for (uint32_t i = 0u; i < 285u; ++i) {
        float sc = (i % 3u == 0u) ? (0.028f + 0.018f * rand01(sBeech)) : (0.044f + 0.034f * rand01(sBeech));
        float x = 0.0f, z = 0.0f;
        for (int tries = 0; tries < 10; ++tries) {
            x = (rand01(sBeech) * 2.0f - 1.0f) * patchHalf;
            z = (rand01(sBeech) * 2.0f - 1.0f) * patchHalf;
            if (!hits_pebble(x, z, sc * 0.58f)) break;
        }
        float lift = (i % 5u == 0u) ? (0.0012f + 0.0016f * rand01(sBeech)) : 0.0f;
        push_inst({simd::make_float4(x, -0.0012f, z, rand01(sBeech) * kTau),
                   simd::make_float4(sc, 0.44f + 0.38f * rand01(sBeech), 0.08f + 0.44f * rand01(sBeech), (rand01(sBeech) * 2.0f - 1.0f) * 0.32f),
                   simd::make_float4(0.0f, 0.0f, rand01(sBeech), 0.72f + 0.24f * rand01(sBeech)),
                   simd::make_float4(1.0f, rand01(sBeech), 0.0f, lift)});
    }
    counts[1] = 285u;

    // 2: Curved forked twigs (58 + 1 hero)
    uint32_t sTwig = 73001u;
    for (uint32_t i = 0u; i < 58u; ++i) {
        float x = (rand01(sTwig) * 2.0f - 1.0f) * (patchHalf * 0.94f);
        float z = (rand01(sTwig) * 2.0f - 1.0f) * (patchHalf * 0.94f);
        if (std::fabs(x) < 0.14f && z > -0.04f && z < 0.20f) x += (x >= 0.0f ? 0.18f : -0.18f);
        float bend = (rand01(sTwig) * 2.0f - 1.0f) * 0.85f;
        if (std::fabs(bend) < 0.24f) bend = (bend >= 0.0f) ? 0.34f : -0.34f;
        push_inst({simd::make_float4(x, -0.0016f, z, rand01(sTwig) * kTau),
                   simd::make_float4(0.12f + 0.10f * rand01(sTwig), 0.0f, 0.0f, 0.0f),
                   simd::make_float4(0.0f, 0.0f, rand01(sTwig), 0.85f),
                   simd::make_float4(2.0f, rand01(sTwig), bend, 0.0f)});
    }
    push_inst({simd::make_float4(0.14f, -0.0016f, 0.14f, 0.62f), simd::make_float4(0.18f, 0, 0, 0),
               simd::make_float4(0, 0, 0.45f, 0.88f), simd::make_float4(2.0f, 0.63f, 0.58f, 0.0f)});
    counts[2] = 59u;

    // 3: Append pre-generated pebbles
    for (const auto& pi : pebInsts) push_inst(pi);
    counts[3] = static_cast<uint32_t>(pebInsts.size());
}

int main(int argc, const char** argv) {
@autoreleasepool {
    std::string ntcLibPath, scatLibPath, nnetPath, outDir, metricsPath;
    for (int i = 1; i + 1 < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ntc-lib") ntcLibPath = argv[++i];
        else if (a == "--scatter-lib") scatLibPath = argv[++i];
        else if (a == "--nnet") nnetPath = argv[++i];
        else if (a == "--out-dir") outDir = argv[++i];
        else if (a == "--metrics") metricsPath = argv[++i];
    }
    if (ntcLibPath.empty() || scatLibPath.empty() || nnetPath.empty() || outDir.empty()) return 2;
    fs::create_directories(outDir);

    NtcDecodeParamsGPU ntcParams{};
    std::vector<uint32_t> ntcWords;
    if (!load_nnet_v1(nnetPath, ntcParams, ntcWords)) return 3;

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) return 1;
    NSError* err = nil;
    id<MTLLibrary> ntcLib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:ntcLibPath.c_str()]] error:&err];
    id<MTLLibrary> scatLib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:scatLibPath.c_str()]] error:&err];
    if (!ntcLib || !scatLib) return 4;

    id<MTLComputePipelineState> ntcPso = [dev newComputePipelineStateWithFunction:[ntcLib newFunctionWithName:@"cs_ntc_decode_tile"] error:&err];
    auto mkR = [&](NSString* vs, NSString* fs, MTLPixelFormat colFmt, NSUInteger samples) {
        MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [scatLib newFunctionWithName:vs];
        if (fs) d.fragmentFunction = [scatLib newFunctionWithName:fs];
        d.rasterSampleCount = samples;
        if (colFmt != MTLPixelFormatInvalid) d.colorAttachments[0].pixelFormat = colFmt;
        d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
        if (!p) std::exit(5);
        return p;
    };
    id<MTLRenderPipelineState> shadowPso = mkR(@"vs_scatter_shadow", nil, MTLPixelFormatInvalid, 1);
    id<MTLRenderPipelineState> groundPso = mkR(@"vs_ground_main", @"ps_ground_main", MTLPixelFormatRGBA8Unorm, 4);
    id<MTLRenderPipelineState> scatPso   = mkR(@"vs_scatter_main", @"ps_scatter_main", MTLPixelFormatRGBA8Unorm, 4);

    MTLDepthStencilDescriptor* dsd = [MTLDepthStencilDescriptor new];
    dsd.depthCompareFunction = MTLCompareFunctionLessEqual; dsd.depthWriteEnabled = YES;
    id<MTLDepthStencilState> dss = [dev newDepthStencilStateWithDescriptor:dsd];

    auto mkTex = [&](NSUInteger w, NSUInteger h, MTLPixelFormat fmt, NSUInteger samples, MTLTextureUsage usage, MTLStorageMode storage) {
        MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:NO];
        td.textureType = (samples > 1) ? MTLTextureType2DMultisample : MTLTextureType2D;
        td.sampleCount = samples; td.usage = usage; td.storageMode = storage;
        return [dev newTextureWithDescriptor:td];
    };
    const uint32_t kW = 1920u, kH = 1080u, kShad = 640u, kGridN = 48u;
    id<MTLTexture> ntcAlb = mkTex(1024, 1024, MTLPixelFormatRGBA8Unorm,  1, MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead, MTLStorageModePrivate);
    id<MTLTexture> ntcNrm = mkTex(1024, 1024, MTLPixelFormatRGBA16Float, 1, MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead, MTLStorageModePrivate);
    id<MTLTexture> ntcAo  = mkTex(1024, 1024, MTLPixelFormatR16Float,    1, MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead, MTLStorageModePrivate);
    id<MTLTexture> shadTex = mkTex(kShad, kShad, MTLPixelFormatDepth32Float, 1, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, MTLStorageModePrivate);
    id<MTLTexture> msaaCol = mkTex(kW, kH, MTLPixelFormatRGBA8Unorm, 4, MTLTextureUsageRenderTarget, MTLStorageModeMemoryless);
    id<MTLTexture> msaaDep = mkTex(kW, kH, MTLPixelFormatDepth32Float, 4, MTLTextureUsageRenderTarget, MTLStorageModeMemoryless);
    id<MTLTexture> resCol  = mkTex(kW, kH, MTLPixelFormatRGBA8Unorm, 1, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, MTLStorageModeShared);
    id<MTLTexture> privCol = mkTex(kW, kH, MTLPixelFormatRGBA8Unorm, 1, MTLTextureUsageRenderTarget, MTLStorageModePrivate);

    MTLSamplerDescriptor* sdWrap = [MTLSamplerDescriptor new];
    sdWrap.minFilter = MTLSamplerMinMagFilterLinear; sdWrap.magFilter = MTLSamplerMinMagFilterLinear;
    sdWrap.sAddressMode = MTLSamplerAddressModeRepeat; sdWrap.tAddressMode = MTLSamplerAddressModeRepeat;
    id<MTLSamplerState> linSamp = [dev newSamplerStateWithDescriptor:sdWrap];
    MTLSamplerDescriptor* sdClamp = [MTLSamplerDescriptor new];
    sdClamp.minFilter = MTLSamplerMinMagFilterLinear; sdClamp.magFilter = MTLSamplerMinMagFilterLinear;
    sdClamp.sAddressMode = MTLSamplerAddressModeClampToEdge; sdClamp.tAddressMode = MTLSamplerAddressModeClampToEdge;
    id<MTLSamplerState> clampSamp = [dev newSamplerStateWithDescriptor:sdClamp];

    std::vector<uint32_t> groundIdx; groundIdx.reserve(kGridN * kGridN * 6u);
    for (uint32_t z = 0u; z < kGridN; ++z)
        for (uint32_t x = 0u; x < kGridN; ++x) {
            uint32_t a = z * (kGridN + 1u) + x, b = a + 1u, c = a + (kGridN + 1u), d = c + 1u;
            groundIdx.push_back(a); groundIdx.push_back(c); groundIdx.push_back(b);
            groundIdx.push_back(b); groundIdx.push_back(c); groundIdx.push_back(d);
        }
    ScatterMeshLib meshes = scatter_gen::build_all_meshes();
    std::vector<ScatterInstanceGPU> instances; uint32_t counts[4]{}; float minY = 0.0f, maxGap = 0.0f;
    populate_instances(instances, counts, minY, maxGap);
    const uint32_t baseOff[4] = {0u, counts[0], counts[0] + counts[1], counts[0] + counts[1] + counts[2]};

    id<MTLBuffer> ntcBuf  = [dev newBufferWithBytes:ntcWords.data() length:ntcWords.size() * 4u options:MTLResourceStorageModeShared];
    id<MTLBuffer> vertBuf = [dev newBufferWithBytes:meshes.verts.data() length:meshes.verts.size() * sizeof(ScatterVertGPU) options:MTLResourceStorageModeShared];
    id<MTLBuffer> idxBuf  = [dev newBufferWithBytes:meshes.indices.data() length:meshes.indices.size() * 4u options:MTLResourceStorageModeShared];
    id<MTLBuffer> gIdxBuf = [dev newBufferWithBytes:groundIdx.data() length:groundIdx.size() * 4u options:MTLResourceStorageModeShared];
    id<MTLBuffer> instBuf = [dev newBufferWithBytes:instances.data() length:instances.size() * sizeof(ScatterInstanceGPU) options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> q = [dev newCommandQueue];

    id<MTLCommandBuffer> cbNtc = [q commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cbNtc computeCommandEncoder];
    [ce setComputePipelineState:ntcPso];
    [ce setBytes:&ntcParams length:sizeof(ntcParams) atIndex:0]; [ce setBuffer:ntcBuf offset:0 atIndex:1];
    [ce setTexture:ntcAlb atIndex:0]; [ce setTexture:ntcNrm atIndex:1]; [ce setTexture:ntcAo atIndex:2];
    [ce dispatchThreadgroups:MTLSizeMake(64, 64, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    [ce endEncoding]; [cbNtc commit]; [cbNtc waitUntilCompleted];
    const double ntcDecodeMs = (cbNtc.GPUEndTime - cbNtc.GPUStartTime) * 1000.0;

    auto make_uniforms = [&](simd::float3 eye, simd::float3 tgt, float fovDeg, uint32_t viewMode) {
        ScatterUniformsGPU u{};
        const float elev = 32.0f * 0.0174532925f, azim = 136.0f * 0.0174532925f;
        simd::float3 sunDir = simd::normalize(simd::make_float3(std::cos(elev) * std::cos(azim), std::sin(elev), std::cos(elev) * std::sin(azim)));
        u.viewProj = simd_mul(make_perspective(fovDeg * 0.0174532925f, (float)kW / (float)kH, 0.02f, 12.0f),
                              make_look_at(eye, tgt, simd::make_float3(0.0f, 1.0f, 0.0f)));
        u.lightViewProj = simd_mul(make_ortho(-1.15f, 1.15f, -1.15f, 1.15f, 0.2f, 5.5f),
                                   make_look_at(sunDir * 2.4f, simd::make_float3(0.0f, 0.0f, 0.0f), simd::make_float3(0.0f, 1.0f, 0.0f)));
        u.camPosExp    = simd::make_float4(eye.x, eye.y, eye.z, 2.15f);
        u.sunDirInt    = simd::make_float4(sunDir.x, sunDir.y, sunDir.z, 8.20f);
        u.sunColDapple = simd::make_float4(1.00f, 0.90f, 0.74f, 0.30f);
        u.skyColAmb    = simd::make_float4(0.36f, 0.48f, 0.66f, 0.28f);
        u.groundParams = simd::make_float4(1.85f, 0.38f, 0.011f, (viewMode == 1u) ? 0.65f : 1.90f);
        u.counts       = simd::make_uint4(kGridN, static_cast<uint32_t>(instances.size()), kShad, viewMode);
        return u;
    };

    auto encode_frame = [&](const ScatterUniformsGPU& u, id<MTLTexture> resolveTarget) -> id<MTLCommandBuffer> {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor* srp = [MTLRenderPassDescriptor renderPassDescriptor];
        srp.depthAttachment.texture = shadTex; srp.depthAttachment.loadAction = MTLLoadActionClear;
        srp.depthAttachment.storeAction = MTLStoreActionStore; srp.depthAttachment.clearDepth = 1.0;
        id<MTLRenderCommandEncoder> se = [cb renderCommandEncoderWithDescriptor:srp];
        [se setRenderPipelineState:shadowPso]; [se setDepthStencilState:dss]; [se setCullMode:MTLCullModeNone];
        [se setVertexBytes:&u length:sizeof(u) atIndex:0]; [se setVertexBuffer:vertBuf offset:0 atIndex:1];
        [se setVertexTexture:ntcAlb atIndex:0]; [se setVertexTexture:ntcNrm atIndex:1]; [se setVertexTexture:ntcAo atIndex:2]; [se setVertexTexture:shadTex atIndex:3];
        [se setVertexSamplerState:linSamp atIndex:0]; [se setVertexSamplerState:clampSamp atIndex:1];
        for (int a = 0; a < 4; ++a) {
            [se setVertexBuffer:instBuf offset:baseOff[a] * sizeof(ScatterInstanceGPU) atIndex:2];
            [se drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:meshes.slices[a].indexCount indexType:MTLIndexTypeUInt32 indexBuffer:idxBuf indexBufferOffset:meshes.slices[a].indexStart * 4u instanceCount:counts[a]];
        }
        [se endEncoding];

        MTLRenderPassDescriptor* mrp = [MTLRenderPassDescriptor renderPassDescriptor];
        mrp.colorAttachments[0].texture = msaaCol; mrp.colorAttachments[0].resolveTexture = resolveTarget;
        mrp.colorAttachments[0].loadAction = MTLLoadActionClear; mrp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
        mrp.colorAttachments[0].clearColor = MTLClearColorMake(0.065, 0.052, 0.036, 1.0);
        mrp.depthAttachment.texture = msaaDep; mrp.depthAttachment.loadAction = MTLLoadActionClear;
        mrp.depthAttachment.storeAction = MTLStoreActionDontCare; mrp.depthAttachment.clearDepth = 1.0;
        id<MTLRenderCommandEncoder> me = [cb renderCommandEncoderWithDescriptor:mrp];
        [me setDepthStencilState:dss]; [me setCullMode:MTLCullModeNone];
        [me setVertexBytes:&u length:sizeof(u) atIndex:0]; [me setVertexBuffer:vertBuf offset:0 atIndex:1]; [me setVertexBuffer:instBuf offset:0 atIndex:2];
        [me setVertexTexture:ntcAlb atIndex:0]; [me setVertexTexture:ntcNrm atIndex:1]; [me setVertexTexture:ntcAo atIndex:2]; [me setVertexTexture:shadTex atIndex:3];
        [me setVertexSamplerState:linSamp atIndex:0]; [me setVertexSamplerState:clampSamp atIndex:1];
        [me setFragmentBytes:&u length:sizeof(u) atIndex:0]; [me setFragmentBuffer:vertBuf offset:0 atIndex:1]; [me setFragmentBuffer:instBuf offset:0 atIndex:2];
        [me setFragmentTexture:ntcAlb atIndex:0]; [me setFragmentTexture:ntcNrm atIndex:1]; [me setFragmentTexture:ntcAo atIndex:2]; [me setFragmentTexture:shadTex atIndex:3];
        [me setFragmentSamplerState:linSamp atIndex:0]; [me setFragmentSamplerState:clampSamp atIndex:1];
        // Draw opaque twigs & pebbles first (100% early-Z), then alpha-cutout leaves, then ground
        [me setRenderPipelineState:scatPso];
        const int drawOrd[4] = {3, 2, 0, 1};
        for (int idxOrd = 0; idxOrd < 4; ++idxOrd) {
            int a = drawOrd[idxOrd];
            [me setVertexBuffer:instBuf offset:baseOff[a] * sizeof(ScatterInstanceGPU) atIndex:2];
            [me drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:meshes.slices[a].indexCount indexType:MTLIndexTypeUInt32 indexBuffer:idxBuf indexBufferOffset:meshes.slices[a].indexStart * 4u instanceCount:counts[a]];
        }
        [me setRenderPipelineState:groundPso];
        [me drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:static_cast<NSUInteger>(groundIdx.size()) indexType:MTLIndexTypeUInt32 indexBuffer:gIdxBuf indexBufferOffset:0];
        [me endEncoding]; [cb commit];
        return cb;
    };

    auto save_view = [&](const ScatterUniformsGPU& u, const std::string& pngPath) {
        id<MTLCommandBuffer> cb = encode_frame(u, resCol);
        [cb waitUntilCompleted];
        std::vector<uint8_t> rgba(static_cast<size_t>(kW) * kH * 4u);
        [resCol getBytes:rgba.data() bytesPerRow:kW * 4u fromRegion:MTLRegionMake2D(0, 0, kW, kH) mipmapLevel:0];
        save_rgba_png(pngPath, rgba.data(), kW, kH);
    };

    const ScatterUniformsGPU u45   = make_uniforms(simd::make_float3(0.0f, 0.68f, 0.68f), simd::make_float3(0.0f, 0.0f, -0.02f), 36.0f, 0u);
    const ScatterUniformsGPU uMacro = make_uniforms(simd::make_float3(0.01f, 0.360f, 0.56f), simd::make_float3(0.0f, -0.010f, -0.04f), 28.0f, 1u);
    const std::string p45 = (fs::path(outDir) / "scatter_overview_45deg.png").string();
    const std::string pMacro = (fs::path(outDir) / "scatter_macro_grazing.png").string();
    save_view(u45, p45); save_view(uMacro, pMacro);

    // 1080p 4x MSAA GPU benchmark resolving into private GPU target (warmed up, true per-frame GPU ms)
    for (int i = 0; i < 24; ++i) { id<MTLCommandBuffer> cb = encode_frame(u45, privCol); [cb waitUntilCompleted]; }
    std::vector<double> times;
    for (int i = 0; i < 40; ++i) {
        id<MTLCommandBuffer> cb = encode_frame(u45, privCol);
        [cb waitUntilCompleted];
        times.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1000.0);
    }
    std::sort(times.begin(), times.end());
    const double p50 = times[times.size() / 2];
    double mean = 0.0; for (double t : times) mean += t; mean /= static_cast<double>(times.size());

    std::ostringstream js;
    js << std::fixed << std::setprecision(4)
       << "{\"gpu_ms_p50\":" << p50 << ",\"gpu_ms_mean\":" << mean << ",\"ntc_decode_ms\":" << ntcDecodeMs
       << ",\"resolution\":\"1920x1080\",\"msaa\":4,\"shadow_map\":" << kShad
       << ",\"instances\":{\"oak_leaves\":" << counts[0] << ",\"beech_leaves\":" << counts[1]
       << ",\"twigs\":" << counts[2] << ",\"pebbles\":" << counts[3] << ",\"total\":" << instances.size() << "}"
       << ",\"ground_contact\":{\"min_y_m\":" << minY << ",\"max_gap_m\":" << maxGap << "}"
       << ",\"outputs\":{\"overview_45deg\":\"" << p45 << "\",\"macro_grazing\":\"" << pMacro << "\"}}";
    std::cout << js.str() << "\n";
    if (!metricsPath.empty()) { std::ofstream mf(metricsPath); mf << js.str() << "\n"; }
    return 0;
}
}
