// Plumb Groom Engine Core v2 — Species-Agnostic Metal GPU Host (M4 Pro 4x MSAA + 4-Layer DOM)
// Zero species-specific code, constants, or branching. Executes any DomainRuleProvider scene.
// Compiles cleanly with: clang++ -std=c++23 -ObjC++ -O2 -Wall -Wextra (0 warnings).
// License: MIT / Apache-2.0.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "groom_host_io.hpp"
#include <algorithm>
#include <filesystem>
#include <iomanip>
#include <sstream>

namespace fs = std::filesystem;

static void bind_common_buffers(
    id<MTLRenderCommandEncoder> re, const GroomCoreUniformsGPU& u,
    id<MTLBuffer> vBuf, id<MTLBuffer> iBuf, id<MTLBuffer> tBuf,
    id<MTLBuffer> sBuf, id<MTLBuffer> mBuf, id<MTLBuffer> dBuf, id<MTLBuffer> pBuf,
    id<MTLTexture> domDep, id<MTLTexture> domOp,
    id<MTLTexture> baseAlb, id<MTLTexture> baseNrm, id<MTLTexture> baseOrm,
    id<MTLTexture> tractAlb, id<MTLTexture> tractNrm, id<MTLSamplerState> samp
) {
    [re setVertexBytes:&u length:sizeof(u) atIndex:0];
    [re setVertexBuffer:vBuf offset:0 atIndex:1];
    [re setVertexBuffer:iBuf offset:0 atIndex:2];
    [re setVertexBuffer:tBuf offset:0 atIndex:3];
    [re setVertexBuffer:sBuf offset:0 atIndex:4];
    [re setVertexBuffer:mBuf offset:0 atIndex:5];
    [re setVertexBuffer:dBuf offset:0 atIndex:6];
    [re setVertexBuffer:pBuf offset:0 atIndex:7];

    [re setFragmentBytes:&u length:sizeof(u) atIndex:0];
    [re setFragmentBuffer:vBuf offset:0 atIndex:1];
    [re setFragmentBuffer:iBuf offset:0 atIndex:2];
    [re setFragmentBuffer:tBuf offset:0 atIndex:3];
    [re setFragmentBuffer:sBuf offset:0 atIndex:4];
    [re setFragmentBuffer:mBuf offset:0 atIndex:5];
    [re setFragmentBuffer:dBuf offset:0 atIndex:6];
    [re setFragmentBuffer:pBuf offset:0 atIndex:7];
    if (domDep)   [re setFragmentTexture:domDep   atIndex:0];
    if (domOp)    [re setFragmentTexture:domOp    atIndex:1];
    if (baseAlb)  [re setFragmentTexture:baseAlb  atIndex:2];
    if (baseNrm)  [re setFragmentTexture:baseNrm  atIndex:3];
    if (baseOrm)  [re setFragmentTexture:baseOrm  atIndex:4];
    if (tractAlb) [re setFragmentTexture:tractAlb atIndex:5];
    if (tractNrm) [re setFragmentTexture:tractNrm atIndex:6];
    [re setFragmentSamplerState:samp atIndex:0];
}

int main(int argc, const char** argv) {
@autoreleasepool {
    std::string libPath, scenePath, outDir, metricsPath;
    std::string baseAlbPath, baseNrmPath, baseOrmPath, atlasLibPath, atlasEntry = "cs_bake_tract_atlas";
    uint32_t atlasVariant = 0u;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--compose-strip" && i + 3 < argc) {
            std::string outPng = argv[++i];
            char* endp = nullptr;
            long count_l = std::strtol(argv[++i], &endp, 10);
            if (!endp || *endp != '\0' || count_l < 1 || count_l > 16) {
                std::cerr << "Invalid --compose-strip count\n";
                return 2;
            }
            int count = (int)count_l;
            std::vector<std::string> imgs, lbls;
            for (int k = 0; k < count && i + 2 < argc; ++k) {
                imgs.push_back(argv[++i]);
                lbls.push_back(argv[++i]);
            }
            compose_strip_panels(outPng, kShotW, kShotH, imgs, lbls);
            return 0;
        }
        if (i + 1 >= argc) break;
        if (a == "--lib") libPath = argv[++i];
        else if (a == "--scene") scenePath = argv[++i];
        else if (a == "--out") outDir = argv[++i];
        else if (a == "--metrics") metricsPath = argv[++i];
        else if (a == "--base-alb") baseAlbPath = argv[++i];
        else if (a == "--base-nrm") baseNrmPath = argv[++i];
        else if (a == "--base-orm") baseOrmPath = argv[++i];
        else if (a == "--atlas-lib") atlasLibPath = argv[++i];
        else if (a == "--atlas-entry") atlasEntry = argv[++i];
        else if (a == "--atlas-variant") atlasVariant = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
    }
    if (libPath.empty() || scenePath.empty() || outDir.empty()) {
        std::cerr << "Usage: groom_host_core --lib <metallib> --scene <scene.bin> --out <dir> [--metrics <json>]\n";
        return 2;
    }
    fs::create_directories(outDir);

    LoadedGroomScene sc;
    if (!load_groom_scene_bin(scenePath, sc)) return 3;

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) return 1;
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:libPath.c_str()]] error:&err];
    if (!lib) { std::cerr << "Failed to load metallib\n"; return 4; }

    auto mkC = [&](NSString* fn) {
        id<MTLFunction> f = [lib newFunctionWithName:fn];
        if (!f) { std::cerr << "Missing kernel: " << fn.UTF8String << "\n"; std::exit(5); }
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&err];
        if (!p) { std::cerr << "Compute PSO fail: " << fn.UTF8String << "\n"; std::exit(5); }
        return p;
    };
    enum class BlendMode { Opaque, Alpha, Additive };
    auto mkR = [&](NSString* vs, NSString* fs, MTLPixelFormat colFmt, NSUInteger samples, BlendMode bm, bool hasDepth) {
        MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [lib newFunctionWithName:vs];
        if (fs) d.fragmentFunction = [lib newFunctionWithName:fs];
        d.rasterSampleCount = samples;
        if (colFmt != MTLPixelFormatInvalid) {
            d.colorAttachments[0].pixelFormat = colFmt;
            if (bm == BlendMode::Alpha) {
                d.colorAttachments[0].blendingEnabled = YES;
                d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
                d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
                d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
                d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            } else if (bm == BlendMode::Additive) {
                d.colorAttachments[0].blendingEnabled = YES;
                d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorOne;
                d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOne;
                d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
                d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
            }
        }
        if (hasDepth) d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
        if (!p) { std::cerr << "Render PSO fail: " << vs.UTF8String << "\n"; std::exit(5); }
        return p;
    };

    id<MTLComputePipelineState> psoDyn      = mkC(@"cs_groom_local_dynamics");
    id<MTLRenderPipelineState>  psoDomDep   = mkR(@"vs_dom_depth_base", nil, MTLPixelFormatInvalid, 1, BlendMode::Opaque, true);
    id<MTLRenderPipelineState>  psoDomShell = mkR(@"vs_dom_accum_shell", @"fs_dom_accum", MTLPixelFormatRGBA16Float, 1, BlendMode::Additive, false);
    id<MTLRenderPipelineState>  psoDomTract = mkR(@"vs_dom_accum_tract", @"fs_dom_accum", MTLPixelFormatRGBA16Float, 1, BlendMode::Additive, false);
    id<MTLRenderPipelineState>  psoDomStrnd = mkR(@"vs_dom_accum_strand", @"fs_dom_accum", MTLPixelFormatRGBA16Float, 1, BlendMode::Additive, false);
    id<MTLRenderPipelineState>  psoSky      = mkR(@"vs_sky", @"fs_sky", MTLPixelFormatRGBA8Unorm, 4, BlendMode::Opaque, true);
    id<MTLRenderPipelineState>  psoGround   = mkR(@"vs_ground", @"fs_ground", MTLPixelFormatRGBA8Unorm, 4, BlendMode::Opaque, true);
    id<MTLRenderPipelineState>  psoBase     = mkR(@"vs_base_surface", @"fs_base_surface", MTLPixelFormatRGBA8Unorm, 4, BlendMode::Opaque, true);
    id<MTLRenderPipelineState>  psoShell    = mkR(@"vs_volumetric_shell", @"fs_volumetric_shell", MTLPixelFormatRGBA8Unorm, 4, BlendMode::Alpha, true);
    id<MTLRenderPipelineState>  psoFin      = mkR(@"vs_volumetric_fin", @"fs_volumetric_fin", MTLPixelFormatRGBA8Unorm, 4, BlendMode::Alpha, true);
    id<MTLRenderPipelineState>  psoTract    = mkR(@"vs_ordered_tract", @"fs_ordered_tract", MTLPixelFormatRGBA8Unorm, 4, BlendMode::Alpha, true);
    MTLRenderPipelineDescriptor* tdA2c = [MTLRenderPipelineDescriptor new];
    tdA2c.vertexFunction = [lib newFunctionWithName:@"vs_ordered_tract"];
    tdA2c.fragmentFunction = [lib newFunctionWithName:@"fs_ordered_tract"];
    tdA2c.rasterSampleCount = 4; tdA2c.alphaToCoverageEnabled = YES;
    tdA2c.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    tdA2c.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    id<MTLRenderPipelineState> psoTractA2c = [dev newRenderPipelineStateWithDescriptor:tdA2c error:&err];
    if (!psoTractA2c) {
        fprintf(stderr, "Metal A2C PSO error: %s\n", err ? err.localizedDescription.UTF8String : "nil");
        return 1;
    }
    id<MTLRenderPipelineState>  psoStrand   = mkR(@"vs_strand_curve", @"fs_strand_curve", MTLPixelFormatRGBA8Unorm, 4, BlendMode::Alpha, true);

    MTLDepthStencilDescriptor* ds = [MTLDepthStencilDescriptor new];
    ds.depthCompareFunction = MTLCompareFunctionLessEqual; ds.depthWriteEnabled = YES;
    id<MTLDepthStencilState> dsWrite = [dev newDepthStencilStateWithDescriptor:ds];
    ds.depthWriteEnabled = NO;
    id<MTLDepthStencilState> dsTestOnly = [dev newDepthStencilStateWithDescriptor:ds];
    ds.depthCompareFunction = MTLCompareFunctionAlways;
    id<MTLDepthStencilState> dsOff = [dev newDepthStencilStateWithDescriptor:ds];

    MTLSamplerDescriptor* sd = [MTLSamplerDescriptor new];
    sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterLinear;
    sd.sAddressMode = sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    id<MTLSamplerState> linSamp = [dev newSamplerStateWithDescriptor:sd];

    auto mkBuf = [&](const void* data, size_t bytes) {
        size_t sz = std::max(bytes, (size_t)64);
        return data && bytes > 0
            ? [dev newBufferWithBytes:data length:sz options:MTLResourceStorageModeShared]
            : [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    };
    id<MTLBuffer> vBuf = mkBuf(sc.verts.data(), sc.verts.size() * sizeof(GroomMeshVertGPU));
    id<MTLBuffer> iBuf = mkBuf(sc.indices.data(), sc.indices.size() * sizeof(uint32_t));
    id<MTLBuffer> tBuf = mkBuf(sc.tracts.data(), sc.tracts.size() * sizeof(GroomTractGPU));
    id<MTLBuffer> sBuf = mkBuf(sc.strands.data(), sc.strands.size() * sizeof(GroomStrandGPU));
    id<MTLBuffer> mBuf = mkBuf(sc.mlp_weights.data(), sc.mlp_weights.size() * sizeof(float));
    id<MTLBuffer> pBuf = mkBuf(sc.proxy_anchors.data(), sc.proxy_anchors.size() * sizeof(GroomProxyAnchorGPU));
    uint32_t dynCount = std::max(1u, std::max(sc.hdr.num_tracts, sc.hdr.num_strands));
    id<MTLBuffer> dBuf = [dev newBufferWithLength:(size_t)dynCount * sizeof(GroomLocalDynGPU) options:MTLResourceStorageModePrivate];

    auto mkTex = [&](MTLPixelFormat fmt, uint32_t w, uint32_t h, NSUInteger scnt, MTLTextureUsage u, MTLStorageMode sm) {
        MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:NO];
        if (scnt > 1) { td.textureType = MTLTextureType2DMultisample; td.sampleCount = scnt; }
        td.usage = u; td.storageMode = sm;
        return [dev newTextureWithDescriptor:td];
    };
    id<MTLTexture> domDep = mkTex(MTLPixelFormatDepth32Float, kDomSize, kDomSize, 1, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, MTLStorageModePrivate);
    id<MTLTexture> domOp  = mkTex(MTLPixelFormatRGBA16Float,  kDomSize, kDomSize, 1, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, MTLStorageModePrivate);
    id<MTLCommandQueue> q = [dev newCommandQueue];

    id<MTLTexture> loadedAlb = !baseAlbPath.empty() ? load_png_mtl_tex(dev, baseAlbPath) : nil;
    id<MTLTexture> loadedNrm = !baseNrmPath.empty() ? load_png_mtl_tex(dev, baseNrmPath) : nil;
    id<MTLTexture> loadedOrm = !baseOrmPath.empty() ? load_png_mtl_tex(dev, baseOrmPath) : nil;
    bool hasBaseTex = (loadedAlb != nil);
    id<MTLTexture> baseAlb = loadedAlb ? loadedAlb : make_1x1_tex(dev, 255, 255, 255, 255);
    id<MTLTexture> baseNrm = loadedNrm ? loadedNrm : make_1x1_tex(dev, 128, 128, 255, 255);
    id<MTLTexture> baseOrm = loadedOrm ? loadedOrm : make_1x1_tex(dev, 255, 138, 0, 255);
    if (hasBaseTex) {
        id<MTLCommandBuffer> mcb = [q commandBuffer]; id<MTLBlitCommandEncoder> be = [mcb blitCommandEncoder];
        if (baseAlb.mipmapLevelCount > 1) [be generateMipmapsForTexture:baseAlb];
        if (baseNrm.mipmapLevelCount > 1) [be generateMipmapsForTexture:baseNrm];
        if (baseOrm.mipmapLevelCount > 1) [be generateMipmapsForTexture:baseOrm];
        [be endEncoding]; [mcb commit]; [mcb waitUntilCompleted];
    }
    bool hasTractAtlas = !atlasLibPath.empty();
    id<MTLTexture> tractAlb = make_1x1_tex(dev, 255, 255, 255, 255);
    id<MTLTexture> tractNrm = make_1x1_tex(dev, 128, 128, 128, 128);
    if (hasTractAtlas) {
        id<MTLLibrary> alib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:atlasLibPath.c_str()]] error:&err];
        id<MTLFunction> afn = alib ? [alib newFunctionWithName:[NSString stringWithUTF8String:atlasEntry.c_str()]] : nil;
        id<MTLComputePipelineState> apso = afn ? [dev newComputePipelineStateWithFunction:afn error:&err] : nil;
        if (!apso) {
            fprintf(stderr, "Metal atlas compute PSO error: %s\n", err ? err.localizedDescription.UTF8String : "missing function");
            return 1;
        }
        MTLTextureDescriptor* atd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:1024 height:1024 mipmapped:YES];
        atd.usage = MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead; atd.storageMode = MTLStorageModePrivate;
        id<MTLTexture> bakedAlb = [dev newTextureWithDescriptor:atd], bakedNrm = [dev newTextureWithDescriptor:atd];
        if (!bakedAlb || !bakedNrm) { fprintf(stderr, "Metal atlas texture allocation failed\n"); return 1; }
        tractAlb = bakedAlb; tractNrm = bakedNrm;
        uint32_t ap[4] = { 1024u, 2026u, atlasVariant, 0u };
        id<MTLCommandBuffer> acb = [q commandBuffer]; id<MTLComputeCommandEncoder> ce = [acb computeCommandEncoder];
        [ce setComputePipelineState:apso]; [ce setBytes:ap length:sizeof(ap) atIndex:0];
        [ce setTexture:tractAlb atIndex:0]; [ce setTexture:tractNrm atIndex:1];
        [ce dispatchThreads:MTLSizeMake(1024, 1024, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [ce endEncoding];
        id<MTLBlitCommandEncoder> be = [acb blitCommandEncoder];
        [be generateMipmapsForTexture:tractAlb]; [be generateMipmapsForTexture:tractNrm];
        [be endEncoding]; [acb commit]; [acb waitUntilCompleted];
    }
    uint32_t extraFlags = (hasBaseTex ? 4u : 0u) | (hasTractAtlas ? 8u : 0u);

    auto encode_frame = [&](id<MTLCommandBuffer> cb, const GroomCoreUniformsGPU& u,
                            id<MTLTexture> msaaCol, id<MTLTexture> msaaDep, id<MTLTexture> resCol) {
        // 1. Local-frame (T, B, N) dynamics compute pass
        if (u.counts.z > 0u) {
            id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
            [ce setComputePipelineState:psoDyn];
            [ce setBytes:&u length:sizeof(u) atIndex:0];
            [ce setBuffer:vBuf offset:0 atIndex:1];
            [ce setBuffer:iBuf offset:0 atIndex:2];
            [ce setBuffer:tBuf offset:0 atIndex:3];
            [ce setBuffer:sBuf offset:0 atIndex:4];
            [ce setBuffer:mBuf offset:0 atIndex:5];
            [ce setBuffer:dBuf offset:0 atIndex:6];
            [ce setBuffer:pBuf offset:0 atIndex:7];
            [ce setBuffer:dBuf offset:0 atIndex:8];
            [ce dispatchThreads:MTLSizeMake(u.counts.z, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [ce endEncoding];
        }
        // 2. DOM Pass A: Light-space front depth
        {
            MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.depthAttachment.texture = domDep;
            rp.depthAttachment.loadAction = MTLLoadActionClear;
            rp.depthAttachment.storeAction = MTLStoreActionStore;
            rp.depthAttachment.clearDepth = 1.0;
            id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
            [re setDepthStencilState:dsWrite];
            [re setRenderPipelineState:psoDomDep];
            bind_common_buffers(re, u, vBuf, iBuf, tBuf, sBuf, mBuf, dBuf, pBuf, nil, nil, baseAlb, baseNrm, baseOrm, tractAlb, tractNrm, linSamp);
            [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:sc.hdr.num_indices];
            [re endEncoding];
        }
        // 3. DOM Pass B: 4-layer volumetric optical opacity accumulation
        {
            MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = domOp;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
            id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
            bind_common_buffers(re, u, vBuf, iBuf, tBuf, sBuf, mBuf, dBuf, pBuf, domDep, nil, baseAlb, baseNrm, baseOrm, tractAlb, tractNrm, linSamp);
            if (sc.hdr.mode == 0u && sc.hdr.shell_count > 0u) {
                uint32_t shIdx = (sc.hdr.num_shell_indices > 0u && sc.hdr.num_shell_indices <= sc.hdr.num_indices) ? sc.hdr.num_shell_indices : sc.hdr.num_indices;
                [re setRenderPipelineState:psoDomShell];
                [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:shIdx instanceCount:std::min(sc.hdr.shell_count, 4u)];
            } else if (sc.hdr.mode == 1u && sc.hdr.num_tracts > 0u) {
                [re setRenderPipelineState:psoDomTract];
                [re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:12 instanceCount:sc.hdr.num_tracts];
            } else if (sc.hdr.mode == 2u && sc.hdr.num_strands > 0u) {
                [re setRenderPipelineState:psoDomStrnd];
                [re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:16 instanceCount:sc.hdr.num_strands];
            }
            [re endEncoding];
        }
        // 4. Main 4x MSAA Render Pass
        {
            MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = msaaCol;
            rp.colorAttachments[0].resolveTexture = resCol;
            rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
            rp.depthAttachment.texture = msaaDep;
            rp.depthAttachment.loadAction = MTLLoadActionClear;
            rp.depthAttachment.storeAction = MTLStoreActionDontCare;
            rp.depthAttachment.clearDepth = 1.0;

            id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
            bind_common_buffers(re, u, vBuf, iBuf, tBuf, sBuf, mBuf, dBuf, pBuf, domDep, domOp, baseAlb, baseNrm, baseOrm, tractAlb, tractNrm, linSamp);
            // Sky + Ground
            [re setDepthStencilState:dsOff];
            [re setRenderPipelineState:psoSky];
            [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [re setDepthStencilState:dsWrite];
            [re setRenderPipelineState:psoGround];
            [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
            // Base surface (Multiscale Micro-Fiber BSDF)
            [re setRenderPipelineState:psoBase];
            [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:sc.hdr.num_indices];
            // Active Groom Mode Pass
            if (sc.hdr.mode == 0u && sc.hdr.shell_count > 0u) {
                uint32_t shIdx = (sc.hdr.num_shell_indices > 0u && sc.hdr.num_shell_indices <= sc.hdr.num_indices) ? sc.hdr.num_shell_indices : sc.hdr.num_indices;
                [re setCullMode:MTLCullModeBack];
                [re setDepthStencilState:dsTestOnly];
                [re setRenderPipelineState:psoShell];
                [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:shIdx instanceCount:sc.hdr.shell_count];
                [re setCullMode:MTLCullModeNone];
                if (shIdx >= 3u) {
                    [re setRenderPipelineState:psoFin];
                    [re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:(shIdx / 3u)];
                }
            } else if (sc.hdr.mode == 1u && sc.hdr.num_tracts > 0u) {
                [re setDepthStencilState:(hasTractAtlas ? dsWrite : dsTestOnly)];
                [re setRenderPipelineState:(hasTractAtlas ? psoTractA2c : psoTract)];
                [re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:12 instanceCount:sc.hdr.num_tracts];
            } else if (sc.hdr.mode == 2u && sc.hdr.num_strands > 0u) {
                [re setDepthStencilState:dsWrite];
                [re setRenderPipelineState:psoStrand];
                [re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:16 instanceCount:sc.hdr.num_strands];
            }
            [re endEncoding];
        }
    };

    // Render all showcase shots at 1280x960 4x MSAA
    id<MTLTexture> sCol = mkTex(MTLPixelFormatRGBA8Unorm, kShotW, kShotH, 4, MTLTextureUsageRenderTarget, MTLStorageModePrivate);
    id<MTLTexture> sDep = mkTex(MTLPixelFormatDepth32Float, kShotW, kShotH, 4, MTLTextureUsageRenderTarget, MTLStorageModePrivate);
    id<MTLTexture> sRes = mkTex(MTLPixelFormatRGBA8Unorm, kShotW, kShotH, 1, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, MTLStorageModeShared);
    std::vector<uint8_t> rgba((size_t)kShotW * kShotH * 4);

    for (const auto& shot : sc.shots) {
        GroomCoreUniformsGPU u = build_frame_uniforms(sc.hdr, shot, kShotW, kShotH);
        u.counts.w |= extraFlags;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        encode_frame(cb, u, sCol, sDep, sRes);
        [cb commit]; [cb waitUntilCompleted];
        [sRes getBytes:rgba.data() bytesPerRow:kShotW * 4 fromRegion:MTLRegionMake2D(0, 0, kShotW, kShotH) mipmapLevel:0];
        save_rgba_png((fs::path(outDir) / shot.name).string(), rgba.data(), kShotW, kShotH);
    }

    // 1080p 4x MSAA steady-state GPU benchmark (12 warmup + 40 timed frames)
    if (!metricsPath.empty() && !sc.shots.empty()) {
        id<MTLTexture> bCol = mkTex(MTLPixelFormatRGBA8Unorm, kBenchW, kBenchH, 4, MTLTextureUsageRenderTarget, MTLStorageModePrivate);
        id<MTLTexture> bDep = mkTex(MTLPixelFormatDepth32Float, kBenchW, kBenchH, 4, MTLTextureUsageRenderTarget, MTLStorageModePrivate);
        id<MTLTexture> bRes = mkTex(MTLPixelFormatRGBA8Unorm, kBenchW, kBenchH, 1, MTLTextureUsageRenderTarget, MTLStorageModePrivate);
        GroomCoreUniformsGPU bu = build_frame_uniforms(sc.hdr, sc.shots[0], kBenchW, kBenchH);
        bu.counts.w |= extraFlags;
        std::vector<double> times;
        times.reserve(40);
        for (int f = 0; f < 52; ++f) {
            bu.camera_fwd_time.w = (float)f * 0.01667f;
            id<MTLCommandBuffer> cb = [q commandBuffer];
            encode_frame(cb, bu, bCol, bDep, bRes);
            [cb commit];
            [cb waitUntilCompleted];
            if (f >= 12) times.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1000.0);
        }
        std::sort(times.begin(), times.end());
        double med = times[times.size() / 2];
        double p95 = times[(size_t)(times.size() * 0.95)];
        std::ofstream mf(metricsPath);
        mf << std::fixed << std::setprecision(4)
           << "{\n"
           << "  \"mode\": " << sc.hdr.mode << ",\n"
           << "  \"gpu\": \"" << dev.name.UTF8String << "\",\n"
           << "  \"resolution\": \"1920x1080 4xMSAA\",\n"
           << "  \"median_ms\": " << med << ",\n"
           << "  \"p95_ms\": " << p95 << ",\n"
           << "  \"fps\": " << (med > 1e-6 ? 1000.0 / med : 0.0) << ",\n"
           << "  \"verts\": " << sc.hdr.num_verts << ",\n"
           << "  \"tris\": " << (sc.hdr.num_indices / 3u) << ",\n"
           << "  \"shells\": " << sc.hdr.shell_count << ",\n"
           << "  \"tracts\": " << sc.hdr.num_tracts << ",\n"
           << "  \"strands\": " << sc.hdr.num_strands << "\n"
           << "}\n";
    }
    return 0;
}
}
