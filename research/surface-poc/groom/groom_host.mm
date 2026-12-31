// Plumb GPU Groom v3 — Metal M4 Pro Host (1:1 Silhouette + 86-Plume Tail + SIREN Micro-MLP + 4x MSAA)
// Compiles once into ~/.cache/bob-groom/groom_host. Renders 8x 1280x960 v3 shots & 1080p bench.
// License: MIT / Apache-2.0.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "groom_host_io.hpp"
#include <filesystem>

namespace fs = std::filesystem;

int main(int argc, const char** argv) {
@autoreleasepool {
    std::string atlasLibPath, groomLibPath, glbPath, anchorsPath, sirenPath, refPath, outDir, metricsPath;
    std::string speciesStr = "rooster", familyPanelPath, windCalmPath, windGustPath;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--compose-trio" && i + 4 < argc) {
            uint32_t pw = kShotW / 3;
            auto p0 = load_image_resized(argv[i+2], pw, kShotH);
            auto p1 = load_image_resized(argv[i+3], pw, kShotH);
            auto p2 = load_image_resized(argv[i+4], pw, kShotH);
            compose_strip_png(argv[i+1], kShotW, kShotH, { p0, p1, p2 },
                              { "ROOSTER 52CM", "HEN 40CM", "CHICK 3D 12CM" }, pw, kShotH);
            return 0;
        }
        if (a == "--compose-wind" && i + 5 < argc) {
            uint32_t hw = kShotW / 2, hh = kShotH / 2;
            auto p0 = load_image_resized(argv[i+2], hw, hh), p1 = load_image_resized(argv[i+3], hw, hh);
            auto p2 = load_image_resized(argv[i+4], hw, hh), p3 = load_image_resized(argv[i+5], hw, hh);
            compose_grid2x2_png(argv[i+1], kShotW, kShotH, { p0, p1, p2, p3 },
                                { "HEN CALM", "HEN GUST", "CHICK CALM", "CHICK GUST" }, hw, hh);
            return 0;
        }
        if (i + 1 >= argc) break;
        if (a == "--atlas-lib") atlasLibPath = argv[++i];
        else if (a == "--groom-lib") groomLibPath = argv[++i];
        else if (a == "--glb") glbPath = argv[++i];
        else if (a == "--anchors") anchorsPath = argv[++i];
        else if (a == "--siren-weights") sirenPath = argv[++i];
        else if (a == "--ref") refPath = argv[++i];
        else if (a == "--out") outDir = argv[++i];
        else if (a == "--metrics") metricsPath = argv[++i];
        else if (a == "--species") speciesStr = argv[++i];
        else if (a == "--family-panel") familyPanelPath = argv[++i];
        else if (a == "--wind-calm") windCalmPath = argv[++i];
        else if (a == "--wind-gust") windGustPath = argv[++i];
    }
    uint32_t species = (speciesStr == "hen") ? 1u : ((speciesStr == "chick") ? 2u : 0u);
    if (atlasLibPath.empty() || groomLibPath.empty() || outDir.empty()) return 2;
    if (species != 2u && (glbPath.empty() || anchorsPath.empty() || sirenPath.empty())) return 2;
    fs::create_directories(outDir);

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) return 1;
    NSError* err = nil;
    auto loadLib = [&](const std::string& p) {
        id<MTLLibrary> l = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:p.c_str()]] error:&err];
        if (!l) { std::cerr << "Lib fail: " << p << "\n"; std::exit(1); }
        return l;
    };
    id<MTLLibrary> atlasLib = loadLib(atlasLibPath), groomLib = loadLib(groomLibPath);

    auto mkC = [&](id<MTLLibrary> l, NSString* n) {
        id<MTLFunction> fn = [l newFunctionWithName:n];
        if (!fn) { std::cerr << "Missing kernel " << n.UTF8String << "\n"; std::exit(1); }
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!p) { std::cerr << "Compute PSO fail " << n.UTF8String << "\n"; std::exit(1); }
        return p;
    };
    auto mkR = [&](NSString* vs, NSString* fs, bool hasCol, NSUInteger samples, bool a2c) {
        MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [groomLib newFunctionWithName:vs];
        if (fs) d.fragmentFunction = [groomLib newFunctionWithName:fs];
        d.rasterSampleCount = samples; d.alphaToCoverageEnabled = a2c;
        if (hasCol) d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
        if (!p) { std::cerr << "Render PSO fail " << vs.UTF8String << "\n"; std::exit(1); }
        return p;
    };

    id<MTLComputePipelineState> psoAtlas = mkC(atlasLib, @"cs_bake_feather_atlas");
    id<MTLComputePipelineState> psoClear = mkC(groomLib, @"cs_groom_clear_indirect");
    id<MTLComputePipelineState> psoSim   = mkC(groomLib, @"cs_groom_skin_sim");
    id<MTLRenderPipelineState> psoUnderShd = mkR(@"vs_undercoat_shadow", nil, false, 1, false);
    id<MTLRenderPipelineState> psoUnder    = mkR(@"vs_undercoat", @"fs_undercoat", true, 4, false);
    id<MTLRenderPipelineState> psoGroom    = mkR(@"vs_groom_feather", @"fs_groom_feather", true, 4, true);
    id<MTLRenderPipelineState> psoSky      = mkR(@"vs_sky", @"fs_sky", true, 4, false);
    id<MTLRenderPipelineState> psoGround   = mkR(@"vs_ground", @"fs_ground", true, 4, false);

    MTLDepthStencilDescriptor* ds = [MTLDepthStencilDescriptor new];
    ds.depthCompareFunction = MTLCompareFunctionLessEqual; ds.depthWriteEnabled = YES;
    id<MTLDepthStencilState> dsOn = [dev newDepthStencilStateWithDescriptor:ds];
    ds.depthWriteEnabled = NO;
    id<MTLDepthStencilState> dsOff = [dev newDepthStencilStateWithDescriptor:ds];

    MTLSamplerDescriptor* lsd = [MTLSamplerDescriptor new];
    lsd.minFilter = lsd.magFilter = MTLSamplerMinMagFilterLinear; lsd.mipFilter = MTLSamplerMipFilterLinear;
    lsd.sAddressMode = lsd.tAddressMode = MTLSamplerAddressModeClampToEdge; lsd.maxAnisotropy = 4;
    id<MTLSamplerState> linSamp = [dev newSamplerStateWithDescriptor:lsd];
    MTLSamplerDescriptor* ssd = [MTLSamplerDescriptor new];
    ssd.minFilter = ssd.magFilter = MTLSamplerMinMagFilterNearest;
    ssd.sAddressMode = ssd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    id<MTLSamplerState> shdSamp = [dev newSamplerStateWithDescriptor:ssd];

    LoadedRooster rooster;
    std::vector<RootAnchor> anchors; uint32_t n0 = 0, n1 = 0;
    std::vector<SirenAnchorPred> sirenPreds;
    if (species == 2u) {
        build_chick_procedural_mesh(rooster.verts, rooster.indices, rooster.prim_idx_offset, rooster.prim_idx_count,
                                    anchors, sirenPreds, n0, n1, 12000u, 3000u);
        id<MTLTexture> wTex = make_1x1_rgba_tex(dev, 255, 255, 255, 255);
        id<MTLTexture> nTex = make_1x1_rgba_tex(dev, 128, 128, 255, 255);
        id<MTLTexture> oTex = make_1x1_rgba_tex(dev, 255, 200, 0, 255);
        for (int m = 0; m < 3; ++m) { rooster.alb[m] = wTex; rooster.nrm[m] = nTex; rooster.orm[m] = oTex; }
    } else {
        if (!load_rooster_glb(dev, glbPath, rooster, species)) { std::cerr << "GLB load failed\n"; return 3; }
        if (!load_anchors_bin(anchorsPath, anchors, n0, n1)) { std::cerr << "Anchors load failed\n"; return 4; }
        bool ok = (species == 1u) ? eval_hen_siren_preds(sirenPath, rooster.verts, rooster.indices, anchors, sirenPreds)
                                  : eval_siren_mlp_v3(sirenPath, rooster.verts, rooster.indices, anchors, sirenPreds);
        if (!ok) { std::cerr << "SIREN MLP load/eval failed\n"; return 5; }
    }

    id<MTLBuffer> vBuf = [dev newBufferWithBytes:rooster.verts.data() length:rooster.verts.size()*sizeof(MeshVert) options:MTLResourceStorageModeShared];
    id<MTLBuffer> iBuf = [dev newBufferWithBytes:rooster.indices.data() length:rooster.indices.size()*sizeof(uint32_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> aBuf = [dev newBufferWithBytes:anchors.data() length:anchors.size()*sizeof(RootAnchor) options:MTLResourceStorageModeShared];
    id<MTLBuffer> sBuf = [dev newBufferWithBytes:sirenPreds.data() length:sirenPreds.size()*sizeof(SirenAnchorPred) options:MTLResourceStorageModeShared];
    id<MTLBuffer> instBuf = [dev newBufferWithLength:(size_t)kMaxFeathers * sizeof(FeatherInstanceGPU) options:MTLResourceStorageModePrivate];
    id<MTLBuffer> argsBuf = [dev newBufferWithLength:sizeof(DrawIndirectArgs) * 2 options:MTLResourceStorageModeShared];

    auto mkT = [&](MTLPixelFormat f, uint32_t w, uint32_t h, bool mip, NSUInteger sc, MTLTextureUsage u, MTLStorageMode s) {
        MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:mip];
        if (sc > 1) { td.textureType = MTLTextureType2DMultisample; td.sampleCount = sc; }
        td.usage = u; td.storageMode = s;
        return [dev newTextureWithDescriptor:td];
    };
    id<MTLTexture> atlasAlb = mkT(MTLPixelFormatRGBA8Unorm, kAtlasSize, kAtlasSize, YES, 1, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, MTLStorageModeShared);
    id<MTLTexture> atlasNrm = mkT(MTLPixelFormatRGBA8Unorm, kAtlasSize, kAtlasSize, YES, 1, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, MTLStorageModePrivate);
    id<MTLTexture> shdTex   = mkT(MTLPixelFormatDepth32Float, kShadowSize, kShadowSize, NO, 1, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, MTLStorageModePrivate);

    id<MTLCommandQueue> q = [dev newCommandQueue];

    // 1. Bake 1024x1024 Photorealistic 6-Feather Atlas on GPU + mipmaps
    double atlas_bake_ms = 0.0;
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        AtlasBakeParams ap = { kAtlasSize, 401u + species * 37u, species, 0u };
        [ce setComputePipelineState:psoAtlas];
        [ce setBytes:&ap length:sizeof(ap) atIndex:0];
        [ce setTexture:atlasAlb atIndex:0]; [ce setTexture:atlasNrm atIndex:1];
        [ce dispatchThreads:MTLSizeMake(kAtlasSize, kAtlasSize, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [ce endEncoding];
        id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
        [be generateMipmapsForTexture:atlasAlb]; [be generateMipmapsForTexture:atlasNrm];
        for (int m = 0; m < 3; ++m) {
            if (rooster.alb[m] && rooster.alb[m].mipmapLevelCount > 1) [be generateMipmapsForTexture:rooster.alb[m]];
            if (rooster.nrm[m] && rooster.nrm[m].mipmapLevelCount > 1) [be generateMipmapsForTexture:rooster.nrm[m]];
            if (rooster.orm[m] && rooster.orm[m].mipmapLevelCount > 1) [be generateMipmapsForTexture:rooster.orm[m]];
        }
        [be endEncoding]; [cb commit]; [cb waitUntilCompleted];
        atlas_bake_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }

    auto make_targets = [&](uint32_t w, uint32_t h, id<MTLTexture>& msaaCol, id<MTLTexture>& msaaDep, id<MTLTexture>& resCol) {
        msaaCol = mkT(MTLPixelFormatRGBA8Unorm, w, h, NO, 4, MTLTextureUsageRenderTarget, MTLStorageModePrivate);
        msaaDep = mkT(MTLPixelFormatDepth32Float, w, h, NO, 4, MTLTextureUsageRenderTarget, MTLStorageModePrivate);
        resCol  = mkT(MTLPixelFormatRGBA8Unorm, w, h, NO, 1, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, MTLStorageModeShared);
    };

    auto run_skin_sim = [&](const GroomFrameUniforms& u) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:psoClear]; [ce setBuffer:argsBuf offset:0 atIndex:0];
        [ce dispatchThreads:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(2, 1, 1)];
        [ce setComputePipelineState:psoSim];
        [ce setBytes:&u length:sizeof(u) atIndex:1];
        [ce setBuffer:vBuf offset:0 atIndex:2]; [ce setBuffer:iBuf offset:0 atIndex:3];
        [ce setBuffer:aBuf offset:0 atIndex:4]; [ce setBuffer:sBuf offset:0 atIndex:5];
        [ce setBuffer:instBuf offset:0 atIndex:6]; [ce setBuffer:argsBuf offset:0 atIndex:7];
        [ce dispatchThreads:MTLSizeMake(std::max(n0, n1), 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [ce endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    auto run_shadow = [&](const GroomFrameUniforms& u) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor* sp = [MTLRenderPassDescriptor renderPassDescriptor];
        sp.depthAttachment.texture = shdTex; sp.depthAttachment.loadAction = MTLLoadActionClear;
        sp.depthAttachment.storeAction = MTLStoreActionStore; sp.depthAttachment.clearDepth = 1.0;
        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:sp];
        [re setDepthStencilState:dsOn]; [re setCullMode:MTLCullModeNone];
        [re setRenderPipelineState:psoUnderShd];
        [re setVertexBytes:&u length:sizeof(u) atIndex:16];
        [re setVertexBuffer:vBuf offset:0 atIndex:17]; [re setVertexBuffer:iBuf offset:0 atIndex:18];
        for (int p = 0; p < 3; ++p) {
            if (rooster.prim_idx_count[p] == 0u) continue;
            uint32_t off = rooster.prim_idx_offset[p];
            [re setVertexBytes:&off length:sizeof(off) atIndex:15];
            [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:rooster.prim_idx_count[p]];
        }
        [re endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    auto run_undercoat = [&](const GroomFrameUniforms& u, id<MTLTexture> msaaCol, id<MTLTexture> msaaDep) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = msaaCol; rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore; rp.colorAttachments[0].clearColor = MTLClearColorMake(0.2, 0.2, 0.2, 1.0);
        rp.depthAttachment.texture = msaaDep; rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.storeAction = MTLStoreActionStore; rp.depthAttachment.clearDepth = 1.0;
        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
        [re setCullMode:MTLCullModeNone];
        [re setRenderPipelineState:psoSky]; [re setDepthStencilState:dsOff];
        [re setFragmentBytes:&u length:sizeof(u) atIndex:25];
        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [re setRenderPipelineState:psoGround]; [re setDepthStencilState:dsOn];
        [re setVertexBytes:&u length:sizeof(u) atIndex:26]; [re setFragmentBytes:&u length:sizeof(u) atIndex:27];
        [re setFragmentTexture:shdTex atIndex:7]; [re setFragmentSamplerState:shdSamp atIndex:4];
        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
        [re setRenderPipelineState:psoUnder];
        [re setVertexBytes:&u length:sizeof(u) atIndex:20];
        [re setVertexBuffer:vBuf offset:0 atIndex:21]; [re setVertexBuffer:iBuf offset:0 atIndex:22];
        [re setFragmentBytes:&u length:sizeof(u) atIndex:24];
        [re setFragmentTexture:shdTex atIndex:6]; [re setFragmentSamplerState:linSamp atIndex:2]; [re setFragmentSamplerState:shdSamp atIndex:3];
        for (uint32_t p = 0; p < 3; ++p) {
            if (rooster.prim_idx_count[p] == 0u) continue;
            [re setCullMode:(p == 1u) ? MTLCullModeBack : MTLCullModeNone];
            uint32_t off = rooster.prim_idx_offset[p];
            [re setVertexBytes:&off length:sizeof(off) atIndex:19];
            [re setFragmentBytes:&p length:sizeof(p) atIndex:23];
            [re setFragmentTexture:rooster.alb[p] atIndex:3];
            [re setFragmentTexture:rooster.nrm[p] atIndex:4];
            [re setFragmentTexture:rooster.orm[p] atIndex:5];
            [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:rooster.prim_idx_count[p]];
        }
        [re endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    auto run_groom_draw = [&](const GroomFrameUniforms& u, id<MTLTexture> msaaCol, id<MTLTexture> msaaDep, id<MTLTexture> resCol) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = msaaCol; rp.colorAttachments[0].resolveTexture = resCol;
        rp.colorAttachments[0].loadAction = MTLLoadActionLoad; rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
        rp.depthAttachment.texture = msaaDep; rp.depthAttachment.loadAction = MTLLoadActionLoad; rp.depthAttachment.storeAction = MTLStoreActionDontCare;
        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
        [re setRenderPipelineState:psoGroom]; [re setDepthStencilState:dsOn]; [re setCullMode:MTLCullModeNone];
        [re setVertexBytes:&u length:sizeof(u) atIndex:12]; [re setVertexBuffer:instBuf offset:0 atIndex:13];
        [re setFragmentBytes:&u length:sizeof(u) atIndex:14];
        [re setFragmentTexture:atlasAlb atIndex:0]; [re setFragmentTexture:atlasNrm atIndex:1]; [re setFragmentTexture:shdTex atIndex:2];
        [re setFragmentSamplerState:linSamp atIndex:0]; [re setFragmentSamplerState:shdSamp atIndex:1];
        for (uint32_t lod = 0; lod < 2; ++lod) {
            [re setVertexBytes:&lod length:sizeof(lod) atIndex:11];
            [re drawPrimitives:MTLPrimitiveTypeTriangleStrip indirectBuffer:argsBuf indirectBufferOffset:lod * sizeof(DrawIndirectArgs)];
        }
        [re endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    // 2. Render ALL 8 mandatory v3 1280x960 showcase PNGs
    id<MTLTexture> sMsaaC, sMsaaD, sResC;
    make_targets(kShotW, kShotH, sMsaaC, sMsaaD, sResC);
    auto capture_shot = [&](simd::float3 eye, simd::float3 tgt, float fov, simd::float3 sun,
                            float sun_i, float amb_i, float exp_v, float force_lod,
                            float wind_t = 0.85f, float wind_str = 0.16f) -> std::vector<uint8_t> {
        GroomFrameUniforms u = make_groom_uniforms(eye, tgt, fov, kShotW, kShotH, sun, sun_i, amb_i, exp_v, wind_t, force_lod, n0, n1, wind_str, species);
        run_skin_sim(u); run_shadow(u); run_undercoat(u, sMsaaC, sMsaaD); run_groom_draw(u, sMsaaC, sMsaaD, sResC);
        std::vector<uint8_t> px((size_t)kShotW * kShotH * 4);
        [sResC getBytes:px.data() bytesPerRow:kShotW * 4 fromRegion:MTLRegionMake2D(0, 0, kShotW, kShotH) mipmapLevel:0];
        for (size_t i = 3; i < px.size(); i += 4) px[i] = 255;
        return px;
    };

    simd::float3 sunGold = simd::make_float3(-0.66f, 0.44f, 0.60f);
    simd::float3 sunBack = simd::make_float3( 0.78f, 0.30f, -0.54f);
    auto save_half_ref = [&](const std::string& dst, const std::string& lblL, const std::string& lblR, const std::vector<uint8_t>& cmp) {
        auto px_ref = load_image_resized(refPath, kShotW / 2, kShotH);
        uint32_t hw = kShotW / 2, x0 = (kShotW - hw) / 2;
        std::vector<uint8_t> px_crop((size_t)hw * kShotH * 4);
        for (uint32_t y = 0; y < kShotH; ++y)
            std::memcpy(&px_crop[(size_t)y * hw * 4], &cmp[((size_t)y * kShotW + x0) * 4], (size_t)hw * 4);
        compose_strip_png(dst, kShotW, kShotH, { px_ref, px_crop }, { lblL, lblR }, hw, kShotH);
    };

    if (!familyPanelPath.empty()) {
        // Shared 1:1 physical-scale golden-hour camera framing full Rooster (~52cm), Hen (~40cm), Chick (~12cm)
        auto px_fam = capture_shot(simd::make_float3(-1.62f, 0.25f, 0.22f), simd::make_float3(0.0f, 0.23f, -0.02f), 36.0f, sunGold, 5.2f, 0.38f, 1.24f, 0.0f);
        save_rgba_png(familyPanelPath, px_fam.data(), kShotW, kShotH);
    }

    if (species == 1u) {
        simd::float3 sunHen = simd::make_float3(0.66f, 0.44f, 0.60f);
        auto px_cmp = capture_shot(simd::make_float3(0.94f, 0.21f, 0.06f), simd::make_float3(0.0f, 0.200f, -0.01f), 36.0f, sunHen, 5.2f, 0.38f, 1.26f, 0.0f);
        if (!refPath.empty()) save_half_ref(outDir + "/hen_ref_vs_groom_side.png", "REAL HEN REF", "PLUMB GPU GROOM HEN", px_cmp);
        else save_rgba_png(outDir + "/hen_ref_vs_groom_side.png", px_cmp.data(), kShotW, kShotH);
        auto px_hero = capture_shot(simd::make_float3(0.66f, 0.23f, 0.42f), simd::make_float3(0.0f, 0.195f, 0.00f), 35.0f, sunHen, 5.2f, 0.38f, 1.26f, 0.0f);
        save_rgba_png(outDir + "/hen_34_hero.png", px_hero.data(), kShotW, kShotH);
        auto px_head = capture_shot(simd::make_float3(0.30f, 0.345f, 0.15f), simd::make_float3(0.0f, 0.315f, 0.095f), 32.0f, sunHen, 5.2f, 0.40f, 1.26f, 0.0f);
        save_rgba_png(outDir + "/hen_macro_head_plumage.png", px_head.data(), kShotW, kShotH);
        if (!windCalmPath.empty()) {
            auto wc = capture_shot(simd::make_float3(0.88f, 0.21f, 0.06f), simd::make_float3(0.0f, 0.195f, -0.01f), 36.0f, sunHen, 5.2f, 0.38f, 1.26f, 0.0f, 0.0f, 0.04f);
            save_rgba_png(windCalmPath, wc.data(), kShotW, kShotH);
        }
        if (!windGustPath.empty()) {
            auto wg = capture_shot(simd::make_float3(0.88f, 0.21f, 0.06f), simd::make_float3(0.0f, 0.195f, -0.01f), 36.0f, sunHen, 5.2f, 0.38f, 1.26f, 0.0f, 1.1f, 1.35f);
            save_rgba_png(windGustPath, wg.data(), kShotW, kShotH);
        }
    } else if (species == 2u) {
        simd::float3 sunChick = simd::make_float3(-0.68f, 0.46f, -0.56f);
        auto px_cmp = capture_shot(simd::make_float3(-0.26f, 0.090f, 0.14f), simd::make_float3(0.0f, 0.062f, 0.005f), 35.0f, sunChick, 4.8f, 0.52f, 1.18f, 0.0f);
        if (!refPath.empty()) save_half_ref(outDir + "/chick_ref_vs_groom_side.png", "REAL CHICK REF", "PLUMB GPU GROOM CHICK", px_cmp);
        else save_rgba_png(outDir + "/chick_ref_vs_groom_side.png", px_cmp.data(), kShotW, kShotH);
        auto px_hero = capture_shot(simd::make_float3(-0.22f, 0.092f, 0.15f), simd::make_float3(0.0f, 0.064f, 0.008f), 34.0f, simd::make_float3(0.55f, 0.38f, -0.74f), 5.2f, 0.54f, 1.18f, 0.0f);
        save_rgba_png(outDir + "/chick_34_hero_sss.png", px_hero.data(), kShotW, kShotH);
        auto px_head = capture_shot(simd::make_float3(-0.115f, 0.104f, 0.082f), simd::make_float3(0.0f, 0.091f, 0.028f), 32.0f, sunChick, 4.8f, 0.52f, 1.18f, 0.0f);
        save_rgba_png(outDir + "/chick_macro_head_down.png", px_head.data(), kShotW, kShotH);
        if (!windCalmPath.empty()) {
            auto wc = capture_shot(simd::make_float3(-0.25f, 0.090f, 0.14f), simd::make_float3(0.0f, 0.062f, 0.005f), 35.0f, sunChick, 4.8f, 0.52f, 1.18f, 0.0f, 0.0f, 0.04f);
            save_rgba_png(windCalmPath, wc.data(), kShotW, kShotH);
        }
        if (!windGustPath.empty()) {
            auto wg = capture_shot(simd::make_float3(-0.25f, 0.090f, 0.14f), simd::make_float3(0.0f, 0.062f, 0.005f), 35.0f, sunChick, 4.8f, 0.52f, 1.18f, 0.0f, 1.1f, 1.45f);
            save_rgba_png(windGustPath, wg.data(), kShotW, kShotH);
        }
    } else if (familyPanelPath.empty()) {
        // Default Rooster v3.5 showcase shots (100% preserved)
        auto px_side = capture_shot(simd::make_float3(-0.94f, 0.25f, 0.01f), simd::make_float3(0.0f, 0.225f, -0.02f), 34.0f, sunGold, 5.2f, 0.36f, 1.24f, 0.0f);
        save_rgba_png(outDir + "/v35_rooster_side_full.png", px_side.data(), kShotW, kShotH);
        if (!refPath.empty()) {
            auto px_cmp = capture_shot(simd::make_float3(-1.04f, 0.25f, 0.01f), simd::make_float3(0.0f, 0.225f, -0.025f), 38.0f, sunGold, 5.2f, 0.36f, 1.24f, 0.0f);
            save_half_ref(outDir + "/v35_ref_vs_groom_side.png", "REAL PHOTO REF", "PLUMB GPU GROOM V3.5", px_cmp);
        }
        auto px_hero = capture_shot(simd::make_float3(-0.76f, 0.27f, 0.46f), simd::make_float3(0.0f, 0.23f, -0.01f), 35.0f, sunGold, 5.2f, 0.36f, 1.24f, 0.0f);
        save_rgba_png(outDir + "/v35_rooster_34_hero.png", px_hero.data(), kShotW, kShotH);
        auto px_head = capture_shot(simd::make_float3(-0.34f, 0.385f, 0.16f), simd::make_float3(0.0f, 0.360f, 0.095f), 32.0f, sunGold, 5.2f, 0.38f, 1.22f, 0.0f);
        save_rgba_png(outDir + "/v35_macro_head_hackles.png", px_head.data(), kShotW, kShotH);
        auto px_wing = capture_shot(simd::make_float3(-0.46f, 0.30f, -0.07f), simd::make_float3(0.0f, 0.245f, -0.055f), 34.0f, sunGold, 5.2f, 0.38f, 1.24f, 0.0f);
        save_rgba_png(outDir + "/v35_macro_wing_saddle_tail.png", px_wing.data(), kShotW, kShotH);
        auto px_legs = capture_shot(simd::make_float3(-0.28f, 0.095f, 0.18f), simd::make_float3(0.0f, 0.060f, 0.00f), 34.0f, sunGold, 5.2f, 0.38f, 1.24f, 0.0f);
        save_rgba_png(outDir + "/v35_macro_legs_feet.png", px_legs.data(), kShotW, kShotH);
        auto px_fr = capture_shot(simd::make_float3(-0.26f, 0.27f, 0.82f), simd::make_float3(0.0f, 0.235f, 0.02f), 38.0f, simd::make_float3(-0.45f, 0.48f, 0.75f), 5.2f, 0.38f, 1.24f, 0.0f);
        auto px_rr = capture_shot(simd::make_float3(-0.56f, 0.31f, -0.78f), simd::make_float3(0.0f, 0.235f, -0.04f), 38.0f, simd::make_float3(-0.60f, 0.48f, -0.45f), 5.2f, 0.38f, 1.24f, 0.0f);
        compose_strip_png(outDir + "/v35_rooster_front_rear.png", kShotW, kShotH, { px_fr, px_rr }, { "FRONT 360", "REAR 360" }, kShotW, kShotH);
        auto px_sss = capture_shot(simd::make_float3(-0.92f, 0.25f, 0.03f), simd::make_float3(0.0f, 0.225f, -0.02f), 34.0f, sunBack, 6.2f, 0.24f, 1.32f, 0.0f);
        save_rgba_png(outDir + "/v35_backlit_sss.png", px_sss.data(), kShotW, kShotH);
        auto px_w0 = capture_shot(simd::make_float3(-1.12f, 0.27f, 0.02f), simd::make_float3(0.0f, 0.245f, -0.01f), 38.0f, sunGold, 5.2f, 0.36f, 1.24f, 0.0f, 0.0f, 0.05f);
        auto px_w1 = capture_shot(simd::make_float3(-1.12f, 0.27f, 0.02f), simd::make_float3(0.0f, 0.245f, -0.01f), 38.0f, sunGold, 5.2f, 0.36f, 1.24f, 0.0f, 0.6f, 0.85f);
        auto px_w2 = capture_shot(simd::make_float3(-1.12f, 0.27f, 0.02f), simd::make_float3(0.0f, 0.245f, -0.01f), 38.0f, sunGold, 5.2f, 0.36f, 1.24f, 0.0f, 1.2f, 1.35f);
        compose_strip_png(outDir + "/v35_wind_motion_compare.png", kShotW, kShotH, { px_w0, px_w1, px_w2 }, { "0.0S CALM", "0.6S BREEZE", "1.2S GUST" }, kShotW, kShotH);
    }

    // 3. Benchmark 60 frames @ 100% 1080p (1920x1080, 4x MSAA, LOD 0)
    id<MTLTexture> bMsaaC, bMsaaD, bResC;
    make_targets(kBenchW, kBenchH, bMsaaC, bMsaaD, bResC);
    simd::float3 bEye = (species == 2u) ? simd::make_float3(-0.32f, 0.095f, 0.17f) : ((species == 1u) ? simd::make_float3(0.94f, 0.21f, 0.06f) : simd::make_float3(-0.94f, 0.25f, 0.01f));
    simd::float3 bTgt = (species == 2u) ? simd::make_float3(0.0f, 0.062f, 0.005f) : ((species == 1u) ? simd::make_float3(0.0f, 0.195f, -0.01f) : simd::make_float3(0.0f, 0.225f, -0.02f));
    GroomFrameUniforms ub = make_groom_uniforms(bEye, bTgt, 35.0f, kBenchW, kBenchH, sunGold, 5.2f, 0.38f, 1.24f, 0.0f, 0.0f, n0, n1, 0.16f, species);
    for (int w = 0; w < 10; ++w) { run_skin_sim(ub); run_shadow(ub); run_undercoat(ub, bMsaaC, bMsaaD); run_groom_draw(ub, bMsaaC, bMsaaD, bResC); }
    std::vector<double> t_sim, t_shd, t_und, t_grm, t_tot;
    for (int f = 0; f < 60; ++f) {
        ub.camera_fwd_time.w = (float)f * 0.0167f;
        double ms_sim = run_skin_sim(ub), ms_shd = run_shadow(ub);
        double ms_und = run_undercoat(ub, bMsaaC, bMsaaD), ms_grm = run_groom_draw(ub, bMsaaC, bMsaaD, bResC);
        t_sim.push_back(ms_sim); t_shd.push_back(ms_shd); t_und.push_back(ms_und); t_grm.push_back(ms_grm);
        t_tot.push_back(ms_sim + ms_shd + ms_und + ms_grm);
    }
    auto* ga = (DrawIndirectArgs*)argsBuf.contents;
    if (!metricsPath.empty()) {
        std::ofstream mf(metricsPath);
        mf << std::fixed << std::setprecision(4)
           << "{\n  \"gpu\": \"" << json_escape(dev.name.UTF8String) << "\",\n  \"resolution\": \"1920x1080\",\n  \"msaa\": 4,\n"
           << "  \"atlas_bake_ms\": " << atlas_bake_ms << ",\n  \"lod0_anchors\": " << n0 << ",\n"
           << "  \"lod0_visible_instances\": " << ga[0].instanceCount << ",\n  \"lod1_anchors\": " << n1 << ",\n"
           << "  \"skin_sim_ms\": " << percentile(t_sim, 0.50) << ",\n  \"shadow_ms\": " << percentile(t_shd, 0.50) << ",\n"
           << "  \"undercoat_ms\": " << percentile(t_und, 0.50) << ",\n  \"groom_draw_ms\": " << percentile(t_grm, 0.50) << ",\n"
           << "  \"total_ms\": " << percentile(t_tot, 0.50) << ",\n  \"total_p95_ms\": " << percentile(t_tot, 0.95) << "\n}\n";
    }
}
return 0;
}
