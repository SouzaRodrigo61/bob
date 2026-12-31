// Plumb GPU Groom — Metal M4 Pro Host (4x MSAA + Alpha-to-Coverage + 2048px PCF + AgX)
// Compiles once into ~/.cache/bob-groom/groom_host. Renders 8x 1280x960 shots & 1080p bench.
// License: MIT / Apache-2.0.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "groom_host_io.hpp"
#include <filesystem>

namespace fs = std::filesystem;

int main(int argc, const char** argv) {
@autoreleasepool {
    std::string atlasLibPath, groomLibPath, glbPath, anchorsPath, refPath, outDir, metricsPath;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        if (a == "--atlas-lib") atlasLibPath = argv[i+1];
        else if (a == "--groom-lib") groomLibPath = argv[i+1];
        else if (a == "--glb") glbPath = argv[i+1];
        else if (a == "--anchors") anchorsPath = argv[i+1];
        else if (a == "--ref") refPath = argv[i+1];
        else if (a == "--out") outDir = argv[i+1];
        else if (a == "--metrics") metricsPath = argv[i+1];
    }
    if (atlasLibPath.empty() || groomLibPath.empty() || glbPath.empty() || anchorsPath.empty() || outDir.empty()) return 2;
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
        d.rasterSampleCount = samples;
        d.alphaToCoverageEnabled = a2c;
        if (hasCol) d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
        if (!p) { std::cerr << "Render PSO fail " << vs.UTF8String << "\n"; std::exit(1); }
        return p;
    };

    id<MTLComputePipelineState> psoAtlas = mkC(atlasLib, @"cs_bake_feather_atlas");
    id<MTLComputePipelineState> psoClear = mkC(groomLib, @"cs_groom_clear_indirect");
    id<MTLComputePipelineState> psoSim   = mkC(groomLib, @"cs_groom_skin_sim");
    id<MTLRenderPipelineState> psoGroomShd = mkR(@"vs_groom_shadow", nil, false, 1, false);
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
    if (!load_rooster_glb(dev, glbPath, rooster)) { std::cerr << "GLB load failed\n"; return 3; }
    std::vector<RootAnchor> anchors; uint32_t n0 = 0, n1 = 0;
    if (!load_anchors_bin(anchorsPath, anchors, n0, n1)) { std::cerr << "Anchors load failed\n"; return 4; }

    id<MTLBuffer> vBuf = [dev newBufferWithBytes:rooster.verts.data() length:rooster.verts.size()*sizeof(MeshVert) options:MTLResourceStorageModeShared];
    id<MTLBuffer> iBuf = [dev newBufferWithBytes:rooster.indices.data() length:rooster.indices.size()*sizeof(uint32_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> aBuf = [dev newBufferWithBytes:anchors.data() length:anchors.size()*sizeof(RootAnchor) options:MTLResourceStorageModeShared];
    id<MTLBuffer> instBuf = [dev newBufferWithLength:(size_t)kMaxFeathers * 80 options:MTLResourceStorageModePrivate];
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

    // 1. Bake 1024x1024 6-Feather Atlas on GPU + generate mipmaps for all textures
    double atlas_bake_ms = 0.0;
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        AtlasBakeParams ap = { kAtlasSize, 401u, 0u, 0u };
        [ce setComputePipelineState:psoAtlas];
        [ce setBytes:&ap length:sizeof(ap) atIndex:0];
        [ce setTexture:atlasAlb atIndex:0]; [ce setTexture:atlasNrm atIndex:1];
        [ce dispatchThreads:MTLSizeMake(kAtlasSize, kAtlasSize, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [ce endEncoding];
        id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
        [be generateMipmapsForTexture:atlasAlb]; [be generateMipmapsForTexture:atlasNrm];
        for (int m = 0; m < 3; ++m) {
            if (rooster.alb[m]) [be generateMipmapsForTexture:rooster.alb[m]];
            if (rooster.nrm[m]) [be generateMipmapsForTexture:rooster.nrm[m]];
            if (rooster.orm[m]) [be generateMipmapsForTexture:rooster.orm[m]];
        }
        [be endEncoding]; [cb commit]; [cb waitUntilCompleted];
        atlas_bake_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }

    // Export groom_feather_atlas_debug.png (1280x960: Albedo over checker | Alpha cutout mask)
    {
        std::vector<uint8_t> raw((size_t)kAtlasSize * kAtlasSize * 4);
        [atlasAlb getBytes:raw.data() bytesPerRow:kAtlasSize * 4 fromRegion:MTLRegionMake2D(0, 0, kAtlasSize, kAtlasSize) mipmapLevel:0];
        std::vector<uint8_t> p_alb((size_t)kAtlasSize * kAtlasSize * 4), p_alp((size_t)kAtlasSize * kAtlasSize * 4);
        for (uint32_t y = 0; y < kAtlasSize; ++y) {
            for (uint32_t x = 0; x < kAtlasSize; ++x) {
                size_t i = ((size_t)y * kAtlasSize + x) * 4;
                float a = raw[i+3] / 255.0f;
                uint8_t chk = (((x >> 4) ^ (y >> 4)) & 1) ? 38 : 26;
                p_alb[i+0] = (uint8_t)(raw[i+0] * a + chk * (1.0f - a));
                p_alb[i+1] = (uint8_t)(raw[i+1] * a + chk * (1.0f - a));
                p_alb[i+2] = (uint8_t)(raw[i+2] * a + chk * (1.0f - a));
                p_alb[i+3] = 255;
                p_alp[i+0] = p_alp[i+1] = p_alp[i+2] = raw[i+3]; p_alp[i+3] = 255;
            }
        }
        compose_fit_strip_png(outDir + "/groom_feather_atlas_debug.png", kShotW, kShotH,
                              { p_alb, p_alp }, { "6-FEATHER ATLAS ALBEDO", "REAL BARB ALPHA CUTOUT" }, kAtlasSize, kAtlasSize);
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
        [ce setBuffer:aBuf offset:0 atIndex:4]; [ce setBuffer:instBuf offset:0 atIndex:5];
        [ce setBuffer:argsBuf offset:0 atIndex:6];
        uint32_t nmax = std::max(n0, n1);
        [ce dispatchThreads:MTLSizeMake(nmax, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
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
        [re setVertexBytes:&u length:sizeof(u) atIndex:15];
        [re setVertexBuffer:vBuf offset:0 atIndex:16]; [re setVertexBuffer:iBuf offset:0 atIndex:17];
        for (int p = 0; p < 3; ++p) {
            uint32_t off = rooster.prim_idx_offset[p];
            [re setVertexBytes:&off length:sizeof(off) atIndex:14];
            [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:rooster.prim_idx_count[p]];
        }
        // Macro base-mesh shadow only (eliminates hard cardboard zebra stripes from card-on-card self-shadowing!)
        (void)psoGroomShd;
        [re endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    auto run_undercoat = [&](const GroomFrameUniforms& u, id<MTLTexture> msaaCol, id<MTLTexture> msaaDep) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = msaaCol; rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore; rp.colorAttachments[0].clearColor = MTLClearColorMake(0.2, 0.25, 0.3, 1.0);
        rp.depthAttachment.texture = msaaDep; rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.storeAction = MTLStoreActionStore; rp.depthAttachment.clearDepth = 1.0;
        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
        [re setCullMode:MTLCullModeNone];
        // Sky first (depth write off)
        [re setRenderPipelineState:psoSky]; [re setDepthStencilState:dsOff];
        [re setFragmentBytes:&u length:sizeof(u) atIndex:24];
        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        // Ground shadow catcher
        [re setRenderPipelineState:psoGround]; [re setDepthStencilState:dsOn];
        [re setVertexBytes:&u length:sizeof(u) atIndex:25]; [re setFragmentBytes:&u length:sizeof(u) atIndex:26];
        [re setFragmentTexture:shdTex atIndex:7]; [re setFragmentSamplerState:shdSamp atIndex:4];
        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
        // Rooster base mesh undercoat / LOD 2
        [re setRenderPipelineState:psoUnder];
        [re setVertexBytes:&u length:sizeof(u) atIndex:19];
        [re setVertexBuffer:vBuf offset:0 atIndex:20]; [re setVertexBuffer:iBuf offset:0 atIndex:21];
        [re setFragmentBytes:&u length:sizeof(u) atIndex:23];
        [re setFragmentTexture:shdTex atIndex:6]; [re setFragmentSamplerState:linSamp atIndex:2]; [re setFragmentSamplerState:shdSamp atIndex:3];
        for (uint32_t p = 0; p < 3; ++p) {
            uint32_t off = rooster.prim_idx_offset[p];
            [re setVertexBytes:&off length:sizeof(off) atIndex:18];
            [re setFragmentBytes:&p length:sizeof(p) atIndex:22];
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
        [re setVertexBytes:&u length:sizeof(u) atIndex:11]; [re setVertexBuffer:instBuf offset:0 atIndex:12];
        [re setFragmentBytes:&u length:sizeof(u) atIndex:13];
        [re setFragmentTexture:atlasAlb atIndex:0]; [re setFragmentTexture:atlasNrm atIndex:1]; [re setFragmentTexture:shdTex atIndex:2];
        [re setFragmentSamplerState:linSamp atIndex:0]; [re setFragmentSamplerState:shdSamp atIndex:1];
        for (uint32_t lod = 0; lod < 2; ++lod) {
            [re setVertexBytes:&lod length:sizeof(lod) atIndex:10];
            [re drawPrimitives:MTLPrimitiveTypeTriangleStrip indirectBuffer:argsBuf indirectBufferOffset:lod * sizeof(DrawIndirectArgs)];
        }
        [re endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    // 2. Render all 1280x960 showcase shots
    id<MTLTexture> sMsaaC, sMsaaD, sResC;
    make_targets(kShotW, kShotH, sMsaaC, sMsaaD, sResC);
    auto capture_shot = [&](simd::float3 eye, simd::float3 tgt, float fov, simd::float3 sun,
                            float sun_i, float amb_i, float exp_v, float force_lod,
                            float wind_t = 0.85f, float wind_str = 0.18f) -> std::vector<uint8_t> {
        GroomFrameUniforms u = make_groom_uniforms(eye, tgt, fov, kShotW, kShotH, sun, sun_i, amb_i, exp_v, wind_t, force_lod, n0, n1, wind_str);
        run_skin_sim(u); run_shadow(u); run_undercoat(u, sMsaaC, sMsaaD); run_groom_draw(u, sMsaaC, sMsaaD, sResC);
        std::vector<uint8_t> px((size_t)kShotW * kShotH * 4);
        [sResC getBytes:px.data() bytesPerRow:kShotW * 4 fromRegion:MTLRegionMake2D(0, 0, kShotW, kShotH) mipmapLevel:0];
        for (size_t i = 3; i < px.size(); i += 4) px[i] = 255;
        return px;
    };

    simd::float3 sunMain = simd::make_float3(-0.62f, 0.56f, 0.54f);
    simd::float3 sunBack = simd::make_float3( 0.78f, 0.34f, -0.52f);

    // 1) Side profile in warm sunlight (LOD 0: 12k conformal 3D feathers, facing right like reference photo)
    auto px_side = capture_shot(simd::make_float3(-0.96f, 0.29f, 0.02f), simd::make_float3(0.0f, 0.255f, -0.02f), 34.0f, sunMain, 4.6f, 0.34f, 1.18f, 0.0f);
    save_rgba_png(outDir + "/groom_rooster_side.png", px_side.data(), kShotW, kShotH);

    // 2) Front 3/4 view (full comb to legs framed cleanly)
    auto px_front = capture_shot(simd::make_float3(-0.42f, 0.31f, 0.74f), simd::make_float3(0.0f, 0.275f, 0.02f), 38.0f, simd::make_float3(-0.48f, 0.54f, 0.68f), 4.6f, 0.36f, 1.20f, 0.0f);
    save_rgba_png(outDir + "/groom_rooster_front_34.png", px_front.data(), kShotW, kShotH);

    // 3) Rear 3/4 view (proving smooth conformal saddle->tail drape, zero green spikes!)
    auto px_rear = capture_shot(simd::make_float3(-0.68f, 0.34f, -0.68f), simd::make_float3(0.0f, 0.27f, -0.04f), 36.0f, simd::make_float3(-0.60f, 0.55f, -0.45f), 4.6f, 0.36f, 1.20f, 0.0f);
    save_rgba_png(outDir + "/groom_rooster_rear_34.png", px_rear.data(), kShotW, kShotH);

    // 4) Macro head + neck hackles (smooth organic cheek transition, silky hackles, 0 feathers on comb/beak/eye)
    auto px_head = capture_shot(simd::make_float3(-0.34f, 0.415f, 0.16f), simd::make_float3(0.0f, 0.39f, 0.095f), 32.0f, sunMain, 4.6f, 0.36f, 1.18f, 0.0f);
    save_rgba_png(outDir + "/groom_rooster_macro_head_neck.png", px_head.data(), kShotW, kShotH);

    // 5) Macro wing + back + saddle (conformal layered wing + petrol-blue wing bar, 0 zebra stripes, 0 spikes!)
    auto px_wing = capture_shot(simd::make_float3(-0.40f, 0.33f, -0.06f), simd::make_float3(0.0f, 0.275f, -0.04f), 32.0f, sunMain, 4.6f, 0.36f, 1.20f, 0.0f);
    save_rgba_png(outDir + "/groom_rooster_macro_wing_back.png", px_wing.data(), kShotW, kShotH);

    // 6) Backlit SSS silhouette rim shot
    auto px_sss = capture_shot(simd::make_float3(-0.92f, 0.29f, 0.04f), simd::make_float3(0.0f, 0.255f, -0.02f), 34.0f, sunBack, 5.8f, 0.22f, 1.28f, 0.0f);
    save_rgba_png(outDir + "/groom_rooster_backlit_sss.png", px_sss.data(), kShotW, kShotH);

    // 7) LOD 0 vs LOD 1 vs LOD 2 comparison
    auto px_lod0_w = capture_shot(simd::make_float3(-1.48f, 0.28f, -0.02f), simd::make_float3(0.0f, 0.255f, -0.03f), 44.0f, sunMain, 4.6f, 0.34f, 1.18f, 0.0f);
    auto px_lod1_w = capture_shot(simd::make_float3(-1.48f, 0.28f, -0.02f), simd::make_float3(0.0f, 0.255f, -0.03f), 44.0f, sunMain, 4.6f, 0.34f, 1.18f, 1.0f);
    auto px_lod2_w = capture_shot(simd::make_float3(-1.48f, 0.28f, -0.02f), simd::make_float3(0.0f, 0.255f, -0.03f), 44.0f, sunMain, 4.6f, 0.34f, 1.18f, 2.0f);
    compose_strip_png(outDir + "/groom_lod_0_1_2_compare.png", kShotW, kShotH,
                      { px_lod0_w, px_lod1_w, px_lod2_w },
                      { "LOD0 12K FEATHERS", "LOD1 3K CLUSTERS", "LOD2 2K ATLAS ONLY" }, kShotW, kShotH);

    // 8) Real Photo vs Plumb GPU Groom LOD 0
    if (!refPath.empty()) {
        auto px_ref = load_image_resized(refPath, kShotW / 2, kShotH);
        auto px_side_cmp = capture_shot(simd::make_float3(-1.08f, 0.28f, 0.02f), simd::make_float3(0.0f, 0.255f, -0.025f), 38.0f, sunMain, 4.6f, 0.34f, 1.18f, 0.0f);
        uint32_t hw = kShotW / 2, x0 = (kShotW - hw) / 2;
        std::vector<uint8_t> px_groom_crop((size_t)hw * kShotH * 4);
        for (uint32_t y = 0; y < kShotH; ++y)
            std::memcpy(&px_groom_crop[(size_t)y * hw * 4], &px_side_cmp[((size_t)y * kShotW + x0) * 4], (size_t)hw * 4);
        compose_strip_png(outDir + "/groom_vs_ref_side.png", kShotW, kShotH,
                          { px_ref, px_groom_crop }, { "REAL PHOTO REF", "PLUMB GPU GROOM V2" }, hw, kShotH);
    }

    // 9) Fluid Dynamic GPU Wind Motion Compare (3 frames: calm -> breeze -> gust showing fluid hackle/saddle flow)
    auto px_w0 = capture_shot(simd::make_float3(-1.12f, 0.30f, 0.02f), simd::make_float3(0.0f, 0.28f, -0.01f), 38.0f, sunMain, 4.6f, 0.34f, 1.18f, 0.0f, 0.0f, 0.05f);
    auto px_w1 = capture_shot(simd::make_float3(-1.12f, 0.30f, 0.02f), simd::make_float3(0.0f, 0.28f, -0.01f), 38.0f, sunMain, 4.6f, 0.34f, 1.18f, 0.0f, 0.6f, 0.85f);
    auto px_w2 = capture_shot(simd::make_float3(-1.12f, 0.30f, 0.02f), simd::make_float3(0.0f, 0.28f, -0.01f), 38.0f, sunMain, 4.6f, 0.34f, 1.18f, 0.0f, 1.2f, 1.35f);
    compose_strip_png(outDir + "/groom_wind_motion_compare.png", kShotW, kShotH,
                      { px_w0, px_w1, px_w2 }, { "T:0.0S CALM", "T:0.6S BREEZE", "T:1.2S GUST" }, kShotW, kShotH);

    // 3. Benchmark 60 frames @ 100% 1080p (1920x1080, 4x MSAA, LOD 0)
    id<MTLTexture> bMsaaC, bMsaaD, bResC;
    make_targets(kBenchW, kBenchH, bMsaaC, bMsaaD, bResC);
    GroomFrameUniforms ub = make_groom_uniforms(simd::make_float3(-0.96f, 0.29f, 0.02f), simd::make_float3(0.0f, 0.255f, -0.02f),
                                                34.0f, kBenchW, kBenchH, sunMain, 4.6f, 0.34f, 1.18f, 0.0f, 0.0f, n0, n1);
    for (int w = 0; w < 10; ++w) { run_skin_sim(ub); run_shadow(ub); run_undercoat(ub, bMsaaC, bMsaaD); run_groom_draw(ub, bMsaaC, bMsaaD, bResC); }
    std::vector<double> t_sim, t_shd, t_und, t_grm, t_tot;
    for (int f = 0; f < 60; ++f) {
        ub.camera_fwd_time.w = (float)f * 0.0167f;
        double ms_sim = run_skin_sim(ub);
        double ms_shd = run_shadow(ub);
        double ms_und = run_undercoat(ub, bMsaaC, bMsaaD);
        double ms_grm = run_groom_draw(ub, bMsaaC, bMsaaD, bResC);
        t_sim.push_back(ms_sim); t_shd.push_back(ms_shd); t_und.push_back(ms_und); t_grm.push_back(ms_grm);
        t_tot.push_back(ms_sim + ms_shd + ms_und + ms_grm);
    }
    auto* ga = (DrawIndirectArgs*)argsBuf.contents;
    uint32_t vis_lod0 = ga[0].instanceCount;

    if (!metricsPath.empty()) {
        std::ofstream mf(metricsPath);
        mf << std::fixed << std::setprecision(4)
           << "{\n"
           << "  \"gpu\": \"" << dev.name.UTF8String << "\",\n"
           << "  \"resolution\": \"1920x1080\",\n"
           << "  \"msaa\": 4,\n"
           << "  \"atlas_bake_ms\": " << atlas_bake_ms << ",\n"
           << "  \"lod0_anchors\": " << n0 << ",\n"
           << "  \"lod0_visible_instances\": " << vis_lod0 << ",\n"
           << "  \"lod1_anchors\": " << n1 << ",\n"
           << "  \"skin_sim_ms\": " << percentile(t_sim, 0.50) << ",\n"
           << "  \"shadow_ms\": " << percentile(t_shd, 0.50) << ",\n"
           << "  \"undercoat_ms\": " << percentile(t_und, 0.50) << ",\n"
           << "  \"groom_draw_ms\": " << percentile(t_grm, 0.50) << ",\n"
           << "  \"total_ms\": " << percentile(t_tot, 0.50) << ",\n"
           << "  \"total_p95_ms\": " << percentile(t_tot, 0.95) << "\n"
           << "}\n";
    }
}
return 0;
}
