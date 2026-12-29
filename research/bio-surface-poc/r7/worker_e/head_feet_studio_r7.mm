// ============================================================================
// AETHERA BIO-SURFACE R7 — Worker E (Gate G4):
// Photographic Neutral Studio Metal Renderer (1920x1080, 4x MSAA + 2048 PCF + AgX)
// Bakes 2048x2048x11-mip Skin/Extremities Atlas + Worker B's 2048x2048 Feather Atlas
// at startup on GPU, then renders:
//   1. r7_g4_head_eye_macro.png     (extreme macro of head, corneal eye, beak, comb/wattle)
//   2. r7_g4_feet_scales_macro.png  (extreme macro of tarsus scutella, reticulate scales, spur, toes, claws)
//   3. r7_g4_head_feet_vs_r6.png    (side-by-side comparison: R6 g2_cap_10_feet_comb_beak vs R7 G4)
// License: MIT
// ============================================================================

#include "studio_helpers_r7.h"

namespace {

std::vector<uint8_t> renderShot(
    const StudioCtx& ctx, const RenderTarget& rt,
    Vec3 camEye, Vec3 camTarget, float fovDeg,
    Vec3 keyDir, float keyInt, Vec3 fillDir, float fillInt, Vec3 rimDir, float rimInt,
    Vec3 shadowCenter, float shadowHalfExt,
    MTLClearColor bgColor
) {
    float aspect = float(rt.width) / float(rt.height);
    Mat4 view = Mat4::lookAt(camEye, camTarget, {0, 0, 1});
    Mat4 proj = Mat4::perspective(fovDeg, aspect, 0.005f, 4.0f);

    Vec3 kDir = aethera::r7::detail::normalize(keyDir, {-0.6f, -0.5f, 0.6f});
    Vec3 lightEye = shadowCenter + kDir * 0.85f;
    Mat4 lightView = Mat4::lookAt(lightEye, shadowCenter, {0, 0, 1});
    Mat4 lightProj = Mat4::ortho(-shadowHalfExt, shadowHalfExt, -shadowHalfExt, shadowHalfExt, 0.1f, 2.0f);

    FrameUniformsR7E u{};
    u.viewProj      = Mat4::mul(proj, view);
    u.lightViewProj = Mat4::mul(lightProj, lightView);
    u.camPos_mode   = {camEye, 0.0f};
    u.keyDir_int    = {kDir, keyInt};
    u.fillDir_int   = {aethera::r7::detail::normalize(fillDir, {0.6f, -0.3f, 0.5f}), fillInt};
    u.rimDir_int    = {aethera::r7::detail::normalize(rimDir, {0.2f, 0.8f, 0.5f}), rimInt};
    u.studioParams  = {0.62f, 1.18f, 0.00085f, 0.0f};

    id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];

    // Pass 1: 2048x2048 Directional Shadow Map
    {
        MTLRenderPassDescriptor* sp = [MTLRenderPassDescriptor renderPassDescriptor];
        sp.depthAttachment.texture = ctx.shadowMap;
        sp.depthAttachment.loadAction = MTLLoadActionClear;
        sp.depthAttachment.storeAction = MTLStoreActionStore;
        sp.depthAttachment.clearDepth = 1.0;

        id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:sp];
        [enc setRenderPipelineState:ctx.psoShadow];
        [enc setDepthStencilState:ctx.depthWrite];
        [enc setCullMode:MTLCullModeNone];
        [enc setVertexBytes:&u length:sizeof(u) atIndex:0];
        [enc setVertexBuffer:ctx.opaqueVB offset:0 atIndex:1];
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                        indexCount:ctx.opaqueIndexCount
                         indexType:MTLIndexTypeUInt32
                       indexBuffer:ctx.opaqueIB
                 indexBufferOffset:0];
        [enc endEncoding];
    }

    // Pass 2: Main 4x MSAA Opaque + Alpha-Cutout Feathers + Transparent Cornea Pass
    {
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = rt.msaaColor;
        rp.colorAttachments[0].resolveTexture = rt.resolveColor;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
        rp.colorAttachments[0].clearColor = bgColor;
        rp.depthAttachment.texture = rt.msaaDepth;
        rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.storeAction = MTLStoreActionDontCare;
        rp.depthAttachment.clearDepth = 1.0;

        id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rp];

        // 2a. Opaque + Micro-Feathers
        [enc setRenderPipelineState:ctx.psoOpaque];
        [enc setDepthStencilState:ctx.depthWrite];
        [enc setCullMode:MTLCullModeNone];
        bindCommonResources(enc, ctx, ctx.opaqueVB, u);
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                        indexCount:ctx.opaqueIndexCount
                         indexType:MTLIndexTypeUInt32
                       indexBuffer:ctx.opaqueIB
                 indexBufferOffset:0];

        // 2b. Transparent Outer Convex Cornea Dome (IOR 1.376, rough 0.03)
        [enc setRenderPipelineState:ctx.psoCornea];
        [enc setDepthStencilState:ctx.depthReadOnly];
        [enc setCullMode:MTLCullModeNone];
        bindCommonResources(enc, ctx, ctx.corneaVB, u);
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                        indexCount:ctx.corneaIndexCount
                         indexType:MTLIndexTypeUInt32
                       indexBuffer:ctx.corneaIB
                 indexBufferOffset:0];

        [enc endEncoding];
    }

    // Synchronize resolve color to CPU
    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
    [blit synchronizeResource:rt.resolveColor];
    [blit endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];

    std::vector<uint8_t> px(size_t(rt.width) * rt.height * 4);
    [rt.resolveColor getBytes:px.data() bytesPerRow:rt.width * 4
                   fromRegion:MTLRegionMake2D(0, 0, rt.width, rt.height) mipmapLevel:0];
    return px;
}
} // namespace


int main(int argc, char** argv) {
    @autoreleasepool {
        std::string skinBakeLibPath, skinRenderLibPath, featherBakeLibPath, r6RefPath, outDir;
        for (int i = 1; i + 1 < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--skin-bake-metallib")         skinBakeLibPath = argv[++i];
            else if (arg == "--skin-render-metallib")  skinRenderLibPath = argv[++i];
            else if (arg == "--feather-bake-metallib") featherBakeLibPath = argv[++i];
            else if (arg == "--r6-ref")                r6RefPath = argv[++i];
            else if (arg == "--out-dir")               outDir = argv[++i];
        }

        StudioCtx ctx;
        ctx.device = MTLCreateSystemDefaultDevice();
        ctx.queue  = [ctx.device newCommandQueue];
        if (!ctx.device || !ctx.queue) {
            std::cerr << "ERROR: Metal device unavailable\n";
            return 1;
        }

        auto loadLib = [&](const std::string& path) -> id<MTLLibrary> {
            NSError* err = nil;
            NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
            id<MTLLibrary> lib = [ctx.device newLibraryWithURL:url error:&err];
            if (!lib) std::cerr << "ERROR loading metallib " << path << ": " << err.localizedDescription.UTF8String << "\n";
            return lib;
        };

        id<MTLLibrary> skinBakeLib    = loadLib(skinBakeLibPath);
        id<MTLLibrary> skinRenderLib  = loadLib(skinRenderLibPath);
        id<MTLLibrary> featherBakeLib = loadLib(featherBakeLibPath);
        if (!skinBakeLib || !skinRenderLib || !featherBakeLib) return 1;

        // 1. Startup GPU-Bake BOTH 2048x2048x11-mip Atlases (Skin/Extremities + Worker B Feathers!)
        ctx.skinAlb      = makeAtlas2048Mip11(ctx.device);
        ctx.skinNormH    = makeAtlas2048Mip11(ctx.device);
        ctx.skinRMA      = makeAtlas2048Mip11(ctx.device);
        ctx.featherAlb   = makeAtlas2048Mip11(ctx.device);
        ctx.featherNormH = makeAtlas2048Mip11(ctx.device);
        ctx.featherRMA   = makeAtlas2048Mip11(ctx.device);
        ctx.featherMeta  = makeAtlas2048Mip11(ctx.device);

        {
            NSError* err = nil;
            id<MTLComputePipelineState> cpsSkin = [ctx.device newComputePipelineStateWithFunction:[skinBakeLib newFunctionWithName:@"cs_bake_skin_atlas_r7"] error:&err];
            id<MTLComputePipelineState> cpsFeath = [ctx.device newComputePipelineStateWithFunction:[featherBakeLib newFunctionWithName:@"cs_bake_feather_atlas_r7"] error:&err];
            if (!cpsSkin || !cpsFeath) {
                std::cerr << "ERROR creating compute pipelines\n";
                return 1;
            }

            auto t0 = std::chrono::high_resolution_clock::now();
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> cenc = [cmd computeCommandEncoder];

            // Bake Skin/Extremities 2048x2048 Atlas
            [cenc setComputePipelineState:cpsSkin];
            [cenc setTexture:ctx.skinAlb atIndex:0];
            [cenc setTexture:ctx.skinNormH atIndex:1];
            [cenc setTexture:ctx.skinRMA atIndex:2];
            [cenc dispatchThreadgroups:MTLSizeMake(2048 / 8, 2048 / 8, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];

            // Bake Feather 2048x2048 Atlas (Worker B)
            [cenc setComputePipelineState:cpsFeath];
            [cenc setTexture:ctx.featherAlb atIndex:0];
            [cenc setTexture:ctx.featherNormH atIndex:1];
            [cenc setTexture:ctx.featherRMA atIndex:2];
            [cenc setTexture:ctx.featherMeta atIndex:3];
            [cenc dispatchThreadgroups:MTLSizeMake(2048 / 8, 2048 / 8, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [cenc endEncoding];

            id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
            [blit generateMipmapsForTexture:ctx.skinAlb];
            [blit generateMipmapsForTexture:ctx.skinNormH];
            [blit generateMipmapsForTexture:ctx.skinRMA];
            [blit generateMipmapsForTexture:ctx.featherAlb];
            [blit generateMipmapsForTexture:ctx.featherNormH];
            [blit generateMipmapsForTexture:ctx.featherRMA];
            [blit generateMipmapsForTexture:ctx.featherMeta];
            [blit endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
            std::cout << "[R7 Worker E] Baked 2x 2048x2048x11-mip GPU atlases (skin + feathers) in "
                      << std::fixed << std::setprecision(2) << ms << " ms\n";
        }

        // 2. Shadow Map 2048x2048
        {
            MTLTextureDescriptor* sd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                          width:2048 height:2048 mipmapped:NO];
            sd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            sd.storageMode = MTLStorageModePrivate;
            ctx.shadowMap = [ctx.device newTextureWithDescriptor:sd];
        }

        // 3. Pipelines (Shadow, Opaque PBR+SSS, Transparent Cornea)
        {
            NSError* err = nil;
            MTLRenderPipelineDescriptor* spd = [MTLRenderPipelineDescriptor new];
            spd.vertexFunction = [skinRenderLib newFunctionWithName:@"vs_shadow_r7"];
            spd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            ctx.psoShadow = [ctx.device newRenderPipelineStateWithDescriptor:spd error:&err];

            MTLRenderPipelineDescriptor* opd = [MTLRenderPipelineDescriptor new];
            opd.vertexFunction = [skinRenderLib newFunctionWithName:@"vs_extremities_r7"];
            opd.fragmentFunction = [skinRenderLib newFunctionWithName:@"fs_extremities_r7"];
            opd.rasterSampleCount = 4;
            opd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            opd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            ctx.psoOpaque = [ctx.device newRenderPipelineStateWithDescriptor:opd error:&err];

            MTLRenderPipelineDescriptor* cpd = [MTLRenderPipelineDescriptor new];
            cpd.vertexFunction = [skinRenderLib newFunctionWithName:@"vs_cornea_r7"];
            cpd.fragmentFunction = [skinRenderLib newFunctionWithName:@"fs_cornea_r7"];
            cpd.rasterSampleCount = 4;
            cpd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            cpd.colorAttachments[0].blendingEnabled = YES;
            cpd.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
            cpd.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            cpd.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
            cpd.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            cpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            ctx.psoCornea = [ctx.device newRenderPipelineStateWithDescriptor:cpd error:&err];

            if (!ctx.psoShadow || !ctx.psoOpaque || !ctx.psoCornea) {
                std::cerr << "ERROR creating render pipelines: " << (err ? err.localizedDescription.UTF8String : "unknown") << "\n";
                return 1;
            }
        }

        // Depth states & Samplers
        {
            MTLDepthStencilDescriptor* dw = [MTLDepthStencilDescriptor new];
            dw.depthCompareFunction = MTLCompareFunctionLessEqual;
            dw.depthWriteEnabled = YES;
            ctx.depthWrite = [ctx.device newDepthStencilStateWithDescriptor:dw];

            MTLDepthStencilDescriptor* dr = [MTLDepthStencilDescriptor new];
            dr.depthCompareFunction = MTLCompareFunctionLessEqual;
            dr.depthWriteEnabled = NO;
            ctx.depthReadOnly = [ctx.device newDepthStencilStateWithDescriptor:dr];

            MTLSamplerDescriptor* as = [MTLSamplerDescriptor new];
            as.minFilter = MTLSamplerMinMagFilterLinear;
            as.magFilter = MTLSamplerMinMagFilterLinear;
            as.mipFilter = MTLSamplerMipFilterLinear;
            as.maxAnisotropy = 16;
            as.sAddressMode = MTLSamplerAddressModeClampToEdge;
            as.tAddressMode = MTLSamplerAddressModeClampToEdge;
            ctx.anisoSampler = [ctx.device newSamplerStateWithDescriptor:as];

            MTLSamplerDescriptor* ss = [MTLSamplerDescriptor new];
            ss.minFilter = MTLSamplerMinMagFilterNearest;
            ss.magFilter = MTLSamplerMinMagFilterNearest;
            ss.sAddressMode = MTLSamplerAddressModeClampToEdge;
            ss.tAddressMode = MTLSamplerAddressModeClampToEdge;
            ctx.shadowSampler = [ctx.device newSamplerStateWithDescriptor:ss];
        }

        // 4. Build Geometry & Upload GPU Buffers
        ExtremitySceneR7 scene = build_head_and_feet_scene_r7();
        std::cout << "[R7 Worker E] Opaque+Feather verts=" << scene.opaqueMesh.vertices.size()
                  << " tris=" << (scene.opaqueMesh.indices.size() / 3)
                  << " | Cornea verts=" << scene.corneaMesh.vertices.size()
                  << " tris=" << (scene.corneaMesh.indices.size() / 3) << "\n";

        ctx.opaqueVB = [ctx.device newBufferWithBytes:scene.opaqueMesh.vertices.data()
                                               length:scene.opaqueMesh.vertices.size() * sizeof(VertexR7)
                                              options:MTLResourceStorageModeShared];
        ctx.opaqueIB = [ctx.device newBufferWithBytes:scene.opaqueMesh.indices.data()
                                               length:scene.opaqueMesh.indices.size() * sizeof(uint32_t)
                                              options:MTLResourceStorageModeShared];
        ctx.opaqueIndexCount = static_cast<uint32_t>(scene.opaqueMesh.indices.size());

        ctx.corneaVB = [ctx.device newBufferWithBytes:scene.corneaMesh.vertices.data()
                                               length:scene.corneaMesh.vertices.size() * sizeof(VertexR7)
                                              options:MTLResourceStorageModeShared];
        ctx.corneaIB = [ctx.device newBufferWithBytes:scene.corneaMesh.indices.data()
                                               length:scene.corneaMesh.indices.size() * sizeof(uint32_t)
                                              options:MTLResourceStorageModeShared];
        ctx.corneaIndexCount = static_cast<uint32_t>(scene.corneaMesh.indices.size());

        RenderTarget rt = createRT(ctx.device, 1920, 1080);
        MTLClearColor studioBG = MTLClearColorMake(0.145, 0.152, 0.165, 1.0); // Neutral photographic studio charcoal-gray

        // Deliverable 1: r7_g4_head_eye_macro.png (Extreme macro of rooster head, corneal eye, beak, comb/wattle)
        // Camera on -X side looking slightly 3/4 toward eye/beak/comb (matching ref_rooster_adult.jpg profile!)
        auto headPx = renderShot(
            ctx, rt,
            /*camEye*/    {-0.265f, -0.195f, 0.505f},
            /*camTarget*/ {-0.004f, -0.116f, 0.492f},
            /*fovDeg*/    31.0f,
            /*keyDir*/    {-0.58f, -0.52f, 0.63f}, 3.25f,
            /*fillDir*/   { 0.65f, -0.42f, 0.50f}, 0.85f,
            /*rimDir*/    { 0.35f,  0.78f, 0.52f}, 2.45f,
            /*shadowCtr*/ { 0.00f, -0.115f, 0.485f}, 0.16f,
            studioBG
        );
        std::string headOut = outDir + "/r7_g4_head_eye_macro.png";
        saveRGBA8ToPNG(headOut, headPx.data(), 1920, 1080);
        std::cout << "[R7 Worker E] Saved " << headOut << "\n";

        // Deliverable 2: r7_g4_feet_scales_macro.png (Extreme macro of feet: anterior scutella + lateral reticulate + spur + toes + claws)
        auto feetPx = renderShot(
            ctx, rt,
            /*camEye*/    {-0.205f, -0.235f, 0.115f},
            /*camTarget*/ {-0.006f, -0.012f, 0.068f},
            /*fovDeg*/    33.0f,
            /*keyDir*/    {-0.52f, -0.58f, 0.62f}, 3.15f,
            /*fillDir*/   { 0.68f, -0.35f, 0.48f}, 0.85f,
            /*rimDir*/    { 0.25f,  0.82f, 0.50f}, 1.85f,
            /*shadowCtr*/ { 0.00f,  0.000f, 0.065f}, 0.20f,
            studioBG
        );
        std::string feetOut = outDir + "/r7_g4_feet_scales_macro.png";
        saveRGBA8ToPNG(feetOut, feetPx.data(), 1920, 1080);
        std::cout << "[R7 Worker E] Saved " << feetOut << "\n";

        // Deliverable 3: r7_g4_head_feet_vs_r6.png (Side-by-side: R6 g2_cap_10_feet_comb_beak vs R7 G4 Head + Feet)
        std::vector<uint8_t> compPx(size_t(1920) * 1080 * 4, 28);
        for (size_t i = 3; i < compPx.size(); i += 4) compPx[i] = 255;

        std::vector<uint8_t> r6Px;
        uint32_t r6W = 0, r6H = 0;
        if (!r6RefPath.empty() && loadPNGToRGBA8(r6RefPath, r6Px, r6W, r6H)) {
            // Left half (0..955): R6 baseline (g2_cap_10_feet_comb_beak.png)
            blitBilinear(r6Px, r6W, r6H, 0, 0, r6W, r6H, compPx, 1920, 1080, 0, 0, 956, 1080);
        } else {
            std::cerr << "WARNING: Could not load R6 ref image: " << r6RefPath << "\n";
        }
        // Right half (964..1920): R7 Head (top-right 956x538) + R7 Feet (bottom-right 956x538)
        // Center-crop horizontal center 1440x1080 from each 1920x1080 macro so detail is huge!
        blitBilinear(headPx, 1920, 1080, 160, 0, 1600, 1080, compPx, 1920, 1080, 964, 0, 956, 538);
        blitBilinear(feetPx, 1920, 1080, 160, 0, 1600, 1080, compPx, 1920, 1080, 964, 542, 956, 538);

        // Clean neutral vertical & horizontal divider bars
        for (uint32_t y = 0; y < 1080; ++y) {
            for (uint32_t x = 956; x < 964; ++x) {
                size_t o = (size_t(y) * 1920 + x) * 4;
                compPx[o + 0] = 220; compPx[o + 1] = 224; compPx[o + 2] = 230; compPx[o + 3] = 255;
            }
        }
        for (uint32_t y = 538; y < 542; ++y) {
            for (uint32_t x = 964; x < 1920; ++x) {
                size_t o = (size_t(y) * 1920 + x) * 4;
                compPx[o + 0] = 180; compPx[o + 1] = 184; compPx[o + 2] = 190; compPx[o + 3] = 255;
            }
        }

        std::string compOut = outDir + "/r7_g4_head_feet_vs_r6.png";
        saveRGBA8ToPNG(compOut, compPx.data(), 1920, 1080);
        std::cout << "[R7 Worker E] Saved " << compOut << "\n";
        return 0;
    }
}
