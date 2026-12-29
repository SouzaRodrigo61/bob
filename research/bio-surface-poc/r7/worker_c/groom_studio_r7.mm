#include "groom_studio_r7_metal.h"

void renderShot(const StudioContext& ctx, const ShotSpec& shot, const std::string& outDir) {
    // 1. 2048x2048 Shadow Map
    MTLTextureDescriptor* smDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                      width:2048 height:2048 mipmapped:NO];
    smDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    smDesc.storageMode = MTLStorageModePrivate;
    id<MTLTexture> shadowMap = [ctx.device newTextureWithDescriptor:smDesc];

    // 2. 4x MSAA color + depth + resolved color
    MTLTextureDescriptor* msaaDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                        width:shot.width height:shot.height mipmapped:NO];
    msaaDesc.textureType = MTLTextureType2DMultisample;
    msaaDesc.sampleCount = 4;
    msaaDesc.usage = MTLTextureUsageRenderTarget;
    msaaDesc.storageMode = MTLStorageModePrivate;
    id<MTLTexture> msaaColor = [ctx.device newTextureWithDescriptor:msaaDesc];

    MTLTextureDescriptor* resDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                       width:shot.width height:shot.height mipmapped:NO];
    resDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    resDesc.storageMode = MTLStorageModeManaged;
    id<MTLTexture> resolveColor = [ctx.device newTextureWithDescriptor:resDesc];

    MTLTextureDescriptor* depthDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                         width:shot.width height:shot.height mipmapped:NO];
    depthDesc.textureType = MTLTextureType2DMultisample;
    depthDesc.sampleCount = 4;
    depthDesc.usage = MTLTextureUsageRenderTarget;
    depthDesc.storageMode = MTLStorageModePrivate;
    id<MTLTexture> msaaDepth = [ctx.device newTextureWithDescriptor:depthDesc];

    float aspect = float(shot.width) / float(shot.height);
    Mat4 proj = Mat4::perspectiveMetal(shot.fovDeg, aspect, 0.04f, 20.0f);
    Mat4 view = Mat4::lookAt(shot.eye, shot.target, shot.up);
    Mat4 viewProj = Mat4::mul(proj, view);

    // Classic neutral photographic 3-point studio lighting
    Vec3 keyDir  = aethera::r7::detail::normalize({-0.56f, -0.48f, 0.82f});
    Vec3 fillDir = aethera::r7::detail::normalize({ 0.68f,  0.42f, 0.45f});
    Vec3 rimDir  = aethera::r7::detail::normalize({ 0.22f,  0.78f, 0.56f});

    Vec3 lightPos = shot.shadowCenter + keyDir * 3.0f;
    Mat4 lView = Mat4::lookAt(lightPos, shot.shadowCenter, {0, 0, 1});
    float hs = shot.shadowHalfExtent;
    Mat4 lProj = Mat4::orthoMetal(-hs, hs, -hs, hs, 0.1f, 8.0f);
    Mat4 lightViewProj = Mat4::mul(lProj, lView);

    SceneUniformsR7 baseU{};
    baseU.viewProj        = viewProj;
    baseU.lightViewProj   = lightViewProj;
    baseU.camPos_exposure = {shot.eye, 1.32f};
    baseU.keyDir_int      = {keyDir,  3.25f};
    baseU.fillDir_int     = {fillDir, 1.25f};
    baseU.rimDir_int      = {rimDir,  1.20f};
    baseU.studioParams    = {0.64f, 0.56f, 0.0f, 0.0f}; // envInt, normalTransferWeight, isGround

    id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];

    // ------------------------------------------------------------------------
    // Pass 1: 2048x2048 PCF Shadow Map (Anatomy + Alpha-tested Feathers)
    // ------------------------------------------------------------------------
    {
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.depthAttachment.texture = shadowMap;
        rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.storeAction = MTLStoreActionStore;
        rp.depthAttachment.clearDepth = 1.0;

        id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rp];
        [enc setDepthStencilState:ctx.depthState];
        [enc setFrontFacingWinding:MTLWindingCounterClockwise];

        for (const auto& r : shot.roosters) {
            SceneUniformsR7 u = baseU;
            u.modelMat = r.model;

            // Bare anatomy shadow
            [enc setRenderPipelineState:ctx.psoShadowAnatomy];
            [enc setCullMode:MTLCullModeBack];
            [enc setVertexBytes:&u length:sizeof(u) atIndex:0];
            [enc setVertexBuffer:ctx.bareMesh.vb offset:0 atIndex:1];
            [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                            indexCount:ctx.bareMesh.indexCount
                             indexType:MTLIndexTypeUInt32
                           indexBuffer:ctx.bareMesh.ib
                     indexBufferOffset:0];

            // Instanced feather shadow (two-sided alpha-tested)
            [enc setRenderPipelineState:ctx.psoShadowFeather];
            [enc setCullMode:MTLCullModeNone];
            [enc setVertexBytes:&u length:sizeof(u) atIndex:0];
            [enc setVertexBuffer:ctx.featherVB offset:0 atIndex:2];
            [enc setFragmentTexture:ctx.atlasAlbAlpha atIndex:0];
            [enc setFragmentSamplerState:ctx.anisoSampler atIndex:0];
            for (int layer = 1; layer <= r.maxLayer; ++layer) {
                for (int fam = 0; fam < 8; ++fam) {
                    const auto& b = ctx.groomBuckets[layer][fam];
                    if (b.count == 0) continue;
                    const auto& slice = ctx.featherLib.slices[fam];
                    [enc setVertexBuffer:b.instBuf offset:0 atIndex:3];
                    [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                    indexCount:slice.indexCount
                                     indexType:MTLIndexTypeUInt32
                                   indexBuffer:ctx.featherIB
                             indexBufferOffset:slice.indexOffset * sizeof(uint32_t)
                                 instanceCount:b.count];
                }
            }
        }
        [enc endEncoding];
    }

    // ------------------------------------------------------------------------
    // Pass 2: Neutral Photographic Studio Main Pass (4x MSAA -> Resolve)
    // ------------------------------------------------------------------------
    {
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = msaaColor;
        rp.colorAttachments[0].resolveTexture = resolveColor;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
        // Neutral studio horizon matching tonemapped floor edge
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0.84, 0.85, 0.86, 1.0);
        rp.depthAttachment.texture = msaaDepth;
        rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.storeAction = MTLStoreActionDontCare;
        rp.depthAttachment.clearDepth = 1.0;

        id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rp];
        [enc setDepthStencilState:ctx.depthState];
        [enc setFrontFacingWinding:MTLWindingCounterClockwise];
        bindCommonTextures(enc, ctx, shadowMap);

        // 2A. Studio Cyclorama Floor
        {
            SceneUniformsR7 u = baseU;
            u.modelMat = Mat4::identity();
            u.studioParams.z = 1.0f; // isGround
            [enc setRenderPipelineState:ctx.psoAnatomy];
            [enc setCullMode:MTLCullModeBack];
            [enc setVertexBytes:&u length:sizeof(u) atIndex:0];
            [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
            [enc setVertexBuffer:ctx.floorMesh.vb offset:0 atIndex:1];
            [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                            indexCount:ctx.floorMesh.indexCount
                             indexType:MTLIndexTypeUInt32
                           indexBuffer:ctx.floorMesh.ib
                     indexBufferOffset:0];
        }

        // 2B. Roosters (Bare Anatomy + Cumulative Feather Layers)
        for (const auto& r : shot.roosters) {
            SceneUniformsR7 u = baseU;
            u.modelMat = r.model;
            u.studioParams.z = 0.0f;

            // Bare Anatomy
            [enc setRenderPipelineState:ctx.psoAnatomy];
            [enc setCullMode:MTLCullModeBack];
            [enc setVertexBytes:&u length:sizeof(u) atIndex:0];
            [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
            [enc setVertexBuffer:ctx.bareMesh.vb offset:0 atIndex:1];
            [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                            indexCount:ctx.bareMesh.indexCount
                             indexType:MTLIndexTypeUInt32
                           indexBuffer:ctx.bareMesh.ib
                     indexBufferOffset:0];

            // Feathers (two-sided, 4x MSAA alpha-to-coverage compatible crisp cutout)
            [enc setRenderPipelineState:ctx.psoFeather];
            [enc setCullMode:MTLCullModeNone];
            [enc setVertexBytes:&u length:sizeof(u) atIndex:0];
            [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
            [enc setVertexBuffer:ctx.featherVB offset:0 atIndex:2];
            for (int layer = 1; layer <= r.maxLayer; ++layer) {
                for (int fam = 0; fam < 8; ++fam) {
                    const auto& b = ctx.groomBuckets[layer][fam];
                    if (b.count == 0) continue;
                    const auto& slice = ctx.featherLib.slices[fam];
                    [enc setVertexBuffer:b.instBuf offset:0 atIndex:3];
                    [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                    indexCount:slice.indexCount
                                     indexType:MTLIndexTypeUInt32
                                   indexBuffer:ctx.featherIB
                             indexBufferOffset:slice.indexOffset * sizeof(uint32_t)
                                 instanceCount:b.count];
                }
            }
        }
        [enc endEncoding];
    }

    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
    [blit synchronizeResource:resolveColor];
    [blit endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];

    double gpuMs = (cmd.GPUEndTime - cmd.GPUStartTime) * 1000.0;
    std::vector<uint8_t> pixels(size_t(shot.width) * shot.height * 4);
    [resolveColor getBytes:pixels.data()
               bytesPerRow:shot.width * 4
                fromRegion:MTLRegionMake2D(0, 0, shot.width, shot.height)
               mipmapLevel:0];

    std::string fullPath = outDir + "/" + shot.filename;
    if (saveRGBA8ToPNG(fullPath, pixels.data(), shot.width, shot.height)) {
        std::cout << "[OK] " << shot.filename << " (" << shot.width << "x" << shot.height
                  << ", GPU " << std::fixed << std::setprecision(2) << gpuMs << " ms)\n";
    } else {
        std::cerr << "[FAIL] Could not save " << fullPath << "\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string bakeLibPath, studioLibPath, outDir = ".";
        for (int i = 1; i + 1 < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--bake-metallib")        bakeLibPath   = argv[++i];
            else if (arg == "--studio-metallib") studioLibPath = argv[++i];
            else if (arg == "--out-dir")         outDir        = argv[++i];
        }
        if (bakeLibPath.empty() || studioLibPath.empty()) {
            std::cerr << "Usage: groom_studio_r7 --bake-metallib <path> --studio-metallib <path> --out-dir <dir>\n";
            return 1;
        }

        StudioContext ctx{};
        ctx.device = MTLCreateSystemDefaultDevice();
        if (!ctx.device) { std::cerr << "ERROR: No Metal device.\n"; return 1; }
        ctx.queue = [ctx.device newCommandQueue];

        // 1. GPU-bake 2048x2048x11-mip Feather Atlas (Worker B)
        if (!bakeAtlasR7(ctx, bakeLibPath)) return 1;

        // 2. Load Studio Metallib & Build Pipelines
        NSError* err = nil;
        NSURL* libURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:studioLibPath.c_str()]];
        id<MTLLibrary> lib = [ctx.device newLibraryWithURL:libURL error:&err];
        if (!lib) {
            std::cerr << "ERROR: Failed to load studio metallib: "
                      << (err ? [[err localizedDescription] UTF8String] : "unknown") << "\n";
            return 1;
        }

        // Shadow PSOs
        {
            MTLRenderPipelineDescriptor* d = [[MTLRenderPipelineDescriptor alloc] init];
            d.vertexFunction = [lib newFunctionWithName:@"vs_shadow_anatomy"];
            d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            ctx.psoShadowAnatomy = [ctx.device newRenderPipelineStateWithDescriptor:d error:&err];

            MTLRenderPipelineDescriptor* df = [[MTLRenderPipelineDescriptor alloc] init];
            df.vertexFunction = [lib newFunctionWithName:@"vs_shadow_feather"];
            df.fragmentFunction = [lib newFunctionWithName:@"fs_shadow_feather"];
            df.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            ctx.psoShadowFeather = [ctx.device newRenderPipelineStateWithDescriptor:df error:&err];
        }

        // Main 4x MSAA PSOs
        {
            MTLRenderPipelineDescriptor* da = [[MTLRenderPipelineDescriptor alloc] init];
            da.vertexFunction = [lib newFunctionWithName:@"vs_anatomy_r7"];
            da.fragmentFunction = [lib newFunctionWithName:@"fs_anatomy_r7"];
            da.rasterSampleCount = 4;
            da.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            da.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            ctx.psoAnatomy = [ctx.device newRenderPipelineStateWithDescriptor:da error:&err];

            MTLRenderPipelineDescriptor* df = [[MTLRenderPipelineDescriptor alloc] init];
            df.vertexFunction = [lib newFunctionWithName:@"vs_feather_r7"];
            df.fragmentFunction = [lib newFunctionWithName:@"fs_feather_r7"];
            df.rasterSampleCount = 4;
            df.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            df.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            ctx.psoFeather = [ctx.device newRenderPipelineStateWithDescriptor:df error:&err];
        }

        MTLDepthStencilDescriptor* ds = [[MTLDepthStencilDescriptor alloc] init];
        ds.depthCompareFunction = MTLCompareFunctionLessEqual;
        ds.depthWriteEnabled = YES;
        ctx.depthState = [ctx.device newDepthStencilStateWithDescriptor:ds];

        MTLSamplerDescriptor* aniso = [[MTLSamplerDescriptor alloc] init];
        aniso.minFilter = MTLSamplerMinMagFilterLinear;
        aniso.magFilter = MTLSamplerMinMagFilterLinear;
        aniso.mipFilter = MTLSamplerMipFilterLinear;
        aniso.maxAnisotropy = 16;
        aniso.sAddressMode = MTLSamplerAddressModeClampToEdge;
        aniso.tAddressMode = MTLSamplerAddressModeClampToEdge;
        ctx.anisoSampler = [ctx.device newSamplerStateWithDescriptor:aniso];

        MTLSamplerDescriptor* shad = [[MTLSamplerDescriptor alloc] init];
        shad.minFilter = MTLSamplerMinMagFilterNearest;
        shad.magFilter = MTLSamplerMinMagFilterNearest;
        shad.sAddressMode = MTLSamplerAddressModeClampToEdge;
        shad.tAddressMode = MTLSamplerAddressModeClampToEdge;
        ctx.shadowSampler = [ctx.device newSamplerStateWithDescriptor:shad];

        // 3. Build R7 Bare Anatomy (Worker A), R7 Feather Templates (Worker B), and 3-Layer Groom (Worker C)
        MeshR7 bare = build_rooster_bare_anatomy_r7();
        MeshR7 floorM = buildStudioFloor();
        ctx.bareMesh  = uploadAnatomyMesh(ctx.device, bare);
        ctx.floorMesh = uploadAnatomyMesh(ctx.device, floorM);

        ctx.featherLib = aethera_r7::buildFeatherTemplateLibraryR7();
        ctx.featherVB = [ctx.device newBufferWithBytes:ctx.featherLib.vertices.data()
                                                length:ctx.featherLib.vertices.size() * sizeof(aethera_r7::FeatherVertexR7)
                                               options:MTLResourceStorageModeShared];
        ctx.featherIB = [ctx.device newBufferWithBytes:ctx.featherLib.indices.data()
                                                length:ctx.featherLib.indices.size() * sizeof(uint32_t)
                                               options:MTLResourceStorageModeShared];

        auto t0 = std::chrono::steady_clock::now();
        GroomDataR7 groom = build_rooster_groom_r7();
        auto t1 = std::chrono::steady_clock::now();
        double groomMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        ctx.stats = groom.stats;

        for (int layer = 1; layer <= 3; ++layer) {
            for (int fam = 0; fam < 8; ++fam) {
                const auto& vec = groom.buckets[layer][fam];
                if (!vec.empty()) {
                    ctx.groomBuckets[layer][fam].instBuf = [ctx.device newBufferWithBytes:vec.data()
                                                                                   length:vec.size() * sizeof(FeatherInstanceR7)
                                                                                  options:MTLResourceStorageModeShared];
                    ctx.groomBuckets[layer][fam].count = static_cast<uint32_t>(vec.size());
                }
            }
        }

        std::cout << "[R7 Worker C] Built 3-Layer Groom in " << std::fixed << std::setprecision(2) << groomMs << " ms: "
                  << groom.stats.totalFeathers << " feathers total "
                  << "(L1 Down=" << groom.stats.byLayer[1]
                  << ", L2 Interm=" << groom.stats.byLayer[2]
                  << ", L3 Outer=" << groom.stats.byLayer[3] << ")\n";

        // 4. Render all 6 required Gate G3 views!
        std::vector<ShotSpec> shots;

        // 1. Front view (1280x1280)
        shots.push_back({
            "r7_g3_groom_front.png", 1280, 1280,
            {0.0f, -1.24f, 0.34f}, {0.0f, 0.0f, 0.29f}, {0, 0, 1}, 36.0f,
            0.58f, {0.0f, 0.04f, 0.28f},
            {{Mat4::identity(), 3}}
        });

        // 2. Side profile (1280x1280, camera at -X looking +X -> head RIGHT, matching ref_rooster_adult.jpg!)
        shots.push_back({
            "r7_g3_groom_side.png", 1280, 1280,
            {-1.34f, 0.05f, 0.31f}, {0.0f, 0.05f, 0.29f}, {0, 0, 1}, 34.0f,
            0.58f, {0.0f, 0.05f, 0.28f},
            {{Mat4::identity(), 3}}
        });

        // 3. Rear view (1280x1280)
        shots.push_back({
            "r7_g3_groom_rear.png", 1280, 1280,
            {0.0f, 1.30f, 0.34f}, {0.0f, 0.04f, 0.29f}, {0, 0, 1}, 36.0f,
            0.58f, {0.0f, 0.04f, 0.28f},
            {{Mat4::identity(), 3}}
        });

        // 4. Top-down dorsal view (1280x1280, head at top)
        shots.push_back({
            "r7_g3_groom_top.png", 1280, 1280,
            {0.0f, 0.05f, 1.44f}, {0.0f, 0.05f, 0.26f}, {0, -1, 0}, 34.0f,
            0.58f, {0.0f, 0.05f, 0.28f},
            {{Mat4::identity(), 3}}
        });

        // 5. Hero 3/4 view (1920x1080)
        shots.push_back({
            "r7_g3_groom_3q.png", 1920, 1080,
            {-1.08f, -0.78f, 0.42f}, {0.0f, 0.04f, 0.29f}, {0, 0, 1}, 32.0f,
            0.62f, {0.0f, 0.05f, 0.28f},
            {{Mat4::identity(), 3}}
        });

        // 6. 3-Layer Breakdown Side-by-Side (1920x1080):
        // Camera at -X looking +X: +Y is LEFT, -Y is RIGHT!
        // Left (+Y = +0.64): Bare Anatomy + Layer 1 (Down/Under-fluff)
        // Center (Y = 0.00): + Layer 2 (Intermediate/Semiplumes & Coverts)
        // Right (-Y = -0.64): Full Final 3-Layer Plumage (Layer 1 + 2 + 3)
        shots.push_back({
            "r7_g3_groom_layers_breakdown.png", 1920, 1080,
            {-2.24f, 0.04f, 0.34f}, {0.0f, 0.04f, 0.28f}, {0, 0, 1}, 27.0f,
            1.28f, {0.0f, 0.04f, 0.28f},
            {
                {Mat4::translate({0.0f,  0.64f, 0.0f}), 1},
                {Mat4::translate({0.0f,  0.00f, 0.0f}), 2},
                {Mat4::translate({0.0f, -0.64f, 0.0f}), 3},
            }
        });

        for (const auto& shot : shots) {
            renderShot(ctx, shot, outDir);
        }
    }
    return 0;
}
