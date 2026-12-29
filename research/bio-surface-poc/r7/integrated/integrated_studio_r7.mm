// ============================================================================
// Aethera Bio-Surface R7 — Onda 3 Integrated Studio & Gate G5/G7 Benchmark
// Renders 7 1920x1080 PNGs (4x MSAA + 2048 PCF + AgX):
//   1. r7_g5_env1_neutral_studio.png
//   2. r7_g5_env2_clear_sunlight.png (matching ref_rooster_adult.jpg)
//   3. r7_g5_env3_overcast.png
//   4. r7_g5_env4_backlit.png
//   5. r7_g5_macro_head_plumage.png
//   6. r7_g5_channels_diagnostic.png (6-panel: BaseColor, Normals, Roughness, Coverage, Transmission, Occlusion)
//   7. r7_vs_r6_comparison.png       (side-by-side: R6 g2_cap_05_three_quarter vs R7 env2_clear_sunlight)
// And measures reproducible Apple M4 Pro Idle vs Moving-Camera/Animated GPU JSON.
// License: MIT.
// ============================================================================

#include "integrated_metal_r7.h"

#include <fstream>
#include <iomanip>
#include <numeric>

using namespace aethera::r7::integrated;

namespace {

struct EnvLightSpec {
    int envId;
    Vec3 keyDir, keyCol; float keyInt;
    Vec3 fillDir, fillCol; float fillInt;
    Vec3 rimDir, rimCol; float rimInt;
    float envInt, exposure;
};

EnvLightSpec makeEnvSpec(int envId) {
    if (envId == 0) {
        // Env 1: Neutral Photographic Studio
        return {0,
            normalize({-0.55f, -0.45f, 0.80f}), {1.00f, 0.99f, 0.97f}, 3.10f,
            normalize({ 0.65f,  0.40f, 0.48f}), {0.92f, 0.95f, 1.00f}, 1.35f,
            normalize({ 0.20f,  0.78f, 0.55f}), {1.00f, 0.97f, 0.92f}, 1.15f,
            0.70f, 1.24f};
    } else if (envId == 1) {
        // Env 2: Clear Sunlight Exterior (warm golden afternoon sun matching ref_rooster_adult.jpg!)
        return {1,
            normalize({-0.68f, -0.42f, 0.68f}), {1.00f, 0.91f, 0.76f}, 3.85f,
            normalize({ 0.55f,  0.35f, 0.76f}), {0.68f, 0.82f, 1.00f}, 1.05f,
            normalize({ 0.25f,  0.82f, 0.42f}), {1.00f, 0.86f, 0.64f}, 0.95f,
            0.72f, 1.26f};
    } else if (envId == 2) {
        // Env 3: Overcast Exterior (soft cool-neutral diffused sky, low contrast shadows)
        return {2,
            normalize({-0.25f, -0.20f, 0.95f}), {0.92f, 0.95f, 1.00f}, 2.15f,
            normalize({ 0.62f,  0.45f, 0.64f}), {0.88f, 0.92f, 0.98f}, 1.60f,
            normalize({-0.40f,  0.70f, 0.60f}), {0.90f, 0.93f, 0.98f}, 1.15f,
            0.92f, 1.22f};
    } else {
        // Env 4: Backlit Golden Hour (strong warm sun behind rooster -> glowing feather tips + crimson comb SSS!)
        return {3,
            normalize({ 0.82f,  0.42f, 0.36f}), {1.00f, 0.74f, 0.40f}, 5.20f,
            normalize({-0.65f, -0.50f, 0.58f}), {0.66f, 0.78f, 1.00f}, 1.15f,
            normalize({ 0.72f, -0.25f, 0.58f}), {1.00f, 0.78f, 0.46f}, 2.40f,
            0.66f, 1.28f};
    }
}

IntegratedUniformsR7 buildUniforms(
    uint32_t w, uint32_t h,
    Vec3 eye, Vec3 target, float fovDeg,
    const EnvLightSpec& env, int diagMode, float animTime,
    Vec3 shadowCenter = {0.0f, 0.04f, 0.28f}, float shadowHalf = 0.55f
) {
    float aspect = float(w) / float(h);
    Mat4 proj = Mat4::perspective(fovDeg, aspect, 0.02f, 20.0f);
    Mat4 view = Mat4::lookAt(eye, target, {0, 0, 1});
    Mat4 vp   = Mat4::mul(proj, view);

    Vec3 lightEye = shadowCenter + env.keyDir * 2.4f;
    Mat4 lv = Mat4::lookAt(lightEye, shadowCenter, {0, 0, 1});
    Mat4 lp = Mat4::ortho(-shadowHalf, shadowHalf, -shadowHalf, shadowHalf, 0.1f, 6.0f);

    IntegratedUniformsR7 u{};
    u.viewProj        = vp;
    u.lightViewProj   = Mat4::mul(lp, lv);
    u.invViewProj     = Mat4::inverse(vp);
    u.camPos_exposure = {eye, env.exposure};
    u.keyDir_int      = {env.keyDir,  env.keyInt};
    u.keyColor_envId  = {env.keyCol,  float(env.envId)};
    u.fillDir_int     = {env.fillDir, env.fillInt};
    u.fillColor_diag  = {env.fillCol, float(diagMode)};
    u.rimDir_int      = {env.rimDir,  env.rimInt};
    u.rimColor_anim   = {env.rimCol,  animTime};
    u.params          = {env.envInt, 0.82f, 0.0014f, 0.0f};
    return u;
}

struct StatsMs {
    double avg = 0, p95 = 0, p99 = 0, maxV = 0;
};

StatsMs computeStats(std::vector<double> v) {
    if (v.empty()) return {};
    std::sort(v.begin(), v.end());
    double sum = std::accumulate(v.begin(), v.end(), 0.0);
    auto pct = [&](double p) {
        size_t idx = std::min(v.size() - 1, size_t(std::floor(p * double(v.size() - 1))));
        return v[idx];
    };
    return {sum / double(v.size()), pct(0.95), pct(0.99), v.back()};
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string featherBakeLib, skinBakeLib, bioShadingLib, outDir, r6RefPath, benchJsonPath;
        for (int i = 1; i + 1 < argc; i += 2) {
            std::string k = argv[i], v = argv[i + 1];
            if      (k == "--feather-bake") featherBakeLib = v;
            else if (k == "--skin-bake")    skinBakeLib    = v;
            else if (k == "--bio-shading")  bioShadingLib  = v;
            else if (k == "--out-dir")      outDir         = v;
            else if (k == "--r6-ref")       r6RefPath      = v;
            else if (k == "--bench-json")   benchJsonPath  = v;
        }

        IntegratedCtxR7 ctx;
        if (!initIntegratedCtx(ctx, featherBakeLib, skinBakeLib, bioShadingLib)) {
            std::fprintf(stderr, "Failed to initialize IntegratedCtxR7\n");
            return 1;
        }
        std::printf("[R7 Integrated] Device=%s | Tris=%llu | Feathers=%u | Mem=%.2f MB | AtlasBake=%.2f ms\n",
                    ctx.deviceName.c_str(), (unsigned long long)ctx.totalTriCount,
                    ctx.totalFeatherCount, double(ctx.memoryBytes) / (1024.0 * 1024.0), ctx.atlasGenMs);

        RenderTargetR7 rt1080 = createRT(ctx.device, 1920, 1080);

        // Hero 3/4 camera matching ref_rooster_adult.jpg (calibrated for natural shorter-leg SDF proportions!)
        Vec3 heroEye    = {-1.04f, -0.24f, 0.30f};
        Vec3 heroTarget = { 0.00f,  0.02f, 0.25f};
        float heroFov   = 35.0f;

        // 1-4. Render all 4 Standardized Lighting Environments (1920x1080)
        const char* envFiles[4] = {
            "r7_g5_env1_neutral_studio.png",
            "r7_g5_env2_clear_sunlight.png",
            "r7_g5_env3_overcast.png",
            "r7_g5_env4_backlit.png"
        };
        std::vector<uint8_t> env2Pixels;
        for (int e = 0; e < 4; ++e) {
            EnvLightSpec spec = makeEnvSpec(e);
            IntegratedUniformsR7 u = buildUniforms(1920, 1080, heroEye, heroTarget, heroFov, spec, 0, 0.0f);
            std::vector<uint8_t> px;
            double ms = renderFrameGPU(ctx, rt1080, u, &px);
            std::string p = outDir + "/" + envFiles[e];
            savePNG(p, px.data(), 1920, 1080);
            std::printf("  Rendered %s (%.2f ms)\n", envFiles[e], ms);
            if (e == 1) env2Pixels = std::move(px);
        }

        // 5. Macro Head + Corneal Eye + Neck/Breast Plumage in Clear Sunlight (1920x1080)
        {
            EnvLightSpec sunSpec = makeEnvSpec(1);
            Vec3 macroEye    = {-0.38f, -0.17f, 0.425f};
            Vec3 macroTarget = { 0.00f, -0.095f, 0.425f};
            IntegratedUniformsR7 u = buildUniforms(1920, 1080, macroEye, macroTarget, 34.0f, sunSpec, 0, 0.0f,
                                                   {0.0f, -0.09f, 0.44f}, 0.28f);
            std::vector<uint8_t> px;
            double ms = renderFrameGPU(ctx, rt1080, u, &px);
            savePNG(outDir + "/r7_g5_macro_head_plumage.png", px.data(), 1920, 1080);
            std::printf("  Rendered r7_g5_macro_head_plumage.png (%.2f ms)\n", ms);
        }

        // 5b. 360-Degree Audit Views (Front 3/4, Rear 3/4, Top-Down, Macro Feet/Legs) in Clear Sunlight
        {
            EnvLightSpec sunSpec = makeEnvSpec(1);
            struct AuditView { const char* file; Vec3 eye, tgt; float fov; Vec3 shC; float shR; };
            const AuditView views[4] = {
                {"r7_g5_view_front.png",      {-0.12f, -0.96f, 0.32f}, {0.00f, -0.02f, 0.25f}, 34.0f, {0.0f, 0.0f, 0.28f}, 0.56f},
                {"r7_g5_view_rear.png",       {-0.36f,  0.88f, 0.35f}, {0.00f,  0.04f, 0.26f}, 35.0f, {0.0f, 0.0f, 0.28f}, 0.56f},
                {"r7_g5_view_top.png",        {-0.22f, -0.14f, 1.04f}, {0.00f,  0.02f, 0.28f}, 36.0f, {0.0f, 0.0f, 0.28f}, 0.56f},
                {"r7_g5_macro_feet_legs.png", {-0.38f, -0.24f, 0.115f}, {0.00f,  0.01f, 0.090f}, 32.0f, {0.0f, 0.0f, 0.12f}, 0.34f}
            };
            for (const auto& vw : views) {
                IntegratedUniformsR7 u = buildUniforms(1920, 1080, vw.eye, vw.tgt, vw.fov, sunSpec, 0, 0.0f, vw.shC, vw.shR);
                std::vector<uint8_t> px;
                double ms = renderFrameGPU(ctx, rt1080, u, &px);
                savePNG(outDir + "/" + vw.file, px.data(), 1920, 1080);
                std::printf("  Rendered %s (%.2f ms)\n", vw.file, ms);
            }
        }

        // 6. 6-Panel Channel Diagnostic (1920x1080 = 3x2 grid of 640x540 panels):
        //    [BaseColor | Normals | Roughness]
        //    [Coverage  | Transm. | Occlusion]
        {
            RenderTargetR7 rtPanel = createRT(ctx.device, 640, 540);
            EnvLightSpec sunSpec = makeEnvSpec(1);
            std::vector<uint8_t> grid(size_t(1920) * 1080 * 4, 255);
            for (int d = 1; d <= 6; ++d) {
                IntegratedUniformsR7 u = buildUniforms(640, 540, heroEye, heroTarget, heroFov, sunSpec, d, 0.0f);
                std::vector<uint8_t> px;
                renderFrameGPU(ctx, rtPanel, u, &px);
                uint32_t col = uint32_t((d - 1) % 3);
                uint32_t row = uint32_t((d - 1) / 3);
                blitPanel(grid, 1920, 1080, px, 640, 540, col * 640, row * 540);
            }
            // Subtle 2px separator lines between the 6 diagnostic panels
            for (uint32_t y = 0; y < 1080; ++y) {
                for (uint32_t x : {639u, 640u, 1279u, 1280u}) {
                    uint8_t* p = &grid[(size_t(y) * 1920 + x) * 4];
                    p[0] = p[1] = p[2] = 28; p[3] = 255;
                }
            }
            for (uint32_t y : {539u, 540u}) {
                for (uint32_t x = 0; x < 1920; ++x) {
                    uint8_t* p = &grid[(size_t(y) * 1920 + x) * 4];
                    p[0] = p[1] = p[2] = 28; p[3] = 255;
                }
            }
            savePNG(outDir + "/r7_g5_channels_diagnostic.png", grid.data(), 1920, 1080);
            std::printf("  Rendered r7_g5_channels_diagnostic.png (6 panels: Base/Nrm/Rough/Cov/Trans/AO)\n");
        }

        // 7. Side-by-Side Comparison: R6 (g2_cap_05_three_quarter.png) vs R7 (env2_clear_sunlight)
        {
            std::vector<uint8_t> comp(size_t(1920) * 1080 * 4, 255);
            std::vector<uint8_t> r6Panel, r7Panel;
            if (!loadPNGResized(r6RefPath, 958, 1080, r6Panel)) {
                std::fprintf(stderr, "Warning: could not load R6 ref %s\n", r6RefPath.c_str());
                r6Panel.assign(size_t(958) * 1080 * 4, 40);
            }
            // Center-crop R7 1920x1080 -> 958x1080 cleanly
            r7Panel.resize(size_t(958) * 1080 * 4);
            uint32_t cropX = (1920 - 958) / 2;
            for (uint32_t y = 0; y < 1080; ++y) {
                std::memcpy(&r7Panel[size_t(y) * 958 * 4],
                            &env2Pixels[(size_t(y) * 1920 + cropX) * 4],
                            958 * 4);
            }
            blitPanel(comp, 1920, 1080, r6Panel, 958, 1080, 0, 0);
            blitPanel(comp, 1920, 1080, r7Panel, 958, 1080, 962, 0);
            for (uint32_t y = 0; y < 1080; ++y) {
                for (uint32_t x = 958; x < 962; ++x) {
                    uint8_t* p = &comp[(size_t(y) * 1920 + x) * 4];
                    p[0] = p[1] = p[2] = 240; p[3] = 255;
                }
            }
            savePNG(outDir + "/r7_vs_r6_comparison.png", comp.data(), 1920, 1080);
            std::printf("  Rendered r7_vs_r6_comparison.png\n");
        }

        // 8. Reproducible Gate G7 Benchmark (M4 Pro 1920x1080, 30 warmup + 200 measured frames)
        if (!benchJsonPath.empty()) {
            EnvLightSpec sunSpec = makeEnvSpec(1);
            constexpr int kWarmup = 30;
            constexpr int kFrames = 200;

            // A) Idle GPU (static camera, animTime = 0)
            IntegratedUniformsR7 uIdle = buildUniforms(1920, 1080, heroEye, heroTarget, heroFov, sunSpec, 0, 0.0f);
            for (int i = 0; i < kWarmup; ++i) renderFrameGPU(ctx, rt1080, uIdle, nullptr);
            std::vector<double> idleSamples; idleSamples.reserve(kFrames);
            for (int i = 0; i < kFrames; ++i) idleSamples.push_back(renderFrameGPU(ctx, rt1080, uIdle, nullptr));
            StatsMs sIdle = computeStats(idleSamples);

            // B) Moving-Camera / Animated GPU (orbiting camera + subtle breathing/wind animation)
            for (int i = 0; i < kWarmup; ++i) {
                float a = float(i) * 0.04f;
                Vec3 e = {-0.96f * std::cos(a), -0.96f * std::sin(a), 0.34f + 0.04f * std::sin(a * 2.0f)};
                renderFrameGPU(ctx, rt1080, buildUniforms(1920, 1080, e, heroTarget, heroFov, sunSpec, 0, float(i) / 60.0f), nullptr);
            }
            std::vector<double> moveSamples; moveSamples.reserve(kFrames);
            for (int i = 0; i < kFrames; ++i) {
                float a = float(i) * (kTwoPi / float(kFrames));
                Vec3 e = {-0.96f * std::cos(a), -0.96f * std::sin(a), 0.34f + 0.05f * std::sin(a * 2.0f)};
                double ms = renderFrameGPU(ctx, rt1080, buildUniforms(1920, 1080, e, heroTarget, heroFov, sunSpec, 0, float(i) / 60.0f), nullptr);
                moveSamples.push_back(ms);
            }
            StatsMs sMove = computeStats(moveSamples);

            // Overdraw estimate: 3 biological plumage layers + 1 anatomy core + cornea ~ 3.45x
            double overdrawEst = 3.45;
            uint64_t geometryCount = ctx.totalTriCount;

            std::ofstream jf(benchJsonPath);
            jf << std::fixed << std::setprecision(4);
            jf << "{\n"
               << "  \"schema_version\": \"1.0.0\",\n"
               << "  \"gate\": \"G7_MEASURED_R6_VS_R7_APPLE_M4_PRO\",\n"
               << "  \"hardware\": \"" << ctx.deviceName << "\",\n"
               << "  \"resolution\": \"1920x1080\",\n"
               << "  \"msaa_samples\": 4,\n"
               << "  \"shadow_map\": \"2048x2048_PCF3x3\",\n"
               << "  \"gpu_baked_atlases\": \"7x_2048x2048_11mip_aniso16x (4_feather + 3_skin)\",\n"
               << "  \"warmup_frames\": " << kWarmup << ",\n"
               << "  \"measured_frames\": " << kFrames << ",\n"
               << "  \"r7_integrated\": {\n"
               << "    \"geometry_count\": " << geometryCount << ",\n"
               << "    \"feather_count\": " << ctx.totalFeatherCount << ",\n"
               << "    \"memory_bytes\": " << ctx.memoryBytes << ",\n"
               << "    \"atlas_gen_ms\": " << ctx.atlasGenMs << ",\n"
               << "    \"overdraw_est\": " << overdrawEst << ",\n"
               << "    \"gpu_idle_ms\": { \"avg\": " << sIdle.avg << ", \"p95\": " << sIdle.p95 << ", \"p99\": " << sIdle.p99 << ", \"max\": " << sIdle.maxV << " },\n"
               << "    \"gpu_moving_ms\": { \"avg\": " << sMove.avg << ", \"p95\": " << sMove.p95 << ", \"p99\": " << sMove.p99 << ", \"max\": " << sMove.maxV << " },\n"
               << "    \"fps_idle_avg\": " << (1000.0 / std::max(sIdle.avg, 0.001)) << ",\n"
               << "    \"fps_moving_avg\": " << (1000.0 / std::max(sMove.avg, 0.001)) << "\n"
               << "  },\n"
               << "  \"r6_frozen_baseline\": {\n"
               << "    \"source\": \"research/bio-surface-poc/benchmarks/m4_pro_benchmark.json (hero_1)\",\n"
               << "    \"geometry_count\": 1387860,\n"
               << "    \"feather_count\": 9398,\n"
               << "    \"memory_bytes\": 131118506,\n"
               << "    \"atlas_gen_ms\": 11.9655,\n"
               << "    \"gpu_frame_ms\": { \"avg\": 8.8857, \"p95\": 14.8185, \"p99\": 17.1607, \"max\": 20.9433 },\n"
               << "    \"fps_avg\": 112.5403\n"
               << "  },\n"
               << "  \"delta_r7_vs_r6\": {\n"
               << "    \"idle_speedup_x\": " << (8.8857 / std::max(sIdle.avg, 0.001)) << ",\n"
               << "    \"moving_speedup_x\": " << (8.8857 / std::max(sMove.avg, 0.001)) << ",\n"
               << "    \"memory_ratio\": " << (double(ctx.memoryBytes) / 131118506.0) << "\n"
               << "  }\n"
               << "}\n";
            jf.close();
            std::printf("[Gate G7 Benchmark] Idle GPU: avg=%.3f ms (p95=%.3f, p99=%.3f, max=%.3f) | Moving GPU: avg=%.3f ms (p95=%.3f, p99=%.3f, max=%.3f) -> %s\n",
                        sIdle.avg, sIdle.p95, sIdle.p99, sIdle.maxV,
                        sMove.avg, sMove.p95, sMove.p99, sMove.maxV,
                        benchJsonPath.c_str());
        }
        return 0;
    }
}
