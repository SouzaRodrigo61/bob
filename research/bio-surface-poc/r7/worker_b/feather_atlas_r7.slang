// AETHERA BIO-SURFACE R7 — Worker B: Feather Template Reconstruction (Gate G2)
// Startup GPU-Baked 2048x2048x11-mip Procedural Feather Atlas (8 biological families @ 512x1024).
// Cross-API validated via `slangc` -> Metal MSL & Vulkan SPIR-V.
// Zero external textures at runtime, zero Ray Tracing. License: MIT.

static const float PI     = 3.14159265359f;
static const float TWO_PI = 6.28318530718f;

[[vk::binding(0, 0)]] RWTexture2D<float4> gAtlasAlbAlpha;     // RGB = sRGB biological albedo, A = coverage alpha
[[vk::binding(1, 0)]] RWTexture2D<float4> gAtlasNormalHeight; // RGB = tangent-space normal [0..1], A = height
[[vk::binding(2, 0)]] RWTexture2D<float4> gAtlasRMA;          // R = roughness, G = barb micro-AO, B = translucency, A = rachisMask
[[vk::binding(3, 0)]] RWTexture2D<float4> gAtlasBarbMeta;     // R = barbAngle/PI, G = iridMask, B = filmThicknessVar, A = plumMask

// --- Deterministic Value / fBM Noise ---
float hash11(float p) {
    p = fract(p * 0.1031f);
    p *= p + 33.33f;
    p *= p + p;
    return fract(p);
}

float hash21(float2 p) {
    p = fract(p * float2(127.1f, 311.7f));
    p += dot(p, p + 34.53f);
    return fract(p.x * p.y);
}

float noise1(float x) {
    float i = floor(x), f = fract(x);
    float u = f * f * (3.0f - 2.0f * f);
    return lerp(hash11(i), hash11(i + 1.0f), u);
}

float noise2(float2 p) {
    float2 i = floor(p), f = fract(p);
    float2 u = f * f * (3.0f - 2.0f * f);
    return lerp(lerp(hash21(i), hash21(i + float2(1.0f, 0.0f)), u.x),
                lerp(hash21(i + float2(0.0f, 1.0f)), hash21(i + float2(1.0f, 1.0f)), u.x), u.y);
}

float fbm4(float2 p) {
    float2x2 rot = float2x2(0.80f, -0.60f, 0.60f, 0.80f);
    float s = 0.0f, a = 0.5f;
    for (int i = 0; i < 4; ++i) {
        s += a * noise2(p);
        p = mul(rot, p * 2.04f) + float2(17.3f, 9.7f);
        a *= 0.5f;
    }
    return s;
}

float3 linearToSRGB(float3 c) {
    c = max(c, float3(0.0f));
    float3 lo = c * 12.92f;
    float3 hi = 1.055f * pow(c, float3(1.0f / 2.4f)) - 0.055f;
    return lerp(lo, hi, step(float3(0.0031308f), c));
}

struct FeatherFamilyParams {
    float calFrac;
    float plumFrac;
    float barbZip;
    float barbCount;
    float slopeBaseL;
    float slopeTipL;
    float slopeBaseR;
    float slopeTipR;
    float bowCurve;
    float shaftBaseW;
    float shaftTipW;
    float splitFreq;
    float splitDepth;
    float lacyMargin;
    float asymExtL;
    float asymExtR;
    float tipRoundPow;
    float iridBase;
};

FeatherFamilyParams getFamilyParams(int tid) {
    FeatherFamilyParams p;
    p.calFrac     = 0.10f;
    p.plumFrac    = 0.24f;
    p.barbZip     = 0.88f;
    p.barbCount   = 118.0f;
    p.slopeBaseL  = 0.20f;
    p.slopeTipL   = 0.58f;
    p.slopeBaseR  = 0.22f;
    p.slopeTipR   = 0.56f;
    p.bowCurve    = 0.10f;
    p.shaftBaseW  = 0.068f;
    p.shaftTipW   = 0.007f;
    p.splitFreq   = 11.0f;
    p.splitDepth  = 0.44f;
    p.lacyMargin  = 0.10f;
    p.asymExtL    = 0.87f;
    p.asymExtR    = 0.91f;
    p.tipRoundPow = 2.0f;
    p.iridBase    = 0.0f;

    if (tid == 0) { // contour_breast: deep charcoal-black, subtle petrol sheen, copper lacing, rich fluffy base
        p.calFrac = 0.10f; p.plumFrac = 0.36f; p.barbZip = 0.86f; p.barbCount = 112.0f;
        p.slopeBaseL = 0.18f; p.slopeTipL = 0.52f; p.slopeBaseR = 0.21f; p.slopeTipR = 0.50f;
        p.bowCurve = 0.11f; p.shaftBaseW = 0.062f; p.shaftTipW = 0.007f;
        p.splitFreq = 10.5f; p.splitDepth = 0.48f; p.lacyMargin = 0.14f;
        p.asymExtL = 0.86f; p.asymExtR = 0.90f; p.tipRoundPow = 1.85f; p.iridBase = 0.13f;
    } else if (tid == 1) { // neck_hackle: long lanceolate, slate root -> deep copper -> golden translucent tip
        p.calFrac = 0.09f; p.plumFrac = 0.27f; p.barbZip = 0.64f; p.barbCount = 124.0f;
        p.slopeBaseL = 0.24f; p.slopeTipL = 0.76f; p.slopeBaseR = 0.26f; p.slopeTipR = 0.74f;
        p.bowCurve = 0.13f; p.shaftBaseW = 0.060f; p.shaftTipW = 0.006f;
        p.splitFreq = 13.5f; p.splitDepth = 0.54f; p.lacyMargin = 0.34f;
        p.asymExtL = 0.88f; p.asymExtR = 0.90f; p.tipRoundPow = 1.4f; p.iridBase = 0.04f;
    } else if (tid == 2) { // saddle_hackle: extra-long slender draping plume, lacy golden-amber fringe
        p.calFrac = 0.08f; p.plumFrac = 0.29f; p.barbZip = 0.58f; p.barbCount = 130.0f;
        p.slopeBaseL = 0.25f; p.slopeTipL = 0.80f; p.slopeBaseR = 0.27f; p.slopeTipR = 0.78f;
        p.bowCurve = 0.14f; p.shaftBaseW = 0.056f; p.shaftTipW = 0.006f;
        p.splitFreq = 14.5f; p.splitDepth = 0.58f; p.lacyMargin = 0.40f;
        p.asymExtL = 0.88f; p.asymExtR = 0.90f; p.tipRoundPow = 1.3f; p.iridBase = 0.05f;
    } else if (tid == 3) { // wing_covert: asymmetric mahogany -> rich reddish-chestnut
        p.calFrac = 0.12f; p.plumFrac = 0.23f; p.barbZip = 0.91f; p.barbCount = 122.0f;
        p.slopeBaseL = 0.28f; p.slopeTipL = 0.64f; p.slopeBaseR = 0.19f; p.slopeTipR = 0.54f;
        p.bowCurve = 0.09f; p.shaftBaseW = 0.070f; p.shaftTipW = 0.008f;
        p.splitFreq = 10.0f; p.splitDepth = 0.42f; p.lacyMargin = 0.10f;
        p.asymExtL = 0.84f; p.asymExtR = 0.91f; p.tipRoundPow = 2.0f; p.iridBase = 0.06f;
    } else if (tid == 4) { // primary_flight: strong aerodynamic asymmetry + crisp distal emargination
        p.calFrac = 0.18f; p.plumFrac = 0.12f; p.barbZip = 0.95f; p.barbCount = 142.0f;
        p.slopeBaseL = 0.36f; p.slopeTipL = 0.76f; p.slopeBaseR = 0.22f; p.slopeTipR = 0.62f;
        p.bowCurve = 0.07f; p.shaftBaseW = 0.088f; p.shaftTipW = 0.011f;
        p.splitFreq = 12.0f; p.splitDepth = 0.38f; p.lacyMargin = 0.06f;
        p.asymExtL = 0.82f; p.asymExtR = 0.91f; p.tipRoundPow = 1.6f; p.iridBase = 0.04f;
    } else if (tid == 5) { // tail_sickle: deep jet-black arched plume + bounded emerald/petrol iridescence
        p.calFrac = 0.12f; p.plumFrac = 0.18f; p.barbZip = 0.89f; p.barbCount = 138.0f;
        p.slopeBaseL = 0.26f; p.slopeTipL = 0.72f; p.slopeBaseR = 0.22f; p.slopeTipR = 0.68f;
        p.bowCurve = 0.11f; p.shaftBaseW = 0.074f; p.shaftTipW = 0.008f;
        p.splitFreq = 11.5f; p.splitDepth = 0.46f; p.lacyMargin = 0.16f;
        p.asymExtL = 0.86f; p.asymExtR = 0.91f; p.tipRoundPow = 1.5f; p.iridBase = 0.92f;
    } else if (tid == 6) { // tail_rectrix: broad stiff obsidian rudder + restrained dark petrol sheen
        p.calFrac = 0.14f; p.plumFrac = 0.19f; p.barbZip = 0.93f; p.barbCount = 134.0f;
        p.slopeBaseL = 0.28f; p.slopeTipL = 0.66f; p.slopeBaseR = 0.23f; p.slopeTipR = 0.60f;
        p.bowCurve = 0.08f; p.shaftBaseW = 0.082f; p.shaftTipW = 0.010f;
        p.splitFreq = 10.5f; p.splitDepth = 0.40f; p.lacyMargin = 0.09f;
        p.asymExtL = 0.85f; p.asymExtR = 0.91f; p.tipRoundPow = 1.9f; p.iridBase = 0.34f;
    } else { // 7: semiplume_down: soft airy cottony plumulaceous down
        p.calFrac = 0.11f; p.plumFrac = 0.95f; p.barbZip = 0.05f; p.barbCount = 86.0f;
        p.slopeBaseL = 0.16f; p.slopeTipL = 0.44f; p.slopeBaseR = 0.16f; p.slopeTipR = 0.44f;
        p.bowCurve = 0.16f; p.shaftBaseW = 0.038f; p.shaftTipW = 0.004f;
        p.splitFreq = 11.0f; p.splitDepth = 0.56f; p.lacyMargin = 0.62f;
        p.asymExtL = 0.86f; p.asymExtR = 0.88f; p.tipRoundPow = 2.4f; p.iridBase = 0.00f;
    }
    return p;
}

struct FeatherSampleR7 {
    float  alpha;
    float  height;
    float  barbAO;
    float  rachis;
    float  roughness;
    float  translucency;
    float  barbAngle01;
    float  iridMask;
    float  filmVar;
    float  plumMask;
    float3 albedoLin;
};

// Non-periodic barb-aligned splits (real V-shaped natural partings running cleanly between barb groups!)
void evalBarbAlignedSplits(
    int tid, float side, float barbOriginV, float absU, float loose,
    float splitFreq, float splitDepth, float edgeExtent,
    out float splitOpen, out float splayOffset
) {
    float seedOff = float(tid) * 23.17f + (side < 0.0f ? 1.3f : 11.73f);
    // Strong non-periodic domain warp so cleft spacing is completely organic & irregular
    float warpedV = barbOriginV * splitFreq
                  + (noise1(barbOriginV * 5.2f + seedOff) - 0.5f) * 1.85f
                  + (noise1(barbOriginV * 11.7f + seedOff + 4.3f) - 0.5f) * 0.65f;
    float gId = floor(warpedV);
    float gF  = fract(warpedV);
    float r1  = hash11(gId * 13.71f + seedOff);
    float r2  = hash11(gId * 29.13f + seedOff + 4.1f);
    float r3  = hash11(gId * 47.23f + seedOff + 9.7f);

    // Macro irregular V-clefts penetrating 20%..60% inward along the exact barb direction
    float cleftCenter = 0.22f + 0.56f * r2;
    float hasMacro    = smoothstep(0.50f - loose * 0.16f, 0.72f - loose * 0.12f, r1);
    float depthMacro  = splitDepth * (0.48f + 0.88f * r3) * (1.0f + 0.35f * loose);
    float startU      = max(edgeExtent - depthMacro, 0.16f);
    float radialT     = saturate((absU - startU) / max(edgeExtent - startU, 0.04f));
    // Sharp V-wedge: narrow at inner apex, widens organically toward outer edge
    float cleftHalfW  = (0.045f + 0.115f * r3) * (0.20f + 1.05f * radialT) * lerp(1.0f, 1.55f, loose);
    float cleftDist   = abs(gF - cleftCenter) / max(cleftHalfW, 0.008f);
    float macroGap    = hasMacro * smoothstep(1.0f, 0.15f, cleftDist) * smoothstep(0.0f, 0.12f, radialT);

    // Secondary finer natural barb partings near outer 12%..32% of vane
    float wFine = barbOriginV * (splitFreq * 2.35f) + noise1(barbOriginV * 13.0f + seedOff + 17.2f) * 1.25f;
    float fId   = floor(wFine);
    float fF    = fract(wFine);
    float fr1   = hash11(fId * 19.91f + seedOff + 23.0f);
    float fr2   = hash11(fId * 37.17f + seedOff + 5.5f);
    float hasMicro   = smoothstep(0.62f - loose * 0.18f, 0.84f - loose * 0.12f, fr1);
    float depthMicro = splitDepth * 0.52f * (0.45f + 0.75f * fr2);
    float startMicro = max(edgeExtent - depthMicro, 0.24f);
    float radMicro   = saturate((absU - startMicro) / max(edgeExtent - startMicro, 0.04f));
    float microGap   = hasMicro * smoothstep(0.24f * (0.3f + 0.9f * radMicro), 0.03f, abs(fF - 0.5f))
                     * smoothstep(0.0f, 0.18f, radMicro);

    splitOpen = saturate(max(macroGap, microGap));
    float dirSign = (gF >= cleftCenter) ? 1.0f : -1.0f;
    splayOffset = dirSign * hasMacro * smoothstep(2.4f, 0.25f, cleftDist) * radialT * 0.016f;
}

// Rich photographic biological pigmentation (zero flat uniform color!)
float3 evalFamilyPigment(
    int tid, float v, float absU, float side, float edgeDist,
    float rachis, float plumZone, float bSeed, float barbProfile, float barbCoord
) {
    float barbVar   = 0.78f + 0.44f * bSeed;
    float barbFine  = 0.90f + 0.20f * fbm4(float2(v * 16.0f + float(tid) * 3.1f, absU * 12.0f));
    // Subtle daily avian growth bars across the vane
    float growthBar = 0.95f + 0.05f * sin(v * 82.0f + fbm4(float2(v * 7.0f, absU * 4.0f)) * 3.5f);
    float microMod  = barbVar * barbFine * growthBar;

    float3 col        = float3(0.10f);
    float3 rachisCol  = float3(0.28f, 0.23f, 0.18f);
    float3 calamusCol = float3(0.56f, 0.50f, 0.40f);

    if (tid == 0) {
        // contour_breast: dark smoky-gray plumulaceous base -> deep jet charcoal-black body
        // with very subtle dark blue-green metallic undertone + crisp warm copper-bronze lacing!
        float3 downCol  = float3(0.068f, 0.064f, 0.064f);
        float3 bodyCol  = float3(0.009f, 0.011f, 0.013f);
        float3 petrol   = float3(0.010f, 0.022f, 0.024f);
        float3 laceCol  = float3(0.52f, 0.165f, 0.026f);

        float bodyMix = smoothstep(0.22f, 0.42f, v);
        col = lerp(downCol, bodyCol, bodyMix);
        float sheenZone = smoothstep(0.42f, 0.68f, v) * smoothstep(0.95f, 0.70f, v) * (0.6f + 0.4f * bSeed);
        col = lerp(col, petrol, sheenZone * 0.45f);

        // Curved warm copper-bronze lacing hugging the outer border
        float laceWidth = 0.13f + 0.04f * (bSeed - 0.5f);
        float laceMask  = smoothstep(laceWidth, 0.02f, edgeDist) * smoothstep(0.42f, 0.58f, v);
        float innerRim  = smoothstep(laceWidth * 1.85f, laceWidth * 0.65f, edgeDist) * smoothstep(0.40f, 0.56f, v);
        col = lerp(col, float3(0.09f, 0.032f, 0.012f), innerRim * 0.55f);
        col = lerp(col, laceCol * (0.76f + 0.48f * bSeed), laceMask * 0.90f);
        col *= microMod;

        rachisCol = lerp(calamusCol * 0.78f, float3(0.045f, 0.038f, 0.034f), smoothstep(0.10f, 0.36f, v));
    } else if (tid == 1) {
        // neck_hackle: dark slate-gray root -> rich burnt copper-orange mid (with dark mahogany shaft-core)
        // -> luminous translucent golden-amber pointed tip + realistic warm golden-horn rachis
        float3 rootCol   = float3(0.068f, 0.064f, 0.066f);
        float3 darkCore  = float3(0.095f, 0.022f, 0.006f);
        float3 copperMid = float3(0.52f, 0.125f, 0.014f);
        float3 goldTip   = float3(0.88f, 0.48f, 0.055f);

        col = lerp(rootCol, copperMid, smoothstep(0.18f, 0.44f, v));
        // Authentic rooster hackle dark-mahogany central lance core flanking the rachis
        float lanceCore = smoothstep(0.46f, 0.06f, absU) * smoothstep(0.26f, 0.50f, v) * smoothstep(0.82f, 0.58f, v);
        col = lerp(col, darkCore, lanceCore * 0.72f);
        col = lerp(col, goldTip, smoothstep(0.54f, 0.90f, v + (1.0f - edgeDist) * 0.16f));
        float fringeGlow = smoothstep(0.20f, 0.02f, edgeDist) * smoothstep(0.36f, 0.58f, v);
        col = lerp(col, float3(0.92f, 0.56f, 0.075f), fringeGlow * 0.48f);
        col *= microMod;

        rachisCol = lerp(calamusCol, float3(0.68f, 0.36f, 0.09f), smoothstep(0.09f, 0.34f, v));
    } else if (tid == 2) {
        // saddle_hackle: dark charcoal-gray plumulaceous base -> deep fiery rust-copper -> golden-amber lacy fringe
        float3 rootCol   = float3(0.062f, 0.058f, 0.058f);
        float3 rustMid   = float3(0.42f, 0.092f, 0.012f);
        float3 amberTip  = float3(0.84f, 0.42f, 0.048f);

        col = lerp(rootCol, rustMid, smoothstep(0.20f, 0.46f, v));
        float lanceCore = smoothstep(0.40f, 0.06f, absU) * smoothstep(0.28f, 0.52f, v) * smoothstep(0.80f, 0.56f, v);
        col = lerp(col, float3(0.085f, 0.020f, 0.006f), lanceCore * 0.68f);
        col = lerp(col, amberTip, smoothstep(0.50f, 0.88f, v + (1.0f - edgeDist) * 0.22f));
        col *= microMod;

        rachisCol = lerp(calamusCol, float3(0.58f, 0.28f, 0.07f), smoothstep(0.08f, 0.36f, v));
    } else if (tid == 3) {
        // wing_covert: deep dark mahogany base -> rich glossy reddish-chestnut body with barb micro-variation
        float3 downCol   = float3(0.068f, 0.036f, 0.024f);
        float3 mahogCol  = float3(0.075f, 0.016f, 0.007f);
        float3 chestCol  = float3(0.29f, 0.055f, 0.012f);
        float3 russetTip = float3(0.38f, 0.092f, 0.020f);

        col = lerp(downCol, mahogCol, smoothstep(0.14f, 0.30f, v));
        col = lerp(col, chestCol, smoothstep(0.28f, 0.62f, v));
        col = lerp(col, russetTip, smoothstep(0.66f, 0.94f, v) * (0.55f + 0.45f * bSeed));
        float leadBand = (side < 0.0f) ? smoothstep(0.30f, 0.85f, absU) * 0.34f : 0.0f;
        col *= (1.0f - leadBand) * microMod;

        rachisCol = lerp(calamusCol * 0.88f, float3(0.11f, 0.036f, 0.014f), smoothstep(0.12f, 0.40f, v));
    } else if (tid == 4) {
        // primary_flight: strong asymmetric melanin — warm dark bronze-chestnut leading edge,
        // deep charcoal-umber trailing web, melanized dark distal wingtip
        float3 downCol   = float3(0.085f, 0.078f, 0.072f);
        float3 trailWeb  = float3(0.028f, 0.023f, 0.020f);
        float3 leadWeb   = float3(0.145f, 0.062f, 0.022f);
        float3 tipDark   = float3(0.014f, 0.013f, 0.013f);

        float sideBlend = smoothstep(-0.08f, 0.08f, side);
        float3 vaneBase = lerp(leadWeb, trailWeb, sideBlend);
        float leadRim = (side < 0.0f) ? smoothstep(0.32f, 0.04f, edgeDist) * smoothstep(0.20f, 0.72f, v) : 0.0f;
        vaneBase = lerp(vaneBase, float3(0.28f, 0.125f, 0.040f), leadRim * 0.58f);
        col = lerp(downCol, vaneBase, smoothstep(0.14f, 0.28f, v));
        col = lerp(col, tipDark, smoothstep(0.72f, 0.96f, v) * 0.72f);
        col *= microMod;

        rachisCol = lerp(float3(0.64f, 0.58f, 0.48f), float3(0.10f, 0.08f, 0.065f), smoothstep(0.18f, 0.66f, v));
    } else if (tid == 5) {
        // tail_sickle: dark charcoal-gray root -> deep jet-black body (iridescence driven purely by specular!)
        float3 downCol = float3(0.062f, 0.060f, 0.062f);
        float3 jetCol  = float3(0.009f, 0.013f, 0.012f);

        col = lerp(downCol, jetCol, smoothstep(0.12f, 0.30f, v));
        col *= (0.86f + 0.28f * bSeed) * growthBar;

        rachisCol = lerp(calamusCol * 0.68f, float3(0.022f, 0.022f, 0.024f), smoothstep(0.12f, 0.36f, v));
    } else if (tid == 6) {
        // tail_rectrix: deep obsidian-charcoal structural rudder
        float3 downCol = float3(0.074f, 0.068f, 0.064f);
        float3 obsCol  = float3(0.015f, 0.016f, 0.018f);

        col = lerp(downCol, obsCol, smoothstep(0.14f, 0.32f, v));
        col *= microMod;

        rachisCol = lerp(calamusCol * 0.72f, float3(0.036f, 0.033f, 0.032f), smoothstep(0.14f, 0.42f, v));
    } else {
        // 7: semiplume_down: soft smoky-gray base -> warm creamy buff-ivory wispy tips
        float3 rootGray = float3(0.13f, 0.125f, 0.12f);
        float3 midTaupe = float3(0.28f, 0.25f, 0.21f);
        float3 tipIvory = float3(0.54f, 0.48f, 0.40f);

        col = lerp(rootGray, midTaupe, smoothstep(0.12f, 0.52f, v));
        col = lerp(col, tipIvory, smoothstep(0.48f, 0.94f, v + (1.0f - edgeDist) * 0.18f));
        col *= (0.88f + 0.24f * bSeed);

        rachisCol = lerp(float3(0.46f, 0.42f, 0.36f), float3(0.32f, 0.28f, 0.24f), v);
    }

    // Subtle micro-contrast in inter-barb valleys (softer on fluffy down!)
    float valleyDark = (tid == 7) ? lerp(0.88f, 1.04f, barbProfile) : lerp(0.74f, 1.08f, barbProfile);
    col *= valleyDark;

    // Clean cylindrical rachis with subtle dorsal pith highlight
    float pithLine = smoothstep(0.35f, 0.0f, absU / max(0.012f, 1e-4f)) * smoothstep(0.92f, 0.14f, v);
    float3 finalRachis = rachisCol * (1.0f + 0.18f * pithLine);
    return lerp(col, finalRachis, rachis);
}

FeatherSampleR7 evalFeatherR7(int tid, float2 uv) {
    FeatherFamilyParams p = getFamilyParams(tid);
    float absU = abs(uv.x);
    float side = (uv.x >= 0.0f) ? 1.0f : -1.0f;
    float v    = clamp(uv.y, 0.0f, 1.0f);

    // 1. Crisp 3D Tapered Calamus -> Rachis Quill (cleanly overrides barbs!)
    float shaftHalfW = lerp(p.shaftBaseW, p.shaftTipW, pow(v, 0.68f));
    float calFlare   = 1.0f + 0.18f * smoothstep(p.calFrac + 0.02f, 0.0f, v);
    shaftHalfW *= calFlare;
    float rDist      = absU / max(shaftHalfW, 1e-4f);
    float rachis     = smoothstep(1.06f, 0.78f, rDist) * smoothstep(0.992f, 0.940f, v);
    float rCyl       = sqrt(max(1.0f - min(rDist * rDist, 1.0f), 0.0f));
    float pithGroove = 1.0f - 0.06f * exp(-rDist * rDist * 20.0f) * smoothstep(0.08f, 0.30f, v);
    float rachisH    = rCyl * pithGroove * lerp(1.00f, 0.28f, pow(v, 0.85f));

    // 2. Variable Barb Angle (Root -> Tip) + Side Asymmetry
    float slopeBase   = (side < 0.0f) ? p.slopeBaseL : p.slopeBaseR;
    float slopeTip    = (side < 0.0f) ? p.slopeTipL  : p.slopeTipR;
    float slope       = lerp(slopeBase, slopeTip, pow(v, 0.80f));
    float barbOriginV = v - absU * slope - absU * absU * p.bowCurve;

    float dVdU         = slope + 2.0f * absU * p.bowCurve;
    float barbAngleRad = atan2(1.0f, max(dVdU, 0.05f));

    // 3. Plumulaceous basal zone vs interlocked pennaceous zone
    float plumZone = smoothstep(p.plumFrac + 0.10f, max(p.plumFrac - 0.14f, 0.0f), v);
    float loose    = saturate((1.0f - p.barbZip) * 0.92f + plumZone * 0.92f);

    // 4. Organic Rounded/Pointed Outer Extent + Barb-Aligned Splits
    // Rounded dome curve at apex so broad feathers (contour_breast, wing_covert, down) NEVER flatten at top!
    float apexRound = pow(saturate((v - 0.72f) / 0.28f), p.tipRoundPow);
    float baseExtent = ((side < 0.0f) ? p.asymExtL : p.asymExtR) * (1.0f - 0.58f * apexRound);
    float edgeWave   = (fbm4(float2(barbOriginV * 6.8f + float(tid) * 4.3f, side * 3.1f)) - 0.5f) * 0.070f;
    float edgeExtent = clamp(baseExtent + edgeWave, 0.22f, 0.95f);

    float splitOpen = 0.0f, splayOff = 0.0f;
    evalBarbAlignedSplits(tid, side, barbOriginV, absU, loose, p.splitFreq, p.splitDepth, edgeExtent, splitOpen, splayOff);

    // 5. Individual Barb Filaments (Nyquist-safe for zero moire at 2048px!)
    float curlScale = 0.0040f + 0.044f * loose * smoothstep(0.05f, 0.65f, absU);
    float curlWarp  = (fbm4(float2(barbOriginV * 13.0f + float(tid) * 5.7f, uv.x * 4.8f)) - 0.5f) * curlScale;
    float bPhase    = (barbOriginV + curlWarp + splayOff) * p.barbCount;
    float barbId    = floor(bPhase);
    float barbF     = fract(bPhase);
    float bSeed     = hash21(float2(barbId + float(tid) * 173.0f, side * 23.7f));

    float tipThinFactor = smoothstep(edgeExtent, edgeExtent - 0.22f, absU);
    float barbHalfW = lerp(0.43f, 0.24f, loose) * (0.84f + 0.32f * bSeed) * lerp(0.64f, 1.0f, tipThinFactor);
    float bDist     = abs(barbF - 0.5f) / max(barbHalfW, 0.07f);
    float barbCyl   = sqrt(max(1.0f - min(bDist * bDist, 1.0f), 0.0f));

    // Secondary soft crossing plumulaceous wisps (cottony airy fluff)
    float wispPhase = (barbOriginV * 1.15f + (fbm4(float2(barbOriginV * 18.0f + 9.1f, uv.x * 6.5f)) - 0.5f) * 0.060f) * (p.barbCount * 0.74f);
    float wispF     = fract(wispPhase);
    float wispSeed  = hash21(float2(floor(wispPhase) + float(tid) * 97.0f, side * 11.3f));
    float wispDist  = abs(wispF - 0.5f) / max(0.22f * (0.78f + 0.44f * wispSeed), 0.06f);
    float wispCyl   = sqrt(max(1.0f - min(wispDist * wispDist, 1.0f), 0.0f)) * loose * smoothstep(0.14f, 0.52f, loose);

    // Nyquist-safe fine barbule cross-microtexture (zero moire!)
    float barbuleWave = 0.5f + 0.5f * sin(absU * 76.0f + barbOriginV * 28.0f + barbId * 1.37f);
    float barbuleWeb  = lerp(0.90f, 1.0f, barbuleWave) * (1.0f - loose * 0.85f);

    // 6. Per-Barb Length Variation & Smooth Organic Apex
    float barbLenJitter = (bSeed - 0.5f) * (0.045f + 0.14f * loose + 0.10f * p.lacyMargin);
    float effEdge = edgeExtent + barbLenJitter;
    float tipFade = smoothstep(0.992f, 0.90f, v + absU * 0.08f + (1.0f - bSeed) * 0.045f);
    float calMask = smoothstep(p.calFrac - 0.012f, p.calFrac + 0.032f, v);
    float edgeDist = saturate((effEdge - absU) / max(effEdge, 0.1f));
    float marginSoft = smoothstep(0.0f, 0.036f, effEdge - absU) * tipFade * calMask;

    // 7. Coverage Alpha: silky separated barbs at margins/fluff + crisp V-cleft splits
    float lacyZone = smoothstep(p.lacyMargin + 0.08f, 0.0f, edgeDist) * (0.35f + 0.65f * p.lacyMargin / 0.35f);
    float gapOpen  = saturate(loose * 0.86f + lacyZone * 0.80f + smoothstep(0.14f, 0.0f, edgeDist) * 0.85f);
    float filamentMask = smoothstep(0.04f, 0.34f, max(barbCyl, wispCyl * 0.92f));
    float vaneAlpha = marginSoft * lerp(1.0f, filamentMask, gapOpen) * (1.0f - splitOpen * 0.98f);
    float alpha = saturate(max(vaneAlpha, rachis));

    // 8. Combined 3D Micro-Heightfield (rachis cleanly overrides barbs!)
    float combBarb = max(barbCyl * (0.90f + 0.10f * barbuleWave), wispCyl * 0.78f);
    float vaneH    = (0.14f + 0.52f * combBarb * barbuleWeb) * marginSoft * (1.0f - splitOpen * 0.90f);
    float height   = lerp(vaneH, rachisH, rachis);

    // 9. Micro-AO (deep barb crevices on pennaceous feathers, soft airy self-shadowing on down!)
    float rachisCrevice = 1.0f - 0.32f * exp(-pow((rDist - 1.22f) * 2.4f, 2.0f)) * calMask;
    float barbCrevice   = (tid == 7) ? lerp(0.74f, 1.0f, pow(combBarb, 0.60f))
                                     : lerp(0.42f, 1.0f, pow(combBarb, 0.68f));
    float barbAO        = lerp(barbCrevice * rachisCrevice, 1.0f, rachis * 0.92f)
                        * lerp(0.76f, 1.0f, smoothstep(0.0f, 0.30f, v));

    // 10. Directional Roughness
    float vaneRough   = lerp(0.36f, 0.86f, loose) + (1.0f - combBarb) * 0.10f + (bSeed - 0.5f) * 0.05f;
    float rachisRough = lerp(0.20f, 0.32f, v);
    float roughness   = clamp(lerp(vaneRough, rachisRough, rachis), 0.18f, 0.95f);

    // 11. Translucency
    float tipTrans  = smoothstep(0.54f, 0.95f, v) * ((tid == 1 || tid == 2) ? 0.72f : 0.28f);
    float edgeTrans = smoothstep(0.30f, 0.0f, edgeDist) * 0.54f;
    float translucency = saturate((0.10f + tipTrans + edgeTrans + loose * 0.56f) * (1.0f - rachis * 0.88f));
    translucency = max(translucency, rachis * smoothstep(p.calFrac + 0.04f, 0.0f, v) * 0.26f);

    // 12. Iridescence Mask & Per-Barb Film Thickness Variation
    float iridMask = p.iridBase * (1.0f - rachis) * (1.0f - plumZone * 0.94f)
                   * smoothstep(0.24f, 0.54f, v) * (0.72f + 0.28f * combBarb);
    float filmVar  = saturate(0.5f + (bSeed - 0.5f) * 0.48f + (v - 0.5f) * 0.32f + (absU - 0.4f) * 0.20f);

    // 13. Biological Pigmentation
    float3 albedoLin = evalFamilyPigment(tid, v, absU, side, edgeDist, rachis, plumZone, bSeed, combBarb, barbOriginV);

    FeatherSampleR7 s;
    s.alpha        = alpha;
    s.height       = height;
    s.barbAO       = saturate(barbAO);
    s.rachis       = rachis;
    s.roughness    = roughness;
    s.translucency = translucency;
    s.barbAngle01  = saturate(barbAngleRad / PI);
    s.iridMask     = saturate(iridMask);
    s.filmVar      = filmVar;
    s.plumMask     = plumZone;
    s.albedoLin    = albedoLin;
    return s;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_bake_feather_atlas_r7(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 2048u || tid.y >= 2048u) return;

    int col   = int(tid.x / 512u);
    int row   = int(tid.y / 1024u);
    int famId = row * 4 + col;

    float2 cellUV = float2((float(tid.x % 512u) + 0.5f) / 512.0f,
                           (float(tid.y % 1024u) + 0.5f) / 1024.0f);
    float2 uv = float2(cellUV.x * 2.0f - 1.0f, cellUV.y);

    FeatherSampleR7 c = evalFeatherR7(famId, uv);

    float du = 2.0f / 512.0f;
    float dv = 1.0f / 1024.0f;
    FeatherSampleR7 px = evalFeatherR7(famId, uv + float2(du, 0.0f));
    FeatherSampleR7 nx = evalFeatherR7(famId, uv - float2(du, 0.0f));
    FeatherSampleR7 py = evalFeatherR7(famId, uv + float2(0.0f, dv));
    FeatherSampleR7 ny = evalFeatherR7(famId, uv - float2(0.0f, dv));

    float dHdu = (px.height - nx.height) * 0.5f;
    float dHdv = (py.height - ny.height) * 0.5f;
    float nStrength = lerp((famId == 7) ? 2.6f : 4.6f, 6.8f, c.rachis);
    float3 tNormal = normalize(float3(-dHdu * nStrength, -dHdv * nStrength, 1.0f));

    gAtlasAlbAlpha[tid.xy]     = float4(linearToSRGB(c.albedoLin), c.alpha);
    gAtlasNormalHeight[tid.xy] = float4(tNormal * 0.5f + 0.5f, c.height);
    gAtlasRMA[tid.xy]          = float4(c.roughness, c.barbAO, c.translucency, c.rachis);
    gAtlasBarbMeta[tid.xy]     = float4(c.barbAngle01, c.iridMask, c.filmVar, c.plumMask);
}
