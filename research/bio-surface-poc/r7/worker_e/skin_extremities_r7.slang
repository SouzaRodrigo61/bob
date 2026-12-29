// ============================================================================
// AETHERA BIO-SURFACE R7 — Worker E (Gate G4):
// Startup GPU-Baked 2048x2048 Skin & Extremities Atlas + PBR/SSS/Cornea/Feather Shader
// Cross-API validated via `slangc` -> Metal MSL & Vulkan SPIR-V.
// Zero external textures at runtime, zero Ray Tracing. License: MIT.
// ============================================================================

static const float PI     = 3.14159265359f;
static const float TWO_PI = 6.28318530718f;
static const float INV_PI = 0.31830988618f;
static const float EPS    = 1e-5f;

// ============================================================================
// PART 1: STARTUP GPU-BAKED 2048x2048 SKIN & EXTREMITIES ATLAS (COMPUTE)
//   Q0 (0..1023,    0..1023)    : Comb/Wattle/Face Micro-Papillae (0.3-0.8mm)
//   Q1 (1024..2047, 0..1023)    : Anterior Tarsus & Toe Overlapping Scutella
//   Q2 (0..1023,    1024..2047) : Lateral/Rear/Plantar Pebbled Reticulate Scales
//   Q3 (1024..2047, 1024..2047) : Keratin Horn (Beak / Spur / Claws)
// ============================================================================

[[vk::binding(0, 1)]] RWTexture2D<float4> gBakeAlb;        // RGB = sRGB albedo, A = dust/crevice mask
[[vk::binding(1, 1)]] RWTexture2D<float4> gBakeNormHeight; // RGB = tangent normal [0..1], A = height
[[vk::binding(2, 1)]] RWTexture2D<float4> gBakeRMA;        // R = roughness, G = micro-AO, B = SSS, A = moisture

float hash21(float2 p) {
    p = fract(p * float2(127.1f, 311.7f));
    p += dot(p, p + 34.53f);
    return fract(p.x * p.y);
}

float2 hash22(float2 p) {
    float3 p3 = fract(float3(p.xyx) * float3(0.1031f, 0.1030f, 0.0973f));
    p3 += dot(p3, p3.yzx + 33.33f);
    return fract((p3.xx + p3.yz) * p3.zy);
}

float noise2Tile(float2 p, float period) {
    float2 i = floor(p);
    float2 f = fract(p);
    float2 u = f * f * (3.0f - 2.0f * f);
    float2 i00 = fmod(i + float2(0.0f, 0.0f) + period, period);
    float2 i10 = fmod(i + float2(1.0f, 0.0f) + period, period);
    float2 i01 = fmod(i + float2(0.0f, 1.0f) + period, period);
    float2 i11 = fmod(i + float2(1.0f, 1.0f) + period, period);
    return lerp(lerp(hash21(i00), hash21(i10), u.x),
                lerp(hash21(i01), hash21(i11), u.x), u.y);
}

float fbm4Tile(float2 uv, float baseFreq) {
    float s = 0.0f, a = 0.5f, f = baseFreq;
    for (int i = 0; i < 4; ++i) {
        s += a * noise2Tile(uv * f, f);
        f *= 2.0f;
        a *= 0.5f;
    }
    return s;
}

// Tileable Voronoi returning (f1 = dist to nearest, edgeDist = f2 - f1, cellId)
float3 voronoiTile(float2 uv, float2 freq, float jitter) {
    float2 p = uv * freq;
    float2 n = floor(p);
    float2 f = fract(p);
    float d1 = 8.0f, d2 = 8.0f;
    float2 bestCell = float2(0.0f);
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            float2 g = float2(float(i), float(j));
            float2 cell = fmod(n + g + freq, freq);
            float2 o = 0.5f + (hash22(cell) - 0.5f) * jitter;
            float2 r = g + o - f;
            float d = dot(r, r);
            if (d < d1) {
                d2 = d1;
                d1 = d;
                bestCell = cell;
            } else if (d < d2) {
                d2 = d;
            }
        }
    }
    float s1 = sqrt(d1);
    float s2 = sqrt(d2);
    return float3(s1, s2 - s1, hash21(bestCell));
}

float3 linearToSRGB(float3 c) {
    c = max(c, float3(0.0f));
    float3 lo = c * 12.92f;
    float3 hi = 1.055f * pow(c, float3(1.0f / 2.4f)) - 0.055f;
    return lerp(lo, hi, step(float3(0.0031308f), c));
}

float3 srgbToLinear(float3 c) {
    c = max(c, float3(0.0f));
    float3 lo = c / 12.92f;
    float3 hi = pow((c + 0.055f) / 1.055f, float3(2.4f));
    return lerp(lo, hi, step(float3(0.04045f), c));
}

// --- Quadrant 0: Comb/Wattle/Facial Skin Micro-Papillae (0.3-0.8mm) ---
float evalPapillaHeight(float2 uv, out float poreMask, out float cellVar) {
    // Organic domain warp so papilla clusters look biological, never grid-like
    float2 warp = float2(fbm4Tile(uv + float2(0.13f, 0.27f), 6.0f) - 0.5f,
                         fbm4Tile(uv + float2(0.71f, 0.53f), 6.0f) - 0.5f) * 0.032f;
    float2 wuv = fract(uv + warp);

    // Primary granular papillae (~0.55mm bumps)
    float3 v1 = voronoiTile(wuv, float2(38.0f, 38.0f), 0.86f);
    // Secondary fine sub-papillae (~0.25mm skin grain)
    float3 v2 = voronoiTile(wuv, float2(86.0f, 86.0f), 0.82f);
    // Macro fleshy creases/folds
    float macroFold = fbm4Tile(uv, 8.0f);

    float dome1 = smoothstep(0.02f, 0.34f, v1.y) * (1.0f - 0.45f * v1.x);
    float dome2 = smoothstep(0.02f, 0.30f, v2.y) * (1.0f - 0.40f * v2.x);

    // Fine dermal pores tucked in troughs between papillae
    poreMask = smoothstep(0.14f, 0.01f, v1.y) * smoothstep(0.35f, 0.75f, hash21(floor(wuv * 38.0f)));
    cellVar = v1.z;

    float h = 0.56f * dome1 + 0.24f * dome2 + 0.20f * macroFold - 0.16f * poreMask;
    return saturate(h);
}

// --- Quadrant 1: Anterior Tarsus & Toe Overlapping Broad Scutella ---
// Two interlocking columns of wide, gently domed, imbricated avian scales!
float evalScutellaHeight(float2 uv, out float creviceMask, out float cellVar, out float edgeBevel) {
    // Subtle organic warp so columns aren't machine-stamped
    float wx = (fbm4Tile(uv, 6.0f) - 0.5f) * 0.025f;
    float wy = (fbm4Tile(uv + float2(0.41f, 0.19f), 6.0f) - 0.5f) * 0.018f;
    float2 p = float2(fract(uv.x + wx), fract(uv.y + wy));

    // 2 interlocking columns across tile X, 12 overlapping rows down tile Y
    float colF = p.x * 2.0f;
    float colId = floor(colF);
    float colU  = fract(colF); // 0..1 across one scute column

    // Stagger odd column by 0.5 row (interlocking central zigzag seam just like ref_chicken_tarsus.jpg!)
    float rowShift = (colId > 0.5f) ? 0.5f : 0.0f;
    float rowF = p.y * 12.0f + rowShift;
    float rowId = floor(rowF);
    float rowV  = fract(rowF); // 0 = upper base tucked under previous scute, 1 = lower overlapping lip

    // Curved lower lip (shield/arch shape)
    float arch = 0.14f * (1.0f - pow(2.0f * colU - 1.0f, 2.0f));
    float vArch = fract(rowV - arch);
    float rIdAdj = rowId - floor(rowV - arch);

    // Distance to lateral scute seam & lower overlapping lip
    float sideEdge = min(colU, 1.0f - colU);
    float lipEdge  = 1.0f - vArch;
    float topTuck  = vArch;

    // Smoothly domed 3D scute profile (thickest toward lower overlapping lip, tucked softly under above)
    float domeX = smoothstep(0.0f, 0.16f, sideEdge);
    float domeY = smoothstep(0.0f, 0.18f, topTuck) * smoothstep(0.0f, 0.11f, lipEdge);
    float imbricateRamp = lerp(0.55f, 1.00f, pow(vArch, 0.65f));
    float dome = domeX * domeY * imbricateRamp;

    // Fine keratin surface micro-wrinkles inside each scute
    float microGrain = (fbm4Tile(uv * float2(1.0f, 2.0f), 24.0f) - 0.5f) * 0.06f;

    // Soft natural crevice (for subtle earthy dust, NEVER harsh black comic lines!)
    float seamX = smoothstep(0.11f, 0.00f, sideEdge);
    float seamY = smoothstep(0.10f, 0.00f, lipEdge) + smoothstep(0.12f, 0.00f, topTuck) * 0.7f;
    creviceMask = saturate(max(seamX, seamY));
    edgeBevel   = smoothstep(0.02f, 0.16f, lipEdge) * smoothstep(0.24f, 0.10f, lipEdge);
    cellVar     = hash21(float2(colId, fmod(rIdAdj + 24.0f, 12.0f)));

    return saturate(0.18f + 0.76f * dome + microGrain);
}

// --- Quadrant 2: Lateral / Posterior / Plantar Pebbled Reticulate Scales ---
float evalReticulateHeight(float2 uv, out float creviceMask, out float cellVar) {
    float2 warp = float2(fbm4Tile(uv, 8.0f) - 0.5f, fbm4Tile(uv + float2(0.37f, 0.61f), 8.0f) - 0.5f) * 0.022f;
    float2 wuv = fract(uv + warp);

    // Small organic polygonal pebbled granules (matching sides & back of ref_chicken_tarsus.jpg!)
    float3 v1 = voronoiTile(wuv, float2(22.0f, 26.0f), 0.88f);
    float3 v2 = voronoiTile(wuv, float2(48.0f, 52.0f), 0.80f);

    float pebble = smoothstep(0.02f, 0.24f, v1.y) * (1.0f - 0.35f * v1.x);
    float subTex = (v2.y * 0.08f) + (fbm4Tile(uv, 20.0f) - 0.5f) * 0.05f;
    creviceMask = smoothstep(0.16f, 0.01f, v1.y);
    cellVar = v1.z;

    return saturate(0.20f + 0.74f * pebble + subTex);
}

// --- Quadrant 3: Keratin Horn (Beak / Spur / Claws) ---
float evalKeratinHeight(float2 uv, out float wearMask, out float ringMask) {
    // Fine longitudinal keratin striations along U
    float stria1 = fbm4Tile(float2(uv.x * 0.5f, uv.y), 16.0f);
    float stria2 = noise2Tile(float2(uv.x * 8.0f, uv.y * 64.0f), 64.0f);
    // Subtle transverse growth bands along U
    float rings  = 0.5f + 0.5f * sin(uv.x * TWO_PI * 10.0f + fbm4Tile(uv, 6.0f) * 3.0f);
    // Fine micro-scratches / wear
    float scratch = smoothstep(0.76f, 0.94f, noise2Tile(float2(uv.x * 32.0f, uv.y * 12.0f), 32.0f));
    wearMask = scratch;
    ringMask = rings;
    return saturate(0.45f + 0.24f * stria1 + 0.16f * stria2 + 0.08f * rings - 0.12f * scratch);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_bake_skin_atlas_r7(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 2048u || tid.y >= 2048u) return;

    int qx = (tid.x >= 1024u) ? 1 : 0;
    int qy = (tid.y >= 1024u) ? 1 : 0;
    int quad = qy * 2 + qx;

    float2 localPx = float2(float(tid.x & 1023u), float(tid.y & 1023u));
    float2 uv = (localPx + 0.5f) / 1024.0f;
    float eps = 1.0f / 1024.0f;

    float hC = 0.5f, hX = 0.5f, hY = 0.5f;
    float3 albLin = float3(0.5f);
    float rough = 0.5f;
    float ao = 1.0f;
    float sss = 0.0f;
    float moist = 0.0f;
    float dust = 0.0f;
    float normalScale = 3.0f;

    if (quad == 0) {
        // Q0: Comb / Wattle / Facial Skin Micro-Papillae (0.3-0.8mm metric)
        float pore, cVar, dp, dc;
        hC = evalPapillaHeight(uv, pore, cVar);
        hX = evalPapillaHeight(fract(uv + float2(eps, 0.0f)), dp, dc);
        hY = evalPapillaHeight(fract(uv + float2(0.0f, eps)), dp, dc);
        normalScale = 4.2f;

        // Vascular color variation: deep blood-red in troughs/pores, vibrant crimson-carmine on papilla crests
        float macroVasc = fbm4Tile(uv, 6.0f);
        float3 deepBlood = float3(0.18f, 0.008f, 0.010f);
        float3 carmine   = float3(0.58f, 0.022f, 0.022f);
        float3 warmPeak  = float3(0.74f, 0.045f, 0.036f);
        albLin = lerp(deepBlood, carmine, smoothstep(0.16f, 0.70f, hC));
        albLin = lerp(albLin, warmPeak, smoothstep(0.64f, 0.96f, hC) * (0.45f + 0.55f * macroVasc));
        albLin *= (0.90f + 0.16f * cVar);
        albLin = lerp(albLin, deepBlood * 0.65f, pore * 0.6f);

        // Variable moist roughness (0.20..0.42): smoother glistening papilla tops, slightly rougher pores
        rough = clamp(lerp(0.41f, 0.21f, smoothstep(0.25f, 0.88f, hC)) + (cVar - 0.5f) * 0.04f, 0.20f, 0.42f);
        ao    = clamp(lerp(0.56f, 1.00f, smoothstep(0.12f, 0.68f, hC)) * (1.0f - 0.22f * pore), 0.40f, 1.0f);
        sss   = 0.85f;
        moist = smoothstep(0.40f, 0.90f, hC);
        dust  = pore;
    } else if (quad == 1) {
        // Q1: Anterior Tarsus & Dorsal Toe Broad Overlapping Scutella
        float crev, cVar, bevel, dc, dv, db;
        hC = evalScutellaHeight(uv, crev, cVar, bevel);
        hX = evalScutellaHeight(fract(uv + float2(eps, 0.0f)), dc, dv, db);
        hY = evalScutellaHeight(fract(uv + float2(0.0f, eps)), dc, dv, db);
        normalScale = 5.5f;

        // Warm translucent yellow-ochre avian keratin scutes + pale translucent overlapping edge
        // + subtle warm earthy dust in crevices (ZERO cartoon black outlines!)
        float3 scuteCore   = float3(0.66f, 0.40f, 0.11f) * (0.88f + 0.22f * cVar);
        float3 scuteEdge   = float3(0.84f, 0.68f, 0.38f); // pale keratin lip
        float3 creviceDust = float3(0.28f, 0.20f, 0.12f); // soft earthy soil/dust (NOT black!)
        albLin = lerp(scuteCore, scuteEdge, bevel * 0.58f);
        albLin = lerp(albLin, creviceDust, crev * 0.74f);

        rough = clamp(lerp(0.34f, 0.72f, crev) + (cVar - 0.5f) * 0.06f, 0.28f, 0.78f);
        ao    = clamp(lerp(1.00f, 0.58f, crev), 0.50f, 1.0f);
        sss   = 0.22f * (1.0f - crev);
        moist = 0.25f * (1.0f - crev);
        dust  = crev;
    } else if (quad == 2) {
        // Q2: Lateral / Posterior / Plantar Pebbled Reticulate Scales
        float crev, cVar, dc, dv;
        hC = evalReticulateHeight(uv, crev, cVar);
        hX = evalReticulateHeight(fract(uv + float2(eps, 0.0f)), dc, dv);
        hY = evalReticulateHeight(fract(uv + float2(0.0f, eps)), dc, dv);
        normalScale = 4.8f;

        // Slightly warmer, dustier pebbled scales matching sides/back of ref_chicken_tarsus.jpg
        float3 pebbleCol = lerp(float3(0.54f, 0.36f, 0.16f), float3(0.68f, 0.49f, 0.24f), cVar);
        float3 grooveDust = float3(0.30f, 0.22f, 0.15f); // soft earthy groove, zero black lines
        albLin = lerp(pebbleCol, grooveDust, crev * 0.72f);

        rough = clamp(lerp(0.46f, 0.80f, crev) + (cVar - 0.5f) * 0.06f, 0.38f, 0.84f);
        ao    = clamp(lerp(1.00f, 0.54f, crev), 0.48f, 1.0f);
        sss   = 0.18f * (1.0f - crev);
        moist = 0.12f * (1.0f - crev);
        dust  = crev;
    } else {
        // Q3: Keratin Horn (Beak / Spur / Claws)
        float wear, rings, dw, dr;
        hC = evalKeratinHeight(uv, wear, rings);
        hX = evalKeratinHeight(fract(uv + float2(eps, 0.0f)), dw, dr);
        hY = evalKeratinHeight(fract(uv + float2(0.0f, eps)), dw, dr);
        normalScale = 2.6f;

        float3 hornBase = lerp(float3(0.52f, 0.43f, 0.29f), float3(0.64f, 0.54f, 0.38f), rings * 0.5f + hC * 0.5f);
        albLin = lerp(hornBase, float3(0.72f, 0.65f, 0.52f), wear * 0.45f);
        rough  = clamp(lerp(0.32f, 0.58f, wear * 0.6f + (1.0f - hC) * 0.4f), 0.26f, 0.64f);
        ao     = clamp(0.86f + 0.14f * hC, 0.78f, 1.0f);
        sss    = 0.12f;
        moist  = 0.20f;
        dust   = wear;
    }

    float dHx = (hX - hC) * normalScale;
    float dHy = (hY - hC) * normalScale;
    float3 tNrm = normalize(float3(-dHx, -dHy, 1.0f));

    gBakeAlb[tid.xy]        = float4(linearToSRGB(albLin), dust);
    gBakeNormHeight[tid.xy] = float4(tNrm * 0.5f + 0.5f, hC);
    gBakeRMA[tid.xy]        = float4(rough, ao, sss, moist);
}

// ============================================================================
// PART 2: MAIN RENDER + SHADOW + CORNEA PASSES (2048 PCF + AgX + Studio IBL)
// ============================================================================

struct VertexR7 {
    float4 pos_u;        // xyz pos, w = u
    float4 normal_v;     // xyz normal, w = v
    float4 tangent_mat;  // xyz tangent, w = materialId
    float4 color_extra;  // rgb base tint, w = extra param
    float4 meta;         // x = param, y = AO hint, z = sub-region, w = extra2
};

struct FrameUniformsR7E {
    float4x4 viewProj;
    float4x4 lightViewProj;
    float4   camPos_mode;    // xyz = camPos, w = mode (0=head/feet neutral studio)
    float4   keyDir_int;     // xyz = key light dir (to light), w = intensity
    float4   fillDir_int;    // xyz = fill light dir, w = intensity
    float4   rimDir_int;     // xyz = rim/back light dir, w = intensity
    float4   studioParams;   // x = envInt, y = exposure, z = shadowBias, w = time/unused
};

[[vk::binding(0, 0)]] ConstantBuffer<FrameUniformsR7E> gFrame;
[[vk::binding(1, 0)]] StructuredBuffer<VertexR7> gVertices;
[[vk::binding(2, 0)]] Texture2D<float4> gSkinAlb;
[[vk::binding(3, 0)]] Texture2D<float4> gSkinNormHeight;
[[vk::binding(4, 0)]] Texture2D<float4> gSkinRMA;
[[vk::binding(5, 0)]] Texture2D<float4> gFeatherAlb;
[[vk::binding(6, 0)]] Texture2D<float4> gFeatherNormHeight;
[[vk::binding(7, 0)]] Texture2D<float4> gFeatherRMA;
[[vk::binding(8, 0)]] Texture2D<float>  gShadowMap;
[[vk::binding(9, 0)]] SamplerState gAnisoSampler;
[[vk::binding(10, 0)]] SamplerState gShadowSampler;

struct VSOut {
    float4 clipPos     : SV_Position;
    float3 worldPos    : TEXCOORD0;
    float3 worldNormal : TEXCOORD1;
    float3 worldTang   : TEXCOORD2;
    float4 uv_mat_ext  : TEXCOORD3; // x=u, y=v, z=matId, w=extra
    float4 color_ao    : TEXCOORD4; // rgb=tint, a=aoHint
    float4 meta        : TEXCOORD5; // x, y, z, w
    float4 shadowPos   : TEXCOORD6;
};

float3 safeNormalize(float3 v, float3 fb) {
    float l2 = dot(v, v);
    return (l2 > 1e-10f) ? (v * rsqrt(l2)) : fb;
}

// Quadrant-wrapped UV sampling inside our 2048x2048 2x2 Skin Atlas (with 2-texel margin for mip safety)
float2 skinQuadUV(float2 uv, int quad) {
    float2 f = fract(uv);
    float2 pad = float2(2.0f / 1024.0f);
    float2 qUV = lerp(pad, 1.0f - pad, f);
    float2 off = float2(((quad & 1) != 0) ? 0.5f : 0.0f, (quad >= 2) ? 0.5f : 0.0f);
    return off + qUV * 0.5f;
}

// Feather Atlas UV mapping (matches Worker B's 4x2 512x1024 tile layout in 2048x2048!)
float2 featherTileUV(float uSigned, float v, int tid) {
    int col = tid & 3;
    int row = (tid >> 2) & 1;
    float lu = saturate(uSigned * 0.5f + 0.5f);
    float lv = saturate(v);
    return float2((float(col) + lu) * 0.25f, (float(row) + lv) * 0.5f);
}

// Troy Sobotka AgX Punchy Filmic Tonemapper
float3 agxContrastApprox(float3 x) {
    float3 x2 = x * x, x4 = x2 * x2;
    return + 15.5f * x4 * x2 - 40.14f * x4 * x + 31.96f * x4
           - 6.868f * x2 * x + 0.4298f * x2 + 0.1191f * x - 0.00232f;
}

float3 tonemapAgX(float3 val) {
    float3x3 agxMat = float3x3(
        0.84247906f, 0.07843360f, 0.07922375f,
        0.04232824f, 0.87846864f, 0.07916613f,
        0.04237565f, 0.07843360f, 0.87914297f);
    float3x3 agxOut = float3x3(
        1.19687901f, -0.09802088f, -0.09902974f,
        -0.05289685f, 1.15190313f, -0.09896117f,
        -0.05297164f, -0.09804345f, 1.15107367f);
    val = max(val, float3(1e-6f));
    val = mul(agxMat, val);
    val = (clamp(log2(val), float3(-12.47393f), float3(4.026069f)) - float3(-12.47393f)) / 16.5f;
    val = saturate(mul(agxOut, agxContrastApprox(val)));
    float luma = dot(val, float3(0.2126f, 0.7152f, 0.0722f));
    val = lerp(float3(luma), val, 1.12f);
    return pow(saturate(val), float3(2.20f));
}

float D_GGX(float ndh, float rough) {
    float a = max(rough * rough, 0.0009f);
    float a2 = a * a;
    float d = ndh * ndh * (a2 - 1.0f) + 1.0f;
    return a2 / max(PI * d * d, EPS);
}

float V_SmithGGX(float ndv, float ndl, float rough) {
    float a = max(rough * rough, 0.0009f);
    float a2 = a * a;
    float gv = ndl * sqrt(ndv * ndv * (1.0f - a2) + a2);
    float gl = ndv * sqrt(ndl * ndl * (1.0f - a2) + a2);
    return 0.5f / max(gv + gl, EPS);
}

float3 F_Schlick(float vdh, float3 f0) {
    float f = pow(1.0f - saturate(vdh), 5.0f);
    return f0 + (1.0f - f0) * f;
}

// 2048x2048 9-tap PCF Shadow Map Lookup
float samplePCFShadow(float4 shadowPos, float ndl) {
    float3 proj = shadowPos.xyz / max(shadowPos.w, 1e-5f);
    float2 uv = float2(proj.x * 0.5f + 0.5f, 0.5f - proj.y * 0.5f);
    if (uv.x <= 0.002f || uv.x >= 0.998f || uv.y <= 0.002f || uv.y >= 0.998f || proj.z <= 0.0f || proj.z >= 1.0f) {
        return 1.0f;
    }
    float bias = gFrame.studioParams.z + (1.0f - saturate(ndl)) * 0.0018f;
    float texel = 1.0f / 2048.0f;
    float lit = 0.0f;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            float d = gShadowMap.SampleLevel(gShadowSampler, uv + float2(float(x), float(y)) * texel * 1.5f, 0.0f);
            lit += ((proj.z - bias) <= d) ? 1.0f : 0.0f;
        }
    }
    return lit / 9.0f;
}

// Neutral Photographic Studio + Natural Sky IBL (overhead softbox + warm side key + cool fill)
float3 evalStudioIBL(float3 n, float3 rDir, float3 albedo, float rough, float3 f0, float ao) {
    float up = saturate(n.z * 0.5f + 0.5f);
    float3 diffEnv = lerp(float3(0.14f, 0.13f, 0.12f), float3(0.48f, 0.50f, 0.54f), up);
    diffEnv += float3(0.12f, 0.12f, 0.125f) * (1.0f - abs(n.z)) * 0.5f;

    float softTop   = smoothstep(0.45f, 0.88f, rDir.z) * lerp(1.2f, 0.18f, rough);
    float softKey   = smoothstep(0.62f, 0.94f, dot(rDir, normalize(float3(-0.68f, -0.48f, 0.55f)))) * lerp(1.5f, 0.18f, rough);
    float softFill  = smoothstep(0.62f, 0.94f, dot(rDir, normalize(float3(0.70f, -0.35f, 0.52f)))) * lerp(0.85f, 0.14f, rough);
    float3 specEnv = float3(0.18f, 0.19f, 0.20f) * (1.0f - rough * 0.72f)
                   + float3(0.96f, 0.97f, 1.00f) * softTop * 0.45f
                   + float3(1.00f, 0.97f, 0.92f) * softKey * 0.62f
                   + float3(0.88f, 0.94f, 1.00f) * softFill * 0.34f;

    float ndv = saturate(dot(n, normalize(gFrame.camPos_mode.xyz - float3(0.0f))));
    float3 fres = f0 + (max(float3(1.0f - rough), f0) - f0) * pow(1.0f - ndv, 4.0f);
    return (albedo * diffEnv * (1.0f - fres) + specEnv * fres) * ao * gFrame.studioParams.x;
}

// Concave Fibrous Avian Iris + Deep Pupil Shader (NEVER flat yellow cartoon disc!)
float3 evalFibrousIris(float2 irisUV, float3 n, float3 lDir, float3 vDir) {
    float r = length(irisUV);
    float ang = atan2(irisUV.y, irisUV.x);

    // Deep black recessed pupil (r < 0.40) with ultra-crisp slightly feathered pupillary ruff
    float pupilMask = smoothstep(0.37f, 0.42f, r);
    // Dark vascular limbal ring at outer iris perimeter (r ~ 0.86..1.02)
    float limbusMask = smoothstep(0.80f, 0.98f, r);

    // High-frequency radial iris stroma fibers + collagen crypts
    float radialCoord = ang * 18.0f;
    float fiber1 = 0.5f + 0.5f * sin(radialCoord + sin(ang * 7.0f + r * 9.0f) * 1.4f);
    float fiber2 = 0.5f + 0.5f * sin(ang * 42.0f - r * 14.0f + sin(ang * 13.0f) * 1.2f);
    float crypt  = smoothstep(0.35f, 0.82f, 0.5f + 0.5f * sin(ang * 11.0f + r * 22.0f) * cos(ang * 17.0f - r * 16.0f));
    float collarette = exp(-pow((r - 0.56f) / 0.08f, 2.0f));

        // Authentic Black-Breasted Red Rooster iris palette (ref_rooster_adult.jpg):
        // Rich luminous amber-gold inner ring -> fiery orange-red mid stroma -> deep burnt-copper outer -> dark limbus
        float3 innerGold   = float3(0.95f, 0.42f, 0.03f);
        float3 midAmber    = float3(0.84f, 0.18f, 0.015f);
        float3 outerRust   = float3(0.45f, 0.065f, 0.010f);
        float3 limbalDark  = float3(0.045f, 0.015f, 0.008f);

    float tRad = saturate((r - 0.40f) / 0.54f);
    float3 stroma = lerp(innerGold, midAmber, smoothstep(0.0f, 0.55f, tRad));
    stroma = lerp(stroma, outerRust, smoothstep(0.48f, 0.92f, tRad));
    // Modulate with fibrous streaks & golden collarette ring
    stroma *= (0.72f + 0.36f * fiber1 + 0.20f * fiber2 - 0.22f * crypt);
    stroma += float3(0.22f, 0.12f, 0.015f) * collarette * (0.5f + 0.5f * fiber2);
    stroma = lerp(stroma, limbalDark, limbusMask * 0.88f);

    // Subtle internal caustic focusing through cornea: side opposite key light glows slightly warmer!
    float caustic = saturate(dot(-normalize(float3(irisUV.x, irisUV.y, 0.0f) + float3(1e-4f)), lDir) * 0.5f + 0.5f);
    float ndlWrap = saturate(dot(n, lDir) * 0.65f + 0.35f);
    float3 irisLit = stroma * (0.45f + 1.15f * ndlWrap + 0.40f * caustic * pupilMask);

    // Deep pitch-black pupil interior
    float3 pupilCol = float3(0.004f, 0.004f, 0.005f);
    return lerp(pupilCol, irisLit, pupilMask);
}

// --- Shadow Pass Vertex Shader ---
[shader("vertex")]
float4 vs_shadow_r7(uint vid : SV_VertexID) : SV_Position {
    VertexR7 v = gVertices[vid];
    return mul(gFrame.lightViewProj, float4(v.pos_u.xyz, 1.0f));
}

// --- Main Opaque / Cutout Vertex Shader ---
[shader("vertex")]
VSOut vs_extremities_r7(uint vid : SV_VertexID) {
    VertexR7 v = gVertices[vid];
    VSOut o;
    float3 wp = v.pos_u.xyz;
    o.clipPos     = mul(gFrame.viewProj, float4(wp, 1.0f));
    o.worldPos    = wp;
    o.worldNormal = safeNormalize(v.normal_v.xyz, float3(0.0f, 0.0f, 1.0f));
    o.worldTang   = safeNormalize(v.tangent_mat.xyz, float3(1.0f, 0.0f, 0.0f));
    o.uv_mat_ext  = float4(v.pos_u.w, v.normal_v.w, v.tangent_mat.w, v.color_extra.w);
    o.color_ao    = float4(v.color_extra.rgb, v.meta.y);
    o.meta        = v.meta;
    o.shadowPos   = mul(gFrame.lightViewProj, float4(wp + o.worldNormal * 0.0005f, 1.0f));
    return o;
}

// --- Main Opaque / Cutout Fragment Shader ---
[shader("fragment")]
float4 fs_extremities_r7(VSOut inp, bool isFrontFace : SV_IsFrontFace) : SV_Target0 {
    int matId = int(inp.uv_mat_ext.z + 0.5f);
    float2 uv = inp.uv_mat_ext.xy;
    float3 geomN = safeNormalize(inp.worldNormal, float3(0.0f, 0.0f, 1.0f));
    if (matId == 6 && !isFrontFace) geomN = -geomN; // Double-sided feather cards

    float3 T = safeNormalize(inp.worldTang - geomN * dot(inp.worldTang, geomN), float3(1.0f, 0.0f, 0.0f));
    float3 B = safeNormalize(cross(geomN, T), float3(0.0f, 1.0f, 0.0f));
    float3 V = safeNormalize(gFrame.camPos_mode.xyz - inp.worldPos, float3(1.0f, 0.0f, 0.0f));

    float3 N = geomN;
    float3 albedo = srgbToLinear(inp.color_ao.rgb);
    float rough = 0.45f;
    float ao = saturate(inp.color_ao.a);
    float3 f0 = float3(0.04f);
    float sssStr = 0.0f;
    float3 sssColor = float3(0.85f, 0.08f, 0.04f);
    float thinTrans = 0.0f;

    // ------------------------------------------------------------------------
    // Material Dispatch
    // ------------------------------------------------------------------------
    if (matId == 1 || matId == 9) {
        // Comb, Wattle, Eyelid, Facial Skin (2048px GPU-baked Quadrant 0 micro-papillae!)
        float2 qUV = skinQuadUV(uv, 0);
        float4 albSamp = gSkinAlb.Sample(gAnisoSampler, qUV);
        float4 nrmSamp = gSkinNormHeight.Sample(gAnisoSampler, qUV);
        float4 rmaSamp = gSkinRMA.Sample(gAnisoSampler, qUV);

        float3 tNrm = safeNormalize(nrmSamp.xyz * 2.0f - 1.0f, float3(0.0f, 0.0f, 1.0f));
        float bumpW = (matId == 9) ? 0.25f : 0.92f;
        N = safeNormalize(T * (tNrm.x * bumpW) + B * (tNrm.y * bumpW) + geomN * tNrm.z, geomN);

        float3 texAlb = srgbToLinear(albSamp.rgb);
        // Blend baked vascular papilla color with subtle anatomical region tint
        bool isFaceSkin = (inp.meta.z > 1.5f && inp.meta.z < 2.5f);
        albedo = lerp(texAlb, texAlb * srgbToLinear(inp.color_ao.rgb) * 1.35f, isFaceSkin ? 0.22f : 0.32f);
        // Facial skin is slightly more matte/velvety than glistening comb/wattle; tear meniscus is wet 0.06!
        float baseR = clamp(rmaSamp.r + (isFaceSkin ? 0.11f : 0.0f), 0.20f, 0.46f);
        rough  = (matId == 9) ? 0.06f : baseR;
        ao    *= rmaSamp.g;
        f0     = (matId == 9) ? float3(0.032f) : (isFaceSkin ? float3(0.024f) : float3(0.034f));
        sssStr = (matId == 9) ? 0.35f : 0.78f;
        thinTrans = inp.uv_mat_ext.w; // thin comb lobes / wattle edges glow with backlit blood-red SSS!
        sssColor = float3(0.92f, 0.07f, 0.04f);
    } else if (matId == 2) {
        // Beak Rhamphotheca + Carved Nostrils + Organic Basal Cere
        float2 qUV = skinQuadUV(uv, 3);
        float4 albSamp = gSkinAlb.Sample(gAnisoSampler, qUV);
        float4 nrmSamp = gSkinNormHeight.Sample(gAnisoSampler, qUV);
        float4 rmaSamp = gSkinRMA.Sample(gAnisoSampler, qUV);

        float3 tNrm = safeNormalize(nrmSamp.xyz * 2.0f - 1.0f, float3(0.0f, 0.0f, 1.0f));
        N = safeNormalize(T * (tNrm.x * 0.65f) + B * (tNrm.y * 0.65f) + geomN * tNrm.z, geomN);

        float3 hornTex = srgbToLinear(albSamp.rgb);
        float3 baseCol = srgbToLinear(inp.color_ao.rgb);
        albedo = baseCol * lerp(float3(0.75f), hornTex * 1.55f, 0.45f);

        // Smooth organic cere blend into red facial skin at beak base
        float cereBlend = inp.uv_mat_ext.w;
        if (cereBlend > 0.01f) {
            float4 skinAlb = gSkinAlb.Sample(gAnisoSampler, skinQuadUV(uv * 1.5f, 0));
            albedo = lerp(albedo, srgbToLinear(skinAlb.rgb) * 0.95f, cereBlend * 0.80f);
            sssStr = cereBlend * 0.45f;
        }
        float nostrilDepth = inp.meta.x;
        albedo = lerp(albedo, float3(0.012f, 0.009f, 0.009f), smoothstep(0.15f, 0.72f, nostrilDepth));
        rough  = lerp(clamp(rmaSamp.r, 0.28f, 0.50f), 0.75f, smoothstep(0.2f, 0.8f, nostrilDepth));
        ao    *= rmaSamp.g;
        f0     = float3(0.044f);
    } else if (matId == 3) {
        // Tarsus & Articulated Toes: REGION-SPECIFIC MORPHOLOGY!
        // scuteRegion = 1.0 -> Anterior Tarsus / Dorsal Toe Broad Overlapping Scutella (Quadrant 1)
        // scuteRegion = 0.0 -> Lateral / Posterior / Plantar Pebbled Reticulate Scales (Quadrant 2)
        float scuteMask = saturate(inp.uv_mat_ext.w);
        float isToe = step(13.5f, inp.meta.z);
        // Tarsus front shows 2 interlocking columns (1.65x U); toe top shows 1 broad transverse column (0.65x U)
        float2 uvScute = (isToe > 0.5f)
            ? float2(uv.x * 0.65f + 0.25f, uv.y * 0.85f)
            : float2(uv.x * 1.65f + 0.50f, uv.y * 0.85f);
        float2 uvRetic = float2(uv.x * 1.80f, uv.y * 1.15f);

        float2 q1 = skinQuadUV(uvScute, 1);
        float2 q2 = skinQuadUV(uvRetic, 2);

        float4 alb1 = gSkinAlb.Sample(gAnisoSampler, q1);
        float4 nrm1 = gSkinNormHeight.Sample(gAnisoSampler, q1);
        float4 rma1 = gSkinRMA.Sample(gAnisoSampler, q1);

        float4 alb2 = gSkinAlb.Sample(gAnisoSampler, q2);
        float4 nrm2 = gSkinNormHeight.Sample(gAnisoSampler, q2);
        float4 rma2 = gSkinRMA.Sample(gAnisoSampler, q2);

        float3 tN1 = safeNormalize(nrm1.xyz * 2.0f - 1.0f, float3(0.0f, 0.0f, 1.0f));
        float3 tN2 = safeNormalize(nrm2.xyz * 2.0f - 1.0f, float3(0.0f, 0.0f, 1.0f));
        float3 tNrm = safeNormalize(lerp(tN2, tN1, scuteMask), float3(0.0f, 0.0f, 1.0f));
        N = safeNormalize(T * tNrm.x + B * tNrm.y + geomN * tNrm.z, geomN);

        float3 col1 = srgbToLinear(alb1.rgb);
        float3 col2 = srgbToLinear(alb2.rgb);
        albedo = lerp(col2, col1, scuteMask);

        // Subtle warm ground-contact dust near Z = 0
        float groundDust = smoothstep(0.032f, 0.002f, inp.worldPos.z) * 0.28f;
        albedo = lerp(albedo, float3(0.24f, 0.19f, 0.14f), groundDust * lerp(alb2.a, alb1.a, scuteMask));

        rough  = lerp(rma2.r, rma1.r, scuteMask) + groundDust * 0.15f;
        ao    *= lerp(rma2.g, rma1.g, scuteMask);
        sssStr = lerp(rma2.b, rma1.b, scuteMask) * 0.65f;
        sssColor = float3(0.88f, 0.45f, 0.12f);
        f0     = float3(0.040f);
    } else if (matId == 4) {
        // Inner Eyeball: Concave Fibrous Iris + Deep Recessed Pupil (behind transparent cornea!)
        float3 kDir = safeNormalize(gFrame.keyDir_int.xyz, float3(-0.6f, -0.5f, 0.6f));
        float3 irisCol = evalFibrousIris(uv, N, kDir, V);
        // Subtle ambient/fill lift on iris stroma
        float3 fillDir = safeNormalize(gFrame.fillDir_int.xyz, float3(0.6f, -0.3f, 0.4f));
        float fillWrap = saturate(dot(N, fillDir) * 0.5f + 0.5f);
        float3 colorLin = irisCol * (0.85f + 0.35f * fillWrap * gFrame.fillDir_int.w);
        float3 mapped = linearToSRGB(tonemapAgX(colorLin * gFrame.studioParams.y));
        return float4(mapped, 1.0f);
    } else if (matId == 6) {
        // Facial Micro-Feathers & Hock Cuff (Directly samples Worker B's 2048px feather_atlas_r7!)
        int famId = int(inp.uv_mat_ext.w + 0.5f);
        float2 fUV = featherTileUV(uv.x, uv.y, famId);
        float4 albA = gFeatherAlb.Sample(gAnisoSampler, fUV);
        if (albA.a < 0.32f) discard;

        float4 nrmH = gFeatherNormHeight.Sample(gAnisoSampler, fUV);
        float4 rmaF = gFeatherRMA.Sample(gAnisoSampler, fUV);
        float3 tNrm = safeNormalize(nrmH.xyz * 2.0f - 1.0f, float3(0.0f, 0.0f, 1.0f));
        N = safeNormalize(T * (tNrm.x * 0.75f) + B * (tNrm.y * 0.75f) + geomN * tNrm.z, geomN);

        albedo = srgbToLinear(albA.rgb) * srgbToLinear(inp.color_ao.rgb) * 1.45f;
        rough  = clamp(rmaF.r, 0.28f, 0.72f);
        ao    *= lerp(0.55f, 1.0f, rmaF.g);
        sssStr = 0.25f;
        thinTrans = rmaF.b * 0.55f;
        sssColor = albedo * 1.35f;
        f0 = float3(0.042f);
    } else if (matId == 7) {
        // Claws & Posteromedial Spur (Matte/Waxy Striated Keratin)
        float2 qUV = skinQuadUV(uv, 3);
        float4 albSamp = gSkinAlb.Sample(gAnisoSampler, qUV);
        float4 nrmSamp = gSkinNormHeight.Sample(gAnisoSampler, qUV);
        float4 rmaSamp = gSkinRMA.Sample(gAnisoSampler, qUV);

        float3 tNrm = safeNormalize(nrmSamp.xyz * 2.0f - 1.0f, float3(0.0f, 0.0f, 1.0f));
        N = safeNormalize(T * (tNrm.x * 0.70f) + B * (tNrm.y * 0.70f) + geomN * tNrm.z, geomN);

        float isClaw = inp.uv_mat_ext.w;
        albedo = srgbToLinear(inp.color_ao.rgb) * lerp(float3(0.80f), srgbToLinear(albSamp.rgb) * 1.50f, 0.42f);
        // Spur is matte keratin (0.58-0.72); claws have subtle waxy ridge (0.38-0.55)
        rough  = (isClaw > 0.5f) ? clamp(rmaSamp.r * 1.05f, 0.36f, 0.58f) : clamp(rmaSamp.r * 1.35f, 0.56f, 0.74f);
        ao    *= rmaSamp.g;
        f0     = float3(0.042f);
    } else {
        // Neutral Photographic Studio / Fine Natural Soil Ground Plinth (zero scale pattern!)
        float2 p = inp.worldPos.xy * 26.0f;
        float g1 = noise2Tile(p, 64.0f);
        float g2 = noise2Tile(p * 3.1f + float2(7.3f, 2.9f), 64.0f);
        float grain = g1 * 0.6f + g2 * 0.4f;
        float distFade = smoothstep(0.60f, 0.12f, length(inp.worldPos.xy));
        albedo = lerp(float3(0.11f, 0.11f, 0.115f), float3(0.18f, 0.155f, 0.132f) * (0.86f + 0.28f * grain), distFade);
        rough  = 0.88f;
        ao     = 1.0f;
        f0     = float3(0.022f);
    }

    // ------------------------------------------------------------------------
    // Lighting: Key (with 2048 PCF Shadow) + Fill + Rim + Pre-Integrated SSS + Studio IBL
    // ------------------------------------------------------------------------
    float3 Lkey  = safeNormalize(gFrame.keyDir_int.xyz, float3(-0.6f, -0.5f, 0.6f));
    float3 Lfill = safeNormalize(gFrame.fillDir_int.xyz, float3(0.6f, -0.3f, 0.5f));
    float3 Lrim  = safeNormalize(gFrame.rimDir_int.xyz, float3(0.2f, 0.8f, 0.5f));

    float ndv = max(dot(N, V), 0.001f);
    float ndlKey = dot(N, Lkey);
    float shadow = samplePCFShadow(inp.shadowPos, max(ndlKey, 0.0f));

    float3 direct = float3(0.0f);

    // Helper lambda-style light evaluation (unrolled for clean Slang MSL/SPIR-V)
    float3 lightDirs[3] = { Lkey, Lfill, Lrim };
    float3 lightCols[3] = {
        float3(1.00f, 0.97f, 0.93f) * gFrame.keyDir_int.w * shadow,
        float3(0.86f, 0.92f, 1.00f) * gFrame.fillDir_int.w,
        float3(1.00f, 0.94f, 0.86f) * gFrame.rimDir_int.w
    };

    for (int li = 0; li < 3; ++li) {
        float3 L = lightDirs[li];
        float3 rad = lightCols[li];
        float ndlRaw = dot(N, L);
        float ndl = max(ndlRaw, 0.0f);
        float3 H = safeNormalize(V + L, N);
        float ndh = max(dot(N, H), 0.0f);
        float vdh = max(dot(V, H), 0.0f);

        // Diffuse + Pre-Integrated Wrap SSS (soft blood-red terminator on comb/wattle/face!)
        float wrap = sssStr * 0.42f;
        float ndlWrap = saturate((ndlRaw + wrap) / (1.0f + wrap));
        float scatterBand = saturate(ndlWrap - ndl) * sssStr;
        float3 diffTerm = albedo * INV_PI * ndl + sssColor * albedo * INV_PI * scatterBand * 1.45f;

        // Thin-tissue backlit translucency (comb lobes, wattle margins, feather vanes)
        float3 backH = safeNormalize(L + N * 0.35f, L);
        float backDot = pow(saturate(dot(V, -backH)), 3.2f);
        float3 transTerm = sssColor * thinTrans * backDot * 0.65f;

        // GGX Specular
        float D = D_GGX(ndh, rough);
        float G = V_SmithGGX(ndv, max(ndl, 0.001f), rough);
        float3 F = F_Schlick(vdh, f0);
        float3 specTerm = (D * G) * F * ndl;

        direct += (diffTerm * (1.0f - F) + specTerm + transTerm) * rad;
    }

    float3 R = reflect(-V, N);
    float3 ibl = evalStudioIBL(N, R, albedo, rough, f0, ao);

    // Subtle soft ambient SSS bounce so comb/wattle folds never turn muddy black
    ibl += sssColor * albedo * sssStr * 0.09f * ao;

    float3 colorLin = direct + ibl;
    float3 mapped = linearToSRGB(tonemapAgX(colorLin * gFrame.studioParams.y));
    return float4(mapped, 1.0f);
}

// ============================================================================
// PART 3: TRANSPARENT CONVEX CORNEA DOME PASS (IOR 1.376, roughness 0.03)
// Renders sharp, alive specular sky/studio catchlights over the concave iris!
// ============================================================================

[shader("vertex")]
VSOut vs_cornea_r7(uint vid : SV_VertexID) {
    VertexR7 v = gVertices[vid];
    VSOut o;
    float3 wp = v.pos_u.xyz;
    o.clipPos     = mul(gFrame.viewProj, float4(wp, 1.0f));
    o.worldPos    = wp;
    o.worldNormal = safeNormalize(v.normal_v.xyz, float3(1.0f, 0.0f, 0.0f));
    o.worldTang   = safeNormalize(v.tangent_mat.xyz, float3(0.0f, 1.0f, 0.0f));
    o.uv_mat_ext  = float4(v.pos_u.w, v.normal_v.w, v.tangent_mat.w, v.color_extra.w);
    o.color_ao    = float4(1.0f, 1.0f, 1.0f, 1.0f);
    o.meta        = v.meta;
    o.shadowPos   = float4(0.0f);
    return o;
}

[shader("fragment")]
float4 fs_cornea_r7(VSOut inp) : SV_Target0 {
    float3 N = safeNormalize(inp.worldNormal, float3(1.0f, 0.0f, 0.0f));
    float3 V = safeNormalize(gFrame.camPos_mode.xyz - inp.worldPos, float3(1.0f, 0.0f, 0.0f));
    float ndv = saturate(dot(N, V));

    // Physical Fresnel for cornea IOR = 1.376 -> F0 = ((1.376-1)/(1.376+1))^2 = 0.0250
    float f0 = 0.0250f;
    float fresnel = f0 + (1.0f - f0) * pow(1.0f - ndv, 5.0f);

    float3 R = reflect(-V, N);
    float rough = 0.03f;

    // 1. Crisp primary studio softbox / sky specular catchlight (alive, sharp corneal glint!)
    float3 Lkey  = safeNormalize(gFrame.keyDir_int.xyz, float3(-0.6f, -0.5f, 0.6f));
    float3 Lfill = safeNormalize(gFrame.fillDir_int.xyz, float3(0.6f, -0.3f, 0.5f));
    float3 Hkey  = safeNormalize(V + Lkey, N);
    float3 Hfill = safeNormalize(V + Lfill, N);

    // Sharp primary catchlight (roughness 0.03) + soft studio window highlight
    float specKey  = D_GGX(max(dot(N, Hkey), 0.0f), rough) * 0.22f * gFrame.keyDir_int.w;
    float specFill = D_GGX(max(dot(N, Hfill), 0.0f), 0.06f) * 0.06f * gFrame.fillDir_int.w;
    // Crisp rectangular/elliptical sky softbox reflection positioned on upper-anterior cornea
    float softboxDot = dot(R, normalize(float3(-0.72f, -0.45f, 0.52f)));
    float catchSpot  = smoothstep(0.968f, 0.990f, softboxDot) * 4.8f;
    float skyArc     = smoothstep(0.42f, 0.76f, R.z) * 0.85f;

    float3 reflLin = float3(1.00f, 0.99f, 0.96f) * (specKey + catchSpot)
                   + float3(0.88f, 0.94f, 1.00f) * (specFill + skyArc * (0.28f + 1.8f * fresnel));

    // Smooth fade at outer limbal edge of cornea dome
    float edgeFade = smoothstep(1.0f, 0.78f, inp.uv_mat_ext.w);
    float3 mapped = linearToSRGB(tonemapAgX(reflLin * gFrame.studioParams.y));

    float glintStrength = saturate(catchSpot * 0.35f + specKey * 0.55f + specFill * 0.35f + skyArc * 0.22f);
    float alpha = saturate((fresnel * 0.80f + glintStrength) * edgeFade);
    return float4(mapped, alpha);
}
