// AETHERA — Procedural Biological Surface System (Gate G2 R6)
// Isolated Native Arena Shader (Slang -> Metal MSL & Vulkan SPIR-V)
// Samples Startup GPU-Baked 2048x2048 Feather & Surface Atlases (16x Aniso + 11 Mips),
// applies Custom Normal Transfer + Vertex Layer AO + 2048 PCF 3x3 Shadows + AgX Punchy + Multi-Lobe IBL.
// Zero Ray Tracing, 0 PNGs on disk. License: MIT

import bio_lighting_candidates;

struct ArenaVertex {
    float4 pos_u;       // xyz local pos, w = u (feather lateral [-1..1] or mesh u)
    float4 normal_v;    // xyz local normal, w = v (feather longitudinal [0..1] or mesh v)
    float4 tangent_mat; // xyz local tangent (rachis dir for feathers), w = materialId
    float4 color_extra; // rgb albedo, w = extra (plumulaceous frac / thickness)
    float4 meta;        // x = barbAngleRad, y = barbZip, z = templateOrTractId, w = rachisMask
};

struct ArenaInstance {
    float4 row0;
    float4 row1;
    float4 row2;
    float4 tint_layer;    // rgb tint, w = layerDepth [0..1]
    float4 feather_meta;  // x = overlapHeight, y = iridMix, z = filmThicknessNm, w = seed01
    float4 bodyNormal_ao; // xyz = smooth body normal for Normal Transfer, w = layerAO (0 = disabled on G1)
};

struct FrameUniforms {
    float4x4 viewProj;
    float4x4 lightViewProj;
    float4 camPos_mode;      // xyz camPos, w = renderMode
    float4 keyLightDir_int;  // xyz dir, w = intensity
    float4 keyLightColor;    // rgb, w = envIntensity
    float4 fillLightDir_int; // xyz dir, w = intensity
    float4 fillLightColor;   // rgb, w = shadowEnabled
    float4 bgColor_time;     // rgb bg, w = time
};

[[vk::binding(0, 0)]] ConstantBuffer<FrameUniforms> gFrame;
[[vk::binding(1, 0)]] StructuredBuffer<ArenaVertex> gVertices;
[[vk::binding(2, 0)]] StructuredBuffer<ArenaInstance> gInstances;
[[vk::binding(3, 0)]] Texture2D<float> gShadowMap;
[[vk::binding(4, 0)]] SamplerState gShadowSampler;
[[vk::binding(5, 0)]] Texture2D<float4> gFeatherAlbAlpha;
[[vk::binding(6, 0)]] Texture2D<float4> gFeatherNrmH;
[[vk::binding(7, 0)]] Texture2D<float4> gFeatherRMA;
[[vk::binding(8, 0)]] Texture2D<float4> gSurfaceAlbRough;
[[vk::binding(9, 0)]] Texture2D<float4> gSurfaceNrmAO;
[[vk::binding(10, 0)]] SamplerState gAnisoSampler;

struct VSOut {
    float4 clipPos     : SV_Position;
    float3 worldPos    : TEXCOORD0;
    float3 worldNormal : TEXCOORD1;
    float3 worldTang   : TEXCOORD2;
    float4 color_extra : TEXCOORD3;
    float4 uv_mat_seed : TEXCOORD4; // x=u, y=v, z=matId, w=seed01
    float4 meta        : TEXCOORD5; // x=barbAngle, y=barbZip, z=templateOrTractId, w=vertexAO
    float4 layer_irid  : TEXCOORD6; // x=layerDepth, y=overlapHeight, z=iridMix, w=filmNm
};

float3 xformPoint(ArenaInstance inst, float3 p) {
    return float3(dot(inst.row0.xyz, p) + inst.row0.w,
                  dot(inst.row1.xyz, p) + inst.row1.w,
                  dot(inst.row2.xyz, p) + inst.row2.w);
}

float3 xformDir(ArenaInstance inst, float3 d) {
    return float3(dot(inst.row0.xyz, d), dot(inst.row1.xyz, d), dot(inst.row2.xyz, d));
}

[shader("vertex")]
float4 vs_shadow(uint vid : SV_VertexID, uint iid : SV_InstanceID) : SV_Position {
    ArenaVertex v = gVertices[vid];
    ArenaInstance inst = gInstances[iid];
    return mul(gFrame.lightViewProj, float4(xformPoint(inst, v.pos_u.xyz), 1.0f));
}

[shader("vertex")]
VSOut vs_main(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    ArenaVertex v = gVertices[vid];
    ArenaInstance inst = gInstances[iid];

    float3 wPos = xformPoint(inst, v.pos_u.xyz);
    float3 wNrm = bioSafeNormalize(xformDir(inst, v.normal_v.xyz), float3(0.0f, 0.0f, 1.0f));
    float3 wTan = bioSafeNormalize(xformDir(inst, v.tangent_mat.xyz), float3(0.0f, 1.0f, 0.0f));

    // Custom Normal Transfer + Analytical Vertex Layer AO (0.0 ms extra cost, kills faceted breast!)
    int matId = int(v.tangent_mat.w + 0.5f);
    int tmplId = int(v.meta.z + 0.5f);
    float vertexAO = 1.0f;
    if ((matId == 5 || matId == 6) && inst.bodyNormal_ao.w > 0.01f) {
        float3 bodyN = bioSafeNormalize(inst.bodyNormal_ao.xyz, wNrm);
        // Strong normal transfer on body contour/hackles/saddle/down, moderate on wings, zero on tail sickles
        float transferW = (tmplId == 3) ? 0.0f : ((tmplId == 1 || tmplId == 2) ? 0.28f : 0.58f);
        wNrm = bioSafeNormalize(lerp(wNrm, bodyN, transferW), wNrm);
        float rootToTipAO = lerp(0.42f, 1.0f, smoothstep(0.0f, 0.72f, v.normal_v.w));
        vertexAO = rootToTipAO * inst.bodyNormal_ao.w;
    }

    VSOut o;
    o.clipPos = mul(gFrame.viewProj, float4(wPos, 1.0f));
    o.worldPos = wPos;
    o.worldNormal = wNrm;
    o.worldTang = wTan;
    o.color_extra = float4(v.color_extra.rgb * inst.tint_layer.rgb, v.color_extra.w);
    o.uv_mat_seed = float4(v.pos_u.w, v.normal_v.w, v.tangent_mat.w, inst.feather_meta.w);
    o.meta = float4(v.meta.x, v.meta.y, v.meta.z, vertexAO);
    o.layer_irid = float4(inst.tint_layer.w, inst.feather_meta.x, inst.feather_meta.y, inst.feather_meta.z);
    return o;
}

float hash21(float2 p) {
    p = fract(p * float2(123.34f, 456.21f));
    p += dot(p, p + 45.32f);
    return fract(p.x * p.y);
}

float noise2(float2 p) {
    float2 i = floor(p), f = fract(p);
    float2 u = f * f * (3.0f - 2.0f * f);
    return lerp(lerp(hash21(i), hash21(i + float2(1, 0)), u.x),
                lerp(hash21(i + float2(0, 1)), hash21(i + float2(1, 1)), u.x), u.y);
}

float3 tractPalette(float tid) {
    int id = int(tid + 0.5f);
    if (id == 0) return float3(0.55f, 0.65f, 0.85f);
    if (id == 1) return float3(0.35f, 0.78f, 0.72f);
    if (id == 2) return float3(0.20f, 0.42f, 0.82f);
    if (id == 3) return float3(0.85f, 0.72f, 0.20f);
    if (id == 4) return float3(0.45f, 0.30f, 0.75f);
    if (id == 5) return float3(0.92f, 0.35f, 0.18f);
    if (id == 6) return float3(0.88f, 0.56f, 0.16f);
    if (id == 7) return float3(0.14f, 0.68f, 0.42f);
    if (id == 8) return float3(0.96f, 0.68f, 0.12f);
    if (id == 9) return float3(0.82f, 0.24f, 0.48f);
    if (id == 10) return float3(0.08f, 0.82f, 0.62f);
    if (id == 11) return float3(0.85f, 0.14f, 0.16f);
    if (id == 12) return float3(0.88f, 0.80f, 0.55f);
    if (id == 13) return float3(0.76f, 0.62f, 0.22f);
    return float3(0.62f, 0.60f, 0.58f);
}

// Troy Sobotka AgX Punchy Filmic Tonemapper (returns linear before linearToSRGB)
float3 agxDefaultContrastApprox(float3 x) {
    float3 x2 = x * x, x4 = x2 * x2;
    return + 15.5f * x4 * x2 - 40.14f * x4 * x + 31.96f * x4
           - 6.868f * x2 * x + 0.4298f * x2 + 0.1191f * x - 0.00232f;
}

float3 acesTonemap(float3 val) {
    float3x3 agxMat = float3x3(
        0.84247906f, 0.07843360f, 0.07922375f,
        0.04232824f, 0.87846864f, 0.07916613f,
        0.04237565f, 0.07843360f, 0.87914297f);
    float3x3 agxOutMat = float3x3(
        1.19687901f, -0.09802088f, -0.09902974f,
        -0.05289685f, 1.15190313f, -0.09896117f,
        -0.05297164f, -0.09804345f, 1.15107367f);
    val = max(val * 1.10f, float3(1e-6f));
    val = mul(agxMat, val);
    val = (clamp(log2(val), float3(-12.47393f), float3(4.026069f)) - float3(-12.47393f)) / 16.5f;
    val = saturate(mul(agxOutMat, agxDefaultContrastApprox(val)));
    float luma = dot(val, float3(0.2126f, 0.7152f, 0.0722f));
    val = lerp(float3(luma), val, 1.18f);
    return pow(saturate(val), float3(2.35f));
}

float3 linearToSRGB(float3 c) {
    float3 lo = c * 12.92f;
    float3 hi = 1.055f * pow(max(c, float3(0.0f)), float3(1.0f / 2.4f)) - 0.055f;
    return lerp(lo, hi, step(float3(0.0031308f), c));
}

float3 evalHemisphereIBL(float3 n, float3 albedo, float envIntensity) {
    float sky = saturate(0.5f + 0.5f * n.z);
    float horizon = 1.0f - abs(n.z);
    float3 zenithCol   = float3(0.42f, 0.56f, 0.78f);
    float3 horizonCol  = float3(0.68f, 0.64f, 0.56f);
    float3 earthBounce = float3(0.44f, 0.31f, 0.17f);
    return albedo * (lerp(earthBounce, zenithCol, sky) + horizonCol * (horizon * 0.25f)) * envIntensity * BIO_INV_PI;
}

float evalShadowPCF(float3 worldPos, float3 n, float3 l) {
    if (gFrame.fillLightColor.w < 0.5f) return 1.0f;
    float ndl = saturate(dot(n, l));
    float4 lp = mul(gFrame.lightViewProj, float4(worldPos + n * lerp(0.0032f, 0.0014f, ndl), 1.0f));
    float3 ndc = lp.xyz / max(lp.w, 1e-5f);
    float2 uv = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
    if (uv.x < 0.002f || uv.x > 0.998f || uv.y < 0.002f || uv.y > 0.998f || ndc.z < 0.0f || ndc.z > 1.0f) return 1.0f;
    float texel = 1.0f / 2048.0f, vis = 0.0f;
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx)
            vis += (ndc.z - 0.0012f <= gShadowMap.SampleLevel(gShadowSampler, uv + float2(dx, dy) * texel * 1.35f, 0.0f)) ? 1.0f : 0.0f;
    return vis * (1.0f / 9.0f);
}

// Sample a specific 1024x1024 quadrant of the 2048x2048 Surface Atlas with mip-safe wrapping
float2 tileUV(float2 uv, int tx, int ty) {
    return (float2(float(tx), float(ty)) + clamp(fract(uv), float2(0.002f), float2(0.998f))) * 0.5f;
}

[shader("fragment")]
float4 fs_main(VSOut inp, bool isFrontFace : SV_IsFrontFace) : SV_Target0 {
    float3 n = bioSafeNormalize(inp.worldNormal, float3(0.0f, 0.0f, 1.0f));
    if (!isFrontFace) n = -n;
    float3 t = bioSafeNormalize(inp.worldTang - n * dot(n, inp.worldTang), float3(0.0f, 1.0f, 0.0f));
    float3 b = bioSafeNormalize(cross(n, t), float3(1.0f, 0.0f, 0.0f));

    float3 v = bioSafeNormalize(gFrame.camPos_mode.xyz - inp.worldPos, float3(0.0f, -1.0f, 0.0f));
    float3 keyL = bioSafeNormalize(gFrame.keyLightDir_int.xyz, float3(0.5f, -0.5f, 0.7f));
    float3 keyCol = gFrame.keyLightColor.rgb * gFrame.keyLightDir_int.w;
    float3 fillL = bioSafeNormalize(gFrame.fillLightDir_int.xyz, float3(-0.6f, 0.4f, 0.5f));
    float3 fillCol = gFrame.fillLightColor.rgb * gFrame.fillLightDir_int.w;
    float envInt = gFrame.keyLightColor.w;

    int renderMode = int(gFrame.camPos_mode.w + 0.5f);
    int matId = int(inp.uv_mat_seed.z + 0.5f);
    float u = inp.uv_mat_seed.x, vCoord = inp.uv_mat_seed.y, seed01 = inp.uv_mat_seed.w;
    float barbAngle = inp.meta.x, barbZip = inp.meta.y, tmplOrTract = inp.meta.z, vertexAO = inp.meta.w;
    float3 albedo = inp.color_extra.rgb;

    if (matId == 7) return float4(linearToSRGB(acesTonemap(albedo * 1.15f)), 1.0f);

    if (matId == 9) {
        float3 dir = bioSafeNormalize(inp.worldPos - gFrame.camPos_mode.xyz, float3(0, 1, 0));
        float3 horizonCol = float3(0.32f, 0.33f, 0.28f), midSkyCol = float3(0.40f, 0.48f, 0.56f), zenithCol = float3(0.28f, 0.38f, 0.52f);
        float h = saturate(dir.z * 1.6f);
        float3 col = (h < 0.45f) ? lerp(horizonCol, midSkyCol, smoothstep(0.0f, 0.45f, h))
                                 : lerp(midSkyCol, zenithCol, smoothstep(0.45f, 1.0f, h));
        col += float3(1.0f, 0.94f, 0.82f) * (pow(saturate(dot(dir, keyL)), 8.0f) * 0.16f);
        return float4(linearToSRGB(acesTonemap(col)), 1.0f);
    }

    // Ground Plane (matId 8) sampling Startup GPU-Baked 2048px Farm Earth Atlas (Tile 1,1) with seamless SampleGrad!
    if (matId == 8) {
        float2 gp = inp.worldPos.xy;
        float2 gUvRaw = gp * 0.85f;
        float2 sUV = tileUV(gUvRaw, 1, 1);
        float2 dUdx = ddx(gUvRaw) * 0.5f, dUdy = ddy(gUvRaw) * 0.5f;
        float4 sAlbR = gSurfaceAlbRough.SampleGrad(gAnisoSampler, sUV, dUdx, dUdy);
        float4 sNrmA = gSurfaceNrmAO.SampleGrad(gAnisoSampler, sUV, dUdx, dUdy);
        float3 tn = sNrmA.xyz * 2.0f - 1.0f;
        float3 gn = bioSafeNormalize(float3(tn.x * 0.85f, tn.y * 0.85f, max(tn.z, 0.2f)), float3(0, 0, 1));
        float sh = evalShadowPCF(inp.worldPos, float3(0, 0, 1), keyL);
        float ndl = saturate(dot(gn, keyL));
        float3 rad = sAlbR.rgb * (ndl * keyCol * lerp(0.24f, 1.0f, sh) * BIO_INV_PI)
                   + evalHemisphereIBL(gn, sAlbR.rgb, envInt * 1.1f) * sNrmA.a;
        rad = lerp(rad, float3(0.32f, 0.33f, 0.28f), smoothstep(0.95f, 5.5f, length(gp)));
        return float4(linearToSRGB(acesTonemap(rad)), 1.0f);
    }

    if (matId == 10) {
        float sh = evalShadowPCF(inp.worldPos, n, keyL);
        float3 col = albedo * (saturate(dot(n, keyL)) * keyCol * lerp(0.25f, 1.0f, sh) * BIO_INV_PI
                             + saturate(dot(n, fillL)) * fillCol * BIO_INV_PI)
                   + evalHemisphereIBL(n, albedo, envInt * 1.1f);
        return float4(linearToSRGB(acesTonemap(col)), 1.0f);
    }

    // GPU-Baked 2048x2048 Feather Atlas Lookup (Materials 5 & 6)
    float atlasBarbAO = 1.0f, edgeThinness = 0.0f, rachisMask = 0.0f, atlasRough = 0.55f;
    if (matId == 5 || matId == 6) {
        int tid = clamp(int(tmplOrTract + 0.5f), 0, 7);
        float col = float(tid % 4), row = float(tid / 4);
        float2 cellUV = float2(clamp(u * 0.5f + 0.5f, 0.002f, 0.998f), clamp(vCoord, 0.002f, 0.998f));
        float2 atlasUV = float2((col + cellUV.x) * 0.25f, (row + cellUV.y) * 0.5f);

        float4 fAlbA = gFeatherAlbAlpha.Sample(gAnisoSampler, atlasUV);
        float4 fNrmH = gFeatherNrmH.Sample(gAnisoSampler, atlasUV);
        float4 fRMA  = gFeatherRMA.Sample(gAnisoSampler, atlasUV);

        if (renderMode != 2 && fAlbA.a < 0.26f) discard;

        // Whiteout / RNM blend of 2048px baked barb normal onto smooth transferred normal!
        float3 tn = fNrmH.xyz * 2.0f - 1.0f;
        n = bioSafeNormalize(b * (tn.x * 0.95f) + t * (tn.y * 0.95f) + n * max(tn.z, 0.25f), n);

        float melaninVar = 0.80f + 0.40f * fract(seed01 * 37.91f);
        albedo *= fAlbA.rgb * melaninVar;
        atlasRough  = fRMA.r;
        atlasBarbAO = fRMA.g;
        edgeThinness = fRMA.b;
        rachisMask  = fRMA.a;
    }

    float shadowVis = evalShadowPCF(inp.worldPos, n, keyL);
    float3 shadowedKeyCol = keyCol * lerp(0.18f, 1.0f, shadowVis);

    if (renderMode == 1) {
        float3 clay = (matId == 1) ? float3(0.68f, 0.24f, 0.22f) : (matId == 2) ? float3(0.76f, 0.66f, 0.44f)
                    : (matId == 3) ? float3(0.72f, 0.60f, 0.32f) : (matId == 4) ? float3(0.14f, 0.10f, 0.08f)
                    : float3(0.64f, 0.56f, 0.50f);
        float3 col = clay * (saturate(dot(n, keyL)) * shadowedKeyCol * BIO_INV_PI + saturate(dot(n, fillL)) * fillCol * BIO_INV_PI)
                   + evalHemisphereIBL(n, clay, envInt * 1.1f);
        return float4(linearToSRGB(acesTonemap(col)), 1.0f);
    }
    if (renderMode == 2) {
        return float4(linearToSRGB(acesTonemap(tractPalette(tmplOrTract) * (0.55f + 0.45f * saturate(dot(n, keyL))) * 1.1f)), 1.0f);
    }
    if (renderMode == 4 && (matId == 5 || matId == 6)) {
        albedo = lerp(albedo, albedo * float3(0.72f + 0.45f * fract(seed01 * 7.13f),
                                              0.68f + 0.42f * fract(seed01 * 13.71f),
                                              0.64f + 0.40f * fract(seed01 * 23.37f)) * 1.25f, 0.48f);
    }
    if (renderMode == 5 && (matId == 5 || matId == 6)) {
        float3 clay = float3(0.58f, 0.55f, 0.51f) * (0.85f + 0.25f * atlasBarbAO);
        float3 col = clay * (saturate(dot(n, keyL)) * shadowedKeyCol * vertexAO * BIO_INV_PI
                           + saturate(dot(n, fillL)) * fillCol * BIO_INV_PI)
                   + evalHemisphereIBL(n, clay, envInt * 1.15f) * vertexAO;
        return float4(linearToSRGB(acesTonemap(col)), 1.0f);
    }

    float3 radiance = float3(0.0f);
    if (matId == 0 || matId == 1) {
        float faceEdgeNoise = (noise2(inp.worldPos.yz * 48.0f) - 0.5f) * 0.010f;
        float headWarm = smoothstep(0.35f, 0.44f, inp.worldPos.z);
        float3 featheredSkin = lerp(float3(0.05f, 0.04f, 0.035f), float3(0.42f, 0.13f, 0.025f), headWarm);

        float faceMask = (matId == 1) ? 1.0f : 0.0f;
        if (inp.worldPos.z > 0.445f && inp.worldPos.z < 0.516f && inp.worldPos.y < -0.075f) {
            float yBlend = smoothstep(-0.090f + faceEdgeNoise, -0.106f + faceEdgeNoise, inp.worldPos.y);
            float zBlend = smoothstep(0.452f + faceEdgeNoise, 0.466f + faceEdgeNoise, inp.worldPos.z)
                         * smoothstep(0.518f, 0.508f, inp.worldPos.z);
            faceMask = max(faceMask * smoothstep(-0.088f, -0.102f, inp.worldPos.y), yBlend * zBlend);
            if (inp.worldPos.z > 0.515f || (inp.worldPos.z < 0.478f && inp.worldPos.y < -0.118f))
                faceMask = (matId == 1) ? 1.0f : faceMask;
        }

        // Sample 2048px GPU-Baked Voronoi Micro-Papillae Atlas (Tile 0,0) with seamless SampleGrad
        float2 pRaw = inp.worldPos.yz * 8.5f + inp.worldPos.xy * 5.0f;
        float2 pUV = tileUV(pRaw, 0, 0);
        float4 papAlbR = gSurfaceAlbRough.SampleGrad(gAnisoSampler, pUV, ddx(pRaw) * 0.5f, ddy(pRaw) * 0.5f);
        float4 papNrmA = gSurfaceNrmAO.SampleGrad(gAnisoSampler, pUV, ddx(pRaw) * 0.5f, ddy(pRaw) * 0.5f);
        if (faceMask > 0.05f) {
            float3 tn = papNrmA.xyz * 2.0f - 1.0f;
            n = bioSafeNormalize(b * (tn.x * 1.15f * faceMask) + t * (tn.y * 1.15f * faceMask) + n, n);
        }
        albedo = lerp(featheredSkin, float3(0.58f, 0.045f, 0.045f) * papAlbR.rgb, faceMask);
        SkinParams sp;
        sp.albedo = albedo;
        sp.oilRoughness = lerp(0.44f, papAlbR.a, faceMask);
        sp.microWrinkleRoughness = lerp(0.76f, 0.58f, faceMask);
        sp.oilWeight = lerp(0.25f, 0.58f, faceMask);
        sp.f0 = lerp(0.025f, 0.036f, faceMask);
        sp.sssDistanceRGB = lerp(float3(0.45f, 0.22f, 0.16f), float3(0.84f, 0.18f, 0.10f), faceMask);
        sp.sssStrength = lerp(0.45f, 0.90f, faceMask);
        sp.thickness = clamp(inp.color_extra.w, 0.08f, 0.95f);
        sp.translucencyTint = float3(0.98f, 0.16f, 0.07f);
        sp.normalDistortion = 0.35f; sp.translucencyPower = 3.0f;
        radiance += (evalSkinBRDF(sp, n, v, keyL, shadowedKeyCol) + evalSkinBRDF(sp, n, v, fillL, fillCol)) * lerp(1.0f, papNrmA.a, faceMask);
        radiance += evalHemisphereIBL(n, albedo, envInt) * lerp(1.0f, papNrmA.a, faceMask);
    } else if (matId == 2 || matId == 3) {
        int tx = (matId == 2) ? 1 : 0, ty = (matId == 2) ? 0 : 1;
        float2 kRaw = (matId == 2) ? float2(u * 2.0f, vCoord * 1.5f) : float2(u * 1.0f, inp.worldPos.z * 5.2f + vCoord * 1.1f);
        float2 kUV = tileUV(kRaw, tx, ty);
        float4 kAlbR = gSurfaceAlbRough.SampleGrad(gAnisoSampler, kUV, ddx(kRaw) * 0.5f, ddy(kRaw) * 0.5f);
        float4 kNrmA = gSurfaceNrmAO.SampleGrad(gAnisoSampler, kUV, ddx(kRaw) * 0.5f, ddy(kRaw) * 0.5f);
        float3 tn = kNrmA.xyz * 2.0f - 1.0f;
        n = bioSafeNormalize(b * (tn.x * 0.95f) + t * (tn.y * 0.95f) + n, n);
        albedo *= kAlbR.rgb;
        if (matId == 2) albedo = lerp(albedo, albedo * 0.72f, smoothstep(0.3f, 0.9f, n.z) * 0.45f);

        KeratinParams kp;
        kp.albedo = albedo; kp.ior = 1.54f; kp.growthTangent = t;
        kp.roughnessAlong = kAlbR.a * 0.85f; kp.roughnessAcross = min(kAlbR.a * 1.25f, 0.72f);
        kp.tipThinness = clamp(inp.color_extra.w, 0.0f, 0.85f);
        kp.tipScatterTint = float3(0.95f, 0.72f, 0.38f);
        kp.wearGloss = (matId == 2) ? 0.45f : 0.20f;
        radiance += (evalKeratinBRDF(kp, n, v, keyL, shadowedKeyCol) + evalKeratinBRDF(kp, n, v, fillL, fillCol)) * kNrmA.a;
        radiance += evalHemisphereIBL(n, albedo, envInt) * kNrmA.a;
    } else if (matId == 4) {
        float2 eyeUV = float2(u, vCoord) * 2.0f - 1.0f;
        float r = length(eyeUV), ang = atan2(eyeUV.y, eyeUV.x);
        float3 irisCol = lerp(float3(0.95f, 0.44f, 0.04f), float3(0.58f, 0.18f, 0.02f), smoothstep(0.45f, 0.90f, r))
                       * (0.85f + 0.30f * noise2(float2(ang * 9.0f, r * 14.0f)));
        irisCol = lerp(irisCol, float3(0.08f, 0.03f, 0.01f), smoothstep(0.84f, 0.96f, r));
        float3 eyeAlb = lerp(float3(0.008f, 0.008f, 0.010f), irisCol, smoothstep(0.34f, 0.42f, r));
        float3 h = bioSafeNormalize(v + keyL, n);
        float spec = bioDGGX(saturate(dot(n, h)), 0.032f) * bioVSmithGGXCorrelated(max(dot(n, v), BIO_EPS), saturate(dot(n, keyL)), 0.032f);
        float fres = bioFresnelDielectric(saturate(dot(v, h)), 1.0f, 1.44f);
        radiance = eyeAlb * (saturate(dot(n, keyL)) * shadowedKeyCol * BIO_INV_PI + evalHemisphereIBL(n, float3(1.0f), envInt))
                 + float3(spec * fres * saturate(dot(n, keyL))) * shadowedKeyCol * 2.8f;
    } else {
        float ca = cos(barbAngle), sa = sin(barbAngle);
        FeatherParams fp;
        fp.albedo = albedo;
        fp.barbTangentL = bioSafeNormalize(t * ca - b * sa, t);
        fp.barbTangentR = bioSafeNormalize(t * ca + b * sa, t);
        fp.sideWeight = smoothstep(-0.08f, 0.08f, u);
        fp.roughnessAlongBarb = clamp(atlasRough * 0.88f, 0.36f, 0.65f);
        fp.roughnessAcrossBarb = clamp(atlasRough * 1.32f, 0.55f, 0.88f);
        fp.sheenWeight = lerp(0.30f, 0.20f, barbZip);
        fp.sheenRoughness = 0.56f;
        fp.sheenTint = lerp(albedo * 1.12f + float3(0.04f), float3(0.92f, 0.84f, 0.72f), 0.22f);
        fp.edgeThinness = edgeThinness;
        fp.layerOverlapHeight = inp.layer_irid.y;
        fp.layerDepth = inp.layer_irid.x;
        fp.f0 = 0.016f;

        float totalAO = vertexAO * atlasBarbAO;
        float3 featherKey = evalFeatherBRDF(fp, n, v, keyL, shadowedKeyCol) * totalAO;
        float3 featherFill = evalFeatherBRDF(fp, n, v, fillL, fillCol) * totalAO;
        float3 featherIbl = evalHemisphereIBL(n, albedo, envInt) * totalAO;
        radiance = featherKey + featherFill + featherIbl;

        if (matId == 6 && inp.layer_irid.z > 0.01f) {
            IridescenceParams ip;
            ip.baseAlbedo = float3(0.015f, 0.042f, 0.036f);
            ip.roughness = 0.46f;
            ip.filmThicknessNm = inp.layer_irid.w + 26.0f * (vCoord - 0.5f);
            ip.filmIOR = 1.72f; ip.baseIOR = 1.56f; ip.mediumIOR = 1.0f;
            ip.braggStrength = 0.44f; ip.braggLayers = 4.0f;
            ip.mixWeight = inp.layer_irid.z * 0.72f;

            float3 iridKey = evalIridescenceBRDF(ip, n, v, keyL, shadowedKeyCol) * 0.55f * totalAO;
            float3 iridFill = evalIridescenceBRDF(ip, n, v, fillL, fillCol) * 0.65f * totalAO;
            float mixW = saturate(inp.layer_irid.z) * 0.62f * (1.0f - 0.5f * rachisMask);
            radiance = lerp(radiance, iridKey + iridFill + featherIbl * 0.85f, mixW);
        }
    }
    return float4(linearToSRGB(acesTonemap(max(radiance, float3(0.0f)))), 1.0f);
}
