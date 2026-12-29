// AETHERA — Procedural Biological Surface System
// Isolated Native Arena Shader R2 (Slang -> Metal MSL & Vulkan SPIR-V)
// Includes 2048x2048 PCF 3x3 directional shadow map, physical sky + earth ground,
// silky non-plastic feather BRDF via bio_lighting_candidates, and organic avian scutes.
// License: MIT

import bio_lighting_candidates;

struct ArenaVertex {
    float4 pos_u;       // xyz local pos, w = u (feather lateral [-1..1] or mesh u)
    float4 normal_v;    // xyz local normal, w = v (feather longitudinal [0..1] or mesh v)
    float4 tangent_mat; // xyz local tangent (rachis dir for feathers), w = materialId
    float4 color_extra; // rgb albedo, w = extra (plumulaceous frac / thickness)
    float4 meta;        // x = barbAngleRad, y = barbZip, z = tractId, w = rachisMask
};

struct ArenaInstance {
    float4 row0;
    float4 row1;
    float4 row2;
    float4 tint_layer;   // rgb tint, w = layerDepth [0..1]
    float4 feather_meta; // x = overlapHeight, y = iridMix, z = filmThicknessNm, w = seed01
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

struct VSOut {
    float4 clipPos     : SV_Position;
    float3 worldPos    : TEXCOORD0;
    float3 worldNormal : TEXCOORD1;
    float3 worldTang   : TEXCOORD2;
    float4 color_extra : TEXCOORD3;
    float4 uv_mat_seed : TEXCOORD4; // x=u, y=v, z=matId, w=seed01
    float4 meta        : TEXCOORD5; // x=barbAngle, y=barbZip, z=tractId, w=rachisMask
    float4 layer_irid  : TEXCOORD6; // x=layerDepth, y=overlapHeight, z=iridMix, w=filmNm
};

float3 xformPoint(ArenaInstance inst, float3 p) {
    return float3(
        dot(inst.row0.xyz, p) + inst.row0.w,
        dot(inst.row1.xyz, p) + inst.row1.w,
        dot(inst.row2.xyz, p) + inst.row2.w
    );
}

float3 xformDir(ArenaInstance inst, float3 d) {
    return float3(dot(inst.row0.xyz, d), dot(inst.row1.xyz, d), dot(inst.row2.xyz, d));
}

[shader("vertex")]
float4 vs_shadow(uint vid : SV_VertexID, uint iid : SV_InstanceID) : SV_Position {
    ArenaVertex v = gVertices[vid];
    ArenaInstance inst = gInstances[iid];
    float3 wPos = xformPoint(inst, v.pos_u.xyz);
    return mul(gFrame.lightViewProj, float4(wPos, 1.0f));
}

[shader("vertex")]
VSOut vs_main(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    ArenaVertex v = gVertices[vid];
    ArenaInstance inst = gInstances[iid];

    float3 wPos = xformPoint(inst, v.pos_u.xyz);
    float3 wNrm = bioSafeNormalize(xformDir(inst, v.normal_v.xyz), float3(0.0f, 0.0f, 1.0f));
    float3 wTan = bioSafeNormalize(xformDir(inst, v.tangent_mat.xyz), float3(0.0f, 1.0f, 0.0f));

    VSOut o;
    o.clipPos = mul(gFrame.viewProj, float4(wPos, 1.0f));
    o.worldPos = wPos;
    o.worldNormal = wNrm;
    o.worldTang = wTan;
    o.color_extra = float4(v.color_extra.rgb * inst.tint_layer.rgb, v.color_extra.w);
    o.uv_mat_seed = float4(v.pos_u.w, v.normal_v.w, v.tangent_mat.w, inst.feather_meta.w);
    o.meta = v.meta;
    o.layer_irid = float4(inst.tint_layer.w, inst.feather_meta.x, inst.feather_meta.y, inst.feather_meta.z);
    return o;
}

float hash21(float2 p) {
    p = fract(p * float2(123.34f, 456.21f));
    p += dot(p, p + 45.32f);
    return fract(p.x * p.y);
}

float noise2(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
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

// Troy Sobotka AgX Filmic Tonemapper (eliminates washed-out CG grey midtones!)
float3 agxDefaultContrastApprox(float3 x) {
    float3 x2 = x * x;
    float3 x4 = x2 * x2;
    return + 15.5f * x4 * x2
           - 40.14f * x4 * x
           + 31.96f * x4
           - 6.868f * x2 * x
           + 0.4298f * x2
           + 0.1191f * x
           - 0.00232f;
}

float3 acesTonemap(float3 val) {
    // AgX inset matrix (linear sRGB -> AgX log space)
    float3x3 agxMat = float3x3(
        0.842479062253094f, 0.0784335999999992f, 0.0792237451477643f,
        0.0423282422610123f, 0.878468636469772f, 0.0791661274605434f,
        0.0423756549057051f, 0.0784336f, 0.879142973793104f
    );
    float3x3 agxOutMat = float3x3(
        1.19687900512017f, -0.0980208811401368f, -0.0990297440797205f,
        -0.0528968517574562f, 1.15190312990417f, -0.0989611768448433f,
        -0.0529716355144438f, -0.0980434501171241f, 1.15107367264116f
    );
    val = max(val * 1.08f, float3(1e-6f));
    val = mul(agxMat, val);
    val = clamp(log2(val), float3(-12.47393f), float3(4.026069f));
    val = (val - float3(-12.47393f)) / (4.026069f - (-12.47393f));
    val = agxDefaultContrastApprox(val);
    val = mul(agxOutMat, val);
    // Subtle punchy photographic look (AgX Punchy) — convert AgX display space back to linear before linearToSRGB!
    val = saturate(val);
    float luma = dot(val, float3(0.2126f, 0.7152f, 0.0722f));
    val = lerp(float3(luma), val, 1.18f);
    return pow(saturate(val), float3(2.35f));
}

float3 linearToSRGB(float3 c) {
    float3 lo = c * 12.92f;
    float3 hi = 1.055f * pow(max(c, float3(0.0f)), float3(1.0f / 2.4f)) - 0.055f;
    return lerp(lo, hi, step(float3(0.0031308f), c));
}

// Multi-lobe Hemisphere + Warm Earth Bounce + Sky Fill IBL
float3 evalHemisphereIBL(float3 n, float3 albedo, float envIntensity) {
    float sky = saturate(0.5f + 0.5f * n.z);
    float horizon = 1.0f - abs(n.z);
    float3 zenithCol  = float3(0.42f, 0.56f, 0.78f); // cool outdoor sky fill in shadows
    float3 horizonCol = float3(0.68f, 0.64f, 0.56f); // warm pastoral mist
    float3 earthBounce= float3(0.44f, 0.31f, 0.17f); // warm sunlit dirt bounce onto lower plumage
    float3 env = lerp(earthBounce, zenithCol, sky) + horizonCol * (horizon * 0.25f);
    return albedo * env * envIntensity * BIO_INV_PI;
}

// 2048x2048 Directional PCF 3x3 Shadow Map visibility
float evalShadowPCF(float3 worldPos, float3 n, float3 l) {
    if (gFrame.fillLightColor.w < 0.5f) return 1.0f;
    float ndl = saturate(dot(n, l));
    float3 biasedPos = worldPos + n * lerp(0.0032f, 0.0014f, ndl);
    float4 lp = mul(gFrame.lightViewProj, float4(biasedPos, 1.0f));
    float3 ndc = lp.xyz / max(lp.w, 1e-5f);
    float2 uv = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
    if (uv.x < 0.002f || uv.x > 0.998f || uv.y < 0.002f || uv.y > 0.998f || ndc.z < 0.0f || ndc.z > 1.0f) {
        return 1.0f;
    }
    float texel = 1.0f / 2048.0f;
    float bias = 0.0012f;
    float vis = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            float d = gShadowMap.SampleLevel(gShadowSampler, uv + float2(dx, dy) * texel * 1.35f, 0.0f);
            vis += (ndc.z - bias <= d) ? 1.0f : 0.0f;
        }
    }
    return vis * (1.0f / 9.0f);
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
    float barbAngle = inp.meta.x, barbZip = inp.meta.y, tractId = inp.meta.z, rachisMask = inp.meta.w;
    float plumFrac = inp.color_extra.w;
    float3 albedo = inp.color_extra.rgb;

    // Guide lines (matId 7)
    if (matId == 7) return float4(linearToSRGB(acesTonemap(albedo * 1.15f)), 1.0f);

    // Seamless Natural Outdoor Sky & Soft Horizon Mist (matId 9 — matches ground horizon color 100%, ZERO sharp line!)
    if (matId == 9) {
        float3 dir = bioSafeNormalize(inp.worldPos - gFrame.camPos_mode.xyz, float3(0, 1, 0));
        float3 horizonCol = float3(0.32f, 0.33f, 0.28f);
        float3 midSkyCol  = float3(0.40f, 0.48f, 0.56f);
        float3 zenithCol  = float3(0.28f, 0.38f, 0.52f);
        float h = saturate(dir.z * 1.6f);
        float3 col = (h < 0.45f) ? lerp(horizonCol, midSkyCol, smoothstep(0.0f, 0.45f, h))
                                 : lerp(midSkyCol, zenithCol, smoothstep(0.45f, 1.0f, h));
        float sunGlow = pow(saturate(dot(dir, keyL)), 8.0f) * 0.16f;
        col += float3(1.0f, 0.94f, 0.82f) * sunGlow;
        return float4(linearToSRGB(acesTonemap(col)), 1.0f);
    }

    // Natural Farm Earth & Grass Ground Plane (matId 8) seamlessly fading into horizonCol (ZERO horizon step edge!)
    if (matId == 8) {
        float2 gp = inp.worldPos.xy;
        float2x2 rot1 = float2x2(0.80f, -0.60f, 0.60f, 0.80f);
        float2x2 rot2 = float2x2(-0.52f, -0.85f, 0.85f, -0.52f);
        float n1 = noise2(mul(rot1, gp * 3.7f) + float2(1.7f, 9.2f));
        float n2 = noise2(mul(rot2, gp * 11.3f) + float2(8.3f, 2.8f));
        float n3 = noise2(mul(rot1, mul(rot2, gp * 31.7f)) + float2(3.1f, 5.4f));
        float n4 = noise2(mul(rot2, gp * 89.0f) + float2(11.4f, 6.2f));
        float grassMask = smoothstep(0.46f, 0.74f, noise2(mul(rot2, gp * 2.3f) + float2(4.1f, 2.7f)));
        float3 dirtCol = lerp(float3(0.20f, 0.15f, 0.10f), float3(0.38f, 0.30f, 0.21f), n1 * 0.45f + n2 * 0.35f + n4 * 0.20f);
        float3 grassCol = lerp(float3(0.14f, 0.21f, 0.08f), float3(0.28f, 0.32f, 0.12f), n2 * 0.55f + n3 * 0.45f);
        float3 gAlb = lerp(dirtCol, grassCol, grassMask * 0.52f) * (0.80f + 0.32f * n3);

        float sh = evalShadowPCF(inp.worldPos, float3(0, 0, 1), keyL);
        float ndl = saturate(dot(float3(0, 0, 1), keyL));
        float3 rad = gAlb * (ndl * keyCol * lerp(0.24f, 1.0f, sh) * BIO_INV_PI)
                   + evalHemisphereIBL(float3(0, 0, 1), gAlb, envInt * 1.1f);
        float3 horizonCol = float3(0.32f, 0.33f, 0.28f);
        float distFade = smoothstep(0.9f, 5.5f, length(gp));
        rad = lerp(rad, horizonCol, distFade);
        return float4(linearToSRGB(acesTonemap(rad)), 1.0f);
    }

    // 3D Grass Tufts & Farm Pebbles (matId 10) receiving real PCF shadow & sunlight translucency
    if (matId == 10) {
        float sh = evalShadowPCF(inp.worldPos, n, keyL);
        float ndl = saturate(dot(n, keyL));
        float3 col = albedo * (ndl * keyCol * lerp(0.25f, 1.0f, sh) * BIO_INV_PI + saturate(dot(n, fillL)) * fillCol * BIO_INV_PI)
                   + evalHemisphereIBL(n, albedo, envInt * 1.1f);
        return float4(linearToSRGB(acesTonemap(col)), 1.0f);
    }

    // Crisp Asymmetric Diagonal Feather Barbs + Analytic Normal Relief + Contact AO + Split Barbs
    float barbGroove = 0.5f, edgeThinness = 0.0f;
    if (matId == 5 || matId == 6) {
        float absU = abs(u), sideSign = (u >= 0.0f) ? 1.0f : -1.0f;
        float slope = 1.0f / max(tan(clamp(barbAngle, 0.22f, 1.35f)), 0.15f);
        float barbCoord = (vCoord - absU * slope * 0.32f);

        // Per-feather jittered diagonal keratin barbs (fwidth band-limited — crisp in macro, zero moire at distance!)
        float jFreq = 0.74f + 0.54f * fract(seed01 * 19.37f);
        float2 fUv1 = float2(barbCoord * 48.0f * jFreq + seed01 * 37.0f, absU * 4.5f + sideSign * 2.3f);
        float2 fUv2 = float2(barbCoord * 105.0f * jFreq + seed01 * 71.0f, absU * 10.0f + seed01 * 13.0f);
        float fw = max(fwidth(barbCoord * 48.0f), 1e-4f);
        float aaFade = smoothstep(0.65f, 0.08f, fw);
        float fiber1 = noise2(fUv1);
        float fiber2 = noise2(fUv2);
        // Subtle warped diagonal barb ridge (non-periodic) for unmistakable keratin barb lines in G1 & macros
        float barbWarp = barbCoord * 44.0f * jFreq + fiber1 * 1.15f;
        float ridge = 0.5f + 0.5f * sin(barbWarp * BIO_TWO_PI + seed01 * 31.0f);
        barbGroove = lerp(0.5f, ridge * 0.45f + fiber1 * 0.35f + fiber2 * 0.20f, aaFade);

        // Organic split-barb notches along feather margins
        float plumZone = smoothstep(plumFrac + 0.12f, max(plumFrac - 0.15f, 0.0f), vCoord);
        float looseFactor = saturate((1.0f - barbZip) * 0.95f + plumZone * 0.65f);
        float splitNoise = noise2(float2(barbCoord * 20.0f * jFreq + seed01 * 29.0f, sideSign * 3.7f));
        float edgeDist = 1.0f - absU;
        float cutAmt = smoothstep(0.60f - looseFactor * 0.20f, 0.90f - looseFactor * 0.12f, splitNoise)
                     * (0.06f + 0.26f * looseFactor);
        if (renderMode != 2 && rachisMask < 0.25f && edgeDist < cutAmt) discard;

        // Strong analytic diagonal barb normal perturbation so light catches every barb!
        float fdx = (noise2(fUv1 + float2(0.35f, 0.0f)) - fiber1) * 0.55f
                  + cos(barbWarp * BIO_TWO_PI + seed01 * 31.0f) * 0.28f;
        float3 acrossBarb = bioSafeNormalize(t * cos(barbAngle) - b * sideSign * sin(barbAngle), b);
        n = bioSafeNormalize(n + acrossBarb * (fdx * aaFade * (1.0f - rachisMask * 0.65f)), n);

        // Deep root-to-tip contact AO + per-feather melanin variation + subtle laced rim (eliminates flat gray breast!)
        float rootAO = 0.44f + 0.62f * smoothstep(0.0f, 0.72f, vCoord);
        float melaninVar = 0.78f + 0.44f * fract(seed01 * 37.91f);
        float rimLace = smoothstep(0.55f, 0.95f, absU) * smoothstep(0.35f, 0.90f, vCoord);
        float rachisHighlight = smoothstep(0.35f, 0.85f, rachisMask);
        albedo *= rootAO * melaninVar;
        albedo += albedo * rimLace * 0.28f + float3(0.015f, 0.012f, 0.010f) * rimLace;
        albedo = lerp(albedo * (0.80f + 0.40f * barbGroove), albedo * 0.72f + float3(0.045f, 0.038f, 0.030f), rachisHighlight);
        albedo = lerp(albedo, lerp(albedo, float3(0.16f, 0.14f, 0.12f), 0.35f), plumZone * 0.60f);
        edgeThinness = saturate((1.0f - edgeDist) * (1.0f - rachisHighlight) * (0.65f + 0.35f * looseFactor));
    }

    float shadowVis = evalShadowPCF(inp.worldPos, n, keyL);
    float3 shadowedKeyCol = keyCol * lerp(0.18f, 1.0f, shadowVis);

    if (renderMode == 1) {
        float3 clay = (matId == 1) ? float3(0.68f, 0.24f, 0.22f)
                    : (matId == 2) ? float3(0.76f, 0.66f, 0.44f)
                    : (matId == 3) ? float3(0.72f, 0.60f, 0.32f)
                    : (matId == 4) ? float3(0.14f, 0.10f, 0.08f)
                    : float3(0.64f, 0.56f, 0.50f);
        float3 col = clay * (saturate(dot(n, keyL)) * shadowedKeyCol * BIO_INV_PI
                           + saturate(dot(n, fillL)) * fillCol * BIO_INV_PI)
                   + evalHemisphereIBL(n, clay, envInt * 1.1f);
        return float4(linearToSRGB(acesTonemap(col)), 1.0f);
    }
    if (renderMode == 2) {
        float3 rcol = tractPalette(tractId);
        return float4(linearToSRGB(acesTonemap(rcol * (0.55f + 0.45f * saturate(dot(n, keyL))) * 1.1f)), 1.0f);
    }
    if (renderMode == 4 && (matId == 5 || matId == 6)) {
        float3 idTint = float3(0.72f + 0.45f * fract(seed01 * 7.13f),
                               0.68f + 0.42f * fract(seed01 * 13.71f),
                               0.64f + 0.40f * fract(seed01 * 23.37f));
        albedo = lerp(albedo, albedo * idTint * 1.25f, 0.48f);
    }
    if (renderMode == 5 && (matId == 5 || matId == 6)) {
        float3 clay = float3(0.58f, 0.55f, 0.51f) * (0.92f + 0.16f * barbGroove);
        float layerVis = bioFeatherLayerShadow(dot(n, keyL), inp.layer_irid.y, inp.layer_irid.x);
        float3 col = clay * (saturate(dot(n, keyL)) * shadowedKeyCol * layerVis * BIO_INV_PI
                           + saturate(dot(n, fillL)) * fillCol * BIO_INV_PI)
                   + evalHemisphereIBL(n, clay, envInt * 1.15f);
        return float4(linearToSRGB(acesTonemap(col)), 1.0f);
    }

    float3 radiance = float3(0.0f);
    if (matId == 0 || matId == 1) {
        // Smooth per-pixel SDF facial mask transition on head (eliminates polygonal seam!)
        float2 pUv = inp.worldPos.yz * 210.0f + inp.worldPos.xy * 130.0f;
        float p0 = noise2(pUv), px = noise2(pUv + float2(0.35f, 0.0f)), py = noise2(pUv + float2(0.0f, 0.35f));
        float faceEdgeNoise = (noise2(inp.worldPos.yz * 48.0f) - 0.5f) * 0.010f;
        float headWarm = smoothstep(0.35f, 0.44f, inp.worldPos.z);
        float3 featheredSkin = lerp(float3(0.07f, 0.055f, 0.045f), float3(0.46f, 0.15f, 0.03f), headWarm);

        float faceMask = (matId == 1) ? 1.0f : 0.0f;
        if (inp.worldPos.z > 0.445f && inp.worldPos.z < 0.516f && inp.worldPos.y < -0.075f) {
            float yBlend = smoothstep(-0.090f + faceEdgeNoise, -0.106f + faceEdgeNoise, inp.worldPos.y);
            float zBlend = smoothstep(0.452f + faceEdgeNoise, 0.466f + faceEdgeNoise, inp.worldPos.z)
                         * smoothstep(0.518f, 0.508f, inp.worldPos.z);
            faceMask = max(faceMask * smoothstep(-0.088f, -0.102f, inp.worldPos.y), yBlend * zBlend);
            if (inp.worldPos.z > 0.515f || inp.worldPos.z < 0.478f && inp.worldPos.y < -0.118f) faceMask = (matId == 1) ? 1.0f : faceMask;
        }
        if (faceMask > 0.05f) {
            n = bioSafeNormalize(n + (t * (p0 - px) + b * (p0 - py)) * (1.4f * faceMask), n);
        }
        albedo = lerp(featheredSkin, float3(0.72f, 0.085f, 0.085f) * (0.90f + 0.18f * p0), faceMask);
        SkinParams sp;
        sp.albedo = albedo;
        sp.oilRoughness = lerp(0.44f, 0.30f, faceMask);
        sp.microWrinkleRoughness = lerp(0.76f, 0.62f, faceMask);
        sp.oilWeight = lerp(0.25f, 0.48f, faceMask);
        sp.f0 = lerp(0.025f, 0.032f, faceMask);
        sp.sssDistanceRGB = lerp(float3(0.45f, 0.22f, 0.16f), float3(0.82f, 0.20f, 0.12f), faceMask);
        sp.sssStrength = lerp(0.45f, 0.88f, faceMask);
        sp.thickness = clamp(inp.color_extra.w, 0.08f, 0.95f);
        sp.translucencyTint = float3(0.98f, 0.18f, 0.08f);
        sp.normalDistortion = 0.35f;
        sp.translucencyPower = 3.0f;
        radiance += evalSkinBRDF(sp, n, v, keyL, shadowedKeyCol);
        radiance += evalSkinBRDF(sp, n, v, fillL, fillCol);
        radiance += evalHemisphereIBL(n, albedo, envInt);
    } else if (matId == 2 || matId == 3) {
        if (matId == 3) {
            // Crisp horizontal arched overlapping avian tarsal & toe scutes with earthy cavity seams
            float arch = 0.28f * sin(u * 3.0f * BIO_TWO_PI);
            float scuteRow = inp.worldPos.z * 96.0f + vCoord * 18.0f + arch;
            float rowIdx = floor(scuteRow), rowF = fract(scuteRow);
            float colF = fract(u * 3.0f + 0.5f * fmod(rowIdx, 2.0f));
            float rowEdge = smoothstep(0.0f, 0.16f, rowF) * smoothstep(1.0f, 0.80f, rowF);
            float colEdge = smoothstep(0.0f, 0.10f, colF) * smoothstep(1.0f, 0.90f, colF);
            float archEdge = rowEdge * lerp(0.55f, 1.0f, colEdge);
            float micro = noise2(float2(u * 44.0f, inp.worldPos.z * 180.0f));
            float dirtSeam = 1.0f - archEdge;
            n = bioSafeNormalize(n + t * ((0.45f - rowF) * 0.70f) + b * ((0.5f - colF) * 0.18f), n);
            albedo = lerp(albedo * (0.90f + 0.16f * micro), float3(0.24f, 0.18f, 0.09f), dirtSeam * 0.65f);
        } else {
            // Beak/spur keratin growth striations + darker culmen/tomia shading
            float stria = noise2(float2(u * 62.0f, vCoord * 14.0f));
            float culmen = smoothstep(0.3f, 0.9f, n.z);
            albedo = lerp(albedo, albedo * 0.72f, culmen * 0.45f) * (0.90f + 0.16f * stria);
        }
        KeratinParams kp;
        kp.albedo = albedo; kp.ior = 1.54f; kp.growthTangent = t;
        kp.roughnessAlong = (matId == 2) ? 0.28f : 0.44f;
        kp.roughnessAcross = (matId == 2) ? 0.42f : 0.58f;
        kp.tipThinness = clamp(inp.color_extra.w, 0.0f, 0.85f);
        kp.tipScatterTint = float3(0.95f, 0.72f, 0.38f);
        kp.wearGloss = (matId == 2) ? 0.45f : 0.20f;
        radiance += evalKeratinBRDF(kp, n, v, keyL, shadowedKeyCol);
        radiance += evalKeratinBRDF(kp, n, v, fillL, fillCol);
        radiance += evalHemisphereIBL(n, albedo, envInt);
    } else if (matId == 4) {
        // Expressive wet avian eye: fibrous amber-orange iris + dark limbal ring + deep pupil + crisp corneal glint
        float2 eyeUV = float2(u, vCoord) * 2.0f - 1.0f;
        float r = length(eyeUV);
        float ang = atan2(eyeUV.y, eyeUV.x);
        float irisFibers = noise2(float2(ang * 9.0f, r * 14.0f));
        float3 irisCol = lerp(float3(0.95f, 0.44f, 0.04f), float3(0.58f, 0.18f, 0.02f), smoothstep(0.45f, 0.90f, r));
        irisCol *= (0.85f + 0.30f * irisFibers);
        irisCol = lerp(irisCol, float3(0.08f, 0.03f, 0.01f), smoothstep(0.84f, 0.96f, r)); // dark limbal ring
        float3 eyeAlb = lerp(float3(0.008f, 0.008f, 0.010f), irisCol, smoothstep(0.34f, 0.42f, r));
        float3 h = bioSafeNormalize(v + keyL, n);
        float spec = bioDGGX(saturate(dot(n, h)), 0.032f) * bioVSmithGGXCorrelated(max(dot(n, v), BIO_EPS), saturate(dot(n, keyL)), 0.032f);
        float fres = bioFresnelDielectric(saturate(dot(v, h)), 1.0f, 1.44f);
        radiance = eyeAlb * (saturate(dot(n, keyL)) * shadowedKeyCol * BIO_INV_PI + evalHemisphereIBL(n, float3(1.0f), envInt))
                 + float3(spec * fres * saturate(dot(n, keyL))) * shadowedKeyCol * 2.8f;
    } else {
        // Silky, matte-anisotropic biological feather BRDF (ZERO harsh white plastic glare!)
        float ca = cos(barbAngle), sa = sin(barbAngle);
        FeatherParams fp;
        fp.albedo = albedo;
        fp.barbTangentL = bioSafeNormalize(t * ca - b * sa, t);
        fp.barbTangentR = bioSafeNormalize(t * ca + b * sa, t);
        fp.sideWeight = smoothstep(-0.08f, 0.08f, u);
        fp.roughnessAlongBarb = lerp(0.60f, 0.48f, barbZip);
        fp.roughnessAcrossBarb = lerp(0.86f, 0.68f, barbZip);
        fp.sheenWeight = lerp(0.30f, 0.20f, barbZip);
        fp.sheenRoughness = 0.58f;
        fp.sheenTint = lerp(albedo * 1.10f + float3(0.05f), float3(0.92f, 0.84f, 0.72f), 0.25f);
        fp.edgeThinness = edgeThinness;
        fp.layerOverlapHeight = inp.layer_irid.y;
        fp.layerDepth = inp.layer_irid.x;
        fp.f0 = 0.016f;

        float3 featherKey = evalFeatherBRDF(fp, n, v, keyL, shadowedKeyCol);
        float3 featherFill = evalFeatherBRDF(fp, n, v, fillL, fillCol);
        float3 featherIbl = evalHemisphereIBL(n, albedo, envInt);
        radiance = featherKey + featherFill + featherIbl;

        if (matId == 6 && inp.layer_irid.z > 0.01f) {
            IridescenceParams ip;
            ip.baseAlbedo = float3(0.015f, 0.042f, 0.036f);
            ip.roughness = 0.48f; // velvety dark emerald/petrol-blue iridescence — ZERO white plastic glare!
            ip.filmThicknessNm = inp.layer_irid.w + 26.0f * (vCoord - 0.5f);
            ip.filmIOR = 1.72f; ip.baseIOR = 1.56f; ip.mediumIOR = 1.0f;
            ip.braggStrength = 0.42f; ip.braggLayers = 4.0f;
            ip.mixWeight = inp.layer_irid.z * 0.72f;

            float3 iridKey = evalIridescenceBRDF(ip, n, v, keyL, shadowedKeyCol) * 0.55f;
            float3 iridFill = evalIridescenceBRDF(ip, n, v, fillL, fillCol) * 0.65f;
            float mixW = saturate(inp.layer_irid.z) * 0.62f * (1.0f - 0.5f * rachisMask);
            radiance = lerp(radiance, iridKey + iridFill + featherIbl * 0.85f, mixW);
        }
    }
    return float4(linearToSRGB(acesTonemap(max(radiance, float3(0.0f)))), 1.0f);
}
