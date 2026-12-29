// AETHERA BIO-SURFACE R7 — Worker B: Photographic Neutral Studio PBR Shader
// Samples Startup GPU-Baked 2048x2048x11-mip Feather Atlas (16x Aniso).
// Implements directional barb-aligned anisotropic GGX, keratin rachis specular,
// physically bounded barb-angle iridescence, backlit translucency, and neutral studio IBL.
// Cross-API validated via `slangc` -> Metal MSL & Vulkan SPIR-V. License: MIT.

static const float PI     = 3.14159265359f;
static const float INV_PI = 0.31830988618f;
static const float EPS    = 1e-5f;

struct FeatherVertexR7 {
    float4 pos_u;        // xyz local 3D pos, w = u [-1..1]
    float4 normal_v;     // xyz local 3D normal, w = v [0..1]
    float4 tangent_tid;  // xyz local rachis tangent, w = family_id
    float4 bitan_rachis; // xyz local vane right axis, w = geometric rachis weight
    float4 meta;         // x = barbAngleRad, y = barbZip, z = iridStrength, w = filmThicknessNm
};

struct StudioUniformsR7 {
    float4x4 viewProj;
    float4x4 modelMat;
    float4   camPos_mode;     // xyz = camPos, w = renderMode (0=PBR, 1=BaseColor, 2=Normal, 3=Roughness, 4=Alpha)
    float4   keyDir_int;      // xyz = key light dir, w = intensity
    float4   fillDir_int;     // xyz = fill light dir, w = intensity
    float4   rimDir_int;      // xyz = rim/back light dir, w = intensity
    float4   studioParams;    // x = envIntensity, y = exposure, z = alphaMode, w = familyIdOverride
};

[[vk::binding(0, 0)]] ConstantBuffer<StudioUniformsR7> gStudio;
[[vk::binding(1, 0)]] StructuredBuffer<FeatherVertexR7> gVertices;
[[vk::binding(2, 0)]] Texture2D<float4> gAtlasAlbAlpha;
[[vk::binding(3, 0)]] Texture2D<float4> gAtlasNormalHeight;
[[vk::binding(4, 0)]] Texture2D<float4> gAtlasRMA;
[[vk::binding(5, 0)]] Texture2D<float4> gAtlasBarbMeta;
[[vk::binding(6, 0)]] SamplerState gAnisoSampler;

struct VSOut {
    float4 clipPos     : SV_Position;
    float3 worldPos    : TEXCOORD0;
    float3 worldNormal : TEXCOORD1;
    float3 worldTang   : TEXCOORD2;
    float3 worldBitan  : TEXCOORD3;
    float4 uv_tid_rach : TEXCOORD4; // x=u, y=v, z=tid, w=geoRachis
    float4 meta        : TEXCOORD5; // x=barbAngle, y=barbZip, z=iridStr, w=filmNm
};

float3 safeNormalize(float3 v, float3 fb) {
    float l2 = dot(v, v);
    return (l2 > 1e-10f) ? (v * rsqrt(l2)) : fb;
}

float3 srgbToLinear(float3 c) {
    c = max(c, float3(0.0f));
    float3 lo = c / 12.92f;
    float3 hi = pow((c + 0.055f) / 1.055f, float3(2.4f));
    return lerp(lo, hi, step(float3(0.04045f), c));
}

float3 linearToSRGB(float3 c) {
    c = max(c, float3(0.0f));
    float3 lo = c * 12.92f;
    float3 hi = 1.055f * pow(c, float3(1.0f / 2.4f)) - 0.055f;
    return lerp(lo, hi, step(float3(0.0031308f), c));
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
    val = lerp(float3(luma), val, 1.14f);
    return pow(saturate(val), float3(2.25f));
}

// Anisotropic GGX NDF (Burley / Heitz)
float D_GGX_Aniso(float ndh, float tdh, float bdh, float ax, float ay) {
    float a2 = ax * ay;
    float3 v = float3(ay * tdh, ax * bdh, a2 * ndh);
    float v2 = dot(v, v);
    float w2 = a2 / max(v2, EPS);
    return a2 * w2 * w2 * INV_PI;
}

float V_SmithGGX_Aniso(float ndv, float ndl, float tdv, float bdv, float tdl, float bdl, float ax, float ay) {
    float lv = ndl * length(float3(ax * tdv, ay * bdv, ndv));
    float ll = ndv * length(float3(ax * tdl, ay * bdl, ndl));
    return 0.5f / max(lv + ll, EPS);
}

float3 F_Schlick(float vdh, float3 f0) {
    float f = pow(1.0f - saturate(vdh), 5.0f);
    return f0 + (1.0f - f0) * f;
}

// Physically bounded thin-film melanin-keratin iridescence (emerald-green / petrol-blue)
float3 evalThinFilmIridescence(float cosTheta, float filmNm, float barbAnisoShift) {
    // Optical path difference in keratin/melanin cortex (n ~ 1.68)
    float sin2t = max(1.0f - cosTheta * cosTheta, 0.0f);
    float cosFilm = sqrt(max(1.0f - sin2t / (1.68f * 1.68f), 0.05f));
    float opd = 2.0f * 1.68f * filmNm * cosFilm * (1.0f + 0.22f * barbAnisoShift);
    // Spectral evaluation at R(635nm), G(532nm), B(465nm)
    float3 phase = (TWO_PI_IRID * opd) / float3(635.0f, 532.0f, 465.0f);
    float3 interference = 0.5f + 0.5f * cos(phase + float3(0.55f, 0.05f, -0.45f));
    // Physically bounded avian emerald/petrol palette (deep, never matte neon green)
    float3 emeraldPetrol = interference * float3(0.08f, 0.58f, 0.54f);
    return clamp(emeraldPetrol, float3(0.0f), float3(0.55f));
}
static const float TWO_PI_IRID = 6.28318530718f;

// Neutral Photographic Studio IBL (overhead softbox + side reflectors + charcoal floor bounce)
float3 evalNeutralStudioIBL(float3 n, float3 rDir, float3 albedo, float rough, float3 f0) {
    float up = saturate(n.z * 0.5f + 0.5f);
    float3 studioDiff = lerp(float3(0.08f, 0.085f, 0.092f), float3(0.42f, 0.43f, 0.45f), up);
    float sideRef = 1.0f - abs(n.z);
    studioDiff += float3(0.14f, 0.145f, 0.155f) * sideRef * 0.45f;

    float softboxTop   = smoothstep(0.46f, 0.90f, rDir.z) * lerp(1.0f, 0.20f, rough);
    float softboxRight = smoothstep(0.58f, 0.93f, dot(rDir, normalize(float3(0.75f, -0.30f, 0.58f)))) * lerp(1.3f, 0.20f, rough);
    float softboxLeft  = smoothstep(0.62f, 0.95f, dot(rDir, normalize(float3(-0.78f, -0.25f, 0.56f)))) * lerp(0.70f, 0.16f, rough);
    float3 envSpec = float3(0.16f, 0.17f, 0.18f) * (1.0f - rough * 0.72f)
                   + float3(0.95f, 0.94f, 0.92f) * softboxTop * 0.36f
                   + float3(1.00f, 0.97f, 0.93f) * softboxRight * 0.58f
                   + float3(0.90f, 0.94f, 1.00f) * softboxLeft * 0.28f;

    float ndv = saturate(dot(n, normalize(rDir + n)));
    float3 fres = F_Schlick(ndv, f0) * lerp(1.0f, 0.28f, rough);
    return albedo * studioDiff * INV_PI + envSpec * fres;
}

float3 evalStudioLight(
    float3 lDir, float3 lCol, float3 n, float3 v, float3 tBarb, float3 bBarb,
    float3 albedo, float rough, float rachisMask, float plumMask, float translucency,
    float iridMask, float filmNm
) {
    float ndlRaw = dot(n, lDir);
    float ndl    = saturate(ndlRaw);
    float ndv    = max(dot(n, v), 0.04f);

    float3 h   = safeNormalize(v + lDir, n);
    float ndh  = saturate(dot(n, h));
    float vdh  = saturate(dot(v, h));

    // Diffuse with gentle wrap for fibrous keratin & plumulaceous down
    float wrap = lerp(0.14f, 0.48f, plumMask);
    float wrapNdl = saturate((ndlRaw + wrap) / (1.0f + wrap));
    float3 diff = albedo * wrapNdl * INV_PI;

    // Anisotropic specular along barb direction (isotropic glossy on keratinized rachis)
    float ax = clamp(lerp(rough * 0.58f, rough, rachisMask), 0.14f, 0.92f);
    float ay = clamp(lerp(rough * 1.52f, rough, rachisMask), 0.24f, 0.96f);
    float tdh = dot(tBarb, h), bdh = dot(bBarb, h);
    float tdv = dot(tBarb, v), bdv = dot(bBarb, v);
    float tdl = dot(tBarb, lDir), bdl = dot(bBarb, lDir);

    float D = D_GGX_Aniso(ndh, tdh, bdh, ax, ay);
    float V = V_SmithGGX_Aniso(ndv, max(ndl, 0.04f), tdv, bdv, tdl, bdl, ax, ay);
    float3 f0 = float3(lerp(0.024f, 0.048f, rachisMask));
    float3 F = F_Schlick(vdh, f0);
    float3 spec = (D * V) * F * ndl * lerp(1.0f, 0.30f, plumMask);

    // Fibrous grazing sheen (stronger in plumulaceous fluff & silky margins)
    float sheenPow = pow(1.0f - ndv, 3.4f) * (0.25f + 0.75f * wrapNdl);
    float3 sheenTint = lerp(albedo * 1.35f + float3(0.04f), float3(0.92f, 0.88f, 0.82f), 0.32f);
    float3 sheen = sheenTint * sheenPow * lerp(0.10f, 0.34f, plumMask) * (1.0f - rachisMask);

    // Physically bounded thin-film iridescence — purely directional specular/grazing sheen!
    // Keeps charcoal-black feathers authentically deep black in shadow, shimmering emerald/petrol on highlights!
    float3 irid = float3(0.0f);
    if (iridMask > 0.01f) {
        float barbAnisoShift = dot(tBarb, h);
        float3 filmCol = evalThinFilmIridescence(vdh, filmNm, barbAnisoShift);
        float iridLobe = D_GGX_Aniso(ndh, tdh, bdh, clamp(ax * 0.58f, 0.12f, 0.34f), clamp(ay * 0.72f, 0.22f, 0.52f))
                       * V * ndl;
        float grazingSheen = pow(1.0f - ndv, 3.2f) * ndl * 0.07f;
        irid = filmCol * (min(iridLobe * 0.32f, 0.68f) + grazingSheen) * iridMask;
    }

    // Backlit / subsurface transmission through thin feather tips & fluffy barbs
    float3 transDir = safeNormalize(-lDir - n * 0.32f, -lDir);
    float backScatter = pow(saturate(dot(v, transDir)), 2.2f);
    float3 transTint = saturate(albedo * float3(1.85f, 1.45f, 0.85f) + float3(0.045f, 0.030f, 0.012f));
    float3 trans = transTint * backScatter * translucency * 0.82f;

    return (diff + spec + sheen + irid + trans) * lCol;
}

[shader("vertex")]
VSOut vs_studio_r7(uint vid : SV_VertexID) {
    FeatherVertexR7 v = gVertices[vid];
    float4 wp = mul(gStudio.modelMat, float4(v.pos_u.xyz, 1.0f));
    float3 wn = safeNormalize(mul((float3x3)gStudio.modelMat, v.normal_v.xyz), float3(0, 0, 1));
    float3 wt = safeNormalize(mul((float3x3)gStudio.modelMat, v.tangent_tid.xyz), float3(0, 1, 0));
    float3 wb = safeNormalize(mul((float3x3)gStudio.modelMat, v.bitan_rachis.xyz), float3(1, 0, 0));

    VSOut o;
    o.clipPos     = mul(gStudio.viewProj, wp);
    o.worldPos    = wp.xyz;
    o.worldNormal = wn;
    o.worldTang   = wt;
    o.worldBitan  = wb;
    o.uv_tid_rach = float4(v.pos_u.w, v.normal_v.w, v.tangent_tid.w, v.bitan_rachis.w);
    o.meta        = v.meta;
    return o;
}

[shader("fragment")]
float4 fs_studio_r7(VSOut inp, bool isFrontFace : SV_IsFrontFace) : SV_Target0 {
    int renderMode = int(gStudio.camPos_mode.w + 0.5f);
    int tid = clamp(int(inp.uv_tid_rach.z + 0.5f), 0, 7);
    float u = inp.uv_tid_rach.x;
    float vCoord = inp.uv_tid_rach.y;

    // Sample 2048x2048x11-mip Startup GPU-Baked Feather Atlas (4x2 grid of 512x1024 cells)
    float col = float(tid % 4);
    float row = float(tid / 4);
    float2 cellUV  = float2(clamp(u * 0.5f + 0.5f, 0.002f, 0.998f), clamp(vCoord, 0.002f, 0.998f));
    float2 atlasUV = float2((col + cellUV.x) * 0.25f, (row + cellUV.y) * 0.5f);

    float4 albAlpha = gAtlasAlbAlpha.Sample(gAnisoSampler, atlasUV);
    float4 nrmH     = gAtlasNormalHeight.Sample(gAnisoSampler, atlasUV);
    float4 rma      = gAtlasRMA.Sample(gAnisoSampler, atlasUV);
    float4 bMeta    = gAtlasBarbMeta.Sample(gAnisoSampler, atlasUV);

    float alpha = albAlpha.a;
    // Mode 4 (Alpha/Coverage diagnostic) shows full continuous alpha gradient without hard clip
    if (renderMode == 4) {
        if (alpha < 0.01f) discard;
        return float4(alpha, alpha, alpha, 1.0f);
    }

    // Crisp anti-aliased alpha cutout for PBR & channel views (works with 4x MSAA alpha-to-coverage)
    if (alpha < 0.14f) discard;

    // Reconstruct tangent-space basis & apply baked 2048px barb+rachis normal
    float3 nGeo = safeNormalize(inp.worldNormal, float3(0, 0, 1));
    if (!isFrontFace) nGeo = -nGeo;
    float3 tGeo = safeNormalize(inp.worldTang - nGeo * dot(nGeo, inp.worldTang), float3(0, 1, 0));
    float3 bGeo = safeNormalize(cross(tGeo, nGeo), float3(1, 0, 0));
    // Ensure bGeo aligns with vane +X (right)
    if (dot(bGeo, inp.worldBitan) < 0.0f) bGeo = -bGeo;

    float3 tn = nrmH.xyz * 2.0f - 1.0f;
    float3 n  = safeNormalize(bGeo * (tn.x * 1.05f) + tGeo * (tn.y * 1.05f) + nGeo * max(tn.z, 0.18f), nGeo);

    // Channel diagnostic modes
    if (renderMode == 1) {
        // BaseColor (sRGB unlit)
        return float4(albAlpha.rgb, alpha);
    }
    if (renderMode == 2) {
        // World/Surface Normal visualization
        return float4(n * 0.5f + 0.5f, alpha);
    }
    if (renderMode == 3) {
        // Roughness diagnostic (grayscale)
        return float4(rma.r, rma.r, rma.r, alpha);
    }

    // Mode 0: Full Photographic Neutral Studio PBR Shading
    float3 albedo      = srgbToLinear(albAlpha.rgb);
    float  rough       = rma.r;
    float  barbAO      = rma.g;
    float  translucency = rma.b;
    float  rachisMask  = rma.a;
    float  barbAngle   = bMeta.r * PI;
    float  iridMask    = bMeta.g;
    float  filmVar     = bMeta.b;
    float  plumMask    = bMeta.a;

    // Exact world-space barb tangent direction (left vs right vane radiating from rachis)
    float side = (u >= 0.0f) ? 1.0f : -1.0f;
    float3 tBarbRaw = tGeo * cos(barbAngle) + bGeo * (side * sin(barbAngle));
    float3 tBarb = safeNormalize(tBarbRaw - n * dot(n, tBarbRaw), tGeo);
    float3 bBarb = safeNormalize(cross(n, tBarb), bGeo);

    float3 v     = safeNormalize(gStudio.camPos_mode.xyz - inp.worldPos, float3(0, 0, 1));
    float3 keyL  = safeNormalize(gStudio.keyDir_int.xyz,  float3(0.6f, -0.3f, 0.75f));
    float3 fillL = safeNormalize(gStudio.fillDir_int.xyz, float3(-0.7f, 0.2f, 0.65f));
    float3 rimL  = safeNormalize(gStudio.rimDir_int.xyz,  float3(-0.3f, 0.7f, -0.6f));

    // Neutral photographic studio 3-point rig
    float3 keyCol  = float3(1.00f, 0.98f, 0.95f) * gStudio.keyDir_int.w;
    float3 fillCol = float3(0.92f, 0.96f, 1.00f) * gStudio.fillDir_int.w;
    float3 rimCol  = float3(1.00f, 0.95f, 0.88f) * gStudio.rimDir_int.w;

    float filmNm = inp.meta.w + (filmVar - 0.5f) * 68.0f;

    float3 rad = float3(0.0f);
    rad += evalStudioLight(keyL,  keyCol,  n, v, tBarb, bBarb, albedo, rough, rachisMask, plumMask, translucency, iridMask, filmNm);
    rad += evalStudioLight(fillL, fillCol, n, v, tBarb, bBarb, albedo, rough, rachisMask, plumMask, translucency, iridMask, filmNm);
    rad += evalStudioLight(rimL,  rimCol,  n, v, tBarb, bBarb, albedo, rough, rachisMask, plumMask, translucency, iridMask * 0.5f, filmNm);

    // Neutral studio IBL
    float3 rDir = reflect(-v, n);
    float3 f0   = float3(lerp(0.024f, 0.048f, rachisMask));
    rad += evalNeutralStudioIBL(n, rDir, albedo, rough, f0) * gStudio.studioParams.x;

    // Apply 2048px barb micro-AO
    rad *= lerp(0.45f, 1.0f, barbAO);

    // Exposure & AgX Punchy filmic tonemap
    float3 finalRGB = linearToSRGB(tonemapAgX(rad * gStudio.studioParams.y));
    return float4(finalRGB, saturate((alpha - 0.14f) / 0.38f));
}
