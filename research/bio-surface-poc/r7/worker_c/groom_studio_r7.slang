// AETHERA BIO-SURFACE R7 — Worker C: 3-Layer Groom Studio Shader (Gate G3)
// Cross-API Slang shader (validated via `slangc` -> SPIR-V & Metal MSL).
// Features:
//   - 2048x2048 PCF shadow pass (bare anatomy + alpha-tested instanced feathers)
//   - Neutral photographic studio floor & realistic bare anatomy PBR (comb, beak, scaled tarsus, eyes)
//   - Instanced 3-layer feather PBR sampling Worker B's 2048x2048x11-mip GPU-baked atlas (16x Aniso)
//   - Normal Transfer (smooth body/envelope macro normal + crisp 2048px barb micro-detail)
//   - Soft Vertex Layer AO (zero artificial dark mud!)
//   - Anisotropic barb GGX, keratin rachis specular, bounded thin-film iridescence, AgX Punchy tonemap
// License: MIT

static const float PI     = 3.14159265359f;
static const float TWO_PI = 6.28318530718f;
static const float INV_PI = 0.31830988618f;
static const float EPS    = 1e-5f;

struct AnatomyVertexR7 {
    float4 pos_u;
    float4 normal_v;
    float4 tangent_mat; // w: 0=dermal, 1=comb/wattle, 2=beak/claw/spur, 3=tarsus/toe, 4=eye, 5=floor
    float4 color_extra;
    float4 meta;
};

struct FeatherVertexR7 {
    float4 pos_u;        // xyz local pos, w = u [-1..1]
    float4 normal_v;     // xyz local normal, w = v [0..1]
    float4 tangent_tid;  // xyz local rachis tangent, w = family_id [0..7]
    float4 bitan_rachis; // xyz local vane right axis, w = geo rachis weight
    float4 meta;         // x = barbAngleRad, y = barbZip, z = iridStrength, w = filmThicknessNm
};

struct FeatherInstanceR7 {
    float4 row0;          // (c0.x, c1.x, c2.x, pos.x)
    float4 row1;          // (c0.y, c1.y, c2.y, pos.y)
    float4 row2;          // (c0.z, c1.z, c2.z, pos.z)
    float4 tint_layer;    // rgb = tint, w = layerId (1..3)
    float4 bodyNormal_ao; // xyz = smooth target body normal, w = soft layer AO
    float4 meta;          // x = iridOverride, y = filmNmOverride, z = extraArchRad, w = tintBlend
};

struct SceneUniformsR7 {
    float4x4 viewProj;
    float4x4 lightViewProj;
    float4x4 modelMat;       // world offset for side-by-side breakdown
    float4   camPos_exposure; // xyz = camPos, w = exposure
    float4   keyDir_int;      // xyz = key light dir, w = intensity
    float4   fillDir_int;     // xyz = fill light dir, w = intensity
    float4   rimDir_int;      // xyz = rim light dir, w = intensity
    float4   studioParams;    // x = envIntensity, y = normalTransferWeight, z = isGround, w = reserved
};

// Binding layout (cleanly separated for Metal/Vulkan via Slang)
[[vk::binding(0, 0)]] ConstantBuffer<SceneUniformsR7>    gScene;
[[vk::binding(1, 0)]] StructuredBuffer<AnatomyVertexR7>  gAnatomyVerts;
[[vk::binding(2, 0)]] StructuredBuffer<FeatherVertexR7>  gFeatherVerts;
[[vk::binding(3, 0)]] StructuredBuffer<FeatherInstanceR7> gFeatherInsts;
[[vk::binding(4, 0)]] Texture2D<float4>                  gAtlasAlbAlpha;
[[vk::binding(5, 0)]] Texture2D<float4>                  gAtlasNormalHeight;
[[vk::binding(6, 0)]] Texture2D<float4>                  gAtlasRMA;
[[vk::binding(7, 0)]] Texture2D<float4>                  gAtlasBarbMeta;
[[vk::binding(8, 0)]] Texture2D<float>                   gShadowMap;
[[vk::binding(9, 0)]] SamplerState                       gAnisoSampler;
[[vk::binding(10, 0)]] SamplerState                      gShadowSampler;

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
    val = lerp(float3(luma), val, 1.10f);
    return pow(saturate(val), float3(2.22f));
}

// 3x3 PCF Shadow Lookup (2048x2048 depth map)
float sampleShadowPCF(float3 worldPos, float3 nrm, float biasScale) {
    float4 lp = mul(gScene.lightViewProj, float4(worldPos + nrm * (0.0022f * biasScale), 1.0f));
    float3 ndc = lp.xyz / max(lp.w, 1e-5f);
    float2 uv  = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
    if (uv.x <= 0.002f || uv.x >= 0.998f || uv.y <= 0.002f || uv.y >= 0.998f || ndc.z <= 0.0f || ndc.z >= 1.0f) {
        return 1.0f;
    }
    float texel = 1.0f / 2048.0f;
    float acc = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            float d = gShadowMap.SampleLevel(gShadowSampler, uv + float2(dx, dy) * texel * 1.45f, 0.0f);
            acc += (ndc.z <= d + 0.0014f) ? 1.0f : 0.0f;
        }
    }
    return acc / 9.0f;
}

float D_GGX(float ndh, float rough) {
    float a = max(rough * rough, 0.004f);
    float a2 = a * a;
    float d = (ndh * ndh) * (a2 - 1.0f) + 1.0f;
    return a2 / max(PI * d * d, EPS);
}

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
    return f0 + (1.0f - f0) * pow(1.0f - saturate(vdh), 5.0f);
}

// Physically bounded thin-film melanin-keratin iridescence (deep dark petrol-emerald sheen)
float3 evalThinFilmIridescence(float cosTheta, float filmNm, float barbAnisoShift) {
    float sin2t = max(1.0f - cosTheta * cosTheta, 0.0f);
    float cosFilm = sqrt(max(1.0f - sin2t / (1.68f * 1.68f), 0.05f));
    float opd = 2.0f * 1.68f * filmNm * cosFilm * (1.0f + 0.22f * barbAnisoShift);
    float3 phase = (TWO_PI * opd) / float3(635.0f, 532.0f, 465.0f);
    float3 interference = 0.5f + 0.5f * cos(phase + float3(0.55f, 0.05f, -0.45f));
    float3 emeraldPetrol = interference * float3(0.035f, 0.30f, 0.34f);
    return clamp(emeraldPetrol, float3(0.0f), float3(0.32f));
}

// Smooth local-space longitudinal arch boost (for crescent rooster tail sickles)
void applyExtraArch(inout float3 lp, inout float3 ln, inout float3 lt, float v, float extraArch) {
    if (abs(extraArch) > 1e-4f) {
        float th = extraArch * v * 0.72f;
        float ct = cos(th), st = sin(th);
        lp = float3(lp.x, lp.y * ct + lp.z * st, -lp.y * st + lp.z * ct);
        float thN = extraArch * v * 1.05f;
        float cn = cos(thN), sn = sin(thN);
        ln = float3(ln.x, ln.y * cn + ln.z * sn, -ln.y * sn + ln.z * cn);
        lt = float3(lt.x, lt.y * cn + lt.z * sn, -lt.y * sn + lt.z * cn);
    }
}

// Bright Neutral Photographic Studio Cyclorama IBL
float3 evalStudioIBL(float3 n, float3 rDir, float3 albedo, float rough, float3 f0) {
    float up = saturate(n.z * 0.5f + 0.5f);
    float3 studioDiff = lerp(float3(0.15f, 0.155f, 0.165f), float3(0.68f, 0.69f, 0.71f), up);
    float sideRef = 1.0f - abs(n.z);
    studioDiff += float3(0.18f, 0.185f, 0.195f) * sideRef * 0.42f;

    float softTop   = smoothstep(0.45f, 0.90f, rDir.z) * lerp(1.0f, 0.22f, rough);
    float softRight = smoothstep(0.56f, 0.92f, dot(rDir, normalize(float3(-0.62f, -0.42f, 0.66f)))) * lerp(1.2f, 0.22f, rough);
    float softLeft  = smoothstep(0.60f, 0.94f, dot(rDir, normalize(float3( 0.68f,  0.32f, 0.65f)))) * lerp(0.75f, 0.18f, rough);
    float3 envSpec = float3(0.26f, 0.27f, 0.28f) * (1.0f - rough * 0.70f)
                   + float3(0.98f, 0.97f, 0.95f) * softTop * 0.40f
                   + float3(1.00f, 0.98f, 0.94f) * softRight * 0.56f
                   + float3(0.92f, 0.95f, 1.00f) * softLeft * 0.28f;

    float ndv = saturate(dot(n, normalize(rDir + n)));
    float3 fres = F_Schlick(ndv, f0) * lerp(1.0f, 0.22f, rough);
    return albedo * studioDiff * INV_PI + envSpec * fres * 0.42f;
}

// ============================================================================
// 1. SHADOW PASSES (Anatomy + Instanced Alpha-Tested Feathers)
// ============================================================================
struct ShadowVSOut {
    float4 clipPos : SV_Position;
    float3 uv_tid  : TEXCOORD0;
};

[shader("vertex")]
float4 vs_shadow_anatomy(uint vid : SV_VertexID) : SV_Position {
    AnatomyVertexR7 v = gAnatomyVerts[vid];
    float4 wp = mul(gScene.modelMat, float4(v.pos_u.xyz, 1.0f));
    return mul(gScene.lightViewProj, wp);
}

[shader("vertex")]
ShadowVSOut vs_shadow_feather(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    FeatherVertexR7 v = gFeatherVerts[vid];
    FeatherInstanceR7 inst = gFeatherInsts[iid];
    float3 lp = v.pos_u.xyz;
    float3 ln = v.normal_v.xyz;
    float3 lt = v.tangent_tid.xyz;
    applyExtraArch(lp, ln, lt, v.normal_v.w, inst.meta.z);
    float3 instPos = float3(
        dot(inst.row0.xyz, lp) + inst.row0.w,
        dot(inst.row1.xyz, lp) + inst.row1.w,
        dot(inst.row2.xyz, lp) + inst.row2.w
    );
    float4 wp = mul(gScene.modelMat, float4(instPos, 1.0f));
    ShadowVSOut o;
    o.clipPos = mul(gScene.lightViewProj, wp);
    o.uv_tid  = float3(v.pos_u.w, v.normal_v.w, v.tangent_tid.w);
    return o;
}

[shader("fragment")]
void fs_shadow_feather(ShadowVSOut inp) {
    int tid = clamp(int(inp.uv_tid.z + 0.5f), 0, 7);
    float col = float(tid % 4);
    float row = float(tid / 4);
    float2 cellUV = float2(clamp(inp.uv_tid.x * 0.5f + 0.5f, 0.002f, 0.998f), clamp(inp.uv_tid.y, 0.002f, 0.998f));
    float2 atlasUV = float2((col + cellUV.x) * 0.25f, (row + cellUV.y) * 0.5f);
    float alpha = gAtlasAlbAlpha.Sample(gAnisoSampler, atlasUV).a;
    if (alpha < 0.28f) discard;
}

// ============================================================================
// 2. BARE ANATOMY & STUDIO FLOOR PASS
// ============================================================================
struct AnatomyVSOut {
    float4 clipPos     : SV_Position;
    float3 worldPos    : TEXCOORD0;
    float3 worldNormal : TEXCOORD1;
    float3 uv_mat      : TEXCOORD2;
};

[shader("vertex")]
AnatomyVSOut vs_anatomy_r7(uint vid : SV_VertexID) {
    AnatomyVertexR7 v = gAnatomyVerts[vid];
    float4 wp = mul(gScene.modelMat, float4(v.pos_u.xyz, 1.0f));
    float3 wn = safeNormalize(mul((float3x3)gScene.modelMat, v.normal_v.xyz), float3(0, 0, 1));
    AnatomyVSOut o;
    o.clipPos     = mul(gScene.viewProj, wp);
    o.worldPos    = wp.xyz;
    o.worldNormal = wn;
    o.uv_mat      = float3(v.pos_u.w, v.normal_v.w, v.tangent_mat.w);
    return o;
}

[shader("fragment")]
float4 fs_anatomy_r7(AnatomyVSOut inp) : SV_Target0 {
    float3 n = safeNormalize(inp.worldNormal, float3(0, 0, 1));
    float3 v = safeNormalize(gScene.camPos_exposure.xyz - inp.worldPos, float3(0, 0, 1));
    float3 keyL  = safeNormalize(gScene.keyDir_int.xyz,  float3(-0.55f, -0.52f, 0.85f));
    float3 fillL = safeNormalize(gScene.fillDir_int.xyz, float3( 0.65f,  0.48f, 0.42f));
    float3 rimL  = safeNormalize(gScene.rimDir_int.xyz,  float3( 0.25f,  0.75f, 0.55f));

    float sh = sampleShadowPCF(inp.worldPos, n, 1.0f);

    // Studio Cyclorama Floor
    if (gScene.studioParams.z > 0.5f) {
        float dist = length(inp.worldPos.xy);
        float fade = smoothstep(0.55f, 3.2f, dist);
        // Clean neutral photographic studio gray floor with soft contact shadow
        float3 baseFloor = float3(0.68f, 0.69f, 0.71f);
        float shadowFactor = lerp(0.52f, 1.0f, sh);
        float3 floorCol = baseFloor * shadowFactor;
        float3 bgCol = float3(0.70f, 0.715f, 0.735f);
        float3 finalLin = lerp(floorCol, bgCol, fade);
        return float4(linearToSRGB(tonemapAgX(finalLin * gScene.camPos_exposure.w)), 1.0f);
    }

    int matId = int(inp.uv_mat.z + 0.5f);
    // Bare facial skin around eyes, cheek, and base of comb/beak is crimson-red (matching ref_rooster_adult.jpg!)
    float3 localP = inp.worldPos - float3(gScene.modelMat[0][3], gScene.modelMat[1][3], gScene.modelMat[2][3]);
    bool isBareFaceSkin = (matId == 0 && localP.y < -0.096f && localP.z > 0.442f);
    float3 albedo = float3(0.028f, 0.024f, 0.024f); // 0: dermal under-skin (deep charcoal, never gray/pink!)
    float rough   = 0.72f;
    float sssWrap = 0.16f;
    float3 f0     = float3(0.028f);

    if (matId == 1 || isBareFaceSkin) {
        // Comb, wattles, earlobes, bare facial skin: rich fleshy crimson-red with subtle bump & SSS wrap
        float micro = 0.92f + 0.08f * sin(inp.worldPos.y * 520.0f) * cos(inp.worldPos.z * 520.0f);
        albedo  = float3(0.46f, 0.024f, 0.020f) * micro;
        rough   = 0.44f;
        sssWrap = 0.36f;
        f0      = float3(0.036f);
    } else if (matId == 2) {
        // Beak, claws, spurs: warm ivory-horn keratin with subtle dark culmen shading
        float tipDark = smoothstep(0.455f, 0.482f, inp.worldPos.z);
        albedo  = lerp(float3(0.44f, 0.34f, 0.18f), float3(0.24f, 0.18f, 0.11f), tipDark * 0.45f);
        rough   = 0.34f;
        sssWrap = 0.12f;
        f0      = float3(0.042f);
    } else if (matId == 3) {
        // Tarsometatarsus & articulated toes: warm yellow-ochre avian scutella scales (ref_rooster_adult.jpg)
        float scaleRing = 0.5f + 0.5f * sin(inp.worldPos.z * 480.0f + sin(inp.worldPos.y * 220.0f) * 0.6f);
        float scaleDark = lerp(0.84f, 1.05f, smoothstep(0.15f, 0.75f, scaleRing));
        albedo  = float3(0.56f, 0.38f, 0.12f) * scaleDark;
        rough   = 0.52f;
        sssWrap = 0.18f;
        f0      = float3(0.032f);
    } else if (matId == 4) {
        // Glossy avian eye: amber-orange iris ring + deep black pupil
        float eyeAngle = abs(dot(n, float3(1, 0, 0)));
        albedo  = lerp(float3(0.55f, 0.16f, 0.015f), float3(0.008f, 0.008f, 0.010f), smoothstep(0.80f, 0.92f, eyeAngle));
        rough   = 0.08f;
        sssWrap = 0.05f;
        f0      = float3(0.055f);
    }

    float3 keyCol  = float3(1.00f, 0.98f, 0.95f) * gScene.keyDir_int.w;
    float3 fillCol = float3(0.92f, 0.96f, 1.00f) * gScene.fillDir_int.w;
    float3 rimCol  = float3(1.00f, 0.96f, 0.90f) * gScene.rimDir_int.w;

    float3 rad = float3(0.0f);
    // Key light (shadowed)
    {
        float ndl = saturate((dot(n, keyL) + sssWrap) / (1.0f + sssWrap));
        float3 h  = safeNormalize(v + keyL, n);
        float D   = D_GGX(saturate(dot(n, h)), rough);
        float3 F  = F_Schlick(saturate(dot(v, h)), f0);
        float3 spec = F * D * 0.25f * saturate(dot(n, keyL));
        rad += (albedo * ndl * INV_PI + spec) * keyCol * lerp(0.28f, 1.0f, sh);
    }
    // Fill light
    {
        float ndl = saturate((dot(n, fillL) + sssWrap) / (1.0f + sssWrap));
        rad += albedo * ndl * INV_PI * fillCol;
    }
    // Rim light
    {
        float ndl = saturate((dot(n, rimL) + sssWrap) / (1.0f + sssWrap));
        rad += albedo * ndl * INV_PI * rimCol * 0.65f;
    }

    float3 rDir = reflect(-v, n);
    rad += evalStudioIBL(n, rDir, albedo, rough, f0) * gScene.studioParams.x;

    return float4(linearToSRGB(tonemapAgX(rad * gScene.camPos_exposure.w)), 1.0f);
}

// ============================================================================
// 3. 3-LAYER INSTANCED FEATHER PBR PASS (2048px Atlas + Normal Transfer + Soft Layer AO)
// ============================================================================
struct FeatherVSOut {
    float4 clipPos     : SV_Position;
    float3 worldPos    : TEXCOORD0;
    float3 worldNormal : TEXCOORD1;
    float3 worldTang   : TEXCOORD2;
    float3 worldBitan  : TEXCOORD3;
    float4 uv_tid_rach : TEXCOORD4; // x=u, y=v, z=tid, w=geoRachis
    float4 bodyNrm_ao  : TEXCOORD5; // xyz = macro body normal, w = soft layer AO
    float4 tint_blend  : TEXCOORD6; // rgb = tint, w = tintBlend
    float4 meta        : TEXCOORD7; // x = iridOverride, y = filmNm, z = seed01, w = layerId
};

[shader("vertex")]
FeatherVSOut vs_feather_r7(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    FeatherVertexR7 v = gFeatherVerts[vid];
    FeatherInstanceR7 inst = gFeatherInsts[iid];

    float3 lp = v.pos_u.xyz;
    float3 ln = v.normal_v.xyz;
    float3 lt = v.tangent_tid.xyz;
    applyExtraArch(lp, ln, lt, v.normal_v.w, inst.meta.z);

    float3 instPos = float3(
        dot(inst.row0.xyz, lp) + inst.row0.w,
        dot(inst.row1.xyz, lp) + inst.row1.w,
        dot(inst.row2.xyz, lp) + inst.row2.w
    );
    float3x3 instRot = float3x3(inst.row0.xyz, inst.row1.xyz, inst.row2.xyz);
    float3 instNrm = safeNormalize(mul(instRot, ln), inst.bodyNormal_ao.xyz);
    float3 instTan = safeNormalize(mul(instRot, lt), float3(0, 1, 0));
    float3 instBit = safeNormalize(mul(instRot, v.bitan_rachis.xyz), float3(1, 0, 0));

    float4 wp = mul(gScene.modelMat, float4(instPos, 1.0f));
    float3x3 mod3 = (float3x3)gScene.modelMat;

    FeatherVSOut o;
    o.clipPos     = mul(gScene.viewProj, wp);
    o.worldPos    = wp.xyz;
    o.worldNormal = safeNormalize(mul(mod3, instNrm), float3(0, 0, 1));
    o.worldTang   = safeNormalize(mul(mod3, instTan), float3(0, 1, 0));
    o.worldBitan  = safeNormalize(mul(mod3, instBit), float3(1, 0, 0));
    o.uv_tid_rach = float4(v.pos_u.w, v.normal_v.w, v.tangent_tid.w, v.bitan_rachis.w);
    o.bodyNrm_ao  = float4(safeNormalize(mul(mod3, inst.bodyNormal_ao.xyz), float3(0, 0, 1)), inst.bodyNormal_ao.w);
    o.tint_blend  = float4(inst.tint_layer.rgb, inst.meta.w);
    float filmNm  = (inst.meta.y > 1.0f) ? inst.meta.y : v.meta.w;
    o.meta        = float4(inst.meta.x, filmNm, inst.meta.z, inst.tint_layer.w);
    return o;
}

float3 evalFeatherLight(
    float3 lDir, float3 lCol, float3 nMacro, float3 nMicro, float3 v, float3 tBarb, float3 bBarb,
    float3 albedo, float rough, float rachisMask, float plumMask, float translucency,
    float iridMask, float filmNm
) {
    // Macro diffuse uses Normal-Transferred normal (cohesive sculptural 3D volume, zero card faceting!)
    float ndlMacroRaw = dot(nMacro, lDir);
    float wrap = lerp(0.18f, 0.52f, plumMask);
    float wrapNdl = saturate((ndlMacroRaw + wrap) / (1.0f + wrap));
    float3 diff = albedo * wrapNdl * INV_PI;

    // Micro anisotropic specular uses crisp 2048px barb normal!
    float ndl = saturate(dot(nMicro, lDir));
    float ndv = max(dot(nMicro, v), 0.04f);
    float3 h  = safeNormalize(v + lDir, nMicro);
    float ndh = saturate(dot(nMicro, h));
    float vdh = saturate(dot(v, h));

    float ax = clamp(lerp(rough * 0.58f, rough, rachisMask), 0.14f, 0.92f);
    float ay = clamp(lerp(rough * 1.52f, rough, rachisMask), 0.24f, 0.96f);
    float tdh = dot(tBarb, h), bdh = dot(bBarb, h);
    float tdv = dot(tBarb, v), bdv = dot(bBarb, v);
    float tdl = dot(tBarb, lDir), bdl = dot(bBarb, lDir);

    float D = D_GGX_Aniso(ndh, tdh, bdh, ax, ay);
    float V = V_SmithGGX_Aniso(ndv, max(ndl, 0.04f), tdv, bdv, tdl, bdl, ax, ay);
    float3 f0 = float3(lerp(0.024f, 0.048f, rachisMask));
    float3 F = F_Schlick(vdh, f0);
    float3 spec = (D * V) * F * ndl * lerp(1.0f, 0.28f, plumMask);

    // Fibrous grazing sheen (tinted strongly by feather albedo so black/copper feathers never wash out to white-gray!)
    float sheenPow = pow(1.0f - saturate(dot(nMacro, v)), 3.6f) * (0.25f + 0.75f * wrapNdl);
    float3 sheenTint = lerp(albedo * 1.45f + float3(0.012f), float3(0.88f, 0.82f, 0.74f), 0.12f);
    float3 sheen = sheenTint * sheenPow * lerp(0.06f, 0.18f, plumMask) * (1.0f - rachisMask);

    // Bounded thin-film emerald/petrol iridescence on tail sickles, rectrices & teal wing bar
    float3 irid = float3(0.0f);
    if (iridMask > 0.01f) {
        float barbAnisoShift = dot(tBarb, h);
        float3 filmCol = evalThinFilmIridescence(vdh, filmNm, barbAnisoShift);
        float iridLobe = D_GGX_Aniso(ndh, tdh, bdh, clamp(ax * 0.58f, 0.12f, 0.34f), clamp(ay * 0.72f, 0.22f, 0.52f))
                       * V * ndl;
        float grazingSheen = pow(1.0f - ndv, 3.2f) * saturate(ndlMacroRaw + 0.20f) * 0.055f;
        irid = filmCol * (min(iridLobe * 0.24f, 0.45f) + grazingSheen) * iridMask;
    }

    // Subsurface / backlit translucency through thin golden tips & down
    float3 transDir = safeNormalize(-lDir - nMacro * 0.32f, -lDir);
    float backScatter = pow(saturate(dot(v, transDir)), 2.2f);
    float3 transTint = saturate(albedo * float3(1.80f, 1.40f, 0.85f) + float3(0.03f, 0.02f, 0.008f));
    float3 trans = transTint * backScatter * translucency * 0.65f;

    return (diff + spec + sheen + irid + trans) * lCol;
}

[shader("fragment")]
float4 fs_feather_r7(FeatherVSOut inp, bool isFrontFace : SV_IsFrontFace) : SV_Target0 {
    int tid = clamp(int(inp.uv_tid_rach.z + 0.5f), 0, 7);
    float u = inp.uv_tid_rach.x;
    float vCoord = inp.uv_tid_rach.y;

    float col = float(tid % 4);
    float row = float(tid / 4);
    float2 cellUV  = float2(clamp(u * 0.5f + 0.5f, 0.002f, 0.998f), clamp(vCoord, 0.002f, 0.998f));
    float2 atlasUV = float2((col + cellUV.x) * 0.25f, (row + cellUV.y) * 0.5f);

    float4 albAlpha = gAtlasAlbAlpha.Sample(gAnisoSampler, atlasUV);
    float4 nrmH     = gAtlasNormalHeight.Sample(gAnisoSampler, atlasUV);
    float4 rma      = gAtlasRMA.Sample(gAnisoSampler, atlasUV);
    float4 bMeta    = gAtlasBarbMeta.Sample(gAnisoSampler, atlasUV);

    float alpha = albAlpha.a;
    if (alpha < 0.22f) discard;

    // Reconstruct local tangent-space basis & 2048px barb micro-normal
    float3 nGeo = safeNormalize(inp.worldNormal, float3(0, 0, 1));
    if (!isFrontFace) nGeo = -nGeo;
    float3 tGeo = safeNormalize(inp.worldTang - nGeo * dot(nGeo, inp.worldTang), float3(0, 1, 0));
    float3 bGeo = safeNormalize(cross(tGeo, nGeo), float3(1, 0, 0));
    if (dot(bGeo, inp.worldBitan) < 0.0f) bGeo = -bGeo;

    float3 tn     = nrmH.xyz * 2.0f - 1.0f;
    float3 nMicro = safeNormalize(bGeo * (tn.x * 1.0f) + tGeo * (tn.y * 1.0f) + nGeo * max(tn.z, 0.20f), nGeo);

    // Normal Transfer: blend smooth body/envelope normal with feather micro-normal for cohesive macro lighting!
    float3 nBody  = safeNormalize(inp.bodyNrm_ao.xyz, nGeo);
    float ntW     = gScene.studioParams.y; // ~0.58
    float3 nMacro = safeNormalize(lerp(nMicro, nBody, ntW), nBody);

    // Albedo from 2048px atlas + biological per-tract tinting
    float3 atlasLin = srgbToLinear(albAlpha.rgb);
    // Warm up basal gray root of hackles/saddle into rich copper-umber and darken breast/tail roots
    if (tid == 1 || tid == 2) {
        float baseMix = 1.0f - smoothstep(0.16f, 0.46f, vCoord);
        atlasLin = lerp(atlasLin, float3(0.18f, 0.042f, 0.008f), baseMix * 0.78f);
    } else if (tid == 0 || tid == 5 || tid == 6) {
        float rootDarken = lerp(0.22f, 1.0f, smoothstep(0.14f, 0.44f, vCoord));
        atlasLin *= rootDarken;
    }
    float3 tint     = inp.tint_blend.rgb;
    float  tBlend   = inp.tint_blend.w;
    // When tBlend > 0 (e.g. dark charcoal down or teal wing bar), preserve atlas barb value variation while recoloring!
    float  lumaMod  = clamp(dot(atlasLin, float3(0.30f, 0.59f, 0.11f)) * 2.2f + 0.32f, 0.42f, 1.32f);
    float3 albedo   = lerp(atlasLin * tint, tint * lumaMod, tBlend);

    float rough        = rma.r;
    float barbAO       = rma.g;
    float translucency = rma.b;
    float rachisMask   = rma.a;
    float barbAngle    = bMeta.r * PI;
    float iridMask     = (inp.meta.x >= 0.0f) ? (inp.meta.x * smoothstep(0.18f, 0.45f, vCoord) * (1.0f - rachisMask)) : bMeta.g;
    float filmVar      = bMeta.b;
    float plumMask     = bMeta.a;

    float side = (u >= 0.0f) ? 1.0f : -1.0f;
    float3 tBarbRaw = tGeo * cos(barbAngle) + bGeo * (side * sin(barbAngle));
    float3 tBarb = safeNormalize(tBarbRaw - nMicro * dot(nMicro, tBarbRaw), tGeo);
    float3 bBarb = safeNormalize(cross(nMicro, tBarb), bGeo);

    float3 v     = safeNormalize(gScene.camPos_exposure.xyz - inp.worldPos, float3(0, 0, 1));
    float3 keyL  = safeNormalize(gScene.keyDir_int.xyz,  float3(-0.55f, -0.52f, 0.85f));
    float3 fillL = safeNormalize(gScene.fillDir_int.xyz, float3( 0.65f,  0.48f, 0.42f));
    float3 rimL  = safeNormalize(gScene.rimDir_int.xyz,  float3( 0.25f,  0.75f, 0.55f));

    float3 keyCol  = float3(1.00f, 0.98f, 0.95f) * gScene.keyDir_int.w;
    float3 fillCol = float3(0.92f, 0.96f, 1.00f) * gScene.fillDir_int.w;
    float3 rimCol  = float3(1.00f, 0.95f, 0.88f) * gScene.rimDir_int.w;

    float sh     = sampleShadowPCF(inp.worldPos, nBody, 1.35f);
    float filmNm = inp.meta.y + (filmVar - 0.5f) * 60.0f;

    float3 rad = float3(0.0f);
    rad += evalFeatherLight(keyL,  keyCol,  nMacro, nMicro, v, tBarb, bBarb, albedo, rough, rachisMask, plumMask, translucency, iridMask, filmNm) * lerp(0.36f, 1.0f, sh);
    rad += evalFeatherLight(fillL, fillCol, nMacro, nMicro, v, tBarb, bBarb, albedo, rough, rachisMask, plumMask, translucency, iridMask * 0.45f, filmNm);
    rad += evalFeatherLight(rimL,  rimCol,  nMacro, nMicro, v, tBarb, bBarb, albedo, rough, rachisMask, plumMask, translucency, iridMask * 0.65f, filmNm);

    // Neutral Studio IBL
    float3 rDir = reflect(-v, nMacro);
    float3 f0   = float3(lerp(0.024f, 0.048f, rachisMask));
    rad += evalStudioIBL(nMacro, rDir, albedo, rough, f0) * gScene.studioParams.x;

    // Soft Vertex Layer AO + gentle root-to-tip self-occlusion + 2048px barb micro-AO (NEVER dark artificial mud!)
    float rootAO  = lerp(0.78f, 1.00f, smoothstep(0.06f, 0.52f, vCoord));
    float layerAO = inp.bodyNrm_ao.w;
    float microAO = lerp(0.68f, 1.00f, barbAO);
    rad *= (layerAO * rootAO * microAO);

    float3 finalRGB = linearToSRGB(tonemapAgX(rad * gScene.camPos_exposure.w));
    return float4(finalRGB, 1.0f);
}
