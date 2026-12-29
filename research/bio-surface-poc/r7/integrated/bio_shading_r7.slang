// AETHERA BIO-SURFACE R7 — Worker D: Unified Biological Shading & Diagnostics
// Cross-API Slang shader (Metal MSL + Vulkan SPIR-V). License: MIT.
#include "bio_shading_r7_common.slang"

[[vk::binding(0, 0)]] ConstantBuffer<IntegratedUniformsR7> gU;
[[vk::binding(1, 0)]] StructuredBuffer<MeshVertexR7>       gMeshVerts;
[[vk::binding(2, 0)]] StructuredBuffer<FeatherVertexR7>    gFeatherVerts;
[[vk::binding(3, 0)]] StructuredBuffer<FeatherInstanceR7>  gFeatherInsts;
[[vk::binding(4, 0)]] Texture2D<float4>                    gFeatherAlbAlpha;
[[vk::binding(5, 0)]] Texture2D<float4>                    gFeatherNormH;
[[vk::binding(6, 0)]] Texture2D<float4>                    gFeatherRMA;
[[vk::binding(7, 0)]] Texture2D<float4>                    gFeatherBarbMeta;
[[vk::binding(8, 0)]] Texture2D<float4>                    gSkinAlb;
[[vk::binding(9, 0)]] Texture2D<float4>                    gSkinNormH;
[[vk::binding(10, 0)]] Texture2D<float4>                   gSkinRMA;
[[vk::binding(11, 0)]] Texture2D<float>                    gShadowMap;
[[vk::binding(12, 0)]] SamplerState                        gAnisoSampler;
[[vk::binding(13, 0)]] SamplerState                        gShadowSampler;

float sampleShadowPCF(float3 worldPos, float3 nrm, float biasScale) {
    float4 lp = mul(gU.lightViewProj, float4(worldPos + nrm * (0.0018f * biasScale), 1.0f));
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
            acc += (ndc.z <= d + gU.params.z) ? 1.0f : 0.0f;
        }
    }
    return acc / 9.0f;
}

// 0. FULLSCREEN SKY / STUDIO BACKDROP PASS
struct SkyVSOut { float4 clipPos : SV_Position; float2 ndc : TEXCOORD0; };

[shader("vertex")]
SkyVSOut vs_sky_r7(uint vid : SV_VertexID) {
    float2 p = float2((vid == 1) ? 3.0f : -1.0f, (vid == 2) ? 3.0f : -1.0f);
    SkyVSOut o;
    o.clipPos = float4(p, 0.9999f, 1.0f);
    o.ndc = p;
    return o;
}

[shader("fragment")]
float4 fs_sky_r7(SkyVSOut inp) : SV_Target0 {
    int diagMode = int(gU.fillColor_diag.w + 0.5f);
    if (diagMode > 0) return float4(0.06f, 0.065f, 0.075f, 1.0f);
    float4 wp = mul(gU.invViewProj, float4(inp.ndc, 1.0f, 1.0f));
    float3 dir = safeNormalize(wp.xyz / max(wp.w, 1e-5f) - gU.camPos_exposure.xyz, float3(0, 1, 0));
    int envId = int(gU.keyColor_envId.w + 0.5f);
    float3 keyL = safeNormalize(gU.keyDir_int.xyz, float3(-0.5f, -0.5f, 0.7f));
    float3 col = evalEnvBackdrop(dir, envId, keyL);
    return float4(linearToSRGB(tonemapAgX(col * gU.camPos_exposure.w)), 1.0f);
}

// 1. SHADOW PASSES (Opaque Mesh + Instanced Alpha-Tested Feathers)
struct ShadowFVSOut { float4 clipPos : SV_Position; float3 uv_tid : TEXCOORD0; };

[shader("vertex")]
float4 vs_shadow_mesh_r7(uint vid : SV_VertexID) : SV_Position {
    MeshVertexR7 v = gMeshVerts[vid];
    return mul(gU.lightViewProj, float4(v.pos_u.xyz, 1.0f));
}

[shader("vertex")]
ShadowFVSOut vs_shadow_feather_r7(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    FeatherVertexR7 v = gFeatherVerts[vid];
    FeatherInstanceR7 inst = gFeatherInsts[iid];
    float3 lp = v.pos_u.xyz, ln = v.normal_v.xyz, lt = v.tangent_tid.xyz;
    float3 rootP = float3(inst.row0.w, inst.row1.w, inst.row2.w);
    applyExtraArchAndBreath(lp, ln, lt, v.normal_v.w, inst.meta.z, gU.rimColor_anim.w, rootP);
    float3 wp = float3(dot(inst.row0.xyz, lp) + inst.row0.w,
                       dot(inst.row1.xyz, lp) + inst.row1.w,
                       dot(inst.row2.xyz, lp) + inst.row2.w);
    ShadowFVSOut o;
    o.clipPos = mul(gU.lightViewProj, float4(wp, 1.0f));
    o.uv_tid  = float3(v.pos_u.w, v.normal_v.w, v.tangent_tid.w);
    return o;
}

[shader("fragment")]
void fs_shadow_feather_r7(ShadowFVSOut inp) {
    float2 fUV = featherTileUV(inp.uv_tid.x, inp.uv_tid.y, int(inp.uv_tid.z + 0.5f));
    if (gFeatherAlbAlpha.Sample(gAnisoSampler, fUV).a < 0.28f) discard;
}

// 2. OPAQUE MESH PASS (Dermal Core, Living Skin SSS, Beak, Scales, Iris, Ground)
struct MeshVSOut {
    float4 clipPos     : SV_Position;
    float3 worldPos    : TEXCOORD0;
    float3 worldNormal : TEXCOORD1;
    float3 worldTang   : TEXCOORD2;
    float4 uv_mat_ext  : TEXCOORD3;
    float4 color_ao    : TEXCOORD4;
    float4 meta        : TEXCOORD5;
};

[shader("vertex")]
MeshVSOut vs_mesh_r7(uint vid : SV_VertexID) {
    MeshVertexR7 v = gMeshVerts[vid];
    MeshVSOut o;
    o.clipPos     = mul(gU.viewProj, float4(v.pos_u.xyz, 1.0f));
    o.worldPos    = v.pos_u.xyz;
    o.worldNormal = safeNormalize(v.normal_v.xyz, float3(0, 0, 1));
    o.worldTang   = safeNormalize(v.tangent_mat.xyz, float3(1, 0, 0));
    o.uv_mat_ext  = float4(v.pos_u.w, v.normal_v.w, v.tangent_mat.w, v.color_extra.w);
    o.color_ao    = float4(v.color_extra.rgb, v.meta.y);
    o.meta        = v.meta;
    return o;
}

[shader("fragment")]
float4 fs_mesh_r7(MeshVSOut inp, bool isFrontFace : SV_IsFrontFace) : SV_Target0 {
    int matId = int(inp.uv_mat_ext.z + 0.5f), envId = int(gU.keyColor_envId.w + 0.5f), diagMode = int(gU.fillColor_diag.w + 0.5f);
    float2 uv = inp.uv_mat_ext.xy;

    float3 geomN = safeNormalize(inp.worldNormal, float3(0, 0, 1));
    if (matId == 6 && !isFrontFace) geomN = -geomN;
    float3 T = safeNormalize(inp.worldTang - geomN * dot(inp.worldTang, geomN), float3(1, 0, 0));
    float3 B = safeNormalize(cross(geomN, T), float3(0, 1, 0));
    float3 V = safeNormalize(gU.camPos_exposure.xyz - inp.worldPos, float3(0, 0, 1));

    float3 N = geomN;
    // matId == 0: CONTINUOUS REGIONAL PLUMULACEOUS UNDERCOAT (feathers grow OUT OF this body mass!)
    float3 wp = inp.worldPos;
    float microBarb = 0.82f + 0.36f * fbm3(float2(wp.y * 140.0f + wp.x * 80.0f, wp.z * 160.0f));
    float isNeckU = smoothstep(0.33f, 0.42f, wp.z) * smoothstep(0.02f, -0.05f, wp.y);
    float isBackU = smoothstep(0.28f, 0.34f, wp.z) * smoothstep(-0.02f, 0.08f, wp.y);
    float3 underCol = float3(0.011f, 0.013f, 0.016f); // deep velvety obsidian-petrol breast/belly/thigh undercoat
    underCol = lerp(underCol, float3(0.14f, 0.036f, 0.009f), isBackU * 0.85f); // mahogany back/wing undercoat
    underCol = lerp(underCol, float3(0.32f, 0.11f, 0.018f), isNeckU);          // copper-gold neck undercoat
    float3 albedo = underCol * microBarb;
    float rough = 0.78f, ao = saturate(inp.color_ao.a) * 0.82f, cov = 1.0f;
    float3 f0 = float3(0.022f), sssColor = float3(0.48f, 0.014f, 0.008f);
    float sssStr = 0.12f, thinTrans = 0.0f, oilWeight = 0.0f;

    if (matId == 1 || matId == 9) {
        // LIVING VASCULAR SKIN (Comb, Wattle, Eyelid, Face) — Deep Blood-Crimson + Moist Papillae + Controlled SSS!
        float2 qUV = skinQuadUV(uv, 0);
        float4 albS = gSkinAlb.Sample(gAnisoSampler, qUV), nrmS = gSkinNormH.Sample(gAnisoSampler, qUV), rmaS = gSkinRMA.Sample(gAnisoSampler, qUV);
        float3 tNrm = safeNormalize(nrmS.xyz * 2.0f - 1.0f, float3(0, 0, 1));
        float bumpW = (matId == 9) ? 0.25f : 0.95f;
        N = safeNormalize(T * (tNrm.x * bumpW) + B * (tNrm.y * bumpW) + geomN * tNrm.z, geomN);

        bool isFaceSkin = (inp.meta.z > 1.5f && inp.meta.z < 2.5f);
        float3 texAlb = srgbToLinear(albS.rgb);
        // Deep blood-crimson matching ref_rooster_adult.jpg (NEVER bubblegum pastel pink!)
        float3 bloodCrimson = isFaceSkin ? float3(0.22f, 0.012f, 0.010f) : float3(0.26f, 0.008f, 0.008f);
        albedo = lerp(texAlb * float3(0.54f, 0.18f, 0.14f), bloodCrimson, isFaceSkin ? 0.68f : 0.62f);
        rough  = (matId == 9) ? 0.07f : clamp(rmaS.r * 0.85f + (isFaceSkin ? 0.06f : 0.0f), 0.22f, 0.40f);
        oilWeight = (matId == 9) ? 0.90f : (isFaceSkin ? 0.40f : 0.68f);
        ao    *= lerp(0.72f, 1.0f, rmaS.g);
        f0     = float3(0.038f);
        sssStr = (matId == 9) ? 0.35f : 0.78f;
        thinTrans = saturate(inp.uv_mat_ext.w * 0.85f + (isFaceSkin ? 0.06f : 0.16f));
        sssColor = float3(0.52f, 0.015f, 0.008f);
    } else if (matId == 2) {
        // Keratin Beak + Nostrils + Cere (IOR 1.54 -> F0 = 0.045)
        float2 qUV = skinQuadUV(uv, 3);
        float4 albS = gSkinAlb.Sample(gAnisoSampler, qUV), nrmS = gSkinNormH.Sample(gAnisoSampler, qUV), rmaS = gSkinRMA.Sample(gAnisoSampler, qUV);
        float3 tNrm = safeNormalize(nrmS.xyz * 2.0f - 1.0f, float3(0, 0, 1));
        N = safeNormalize(T * (tNrm.x * 0.65f) + B * (tNrm.y * 0.65f) + geomN * tNrm.z, geomN);
        albedo = srgbToLinear(inp.color_ao.rgb) * lerp(float3(0.75f), srgbToLinear(albS.rgb) * 1.50f, 0.45f);
        float cereB = inp.uv_mat_ext.w;
        if (cereB > 0.01f) {
            albedo = lerp(albedo, float3(0.42f, 0.032f, 0.024f), cereB * 0.78f);
            sssStr = cereB * 0.50f;
        }
        float nos = smoothstep(0.15f, 0.72f, inp.meta.x);
        albedo = lerp(albedo, float3(0.012f, 0.009f, 0.009f), nos);
        rough  = lerp(clamp(rmaS.r, 0.24f, 0.46f), 0.75f, nos);
        ao    *= lerp(0.75f, 1.0f, rmaS.g);
        f0     = float3(0.045f);
        thinTrans = 0.12f * (1.0f - nos);
    } else if (matId == 3) {
        // Scaled Tarsus & Articulated Toes (Scutella Front <-> Reticulate Lateral/Rear)
        float scuteMask = saturate(inp.uv_mat_ext.w);
        float isToe = step(13.5f, inp.meta.z);
        float2 uvS = (isToe > 0.5f) ? float2(uv.x * 0.65f + 0.25f, uv.y * 0.85f) : float2(uv.x * 1.65f + 0.50f, uv.y * 0.85f);
        float2 q1 = skinQuadUV(uvS, 1), q2 = skinQuadUV(float2(uv.x * 1.80f, uv.y * 1.15f), 2);
        float4 alb1 = gSkinAlb.Sample(gAnisoSampler, q1), nrm1 = gSkinNormH.Sample(gAnisoSampler, q1), rma1 = gSkinRMA.Sample(gAnisoSampler, q1);
        float4 alb2 = gSkinAlb.Sample(gAnisoSampler, q2), nrm2 = gSkinNormH.Sample(gAnisoSampler, q2), rma2 = gSkinRMA.Sample(gAnisoSampler, q2);
        float3 tNrm = safeNormalize(lerp(nrm2.xyz * 2.0f - 1.0f, nrm1.xyz * 2.0f - 1.0f, scuteMask), float3(0, 0, 1));
        N = safeNormalize(T * tNrm.x + B * tNrm.y + geomN * tNrm.z, geomN);
        albedo = lerp(srgbToLinear(alb2.rgb), srgbToLinear(alb1.rgb), scuteMask);
        float dust = smoothstep(0.032f, 0.002f, inp.worldPos.z) * ((envId == 0) ? 0.10f : 0.28f);
        albedo = lerp(albedo, float3(0.24f, 0.19f, 0.13f), dust);
        rough  = lerp(rma2.r, rma1.r, scuteMask) + dust * 0.15f;
        ao    *= lerp(0.75f, 1.0f, lerp(rma2.g, rma1.g, scuteMask));
        sssStr = lerp(rma2.b, rma1.b, scuteMask) * 0.55f;
        sssColor = float3(0.88f, 0.45f, 0.12f);
        f0     = float3(0.042f);
    } else if (matId == 4) {
        // Concave Fibrous Iris + Pupil
        float3 kDir = safeNormalize(gU.keyDir_int.xyz, float3(-0.6f, -0.5f, 0.6f));
        float3 irisCol = evalFibrousIris(uv, N, kDir);
        if (diagMode > 0) return evalDiagnosticOutput(diagMode, irisCol, N, 0.12f, 1.0f, 0.0f, 1.0f);
        float3 fillDir = safeNormalize(gU.fillDir_int.xyz, float3(0.6f, -0.3f, 0.4f));
        float3 col = irisCol * (0.88f + 0.35f * saturate(dot(N, fillDir) * 0.5f + 0.5f) * gU.fillDir_int.w);
        return float4(linearToSRGB(tonemapAgX(col * gU.camPos_exposure.w)), 1.0f);
    } else if (matId == 6) {
        // Facial Micro-Feathers & Hock Cuff — rich warm copper-russet matching crown/hackles (zero beige band!)
        float2 fUV = featherTileUV(uv.x, uv.y, int(inp.uv_mat_ext.w + 0.5f));
        float4 albA = gFeatherAlbAlpha.Sample(gAnisoSampler, fUV);
        if (albA.a < 0.28f) discard;
        cov = albA.a;
        float4 nrmH = gFeatherNormH.Sample(gAnisoSampler, fUV);
        float4 rmaF = gFeatherRMA.Sample(gAnisoSampler, fUV);
        float3 tNrm = safeNormalize(nrmH.xyz * 2.0f - 1.0f, float3(0, 0, 1));
        N = safeNormalize(T * (tNrm.x * 0.72f) + B * (tNrm.y * 0.72f) + geomN * tNrm.z, geomN);
        float3 baseF = srgbToLinear(albA.rgb);
        bool isHeadMicro = (inp.worldPos.z > 0.30f);
        float3 targetTint = isHeadMicro ? float3(0.58f, 0.14f, 0.025f) : float3(0.022f, 0.022f, 0.025f);
        float lumaF = clamp(dot(baseF, float3(0.30f, 0.59f, 0.11f)) * 2.2f + 0.35f, 0.45f, 1.30f);
        albedo = targetTint * lumaF;
        rough  = clamp(rmaF.r, 0.36f, 0.76f);
        ao    *= lerp(0.78f, 1.0f, rmaF.g);
        sssStr = 0.25f;
        thinTrans = rmaF.b * 0.55f;
        sssColor = saturate(albedo * 1.55f);
        f0 = float3(0.032f);
    } else if (matId == 7) {
        // Claws & Spur (Keratin IOR 1.54)
        float2 qUV = skinQuadUV(uv, 3);
        float4 albS = gSkinAlb.Sample(gAnisoSampler, qUV), nrmS = gSkinNormH.Sample(gAnisoSampler, qUV), rmaS = gSkinRMA.Sample(gAnisoSampler, qUV);
        float3 tNrm = safeNormalize(nrmS.xyz * 2.0f - 1.0f, float3(0, 0, 1));
        N = safeNormalize(T * (tNrm.x * 0.70f) + B * (tNrm.y * 0.70f) + geomN * tNrm.z, geomN);
        albedo = srgbToLinear(inp.color_ao.rgb) * lerp(float3(0.80f), srgbToLinear(albS.rgb) * 1.45f, 0.42f);
        rough  = (inp.uv_mat_ext.w > 0.5f) ? clamp(rmaS.r * 1.05f, 0.34f, 0.56f) : clamp(rmaS.r * 1.35f, 0.54f, 0.72f);
        ao    *= lerp(0.76f, 1.0f, rmaS.g);
        f0     = float3(0.045f);
    } else if (matId == 8) {
        // Ground Plane (Studio Cyclorama OR Natural Sunlit Dirt/Pebbles/Grass matching ref_rooster_adult.jpg!)
        float shG = sampleShadowPCF(inp.worldPos, float3(0, 0, 1), 1.0f);
        float dist = length(inp.worldPos.xy);
        if (diagMode > 0) return evalDiagnosticOutput(diagMode, float3(0.25f), float3(0, 0, 1), 0.90f, 1.0f, 0.0f, shG);
        if (envId == 0) {
            float fade = smoothstep(0.55f, 3.6f, dist);
            float3 fl = float3(0.64f, 0.65f, 0.67f) * lerp(0.56f, 1.0f, shG);
            float3 bg = float3(0.66f, 0.67f, 0.69f);
            return float4(linearToSRGB(tonemapAgX(lerp(fl, bg, fade) * gU.camPos_exposure.w)), 1.0f);
        }
        albedo = evalOutdoorGroundAlbedo(inp.worldPos.xy, dist);
        rough  = 0.92f; f0 = float3(0.018f); ao = 1.0f;
    }

    if (diagMode > 0) return evalDiagnosticOutput(diagMode, albedo, N, rough, cov, thinTrans, ao);

    float3 Lkey  = safeNormalize(gU.keyDir_int.xyz,  float3(-0.55f, -0.50f, 0.78f));
    float3 Lfill = safeNormalize(gU.fillDir_int.xyz, float3( 0.65f,  0.40f, 0.48f));
    float3 Lrim  = safeNormalize(gU.rimDir_int.xyz,  float3( 0.20f,  0.75f, 0.55f));
    float sh  = sampleShadowPCF(inp.worldPos, geomN, 1.0f);
    float3 direct = evalMeshDirectLighting(
        N, V, albedo, rough, f0, sssStr, sssColor, thinTrans, oilWeight, Lkey, Lfill, Lrim,
        gU.keyColor_envId.rgb * gU.keyDir_int.w * lerp((envId == 2) ? 0.68f : 0.26f, 1.0f, sh),
        gU.fillColor_diag.rgb * gU.fillDir_int.w, gU.rimColor_anim.rgb * gU.rimDir_int.w
    );

    float3 ibl = evalEnvIBL(N, reflect(-V, N), albedo, rough, f0, envId, Lkey) * ao * gU.params.x;
    ibl += sssColor * albedo * sssStr * 0.10f * ao;
    float3 colLin = direct + ibl;

    // Gentle distance fog into backdrop for outdoor ground plane
    if (matId == 8 && envId > 0) {
        float dist = length(inp.worldPos.xy);
        float fog = smoothstep(1.2f, 6.2f, dist);
        float3 bg = evalEnvBackdrop(safeNormalize(inp.worldPos - gU.camPos_exposure.xyz, float3(0, 1, 0)), envId, Lkey);
        colLin = lerp(colLin, bg, fog);
    }
    return float4(linearToSRGB(tonemapAgX(colLin * gU.camPos_exposure.w)), 1.0f);
}

// 3. TRANSPARENT CONVEX CORNEA DOME PASS (IOR 1.376, roughness 0.03)
[shader("vertex")]
MeshVSOut vs_cornea_r7(uint vid : SV_VertexID) {
    MeshVertexR7 v = gMeshVerts[vid];
    MeshVSOut o;
    o.clipPos     = mul(gU.viewProj, float4(v.pos_u.xyz, 1.0f));
    o.worldPos    = v.pos_u.xyz;
    o.worldNormal = safeNormalize(v.normal_v.xyz, float3(1, 0, 0));
    o.worldTang   = safeNormalize(v.tangent_mat.xyz, float3(0, 1, 0));
    o.uv_mat_ext  = float4(v.pos_u.w, v.normal_v.w, v.tangent_mat.w, v.color_extra.w);
    o.color_ao    = float4(1.0f);
    o.meta        = v.meta;
    return o;
}

[shader("fragment")]
float4 fs_cornea_r7(MeshVSOut inp) : SV_Target0 {
    if (int(gU.fillColor_diag.w + 0.5f) > 0) discard;
    float3 N = safeNormalize(inp.worldNormal, float3(1, 0, 0));
    float3 V = safeNormalize(gU.camPos_exposure.xyz - inp.worldPos, float3(1, 0, 0));
    float ndv = saturate(dot(N, V));
    float fresnel = 0.0250f + 0.9750f * pow(1.0f - ndv, 5.0f);
    float3 R = reflect(-V, N);
    float3 Lkey  = safeNormalize(gU.keyDir_int.xyz, float3(-0.6f, -0.5f, 0.6f));
    float3 Lfill = safeNormalize(gU.fillDir_int.xyz, float3(0.6f, -0.3f, 0.5f));
    float specKey  = D_GGX(max(dot(N, safeNormalize(V + Lkey, N)), 0.0f), 0.03f) * 0.22f * gU.keyDir_int.w;
    float specFill = D_GGX(max(dot(N, safeNormalize(V + Lfill, N)), 0.0f), 0.06f) * 0.06f * gU.fillDir_int.w;
    float catchSpot = smoothstep(0.968f, 0.990f, dot(R, Lkey)) * 4.5f;
    float skyArc    = smoothstep(0.35f, 0.75f, R.z) * 0.80f;
    float3 refl = gU.keyColor_envId.rgb * (specKey + catchSpot) + gU.fillColor_diag.rgb * (specFill + skyArc * (0.28f + 1.8f * fresnel));
    float edgeFade = smoothstep(1.0f, 0.78f, inp.uv_mat_ext.w);
    float alpha = saturate((fresnel * 0.78f + saturate(catchSpot * 0.35f + specKey * 0.55f + specFill * 0.30f + skyArc * 0.20f)) * edgeFade);
    return float4(linearToSRGB(tonemapAgX(refl * gU.camPos_exposure.w)), alpha);
}

// 4. SOFT BIOLOGICAL FEATHER PASS (Dual Aniso + Local Transmission + Soft AO)
struct FeatherVSOut {
    float4 clipPos     : SV_Position;
    float3 worldPos    : TEXCOORD0;
    float3 worldNormal : TEXCOORD1;
    float3 worldTang   : TEXCOORD2;
    float3 worldBitan  : TEXCOORD3;
    float4 uv_tid_rach : TEXCOORD4;
    float4 bodyNrm_ao  : TEXCOORD5;
    float4 tint_blend  : TEXCOORD6;
    float4 meta        : TEXCOORD7;
};

[shader("vertex")]
FeatherVSOut vs_feather_r7(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    FeatherVertexR7 v = gFeatherVerts[vid];
    FeatherInstanceR7 inst = gFeatherInsts[iid];
    float3 lp = v.pos_u.xyz, ln = v.normal_v.xyz, lt = v.tangent_tid.xyz;
    float3 rootP = float3(inst.row0.w, inst.row1.w, inst.row2.w);
    applyExtraArchAndBreath(lp, ln, lt, v.normal_v.w, inst.meta.z, gU.rimColor_anim.w, rootP);
    float3 wp = float3(dot(inst.row0.xyz, lp) + inst.row0.w,
                       dot(inst.row1.xyz, lp) + inst.row1.w,
                       dot(inst.row2.xyz, lp) + inst.row2.w);
    float3x3 rot = float3x3(inst.row0.xyz, inst.row1.xyz, inst.row2.xyz);
    FeatherVSOut o;
    o.clipPos     = mul(gU.viewProj, float4(wp, 1.0f));
    o.worldPos    = wp;
    o.worldNormal = safeNormalize(mul(rot, ln), inst.bodyNormal_ao.xyz);
    o.worldTang   = safeNormalize(mul(rot, lt), float3(0, 1, 0));
    o.worldBitan  = safeNormalize(mul(rot, v.bitan_rachis.xyz), float3(1, 0, 0));
    o.uv_tid_rach = float4(v.pos_u.w, v.normal_v.w, v.tangent_tid.w, v.bitan_rachis.w);
    o.bodyNrm_ao  = inst.bodyNormal_ao;
    o.tint_blend  = float4(inst.tint_layer.rgb, inst.meta.w);
    float filmNm  = (inst.meta.y > 1.0f) ? inst.meta.y : v.meta.w;
    o.meta        = float4(inst.meta.x, filmNm, inst.meta.z, inst.tint_layer.w);
    return o;
}

[shader("fragment")]
float4 fs_feather_r7(FeatherVSOut inp, bool isFrontFace : SV_IsFrontFace) : SV_Target0 {
    int tid = clamp(int(inp.uv_tid_rach.z + 0.5f), 0, 7);
    float u = inp.uv_tid_rach.x, vCoord = inp.uv_tid_rach.y;
    float2 atlasUV = featherTileUV(u, vCoord, tid);

    float4 albAlpha = gFeatherAlbAlpha.Sample(gAnisoSampler, atlasUV);
    float4 nrmH     = gFeatherNormH.Sample(gAnisoSampler, atlasUV);
    float4 rma      = gFeatherRMA.Sample(gAnisoSampler, atlasUV);
    float4 bMeta    = gFeatherBarbMeta.Sample(gAnisoSampler, atlasUV);
    // Root emergence fade: bury v=0..0.15 seamlessly inside undercoat mass (ZERO hard card roots!)
    float rootFade = smoothstep(0.06f, 0.20f, vCoord);
    if (albAlpha.a * rootFade < 0.22f) discard;

    float3 nBody = safeNormalize(inp.bodyNrm_ao.xyz, float3(0, 0, 1));
    float3 nGeo  = safeNormalize(inp.worldNormal, nBody);
    if (dot(nGeo, nBody) < 0.0f) nGeo = -nGeo; // Handles mirrorX negative-det winding cleanly!
    float3 tGeo = safeNormalize(inp.worldTang - nGeo * dot(nGeo, inp.worldTang), float3(0, 1, 0));
    float3 bGeo = safeNormalize(cross(tGeo, nGeo), float3(1, 0, 0));
    if (dot(bGeo, inp.worldBitan) < 0.0f) bGeo = -bGeo;

    float3 tn = nrmH.xyz * 2.0f - 1.0f;
    // Soften micro-normal slightly on contour/hackles so feathers read silky, never crunchy/hard!
    float nStr = (tid == 0 || tid == 1 || tid == 2) ? 0.72f : 0.85f;
    float3 nMicro = safeNormalize(bGeo * (tn.x * nStr) + tGeo * (tn.y * nStr) + nGeo * max(tn.z, 0.25f), nGeo);
    float3 nMacro = safeNormalize(lerp(nMicro, nBody, gU.params.y), nBody);

    float3 atlasLin = srgbToLinear(albAlpha.rgb);
    // CRITICAL FIX: Eliminate 100% of bright gray basal root on contour_breast (tid == 0)!
    // Replace with seamless rich charcoal -> velvety obsidian-petrol + warm copper lacing!
    if (tid == 0) {
        float rootZone = 1.0f - smoothstep(0.24f, 0.54f, vCoord);
        float3 silkyDark = float3(0.008f, 0.010f, 0.012f);
        atlasLin = lerp(atlasLin, silkyDark, rootZone * 0.94f);
        // Subtle warm charcoal continuity so feathers blend like velvet, zero checkerboard!
        atlasLin = min(atlasLin, float3(0.18f, 0.095f, 0.045f) * lerp(0.18f, 1.0f, smoothstep(0.42f, 0.78f, vCoord)) + float3(0.012f, 0.015f, 0.018f));
    } else if (tid == 1 || tid == 2) {
        // Warm copper-umber hackle/saddle roots (zero gray-white base!)
        float baseMix = 1.0f - smoothstep(0.18f, 0.48f, vCoord);
        atlasLin = lerp(atlasLin, float3(0.16f, 0.038f, 0.007f), baseMix * 0.88f);
    } else if (tid == 3) {
        // Wing coverts: eliminate pale gray basal root so ZERO white/gray facets appear on top of wing!
        float rootMix = 1.0f - smoothstep(0.18f, 0.48f, vCoord);
        atlasLin = lerp(atlasLin, float3(0.085f, 0.018f, 0.006f), rootMix * 0.92f);
    } else if (tid == 5 || tid == 6) {
        float rootDark = lerp(0.14f, 1.0f, smoothstep(0.16f, 0.48f, vCoord));
        atlasLin *= rootDark;
    } else if (tid == 7) {
        atlasLin *= 0.26f; // Deep dark velvet under-fluff (never pokes bright gray!)
    }

    float3 tint = inp.tint_blend.rgb;
    float tBlend = inp.tint_blend.w;
    float lumaMod = clamp(dot(atlasLin, float3(0.30f, 0.59f, 0.11f)) * 2.2f + 0.34f, 0.45f, 1.30f);
    float3 albedo = lerp(atlasLin * tint, tint * lumaMod, tBlend);

    bool isDarkTail  = (tid == 5 || tid == 6);
    float rough      = isDarkTail ? clamp(rma.r * 1.45f, 0.48f, 0.86f)
                     : (tid == 3) ? clamp(rma.r * 1.25f, 0.52f, 0.78f)
                                  : clamp(rma.r, 0.34f, 0.86f);
    float barbAO = rma.g, rachisMask = rma.a, plumMask = bMeta.a;
    float tipThin    = smoothstep(0.35f, 0.96f, vCoord) * (0.45f + 0.55f * abs(u));
    float localTrans = isDarkTail ? 0.05f : (tid == 3) ? 0.10f : saturate((rma.b * 0.68f + tipThin * 0.42f) * (1.0f - rachisMask));
    float iridMask   = (inp.meta.x >= 0.0f) ? (inp.meta.x * smoothstep(0.18f, 0.45f, vCoord) * (1.0f - rachisMask)) : bMeta.g;
    float filmNm     = inp.meta.y + (bMeta.b - 0.5f) * 60.0f;

    float rootAO  = lerp(0.68f, 1.00f, smoothstep(0.10f, 0.48f, vCoord));
    float softAO  = inp.bodyNrm_ao.w * rootAO * lerp(0.76f, 1.00f, barbAO);

    int diagMode = int(gU.fillColor_diag.w + 0.5f);
    if (diagMode > 0) return evalDiagnosticOutput(diagMode, albedo, nMacro, rough, albAlpha.a, localTrans, softAO);

    float barbAngle = bMeta.r * PI;
    float side = (u >= 0.0f) ? 1.0f : -1.0f;
    float3 tBarb = safeNormalize(tGeo * cos(barbAngle) + bGeo * (side * sin(barbAngle)) - nMicro * dot(nMicro, tGeo * cos(barbAngle) + bGeo * (side * sin(barbAngle))), tGeo);
    float3 bBarb = safeNormalize(cross(nMicro, tBarb), bGeo);

    float3 V     = safeNormalize(gU.camPos_exposure.xyz - inp.worldPos, float3(0, 0, 1));
    float3 Lkey  = safeNormalize(gU.keyDir_int.xyz,  float3(-0.55f, -0.50f, 0.78f));
    float3 Lfill = safeNormalize(gU.fillDir_int.xyz, float3( 0.65f,  0.40f, 0.48f));
    float3 Lrim  = safeNormalize(gU.rimDir_int.xyz,  float3( 0.20f,  0.75f, 0.55f));
    int envId    = int(gU.keyColor_envId.w + 0.5f);
    float sh     = sampleShadowPCF(inp.worldPos, nBody, 1.35f);

    float3 keyCol = gU.keyColor_envId.rgb * gU.keyDir_int.w * lerp((envId == 2) ? 0.72f : 0.38f, 1.0f, sh);
    float3 fillCol = gU.fillColor_diag.rgb * gU.fillDir_int.w, rimCol = gU.rimColor_anim.rgb * gU.rimDir_int.w;

    float3 rad = float3(0.0f);
    rad += evalFeatherLightD(Lkey,  keyCol,  nMacro, nMicro, V, tBarb, bBarb, albedo, rough, rachisMask, plumMask, localTrans, iridMask, filmNm, isDarkTail);
    rad += evalFeatherLightD(Lfill, fillCol, nMacro, nMicro, V, tBarb, bBarb, albedo, rough, rachisMask, plumMask, localTrans * 0.4f, iridMask * 0.40f, filmNm, isDarkTail);
    rad += evalFeatherLightD(Lrim,  rimCol,  nMacro, nMicro, V, tBarb, bBarb, albedo, rough, rachisMask, plumMask, localTrans * 1.05f, iridMask * 0.65f, filmNm, isDarkTail);

    float3 f0 = float3(isDarkTail ? 0.010f : lerp(0.022f, 0.042f, rachisMask));
    rad += evalEnvIBL(nMacro, reflect(-V, nMacro), albedo, rough, f0, envId, Lkey) * gU.params.x * (isDarkTail ? 0.35f : 1.0f);
    rad *= softAO;

    return float4(linearToSRGB(tonemapAgX(rad * gU.camPos_exposure.w)), 1.0f);
}
