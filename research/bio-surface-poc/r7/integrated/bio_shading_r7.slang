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
    // 100% solid sculpted 3D feather locks -> ZERO alpha-cutout discard needed!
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
    nointerpolation int flatMatId : TEXCOORD6; // Eliminates 100% of interpolated matId ghost rings on earlobe/hock!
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
    o.flatMatId   = int(v.tangent_mat.w + 0.5f);
    return o;
}

[shader("fragment")]
float4 fs_mesh_r7(MeshVSOut inp, bool isFrontFace : SV_IsFrontFace) : SV_Target0 {
    int matId = inp.flatMatId, envId = int(gU.keyColor_envId.w + 0.5f), diagMode = int(gU.fillColor_diag.w + 0.5f);
    float2 uv = inp.uv_mat_ext.xy;

    float3 geomN = safeNormalize(inp.worldNormal, float3(0, 0, 1));
    if (matId == 6 && !isFrontFace) geomN = -geomN;
    float3 T = safeNormalize(inp.worldTang - geomN * dot(inp.worldTang, geomN), float3(1, 0, 0));
    float3 B = safeNormalize(cross(geomN, T), float3(0, 1, 0));
    float3 V = safeNormalize(gU.camPos_exposure.xyz - inp.worldPos, float3(0, 0, 1));
    float3 N = geomN, albedo = float3(0.012f), f0 = float3(0.026f), sssColor = float3(0.92f, 0.032f, 0.012f);
    float rough = 0.56f, ao = saturate(inp.color_ao.a), cov = 1.0f, bodyIrid = 0.0f, sssStr = 0.0f, thinTrans = 0.0f, oilWeight = 0.0f;

    // PER-PIXEL SMOOTH 3D MATERIAL BLENDING on the unified SDF Rooster (ZERO voxel/polygon staircase!)
    if (matId != 4 && matId != 8) {
        float3 wp = inp.worldPos;
        float3 ps = float3(abs(wp.x), wp.y, wp.z);

        // 1. Base continuous plumage undercoat (pure 3D region classification -> ZERO earlobe/partId bleed!)
        float bodyPart = (wp.z < 0.225f) ? 2.0f : ((ps.x > 0.068f && wp.y > -0.04f && wp.z > 0.21f && wp.z < 0.31f) ? 1.0f : 0.0f);
        evalCleanBodyPlumageR7(wp, geomN, T, B, bodyPart, albedo, N, rough, ao, bodyIrid);
        ao *= saturate(inp.color_ao.a);

        // 2. Smooth 3D masks for vascular skin (comb/wattles/face), pale earlobe, beak/nostril, and legs
        float combM   = smoothstep(0.463f, 0.471f, wp.z) * smoothstep(-0.052f, -0.066f, wp.y);
        float wattleM = smoothstep(-0.106f, -0.118f, wp.y) * smoothstep(0.382f, 0.396f, wp.z) * smoothstep(0.454f, 0.440f, wp.z) * smoothstep(0.028f, 0.020f, ps.x);
        float faceM   = smoothstep(-0.098f, -0.112f, wp.y) * smoothstep(0.428f, 0.440f, wp.z) * smoothstep(0.474f, 0.462f, wp.z) * smoothstep(0.028f, 0.020f, ps.x);
        float earD    = length((ps - float3(0.0215f, -0.106f, 0.438f)) / float3(0.0068f, 0.0072f, 0.0092f));
        float earM    = 1.0f - smoothstep(0.65f, 1.15f, earD); // Subtle organic earlobe fold (ZERO painted pink disc!)
        float skinM   = saturate(max(max(combM, wattleM), max(faceM, earM)));
        float beakM   = smoothstep(-0.129f, -0.138f, wp.y) * smoothstep(0.424f, 0.434f, wp.z) * smoothstep(0.462f, 0.452f, wp.z);
        float narisD  = length((ps - float3(0.0068f, -0.146f, 0.451f)) / float3(0.0032f, 0.0046f, 0.0028f));
        float narisM  = (1.0f - smoothstep(0.55f, 1.10f, narisD)) * beakM;
        float legM    = smoothstep(0.127f, 0.115f, wp.z);

        // Apply vascular skin & pale earlobe smoothly per-pixel
        if (skinM > 0.01f) {
            float2 qUV = skinQuadUV(uv, 0);
            float4 albS = gSkinAlb.Sample(gAnisoSampler, qUV), nrmS = gSkinNormH.Sample(gAnisoSampler, qUV), rmaS = gSkinRMA.Sample(gAnisoSampler, qUV);
            float3 tN = safeNormalize(nrmS.xyz * 2.0f - 1.0f, float3(0, 0, 1));
            float3 skinN = safeNormalize(T * (tN.x * 0.88f) + B * (tN.y * 0.88f) + geomN * tN.z, geomN);
            float3 crimson = lerp(srgbToLinear(albS.rgb) * float3(0.48f, 0.14f, 0.11f), float3(0.20f, 0.008f, 0.007f), 0.72f);
            float3 earCol  = lerp(crimson, float3(0.32f, 0.13f, 0.12f), 0.54f);
            float3 sAlb    = lerp(crimson, earCol, earM);
            float  sThin   = saturate(smoothstep(0.472f, 0.514f, wp.z) * combM + smoothstep(0.436f, 0.394f, wp.z) * wattleM * 0.82f + earM * 0.20f);
            albedo    = lerp(albedo, sAlb, skinM);
            N         = safeNormalize(lerp(N, skinN, skinM), geomN);
            rough     = lerp(rough, clamp(rmaS.r * 0.88f + 0.16f, 0.45f, 0.58f), skinM); // Organic matte micro-pore vascular skin (ZERO plastic!)
            oilWeight = lerp(oilWeight, lerp(0.16f, 0.10f, earM), skinM);
            sssStr    = lerp(sssStr, 0.74f, skinM);
            thinTrans = lerp(thinTrans, sThin, skinM);
            f0        = lerp(f0, float3(0.036f), skinM);
            sssColor  = (envId == 3) ? float3(0.72f, 0.028f, 0.010f) : float3(0.46f, 0.014f, 0.008f);
        }
        // Smooth semi-gloss curved keratin beak (horn/ivory-gray, darker culmen/base, 5x finer micro-striation — ZERO wooden bark!)
        if (beakM > 0.01f) {
            float tipT   = smoothstep(-0.134f, -0.172f, wp.y);
            float culmen = smoothstep(0.442f, 0.454f, wp.z) * (1.0f - tipT * 0.65f);
            float microK = 0.97f + 0.06f * sin(wp.z * 340.0f + wp.y * 90.0f); // ultra-fine subtle keratin growth lines
            float3 hornBase = float3(0.11f, 0.092f, 0.074f); // dark horn-slate culmen & base
            float3 hornTip  = float3(0.44f, 0.365f, 0.255f); // smooth warm ivory-horn tip
            float3 bAlb = lerp(lerp(float3(0.22f, 0.175f, 0.115f), hornTip, tipT), hornBase, culmen * 0.65f) * microK;
            bAlb = lerp(bAlb, float3(0.012f, 0.010f, 0.009f), narisM);
            albedo    = lerp(albedo, bAlb, beakM);
            N         = safeNormalize(lerp(N, geomN, beakM * 0.88f), geomN); // smooth glossy keratin surface
            rough     = lerp(rough, lerp(0.32f, 0.72f, narisM), beakM);
            sssStr    = lerp(sssStr, 0.08f, beakM);
            thinTrans = lerp(thinTrans, 0.08f * tipT, beakM);
            f0        = lerp(f0, float3(0.045f), beakM);
        }
        // Apply scaled legs, spurs & claws smoothly per-pixel
        if (legM > 0.01f) {
            float scuteMask = smoothstep(-0.10f, -0.65f, geomN.y);
            float isToe = step(wp.z, 0.024f);
            float2 uvS = (isToe > 0.5f) ? float2(uv.x * 0.65f + 0.25f, uv.y * 0.85f) : float2(uv.x * 1.65f + 0.50f, uv.y * 0.85f);
            float2 q1 = skinQuadUV(uvS, 1), q2 = skinQuadUV(float2(uv.x * 1.80f, uv.y * 1.15f), 2);
            float4 alb1 = gSkinAlb.Sample(gAnisoSampler, q1), nrm1 = gSkinNormH.Sample(gAnisoSampler, q1), rma1 = gSkinRMA.Sample(gAnisoSampler, q1);
            float4 alb2 = gSkinAlb.Sample(gAnisoSampler, q2), nrm2 = gSkinNormH.Sample(gAnisoSampler, q2), rma2 = gSkinRMA.Sample(gAnisoSampler, q2);
            float3 tN = safeNormalize(lerp(nrm2.xyz * 2.0f - 1.0f, nrm1.xyz * 2.0f - 1.0f, scuteMask), float3(0, 0, 1));
            float3 legN = safeNormalize(T * (tN.x * 1.18f) + B * (tN.y * 1.18f) + geomN * tN.z, geomN);
            float3 lAlb = lerp(srgbToLinear(alb2.rgb), srgbToLinear(alb1.rgb), scuteMask) * 0.74f;
            float dust = smoothstep(0.042f, 0.002f, wp.z) * ((envId == 0) ? 0.14f : 0.36f);
            lAlb = lerp(lAlb, float3(0.16f, 0.12f, 0.08f), dust);
            if (matId == 7) lAlb = float3(0.18f, 0.14f, 0.09f); // claws & spurs
            albedo = lerp(albedo, lAlb, legM);
            N      = safeNormalize(lerp(N, legN, legM), geomN);
            rough  = lerp(rough, lerp(rma2.r, rma1.r, scuteMask) + dust * 0.15f, legM);
            f0     = lerp(f0, float3(0.042f), legM);
        }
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
        N, V, albedo, rough, f0, sssStr, sssColor, thinTrans, oilWeight, envId, Lkey, Lfill, Lrim,
        gU.keyColor_envId.rgb * gU.keyDir_int.w * lerp((envId == 2) ? 0.68f : 0.26f, 1.0f, sh),
        gU.fillColor_diag.rgb * gU.fillDir_int.w, gU.rimColor_anim.rgb * gU.rimDir_int.w
    );
    // Subtle golden-warm rim sheen on Layer 1 feathered body silhouette (preserves velvet black in backlit!)
    if (matId == 0) {
        float rimF = pow(1.0f - saturate(dot(N, V)), 3.8f) * saturate(dot(N, Lrim) * 0.5f + 0.5f);
        direct += (albedo * 1.4f + float3(0.025f, 0.018f, 0.008f)) * rimF * gU.rimColor_anim.rgb * gU.rimDir_int.w * 0.16f;
    }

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
    o.flatMatId   = 5;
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
    float meniscus  = smoothstep(-0.32f, -0.78f, inp.uv_mat_ext.y) * smoothstep(0.55f, 0.92f, inp.uv_mat_ext.w) * 1.45f; // Wet lower-lid tear meniscus
    float3 refl = gU.keyColor_envId.rgb * (specKey + catchSpot + meniscus * 0.55f) + gU.fillColor_diag.rgb * (specFill + (skyArc + meniscus * 0.45f) * (0.28f + 1.8f * fresnel));
    float edgeFade = smoothstep(1.0f, 0.78f, inp.uv_mat_ext.w);
    float alpha = saturate((fresnel * 0.78f + saturate(catchSpot * 0.35f + meniscus * 0.28f + specKey * 0.55f + specFill * 0.30f + skyArc * 0.20f)) * edgeFade);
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
    // 100% SOLID 3D SCULPTED FEATHER LOCKS (0% alpha-cutout, 0 overdraw, razor-clean 4x MSAA!)
    int tid = clamp(int(inp.uv_tid_rach.z + 0.5f), 0, 5);
    float u = inp.uv_tid_rach.x, vCoord = inp.uv_tid_rach.y;
    float rachisMask = smoothstep(0.32f, 0.04f, abs(u)) * (1.0f - smoothstep(0.84f, 0.98f, vCoord));

    float3 nBody = safeNormalize(inp.bodyNrm_ao.xyz, float3(0, 0, 1));
    float3 nGeo  = safeNormalize(inp.worldNormal, nBody);
    if (dot(nGeo, nBody) < 0.0f) nGeo = -nGeo;
    float3 tGeo = safeNormalize(inp.worldTang - nGeo * dot(nGeo, inp.worldTang), float3(0, 1, 0));
    float3 bGeo = safeNormalize(cross(tGeo, nGeo), float3(1, 0, 0));
    if (dot(bGeo, inp.worldBitan) < 0.0f) bGeo = -bGeo;

    // Realistic soft high-frequency directional micro-barbs (UE5/RDR2 realism, ZERO herringbone!)
    float barbPhase = (vCoord - abs(u) * 0.44f) * 112.0f + sin(inp.worldPos.y * 80.0f) * 1.4f;
    float barbWave  = sin(barbPhase);
    float fineNoise = 0.88f + 0.24f * noise2(float2(u * 18.0f + inp.worldPos.y * 90.0f, vCoord * 42.0f));
    float3 nMicro   = safeNormalize(nGeo + bGeo * (u * 0.22f + barbWave * 0.12f) + tGeo * (barbWave * 0.06f), nGeo);

    // BIOME COUPLING #2 — Normal Inheritance at base: lerp(body.normal, feather.normal, v)!
    bool isDarkTail = (tid == 4);
    float3 nMacro = safeNormalize(lerp(nBody, nMicro, smoothstep(0.04f, 0.90f, vCoord) * (isDarkTail ? 0.65f : 0.48f)), nBody);

    // BIOME COUPLING #1 — Root Color Matching: lerp(body.albedo, feather.albedo, smoothstep(0.0, 0.35, v))!
    float3 bodyAlb, dummyN; float dummyR, dummyAO, dummyI;
    evalCleanBodyPlumageR7(inp.worldPos, nBody, tGeo, bGeo, (tid == 2 || tid == 5) ? 1.0f : 0.0f, bodyAlb, dummyN, dummyR, dummyAO, dummyI);

    float3 baseCol  = inp.tint_blend.rgb;
    float rootGrad  = lerp(0.55f, 1.00f, smoothstep(0.0f, 0.48f, vCoord));
    float tipGlow   = lerp(1.00f, (tid == 0 || tid == 1) ? 1.24f : 1.12f, smoothstep(0.45f, 0.96f, vCoord));
    float3 lockAlb  = baseCol * rootGrad * tipGlow * (0.90f + 0.10f * barbWave) * fineNoise;
    if (tid == 0 || tid == 1) {
        float core = smoothstep(0.45f, 0.06f, abs(u)) * smoothstep(0.15f, 0.45f, vCoord) * smoothstep(0.85f, 0.55f, vCoord);
        lockAlb = lerp(lockAlb, lockAlb * float3(0.42f, 0.28f, 0.22f), core * 0.48f);
    }
    float3 albedo = isDarkTail ? lockAlb : lerp(bodyAlb, lockAlb, smoothstep(0.0f, 0.35f, vCoord));

    float rough = isDarkTail ? 0.48f : ((tid == 0 || tid == 1) ? 0.46f : ((tid == 2 && inp.meta.x > 0.5f) ? 0.38f : 0.56f));
    float localTrans = isDarkTail ? 0.03f : ((tid == 0 || tid == 1) ? smoothstep(0.42f, 0.96f, vCoord) * 0.52f : 0.08f);
    float iridMask = inp.meta.x * smoothstep(0.12f, 0.45f, vCoord) * (1.0f - rachisMask) * ((tid == 2 && inp.meta.x > 0.5f) ? 1.45f : 1.0f);
    float filmNm = inp.meta.y;
    float softAO = inp.bodyNrm_ao.w * lerp(0.42f, 1.00f, smoothstep(0.0f, 0.48f, vCoord)) * (0.90f + 0.10f * barbWave);

    int diagMode = int(gU.fillColor_diag.w + 0.5f);
    if (diagMode > 0) return evalDiagnosticOutput(diagMode, albedo, nMacro, rough, 1.0f, localTrans, softAO);

    float side = (u >= 0.0f) ? 1.0f : -1.0f;
    float3 tBarb = safeNormalize(tGeo * 0.88f + bGeo * (side * 0.47f), tGeo);
    float3 bBarb = safeNormalize(cross(nMicro, tBarb), bGeo);

    float3 V = safeNormalize(gU.camPos_exposure.xyz - inp.worldPos, float3(0, 0, 1));
    float3 Lkey = safeNormalize(gU.keyDir_int.xyz, float3(-0.55f, -0.50f, 0.78f));
    float3 Lfill = safeNormalize(gU.fillDir_int.xyz, float3(0.65f, 0.40f, 0.48f));
    float3 Lrim = safeNormalize(gU.rimDir_int.xyz, float3(0.20f, 0.75f, 0.55f));
    int envId = int(gU.keyColor_envId.w + 0.5f);
    float sh = sampleShadowPCF(inp.worldPos, nBody, 1.25f);

    float3 keyCol = gU.keyColor_envId.rgb * gU.keyDir_int.w * lerp((envId == 2) ? 0.78f : 0.36f, 1.0f, sh);
    float3 fillCol = gU.fillColor_diag.rgb * gU.fillDir_int.w, rimCol = gU.rimColor_anim.rgb * gU.rimDir_int.w;

    float3 rad = float3(0.0f);
    rad += evalFeatherLightD(Lkey,  keyCol,  nMacro, nMicro, V, tBarb, bBarb, albedo, rough, rachisMask, 0.18f, localTrans, iridMask, filmNm, isDarkTail);
    rad += evalFeatherLightD(Lfill, fillCol, nMacro, nMicro, V, tBarb, bBarb, albedo, rough, rachisMask, 0.18f, localTrans * 0.4f, iridMask * 0.40f, filmNm, isDarkTail);
    rad += evalFeatherLightD(Lrim,  rimCol,  nMacro, nMicro, V, tBarb, bBarb, albedo, rough, rachisMask, 0.18f, localTrans * 1.1f, iridMask * 0.65f, filmNm, isDarkTail);

    // Crisp golden silhouette rim-light in Backlit (envId == 3); keep dark emerald tail rich (NEVER olive-gray!)
    if (envId == 3) {
        float rimF = pow(1.0f - saturate(dot(nMacro, V)), isDarkTail ? 4.2f : 3.2f) * saturate(dot(nMacro, Lkey) * 0.5f + 0.6f);
        float3 rimTint = isDarkTail ? float3(0.025f, 0.11f, 0.085f) : (albedo * 1.6f + float3(0.06f, 0.032f, 0.008f));
        rad += rimTint * rimF * gU.keyColor_envId.rgb * (isDarkTail ? 0.35f : 0.55f);
    }

    float3 f0 = float3(isDarkTail ? 0.012f : 0.026f);
    float iblW = isDarkTail ? ((envId == 3) ? 0.20f : 0.36f) : 0.85f;
    rad += evalEnvIBL(nMacro, reflect(-V, nMacro), albedo, rough, f0, envId, Lkey) * gU.params.x * iblW;
    rad *= softAO;

    return float4(linearToSRGB(tonemapAgX(rad * gU.camPos_exposure.w)), 1.0f);
}
