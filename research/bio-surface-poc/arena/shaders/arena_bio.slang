// AETHERA — Procedural Biological Surface System
// Isolated Native Arena Shader (Slang -> Metal MSL & Vulkan SPIR-V)
// Imports bio_lighting_candidates directly (zero duplicate BRDF hacks).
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
    float4 camPos_mode;      // xyz camPos, w = renderMode
    float4 keyLightDir_int;  // xyz dir, w = intensity
    float4 keyLightColor;    // rgb, w = envIntensity
    float4 fillLightDir_int; // xyz dir, w = intensity
    float4 fillLightColor;   // rgb, w = alphaBoost
    float4 bgColor_time;     // rgb bg, w = time
};

[[vk::binding(0, 0)]] ConstantBuffer<FrameUniforms> gFrame;
[[vk::binding(1, 0)]] StructuredBuffer<ArenaVertex> gVertices;
[[vk::binding(2, 0)]] StructuredBuffer<ArenaInstance> gInstances;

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
    return float3(
        dot(inst.row0.xyz, d),
        dot(inst.row1.xyz, d),
        dot(inst.row2.xyz, d)
    );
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

// Fast deterministic 2D hash for micro-papillae & barb notches
float hash21(float2 p) {
    p = fract(p * float2(123.34f, 456.21f));
    p += dot(p, p + 45.32f);
    return fract(p.x * p.y);
}

float noise2(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    float2 u = f * f * (3.0f - 2.0f * f);
    float a = hash21(i + float2(0.0f, 0.0f));
    float b = hash21(i + float2(1.0f, 0.0f));
    float c = hash21(i + float2(0.0f, 1.0f));
    float d = hash21(i + float2(1.0f, 1.0f));
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}

// Distinct palette for 11 anatomical tracts (Layer 02: Region Map)
float3 tractPalette(float tid) {
    int id = int(tid + 0.5f);
    if (id == 0) return float3(0.55f, 0.65f, 0.85f); // down undercoat
    if (id == 1) return float3(0.35f, 0.78f, 0.72f); // semiplume
    if (id == 2) return float3(0.20f, 0.42f, 0.82f); // pectoral ventral contour
    if (id == 3) return float3(0.85f, 0.72f, 0.20f); // capital crown nape
    if (id == 4) return float3(0.45f, 0.30f, 0.75f); // femoral crural flank
    if (id == 5) return float3(0.92f, 0.35f, 0.18f); // alar remiges flight
    if (id == 6) return float3(0.88f, 0.56f, 0.16f); // alar coverts
    if (id == 7) return float3(0.14f, 0.68f, 0.42f); // caudal rectrices
    if (id == 8) return float3(0.96f, 0.68f, 0.12f); // cervical hackles
    if (id == 9) return float3(0.82f, 0.24f, 0.48f); // dorsal saddle
    if (id == 10) return float3(0.08f, 0.82f, 0.62f); // caudal sickles
    if (id == 11) return float3(0.85f, 0.14f, 0.16f); // comb/wattle bare
    if (id == 12) return float3(0.88f, 0.80f, 0.55f); // beak keratin
    if (id == 13) return float3(0.76f, 0.62f, 0.22f); // tarsus/feet scales
    return float3(0.62f, 0.60f, 0.58f);
}

// ACES Filmic Tonemapper (Narkowicz 2015)
float3 acesTonemap(float3 x) {
    float a = 2.51f;
    float b = 0.03f;
    float c = 2.43f;
    float d = 0.59f;
    float e = 0.14f;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

float3 linearToSRGB(float3 c) {
    float3 lo = c * 12.92f;
    float3 hi = 1.055f * pow(max(c, float3(0.0f)), float3(1.0f / 2.4f)) - 0.055f;
    return lerp(lo, hi, step(float3(0.0031308f), c));
}

// Hemisphere diffuse IBL (soft natural sky/ground, zero fake AO darkening)
float3 evalHemisphereIBL(float3 n, float3 albedo, float envIntensity) {
    float sky = 0.5f + 0.5f * n.z;
    float3 skyCol = float3(0.58f, 0.68f, 0.82f);
    float3 gndCol = float3(0.32f, 0.26f, 0.20f);
    return albedo * lerp(gndCol, skyCol, sky) * envIntensity * BIO_INV_PI;
}

[shader("fragment")]
float4 fs_main(VSOut inp, bool isFrontFace : SV_IsFrontFace) : SV_Target0 {
    float3 n = bioSafeNormalize(inp.worldNormal, float3(0.0f, 0.0f, 1.0f));
    if (!isFrontFace) n = -n;
    float3 t = bioSafeNormalize(inp.worldTang - n * dot(n, inp.worldTang), float3(0.0f, 1.0f, 0.0f));
    float3 b = bioSafeNormalize(cross(n, t), float3(1.0f, 0.0f, 0.0f));

    float3 v = bioSafeNormalize(gFrame.camPos_mode.xyz - inp.worldPos, float3(0.0f, -1.0f, 0.0f));
    float3 keyL = bioSafeNormalize(gFrame.keyLightDir_int.xyz, float3(0.4f, -0.5f, 0.75f));
    float3 keyCol = gFrame.keyLightColor.rgb * gFrame.keyLightDir_int.w;
    float3 fillL = bioSafeNormalize(gFrame.fillLightDir_int.xyz, float3(-0.6f, 0.4f, 0.45f));
    float3 fillCol = gFrame.fillLightColor.rgb * gFrame.fillLightDir_int.w;
    float envInt = gFrame.keyLightColor.w;

    int renderMode = int(gFrame.camPos_mode.w + 0.5f);
    int matId = int(inp.uv_mat_seed.z + 0.5f);
    float u = inp.uv_mat_seed.x; // feather: [-1..1] across vane
    float vCoord = inp.uv_mat_seed.y; // feather: [0..1] base->tip
    float seed01 = inp.uv_mat_seed.w;

    float barbAngle = inp.meta.x;
    float barbZip = inp.meta.y;
    float tractId = inp.meta.z;
    float rachisMask = inp.meta.w;
    float plumFrac = inp.color_extra.w;
    float3 albedo = inp.color_extra.rgb;

    // Guide lines: unlit bright color
    if (matId == 7) {
        return float4(linearToSRGB(acesTonemap(albedo * 1.15f)), 1.0f);
    }

    // =========================================================================
    // Procedural Feather Barb / Slit / Plumulaceous Cutout (Materials 5 & 6)
    // =========================================================================
    float barbGroove = 0.5f;
    float edgeThinness = 0.0f;
    if (matId == 5 || matId == 6) {
        float absU = abs(u);
        float sideSign = (u >= 0.0f) ? 1.0f : -1.0f;

        // Barb coordinate skewed by true barb angle from rachis
        float slope = 1.0f / max(tan(clamp(barbAngle, 0.22f, 1.35f)), 0.15f);
        float barbCoord = (vCoord - absU * slope * 0.28f);

        // Barb frequency (fine striations along vane) with analytic derivative anti-aliasing (zero moire!)
        float barbFreq = lerp(32.0f, 56.0f, barbZip);
        float barbPhase = barbCoord * barbFreq;
        float fw = max(fwidth(barbPhase), 1e-4f);
        float aaFade = smoothstep(0.55f, 0.10f, fw);
        float barbWave = lerp(0.5f, 0.5f + 0.5f * sin(barbPhase * BIO_TWO_PI + seed01 * 17.0f), aaFade);
        float fineBarbule = lerp(0.5f, 0.5f + 0.5f * sin((barbPhase * 2.5f + absU * 10.0f) * BIO_TWO_PI), aaFade * 0.7f);
        barbGroove = lerp(barbWave, fineBarbule, 0.25f);

        // Natural barb splits (fendas) — delicate fine-toothed wispy margins for down/semiplumes/hackles
        float splitFreq = lerp(22.0f, 12.0f, barbZip);
        float splitField = noise2(float2(barbCoord * splitFreq + seed01 * 31.0f, sideSign * 3.7f + seed01 * 11.0f));
        float fineSplit = noise2(float2(barbCoord * splitFreq * 2.6f + seed01 * 19.0f, absU * 4.0f));
        float combinedSplit = lerp(splitField, fineSplit, 0.45f);

        float plumZone = smoothstep(plumFrac + 0.12f, max(plumFrac - 0.15f, 0.0f), vCoord);
        float looseFactor = saturate((1.0f - barbZip) * 1.15f + plumZone * 0.75f);

        float splitCut = smoothstep(0.62f - looseFactor * 0.22f, 0.90f - looseFactor * 0.14f, combinedSplit);
        float edgeDist = 1.0f - absU; // 0 at outer margin, 1 at rachis
        float slitDepth = (0.08f + 0.34f * looseFactor) * splitCut;

        // Delicate barb fringe at outer perimeter
        float fringeWave = (0.03f + 0.14f * looseFactor) * (1.0f - barbWave);
        float marginAlpha = smoothstep(0.0f, 0.07f + 0.08f * looseFactor, edgeDist - slitDepth - fringeWave);

        // Preserve solid rachis core
        float alpha = max(marginAlpha, smoothstep(0.20f, 0.55f, rachisMask));
        if (alpha < 0.25f && renderMode != 2) {
            discard;
        }

        // Perturb normal smoothly for 3D barb ridges (anti-aliased)
        float barbSlope = cos(barbPhase * BIO_TWO_PI + seed01 * 17.0f) * aaFade * (0.14f + 0.08f * (1.0f - rachisMask));
        float3 acrossBarb = bioSafeNormalize(t * cos(barbAngle) - b * sideSign * sin(barbAngle), b);
        n = bioSafeNormalize(n + acrossBarb * barbSlope * (1.0f - rachisMask * 0.7f), n);

        // Subtle rachis sheen & tonal contrast (never black paint)
        float rachisHighlight = smoothstep(0.35f, 0.85f, rachisMask);
        albedo = lerp(albedo * (0.90f + 0.18f * barbGroove), albedo * 0.78f + float3(0.06f, 0.05f, 0.04f), rachisHighlight);

        // Basal plumulaceous softening
        albedo = lerp(albedo, lerp(albedo, float3(0.24f, 0.22f, 0.20f), 0.35f), plumZone * 0.65f);
        edgeThinness = saturate((1.0f - edgeDist) * (1.0f - rachisHighlight) * (0.65f + 0.35f * looseFactor));
    }

    // =========================================================================
    // Diagnostic Layer Modes (G2 Layers 01..05)
    // =========================================================================
    if (renderMode == 1) {
        // Bare anatomy clay/dermal studio render
        float3 clay = (matId == 1) ? float3(0.68f, 0.24f, 0.22f)
                    : (matId == 2) ? float3(0.76f, 0.66f, 0.44f)
                    : (matId == 3) ? float3(0.72f, 0.60f, 0.32f)
                    : (matId == 4) ? float3(0.14f, 0.10f, 0.08f)
                    : float3(0.64f, 0.56f, 0.50f);
        float ndl1 = saturate(dot(n, keyL));
        float ndl2 = saturate(dot(n, fillL));
        float3 col = clay * (ndl1 * keyCol * BIO_INV_PI + ndl2 * fillCol * BIO_INV_PI)
                   + evalHemisphereIBL(n, clay, envInt * 1.1f);
        return float4(linearToSRGB(acesTonemap(col)), 1.0f);
    }

    if (renderMode == 2) {
        // Region / Tract Map
        float3 rcol = tractPalette(tractId);
        float ndl = 0.55f + 0.45f * saturate(dot(n, keyL));
        return float4(linearToSRGB(acesTonemap(rcol * ndl * 1.1f)), 1.0f);
    }

    if (renderMode == 4 && (matId == 5 || matId == 6)) {
        // Individual feathers mode: subtle per-feather tint variation to showcase 3D shingling
        float3 idTint = float3(
            0.72f + 0.45f * fract(seed01 * 7.13f),
            0.68f + 0.42f * fract(seed01 * 13.71f),
            0.64f + 0.40f * fract(seed01 * 23.37f)
        );
        albedo = lerp(albedo, albedo * idTint * 1.25f, 0.48f);
    }

    if (renderMode == 5 && (matId == 5 || matId == 6)) {
        // Complete plumage structural clay (proves full geometric coverage without color hiding gaps)
        float3 clay = float3(0.58f, 0.55f, 0.51f) * (0.92f + 0.16f * barbGroove);
        float ndl1 = saturate(dot(n, keyL));
        float ndl2 = saturate(dot(n, fillL));
        float layerVis = bioFeatherLayerShadow(dot(n, keyL), inp.layer_irid.y, inp.layer_irid.x);
        float3 col = clay * (ndl1 * keyCol * layerVis * BIO_INV_PI + ndl2 * fillCol * BIO_INV_PI)
                   + evalHemisphereIBL(n, clay, envInt * 1.15f);
        return float4(linearToSRGB(acesTonemap(col)), 1.0f);
    }

    // =========================================================================
    // Full Biological Shading (RenderMode 0 / 3 / 4) using bio_lighting_candidates
    // =========================================================================
    float3 radiance = float3(0.0f);

    if (matId == 0 || matId == 1) {
        // Skin / Comb / Wattle / Facial Mask with micro-papillae
        if (matId == 0) {
            // Beneath feathered plumage, dermal follicle layer is deep dark-umber/charcoal in full bio-shading
            albedo = float3(0.06f, 0.045f, 0.038f);
        } else if (matId == 1) {
            float2 pUv = inp.worldPos.yz * 190.0f + inp.worldPos.xy * 110.0f;
            float p0 = noise2(pUv);
            float px = noise2(pUv + float2(0.35f, 0.0f));
            float py = noise2(pUv + float2(0.0f, 0.35f));
            float3 dN = (t * (p0 - px) + b * (p0 - py)) * 1.35f;
            n = bioSafeNormalize(n + dN, n);
            albedo *= (0.92f + 0.16f * p0);
        }

        SkinParams sp;
        sp.albedo = albedo;
        sp.oilRoughness = (matId == 1) ? 0.22f : 0.34f;
        sp.microWrinkleRoughness = (matId == 1) ? 0.54f : 0.70f;
        sp.oilWeight = (matId == 1) ? 0.68f : 0.35f;
        sp.f0 = (matId == 1) ? 0.038f : 0.030f;
        sp.sssDistanceRGB = (matId == 1) ? float3(0.80f, 0.20f, 0.12f) : float3(0.45f, 0.22f, 0.16f);
        sp.sssStrength = (matId == 1) ? 0.88f : 0.45f;
        sp.thickness = clamp(inp.color_extra.w, 0.08f, 0.95f);
        sp.translucencyTint = float3(0.98f, 0.18f, 0.08f);
        sp.normalDistortion = 0.35f;
        sp.translucencyPower = 3.0f;

        radiance += evalSkinBRDF(sp, n, v, keyL, keyCol);
        radiance += evalSkinBRDF(sp, n, v, fillL, fillCol);
        radiance += evalHemisphereIBL(n, albedo, envInt);
    } else if (matId == 2 || matId == 3) {
        // Keratin: Beak / Spurs (2) or Tarsus Scute Scales (3)
        if (matId == 3) {
            // Overlapping reptilian/avian tarsal scutes
            float scuteRow = inp.worldPos.z * 95.0f;
            float rowIdx = floor(scuteRow);
            float rowF = fract(scuteRow);
            float colF = fract(u * 4.0f + 0.5f * fmod(rowIdx, 2.0f));
            float bevel = smoothstep(0.0f, 0.18f, rowF) * smoothstep(1.0f, 0.82f, rowF)
                        * smoothstep(0.0f, 0.12f, colF) * smoothstep(1.0f, 0.88f, colF);
            float tilt = (0.5f - rowF) * 0.45f;
            n = bioSafeNormalize(n + t * tilt, n);
            albedo *= (0.82f + 0.22f * bevel);
        } else {
            // Subtle longitudinal horn striations on beak/spur
            float stria = noise2(float2(u * 60.0f, vCoord * 8.0f));
            albedo *= (0.94f + 0.10f * stria);
        }

        KeratinParams kp;
        kp.albedo = albedo;
        kp.ior = 1.54f;
        kp.growthTangent = t;
        kp.roughnessAlong = (matId == 2) ? 0.20f : 0.34f;
        kp.roughnessAcross = (matId == 2) ? 0.32f : 0.48f;
        kp.tipThinness = clamp(inp.color_extra.w, 0.0f, 0.85f);
        kp.tipScatterTint = float3(0.95f, 0.72f, 0.38f);
        kp.wearGloss = (matId == 2) ? 0.55f : 0.25f;

        radiance += evalKeratinBRDF(kp, n, v, keyL, keyCol);
        radiance += evalKeratinBRDF(kp, n, v, fillL, fillCol);
        radiance += evalHemisphereIBL(n, albedo, envInt);
    } else if (matId == 4) {
        // Glossy avian eye (amber-orange iris + dark pupil)
        float2 eyeUV = float2(u, vCoord) * 2.0f - 1.0f;
        float r = length(eyeUV);
        float pupilMask = smoothstep(0.36f, 0.44f, r);
        float irisRing = smoothstep(0.88f, 0.96f, r);
        float3 irisCol = lerp(float3(0.88f, 0.40f, 0.04f), float3(0.45f, 0.14f, 0.02f), irisRing);
        float3 eyeAlb = lerp(float3(0.01f, 0.01f, 0.01f), irisCol, pupilMask);

        float3 h = bioSafeNormalize(v + keyL, n);
        float spec = bioDGGX(saturate(dot(n, h)), 0.04f) * bioVSmithGGXCorrelated(max(dot(n, v), BIO_EPS), saturate(dot(n, keyL)), 0.04f);
        float fres = bioFresnelDielectric(saturate(dot(v, h)), 1.0f, 1.42f);
        radiance = eyeAlb * (saturate(dot(n, keyL)) * keyCol * BIO_INV_PI + evalHemisphereIBL(n, float3(1.0f), envInt))
                 + float3(spec * fres * saturate(dot(n, keyL))) * keyCol * 2.2f;
    } else {
        // Feather (5) & Iridescent Feather (6)
        float ca = cos(barbAngle);
        float sa = sin(barbAngle);
        float3 barbTL = bioSafeNormalize(t * ca - b * sa, t);
        float3 barbTR = bioSafeNormalize(t * ca + b * sa, t);

        FeatherParams fp;
        fp.albedo = albedo;
        fp.barbTangentL = barbTL;
        fp.barbTangentR = barbTR;
        fp.sideWeight = smoothstep(-0.08f, 0.08f, u);
        fp.roughnessAlongBarb = lerp(0.34f, 0.18f, barbZip);
        fp.roughnessAcrossBarb = lerp(0.72f, 0.50f, barbZip);
        fp.sheenWeight = lerp(0.50f, 0.28f, barbZip);
        fp.sheenRoughness = 0.44f;
        fp.sheenTint = lerp(albedo * 1.15f + float3(0.08f), float3(0.95f, 0.85f, 0.65f), 0.35f);
        fp.edgeThinness = edgeThinness;
        fp.layerOverlapHeight = inp.layer_irid.y;
        fp.layerDepth = inp.layer_irid.x;
        fp.f0 = 0.042f;

        float3 featherKey = evalFeatherBRDF(fp, n, v, keyL, keyCol);
        float3 featherFill = evalFeatherBRDF(fp, n, v, fillL, fillCol);
        float3 featherIbl = evalHemisphereIBL(n, albedo, envInt);
        radiance = featherKey + featherFill + featherIbl;

        if (matId == 6 && inp.layer_irid.z > 0.01f) {
            IridescenceParams ip;
            ip.baseAlbedo = albedo;
            ip.roughness = 0.19f;
            ip.filmThicknessNm = inp.layer_irid.w + 28.0f * (vCoord - 0.5f);
            ip.filmIOR = 1.72f;
            ip.baseIOR = 1.56f;
            ip.mediumIOR = 1.0f;
            ip.braggStrength = 0.68f;
            ip.braggLayers = 4.0f;
            ip.mixWeight = inp.layer_irid.z;

            float3 iridKey = evalIridescenceBRDF(ip, n, v, keyL, keyCol);
            float3 iridFill = evalIridescenceBRDF(ip, n, v, fillL, fillCol);
            float mixW = saturate(inp.layer_irid.z) * (1.0f - 0.5f * rachisMask);
            radiance = lerp(radiance, iridKey + iridFill + featherIbl * 0.85f, mixW);
        }
    }

    float3 mapped = linearToSRGB(acesTonemap(max(radiance, float3(0.0f))));
    return float4(mapped, 1.0f);
}
