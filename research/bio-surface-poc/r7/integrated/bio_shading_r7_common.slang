// ============================================================================
// AETHERA BIO-SURFACE R7 — Worker D: Common Biological BRDF, Tonemap & IBL
// Cross-API Slang module (Metal MSL + Vulkan SPIR-V). License: MIT.
// ============================================================================

static const float PI     = 3.14159265359f;
static const float TWO_PI = 6.28318530718f;
static const float INV_PI = 0.31830988618f;
static const float EPS    = 1e-5f;

struct MeshVertexR7 {
    float4 pos_u;
    float4 normal_v;
    float4 tangent_mat; // w = MaterialIdR7E (0=dermal,1=skin,2=beak,3=tarsus,4=iris,5=cornea,6=microfeather,7=claw,8=ground,9=wetlid)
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
    float4 row0;
    float4 row1;
    float4 row2;
    float4 tint_layer;
    float4 bodyNormal_ao;
    float4 meta; // x = iridOverride, y = filmNmOverride, z = extraArchRad, w = tintBlend
};

struct IntegratedUniformsR7 {
    float4x4 viewProj;
    float4x4 lightViewProj;
    float4x4 invViewProj;
    float4   camPos_exposure; // xyz = camPos, w = exposure
    float4   keyDir_int;      // xyz = key light dir, w = intensity
    float4   keyColor_envId;  // rgb = key color, w = envId (0=studio,1=sun,2=overcast,3=backlit)
    float4   fillDir_int;     // xyz = fill light dir, w = intensity
    float4   fillColor_diag;  // rgb = fill color, w = diagMode (0=PBR,1=Base,2=Nrm,3=Rough,4=Cov,5=Trans,6=AO)
    float4   rimDir_int;      // xyz = rim/back light dir, w = intensity
    float4   rimColor_anim;   // rgb = rim color, w = animTime (seconds)
    float4   params;          // x = envIntensity, y = normalTransferW, z = shadowBias, w = reserved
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
    val = lerp(float3(luma), val, 1.10f);
    return pow(saturate(val), float3(2.22f));
}

float hash21(float2 p) {
    p = fract(p * float2(127.1f, 311.7f));
    p += dot(p, p + 34.53f);
    return fract(p.x * p.y);
}

float noise2(float2 p) {
    float2 i = floor(p), f = fract(p);
    float2 u = f * f * (3.0f - 2.0f * f);
    return lerp(lerp(hash21(i), hash21(i + float2(1, 0)), u.x),
                lerp(hash21(i + float2(0, 1)), hash21(i + float2(1, 1)), u.x), u.y);
}

float fbm3(float2 p) {
    float s = 0.0f, a = 0.5f;
    for (int i = 0; i < 3; ++i) {
        s += a * noise2(p);
        p = p * 2.07f + float2(13.1f, 7.7f);
        a *= 0.5f;
    }
    return s;
}

float D_GGX(float ndh, float rough) {
    float a = max(rough * rough, 0.004f);
    float a2 = a * a;
    float d = (ndh * ndh) * (a2 - 1.0f) + 1.0f;
    return a2 / max(PI * d * d, EPS);
}

float V_SmithGGX(float ndv, float ndl, float rough) {
    float a = max(rough * rough, 0.004f);
    float a2 = a * a;
    float gv = ndl * sqrt(ndv * ndv * (1.0f - a2) + a2);
    float gl = ndv * sqrt(ndl * ndl * (1.0f - a2) + a2);
    return 0.5f / max(gv + gl, EPS);
}

float D_GGX_Aniso(float ndh, float tdh, float bdh, float ax, float ay) {
    float a2 = ax * ay;
    float3 v = float3(ay * tdh, ax * bdh, a2 * ndh);
    float w2 = a2 / max(dot(v, v), EPS);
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

// Physically bounded thin-film melanin-keratin iridescence (emerald-petrol / teal)
float3 evalThinFilmIridescence(float cosTheta, float filmNm, float barbAnisoShift) {
    float sin2t = max(1.0f - cosTheta * cosTheta, 0.0f);
    float cosFilm = sqrt(max(1.0f - sin2t / (1.68f * 1.68f), 0.05f));
    float opd = 2.0f * 1.68f * filmNm * cosFilm * (1.0f + 0.22f * barbAnisoShift);
    float3 phase = (TWO_PI * opd) / float3(635.0f, 532.0f, 465.0f);
    float3 interference = 0.5f + 0.5f * cos(phase + float3(0.55f, 0.05f, -0.45f));
    float3 emeraldPetrol = interference * float3(0.014f, 0.24f, 0.18f);
    return clamp(emeraldPetrol, float3(0.0f), float3(0.22f));
}

// 4-Environment Sky & IBL Evaluator (0=Neutral Studio, 1=Clear Sunlight, 2=Overcast, 3=Backlit)
float3 evalEnvBackdrop(float3 dir, int envId, float3 keyDir) {
    float up = saturate(dir.z);
    if (envId == 0) {
        // Neutral Photographic Studio Cyclorama
        return lerp(float3(0.58f, 0.59f, 0.61f), float3(0.76f, 0.77f, 0.79f), smoothstep(-0.08f, 0.55f, dir.z));
    } else if (envId == 1) {
        // Clear Sunlight Outdoor Pasture (soft bokeh farm foliage horizon + warm sunlit sky!)
        float horiz = smoothstep(-0.02f, 0.28f, dir.z);
        float foliageBand = smoothstep(-0.04f, 0.06f, dir.z) * (1.0f - smoothstep(0.14f, 0.30f, dir.z));
        float bokeh = fbm3(float2(atan2(dir.y, dir.x) * 4.5f, dir.z * 9.0f));
        float3 pastureGreen = lerp(float3(0.14f, 0.16f, 0.08f), float3(0.34f, 0.32f, 0.16f), bokeh);
        float3 warmSky = lerp(float3(0.74f, 0.68f, 0.56f), float3(0.34f, 0.52f, 0.76f), pow(up, 0.65f));
        float3 col = lerp(pastureGreen, warmSky, smoothstep(0.06f, 0.26f, dir.z));
        col = lerp(col, pastureGreen * 1.15f, foliageBand * 0.45f);
        float sunGlow = pow(saturate(dot(dir, keyDir)), 24.0f) * 0.65f;
        return col + float3(1.00f, 0.88f, 0.65f) * sunGlow;
    } else if (envId == 2) {
        // Overcast Exterior (soft cool-neutral diffused sky + muted misty pasture horizon)
        float3 mist = float3(0.46f, 0.49f, 0.52f);
        float3 cloud = float3(0.68f, 0.71f, 0.75f);
        return lerp(mist, cloud, smoothstep(-0.02f, 0.45f, dir.z));
    } else {
        // Backlit Golden Hour (warm sunlit haze behind rooster, cool zenith)
        float3 haze = lerp(float3(0.42f, 0.30f, 0.20f), float3(0.24f, 0.34f, 0.52f), pow(up, 0.55f));
        float sunDisc = pow(saturate(dot(dir, keyDir)), 18.0f) * 1.45f + pow(saturate(dot(dir, keyDir)), 4.0f) * 0.38f;
        return haze + float3(1.00f, 0.72f, 0.34f) * sunDisc;
    }
}

float3 evalEnvIBL(float3 n, float3 rDir, float3 albedo, float rough, float3 f0, int envId, float3 keyDir) {
    float up = saturate(n.z * 0.5f + 0.5f);
    float3 groundBounce, skyZenith;
    if (envId == 0) {
        groundBounce = float3(0.18f, 0.185f, 0.195f);
        skyZenith    = float3(0.66f, 0.67f, 0.69f);
    } else if (envId == 1) {
        groundBounce = float3(0.22f, 0.17f, 0.11f);
        skyZenith    = float3(0.44f, 0.58f, 0.78f);
    } else if (envId == 2) {
        groundBounce = float3(0.18f, 0.19f, 0.18f);
        skyZenith    = float3(0.76f, 0.79f, 0.83f);
    } else {
        groundBounce = float3(0.20f, 0.14f, 0.09f);
        skyZenith    = float3(0.32f, 0.42f, 0.62f);
    }
    float3 diffEnv = lerp(groundBounce, skyZenith, up);
    float3 envSpec = evalEnvBackdrop(rDir, envId, keyDir) * lerp(1.0f, 0.26f, rough);
    float ndv = saturate(dot(n, normalize(rDir + n)));
    float3 fres = F_Schlick(ndv, f0) * lerp(1.0f, 0.24f, rough);
    return albedo * diffEnv * INV_PI + envSpec * fres * 0.22f;
}

float2 skinQuadUV(float2 uv, int quad) {
    float2 f = fract(uv);
    float2 qOff = float2(((quad & 1) != 0) ? 0.5f : 0.0f, (quad >= 2) ? 0.5f : 0.0f);
    return qOff + clamp(f, float2(0.002f), float2(0.998f)) * 0.5f;
}

float2 featherTileUV(float u, float v, int famId) {
    int tid = clamp(famId, 0, 7);
    float col = float(tid % 4);
    float row = float(tid / 4);
    float2 cell = float2(clamp(u * 0.5f + 0.5f, 0.002f, 0.998f), clamp(v, 0.002f, 0.998f));
    return float2((col + cell.x) * 0.25f, (row + cell.y) * 0.5f);
}

// Diagnostic Channel Output (1=BaseColor, 2=Normals, 3=Roughness, 4=Coverage, 5=Transmission, 6=Occlusion)
float4 evalDiagnosticOutput(int diagMode, float3 albedo, float3 nrm, float rough, float cov, float trans, float ao) {
    if (diagMode == 1) return float4(linearToSRGB(saturate(albedo * 1.4f)), 1.0f);
    if (diagMode == 2) return float4(saturate(nrm * 0.5f + 0.5f), 1.0f);
    if (diagMode == 3) return float4(float3(saturate(rough)), 1.0f);
    if (diagMode == 4) return float4(float3(saturate(cov)), 1.0f);
    if (diagMode == 5) {
        // Warm transmission heatmap (dark violet -> fiery amber -> bright gold)
        float t = saturate(trans);
        float3 hm = lerp(float3(0.04f, 0.03f, 0.12f), float3(0.95f, 0.35f, 0.05f), smoothstep(0.0f, 0.55f, t));
        hm = lerp(hm, float3(1.00f, 0.92f, 0.55f), smoothstep(0.55f, 1.0f, t));
        return float4(hm, 1.0f);
    }
    return float4(float3(saturate(ao)), 1.0f);
}

// Concave Fibrous Avian Iris + Deep Recessed Pupil
float3 evalFibrousIris(float2 irisUV, float3 n, float3 lDir) {
    float r = length(irisUV);
    float ang = atan2(irisUV.y, irisUV.x);
    float pupilMask = smoothstep(0.37f, 0.42f, r);
    float limbusMask = smoothstep(0.80f, 0.98f, r);
    float f1 = 0.5f + 0.5f * sin(ang * 18.0f + sin(ang * 7.0f + r * 9.0f) * 1.4f);
    float f2 = 0.5f + 0.5f * sin(ang * 42.0f - r * 14.0f + sin(ang * 13.0f) * 1.2f);
    float crypt = smoothstep(0.35f, 0.82f, 0.5f + 0.5f * sin(ang * 11.0f + r * 22.0f) * cos(ang * 17.0f - r * 16.0f));
    float collarette = exp(-pow((r - 0.56f) / 0.08f, 2.0f));
    float tRad = saturate((r - 0.40f) / 0.54f);
    float3 stroma = lerp(float3(0.98f, 0.44f, 0.03f), float3(0.84f, 0.18f, 0.015f), smoothstep(0.0f, 0.55f, tRad));
    stroma = lerp(stroma, float3(0.45f, 0.065f, 0.010f), smoothstep(0.48f, 0.92f, tRad));
    stroma *= (0.72f + 0.36f * f1 + 0.20f * f2 - 0.22f * crypt);
    stroma += float3(0.24f, 0.12f, 0.015f) * collarette * (0.5f + 0.5f * f2);
    stroma = lerp(stroma, float3(0.045f, 0.015f, 0.008f), limbusMask * 0.88f);
    float caustic = saturate(dot(-normalize(float3(irisUV.x, irisUV.y, 0.0f) + float3(1e-4f)), lDir) * 0.5f + 0.5f);
    float ndlWrap = saturate(dot(n, lDir) * 0.65f + 0.35f);
    return lerp(float3(0.004f, 0.004f, 0.005f), stroma * (0.48f + 1.18f * ndlWrap + 0.42f * caustic * pupilMask), pupilMask);
}

void applyExtraArchAndBreath(inout float3 lp, inout float3 ln, inout float3 lt, float v, float extraArch, float animT, float3 rootP) {
    float breeze = (animT > 1e-4f) ? (sin(animT * 3.1f + rootP.y * 14.0f + rootP.z * 9.0f) * 0.032f * v) : 0.0f;
    float arch = extraArch + breeze;
    if (abs(arch) > 1e-4f) {
        float th = arch * v * 0.72f, ct = cos(th), st = sin(th);
        lp = float3(lp.x, lp.y * ct + lp.z * st, -lp.y * st + lp.z * ct);
        float thN = arch * v * 1.05f, cn = cos(thN), sn = sin(thN);
        ln = float3(ln.x, ln.y * cn + ln.z * sn, -ln.y * sn + ln.z * cn);
        lt = float3(lt.x, lt.y * cn + lt.z * sn, -lt.y * sn + lt.z * cn);
    }
}

float3 evalFeatherLightD(
    float3 lDir, float3 lCol, float3 nMacro, float3 nMicro, float3 v, float3 tBarb, float3 bBarb,
    float3 albedo, float rough, float rachisMask, float plumMask, float localTrans,
    float iridMask, float filmNm, bool isDarkTail
) {
    float ndlMacroRaw = dot(nMacro, lDir);
    float wrap = lerp(0.26f, 0.56f, plumMask);
    float wrapNdl = saturate((ndlMacroRaw + wrap) / (1.0f + wrap));
    float3 diff = albedo * wrapNdl * INV_PI;
    float ndl = saturate(dot(nMicro, lDir)), ndv = max(dot(nMicro, v), 0.04f);
    float3 h  = safeNormalize(v + lDir, nMicro);
    float ndh = saturate(dot(nMicro, h)), vdh = saturate(dot(v, h));
    float ax = isDarkTail ? clamp(rough * 0.90f, 0.44f, 0.88f) : clamp(lerp(rough * 0.56f, rough, rachisMask), 0.18f, 0.88f);
    float ay = isDarkTail ? clamp(rough * 1.15f, 0.52f, 0.96f) : clamp(lerp(rough * 1.54f, rough, rachisMask), 0.32f, 0.96f);
    float D  = D_GGX_Aniso(ndh, dot(tBarb, h), dot(bBarb, h), ax, ay);
    float V  = V_SmithGGX_Aniso(ndv, max(ndl, 0.04f), dot(tBarb, v), dot(bBarb, v), dot(tBarb, lDir), dot(bBarb, lDir), ax, ay);
    float3 F = F_Schlick(vdh, float3(isDarkTail ? 0.012f : lerp(0.024f, 0.044f, rachisMask)));
    float3 spec = min((D * V) * F * ndl * (isDarkTail ? 0.25f : lerp(0.75f, 0.24f, plumMask)), float3(isDarkTail ? 0.08f : 0.45f));
    float sheenPow = pow(1.0f - saturate(dot(nMacro, v)), 3.5f) * (0.25f + 0.75f * wrapNdl);
    float3 sheenCol = isDarkTail ? float3(0.010f, 0.038f, 0.032f) : lerp(albedo * 1.45f + float3(0.012f), float3(0.88f, 0.80f, 0.70f), 0.10f);
    float3 sheen = sheenCol * sheenPow * (isDarkTail ? 0.14f : lerp(0.09f, 0.22f, plumMask)) * (1.0f - rachisMask);
    float3 irid = float3(0.0f);
    if (iridMask > 0.01f) {
        float3 filmCol = evalThinFilmIridescence(vdh, filmNm, dot(tBarb, h));
        float iridLobe = D_GGX_Aniso(ndh, dot(tBarb, h), dot(bBarb, h), clamp(ax * 0.70f, 0.24f, 0.46f), clamp(ay * 0.80f, 0.34f, 0.62f)) * V * ndl;
        float grazing = pow(1.0f - ndv, 3.0f) * saturate(ndlMacroRaw + 0.25f) * 0.048f;
        irid = filmCol * (min(iridLobe * 0.16f, 0.24f) + grazing) * iridMask;
    }
    float3 transDir = safeNormalize(-lDir - nMacro * 0.28f, -lDir);
    float backScatter = pow(saturate(dot(v, transDir)), 2.6f) * 0.85f;
    // Preserve deep velvet-black breast in backlit (never wash black feathers to flat brown!)
    float lumaAlb = dot(albedo, float3(0.30f, 0.59f, 0.11f));
    float3 warmTint = saturate(albedo * float3(2.20f, 1.50f, 0.65f) + float3(0.018f, 0.008f, 0.002f) * smoothstep(0.015f, 0.10f, lumaAlb));
    float3 trans = min(warmTint * backScatter * localTrans * (isDarkTail ? 0.06f : 0.72f), float3(isDarkTail ? 0.02f : 0.36f));
    return (diff + spec + sheen + irid + trans) * lCol;
}

// AAA Layer 1 Body-First Continuous Imbricated Plumage Evaluator (matId == 0)
// Renders overlapping shingled feathers, barb micro-normals, overlap AO & seamless regional pigment transitions!
void evalBodyFirstPlumageAAA(
    float3 wp, float2 uv, float3 geomN, float3 T, float3 B, float partId,
    out float3 outAlb, out float3 outN, out float outRough, out float outAO, out float outIrid
) {
    // Shingled overlapping feather grid in body (u, v) space with organic per-feather variation
    float freqU = (partId < 0.5f) ? 34.0f : ((partId < 1.5f) ? 18.0f : 16.0f);
    float freqV = (partId < 0.5f) ? 38.0f : ((partId < 1.5f) ? 20.0f : 18.0f);
    float2 gUV = float2(uv.x * freqU, uv.y * freqV);
    float rowId = floor(gUV.y);
    float2 fUV  = float2(fract(gUV.x + (fract(rowId * 0.5f) > 0.25f ? 0.5f : 0.0f)) * 2.0f - 1.0f, fract(gUV.y));
    float fSeed = hash21(float2(floor(gUV.x), rowId));

    // Rounded shingled feather silhouette & overlap shadow under upper row
    float arch = 1.0f - fUV.x * fUV.x * 0.65f;
    float edge = smoothstep(arch + 0.12f, arch - 0.18f, fUV.y);
    float barbLine = 0.5f + 0.5f * sin((fUV.y - abs(fUV.x) * 0.45f) * 38.0f + fSeed * 12.0f);
    // Soft silky fibrous strand modulation (eliminates blocky rectangular grid on neck!)
    float strandWave = 0.5f + 0.5f * sin(uv.x * 210.0f + fbm3(float2(wp.y * 55.0f, wp.z * 32.0f)) * 5.0f);
    float fineNoise  = 0.84f + 0.32f * fbm3(float2(wp.y * 120.0f + wp.x * 75.0f, wp.z * 140.0f));

    // Subtle tangent-space shingle + barb normal perturbation (silky, zero blocky stair-steps!)
    float nx = fUV.x * 0.14f + (barbLine - 0.5f) * 0.14f + (strandWave - 0.5f) * 0.10f;
    float ny = (edge - 0.5f) * 0.16f + (barbLine - 0.5f) * 0.10f;
    outN = safeNormalize(geomN + T * ny + B * nx, geomN);
    outAO = lerp(0.84f, 1.00f, smoothstep(0.0f, 0.30f, fUV.y)) * (0.90f + 0.10f * barbLine);
    outIrid = 0.08f;
    outRough = 0.56f;

    float rimLace = smoothstep(0.28f, 0.02f, abs(fUV.y - arch * 0.85f)) * edge;
    float varM = (0.88f + 0.24f * fSeed) * (0.90f + 0.16f * barbLine) * fineNoise;

    if (partId > 1.5f) {
        outAlb = float3(0.010f, 0.011f, 0.013f) * varM;
        outRough = 0.64f;
    } else if (partId > 0.5f) {
        float isBar = smoothstep(0.32f, 0.44f, uv.y) * (1.0f - smoothstep(0.64f, 0.76f, uv.y)) * smoothstep(0.55f, 0.28f, abs(uv.x - 0.5f));
        float isBay = smoothstep(0.55f, 0.78f, uv.y) * smoothstep(0.35f, 0.10f, wp.z - 0.24f);
        float3 mahog = float3(0.22f, 0.044f, 0.011f);
        float3 teal  = float3(0.010f, 0.036f, 0.056f);
        float3 bay   = float3(0.34f, 0.135f, 0.038f);
        outAlb = lerp(lerp(mahog, bay, isBay * 0.85f), teal, isBar * 0.90f) * varM;
        outIrid = lerp(0.08f, 0.70f, isBar);
        outRough = lerp(0.54f, 0.44f, isBar);
    } else {
        // Organic ragged collar & silky flowing neck hackle strands (ZERO horizontal rectangular blocks!)
        float collarJit = 0.024f * sin(uv.x * 52.0f) + 0.018f * (fbm3(float2(uv.x * 18.0f, wp.y * 22.0f)) - 0.5f);
        float isNeck   = smoothstep(0.320f + collarJit, 0.390f + collarJit, wp.z) * smoothstep(0.040f, -0.040f, wp.y);
        float isUpperB = smoothstep(0.36f, 0.28f, wp.z) * smoothstep(0.02f, -0.05f, wp.y) * smoothstep(0.23f, 0.34f, wp.z);
        float isBack   = smoothstep(0.29f, 0.345f, wp.z) * smoothstep(-0.02f, 0.06f, wp.y) * (1.0f - smoothstep(0.08f, 0.14f, wp.y));
        float isSaddle = smoothstep(0.27f, 0.33f, wp.z) * smoothstep(0.05f, 0.11f, wp.y);
        float isFace   = smoothstep(-0.095f, -0.118f, wp.y) * smoothstep(0.445f, 0.470f, wp.z);

        float3 breastC = lerp(float3(0.008f, 0.010f, 0.012f), float3(0.014f, 0.019f, 0.022f), edge * 0.5f);
        breastC = lerp(breastC, float3(0.26f, 0.095f, 0.022f), rimLace * isUpperB * 0.65f);

        // Rich silky golden-copper-mahogany hackle strands (NO blocky horizontal tiles!)
        float3 neckC   = lerp(float3(0.34f, 0.082f, 0.012f), float3(0.76f, 0.34f, 0.036f), strandWave * 0.65f + smoothstep(0.33f, 0.45f, wp.z) * 0.35f);
        float3 backC   = float3(0.24f, 0.050f, 0.012f);
        float3 saddleC = lerp(float3(0.30f, 0.068f, 0.012f), float3(0.54f, 0.16f, 0.020f), strandWave);
        float3 faceC   = float3(0.24f, 0.012f, 0.010f);

        float3 col = breastC * varM;
        col = lerp(col, backC * varM, isBack * 0.90f);
        col = lerp(col, saddleC * fineNoise, isSaddle * 0.92f);
        col = lerp(col, neckC * fineNoise, isNeck);
        col = lerp(col, faceC, isFace * 0.92f);
        outAlb = col;
        outAO = lerp(outAO, 0.88f + 0.12f * strandWave, saturate(isNeck + isSaddle));
        outIrid = lerp(0.14f, 0.04f, saturate(isNeck + isSaddle + isFace));
        outRough = lerp(0.56f, 0.44f, isNeck);
    }
}

float3 evalOutdoorGroundAlbedo(float2 p, float dist) {
    float soil  = fbm3(p * 3.4f);
    float mid   = fbm3(p * 14.0f + float2(3.1f, -2.7f));
    float grit  = noise2(p * 95.0f) * 0.55f + noise2(p * 210.0f) * 0.45f;
    float grass = smoothstep(0.52f, 0.74f, fbm3(p * 2.2f + float2(4.2f, -3.1f))) * smoothstep(0.16f, 0.36f, dist);
    float3 dirt = lerp(float3(0.14f, 0.105f, 0.068f), float3(0.27f, 0.205f, 0.135f), soil) * (0.76f + 0.32f * mid) * (0.86f + 0.28f * grit);
    float3 grs  = lerp(float3(0.09f, 0.14f, 0.038f), float3(0.20f, 0.24f, 0.072f), mid * 0.7f + grit * 0.3f);
    return lerp(dirt, grs, grass * 0.80f);
}

float3 evalMeshDirectLighting(
    float3 N, float3 V, float3 albedo, float rough, float3 f0,
    float sssStr, float3 sssColor, float thinTrans, float oilWeight, int envId,
    float3 Lkey, float3 Lfill, float3 Lrim, float3 cKey, float3 cFill, float3 cRim
) {
    float ndv = max(dot(N, V), 0.001f);
    float3 lDirs[3] = { Lkey, Lfill, Lrim };
    float3 lCols[3] = { cKey, cFill, cRim };
    float3 direct = float3(0.0f);
    // In env4_backlit (envId == 3), boost true ruby-red thin-tissue backlit SSS on comb & wattles!
    float transScale = (envId == 3) ? 1.85f : 0.65f;
    float3 transCap  = (envId == 3) ? float3(1.15f, 0.075f, 0.025f) : float3(0.28f, 0.022f, 0.010f);
    for (int li = 0; li < 3; ++li) {
        float3 L = lDirs[li], rad = lCols[li];
        float ndlRaw = dot(N, L), ndl = max(ndlRaw, 0.0f);
        float3 H = safeNormalize(V + L, N);
        float ndh = max(dot(N, H), 0.0f), vdh = max(dot(V, H), 0.0f);
        float wrap = sssStr * 0.48f;
        float ndlWrap = saturate((ndlRaw + wrap) / (1.0f + wrap));
        float scatter = saturate(ndlWrap - ndl) * sssStr;
        float3 diff = albedo * INV_PI * ndl + sssColor * albedo * INV_PI * scatter * 1.85f;
        float3 backH = safeNormalize(L + N * 0.30f, L);
        float3 trans = min(sssColor * thinTrans * pow(saturate(dot(V, -backH)), 2.2f) * transScale, transCap);
        float3 F = F_Schlick(vdh, f0);
        float spec1 = D_GGX(ndh, rough) * V_SmithGGX(ndv, max(ndl, 0.001f), rough);
        float r2 = min(rough + 0.24f, 0.85f);
        float spec2 = D_GGX(ndh, r2) * V_SmithGGX(ndv, max(ndl, 0.001f), r2);
        float3 spec = lerp(spec1, spec1 * 0.65f + spec2 * 0.35f, oilWeight) * F * ndl;
        direct += (diff * (1.0f - F) + spec + trans) * rad;
    }
    return direct;
}
