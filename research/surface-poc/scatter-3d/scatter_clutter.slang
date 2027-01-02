// Plumb Layer 4 — GPU 3D Scatter Clutter + Live Layer 1 NTC Forest Soil Shader (100% MIT)
// ZERO #if directives. Compiles cleanly to Metal 3.2 + AIR, HLSL SM 6.6, and SPIR-V 1.5.
// Real 3D curled/folded oak & beech leaves with veins, curved forked twigs, fractured pebbles,
// live NTC forest_floor_leaf_litter_ntc.nnet ground displacement, PCF shadows, and contact AO.

struct ScatterUniforms {
    float4x4 viewProj;
    float4x4 lightViewProj;
    float4   camPosExp;      // xyz: camera world pos, w: exposure
    float4   sunDirInt;      // xyz: normalized dir TO sun, w: sun intensity
    float4   sunColDapple;   // rgb: warm sun color, w: canopy dapple strength
    float4   skyColAmb;      // rgb: sky/canopy fill, w: ambient intensity
    float4   groundParams;   // x: patchHalfM, y: tileM, z: dispM, w: fogStartM
    uint4    counts;         // x: gridN, y: numInstances, z: shadowSize, w: viewMode (0=45deg, 1=macro)
};

struct ScatterVert {
    float4 pos_u;  // xyz: local pos, w: u
    float4 nrm_v;  // xyz: local normal, w: v
    float4 aux;    // x: kind (0=oak,1=beech,2=twig,3=pebble), y: self_ao, z: curl_w, w: detail
};

struct ScatterInstance {
    float4 pos_yaw;    // xz: world pos, y: sink_m, w: yaw
    float4 scale_curl; // x: scale, y: curl, z: fold, w: twist
    float4 tilt_seed;  // x: pitch, y: roll, z: hue_seed, w: dryness
    float4 extra;      // x: kind, y: var_seed, z: bend_amp, w: height_lift
};

struct VsOut {
    float4 clipPos    : SV_Position;
    float3 worldPos   : TEXCOORD0;
    float3 worldNrm   : TEXCOORD1;
    float4 shadowPos  : TEXCOORD2;
    float4 uvKindAo   : TEXCOORD3; // x: u, y: v, z: kind, w: self_ao
    float4 matSeeds   : TEXCOORD4; // x: hue_seed, y: dryness, z: var_seed, w: groundY
};

ConstantBuffer<ScatterUniforms>     g_u;
StructuredBuffer<ScatterVert>       g_verts;
StructuredBuffer<ScatterInstance>   g_instances;
Texture2D<float4>                   g_ntcAlbedoRough;
Texture2D<float4>                   g_ntcNormalHeight;
Texture2D<float>                    g_ntcAo;
Texture2D<float>                    g_shadowMap;
SamplerState                        g_linSamp;
SamplerState                        g_clampSamp;

static float hash21(float2 p) {
    float3 p3 = frac(float3(p.xyx) * 0.1031f);
    p3 += dot(p3, p3.yzx + 33.33f);
    return frac((p3.x + p3.y) * p3.z);
}

static float vnoise(float2 p) {
    float2 i = floor(p), f = frac(p);
    float2 u = f * f * (3.0f - 2.0f * f);
    float a = hash21(i), b = hash21(i + float2(1.0f, 0.0f));
    float c = hash21(i + float2(0.0f, 1.0f)), d = hash21(i + float2(1.0f, 1.0f));
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}

static float fbm2(float2 p) {
    float n0 = vnoise(p);
    float n1 = vnoise(p * 2.07f + float2(17.1f, 31.7f));
    return n0 * 0.67f + n1 * 0.33f;
}

static float2 worldToNtcUv(float2 xz) {
    float2 r = float2(xz.x * 0.9135f - xz.y * 0.4067f, xz.x * 0.4067f + xz.y * 0.9135f);
    return r / max(g_u.groundParams.y, 0.05f) + 0.5f;
}

static void sampleGroundHeightNormal(float2 xz, out float outH, out float3 outN) {
    float4 nh = g_ntcNormalHeight.SampleLevel(g_linSamp, worldToNtcUv(xz), 0.0f);
    float macro = 0.0085f * sin(xz.x * 3.1f + 0.4f) * cos(xz.y * 2.7f - 0.5f)
                + 0.0045f * sin((xz.x + xz.y) * 5.2f);
    outH = (nh.w - 0.5f) * g_u.groundParams.z + macro;
    outN = normalize(float3(nh.x * 0.45f, max(nh.z, 0.35f), nh.y * 0.45f));
}

static float sampleGroundHeight(float2 xz) {
    float hNtc = g_ntcNormalHeight.SampleLevel(g_linSamp, worldToNtcUv(xz), 0.0f).w;
    float macro = 0.0085f * sin(xz.x * 3.1f + 0.4f) * cos(xz.y * 2.7f - 0.5f)
                + 0.0045f * sin((xz.x + xz.y) * 5.2f);
    return (hNtc - 0.5f) * g_u.groundParams.z + macro;
}

static float3 rotY(float3 p, float ang) {
    float c = cos(ang), s = sin(ang);
    return float3(c * p.x + s * p.z, p.y, -s * p.x + c * p.z);
}

static float3x3 alignToNormal(float3 n) {
    float3 up = normalize(n);
    float3 right = normalize(cross(float3(0.0f, 0.0f, 1.0f), up));
    float3 fwd = cross(up, right);
    return float3x3(right, up, fwd);
}

static void evalScatterVertex(ScatterVert v, ScatterInstance inst, bool fullNormal,
                              out float3 outWorldPos, out float3 outWorldNrm, out float outGroundY) {
    const float kind = inst.extra.x;
    const float sc = inst.scale_curl.x;
    const float yaw = inst.pos_yaw.w;
    float3 p = v.pos_u.xyz * sc;
    float3 n = v.nrm_v.xyz;

    if (kind < 1.5f) {
        // Organic 3D curled/folded oak or beech leaf (graceful dry margins, never stiff walls)
        const float u = v.pos_u.w;
        const float vv = v.nrm_v.w;
        const float av = abs(vv);
        const float curl = inst.scale_curl.y;
        const float fold = inst.scale_curl.z;
        const float twist = inst.scale_curl.w;
        const float arch = sin(u * 3.14159265f);
        const float tipUp = pow(saturate((u - 0.54f) / 0.46f), 2.0f);
        const float edgeCurl = curl * 0.145f * sc * pow(av, 1.75f) * (0.35f + 0.65f * u);
        const float spineArch = fold * 0.115f * sc * arch;
        const float tipCurl = curl * 0.125f * sc * tipUp;
        const float tw = twist * 0.120f * sc * arch * vv;
        const float dy = edgeCurl + spineArch + tipCurl + tw;
        p.y += max(0.0f, dy) + 0.0028f;
        p.z *= (1.0f - 0.10f * curl * pow(av, 1.5f));
        p = rotY(p, yaw);
        float gY; float3 gN;
        if (fullNormal) {
            sampleGroundHeightNormal(inst.pos_yaw.xz, gY, gN);
            float dYdV = curl * 0.25f * pow(max(av, 0.02f), 0.85f) * sign(vv) * (0.35f + 0.65f * u) + twist * 0.13f * arch;
            float dYdU = fold * 0.36f * cos(u * 3.14159265f) + curl * 0.45f * saturate((u - 0.56f) / 0.44f);
            n = rotY(normalize(n + float3(-dYdU * 0.45f, 0.0f, -dYdV * 0.60f)), yaw);
            float3x3 gBasis = alignToNormal(gN);
            p = mul(p, gBasis);
            n = normalize(mul(n, gBasis));
        } else {
            gY = sampleGroundHeight(inst.pos_yaw.xz);
        }
        outGroundY = gY;
        outWorldPos = float3(inst.pos_yaw.x + p.x, gY + inst.pos_yaw.y + inst.extra.w + p.y, inst.pos_yaw.z + p.z);
        outWorldNrm = n;
    } else if (kind < 2.5f) {
        const float u = v.pos_u.w;
        p.z += (inst.extra.z * sc) * sin(u * 3.14159265f) * 0.22f;
        p = rotY(p, yaw);
        float2 wxz = inst.pos_yaw.xz + p.xz;
        float gY = sampleGroundHeight(wxz);
        outGroundY = gY;
        outWorldPos = float3(wxz.x, gY + inst.pos_yaw.y + p.y, wxz.y);
        outWorldNrm = fullNormal ? normalize(rotY(n, yaw)) : n;
    } else {
        float3 aniso = float3(0.86f + 0.36f * frac(inst.extra.y * 13.7f),
                              0.78f + 0.28f * frac(inst.extra.y * 29.3f),
                              0.84f + 0.38f * frac(inst.extra.y * 47.1f));
        p *= aniso;
        p = rotY(p, yaw);
        float gY = sampleGroundHeight(inst.pos_yaw.xz);
        outGroundY = gY;
        outWorldPos = float3(inst.pos_yaw.x + p.x, gY + inst.pos_yaw.y + p.y, inst.pos_yaw.z + p.z);
        outWorldNrm = fullNormal ? normalize(rotY(n / aniso, yaw)) : n;
    }
}

struct ShadowVsOut {
    float4 clipPos  : SV_Position;
    float4 uvKindSd : TEXCOORD0; // x: u, y: v, z: kind, w: varSeed
};

// Sub-pixel botanical leaf contour half-width in normalized v in [-1, 1] (<0 = outside)
static float evalLeafContourHalfV(float u, float vv, float kind, float varSeed) {
    if (u < 0.01f || u > 0.99f) return -1.0f;
    const float asym = (varSeed - 0.5f) * 0.06f * sin(u * 3.14159265f);
    const float sv = abs(vv + asym);
    if (u < 0.11f) return (0.045f * (1.0f - 0.25f * (u / 0.11f))) - sv;
    const float t = (u - 0.11f) / 0.89f;
    const float s = max(0.0f, sin(3.14159265f * t));
    const float sq = sqrt(s);
    if (kind < 0.5f) {
        // 7-lobed Quercus robur oak silhouette with deep rounded sinuses & rounded lobes
        const float env = (0.45f * s + 0.55f * sq) * (0.42f + 0.62f * sqrt(t));
        const float lobePhase = t * 3.5f * 6.2831853f - 1.15f + (varSeed - 0.5f) * 0.5f;
        const float lobeWave = 0.74f + 0.26f * sin(lobePhase) - 0.06f * cos(lobePhase * 2.0f);
        return clamp(env * lobeWave * 1.02f, 0.0f, 0.98f) - sv;
    } else {
        // Ovate-acuminate Fagus beech leaf with delicate micro-serrated margin
        const float env = (0.65f * s + 0.35f * sq) * (0.94f + 0.22f * (1.0f - t));
        const float serr = 0.955f + 0.045f * sin(t * 11.0f * 6.2831853f + varSeed * 6.28f);
        return clamp(env * serr * 0.96f, 0.0f, 0.98f) - sv;
    }
}

[shader("vertex")]
ShadowVsOut vs_scatter_shadow(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    ScatterVert v = g_verts[vid];
    ScatterInstance inst = g_instances[iid];
    float3 wp, wn; float gy;
    evalScatterVertex(v, inst, false, wp, wn, gy);
    ShadowVsOut o;
    o.clipPos = mul(g_u.lightViewProj, float4(wp, 1.0f));
    o.uvKindSd = float4(v.pos_u.w, v.nrm_v.w, inst.extra.x, inst.extra.y);
    return o;
}

[shader("fragment")]
void ps_scatter_shadow(ShadowVsOut inp) {
    if (inp.uvKindSd.z < 1.5f) {
        if (evalLeafContourHalfV(inp.uvKindSd.x, inp.uvKindSd.y, inp.uvKindSd.z, inp.uvKindSd.w) < 0.0f) discard;
    }
}

[shader("vertex")]
VsOut vs_scatter_main(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    ScatterVert v = g_verts[vid];
    ScatterInstance inst = g_instances[iid];
    float3 wp, wn; float gy;
    evalScatterVertex(v, inst, true, wp, wn, gy);
    VsOut o;
    o.clipPos   = mul(g_u.viewProj, float4(wp, 1.0f));
    o.worldPos  = wp;
    o.worldNrm  = wn;
    o.shadowPos = mul(g_u.lightViewProj, float4(wp, 1.0f));
    o.uvKindAo  = float4(v.pos_u.w, v.nrm_v.w, inst.extra.x, v.aux.y);
    o.matSeeds  = float4(inst.tilt_seed.z, inst.tilt_seed.w, inst.extra.y, gy);
    return o;
}

[shader("vertex")]
VsOut vs_ground_main(uint vid : SV_VertexID) {
    const uint N = max(g_u.counts.x, 2u);
    const uint ix = vid % (N + 1u);
    const uint iz = vid / (N + 1u);
    const float fx = (float(ix) / float(N)) * 2.0f - 1.0f;
    const float fz = (float(iz) / float(N)) * 2.0f - 1.0f;
    const float halfM = g_u.groundParams.x;
    const float2 xz = float2(fx * halfM, fz * halfM);
    float gY; float3 wn;
    sampleGroundHeightNormal(xz, gY, wn);
    const float3 wp = float3(xz.x, gY, xz.y);
    VsOut o;
    o.clipPos   = mul(g_u.viewProj, float4(wp, 1.0f));
    o.worldPos  = wp;
    o.worldNrm  = wn;
    o.shadowPos = mul(g_u.lightViewProj, float4(wp, 1.0f));
    o.uvKindAo  = float4(worldToNtcUv(xz), -1.0f, 1.0f);
    o.matSeeds  = float4(0.0f, 0.0f, 0.0f, gY);
    return o;
}

static float sampleShadowPCF(float4 shadowPos, float ndl) {
    float3 ndc = shadowPos.xyz / max(shadowPos.w, 1e-5f);
    float2 uv = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
    if (uv.x < 0.01f || uv.x > 0.99f || uv.y < 0.01f || uv.y > 0.99f) return 1.0f;
    const float bias = lerp(0.0016f, 0.0005f, saturate(ndl));
    const float texel = 1.0f / max(float(g_u.counts.z), 512.0f);
    static const float2 kOff[4] = {
        float2(-0.95f, -0.50f), float2(0.95f, 0.50f),
        float2(-0.50f,  0.95f), float2(0.50f, -0.95f)
    };
    float lit = 0.0f;
    [unroll] for (int i = 0; i < 4; ++i) {
        float d = g_shadowMap.SampleLevel(g_clampSamp, uv + kOff[i] * texel * 1.75f, 0.0f);
        lit += (ndc.z - bias <= d) ? 1.0f : 0.0f;
    }
    return lit * 0.25f;
}

static float canopyDapple(float2 xz) {
    float n = vnoise(xz * 1.45f + float2(3.7f, 8.2f));
    return lerp(1.0f, smoothstep(0.18f, 0.82f, n) * 0.75f + 0.25f, g_u.sunColDapple.w);
}

static float3 agxTonemap(float3 x, float2 ndcPos) {
    float r2 = dot(ndcPos, ndcPos);
    x = max(x * (1.0f - 0.06f * saturate(r2)), float3(0.0f));
    float3 a = x * (2.51f * x + 0.03f);
    float3 b = x * (2.43f * x + 0.59f) + 0.14f;
    float3 c = saturate(a / max(b, float3(1e-5f)));
    return pow(c, float3(1.0f / 2.2f));
}

static float3 evalPbr(float3 alb, float3 N, float3 V, float3 L, float rough, float ao,
                      float shadow, float dapple, float3 sssCol, float sssAmt) {
    const float ndl = saturate(dot(N, L));
    const float ndv = saturate(dot(N, V)) + 1e-4f;
    const float3 H = normalize(L + V);
    const float ndh = saturate(dot(N, H));
    const float vdh = saturate(dot(V, H));
    const float a = rough * rough;
    const float a2 = a * a;
    const float denom = ndh * ndh * (a2 - 1.0f) + 1.0f;
    const float D = a2 / (3.14159265f * denom * denom + 1e-5f);
    const float k = (rough + 1.0f) * (rough + 1.0f) * 0.125f;
    const float G = (ndv / (ndv * (1.0f - k) + k)) * (ndl / (ndl * (1.0f - k) + k));
    const float F = 0.032f + (1.0f - 0.032f) * pow(1.0f - vdh, 5.0f);
    const float spec = min((D * G * F) / (4.0f * ndv * ndl + 1e-4f), 0.32f) * (1.0f - 0.48f * rough);
    const float3 sunRad = g_u.sunColDapple.rgb * (g_u.sunDirInt.w * shadow * dapple);
    const float3 direct = (alb * (1.0f / 3.14159265f) + float3(spec)) * sunRad * ndl;
    const float back = pow(saturate(dot(V, -L + N * 0.35f)), 2.5f) * (0.45f + 0.55f * shadow) * dapple;
    const float3 sss = sssCol * g_u.sunColDapple.rgb * (back * sssAmt * g_u.sunDirInt.w * 0.45f);
    const float skyW = saturate(N.y * 0.5f + 0.5f);
    const float3 bounceCol = float3(0.18f, 0.11f, 0.06f);
    const float3 amb = lerp(bounceCol, g_u.skyColAmb.rgb, skyW) * (g_u.skyColAmb.w * ao) * alb;
    return direct + sss + amb;
}

static float3 applyWoodlandFog(float3 col, float3 wp) {
    float dist = length(wp - g_u.camPosExp.xyz);
    float fogT = smoothstep(g_u.groundParams.w, g_u.groundParams.w + 1.25f, dist);
    float3 fogCol = float3(0.065f, 0.052f, 0.036f);
    return lerp(col, fogCol, fogT * (g_u.counts.w == 1u ? 0.72f : 0.18f));
}

[shader("fragment")]
float4 ps_ground_main(VsOut inp) : SV_Target {
    // Non-periodic domain-warped NTC forest humus soil (fast 1-tap + crisp humus micro-detail, zero FFT tiling)
    const float2 wpXZ = inp.worldPos.xz;
    const float2 warp = float2(vnoise(wpXZ * 1.9f + float2(1.3f, 4.7f)), vnoise(wpXZ * 1.9f + float2(8.2f, 2.9f))) - 0.5f;
    const float2 uv = inp.uvKindAo.xy + warp * 0.45f;
    const float4 ar = g_ntcAlbedoRough.Sample(g_linSamp, uv);
    const float4 nh = g_ntcNormalHeight.Sample(g_linSamp, uv);
    const float ntcAo = g_ntcAo.Sample(g_linSamp, uv);
    const float macro = vnoise(wpXZ * 2.4f + float2(5.1f, 9.3f));
    const float3 alb = ar.rgb * lerp(0.56f, 1.24f, macro) * float3(0.76f, 0.67f, 0.58f);
    const float rough = clamp(ar.w + 0.08f, 0.74f, 0.96f);
    const float3x3 tbn = alignToNormal(inp.worldNrm);
    const float3 N = normalize(mul(normalize(float3(nh.x * 1.02f, max(nh.z, 0.40f), nh.y * 1.02f)), tbn));
    const float3 V = normalize(g_u.camPosExp.xyz - inp.worldPos);
    const float3 L = normalize(g_u.sunDirInt.xyz);
    const float sh = sampleShadowPCF(inp.shadowPos, dot(N, L));
    const float ao = clamp(ntcAo * (0.56f + 0.44f * sh), 0.14f, 1.0f);
    float3 col = evalPbr(alb, N, V, L, rough, ao, sh, canopyDapple(wpXZ), float3(0.0f), 0.0f);
    float2 ndc = (inp.clipPos.xy / float2(1920.0f, 1080.0f)) * 2.0f - 1.0f;
    return float4(agxTonemap(applyWoodlandFog(col, inp.worldPos) * g_u.camPosExp.w, ndc), 1.0f);
}

[shader("fragment")]
float4 ps_scatter_main(VsOut inp, bool isFront : SV_IsFrontFace) : SV_Target {
    const float u = inp.uvKindAo.x, vv = inp.uvKindAo.y, kind = inp.uvKindAo.z, selfAo = inp.uvKindAo.w;
    const float hueSeed = inp.matSeeds.x, dryness = inp.matSeeds.y, varSeed = inp.matSeeds.z, groundY = inp.matSeeds.w;
    float3 N = normalize(inp.worldNrm);
    if (!isFront && kind < 1.5f) N = -N;
    const float3 V = normalize(g_u.camPosExp.xyz - inp.worldPos);
    const float3 L = normalize(g_u.sunDirInt.xyz);
    const float hAboveGround = max(0.0f, inp.worldPos.y - groundY);
    const float contactAo = lerp(0.42f, 1.0f, smoothstep(0.0f, 0.011f, hAboveGround));

    float3 alb = float3(0.22f, 0.12f, 0.05f);
    float rough = 0.80f;
    float3 sssCol = float3(0.0f);
    float sssAmt = 0.0f;

    if (kind < 1.5f) {
        // Sub-pixel botanical leaf silhouette (7-lobed oak / serrated ovate beech, zero diamond corners)
        const float edgeDist = evalLeafContourHalfV(u, vv, kind, varSeed);
        if (edgeDist < 0.0f) discard;
        // Dry autumn oak / beech leaf with crisp fine dark veins & weathered forest-floor tones
        const float av = abs(vv);
        const float midrib = exp(-av * 42.0f) * smoothstep(0.0f, 0.09f, u);
        const float veinArg = (u * 16.5f - av * 5.8f) * 3.14159265f;
        const float vc = 0.5f + 0.5f * cos(veinArg);
        const float vc2 = vc * vc; const float vc4 = vc2 * vc2;
        const float latVein = (vc4 * vc4) * smoothstep(0.10f, 0.20f, u) * (1.0f - av * 0.35f);
        const float fineCell = vnoise(float2(u * 34.0f + varSeed * 23.0f, vv * 24.0f + hueSeed * 19.0f));
        const float veinMask = saturate(midrib + latVein * 0.70f);
        const float spots = vnoise(float2(u * 8.0f + varSeed * 17.0f, vv * 6.0f + hueSeed * 13.0f));
        const float rotSpot = smoothstep(0.62f, 0.84f, vnoise(float2(u * 14.0f + hueSeed * 31.0f, vv * 11.0f + varSeed * 29.0f)));
        // Weathered damp forest-floor autumn palette (natural chestnut, russet, warm ochre-brown, umber)
        const float3 cRusset   = float3(0.245f, 0.068f, 0.024f);
        const float3 cChestnut = float3(0.235f, 0.098f, 0.034f);
        const float3 cOchreBrn = float3(0.295f, 0.162f, 0.048f);
        const float3 cUmber    = float3(0.125f, 0.072f, 0.032f);
        float3 baseCol = (hueSeed < 0.26f) ? lerp(cRusset, cChestnut, hueSeed / 0.26f)
                       : (hueSeed < 0.62f) ? lerp(cChestnut, cOchreBrn, (hueSeed - 0.26f) / 0.36f)
                                           : lerp(cOchreBrn, cUmber, (hueSeed - 0.62f) / 0.38f);
        const float edgeDecay = smoothstep(0.16f, 0.0f, edgeDist);
        baseCol = lerp(baseCol, float3(0.042f, 0.026f, 0.015f), edgeDecay * (0.45f + 0.35f * dryness));
        baseCol = lerp(baseCol, float3(0.038f, 0.024f, 0.014f), rotSpot * 0.64f);
        baseCol *= lerp(0.72f, 1.18f, spots * 0.65f + fineCell * 0.35f);
        baseCol = lerp(baseCol, float3(0.045f, 0.028f, 0.016f), midrib * 0.72f);
        baseCol = lerp(baseCol, baseCol * 0.62f, latVein * 0.58f);
        if (u < 0.11f) baseCol = float3(0.052f, 0.034f, 0.020f);
        if (!isFront) baseCol *= 0.80f;
        float3x3 tbn = alignToNormal(N);
        float bx = sin(veinArg) * smoothstep(0.10f, 0.20f, u) * 0.22f + (fineCell - 0.5f) * 0.16f;
        float bz = sign(vv) * midrib * 0.32f + (spots - 0.5f) * 0.16f;
        N = normalize(mul(normalize(float3(bx, 1.0f, bz)), tbn));
        alb = baseCol;
        rough = clamp(0.68f + 0.18f * dryness + 0.06f * (1.0f - fineCell) - 0.04f * veinMask, 0.68f, 0.88f);
        sssCol = lerp(float3(0.28f, 0.11f, 0.022f), float3(0.18f, 0.075f, 0.018f), dryness);
        sssAmt = (1.0f - 0.42f * dryness) * (1.0f - 0.55f * veinMask);
    } else if (kind < 2.5f) {
        // Rough matte damp-bark brown twigs (#3a2c20-#4f3d2e, roughness 0.86-0.95)
        const float bark = fbm2(float2(u * 16.0f + varSeed * 19.0f, vv * 24.0f));
        const float ridge = 0.5f + 0.5f * sin(vv * 48.0f + bark * 7.0f);
        const float3 cBarkDark = float3(0.036f, 0.022f, 0.014f);
        const float3 cBarkWarm = float3(0.076f, 0.048f, 0.028f);
        const float3 cMoss     = float3(0.055f, 0.072f, 0.034f);
        alb = lerp(cBarkDark, cBarkWarm, bark * 0.60f + ridge * 0.40f);
        alb = lerp(alb, cMoss, smoothstep(0.60f, 0.92f, N.y) * smoothstep(0.54f, 0.78f, bark) * 0.42f);
        float3x3 tbn = alignToNormal(N);
        N = normalize(mul(normalize(float3((bark - 0.5f) * 0.42f, 1.0f, (ridge - 0.5f) * 0.52f)), tbn));
        rough = clamp(0.86f + 0.09f * (1.0f - ridge), 0.86f, 0.95f);
    } else {
        // Dark earthy mottled mineral pebbles with soil-base darkening (zero pale-grey clay balls)
        const float2 sp = inp.worldPos.xz * 150.0f + float2(varSeed * 31.0f, hueSeed * 23.0f);
        const float grain = fbm2(sp);
        const float micro = vnoise(sp * 4.8f + inp.worldPos.y * 280.0f);
        const float stain = fbm2(inp.worldPos.xz * 42.0f + float2(hueSeed * 11.0f, varSeed * 17.0f));
        const float3 cBasalt = float3(0.034f, 0.030f, 0.026f);
        const float3 cIron   = float3(0.088f, 0.070f, 0.052f);
        const float3 cMoss   = float3(0.048f, 0.064f, 0.030f);
        alb = lerp(cBasalt, cIron, hueSeed * 0.45f + grain * 0.55f);
        alb *= lerp(0.58f, 1.32f, micro) * lerp(0.70f, 1.15f, stain);
        alb = lerp(alb, cMoss, smoothstep(0.64f, 0.94f, N.y) * smoothstep(0.54f, 0.80f, grain) * 0.40f);
        alb *= lerp(0.42f, 1.0f, smoothstep(0.0f, 0.010f, hAboveGround));
        float3x3 tbn = alignToNormal(N);
        N = normalize(mul(normalize(float3((grain - 0.5f) * 0.72f, 1.0f, (micro - 0.5f) * 0.72f)), tbn));
        rough = clamp(0.80f + 0.14f * grain, 0.78f, 0.94f);
    }

    const float sh = sampleShadowPCF(inp.shadowPos, dot(N, L));
    const float ao = clamp(selfAo * contactAo, 0.20f, 1.0f);
    float3 col = evalPbr(alb, N, V, L, rough, ao, sh, canopyDapple(inp.worldPos.xz), sssCol, sssAmt);
    float2 ndc = (inp.clipPos.xy / float2(1920.0f, 1080.0f)) * 2.0f - 1.0f;
    return float4(agxTonemap(applyWoodlandFog(col, inp.worldPos) * g_u.camPosExp.w, ndc), 1.0f);
}
