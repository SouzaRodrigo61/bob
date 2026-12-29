// ============================================================================
// AETHERA BIO-SURFACE R7 — AAA Layer 2/3 Startup GPU-Baked 2048px Multi-Feather Strip Atlas
// 8 tiles (4x2 @ 512x1024), 11 mips, 16x Aniso. Cross-API Slang (Metal MSL + Vulkan SPIR-V).
//   Tiles 0..5: Multi-Feather Strips (7-11 cohesive overlapping feathers per strip!)
//               with smooth root alpha-fade (v=0..0.24) & crisp barbed tips (v=0.28..1.0).
//     0 = Neck Hackle Strip (10 slender golden-amber lanceolate plumes)
//     1 = Saddle Hackle Strip (10 slender burnt-copper/chestnut draping plumes)
//     2 = Wing Covert Strip (7 overlapping deep mahogany-chestnut rounded coverts)
//     3 = Wing Bar Strip (7 overlapping deep iridescent petrol-teal secondary coverts)
//     4 = Breast/Thigh Fluff Strip (8 soft dark obsidian-charcoal fluff/contour feathers)
//     5 = Crown/Nape Micro-Hackle Strip (11 fine reddish-gold micro-feathers)
//   Tiles 6..7: Hero Individual Feathers
//     6 = Hero Tail Sickle (broad lush arched emerald-petrol ribbon plume)
//     7 = Hero Flight Remige / Tail Rectrix (broad aerodynamic feather)
// License: MIT.
// ============================================================================

static const float PI = 3.14159265359f;

[[vk::binding(0, 0)]] RWTexture2D<float4> gStripAlbAlpha;  // RGB = sRGB albedo, A = coverage alpha
[[vk::binding(1, 0)]] RWTexture2D<float4> gStripNormH;     // RGB = tangent-space normal, A = height
[[vk::binding(2, 0)]] RWTexture2D<float4> gStripRMA;       // R = roughness, G = overlap/barb AO, B = transmission, A = rachis
[[vk::binding(3, 0)]] RWTexture2D<float4> gStripMeta;      // R = barbAngle01, G = iridMask, B = filmVar, A = fluffMask

float hash11(float p) {
    p = fract(p * 0.1031f); p *= p + 33.33f; p *= p + p; return fract(p);
}

float hash21(float2 p) {
    p = fract(p * float2(127.1f, 311.7f)); p += dot(p, p + 34.53f); return fract(p.x * p.y);
}

float noise2(float2 p) {
    float2 i = floor(p), f = fract(p);
    float2 u = f * f * (3.0f - 2.0f * f);
    return lerp(lerp(hash21(i), hash21(i + float2(1, 0)), u.x),
                lerp(hash21(i + float2(0, 1)), hash21(i + float2(1, 1)), u.x), u.y);
}

float3 linearToSRGB(float3 c) {
    c = max(c, float3(0.0f));
    return lerp(c * 12.92f, 1.055f * pow(c, float3(1.0f / 2.4f)) - 0.055f, step(float3(0.0031308f), c));
}

struct StripSample {
    float  alpha;
    float  height;
    float  ao;
    float  rough;
    float  trans;
    float  rachis;
    float  barbAng01;
    float  irid;
    float  filmVar;
    float  fluff;
    float3 albedoLin;
};

// Evaluate a single biological feather at local coordinates (lu in [-1..1], lv in [0..1])
StripSample evalSingleFeather(int tid, float lu, float lv, float fSeed) {
    StripSample o;
    o.alpha = 0.0f; o.height = 0.0f; o.ao = 1.0f; o.rough = 0.55f; o.trans = 0.0f;
    o.rachis = 0.0f; o.barbAng01 = 0.25f; o.irid = 0.0f; o.filmVar = 0.5f; o.fluff = 0.0f;
    o.albedoLin = float3(0.02f);

    if (lv < 0.0f || lv > 1.0f) return o;
    float absU = abs(lu);
    float side = (lu >= 0.0f) ? 1.0f : -1.0f;

    // Shape profile per family: pointed lanceolate for hackles/saddle, rounded for coverts/breast, broad ribbon for tail
    bool isLance = (tid == 0 || tid == 1 || tid == 5);
    bool isHero  = (tid == 6 || tid == 7);
    float tipPow = isLance ? 1.15f : (isHero ? 1.55f : 2.10f);
    float widthEnv = pow(sin(clamp(lv, 0.0f, 1.0f) * PI * 0.92f + 0.08f), isLance ? 0.55f : 0.42f)
                   * (1.0f - pow(max(lv - 0.35f, 0.0f) / 0.65f, tipPow));
    widthEnv = saturate(widthEnv * (isLance ? 1.08f : 1.16f));

    // Fine directional barb coordinates
    float barbSlope = lerp(0.24f, isLance ? 0.72f : 0.52f, lv);
    float barbV = lv - absU * barbSlope * 0.34f;
    float barbFreq = isHero ? 135.0f : 72.0f;
    float barbPhase = barbV * barbFreq + fSeed * 19.3f;
    float bId = floor(barbPhase);
    float bF  = fract(barbPhase);
    float bRand = hash11(bId * 17.13f + fSeed * 7.1f + side * 3.1f);
    float barbCyl = sqrt(max(1.0f - pow(bF * 2.0f - 1.0f, 2.0f), 0.0f));

    // Natural V-splits along barb direction near outer edges (soft feathery silhouette, zero solid cardboard!)
    float splitN = noise2(float2(barbV * 14.0f + fSeed * 5.0f, side * 3.7f));
    float edgeDist = widthEnv - absU;
    float lacy = isLance ? 0.28f : ((tid == 4) ? 0.34f : 0.14f);
    float jaggedEdge = widthEnv - (1.0f - bRand) * lacy * smoothstep(0.18f, 0.92f, lv) * (0.45f + 0.55f * splitN);
    float featherMask = smoothstep(jaggedEdge + 0.04f, jaggedEdge - 0.05f, absU);
    if (featherMask < 0.01f) return o;

    // Subtle slender rachis shaft
    float shaftW = lerp(0.055f, 0.008f, lv);
    float rachis = smoothstep(shaftW * 1.4f, shaftW * 0.3f, absU) * (1.0f - smoothstep(0.86f, 0.98f, lv));

    // Smooth deep root fade (v = 0..0.34) on multi-feather strips so top edge is 100% INVISIBLE!
    float rootFade = isHero ? smoothstep(0.02f, 0.10f, lv) : smoothstep(0.02f, 0.34f, lv);
    float barbGap  = lerp(1.0f, smoothstep(0.12f, 0.52f, barbCyl), smoothstep(0.24f, 0.0f, edgeDist) * (isLance ? 0.85f : 0.55f));
    o.alpha = saturate(featherMask * rootFade * barbGap);
    if (o.alpha < 0.01f) return o;

    // Micro-height, deep root AO (never bright horizontal root bar!), roughness, transmission & pigment
    o.height = lerp(0.20f + 0.55f * barbCyl * featherMask, 0.88f, rachis);
    o.ao     = lerp(0.68f, 1.0f, pow(barbCyl, 0.65f)) * lerp(0.55f, 1.0f, smoothstep(0.04f, 0.44f, lv));
    o.rachis = rachis;
    o.barbAng01 = saturate(atan2(1.0f, barbSlope) / PI);
    o.filmVar = saturate(0.5f + (bRand - 0.5f) * 0.45f + (lv - 0.5f) * 0.30f);
    o.fluff   = (tid == 4) ? 0.55f : (isLance ? 0.22f : 0.12f);

    float bMod = 0.84f + 0.32f * bRand;
    float3 col = float3(0.02f);
    if (tid == 0) {
        // Neck Hackle: continuous rich golden-copper strands from buried root to pointed tip (ZERO bright transverse band!)
        float3 baseC = float3(0.22f, 0.052f, 0.008f);
        float3 midC  = float3(0.52f, 0.155f, 0.016f);
        float3 tipC  = float3(0.76f, 0.360f, 0.038f);
        col = lerp(baseC, midC, smoothstep(0.08f, 0.45f, lv));
        col = lerp(col, tipC, smoothstep(0.45f, 0.90f, lv));
        float darkCore = smoothstep(0.42f, 0.06f, absU) * smoothstep(0.16f, 0.45f, lv) * smoothstep(0.84f, 0.55f, lv);
        col = lerp(col, float3(0.10f, 0.024f, 0.005f), darkCore * 0.45f);
        col = lerp(col, float3(0.56f, 0.28f, 0.045f), rachis * 0.55f);
        o.rough = lerp(0.46f, 0.36f, lv);
        o.trans = saturate(smoothstep(0.42f, 0.95f, lv) * (1.0f - rachis) * 0.72f);
    } else if (tid == 1) {
        // Saddle Hackle: deep burnt-copper/chestnut -> warm fiery copper tip (ref_rooster_adult.jpg)
        float3 baseC = float3(0.14f, 0.032f, 0.007f);
        float3 midC  = float3(0.42f, 0.092f, 0.012f);
        float3 tipC  = float3(0.68f, 0.215f, 0.024f);
        col = lerp(lerp(baseC, midC, smoothstep(0.10f, 0.45f, lv)), tipC, smoothstep(0.48f, 0.92f, lv));
        o.rough = 0.46f;
        o.trans = saturate(smoothstep(0.40f, 0.95f, lv) * (1.0f - rachis) * 0.72f);
    } else if (tid == 2) {
        // Wing Coverts: deep rich mahogany-chestnut (ref_rooster_adult.jpg)
        col = lerp(float3(0.075f, 0.016f, 0.006f), float3(0.24f, 0.048f, 0.012f), smoothstep(0.15f, 0.82f, lv));
        o.rough = 0.54f;
        o.trans = 0.10f;
    } else if (tid == 3) {
        // Wing Bar: deep iridescent petrol-teal secondary coverts
        col = lerp(float3(0.008f, 0.014f, 0.020f), float3(0.012f, 0.042f, 0.062f), smoothstep(0.20f, 0.85f, lv));
        o.irid  = 0.72f * smoothstep(0.22f, 0.55f, lv) * (1.0f - rachis);
        o.rough = 0.46f;
        o.trans = 0.06f;
    } else if (tid == 4) {
        // Breast / Thigh Contour & Fluff: deep obsidian-charcoal + subtle warm bronze-copper rim lacing!
        col = lerp(float3(0.007f, 0.008f, 0.010f), float3(0.014f, 0.017f, 0.020f), smoothstep(0.20f, 0.75f, lv));
        float lace = smoothstep(0.16f, 0.02f, edgeDist) * smoothstep(0.42f, 0.65f, lv);
        col = lerp(col, float3(0.24f, 0.085f, 0.020f), lace * 0.55f);
        o.irid  = 0.16f * smoothstep(0.35f, 0.75f, lv) * (1.0f - rachis);
        o.rough = 0.58f;
        o.trans = 0.08f;
    } else if (tid == 5) {
        // Crown / Nape Micro-Hackle: warm reddish-chestnut -> golden-copper
        col = lerp(float3(0.18f, 0.040f, 0.008f), float3(0.68f, 0.24f, 0.032f), smoothstep(0.12f, 0.88f, lv));
        o.rough = 0.48f;
        o.trans = saturate(smoothstep(0.40f, 0.95f, lv) * 0.55f);
    } else if (tid == 6) {
        // Hero Tail Sickle: deep velvet obsidian-emerald ribbon plume (NEVER bright silver!)
        col = lerp(float3(0.005f, 0.008f, 0.009f), float3(0.008f, 0.028f, 0.024f), smoothstep(0.18f, 0.84f, lv));
        o.irid  = 0.78f * smoothstep(0.18f, 0.48f, lv) * (1.0f - rachis);
        o.rough = 0.52f;
        o.trans = 0.05f;
    } else {
        // 7: Hero Flight Remige (warm cinnamon-brown primary; tinted dark emerald when used as tail rectrix)
        col = lerp(float3(0.12f, 0.048f, 0.016f), float3(0.36f, 0.145f, 0.042f), smoothstep(0.12f, 0.85f, lv));
        o.irid  = 0.06f;
        o.rough = 0.56f;
        o.trans = 0.12f;
    }
    o.albedoLin = col * bMod;
    return o;
}

// Composite 7..11 overlapping cohesive feathers into one Multi-Feather Strip tile!
StripSample evalStripTile(int tid, float2 cellUV) {
    if (tid >= 6) {
        // Hero individual feather fills the tile cleanly
        return evalSingleFeather(tid, cellUV.x * 2.0f - 1.0f, cellUV.y, float(tid) * 3.17f);
    }

    int count = (tid == 5) ? 11 : ((tid == 0 || tid == 1) ? 10 : ((tid == 4) ? 8 : 7));
    float spacing = 1.0f / float(count);
    float halfW   = spacing * ((tid == 0 || tid == 1 || tid == 5) ? 0.96f : 1.08f);

    StripSample best;
    best.alpha = 0.0f; best.height = 0.0f; best.ao = 1.0f; best.rough = 0.55f; best.trans = 0.0f;
    best.rachis = 0.0f; best.barbAng01 = 0.25f; best.irid = 0.0f; best.filmVar = 0.5f; best.fluff = 0.0f;
    best.albedoLin = float3(0.0f);

    float accumCov = 0.0f;
    for (int k = 0; k < count; ++k) {
        float fk = float(k);
        float seed = fk * 1.73f + float(tid) * 11.3f;
        float cx = (fk + 0.5f + (hash11(seed + 1.1f) - 0.5f) * 0.24f) * spacing;
        float lenScale = 0.80f + 0.30f * hash11(seed + 2.3f);
        float vStart   = 0.14f * hash11(seed + 3.7f); // Irregular staggered root heights -> ZERO straight top line!
        float lu = (cellUV.x - cx) / halfW;
        float lv = (cellUV.y - vStart) / lenScale;
        if (abs(lu) > 1.02f || lv < 0.0f || lv > 1.0f) continue;

        StripSample s = evalSingleFeather(tid, lu, lv, seed);
        if (s.alpha <= 0.01f) continue;

        // Layer-over-layer shingling with subtle inter-feather overlap shadow
        float overlapAO = lerp(1.0f, 0.82f, accumCov * 0.7f);
        float depthZ = fk * 0.04f + s.height * 0.15f;
        if (s.alpha > 0.25f || s.alpha > best.alpha) {
            float w = saturate(s.alpha * (1.0f + depthZ));
            best.albedoLin = lerp(best.albedoLin, s.albedoLin * (0.90f + 0.20f * hash11(seed + 5.1f)), w);
            best.height    = max(best.height, s.height);
            best.ao        = lerp(best.ao, s.ao * overlapAO, w);
            best.rough     = lerp(best.rough, s.rough, w);
            best.trans     = lerp(best.trans, s.trans, w);
            best.rachis    = max(best.rachis, s.rachis * w);
            best.barbAng01 = lerp(best.barbAng01, s.barbAng01, w);
            best.irid      = lerp(best.irid, s.irid, w);
            best.filmVar   = lerp(best.filmVar, s.filmVar, w);
            best.fluff     = lerp(best.fluff, s.fluff, w);
        }
        best.alpha = max(best.alpha, s.alpha);
        accumCov = saturate(accumCov + s.alpha * 0.65f);
    }
    return best;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_bake_strip_atlas_r7(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 2048u || tid.y >= 2048u) return;
    int col = int(tid.x / 512u), row = int(tid.y / 1024u);
    int famId = row * 4 + col;
    float2 cellUV = float2((float(tid.x % 512u) + 0.5f) / 512.0f, (float(tid.y % 1024u) + 0.5f) / 1024.0f);

    StripSample c  = evalStripTile(famId, cellUV);
    float du = 1.0f / 512.0f, dv = 1.0f / 1024.0f;
    float hx = evalStripTile(famId, cellUV + float2(du, 0)).height - evalStripTile(famId, cellUV - float2(du, 0)).height;
    float hy = evalStripTile(famId, cellUV + float2(0, dv)).height - evalStripTile(famId, cellUV - float2(0, dv)).height;
    float3 tNrm = normalize(float3(-hx * 3.2f, -hy * 3.2f, 1.0f));

    gStripAlbAlpha[tid.xy] = float4(linearToSRGB(c.albedoLin), c.alpha);
    gStripNormH[tid.xy]    = float4(tNrm * 0.5f + 0.5f, c.height);
    gStripRMA[tid.xy]      = float4(c.rough, c.ao, c.trans, c.rachis);
    gStripMeta[tid.xy]     = float4(c.barbAng01, c.irid, c.filmVar, c.fluff);
}
