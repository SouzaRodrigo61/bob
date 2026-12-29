// AETHERA — Procedural Biological Surface System (Gate G2 R6)
// Startup GPU-Baked 2048x2048 Feather Atlas (8 templates @ 512x1024) &
// 2048x2048 Surface/Ground Atlas (Comb/Face Papillae, Beak Keratin, Tarsus Scutes, Farm Earth).
// Runs ONCE at startup (<10ms on Apple M4 Pro), 0 PNGs on disk, 0 Ray Tracing.
// License: MIT

static const float PI = 3.14159265359f;
static const float TWO_PI = 6.28318530718f;

[[vk::binding(0, 0)]] RWTexture2D<float4> gOut0; // Feather: Albedo+Alpha  | Surface: Albedo+Rough
[[vk::binding(1, 0)]] RWTexture2D<float4> gOut1; // Feather: Normal+Height | Surface: Normal+AO
[[vk::binding(2, 0)]] RWTexture2D<float4> gOut2; // Feather: Rough+AO+Trans+Rachis (unused in surface pass)

float hash21(float2 p) {
    p = fract(p * float2(127.1f, 311.7f));
    p += dot(p, p + 34.53f);
    return fract(p.x * p.y);
}

float2 hash22(float2 p) {
    float3 p3 = fract(float3(p.xyx) * float3(0.1031f, 0.1030f, 0.0973f));
    p3 += dot(p3, p3.yzx + 33.33f);
    return fract((p3.xx + p3.yz) * p3.zy);
}

float noise2(float2 p) {
    float2 i = floor(p), f = fract(p);
    float2 u = f * f * (3.0f - 2.0f * f);
    return lerp(lerp(hash21(i), hash21(i + float2(1, 0)), u.x),
                lerp(hash21(i + float2(0, 1)), hash21(i + float2(1, 1)), u.x), u.y);
}

float fbm4(float2 p) {
    float2x2 rot = float2x2(0.80f, -0.60f, 0.60f, 0.80f);
    float s = 0.0f, a = 0.5f;
    for (int i = 0; i < 4; ++i) {
        s += a * noise2(p);
        p = mul(rot, p * 2.03f) + float2(17.3f, 9.1f);
        a *= 0.5f;
    }
    return s;
}

// Voronoi cellular distance (returns float2(f1, f2 - f1)) for organic micro-papillae & pebbles
float2 voronoi(float2 x) {
    float2 n = floor(x), f = fract(x);
    float md1 = 8.0f, md2 = 8.0f;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            float2 g = float2(float(i), float(j));
            float2 o = hash22(n + g);
            float2 r = g + o - f;
            float d = dot(r, r);
            if (d < md1) { md2 = md1; md1 = d; }
            else if (d < md2) { md2 = d; }
        }
    }
    return float2(sqrt(md1), sqrt(md2) - sqrt(md1));
}

// Evaluate parametric barb height, alpha, barbAO & rachis mask for one of the 8 templates
// uv: x in [-1..1] (lateral across vane), y in [0..1] (calamus->tip)
void evalFeatherSample(int tid, float2 uv, out float alpha, out float height, out float barbAO, out float rachis, out float melanin, out float trans) {
    float absU = abs(uv.x);
    float side = (uv.x >= 0.0f) ? 1.0f : -1.0f;
    float v = clamp(uv.y, 0.0f, 1.0f);

    // Per-template structural profile (matches feather_templates.json)
    float calFrac   = (tid == 3) ? 0.10f : (tid == 2 ? 0.16f : 0.09f);
    float plumFrac  = (tid == 7) ? 0.96f : (tid == 6 ? 0.78f : (tid == 0 ? 0.30f : (tid == 4 || tid == 5 ? 0.22f : 0.14f)));
    float barbZip   = (tid == 7) ? 0.05f : (tid == 6 ? 0.20f : (tid == 4 || tid == 5 ? 0.74f : 0.93f));
    float barbCount = (tid == 7) ? 72.0f : (tid == 6 ? 95.0f : (tid == 2 || tid == 3 ? 175.0f : 138.0f));
    float slopeL    = (tid == 2) ? 0.42f : (tid == 4 || tid == 5 ? 0.46f : 0.34f);
    float slopeR    = (tid == 2) ? 0.30f : slopeL;
    float slope     = (side < 0.0f) ? slopeL : slopeR;

    // Tapered central 3D rachis quill
    float shaftHalfW = lerp(0.065f, 0.006f, pow(v, 0.75f)) * ((tid == 7) ? 0.45f : 1.0f);
    float rDist = absU / max(shaftHalfW, 1e-4f);
    rachis = smoothstep(1.25f, 0.55f, rDist) * smoothstep(1.0f, 0.94f, v);
    float rachisH = sqrt(max(1.0f - min(rDist * rDist, 1.0f), 0.0f)) * lerp(0.95f, 0.18f, v);

    // Curved barb coordinate radiating from rachis at anatomical angle
    float curveBow = absU * absU * 0.08f;
    float barbCoord = v - absU * slope - curveBow;
    float plumZone = smoothstep(plumFrac + 0.12f, max(plumFrac - 0.16f, 0.0f), v);
    float loose = saturate((1.0f - barbZip) * 1.05f + plumZone * 0.85f);

    // Organic curly warp for basal plumulaceous fluff & loose barbules
    float curl = (fbm4(float2(barbCoord * 16.0f + float(tid) * 3.1f, uv.x * 6.0f)) - 0.5f) * (0.012f + 0.055f * loose);
    float bPhase = (barbCoord + curl) * barbCount;
    float barbId = floor(bPhase);
    float barbF = fract(bPhase); // [0..1] across single barb width

    // Individual barb filament profile (crisp rounded cylinder + dark crevice between barbs)
    float bSeed = hash21(float2(barbId + float(tid) * 137.0f, side * 19.3f));
    float barbThickness = lerp(0.46f, 0.30f, loose) * (0.85f + 0.30f * bSeed);
    float bDist = abs(barbF - 0.5f) / max(barbThickness, 0.08f);
    float barbProfile = sqrt(max(1.0f - min(bDist * bDist, 1.0f), 0.0f));
    // Secondary fine barbule cross-hatch along each barb
    float barbule = 0.88f + 0.12f * sin(absU * 140.0f + barbId * 1.7f);

    // Organic perimeter silhouette + natural split-barb notches (fendas reais!)
    float notchField = fbm4(float2(barbCoord * 11.0f + float(tid) * 7.3f, side * 4.1f));
    float fineNotch = hash21(float2(floor(barbCoord * 24.0f) + float(tid) * 53.0f, side * 7.7f));
    float splitMask = smoothstep(0.66f - loose * 0.24f, 0.88f - loose * 0.14f, notchField);
    float microSplit = smoothstep(0.84f - loose * 0.20f, 0.96f - loose * 0.10f, fineNotch);
    float maxExtent = 0.97f - (0.04f + 0.26f * loose) * splitMask - (0.05f + 0.18f * loose) * microSplit
                    - (0.02f + 0.10f * loose) * (1.0f - bSeed);

    // Tip dissolution into delicate fine barbs
    float tipFade = smoothstep(1.0f, 0.86f, v + (1.0f - bSeed) * 0.06f);
    float calMask = smoothstep(calFrac - 0.02f, calFrac + 0.05f, v);
    float edgeMargin = (maxExtent - absU) * tipFade * calMask;

    // Smooth feathery edge alpha (inter-barb gaps open up near outer margin & plumulaceous base!)
    float gapOpen = saturate(loose * 0.72f + smoothstep(0.18f, 0.0f, edgeMargin) * 0.85f);
    float vaneAlpha = smoothstep(0.0f, 0.045f, edgeMargin) * lerp(1.0f, smoothstep(0.08f, 0.42f, barbProfile), gapOpen);
    alpha = saturate(max(vaneAlpha, rachis));

    // Combine barb height + rachis height
    float vaneH = (0.28f + 0.46f * barbProfile * barbule) * smoothstep(0.0f, 0.08f, edgeMargin);
    height = max(vaneH, rachisH);
    barbAO = lerp(lerp(0.52f, 1.0f, barbProfile), 1.0f, rachis) * (0.86f + 0.14f * smoothstep(0.0f, 0.35f, v));
    melanin = 0.84f + 0.32f * bSeed + 0.10f * (fbm4(float2(v * 9.0f, absU * 5.0f)) - 0.5f);
    trans = saturate((1.0f - smoothstep(0.0f, 0.35f, edgeMargin)) * (1.0f - rachis) + loose * 0.45f);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_bake_feather_atlas(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 2048u || tid.y >= 2048u) return;
    int col = int(tid.x / 512u);
    int row = int(tid.y / 1024u);
    int tmplId = row * 4 + col;

    float2 cellUV = float2((float(tid.x % 512u) + 0.5f) / 512.0f,
                           (float(tid.y % 1024u) + 0.5f) / 1024.0f);
    float2 uv = float2(cellUV.x * 2.0f - 1.0f, cellUV.y);

    float alpha, h, barbAO, rachis, melanin, trans;
    evalFeatherSample(tmplId, uv, alpha, h, barbAO, rachis, melanin, trans);

    // Finite-difference tangent-space normal from real barb heightfield!
    float du = 2.0f / 512.0f, dv = 1.0f / 1024.0f;
    float a1, hx, ao1, r1, m1, t1;
    float a2, hy, ao2, r2, m2, t2;
    evalFeatherSample(tmplId, uv + float2(du, 0.0f), a1, hx, ao1, r1, m1, t1);
    evalFeatherSample(tmplId, uv + float2(0.0f, dv), a2, hy, ao2, r2, m2, t2);
    float3 n = normalize(float3((h - hx) * 4.5f, (h - hy) * 4.5f, 1.0f));

    // Subtle rachis ivory-horn tonal variation + barb melanin detail (multiplied by per-instance tint at render time)
    float3 baseTint = lerp(float3(melanin, melanin * 0.99f, melanin * 0.97f), float3(0.76f, 0.72f, 0.66f), rachis * 0.55f);
    float rough = lerp(0.58f, 0.34f, rachis);

    gOut0[tid.xy] = float4(saturate(baseTint), alpha);
    gOut1[tid.xy] = float4(n * 0.5f + 0.5f, h);
    gOut2[tid.xy] = float4(rough, barbAO, trans, rachis);
}

float evalPap(float2 p) {
    float2 v1 = voronoi(p * 34.0f);
    float2 v2 = voronoi(p * 74.0f + float2(4.2f, 7.1f));
    return smoothstep(0.0f, 0.55f, 1.0f - v1.x) * 0.65f + smoothstep(0.0f, 0.50f, 1.0f - v2.x) * 0.35f;
}

float evalHorn(float2 p) {
    return fbm4(float2(p.x * 48.0f, p.y * 8.0f)) * 0.70f + noise2(float2(p.x * 130.0f, p.y * 16.0f)) * 0.30f;
}

float evalScute(float2 p) {
    float arch = 0.26f * sin(p.x * 4.0f * TWO_PI);
    float row = p.y * 18.0f + arch;
    float rIdx = floor(row), rF = fract(row);
    float cF = fract(p.x * 4.0f + 0.5f * fmod(rIdx, 2.0f));
    float plate = smoothstep(0.0f, 0.14f, rF) * smoothstep(1.0f, 0.78f, rF)
                * smoothstep(0.0f, 0.10f, cF) * smoothstep(1.0f, 0.90f, cF);
    return plate * (0.78f + 0.22f * fbm4(p * 42.0f));
}

float evalSoil(float2 p) {
    float macro = fbm4(p * 8.0f);
    float2 v1 = voronoi(p * 36.0f);
    float2 v2 = voronoi(p * 95.0f + float2(3.7f, 8.2f));
    float pebbles = smoothstep(0.45f, 0.05f, v1.x) * 0.35f + smoothstep(0.45f, 0.05f, v2.x) * 0.25f;
    return saturate(macro * 0.50f + pebbles + noise2(p * 240.0f) * 0.15f);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_bake_surface_atlas(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 2048u || tid.y >= 2048u) return;
    int tileX = int(tid.x / 1024u);
    int tileY = int(tid.y / 1024u);
    float2 uv = float2((float(tid.x % 1024u) + 0.5f) / 1024.0f,
                       (float(tid.y % 1024u) + 0.5f) / 1024.0f);
    float eps = 1.0f / 1024.0f;

    float3 alb = float3(1.0f);
    float rough = 0.5f, ao = 1.0f;
    float h = 0.5f, hx = 0.5f, hy = 0.5f;

    if (tileX == 0 && tileY == 0) {
        h = evalPap(uv); hx = evalPap(uv + float2(eps, 0.0f)); hy = evalPap(uv + float2(0.0f, eps));
        float pore = smoothstep(0.08f, 0.30f, h);
        alb = lerp(float3(0.68f, 0.52f, 0.50f), float3(1.08f, 0.96f, 0.94f), pore);
        rough = lerp(0.46f, 0.24f, h);
        ao = lerp(0.62f, 1.0f, pore);
    } else if (tileX == 1 && tileY == 0) {
        h = evalHorn(uv); hx = evalHorn(uv + float2(eps, 0.0f)); hy = evalHorn(uv + float2(0.0f, eps));
        alb = float3(0.88f + 0.22f * h, 0.85f + 0.22f * h, 0.80f + 0.20f * h);
        rough = lerp(0.42f, 0.22f, h);
        ao = 0.85f + 0.15f * h;
    } else if (tileX == 0 && tileY == 1) {
        h = evalScute(uv); hx = evalScute(uv + float2(eps, 0.0f)); hy = evalScute(uv + float2(0.0f, eps));
        float seam = 1.0f - smoothstep(0.05f, 0.45f, h);
        alb = lerp(float3(1.04f, 0.98f, 0.88f), float3(0.32f, 0.24f, 0.14f), seam * 0.78f);
        rough = lerp(0.38f, 0.78f, seam);
        ao = lerp(1.0f, 0.42f, seam);
    } else {
        h = evalSoil(uv); hx = evalSoil(uv + float2(eps, 0.0f)); hy = evalSoil(uv + float2(0.0f, eps));
        float patch = fbm4(uv * 5.0f + float2(2.3f, 6.1f));
        float grassSpot = smoothstep(0.56f, 0.78f, fbm4(uv * 4.0f + float2(9.1f, 1.4f)));
        float3 darkDirt = float3(0.16f, 0.12f, 0.075f);
        float3 lightDirt = float3(0.36f, 0.28f, 0.18f);
        float3 grassTint = float3(0.18f, 0.24f, 0.08f);
        alb = lerp(darkDirt, lightDirt, saturate(patch * 0.65f + h * 0.55f));
        alb = lerp(alb, grassTint * (0.75f + 0.5f * h), grassSpot * 0.48f);
        rough = lerp(0.92f, 0.72f, h);
        ao = 0.72f + 0.28f * h;
    }

    float nScale = (tileX == 0 && tileY == 0) ? 5.5f : (tileX == 0 && tileY == 1 ? 6.5f : 4.2f);
    float3 n = normalize(float3((h - hx) * nScale, (h - hy) * nScale, 1.0f));
    gOut0[tid.xy] = float4(saturate(alb), rough);
    gOut1[tid.xy] = float4(n * 0.5f + 0.5f, ao);
}
