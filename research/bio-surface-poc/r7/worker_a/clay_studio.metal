// Aethera Bio-Surface R7 — Gate G1 Neutral Clay Studio Shader (Metal)
// Pure neutral matte sculpture clay, 0 textures, 0 feathers, 3x3 PCF shadow map.
// License: MIT

#include <metal_stdlib>
using namespace metal;

struct VertexIn {
    float4 pos_u;
    float4 normal_v;
    float4 tangent_mat;
    float4 color_extra;
    float4 meta;
};

struct FrameUniforms {
    float4x4 viewProj;
    float4x4 lightViewProj;
    float4x4 model;
    float4   camPos_isGround;   // xyz = camPos, w = 1.0 if ground plane else 0.0
    float4   keyDir_intensity;  // xyz = normalized key light dir, w = intensity
    float4   fillDir_intensity; // xyz = normalized fill/rim dir, w = intensity
    float4   clayTint_unused;   // rgb = neutral clay albedo
};

struct VSOut {
    float4 clipPos  [[position]];
    float3 worldPos;
    float3 worldNrm;
    float4 shadowPos;
    float  matId;
};

vertex float4 vs_shadow(
    const device VertexIn* verts [[buffer(0)]],
    constant FrameUniforms& u    [[buffer(1)]],
    uint vid                     [[vertex_id]]
) {
    float4 wp = u.model * float4(verts[vid].pos_u.xyz, 1.0f);
    return u.lightViewProj * wp;
}

vertex VSOut vs_clay(
    const device VertexIn* verts [[buffer(0)]],
    constant FrameUniforms& u    [[buffer(1)]],
    uint vid                     [[vertex_id]]
) {
    VSOut o;
    float4 wp = u.model * float4(verts[vid].pos_u.xyz, 1.0f);
    o.worldPos  = wp.xyz;
    o.worldNrm  = normalize((u.model * float4(verts[vid].normal_v.xyz, 0.0f)).xyz);
    o.clipPos   = u.viewProj * wp;
    o.shadowPos = u.lightViewProj * wp;
    o.matId     = verts[vid].tangent_mat.w;
    return o;
}

inline float sampleShadowPCF(depth2d<float> sm, float4 sp) {
    float3 proj = sp.xyz / max(sp.w, 1e-5f);
    float2 uv   = float2(proj.x * 0.5f + 0.5f, 0.5f - proj.y * 0.5f);
    if (uv.x <= 0.002f || uv.x >= 0.998f || uv.y <= 0.002f || uv.y >= 0.998f || proj.z >= 1.0f) {
        return 1.0f;
    }
    constexpr sampler cmpSamp(filter::linear, address::clamp_to_edge, compare_func::less_equal);
    float2 texel = float2(1.0f / 2048.0f);
    float bias   = 0.0014f;
    float sum    = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            sum += sm.sample_compare(cmpSamp, uv + float2(dx, dy) * texel, proj.z - bias);
        }
    }
    return sum / 9.0f;
}

inline float3 acesTonemap(float3 x) {
    const float a = 2.51f, b = 0.03f, c = 2.43f, d = 0.59f, e = 0.14f;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0f, 1.0f);
}

inline float3 linearToSRGB(float3 c) {
    return pow(clamp(c, 0.0f, 1.0f), float3(1.0f / 2.2f));
}

fragment float4 fs_clay(
    VSOut in                   [[stage_in]],
    constant FrameUniforms& u  [[buffer(1)]],
    depth2d<float> shadowMap   [[texture(0)]]
) {
    float3 N = normalize(in.worldNrm);
    float3 V = normalize(u.camPos_isGround.xyz - in.worldPos);
    float3 Lkey = normalize(u.keyDir_intensity.xyz);
    float3 Lrim = normalize(u.fillDir_intensity.xyz);

    float shadow = sampleShadowPCF(shadowMap, in.shadowPos);
    bool isGround = (u.camPos_isGround.w > 0.5f);

    if (isGround) {
        // Seamless studio cyclorama floor with subtle contact shadow & radial fade
        float3 bgCol = float3(0.76f, 0.77f, 0.79f); // linear studio gray
        float dist   = length(in.worldPos.xy);
        float fade   = smoothstep(0.65f, 3.2f, dist);
        float3 floorCol = bgCol * mix(0.68f, 1.0f, shadow);
        // Very subtle concentric meter grid line hint? No — pure clean studio cyclorama.
        float3 col = mix(floorCol, bgCol, fade);
        return float4(linearToSRGB(acesTonemap(col)), 1.0f);
    }

    // Neutral matte sculpture clay albedo (slight subtle darkening for eyes only so orbit reads clearly)
    float3 albedo = u.clayTint_unused.rgb;
    if (abs(in.matId - 4.0f) < 0.25f) {
        albedo *= 0.45f; // dark clay socket/eye accent
    }

    // Hemisphere studio ambient (warm overhead softbox + cool floor bounce)
    float hemi = 0.5f + 0.5f * N.z;
    float3 skyCol    = float3(0.42f, 0.44f, 0.48f);
    float3 bounceCol = float3(0.18f, 0.17f, 0.16f);
    // Subtle ground proximity AO for feet/ankles
    float groundAO = mix(0.72f, 1.0f, smoothstep(0.0f, 0.06f, in.worldPos.z));
    float3 ambient = albedo * mix(bounceCol, skyCol, hemi) * groundAO;

    // Wrapped Lambertian key light (classic clay sculpture shading reveals every silhouette & plane!)
    float ndl = dot(N, Lkey);
    float wrapDiffuse = max((ndl + 0.18f) / 1.18f, 0.0f);
    float3 keyColor = float3(1.04f, 0.99f, 0.93f) * u.keyDir_intensity.w;
    float3 directKey = albedo * keyColor * wrapDiffuse * mix(0.28f, 1.0f, shadow);

    // Subtle matte clay specular sheen (GGX-like broad micro-roughness ~0.58)
    float3 H = normalize(Lkey + V);
    float ndh = max(dot(N, H), 0.0f);
    float spec = pow(ndh, 24.0f) * 0.09f * max(ndl, 0.0f) * shadow;

    // Cool fill + crisp rim light to separate edges cleanly
    float fillNdl = max(dot(N, Lrim), 0.0f);
    float fresnel = pow(1.0f - max(dot(N, V), 0.0f), 3.2f);
    float3 fillLight = albedo * float3(0.58f, 0.65f, 0.76f) * (fillNdl * 0.45f + fresnel * 0.28f) * u.fillDir_intensity.w;

    float3 col = ambient + directKey + float3(spec) + fillLight;
    return float4(linearToSRGB(acesTonemap(col)), 1.0f);
}
