// Plumb Groom Engine Core v2 — Species-Agnostic GPU/CPU ABI
// Zero species-specific constants or branching. Supports 3 universal primitive modes:
//   MODE_VOLUMETRIC_SHELLS (0), MODE_ORDERED_TRACTS (1), MODE_STRAND_CURVES (2).
// Targets: Metal MSL (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows).
// License: MIT / Apache-2.0.

module groom_core_abi;

public static const uint GROOM_MODE_VOLUMETRIC_SHELLS = 0u;
public static const uint GROOM_MODE_ORDERED_TRACTS    = 1u;
public static const uint GROOM_MODE_STRAND_CURVES     = 2u;

public static const uint GROOM_MAX_SHELLS = 32u;
public static const float GROOM_PI = 3.14159265358979323846f;

// Feature flags packed into GroomCoreUniforms.counts.w
public static const uint GROOM_FLAG_LEGACY_MLP    = 1u;
public static const uint GROOM_FLAG_PROXY_CAGE    = 2u;
public static const uint GROOM_FLAG_NEURAL_V3     = 4u;
public static const uint GROOM_FLAG_NEURAL_FIELD  = 8u;
public static const uint GROOM_FLAG_NEURAL_DYN    = 16u;
public static const uint GROOM_FLAG_NEURAL_LIGHT  = 32u;
public static const uint GROOM_FLAG_BURIED_ROOT   = 64u;

// Continuous neural groom field + pre-evaluated light residual (48 bytes).
// flow_len:        xyz = unit C-inf flow tangent, w = relative length multiplier
// clump_lift_pilo: x = clump_strength [0..1], y = lift_angle (rad), z = piloerection_gain, w = valid
// light_res:       rgb = GroomLight-Residual-MLP multi-scattering radiance, w = valid
public struct GroomNeuralFieldState {
    public float4 flow_len;
    public float4 clump_lift_pilo;
    public float4 light_res;
};

// Universal base surface vertex (64 bytes, 16-byte aligned).
// pos_u:       xyz = world/model pos, w = u
// nrm_v:       xyz = smooth surface normal, w = v
// tang_zone:   xyz = surface tangent flow (combing direction), w = packed zone/shell_mask
// albedo_mask: rgb = linear base albedo, w = material_flags:
//              [0..1) = micro-fiber density/scallop mask, >= 1.5 = glossy dielectric surface,
//              -1.0 = bare_surface / hard_surface (no shells, no micro-fibers)
public struct GroomMeshVert {
    public float4 pos_u;
    public float4 nrm_v;
    public float4 tang_zone;
    public float4 albedo_mask;
};

// Ordered tract primitive (MODE_ORDERED_TRACTS), pre-sorted by layer_id by DomainRuleProvider.
// root_len:      xyz = root position, w = length (m)
// dir_wid:       xyz = unit spine direction, w = width (m)
// body_nrm_arch: xyz = underlying surface normal, w = arch/camber
// tint_meta:     rgb = linear albedo tint, w = packed (layer_norm + irid_strength * 0.5)
// local_dyn:     xyz = local-frame dynamic tip sway (computed on GPU), w = flex/softness
public struct GroomTractInstance {
    public float4 root_len;
    public float4 dir_wid;
    public float4 body_nrm_arch;
    public float4 tint_meta;
    public float4 local_dyn;
};

// Continuous Catmull-Rom / Bezier strand primitive (MODE_STRAND_CURVES).
// p0_r0..p3_r3: xyz = control point, w = strand half-width (m)
// nrm_flex:     xyz = root surface normal, w = dynamic flexibility [0..1]
// tint_clump:   rgb = linear melanin/albedo tint, w = clump_id / phase [0..1]
public struct GroomStrandCurve {
    public float4 p0_r0;
    public float4 p1_r1;
    public float4 p2_r2;
    public float4 p3_r3;
    public float4 nrm_flex;
    public float4 tint_clump;
};

// Local-frame (T, B, N) dynamics state output by cs_groom_local_dynamics (Neuroll-style).
// disp_tbn: x = dT, y = dB, z = dN in local root frame, w = gust envelope
public struct GroomLocalDynState {
    public float4 disp_tbn;
};

// Barycentric proxy-cage anchor (48 bytes, 16-byte aligned) for VFX Grace Surface Deform.
public struct GroomProxyAnchor {
    public uint4  tri_verts_en; // xyz = triangle vertex indices in g_verts, w = enabled (>0)
    public float4 bary_off;     // xyz = barycentric (b0, b1, b2), w = outward normal offset (m)
    public float4 local_dir;    // xyz = direction in triangle local (T, B, N), w = reserved
};

// Universal frame uniforms (species-agnostic optical, shell, tract, strand, DOM & dynamics params).
public struct GroomCoreUniforms {
    public float4x4 view_proj;
    public float4x4 light_view_proj;
    public float4 camera_pos_exp;      // xyz = cam pos, w = exposure
    public float4 camera_fwd_time;     // xyz = cam fwd, w = time_s
    public float4 light_dir_sun;       // xyz = unit dir to sun, w = sun intensity
    public float4 light_col_amb;       // rgb = sun color, w = ambient sky scale
    public float4 sky_right_aspect;    // xyz = cam right, w = aspect
    public float4 sky_up_tanfov;       // xyz = cam up, w = tan(fov/2)
    // Optical parameters (Dual Scattering + Multiscale Micro-Fiber BSDF)
    public float4 optics_marschner;    // x = R_weight, y = TT_weight, z = TRT_weight, w = roughness
    public float4 optics_dual_sss;     // x = dual_local, y = dual_global, z = rim_sss, w = dom_density
    public float4 optics_micro_irid;   // x = micro_freq, y = micro_scallop, z = irid_strength, w = irid_shift
    // Shell parameters (MODE_VOLUMETRIC_SHELLS)
    public float4 shell_params;        // x = shell_height, y = fiber_density, z = comb_tangent, w = curl_amp
    // Wind & local-frame dynamics + optional Micro-MLP
    public float4 wind_params;         // xyz = wind dir * strength, w = freq
    public float4 dom_z_params;        // x = layer_thickness_ndc, y = bias, z = mlp_weight_scale, w = ground_y
    public uint4  counts;              // x = mode, y = shell_count, z = tract_or_strand_count, w = flags
    public uint4  proxy_counts;        // x = num_proxy_anchors, y = num_verts, z = num_indices, w = reserved
};

public static uint gr_pcg(uint v) {
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

public static float gr_hash01(uint s) {
    return float(gr_pcg(s) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

public static float3 gr_safe_norm(float3 v, float3 fb) {
    float l2 = dot(v, v);
    return (l2 > 1e-10f) ? (v * rsqrt(l2)) : fb;
}

public static void gr_apply_proxy_anchor(
    GroomProxyAnchor a,
    StructuredBuffer<GroomMeshVert> verts,
    uint num_verts,
    inout float3 root,
    inout float3 spine,
    inout float3 bn
) {
    if (a.tri_verts_en.w == 0u) return;
    if (a.tri_verts_en.x >= num_verts || a.tri_verts_en.y >= num_verts || a.tri_verts_en.z >= num_verts) return;
    GroomMeshVert v0 = verts[a.tri_verts_en.x];
    GroomMeshVert v1 = verts[a.tri_verts_en.y];
    GroomMeshVert v2 = verts[a.tri_verts_en.z];
    float3 b = a.bary_off.xyz;
    float3 pos = v0.pos_u.xyz * b.x + v1.pos_u.xyz * b.y + v2.pos_u.xyz * b.z;
    float3 N = gr_safe_norm(v0.nrm_v.xyz * b.x + v1.nrm_v.xyz * b.y + v2.nrm_v.xyz * b.z, bn);
    float3 e1 = v1.pos_u.xyz - v0.pos_u.xyz;
    float3 T = gr_safe_norm(e1 - N * dot(e1, N), spine);
    float3 B = gr_safe_norm(cross(N, T), float3(0.0f, 0.0f, 1.0f));
    root = pos + N * max(0.0f, a.bary_off.w);
    spine = gr_safe_norm(T * a.local_dir.x + B * a.local_dir.y + N * max(0.0f, a.local_dir.z), T);
    bn = N;
}

public static float gr_value_noise3(float3 p) {
    int3 i = int3(floor(p));
    float3 f = frac(p);
    float3 u = f * f * (3.0f - 2.0f * f);
    uint h000 = gr_pcg(asuint(i.x)     ^ gr_pcg(asuint(i.y)     ^ gr_pcg(asuint(i.z))));
    uint h100 = gr_pcg(asuint(i.x + 1) ^ gr_pcg(asuint(i.y)     ^ gr_pcg(asuint(i.z))));
    uint h010 = gr_pcg(asuint(i.x)     ^ gr_pcg(asuint(i.y + 1) ^ gr_pcg(asuint(i.z))));
    uint h110 = gr_pcg(asuint(i.x + 1) ^ gr_pcg(asuint(i.y + 1) ^ gr_pcg(asuint(i.z))));
    uint h001 = gr_pcg(asuint(i.x)     ^ gr_pcg(asuint(i.y)     ^ gr_pcg(asuint(i.z + 1))));
    uint h101 = gr_pcg(asuint(i.x + 1) ^ gr_pcg(asuint(i.y)     ^ gr_pcg(asuint(i.z + 1))));
    uint h011 = gr_pcg(asuint(i.x)     ^ gr_pcg(asuint(i.y + 1) ^ gr_pcg(asuint(i.z + 1))));
    uint h111 = gr_pcg(asuint(i.x + 1) ^ gr_pcg(asuint(i.y + 1) ^ gr_pcg(asuint(i.z + 1))));
    float n00 = lerp(gr_hash01(h000), gr_hash01(h100), u.x);
    float n10 = lerp(gr_hash01(h010), gr_hash01(h110), u.x);
    float n01 = lerp(gr_hash01(h001), gr_hash01(h101), u.x);
    float n11 = lerp(gr_hash01(h011), gr_hash01(h111), u.x);
    return lerp(lerp(n00, n10, u.y), lerp(n01, n11, u.y), u.z);
}
