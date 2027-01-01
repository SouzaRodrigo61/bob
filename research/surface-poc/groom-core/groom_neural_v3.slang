// Plumb Neural Groom v3 — 100% Species-Agnostic GPU Micro-MLPs in Slang
// Zero PNG flowmaps, zero texture lookups, zero species-specific terms.
// Implements 3 CC0 Micro-MLPs (< 380 KB total, ~45.1 KB packed float32):
//   1. GroomField-SIREN-MLP (10->48->48->48->7, 5,575 params, 21.78 KB)
//   2. Neuroll/Quaffure-Dynamics-MLP (11->48->48->48->4, 5,476 params, 21.39 KB)
//   3. GroomLight-Residual-MLP (9->16->16->3, 483 params, 1.89 KB)
// Targets: Metal MSL (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows).
// License: MIT / Apache-2.0 / CC0-1.0 weights.

module groom_neural_v3;
import groom_core_abi;

public static const float GROOM_NEURAL_V3_MAGIC = 3003.0f;
public static const uint  GROOM_FIELD_IN        = 10u;
public static const uint  GROOM_FIELD_H         = 48u;
public static const uint  GROOM_FIELD_OUT       = 7u;
public static const uint  GROOM_DYN_IN          = 11u;
public static const uint  GROOM_DYN_H           = 48u;
public static const uint  GROOM_DYN_OUT         = 4u;
public static const uint  GROOM_LIGHT_IN        = 9u;
public static const uint  GROOM_LIGHT_H         = 16u;
public static const uint  GROOM_LIGHT_OUT       = 3u;

public static const uint GROOM_FIELD_OFFSET = 16u;
public static const uint GROOM_DYN_OFFSET   = 16u + 5575u;          // 5591
public static const uint GROOM_LIGHT_OFFSET = 16u + 5575u + 5476u;  // 11067

public struct GroomFieldEval {
    public float3 flow_tangent;
    public float  length_scale;
    public float  clump_strength;
    public float  lift_angle;
    public float  piloerection_gain;
};

public struct GroomDynEval {
    public float3 disp_tbn;
    public float  anti_clipping_lift;
};

static float gr_silu(float x) {
    return x / (1.0f + exp(-clamp(x, -12.0f, 12.0f)));
}

static float gr_lrelu(float x) {
    return (x > 0.0f) ? x : (0.10f * x);
}

// --- 1. GroomField-SIREN-MLP (3x48 SIREN, C-infinity continuous field, zero PNG flowmap) ---
public static GroomFieldEval gr_eval_field_siren_mlp(
    StructuredBuffer<float> w,
    float3 pos_local,
    float3 normal_xyz,
    float  zone_id,
    float3 dna_params
) {
    float inp[GROOM_FIELD_IN] = {
        pos_local.x, pos_local.y, pos_local.z,
        normal_xyz.x, normal_xyz.y, normal_xyz.z,
        zone_id,
        dna_params.x, dna_params.y, dna_params.z
    };
    float w0 = max(w[7u], 1.0f);
    uint off = GROOM_FIELD_OFFSET;

    float h0[GROOM_FIELD_H];
    [unroll(4)]
    for (uint j = 0u; j < GROOM_FIELD_H; ++j) {
        uint row = off + j * GROOM_FIELD_IN;
        float acc = w[off + GROOM_FIELD_H * GROOM_FIELD_IN + j];
        for (uint i = 0u; i < GROOM_FIELD_IN; ++i) {
            acc += inp[i] * w[row + i];
        }
        h0[j] = sin(w0 * acc);
    }
    off += GROOM_FIELD_H * (GROOM_FIELD_IN + 1u);

    float h1[GROOM_FIELD_H];
    for (uint j = 0u; j < GROOM_FIELD_H; ++j) {
        uint row = off + j * GROOM_FIELD_H;
        float acc = w[off + GROOM_FIELD_H * GROOM_FIELD_H + j];
        for (uint i = 0u; i < GROOM_FIELD_H; ++i) {
            acc += h0[i] * w[row + i];
        }
        h1[j] = sin(acc);
    }
    off += GROOM_FIELD_H * (GROOM_FIELD_H + 1u);

    float h2[GROOM_FIELD_H];
    for (uint j = 0u; j < GROOM_FIELD_H; ++j) {
        uint row = off + j * GROOM_FIELD_H;
        float acc = w[off + GROOM_FIELD_H * GROOM_FIELD_H + j];
        for (uint i = 0u; i < GROOM_FIELD_H; ++i) {
            acc += h1[i] * w[row + i];
        }
        h2[j] = sin(acc);
    }
    off += GROOM_FIELD_H * (GROOM_FIELD_H + 1u);

    float outv[GROOM_FIELD_OUT];
    for (uint k = 0u; k < GROOM_FIELD_OUT; ++k) {
        uint row = off + k * GROOM_FIELD_H;
        float acc = w[off + GROOM_FIELD_OUT * GROOM_FIELD_H + k];
        for (uint i = 0u; i < GROOM_FIELD_H; ++i) {
            acc += h2[i] * w[row + i];
        }
        outv[k] = acc;
    }

    // Project flow tangent onto tangent plane of normal_xyz for guaranteed surface continuity
    float3 raw_t = float3(outv[0], outv[1], outv[2]);
    float3 fallback_t = gr_safe_norm(cross(normal_xyz, float3(1.0f, 0.0f, 0.0f)), float3(0.0f, 0.0f, -1.0f));
    float3 proj_t = gr_safe_norm(raw_t - normal_xyz * dot(raw_t, normal_xyz), fallback_t);

    GroomFieldEval ev;
    ev.flow_tangent      = proj_t;
    ev.length_scale      = clamp(outv[3], 0.35f, 1.85f);
    ev.clump_strength    = saturate(outv[4]);
    ev.lift_angle        = clamp(outv[5], -0.25f, 0.65f);
    ev.piloerection_gain = clamp(outv[6], 0.0f, 1.50f);
    return ev;
}

// --- 2. Neuroll/Quaffure-Dynamics-MLP (3x48 SiLU in local TBN, zero body clipping) ---
public static GroomDynEval gr_eval_dynamics_mlp(
    StructuredBuffer<float> w,
    float3 bone_vel_local,
    float3 joint_rot_delta,
    float3 wind_local,
    float  strand_t,
    float  stiffness
) {
    float inp[GROOM_DYN_IN] = {
        bone_vel_local.x, bone_vel_local.y, bone_vel_local.z,
        joint_rot_delta.x, joint_rot_delta.y, joint_rot_delta.z,
        wind_local.x, wind_local.y, wind_local.z,
        strand_t,
        stiffness
    };
    uint off = GROOM_DYN_OFFSET;

    float h0[GROOM_DYN_H];
    for (uint j = 0u; j < GROOM_DYN_H; ++j) {
        uint row = off + j * GROOM_DYN_IN;
        float acc = w[off + GROOM_DYN_H * GROOM_DYN_IN + j];
        for (uint i = 0u; i < GROOM_DYN_IN; ++i) {
            acc += inp[i] * w[row + i];
        }
        h0[j] = gr_silu(acc);
    }
    off += GROOM_DYN_H * (GROOM_DYN_IN + 1u);

    float h1[GROOM_DYN_H];
    for (uint j = 0u; j < GROOM_DYN_H; ++j) {
        uint row = off + j * GROOM_DYN_H;
        float acc = w[off + GROOM_DYN_H * GROOM_DYN_H + j];
        for (uint i = 0u; i < GROOM_DYN_H; ++i) {
            acc += h0[i] * w[row + i];
        }
        h1[j] = gr_silu(acc);
    }
    off += GROOM_DYN_H * (GROOM_DYN_H + 1u);

    float h2[GROOM_DYN_H];
    for (uint j = 0u; j < GROOM_DYN_H; ++j) {
        uint row = off + j * GROOM_DYN_H;
        float acc = w[off + GROOM_DYN_H * GROOM_DYN_H + j];
        for (uint i = 0u; i < GROOM_DYN_H; ++i) {
            acc += h1[i] * w[row + i];
        }
        h2[j] = gr_silu(acc);
    }
    off += GROOM_DYN_H * (GROOM_DYN_H + 1u);

    float outv[GROOM_DYN_OUT];
    for (uint k = 0u; k < GROOM_DYN_OUT; ++k) {
        uint row = off + k * GROOM_DYN_H;
        float acc = w[off + GROOM_DYN_OUT * GROOM_DYN_H + k];
        for (uint i = 0u; i < GROOM_DYN_H; ++i) {
            acc += h2[i] * w[row + i];
        }
        outv[k] = acc;
    }

    float lift = max(0.0f, outv[3]);
    GroomDynEval ev;
    ev.disp_tbn = float3(
        clamp(outv[0], -0.22f, 0.22f),
        clamp(outv[1], -0.22f, 0.22f),
        max(clamp(outv[2], -0.02f, 0.22f), lift)
    );
    ev.anti_clipping_lift = lift;
    return ev;
}

// --- 3. GroomLight-Residual-MLP (9->16->16->3 LeakyReLU, soft multi-scattering residual) ---
public static float3 gr_eval_light_residual_mlp(
    StructuredBuffer<float> w,
    float  ndotl,
    float  ndotv,
    float  tdoth,
    float  ldotv,
    float  dom_tr,
    float  root_ao,
    float3 albedo
) {
    float inp[GROOM_LIGHT_IN] = {
        ndotl, ndotv, tdoth, ldotv, dom_tr, root_ao,
        albedo.x, albedo.y, albedo.z
    };
    uint off = GROOM_LIGHT_OFFSET;

    float h0[GROOM_LIGHT_H];
    for (uint j = 0u; j < GROOM_LIGHT_H; ++j) {
        uint row = off + j * GROOM_LIGHT_IN;
        float acc = w[off + GROOM_LIGHT_H * GROOM_LIGHT_IN + j];
        for (uint i = 0u; i < GROOM_LIGHT_IN; ++i) {
            acc += inp[i] * w[row + i];
        }
        h0[j] = gr_lrelu(acc);
    }
    off += GROOM_LIGHT_H * (GROOM_LIGHT_IN + 1u);

    float h1[GROOM_LIGHT_H];
    for (uint j = 0u; j < GROOM_LIGHT_H; ++j) {
        uint row = off + j * GROOM_LIGHT_H;
        float acc = w[off + GROOM_LIGHT_H * GROOM_LIGHT_H + j];
        for (uint i = 0u; i < GROOM_LIGHT_H; ++i) {
            acc += h0[i] * w[row + i];
        }
        h1[j] = gr_lrelu(acc);
    }
    off += GROOM_LIGHT_H * (GROOM_LIGHT_H + 1u);

    float3 res = float3(0.0f);
    for (uint k = 0u; k < GROOM_LIGHT_OUT; ++k) {
        uint row = off + k * GROOM_LIGHT_H;
        float acc = w[off + GROOM_LIGHT_OUT * GROOM_LIGHT_H + k];
        for (uint i = 0u; i < GROOM_LIGHT_H; ++i) {
            acc += h1[i] * w[row + i];
        }
        if (k == 0u) res.x = acc;
        else if (k == 1u) res.y = acc;
        else res.z = acc;
    }

    float gain = clamp(w[6u], 0.0f, 1.5f);
    return max(res, float3(-0.04f)) * gain;
}

// --- Helper: blend neural field tangent into base vertex tangent ---
public static float3 gr_apply_neural_field_tangent(
    GroomNeuralFieldState nf,
    float3 base_t,
    float3 N,
    float  blend_w
) {
    if (nf.clump_lift_pilo.w < 0.5f) return base_t;
    float3 ft = gr_safe_norm(nf.flow_len.xyz - N * dot(nf.flow_len.xyz, N), base_t);
    return gr_safe_norm(lerp(base_t, ft, saturate(blend_w)), base_t);
}
