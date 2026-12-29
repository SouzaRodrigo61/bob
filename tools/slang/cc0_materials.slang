// Bob CC0 Procedural PBR Materials (MIT / CC0-1.0, 0 PNG textures).
// Steep 8-step procedural 3D POM + 8-step tangent-space self-shadowing over shader_nodes.slang.
module cc0_materials;

import shared;
import shader_nodes;

static float2 cc0_triplanar_uv(float3 p, float3 n) {
    float3 an = abs(n);
    return (an.z >= an.x && an.z >= an.y) ? p.xy : (an.y >= an.x ? float2(p.x, p.z) : float2(p.y, p.z));
}

// Unified height + material channel sampler: float4(height, aux1, aux2, aux3).
// Shares a single sn_noise_3d_fp micro-detail call site across all 3 materials for compact Metal AIR.
static float4 cc0_sample(uint kind, float3 q, float3 n, float fp) {
    float bc = (abs(n.z) > 0.7f ? q.y : q.z) * 7.5f;
    float pf = frac(bc), pid = floor(bc);
    float ph = frac(sin(pid * 127.1f + 31.7f) * 43758.5453f);
    float3 pq = q + float3(ph * 3.7f, ph * 1.3f, ph * 2.1f);
    float3 micro_p = (kind == 21u) ? (pq * float3(0.55f, 22.0f, 22.0f)) : q;
    float micro_sc = (kind == 20u) ? 32.0f : ((kind == 21u) ? 3.4f : 22.0f);
    float4 mn = sn_noise_3d_fp(micro_p, micro_sc, 4.0f, 0.64f, 0.08f, fp);
    float micro = mn.x;

    if (kind == 20u) {
        // CC0 Granite: smooth geological cleavage fissures + chiseled strata ledges + crystalline mineral grain.
        float3 mp = float3(1.191f * q.x - 0.144f * q.y, 0.144f * q.x + 1.191f * q.y, q.z * 2.6f);
        float4 stn = sn_noise_3d_fp(mp, 4.2f, 4.0f, 0.60f, 0.14f, fp);
        float3 pw = mp + float3(sin(mp.y * 3.1f + mp.z * 2.3f), sin(mp.z * 2.9f + mp.x * 2.7f), sin(mp.x * 2.5f + mp.y * 3.3f)) * 0.06f;
        float crack = smoothstep(0.0f, 0.045f, sn_voronoi_3d(pw, 5.5f, 0.90f, 2).x);
        float ridge = 1.0f - abs(stn.x * 2.0f - 1.0f);
        return float4(saturate(lerp(0.20f, 0.44f + 0.34f * ridge + 0.22f * micro, crack)), stn.x, micro, crack);
    }
    if (kind == 21u) {
        // CC0 Wood: plank seams/grooves + continuous cathedral growth rings + carved longitudinal fibers.
        float groove = smoothstep(0.010f, 0.055f, min(pf, 1.0f - pf));
        float3 mp = pq * float3(0.18f, 2.6f, 2.6f);
        float r_rad = length(mp.yz - float2(0.42f, 0.31f)) + mp.x * 0.22f;
        float ring = sn_wave_3d(float3(r_rad, mp.x, mp.z) + float3(0.064f, 0.0f, 0.0f), 4.6f, 0.58f, 3.0f, 0);
        float u = saturate(lerp(ring, micro, 0.36f));
        float t = u * u * (3.0f - 2.0f * u);
        return float4(saturate(lerp(0.06f, 0.54f + 0.28f * ring + 0.18f * micro, groove)), t, ph, groove);
    }
    // CC0 Brick: smooth organically warped hand-laid masonry + deeply recessed mortar + brick face micro-pitting.
    float3 qw = q + float3(sin(q.y * 5.0f + q.z * 3.7f), sin(q.z * 4.7f + q.x * 3.3f), sin(q.x * 4.3f + q.y * 5.3f)) * 0.0045f;
    float3 br = sn_brick_2d(cc0_triplanar_uv(qw, n), 4.0f, 0.034f, 0.006f, -0.15f, 0.5f);
    float bh = 0.78f + (br.z - 0.5f) * 0.09f + (micro - 0.5f) * 0.16f;
    return float4(saturate(lerp(bh, 0.10f + 0.08f * micro, br.y)), br.z, micro, br.y);
}

public ShaderNodeOut eval_cc0_material(
    uint kind, float3 p, float3 n_geom, float3 V, float fp,
    float scale, float weathering, float moisture, uint seed,
    float3 sun_dir = float3(-0.88f, -0.34f, 0.34f)
) {
    float sc = max(scale, 1e-4f);
    float3 q0 = (p + float3(float(seed) * 1.37f, float(seed) * 2.13f, float(seed) * 0.79f)) * sc;
    float depth = (kind == 20u) ? 0.014f : ((kind == 21u) ? 0.014f : 0.020f);
    float nyq = saturate(1.0f - smoothstep(0.18f, 0.48f, fp * sc * 4.0f));
    float d_eff = depth * sc * nyq;

    // 1. Steep 8-step procedural 3D POM in tangent space.
    float3 q = q0;
    float4 s = float4(0.5f);
    float3 dp = (d_eff > 1e-5f) ? sn_proc_pom_step(V, n_geom, d_eff, 8) : float3(0.0f);
    int n_steps = (d_eff > 1e-5f) ? 8 : 0;
    float layer_h = 1.0f, prev_h = 1.0f, prev_l = 1.0f;
    float3 cur_q = q0;
    for (int i = 0; i <= n_steps; ++i) {
        float4 cs = cc0_sample(kind, cur_q, n_geom, fp);
        if (i == 0) {
            s = cs; prev_h = cs.x;
        } else if (cs.x >= layer_h) {
            float a = cs.x - layer_h, b = prev_l - prev_h;
            float t = saturate(a / max(a + b, 1e-5f));
            q = cur_q - dp * t;
            s = lerp(cs, s, t);
            break;
        } else {
            prev_h = cs.x; prev_l = layer_h; q = cur_q; s = cs;
        }
        layer_h -= 0.125f;
        cur_q += dp;
    }

    // 2. Tangent-space 2-tap heightfield gradient + safe sn_bump_3d (zero black acne).
    float3 t_ax, b_ax, grad = float3(0.0f);
    onb(n_geom, t_ax, b_ax);
    float eps = 0.0022f * sc;
    if (nyq > 1e-3f) {
        for (int a = 0; a < 2; ++a) {
            float3 ax = (a == 0) ? t_ax : b_ax;
            grad += ax * ((cc0_sample(kind, q + ax * eps, n_geom, fp).x - s.x) * (nyq / eps));
        }
    }
    float3 nn = sn_bump_3d(n_geom, V, grad, 0.94f, (kind == 20u) ? 0.048f : 0.038f);

    // 3. 8-step tangent-space procedural self-shadowing along real sun direction.
    float sh_fac = 1.0f;
    float nl = dot(sun_dir, n_geom);
    if (d_eff > 1e-5f && nl > 0.02f && s.x < 0.95f) {
        float3 dl_step = sn_proc_shadow_step(sun_dir, n_geom, d_eff * 1.35f, 8);
        float dh = (1.0f - s.x) * 0.125f, occ = 0.0f;
        float3 sq = q;
        for (int k = 1; k <= 8; ++k) {
            sq += dl_step;
            float sh = cc0_sample(kind, sq, n_geom, fp).x;
            float ray_h = s.x + dh * float(k);
            if (sh > ray_h) occ = max(occ, saturate((sh - ray_h) * 7.5f) * (1.0f - float(k) * 0.08f));
        }
        sh_fac = saturate(1.0f - occ * 0.88f * smoothstep(0.02f, 0.16f, nl));
    }

    // 4. Physically calibrated albedo & roughness directly from POM channels.
    float3 albedo;
    float rough_in;
    if (kind == 20u) {
        float t = saturate(0.52f * s.y + 0.48f * s.z);
        albedo = lerp(float3(0.115f, 0.106f, 0.095f), float3(0.335f, 0.308f, 0.272f), saturate((t - 0.15f) * 1.37f)) * lerp(0.50f, 1.0f, s.w);
        rough_in = lerp(0.74f, 0.94f, saturate((s.z - 0.1f) * 1.25f));
    } else if (kind == 21u) {
        albedo = lerp(float3(0.115f, 0.058f, 0.026f), float3(0.455f, 0.295f, 0.155f), saturate((s.y - 0.08f) * 1.19f)) * (0.84f + 0.30f * s.z) * lerp(0.34f, 1.0f, s.w);
        rough_in = lerp(0.88f, lerp(0.54f, 0.82f, saturate(s.y)), s.w);
    } else {
        float3 b_col = lerp(float3(0.20f, 0.062f, 0.038f), float3(0.54f, 0.220f, 0.112f), saturate(s.y)) * (0.80f + 0.36f * s.z);
        albedo = lerp(b_col, float3(0.34f, 0.31f, 0.26f) * (0.84f + 0.28f * s.z), saturate(s.w));
        rough_in = lerp(lerp(0.74f, 0.91f, saturate(s.z)), 0.95f, s.w);
    }

    float cav = saturate(lerp(smoothstep(0.35f, 0.85f, n_geom.z), 1.0f - saturate(s.x), 0.55f));
    float3 col = lerp(albedo, albedo * float3(0.65f, 0.62f, 0.58f), saturate(weathering * cav)) * lerp(1.0f, 0.62f, saturate(moisture));
    float ao = saturate(1.0f - weathering * 0.28f * cav) * lerp(0.58f, 1.0f, smoothstep(0.06f, 0.62f, s.x)) * sh_fac;
    ShaderNodeOut o;
    o.albedo = max(col, float3(0.005f));
    o.normal = nn;
    o.roughness = clamp(rough_in + weathering * 0.14f * cav - moisture * 0.32f, 0.04f, 0.99f);
    o.metallic = 0.0f;
    o.ao = saturate(ao);
    o.height = saturate(s.x);
    return o;
}

public ShaderNodeOut eval_cc0_granite(float3 p, float3 n_geom, float3 V = float3(0.0f, 0.0f, 1.0f), float fp = 0.0f, float scale = 1.0f, float weathering = 0.0f, float moisture = 0.0f, uint seed = 0u) {
    return eval_cc0_material(20u, p, n_geom, V, fp, scale, weathering, moisture, seed);
}
public ShaderNodeOut eval_cc0_wood(float3 p, float3 n_geom, float3 V = float3(0.0f, 0.0f, 1.0f), float fp = 0.0f, float scale = 1.0f, float weathering = 0.0f, float moisture = 0.0f, uint seed = 0u) {
    return eval_cc0_material(21u, p, n_geom, V, fp, scale, weathering, moisture, seed);
}
public ShaderNodeOut eval_cc0_brick(float3 p, float3 n_geom, float3 V = float3(0.0f, 0.0f, 1.0f), float fp = 0.0f, float scale = 1.0f, float weathering = 0.0f, float moisture = 0.0f, uint seed = 0u) {
    return eval_cc0_material(22u, p, n_geom, V, fp, scale, weathering, moisture, seed);
}
