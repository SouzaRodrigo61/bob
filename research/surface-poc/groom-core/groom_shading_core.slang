// Plumb Groom Engine Core v2 — Universal Optical Core (Species-Agnostic)
// Implements:
//   1. Dual Scattering (Marschner R / TT / TRT + local/global multiple scattering)
//   2. Deep Opacity Maps (DOM — 4 volumetric depth layers along light ray)
//   3. Surface-Based Multiscale Micro-Fiber BSDF (Unizar / Lingqi Yan style) + wave iridescence
//   4. AgX Filmic Tone Mapping + Golden-Hour Studio Environment
// Zero species-specific constants or branching. License: MIT / Apache-2.0.

module groom_shading_core;
import groom_core_abi;

// --- 1. Deep Opacity Maps (DOM — 4 Volumetric Depth Strata) ---

public static float gr_sample_dom_fast(
    Texture2D<float> dom_depth_tex,
    Texture2D<float4> dom_opacity_tex,
    SamplerState lin_samp,
    float4 light_clip,
    float4 dom_z_params,
    float dom_density
) {
    float3 p = light_clip.xyz / max(light_clip.w, 1e-5f);
    float2 uv = float2(p.x * 0.5f + 0.5f, 0.5f - p.y * 0.5f);
    if (uv.x < 0.01f || uv.x > 0.99f || uv.y < 0.01f || uv.y > 0.99f || p.z <= 0.0f || p.z >= 1.0f) return 1.0f;
    float z_front = dom_depth_tex.SampleLevel(lin_samp, uv, 0.0f);
    float4 slabs  = dom_opacity_tex.SampleLevel(lin_samp, uv, 0.0f);
    float dz = max(0.0f, (p.z - dom_z_params.y) - z_front);
    float slab_w = max(dom_z_params.x, 1e-4f);
    float lf = dz / slab_w;
    float tau = (lf <= 1.0f) ? (slabs.x * lf)
              : (lf <= 2.0f) ? (slabs.x + slabs.y * (lf - 1.0f))
              : (lf <= 3.0f) ? (slabs.x + slabs.y + slabs.z * (lf - 2.0f))
                             : (slabs.x + slabs.y + slabs.z + slabs.w * min(lf - 3.0f, 1.5f));
    float body_occ = smoothstep(slab_w * 2.2f, slab_w * 5.2f, dz) * 0.55f;
    return clamp(exp(-tau * dom_density) * (1.0f - body_occ), 0.18f, 1.0f);
}

public static float gr_sample_dom_transmittance(
    Texture2D<float> dom_depth_tex,
    Texture2D<float4> dom_opacity_tex,
    SamplerState lin_samp,
    float4 light_clip,
    float4 dom_z_params,
    float dom_density
) {
    float3 p = light_clip.xyz / max(light_clip.w, 1e-5f);
    float2 uv = float2(p.x * 0.5f + 0.5f, 0.5f - p.y * 0.5f);
    if (uv.x < 0.01f || uv.x > 0.99f || uv.y < 0.01f || uv.y > 0.99f || p.z <= 0.0f || p.z >= 1.0f) {
        return 1.0f;
    }
    // Soft 4-tap PCF over light-space front depth + 4-layer cumulative optical opacity
    float2 texel = float2(1.25f / 512.0f, 1.25f / 512.0f);
    float z_front = 0.25f * (
        dom_depth_tex.SampleLevel(lin_samp, uv + float2( texel.x,  texel.y), 0.0f) +
        dom_depth_tex.SampleLevel(lin_samp, uv + float2(-texel.x,  texel.y), 0.0f) +
        dom_depth_tex.SampleLevel(lin_samp, uv + float2( texel.x, -texel.y), 0.0f) +
        dom_depth_tex.SampleLevel(lin_samp, uv + float2(-texel.x, -texel.y), 0.0f)
    );
    float4 slabs = 0.25f * (
        dom_opacity_tex.SampleLevel(lin_samp, uv + float2( texel.x,  texel.y), 0.0f) +
        dom_opacity_tex.SampleLevel(lin_samp, uv + float2(-texel.x,  texel.y), 0.0f) +
        dom_opacity_tex.SampleLevel(lin_samp, uv + float2( texel.x, -texel.y), 0.0f) +
        dom_opacity_tex.SampleLevel(lin_samp, uv + float2(-texel.x, -texel.y), 0.0f)
    );

    float dz = max(0.0f, (p.z - dom_z_params.y) - z_front);
    float slab_w = max(dom_z_params.x, 1e-4f);
    float layer_f = dz / slab_w;

    // Continuous piecewise-linear cumulative optical depth across 4 DOM slabs
    float tau = 0.0f;
    if (layer_f <= 1.0f) {
        tau = slabs.x * layer_f;
    } else if (layer_f <= 2.0f) {
        tau = slabs.x + slabs.y * (layer_f - 1.0f);
    } else if (layer_f <= 3.0f) {
        tau = slabs.x + slabs.y + slabs.z * (layer_f - 2.0f);
    } else {
        tau = slabs.x + slabs.y + slabs.z + slabs.w * min(layer_f - 3.0f, 1.5f);
    }
    // Soft solid-body fallback beyond 4 slabs (smoothly attenuated, zero hard stripes)
    float body_occ = smoothstep(slab_w * 2.2f, slab_w * 5.2f, dz) * 0.62f;
    float tr = exp(-tau * dom_density) * (1.0f - body_occ);
    return clamp(tr, 0.14f, 1.0f);
}

// --- 2. Thin-Film Wave-Optics Iridescence (Optional Structural Color) ---

public static float3 gr_thin_film_iridescence(float ndotv, float strength, float phase_shift) {
    if (strength <= 1e-4f) return float3(0.0f);
    // Constructive thin-film interference tuned for deep velvet emerald-petrol-teal structural sheen
    float opd = 2.0f * 1.44f * (0.37f + 0.14f * phase_shift) * sqrt(max(0.10f, 1.0f - 0.48f * (1.0f - ndotv * ndotv)));
    float3 lambda = float3(0.655f, 0.520f, 0.455f);
    float3 phase = (2.0f * GROOM_PI * opd) / lambda + float3(2.95f, 0.28f, 0.72f);
    float3 spec = float3(0.04f, 0.42f, 0.34f) * (0.42f + 0.58f * cos(phase));
    float fres = pow(1.0f - saturate(ndotv), 1.85f);
    return max(spec, float3(0.0f)) * (strength * (0.30f + 0.70f * fres));
}

// --- 3. Dual Scattering (Marschner R / TT / TRT + Local/Global Multi-Scatter) ---

static float gr_gauss_lobe(float x, float beta) {
    float b = max(beta, 0.04f);
    return exp(-0.5f * (x * x) / (b * b)) / (b * 2.50662827f);
}

public static float3 gr_eval_dual_scattering(
    float3 albedo,
    float3 N,
    float3 T,
    float3 V,
    float3 L,
    float3 sun_col,
    float amb_scale,
    float dom_tr,
    float root_ao,
    float4 optics_marschner,
    float4 optics_dual_sss,
    float irid_strength,
    float irid_shift
) {
    float R_w   = optics_marschner.x;
    float TT_w  = optics_marschner.y;
    float TRT_w = optics_marschner.z;
    float rough = clamp(optics_marschner.w, 0.10f, 0.85f);

    // Marschner longitudinal angles relative to fiber tangent T
    float sin_ti = clamp(dot(L, T), -0.99f, 0.99f);
    float sin_to = clamp(dot(V, T), -0.99f, 0.99f);
    float theta_h = 0.5f * (asin(sin_ti) + asin(sin_to));
    float theta_d = 0.5f * (asin(sin_to) - asin(sin_ti));
    float cos_td  = max(cos(theta_d), 0.15f);

    // Azimuthal projection perpendicular to fiber tangent T
    float3 Lp = gr_safe_norm(L - T * sin_ti, N);
    float3 Vp = gr_safe_norm(V - T * sin_to, N);
    float cos_phi = clamp(dot(Lp, Vp), -1.0f, 1.0f);

    // Cuticle tilt shifts: R shifted toward root (-alpha), TT centered, TRT shifted toward tip (+1.5*alpha)
    float alpha = 0.055f;
    float M_R   = gr_gauss_lobe(theta_h - alpha, rough * 0.55f);
    float M_TT  = gr_gauss_lobe(theta_h + 0.5f * alpha, rough * 0.72f);
    float M_TRT = gr_gauss_lobe(theta_h + 1.5f * alpha, rough * 0.95f);

    // Azimuthal lobes: R specular reflection, TT strong forward transmission, TRT internal caustic
    float N_R   = 0.25f * sqrt(max(0.05f, 0.5f + 0.5f * cos_phi));
    float N_TT  = exp(-2.2f * (1.0f + cos_phi)); // peaks at cos_phi = -1 (backlighting!)
    float N_TRT = 0.28f + 0.72f * pow(saturate(0.5f + 0.5f * cos_phi), 2.5f);

    float ndl_wrap = saturate((dot(N, L) + 0.42f) / 1.42f);
    float ndv = saturate(dot(N, V));
    float fres = 0.04f + 0.96f * pow(1.0f - ndv, 4.0f);

    // Single scattering lobes (R white dielectric, TT saturated transmitted, TRT secondary tinted)
    float3 c_abs = pow(max(albedo, float3(0.015f)), float3(0.85f));
    float3 L_R   = float3(1.0f, 0.97f, 0.93f) * (R_w * M_R * N_R * (0.35f + 0.65f * fres) * saturate(dot(N, L) + 0.25f));
    float3 L_TT  = (c_abs * c_abs * 1.45f) * (TT_w * M_TT * N_TT * (0.35f + 0.65f * (1.0f - dom_tr * 0.35f)));
    float3 L_TRT = (albedo * 1.15f) * (TRT_w * M_TRT * N_TRT * ndl_wrap);

    // Dual Scattering: local scatter (multiple bounces within neighborhood) + global scatter (warm colored transmittance through DOM)
    float3 scatter_tint = pow(max(albedo, float3(0.02f)), float3(0.55f));
    float3 L_local = albedo * (optics_dual_sss.x * ndl_wrap * (0.45f + 0.55f * cos_td));
    float  dom_depth_warm = saturate(1.0f - dom_tr);
    float3 L_global = scatter_tint * (optics_dual_sss.y * (0.30f + 0.70f * ndl_wrap) * (0.45f + 0.85f * dom_depth_warm));

    // Warm Rim SSS halo (critical for soft volumetric fuzz / outer shells / back-lit fibers)
    float rim = pow(1.0f - ndv, 2.6f);
    float back_fwd = pow(saturate(dot(-V, L) * 0.5f + 0.5f), 2.0f);
    float3 L_rim = scatter_tint * float3(1.12f, 1.02f, 0.86f) * (optics_dual_sss.z * rim * (0.40f + 0.85f * back_fwd));

    // Optional structural wave-optics iridescence
    float3 L_irid = gr_thin_film_iridescence(ndv, irid_strength, irid_shift) * (0.35f + 0.65f * ndl_wrap);

    // Sky-ground hemisphere ambient (prevents crushed blacks, preserves soft depth)
    float sky_w = 0.5f + 0.5f * N.y;
    float3 sky_amb = lerp(float3(0.24f, 0.21f, 0.17f), float3(0.46f, 0.54f, 0.66f), sky_w) * amb_scale;
    float3 direct = (L_R + L_TRT + L_local + L_irid) * dom_tr + L_TT * (0.35f + 0.65f * dom_tr) + L_global + L_rim;
    // Fast algebraic Dual Scattering for high-overdraw volumetric shells (zero asin/exp/pow overhead)
    return (direct * sun_col + albedo * sky_amb) * root_ao;
}

public static float3 gr_eval_shell_dual_scattering_fast(
    float3 albedo, float3 N, float3 T, float3 V, float3 L,
    float3 sun_col, float amb_scale, float dom_tr, float root_ao,
    float4 optics_marschner, float4 optics_dual_sss
) {
    float ndl_wrap = saturate((dot(N, L) + 0.45f) / 1.45f);
    float ndv = saturate(dot(N, V));
    float3 H = gr_safe_norm(L + V, N);
    float tdh = dot(T, H);
    float sin_th = sqrt(max(0.0f, 1.0f - tdh * tdh));
    float spec_r = sin_th * sin_th * sin_th * sin_th * optics_marschner.x * 0.45f * ndl_wrap;
    float back_fwd = saturate(dot(-V, L) * 0.5f + 0.5f);
    float rim = (1.0f - ndv) * (1.0f - ndv) * (1.0f - ndv);
    float3 L_local = albedo * (optics_dual_sss.x * ndl_wrap);
    float3 L_global = albedo * (optics_dual_sss.y * (0.28f + 0.72f * ndl_wrap) * (0.55f + 0.45f * (1.0f - dom_tr)));
    float3 L_rim = (albedo * 1.15f + float3(0.05f, 0.03f, 0.01f)) * (optics_dual_sss.z * rim * (0.38f + 0.75f * back_fwd * back_fwd));
    float3 sky_amb = lerp(float3(0.20f, 0.17f, 0.13f), float3(0.42f, 0.48f, 0.58f), 0.5f + 0.5f * N.y) * amb_scale;
    float3 direct = (L_local + float3(spec_r)) * dom_tr + L_global + L_rim;
    return (direct * sun_col + albedo * sky_amb) * root_ao;
}

// --- 4. Surface-Based Multiscale Micro-Fiber BSDF (Unizar / Lingqi Yan style) ---
// Renders dense overlapping micro-fibers + analytical masking + optional iridescence
// directly on the continuous base mesh — zero card/triangle mosaic on tight coats!

public static float3 gr_eval_multiscale_microfiber_bsdf(
    float3 world_pos,
    float2 uv,
    float3 base_albedo,
    float3 N,
    float3 T_in,
    float3 V,
    float3 L,
    float3 sun_col,
    float amb_scale,
    float dom_tr,
    float micro_mask,
    float4 optics_marschner,
    float4 optics_dual_sss,
    float4 optics_micro_irid
) {
    float3 T = gr_safe_norm(T_in - N * dot(T_in, N), gr_safe_norm(cross(N, float3(1.0f, 0.0f, 0.0f)), float3(0.0f, 1.0f, 0.0f)));
    float3 B = gr_safe_norm(cross(N, T), float3(1.0f, 0.0f, 0.0f));

    // Bare surface / hard_surface path (micro_mask < 0)
    // -0.95..-0.10 = matte bare skin/keratin, -1.5..-0.96 = scaled podotheca/keratin, < -1.5 = vascular skin SSS
    if (micro_mask < -0.1f) {
        float3 H = gr_safe_norm(L + V, N);
        float ndl = saturate(dot(N, L));
        float ndv = saturate(dot(N, V));
        float ndh = saturate(dot(N, H));
        float3 N_eff = N;
        float3 alb_eff = base_albedo;
        if (micro_mask <= -1.05f && micro_mask >= -1.45f) {
            // Subtle imbricated keratin scale relief (species-agnostic hard-surface scale micro-normal)
            float su = dot(world_pos, B) * 185.0f;
            float sv = dot(world_pos, T) * 130.0f;
            float row = floor(sv);
            float2 sc = float2(frac(su + frac(row * 0.5f)) - 0.5f, frac(sv));
            float rim_sc = smoothstep(0.62f, 0.36f, length(float2(sc.x * 1.35f, sc.y - 0.15f)));
            N_eff = gr_safe_norm(N + B * (sc.x * 0.24f) + T * ((sc.y - 0.5f) * 0.28f), N);
            alb_eff *= lerp(0.84f, 1.08f, rim_sc);
            ndl = saturate(dot(N_eff, L));
            ndh = saturate(dot(N_eff, H));
        }
        float rough = (micro_mask < -1.5f) ? 0.34f : 0.44f;
        float a2 = rough * rough * rough * rough;
        float d = (ndh * ndh) * (a2 - 1.0f) + 1.0f;
        float spec = (a2 / (GROOM_PI * d * d + 1e-4f)) * 0.060f;
        float sss_wrap = saturate((dot(N_eff, L) + 0.36f) / 1.36f);
        float3 skin_sss = (micro_mask < -1.5f) ? float3(0.36f, 0.045f, 0.020f) * pow(1.0f - ndv, 1.9f) * 0.42f : float3(0.0f);
        float3 sky_amb = lerp(float3(0.22f, 0.18f, 0.14f), float3(0.42f, 0.48f, 0.58f), 0.5f + 0.5f * N_eff.y) * amb_scale;
        return alb_eff * ((ndl * 0.72f + sss_wrap * 0.28f) * dom_tr * sun_col + sky_amb) + (float3(spec) * dom_tr + skin_sss) * sun_col;
    }

    // Glossy dielectric surface path (micro_mask >= 1.5)
    if (micro_mask >= 1.5f) {
        float3 H = gr_safe_norm(L + V, N);
        float ndh = saturate(dot(N, H));
        float ndv = saturate(dot(N, V));
        float ndl = saturate(dot(N, L));
        float glint = pow(ndh, 240.0f) * 3.8f + pow(ndh, 48.0f) * 0.55f;
        float fres = 0.04f + 0.42f * pow(1.0f - ndv, 4.0f);
        float3 env = lerp(float3(0.10f, 0.12f, 0.15f), float3(0.75f, 0.84f, 0.96f), saturate(reflect(-V, N).y * 0.5f + 0.5f));
        return base_albedo * (0.28f + 0.72f * ndl) * sun_col + env * fres + float3(1.0f, 0.98f, 0.94f) * glint * sun_col;
    }

    // Multiscale Micro-Fiber BSDF: overlapping micro-scallops + fine anisotropic micro-fibers
    float freq = max(optics_micro_irid.x, 24.0f);
    float scallop_amp = saturate(optics_micro_irid.y) * saturate(micro_mask);

    // Project world position into local flow coordinates for seamless 3D-consistent micro-scallops (zero UV seams!)
    float flow_u = dot(world_pos, B) * freq;
    float flow_v = dot(world_pos, T) * (freq * 0.72f);
    float row_id = floor(flow_v);
    float col_off = frac(row_id * 0.5f);
    float2 cell = float2(frac(flow_u + col_off) - 0.5f, frac(flow_v));

    // Soft imbricated scallop contour (U-shaped rounded tip, overlapping smoothly)
    float r_scallop = length(float2(cell.x * 1.45f, cell.y - 0.12f));
    float scallop_edge = smoothstep(0.66f, 0.44f, r_scallop);
    float scallop_grad_x = clamp(cell.x * 2.1f, -1.0f, 1.0f);
    float scallop_grad_y = clamp((cell.y - 0.55f) * 1.6f, -1.0f, 1.0f);

    // High-frequency micro-fibers radiating at +/-32 deg from local central_shaft
    float fiber_phase = (abs(cell.x) * 18.0f + cell.y * 9.0f) * GROOM_PI;
    float micro_fiber = sin(fiber_phase) * 0.5f + 0.5f;
    float micro_var = gr_value_noise3(world_pos * (freq * 0.35f));

    // Analytical normal perturbation + multiscale micro-fiber tilt (no geometry facets, 100% smooth coat!)
    float3 N_micro = gr_safe_norm(
        N + B * (scallop_grad_x * 0.16f * scallop_amp)
          + T * ((scallop_grad_y * 0.14f + (micro_fiber - 0.5f) * 0.08f) * scallop_amp),
        N
    );
    float3 T_micro = gr_safe_norm(T + B * (sign(cell.x) * 0.28f * scallop_amp), T);

    // Analytical Smith-like micro-fiber masking-shadowing along tangent
    float micro_ao = lerp(1.0f, (0.78f + 0.22f * scallop_edge) * (0.92f + 0.08f * micro_fiber), scallop_amp);
    float3 col_mod = base_albedo * lerp(0.90f, 1.12f, micro_var) * lerp(1.0f, 0.88f + 0.22f * scallop_edge, scallop_amp);

    return gr_eval_dual_scattering(
        col_mod, N_micro, T_micro, V, L, sun_col, amb_scale,
        dom_tr, micro_ao, optics_marschner, optics_dual_sss,
        optics_micro_irid.z * saturate(micro_mask), optics_micro_irid.w + micro_var * 0.25f
    );
}

// --- 5. Sharp 3-Octave Volumetric Shell & Silhouette Fin Density Evaluators ---

public static float4 gr_eval_volumetric_shell_fiber(float3 p, float thresh, float inv_w, float alpha_scale, float3 lit_rgb) {
    // 2-octave SFU-free anisotropic 3D micro-strand field (vertex-precomputed taper/thresh for <= 1.1ms 32-shell 4x MSAA)
    float3 t1 = abs(frac(p * 0.14f) - 0.5f) * 2.0f;
    float3 t2 = abs(frac(p * float3(0.76f, 0.36f, 0.68f) + t1.yzx * 0.42f) - 0.5f) * 2.0f;
    float f_tuft = (t1.x + t1.y + t1.z) * 0.3333f;
    float f_fine = t2.x * 0.48f + t2.y * 0.20f + t2.z * 0.32f;
    float ridge  = f_fine * f_fine;
    float fval   = f_tuft * 0.36f + ridge * 0.64f;
    float cov    = saturate((fval - thresh) * inv_w);
    float alpha  = cov * alpha_scale;
    return float4(lit_rgb * (0.84f + 0.34f * (f_tuft * 0.45f + ridge * 0.55f)), alpha);
}

public static float4 gr_eval_silhouette_fin_fiber(float u, float v, float fade, float3 lit_rgb) {
    float f1 = abs(frac(u * 15.0f + v * 0.45f) - 0.5f) * 2.0f;
    float f2 = abs(frac(u * 31.0f - v * 0.85f) - 0.5f) * 2.0f;
    float strand = saturate(f1 * 0.40f + f2 * f2 * 0.60f);
    float tip_env = smoothstep(1.0f, 0.22f, v) * smoothstep(0.0f, 0.16f, v);
    float alpha = saturate(smoothstep(0.30f, 0.76f, strand) * tip_env * fade * 0.42f);
    if (alpha < 0.01f) return float4(0.0f);
    return float4(lit_rgb * lerp(0.90f, 1.12f, strand), alpha);
}

// --- 6. Filmic ACES Tone Mapping (Linear -> Single sRGB Encode) ---

public static float3 gr_agx_tonemap(float3 col, float exposure) {
    float3 x = max(col * exposure, float3(0.0f));
    float3 mapped = saturate((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f));
    return pow(mapped, float3(1.0f / 2.2f));
}
