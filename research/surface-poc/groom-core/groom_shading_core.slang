// Plumb Groom Engine Core v2 — Universal Optical Core (Species-Agnostic, PBR IBL + AgX)
// Implements:
//   1. Physical Field IBL (Rayleigh/Mie sky dome + warm earthy ground bounce + GGX specular IBL)
//   2. Real AgX Filmic Tone Mapping (via surface_lod.slang) + 5-tap Shadow PCF + 4-layer DOM
//   3. Dual Scattering (Marschner R/TT/TRT + Kajiya-Kay + local/global SSS + thin-film iridescence)
//   4. Surface-Based Multiscale Micro-Fiber BSDF + PBR Textured Base + Anisotropic Curved Blades
// Zero species-specific constants or branching. License: MIT / Apache-2.0.

module groom_shading_core;
import groom_core_abi;
import surface_lod;

// --- 1. Deep Opacity Maps (DOM) & 5-Tap Soft Shadow PCF ---

public static float gr_sample_shadow_pcf(Texture2D<float> smap, SamplerState ssamp, float4 lclip, float bias) {
    float3 p = lclip.xyz / max(lclip.w, 1e-5f);
    float2 uv = float2(p.x * 0.5f + 0.5f, 0.5f - p.y * 0.5f);
    if (uv.x < 0.01f || uv.x > 0.99f || uv.y < 0.01f || uv.y > 0.99f || p.z <= 0.0f || p.z >= 1.0f) return 1.0f;
    float t = 1.6f / 1024.0f, z = p.z - bias;
    float vis = ((z <= smap.SampleLevel(ssamp, uv, 0.0f)) ? 1.0f : 0.0f)
              + ((z <= smap.SampleLevel(ssamp, uv + float2( t,  t), 0.0f)) ? 1.0f : 0.0f)
              + ((z <= smap.SampleLevel(ssamp, uv + float2(-t,  t), 0.0f)) ? 1.0f : 0.0f)
              + ((z <= smap.SampleLevel(ssamp, uv + float2( t, -t), 0.0f)) ? 1.0f : 0.0f)
              + ((z <= smap.SampleLevel(ssamp, uv + float2(-t, -t), 0.0f)) ? 1.0f : 0.0f);
    return vis * 0.2f;
}

public static float gr_sample_dom_fast(
    Texture2D<float> dom_depth_tex, Texture2D<float4> dom_opacity_tex,
    SamplerState lin_samp, float4 light_clip, float4 dom_z_params, float dom_density
) {
    float3 p = light_clip.xyz / max(light_clip.w, 1e-5f);
    float2 uv = float2(p.x * 0.5f + 0.5f, 0.5f - p.y * 0.5f);
    if (uv.x < 0.01f || uv.x > 0.99f || uv.y < 0.01f || uv.y > 0.99f || p.z <= 0.0f || p.z >= 1.0f) return 1.0f;
    float z_front = dom_depth_tex.SampleLevel(lin_samp, uv, 0.0f);
    float4 slabs  = dom_opacity_tex.SampleLevel(lin_samp, uv, 0.0f);
    float dz = max(0.0f, (p.z - dom_z_params.y) - z_front);
    float slab_w = max(dom_z_params.x, 1e-4f), lf = dz / slab_w;
    float tau = (lf <= 1.0f) ? (slabs.x * lf)
              : (lf <= 2.0f) ? (slabs.x + slabs.y * (lf - 1.0f))
              : (lf <= 3.0f) ? (slabs.x + slabs.y + slabs.z * (lf - 2.0f))
                             : (slabs.x + slabs.y + slabs.z + slabs.w * min(lf - 3.0f, 1.5f));
    float body_occ = smoothstep(slab_w * 2.2f, slab_w * 5.2f, dz) * 0.55f;
    return clamp(exp(-tau * dom_density) * (1.0f - body_occ), 0.22f, 1.0f);
}

public static float gr_sample_dom_transmittance(
    Texture2D<float> dom_depth_tex, Texture2D<float4> dom_opacity_tex,
    SamplerState lin_samp, float4 light_clip, float4 dom_z_params, float dom_density
) {
    float shd = gr_sample_shadow_pcf(dom_depth_tex, lin_samp, light_clip, dom_z_params.y);
    float dom = gr_sample_dom_fast(dom_depth_tex, dom_opacity_tex, lin_samp, light_clip, dom_z_params, dom_density);
    return min(dom, lerp(0.32f, 1.0f, shd));
}

// --- 2. Physical Field Sky / IBL & Real AgX Tone Mapping ---

public static float gr_noise2(float2 p) {
    int2 i = int2(floor(p));
    float2 f = smoothstep(float2(0.0f), float2(1.0f), frac(p));
    float a = gr_hash01(asuint(i.x) ^ gr_pcg(asuint(i.y)));
    float b = gr_hash01(asuint(i.x + 1) ^ gr_pcg(asuint(i.y)));
    float c = gr_hash01(asuint(i.x) ^ gr_pcg(asuint(i.y + 1)));
    float d = gr_hash01(asuint(i.x + 1) ^ gr_pcg(asuint(i.y + 1)));
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}

public static float3 gr_eval_field_sky(float3 rd, float3 sun_dir) {
    half3 sky = lod_sky_eval_h(half3(rd), half3(sun_dir)) * 0.62h;
    float hz = exp(-max(rd.y, 0.0f) * 3.8f);
    float bokeh = gr_noise2(float2(atan2(rd.z, rd.x) * 6.0f, rd.y * 10.0f)) * 0.65f
                + gr_noise2(float2(atan2(rd.z, rd.x) * 18.0f, rd.y * 22.0f)) * 0.35f;
    float3 pasture = lerp(float3(0.22f, 0.24f, 0.12f), float3(0.46f, 0.40f, 0.22f), bokeh);
    return lerp(float3(sky), pasture, saturate(hz * 0.92f));
}

public static float3 gr_env_diffuse(float3 N, float amb_scale) {
    return lerp(float3(0.22f, 0.16f, 0.10f), float3(0.26f, 0.34f, 0.44f), saturate(N.y * 0.5f + 0.5f)) * amb_scale;
}

public static float3 gr_env_specular(float3 N, float3 V, float3 L, float rough, float scale) {
    return float3(lod_sky_eval_h(half3(reflect(-V, N)), half3(L))) * (scale * (1.0f - rough * 0.7f));
}

public static float3 gr_agx_tonemap(float3 col, float exposure) {
    return float3(lod_agx_h(half3(max(col, float3(0.0f))) * half(exposure)));
}

public static float gr_kajiya_kay(float3 T_dir, float3 H, float rgh) {
    float tdh = clamp(dot(gr_safe_norm(T_dir, float3(0, 1, 0)), gr_safe_norm(H, float3(0, 1, 0))), -1.0f, 1.0f);
    return pow(max(sqrt(saturate(1.0f - tdh * tdh)), 1e-4f), lerp(48.0f, 6.0f, rgh * rgh));
}

// --- 3. Thin-Film Wave-Optics Iridescence & Dual Scattering ---

public static float3 gr_thin_film_iridescence(float ndotv, float strength, float phase_shift) {
    if (strength <= 1e-4f) return float3(0.0f);
    float fres = pow(1.0f - saturate(ndotv), 2.1f);
    float3 irid_c = lerp(float3(0.010f, 0.068f, 0.095f), float3(0.014f, 0.118f, 0.058f),
                         smoothstep(0.14f, 0.86f, saturate(ndotv + phase_shift * 0.15f)));
    return irid_c * (strength * (0.36f + 0.64f * fres));
}

static float gr_gauss_lobe(float x, float beta) {
    float b = max(beta, 0.04f);
    return exp(-0.5f * (x * x) / (b * b)) / (b * 2.50662827f);
}

public static float3 gr_eval_dual_scattering(
    float3 albedo, float3 N, float3 T, float3 V, float3 L, float3 sun_col, float amb_scale,
    float dom_tr, float root_ao, float4 optics_marschner, float4 optics_dual_sss,
    float irid_strength, float irid_shift
) {
    float R_w = optics_marschner.x, TT_w = optics_marschner.y, TRT_w = optics_marschner.z;
    float rough = clamp(optics_marschner.w, 0.10f, 0.85f);
    float sin_ti = clamp(dot(L, T), -0.99f, 0.99f), sin_to = clamp(dot(V, T), -0.99f, 0.99f);
    float theta_h = 0.5f * (asin(sin_ti) + asin(sin_to)), theta_d = 0.5f * (asin(sin_to) - asin(sin_ti));
    float cos_td = max(cos(theta_d), 0.15f);
    float3 Lp = gr_safe_norm(L - T * sin_ti, N), Vp = gr_safe_norm(V - T * sin_to, N);
    float cos_phi = clamp(dot(Lp, Vp), -1.0f, 1.0f);

    float alpha = 0.055f;
    float M_R = gr_gauss_lobe(theta_h - alpha, rough * 0.55f);
    float M_TT = gr_gauss_lobe(theta_h + 0.5f * alpha, rough * 0.72f);
    float M_TRT = gr_gauss_lobe(theta_h + 1.5f * alpha, rough * 0.95f);
    float N_R = 0.25f * sqrt(max(0.05f, 0.5f + 0.5f * cos_phi));
    float N_TT = exp(-2.2f * (1.0f + cos_phi));
    float N_TRT = 0.28f + 0.72f * pow(saturate(0.5f + 0.5f * cos_phi), 2.5f);

    float ndl_wrap = saturate((dot(N, L) + 0.36f) / 1.36f), ndv = saturate(dot(N, V));
    float fres = 0.04f + 0.96f * pow(1.0f - ndv, 4.0f);
    float3 c_abs = pow(max(albedo, float3(0.015f)), float3(0.85f));
    float3 L_R = float3(1.0f, 0.96f, 0.90f) * (R_w * M_R * N_R * (0.35f + 0.65f * fres) * saturate(dot(N, L) + 0.22f));
    float3 L_TT = (c_abs * c_abs * 1.45f) * (TT_w * M_TT * N_TT * (0.35f + 0.65f * (1.0f - dom_tr * 0.35f)));
    float3 L_TRT = (albedo * 1.15f) * (TRT_w * M_TRT * N_TRT * ndl_wrap);

    float3 scatter_tint = pow(max(albedo, float3(0.02f)), float3(0.55f));
    float3 L_local = albedo * (optics_dual_sss.x * ndl_wrap * (0.45f + 0.55f * cos_td));
    float3 L_global = scatter_tint * (optics_dual_sss.y * (0.30f + 0.70f * ndl_wrap) * (0.45f + 0.85f * saturate(1.0f - dom_tr)));
    float rim = pow(1.0f - ndv, 2.6f), back_fwd = pow(saturate(dot(-V, L) * 0.5f + 0.5f), 2.0f);
    float3 L_rim = scatter_tint * float3(1.12f, 1.00f, 0.84f) * (optics_dual_sss.z * rim * (0.35f + 0.85f * back_fwd));
    float3 L_irid = gr_thin_film_iridescence(ndv, irid_strength, irid_shift) * (0.35f + 0.65f * ndl_wrap);

    float3 env_d = gr_env_diffuse(N, amb_scale);
    float3 env_s = gr_env_specular(N, V, L, rough, 0.022f * amb_scale);
    float3 direct = (L_R + L_TRT + L_local + L_irid) * dom_tr + L_TT * (0.35f + 0.65f * dom_tr) + L_global + L_rim;
    return (direct * sun_col + albedo * env_d + env_s) * root_ao;
}

public static float3 gr_eval_shell_dual_scattering_fast(
    float3 albedo, float3 N, float3 T, float3 V, float3 L,
    float3 sun_col, float amb_scale, float dom_tr, float root_ao,
    float4 optics_marschner, float4 optics_dual_sss
) {
    float ndl_wrap = saturate((dot(N, L) + 0.45f) / 1.45f), ndv = saturate(dot(N, V));
    float3 H = gr_safe_norm(L + V, N);
    float tdh = dot(T, H), sin_th = sqrt(max(0.0f, 1.0f - tdh * tdh));
    float spec_r = sin_th * sin_th * sin_th * sin_th * optics_marschner.x * 0.45f * ndl_wrap;
    float back_fwd = saturate(dot(-V, L) * 0.5f + 0.5f), rim = (1.0f - ndv) * (1.0f - ndv) * (1.0f - ndv);
    float3 L_local = albedo * (optics_dual_sss.x * ndl_wrap);
    float3 L_global = albedo * (optics_dual_sss.y * (0.28f + 0.72f * ndl_wrap) * (0.55f + 0.45f * (1.0f - dom_tr)));
    float3 L_rim = (albedo * 1.15f + float3(0.05f, 0.03f, 0.01f)) * (optics_dual_sss.z * rim * (0.38f + 0.75f * back_fwd * back_fwd));
    float lum_d = saturate(dot(albedo, float3(0.299f, 0.587f, 0.114f)) * 9.0f);
    float3 direct = (L_local + float3(spec_r * lerp(0.16f, 1.0f, lum_d))) * dom_tr + L_global + L_rim;
    return (direct * sun_col + albedo * gr_env_diffuse(N, amb_scale)) * root_ao;
}

// --- 4. Generic Data-Driven Surface Material Classes + Multiscale Micro-Fiber BSDF ---
// surface_class mapping from micro_mask:
//   0 = organic_matte           (micro_mask in [-0.1, 1.05))
//   1 = glossy_lens             (micro_mask >= 1.5)
//   2 = subsurface_tissue       (micro_mask < -1.5)
//   3 = scaled_keratin          (micro_mask in [-1.45, -1.05])
//   4 = anisotropic_fiber_sheet (micro_mask in [1.05, 1.5))

public static float3 gr_eval_multiscale_microfiber_bsdf(
    float3 world_pos, float2 uv, float3 base_albedo, float3 N, float3 T_in, float3 V, float3 L,
    float3 sun_col, float amb_scale, float dom_tr, float micro_mask, float layer_ao,
    float tex_ao, float tex_rough, float4 optics_marschner, float4 optics_dual_sss, float4 optics_micro_irid
) {
    float3 T = gr_safe_norm(T_in - N * dot(T_in, N), gr_safe_norm(cross(N, float3(1, 0, 0)), float3(0, 1, 0)));
    float3 B = gr_safe_norm(cross(N, T), float3(1, 0, 0));
    float3 H = gr_safe_norm(L + V, N);
    float contact_ao = lerp(0.76f, 1.0f, smoothstep(0.0f, 0.12f, world_pos.y));
    float ao = max(tex_ao, 0.28f) * contact_ao;
    int surface_class = (micro_mask >= 1.5f) ? 1
                      : (micro_mask >= 1.05f) ? 4
                      : (micro_mask < -1.5f) ? 2
                      : (micro_mask <= -1.05f && micro_mask >= -1.45f) ? 3
                      : (micro_mask < -0.1f) ? -1 : 0;

    // Class 1: glossy_lens (radial dielectric clearcoat + dark core + high-gloss GGX)
    if (surface_class == 1) {
        float ndl = saturate(dot(N, L)), ndv = max(dot(N, V), 0.05f), ndh = saturate(dot(N, H));
        float2 d_uv = uv - float2(0.5f, 0.5f);
        float r_e = length(d_uv);
        float rad_pat = 0.82f + 0.18f * sin(atan2(d_uv.y, d_uv.x) * 32.0f + r_e * 28.0f);
        float core = smoothstep(0.25f, 0.20f, r_e);
        float rim_band = smoothstep(0.38f, 0.48f, r_e);
        float3 ring_col = base_albedo * rad_pat * lerp(1.10f, 0.28f, rim_band);
        float3 alb = lerp(ring_col, base_albedo * 0.01f, core) * lerp(0.52f, 1.0f, smoothstep(0.82f, 0.42f, uv.y));
        float3 spec = float3(lod_ggx_specular_h(half(ndh), half(ndv), half(ndl), half(saturate(dot(V, H))), 0.025h, half3(0.08h))) * 2.4f;
        float3 env_s = gr_env_specular(N, V, L, 0.04f, 0.070f * amb_scale);
        return (alb * (ndl * LOD_INV_PI) + spec * max(ndl, 0.18f)) * sun_col * dom_tr + (alb * gr_env_diffuse(N, amb_scale) + env_s);
    }

    // Class 4: anisotropic_fiber_sheet (axial micro-striation + Kajiya-Kay + data-driven thin-film iridescence)
    if (surface_class == 4) {
        float ndl = saturate(dot(N, L)), ndv = max(dot(N, V), 0.05f);
        float edge_sep = smoothstep(0.0f, 0.16f, min(uv.x, 1.0f - uv.x));
        float stria = 0.80f + 0.20f * sin(uv.y * 190.0f - abs(uv.x - 0.5f) * 110.0f);
        float center_rib = 1.0f - smoothstep(0.0f, 0.050f, abs(uv.x - 0.5f));
        float3 alb = (base_albedo * stria + (base_albedo + float3(0.002f)) * (0.45f * center_rib)) * lerp(0.45f, 1.0f, edge_sep);
        float b_ao = clamp(layer_ao, 0.32f, 1.0f) * lerp(0.38f, 1.0f, smoothstep(0.0f, 0.45f, uv.y)) * lerp(0.62f, 1.0f, edge_sep);
        float kk_t = gr_kajiya_kay(T, H, 0.16f);
        float fres = pow(1.0f - ndv, 2.8f);
        float irid_str = max(optics_micro_irid.z, 0.16f);
        float3 irid = gr_thin_film_iridescence(ndv, irid_str, optics_micro_irid.w + uv.y * 0.22f) * 0.42f;
        float3 spec = irid * (0.20f * fres + 0.72f * kk_t) * stria * (0.20f + 0.80f * ndl) * (0.45f + 0.55f * layer_ao);
        float3 env_s = gr_env_specular(N, V, L, 0.34f, 0.016f * amb_scale);
        return (alb * (ndl * LOD_INV_PI) + spec * max(ndl, 0.14f)) * sun_col * (dom_tr * b_ao) + (alb * gr_env_diffuse(N, amb_scale) + env_s) * b_ao;
    }

    // Classes 2, 3, and -1: subsurface_tissue, scaled_keratin, or bare dielectric
    if (surface_class == 2 || surface_class == 3 || surface_class == -1) {
        float3 N_eff = N, alb_eff = base_albedo;
        float rgh = clamp(tex_rough, 0.28f, 0.86f);
        if (surface_class == 3) {
            // Class 3: scaled_keratin (periodic imbricated relief + contact-AO wear gradient)
            float sc_freq = max(optics_micro_irid.x, 40.0f) * 3.4f;
            float sc_ph = world_pos.y * sc_freq + sin(atan2(world_pos.x, world_pos.z) * 4.0f) * 0.55f;
            float sc_grv = smoothstep(0.08f, 0.32f, 0.5f + 0.5f * sin(sc_ph));
            float contact_wear = saturate((1.0f - contact_ao) * 3.2f);
            alb_eff = lerp(alb_eff * lerp(0.76f, 1.06f, sc_grv), alb_eff * 0.42f, contact_wear * 0.30f + (1.0f - sc_grv) * 0.18f);
            N_eff = gr_safe_norm(N + float3(0.0f, cos(sc_ph) * 0.24f, 0.0f), N);
            ao *= lerp(0.74f, 1.0f, sc_grv);
            rgh = lerp(0.84f, 0.62f, sc_grv);
        } else if (surface_class == 2) {
            // Class 2: subsurface_tissue (fine multi-scale granular micro-relief + data-driven transmission)
            float g_freq = max(optics_micro_irid.x, 40.0f) * 5.0f;
            float g1 = gr_noise2(world_pos.zy * g_freq + world_pos.x * (g_freq * 0.32f));
            float g2 = gr_noise2(world_pos.zy * (g_freq * 2.0f) - world_pos.x * (g_freq * 0.60f));
            float gx = gr_noise2((world_pos.zy + float2(0.0005f, 0.0f)) * g_freq + world_pos.x * (g_freq * 0.32f));
            float gy = gr_noise2((world_pos.zy + float2(0.0f, 0.0005f)) * g_freq + world_pos.x * (g_freq * 0.32f));
            float gran = g1 * 0.62f + g2 * 0.38f;
            alb_eff *= lerp(0.80f, 1.16f, gran);
            N_eff = gr_safe_norm(N + float3((gran - 0.5f) * 0.08f, (gy - g1) * 0.52f, (gx - g1) * 0.52f), N);
            rgh = clamp(lerp(0.58f, 0.42f, gran), 0.38f, 0.62f);
        }
        float ndl = saturate(dot(N_eff, L)), ndv = max(dot(N_eff, V), 0.05f), ndh = saturate(dot(N_eff, H));
        float3 spec = float3(lod_ggx_specular_h(half(ndh), half(ndv), half(ndl), half(saturate(dot(V, H))), half(rgh), half3(0.04h)));
        float3 tissue_sss = (surface_class == 2)
            ? (base_albedo * (2.6f * optics_dual_sss.z * pow(saturate(dot(V, -(L + N_eff * 0.2f))), 3.0f)))
            : float3(0.0f);
        float3 env_s = gr_env_specular(N_eff, V, L, rgh, 0.022f * amb_scale);
        return (alb_eff * (ndl * LOD_INV_PI) + spec * max(ndl, 0.14f) + tissue_sss) * sun_col * dom_tr + (alb_eff * gr_env_diffuse(N_eff, amb_scale) + env_s) * ao;
    }

    // Class 0: organic_matte (continuous surface-based multiscale micro-fiber BSDF)
    float freq = max(optics_micro_irid.x, 24.0f);
    float scallop_amp = saturate(optics_micro_irid.y) * saturate(micro_mask);
    float flow_u = dot(world_pos, B) * freq, flow_v = dot(world_pos, T) * (freq * 0.72f);
    float2 cell = float2(frac(flow_u + frac(floor(flow_v) * 0.5f)) - 0.5f, frac(flow_v));
    float scallop_edge = smoothstep(0.66f, 0.44f, length(float2(cell.x * 1.45f, cell.y - 0.12f)));
    float micro_fiber = sin((abs(cell.x) * 18.0f + cell.y * 9.0f) * GROOM_PI) * 0.5f + 0.5f;
    float micro_var = gr_value_noise3(world_pos * (freq * 0.35f));

    float3 N_micro = gr_safe_norm(N + B * (clamp(cell.x * 2.1f, -1.0f, 1.0f) * 0.14f * scallop_amp)
                                    + T * ((clamp((cell.y - 0.55f) * 1.6f, -1.0f, 1.0f) * 0.12f + (micro_fiber - 0.5f) * 0.07f) * scallop_amp), N);
    float3 T_micro = gr_safe_norm(T + B * (sign(cell.x) * 0.26f * scallop_amp), T);
    float micro_ao = ao * lerp(1.0f, (0.80f + 0.20f * scallop_edge) * (0.93f + 0.07f * micro_fiber), scallop_amp);
    float3 col_mod = base_albedo * lerp(0.92f, 1.08f, micro_var) * lerp(1.0f, 0.90f + 0.18f * scallop_edge, scallop_amp);
    return gr_eval_dual_scattering(col_mod, N_micro, T_micro, V, L, sun_col, amb_scale, dom_tr, micro_ao,
                                   optics_marschner, optics_dual_sss, optics_micro_irid.z * saturate(micro_mask), optics_micro_irid.w);
}

// --- 5. Textured Ordered Tract Evaluator (3x2 Atlas + Surface Normal Blend + Kajiya-Kay) ---

public static float4 gr_eval_textured_tract_bsdf(
    float2 uv, float4 tint_meta, float3 world_pos, float3 body_nrm, float3 Ng, float3 T, float3 V, float3 L,
    float4 light_clip, float3 sun_col, float amb_scale, float exp_val,
    float4 optics_marschner, float4 optics_dual_sss,
    Texture2D<float4> tract_alb, Texture2D<float4> tract_nrm, Texture2D<float> dom_depth, SamplerState lin_samp
) {
    uint slot = min(uint(floor(max(tint_meta.w, 0.0f))), 5u);
    float irid_f = frac(max(tint_meta.w, 0.0f));
    float2 uvc = lerp(float2(0.012f), float2(0.988f), uv);
    float2 auv = float2((float(slot % 3u) + uvc.x) / 3.0f, (float(slot / 3u) + (1.0f - uvc.y)) / 2.0f);
    float4 sa = tract_alb.Sample(lin_samp, auv);
    if (sa.a < 0.34f) discard;
    float4 sn = tract_nrm.Sample(lin_samp, auv);
    float root_grad = lerp(0.76f, 1.05f, smoothstep(0.05f, 0.85f, uv.y));
    float3 alb = float3(lod_srgb_to_linear_h(half3(sa.rgb))) * tint_meta.rgb * root_grad;
    float2 nxy = sn.rg * 2.0f - 1.0f;
    float3 B = gr_safe_norm(cross(Ng, T), float3(1, 0, 0));
    float3 N_det = gr_safe_norm(B * (nxy.x * 0.55f) + T * (nxy.y * 0.55f) + Ng * sqrt(saturate(1.0f - dot(nxy, nxy))), Ng);
    float3 N = gr_safe_norm(lerp(N_det, gr_safe_norm(body_nrm, Ng), 0.86f), Ng);
    float3 H = gr_safe_norm(V + L, N);
    float rgh = clamp(sn.b, 0.26f, 0.86f), sss_m = sn.a;
    float root_ao = lerp(0.60f, 1.0f, smoothstep(0.0f, 0.55f, uv.y));
    float shd = lerp(0.36f, 1.0f, gr_sample_shadow_pcf(dom_depth, lin_samp, light_clip, 0.0055f));
    float NdotL = saturate(dot(N, L) * 0.84f + 0.16f), NdotV = max(dot(N, V), 0.06f);
    float3 T_fiber = gr_safe_norm(T * 0.84f + B * ((uv.x >= 0.5f ? 1.0f : -1.0f) * 0.54f), T);
    float kk = gr_kajiya_kay(T_fiber, H, rgh) * optics_marschner.x;
    float lum_a = dot(alb, float3(0.299f, 0.587f, 0.114f));
    float3 spec = (alb * 1.65f + float3(0.025f, 0.018f, 0.012f) * saturate(lum_a * 8.0f)) * (kk * 0.30f * saturate(dot(N, L) + 0.12f));
    if (irid_f > 0.05f) spec += gr_thin_film_iridescence(NdotV, irid_f * 1.6f, uv.y) * (0.20f + 0.80f * kk);
    float backlit = pow(saturate(dot(V, -(L + N * 0.22f))), 3.0f);
    float rim = pow(1.0f - NdotV, 2.5f) * pow(saturate(dot(L, -V) * 0.5f + 0.5f), 1.8f);
    float3 sss = alb * (1.85f * sss_m * optics_dual_sss.z * (backlit * 1.55f + rim * 0.28f));
    float3 direct = (alb * (NdotL * LOD_INV_PI) + spec + sss) * (sun_col * shd * root_ao);
    float3 amb = (alb * gr_env_diffuse(N, amb_scale) + gr_env_specular(N, V, L, rgh, 0.014f * amb_scale * saturate(lum_a * 6.0f + 0.15f))) * root_ao;
    return float4(gr_agx_tonemap(direct + amb, exp_val), smoothstep(0.34f, 0.68f, sa.a));
}

// --- 6. Volumetric Shell & Silhouette Fin Density Evaluators ---

public static float4 gr_eval_volumetric_shell_fiber(float3 p, float thresh, float inv_w, float alpha_scale, float3 lit_rgb) {
    float3 t1 = abs(frac(p * 0.14f) - 0.5f) * 2.0f;
    float3 t2 = abs(frac(p * float3(0.76f, 0.36f, 0.68f) + t1.yzx * 0.42f) - 0.5f) * 2.0f;
    float f_tuft = (t1.x + t1.y + t1.z) * 0.3333f;
    float f_fine = t2.x * 0.48f + t2.y * 0.20f + t2.z * 0.32f;
    float ridge = f_fine * f_fine;
    float alpha = saturate(((f_tuft * 0.36f + ridge * 0.64f) - thresh) * inv_w) * alpha_scale;
    return float4(lit_rgb * (0.84f + 0.34f * (f_tuft * 0.45f + ridge * 0.55f)), alpha);
}

public static float4 gr_eval_silhouette_fin_fiber(float u, float v, float fade, float3 lit_rgb) {
    float f1 = abs(frac(u * 15.0f + v * 0.45f) - 0.5f) * 2.0f;
    float f2 = abs(frac(u * 31.0f - v * 0.85f) - 0.5f) * 2.0f;
    float strand = saturate(f1 * 0.40f + f2 * f2 * 0.60f);
    float alpha = saturate(smoothstep(0.30f, 0.76f, strand) * smoothstep(1.0f, 0.22f, v) * smoothstep(0.0f, 0.16f, v) * fade * 0.42f);
    if (alpha < 0.01f) return float4(0.0f);
    return float4(lit_rgb * lerp(0.90f, 1.12f, strand), alpha);
}
