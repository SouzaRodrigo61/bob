// Bob Procedural Biome Generation — Onda 5B: Geological Rock Family Scatter Rules (GPU Compute)
// Scatters ROCK_STRATIFIED (8), ROCK_BASALT_COL (9), ROCK_RIVER_COBBLE (10), ROCK_TALUS_SLAB (11)
// strictly driven by GeologyField physical masks (slope, talus, flow, strata_phase) & BiomeRecipe.
// Targets: Metal MSL (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows). MIT/Apache-2.0.

module biome_geo_scatter;

import biome_field;
import biome_recipe;
import geology_field;

public struct GeoPlacement {
    public bool  valid;
    public float scale_m;
    public float yaw;
    public float embed_m;
    public float align_w;
    public float footprint_r;
};

// Computes flow direction yaw along river channel / downhill gradient for ROCK_RIVER_COBBLE
public float geo_eval_flow_yaw(float2 world_xz, float3 surf_normal, BiomeRecipe rec, float rnd_jit) {
    // Primary river channel flows roughly along -Z (following shoreline sin curve), blended with local slope tangent
    float shore_dz = 0.72f * 0.22f * cos(world_xz.y * 0.22f + 0.35f);
    float2 chan_dir = normalize(float2(shore_dz, -1.0f));
    float2 down_xz = float2(-surf_normal.x, -surf_normal.z);
    float dl = length(down_xz);
    float2 flow_dir = (dl > 0.06f) ? normalize(lerp(chan_dir, down_xz / dl, 0.35f)) : chan_dir;
    return atan2(flow_dir.y, flow_dir.x) + (rnd_jit - 0.5f) * 1.05f;
}

// Evaluates physical placement rules for the 4 new Onda 5B geological rock families (arch 8..11).
public GeoPlacement eval_geo_rock_placement(
    uint arch, float2 world_xz, float pos_y, float3 surf_normal,
    GeoMaskSample geo, float2 r2, float base_scale, BiomeRecipe rec
) {
    GeoPlacement o = { false, 1.0f, 0.0f, 0.05f, 0.5f, 0.25f };
    float slope = max(geo.slope, saturate(1.0f - surf_normal.y));

    if (arch == 8u) {
        // ROCK_STRATIFIED: steep sedimentary cliff walls (slope > 52 deg ~ 1-N.y > 0.38, plus upper apron buttresses > 0.22)
        if (slope < 0.22f) return o;
        float sc = lerp(0.85f, 1.75f, r2.x) * base_scale * lerp(0.85f, 1.35f, smoothstep(0.22f, 0.55f, slope));
        o.valid       = true;
        o.scale_m     = sc;
        o.yaw         = atan2(surf_normal.z, surf_normal.x) + (r2.y - 0.5f) * 0.55f;
        o.embed_m     = 0.24f * sc; // deep anchor into cliff wall
        o.align_w     = 0.14f;      // horizontal sedimentary beds stay nearly level!
        o.footprint_r = 0.45f * sc;
        return o;
    }

    if (arch == 9u) {
        // ROCK_BASALT_COL: columnar hexagonal basalt colonnades across the full right volcanic cliff escarpment
        if (slope < 0.23f || surf_normal.x > -0.04f || world_xz.x < -0.8f || world_xz.y < -22.0f) return o;
        float sc = lerp(0.72f, 1.52f, r2.x) * base_scale * lerp(0.82f, 1.28f, smoothstep(0.23f, 0.52f, slope));
        o.valid       = true;
        o.scale_m     = sc;
        o.yaw         = r2.y * 6.2831853f;
        o.embed_m     = 0.28f * sc; // deeply rooted vertical columns
        o.align_w     = 0.085f;     // subtle organic geological dip breaks vertical-axis FFT while keeping columns crisp!
        o.footprint_r = 0.42f * sc;
        return o;
    }

    if (arch == 10u) {
        // ROCK_RIVER_COBBLE: dense belt along river waterline & shallow submerged bed, aligned to flow vector!
        float water_y = rec.water_env_cfg.x;
        float h_rel   = pos_y - water_y;
        if (rec.water_env_cfg.w > 0.5f) {
            if (h_rel < -0.26f || h_rel > 0.44f) return o;
        } else {
            if (geo.flow < 0.22f) return o;
        }
        // Slightly larger cobbles near waterline, smaller gravel-sized cobbles higher on bank
        float bank_fade = saturate(1.0f - max(h_rel, 0.0f) / 0.44f);
        float sc = lerp(0.62f, 1.48f, r2.x) * base_scale * lerp(0.72f, 1.18f, bank_fade);
        o.valid       = true;
        o.scale_m     = sc;
        o.yaw         = geo_eval_flow_yaw(world_xz, surf_normal, rec, r2.y);
        o.embed_m     = 0.018f * sc;
        o.align_w     = 0.86f;
        o.footprint_r = 0.14f * sc;
        return o;
    }

    // arch == 11u: ROCK_TALUS_SLAB — STRICTLY where talus > 0.30 & surf_normal.y >= 0.74 (0 on hilltops, 0 on steep walls!)
    if (geo.talus < 0.30f || slope > 0.30f || surf_normal.y < 0.74f) return o;
    float talus_t = saturate((geo.talus - 0.30f) / 0.65f);
    float prox_cliff = saturate(slope * 2.5f + talus_t * 0.78f);
    float target_diam = lerp(0.10f, 0.56f, pow(prox_cliff, 1.02f) * lerp(0.68f, 1.32f, r2.x));
    float sc = (target_diam / 0.44f) * base_scale;
    o.valid       = true;
    o.scale_m     = sc;
    o.yaw         = r2.y * 6.2831853f;
    o.embed_m     = 0.30f * (0.14f * sc); // embedded 30% into scree while keeping angular facets exposed!
    o.align_w     = 0.88f;
    o.footprint_r = 0.18f * sc;
    return o;
}
