// AETHERA — Procedural Biological Surface System
// Worker B: Procedural Feather System — Shared C++23 / Slang Data Contracts
// License: MIT (zero external runtime dependencies: no Houdini/UE/Blender)
//
// Alignment notes:
// - All GPU-facing structs are laid out for 16-byte cbuffer/SSBO compatibility
//   across Metal (Apple Silicon M4 Pro) and D3D12 / HLSL / Slang.
// - Coordinate convention matches Bob's avian baseline:
//   Z-up, Y-posterior (tail +Y, head/beak -Y), X-lateral (+X right, -X left).
// - Local feather frame:
//   +Y = calamus -> tip (along rachis chord)
//   +X = right vane lateral axis (leading edge for flight feathers when mirrored)
//   +Z = dorsal/outward normal of vane plane

#ifndef AETHERA_FEATHER_TYPES_H
#define AETHERA_FEATHER_TYPES_H

#if defined(__SLANG__) || defined(__HLSL__)
    typedef uint  aeth_u32;
    typedef int   aeth_i32;
    typedef float aeth_f32;
    typedef float2 aeth_f32x2;
    typedef float3 aeth_f32x3;
    typedef float4 aeth_f32x4;
#else
    #include <cstdint>
    #include <array>
    namespace aethera {
    using aeth_u32   = std::uint32_t;
    using aeth_i32   = std::int32_t;
    using aeth_f32   = float;
    struct aeth_f32x2 { float x, y; };
    struct aeth_f32x3 { float x, y, z; };
    struct aeth_f32x4 { float x, y, z, w; };
#endif

// 8 canonical parametric feather archetypes for the Aethera G0/G1 Rooster PoC.
#if defined(__SLANG__) || defined(__HLSL__)
static const aeth_u32 FEATHER_ARCHETYPE_CONTOUR    = 0u;
static const aeth_u32 FEATHER_ARCHETYPE_COVERTS    = 1u;
static const aeth_u32 FEATHER_ARCHETYPE_FLIGHT     = 2u;
static const aeth_u32 FEATHER_ARCHETYPE_TAIL       = 3u;
static const aeth_u32 FEATHER_ARCHETYPE_HACKLES    = 4u;
static const aeth_u32 FEATHER_ARCHETYPE_SADDLE     = 5u;
static const aeth_u32 FEATHER_ARCHETYPE_SEMIPLUMES = 6u;
static const aeth_u32 FEATHER_ARCHETYPE_DOWN       = 7u;
static const aeth_u32 FEATHER_ARCHETYPE_COUNT      = 8u;

static const aeth_u32 FEATHER_REP_TEMPLATE_INSTANCED = 0u;
static const aeth_u32 FEATHER_REP_CURVED_RIBBON      = 1u;
static const aeth_u32 FEATHER_REP_GENERATED_MESH     = 2u;
static const aeth_u32 FEATHER_REP_HIGHRES_CURVES     = 3u;
#else
enum class FeatherArchetypeId : aeth_u32 {
    Contour    = 0u, // Breast, back, flank body contour feathers
    Coverts    = 1u, // Lesser, median, greater wing & tail coverts
    Flight     = 2u, // Primary and secondary remiges (strong leading-edge asymmetry)
    Tail       = 3u, // Rectrices + elongated arched rooster sickles
    Hackles    = 4u, // Long lanceolate neck/cape feathers on rooster
    Saddle     = 5u, // Long lateral draping saddle/lower-back plumes on rooster
    Semiplumes = 6u, // Transitional fluffy insulating layer beneath contour
    Down       = 7u, // Plumulaceous down with negligible/absent rigid rachis
    Count      = 8u
};

enum class FeatherRepresentation : aeth_u32 {
    TemplateInstanced = 0u, // Condensed parametric card/shell instance
    CurvedRibbon      = 1u, // Multi-segment longitudinal/transversal curved strip
    GeneratedMesh     = 2u, // Explicit lofted vane + rachis triangle mesh
    HighResCurves     = 3u  // Uncondensed explicit barb curves (hero/macro)
};
#endif

// 3D Rachis (shaft) & calamus (hollow quill) parameterization (32 bytes).
struct RachisProfile {
    aeth_f32 length_m;              // Total calamus + rachis arc length in meters
    aeth_f32 calamus_fraction;      // [0..1] barbless basal fraction anchored in follicle
    aeth_f32 base_radius_m;         // Shaft radius at superior umbilicus
    aeth_f32 tip_radius_m;          // Shaft radius at apex (0.0 for down)

    aeth_f32 longitudinal_arch_rad; // Dorsoventral droop (+ = curves toward body/-Z)
    aeth_f32 lateral_sweep_rad;     // In-plane sweep (+ = curves toward +X trailing edge)
    aeth_f32 stiffness;             // [0..1] structural rigidity (0.0 = down, 1.0 = primary flight)
    aeth_f32 twist_rad;             // Helical torsion from base to tip
};

// One side (left or right) of a feather vane (48 bytes).
// Width envelope w(t) for normalized rachis parameter t in [0, 1] is evaluated as:
//   w(t) = max_width_m * pow(sin(pi * u), width_power) * (1 - tip_taper * pow(u, tip_power))
// multiplied by optional notch attenuation around [notch_start, notch_end].
struct VaneSideParams {
    aeth_f32 max_width_m;       // Peak lateral extent from rachis centerline
    aeth_f32 width_power;       // Envelope fullness exponent (<1 broader, >1 lanceolate)
    aeth_f32 tip_taper;         // [0..1] narrowing near apex
    aeth_f32 tip_power;         // Exponent controlling pointiness of tip

    aeth_f32 barb_angle_base_rad; // Angle relative to rachis near base (radians)
    aeth_f32 barb_angle_tip_rad;  // Angle relative to rachis near tip (radians)
    aeth_f32 barb_density_per_cm; // Virtual or explicit barb count per cm of rachis
    aeth_f32 barb_droop_rad;      // Transversal cupping / downward arch along barb

    aeth_f32 notch_start_t;     // [0..1] normalized t where emargination/notch begins
    aeth_f32 notch_end_t;       // [0..1] normalized t where notch ends (0 = disabled)
    aeth_f32 notch_depth;       // [0..1] fractional width reduction across notch
    aeth_f32 barbule_zip;       // [0..1] hooklet interlocking (1 = tight vane, 0 = fluffy/unhooked)
};

// Basal plumulaceous (fluffy/afterfeather) zone parameters (16 bytes).
struct PlumulaceousParams {
    aeth_f32 fraction;          // [0..1] fraction of rachis length with loose plumulaceous barbs
    aeth_f32 loft_thickness_m;  // Out-of-plane fluff volume radius
    aeth_f32 curl_amplitude;    // Stochastic curl/waviness of free barbs
    aeth_f32 air_trap_density;  // [0..1] optical softness/translucency scatter weight
};

// Complete parametric template for one of the 8 archetypes (160 bytes, 16-byte aligned).
struct FeatherTemplate {
    aeth_u32 archetype_id;       // FeatherArchetypeId
    aeth_u32 default_rep;        // FeatherRepresentation for mid-range view
    aeth_f32 coverage_target;    // Target areal overlap factor (>=1.0 shingles without skin gaps)
    aeth_f32 transversal_cup_rad;// Cross-section V/U cupping across both vanes (radians)

    RachisProfile      rachis;      // 32 B
    VaneSideParams     vane_left;   // 48 B (-X side; leading edge on right wing)
    VaneSideParams     vane_right;  // 48 B (+X side; trailing edge on right wing)
    PlumulaceousParams plumulaceous;// 16 B
};

// Per-feather GPU instance record produced by the deterministic pterylography solver (80 bytes).
struct FeatherInstance {
    aeth_f32x3 follicle_pos;     // Root attachment point on skin surface (object space, m)
    aeth_f32   length_scale;     // Per-instance arc-length multiplier

    aeth_f32x3 surface_normal;   // Outward skin normal at follicle (unit)
    aeth_f32   lift_angle_rad;   // Emergence pitch above local skin tangent plane

    aeth_f32x3 flow_tangent;     // Growth direction tangent along tract (unit)
    aeth_f32   width_scale;      // Per-instance width multiplier

    aeth_u32   template_id;      // Index into FeatherTemplate[8]
    aeth_u32   tract_id;         // Pteryla tract identifier
    aeth_u32   layer_index;      // Deterministic stacking tier (0 = skin/down .. 5 = outer sickles)
    aeth_u32   shingle_order;    // Monotonic front-to-back / distal-to-proximal sort key

    aeth_f32   clearance_offset; // Anti-intersection normal lift offset computed by solver (m)
    aeth_f32   azimuth_jitter;   // Deterministic seeded yaw variation (radians)
    aeth_f32   arch_jitter;      // Deterministic seeded curvature variation (radians)
    aeth_u32   seed;             // Deterministic per-feather PRNG seed
};

// Pterylographic tract configuration driving deterministic placement & shingling (48 bytes).
struct PterylaTract {
    aeth_u32 tract_id;
    aeth_u32 template_id;
    aeth_u32 layer_priority;     // Higher layers overlap lower layers unambiguously
    aeth_u32 feather_budget;     // Target instance count for this tract on adult rooster

    aeth_f32x3 dominant_flow;    // Reference flow direction in Bob's Z-up / Y-posterior frame
    aeth_f32   base_lift_rad;    // Default emergence angle (lift) above skin surface

    aeth_f32   overlap_ratio_u;  // Longitudinal shingling overlap along flow (e.g. 0.55)
    aeth_f32   overlap_ratio_v;  // Lateral brick-stagger overlap (e.g. 0.45)
    aeth_f32   min_clearance_m;  // Minimum normal separation from underlying layer/skin
    aeth_f32   max_tilt_jitter_rad; // Max stochastic lift variation without causing clipping
};

// View-dependent LOD thresholds for hybrid feather representation (32 bytes).
struct FeatherLODConfig {
    aeth_f32 highres_curve_max_dist_m;  // Hero macro close-up (explicit barbs / uncondensed)
    aeth_f32 generated_mesh_max_dist_m; // Mid-close (lofted vane + rachis mesh)
    aeth_f32 curved_ribbon_max_dist_m;  // Standard view (curved multi-segment ribbon)
    aeth_f32 instanced_max_dist_m;      // Far view (condensed template instance / impostor)

    aeth_u32 ribbon_segments_u;         // Longitudinal subdivisions along rachis
    aeth_u32 ribbon_segments_v;         // Lateral subdivisions across vane
    aeth_f32 alpha_cutout_threshold;    // Coverage-preserving alpha threshold
    aeth_f32 normal_transfer_weight;    // Blend toward macro body shell normal [0..1]
};

#if !defined(__SLANG__) && !defined(__HLSL__)
static_assert(sizeof(RachisProfile)      == 32,  "RachisProfile must be 32 bytes");
static_assert(sizeof(VaneSideParams)     == 48,  "VaneSideParams must be 48 bytes");
static_assert(sizeof(PlumulaceousParams) == 16,  "PlumulaceousParams must be 16 bytes");
static_assert(sizeof(FeatherTemplate)    == 160, "FeatherTemplate must be 160 bytes");
static_assert(sizeof(FeatherInstance)    == 80,  "FeatherInstance must be 80 bytes");
static_assert(sizeof(PterylaTract)       == 48,  "PterylaTract must be 48 bytes");
static_assert(sizeof(FeatherLODConfig)   == 32,  "FeatherLODConfig must be 32 bytes");
} // namespace aethera
#endif

#endif // AETHERA_FEATHER_TYPES_H
