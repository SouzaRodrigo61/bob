#pragma once
// Aethera Procedural Biological Surface System — Shared Core Contract (Gate G0)
// Cross-API C++23 header-only ABI aligned to 16 bytes for Slang / Metal / D3D12.
// License: MIT (clean-room specification; zero Houdini/UE/Blender/SMPL deps).

#include <cstddef>
#include <cstdint>

namespace aethera::bio {

inline constexpr uint32_t kContractMagic   = 0x4F494241u; // "ABIO" little-endian
inline constexpr uint16_t kContractMajor   = 1;
inline constexpr uint16_t kContractMinor   = 0;
inline constexpr uint32_t kGpuAlignBytes   = 16;

// Contract feature flags
inline constexpr uint32_t kFlagDeterministicSeed = 1u << 0;
inline constexpr uint32_t kFlagRestPoseTbn       = 1u << 1;
inline constexpr uint32_t kFlagSilhouetteEnv     = 1u << 2;
inline constexpr uint32_t kFlagBioformCompatible = 1u << 3;
inline constexpr uint32_t kFlagRigidFlightJoints = 1u << 4;

// Multi-primitive taxonomy: never force all bio-structures into one primitive.
enum class SurfaceStructureKind : uint32_t {
    DermalSkin      = 0,
    ContourFeather  = 1,
    FlightFeather   = 2,
    DownFeather     = 3,
    Filoplume       = 4,
    FurStrand       = 5,
    GuardHair       = 6,
    Whisker         = 7,
    ScalePlate      = 8,
    Scute           = 9,
    EpidermalRidge  = 10,
    BioformHair     = 11,
};

// Anatomical region IDs partitioned across avian, mammalian, and Bioform ranges.
enum class AnatomicalRegionId : uint32_t {
    Unknown             = 0,
    // Shared / head exclusion & core zones (1..63)
    HeadCrown           = 1,
    FaceMask            = 2,
    EyeOrbital          = 3,
    BeakOrMuzzle        = 4,
    NostrilOrEar        = 5,
    Neck                = 6,
    TorsoDorsal         = 7,
    TorsoVentral        = 8,
    Flank               = 9,
    JointCrease         = 10,
    // Avian pterylae / tracts (64..127)
    AvianWingCoverts    = 64,
    AvianWingSecondaries= 65,
    AvianWingPrimaries  = 66,
    AvianTailRectrices  = 67,
    AvianTailCoverts    = 68,
    AvianCombWattle     = 69,
    AvianTarsusScales   = 70,
    AvianBreastPlumage  = 71,
    // Mammalian pelage (128..191)
    MammalUndercoat     = 128,
    MammalGuardCoat     = 129,
    MammalManeRuff      = 130,
    MammalVibrissae     = 131,
    // Reptilian / armored (192..223)
    ScaleDorsalShield   = 192,
    ScaleVentralPlate   = 193,
    // Future Aethera Bioform humanoid compatibility (256..319)
    BioformScalp        = 256,
    BioformBrowLash     = 257,
    BioformFacialHair   = 258,
    BioformVellusSkin   = 259,
};

enum class DistributionMode : uint32_t {
    BlueNoiseSurface = 0,
    PoissonDisk      = 1,
    TractOrdered     = 2,
    GuideAnchored    = 3,
};

enum class LODRepresentation : uint32_t {
    Hero3D           = 0,
    RibbonsCards     = 1,
    FinShell         = 2,
    FarImpostorShader= 3,
};

enum class DeformationBindMode : uint32_t {
    BarycentricRoot  = 0, // Skin-bound root via (tri_id, bary_uv)
    RigidBoneJoint   = 1, // Flight/tail feathers articulated by rigid bone frame
    DualQuatSkin     = 2, // Smooth joint volumes (Bioform / limbs)
    CageWarp         = 3, // Skin + silhouette cage deformation transfer
    HybridRootRigid  = 4, // Root anchored on skin, distal vane blended to bone
};

enum class BlendMode : uint32_t {
    Replace  = 0,
    Max      = 1,
    Multiply = 2,
    Smooth   = 3,
};

struct alignas(16) Vec4f {
    float x;
    float y;
    float z;
    float w;
};
static_assert(sizeof(Vec4f) == 16 && alignof(Vec4f) == 16);

struct alignas(16) Mat4f {
    Vec4f col0;
    Vec4f col1;
    Vec4f col2;
    Vec4f col3;
};
static_assert(sizeof(Mat4f) == 64 && alignof(Mat4f) == 16);

struct alignas(16) BioSurfaceHeader {
    uint32_t magic;              // kContractMagic
    uint16_t version_major;      // kContractMajor
    uint16_t version_minor;      // kContractMinor
    uint32_t global_seed;
    uint32_t species_archetype;  // 0=avian, 1=mammal, 2=reptile, 3=bioform_humanoid
    uint32_t flags;
    uint32_t region_count;
    uint32_t anchor_count;
    uint32_t guide_count;
    uint32_t guide_point_count;
    uint32_t lod_count;
    uint32_t binding_count;
    uint32_t reserved0;
    Vec4f    bounds_min;         // xyz min rest bounds, w envelope pad
};
static_assert(sizeof(BioSurfaceHeader) == 64 && alignof(BioSurfaceHeader) == 16);

struct alignas(16) RegionMaskParams {
    AnatomicalRegionId   region_id;
    uint32_t             priority;         // higher wins overlap resolution
    BlendMode            blend_mode;
    SurfaceStructureKind structure_kind;
    float                inner_feather;    // normalized transition inner edge
    float                outer_feather;    // normalized transition outer edge
    float                coverage_weight;  // [0..1] continuous mask weight
    uint32_t             exclusion_flags;  // bitmask: eye=1, beak=2, joint=4, orifice=8
};
static_assert(sizeof(RegionMaskParams) == 32 && alignof(RegionMaskParams) == 16);

struct alignas(16) SurfaceAnchor {
    uint64_t root_id;        // deterministic SplitMix64 ID from seed+region+tri+idx
    uint32_t tri_id;         // base rest-pose mesh triangle index
    uint32_t region_id;      // AnatomicalRegionId
    float    bary_u;         // barycentric coordinate u (w = 1 - u - v)
    float    bary_v;         // barycentric coordinate v
    uint32_t seed;           // local per-anchor deterministic seed
    uint32_t tract_index;    // tract/row ordering for TractOrdered placement
    Vec4f    rest_tangent;   // xyz rest-pose T, w handedness sign (+1/-1)
    Vec4f    rest_bitangent; // xyz rest-pose B, w local curvature estimate
    Vec4f    rest_normal;    // xyz rest-pose N, w rest elevation offset
};
static_assert(sizeof(SurfaceAnchor) == 80 && alignof(SurfaceAnchor) == 16);

struct alignas(16) DirectionFieldSample {
    Vec4f tangent_flow;      // xyz tangent-space flow dir, w flow strength [0..1]
    float lift_pitch;        // elevation angle (radians) from surface tangent
    float roll_twist;        // vane/ribbon roll around local axis (radians)
    float clump_strength;    // [0..1] attraction toward nearest guide/clump center
    float clump_radius;      // world-space clump falloff radius (meters)
    float anisotropy;        // [0..1] directional coherence
    float flow_divergence;   // signed curl/parting factor
    float noise_amp;         // procedural micro-variation amplitude
    float noise_freq;        // spatial frequency (1/meters)
};
static_assert(sizeof(DirectionFieldSample) == 48 && alignof(DirectionFieldSample) == 16);

struct alignas(16) DensityLengthSample {
    float density;           // instances per square meter
    float length_scale;      // multiplier on base structure length
    float width_scale;       // multiplier on base vane/card width
    float thickness_scale;   // multiplier on rachis/shaft/strand radius
    float eye_mask;          // [0..1] 0=excluded around orbital margin
    float beak_mask;         // [0..1] 0=excluded around beak/muzzle/lips
    float joint_mask;        // [0..1] attenuation across high-flex creases
    float skin_exposure;     // [0..1] intentional bare skin visibility
};
static_assert(sizeof(DensityLengthSample) == 32 && alignof(DensityLengthSample) == 16);

struct alignas(16) GroomGuidePoint {
    Vec4f pos_curve_u;       // xyz rest-pose position, w normalized curve_u [0..1]
    Vec4f tangent_width;     // xyz curve tangent, w interpolated envelope width
};
static_assert(sizeof(GroomGuidePoint) == 32 && alignof(GroomGuidePoint) == 16);

struct alignas(16) GroomGuideControl {
    uint32_t guide_id;
    uint32_t parent_region;       // AnatomicalRegionId
    uint32_t point_offset;        // start index into GroomGuidePoint buffer
    uint32_t point_count;         // number of spline control points
    uint32_t root_anchor_index;   // index into SurfaceAnchor buffer
    float    interpolation_weight;// influence weight for child generation
    float    stiffness;           // guide bending stiffness [0..1]
    float    damping;             // simulation damping [0..1]
    Vec4f    rest_orient_quat;    // xyzw quaternion (barborient / twist basis)
};
static_assert(sizeof(GroomGuideControl) == 48 && alignof(GroomGuideControl) == 16);

struct alignas(16) SilhouetteEnvelopeSample {
    float    outer_offset;         // target outer volume offset from bare skin (m)
    float    inner_offset;         // min clearance / undercoat base offset (m)
    float    loft_bias;            // [0..1] resting fluff vs compressed profile
    float    compressibility;      // [0..1] response to wind/contact/pose fold
    float    target_volume_weight; // [0..1] strength of silhouette enforcement
    float    anatomy_clearance;    // hard min distance from underlying skin/bone (m)
    uint32_t region_id;            // AnatomicalRegionId
    uint32_t flags;                // bit 0 = silhouette-critical edge
};
static_assert(sizeof(SilhouetteEnvelopeSample) == 32 && alignof(SilhouetteEnvelopeSample) == 16);

struct alignas(16) LODPolicyDescriptor {
    LODRepresentation representation;
    uint32_t          lod_index;
    uint32_t          max_instances;
    uint32_t          budget_triangles;
    float             screen_size_enter;     // projected screen fraction [0..1]
    float             screen_size_exit;      // hysteresis exit fraction [0..1]
    float             silhouette_error_tol;  // max allowed Hausdorff/normal delta
    float             coverage_compensation; // alpha/width scale to prevent thinning
    uint32_t          shadow_proxy_mode;     // 0=none, 1=voxel/shell, 2=cards, 3=hero
    uint32_t          impostor_views;        // octahedral/ring view count for far LOD
    uint32_t          card_layers;           // layered ribbon/shell count
    uint32_t          reserved;
};
static_assert(sizeof(LODPolicyDescriptor) == 48 && alignof(LODPolicyDescriptor) == 16);

struct alignas(16) DeformationBinding {
    DeformationBindMode bind_mode;
    uint32_t            bone_index;
    uint32_t            secondary_bone_index;
    float               bone_weight;     // primary rigid/joint influence [0..1]
    uint32_t            anchor_index;    // index into SurfaceAnchor buffer
    uint32_t            guide_index;     // index into GroomGuideControl (or UINT32_MAX)
    float               loft_weight;     // per-element fluffing/loft scalar [0..1]
    float               flutter_weight;  // procedural wind/twitch weight [0..1]
    Vec4f               local_offset;    // xyz bone-local pivot offset, w rest roll
};
static_assert(sizeof(DeformationBinding) == 48 && alignof(DeformationBinding) == 16);

// Deterministic SplitMix64 mixer (public domain / CC0-1.0 compatible).
constexpr uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

constexpr uint64_t derive_root_id(
    uint32_t seed,
    uint32_t region_id,
    uint32_t tri_id,
    uint32_t local_idx
) noexcept {
    const uint64_t lo = static_cast<uint64_t>(seed) | (static_cast<uint64_t>(region_id) << 32);
    const uint64_t hi = static_cast<uint64_t>(tri_id) | (static_cast<uint64_t>(local_idx) << 32);
    return splitmix64(lo ^ splitmix64(hi));
}

static_assert(sizeof(BioSurfaceHeader) % kGpuAlignBytes == 0);
static_assert(sizeof(RegionMaskParams) % kGpuAlignBytes == 0);
static_assert(sizeof(SurfaceAnchor) % kGpuAlignBytes == 0);
static_assert(sizeof(DirectionFieldSample) % kGpuAlignBytes == 0);
static_assert(sizeof(DensityLengthSample) % kGpuAlignBytes == 0);
static_assert(sizeof(GroomGuidePoint) % kGpuAlignBytes == 0);
static_assert(sizeof(GroomGuideControl) % kGpuAlignBytes == 0);
static_assert(sizeof(SilhouetteEnvelopeSample) % kGpuAlignBytes == 0);
static_assert(sizeof(LODPolicyDescriptor) % kGpuAlignBytes == 0);
static_assert(sizeof(DeformationBinding) % kGpuAlignBytes == 0);

} // namespace aethera::bio
