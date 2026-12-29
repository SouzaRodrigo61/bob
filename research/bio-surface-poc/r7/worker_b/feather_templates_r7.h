// AETHERA BIO-SURFACE R7 — Worker B: Feather Template Reconstruction (Gate G2)
// Shared C++23 / Slang feather template contracts + 3D curved rachis/vane mesh builder.
// 8 biological feather families with asymmetric vanes, 3D rachis curvature & transversal trough.
// License: MIT — Zero external runtime dependencies.

#ifndef AETHERA_FEATHER_TEMPLATES_R7_H
#define AETHERA_FEATHER_TEMPLATES_R7_H

#if defined(__SLANG__) || defined(__HLSL__)
    typedef uint   r7_u32;
    typedef float  r7_f32;
    typedef float2 r7_f32x2;
    typedef float3 r7_f32x3;
    typedef float4 r7_f32x4;

    static const r7_u32 FEATHER_R7_CONTOUR_BREAST = 0u;
    static const r7_u32 FEATHER_R7_NECK_HACKLE    = 1u;
    static const r7_u32 FEATHER_R7_SADDLE_HACKLE  = 2u;
    static const r7_u32 FEATHER_R7_WING_COVERT    = 3u;
    static const r7_u32 FEATHER_R7_PRIMARY_FLIGHT = 4u;
    static const r7_u32 FEATHER_R7_TAIL_SICKLE    = 5u;
    static const r7_u32 FEATHER_R7_TAIL_RECTRIX   = 6u;
    static const r7_u32 FEATHER_R7_SEMIPLUME_DOWN = 7u;
    static const r7_u32 FEATHER_R7_COUNT          = 8u;
#else
    #include <algorithm>
    #include <array>
    #include <cmath>
    #include <cstdint>
    #include <vector>

    namespace aethera_r7 {

    using r7_u32 = std::uint32_t;
    using r7_f32 = float;

    enum class FeatherFamilyR7 : r7_u32 {
        ContourBreast = 0u,
        NeckHackle    = 1u,
        SaddleHackle  = 2u,
        WingCovert    = 3u,
        PrimaryFlight = 4u,
        TailSickle    = 5u,
        TailRectrix   = 6u,
        SemiplumeDown = 7u,
        Count         = 8u
    };

    inline constexpr const char* kFeatherFamilyNamesR7[8] = {
        "contour_breast",
        "neck_hackle",
        "saddle_hackle",
        "wing_covert",
        "primary_flight",
        "tail_sickle",
        "tail_rectrix",
        "semiplume_down"
    };

    inline constexpr float kPi = 3.14159265358979323846f;

    struct Vec3 {
        float x = 0.0f, y = 0.0f, z = 0.0f;
        constexpr Vec3() = default;
        constexpr Vec3(float v) : x(v), y(v), z(v) {}
        constexpr Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
        constexpr Vec3 operator+(Vec3 b) const { return {x + b.x, y + b.y, z + b.z}; }
        constexpr Vec3 operator-(Vec3 b) const { return {x - b.x, y - b.y, z - b.z}; }
        constexpr Vec3 operator-() const { return {-x, -y, -z}; }
        constexpr Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
        Vec3& operator+=(Vec3 b) { x += b.x; y += b.y; z += b.z; return *this; }
    };

    struct alignas(16) Vec4 {
        float x = 0.0f, y = 0.0f, z = 0.0f, w = 0.0f;
        constexpr Vec4() = default;
        constexpr Vec4(float x_, float y_, float z_, float w_) : x(x_), y(y_), z(z_), w(w_) {}
        constexpr Vec4(Vec3 v, float w_) : x(v.x), y(v.y), z(v.z), w(w_) {}
        constexpr Vec3 xyz() const { return {x, y, z}; }
    };

    inline float dot3(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
    inline Vec3 cross3(Vec3 a, Vec3 b) {
        return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
    }
    inline Vec3 normalize3(Vec3 v, Vec3 fallback = {0.0f, 0.0f, 1.0f}) {
        float l2 = dot3(v, v);
        return (l2 > 1e-12f) ? (v * (1.0f / std::sqrt(l2))) : fallback;
    }
    inline float clampf(float v, float lo, float hi) { return std::max(lo, std::min(hi, v)); }
    inline float lerpf(float a, float b, float t) { return a + (b - a) * t; }
    inline float smoothstepf(float e0, float e1, float x) {
        float t = clampf((x - e0) / std::max(e1 - e0, 1e-6f), 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    }

    // 3D Rachis & Calamus parameterization
    struct RachisProfileR7 {
        r7_f32 length_m;               // Total calamus + rachis arc length (m)
        r7_f32 calamus_fraction;       // [0..1] barbless quill base
        r7_f32 base_radius_m;          // Calamus radius at base
        r7_f32 tip_radius_m;           // Rachis radius at tip
        r7_f32 longitudinal_arch_rad;  // Natural dorsal-ventral bow (+ curves toward -Z)
        r7_f32 lateral_sweep_rad;      // Natural in-plane sweep (+ curves toward +X)
        r7_f32 s_curve_rad;            // Subtle proximal-to-distal S-inflection
        r7_f32 twist_rad;              // Helical torsion along shaft
    };

    // Asymmetric vane side parameterization
    struct VaneSideR7 {
        r7_f32 max_width_m;            // Peak lateral extent from rachis
        r7_f32 peak_pos_u;             // Normalized position along vane where max width occurs
        r7_f32 fullness_pow;           // Envelope exponent (<0.8 broad/rounded, >1.1 lanceolate)
        r7_f32 tip_taper;              // [0..1] apex narrowing
        r7_f32 tip_pow;                // Tip sharpness exponent
        r7_f32 barb_angle_base_rad;    // Barb emergence angle near base
        r7_f32 barb_angle_tip_rad;     // Barb emergence angle near tip
        r7_f32 barb_droop_rad;         // Transversal downward arch along barb
        r7_f32 notch_start_t;          // Emargination start (0 = disabled)
        r7_f32 notch_end_t;            // Emargination end
        r7_f32 notch_depth;            // Fractional width reduction across emargination
        r7_f32 barbule_zip;            // [0..1] hooklet interlocking strength
    };

    struct PlumulaceousR7 {
        r7_f32 fraction;               // Basal plumulaceous zone extent
        r7_f32 loft_thickness_m;       // Out-of-plane downy loft
        r7_f32 curl_amplitude;         // Free-barb curliness
        r7_f32 translucency_boost;     // Optical air-trap scatter
    };

    struct FeatherTemplateR7 {
        r7_u32 family_id;
        r7_f32 transversal_cup_rad;    // U/V trough cupping across vane
        r7_f32 iridescence_strength;   // Physically bounded thin-film iridescence weight
        r7_f32 film_thickness_nm;      // Dominant melanin-keratin film thickness (nm)
        RachisProfileR7 rachis;
        VaneSideR7 vane_left;          // -X side (outer/leading edge on flight & coverts)
        VaneSideR7 vane_right;         // +X side (inner/trailing edge)
        PlumulaceousR7 plumulaceous;
    };

    struct alignas(16) FeatherVertexR7 {
        Vec4 pos_u;        // xyz local 3D pos, w = lateral u in [-1..1]
        Vec4 normal_v;     // xyz local 3D normal, w = longitudinal v in [0..1]
        Vec4 tangent_tid;  // xyz local rachis tangent, w = family_id
        Vec4 bitan_rachis; // xyz local vane right axis, w = geometric rachis ridge weight
        Vec4 meta;         // x = barbAngleRad, y = barbZip, z = iridescenceStrength, w = filmThicknessNm
    };

    struct TemplateSliceR7 {
        r7_u32 vertexOffset = 0;
        r7_u32 indexOffset  = 0;
        r7_u32 indexCount   = 0;
        Vec3   bboxMin{ 1e9f };
        Vec3   bboxMax{-1e9f };
    };

    struct FeatherTemplateLibraryR7 {
        std::array<FeatherTemplateR7, 8> templates;
        std::array<TemplateSliceR7, 8>   slices;
        std::vector<FeatherVertexR7>     vertices;
        std::vector<r7_u32>              indices;
    };

    inline std::array<FeatherTemplateR7, 8> makeFeatherTemplatesR7() {
        std::array<FeatherTemplateR7, 8> t{};

        // 0: contour_breast — broad rounded teardrop, slight natural asymmetry, deep plumulaceous base,
        //    subtle blue-green sheen on charcoal body + copper lacing
        t[0] = FeatherTemplateR7{
            0u, 0.24f, 0.28f, 495.0f,
            {0.072f, 0.10f, 0.00085f, 0.00010f, 0.26f, 0.04f, -0.05f, 0.03f},
            {0.0235f, 0.60f, 0.56f, 0.14f, 2.2f, 0.92f, 0.34f, 0.18f, 0.0f, 0.0f, 0.0f, 0.88f},
            {0.0265f, 0.56f, 0.52f, 0.16f, 2.0f, 0.98f, 0.38f, 0.20f, 0.0f, 0.0f, 0.0f, 0.86f},
            {0.34f, 0.0024f, 0.36f, 0.72f}
        };

        // 1: neck_hackle — long lanceolate pointed rooster hackle, silky separated distal barbs,
        //    slate-gray root -> copper-orange mid -> translucent golden tip
        t[1] = FeatherTemplateR7{
            1u, 0.16f, 0.06f, 540.0f,
            {0.108f, 0.09f, 0.00072f, 0.00007f, 0.32f, 0.06f, 0.08f, 0.04f},
            {0.0145f, 0.38f, 0.74f, 0.76f, 1.55f, 0.82f, 0.22f, 0.14f, 0.0f, 0.0f, 0.0f, 0.72f},
            {0.0158f, 0.36f, 0.72f, 0.74f, 1.55f, 0.86f, 0.24f, 0.15f, 0.0f, 0.0f, 0.0f, 0.70f},
            {0.26f, 0.0022f, 0.32f, 0.68f}
        };

        // 2: saddle_hackle — extra-long slender draping lower-back plume, graceful downward arch,
        //    lacy golden-amber translucent fringe along margins
        t[2] = FeatherTemplateR7{
            2u, 0.18f, 0.08f, 550.0f,
            {0.132f, 0.08f, 0.00068f, 0.00006f, 0.56f, 0.09f, 0.10f, 0.05f},
            {0.0138f, 0.34f, 0.78f, 0.80f, 1.45f, 0.80f, 0.20f, 0.16f, 0.0f, 0.0f, 0.0f, 0.66f},
            {0.0152f, 0.32f, 0.76f, 0.78f, 1.45f, 0.84f, 0.22f, 0.17f, 0.0f, 0.0f, 0.0f, 0.64f},
            {0.28f, 0.0024f, 0.34f, 0.74f}
        };

        // 3: wing_covert — clearly asymmetric overlapping wing covert (narrower stiff outer vane,
        //    broader curved inner vane), deep mahogany base -> rich reddish-chestnut
        t[3] = FeatherTemplateR7{
            3u, 0.22f, 0.10f, 520.0f,
            {0.082f, 0.12f, 0.00105f, 0.00014f, 0.28f, 0.12f, -0.04f, 0.05f},
            {0.0140f, 0.54f, 0.62f, 0.24f, 2.0f, 0.74f, 0.30f, 0.14f, 0.0f, 0.0f, 0.0f, 0.94f},
            {0.0225f, 0.50f, 0.56f, 0.28f, 1.9f, 0.88f, 0.36f, 0.18f, 0.0f, 0.0f, 0.0f, 0.92f},
            {0.22f, 0.0018f, 0.24f, 0.52f}
        };

        // 4: primary_flight — dramatic aerodynamic asymmetry (narrow rigid leading vane ~1:2.6 ratio
        //    with distal emargination notch, broad sweeping trailing vane, robust curved calamus/rachis)
        t[4] = FeatherTemplateR7{
            4u, 0.15f, 0.05f, 500.0f,
            {0.185f, 0.18f, 0.00210f, 0.00024f, 0.24f, 0.20f, -0.06f, 0.09f},
            {0.0105f, 0.44f, 0.52f, 0.48f, 2.4f, 0.58f, 0.22f, 0.10f, 0.60f, 0.95f, 0.34f, 0.97f},
            {0.0275f, 0.48f, 0.50f, 0.42f, 2.1f, 0.76f, 0.30f, 0.14f, 0.72f, 0.96f, 0.12f, 0.95f},
            {0.12f, 0.0014f, 0.16f, 0.34f}
        };

        // 5: tail_sickle — dramatic sweeping curved rooster sickle plume, asymmetric tapering vane,
        //    deep charcoal-black with bounded emerald-green / petrol-blue barb-angle iridescence
        t[5] = FeatherTemplateR7{
            5u, 0.20f, 0.82f, 515.0f,
            {0.240f, 0.12f, 0.00175f, 0.00014f, 0.98f, 0.24f, 0.12f, 0.12f},
            {0.0185f, 0.42f, 0.60f, 0.68f, 1.9f, 0.66f, 0.24f, 0.16f, 0.0f, 0.0f, 0.0f, 0.92f},
            {0.0240f, 0.40f, 0.58f, 0.66f, 1.8f, 0.74f, 0.28f, 0.18f, 0.0f, 0.0f, 0.0f, 0.90f},
            {0.16f, 0.0018f, 0.22f, 0.42f}
        };

        // 6: tail_rectrix — structural rudder tail feather, broad slightly asymmetric stiff vane,
        //    bluntly rounded/angled distal tip, restrained dark petrol sheen
        t[6] = FeatherTemplateR7{
            6u, 0.18f, 0.32f, 485.0f,
            {0.175f, 0.14f, 0.00190f, 0.00022f, 0.34f, 0.10f, -0.04f, 0.06f},
            {0.0175f, 0.52f, 0.54f, 0.26f, 2.3f, 0.64f, 0.26f, 0.13f, 0.0f, 0.0f, 0.0f, 0.95f},
            {0.0245f, 0.50f, 0.52f, 0.22f, 2.2f, 0.72f, 0.30f, 0.15f, 0.0f, 0.0f, 0.0f, 0.94f},
            {0.18f, 0.0018f, 0.22f, 0.40f}
        };

        // 7: semiplume_down — soft fluffy insulating plumulaceous feather, slender flexible rachis,
        //    almost zero barbule interlocking, wide airy rounded silhouette
        t[7] = FeatherTemplateR7{
            7u, 0.32f, 0.00f, 500.0f,
            {0.058f, 0.12f, 0.00042f, 0.00003f, 0.38f, 0.03f, 0.06f, 0.08f},
            {0.0245f, 0.54f, 0.64f, 0.22f, 1.5f, 1.08f, 0.58f, 0.36f, 0.0f, 0.0f, 0.0f, 0.08f},
            {0.0255f, 0.52f, 0.64f, 0.22f, 1.5f, 1.10f, 0.60f, 0.36f, 0.0f, 0.0f, 0.0f, 0.08f},
            {0.92f, 0.0042f, 0.74f, 0.94f}
        };

        return t;
    }

    // Evaluate smooth asymmetric carrier envelope w(t) in meters (atlas carves fine splits inside)
    inline float evalVaneWidthR7(const VaneSideR7& v, float t, float calFrac) {
        if (t <= calFrac) return 0.0f;
        float u = clampf((t - calFrac) / std::max(1.0f - calFrac, 1e-4f), 0.0f, 1.0f);
        // Warp u so peak width sits naturally at v.peak_pos_u
        float warpExp = std::log(0.5f) / std::log(clampf(v.peak_pos_u, 0.15f, 0.85f));
        float uw = std::pow(u, warpExp);
        float s = std::sin(kPi * uw);
        float env = v.max_width_m * std::pow(std::max(s, 0.0f), v.fullness_pow)
                  * (1.0f - v.tip_taper * std::pow(u, v.tip_pow));
        if (v.notch_end_t > v.notch_start_t && v.notch_depth > 0.0f) {
            float n0 = smoothstepf(v.notch_start_t - 0.035f, v.notch_start_t + 0.035f, t);
            float n1 = 1.0f - smoothstepf(v.notch_end_t - 0.030f, v.notch_end_t + 0.030f, t);
            env *= (1.0f - v.notch_depth * n0 * n1);
        }
        // Slight carrier margin (+10%) so atlas-carved stray barbs & plumulaceous wisps never clip
        return std::max(env * 1.10f, 0.0f);
    }

    inline FeatherTemplateLibraryR7 buildFeatherTemplateLibraryR7() {
        FeatherTemplateLibraryR7 lib;
        lib.templates = makeFeatherTemplatesR7();

        for (r7_u32 tid = 0; tid < 8; ++tid) {
            const auto& tmpl = lib.templates[tid];
            const auto& r = tmpl.rachis;

            // High-detail macro geometry: smooth 3D rachis curve + cylindrical ridge + transversal trough
            const int segU  = (tid == 5 || tid == 4 || tid == 6) ? 48 : 36;
            const int halfV = 10;
            const int cols  = halfV * 2 + 1;

            TemplateSliceR7 slice{};
            slice.vertexOffset = static_cast<r7_u32>(lib.vertices.size());
            slice.indexOffset  = static_cast<r7_u32>(lib.indices.size());

            // 1. Integrate 3D curved rachis spine (longitudinal arch + lateral sweep + subtle S-curve + twist)
            std::vector<Vec3> spinePos(segU + 1), spineTan(segU + 1), spineNrm(segU + 1), spineRight(segU + 1);
            Vec3 curP{0.0f, 0.0f, 0.0f};
            float ds = r.length_m / float(segU);
            for (int i = 0; i <= segU; ++i) {
                float t = float(i) / float(segU);
                float arch  = r.longitudinal_arch_rad * std::pow(t, 1.45f);
                float sweep = r.lateral_sweep_rad * std::pow(t, 1.30f)
                            + r.s_curve_rad * std::sin(kPi * t);
                float twist = r.twist_rad * t;

                Vec3 dir = normalize3({
                    std::sin(sweep) * std::cos(arch * 0.35f),
                    std::cos(arch) * std::cos(sweep),
                    -std::sin(arch)
                }, {0.0f, 1.0f, 0.0f});
                Vec3 baseUp = normalize3({0.0f, std::sin(arch), std::cos(arch)}, {0.0f, 0.0f, 1.0f});
                Vec3 baseRight = normalize3(cross3(dir, baseUp), {1.0f, 0.0f, 0.0f});
                baseUp = normalize3(cross3(baseRight, dir), {0.0f, 0.0f, 1.0f});

                float ct = std::cos(twist), st = std::sin(twist);
                spinePos[i]   = curP;
                spineTan[i]   = dir;
                spineNrm[i]   = normalize3(baseUp * ct + baseRight * st, {0.0f, 0.0f, 1.0f});
                spineRight[i] = normalize3(baseRight * ct - baseUp * st, {1.0f, 0.0f, 0.0f});
                if (i < segU) curP += dir * ds;
            }

            // 2. Loft asymmetric 3D vane with transversal trough & raised cylindrical rachis
            r7_u32 baseV = static_cast<r7_u32>(lib.vertices.size());
            for (int i = 0; i <= segU; ++i) {
                float t = float(i) / float(segU);
                float wL = evalVaneWidthR7(tmpl.vane_left,  t, r.calamus_fraction);
                float wR = evalVaneWidthR7(tmpl.vane_right, t, r.calamus_fraction);

                float shaftRad = lerpf(r.base_radius_m, r.tip_radius_m, std::pow(t, 0.72f));
                float calHalfW = std::max(shaftRad * 1.65f, 0.00065f);
                // Smooth transition from bare calamus to full vane
                float vaneBlend = smoothstepf(r.calamus_fraction - 0.015f, r.calamus_fraction + 0.035f, t);
                wL = std::max(wL, calHalfW);
                wR = std::max(wR, calHalfW);
                if (vaneBlend < 1.0f) {
                    wL = lerpf(calHalfW, wL, vaneBlend);
                    wR = lerpf(calHalfW, wR, vaneBlend);
                }

                float plumW = smoothstepf(tmpl.plumulaceous.fraction + 0.08f,
                                          std::max(tmpl.plumulaceous.fraction - 0.14f, 0.0f), t);

                for (int j = 0; j < cols; ++j) {
                    // Non-uniform lateral distribution: denser near rachis for crisp 3D quill ridge
                    float linS = float(j - halfV) / float(halfV); // [-1..1]
                    float signS = (linS < 0.0f) ? -1.0f : 1.0f;
                    float absS = std::pow(std::abs(linS), 1.18f);
                    float sNorm = signS * absS;

                    bool isLeft = (sNorm < 0.0f);
                    const auto& sideP = isLeft ? tmpl.vane_left : tmpl.vane_right;
                    float sideW = isLeft ? wL : wR;

                    float lat = sNorm * sideW;

                    // Transversal cupping (natural downward arch across vane width)
                    float cupAngle = tmpl.transversal_cup_rad + sideP.barb_droop_rad * 0.45f;
                    float cupDrop = -std::sin(cupAngle) * (absS * absS) * sideW * 0.85f;

                    // Raised 3D cylindrical rachis / calamus ridge
                    float latDist = std::abs(lat);
                    float rRatio = clampf(latDist / std::max(shaftRad * 1.45f, 1e-5f), 0.0f, 1.0f);
                    float rachisCyl = std::sqrt(std::max(1.0f - rRatio * rRatio, 0.0f));
                    float ridgeLift = shaftRad * 1.65f * rachisCyl * (1.0f - smoothstepf(0.92f, 1.0f, t));

                    // Gentle organic 3D micro-undulation in plumulaceous base & margins
                    float wave = 0.0f;
                    if (absS > 0.12f) {
                        float pWave = std::sin(t * 28.0f + sNorm * 7.5f + float(tid) * 2.3f)
                                    * tmpl.plumulaceous.loft_thickness_m * plumW * absS * 0.45f;
                        float edgeFlutter = std::sin(t * 17.0f + float(tid) * 4.1f + (isLeft ? 0.0f : 1.7f))
                                          * sideW * 0.022f * absS * absS;
                        wave = pWave + edgeFlutter;
                    }

                    // Barb forward axial skew
                    float barbAng = lerpf(sideP.barb_angle_base_rad, sideP.barb_angle_tip_rad, t);
                    float axialSkew = absS * sideW * 0.12f * std::cos(barbAng) * vaneBlend;

                    Vec3 p = spinePos[i]
                           + spineRight[i] * lat
                           + spineNrm[i] * (cupDrop + ridgeLift + wave)
                           + spineTan[i] * axialSkew;

                    // Analytic 3D surface normal combining transversal cup + rachis cylinder slope
                    float cupTilt = cupAngle * sNorm * 1.15f;
                    Vec3 vaneNrm = normalize3(spineNrm[i] * std::cos(cupTilt) + spineRight[i] * std::sin(cupTilt), spineNrm[i]);
                    Vec3 rachisNrm = normalize3(spineNrm[i] * std::max(rachisCyl, 0.15f)
                                              + spineRight[i] * (signS * rRatio * 0.85f), spineNrm[i]);
                    Vec3 nrm = normalize3(vaneNrm * (1.0f - rachisCyl * 0.72f) + rachisNrm * (rachisCyl * 0.72f), spineNrm[i]);

                    slice.bboxMin = {std::min(slice.bboxMin.x, p.x), std::min(slice.bboxMin.y, p.y), std::min(slice.bboxMin.z, p.z)};
                    slice.bboxMax = {std::max(slice.bboxMax.x, p.x), std::max(slice.bboxMax.y, p.y), std::max(slice.bboxMax.z, p.z)};

                    FeatherVertexR7 vtx{};
                    vtx.pos_u        = {p, sNorm};
                    vtx.normal_v     = {nrm, t};
                    vtx.tangent_tid  = {spineTan[i], float(tid)};
                    vtx.bitan_rachis = {spineRight[i], rachisCyl};
                    vtx.meta         = {barbAng, sideP.barbule_zip, tmpl.iridescence_strength, tmpl.film_thickness_nm};
                    lib.vertices.push_back(vtx);
                }
            }

            for (int i = 0; i < segU; ++i) {
                for (int j = 0; j < cols - 1; ++j) {
                    r7_u32 a = baseV + r7_u32(i * cols + j);
                    r7_u32 b = a + 1;
                    r7_u32 c = a + r7_u32(cols);
                    r7_u32 d = c + 1;
                    lib.indices.push_back(a); lib.indices.push_back(c); lib.indices.push_back(b);
                    lib.indices.push_back(b); lib.indices.push_back(c); lib.indices.push_back(d);
                }
            }

            slice.indexCount = static_cast<r7_u32>(lib.indices.size()) - slice.indexOffset;
            lib.slices[tid] = slice;
        }
        return lib;
    }

    } // namespace aethera_r7
#endif

#endif // AETHERA_FEATHER_TEMPLATES_R7_H
