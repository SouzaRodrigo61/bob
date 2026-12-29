// Aethera Procedural Biological Surface System — Worker E: Biological Lighting Candidates (Gate G0/G1)
// License: MIT OR Apache-2.0
// Zero runtime dependencies on Houdini, Unreal Engine, Blender, or non-commercial assets.
// Standalone Slang module verified for Metal MSL (-target metal) and Vulkan SPIR-V (-target spirv).

module bio_lighting_candidates;

// ============================================================================
// Common Constants & Safe Math
// ============================================================================

public static const float BIO_PI = 3.14159265359f;
public static const float BIO_TWO_PI = 6.28318530718f;
public static const float BIO_INV_PI = 0.31830988618f;
public static const float BIO_EPS = 1e-5f;

public float bioClamp01(float x) {
    return clamp(x, 0.0f, 1.0f);
}

public float bioPow2(float x) {
    return x * x;
}

public float bioPow5(float x) {
    float x2 = x * x;
    return x2 * x2 * x;
}

public float3 bioSafeNormalize(float3 v, float3 fallback) {
    float lenSq = dot(v, v);
    return (lenSq > 1e-10f) ? (v * rsqrt(lenSq)) : fallback;
}

public void bioBuildBasis(float3 n, out float3 t, out float3 b) {
    float3 ref = (abs(n.y) < 0.99f) ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
    t = bioSafeNormalize(cross(ref, n), float3(1.0f, 0.0f, 0.0f));
    b = cross(n, t);
}

public float3 bioFresnelSchlick(float cosTheta, float3 f0) {
    return f0 + (float3(1.0f) - f0) * bioPow5(bioClamp01(1.0f - cosTheta));
}

// Exact unpolarized dielectric Fresnel reflectance for interface n1 -> n2.
public float bioFresnelDielectric(float cosThetaI, float etaI, float etaT) {
    float ci = clamp(cosThetaI, 0.0f, 1.0f);
    float sin2I = max(0.0f, 1.0f - ci * ci);
    float eta = etaI / max(etaT, BIO_EPS);
    float sin2T = eta * eta * sin2I;
    if (sin2T >= 1.0f) return 1.0f; // total internal reflection

    float ct = sqrt(max(0.0f, 1.0f - sin2T));
    float rs = (etaI * ci - etaT * ct) / max(etaI * ci + etaT * ct, BIO_EPS);
    float rp = (etaT * ci - etaI * ct) / max(etaT * ci + etaI * ct, BIO_EPS);
    return 0.5f * (rs * rs + rp * rp);
}

public float bioIorToF0(float ior, float mediumIor) {
    float r = (ior - mediumIor) / max(ior + mediumIor, BIO_EPS);
    return r * r;
}

// Isotropic GGX NDF (Walter et al. 2007).
public float bioDGGX(float noh, float alpha) {
    float a2 = max(alpha * alpha, 1e-6f);
    float d = noh * noh * (a2 - 1.0f) + 1.0f;
    return a2 / max(BIO_PI * d * d, BIO_EPS);
}

// Anisotropic GGX NDF (Burley 2012 / Heitz 2014).
public float bioDGGXAniso(float noh, float toh, float boh, float ax, float ay) {
    float axSafe = max(ax, 1e-4f);
    float aySafe = max(ay, 1e-4f);
    float a = (toh * toh) / (axSafe * axSafe) + (boh * boh) / (aySafe * aySafe) + noh * noh;
    return 1.0f / max(BIO_PI * axSafe * aySafe * a * a, BIO_EPS);
}

// Height-correlated Smith GGX visibility G2 / (4 * NoV * NoL).
public float bioVSmithGGXCorrelated(float nov, float nol, float alpha) {
    float a2 = max(alpha * alpha, 1e-6f);
    float gv = nol * sqrt(nov * nov * (1.0f - a2) + a2);
    float gl = nov * sqrt(nol * nol * (1.0f - a2) + a2);
    return 0.5f / max(gv + gl, BIO_EPS);
}

// Height-correlated anisotropic Smith GGX visibility.
public float bioVSmithGGXAniso(float nov, float nol, float tov, float bov, float tol, float bol, float ax, float ay) {
    float lv = nol * length(float3(ax * tov, ay * bov, nov));
    float ll = nov * length(float3(ax * tol, ay * bol, nol));
    return 0.5f / max(lv + ll, BIO_EPS);
}

// Charlie sheen NDF (Estevez & Kulla 2017) for feather barbule micro-sheen.
public float bioDCharlie(float noh, float roughness) {
    float r = max(roughness, 0.04f);
    float invR = 1.0f / r;
    float sin2H = max(0.0f, 1.0f - noh * noh);
    return (2.0f + invR) * pow(max(sin2H, BIO_EPS), 0.5f * invR) * (0.5f * BIO_INV_PI);
}

// Ashikhmin micro-cloth visibility term paired with Charlie sheen.
public float bioVAshikhmin(float nov, float nol) {
    return 1.0f / max(4.0f * (nov + nol - nov * nol), BIO_EPS);
}

// ============================================================================
// 1. SKIN: Dual-Lobe Specular + Burley SSS + Thin-Tissue Backlit Transmission
// ============================================================================

public struct SkinParams {
    public float3 albedo;
    public float oilRoughness;          // Primary oil/moisture film roughness [0.10..0.40]
    public float microWrinkleRoughness; // Secondary stratum corneum roughness [0.40..0.85]
    public float oilWeight;             // Blend weight for oily/moist lobe [0.0..1.0]
    public float f0;                    // Skin dielectric F0 (~0.028 dry .. 0.045 moist)
    public float3 sssDistanceRGB;       // Normalized diffusion mean free path per channel (mm-scaled [0..1])
    public float sssStrength;           // Subsurface scattering blend [0..1]
    public float thickness;             // Local normalized tissue thickness [0.05..1.0] (comb/wattle/ears ~0.12)
    public float3 translucencyTint;     // Hemoglobin/tissue transmission tint
    public float normalDistortion;      // Backlit normal distortion [0.1..0.6]
    public float translucencyPower;     // View-to-light lobe sharpness [1..8]
};

// Burley 2015 normalized diffusion profile R(r) for radial distance r and scatter scale d.
public float bioBurleyProfile(float r, float d) {
    float ds = max(d, 1e-4f);
    float rOverD = max(r, 0.0f) / ds;
    float e1 = exp(-rOverD);
    float e2 = exp(-rOverD * (1.0f / 3.0f));
    return (e1 + e2) / max(8.0f * BIO_PI * ds * max(r, 1e-4f), BIO_EPS);
}

// Analytic pre-integrated RGB wrap diffuse approximating Burley normalized diffusion.
public float3 bioBurleyWrapDiffuse(float ndotl, float3 sssDist, float strength) {
    float3 w = clamp(sssDist * strength, float3(0.0f), float3(0.85f));
    float3 wrapped = saturate((float3(ndotl) + w) / (float3(1.0f) + w));
    // Energy-normalizing shoulder curve inspired by Penner 2011 / Jimenez 2015 pre-integrated LUT.
    float3 norm = float3(1.0f) / (float3(1.0f) + 0.5f * w);
    float3 scatterBoost = float3(1.0f) + 0.35f * w * exp(-4.0f * abs(float3(ndotl)));
    return wrapped * norm * scatterBoost * BIO_INV_PI;
}

public float3 evalSkinBRDF(
    SkinParams p,
    float3 n,
    float3 v,
    float3 l,
    float3 lightColor
) {
    float ndotlRaw = dot(n, l);
    float nol = saturate(ndotlRaw);
    float nov = max(dot(n, v), BIO_EPS);
    float3 h = bioSafeNormalize(v + l, n);
    float noh = saturate(dot(n, h));
    float voh = saturate(dot(v, h));

    // Dual-lobe specular: oil/moisture film + micro-wrinkle base.
    float aOil = bioPow2(clamp(p.oilRoughness, 0.08f, 0.45f));
    float aWrinkle = bioPow2(clamp(p.microWrinkleRoughness, 0.35f, 0.95f));
    float wOil = saturate(p.oilWeight) * 0.65f;
    float wWrinkle = 1.0f - wOil;

    float dOil = bioDGGX(noh, aOil);
    float vOil = bioVSmithGGXCorrelated(nov, nol, aOil);
    float dWrinkle = bioDGGX(noh, aWrinkle);
    float vWrinkle = bioVSmithGGXCorrelated(nov, nol, aWrinkle);

    float3 fSpec = bioFresnelSchlick(voh, float3(clamp(p.f0, 0.02f, 0.06f)));
    float3 specular = (wOil * dOil * vOil + wWrinkle * dWrinkle * vWrinkle) * fSpec * nol;

    // Diffuse + real-time Burley SSS wrap (energy-conserving split).
    float3 kD = float3(1.0f) - fSpec;
    float3 lambert = float3(nol * BIO_INV_PI);
    float3 sssDiff = bioBurleyWrapDiffuse(ndotlRaw, p.sssDistanceRGB, p.sssStrength);
    float3 diffuse = kD * p.albedo * lerp(lambert, sssDiff, saturate(p.sssStrength));

    // Thin-tissue backlit transmission (comb, wattle, earlobes).
    float3 distortedL = bioSafeNormalize(l + n * p.normalDistortion, l);
    float backDot = saturate(dot(v, -distortedL));
    float thinFactor = exp(-max(p.thickness, 0.04f) * 3.0f);
    float transLobe = pow(backDot, max(p.translucencyPower, 1.0f)) * thinFactor;
    // Slight grazing rim boost when light skims behind thin tissue.
    float rim = bioClamp01(1.0f - nov);
    float3 transmission = p.translucencyTint * p.albedo * (transLobe + 0.15f * rim * thinFactor * saturate(-ndotlRaw)) * BIO_INV_PI;

    return (diffuse + specular + transmission * saturate(p.sssStrength)) * lightColor;
}

// ============================================================================
// 2. HAIR FIBERS: Disney Chiang 2016 / Marschner 2003 (R, TT, TRT + Anti-Shimmer)
// ============================================================================

public struct HairParams {
    public float3 melaninColor;     // Effective base transmittance color (after melanin mapping)
    public float3 sigmaA;           // Beer-Lambert absorption coefficient per unit diameter
    public float longitudinalRough; // beta_m [0.10..0.65]
    public float azimuthalRough;    // beta_n [0.15..0.75]
    public float cuticleTiltRad;    // Scale tilt alpha (radians, typically 0.03..0.07)
    public float ior;               // Keratin hair fiber IOR (~1.55)
    public float pixelFootprintRad; // Subpixel angular footprint for anti-shimmering filter
    public float fiberRadiusAngle;  // Apparent angular radius of fiber for filter ratio
};

float bioGaussianLongitudinal(float sinThetaO, float sinThetaI, float shift, float variance) {
    float v = max(variance, 1e-4f);
    float x = sinThetaI + sinThetaO - shift;
    float norm = 1.0f / sqrt(BIO_TWO_PI * v);
    return norm * exp(-0.5f * (x * x) / v);
}

float bioAzimuthalLogistic(float phi, float s) {
    float ss = max(s, 0.02f);
    float p = clamp(phi, -BIO_PI, BIO_PI);
    float e = exp(-abs(p) / ss);
    return e / (ss * bioPow2(1.0f + e));
}

public float3 evalHairBCSDF(
    HairParams p,
    float3 fiberTangent,
    float3 v,
    float3 l,
    float3 lightColor
) {
    float3 t = bioSafeNormalize(fiberTangent, float3(0.0f, 1.0f, 0.0f));
    float sinThetaO = clamp(dot(t, v), -0.999f, 0.999f);
    float sinThetaI = clamp(dot(t, l), -0.999f, 0.999f);
    float cosThetaO = sqrt(max(1.0f - sinThetaO * sinThetaO, BIO_EPS));
    float cosThetaI = sqrt(max(1.0f - sinThetaI * sinThetaI, BIO_EPS));

    float3 vPerp = bioSafeNormalize(v - t * sinThetaO, float3(0.0f, 0.0f, 1.0f));
    float3 lPerp = bioSafeNormalize(l - t * sinThetaI, float3(0.0f, 0.0f, 1.0f));
    float cosPhi = clamp(dot(vPerp, lPerp), -1.0f, 1.0f);
    float phi = acos(cosPhi); // [0, PI]

    // Subpixel anti-shimmering filter: smoothly widen longitudinal/azimuthal roughness
    // when pixel footprint exceeds apparent fiber angular diameter.
    float filterRatio = saturate((p.pixelFootprintRad / max(p.fiberRadiusAngle * 2.0f, 1e-4f)) - 0.5f);
    float betaM = clamp(sqrt(bioPow2(p.longitudinalRough) + bioPow2(filterRatio * 0.22f)), 0.08f, 0.85f);
    float betaN = clamp(sqrt(bioPow2(p.azimuthalRough) + bioPow2(filterRatio * 0.28f)), 0.12f, 0.95f);

    float varR = bioPow2(betaM);
    float varTT = bioPow2(0.5f * betaM);
    float varTRT = bioPow2(2.0f * betaM);

    float alpha = p.cuticleTiltRad;
    float shiftR = -2.0f * alpha;
    float shiftTT = alpha;
    float shiftTRT = 4.0f * alpha;

    // Longitudinal M_p terms (normalized Marschner/Chiang approximation).
    float mR = bioGaussianLongitudinal(sinThetaO, sinThetaI, shiftR, varR);
    float mTT = bioGaussianLongitudinal(sinThetaO, sinThetaI, shiftTT, varTT);
    float mTRT = bioGaussianLongitudinal(sinThetaO, sinThetaI, shiftTRT, varTRT);

    // Azimuthal N_p terms using logistic distribution (Chiang 2016).
    float s = max(0.25f * betaN, 0.04f);
    float nR = 0.25f * sqrt(max(0.5f * (1.0f + cosPhi), 0.0f)) * (1.0f + 0.3f * filterRatio);
    float nTT = bioAzimuthalLogistic(phi - BIO_PI, s * 0.7f);
    // TRT caustic approximation: dual glint shifted near +/- 0.5 rad from back reflection.
    float nTRT = 0.5f * (bioAzimuthalLogistic(phi - 0.55f, s * 1.4f) + bioAzimuthalLogistic(phi + 0.55f, s * 1.4f));

    // Attenuation A_p with Fresnel and Beer-Lambert absorption.
    float cosThetaD = sqrt(max(0.5f * (1.0f + dot(v, l)), 0.0f));
    float f = bioFresnelDielectric(cosThetaD, 1.0f, p.ior);
    float3 aR = float3(f);
    float3 trans = exp(-max(p.sigmaA, float3(0.0f)) / max(cosThetaD, 0.25f));
    float3 aTT = bioPow2(1.0f - f) * trans * p.melaninColor;
    float3 aTRT = bioPow2(1.0f - f) * f * trans * trans * p.melaninColor;

    // Energy conservation guard across R + TT + TRT lobes.
    float3 sumR = mR * nR * aR;
    float3 sumTT = mTT * nTT * aTT;
    float3 sumTRT = mTRT * nTRT * aTRT;
    float3 total = sumR + sumTT + sumTRT;
    float maxLobe = max(total.r, max(total.g, total.b));
    float normGuard = (maxLobe > 1.25f) ? (1.25f / maxLobe) : 1.0f;

    // Cylinder projection measure (prevents grazing blow-up).
    float geom = saturate(cosThetaI) * (0.85f + 0.15f * cosThetaO);
    return total * normGuard * geom * lightColor;
}

// ============================================================================
// 3. FEATHER SURFACES: Dual Barb Anisotropy + Micro-Sheen + Thin Edge Trans + Layer Shadow
// ============================================================================

public struct FeatherParams {
    public float3 albedo;
    public float3 barbTangentL;       // True left-vane barb tangent relative to rachis
    public float3 barbTangentR;       // True right-vane barb tangent relative to rachis
    public float sideWeight;          // 0 = left vane, 1 = right vane, smooth across rachis
    public float roughnessAlongBarb;  // Low roughness along barb direction [0.12..0.38]
    public float roughnessAcrossBarb; // Higher roughness across barb direction [0.35..0.75]
    public float sheenWeight;         // Barbule edge micro-sheen intensity [0..1]
    public float sheenRoughness;      // Charlie sheen roughness [0.25..0.70]
    public float3 sheenTint;          // Usually slightly desaturated/warmed feather tint
    public float edgeThinness;        // Thin-edge transmission mask [0..1] (0 at rachis, 1 at tips)
    public float layerOverlapHeight;  // Geometric step height of overlapping neighbor vane [0..1]
    public float layerDepth;          // Normalized depth underneath overlapping layer [0..1]
    public float f0;                  // Keratin barbule F0 (~0.04)
};

// Geometric self-shadowing between overlapping feather layers (NO baked AO, NO noise masking).
public float bioFeatherLayerShadow(float ndotl, float overlapHeight, float layerDepth) {
    float occSlope = clamp(overlapHeight, 0.0f, 1.0f) * clamp(layerDepth, 0.0f, 1.0f) * 2.2f;
    float horizonCos = occSlope / sqrt(1.0f + occSlope * occSlope);
    return smoothstep(horizonCos - 0.12f, horizonCos + 0.18f, saturate(ndotl));
}

public float3 evalFeatherBRDF(
    FeatherParams p,
    float3 n,
    float3 v,
    float3 l,
    float3 lightColor
) {
    float ndotlRaw = dot(n, l);
    float nol = saturate(ndotlRaw);
    float nov = max(dot(n, v), BIO_EPS);
    float3 h = bioSafeNormalize(v + l, n);
    float noh = saturate(dot(n, h));
    float voh = saturate(dot(v, h));

    // Dual anisotropic specular following true left/right barb angles relative to rachis.
    float3 tL = bioSafeNormalize(p.barbTangentL - n * dot(n, p.barbTangentL), float3(1.0f, 0.0f, 0.0f));
    float3 bL = bioSafeNormalize(cross(n, tL), float3(0.0f, 0.0f, 1.0f));
    float3 tR = bioSafeNormalize(p.barbTangentR - n * dot(n, p.barbTangentR), float3(1.0f, 0.0f, 0.0f));
    float3 bR = bioSafeNormalize(cross(n, tR), float3(0.0f, 0.0f, 1.0f));

    float ax = bioPow2(clamp(p.roughnessAlongBarb, 0.10f, 0.50f));
    float ay = bioPow2(clamp(p.roughnessAcrossBarb, 0.25f, 0.90f));

    float dL = bioDGGXAniso(noh, dot(tL, h), dot(bL, h), ax, ay);
    float vL = bioVSmithGGXAniso(nov, nol, dot(tL, v), dot(bL, v), dot(tL, l), dot(bL, l), ax, ay);

    float dR = bioDGGXAniso(noh, dot(tR, h), dot(bR, h), ax, ay);
    float vR = bioVSmithGGXAniso(nov, nol, dot(tR, v), dot(bR, v), dot(tR, l), dot(bR, l), ax, ay);

    float wR = saturate(p.sideWeight);
    float wL = 1.0f - wR;
    float3 fSpec = bioFresnelSchlick(voh, float3(clamp(p.f0, 0.02f, 0.08f)));
    float3 specBarb = (wL * dL * vL + wR * dR * vR) * fSpec * nol;

    // Micro-sheen along barbules (Charlie + Ashikhmin).
    float dSheen = bioDCharlie(noh, p.sheenRoughness);
    float vSheen = bioVAshikhmin(nov, nol);
    float3 sheen = p.sheenTint * saturate(p.sheenWeight) * dSheen * vSheen * nol;

    // Geometric self-shadowing from overlapping layers (honest geometry, no baked AO hacks).
    float layerVis = bioFeatherLayerShadow(ndotlRaw, p.layerOverlapHeight, p.layerDepth);

    // Diffuse base (energy conserving against specular and sheen).
    float3 kD = saturate(float3(1.0f) - fSpec);
    float3 diffuse = kD * p.albedo * nol * BIO_INV_PI;

    // Local backlit transmission restricted to thin vane edges.
    float3 backH = bioSafeNormalize(-l + n * 0.25f, -l);
    float backGlow = pow(saturate(dot(v, backH)), 3.0f);
    float edgeMask = saturate(p.edgeThinness);
    float3 edgeTrans = p.albedo * backGlow * edgeMask * 0.65f * BIO_INV_PI * lerp(0.35f, 1.0f, layerVis);

    return ((diffuse + specBarb + sheen) * layerVis + edgeTrans) * lightColor;
}

// ============================================================================
// 4. KERATIN: IOR ~1.54, Subtle Anisotropy, Short-Range Tip SSS (Beak/Claw/Spur)
// ============================================================================

public struct KeratinParams {
    public float3 albedo;
    public float ior;                // Default ~1.54 (F0 ≈ 0.0452)
    public float3 growthTangent;     // Striation / growth direction
    public float roughnessAlong;     // Slightly smoother along growth lines [0.16..0.42]
    public float roughnessAcross;    // Slightly rougher across striations [0.22..0.55]
    public float tipThinness;        // Thin tip mask for short-range SSS [0..1]
    public float3 tipScatterTint;    // Warm translucent horn tint
    public float wearGloss;          // Tip polish factor reducing roughness [0..1]
};

public float3 evalKeratinBRDF(
    KeratinParams p,
    float3 n,
    float3 v,
    float3 l,
    float3 lightColor
) {
    float ndotlRaw = dot(n, l);
    float nol = saturate(ndotlRaw);
    float nov = max(dot(n, v), BIO_EPS);
    float3 h = bioSafeNormalize(v + l, n);
    float noh = saturate(dot(n, h));
    float voh = saturate(dot(v, h));

    float f0 = bioIorToF0(max(p.ior, 1.35f), 1.0f);
    float3 fSpec = bioFresnelSchlick(voh, float3(f0));

    float3 t = bioSafeNormalize(p.growthTangent - n * dot(n, p.growthTangent), float3(0.0f, 1.0f, 0.0f));
    float3 b = bioSafeNormalize(cross(n, t), float3(1.0f, 0.0f, 0.0f));

    float polish = 1.0f - 0.35f * saturate(p.wearGloss);
    float ax = bioPow2(clamp(p.roughnessAlong * polish, 0.08f, 0.65f));
    float ay = bioPow2(clamp(p.roughnessAcross * polish, 0.12f, 0.75f));

    float dSpec = bioDGGXAniso(noh, dot(t, h), dot(b, h), ax, ay);
    float vSpec = bioVSmithGGXAniso(nov, nol, dot(t, v), dot(b, v), dot(t, l), dot(b, l), ax, ay);
    float3 specular = dSpec * vSpec * fSpec * nol;

    // Short-range subsurface wrap restricted to thin tips (beak tip, claw tip, spur).
    float tipW = saturate(p.tipThinness) * 0.35f;
    float wrap = saturate((ndotlRaw + tipW) / (1.0f + tipW));
    float3 kD = saturate(float3(1.0f) - fSpec);
    float3 diffuse = kD * p.albedo * lerp(nol, wrap, saturate(p.tipThinness)) * BIO_INV_PI;

    float backTip = pow(saturate(dot(v, bioSafeNormalize(-l + n * 0.18f, -l))), 4.0f);
    float3 tipTrans = p.tipScatterTint * p.albedo * backTip * saturate(p.tipThinness) * 0.25f * BIO_INV_PI;

    return (diffuse + specular + tipTrans) * lightColor;
}

// ============================================================================
// 5. IRIDESCENT STRUCTURES: Thin-Film / Bragg Interference (Rooster Sickles / Fish Scales)
// ============================================================================

public struct IridescenceParams {
    public float3 baseAlbedo;
    public float roughness;
    public float filmThicknessNm;  // Optical layer thickness [200..900 nm] (rooster emerald ~480-560 nm)
    public float filmIOR;          // Melanin/keratin thin-film IOR (~1.56..1.85)
    public float baseIOR;          // Underlying substrate IOR (~1.45..2.0)
    public float mediumIOR;        // Air = 1.0, Water = 1.333
    public float braggStrength;    // Multilayer constructive peak sharpening [0..1]
    public float braggLayers;      // Effective multilayer stack count [1..8]
    public float mixWeight;        // Iridescence blend weight [0..1]
};

// Evaluates spectral thin-film + optional Bragg multilayer reflectance at RGB wavelengths.
public float3 bioEvalThinFilmRGB(
    float cosThetaI,
    float filmThicknessNm,
    float filmIOR,
    float baseIOR,
    float mediumIOR,
    float braggStrength,
    float braggLayers
) {
    float ci = clamp(cosThetaI, 0.0f, 1.0f);
    float n0 = max(mediumIOR, 1.0f);
    float n1 = max(filmIOR, 1.05f);
    float n2 = max(baseIOR, 1.05f);

    float sin2I = max(0.0f, 1.0f - ci * ci);
    float sin2T = (n0 * n0) / (n1 * n1) * sin2I;
    if (sin2T >= 1.0f) return float3(1.0f);
    float cosThetaT = sqrt(max(0.0f, 1.0f - sin2T));

    float r01 = bioFresnelDielectric(ci, n0, n1);
    float r12 = bioFresnelDielectric(cosThetaT, n1, n2);

    // Phase shift of PI when reflecting from lower-to-higher index interface.
    float phaseShift = (n1 < n2) ? BIO_PI : 0.0f;
    float opd = 2.0f * n1 * max(filmThicknessNm, 1.0f) * cosThetaT; // Optical path difference (nm)

    // Primary CIE-like wavelengths (nm): R=610, G=540, B=460.
    float3 wavelengths = float3(610.0f, 540.0f, 460.0f);
    float3 delta = (BIO_TWO_PI * opd) / wavelengths + float3(phaseShift);

    // Single-film Airy interference reflectance per RGB band.
    float denomBase = max(1.0f + r01 * r12, BIO_EPS);
    float3 airyNum = r01 + r12 + 2.0f * sqrt(r01 * r12) * cos(delta);
    float3 airyDen = denomBase + 2.0f * sqrt(r01 * r12) * cos(delta);
    float3 R = clamp(airyNum / max(airyDen, float3(BIO_EPS)), float3(0.0f), float3(1.0f));

    // Optional Bragg multilayer constructive peak sharpening (rooster black-emerald sickles).
    float bStrength = saturate(braggStrength);
    if (bStrength > 0.001f) {
        float layers = clamp(braggLayers, 1.0f, 8.0f);
        float3 peak = pow(max(0.5f + 0.5f * cos(delta), float3(0.0f)), float3(layers));
        R = lerp(R, clamp(R + 0.55f * peak, float3(0.0f), float3(1.0f)), bStrength);
    }
    return R;
}

public float3 evalIridescenceBRDF(
    IridescenceParams p,
    float3 n,
    float3 v,
    float3 l,
    float3 lightColor
) {
    float nol = saturate(dot(n, l));
    float nov = max(dot(n, v), BIO_EPS);
    float3 h = bioSafeNormalize(v + l, n);
    float noh = saturate(dot(n, h));
    float voh = saturate(dot(v, h));

    float alpha = bioPow2(clamp(p.roughness, 0.06f, 0.75f));
    float dSpec = bioDGGX(noh, alpha);
    float vSpec = bioVSmithGGXCorrelated(nov, nol, alpha);

    // View/light-angle-dependent interference using half-vector incidence angle.
    float3 fThin = bioEvalThinFilmRGB(
        voh,
        p.filmThicknessNm,
        p.filmIOR,
        p.baseIOR,
        p.mediumIOR,
        p.braggStrength,
        p.braggLayers
    );
    float3 fBase = bioFresnelSchlick(voh, float3(bioIorToF0(p.baseIOR, p.mediumIOR)));
    float3 fMix = lerp(fBase, fThin, saturate(p.mixWeight));

    float3 specular = dSpec * vSpec * fMix * nol;
    float3 kD = saturate(float3(1.0f) - fMix);
    float3 diffuse = kD * p.baseAlbedo * nol * BIO_INV_PI;

    return (diffuse + specular) * lightColor;
}

// ============================================================================
// Verification Compute Entry Point (5 Candidates x Parameterized Light Regime)
// ============================================================================

public struct BioLightRegime {
    public float3 lightDir;
    public float _pad0;
    public float3 lightColor;
    public float _pad1;
    public float3 viewDir;
    public float _pad2;
    public float3 normal;
    public float _pad3;
};

ConstantBuffer<BioLightRegime> gRegime;
RWStructuredBuffer<float4> gOutRadiance;

[shader("compute")]
[numthreads(1, 1, 1)]
void cs_eval_candidates(uint3 tid : SV_DispatchThreadID) {
    if (tid.x > 0u) return;

    float3 n = bioSafeNormalize(gRegime.normal, float3(0.0f, 1.0f, 0.0f));
    float3 v = bioSafeNormalize(gRegime.viewDir, float3(0.0f, 0.0f, 1.0f));
    float3 l = bioSafeNormalize(gRegime.lightDir, float3(0.0f, 0.7071f, 0.7071f));
    float3 lc = gRegime.lightColor;

    // 0: Skin (comb / wattle representative)
    SkinParams skin;
    skin.albedo = float3(0.68f, 0.14f, 0.12f);
    skin.oilRoughness = 0.24f;
    skin.microWrinkleRoughness = 0.58f;
    skin.oilWeight = 0.65f;
    skin.f0 = 0.036f;
    skin.sssDistanceRGB = float3(0.75f, 0.22f, 0.14f);
    skin.sssStrength = 0.85f;
    skin.thickness = 0.18f;
    skin.translucencyTint = float3(0.95f, 0.20f, 0.10f);
    skin.normalDistortion = 0.35f;
    skin.translucencyPower = 3.0f;
    gOutRadiance[0] = float4(evalSkinBRDF(skin, n, v, l, lc), 1.0f);

    // 1: Hair fibers (anti-shimmer enabled)
    HairParams hair;
    hair.melaninColor = float3(0.32f, 0.18f, 0.10f);
    hair.sigmaA = float3(0.45f, 0.85f, 1.35f);
    hair.longitudinalRough = 0.28f;
    hair.azimuthalRough = 0.35f;
    hair.cuticleTiltRad = 0.052f;
    hair.ior = 1.55f;
    hair.pixelFootprintRad = 0.002f;
    hair.fiberRadiusAngle = 0.001f;
    gOutRadiance[1] = float4(evalHairBCSDF(hair, float3(0.0f, 1.0f, 0.0f), v, l, lc), 1.0f);

    // 2: Feather surface (dual barb anisotropy + honest layer shadow)
    FeatherParams feather;
    feather.albedo = float3(0.55f, 0.32f, 0.18f);
    feather.barbTangentL = bioSafeNormalize(float3(-0.7071f, 0.7071f, 0.0f), float3(-1.0f, 0.0f, 0.0f));
    feather.barbTangentR = bioSafeNormalize(float3(0.7071f, 0.7071f, 0.0f), float3(1.0f, 0.0f, 0.0f));
    feather.sideWeight = 0.5f;
    feather.roughnessAlongBarb = 0.20f;
    feather.roughnessAcrossBarb = 0.54f;
    feather.sheenWeight = 0.35f;
    feather.sheenRoughness = 0.45f;
    feather.sheenTint = float3(0.90f, 0.82f, 0.72f);
    feather.edgeThinness = 0.65f;
    feather.layerOverlapHeight = 0.35f;
    feather.layerDepth = 0.45f;
    feather.f0 = 0.042f;
    gOutRadiance[2] = float4(evalFeatherBRDF(feather, n, v, l, lc), 1.0f);

    // 3: Keratin (beak / claw / spur)
    KeratinParams keratin;
    keratin.albedo = float3(0.62f, 0.48f, 0.24f);
    keratin.ior = 1.54f;
    keratin.growthTangent = float3(0.0f, 1.0f, 0.0f);
    keratin.roughnessAlong = 0.24f;
    keratin.roughnessAcross = 0.34f;
    keratin.tipThinness = 0.55f;
    keratin.tipScatterTint = float3(0.95f, 0.74f, 0.42f);
    keratin.wearGloss = 0.45f;
    gOutRadiance[3] = float4(evalKeratinBRDF(keratin, n, v, l, lc), 1.0f);

    // 4: Iridescent structure (rooster black-emerald sickle)
    IridescenceParams irid;
    irid.baseAlbedo = float3(0.03f, 0.05f, 0.04f);
    irid.roughness = 0.18f;
    irid.filmThicknessNm = 515.0f;
    irid.filmIOR = 1.72f;
    irid.baseIOR = 1.56f;
    irid.mediumIOR = 1.0f;
    irid.braggStrength = 0.65f;
    irid.braggLayers = 4.0f;
    irid.mixWeight = 0.92f;
    gOutRadiance[4] = float4(evalIridescenceBRDF(irid, n, v, l, lc), 1.0f);
}
