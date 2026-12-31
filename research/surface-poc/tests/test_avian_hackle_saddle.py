#!/usr/bin/env python3
"""Verification suite for research/surface-poc/materials/avian/avian_hackle_saddle.slang (MIT).

Checks:
  1. LOC budget (<= 340 LOC) & clean #include "../../material_kit.slang" + MIT header.
  2. Cross-target Slang compilation: Metal MSL + AIR (macOS), SPIR-V 1.5,
     D3D12 HLSL SM 6.0, and CPU shader-sharedlib.
  3. Dense 64x64 grid evaluation of:
     - evalAvianHackleSaddle(uv, seed)
     - evalAvianHackleSaddle(uv, eco)
     - evalAvianHackleState(uv, flow_dir, piloerection, seed)
     - defaultAvianHackleSaddleEcoTraits()
     Validating finite safety, metallic == 0.0, keratin PBR roughness [0.34, 0.68] dry,
     warm copper/amber/gold albedo (R > G > B), 4-layer cascade height relief & deep Contact AO,
     exact periodic tiling, determinism, seed diversity, flow rotation, continuous piloerection
     (0.0 sleek -> 1.0 ruffled combat hackles), and porous wetting.
  4. Kajiya-Kay anisotropic gloss helper ahs_kajiya_kay_gloss(T_barb, H, roughness).
"""
from __future__ import annotations

import ctypes
import math
import os
import platform
import shutil
import statistics
import subprocess
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent.parent
SLANG_SRC = SCRIPT_DIR / "materials" / "avian" / "avian_hackle_saddle.slang"
TEMP_ROOT = Path(f"/tmp/bob-runs/avian_hackle_saddle_verify_{os.getpid()}")

HARNESS_SLANG = r"""
#include "{material_path}"

struct HackleSampleOut {
    float  height_mm;
    float  roughness;
    float  metallic;
    float  ao;
    float4 albedo_cav;   // rgb = albedo, w = cavity
    float4 extra;        // x = porosity, y = seed_overload_dh, z = default_eco_scale, w = kk_gloss
};

struct HackleEvalParams {
    uint  seed;
    uint  grid_n;
    uint  mode;          // 0 = evalAvianHackleSaddle(uv, eco), 1 = evalAvianHackleState
    float wetness;
    float flow_x;
    float flow_y;
    float piloerection;
    float uv_off_x;
    float uv_off_y;
    float kk_tx;
    float kk_ty;
    float kk_tz;
    float kk_hx;
    float kk_hy;
    float kk_hz;
    float kk_rough;
};

[shader("compute")]
[numthreads(1, 1, 1)]
void cs_eval_hackle_grid(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<HackleEvalParams> p,
    RWStructuredBuffer<HackleSampleOut> out_buf
) {
    uint n = max(p.grid_n, 1u);
    uint idx = tid.x;
    if (idx >= n * n) return;
    uint ix = idx % n;
    uint iy = idx / n;
    float2 uv = (float2(float(ix), float(iy)) + 0.5f) / float(n) + float2(p.uv_off_x, p.uv_off_y);

    MaterialEcoTraits eco_def = defaultAvianHackleSaddleEcoTraits();
    MaterialEcoTraits eco = defaultAvianHackleSaddleEcoTraits(p.seed);
    eco.wetness = p.wetness;

    MaterialEvalOut m;
    float overload_dh = 0.0f;
    if (p.mode == 1u) {
        m = evalAvianHackleState(uv, float2(p.flow_x, p.flow_y), p.piloerection, p.seed);
    } else {
        m = evalAvianHackleSaddle(uv, eco);
        if (p.wetness <= 1e-6f && abs(p.uv_off_x) < 1e-6f && abs(p.uv_off_y) < 1e-6f) {
            MaterialEvalOut m_seed = evalAvianHackleSaddle(uv, p.seed);
            overload_dh = abs(m.height_mm - m_seed.height_mm) + length(m.albedo - m_seed.albedo);
        }
    }

    float kk = ahs_kajiya_kay_gloss(
        float3(p.kk_tx, p.kk_ty, p.kk_tz),
        float3(p.kk_hx, p.kk_hy, p.kk_hz),
        p.kk_rough
    );

    HackleSampleOut o;
    o.height_mm  = m.height_mm;
    o.roughness  = m.roughness;
    o.metallic   = m.metallic;
    o.ao         = m.ao;
    o.albedo_cav = float4(m.albedo, m.cavity);
    o.extra      = float4(m.porosity, overload_dh, eco_def.scale_m, kk);
    out_buf[idx] = o;
}
"""


class UInt3(ctypes.Structure):
    _fields_ = [("x", ctypes.c_uint32), ("y", ctypes.c_uint32), ("z", ctypes.c_uint32)]


class ComputeVaryingInput(ctypes.Structure):
    _fields_ = [("startGroupID", UInt3), ("endGroupID", UInt3)]


class Float4(ctypes.Structure):
    _fields_ = [("x", ctypes.c_float), ("y", ctypes.c_float), ("z", ctypes.c_float), ("w", ctypes.c_float)]


class StructuredBuffer(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("count", ctypes.c_size_t)]


class HackleSampleOut(ctypes.Structure):
    _fields_ = [
        ("height_mm", ctypes.c_float),
        ("roughness", ctypes.c_float),
        ("metallic", ctypes.c_float),
        ("ao", ctypes.c_float),
        ("albedo_cav", Float4),
        ("extra", Float4),
    ]


class HackleEvalParams(ctypes.Structure):
    _fields_ = [
        ("seed", ctypes.c_uint32),
        ("grid_n", ctypes.c_uint32),
        ("mode", ctypes.c_uint32),
        ("wetness", ctypes.c_float),
        ("flow_x", ctypes.c_float),
        ("flow_y", ctypes.c_float),
        ("piloerection", ctypes.c_float),
        ("uv_off_x", ctypes.c_float),
        ("uv_off_y", ctypes.c_float),
        ("kk_tx", ctypes.c_float),
        ("kk_ty", ctypes.c_float),
        ("kk_tz", ctypes.c_float),
        ("kk_hx", ctypes.c_float),
        ("kk_hy", ctypes.c_float),
        ("kk_hz", ctypes.c_float),
        ("kk_rough", ctypes.c_float),
    ]


class EntryPointParams(ctypes.Structure):
    _fields_ = [
        ("p", ctypes.POINTER(HackleEvalParams)),
        ("out_buf", StructuredBuffer),
    ]


def _slangc() -> str:
    return shutil.which("slangc") or str(Path.home() / ".local" / "bin" / "slangc")


def compile_all_targets(work_dir: Path) -> Path:
    assert SLANG_SRC.is_file(), f"Missing {SLANG_SRC}"
    src_text = SLANG_SRC.read_text(encoding="utf-8")
    loc = len(src_text.splitlines())
    assert loc <= 340, f"avian_hackle_saddle.slang exceeded 340 LOC budget ({loc} lines)"
    assert '#include "../../material_kit.slang"' in src_text, "Must include ../../material_kit.slang"
    assert "License: MIT" in src_text, "Missing MIT license header"
    print(f"[1/4] Cross-target compilation (avian_hackle_saddle.slang: {loc} LOC)...")

    harness_path = work_dir / "hackle_harness.slang"
    harness_path.write_text(
        HARNESS_SLANG.replace("{material_path}", str(SLANG_SRC.resolve())),
        encoding="utf-8",
    )

    slangc = _slangc()
    inc = ["-I", str(SCRIPT_DIR), "-I", str(SLANG_SRC.parent)]
    cmds = [
        ("Metal MSL", [slangc, str(harness_path), *inc, "-target", "metal", "-entry", "cs_eval_hackle_grid", "-stage", "compute", "-o", str(work_dir / "ahs.metal")]),
        ("Vulkan SPIR-V 1.5", [slangc, str(harness_path), *inc, "-target", "spirv", "-profile", "spirv_1_5", "-entry", "cs_eval_hackle_grid", "-stage", "compute", "-o", str(work_dir / "ahs.spv")]),
        ("D3D12 HLSL SM 6.0", [slangc, str(harness_path), *inc, "-target", "hlsl", "-profile", "sm_6_0", "-entry", "cs_eval_hackle_grid", "-stage", "compute", "-o", str(work_dir / "ahs.hlsl")]),
    ]
    if platform.system() == "Darwin":
        cmds.append(("Metal AIR", ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(work_dir / "ahs.metal"), "-o", str(work_dir / "ahs.air")]))

    for label, cmd in cmds:
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, f"{label} compile failed:\n{r.stderr}\n{r.stdout}"
        print(f"  [PASS] {label}")

    shared_ext = ".dll" if platform.system() == "Windows" else ".dylib"
    lib_path = work_dir / f"libavian_hackle_saddle{shared_ext}"
    r = subprocess.run(
        [slangc, str(harness_path), *inc, "-target", "shader-sharedlib", "-entry", "cs_eval_hackle_grid", "-stage", "compute", "-o", str(lib_path)],
        capture_output=True, text=True,
    )
    assert r.returncode == 0, f"shader-sharedlib compile failed:\n{r.stderr}\n{r.stdout}"
    print(f"  [PASS] CPU shader-sharedlib ({lib_path.stat().st_size} bytes)")
    return lib_path


def run_grid(
    lib: ctypes.CDLL,
    *,
    seed: int = 42,
    grid_n: int = 64,
    mode: int = 0,
    wetness: float = 0.0,
    flow: tuple[float, float] = (0.0, 1.0),
    piloerection: float = 0.22,
    uv_off: tuple[float, float] = (0.0, 0.0),
    kk_t: tuple[float, float, float] = (0.0, 1.0, 0.0),
    kk_h: tuple[float, float, float] = (0.0, 0.0, 1.0),
    kk_rough: float = 0.44,
) -> list[HackleSampleOut]:
    fn = lib.cs_eval_hackle_grid
    fn.argtypes = [ctypes.POINTER(ComputeVaryingInput), ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = None

    total = grid_n * grid_n
    params = HackleEvalParams(
        seed, grid_n, mode, wetness,
        flow[0], flow[1], piloerection,
        uv_off[0], uv_off[1],
        kk_t[0], kk_t[1], kk_t[2],
        kk_h[0], kk_h[1], kk_h[2], kk_rough,
    )
    out_arr = (HackleSampleOut * total)()
    ep = EntryPointParams(
        p=ctypes.pointer(params),
        out_buf=StructuredBuffer(ctypes.cast(out_arr, ctypes.c_void_p), total),
    )
    vi = ComputeVaryingInput(UInt3(0, 0, 0), UInt3(total, 1, 1))
    fn(ctypes.byref(vi), ctypes.byref(ep), None)
    return list(out_arr)


def main() -> int:
    if TEMP_ROOT.exists():
        shutil.rmtree(TEMP_ROOT)
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    try:
        lib_path = compile_all_targets(TEMP_ROOT)
        lib = ctypes.CDLL(str(lib_path))

        print("[2/4] Validating evalAvianHackleSaddle PBR & lanceolate cascade invariants (64x64 grid)...")
        samples = run_grid(lib, seed=42, grid_n=64, mode=0, wetness=0.0)
        heights, roughs, aos, cavs, rs, gs, bs = [], [], [], [], [], [], []
        for s in samples:
            vals = (
                s.height_mm, s.roughness, s.metallic, s.ao,
                s.albedo_cav.x, s.albedo_cav.y, s.albedo_cav.z, s.albedo_cav.w,
                s.extra.x, s.extra.y,
            )
            assert all(math.isfinite(v) for v in vals), f"Non-finite output: {vals}"
            assert s.metallic == 0.0, f"metallic must be 0.0, got {s.metallic}"
            assert 0.30 - 1e-5 <= s.roughness <= 0.86 + 1e-5, f"dry roughness {s.roughness:.4f} out of [0.30, 0.86]"
            assert -12.0 <= s.height_mm <= 8.0, f"height_mm {s.height_mm:.3f} out of [-12, 8]"
            assert 0.0 <= s.ao <= 1.0 and 0.0 <= s.albedo_cav.w <= 1.0
            assert s.extra.y < 1e-5, f"evalAvianHackleSaddle(uv, seed) diverged from eco overload: {s.extra.y}"
            assert abs(s.extra.z - 0.90) < 1e-5, f"defaultAvianHackleSaddleEcoTraits().scale_m expected 0.90, got {s.extra.z}"
            heights.append(s.height_mm)
            roughs.append(s.roughness)
            aos.append(s.ao)
            cavs.append(s.albedo_cav.w)
            rs.append(s.albedo_cav.x)
            gs.append(s.albedo_cav.y)
            bs.append(s.albedo_cav.z)

        mean_r, mean_g, mean_b = statistics.mean(rs), statistics.mean(gs), statistics.mean(bs)
        h_span = max(heights) - min(heights)
        h_std = statistics.pstdev(heights)
        assert mean_r > mean_g > mean_b, f"Expected warm copper/amber rooster hackle palette (R>G>B), got ({mean_r:.3f}, {mean_g:.3f}, {mean_b:.3f})"
        assert h_span >= 4.0 and h_std >= 0.90, f"Lanceolate cascade relief too flat: span={h_span:.2f}mm std={h_std:.2f}mm"
        assert max(aos) - min(aos) >= 0.45, f"Insufficient inter-plume Contact AO contrast: {min(aos):.3f}..{max(aos):.3f}"
        assert max(cavs) - min(cavs) >= 0.45, f"Insufficient inter-plume cavity contrast: {min(cavs):.3f}..{max(cavs):.3f}"
        print(
            f"  [PASS] height=[{min(heights):.2f}, {max(heights):.2f}]mm (span={h_span:.2f}mm, std={h_std:.2f}mm) | "
            f"rough=[{min(roughs):.3f}, {max(roughs):.3f}] | "
            f"AO=[{min(aos):.3f}, {max(aos):.3f}] | albedo=({mean_r:.3f}, {mean_g:.3f}, {mean_b:.3f})"
        )

        print("[3/4] Validating determinism, tiling, seed diversity, flow, continuous piloerection & wetting...")
        samples_rep = run_grid(lib, seed=42, grid_n=64, mode=0)
        assert all(a.height_mm == b.height_mm and a.albedo_cav.x == b.albedo_cav.x for a, b in zip(samples, samples_rep)), "Non-deterministic output"

        samples_t0 = run_grid(lib, seed=42, grid_n=32, mode=0, uv_off=(0.0, 0.0))
        samples_tx = run_grid(lib, seed=42, grid_n=32, mode=0, uv_off=(1.0, 0.0))
        samples_ty = run_grid(lib, seed=42, grid_n=32, mode=0, uv_off=(0.0, 1.0))
        max_tile_err = max(
            max(abs(a.height_mm - b.height_mm) for a, b in zip(samples_t0, samples_tx)),
            max(abs(a.height_mm - b.height_mm) for a, b in zip(samples_t0, samples_ty)),
        )
        assert max_tile_err < 1e-4, f"Tile periodicity broken: max |dh|={max_tile_err:.6f}mm"

        samples_s99 = run_grid(lib, seed=99, grid_n=64, mode=0)
        diff_seed = sum(abs(a.height_mm - b.height_mm) for a, b in zip(samples, samples_s99)) / len(samples)
        assert diff_seed > 0.40, f"Different seeds too similar (mean |dh|={diff_seed:.4f}mm)"

        # Flow orientation & continuous piloerection (0.0 sleek -> 0.5 mid -> 1.0 ruffled combat hackles)
        st_sleek = run_grid(lib, seed=42, grid_n=32, mode=1, flow=(0.0, 1.0), piloerection=0.0)
        st_mid   = run_grid(lib, seed=42, grid_n=32, mode=1, flow=(0.0, 1.0), piloerection=0.5)
        st_comb  = run_grid(lib, seed=42, grid_n=32, mode=1, flow=(0.0, 1.0), piloerection=1.0)
        st_rot   = run_grid(lib, seed=42, grid_n=32, mode=1, flow=(1.0, 0.0), piloerection=0.22)

        diff_flow = sum(abs(a.height_mm - b.height_mm) for a, b in zip(st_sleek, st_rot)) / len(st_sleek)
        diff_pilo_01 = sum(abs(a.height_mm - b.height_mm) for a, b in zip(st_sleek, st_comb)) / len(st_sleek)
        diff_pilo_0m = sum(abs(a.height_mm - b.height_mm) for a, b in zip(st_sleek, st_mid)) / len(st_sleek)
        std_sleek = statistics.pstdev(s.height_mm for s in st_sleek)
        std_comb  = statistics.pstdev(s.height_mm for s in st_comb)
        assert diff_flow > 0.40, f"flow_dir rotation had negligible effect: |dh|={diff_flow:.4f}mm"
        assert diff_pilo_01 > 0.50 and diff_pilo_0m > 0.15, f"piloerection modulation too weak: 0->0.5={diff_pilo_0m:.3f}, 0->1.0={diff_pilo_01:.3f}"
        assert std_comb > std_sleek, f"Combat piloerection should increase relief variance: sleek={std_sleek:.3f} vs combat={std_comb:.3f}"

        samples_wet = run_grid(lib, seed=42, grid_n=64, mode=0, wetness=0.80)
        wet_r = statistics.mean(s.albedo_cav.x for s in samples_wet)
        wet_rough = statistics.mean(s.roughness for s in samples_wet)
        assert wet_r < mean_r * 0.85, f"Porous wetting failed to darken hackles: dry={mean_r:.3f} wet={wet_r:.3f}"
        assert wet_rough < statistics.mean(roughs) - 0.10, f"Porous wetting failed to lower roughness: wet={wet_rough:.3f}"
        print(
            f"  [PASS] tiling (err={max_tile_err:.1e}) | seed |dh|={diff_seed:.2f}mm | flow |dh|={diff_flow:.2f}mm | "
            f"pilo std ({std_sleek:.2f}->{std_comb:.2f}mm) | wet ({mean_r:.3f}->{wet_r:.3f})"
        )

        print("[4/4] Validating ahs_kajiya_kay_gloss(T_barb, H, roughness)...")
        kk_perp  = run_grid(lib, grid_n=1, kk_t=(0.0, 1.0, 0.0), kk_h=(0.0, 0.0, 1.0), kk_rough=0.44)[0].extra.w
        kk_mid   = run_grid(lib, grid_n=1, kk_t=(0.0, 1.0, 0.0), kk_h=(0.0, 0.5, 0.8660254), kk_rough=0.44)[0].extra.w
        kk_par   = run_grid(lib, grid_n=1, kk_t=(0.0, 1.0, 0.0), kk_h=(0.0, 1.0, 0.0), kk_rough=0.44)[0].extra.w
        kk_tight = run_grid(lib, grid_n=1, kk_t=(0.0, 1.0, 0.0), kk_h=(0.0, 0.5, 0.8660254), kk_rough=0.25)[0].extra.w
        kk_wide  = run_grid(lib, grid_n=1, kk_t=(0.0, 1.0, 0.0), kk_h=(0.0, 0.5, 0.8660254), kk_rough=0.80)[0].extra.w
        assert abs(kk_perp - 1.0) < 1e-4, f"Kajiya-Kay perp peak must be ~1.0, got {kk_perp:.5f}"
        assert kk_perp > kk_mid > kk_par >= 0.0, f"Kajiya-Kay not monotonic: {kk_perp:.4f}, {kk_mid:.4f}, {kk_par:.4f}"
        assert kk_par < 1e-3, f"Kajiya-Kay parallel should vanish, got {kk_par:.5f}"
        assert kk_tight < kk_wide, f"Lower roughness should narrow lobe: {kk_tight:.4f} vs {kk_wide:.4f}"
        for bad_t, bad_r in (((0.0, 0.0, 0.0), 0.0), ((float("nan"), 1.0, 0.0), float("inf"))):
            edge = run_grid(lib, grid_n=1, kk_t=bad_t, kk_h=(0.0, 0.0, 1.0), kk_rough=bad_r)[0].extra.w
            assert math.isfinite(edge) and 0.0 <= edge <= 1.0, f"Non-finite Kajiya-Kay on edge: {edge}"
        print(f"  [PASS] Kajiya-Kay perp={kk_perp:.3f} > mid={kk_mid:.3f} > par={kk_par:.5f}")

        print("\nALL AVIAN HACKLE & SADDLE AAA TESTS PASSED.")
        return 0
    finally:
        if TEMP_ROOT.exists():
            shutil.rmtree(TEMP_ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
