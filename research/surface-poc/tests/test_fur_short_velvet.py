#!/usr/bin/env python3
"""Verification suite for research/surface-poc/materials/fur_short_velvet.slang (MIT).

Checks:
  1. LOC budget (<= 340 LOC), MIT header, #include "../material_kit.slang", and all required exports.
  2. Cross-target Slang compilation: Metal MSL + AIR (macOS), SPIR-V 1.5,
     D3D12 HLSL SM 6.0, and CPU shader-sharedlib.
  3. Mode 0 (Feline Short Velvet) 64x64 grid PBR invariants:
     - All outputs finite, metallic == 0.0
     - Low sleek height variation (0.8-2.0 mm range, ZERO deep clumped gaps)
     - High continuous AO (sleek velvet has no deep black clump valleys)
     - Organic feline rosette/spotted melanin contrast (warm golden-ochre + dark spots)
  4. Mode 1 (Equine/Cervid Glossy Short Coat) 64x64 grid PBR invariants:
     - Warm bay/chestnut coat palette, stronger gloss (lower mean roughness than feline velvet)
     - Distinct from Mode 0, tight directional alignment with zero clumping
  5. Continuous piloerection [0.0 -> 0.5 -> 1.0]:
     - Monotonically increases height relief std and lowers mean AO (exposes deeper dark roots)
  6. Flow direction rotation, exact tile periodicity, bit-exact determinism, seed diversity,
     and porous wetting response.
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
SLANG_SRC = SCRIPT_DIR / "materials" / "fur_short_velvet.slang"
TEMP_ROOT = Path(f"/tmp/bob-runs/fur_short_velvet_verify_{os.getpid()}")

HARNESS_SLANG = r"""
#include "{fur_short_velvet_path}"

struct FurShortSampleOut {
    float  height_mm;
    float  roughness;
    float  metallic;
    float  ao;
    float4 albedo_cav;   // rgb = albedo, w = cavity
    float4 extra;        // x = porosity
};

struct FurShortEvalParams {
    uint  seed;
    uint  grid_n;
    uint  mode;          // 0=evalFurShortVelvet(uv,eco), 1=evalFurShortVelvet(uv,seed), 2=evalFurShortCoat
    uint  coat_type;     // 0=feline velvet, 1=equine glossy
    float piloerection;
    float wetness;
    float flow_x;
    float flow_y;
    float uv_offset_x;
    float uv_offset_y;
    float _pad0;
    float _pad1;
};

[shader("compute")]
[numthreads(1, 1, 1)]
void cs_eval_fur_short_grid(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<FurShortEvalParams> p,
    RWStructuredBuffer<FurShortSampleOut> out_buf
) {
    uint n = max(p.grid_n, 1u);
    uint idx = tid.x;
    if (idx >= n * n) return;
    uint ix = idx % n;
    uint iy = idx / n;
    float2 uv = (float2(float(ix), float(iy)) + 0.5f) / float(n) + float2(p.uv_offset_x, p.uv_offset_y);

    MaterialEvalOut m;
    if (p.mode == 1u) {
        m = evalFurShortVelvet(uv, p.seed);
    } else if (p.mode == 2u) {
        m = evalFurShortCoat(uv, float2(p.flow_x, p.flow_y), p.coat_type, p.piloerection, p.seed);
    } else {
        MaterialEcoTraits eco = defaultFurShortVelvetEcoTraits();
        eco.seed = p.seed;
        eco.wetness = p.wetness;
        m = evalFurShortVelvet(uv, eco);
    }

    FurShortSampleOut o;
    o.height_mm  = m.height_mm;
    o.roughness  = m.roughness;
    o.metallic   = m.metallic;
    o.ao         = m.ao;
    o.albedo_cav = float4(m.albedo, m.cavity);
    o.extra      = float4(m.porosity, 0.0f, 0.0f, 0.0f);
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


class FurShortSampleOut(ctypes.Structure):
    _fields_ = [
        ("height_mm", ctypes.c_float),
        ("roughness", ctypes.c_float),
        ("metallic", ctypes.c_float),
        ("ao", ctypes.c_float),
        ("albedo_cav", Float4),
        ("extra", Float4),
    ]


class FurShortEvalParams(ctypes.Structure):
    _fields_ = [
        ("seed", ctypes.c_uint32),
        ("grid_n", ctypes.c_uint32),
        ("mode", ctypes.c_uint32),
        ("coat_type", ctypes.c_uint32),
        ("piloerection", ctypes.c_float),
        ("wetness", ctypes.c_float),
        ("flow_x", ctypes.c_float),
        ("flow_y", ctypes.c_float),
        ("uv_offset_x", ctypes.c_float),
        ("uv_offset_y", ctypes.c_float),
        ("_pad0", ctypes.c_float),
        ("_pad1", ctypes.c_float),
    ]


class EntryPointParams(ctypes.Structure):
    _fields_ = [
        ("p", ctypes.POINTER(FurShortEvalParams)),
        ("out_buf", StructuredBuffer),
    ]


def _slangc() -> str:
    return shutil.which("slangc") or str(Path.home() / ".local" / "bin" / "slangc")


def compile_all_targets(work_dir: Path) -> Path:
    assert SLANG_SRC.is_file(), f"Missing {SLANG_SRC}"
    src_text = SLANG_SRC.read_text(encoding="utf-8")
    loc = len(src_text.splitlines())
    assert loc <= 340, f"fur_short_velvet.slang exceeded 340 LOC budget ({loc} lines)"
    assert '#include "../material_kit.slang"' in src_text, "Must include ../material_kit.slang"
    for sym in (
        "evalFurShortVelvet(",
        "evalFurShortCoat(",
        "defaultFurShortVelvetEcoTraits(",
    ):
        assert sym in src_text, f"Missing required exported symbol: {sym}"
    print(f"[1/6] Cross-target compilation (fur_short_velvet.slang: {loc} LOC)...")

    harness_path = work_dir / "fur_short_velvet_harness.slang"
    harness_path.write_text(
        HARNESS_SLANG.replace("{fur_short_velvet_path}", str(SLANG_SRC.resolve())),
        encoding="utf-8",
    )

    slangc = _slangc()
    inc = ["-I", str(SCRIPT_DIR), "-I", str(SLANG_SRC.parent)]
    cmds = [
        ("Metal MSL", [slangc, str(harness_path), *inc, "-target", "metal", "-entry", "cs_eval_fur_short_grid", "-stage", "compute", "-o", str(work_dir / "fsv.metal")]),
        ("Vulkan SPIR-V 1.5", [slangc, str(harness_path), *inc, "-target", "spirv", "-profile", "spirv_1_5", "-entry", "cs_eval_fur_short_grid", "-stage", "compute", "-o", str(work_dir / "fsv.spv")]),
        ("D3D12 HLSL SM 6.0", [slangc, str(harness_path), *inc, "-target", "hlsl", "-profile", "sm_6_0", "-entry", "cs_eval_fur_short_grid", "-stage", "compute", "-o", str(work_dir / "fsv.hlsl")]),
    ]
    if platform.system() == "Darwin":
        cmds.append(("Metal AIR", ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(work_dir / "fsv.metal"), "-o", str(work_dir / "fsv.air")]))

    for label, cmd in cmds:
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, f"{label} compile failed:\n{r.stderr}\n{r.stdout}"
        print(f"  [PASS] {label}")

    shared_ext = ".dll" if platform.system() == "Windows" else ".dylib"
    lib_path = work_dir / f"libfur_short_velvet{shared_ext}"
    r = subprocess.run(
        [slangc, str(harness_path), *inc, "-target", "shader-sharedlib", "-entry", "cs_eval_fur_short_grid", "-stage", "compute", "-o", str(lib_path)],
        capture_output=True, text=True,
    )
    assert r.returncode == 0, f"shader-sharedlib compile failed:\n{r.stderr}\n{r.stdout}"
    print(f"  [PASS] CPU shader-sharedlib ({lib_path.stat().st_size} bytes)")
    return lib_path


def run_grid(
    lib: ctypes.CDLL,
    seed: int = 42,
    grid_n: int = 64,
    mode: int = 0,
    coat_type: int = 0,
    piloerection: float = 0.0,
    wetness: float = 0.0,
    flow: tuple[float, float] = (0.0, 1.0),
    uv_offset: tuple[float, float] = (0.0, 0.0),
) -> list[FurShortSampleOut]:
    fn = lib.cs_eval_fur_short_grid
    fn.argtypes = [ctypes.POINTER(ComputeVaryingInput), ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = None

    total = grid_n * grid_n
    params = FurShortEvalParams(
        seed, grid_n, mode, coat_type,
        piloerection, wetness,
        flow[0], flow[1],
        uv_offset[0], uv_offset[1],
        0.0, 0.0,
    )
    out_arr = (FurShortSampleOut * total)()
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

        print("[2/6] Validating Mode 0 Feline Short Velvet PBR invariants (64x64 grid)...")
        feline = run_grid(lib, seed=42, grid_n=64, mode=0, wetness=0.0)
        feline_seed = run_grid(lib, seed=42, grid_n=64, mode=1, wetness=0.0)
        assert all(
            a.height_mm == b.height_mm and a.albedo_cav.x == b.albedo_cav.x
            for a, b in zip(feline, feline_seed)
        ), "evalFurShortVelvet(uv, seed) and evalFurShortVelvet(uv, defaultEco(seed)) mismatch"

        heights, roughs, aos = [], [], []
        rs, gs, bs = [], [], []
        for s in feline:
            vals = (
                s.height_mm, s.roughness, s.metallic, s.ao,
                s.albedo_cav.x, s.albedo_cav.y, s.albedo_cav.z, s.albedo_cav.w,
                s.extra.x,
            )
            assert all(math.isfinite(v) for v in vals), f"Non-finite output: {vals}"
            assert s.metallic == 0.0, f"metallic must be 0.0, got {s.metallic}"
            assert 0.40 <= s.roughness <= 0.92, f"feline dry roughness {s.roughness:.4f} out of [0.40, 0.92]"
            assert -2.5 <= s.height_mm <= 2.5, f"sleek height_mm {s.height_mm:.3f} too chunky for short velvet"
            assert s.ao >= 0.60, f"sleek velvet AO {s.ao:.3f} too low (indicates unwanted coarse dark gaps)"
            heights.append(s.height_mm)
            roughs.append(s.roughness)
            aos.append(s.ao)
            rs.append(s.albedo_cav.x)
            gs.append(s.albedo_cav.y)
            bs.append(s.albedo_cav.z)

        h_span = max(heights) - min(heights)
        mean_r, mean_g, mean_b = statistics.mean(rs), statistics.mean(gs), statistics.mean(bs)
        feline_mean_rough = statistics.mean(roughs)
        assert 0.50 <= h_span <= 2.50, f"Feline short velvet height span {h_span:.2f}mm out of sleek range [0.5, 2.5]"
        assert mean_r > mean_g > mean_b, f"Expected warm golden feline palette (R>G>B), got ({mean_r:.3f}, {mean_g:.3f}, {mean_b:.3f})"
        assert max(rs) - min(rs) >= 0.30, f"Insufficient rosette/spot melanin contrast: {min(rs):.3f}..{max(rs):.3f}"
        dark_frac = sum(1 for r in rs if r < 0.08) / len(rs)
        light_frac = sum(1 for r in rs if r > 0.25) / len(rs)
        assert 0.08 <= dark_frac <= 0.55, f"Unexpected dark rosette fraction: {dark_frac:.2%}"
        assert light_frac >= 0.30, f"Unexpected golden coat fraction: {light_frac:.2%}"
        print(
            f"  [PASS] span={h_span:.2f}mm | rough={feline_mean_rough:.3f} | ao=[{min(aos):.2f},{max(aos):.2f}] | "
            f"albedo=({mean_r:.3f},{mean_g:.3f},{mean_b:.3f}) | dark_spots={dark_frac:.1%}"
        )

        print("[3/6] Validating Mode 1 Equine/Cervid Glossy Short Coat...")
        equine = run_grid(lib, seed=42, grid_n=64, mode=2, coat_type=1, piloerection=0.0)
        eq_h = [s.height_mm for s in equine]
        eq_r = [s.roughness for s in equine]
        eq_alb_r = statistics.mean(s.albedo_cav.x for s in equine)
        eq_alb_g = statistics.mean(s.albedo_cav.y for s in equine)
        eq_alb_b = statistics.mean(s.albedo_cav.z for s in equine)
        eq_mean_rough = statistics.mean(eq_r)
        assert all(math.isfinite(s.height_mm) and s.metallic == 0.0 for s in equine)
        assert eq_alb_r > eq_alb_g > eq_alb_b, f"Expected warm bay/chestnut equine coat, got ({eq_alb_r:.3f},{eq_alb_g:.3f},{eq_alb_b:.3f})"
        assert eq_mean_rough < feline_mean_rough - 0.08, (
            f"Equine glossy coat should be smoother than feline velvet: equine={eq_mean_rough:.3f}, feline={feline_mean_rough:.3f}"
        )
        assert max(eq_h) - min(eq_h) <= 2.20, f"Equine coat height span too chunky: {max(eq_h)-min(eq_h):.2f}mm"
        print(
            f"  [PASS] span={max(eq_h)-min(eq_h):.2f}mm | rough={eq_mean_rough:.3f} (< feline {feline_mean_rough:.3f}) | "
            f"albedo=({eq_alb_r:.3f},{eq_alb_g:.3f},{eq_alb_b:.3f})"
        )

        print("[4/6] Validating continuous piloerection (0.0 -> 0.5 -> 1.0)...")
        p0 = run_grid(lib, seed=42, grid_n=48, mode=2, coat_type=0, piloerection=0.0)
        p5 = run_grid(lib, seed=42, grid_n=48, mode=2, coat_type=0, piloerection=0.5)
        p1 = run_grid(lib, seed=42, grid_n=48, mode=2, coat_type=0, piloerection=1.0)
        std0 = statistics.pstdev(s.height_mm for s in p0)
        std5 = statistics.pstdev(s.height_mm for s in p5)
        std1 = statistics.pstdev(s.height_mm for s in p1)
        ao0 = statistics.mean(s.ao for s in p0)
        ao5 = statistics.mean(s.ao for s in p5)
        ao1 = statistics.mean(s.ao for s in p1)
        assert std0 < std5 < std1, f"Piloerection must raise height std monotonically: {std0:.3f}, {std5:.3f}, {std1:.3f}"
        assert ao0 > ao5 > ao1, f"Piloerection must reveal deeper roots (lower AO): {ao0:.3f}, {ao5:.3f}, {ao1:.3f}"
        print(f"  [PASS] height_std: {std0:.3f} -> {std5:.3f} -> {std1:.3f}mm | mean_ao: {ao0:.3f} -> {ao5:.3f} -> {ao1:.3f}")

        print("[5/6] Validating flow_dir rotation & edge-case safety...")
        fy = run_grid(lib, seed=42, grid_n=32, mode=2, coat_type=0, piloerection=0.0, flow=(0.0, 1.0))
        fx = run_grid(lib, seed=42, grid_n=32, mode=2, coat_type=0, piloerection=0.0, flow=(1.0, 0.0))
        fzero = run_grid(lib, seed=42, grid_n=16, mode=2, coat_type=0, piloerection=float("nan"), flow=(0.0, 0.0))
        assert all(math.isfinite(s.height_mm) and math.isfinite(s.albedo_cav.x) for s in fzero), "Zero flow / NaN pilo must be finite-safe"
        diff_dir = sum(abs(a.albedo_cav.x - b.albedo_cav.x) for a, b in zip(fy, fx)) / len(fy)
        assert diff_dir > 0.04, f"flow_dir rotation had negligible effect (mean |dR|={diff_dir:.4f})"
        print(f"  [PASS] flow_dir delta={diff_dir:.3f} | zero-flow & NaN pilo finite-safe")

        print("[6/6] Validating periodicity, determinism, seed diversity & porous wetting...")
        feline_rep = run_grid(lib, seed=42, grid_n=64, mode=0, wetness=0.0)
        assert all(a.height_mm == b.height_mm and a.albedo_cav.x == b.albedo_cav.x for a, b in zip(feline, feline_rep)), "Non-deterministic output"

        t0 = run_grid(lib, seed=42, grid_n=32, mode=0, uv_offset=(0.0, 0.0))
        tx = run_grid(lib, seed=42, grid_n=32, mode=0, uv_offset=(1.0, 0.0))
        ty = run_grid(lib, seed=42, grid_n=32, mode=0, uv_offset=(0.0, 1.0))
        err_x = max(abs(a.height_mm - b.height_mm) + abs(a.albedo_cav.x - b.albedo_cav.x) for a, b in zip(t0, tx))
        err_y = max(abs(a.height_mm - b.height_mm) + abs(a.albedo_cav.x - b.albedo_cav.x) for a, b in zip(t0, ty))
        assert err_x < 1e-3 and err_y < 1e-3, f"Tile periodicity broken: err_x={err_x}, err_y={err_y}"

        s99 = run_grid(lib, seed=99, grid_n=64, mode=0, wetness=0.0)
        diff_seed = sum(abs(a.albedo_cav.x - b.albedo_cav.x) for a, b in zip(feline, s99)) / len(feline)
        assert diff_seed > 0.04, f"Different seeds too similar (mean |dR|={diff_seed:.4f})"

        wet = run_grid(lib, seed=42, grid_n=64, mode=0, wetness=0.80)
        wet_r = statistics.mean(s.albedo_cav.x for s in wet)
        wet_rough = statistics.mean(s.roughness for s in wet)
        assert wet_r < mean_r * 0.78, f"Porous wetting failed to darken coat: dry={mean_r:.3f}, wet={wet_r:.3f}"
        assert wet_rough < feline_mean_rough - 0.15, f"Porous wetting failed to lower roughness: wet={wet_rough:.3f}"
        print(f"  [PASS] periodicity (err<1e-3), determinism, seed diversity (|dR|={diff_seed:.3f}), wet darken ({mean_r:.3f}->{wet_r:.3f})")

        print("\nALL SLEEK SHORT MAMMAL COAT (FELINE VELVET & EQUINE GLOSS) TESTS PASSED.")
        return 0
    finally:
        if TEMP_ROOT.exists():
            shutil.rmtree(TEMP_ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
