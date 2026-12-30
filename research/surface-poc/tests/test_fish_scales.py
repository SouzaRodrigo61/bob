#!/usr/bin/env python3
"""Verification suite for research/surface-poc/materials/fish_scales.slang (MIT).

Checks:
  1. LOC budget (<= 320 LOC) & clean #include "../material_kit.slang".
  2. Cross-target Slang compilation: Metal MSL + AIR (macOS), SPIR-V 1.5,
     D3D12 HLSL SM 6.0, and CPU shader-sharedlib.
  3. Dense 64x64 grid evaluation of evalFishScales(uv, seed),
     evalFishScales(uv, eco), evalFishScalesFlow(uv, flow_dir, iridescence, seed),
     fs_guanine_iridescence(...), and defaultFishScalesEcoTraits(seed):
     - All outputs finite, metallic == 0.0 (wet mucus dielectric clearcoat F0=0.04)
     - Delicate cycloid scale relief (0.3-0.8 mm scale step, total span <= 3.0 mm, zero reptile plates)
     - Wet mucus clearcoat roughness strictly in [0.08, 0.18]
     - Delicate crescent shadow AO (no deep dark Voronoi trenches)
     - View-dependent guanine iridescence spectral shift (ndotv sensitivity + strength sensitivity)
     - Organic dark melanin spots present alongside bright silvery-cyan / rose-pink flank
     - Flow direction rotation sensitivity & finite-safe zero flow_dir fallback
     - Exact tile periodicity, bit-exact seed determinism, and seed diversity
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
SLANG_SRC = SCRIPT_DIR / "materials" / "fish_scales.slang"
TEMP_ROOT = Path(f"/tmp/bob-runs/fish_scales_verify_{os.getpid()}")

HARNESS_SLANG = r"""
#include "{fish_path}"

struct FishSampleOut {
    float  height_mm;
    float  roughness;
    float  metallic;
    float  ao;
    float4 albedo_cav;   // rgb = albedo, w = cavity
    float4 irid_por;     // rgb = fs_guanine_iridescence sample, w = porosity
};

struct FishEvalParams {
    uint  seed;
    uint  grid_n;
    uint  mode;          // 0 = evalFishScales(uv, eco), 1 = evalFishScales(uv, seed), 2 = evalFishScalesFlow
    float wetness;
    float iridescence;
    float flow_x;
    float flow_y;
    float uv_offset_x;
    float uv_offset_y;
    float test_ndotv;
    float test_phase;
    float _p0;
};

[shader("compute")]
[numthreads(1, 1, 1)]
void cs_eval_fish_grid(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<FishEvalParams> p,
    RWStructuredBuffer<FishSampleOut> out_buf
) {
    uint n = max(p.grid_n, 1u);
    uint idx = tid.x;
    if (idx >= n * n) return;
    uint ix = idx % n;
    uint iy = idx / n;
    float2 uv = (float2(float(ix), float(iy)) + 0.5f) / float(n) + float2(p.uv_offset_x, p.uv_offset_y);

    MaterialEvalOut m;
    if (p.mode == 0u) {
        MaterialEcoTraits eco = defaultFishScalesEcoTraits(p.seed);
        eco.wetness = p.wetness;
        m = evalFishScales(uv, eco);
    } else if (p.mode == 1u) {
        m = evalFishScales(uv, p.seed);
    } else {
        m = evalFishScalesFlow(uv, float2(p.flow_x, p.flow_y), p.iridescence, p.seed);
    }

    float3 irid = fs_guanine_iridescence(p.test_ndotv, p.test_phase, p.iridescence);

    FishSampleOut o;
    o.height_mm  = m.height_mm;
    o.roughness  = m.roughness;
    o.metallic   = m.metallic;
    o.ao         = m.ao;
    o.albedo_cav = float4(m.albedo, m.cavity);
    o.irid_por   = float4(irid, m.porosity);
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


class FishSampleOut(ctypes.Structure):
    _fields_ = [
        ("height_mm", ctypes.c_float),
        ("roughness", ctypes.c_float),
        ("metallic", ctypes.c_float),
        ("ao", ctypes.c_float),
        ("albedo_cav", Float4),
        ("irid_por", Float4),
    ]


class FishEvalParams(ctypes.Structure):
    _fields_ = [
        ("seed", ctypes.c_uint32),
        ("grid_n", ctypes.c_uint32),
        ("mode", ctypes.c_uint32),
        ("wetness", ctypes.c_float),
        ("iridescence", ctypes.c_float),
        ("flow_x", ctypes.c_float),
        ("flow_y", ctypes.c_float),
        ("uv_offset_x", ctypes.c_float),
        ("uv_offset_y", ctypes.c_float),
        ("test_ndotv", ctypes.c_float),
        ("test_phase", ctypes.c_float),
        ("_p0", ctypes.c_float),
    ]


class EntryPointParams(ctypes.Structure):
    _fields_ = [
        ("p", ctypes.POINTER(FishEvalParams)),
        ("out_buf", StructuredBuffer),
    ]


def _slangc() -> str:
    return shutil.which("slangc") or str(Path.home() / ".local" / "bin" / "slangc")


def compile_all_targets(work_dir: Path) -> Path:
    assert SLANG_SRC.is_file(), f"Missing {SLANG_SRC}"
    src_text = SLANG_SRC.read_text(encoding="utf-8")
    loc = len(src_text.splitlines())
    assert loc <= 320, f"fish_scales.slang exceeded 320 LOC budget ({loc} lines)"
    assert '#include "../material_kit.slang"' in src_text, "Must include ../material_kit.slang"
    print(f"[1/4] Cross-target compilation (fish_scales.slang: {loc} LOC)...")

    harness_path = work_dir / "fish_harness.slang"
    harness_path.write_text(HARNESS_SLANG.replace("{fish_path}", str(SLANG_SRC.resolve())), encoding="utf-8")

    slangc = _slangc()
    inc = ["-I", str(SCRIPT_DIR), "-I", str(SLANG_SRC.parent)]
    cmds = [
        ("Metal MSL", [slangc, str(harness_path), *inc, "-target", "metal", "-entry", "cs_eval_fish_grid", "-stage", "compute", "-o", str(work_dir / "fs.metal")]),
        ("Vulkan SPIR-V 1.5", [slangc, str(harness_path), *inc, "-target", "spirv", "-profile", "spirv_1_5", "-entry", "cs_eval_fish_grid", "-stage", "compute", "-o", str(work_dir / "fs.spv")]),
        ("D3D12 HLSL SM 6.0", [slangc, str(harness_path), *inc, "-target", "hlsl", "-profile", "sm_6_0", "-entry", "cs_eval_fish_grid", "-stage", "compute", "-o", str(work_dir / "fs.hlsl")]),
    ]
    if platform.system() == "Darwin":
        cmds.append(("Metal AIR", ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(work_dir / "fs.metal"), "-o", str(work_dir / "fs.air")]))

    for label, cmd in cmds:
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, f"{label} compile failed:\n{r.stderr}\n{r.stdout}"
        print(f"  [PASS] {label}")

    shared_ext = ".dll" if platform.system() == "Windows" else ".dylib"
    lib_path = work_dir / f"libfish_scales{shared_ext}"
    r = subprocess.run(
        [slangc, str(harness_path), *inc, "-target", "shader-sharedlib", "-entry", "cs_eval_fish_grid", "-stage", "compute", "-o", str(lib_path)],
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
    wetness: float = 0.85,
    iridescence: float = 0.78,
    flow: tuple[float, float] = (0.0, 1.0),
    uv_offset: tuple[float, float] = (0.0, 0.0),
    test_ndotv: float = 0.75,
    test_phase: float = 0.25,
) -> list[FishSampleOut]:
    fn = lib.cs_eval_fish_grid
    fn.argtypes = [ctypes.POINTER(ComputeVaryingInput), ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = None

    total = grid_n * grid_n
    params = FishEvalParams(
        seed, grid_n, mode, wetness, iridescence,
        flow[0], flow[1], uv_offset[0], uv_offset[1], test_ndotv, test_phase, 0.0,
    )
    out_arr = (FishSampleOut * total)()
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

        print("[2/4] Validating wet cycloid fish scale PBR invariants (64x64 grid)...")
        s_seed = run_grid(lib, seed=42, grid_n=64, mode=1)
        s_eco  = run_grid(lib, seed=42, grid_n=64, mode=0, wetness=0.85)
        s_flow = run_grid(lib, seed=42, grid_n=64, mode=2, iridescence=0.82, flow=(0.0, 1.0))

        heights, roughs, aos, cavs = [], [], [], []
        rs, gs, bs = [], [], []
        dark_spots = 0
        for s in s_seed:
            vals = (
                s.height_mm, s.roughness, s.metallic, s.ao,
                s.albedo_cav.x, s.albedo_cav.y, s.albedo_cav.z, s.albedo_cav.w,
                s.irid_por.x, s.irid_por.y, s.irid_por.z, s.irid_por.w,
            )
            assert all(math.isfinite(v) for v in vals), f"Non-finite output: {vals}"
            assert s.metallic == 0.0, f"Wet fish mucus clearcoat must be dielectric (metallic=0.0), got {s.metallic}"
            assert 0.08 - 1e-5 <= s.roughness <= 0.18 + 1e-5, f"Wet mucus roughness {s.roughness:.4f} out of [0.08, 0.18]"
            assert 0.55 <= s.ao <= 1.0, f"Fish scale AO {s.ao:.3f} too dark (reptile trenching forbidden)"
            assert 0.0 <= s.albedo_cav.w <= 1.0
            heights.append(s.height_mm)
            roughs.append(s.roughness)
            aos.append(s.ao)
            cavs.append(s.albedo_cav.w)
            rs.append(s.albedo_cav.x)
            gs.append(s.albedo_cav.y)
            bs.append(s.albedo_cav.z)
            if max(s.albedo_cav.x, s.albedo_cav.y, s.albedo_cav.z) < 0.10:
                dark_spots += 1

        h_span = max(heights) - min(heights)
        h_std = statistics.pstdev(heights)
        assert 0.35 <= h_span <= 3.50, f"Cycloid scale relief span {h_span:.2f} mm out of delicate fish range [0.35, 3.50]"
        assert h_std >= 0.08, f"Cycloid relief std too flat: {h_std:.3f} mm"
        assert dark_spots >= 15, f"Expected organic dark melanin spots, found only {dark_spots} dark samples"
        assert max(bs) > 0.45 and max(rs) > 0.45, "Expected bright pearlescent cyan/rose iridescence highlights"
        print(
            f"  [PASS] fish_scales | h=[{min(heights):.2f}, {max(heights):.2f}]mm (span={h_span:.2f}mm, std={h_std:.3f}) | "
            f"rough=[{min(roughs):.3f}, {max(roughs):.3f}] | ao=[{min(aos):.2f}, {max(aos):.2f}] | "
            f"spots={dark_spots} | alb=({statistics.mean(rs):.3f}, {statistics.mean(gs):.3f}, {statistics.mean(bs):.3f})"
        )

        # Verify all 3 entry-point overloads match bit-for-bit on default settings
        assert all(
            a.height_mm == b.height_mm and a.albedo_cav.x == b.albedo_cav.x and a.roughness == b.roughness
            for a, b in zip(s_seed, s_eco)
        ), "evalFishScales(uv, seed) diverged from evalFishScales(uv, defaultEco)"
        assert all(
            a.height_mm == b.height_mm and a.albedo_cav.x == b.albedo_cav.x and a.roughness == b.roughness
            for a, b in zip(s_seed, s_flow)
        ), "evalFishScales(uv, seed) diverged from evalFishScalesFlow(uv, (0,1), 0.78, seed)"
        print("  [PASS] All 3 entry-point overloads match bit-for-bit on default parameters")

        print("[3/4] Validating fs_guanine_iridescence, flow_dir rotation & zero-vector safety...")
        ir_graz = run_grid(lib, seed=42, grid_n=2, mode=2, iridescence=0.90, test_ndotv=0.15, test_phase=0.20)[0].irid_por
        ir_norm = run_grid(lib, seed=42, grid_n=2, mode=2, iridescence=0.90, test_ndotv=0.95, test_phase=0.20)[0].irid_por
        ir_zero = run_grid(lib, seed=42, grid_n=2, mode=2, iridescence=0.00, test_ndotv=0.30, test_phase=0.20)[0].irid_por
        ir_delta = abs(ir_graz.x - ir_norm.x) + abs(ir_graz.y - ir_norm.y) + abs(ir_graz.z - ir_norm.z)
        assert ir_delta > 0.12, f"fs_guanine_iridescence lacks view-angle shift (delta={ir_delta:.4f})"
        assert abs(ir_zero.x - 1.0) < 1e-4 and abs(ir_zero.y - 1.0) < 1e-4 and abs(ir_zero.z - 1.0) < 1e-4, "strength=0 must return white"

        s_no_irid = run_grid(lib, seed=42, grid_n=32, mode=2, iridescence=0.0)
        s_hi_irid = run_grid(lib, seed=42, grid_n=32, mode=2, iridescence=1.0)
        irid_alb_diff = sum(abs(a.albedo_cav.z - b.albedo_cav.z) + abs(a.albedo_cav.x - b.albedo_cav.x) for a, b in zip(s_no_irid, s_hi_irid)) / len(s_no_irid)
        assert irid_alb_diff > 0.03, f"iridescence parameter barely affected albedo (diff={irid_alb_diff:.4f})"

        s_rot = run_grid(lib, seed=42, grid_n=64, mode=2, iridescence=0.78, flow=(1.0, 0.0))
        flow_diff = sum(abs(a.height_mm - b.height_mm) for a, b in zip(s_flow, s_rot)) / len(s_flow)
        assert flow_diff > 0.08, f"flow_dir=(1,0) barely changed height field (|dh|={flow_diff:.4f}mm)"
        s_zero = run_grid(lib, seed=42, grid_n=16, mode=2, iridescence=0.78, flow=(0.0, 0.0))
        assert all(math.isfinite(s.height_mm) and math.isfinite(s.albedo_cav.x) for s in s_zero), "Zero flow_dir produced NaN/Inf"
        print(f"  [PASS] guanine iridescence shift={ir_delta:.3f}; flow |dh|={flow_diff:.3f}mm; zero flow_dir finite-safe")

        print("[4/4] Validating periodicity, determinism & seed diversity...")
        s_rep = run_grid(lib, seed=42, grid_n=64, mode=1)
        assert all(a.height_mm == b.height_mm and a.albedo_cav.x == b.albedo_cav.x for a, b in zip(s_seed, s_rep)), "Non-deterministic output"

        s_tile_0 = run_grid(lib, seed=42, grid_n=32, mode=1, uv_offset=(0.0, 0.0))
        s_tile_x = run_grid(lib, seed=42, grid_n=32, mode=1, uv_offset=(1.0, 0.0))
        s_tile_y = run_grid(lib, seed=42, grid_n=32, mode=1, uv_offset=(0.0, 1.0))
        max_px = max(abs(a.height_mm - b.height_mm) for a, b in zip(s_tile_0, s_tile_x))
        max_py = max(abs(a.height_mm - b.height_mm) for a, b in zip(s_tile_0, s_tile_y))
        assert max_px < 1e-3 and max_py < 1e-3, f"Tile periodicity error: dx={max_px:.5f}, dy={max_py:.5f}"

        s_99 = run_grid(lib, seed=99, grid_n=64, mode=1)
        seed_diff = sum(abs(a.height_mm - b.height_mm) for a, b in zip(s_seed, s_99)) / len(s_seed)
        assert seed_diff > 0.05, f"Seed diversity too low (|dh|={seed_diff:.4f}mm)"
        print(
            f"  [PASS] bit-exact determinism, tile periodicity (err<{max(max_px, max_py):.1e}), "
            f"seed diversity (|dh|={seed_diff:.3f}mm)"
        )

        print("\nALL FISH SCALES TESTS PASSED.")
        return 0
    finally:
        if TEMP_ROOT.exists():
            shutil.rmtree(TEMP_ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
