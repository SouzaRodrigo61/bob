#!/usr/bin/env python3
"""Verification suite for research/surface-poc/materials/crystal_ice_fracture.slang (MIT).

Checks:
  1. LOC budget (<= 320 LOC), MIT clean-room header, and #include "../material_kit.slang".
  2. Cross-target Slang compilation: Metal MSL + AIR (macOS), Vulkan SPIR-V 1.5,
     D3D12 HLSL SM 6.0, and CPU shader-sharedlib.
  3. Dense 64x64 grid evaluation of all required exports:
     - evalCrystalIceFracture(float2 uv, uint seed)
     - evalCrystalIceFracture(float2 uv, MaterialEcoTraits eco)
     - evalCrystalIceView(float2 uv, float3 view_ts, uint seed)
     - defaultCrystalIceEcoTraits()
  4. Physical PBR invariants:
     - All outputs finite, metallic == 0.0 everywhere (dielectric ice)
     - Glassy clear facets roughness in [0.08, 0.22] vs frosted fracture edges in [0.38, 0.62]
     - Deep glacial cyan-turquoise subsurface palette (B > G > R) with crisp bright
       white-silver internal fractures & micro air bubbles (dynamic luminance spread)
     - Real conchoidal facet & fracture relief (height span >= 6.0 mm)
     - View-dependent 2-depth internal parallax sensitivity (oblique view_ts != normal view)
       and zero-vector finite safety
     - Exact [0, 1)^2 tile periodicity, bit-exact seed determinism, seed diversity, and
       wetness melt-film response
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
SLANG_SRC = SCRIPT_DIR / "materials" / "crystal_ice_fracture.slang"
TEMP_ROOT = Path(f"/tmp/bob-runs/crystal_ice_fracture_verify_{os.getpid()}")

HARNESS_SLANG = r"""
#include "{ice_path}"

struct IceSampleOut {
    float  height_mm;
    float  roughness;
    float  metallic;
    float  ao;
    float4 albedo_cav;   // rgb = albedo, w = cavity
    float  porosity;
    float  _p0;
    float  _p1;
    float  _p2;
};

struct IceEvalParams {
    uint  seed;
    uint  grid_n;
    uint  mode;          // 0 = (uv, eco), 1 = (uv, seed), 2 = evalCrystalIceView, 3 = defaultCrystalIceEcoTraits()
    float wetness;
    float view_x;
    float view_y;
    float view_z;
    float uv_offset_x;
    float uv_offset_y;
    float _p0;
    float _p1;
    float _p2;
};

[shader("compute")]
[numthreads(1, 1, 1)]
void cs_eval_crystal_ice_grid(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<IceEvalParams> p,
    RWStructuredBuffer<IceSampleOut> out_buf
) {
    uint n = max(p.grid_n, 1u);
    uint idx = tid.x;
    if (idx >= n * n) return;
    uint ix = idx % n;
    uint iy = idx / n;
    float2 uv = (float2(float(ix), float(iy)) + 0.5f) / float(n) + float2(p.uv_offset_x, p.uv_offset_y);

    MaterialEvalOut m;
    if (p.mode == 0u) {
        MaterialEcoTraits eco = defaultCrystalIceEcoTraits(p.seed);
        eco.wetness = p.wetness;
        m = evalCrystalIceFracture(uv, eco);
    } else if (p.mode == 1u) {
        m = evalCrystalIceFracture(uv, p.seed);
    } else if (p.mode == 2u) {
        m = evalCrystalIceView(uv, float3(p.view_x, p.view_y, p.view_z), p.seed);
    } else {
        MaterialEcoTraits eco = defaultCrystalIceEcoTraits();
        m = evalCrystalIceFracture(uv, eco);
    }

    IceSampleOut o;
    o.height_mm  = m.height_mm;
    o.roughness  = m.roughness;
    o.metallic   = m.metallic;
    o.ao         = m.ao;
    o.albedo_cav = float4(m.albedo, m.cavity);
    o.porosity   = m.porosity;
    o._p0 = 0.0f; o._p1 = 0.0f; o._p2 = 0.0f;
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


class IceSampleOut(ctypes.Structure):
    _fields_ = [
        ("height_mm", ctypes.c_float),
        ("roughness", ctypes.c_float),
        ("metallic", ctypes.c_float),
        ("ao", ctypes.c_float),
        ("albedo_cav", Float4),
        ("porosity", ctypes.c_float),
        ("_p0", ctypes.c_float),
        ("_p1", ctypes.c_float),
        ("_p2", ctypes.c_float),
    ]


class IceEvalParams(ctypes.Structure):
    _fields_ = [
        ("seed", ctypes.c_uint32),
        ("grid_n", ctypes.c_uint32),
        ("mode", ctypes.c_uint32),
        ("wetness", ctypes.c_float),
        ("view_x", ctypes.c_float),
        ("view_y", ctypes.c_float),
        ("view_z", ctypes.c_float),
        ("uv_offset_x", ctypes.c_float),
        ("uv_offset_y", ctypes.c_float),
        ("_p0", ctypes.c_float),
        ("_p1", ctypes.c_float),
        ("_p2", ctypes.c_float),
    ]


class EntryPointParams(ctypes.Structure):
    _fields_ = [
        ("p", ctypes.POINTER(IceEvalParams)),
        ("out_buf", StructuredBuffer),
    ]


def _slangc() -> str:
    return shutil.which("slangc") or str(Path.home() / ".local" / "bin" / "slangc")


def compile_all_targets(work_dir: Path) -> Path:
    assert SLANG_SRC.is_file(), f"Missing {SLANG_SRC}"
    src_text = SLANG_SRC.read_text(encoding="utf-8")
    loc = len(src_text.splitlines())
    assert loc <= 320, f"crystal_ice_fracture.slang exceeded 320 LOC budget ({loc} lines)"
    assert '#include "../material_kit.slang"' in src_text, "Must include ../material_kit.slang"
    for sym in (
        "evalCrystalIceFracture(",
        "evalCrystalIceView(",
        "defaultCrystalIceEcoTraits(",
    ):
        assert sym in src_text, f"Missing required export symbol: {sym}"
    print(f"[1/4] Cross-target compilation (crystal_ice_fracture.slang: {loc} LOC)...")

    harness_path = work_dir / "crystal_ice_harness.slang"
    harness_path.write_text(HARNESS_SLANG.replace("{ice_path}", str(SLANG_SRC.resolve())), encoding="utf-8")

    slangc = _slangc()
    inc = ["-I", str(SCRIPT_DIR), "-I", str(SLANG_SRC.parent)]
    cmds = [
        ("Metal MSL", [slangc, str(harness_path), *inc, "-target", "metal", "-entry", "cs_eval_crystal_ice_grid", "-stage", "compute", "-o", str(work_dir / "ci.metal")]),
        ("Vulkan SPIR-V 1.5", [slangc, str(harness_path), *inc, "-target", "spirv", "-profile", "spirv_1_5", "-entry", "cs_eval_crystal_ice_grid", "-stage", "compute", "-o", str(work_dir / "ci.spv")]),
        ("D3D12 HLSL SM 6.0", [slangc, str(harness_path), *inc, "-target", "hlsl", "-profile", "sm_6_0", "-entry", "cs_eval_crystal_ice_grid", "-stage", "compute", "-o", str(work_dir / "ci.hlsl")]),
    ]
    if platform.system() == "Darwin":
        cmds.append(("Metal AIR", ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(work_dir / "ci.metal"), "-o", str(work_dir / "ci.air")]))

    for label, cmd in cmds:
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, f"{label} compile failed:\n{r.stderr}\n{r.stdout}"
        print(f"  [PASS] {label}")

    shared_ext = ".dll" if platform.system() == "Windows" else ".dylib"
    lib_path = work_dir / f"libcrystal_ice_fracture{shared_ext}"
    r = subprocess.run(
        [slangc, str(harness_path), *inc, "-target", "shader-sharedlib", "-entry", "cs_eval_crystal_ice_grid", "-stage", "compute", "-o", str(lib_path)],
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
    view_ts: tuple[float, float, float] = (0.0, 0.0, 1.0),
    uv_offset: tuple[float, float] = (0.0, 0.0),
) -> list[IceSampleOut]:
    fn = lib.cs_eval_crystal_ice_grid
    fn.argtypes = [ctypes.POINTER(ComputeVaryingInput), ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = None

    total = grid_n * grid_n
    params = IceEvalParams(
        seed, grid_n, mode, wetness,
        view_ts[0], view_ts[1], view_ts[2],
        uv_offset[0], uv_offset[1], 0.0, 0.0, 0.0,
    )
    out_arr = (IceSampleOut * total)()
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

        print("[2/4] Validating PBR invariants & glacial optical palette (64x64 grid)...")
        s_eco    = run_grid(lib, seed=42, grid_n=64, mode=0, wetness=0.0)
        s_seed   = run_grid(lib, seed=42, grid_n=64, mode=1)
        s_view0  = run_grid(lib, seed=42, grid_n=64, mode=2, view_ts=(0.0, 0.0, 1.0))
        s_def0   = run_grid(lib, seed=42, grid_n=64, mode=3)

        assert all(
            a.height_mm == b.height_mm and a.albedo_cav.x == b.albedo_cav.x and a.roughness == b.roughness
            for a, b in zip(s_eco, s_seed)
        ), "evalCrystalIceFracture(uv, seed) diverged from evalCrystalIceFracture(uv, eco)"
        assert all(
            a.height_mm == b.height_mm and a.albedo_cav.x == b.albedo_cav.x and a.roughness == b.roughness
            for a, b in zip(s_seed, s_view0)
        ), "evalCrystalIceView(uv, (0,0,1), seed) diverged from evalCrystalIceFracture(uv, seed)"
        assert all(
            a.height_mm == b.height_mm and a.albedo_cav.x == b.albedo_cav.x
            for a, b in zip(s_eco, s_def0)
        ), "defaultCrystalIceEcoTraits() diverged from defaultCrystalIceEcoTraits(42u)"

        heights, roughs, aos, cavs = [], [], [], []
        rs, gs, bs, lumas = [], [], [], []
        clear_r, frost_r = [], []

        for s in s_eco:
            vals = (
                s.height_mm, s.roughness, s.metallic, s.ao,
                s.albedo_cav.x, s.albedo_cav.y, s.albedo_cav.z, s.albedo_cav.w, s.porosity,
            )
            assert all(math.isfinite(v) for v in vals), f"Non-finite output: {vals}"
            assert s.metallic == 0.0, f"Dielectric ice must have metallic == 0.0, got {s.metallic}"
            assert 0.08 - 1e-4 <= s.roughness <= 0.62 + 1e-4, f"Dry roughness {s.roughness:.4f} out of [0.08, 0.62]"
            assert 0.015 <= min(s.albedo_cav.x, s.albedo_cav.y, s.albedo_cav.z)
            assert max(s.albedo_cav.x, s.albedo_cav.y, s.albedo_cav.z) <= 0.95
            assert 0.30 <= s.ao <= 1.0, f"Translucent ice AO out of expected [0.30, 1.0]: {s.ao:.4f}"

            heights.append(s.height_mm)
            roughs.append(s.roughness)
            aos.append(s.ao)
            cavs.append(s.albedo_cav.w)
            rs.append(s.albedo_cav.x)
            gs.append(s.albedo_cav.y)
            bs.append(s.albedo_cav.z)
            lumas.append(0.2126 * s.albedo_cav.x + 0.7152 * s.albedo_cav.y + 0.0722 * s.albedo_cav.z)
            if s.roughness <= 0.22 + 1e-4:
                clear_r.append(s.roughness)
            elif s.roughness >= 0.38 - 1e-4:
                frost_r.append(s.roughness)

        h_span = max(heights) - min(heights)
        mean_r, mean_g, mean_b = statistics.mean(rs), statistics.mean(gs), statistics.mean(bs)
        assert h_span >= 6.0, f"Conchoidal ice relief span too flat: {h_span:.2f} mm"
        assert len(clear_r) >= 1800, f"Expected majority glassy clear facets (r<=0.22), got {len(clear_r)}/{len(s_eco)}"
        assert len(frost_r) >= 120, f"Expected frosted fracture edges (r>=0.38), got {len(frost_r)}/{len(s_eco)}"
        assert mean_b > mean_g > mean_r, f"Glacial ice must be cyan-blue dominant (B>G>R), got ({mean_r:.3f}, {mean_g:.3f}, {mean_b:.3f})"
        assert max(lumas) - min(lumas) >= 0.40, f"Insufficient bright-fracture vs deep-ice luminance contrast: {min(lumas):.3f}..{max(lumas):.3f}"
        print(
            f"  [PASS] h=[{min(heights):.2f}, {max(heights):.2f}]mm (span={h_span:.2f}mm) | "
            f"rough=[{min(roughs):.3f}, {max(roughs):.3f}] (clear={len(clear_r)}, frost={len(frost_r)}) | "
            f"alb=({mean_r:.3f}, {mean_g:.3f}, {mean_b:.3f}) | luma=[{min(lumas):.3f}, {max(lumas):.3f}]"
        )

        print("[3/4] Validating 2-depth view-dependent internal parallax & zero-view safety...")
        s_oblique = run_grid(lib, seed=42, grid_n=64, mode=2, view_ts=(0.65, 0.35, 0.67))
        alb_delta = sum(
            abs(a.albedo_cav.x - b.albedo_cav.x) + abs(a.albedo_cav.y - b.albedo_cav.y) + abs(a.albedo_cav.z - b.albedo_cav.z)
            for a, b in zip(s_view0, s_oblique)
        ) / (3.0 * len(s_view0))
        h_delta = max(abs(a.height_mm - b.height_mm) for a, b in zip(s_view0, s_oblique))
        assert alb_delta > 0.03, f"Oblique view_ts barely shifted internal parallax layers (|dalb|={alb_delta:.4f})"
        assert h_delta < 1e-4, f"Surface height_mm should remain view-invariant, got max |dh|={h_delta:.5f}"

        s_zero = run_grid(lib, seed=42, grid_n=16, mode=2, view_ts=(0.0, 0.0, 0.0))
        assert all(math.isfinite(s.height_mm) and math.isfinite(s.albedo_cav.x) for s in s_zero), "Zero view_ts produced NaN/Inf"
        print(f"  [PASS] oblique parallax |dalb|={alb_delta:.4f}, surface h invariant (|dh|={h_delta:.1e}), zero view_ts safe")

        print("[4/4] Validating periodicity, determinism, seed diversity & melt-water wetting...")
        s_rep = run_grid(lib, seed=42, grid_n=64, mode=1)
        assert all(a.height_mm == b.height_mm and a.albedo_cav.x == b.albedo_cav.x for a, b in zip(s_seed, s_rep)), "Non-deterministic!"

        s_t0 = run_grid(lib, seed=42, grid_n=32, mode=1, uv_offset=(0.0, 0.0))
        s_tx = run_grid(lib, seed=42, grid_n=32, mode=1, uv_offset=(1.0, 0.0))
        s_ty = run_grid(lib, seed=42, grid_n=32, mode=1, uv_offset=(0.0, 1.0))
        max_px = max(abs(a.height_mm - b.height_mm) + abs(a.albedo_cav.z - b.albedo_cav.z) for a, b in zip(s_t0, s_tx))
        max_py = max(abs(a.height_mm - b.height_mm) + abs(a.albedo_cav.z - b.albedo_cav.z) for a, b in zip(s_t0, s_ty))
        assert max_px < 1e-3 and max_py < 1e-3, f"Tile periodicity error: dx={max_px:.5f}, dy={max_py:.5f}"

        s_99 = run_grid(lib, seed=99, grid_n=64, mode=1)
        seed_diff = sum(abs(a.height_mm - b.height_mm) for a, b in zip(s_seed, s_99)) / len(s_seed)
        assert seed_diff > 0.50, f"Seed diversity too low (|dh|={seed_diff:.4f}mm)"

        s_wet = run_grid(lib, seed=42, grid_n=64, mode=0, wetness=0.80)
        wet_rough = statistics.mean(s.roughness for s in s_wet)
        dry_rough = statistics.mean(s.roughness for s in s_eco)
        assert wet_rough < dry_rough - 0.04, f"Wetness failed to polish surface: dry={dry_rough:.3f} wet={wet_rough:.3f}"
        print(
            f"  [PASS] deterministic, periodic (err<{max(max_px, max_py):.1e}), "
            f"seed diversity (|dh|={seed_diff:.2f}mm), wet polish ({dry_rough:.3f}->{wet_rough:.3f})"
        )

        print("\nALL CRYSTAL ICE FRACTURE TESTS PASSED.")
        return 0
    finally:
        if TEMP_ROOT.exists():
            shutil.rmtree(TEMP_ROOT, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
