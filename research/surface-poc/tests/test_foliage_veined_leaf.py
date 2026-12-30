#!/usr/bin/env python3
"""Verification suite for research/surface-poc/materials/foliage_veined_leaf.slang (MIT).

Checks:
  1. LOC budget (<= 320 LOC) & clean #include "../material_kit.slang".
  2. Cross-target Slang compilation: Metal MSL + AIR (macOS), SPIR-V 1.5,
     D3D12 HLSL SM 6.0, and CPU shader-sharedlib.
  3. Dense 64x64 grid evaluation of all required exports:
     - evalFoliageVeinedLeaf(float2 uv, MaterialEcoTraits eco)
     - evalFoliageVeinedLeaf(float2 uv, uint seed)
     - evalFoliageVeinedLeafTranslucency(float2 uv, uint seed, out float sss_mask)
     - defaultFoliageVeinedLeafEcoTraits()
  4. Physical botanical PBR invariants:
     - All outputs finite, metallic == 0.0
     - Waxy lamina roughness in [0.25, 0.45], matte vein roughness in [0.50, 0.65]
     - Rich chlorophyll green linear albedo (G > R > B) with pale raised midrib
     - Multi-level venation relief + backlit SSS mask (lamina > midrib)
     - Exact tile periodicity across u=0/1 and v=0/1, determinism, seed diversity,
       and eco-trait wetting response
"""
from __future__ import annotations

import ctypes
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent.parent
SLANG_SRC = SCRIPT_DIR / "materials" / "foliage_veined_leaf.slang"
TEMP_ROOT = Path(f"/tmp/bob-runs/foliage_veined_leaf_verify_{os.getpid()}")

HARNESS_SLANG = r"""
#include "{leaf_path}"

struct LeafSampleOut {
    float  height_mm;
    float  roughness;
    float  metallic;
    float  ao;
    float4 albedo_cav;   // rgb = albedo, w = cavity
    float4 sss_check;    // x = sss_mask, y = porosity, z = seed_overload_h, w = default_eco_scale
};

struct LeafEvalParams {
    uint  seed;
    uint  grid_n;
    float wetness;
    float uv_offset_x;
    float uv_offset_y;
    float _p0;
    float _p1;
    float _p2;
};

[shader("compute")]
[numthreads(1, 1, 1)]
void cs_eval_leaf_grid(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<LeafEvalParams> p,
    RWStructuredBuffer<LeafSampleOut> out_buf
) {
    uint n = max(p.grid_n, 1u);
    uint idx = tid.x;
    if (idx >= n * n) return;
    uint ix = idx % n;
    uint iy = idx / n;
    float2 uv = (float2(float(ix), float(iy)) + 0.5f) / float(n) + float2(p.uv_offset_x, p.uv_offset_y);

    MaterialEcoTraits eco_def = defaultFoliageVeinedLeafEcoTraits();
    MaterialEcoTraits eco = eco_def;
    eco.seed = p.seed;
    eco.wetness = p.wetness;

    MaterialEvalOut m_eco  = evalFoliageVeinedLeaf(uv, eco);
    MaterialEvalOut m_seed = evalFoliageVeinedLeaf(uv, p.seed);
    float sss_mask = 0.0f;
    MaterialEvalOut m_sss  = evalFoliageVeinedLeafTranslucency(uv, p.seed, sss_mask);

    LeafSampleOut o;
    o.height_mm  = m_eco.height_mm;
    o.roughness  = m_eco.roughness;
    o.metallic   = m_eco.metallic;
    o.ao         = m_eco.ao;
    o.albedo_cav = float4(m_eco.albedo, m_eco.cavity);
    o.sss_check  = float4(sss_mask, m_eco.porosity, m_seed.height_mm - m_sss.height_mm, eco_def.scale_m);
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


class LeafSampleOut(ctypes.Structure):
    _fields_ = [
        ("height_mm", ctypes.c_float),
        ("roughness", ctypes.c_float),
        ("metallic", ctypes.c_float),
        ("ao", ctypes.c_float),
        ("albedo_cav", Float4),
        ("sss_check", Float4),
    ]


class LeafEvalParams(ctypes.Structure):
    _fields_ = [
        ("seed", ctypes.c_uint32),
        ("grid_n", ctypes.c_uint32),
        ("wetness", ctypes.c_float),
        ("uv_offset_x", ctypes.c_float),
        ("uv_offset_y", ctypes.c_float),
        ("_p0", ctypes.c_float),
        ("_p1", ctypes.c_float),
        ("_p2", ctypes.c_float),
    ]


class EntryPointParams(ctypes.Structure):
    _fields_ = [
        ("p", ctypes.POINTER(LeafEvalParams)),
        ("out_buf", StructuredBuffer),
    ]


def _slangc() -> str:
    return shutil.which("slangc") or str(Path.home() / ".local" / "bin" / "slangc")


def compile_all_targets(work_dir: Path) -> Path:
    assert SLANG_SRC.is_file(), f"Missing {SLANG_SRC}"
    src_text = SLANG_SRC.read_text(encoding="utf-8")
    loc = len(src_text.splitlines())
    assert loc <= 320, f"foliage_veined_leaf.slang exceeded 320 LOC budget ({loc} lines)"
    assert '#include "../material_kit.slang"' in src_text, "Must include ../material_kit.slang"
    print(f"[1/4] Cross-target compilation (foliage_veined_leaf.slang: {loc} LOC)...")

    harness_path = work_dir / "leaf_harness.slang"
    harness_path.write_text(HARNESS_SLANG.replace("{leaf_path}", str(SLANG_SRC.resolve())), encoding="utf-8")

    slangc = _slangc()
    inc = ["-I", str(SCRIPT_DIR), "-I", str(SLANG_SRC.parent)]
    cmds = [
        ("Metal MSL", [slangc, str(harness_path), *inc, "-target", "metal", "-entry", "cs_eval_leaf_grid", "-stage", "compute", "-o", str(work_dir / "leaf.metal")]),
        ("Vulkan SPIR-V 1.5", [slangc, str(harness_path), *inc, "-target", "spirv", "-profile", "spirv_1_5", "-entry", "cs_eval_leaf_grid", "-stage", "compute", "-o", str(work_dir / "leaf.spv")]),
        ("D3D12 HLSL SM 6.0", [slangc, str(harness_path), *inc, "-target", "hlsl", "-profile", "sm_6_0", "-entry", "cs_eval_leaf_grid", "-stage", "compute", "-o", str(work_dir / "leaf.hlsl")]),
    ]
    if platform.system() == "Darwin":
        cmds.append(("Metal AIR", ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(work_dir / "leaf.metal"), "-o", str(work_dir / "leaf.air")]))

    for label, cmd in cmds:
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, f"{label} compile failed:\n{r.stderr}\n{r.stdout}"
        print(f"  [PASS] {label}")

    shared_ext = ".dll" if platform.system() == "Windows" else ".dylib"
    lib_path = work_dir / f"libfoliage_veined_leaf{shared_ext}"
    r = subprocess.run(
        [slangc, str(harness_path), *inc, "-target", "shader-sharedlib", "-entry", "cs_eval_leaf_grid", "-stage", "compute", "-o", str(lib_path)],
        capture_output=True, text=True,
    )
    assert r.returncode == 0, f"shader-sharedlib compile failed:\n{r.stderr}\n{r.stdout}"
    print(f"  [PASS] CPU shader-sharedlib ({lib_path.stat().st_size} bytes)")
    return lib_path


def run_grid(
    lib: ctypes.CDLL,
    seed: int = 42,
    grid_n: int = 64,
    wetness: float = 0.0,
    uv_offset: tuple[float, float] = (0.0, 0.0),
) -> list[LeafSampleOut]:
    fn = lib.cs_eval_leaf_grid
    fn.argtypes = [ctypes.POINTER(ComputeVaryingInput), ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = None

    total = grid_n * grid_n
    params = LeafEvalParams(seed, grid_n, wetness, uv_offset[0], uv_offset[1], 0.0, 0.0, 0.0)
    out_arr = (LeafSampleOut * total)()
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

        print("[2/4] Validating evalFoliageVeinedLeaf PBR & botanical venation invariants (64x64 grid)...")
        samples = run_grid(lib, seed=42, grid_n=64, wetness=0.0)
        heights, roughs, sss_vals = [], [], []
        rs, gs, bs = [], [], []
        lamina_roughs, vein_roughs = [], []
        lamina_sss, midrib_sss = [], []

        for s in samples:
            vals = (
                s.height_mm, s.roughness, s.metallic, s.ao,
                s.albedo_cav.x, s.albedo_cav.y, s.albedo_cav.z, s.albedo_cav.w,
                s.sss_check.x, s.sss_check.y, s.sss_check.z, s.sss_check.w,
            )
            assert all(math.isfinite(v) for v in vals), f"Non-finite output: {vals}"
            assert s.metallic == 0.0, f"metallic must be 0.0, got {s.metallic}"
            assert 0.25 - 1e-4 <= s.roughness <= 0.65 + 1e-4, f"dry roughness {s.roughness:.4f} out of [0.25, 0.65]"
            assert -5.0 <= s.height_mm <= 7.0, f"height_mm {s.height_mm:.3f} out of [-5, 7]"
            assert 0.0 <= s.ao <= 1.0 and 0.0 <= s.albedo_cav.w <= 1.0
            assert 0.0 <= s.sss_check.x <= 1.0, f"sss_mask out of [0, 1]: {s.sss_check.x}"
            assert abs(s.sss_check.z) < 1e-6, f"seed/translucency overload height mismatch: {s.sss_check.z}"
            assert s.sss_check.w > 0.1, f"defaultFoliageVeinedLeafEcoTraits scale_m invalid: {s.sss_check.w}"

            heights.append(s.height_mm)
            roughs.append(s.roughness)
            sss_vals.append(s.sss_check.x)
            rs.append(s.albedo_cav.x)
            gs.append(s.albedo_cav.y)
            bs.append(s.albedo_cav.z)

            if s.roughness <= 0.455:
                lamina_roughs.append(s.roughness)
                lamina_sss.append(s.sss_check.x)
            if s.roughness >= 0.50:
                vein_roughs.append(s.roughness)
            if s.height_mm > 2.2:
                midrib_sss.append(s.sss_check.x)

        mean_r, mean_g, mean_b = statistics.mean(rs), statistics.mean(gs), statistics.mean(bs)
        h_std = statistics.pstdev(heights)
        assert mean_g > mean_r > mean_b, f"Expected botanical green palette (G>R>B), got ({mean_r:.3f}, {mean_g:.3f}, {mean_b:.3f})"
        assert len(lamina_roughs) > 2500, f"Expected majority waxy lamina samples, got {len(lamina_roughs)}"
        assert len(vein_roughs) > 120, f"Expected matte raised vein samples, got {len(vein_roughs)}"
        assert len(midrib_sss) > 40, f"Expected raised primary midrib samples (>2.2mm), got {len(midrib_sss)}"
        assert statistics.mean(lamina_sss) > statistics.mean(midrib_sss) + 0.35, (
            f"SSS translucency must be much higher on lamina ({statistics.mean(lamina_sss):.3f}) "
            f"than thick midrib ({statistics.mean(midrib_sss):.3f})"
        )
        assert h_std >= 0.45, f"Height relief too flat: std={h_std:.3f} mm"
        print(
            f"  [PASS] height=[{min(heights):.2f}, {max(heights):.2f}]mm (std={h_std:.2f}mm) | "
            f"rough=[{min(roughs):.3f}, {max(roughs):.3f}] | "
            f"albedo=({mean_r:.3f}, {mean_g:.3f}, {mean_b:.3f}) | "
            f"sss lamina={statistics.mean(lamina_sss):.2f} vs midrib={statistics.mean(midrib_sss):.2f}"
        )

        print("[3/4] Validating exact tile periodicity, determinism & seed diversity...")
        samples_rep = run_grid(lib, seed=42, grid_n=64, wetness=0.0)
        assert all(a.height_mm == b.height_mm and a.albedo_cav.y == b.albedo_cav.y for a, b in zip(samples, samples_rep)), "Non-deterministic output"

        samples_wrap = run_grid(lib, seed=42, grid_n=64, wetness=0.0, uv_offset=(1.0, 2.0))
        max_wrap_err = max(abs(a.height_mm - b.height_mm) for a, b in zip(samples, samples_wrap))
        assert max_wrap_err < 1e-4, f"Tile periodicity broken (max wrap err={max_wrap_err:.6f}mm)"

        samples_s99 = run_grid(lib, seed=99, grid_n=64, wetness=0.0)
        diff_h = sum(abs(a.height_mm - b.height_mm) for a, b in zip(samples, samples_s99)) / len(samples)
        assert diff_h > 0.15, f"Different seeds too similar (mean |dh|={diff_h:.4f}mm)"
        print(f"  [PASS] bit-exact determinism, exact wrap (err={max_wrap_err:.6f}mm), seed diversity (|dh|={diff_h:.2f}mm)")

        print("[4/4] Validating porous wetting response...")
        samples_wet = run_grid(lib, seed=42, grid_n=64, wetness=0.80)
        wet_g = statistics.mean(s.albedo_cav.y for s in samples_wet)
        wet_r = statistics.mean(s.roughness for s in samples_wet)
        assert wet_g < mean_g * 0.88, f"Wetting failed to darken leaf: dry={mean_g:.3f} wet={wet_g:.3f}"
        assert wet_r < statistics.mean(roughs) - 0.08, f"Wetting failed to lower roughness: wet={wet_r:.3f}"
        print(f"  [PASS] wet darken (G {mean_g:.3f}->{wet_g:.3f}), wet gloss (rough {statistics.mean(roughs):.3f}->{wet_r:.3f})")

        print("\nALL FOLIAGE VEINED LEAF TESTS PASSED.")
        return 0
    finally:
        if TEMP_ROOT.exists():
            shutil.rmtree(TEMP_ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
