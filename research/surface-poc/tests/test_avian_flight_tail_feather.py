#!/usr/bin/env python3
"""Verification suite for research/surface-poc/materials/avian/avian_flight_tail_feather.slang (MIT).

Checks:
  1. LOC budget (<= 340 LOC), MIT license header, and #include "../../material_kit.slang".
  2. Cross-target Slang compilation: Metal MSL + AIR (macOS), SPIR-V 1.5,
     D3D12 HLSL SM 6.0, and CPU shader-sharedlib.
  3. Dense 64x64 grid evaluation of evalAvianFlightTailFeather(uv, seed),
     evalAvianFlightTailFeather(uv, eco), evalAvianFlightStyle(uv, flow_dir, style_id, seed),
     and defaultAvianFlightTailEcoTraits():
     - All outputs finite, metallic == 0.0, valid PBR bounds
     - Mode style_id=0: warm russet-tan & dark barred melanin banding (R > G > B),
       crisp barb relief & strong contact AO/cavity contrast
     - Mode style_id=1: deep jet-black melanin base + emerald-green / petrol-blue
       structural iridescence + tighter glossy keratin roughness
     - Exact periodic tiling, bit-exact determinism, seed diversity, flow rotation,
       and physical porous wetting
  4. Biological structural optics helper:
     - aft_iridescence_sheen(NdotV, T_barb, H, roughness, amt): emerald-green (normal)
       -> petrol-blue (mid) angular shift, Kajiya-Kay perpendicular peak, zero at amt=0,
       and finite-safety on degenerate/NaN inputs.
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
SLANG_SRC = SCRIPT_DIR / "materials" / "avian" / "avian_flight_tail_feather.slang"
TEMP_ROOT = Path(f"/tmp/bob-runs/avian_flight_tail_verify_{os.getpid()}")

HARNESS_SLANG = r"""
#include "{material_path}"

struct AftSampleOut {
    float  height_mm;
    float  roughness;
    float  metallic;
    float  ao;
    float4 albedo_cav;   // rgb = albedo, w = cavity
    float4 irid_extra;   // rgb = aft_iridescence_sheen, w = porosity
    float4 meta;         // x = seed_overload_dh, y = default_eco_scale, z = 0, w = 0
};

struct AftEvalParams {
    uint  seed;
    uint  grid_n;
    uint  mode;          // 0 = evalAvianFlightTailFeather(uv, eco), 1 = evalAvianFlightStyle
    uint  style_id;
    float wetness;
    float flow_x;
    float flow_y;
    float irid_nv;
    float irid_amt;
    float kk_tx;
    float kk_ty;
    float kk_tz;
    float kk_hx;
    float kk_hy;
    float kk_hz;
    float kk_rough;
    float uv_off_x;
    float uv_off_y;
    float _p0;
    float _p1;
};

[shader("compute")]
[numthreads(1, 1, 1)]
void cs_eval_aft_grid(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<AftEvalParams> p,
    RWStructuredBuffer<AftSampleOut> out_buf
) {
    uint n = max(p.grid_n, 1u);
    uint idx = tid.x;
    if (idx >= n * n) return;
    uint ix = idx % n;
    uint iy = idx / n;
    float2 uv = (float2(float(ix), float(iy)) + 0.5f) / float(n) + float2(p.uv_off_x, p.uv_off_y);

    MaterialEcoTraits eco_def = defaultAvianFlightTailEcoTraits();
    MaterialEcoTraits eco = defaultAvianFlightTailEcoTraits(p.seed);
    eco.wetness = p.wetness;

    MaterialEvalOut m;
    float overload_dh = 0.0f;
    if (p.mode == 1u) {
        m = evalAvianFlightStyle(uv, float2(p.flow_x, p.flow_y), p.style_id, p.seed);
    } else {
        m = evalAvianFlightTailFeather(uv, eco);
        if (p.wetness <= 1e-6f) {
            MaterialEvalOut m_seed = evalAvianFlightTailFeather(uv, p.seed);
            overload_dh = abs(m.height_mm - m_seed.height_mm) + length(m.albedo - m_seed.albedo);
        }
    }

    float3 irid = aft_iridescence_sheen(
        p.irid_nv,
        float3(p.kk_tx, p.kk_ty, p.kk_tz),
        float3(p.kk_hx, p.kk_hy, p.kk_hz),
        p.kk_rough,
        p.irid_amt
    );

    AftSampleOut o;
    o.height_mm  = m.height_mm;
    o.roughness  = m.roughness;
    o.metallic   = m.metallic;
    o.ao         = m.ao;
    o.albedo_cav = float4(m.albedo, m.cavity);
    o.irid_extra = float4(irid, m.porosity);
    o.meta       = float4(overload_dh, eco_def.scale_m, 0.0f, 0.0f);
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


class AftSampleOut(ctypes.Structure):
    _fields_ = [
        ("height_mm", ctypes.c_float),
        ("roughness", ctypes.c_float),
        ("metallic", ctypes.c_float),
        ("ao", ctypes.c_float),
        ("albedo_cav", Float4),
        ("irid_extra", Float4),
        ("meta", Float4),
    ]


class AftEvalParams(ctypes.Structure):
    _fields_ = [
        ("seed", ctypes.c_uint32),
        ("grid_n", ctypes.c_uint32),
        ("mode", ctypes.c_uint32),
        ("style_id", ctypes.c_uint32),
        ("wetness", ctypes.c_float),
        ("flow_x", ctypes.c_float),
        ("flow_y", ctypes.c_float),
        ("irid_nv", ctypes.c_float),
        ("irid_amt", ctypes.c_float),
        ("kk_tx", ctypes.c_float),
        ("kk_ty", ctypes.c_float),
        ("kk_tz", ctypes.c_float),
        ("kk_hx", ctypes.c_float),
        ("kk_hy", ctypes.c_float),
        ("kk_hz", ctypes.c_float),
        ("kk_rough", ctypes.c_float),
        ("uv_off_x", ctypes.c_float),
        ("uv_off_y", ctypes.c_float),
        ("_p0", ctypes.c_float),
        ("_p1", ctypes.c_float),
    ]


class EntryPointParams(ctypes.Structure):
    _fields_ = [
        ("p", ctypes.POINTER(AftEvalParams)),
        ("out_buf", StructuredBuffer),
    ]


def _slangc() -> str:
    return shutil.which("slangc") or str(Path.home() / ".local" / "bin" / "slangc")


def compile_all_targets(work_dir: Path) -> Path:
    assert SLANG_SRC.is_file(), f"Missing {SLANG_SRC}"
    src_text = SLANG_SRC.read_text(encoding="utf-8")
    loc = len(src_text.splitlines())
    assert loc <= 340, f"avian_flight_tail_feather.slang exceeded 340 LOC budget ({loc} lines)"
    assert '#include "../../material_kit.slang"' in src_text, "Must include ../../material_kit.slang"
    assert "License: MIT" in src_text, "Missing MIT license header"
    print(f"[1/5] Cross-target compilation (avian_flight_tail_feather.slang: {loc} LOC)...")

    harness_path = work_dir / "aft_harness.slang"
    harness_path.write_text(HARNESS_SLANG.replace("{material_path}", str(SLANG_SRC.resolve())), encoding="utf-8")

    slangc = _slangc()
    inc = ["-I", str(SCRIPT_DIR), "-I", str(SLANG_SRC.parent)]
    cmds = [
        ("Metal MSL", [slangc, str(harness_path), *inc, "-target", "metal", "-entry", "cs_eval_aft_grid", "-stage", "compute", "-o", str(work_dir / "aft.metal")]),
        ("Vulkan SPIR-V 1.5", [slangc, str(harness_path), *inc, "-target", "spirv", "-profile", "spirv_1_5", "-entry", "cs_eval_aft_grid", "-stage", "compute", "-o", str(work_dir / "aft.spv")]),
        ("D3D12 HLSL SM 6.0", [slangc, str(harness_path), *inc, "-target", "hlsl", "-profile", "sm_6_0", "-entry", "cs_eval_aft_grid", "-stage", "compute", "-o", str(work_dir / "aft.hlsl")]),
    ]
    if platform.system() == "Darwin":
        cmds.append(("Metal AIR", ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(work_dir / "aft.metal"), "-o", str(work_dir / "aft.air")]))

    for label, cmd in cmds:
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, f"{label} compile failed:\n{r.stderr}\n{r.stdout}"
        print(f"  [PASS] {label}")

    shared_ext = ".dll" if platform.system() == "Windows" else ".dylib"
    lib_path = work_dir / f"libavian_flight_tail{shared_ext}"
    r = subprocess.run(
        [slangc, str(harness_path), *inc, "-target", "shader-sharedlib", "-entry", "cs_eval_aft_grid", "-stage", "compute", "-o", str(lib_path)],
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
    style_id: int = 0,
    wetness: float = 0.0,
    flow: tuple[float, float] = (0.0, 1.0),
    irid_nv: float = 0.5,
    irid_amt: float = 1.0,
    kk_t: tuple[float, float, float] = (0.0, 1.0, 0.0),
    kk_h: tuple[float, float, float] = (0.0, 0.0, 1.0),
    kk_rough: float = 0.32,
    uv_off: tuple[float, float] = (0.0, 0.0),
) -> list[AftSampleOut]:
    fn = lib.cs_eval_aft_grid
    fn.argtypes = [ctypes.POINTER(ComputeVaryingInput), ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = None

    total = grid_n * grid_n
    params = AftEvalParams(
        seed, grid_n, mode, style_id, wetness,
        flow[0], flow[1], irid_nv, irid_amt,
        kk_t[0], kk_t[1], kk_t[2],
        kk_h[0], kk_h[1], kk_h[2], kk_rough,
        uv_off[0], uv_off[1], 0.0, 0.0,
    )
    out_arr = (AftSampleOut * total)()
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

        print("[2/5] Validating Mode 0 (Adult Hen / Barred Flight Feather) PBR & relief invariants (64x64)...")
        samples = run_grid(lib, seed=42, grid_n=64, mode=0, wetness=0.0)
        heights, roughs, aos, cavs, rs, gs, bs = [], [], [], [], [], [], []
        for s in samples:
            vals = (
                s.height_mm, s.roughness, s.metallic, s.ao,
                s.albedo_cav.x, s.albedo_cav.y, s.albedo_cav.z, s.albedo_cav.w,
                s.irid_extra.w, s.meta.x,
            )
            assert all(math.isfinite(v) for v in vals), f"Non-finite output: {vals}"
            assert s.metallic == 0.0, f"metallic must be 0.0, got {s.metallic}"
            assert 0.24 <= s.roughness <= 0.70, f"dry roughness {s.roughness:.4f} out of [0.24, 0.70]"
            assert -12.0 <= s.height_mm <= 8.0, f"height_mm {s.height_mm:.3f} out of [-12, 8]"
            assert 0.0 <= s.ao <= 1.0 and 0.0 <= s.albedo_cav.w <= 1.0
            assert s.meta.x < 1e-5, f"evalAvianFlightTailFeather(uv, seed) diverged from (uv, eco): {s.meta.x}"
            assert abs(s.meta.y - 0.90) < 1e-5, f"defaultAvianFlightTailEcoTraits().scale_m expected 0.90, got {s.meta.y}"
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
        luma = [0.2126 * r + 0.7152 * g + 0.0722 * b for r, g, b in zip(rs, gs, bs)]
        assert mean_r > mean_g > mean_b, f"Mode 0 expected warm russet-tan palette (R>G>B), got ({mean_r:.3f}, {mean_g:.3f}, {mean_b:.3f})"
        assert max(luma) - min(luma) >= 0.18, f"Mode 0 barred melanin contrast too weak: {min(luma):.3f}..{max(luma):.3f}"
        assert h_span >= 2.2 and h_std >= 0.35, f"Flight feather barb/rachis relief too flat: span={h_span:.2f}mm std={h_std:.2f}mm"
        assert max(aos) - min(aos) >= 0.35, f"Insufficient barb/rachis contact AO contrast: {min(aos):.3f}..{max(aos):.3f}"
        assert max(cavs) - min(cavs) >= 0.35, f"Insufficient cavity contrast: {min(cavs):.3f}..{max(cavs):.3f}"
        print(
            f"  [PASS] height=[{min(heights):.2f}, {max(heights):.2f}]mm (span={h_span:.2f}mm, std={h_std:.2f}mm) | "
            f"rough=[{min(roughs):.3f}, {max(roughs):.3f}] | AO=[{min(aos):.3f}, {max(aos):.3f}] | "
            f"albedo=({mean_r:.3f}, {mean_g:.3f}, {mean_b:.3f})"
        )

        print("[3/5] Validating Mode 1 (Rooster Sickle Tail) iridescence & glossy dark melanin...")
        sickle = run_grid(lib, seed=42, grid_n=64, mode=1, style_id=1)
        s_r = statistics.mean(s.albedo_cav.x for s in sickle)
        s_g = statistics.mean(s.albedo_cav.y for s in sickle)
        s_b = statistics.mean(s.albedo_cav.z for s in sickle)
        s_rough = statistics.mean(s.roughness for s in sickle)
        assert all(s.metallic == 0.0 for s in sickle), "Mode 1 metallic must be 0.0"
        assert s_r < mean_r * 0.45, f"Mode 1 should be deep jet-black melanin vs Mode 0: s_r={s_r:.3f} vs m0_r={mean_r:.3f}"
        assert s_g > s_r and s_b > s_r, f"Mode 1 should show emerald-green/petrol-blue iridescence (G,B > R), got ({s_r:.3f}, {s_g:.3f}, {s_b:.3f})"
        assert s_rough < statistics.mean(roughs) - 0.05, f"Mode 1 should be glossier than Mode 0: {s_rough:.3f} vs {statistics.mean(roughs):.3f}"
        print(f"  [PASS] Mode 1 albedo=({s_r:.3f}, {s_g:.3f}, {s_b:.3f}) | mean_rough={s_rough:.3f}")

        print("[4/5] Validating determinism, exact periodic tiling, seed diversity, flow & wetting...")
        samples_rep = run_grid(lib, seed=42, grid_n=64, mode=0)
        assert all(a.height_mm == b.height_mm and a.albedo_cav.x == b.albedo_cav.x for a, b in zip(samples, samples_rep)), "Non-deterministic output"

        t0 = run_grid(lib, seed=42, grid_n=32, mode=0, uv_off=(0.0, 0.0))
        tx = run_grid(lib, seed=42, grid_n=32, mode=0, uv_off=(1.0, 0.0))
        ty = run_grid(lib, seed=42, grid_n=32, mode=0, uv_off=(0.0, 1.0))
        max_tile_err = max(
            max(abs(a.height_mm - b.height_mm) for a, b in zip(t0, tx)),
            max(abs(a.height_mm - b.height_mm) for a, b in zip(t0, ty)),
        )
        assert max_tile_err < 1e-4, f"Periodic tiling broken: max |dh|={max_tile_err:.6f}mm"

        s99 = run_grid(lib, seed=99, grid_n=64, mode=0)
        diff_seed = sum(abs(a.height_mm - b.height_mm) for a, b in zip(samples, s99)) / len(samples)
        assert diff_seed > 0.15, f"Different seeds too similar: |dh|={diff_seed:.4f}mm"

        fy = run_grid(lib, seed=42, grid_n=32, mode=1, style_id=0, flow=(0.0, 1.0))
        fx = run_grid(lib, seed=42, grid_n=32, mode=1, style_id=0, flow=(1.0, 0.0))
        diff_flow = sum(abs(a.height_mm - b.height_mm) for a, b in zip(fy, fx)) / len(fy)
        assert diff_flow > 0.25, f"flow_dir rotation had negligible effect: |dh|={diff_flow:.4f}mm"

        wet = run_grid(lib, seed=42, grid_n=64, mode=0, wetness=0.80)
        wet_r = statistics.mean(s.albedo_cav.x for s in wet)
        wet_rough = statistics.mean(s.roughness for s in wet)
        assert wet_r < mean_r * 0.85, f"Porous wetting failed to darken: {mean_r:.3f} -> {wet_r:.3f}"
        assert wet_rough < statistics.mean(roughs) - 0.10, f"Porous wetting failed to lower roughness: {wet_rough:.3f}"
        print(
            f"  [PASS] tiling err={max_tile_err:.1e} | seed |dh|={diff_seed:.2f}mm | "
            f"flow |dh|={diff_flow:.2f}mm | wet ({mean_r:.3f}->{wet_r:.3f})"
        )

        print("[5/5] Validating aft_iridescence_sheen(NdotV, T_barb, H, roughness, amt)...")
        ir_zero = run_grid(lib, grid_n=1, irid_nv=0.75, irid_amt=0.0)[0].irid_extra
        ir_norm = run_grid(lib, grid_n=1, irid_nv=0.92, irid_amt=1.0, kk_t=(0.0, 1.0, 0.0), kk_h=(0.0, 0.0, 1.0))[0].irid_extra
        ir_mid  = run_grid(lib, grid_n=1, irid_nv=0.45, irid_amt=1.0, kk_t=(0.0, 1.0, 0.0), kk_h=(0.0, 0.0, 1.0))[0].irid_extra
        ir_par  = run_grid(lib, grid_n=1, irid_nv=0.92, irid_amt=1.0, kk_t=(0.0, 1.0, 0.0), kk_h=(0.0, 1.0, 0.0))[0].irid_extra
        assert ir_zero.x == 0.0 and ir_zero.y == 0.0 and ir_zero.z == 0.0, "amt=0 must return black"
        assert ir_norm.y > ir_norm.z and ir_norm.y > ir_norm.x, f"Normal angle should be emerald-green (G>B,R), got ({ir_norm.x:.3f},{ir_norm.y:.3f},{ir_norm.z:.3f})"
        assert ir_mid.z > ir_mid.y and ir_mid.z > ir_mid.x, f"Mid angle should shift petrol-blue (B>G,R), got ({ir_mid.x:.3f},{ir_mid.y:.3f},{ir_mid.z:.3f})"
        assert ir_norm.y > ir_par.y * 2.0, f"Perpendicular Kajiya-Kay peak should exceed parallel: perp={ir_norm.y:.3f} vs par={ir_par.y:.3f}"
        for bad_nv, bad_t, bad_r in ((-1.0, (0.0, 0.0, 0.0), 0.0), (float("nan"), (float("nan"), 1.0, 0.0), float("inf"))):
            edge = run_grid(lib, grid_n=1, irid_nv=bad_nv, irid_amt=1.0, kk_t=bad_t, kk_rough=bad_r)[0].irid_extra
            assert all(math.isfinite(v) and v >= 0.0 for v in (edge.x, edge.y, edge.z)), "Non-finite aft_iridescence_sheen on edge"
        print(
            f"  [PASS] emerald=({ir_norm.x:.3f},{ir_norm.y:.3f},{ir_norm.z:.3f}) -> "
            f"petrol=({ir_mid.x:.3f},{ir_mid.y:.3f},{ir_mid.z:.3f}) | perp/par={ir_norm.y / max(ir_par.y, 1e-6):.2f}x"
        )

        print("\nALL AVIAN FLIGHT & SICKLE TAIL FEATHER AAA TESTS PASSED.")
        return 0
    finally:
        if TEMP_ROOT.exists():
            shutil.rmtree(TEMP_ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
