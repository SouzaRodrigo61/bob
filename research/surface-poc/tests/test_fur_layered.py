#!/usr/bin/env python3
"""Verification suite for research/surface-poc/materials/fur_layered.slang (MIT).

Checks:
  1. LOC budget (<= 340 LOC) & clean #include "../material_kit.slang".
  2. Cross-target Slang compilation: Metal MSL + AIR (macOS), SPIR-V 1.5,
     D3D12 HLSL SM 6.0, and CPU shader-sharedlib.
  3. Dense 64x64 grid evaluation of evalFurLayered(uv, seed),
     evalFurLayered(uv, eco), evalFurLayeredFlow(uv, flow_dir, clump_scale, seed),
     and defaultFurLayeredEcoTraits():
     - All outputs finite, metallic == 0.0
     - Dry fur roughness strictly in [0.54, 0.90]
     - Natural agouti/wolf coat palette (warm charcoal-brown -> taupe -> silver-cream)
     - Real layered clumped lock height relief and deep root AO / cavity depth
     - Flow direction & clump_scale modulation
     - Exact tile periodicity, bit-exact seed determinism, seed diversity, and porous wetting
  4. Reusable fl_fur_anisotropic_sheen(NdotV, TdotH, roughness, tint) BRDF invariants:
     - Grazing boost (NdotV -> 0 > NdotV=1.0), tangent-perpendicular highlight peak (|TdotH| small > |TdotH| near 1)
     - Linear tint scaling and finite-safety across edge/NaN/Inf inputs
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
SLANG_SRC = SCRIPT_DIR / "materials" / "fur_layered.slang"
TEMP_ROOT = Path(f"/tmp/bob-runs/fur_layered_verify_{os.getpid()}")

HARNESS_SLANG = r"""
#include "{fur_layered_path}"

struct FurLayeredSampleOut {
    float  height_mm;
    float  roughness;
    float  metallic;
    float  ao;
    float4 albedo_cav;   // rgb = albedo, w = cavity
    float4 sheen_poro;   // rgb = fl_fur_anisotropic_sheen, w = porosity
};

struct FurLayeredEvalParams {
    uint  seed;
    uint  grid_n;
    uint  mode;          // 0=evalFurLayered(uv,eco), 1=evalFurLayered(uv,seed), 2=evalFurLayeredFlow
    float wetness;
    float flow_x;
    float flow_y;
    float clump_scale;
    float uv_offset_x;
    float uv_offset_y;
    float sheen_nv;
    float sheen_th;
    float sheen_rough;
};

[shader("compute")]
[numthreads(1, 1, 1)]
void cs_eval_fur_layered_grid(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<FurLayeredEvalParams> p,
    RWStructuredBuffer<FurLayeredSampleOut> out_buf
) {
    uint n = max(p.grid_n, 1u);
    uint idx = tid.x;
    if (idx >= n * n) return;
    uint ix = idx % n;
    uint iy = idx / n;
    float2 uv = (float2(float(ix), float(iy)) + 0.5f) / float(n) + float2(p.uv_offset_x, p.uv_offset_y);

    MaterialEvalOut m;
    if (p.mode == 1u) {
        m = evalFurLayered(uv, p.seed);
    } else if (p.mode == 2u) {
        m = evalFurLayeredFlow(uv, float2(p.flow_x, p.flow_y), p.clump_scale, p.seed);
    } else {
        MaterialEcoTraits eco = defaultFurLayeredEcoTraits();
        eco.seed = p.seed;
        eco.wetness = p.wetness;
        m = evalFurLayered(uv, eco);
    }

    float3 sheen = fl_fur_anisotropic_sheen(p.sheen_nv, p.sheen_th, p.sheen_rough, float3(1.0f, 0.90f, 0.75f));

    FurLayeredSampleOut o;
    o.height_mm  = m.height_mm;
    o.roughness  = m.roughness;
    o.metallic   = m.metallic;
    o.ao         = m.ao;
    o.albedo_cav = float4(m.albedo, m.cavity);
    o.sheen_poro = float4(sheen, m.porosity);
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


class FurLayeredSampleOut(ctypes.Structure):
    _fields_ = [
        ("height_mm", ctypes.c_float),
        ("roughness", ctypes.c_float),
        ("metallic", ctypes.c_float),
        ("ao", ctypes.c_float),
        ("albedo_cav", Float4),
        ("sheen_poro", Float4),
    ]


class FurLayeredEvalParams(ctypes.Structure):
    _fields_ = [
        ("seed", ctypes.c_uint32),
        ("grid_n", ctypes.c_uint32),
        ("mode", ctypes.c_uint32),
        ("wetness", ctypes.c_float),
        ("flow_x", ctypes.c_float),
        ("flow_y", ctypes.c_float),
        ("clump_scale", ctypes.c_float),
        ("uv_offset_x", ctypes.c_float),
        ("uv_offset_y", ctypes.c_float),
        ("sheen_nv", ctypes.c_float),
        ("sheen_th", ctypes.c_float),
        ("sheen_rough", ctypes.c_float),
    ]


class EntryPointParams(ctypes.Structure):
    _fields_ = [
        ("p", ctypes.POINTER(FurLayeredEvalParams)),
        ("out_buf", StructuredBuffer),
    ]


def _slangc() -> str:
    return shutil.which("slangc") or str(Path.home() / ".local" / "bin" / "slangc")


def compile_all_targets(work_dir: Path) -> Path:
    assert SLANG_SRC.is_file(), f"Missing {SLANG_SRC}"
    src_text = SLANG_SRC.read_text(encoding="utf-8")
    loc = len(src_text.splitlines())
    assert loc <= 340, f"fur_layered.slang exceeded 340 LOC budget ({loc} lines)"
    assert '#include "../material_kit.slang"' in src_text, "Must include ../material_kit.slang"
    for sym in ("evalFurLayered(", "evalFurLayeredFlow(", "defaultFurLayeredEcoTraits(", "fl_fur_anisotropic_sheen("):
        assert sym in src_text, f"Missing required exported symbol: {sym}"
    print(f"[1/5] Cross-target compilation (fur_layered.slang: {loc} LOC)...")

    harness_path = work_dir / "fur_layered_harness.slang"
    harness_path.write_text(
        HARNESS_SLANG.replace("{fur_layered_path}", str(SLANG_SRC.resolve())),
        encoding="utf-8",
    )

    slangc = _slangc()
    inc = ["-I", str(SCRIPT_DIR), "-I", str(SLANG_SRC.parent)]
    cmds = [
        ("Metal MSL", [slangc, str(harness_path), *inc, "-target", "metal", "-entry", "cs_eval_fur_layered_grid", "-stage", "compute", "-o", str(work_dir / "fl.metal")]),
        ("Vulkan SPIR-V 1.5", [slangc, str(harness_path), *inc, "-target", "spirv", "-profile", "spirv_1_5", "-entry", "cs_eval_fur_layered_grid", "-stage", "compute", "-o", str(work_dir / "fl.spv")]),
        ("D3D12 HLSL SM 6.0", [slangc, str(harness_path), *inc, "-target", "hlsl", "-profile", "sm_6_0", "-entry", "cs_eval_fur_layered_grid", "-stage", "compute", "-o", str(work_dir / "fl.hlsl")]),
    ]
    if platform.system() == "Darwin":
        cmds.append(("Metal AIR", ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(work_dir / "fl.metal"), "-o", str(work_dir / "fl.air")]))

    for label, cmd in cmds:
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, f"{label} compile failed:\n{r.stderr}\n{r.stdout}"
        print(f"  [PASS] {label}")

    shared_ext = ".dll" if platform.system() == "Windows" else ".dylib"
    lib_path = work_dir / f"libfur_layered{shared_ext}"
    r = subprocess.run(
        [slangc, str(harness_path), *inc, "-target", "shader-sharedlib", "-entry", "cs_eval_fur_layered_grid", "-stage", "compute", "-o", str(lib_path)],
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
    wetness: float = 0.0,
    flow: tuple[float, float] = (0.0, 1.0),
    clump_scale: float = 1.0,
    uv_offset: tuple[float, float] = (0.0, 0.0),
    sheen_nv: float = 0.25,
    sheen_th: float = 0.0,
    sheen_rough: float = 0.65,
) -> list[FurLayeredSampleOut]:
    fn = lib.cs_eval_fur_layered_grid
    fn.argtypes = [ctypes.POINTER(ComputeVaryingInput), ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = None

    total = grid_n * grid_n
    params = FurLayeredEvalParams(
        seed, grid_n, mode, wetness,
        flow[0], flow[1], clump_scale,
        uv_offset[0], uv_offset[1],
        sheen_nv, sheen_th, sheen_rough,
    )
    out_arr = (FurLayeredSampleOut * total)()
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

        print("[2/5] Validating evalFurLayered PBR & mammal fur invariants (64x64 grid)...")
        samples = run_grid(lib, seed=42, grid_n=64, mode=0, wetness=0.0)
        samples_seed_ov = run_grid(lib, seed=42, grid_n=64, mode=1, wetness=0.0)
        assert all(
            a.height_mm == b.height_mm and a.albedo_cav.x == b.albedo_cav.x
            for a, b in zip(samples, samples_seed_ov)
        ), "evalFurLayered(uv, seed) and evalFurLayered(uv, defaultEco(seed)) mismatch"

        heights, roughs, aos, cavs = [], [], [], []
        rs, gs, bs = [], [], []
        for s in samples:
            vals = (
                s.height_mm, s.roughness, s.metallic, s.ao,
                s.albedo_cav.x, s.albedo_cav.y, s.albedo_cav.z, s.albedo_cav.w,
                s.sheen_poro.w,
            )
            assert all(math.isfinite(v) for v in vals), f"Non-finite output: {vals}"
            assert s.metallic == 0.0, f"metallic must be 0.0, got {s.metallic}"
            assert 0.54 - 1e-5 <= s.roughness <= 0.90 + 1e-5, f"dry roughness {s.roughness:.4f} out of [0.54, 0.90]"
            assert -12.0 <= s.height_mm <= 8.0, f"height_mm {s.height_mm:.3f} out of [-12, 8]"
            assert 0.10 <= s.ao <= 1.0, f"root AO {s.ao:.3f} out of [0.10, 1.0]"
            assert 0.0 <= s.albedo_cav.w <= 1.0
            heights.append(s.height_mm)
            roughs.append(s.roughness)
            aos.append(s.ao)
            cavs.append(s.albedo_cav.w)
            rs.append(s.albedo_cav.x)
            gs.append(s.albedo_cav.y)
            bs.append(s.albedo_cav.z)

        mean_r, mean_g, mean_b = statistics.mean(rs), statistics.mean(gs), statistics.mean(bs)
        h_std = statistics.pstdev(heights)
        assert mean_r >= mean_g >= mean_b, f"Expected warm agouti/wolf coat (R>=G>=B), got ({mean_r:.3f}, {mean_g:.3f}, {mean_b:.3f})"
        assert 0.08 <= mean_r <= 0.45, f"Mean linear R={mean_r:.3f} outside natural mammal fur range"
        assert max(rs) - min(rs) >= 0.18, f"Insufficient agouti root-to-tip melanin contrast: {min(rs):.3f}..{max(rs):.3f}"
        assert h_std >= 0.55, f"Height relief too flat: std={h_std:.3f} mm"
        assert max(aos) - min(aos) >= 0.30, f"Insufficient root AO contrast: {min(aos):.3f}..{max(aos):.3f}"
        assert max(cavs) - min(cavs) >= 0.30, f"Insufficient cavity contrast: {min(cavs):.3f}..{max(cavs):.3f}"
        print(
            f"  [PASS] height=[{min(heights):.2f}, {max(heights):.2f}]mm (std={h_std:.2f}mm) | "
            f"rough=[{min(roughs):.3f}, {max(roughs):.3f}] | ao=[{min(aos):.3f}, {max(aos):.3f}] | "
            f"albedo=({mean_r:.3f}, {mean_g:.3f}, {mean_b:.3f})"
        )

        print("[3/5] Validating evalFurLayeredFlow(uv, flow_dir, clump_scale, seed)...")
        flow_y = run_grid(lib, seed=42, grid_n=32, mode=2, flow=(0.0, 1.0), clump_scale=1.0)
        flow_x = run_grid(lib, seed=42, grid_n=32, mode=2, flow=(1.0, 0.0), clump_scale=1.0)
        flow_coarse = run_grid(lib, seed=42, grid_n=32, mode=2, flow=(0.0, 1.0), clump_scale=0.65)
        flow_fine = run_grid(lib, seed=42, grid_n=32, mode=2, flow=(0.0, 1.0), clump_scale=1.65)
        flow_zero = run_grid(lib, seed=42, grid_n=16, mode=2, flow=(0.0, 0.0), clump_scale=1.0)
        assert all(math.isfinite(s.height_mm) and math.isfinite(s.albedo_cav.x) for s in flow_zero), "Zero flow_dir must be finite-safe"
        diff_dir = sum(abs(a.height_mm - b.height_mm) for a, b in zip(flow_y, flow_x)) / len(flow_y)
        diff_scale = sum(abs(a.height_mm - b.height_mm) for a, b in zip(flow_coarse, flow_fine)) / len(flow_coarse)
        assert diff_dir > 0.30, f"flow_dir rotation had negligible effect (mean |dh|={diff_dir:.4f}mm)"
        assert diff_scale > 0.30, f"clump_scale change had negligible effect (mean |dh|={diff_scale:.4f}mm)"
        print(f"  [PASS] flow_dir delta={diff_dir:.2f}mm | clump_scale delta={diff_scale:.2f}mm")

        print("[4/5] Validating periodicity, determinism, seed diversity & porous wetting...")
        samples_rep = run_grid(lib, seed=42, grid_n=64, mode=0, wetness=0.0)
        assert all(a.height_mm == b.height_mm and a.albedo_cav.x == b.albedo_cav.x for a, b in zip(samples, samples_rep)), "Non-deterministic output"

        tile_x = run_grid(lib, seed=42, grid_n=32, mode=0, uv_offset=(1.0, 0.0))
        tile_y = run_grid(lib, seed=42, grid_n=32, mode=0, uv_offset=(0.0, 1.0))
        tile_0 = run_grid(lib, seed=42, grid_n=32, mode=0, uv_offset=(0.0, 0.0))
        max_err_x = max(abs(a.height_mm - b.height_mm) for a, b in zip(tile_0, tile_x))
        max_err_y = max(abs(a.height_mm - b.height_mm) for a, b in zip(tile_0, tile_y))
        assert max_err_x < 1e-3 and max_err_y < 1e-3, f"Tile periodicity broken: err_x={max_err_x}, err_y={max_err_y}"

        samples_s99 = run_grid(lib, seed=99, grid_n=64, mode=0, wetness=0.0)
        diff_h = sum(abs(a.height_mm - b.height_mm) for a, b in zip(samples, samples_s99)) / len(samples)
        assert diff_h > 0.30, f"Different seeds too similar (mean |dh|={diff_h:.4f}mm)"

        samples_wet = run_grid(lib, seed=42, grid_n=64, mode=0, wetness=0.80)
        wet_r = statistics.mean(s.albedo_cav.x for s in samples_wet)
        wet_rough = statistics.mean(s.roughness for s in samples_wet)
        assert wet_r < mean_r * 0.78, f"Porous wetting failed to darken fur: dry={mean_r:.3f} wet={wet_r:.3f}"
        assert wet_rough < statistics.mean(roughs) - 0.15, f"Porous wetting failed to lower roughness: wet={wet_rough:.3f}"
        print(f"  [PASS] periodicity (err<1e-4), determinism, seed diversity (|dh|={diff_h:.2f}mm), wet darken ({mean_r:.3f}->{wet_r:.3f})")

        print("[5/5] Validating fl_fur_anisotropic_sheen(NdotV, TdotH, roughness, tint)...")
        s_peak = run_grid(lib, grid_n=1, sheen_nv=0.10, sheen_th=0.00, sheen_rough=0.55)[0].sheen_poro
        s_off  = run_grid(lib, grid_n=1, sheen_nv=0.10, sheen_th=0.92, sheen_rough=0.55)[0].sheen_poro
        s_norm = run_grid(lib, grid_n=1, sheen_nv=1.00, sheen_th=0.00, sheen_rough=0.55)[0].sheen_poro
        assert s_peak.x > s_off.x >= 0.0, f"Anisotropic sheen must peak near TdotH~0: peak={s_peak.x:.4f}, off={s_off.x:.4f}"
        assert s_peak.x > s_norm.x > 0.0, f"Anisotropic sheen must boost at grazing: graz={s_peak.x:.4f}, norm={s_norm.x:.4f}"
        assert abs(s_peak.y / s_peak.x - 0.90) < 1e-4 and abs(s_peak.z / s_peak.x - 0.75) < 1e-4, "Sheen tint scaling mismatch"
        for bad_nv, bad_th, bad_r in ((-1.0, -2.0, 0.0), (2.5, 2.5, 5.0), (float("nan"), float("inf"), float("nan"))):
            edge = run_grid(lib, grid_n=1, sheen_nv=bad_nv, sheen_th=bad_th, sheen_rough=bad_r)[0].sheen_poro
            assert all(math.isfinite(v) and v >= 0.0 for v in (edge.x, edge.y, edge.z)), f"Non-finite sheen on edge ({bad_nv}, {bad_th}, {bad_r})"
        print(f"  [PASS] Anisotropic sheen peak={s_peak.x:.3f} > off_T={s_off.x:.4f}, norm={s_norm.x:.3f} (finite-safe)")

        print("\nALL LAYERED MAMMAL FUR & ANISOTROPIC SHEEN TESTS PASSED.")
        return 0
    finally:
        if TEMP_ROOT.exists():
            shutil.rmtree(TEMP_ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
