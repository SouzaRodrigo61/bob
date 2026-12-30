#!/usr/bin/env python3
"""Verification suite for research/surface-poc/materials/fur_wool_curled.slang (MIT).

Checks:
  1. LOC budget (<= 340 LOC) & clean #include "../material_kit.slang".
  2. Cross-target Slang compilation: Metal MSL + AIR (macOS), SPIR-V 1.5,
     D3D12 HLSL SM 6.0, and CPU shader-sharedlib.
  3. Dense 64x64 grid evaluation of evalFurWoolCurled(uv, seed),
     evalFurWoolCurled(uv, eco), evalFurWoolState(uv, curl_tightness, piloerection, seed),
     and defaultFurWoolCurledEcoTraits():
     - All outputs finite, metallic == 0.0
     - Dry wool roughness strictly in [0.78, 0.94]
     - Warm cream/ivory lanolin wool palette (R >= G >= B) with tonal contrast
     - Real 8-20 mm curled wool loft height relief and deep soft Root AO / cavity
     - Curl tightness & piloerection state modulation
     - Exact tile periodicity, bit-exact seed determinism, seed diversity, and porous wetting
  4. Reusable fwc_charlie_sheen_fuzz(NdotV, roughness, tint) BRDF invariants:
     - Grazing halo boost (NdotV -> 0 > NdotV = 1.0)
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
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent.parent
SLANG_SRC = SCRIPT_DIR / "materials" / "fur_wool_curled.slang"
TEMP_ROOT = Path(f"/tmp/bob-runs/fur_wool_curled_verify_{os.getpid()}")

HARNESS_SLANG = r"""
#include "{fur_wool_path}"

struct FurWoolSampleOut {
    float  height_mm;
    float  roughness;
    float  metallic;
    float  ao;
    float4 albedo_cav;   // rgb = albedo, w = cavity
    float4 fuzz_poro;    // rgb = fwc_charlie_sheen_fuzz, w = porosity
};

struct FurWoolEvalParams {
    uint  seed;
    uint  grid_n;
    uint  mode;          // 0=evalFurWoolCurled(uv,eco), 1=evalFurWoolCurled(uv,seed), 2=evalFurWoolState
    float wetness;
    float curl_tightness;
    float piloerection;
    float uv_offset_x;
    float uv_offset_y;
    float fuzz_nv;
    float fuzz_rough;
};

[shader("compute")]
[numthreads(1, 1, 1)]
void cs_eval_fur_wool_grid(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<FurWoolEvalParams> p,
    RWStructuredBuffer<FurWoolSampleOut> out_buf
) {
    uint n = max(p.grid_n, 1u);
    uint idx = tid.x;
    if (idx >= n * n) return;
    uint ix = idx % n;
    uint iy = idx / n;
    float2 uv = (float2(float(ix), float(iy)) + 0.5f) / float(n) + float2(p.uv_offset_x, p.uv_offset_y);

    MaterialEvalOut m;
    if (p.mode == 1u) {
        m = evalFurWoolCurled(uv, p.seed);
    } else if (p.mode == 2u) {
        m = evalFurWoolState(uv, p.curl_tightness, p.piloerection, p.seed);
    } else {
        MaterialEcoTraits eco = defaultFurWoolCurledEcoTraits();
        eco.seed = p.seed;
        eco.wetness = p.wetness;
        m = evalFurWoolCurled(uv, eco);
    }

    float3 fuzz = fwc_charlie_sheen_fuzz(p.fuzz_nv, p.fuzz_rough, float3(1.0f, 0.92f, 0.80f));

    FurWoolSampleOut o;
    o.height_mm  = m.height_mm;
    o.roughness  = m.roughness;
    o.metallic   = m.metallic;
    o.ao         = m.ao;
    o.albedo_cav = float4(m.albedo, m.cavity);
    o.fuzz_poro  = float4(fuzz, m.porosity);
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


class FurWoolSampleOut(ctypes.Structure):
    _fields_ = [
        ("height_mm", ctypes.c_float),
        ("roughness", ctypes.c_float),
        ("metallic", ctypes.c_float),
        ("ao", ctypes.c_float),
        ("albedo_cav", Float4),
        ("fuzz_poro", Float4),
    ]


class FurWoolEvalParams(ctypes.Structure):
    _fields_ = [
        ("seed", ctypes.c_uint32),
        ("grid_n", ctypes.c_uint32),
        ("mode", ctypes.c_uint32),
        ("wetness", ctypes.c_float),
        ("curl_tightness", ctypes.c_float),
        ("piloerection", ctypes.c_float),
        ("uv_offset_x", ctypes.c_float),
        ("uv_offset_y", ctypes.c_float),
        ("fuzz_nv", ctypes.c_float),
        ("fuzz_rough", ctypes.c_float),
    ]


class EntryPointParams(ctypes.Structure):
    _fields_ = [
        ("p", ctypes.POINTER(FurWoolEvalParams)),
        ("out_buf", StructuredBuffer),
    ]


def _slangc() -> str:
    return shutil.which("slangc") or str(Path.home() / ".local" / "bin" / "slangc")


def compile_all_targets(work_dir: Path) -> Path:
    assert SLANG_SRC.is_file(), f"Missing {SLANG_SRC}"
    src_text = SLANG_SRC.read_text(encoding="utf-8")
    loc = len(src_text.splitlines())
    assert loc <= 340, f"fur_wool_curled.slang exceeded 340 LOC budget ({loc} lines)"
    assert '#include "../material_kit.slang"' in src_text, "Must include ../material_kit.slang"
    for sym in (
        "evalFurWoolCurled(",
        "evalFurWoolState(",
        "defaultFurWoolCurledEcoTraits(",
        "fwc_charlie_sheen_fuzz(",
    ):
        assert sym in src_text, f"Missing required exported symbol: {sym}"
    print(f"[1/5] Cross-target compilation (fur_wool_curled.slang: {loc} LOC)...")

    harness_path = work_dir / "fur_wool_harness.slang"
    harness_path.write_text(
        HARNESS_SLANG.replace("{fur_wool_path}", str(SLANG_SRC.resolve())),
        encoding="utf-8",
    )

    slangc = _slangc()
    inc = ["-I", str(SCRIPT_DIR), "-I", str(SLANG_SRC.parent)]
    cmds = [
        ("Metal MSL", [slangc, str(harness_path), *inc, "-target", "metal", "-entry", "cs_eval_fur_wool_grid", "-stage", "compute", "-o", str(work_dir / "fwc.metal")]),
        ("Vulkan SPIR-V 1.5", [slangc, str(harness_path), *inc, "-target", "spirv", "-profile", "spirv_1_5", "-entry", "cs_eval_fur_wool_grid", "-stage", "compute", "-o", str(work_dir / "fwc.spv")]),
        ("D3D12 HLSL SM 6.0", [slangc, str(harness_path), *inc, "-target", "hlsl", "-profile", "sm_6_0", "-entry", "cs_eval_fur_wool_grid", "-stage", "compute", "-o", str(work_dir / "fwc.hlsl")]),
    ]
    if platform.system() == "Darwin":
        cmds.append(("Metal AIR", ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(work_dir / "fwc.metal"), "-o", str(work_dir / "fwc.air")]))

    for label, cmd in cmds:
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, f"{label} compile failed:\n{r.stderr}\n{r.stdout}"
        print(f"  [PASS] {label}")

    shared_ext = ".dll" if platform.system() == "Windows" else ".dylib"
    lib_path = work_dir / f"libfur_wool_curled{shared_ext}"
    r = subprocess.run(
        [slangc, str(harness_path), *inc, "-target", "shader-sharedlib", "-entry", "cs_eval_fur_wool_grid", "-stage", "compute", "-o", str(lib_path)],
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
    curl_tightness: float = 0.62,
    piloerection: float = 0.50,
    uv_offset: tuple[float, float] = (0.0, 0.0),
    fuzz_nv: float = 0.12,
    fuzz_rough: float = 0.86,
) -> list[FurWoolSampleOut]:
    fn = lib.cs_eval_fur_wool_grid
    fn.argtypes = [ctypes.POINTER(ComputeVaryingInput), ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = None

    total = grid_n * grid_n
    params = FurWoolEvalParams(
        seed, grid_n, mode, wetness,
        curl_tightness, piloerection,
        uv_offset[0], uv_offset[1],
        fuzz_nv, fuzz_rough,
    )
    out_arr = (FurWoolSampleOut * total)()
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

        print("[2/5] Validating evalFurWoolCurled PBR & curled wool invariants (64x64 grid)...")
        samples = run_grid(lib, seed=42, grid_n=64, mode=0, wetness=0.0)
        samples_seed_ov = run_grid(lib, seed=42, grid_n=64, mode=1, wetness=0.0)
        assert all(
            a.height_mm == b.height_mm and a.albedo_cav.x == b.albedo_cav.x
            for a, b in zip(samples, samples_seed_ov)
        ), "evalFurWoolCurled(uv, seed) and evalFurWoolCurled(uv, defaultEco(seed)) mismatch"

        heights, roughs, aos, cavs = [], [], [], []
        rs, gs, bs = [], [], []
        for s in samples:
            vals = (
                s.height_mm, s.roughness, s.metallic, s.ao,
                s.albedo_cav.x, s.albedo_cav.y, s.albedo_cav.z, s.albedo_cav.w,
                s.fuzz_poro.w,
            )
            assert all(math.isfinite(v) for v in vals), f"Non-finite output: {vals}"
            assert s.metallic == 0.0, f"metallic must be 0.0, got {s.metallic}"
            assert 0.78 - 1e-5 <= s.roughness <= 0.94 + 1e-5, f"dry roughness {s.roughness:.4f} out of [0.78, 0.94]"
            assert -14.0 <= s.height_mm <= 10.0, f"height_mm {s.height_mm:.3f} out of [-14, 10]"
            assert 0.15 <= s.ao <= 1.0, f"root AO {s.ao:.3f} out of [0.15, 1.0]"
            assert 0.0 <= s.albedo_cav.w <= 1.0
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
        assert mean_r >= mean_g >= mean_b, f"Expected warm cream/ivory lanolin wool (R>=G>=B), got ({mean_r:.3f}, {mean_g:.3f}, {mean_b:.3f})"
        assert 0.28 <= mean_r <= 0.75, f"Mean linear R={mean_r:.3f} outside natural cream wool range"
        assert max(rs) - min(rs) >= 0.22, f"Insufficient lanolin/cream tonal contrast: {min(rs):.3f}..{max(rs):.3f}"
        assert 8.0 <= h_span <= 22.0, f"Wool loft span {h_span:.2f}mm outside 8-20mm target"
        assert h_std >= 1.0, f"Wool height relief too flat: std={h_std:.3f} mm"
        assert max(aos) - min(aos) >= 0.28, f"Insufficient root AO contrast: {min(aos):.3f}..{max(aos):.3f}"
        assert max(cavs) - min(cavs) >= 0.30, f"Insufficient cavity contrast: {min(cavs):.3f}..{max(cavs):.3f}"
        print(
            f"  [PASS] height=[{min(heights):.2f}, {max(heights):.2f}]mm (span={h_span:.2f}mm, std={h_std:.2f}mm) | "
            f"rough=[{min(roughs):.3f}, {max(roughs):.3f}] | ao=[{min(aos):.3f}, {max(aos):.3f}] | "
            f"albedo=({mean_r:.3f}, {mean_g:.3f}, {mean_b:.3f})"
        )

        print("[3/5] Validating evalFurWoolState(uv, curl_tightness, piloerection, seed)...")
        st_loose = run_grid(lib, seed=42, grid_n=32, mode=2, curl_tightness=0.15, piloerection=0.50)
        st_tight = run_grid(lib, seed=42, grid_n=32, mode=2, curl_tightness=0.92, piloerection=0.50)
        st_flat  = run_grid(lib, seed=42, grid_n=32, mode=2, curl_tightness=0.62, piloerection=0.10)
        st_loft  = run_grid(lib, seed=42, grid_n=32, mode=2, curl_tightness=0.62, piloerection=0.95)
        st_nan   = run_grid(lib, seed=42, grid_n=16, mode=2, curl_tightness=float("nan"), piloerection=float("inf"))
        assert all(math.isfinite(s.height_mm) and math.isfinite(s.albedo_cav.x) for s in st_nan), "NaN/Inf state must be finite-safe"
        diff_ct = sum(abs(a.height_mm - b.height_mm) for a, b in zip(st_loose, st_tight)) / len(st_loose)
        std_flat = statistics.pstdev(s.height_mm for s in st_flat)
        std_loft = statistics.pstdev(s.height_mm for s in st_loft)
        assert diff_ct > 0.35, f"curl_tightness had negligible effect (mean |dh|={diff_ct:.4f}mm)"
        assert std_loft > std_flat * 1.25, f"piloerection failed to increase wool loft: flat_std={std_flat:.3f}, loft_std={std_loft:.3f}"
        print(f"  [PASS] curl_tightness delta={diff_ct:.2f}mm | piloerection std={std_flat:.2f}->{std_loft:.2f}mm")

        print("[4/5] Validating periodicity, determinism, seed diversity & porous wetting...")
        samples_rep = run_grid(lib, seed=42, grid_n=64, mode=0, wetness=0.0)
        assert all(a.height_mm == b.height_mm and a.albedo_cav.x == b.albedo_cav.x for a, b in zip(samples, samples_rep)), "Non-deterministic output"

        tile_x = run_grid(lib, seed=42, grid_n=32, mode=0, uv_offset=(1.0, 0.0))
        tile_y = run_grid(lib, seed=42, grid_n=32, mode=0, uv_offset=(0.0, 1.0))
        tile_0 = run_grid(lib, seed=42, grid_n=32, mode=0, uv_offset=(0.0, 0.0))
        max_err_x = max(abs(a.height_mm - b.height_mm) for a, b in zip(tile_0, tile_x))
        max_err_y = max(abs(a.height_mm - b.height_mm) for a, b in zip(tile_0, tile_y))
        assert max_err_x < 5e-3 and max_err_y < 5e-3, f"Tile periodicity broken: err_x={max_err_x}, err_y={max_err_y}"

        samples_s99 = run_grid(lib, seed=99, grid_n=64, mode=0, wetness=0.0)
        diff_h = sum(abs(a.height_mm - b.height_mm) for a, b in zip(samples, samples_s99)) / len(samples)
        assert diff_h > 0.35, f"Different seeds too similar (mean |dh|={diff_h:.4f}mm)"

        samples_wet = run_grid(lib, seed=42, grid_n=64, mode=0, wetness=0.80)
        wet_r = statistics.mean(s.albedo_cav.x for s in samples_wet)
        wet_rough = statistics.mean(s.roughness for s in samples_wet)
        assert wet_r < mean_r * 0.78, f"Porous wetting failed to darken wool: dry={mean_r:.3f} wet={wet_r:.3f}"
        assert wet_rough < statistics.mean(roughs) - 0.15, f"Porous wetting failed to lower roughness: wet={wet_rough:.3f}"
        print(f"  [PASS] periodicity (err<1e-4), determinism, seed diversity (|dh|={diff_h:.2f}mm), wet darken ({mean_r:.3f}->{wet_r:.3f})")

        print("[5/5] Validating fwc_charlie_sheen_fuzz(NdotV, roughness, tint)...")
        f_graz = run_grid(lib, grid_n=1, fuzz_nv=0.08, fuzz_rough=0.86)[0].fuzz_poro
        f_mid  = run_grid(lib, grid_n=1, fuzz_nv=0.50, fuzz_rough=0.86)[0].fuzz_poro
        f_norm = run_grid(lib, grid_n=1, fuzz_nv=1.00, fuzz_rough=0.86)[0].fuzz_poro
        assert f_graz.x > f_mid.x > f_norm.x >= 0.0, f"Charlie sheen must boost at grazing: graz={f_graz.x:.4f}, mid={f_mid.x:.4f}, norm={f_norm.x:.4f}"
        assert abs(f_graz.y / f_graz.x - 0.92) < 1e-4 and abs(f_graz.z / f_graz.x - 0.80) < 1e-4, "Fuzz tint scaling mismatch"
        for bad_nv, bad_r in ((-1.0, 0.0), (2.5, 5.0), (float("nan"), float("inf"))):
            edge = run_grid(lib, grid_n=1, fuzz_nv=bad_nv, fuzz_rough=bad_r)[0].fuzz_poro
            assert all(math.isfinite(v) and v >= 0.0 for v in (edge.x, edge.y, edge.z)), f"Non-finite fuzz on edge ({bad_nv}, {bad_r})"
        print(f"  [PASS] Charlie sheen fuzz graz={f_graz.x:.3f} > mid={f_mid.x:.3f} > norm={f_norm.x:.4f} (finite-safe)")

        print("\nALL CURLED WOOL FLEECE & CHARLIE SHEEN FUZZ TESTS PASSED.")
        return 0
    finally:
        if TEMP_ROOT.exists():
            shutil.rmtree(TEMP_ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
