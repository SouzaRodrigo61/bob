#!/usr/bin/env python3
"""Verification suite for research/surface-poc/materials/avian/avian_beak_horn.slang (MIT).

Checks:
  1. LOC budget (<= 300 LOC) & clean #include "../../material_kit.slang".
  2. Cross-target Slang compilation: Metal MSL + AIR (macOS), SPIR-V 1.5,
     D3D12 HLSL SM 6.0, and CPU shader-sharedlib.
  3. Dense 64x64 grid evaluation of evalAvianBeakHorn(uv, seed),
     evalAvianBeakHorn(uv, eco), evalAvianBeakWear(uv, wear_amount, seed),
     and defaultAvianBeakHornEcoTraits():
     - All outputs finite, metallic == 0.0 everywhere
     - Waxy semi-glossy horn body roughness [0.25, 0.44] vs rougher micro-scratches
       and weathered crevices [0.55, 0.72]
     - Warm golden-amber ivory to dusky horn-brown linear albedo (R > G > B)
     - Longitudinal growth striation anisotropy (|dh/dy| > |dh/dx|)
     - Monotonic wear response via evalAvianBeakWear (higher wear -> higher roughness/cavity)
     - Exact tile periodicity, bit-exact determinism, seed diversity, and porous wetting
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
SLANG_SRC = SCRIPT_DIR / "materials" / "avian" / "avian_beak_horn.slang"
TEMP_ROOT = Path(f"/tmp/bob-runs/avian_beak_horn_verify_{os.getpid()}")

HARNESS_SLANG = r"""
#include "{beak_horn_path}"

struct AbhSampleOut {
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

struct AbhEvalParams {
    uint  seed;
    uint  grid_n;
    uint  mode;          // 0 = (uv, eco), 1 = (uv, seed), 2 = Wear(uv, wear, seed), 3 = defaultEco()
    uint  _pad;
    float wetness;
    float wear;
    float dust;
    float uv_offset_x;
    float uv_offset_y;
    float _p0;
    float _p1;
    float _p2;
};

[shader("compute")]
[numthreads(1, 1, 1)]
void cs_eval_beak_horn_grid(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<AbhEvalParams> p,
    RWStructuredBuffer<AbhSampleOut> out_buf
) {
    uint n = max(p.grid_n, 1u);
    uint idx = tid.x;
    if (idx >= n * n) return;
    uint ix = idx % n;
    uint iy = idx / n;
    float2 uv = (float2(float(ix), float(iy)) + 0.5f) / float(n) + float2(p.uv_offset_x, p.uv_offset_y);

    MaterialEvalOut m;
    if (p.mode == 0u) {
        MaterialEcoTraits eco = defaultAvianBeakHornEcoTraits(p.seed);
        eco.wetness = p.wetness;
        eco.wear = p.wear;
        eco.dust = p.dust;
        m = evalAvianBeakHorn(uv, eco);
    } else if (p.mode == 1u) {
        m = evalAvianBeakHorn(uv, p.seed);
    } else if (p.mode == 2u) {
        m = evalAvianBeakWear(uv, p.wear, p.seed);
    } else {
        MaterialEcoTraits eco = defaultAvianBeakHornEcoTraits();
        m = evalAvianBeakHorn(uv, eco);
    }

    AbhSampleOut o;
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


class AbhSampleOut(ctypes.Structure):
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


class AbhEvalParams(ctypes.Structure):
    _fields_ = [
        ("seed", ctypes.c_uint32),
        ("grid_n", ctypes.c_uint32),
        ("mode", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
        ("wetness", ctypes.c_float),
        ("wear", ctypes.c_float),
        ("dust", ctypes.c_float),
        ("uv_offset_x", ctypes.c_float),
        ("uv_offset_y", ctypes.c_float),
        ("_p0", ctypes.c_float),
        ("_p1", ctypes.c_float),
        ("_p2", ctypes.c_float),
    ]


class EntryPointParams(ctypes.Structure):
    _fields_ = [
        ("p", ctypes.POINTER(AbhEvalParams)),
        ("out_buf", StructuredBuffer),
    ]


def _slangc() -> str:
    return shutil.which("slangc") or str(Path.home() / ".local" / "bin" / "slangc")


def compile_all_targets(work_dir: Path) -> Path:
    assert SLANG_SRC.is_file(), f"Missing {SLANG_SRC}"
    src_text = SLANG_SRC.read_text(encoding="utf-8")
    loc = len(src_text.splitlines())
    assert loc <= 300, f"avian_beak_horn.slang exceeded 300 LOC budget ({loc} lines)"
    assert '#include "../../material_kit.slang"' in src_text, "Must include ../../material_kit.slang"
    print(f"[1/4] Cross-target compilation (avian_beak_horn.slang: {loc} LOC)...")

    harness_path = work_dir / "beak_horn_harness.slang"
    harness_path.write_text(
        HARNESS_SLANG.replace("{beak_horn_path}", str(SLANG_SRC.resolve())), encoding="utf-8"
    )

    slangc = _slangc()
    inc = ["-I", str(SCRIPT_DIR), "-I", str(SLANG_SRC.parent)]
    cmds = [
        ("Metal MSL", [slangc, str(harness_path), *inc, "-target", "metal", "-entry", "cs_eval_beak_horn_grid", "-stage", "compute", "-o", str(work_dir / "abh.metal")]),
        ("Vulkan SPIR-V 1.5", [slangc, str(harness_path), *inc, "-target", "spirv", "-profile", "spirv_1_5", "-entry", "cs_eval_beak_horn_grid", "-stage", "compute", "-o", str(work_dir / "abh.spv")]),
        ("D3D12 HLSL SM 6.0", [slangc, str(harness_path), *inc, "-target", "hlsl", "-profile", "sm_6_0", "-entry", "cs_eval_beak_horn_grid", "-stage", "compute", "-o", str(work_dir / "abh.hlsl")]),
    ]
    if platform.system() == "Darwin":
        cmds.append(("Metal AIR", ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(work_dir / "abh.metal"), "-o", str(work_dir / "abh.air")]))

    for label, cmd in cmds:
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, f"{label} compile failed:\n{r.stderr}\n{r.stdout}"
        print(f"  [PASS] {label}")

    shared_ext = ".dll" if platform.system() == "Windows" else ".dylib"
    lib_path = work_dir / f"libavian_beak_horn{shared_ext}"
    r = subprocess.run(
        [slangc, str(harness_path), *inc, "-target", "shader-sharedlib", "-entry", "cs_eval_beak_horn_grid", "-stage", "compute", "-o", str(lib_path)],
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
    wear: float = 0.35,
    dust: float = 0.14,
    uv_offset: tuple[float, float] = (0.0, 0.0),
) -> list[AbhSampleOut]:
    fn = lib.cs_eval_beak_horn_grid
    fn.argtypes = [ctypes.POINTER(ComputeVaryingInput), ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = None

    total = grid_n * grid_n
    params = AbhEvalParams(
        seed, grid_n, mode, 0, wetness, wear, dust,
        uv_offset[0], uv_offset[1], 0.0, 0.0, 0.0,
    )
    out_arr = (AbhSampleOut * total)()
    ep = EntryPointParams(
        p=ctypes.pointer(params),
        out_buf=StructuredBuffer(ctypes.cast(out_arr, ctypes.c_void_p), total),
    )
    vi = ComputeVaryingInput(UInt3(0, 0, 0), UInt3(total, 1, 1))
    fn(ctypes.byref(vi), ctypes.byref(ep), None)
    return list(out_arr)


def gradient_anisotropy(samples: list[AbhSampleOut], n: int) -> tuple[float, float]:
    dx_acc = 0.0
    dy_acc = 0.0
    count = 0
    for y in range(n - 1):
        row = y * n
        nxt = (y + 1) * n
        for x in range(n - 1):
            h0 = samples[row + x].height_mm
            dx_acc += abs(samples[row + x + 1].height_mm - h0)
            dy_acc += abs(samples[nxt + x].height_mm - h0)
            count += 1
    return dx_acc / count, dy_acc / count


def check_pbr_invariants(samples: list[AbhSampleOut], label: str) -> tuple[float, float, float, float]:
    heights, roughs, aos, cavs = [], [], [], []
    rs, gs, bs = [], [], []
    for s in samples:
        vals = (
            s.height_mm, s.roughness, s.metallic, s.ao,
            s.albedo_cav.x, s.albedo_cav.y, s.albedo_cav.z, s.albedo_cav.w, s.porosity,
        )
        assert all(math.isfinite(v) for v in vals), f"[{label}] Non-finite output: {vals}"
        assert s.metallic == 0.0, f"[{label}] metallic must be 0.0, got {s.metallic}"
        assert 0.25 - 1e-5 <= s.roughness <= 0.72 + 1e-5, (
            f"[{label}] dry roughness {s.roughness:.4f} out of [0.25, 0.72]"
        )
        assert -6.0 <= s.height_mm <= 6.0, f"[{label}] height_mm {s.height_mm:.3f} out of [-6, 6]"
        assert 0.0 <= s.ao <= 1.0 and 0.0 <= s.albedo_cav.w <= 1.0
        heights.append(s.height_mm)
        roughs.append(s.roughness)
        aos.append(s.ao)
        cavs.append(s.albedo_cav.w)
        rs.append(s.albedo_cav.x)
        gs.append(s.albedo_cav.y)
        bs.append(s.albedo_cav.z)

    h_span = max(heights) - min(heights)
    h_std = statistics.pstdev(heights)
    mean_r, mean_g, mean_b = statistics.mean(rs), statistics.mean(gs), statistics.mean(bs)
    lumas = [0.2126 * r + 0.7152 * g + 0.0722 * b for r, g, b in zip(rs, gs, bs)]
    luma_span = max(lumas) - min(lumas)

    assert h_span >= 1.2, f"[{label}] relief span too flat: {h_span:.2f} mm"
    assert h_std >= 0.18, f"[{label}] height std too low: {h_std:.2f} mm"
    assert min(roughs) <= 0.36 and max(roughs) >= 0.56, (
        f"[{label}] expected waxy horn body (<=0.36) vs worn scratches/crevices (>=0.56), "
        f"got [{min(roughs):.3f}, {max(roughs):.3f}]"
    )
    assert mean_r > mean_g > mean_b, f"[{label}] must be warm amber-ivory/horn-brown (R>G>B), got ({mean_r:.3f}, {mean_g:.3f}, {mean_b:.3f})"
    assert luma_span >= 0.25, f"[{label}] insufficient base-to-tip horn tonal range: {luma_span:.3f}"
    print(
        f"  [PASS] {label:14s} | h=[{min(heights):.2f}, {max(heights):.2f}]mm (span={h_span:.2f}mm, std={h_std:.2f}) | "
        f"rough=[{min(roughs):.3f}, {max(roughs):.3f}] | ao=[{min(aos):.2f}, {max(aos):.2f}] | "
        f"alb=({mean_r:.3f}, {mean_g:.3f}, {mean_b:.3f})"
    )
    return mean_r, mean_g, mean_b, statistics.mean(roughs)


def main() -> int:
    if TEMP_ROOT.exists():
        shutil.rmtree(TEMP_ROOT)
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    try:
        lib_path = compile_all_targets(TEMP_ROOT)
        lib = ctypes.CDLL(str(lib_path))

        print("[2/4] Validating PBR invariants & ABI exports (64x64 grid)...")
        s_seed = run_grid(lib, seed=42, grid_n=64, mode=1)
        s_eco  = run_grid(lib, seed=42, grid_n=64, mode=0, wetness=0.0, wear=0.35, dust=0.14)
        s_def  = run_grid(lib, seed=42, grid_n=64, mode=3)
        s_low  = run_grid(lib, seed=42, grid_n=64, mode=2, wear=0.05)
        s_high = run_grid(lib, seed=42, grid_n=64, mode=2, wear=0.90)

        ar, ag, ab, dry_r = check_pbr_invariants(s_seed, "default_seed")
        check_pbr_invariants(s_high, "high_wear")

        assert all(
            a.height_mm == b.height_mm and a.albedo_cav.x == b.albedo_cav.x and a.roughness == b.roughness
            for a, b in zip(s_seed, s_eco)
        ), "evalAvianBeakHorn(uv, seed) diverged from evalAvianBeakHorn(uv, defaultEco)"
        assert all(
            a.height_mm == b.height_mm and a.albedo_cav.x == b.albedo_cav.x
            for a, b in zip(s_seed, s_def)
        ), "defaultAvianBeakHornEcoTraits() diverged from defaultAvianBeakHornEcoTraits(42u)"
        print("  [PASS] evalAvianBeakHorn(uv, seed), (uv, eco), and defaultAvianBeakHornEcoTraits() match bit-for-bit")

        print("[3/4] Validating longitudinal striation anisotropy & wear response...")
        dx, dy = gradient_anisotropy(s_seed, 64)
        aniso = dy / max(dx, 1e-6)
        assert aniso > 1.25, f"Longitudinal growth striations must be strongly directional (dy/dx > 1.25), got {aniso:.2f}"

        r_low = statistics.mean(s.roughness for s in s_low)
        r_high = statistics.mean(s.roughness for s in s_high)
        cav_low = statistics.mean(s.albedo_cav.w for s in s_low)
        cav_high = statistics.mean(s.albedo_cav.w for s in s_high)
        assert r_high > r_low + 0.015, f"High wear must increase mean roughness: low={r_low:.4f}, high={r_high:.4f}"
        assert cav_high > cav_low + 0.02, f"High wear must increase scratch cavity: low={cav_low:.4f}, high={cav_high:.4f}"
        print(
            f"  [PASS] striation anisotropy dy/dx={aniso:.2f} | "
            f"wear rough {r_low:.3f}->{r_high:.3f} | cavity {cav_low:.3f}->{cav_high:.3f}"
        )

        print("[4/4] Validating periodicity, determinism, seed diversity & porous wetting...")
        s_rep = run_grid(lib, seed=42, grid_n=64, mode=1)
        assert all(a.height_mm == b.height_mm and a.albedo_cav.x == b.albedo_cav.x for a, b in zip(s_seed, s_rep)), "Non-deterministic output"

        s_t0 = run_grid(lib, seed=42, grid_n=32, mode=1, uv_offset=(0.0, 0.0))
        s_tx = run_grid(lib, seed=42, grid_n=32, mode=1, uv_offset=(1.0, 0.0))
        s_ty = run_grid(lib, seed=42, grid_n=32, mode=1, uv_offset=(0.0, 1.0))
        max_px = max(abs(a.height_mm - b.height_mm) for a, b in zip(s_t0, s_tx))
        max_py = max(abs(a.height_mm - b.height_mm) for a, b in zip(s_t0, s_ty))
        assert max_px < 1e-3 and max_py < 1e-3, f"Tile periodicity error: dx={max_px:.5f}, dy={max_py:.5f}"

        s_99 = run_grid(lib, seed=99, grid_n=64, mode=1)
        seed_diff = sum(abs(a.height_mm - b.height_mm) for a, b in zip(s_seed, s_99)) / len(s_seed)
        assert seed_diff > 0.15, f"Seed diversity too low (|dh|={seed_diff:.4f}mm)"

        s_wet = run_grid(lib, seed=42, grid_n=64, mode=0, wetness=0.85, wear=0.35, dust=0.14)
        wet_r = statistics.mean(s.albedo_cav.x for s in s_wet)
        wet_rough = statistics.mean(s.roughness for s in s_wet)
        assert wet_r < ar * 0.90, f"Porous wetting failed to darken horn: dry={ar:.3f} wet={wet_r:.3f}"
        assert wet_rough < dry_r - 0.12, f"Porous wetting failed to lower roughness: dry={dry_r:.3f} wet={wet_rough:.3f}"
        print(
            f"  [PASS] determinism, periodicity (err<{max(max_px, max_py):.1e}), "
            f"seed diversity (|dh|={seed_diff:.2f}mm), wet darken ({ar:.3f}->{wet_r:.3f})"
        )

        print("\nALL AVIAN BEAK HORN TESTS PASSED.")
        return 0
    finally:
        if TEMP_ROOT.exists():
            shutil.rmtree(TEMP_ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
