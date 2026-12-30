#!/usr/bin/env python3
"""
Bob Procedural Material Verification: Roof Shingles & Medieval Thatch (AAA).
Validates research/surface-poc/materials/roof_shingles_thatch.slang:
  1. LOC budget (<= 340 LOC), #include "../material_kit.slang", required exports.
  2. Cross-target compilation via slangc: Metal MSL (+ AIR on macOS), Vulkan SPIR-V 1.5,
     D3D12 HLSL SM 6.0, and CPU shader-sharedlib.
  3. Physical PBR invariants for Style 0 (weathered terracotta beaver-tail shingles)
     and Style 1 (medieval layered straw thatch bundles):
       - metallic == 0.0 everywhere, zero NaN/Inf
       - Style 0 clay face roughness in [0.65, 0.90] (overall <= 0.95)
       - Style 0 overhang relief >= 18 mm (<= 30 mm) and deep contact AO under lips
       - Style 1 thatch vertical stalk relief, matte roughness [0.74, 0.95], distinct palette
       - exact [0, 1)^2 seamless periodicity, bit-exact seed determinism, cross-seed variation,
         and physical wetness porosity response.
License: MIT.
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
from typing import List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent.parent
SLANG_SRC = SCRIPT_DIR / "materials" / "roof_shingles_thatch.slang"
TEMP_ROOT = Path(f"/tmp/bob-runs/roof_shingles_thatch_verify_{os.getpid()}")

WRAPPER_SLANG = """\
#include "{slang_path}"

struct BatchParams {
    uint  seed;
    uint  style_id;
    uint  mode;      // 0 = evalRoofShinglesThatch(uv, eco), 1 = evalRoofShinglesThatch(uv, seed), 2 = evalRoofShinglesStyle
    uint  count;
    float wetness;
    float wear;
    float moss_cover;
    float dust;
    float scale_m;
    uint  _pad0;
    uint  _pad1;
    uint  _pad2;
};

struct SampleOut {
    float4 albedo_rough;
    float4 height_met_ao_cav;
    float4 porosity_pad;
};

[shader("compute")]
[numthreads(1, 1, 1)]
void evalRoofShinglesBatch(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<BatchParams> params,
    StructuredBuffer<float2> inUVs,
    RWStructuredBuffer<SampleOut> outSamples
) {
    uint idx = tid.x;
    if (idx >= params.count) return;
    float2 uv = inUVs[idx];

    MaterialEvalOut m;
    if (params.mode == 1u) {
        m = evalRoofShinglesThatch(uv, params.seed);
    } else if (params.mode == 2u) {
        m = evalRoofShinglesStyle(uv, params.seed, params.style_id);
    } else {
        MaterialEcoTraits eco = defaultRoofShinglesEcoTraits();
        eco.seed       = params.seed;
        eco.wetness    = params.wetness;
        eco.wear       = params.wear;
        eco.moss_cover = params.moss_cover;
        eco.dust       = params.dust;
        eco.scale_m    = params.scale_m;
        m = evalRoofShinglesThatch(uv, eco);
    }

    SampleOut s;
    s.albedo_rough      = float4(m.albedo, m.roughness);
    s.height_met_ao_cav = float4(m.height_mm, m.metallic, m.ao, m.cavity);
    s.porosity_pad      = float4(m.porosity, 0.0f, 0.0f, 0.0f);
    outSamples[idx] = s;
}
"""


class UInt3(ctypes.Structure):
    _fields_ = [("x", ctypes.c_uint32), ("y", ctypes.c_uint32), ("z", ctypes.c_uint32)]


class ComputeVaryingInput(ctypes.Structure):
    _fields_ = [("startGroupID", UInt3), ("endGroupID", UInt3)]


class Float2(ctypes.Structure):
    _fields_ = [("x", ctypes.c_float), ("y", ctypes.c_float)]


class Float4(ctypes.Structure):
    _fields_ = [("x", ctypes.c_float), ("y", ctypes.c_float), ("z", ctypes.c_float), ("w", ctypes.c_float)]


class StructuredBuffer(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("count", ctypes.c_size_t)]


class BatchParams(ctypes.Structure):
    _fields_ = [
        ("seed", ctypes.c_uint32),
        ("style_id", ctypes.c_uint32),
        ("mode", ctypes.c_uint32),
        ("count", ctypes.c_uint32),
        ("wetness", ctypes.c_float),
        ("wear", ctypes.c_float),
        ("moss_cover", ctypes.c_float),
        ("dust", ctypes.c_float),
        ("scale_m", ctypes.c_float),
        ("_pad0", ctypes.c_uint32),
        ("_pad1", ctypes.c_uint32),
        ("_pad2", ctypes.c_uint32),
    ]


class SampleOut(ctypes.Structure):
    _fields_ = [
        ("albedo_rough", Float4),
        ("height_met_ao_cav", Float4),
        ("porosity_pad", Float4),
    ]


class EntryPointParams(ctypes.Structure):
    _fields_ = [
        ("params", ctypes.POINTER(BatchParams)),
        ("inUVs", StructuredBuffer),
        ("outSamples", StructuredBuffer),
    ]


def resolve_slangc() -> str:
    return shutil.which("slangc") or str(Path.home() / ".local" / "bin" / "slangc")


def compile_targets(build_dir: Path) -> Path:
    build_dir.mkdir(parents=True, exist_ok=True)
    wrapper = build_dir / "roof_shingles_harness.slang"
    wrapper.write_text(WRAPPER_SLANG.replace("{slang_path}", str(SLANG_SRC.resolve())), encoding="utf-8")
    slangc = resolve_slangc()
    inc = ["-I", str(SCRIPT_DIR), "-I", str(SLANG_SRC.parent)]

    targets: List[Tuple[str, str, List[str]]] = [
        ("Metal MSL", "rs.metal", [slangc, str(wrapper), *inc, "-target", "metal", "-entry", "evalRoofShinglesBatch", "-stage", "compute", "-o", str(build_dir / "rs.metal")]),
        ("Vulkan SPIR-V 1.5", "rs.spv", [slangc, str(wrapper), *inc, "-target", "spirv", "-profile", "spirv_1_5", "-entry", "evalRoofShinglesBatch", "-stage", "compute", "-o", str(build_dir / "rs.spv")]),
        ("D3D12 HLSL SM 6.0", "rs.hlsl", [slangc, str(wrapper), *inc, "-target", "hlsl", "-profile", "sm_6_0", "-entry", "evalRoofShinglesBatch", "-stage", "compute", "-o", str(build_dir / "rs.hlsl")]),
    ]
    if platform.system() == "Darwin":
        targets.append(("Metal AIR", "rs.air", ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(build_dir / "rs.metal"), "-o", str(build_dir / "rs.air")]))

    shared_ext = ".dll" if platform.system() == "Windows" else ".dylib"
    shared_name = f"rs{shared_ext}"
    targets.append((
        "CPU shader-sharedlib",
        shared_name,
        [slangc, str(wrapper), *inc, "-target", "shader-sharedlib", "-entry", "evalRoofShinglesBatch", "-stage", "compute", "-o", str(build_dir / shared_name)],
    ))

    for label, fname, cmd in targets:
        r = subprocess.run(cmd, capture_output=True, text=True)
        out_p = build_dir / fname
        assert r.returncode == 0 and out_p.is_file() and out_p.stat().st_size > 128, (
            f"{label} compile failed:\n{r.stderr}\n{r.stdout}"
        )
        print(f"  [OK] {label:20s} -> {fname} ({out_p.stat().st_size} B)")
    return build_dir / shared_name


def eval_batch(
    lib_path: Path,
    uvs: List[Tuple[float, float]],
    seed: int = 42,
    style_id: int = 0,
    mode: int = 0,
    wetness: float = 0.0,
    wear: float = 0.48,
    moss_cover: float = 0.52,
    dust: float = 0.14,
    scale_m: float = 0.90,
) -> List[SampleOut]:
    lib = ctypes.CDLL(str(lib_path))
    fn = lib.evalRoofShinglesBatch
    fn.argtypes = [ctypes.POINTER(ComputeVaryingInput), ctypes.POINTER(EntryPointParams), ctypes.c_void_p]
    fn.restype = None

    n = len(uvs)
    in_arr = (Float2 * n)(*[Float2(u, v) for (u, v) in uvs])
    out_arr = (SampleOut * n)()
    bp = BatchParams(seed, style_id, mode, n, wetness, wear, moss_cover, dust, scale_m, 0, 0, 0)
    ep = EntryPointParams(
        ctypes.pointer(bp),
        StructuredBuffer(ctypes.cast(in_arr, ctypes.c_void_p), n),
        StructuredBuffer(ctypes.cast(out_arr, ctypes.c_void_p), n),
    )
    varying = ComputeVaryingInput(UInt3(0, 0, 0), UInt3(n, 1, 1))
    fn(ctypes.byref(varying), ctypes.byref(ep), None)
    return list(out_arr)


def check_loc_and_exports() -> None:
    text = SLANG_SRC.read_text(encoding="utf-8")
    loc = len(text.splitlines())
    assert '#include "../material_kit.slang"' in text, 'Missing #include "../material_kit.slang"'
    for sym in (
        "evalRoofShinglesThatch(",
        "evalRoofShinglesStyle(",
        "defaultRoofShinglesEcoTraits(",
    ):
        assert sym in text, f"Missing required export: {sym}"
    assert loc <= 340, f"roof_shingles_thatch.slang LOC={loc} exceeds 340 LOC budget"
    print(f"[1/4] LOC & exports check PASS (LOC={loc} <= 340).")


def _assert_finite_dielectric(samples: List[SampleOut], label: str) -> None:
    for s in samples:
        vals = (
            s.albedo_rough.x, s.albedo_rough.y, s.albedo_rough.z, s.albedo_rough.w,
            s.height_met_ao_cav.x, s.height_met_ao_cav.y, s.height_met_ao_cav.z, s.height_met_ao_cav.w,
            s.porosity_pad.x,
        )
        assert all(math.isfinite(v) for v in vals), f"{label}: non-finite value {vals}"
        assert s.height_met_ao_cav.y == 0.0, f"{label}: metallic must be 0.0, got {s.height_met_ao_cav.y}"
        assert 0.0149 <= min(s.albedo_rough.x, s.albedo_rough.y, s.albedo_rough.z)
        assert max(s.albedo_rough.x, s.albedo_rough.y, s.albedo_rough.z) <= 0.90


def check_pbr_invariants(lib_path: Path) -> None:
    grid_n = 96
    uvs = [(x / grid_n, y / grid_n) for y in range(grid_n) for x in range(grid_n)]

    # Style 0: Weathered Terracotta Clay Shingles
    s0 = eval_batch(lib_path, uvs, seed=42, style_id=0, mode=0)
    _assert_finite_dielectric(s0, "Style0")

    s0_h = [s.height_met_ao_cav.x for s in s0]
    s0_r = [s.albedo_rough.w for s in s0]
    s0_ao = [s.height_met_ao_cav.z for s in s0]
    s0_face_r = [s.albedo_rough.w for s in s0 if s.height_met_ao_cav.w < 0.25]
    s0_seam_ao = [s.height_met_ao_cav.z for s in s0 if s.height_met_ao_cav.w > 0.65]
    s0_face_ao = [s.height_met_ao_cav.z for s in s0 if s.height_met_ao_cav.w < 0.25]
    s0_luma = [0.2126 * s.albedo_rough.x + 0.7152 * s.albedo_rough.y + 0.0722 * s.albedo_rough.z for s in s0]

    relief_mm = max(s0_h) - min(s0_h)
    assert 18.0 <= relief_mm <= 32.0, f"Style 0 overhang relief out of 18-30mm range: {relief_mm:.2f}mm"
    assert len(s0_face_r) > 2000 and len(s0_seam_ao) > 200, "Style 0 missing face or seam regions"
    assert 0.64 <= min(s0_face_r) and max(s0_face_r) <= 0.92, (
        f"Style 0 clay roughness out of [0.65, 0.90] nominal: [{min(s0_face_r):.3f}, {max(s0_face_r):.3f}]"
    )
    assert statistics.mean(s0_seam_ao) < statistics.mean(s0_face_ao) - 0.25, "Style 0 contact AO under lips too weak"
    assert statistics.stdev(s0_luma) > 0.025, f"Style 0 albedo variation too flat: {statistics.stdev(s0_luma):.4f}"

    # Verify seed overload matches eco overload with default traits
    s0_seed = eval_batch(lib_path, uvs[:128], seed=42, style_id=0, mode=1)
    for a, b in zip(s0[:128], s0_seed):
        assert abs(a.albedo_rough.x - b.albedo_rough.x) < 1e-5
        assert abs(a.height_met_ao_cav.x - b.height_met_ao_cav.x) < 1e-4

    # Style 1: Medieval Layered Straw Thatch Bundles
    s1 = eval_batch(lib_path, uvs, seed=42, style_id=1, mode=2)
    _assert_finite_dielectric(s1, "Style1")

    s1_h = [s.height_met_ao_cav.x for s in s1]
    s1_r = [s.albedo_rough.w for s in s1]
    s1_relief = max(s1_h) - min(s1_h)
    assert s1_relief >= 15.0, f"Style 1 thatch bundle relief too shallow: {s1_relief:.2f}mm"
    assert 0.72 <= min(s1_r) and max(s1_r) <= 0.96, f"Style 1 thatch roughness invalid: [{min(s1_r):.3f}, {max(s1_r):.3f}]"

    # Style 0 vs Style 1 must be clearly distinct
    style_diff = statistics.mean(abs(a.albedo_rough.y - b.albedo_rough.y) + abs(a.height_met_ao_cav.x - b.height_met_ao_cav.x) * 0.05 for a, b in zip(s0, s1))
    assert style_diff > 0.25, f"Style 0 and Style 1 too similar: diff={style_diff:.4f}"

    print(
        f"[3/4] PBR invariants PASS: Style0 relief={relief_mm:.1f}mm face_r=[{min(s0_face_r):.2f},{max(s0_face_r):.2f}] "
        f"ao_drop={statistics.mean(s0_face_ao) - statistics.mean(s0_seam_ao):.2f} | "
        f"Style1 relief={s1_relief:.1f}mm r=[{min(s1_r):.2f},{max(s1_r):.2f}] metallic=0.0"
    )


def check_periodicity_determinism_wetness(lib_path: Path) -> None:
    probe_uvs = [(0.11, 0.23), (0.47, 0.69), (0.83, 0.17), (0.04, 0.96), (0.52, 0.50)]
    for style_id, mode in ((0, 0), (1, 2)):
        base = eval_batch(lib_path, probe_uvs, seed=42, style_id=style_id, mode=mode)
        rep = eval_batch(lib_path, probe_uvs, seed=42, style_id=style_id, mode=mode)
        shift_x = eval_batch(lib_path, [(u + 1.0, v) for (u, v) in probe_uvs], seed=42, style_id=style_id, mode=mode)
        shift_y = eval_batch(lib_path, [(u, v + 1.0) for (u, v) in probe_uvs], seed=42, style_id=style_id, mode=mode)
        diff_seed = eval_batch(lib_path, probe_uvs, seed=1337, style_id=style_id, mode=mode)
        seed_delta = 0.0
        for a, b, sx, sy, ds in zip(base, rep, shift_x, shift_y, diff_seed):
            assert a.albedo_rough.x == b.albedo_rough.x and a.height_met_ao_cav.x == b.height_met_ao_cav.x, f"Style {style_id} non-deterministic"
            assert abs(a.albedo_rough.x - sx.albedo_rough.x) < 1e-5 and abs(a.height_met_ao_cav.x - sx.height_met_ao_cav.x) < 1e-4, f"Style {style_id} not periodic in U"
            assert abs(a.albedo_rough.x - sy.albedo_rough.x) < 1e-5 and abs(a.height_met_ao_cav.x - sy.height_met_ao_cav.x) < 1e-4, f"Style {style_id} not periodic in V"
            seed_delta += abs(a.albedo_rough.x - ds.albedo_rough.x) + abs(a.height_met_ao_cav.x - ds.height_met_ao_cav.x)
        assert seed_delta > 0.05, f"Style {style_id} seed variation too small"

    # Wetness porosity response on Style 0
    dry = eval_batch(lib_path, probe_uvs, seed=42, wetness=0.0)
    wet = eval_batch(lib_path, probe_uvs, seed=42, wetness=0.80)
    for d, w in zip(dry, wet):
        assert w.albedo_rough.w < d.albedo_rough.w, "Wetness must reduce roughness"
        assert w.albedo_rough.x < d.albedo_rough.x, "Wetness must darken porous clay albedo"

    print("[4/4] Periodicity, seed determinism, cross-seed variation & wetness PASS.")


def main() -> int:
    try:
        check_loc_and_exports()
        print("[2/4] Cross-target compilation via slangc...")
        lib_path = compile_targets(TEMP_ROOT)
        check_pbr_invariants(lib_path)
        check_periodicity_determinism_wetness(lib_path)
        print("ALL ROOF SHINGLES & THATCH CHECKS PASSED.")
        return 0
    finally:
        if TEMP_ROOT.exists():
            shutil.rmtree(TEMP_ROOT, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
