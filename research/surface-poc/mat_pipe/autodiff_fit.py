#!/usr/bin/env python3
"""Reusable Slang [Differentiable]/bwd_diff .mat.pipe Parameter Fitter (MIT).

Optimizes .mat.pipe parameters (tint, rough_bias, wetness, optics, scale,
physical_tile_cm) for ANY of the 31 Bob archetypes against a real DSLR photo
using native Slang reverse-mode autodiff (bwd_diff) on CPU sharedlib + Adam,
with SPSA/grid fallback for non-differentiable scale. Zero external Python deps.
"""
from __future__ import annotations

import argparse, ctypes, hashlib, importlib.util, json, math, platform, shutil, subprocess, sys, tempfile, time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
SURFACE_POC_DIR = SCRIPT_DIR.parent
REPO_ROOT = SURFACE_POC_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import mat_pipe  # noqa: E402

SLANG_TIMEOUT_S = 30
CACHE_ROOT = Path(tempfile.gettempdir()) / "bob-autodiff-cache"

_SLANG_AUTODIFF_CORE = r"""
struct BaseTexel { float4 alb_rough; float4 h_ao_cav_grad; };
struct FitParams { float tint_r, tint_g, tint_b, rough_bias; float wetness, horizon_ao, anisotropy, aniso_prior; };
struct TargetStats { float4 mean_lab_luma; float4 std_lab_grad; float4 mean_rgb_dr; float4 std_rgb_aniso; };
struct PixelGrad { float4 d_tint_rough; float4 d_wet_ao_aniso_loss; };
struct SampleArgs { uint grid_n, seed; float scale, tile_m; };
struct AdArgs {
    uint grid_n, _p0, _p1, _p2;
    FitParams fp; TargetStats tgt;
    float4 cur_mean_rgb, cur_mean_lab, cur_std_lab;
};

[Differentiable]
float3 linear_to_lab(float3 rgb) {
    float X = (0.4124564f * rgb.x + 0.3575761f * rgb.y + 0.1804375f * rgb.z) / 0.95047f;
    float Y = (0.2126729f * rgb.x + 0.7151522f * rgb.y + 0.0721750f * rgb.z);
    float Z = (0.0193339f * rgb.x + 0.1191920f * rgb.y + 0.9503041f * rgb.z) / 1.08883f;
    float fx = pow(max(X, 1e-4f), 1.0f / 3.0f), fy = pow(max(Y, 1e-4f), 1.0f / 3.0f), fz = pow(max(Z, 1e-4f), 1.0f / 3.0f);
    return float3(1.16f * fy - 0.16f, 5.0f * (fx - fy), 2.0f * (fy - fz));
}

[Differentiable]
float3 eval_tinted_srgb(
    no_diff float3 base_alb, no_diff float base_rough, no_diff float base_cav, no_diff float grad_mag,
    float tint_r, float tint_g, float tint_b, float rough_bias, float wetness, float horizon_ao, float anisotropy)
{
    float luma = max(0.2126f * tint_r + 0.7152f * tint_g + 0.0722f * tint_b, 0.06f);
    float tl = 0.28f + 0.92f * luma;
    float3 gain = clamp(float3(tint_r, tint_g, tint_b) / luma * tl, float3(0.18f), float3(1.85f));
    float3 alb = clamp(base_alb * gain, float3(0.02f), float3(0.95f)) * (1.0f - 0.42f * clamp(wetness, 0.0f, 1.0f));
    float rough = clamp(base_rough + rough_bias - 0.28f * clamp(wetness, 0.0f, 1.0f), 0.06f, 0.98f);
    float ao_term = clamp(1.0f - base_cav * 0.35f * clamp(horizon_ao, 0.2f, 1.5f), 0.35f, 1.0f);
    float spec_lift = (1.0f - rough) * (0.040f + 0.030f * clamp(anisotropy, 0.0f, 0.95f)) / (1.0f + grad_mag * 0.25f);
    float3 lit = clamp(alb * (0.92f * ao_term + 0.08f) + float3(spec_lift), float3(0.005f), float3(0.98f));
    return float3(pow(lit.x, 1.0f / 2.2f), pow(lit.y, 1.0f / 2.2f), pow(lit.z, 1.0f / 2.2f));
}

[Differentiable]
float pixel_loss(
    no_diff float3 base_alb, no_diff float base_rough, no_diff float base_cav, no_diff float grad_mag,
    no_diff float4 tgt_mean_lab_luma, no_diff float4 tgt_std_lab_grad, no_diff float4 tgt_mean_rgb_dr,
    no_diff float4 cur_mean_rgb, no_diff float4 cur_mean_lab, no_diff float4 cur_std_lab, no_diff float aniso_prior,
    float tint_r, float tint_g, float tint_b, float rough_bias, float wetness, float horizon_ao, float anisotropy)
{
    float3 srgb = eval_tinted_srgb(base_alb, base_rough, base_cav, grad_mag, tint_r, tint_g, tint_b, rough_bias, wetness, horizon_ao, anisotropy);
    float3 lab = linear_to_lab(float3(pow(srgb.x, 2.2f), pow(srgb.y, 2.2f), pow(srgb.z, 2.2f)));
    float3 d_rgb = (srgb - cur_mean_rgb.xyz) + (cur_mean_rgb.xyz - tgt_mean_rgb_dr.xyz);
    float3 d_lab = (lab - cur_mean_lab.xyz) + (cur_mean_lab.xyz - tgt_mean_lab_luma.xyz);
    float3 dev = lab - cur_mean_lab.xyz;
    float3 cur_var = cur_std_lab.xyz * cur_std_lab.xyz, tgt_var = tgt_std_lab_grad.xyz * tgt_std_lab_grad.xyz;
    float3 d_var = (dev * dev - cur_var) + (cur_var - tgt_var);
    float eff_r = clamp(base_rough + rough_bias - 0.28f * clamp(wetness, 0.0f, 1.0f), 0.06f, 0.98f);
    float target_r = clamp(0.84f - tgt_std_lab_grad.w * 0.45f, 0.45f, 0.88f);
    float l_rgb = dot(d_rgb, d_rgb) * 1.4f;
    float l_lab = d_lab.x * d_lab.x * 2.5f + (d_lab.y * d_lab.y + d_lab.z * d_lab.z) * 4.2f;
    float l_con = d_var.x * d_var.x * 10.0f + (d_var.y * d_var.y + d_var.z * d_var.z) * 5.0f;
    float l_rgh = (eff_r - target_r) * (eff_r - target_r) * 0.85f;
    float l_reg = wetness * wetness * 0.55f + (horizon_ao - 0.90f) * (horizon_ao - 0.90f) * 0.05f + (anisotropy - aniso_prior) * (anisotropy - aniso_prior) * 0.12f;
    return l_rgb + l_lab + l_con + l_rgh + l_reg;
}

[shader("compute")] [numthreads(1, 1, 1)]
void cs_autodiff_eval(uint3 tid : SV_DispatchThreadID, uniform AdArgs a, StructuredBuffer<BaseTexel> baseBuf, RWStructuredBuffer<PixelGrad> outGrads) {
    uint idx = tid.x;
    if (idx >= a.grid_n * a.grid_n) return;
    BaseTexel bt = baseBuf[idx];
    DifferentialPair<float> d_tr = diffPair(a.fp.tint_r), d_tg = diffPair(a.fp.tint_g), d_tb = diffPair(a.fp.tint_b);
    DifferentialPair<float> d_rb = diffPair(a.fp.rough_bias), d_wt = diffPair(a.fp.wetness), d_ao = diffPair(a.fp.horizon_ao), d_an = diffPair(a.fp.anisotropy);
    float loss = pixel_loss(bt.alb_rough.xyz, bt.alb_rough.w, bt.h_ao_cav_grad.z, bt.h_ao_cav_grad.w,
        a.tgt.mean_lab_luma, a.tgt.std_lab_grad, a.tgt.mean_rgb_dr, a.cur_mean_rgb, a.cur_mean_lab, a.cur_std_lab, a.fp.aniso_prior,
        a.fp.tint_r, a.fp.tint_g, a.fp.tint_b, a.fp.rough_bias, a.fp.wetness, a.fp.horizon_ao, a.fp.anisotropy);
    bwd_diff(pixel_loss)(bt.alb_rough.xyz, bt.alb_rough.w, bt.h_ao_cav_grad.z, bt.h_ao_cav_grad.w,
        a.tgt.mean_lab_luma, a.tgt.std_lab_grad, a.tgt.mean_rgb_dr, a.cur_mean_rgb, a.cur_mean_lab, a.cur_std_lab, a.fp.aniso_prior,
        d_tr, d_tg, d_tb, d_rb, d_wt, d_ao, d_an, 1.0f);
    PixelGrad pg;
    pg.d_tint_rough = float4(d_tr.d, d_tg.d, d_tb.d, d_rb.d);
    pg.d_wet_ao_aniso_loss = float4(d_wt.d, d_ao.d, d_an.d, loss);
    outGrads[idx] = pg;
}
"""


class _UInt3(ctypes.Structure): _fields_ = [("x", ctypes.c_uint32), ("y", ctypes.c_uint32), ("z", ctypes.c_uint32)]
class _ComputeVaryingInput(ctypes.Structure): _fields_ = [("startGroupID", _UInt3), ("endGroupID", _UInt3)]
class _Float4(ctypes.Structure): _fields_ = [("x", ctypes.c_float), ("y", ctypes.c_float), ("z", ctypes.c_float), ("w", ctypes.c_float)]
class _StructuredBuffer(ctypes.Structure): _fields_ = [("data", ctypes.c_void_p), ("count", ctypes.c_size_t)]
class _BaseTexel(ctypes.Structure): _fields_ = [("alb_rough", _Float4), ("h_ao_cav_grad", _Float4)]
class _FitParams(ctypes.Structure): _fields_ = [("tint_r", ctypes.c_float), ("tint_g", ctypes.c_float), ("tint_b", ctypes.c_float), ("rough_bias", ctypes.c_float), ("wetness", ctypes.c_float), ("horizon_ao", ctypes.c_float), ("anisotropy", ctypes.c_float), ("aniso_prior", ctypes.c_float)]
class _TargetStats(ctypes.Structure): _fields_ = [("mean_lab_luma", _Float4), ("std_lab_grad", _Float4), ("mean_rgb_dr", _Float4), ("std_rgb_aniso", _Float4)]
class _PixelGrad(ctypes.Structure): _fields_ = [("d_tint_rough", _Float4), ("d_wet_ao_aniso_loss", _Float4)]
class _SampleArgs(ctypes.Structure): _fields_ = [("grid_n", ctypes.c_uint32), ("seed", ctypes.c_uint32), ("scale", ctypes.c_float), ("tile_m", ctypes.c_float)]
class _AdArgs(ctypes.Structure): _fields_ = [("grid_n", ctypes.c_uint32), ("_p0", ctypes.c_uint32), ("_p1", ctypes.c_uint32), ("_p2", ctypes.c_uint32), ("fp", _FitParams), ("tgt", _TargetStats), ("cur_mean_rgb", _Float4), ("cur_mean_lab", _Float4), ("cur_std_lab", _Float4)]
class _SampleEP(ctypes.Structure): _fields_ = [("a", _SampleArgs), ("outBase", _StructuredBuffer)]
class _AdEP(ctypes.Structure): _fields_ = [("a", _AdArgs), ("baseBuf", _StructuredBuffer), ("outGrads", _StructuredBuffer)]


@dataclass
class FitResult:
    archetype: str; name: str; tint_hex: str; scale: float; rough_bias: float
    wetness: float; horizon_ao_strength: float; anisotropy: float; physical_tile_cm: float
    seed: int; initial_loss: float; final_loss: float; grad_norm_step0: float
    steps: int; wall_time_s: float; mat_pipe_text: str


def _find_slangc() -> str:
    found = shutil.which("slangc") or str(Path.home() / ".local" / "bin" / "slangc")
    if not Path(found).is_file():
        raise RuntimeError(f"slangc not found: {found}")
    return found


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _rgb01_to_hex(r: float, g: float, b: float) -> str:
    return f"#{int(round(_clamp(r, 0.0, 1.0) * 255)):02x}{int(round(_clamp(g, 0.0, 1.0) * 255)):02x}{int(round(_clamp(b, 0.0, 1.0) * 255)):02x}"


def _rgb_to_lab_py(r: float, g: float, b: float) -> tuple[float, float, float]:
    X = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    Y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    Z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883
    fx, fy, fz = max(X, 1e-4) ** (1.0 / 3.0), max(Y, 1e-4) ** (1.0 / 3.0), max(Z, 1e-4) ** (1.0 / 3.0)
    return 1.16 * fy - 0.16, 5.0 * (fx - fy), 2.0 * (fy - fz)


def compute_image_stats(image_path: Path, size: int = 64) -> dict[str, Any]:
    """Compute multi-scale RGB, Lab, Sobel gradient & anisotropy stats from reference photo."""
    mod_path = REPO_ROOT / "tools" / "shader_agent" / "analyze_ref.py"
    spec = importlib.util.spec_from_file_location("bob_analyze_ref_ad", mod_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    w, h, rgb = mod._load_image_rgb_resized(image_path, size)
    n = w * h
    srgbs, labs, lums = [], [], []
    luma_grid = [[0.0] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            i = (y * w + x) * 3
            sr, sg, sb = rgb[i] / 255.0, rgb[i + 1] / 255.0, rgb[i + 2] / 255.0
            srgbs.append((sr, sg, sb))
            labs.append(_rgb_to_lab_py(sr ** 2.2, sg ** 2.2, sb ** 2.2))
            lum = 0.2126 * sr + 0.7152 * sg + 0.0722 * sb
            luma_grid[y][x] = lum; lums.append(lum)
    m_rgb = tuple(sum(p[c] for p in srgbs) / n for c in range(3))
    m_lab = tuple(sum(p[c] for p in labs) / n for c in range(3))
    s_rgb = tuple(math.sqrt(sum((p[c] - m_rgb[c]) ** 2 for p in srgbs) / n) for c in range(3))
    s_lab = tuple(math.sqrt(sum((p[c] - m_lab[c]) ** 2 for p in labs) / n) for c in range(3))
    gx_acc = gy_acc = g_mag = 0.0
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            gx = (-luma_grid[y - 1][x - 1] + luma_grid[y - 1][x + 1] - 2.0 * luma_grid[y][x - 1] + 2.0 * luma_grid[y][x + 1] - luma_grid[y + 1][x - 1] + luma_grid[y + 1][x + 1]) * 0.25
            gy = (-luma_grid[y - 1][x - 1] - 2.0 * luma_grid[y - 1][x] - luma_grid[y - 1][x + 1] + luma_grid[y + 1][x - 1] + 2.0 * luma_grid[y + 1][x] + luma_grid[y + 1][x + 1]) * 0.25
            gx_acc += gx * gx; gy_acc += gy * gy; g_mag += math.sqrt(gx * gx + gy * gy)
    lums.sort()
    return {
        "mean_rgb": m_rgb, "std_rgb": s_rgb, "mean_lab": m_lab, "std_lab": s_lab,
        "mean_luma": sum(lums) / n, "grad_mean": g_mag / max((w - 2) * (h - 2), 1),
        "anisotropy": abs(gx_acc - gy_acc) / max(gx_acc + gy_acc, 1e-8),
        "dynamic_range": lums[int(0.95 * (n - 1))] - lums[int(0.05 * (n - 1))],
    }


def _emit_archetype_autodiff_slang(archetype: str) -> str:
    meta = mat_pipe.ARCHETYPES[archetype]
    k = meta["kind"]
    inc = f'#include "{meta["slang"]}"' if k == "kit" else ("import mp_ff_bridge;" if k == "ff_bridge" else f"import materials.{archetype};")
    lines = [
        f"// Auto-generated Slang bwd_diff fitter for {archetype} (MIT)",
        "#define MAT_PIPE_NO_STANDALONE_ENTRY", '#include "material_kit.slang"', inc, _SLANG_AUTODIFF_CORE,
        '[shader("compute")] [numthreads(1, 1, 1)]',
        "void cs_sample_base(uint3 tid : SV_DispatchThreadID, uniform SampleArgs a, RWStructuredBuffer<BaseTexel> outBase) {",
        "    uint idx = tid.x; if (idx >= a.grid_n * a.grid_n) return;",
        "    float2 uv01 = (float2(float(idx % a.grid_n), float(idx / a.grid_n)) + 0.5f) / float(a.grid_n);",
        "    float2 uv_b = frac(uv01 * a.scale); MaterialEcoTraits eco = { 0.0f, 0.25f, 0.0f, 0.15f, a.tile_m, a.seed };",
    ] + mat_pipe._emit_sample_block("m", archetype, "uv_b", "a.seed") + [
        "    float du = 1.0f / float(a.grid_n);",
        "    float2 uv_px = frac((uv01 + float2(du, 0.0f)) * a.scale), uv_py = frac((uv01 + float2(0.0f, du)) * a.scale);",
    ] + mat_pipe._emit_sample_block("mx", archetype, "uv_px", "a.seed") + mat_pipe._emit_sample_block("my", archetype, "uv_py", "a.seed") + [
        "    float step_m = max(du * a.tile_m, 1e-4f);",
        "    float gx_h = ((mx.height_mm - m.height_mm) * 0.001f) / step_m, gy_h = ((my.height_mm - m.height_mm) * 0.001f) / step_m;",
        "    BaseTexel bt = { float4(m.albedo, m.roughness), float4(m.height_mm, m.ao, m.cavity, sqrt(gx_h * gx_h + gy_h * gy_h)) };",
        "    outBase[idx] = bt;", "}",
    ]
    return "\n".join(lines) + "\n"


def compile_autodiff_libs(archetype: str, cache_dir: Path | None = None) -> tuple[Path, Path]:
    """Compile sample & bwd_diff Slang shaders to CPU sharedlibs (timeout=30s)."""
    cdir = cache_dir or CACHE_ROOT
    cdir.mkdir(parents=True, exist_ok=True)
    src = _emit_archetype_autodiff_slang(archetype)
    digest = hashlib.sha256((src + mat_pipe.resolve_archetype_slang(archetype).read_text(encoding="utf-8")).encode()).hexdigest()[:12]
    slang_path = cdir / f"ad_{archetype}_{digest}.slang"
    ext = ".dll" if platform.system() == "Windows" else ".dylib"
    sample_lib, ad_lib = cdir / f"ad_{archetype}_{digest}_sample{ext}", cdir / f"ad_{archetype}_{digest}_ad{ext}"
    if sample_lib.is_file() and ad_lib.is_file():
        return sample_lib, ad_lib
    slang_path.write_text(src, encoding="utf-8")
    if archetype == "forest_floor_leaf_litter":
        (cdir / "mp_ff_bridge.slang").write_text(mat_pipe.FF_BRIDGE_SLANG, encoding="utf-8")
    slangc = _find_slangc()
    for entry, out_lib in (("cs_sample_base", sample_lib), ("cs_autodiff_eval", ad_lib)):
        cmd = [slangc, str(slang_path), "-I", str(SURFACE_POC_DIR), "-I", str(cdir), "-target", "shader-sharedlib", "-entry", entry, "-stage", "compute", "-o", str(out_lib)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=SLANG_TIMEOUT_S)
        if r.returncode != 0:
            raise RuntimeError(f"slangc {entry} failed for {archetype}:\n{r.stderr}\n{r.stdout}")
    return sample_lib, ad_lib


def _compute_cur_stats(base_arr: Any, total: int, p: list[float]) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    tr, tg, tb, rb, wt, ao, an = p
    luma = max(0.2126 * tr + 0.7152 * tg + 0.0722 * tb, 0.06)
    tl = 0.28 + 0.92 * luma
    gr, gg, gb = _clamp((tr / luma) * tl, 0.18, 1.85), _clamp((tg / luma) * tl, 0.18, 1.85), _clamp((tb / luma) * tl, 0.18, 1.85)
    wet_dark = 1.0 - 0.42 * _clamp(wt, 0.0, 1.0)
    srgbs, labs = [], []
    for i in range(total):
        bt = base_arr[i]
        ar, ag, ab = _clamp(bt.alb_rough.x * gr, 0.02, 0.95) * wet_dark, _clamp(bt.alb_rough.y * gg, 0.02, 0.95) * wet_dark, _clamp(bt.alb_rough.z * gb, 0.02, 0.95) * wet_dark
        rough = _clamp(bt.alb_rough.w + rb - 0.28 * _clamp(wt, 0.0, 1.0), 0.06, 0.98)
        ao_t = _clamp(1.0 - bt.h_ao_cav_grad.z * 0.35 * _clamp(ao, 0.2, 1.5), 0.35, 1.0)
        sl = (1.0 - rough) * (0.040 + 0.030 * _clamp(an, 0.0, 0.95)) / (1.0 + bt.h_ao_cav_grad.w * 0.25)
        lr, lg, lb = _clamp(ar * (0.92 * ao_t + 0.08) + sl, 0.005, 0.98), _clamp(ag * (0.92 * ao_t + 0.08) + sl, 0.005, 0.98), _clamp(ab * (0.92 * ao_t + 0.08) + sl, 0.005, 0.98)
        srgbs.append((lr ** (1.0 / 2.2), lg ** (1.0 / 2.2), lb ** (1.0 / 2.2)))
        labs.append(_rgb_to_lab_py(lr, lg, lb))
    m_rgb = tuple(sum(x[c] for x in srgbs) / total for c in range(3))
    m_lab = tuple(sum(x[c] for x in labs) / total for c in range(3))
    s_lab = tuple(math.sqrt(sum((x[c] - m_lab[c]) ** 2 for x in labs) / total) for c in range(3))
    return m_rgb, m_lab, s_lab  # type: ignore[return-value]


def format_mat_pipe(res: dict[str, Any], template_recipe: mat_pipe.MatPipeRecipe | None = None) -> str:
    """Format fitted parameters into a valid, human-readable .mat.pipe (< 1 KB)."""
    arch = res["archetype"]
    opt_def, phys_def = mat_pipe.ARCHETYPE_OPTICAL_DEFAULTS[arch].to_dict(), mat_pipe.ARCHETYPE_PHYSICAL_DEFAULTS[arch].to_dict()
    w = template_recipe.weather if template_recipe else {"wetness": res["wetness"], "puddle": 0.0, "porosity": 0.25}
    d = template_recipe.deform if template_recipe else {"regime": "rigid", "yield_stress_kpa": 12000.0, "stiffness_kpa": 95000.0, "plasticity": 0.0, "max_indent_mm": 0.0, "rim_volume_ratio": 0.0, "recovery_rate": 0.0, "compact_darken": 1.0}
    pt = template_recipe.particles if template_recipe else {"loose_grain": 0.02, "kind": "house_dust", "wind_drift": 0.05}
    cl = template_recipe.cloth if template_recipe else {"bend_stiffness": 0.0, "stretch": 0.0, "density_gsm": 0.0, "air_drag": 0.0, "fuzz_sheen": 0.0}
    ec = template_recipe.eco if template_recipe else {"fertility": 0.0, "crevice_growth": 0.0, "root_tint": 0.0, "moisture_bias": 0.05}
    ac = template_recipe.acoustic if template_recipe else {"surface": phys_def["acoustic"], "wear_rate": 0.08}
    text = "\n".join([
        f'material("{res["name"]}")',
        f'  |> base("{arch}", tint={res["tint_hex"]}, scale={res["scale"]:.3f}, rough_bias={res["rough_bias"]:.3f}, seed={res["seed"]})',
        f'  |> weather(wetness={res["wetness"]:.3f}, puddle={w["puddle"]:.3f}, porosity={w["porosity"]:.3f})',
        f'  |> optics(anisotropy={res["anisotropy"]:.3f}, anisotropy_rotation_deg={opt_def["anisotropy_rotation_deg"]:.1f}, horizon_ao_strength={res["horizon_ao_strength"]:.3f})',
        f'  |> physical_tile_cm({res["physical_tile_cm"]:.1f})',
        f'  |> deform(regime="{d["regime"]}", yield_stress_kpa={d["yield_stress_kpa"]:.1f}, stiffness_kpa={d["stiffness_kpa"]:.1f}, plasticity={d["plasticity"]:.2f}, max_indent_mm={d["max_indent_mm"]:.1f}, rim_volume_ratio={d["rim_volume_ratio"]:.2f}, recovery_rate={d["recovery_rate"]:.2f}, compact_darken={d["compact_darken"]:.2f})',
        f'  |> particles(loose_grain={pt["loose_grain"]:.2f}, kind="{pt["kind"]}", wind_drift={pt["wind_drift"]:.2f})',
        f'  |> cloth(bend_stiffness={cl["bend_stiffness"]:.2f}, stretch={cl["stretch"]:.2f}, density_gsm={cl["density_gsm"]:.1f}, air_drag={cl["air_drag"]:.2f}, fuzz_sheen={cl["fuzz_sheen"]:.2f})',
        f'  |> eco(fertility={ec["fertility"]:.2f}, crevice_growth={ec["crevice_growth"]:.2f}, root_tint={ec["root_tint"]:.2f}, moisture_bias={ec["moisture_bias"]:.2f})',
        f'  |> acoustic(surface="{ac["surface"]}", wear_rate={ac["wear_rate"]:.2f})',
    ]) + "\n"
    mat_pipe.validate_recipe(mat_pipe.parse_mat_pipe(text))
    if len(text.encode("utf-8")) >= 1024:
        raise ValueError(f"Generated .mat.pipe exceeds 1 KB ({len(text.encode('utf-8'))} B)")
    return text


def fit_material_autodiff(
    archetype: str, ref_image: Path, name: str | None = None, seed: int = 101,
    grid_n: int = 48, steps: int = 45, lr: float = 0.045,
    template_path: Path | None = None, cache_dir: Path | None = None,
) -> FitResult:
    """Fit .mat.pipe parameters to ref_image using Slang bwd_diff + Adam + SPSA scale."""
    t0 = time.perf_counter()
    if archetype not in mat_pipe.ARCHETYPES:
        raise ValueError(f"Unknown archetype: {archetype!r}")
    tpl = mat_pipe.parse_mat_pipe(template_path.read_text(encoding="utf-8")) if template_path else None
    mat_name = name or (tpl.name if tpl else f"{archetype}_fitted")
    stats = compute_image_stats(ref_image, size=grid_n)
    sample_lib_p, ad_lib_p = compile_autodiff_libs(archetype, cache_dir=cache_dir)
    s_fn, a_fn = ctypes.CDLL(str(sample_lib_p)).cs_sample_base, ctypes.CDLL(str(ad_lib_p)).cs_autodiff_eval
    s_fn.argtypes = [ctypes.POINTER(_ComputeVaryingInput), ctypes.POINTER(_SampleEP), ctypes.c_void_p]
    a_fn.argtypes = [ctypes.POINTER(_ComputeVaryingInput), ctypes.POINTER(_AdEP), ctypes.c_void_p]
    total = grid_n * grid_n
    varying = _ComputeVaryingInput(_UInt3(0, 0, 0), _UInt3(total, 1, 1))
    base_arr, grad_arr = (_BaseTexel * total)(), (_PixelGrad * total)()
    opt_def = mat_pipe.ARCHETYPE_OPTICAL_DEFAULTS[archetype].to_dict()
    tile_cm, aniso_prior = float(opt_def["physical_tile_cm"]), float(opt_def["anisotropy"])
    tgt = _TargetStats(_Float4(*stats["mean_lab"], stats["mean_luma"]), _Float4(*stats["std_lab"], stats["grad_mean"]), _Float4(*stats["mean_rgb"], stats["dynamic_range"]), _Float4(*stats["std_rgb"], stats["anisotropy"]))

    def sample_base(scale_val: float) -> None:
        ep = _SampleEP(_SampleArgs(grid_n, seed, scale_val, tile_cm * 0.01), _StructuredBuffer(ctypes.cast(base_arr, ctypes.c_void_p), total))
        s_fn(ctypes.byref(varying), ctypes.byref(ep), None)

    def eval_loss_and_grad(p: list[float]) -> tuple[float, list[float]]:
        m_rgb, m_lab, s_lab = _compute_cur_stats(base_arr, total, p)
        ep = _AdEP(_AdArgs(grid_n, 0, 0, 0, _FitParams(p[0], p[1], p[2], p[3], p[4], p[5], p[6], aniso_prior), tgt, _Float4(*m_rgb, 0.0), _Float4(*m_lab, 0.0), _Float4(*s_lab, 0.0)), _StructuredBuffer(ctypes.cast(base_arr, ctypes.c_void_p), total), _StructuredBuffer(ctypes.cast(grad_arr, ctypes.c_void_p), total))
        a_fn(ctypes.byref(varying), ctypes.byref(ep), None)
        g, loss_sum = [0.0] * 7, 0.0
        for i in range(total):
            pg = grad_arr[i]
            g[0] += pg.d_tint_rough.x; g[1] += pg.d_tint_rough.y; g[2] += pg.d_tint_rough.z; g[3] += pg.d_tint_rough.w
            g[4] += pg.d_wet_ao_aniso_loss.x; g[5] += pg.d_wet_ao_aniso_loss.y; g[6] += pg.d_wet_ao_aniso_loss.z; loss_sum += pg.d_wet_ao_aniso_loss.w
        inv_n = 1.0 / float(total)
        return loss_sum * inv_n, [x * inv_n for x in g]

    best_scale, best_sc_err = 1.0, 1e9
    scale_cands = (1.0,) if mat_pipe.ARCHETYPES[archetype]["kind"] == "mod" else (1.0, 2.0)
    for cand_scale in scale_cands:
        sample_base(cand_scale)
        mean_g = sum(base_arr[i].h_ao_cav_grad.w for i in range(total)) / total
        err = abs(math.log(max(mean_g, 1e-4)) - math.log(max(stats["grad_mean"] * 6.0, 1e-4))) + 0.35 * (cand_scale - 1.0)
        if err < best_sc_err:
            best_sc_err, best_scale = err, cand_scale
    sample_base(best_scale)

    bounds = [(0.18, 1.0), (0.15, 1.0), (0.12, 1.0), (-0.30, 0.25), (0.0, 0.35), (0.45, 1.35), (0.0, 0.85)]
    p = [0.78, 0.62, 0.44, 0.0, 0.0, float(opt_def["horizon_ao_strength"]), aniso_prior]
    m_v, v_v, init_loss, grad_norm0, best_p, best_loss = [0.0] * 7, [0.0] * 7, 0.0, 0.0, list(p), 1e9
    for step in range(1, steps + 1):
        loss, g = eval_loss_and_grad(p)
        if step == 1:
            init_loss, grad_norm0 = loss, math.sqrt(sum(x * x for x in g))
        if loss < best_loss:
            best_loss, best_p = loss, list(p)
        for j in range(7):
            m_v[j] = 0.9 * m_v[j] + 0.1 * g[j]; v_v[j] = 0.999 * v_v[j] + 0.001 * g[j] * g[j]
            p[j] = _clamp(p[j] - lr * (m_v[j] / (1.0 - 0.9 ** step)) / (math.sqrt(v_v[j] / (1.0 - 0.999 ** step)) + 1e-8), bounds[j][0], bounds[j][1])

    final_loss, _ = eval_loss_and_grad(best_p)
    fitted_tile_cm = round(_clamp(tile_cm / max(best_scale, 0.5), 10.0, 250.0), 1)
    res_dict = {
        "archetype": archetype, "name": mat_name, "tint_hex": _rgb01_to_hex(best_p[0], best_p[1], best_p[2]),
        "scale": round(best_scale, 3), "rough_bias": round(best_p[3], 3), "wetness": round(best_p[4], 3),
        "horizon_ao_strength": round(best_p[5], 3), "anisotropy": round(best_p[6], 3), "physical_tile_cm": fitted_tile_cm, "seed": seed,
    }
    return FitResult(
        archetype=archetype, name=mat_name, tint_hex=res_dict["tint_hex"], scale=res_dict["scale"],
        rough_bias=res_dict["rough_bias"], wetness=res_dict["wetness"], horizon_ao_strength=res_dict["horizon_ao_strength"],
        anisotropy=res_dict["anisotropy"], physical_tile_cm=fitted_tile_cm, seed=seed,
        initial_loss=round(init_loss, 6), final_loss=round(final_loss, 6), grad_norm_step0=round(grad_norm0, 6),
        steps=steps, wall_time_s=round(time.perf_counter() - t0, 3), mat_pipe_text=format_mat_pipe(res_dict, template_recipe=tpl),
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Slang bwd_diff .mat.pipe Parameter Fitter (MIT)")
    ap.add_argument("--archetype", required=True); ap.add_argument("--ref", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None); ap.add_argument("--template", type=Path, default=None)
    ap.add_argument("--name", type=str, default=None); ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--grid", type=int, default=48); ap.add_argument("--steps", type=int, default=45); ap.add_argument("--lr", type=float, default=0.045)
    args = ap.parse_args(argv)
    res = fit_material_autodiff(args.archetype, args.ref, args.name, args.seed, args.grid, args.steps, args.lr, args.template)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True); args.out.write_text(res.mat_pipe_text, encoding="utf-8")
    print(json.dumps({k: v for k, v in res.__dict__.items() if k != "mat_pipe_text"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
