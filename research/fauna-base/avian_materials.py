"""Gate-2 v2 official .mat.pipe Metal GPU cooker + glTF 2.0 KHR anti-plastic optics (rooster & hen)."""
from __future__ import annotations

import concurrent.futures
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from mat_cook_atlas import write_png_rgba8

REPO_ROOT = Path(__file__).resolve().parents[2]
MAT_COOK_PY = REPO_ROOT / "research" / "surface-poc" / "mat_pipe" / "mat_cook.py"

# Format: mat_name -> (archetype, tint_hex, scale, rough_bias, wetness, seed, physical_str, optics_str)
ROOSTER_ZONE_SPECS: dict[str, tuple[str, str, float, float, float, int, str, str]] = {
    "crista_barbela": (
        "organic_skin_pores", "#b81e24", 1.35, -0.05, 0.14, 406,
        'friction=0.60, density_kg_m3=1060.0, elasticity=0.54, flammability=0.05, acoustic="skin", bend_stiffness=0.26, stretch_resistance=0.58',
        'anisotropy=0.0, sheen_color=#c84844, sheen_roughness=0.55, clearcoat=0.24, clearcoat_roughness=0.34, horizon_ao_strength=1.15, physical_tile_cm=4',
    ),
    "bico_corneo": (
        "avian_beak_horn", "#c8a86a", 1.10, -0.06, 0.05, 408,
        'friction=0.38, density_kg_m3=1340.0, elasticity=0.22, flammability=0.10, acoustic="horn"',
        'anisotropy=0.20, clearcoat=0.30, clearcoat_roughness=0.26, horizon_ao_strength=1.05, physical_tile_cm=6',
    ),
    "pescoco_hackles": (
        "avian_hackle_saddle", "#c85e1a", 2.00, -0.04, 0.04, 401,
        'friction=0.28, density_kg_m3=58.0, elasticity=0.64, flammability=0.48, acoustic="feather", bend_stiffness=0.18, stretch_resistance=0.68',
        'anisotropy=0.84, anisotropy_rotation_deg=90, sheen_color=#d99a5b, sheen_roughness=0.44, horizon_ao_strength=1.28, physical_tile_cm=8',
    ),
    "corpo_peito": (
        "feather_layered", "#28201c", 2.80, 0.02, 0.04, 409,
        'friction=0.34, density_kg_m3=66.0, elasticity=0.58, flammability=0.48, acoustic="feather", bend_stiffness=0.24, stretch_resistance=0.70',
        'anisotropy=0.74, anisotropy_rotation_deg=90, sheen_color=#48403c, sheen_roughness=0.52, horizon_ao_strength=1.25, physical_tile_cm=10',
    ),
    "asa_voo": (
        "feather_layered", "#5c2616", 1.80, -0.02, 0.04, 410,
        'friction=0.30, density_kg_m3=78.0, elasticity=0.56, flammability=0.44, acoustic="feather", bend_stiffness=0.34, stretch_resistance=0.80',
        'anisotropy=0.82, anisotropy_rotation_deg=90, sheen_color=#5a3428, sheen_roughness=0.42, iridescence=0.34, iridescence_ior=1.40, iridescence_thickness_nm=440, horizon_ao_strength=1.25, physical_tile_cm=10',
    ),
    "cauda_foice": (
        "avian_flight_tail_feather", "#0c221c", 1.10, -0.08, 0.04, 402,
        'friction=0.26, density_kg_m3=82.0, elasticity=0.56, flammability=0.44, acoustic="feather", bend_stiffness=0.38, stretch_resistance=0.84',
        'anisotropy=0.88, anisotropy_rotation_deg=90, sheen_color=#1e5848, sheen_roughness=0.34, iridescence=0.62, iridescence_ior=1.42, iridescence_thickness_nm=460, horizon_ao_strength=1.25, physical_tile_cm=12',
    ),
    "pata_podoteca": (
        "avian_podotheca", "#c8a252", 1.00, 0.02, 0.06, 407,
        'friction=0.70, density_kg_m3=1240.0, elasticity=0.26, flammability=0.08, acoustic="scale", bend_stiffness=0.70, stretch_resistance=0.88',
        'anisotropy=0.10, sheen_color=#8a7652, sheen_roughness=0.68, horizon_ao_strength=1.20, physical_tile_cm=6',
    ),
}

HEN_ZONE_SPECS: dict[str, tuple[str, str, float, float, float, int, str, str]] = {
    "crista_barbela": (
        "organic_skin_pores", "#b83232", 1.35, -0.04, 0.12, 506,
        'friction=0.60, density_kg_m3=1060.0, elasticity=0.54, flammability=0.05, acoustic="skin", bend_stiffness=0.26, stretch_resistance=0.58',
        'anisotropy=0.0, sheen_color=#c85450, sheen_roughness=0.56, clearcoat=0.20, clearcoat_roughness=0.36, horizon_ao_strength=1.15, physical_tile_cm=4',
    ),
    "bico_corneo": (
        "avian_beak_horn", "#bda06e", 1.10, -0.05, 0.05, 508,
        'friction=0.38, density_kg_m3=1340.0, elasticity=0.22, flammability=0.10, acoustic="horn"',
        'anisotropy=0.20, clearcoat=0.28, clearcoat_roughness=0.28, horizon_ao_strength=1.05, physical_tile_cm=6',
    ),
    "pescoco_hackles": (
        "avian_hackle_saddle", "#c0783c", 2.00, -0.02, 0.04, 501,
        'friction=0.28, density_kg_m3=58.0, elasticity=0.64, flammability=0.48, acoustic="feather", bend_stiffness=0.18, stretch_resistance=0.68',
        'anisotropy=0.80, anisotropy_rotation_deg=90, sheen_color=#d49e6a, sheen_roughness=0.48, horizon_ao_strength=1.25, physical_tile_cm=8',
    ),
    "corpo_peito": (
        "feather_layered", "#9a704e", 2.80, 0.03, 0.04, 509,
        'friction=0.34, density_kg_m3=66.0, elasticity=0.58, flammability=0.48, acoustic="feather", bend_stiffness=0.24, stretch_resistance=0.70',
        'anisotropy=0.72, anisotropy_rotation_deg=90, sheen_color=#b88e68, sheen_roughness=0.52, horizon_ao_strength=1.22, physical_tile_cm=10',
    ),
    "asa_voo": (
        "feather_layered", "#86644a", 1.65, 0.02, 0.04, 503,
        'friction=0.34, density_kg_m3=68.0, elasticity=0.58, flammability=0.48, acoustic="feather", bend_stiffness=0.26, stretch_resistance=0.72',
        'anisotropy=0.76, anisotropy_rotation_deg=90, sheen_color=#a47e5c, sheen_roughness=0.48, horizon_ao_strength=1.22, physical_tile_cm=10',
    ),
    "cauda_foice": (
        "avian_flight_tail_feather", "#5a4434", 1.15, 0.00, 0.04, 502,
        'friction=0.28, density_kg_m3=80.0, elasticity=0.56, flammability=0.44, acoustic="feather", bend_stiffness=0.36, stretch_resistance=0.82',
        'anisotropy=0.78, anisotropy_rotation_deg=90, sheen_color=#765a44, sheen_roughness=0.46, iridescence=0.14, iridescence_ior=1.35, iridescence_thickness_nm=360, horizon_ao_strength=1.20, physical_tile_cm=10',
    ),
    "pata_podoteca": (
        "avian_podotheca", "#bfa05c", 1.00, 0.02, 0.06, 507,
        'friction=0.70, density_kg_m3=1240.0, elasticity=0.26, flammability=0.08, acoustic="scale", bend_stiffness=0.70, stretch_resistance=0.88',
        'anisotropy=0.10, sheen_color=#8a7652, sheen_roughness=0.68, horizon_ao_strength=1.20, physical_tile_cm=6',
    ),
}


def _write_eye_pbr_maps(zdir: Path, size: int = 256) -> dict[str, Any]:
    """Generate crisp avian living eye maps via shared PNG writer (amber-orange iris + black pupil + wet cornea)."""
    zdir.mkdir(parents=True, exist_ok=True)
    alb = np.empty((size, size, 4), dtype=np.uint8)
    for y in range(size):
        vy = (y + 0.5) / size - 0.5
        for x in range(size):
            vx = (x + 0.5) / size - 0.5
            r = math.hypot(vx, vy) * 2.0
            ang = math.atan2(vy, vx)
            if r < 0.22:
                cr, cg, cb = 6, 6, 8
            elif r < 0.25:
                t = (r - 0.22) / 0.03
                cr, cg, cb = int(6 + 215 * t), int(6 + 100 * t), int(8 + 10 * t)
            elif r < 0.84:
                u = (r - 0.25) / 0.59
                fib = 0.88 + 0.12 * math.sin(ang * 28.0 + math.sin(ang * 7.0) * 1.4) * math.cos(r * 18.0)
                limbus = 1.0 - 0.52 * max(0.0, (u - 0.74) / 0.26)
                cr = int(min(255, max(0, (245 - 40 * u) * fib * limbus)))
                cg = int(min(255, max(0, (132 - 48 * u) * fib * limbus)))
                cb = int(min(255, max(0, (18 + 8 * (1.0 - u)) * fib * limbus)))
            else:
                cr, cg, cb = 28, 16, 12
            alb[y, x] = (cr, cg, cb, 255)

    nrm = np.broadcast_to(np.array([128, 128, 255, 255], dtype=np.uint8), (size, size, 4)).copy()
    orm = np.broadcast_to(np.array([255, 16, 0, 255], dtype=np.uint8), (size, size, 4)).copy()
    alb_p, nrm_p, orm_p = zdir / "albedo.png", zdir / "normal.png", zdir / "orm.png"
    write_png_rgba8(alb_p, alb)
    write_png_rgba8(nrm_p, nrm)
    write_png_rgba8(orm_p, orm)
    return {
        "albedo": alb_p, "normal": nrm_p, "orm": orm_p, "anisotropy": None,
        "physical": {"friction": 0.15, "density_kg_m3": 1050.0, "elasticity": 0.30, "acoustic": "organic_cornea"},
        "optics": {"clearcoat": 1.0, "clearcoat_roughness": 0.04},
    }


def _emit_recipe_text(name: str, spec: tuple[str, str, float, float, float, int, str, str]) -> str:
    arch, tint, scale, rough_bias, wet, seed, phys, opt = spec
    return (
        f'material("{name}")\n'
        f'  |> base("{arch}", tint={tint}, scale={scale:.2f}, rough_bias={rough_bias:.2f}, seed={seed})\n'
        f'  |> weather(wetness={wet:.2f}, puddle=0.0, porosity=0.28)\n'
        f'  |> deform(regime="elastic", yield_stress_kpa=16.0, stiffness_kpa=82.0, recovery_rate=0.88)\n'
        f'  |> physical({phys})\n'
        f'  |> optics({opt})\n'
    )


def cook_avian_zone_maps(variant: str, work_dir: Path, res: int = 512) -> dict[str, dict[str, Any]]:
    """Cook all 7 .mat.pipe anatomical zones via mat_cook.py v2 on Metal GPU + living eye iris map."""
    specs = HEN_ZONE_SPECS if variant == "hen" else ROOSTER_ZONE_SPECS
    work_dir.mkdir(parents=True, exist_ok=True)

    def _cook_one(item: tuple[str, tuple[str, str, float, float, float, int, str, str]]) -> tuple[str, dict[str, Any]]:
        mname, spec = item
        zdir = work_dir / mname
        zdir.mkdir(parents=True, exist_ok=True)
        rpath = zdir / f"{variant}_{mname}.mat.pipe"
        rpath.write_text(_emit_recipe_text(f"{variant}_{mname}", spec), encoding="utf-8")
        r = subprocess.run(
            ["python3", str(MAT_COOK_PY), str(rpath), "--out", str(zdir), "--res", str(res)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if r.returncode != 0:
            raise RuntimeError(f"mat_cook v2 failed for {variant}/{mname}:\n{r.stderr}\n{r.stdout}")
        prof = json.loads((zdir / "physical_profile.json").read_text(encoding="utf-8"))
        aniso_p = zdir / "anisotropy.png"
        return mname, {
            "albedo": zdir / "albedo.png",
            "normal": zdir / "normal.png",
            "orm": zdir / "orm.png",
            "anisotropy": aniso_p if aniso_p.is_file() else None,
            "physical": prof["physical"],
            "optics": prof.get("optics") or {},
        }

    items = list(specs.items())
    results: dict[str, dict[str, Any]] = {}
    k0, v0 = _cook_one(items[0])
    results[k0] = v0
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for k, v in pool.map(_cook_one, items[1:]):
            results[k] = v
    results["olho_cornea"] = _write_eye_pbr_maps(work_dir / "olho_cornea")
    return results


def get_normal_strength(mat_name: str) -> float:
    """Calibrated anti-plastic normal strength (PR #114 Wave B silky feathers, crisp scales/skin)."""
    if mat_name in ("cauda_foice", "asa_voo"):
        return 0.48
    if mat_name in ("pescoco_hackles", "corpo_peito"):
        return 0.58
    if mat_name == "crista_barbela":
        return 0.72
    if mat_name == "pata_podoteca":
        return 0.85
    return 0.60


def get_gltf_base_color_factors(variant: str) -> dict[str, list[float]]:
    """Calibrated linear PBR melanin/albedo factors (native glTF 2.0 baseColorFactor)."""
    if variant == "hen":
        return {
            "crista_barbela": [0.92, 0.78, 0.78, 1.0],
            "bico_corneo": [0.92, 0.88, 0.80, 1.0],
            "pescoco_hackles": [0.90, 0.78, 0.66, 1.0],
            "corpo_peito": [0.88, 0.80, 0.72, 1.0],
            "asa_voo": [0.85, 0.76, 0.68, 1.0],
            "cauda_foice": [0.42, 0.34, 0.28, 1.0],
            "pata_podoteca": [0.92, 0.84, 0.66, 1.0],
            "olho_cornea": [1.0, 1.0, 1.0, 1.0],
        }
    return {
        "crista_barbela": [0.95, 0.72, 0.72, 1.0],
        "bico_corneo": [0.90, 0.84, 0.74, 1.0],
        "pescoco_hackles": [0.88, 0.56, 0.30, 1.0],
        "corpo_peito": [0.20, 0.18, 0.17, 1.0],
        "asa_voo": [0.44, 0.23, 0.17, 1.0],
        "cauda_foice": [0.035, 0.085, 0.070, 1.0],
        "pata_podoteca": [0.92, 0.82, 0.60, 1.0],
        "olho_cornea": [1.0, 1.0, 1.0, 1.0],
    }
