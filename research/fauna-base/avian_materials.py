"""Gate-2 official .mat.pipe PBR cooker & glTF 2.0 anti-plastic optical binding (rooster & hen)."""
from __future__ import annotations

import concurrent.futures
import json
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
MAT_COOK_PY = REPO_ROOT / "research" / "surface-poc" / "mat_pipe" / "mat_cook.py"

ZONE_IDS: dict[str, str] = {
    "crista_barbela":  "crista_barbela_rosto_pele",
    "bico_corneo":     "bico_unhas_esporas",
    "pescoco_hackles": "pescoco_hackles_sela",
    "corpo_peito":     "corpo_peito_dorso_coxa",
    "asa_voo":         "asa_voo_coberteiras",
    "cauda_foice":     "cauda_foices",
    "pata_podoteca":   "pata_podoteca",
}

# Official .mat.pipe recipes per zone strictly matching plumb-material-binding (ZERO new .slang!)
# Format: mat_name -> (archetype, tint_hex, scale, rough_bias, wetness, seed, physical_str)
ROOSTER_ZONE_SPECS: dict[str, tuple[str, str, float, float, float, int, str]] = {
    "crista_barbela": (
        "organic_skin_pores", "#b81e24", 1.35, -0.06, 0.14, 406,
        'friction=0.60, density_kg_m3=1060.0, elasticity=0.54, flammability=0.05, acoustic="skin", bend_stiffness=0.26, stretch_resistance=0.58',
    ),
    "bico_corneo": (
        "avian_beak_horn", "#c8a86a", 1.10, -0.06, 0.05, 408,
        'friction=0.38, density_kg_m3=1340.0, elasticity=0.22, flammability=0.10, acoustic="horn"',
    ),
    "pescoco_hackles": (
        "avian_hackle_saddle", "#cc661e", 2.00, -0.04, 0.04, 401,
        'friction=0.28, density_kg_m3=58.0, elasticity=0.64, flammability=0.48, acoustic="feather", bend_stiffness=0.18, stretch_resistance=0.68',
    ),
    "corpo_peito": (
        "feather_layered", "#2e2724", 2.80, 0.02, 0.04, 409,
        'friction=0.34, density_kg_m3=66.0, elasticity=0.58, flammability=0.48, acoustic="feather", bend_stiffness=0.24, stretch_resistance=0.70',
    ),
    "asa_voo": (
        "feather_layered", "#5e2818", 1.75, -0.02, 0.04, 410,
        'friction=0.30, density_kg_m3=78.0, elasticity=0.56, flammability=0.44, acoustic="feather", bend_stiffness=0.34, stretch_resistance=0.80',
    ),
    "cauda_foice": (
        "avian_flight_tail_feather", "#0c1f1a", 1.15, -0.08, 0.04, 402,
        'friction=0.26, density_kg_m3=82.0, elasticity=0.56, flammability=0.44, acoustic="feather", bend_stiffness=0.38, stretch_resistance=0.84',
    ),
    "pata_podoteca": (
        "avian_podotheca", "#c8a252", 1.00, 0.02, 0.06, 407,
        'friction=0.70, density_kg_m3=1240.0, elasticity=0.26, flammability=0.08, acoustic="scale", bend_stiffness=0.70, stretch_resistance=0.88',
    ),
}

HEN_ZONE_SPECS: dict[str, tuple[str, str, float, float, float, int, str]] = {
    "crista_barbela": (
        "organic_skin_pores", "#b83232", 1.35, -0.04, 0.12, 506,
        'friction=0.60, density_kg_m3=1060.0, elasticity=0.54, flammability=0.05, acoustic="skin", bend_stiffness=0.26, stretch_resistance=0.58',
    ),
    "bico_corneo": (
        "avian_beak_horn", "#bda06e", 1.10, -0.05, 0.05, 508,
        'friction=0.38, density_kg_m3=1340.0, elasticity=0.22, flammability=0.10, acoustic="horn"',
    ),
    "pescoco_hackles": (
        "avian_hackle_saddle", "#c47e42", 2.00, -0.02, 0.04, 501,
        'friction=0.28, density_kg_m3=58.0, elasticity=0.64, flammability=0.48, acoustic="feather", bend_stiffness=0.18, stretch_resistance=0.68',
    ),
    "corpo_peito": (
        "feather_layered", "#9e7452", 2.80, 0.03, 0.04, 509,
        'friction=0.34, density_kg_m3=66.0, elasticity=0.58, flammability=0.48, acoustic="feather", bend_stiffness=0.24, stretch_resistance=0.70',
    ),
    "asa_voo": (
        "feather_layered", "#88684e", 1.60, 0.02, 0.04, 503,
        'friction=0.34, density_kg_m3=68.0, elasticity=0.58, flammability=0.48, acoustic="feather", bend_stiffness=0.26, stretch_resistance=0.72',
    ),
    "cauda_foice": (
        "avian_flight_tail_feather", "#5a4434", 1.15, 0.00, 0.04, 502,
        'friction=0.28, density_kg_m3=80.0, elasticity=0.56, flammability=0.44, acoustic="feather", bend_stiffness=0.36, stretch_resistance=0.82',
    ),
    "pata_podoteca": (
        "avian_podotheca", "#bfa05c", 1.00, 0.02, 0.06, 507,
        'friction=0.70, density_kg_m3=1240.0, elasticity=0.26, flammability=0.08, acoustic="scale", bend_stiffness=0.70, stretch_resistance=0.88',
    ),
}


def _emit_recipe_text(name: str, spec: tuple[str, str, float, float, float, int, str]) -> str:
    arch, tint, scale, rough_bias, wet, seed, phys = spec
    return (
        f'material("{name}")\n'
        f'  |> base("{arch}", tint={tint}, scale={scale:.2f}, rough_bias={rough_bias:.2f}, seed={seed})\n'
        f'  |> weather(wetness={wet:.2f}, puddle=0.0, porosity=0.28)\n'
        f'  |> deform(regime="elastic", yield_stress_kpa=16.0, stiffness_kpa=82.0, recovery_rate=0.88)\n'
        f'  |> physical({phys})\n'
    )


def cook_avian_zone_maps(variant: str, work_dir: Path, res: int = 512) -> dict[str, dict[str, Any]]:
    """Cook all 7 anatomical zone PBR sets via official mat_cook.py on Metal GPU."""
    specs = HEN_ZONE_SPECS if variant == "hen" else ROOSTER_ZONE_SPECS
    work_dir.mkdir(parents=True, exist_ok=True)

    def _cook_one(item: tuple[str, tuple[str, str, float, float, float, int, str]]) -> tuple[str, dict[str, Any]]:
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
            raise RuntimeError(f"mat_cook failed for {variant}/{mname}:\n{r.stderr}\n{r.stdout}")
        prof = json.loads((zdir / "physical_profile.json").read_text(encoding="utf-8"))
        return mname, {
            "albedo": zdir / "albedo.png",
            "normal": zdir / "normal.png",
            "orm": zdir / "orm.png",
            "physical": prof["physical"],
        }

    # Prime cook_host/composite once sequentially, then cook remaining zones in parallel
    items = list(specs.items())
    results: dict[str, dict[str, Any]] = {}
    k0, v0 = _cook_one(items[0])
    results[k0] = v0
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for k, v in pool.map(_cook_one, items[1:]):
            results[k] = v
    return results


def get_normal_strength(mat_name: str) -> float:
    """Calibrated anti-plastic normal strength (soft silky feathers, crisp scales/skin)."""
    if mat_name in ("cauda_foice", "asa_voo"):
        return 0.50  # Pilar 3: avoid accordion-rubber harsh normal ridges on flight/tail feathers
    if mat_name in ("pescoco_hackles", "corpo_peito"):
        return 0.62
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
            "pescoco_hackles": [0.92, 0.82, 0.70, 1.0],
            "corpo_peito": [0.88, 0.80, 0.72, 1.0],
            "asa_voo": [0.85, 0.76, 0.68, 1.0],
            "cauda_foice": [0.42, 0.34, 0.28, 1.0],
            "pata_podoteca": [0.92, 0.84, 0.66, 1.0],
        }
    return {
        "crista_barbela": [0.95, 0.72, 0.72, 1.0],
        "bico_corneo": [0.90, 0.84, 0.74, 1.0],
        "pescoco_hackles": [0.92, 0.64, 0.36, 1.0],
        "corpo_peito": [0.16, 0.15, 0.15, 1.0],
        "asa_voo": [0.46, 0.24, 0.18, 1.0],
        "cauda_foice": [0.04, 0.09, 0.08, 1.0],
        "pata_podoteca": [0.92, 0.82, 0.60, 1.0],
    }


def get_gltf_optical_extensions(variant: str) -> dict[str, dict[str, Any]]:
    """Physical glTF 2.0 anti-plastic extensions (sheen, iridescence, clearcoat) per zone."""
    is_hen = variant == "hen"
    return {
        "crista_barbela": {
            "KHR_materials_clearcoat": {"clearcoatFactor": 0.22, "clearcoatRoughnessFactor": 0.36},
            "KHR_materials_sheen": {"sheenColorFactor": [0.75, 0.22, 0.20], "sheenRoughnessFactor": 0.55},
        },
        "bico_corneo": {
            "KHR_materials_clearcoat": {"clearcoatFactor": 0.28, "clearcoatRoughnessFactor": 0.30},
        },
        "pescoco_hackles": {
            "KHR_materials_sheen": {
                "sheenColorFactor": [0.82, 0.54, 0.24] if not is_hen else [0.76, 0.56, 0.34],
                "sheenRoughnessFactor": 0.38,
            },
        },
        "corpo_peito": {
            "KHR_materials_sheen": {
                "sheenColorFactor": [0.34, 0.30, 0.28] if not is_hen else [0.68, 0.52, 0.38],
                "sheenRoughnessFactor": 0.48,
            },
        },
        "asa_voo": (
            {
                "KHR_materials_sheen": {"sheenColorFactor": [0.38, 0.26, 0.22], "sheenRoughnessFactor": 0.42},
                "KHR_materials_iridescence": {"iridescenceFactor": 0.28, "iridescenceIor": 1.40, "iridescenceThicknessMinimum": 370.0, "iridescenceThicknessMaximum": 450.0},
            }
            if not is_hen
            else {"KHR_materials_sheen": {"sheenColorFactor": [0.62, 0.48, 0.36], "sheenRoughnessFactor": 0.46}}
        ),
        "cauda_foice": (
            {
                "KHR_materials_sheen": {"sheenColorFactor": [0.10, 0.34, 0.28], "sheenRoughnessFactor": 0.34},
                "KHR_materials_iridescence": {"iridescenceFactor": 0.42, "iridescenceIor": 1.42, "iridescenceThicknessMinimum": 380.0, "iridescenceThicknessMaximum": 460.0},
            }
            if not is_hen
            else {"KHR_materials_sheen": {"sheenColorFactor": [0.46, 0.36, 0.28], "sheenRoughnessFactor": 0.44}}
        ),
        "pata_podoteca": {
            "KHR_materials_sheen": {"sheenColorFactor": [0.55, 0.46, 0.30], "sheenRoughnessFactor": 0.65},
        },
    }
