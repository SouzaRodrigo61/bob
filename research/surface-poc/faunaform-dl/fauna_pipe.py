"""Declarative .fauna.pipe & .mat.pipe parser (Zero PNG, 100% .pipe + .slang).

License: MIT / Apache-2.0 (clean-room, zero external dependencies).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import sys
from typing import Dict, List, Tuple

_GROOM_CORE_DIR = Path(__file__).resolve().parent.parent / "groom-core"
_MAT_PIPE_DIR = Path(__file__).resolve().parent.parent / "mat_pipe"
for _d in (_GROOM_CORE_DIR, _MAT_PIPE_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
from groom_plugin_api import GroomPipeSpec, parse_groom_pipe  # noqa: E402
from mat_pipe import (  # noqa: E402
    SURFACE_POC_DIR as _SURFACE_POC_DIR,
    parse_mat_pipe as _parse_mat_recipe_full,
    validate_recipe as _validate_mat_recipe_full,
)

DNA_KEYS: Tuple[str, ...] = (
    "scale",
    "body_compact",
    "chest_depth",
    "neck_len",
    "head_ratio",
    "beak_len",
    "comb_size",
    "wattle_size",
    "tail_len",
    "tail_arch",
    "spur_size",
    "leg_len",
)

STYLE_TO_ID: Dict[str, int] = {
    "rooster_hero": 0,
    "hen_barred": 1,
    "chick_down": 2,
    "juvenile_buff": 3,
}

_KV_RE = re.compile(
    r'([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*("([^"]*)"|#[0-9a-fA-F]{6}|[-+]?(?:\d*\.\d+|\d+))'
)


@dataclass(frozen=True)
class MatZoneSpec:
    name: str
    archetype: str
    tint: Tuple[float, float, float]
    scale: float = 1.0
    rough_bias: float = 0.0
    piloerection: float = 0.25
    style: float = 0.0


@dataclass(frozen=True)
class MatNnetSpec:
    strength: float
    mip_fade: float
    skin_pores_path: str | None
    feather_layered_path: str | None
    avian_podotheca_path: str | None
    zone_weights: Dict[str, str | None] = field(default_factory=dict)
    unique_weights: Tuple[str, ...] = ()
    total_bytes: int = 0


@dataclass(frozen=True)
class FaunaRecipe:
    species: str
    template: str
    skeleton: str
    clips: int
    dna: Tuple[float, ...]
    material_recipe: str
    style: str
    style_id: int
    psd_gains: Tuple[float, float, float, float]
    recipe_bytes: int
    mat_tint: Tuple[float, float, float] = (0.8, 0.5, 0.2)
    mat_scale: float = 1.2
    mat_rough_bias: float = 0.0
    mat_iridescence: float = 0.0
    mat_zones: Dict[str, MatZoneSpec] = field(default_factory=dict)
    mat_nnet: MatNnetSpec | None = None
    groom_recipe: str = ""
    groom_recipe_bytes: int = 0
    groom_spec: GroomPipeSpec | None = None


def _hex_to_rgb(hex_str: str) -> Tuple[float, float, float]:
    h = hex_str.lstrip("#")
    return (
        int(h[0:2], 16) / 255.0,
        int(h[2:4], 16) / 255.0,
        int(h[4:6], 16) / 255.0,
    )


def _parse_kv_args(body: str) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for m in _KV_RE.finditer(body):
        k = m.group(1)
        raw = m.group(2)
        if m.group(3) is not None:
            out[k] = m.group(3)
        elif raw.startswith("#"):
            out[k] = _hex_to_rgb(raw)
        else:
            out[k] = float(raw)
    return out


def _extract_stage(text: str, name: str) -> str:
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    m = pat.search(text)
    if not m:
        raise ValueError(f"Missing stage '{name}(...)' in recipe")
    depth = 1
    i = m.end()
    while i < len(text) and depth > 0:
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
        i += 1
    if depth != 0:
        raise ValueError(f"Unbalanced parentheses in stage '{name}'")
    return text[m.end() : i - 1]


def _parse_first_string(body: str) -> str:
    m = re.search(r'"([^"]+)"', body)
    if not m:
        raise ValueError(f"Expected string literal in: {body!r}")
    return m.group(1)


def parse_mat_pipe(mat_path: Path, text: str | None = None) -> Dict[str, object]:
    """Extract base tint, scale, iridescence, and optional zones from .mat.pipe."""
    if text is None:
        text = mat_path.read_text(encoding="utf-8")
    res: Dict[str, object] = {
        "tint": (0.78, 0.45, 0.18),
        "scale": 1.2,
        "rough_bias": 0.0,
        "iridescence": 0.0,
        "zones": {},
    }
    base_body = _extract_stage(text, "base")
    base_kv = _parse_kv_args(base_body)
    if "tint" in base_kv:
        res["tint"] = base_kv["tint"]
    if "scale" in base_kv:
        res["scale"] = float(base_kv["scale"])
    if "rough_bias" in base_kv:
        res["rough_bias"] = float(base_kv["rough_bias"])

    if "optics(" in text:
        opt_kv = _parse_kv_args(_extract_stage(text, "optics"))
        if "iridescence" in opt_kv:
            res["iridescence"] = float(opt_kv["iridescence"])

    zones: Dict[str, MatZoneSpec] = {}
    for zm in re.finditer(r'zone\(\s*"([^"]+)"\s*,\s*"([^"]+)"([^)]*)\)', text):
        zname, zarch, zrest = zm.group(1), zm.group(2), zm.group(3)
        zkv = _parse_kv_args(zrest)
        zones[zname] = MatZoneSpec(
            name=zname,
            archetype=zarch,
            tint=zkv.get("tint", res["tint"]),  # type: ignore[arg-type]
            scale=float(zkv.get("scale", 1.0)),
            rough_bias=float(zkv.get("rough_bias", 0.0)),
            piloerection=float(zkv.get("piloerection", 0.25)),
            style=float(zkv.get("style", 0.0)),
        )
    res["zones"] = zones
    return res


def resolve_mat_pipe_nnet(mat_path: Path, text: str | None = None) -> MatNnetSpec | None:
    """Resolve PR #137 per-zone .nnet weights directly via mat_pipe.py (zero duplication)."""
    src = mat_path.read_text(encoding="utf-8") if text is None else text
    contract = _validate_mat_recipe_full(_parse_mat_recipe_full(src))
    nd = contract.get("neural_detail")
    if not nd:
        return None
    bindings = nd.get("zone_bindings") or []
    zone_w: Dict[str, str | None] = {str(b["zone"]): b.get("weights") for b in bindings}
    uniq = tuple(str(w) for w in (nd.get("unique_weights") or ()))
    if not uniq and isinstance(nd.get("weights"), str) and nd["weights"].endswith(".nnet"):
        uniq = (str(nd["weights"]),)
    require_all = bool(bindings)

    def _pick(token: str) -> str | None:
        for rel in uniq:
            if token in rel:
                p = Path(rel) if Path(rel).is_absolute() else (_SURFACE_POC_DIR / rel)
                if not p.is_file():
                    raise FileNotFoundError(f"Resolved .nnet weight missing: {p}")
                return str(p)
        if require_all:
            raise ValueError(f"Missing required .nnet weight matching '{token}' in {mat_path.name}")
        return None

    return MatNnetSpec(
        strength=float(nd.get("strength", 0.35)),
        mip_fade=float(nd.get("mip_fade", 1.0)),
        skin_pores_path=_pick("organic_skin_pores_detail.nnet"),
        feather_layered_path=_pick("feather_layered_detail.nnet"),
        avian_podotheca_path=_pick("avian_podotheca_detail.nnet"),
        zone_weights=zone_w,
        unique_weights=uniq,
        total_bytes=int(nd.get("total_nnet_bytes", 0)),
    )


def parse_fauna_pipe(path: Path, mat_catalog_root: Path | None = None) -> FaunaRecipe:
    """Parse a .fauna.pipe file (< 1 KB) and optionally resolve its .mat.pipe."""
    raw_bytes = path.read_bytes()
    if len(raw_bytes) >= 1024:
        raise ValueError(f"{path.name} exceeds 1 KB recipe budget ({len(raw_bytes)} bytes)")
    text = raw_bytes.decode("utf-8")

    species = _parse_first_string(_extract_stage(text, "fauna"))
    tmpl_body = _extract_stage(text, "template")
    template = _parse_first_string(tmpl_body)
    tmpl_kv = _parse_kv_args(tmpl_body)

    dna_kv = _parse_kv_args(_extract_stage(text, "dna"))
    missing = [k for k in DNA_KEYS if k not in dna_kv]
    if missing:
        raise ValueError(f"{path.name} missing DNA keys: {missing}")
    dna_vec = tuple(float(dna_kv[k]) for k in DNA_KEYS)

    mat_body = _extract_stage(text, "material_recipe")
    mat_rel = _parse_first_string(mat_body)
    mat_kv = _parse_kv_args(mat_body)
    style = str(mat_kv.get("style", "rooster_hero"))
    if style not in STYLE_TO_ID:
        raise ValueError(f"Unknown style '{style}' in {path.name}")

    psd_kv = _parse_kv_args(_extract_stage(text, "psd"))
    psd_gains = (
        float(psd_kv.get("axilla_bulge", 1.0)),
        float(psd_kv.get("muscle_gain", 1.0)),
        float(psd_kv.get("jiggle_gain", 1.0)),
        float(psd_kv.get("hackle_pilo", 1.0)),
    )

    mat_info: Dict[str, object] = {}
    mat_nnet: MatNnetSpec | None = None
    if mat_catalog_root is not None:
        mp = mat_catalog_root / mat_rel
        if mp.exists():
            mat_text = mp.read_text(encoding="utf-8")
            mat_info = parse_mat_pipe(mp, text=mat_text)
            if "neural_detail(" in mat_text:
                mat_nnet = resolve_mat_pipe_nnet(mp, text=mat_text)

    groom_rel = ""
    groom_bytes = 0
    groom_spec: GroomPipeSpec | None = None
    if "groom_recipe(" in text:
        groom_rel = _parse_first_string(_extract_stage(text, "groom_recipe"))
        gp = path.parent / groom_rel
        if gp.exists():
            g_raw = gp.read_bytes()
            if len(g_raw) >= 1024:
                raise ValueError(f"{gp.name} exceeds 1 KB recipe budget ({len(g_raw)} bytes)")
            groom_bytes = len(g_raw)
            groom_spec = parse_groom_pipe(gp)

    return FaunaRecipe(
        species=species,
        template=template,
        skeleton=str(tmpl_kv.get("skeleton", "avian_48_bones")),
        clips=int(float(tmpl_kv.get("clips", 5))),
        dna=dna_vec,
        material_recipe=mat_rel,
        style=style,
        style_id=STYLE_TO_ID[style],
        psd_gains=psd_gains,
        recipe_bytes=len(raw_bytes),
        mat_tint=mat_info.get("tint", (0.78, 0.45, 0.18)),  # type: ignore[arg-type]
        mat_scale=float(mat_info.get("scale", 1.2)),
        mat_rough_bias=float(mat_info.get("rough_bias", 0.0)),
        mat_iridescence=float(mat_info.get("iridescence", 0.0)),
        mat_zones=mat_info.get("zones", {}),  # type: ignore[arg-type]
        mat_nnet=mat_nnet,
        groom_recipe=groom_rel,
        groom_recipe_bytes=groom_bytes,
        groom_spec=groom_spec,
    )


def load_all_recipes(recipes_dir: Path, mat_catalog_root: Path | None = None) -> List[FaunaRecipe]:
    """Load rooster, hen, chick, and juvenile recipes in deterministic order."""
    order = (
        "rooster.fauna.pipe",
        "hen.fauna.pipe",
        "chick.fauna.pipe",
        "juvenile.fauna.pipe",
    )
    out: List[FaunaRecipe] = []
    for name in order:
        p = recipes_dir / name
        if p.exists():
            out.append(parse_fauna_pipe(p, mat_catalog_root))
    return out
