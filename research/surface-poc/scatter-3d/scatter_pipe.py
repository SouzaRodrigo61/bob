#!/usr/bin/env python3
"""Plumb Layer 4 Declarative .scatter.pipe Parser & Validator (100% MIT)."""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SCATTER_DIR = Path(__file__).resolve().parent
SURFACE_POC_DIR = SCATTER_DIR.parent
MAX_RECIPE_BYTES = 1024

_CALL_RE = re.compile(r"^([a-zA-Z_][a-zA-Z0-9_]*)\s*\((.*)\)$", re.S)


@dataclass
class ScatterPipeRecipe:
    name: str
    ground: dict[str, Any] = field(default_factory=dict)
    leaves: dict[str, Any] = field(default_factory=dict)
    twigs: dict[str, Any] = field(default_factory=dict)
    pebbles: dict[str, Any] = field(default_factory=dict)
    lighting: dict[str, Any] = field(default_factory=lambda: {
        "sun_elev_deg": 26.0,
        "sun_azim_deg": 138.0,
        "canopy_dapple": 0.28,
        "exposure": 1.18,
    })

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _strip_comments(text: str) -> str:
    out: list[str] = []
    for raw in text.splitlines():
        in_str, buf = False, []
        for ch in raw:
            if ch == '"':
                in_str = not in_str
            elif ch == "#" and not in_str:
                break
            buf.append(ch)
        line = "".join(buf).strip()
        if line:
            out.append(line)
    return " ".join(out)


def _split_args(arg_str: str) -> list[str]:
    parts, cur, in_str, depth = [], [], False, 0
    for ch in arg_str:
        if ch == '"':
            in_str = not in_str
            cur.append(ch)
        elif not in_str and ch in "([":
            depth += 1
            cur.append(ch)
        elif not in_str and ch in ")]":
            depth -= 1
            cur.append(ch)
        elif not in_str and depth == 0 and ch == ",":
            tok = "".join(cur).strip()
            if tok:
                parts.append(tok)
            cur = []
        else:
            cur.append(ch)
    tok = "".join(cur).strip()
    if tok:
        parts.append(tok)
    return parts


def _parse_val(raw: str) -> Any:
    s = raw.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return s[1:-1]
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    try:
        return int(s) if re.fullmatch(r"-?[0-9]+", s) else float(s)
    except ValueError:
        raise ValueError(f"Unsupported literal in .scatter.pipe: {raw!r}")


def _parse_call(stage: str) -> tuple[str, list[Any], dict[str, Any]]:
    m = _CALL_RE.match(stage.strip())
    if not m:
        raise ValueError(f"Invalid pipe stage syntax: {stage!r}")
    fn, body = m.group(1), m.group(2).strip()
    pos: list[Any] = []
    kw: dict[str, Any] = {}
    if body:
        for tok in _split_args(body):
            if "=" in tok and not tok.startswith('"'):
                k, v = tok.split("=", 1)
                kw[k.strip()] = _parse_val(v)
            else:
                pos.append(_parse_val(tok))
    return fn, pos, kw


def parse_scatter_pipe(text: str) -> ScatterPipeRecipe:
    if len(text.encode("utf-8")) >= MAX_RECIPE_BYTES:
        raise ValueError(f".scatter.pipe exceeds {MAX_RECIPE_BYTES} bytes limit")
    flat = _strip_comments(text)
    stages = [s.strip() for s in flat.split("|>") if s.strip()]
    if not stages:
        raise ValueError("Empty .scatter.pipe recipe")
    fn0, pos0, _ = _parse_call(stages[0])
    if fn0 != "scatter" or len(pos0) != 1 or not isinstance(pos0[0], str):
        raise ValueError("First stage must be scatter(\"name\")")
    recipe = ScatterPipeRecipe(name=pos0[0])
    for st in stages[1:]:
        fn, _, kw = _parse_call(st)
        if fn == "ground":
            recipe.ground.update(kw)
        elif fn == "leaves":
            recipe.leaves.update(kw)
        elif fn == "twigs":
            recipe.twigs.update(kw)
        elif fn == "pebbles":
            recipe.pebbles.update(kw)
        elif fn == "lighting":
            recipe.lighting.update(kw)
        else:
            raise ValueError(f"Unknown .scatter.pipe stage: {fn!r}")
    return recipe


def _resolve_asset(rel_or_abs: str) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (SURFACE_POC_DIR / p)


def validate_scatter_recipe(recipe: ScatterPipeRecipe) -> dict[str, Any]:
    for sec in ("ground", "leaves", "twigs", "pebbles"):
        if not getattr(recipe, sec):
            raise ValueError(f"Missing required stage: {sec}")
    g = recipe.ground
    nnet_rel = str(g.get("ntc_nnet", ""))
    if not nnet_rel.endswith(".nnet"):
        raise ValueError(f"ground.ntc_nnet must point to a .nnet file: {nnet_rel!r}")
    nnet_path = _resolve_asset(nnet_rel)
    if not nnet_path.is_file():
        raise FileNotFoundError(f"Missing NTC .nnet weight file: {nnet_path}")
    blob_hdr = nnet_path.read_bytes()[:64]
    if len(blob_hdr) < 64 or blob_hdr[:4] != b"ANET":
        raise ValueError(f"Invalid ANET v1 NTC header in {nnet_path}")
    ver = struct.unpack_from("<I", blob_hdr, 4)[0]
    if ver != 1:
        raise ValueError(f"Unsupported ANET version {ver} in {nnet_path}")

    mat_rel = str(g.get("mat_pipe", ""))
    mat_path = _resolve_asset(mat_rel) if mat_rel else None
    if mat_path and not mat_path.is_file():
        raise FileNotFoundError(f"Missing ground .mat.pipe file: {mat_path}")

    lf, tw, pb = recipe.leaves, recipe.twigs, recipe.pebbles
    if int(lf.get("count", 0)) <= 0 or int(tw.get("count", 0)) <= 0 or int(pb.get("count", 0)) <= 0:
        raise ValueError("All clutter layer counts must be > 0")
    if not (0.2 <= float(lf.get("curl", 0.0)) <= 1.0):
        raise ValueError("leaves.curl must be in [0.2, 1.0] (no flat 2D stickers)")
    if not (0.2 <= float(tw.get("curvature", 0.0)) <= 1.0):
        raise ValueError("twigs.curvature must be in [0.2, 1.0] (no straight matchsticks)")
    if not (0.2 <= float(pb.get("cleavage", 0.0)) <= 1.0):
        raise ValueError("pebbles.cleavage must be in [0.2, 1.0] (asymmetric fractured stones)")
    for k, val in (("leaves.sink_m", lf.get("sink_m", 0.0)), ("twigs.sink_m", tw.get("sink_m", 0.0)), ("pebbles.embed_m", pb.get("embed_m", 0.0))):
        if not (0.0 <= float(val) <= 0.005):
            raise ValueError(f"{k} must be in [0.0, 0.005] m for physical ground contact, got {val}")

    out = recipe.to_dict()
    out["resolved_ntc_nnet"] = str(nnet_path)
    out["resolved_mat_pipe"] = str(mat_path) if mat_path else ""
    out["total_instances"] = int(lf["count"]) + int(tw["count"]) + int(pb["count"])
    return out


def load_scatter_pipe(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    return validate_scatter_recipe(parse_scatter_pipe(raw))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Parse and validate a Plumb .scatter.pipe recipe")
    ap.add_argument("recipe", type=Path)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    data = load_scatter_pipe(args.recipe)
    if args.json:
        print(json.dumps(data, indent=2))
    else:
        print(f"OK {data['name']}: {data['total_instances']} instances -> {data['resolved_ntc_nnet']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
