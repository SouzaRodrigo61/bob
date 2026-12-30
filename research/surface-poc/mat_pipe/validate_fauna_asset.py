#!/usr/bin/env python3
"""Bob plumb.fauna_asset.v1 Contract Validator (Pure Python stdlib, MIT)."""
from __future__ import annotations

import argparse, json, math, struct, sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path: sys.path.insert(0, str(SCRIPT_DIR))

FAMILIES: dict[str, tuple[str, ...]] = {
    "avian": ("root", "pelvis", "spine", "neck", "head", "wing_l", "wing_r", "leg_l", "leg_r", "tail"),
    "carnivore": ("root", "pelvis", "spine", "neck", "head", "front_leg_l", "front_leg_r", "back_leg_l", "back_leg_r", "tail"),
    "ungulate": ("root", "pelvis", "spine", "neck", "head", "front_leg_l", "front_leg_r", "back_leg_l", "back_leg_r", "tail"),
    "reptile": ("root", "pelvis", "spine", "neck", "head", "tail"),
    "aquatic": ("root", "spine", "head", "tail", "fin"),
}
COMP_FMT: dict[int, tuple[str, int, float]] = {
    5120: ("b", 1, 127.0), 5121: ("B", 1, 255.0), 5122: ("h", 2, 32767.0),
    5123: ("H", 2, 65535.0), 5125: ("I", 4, 4294967295.0), 5126: ("f", 4, 1.0),
}
TYPE_CNT: dict[str, int] = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
IMAGE_MAGICS = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"RIFF", b"\xabKTX ")
REQUIRED_PHYSICAL = ("friction", "density_kg_m3", "elasticity", "acoustic")


def parse_glb(glb_path: Path) -> tuple[dict[str, Any], bytes]:
    raw = glb_path.read_bytes()
    if len(raw) < 28: raise ValueError("GLB file smaller than 28-byte minimum header")
    magic, version, total_len = struct.unpack("<4sII", raw[:12])
    if magic != b"glTF" or version != 2 or total_len != len(raw):
        raise ValueError(f"Invalid GLB header (magic={magic!r}, version={version}, len={total_len}/{len(raw)})")
    jlen, jtype = struct.unpack("<II", raw[12:20])
    if jtype != 0x4E4F534A or (jlen % 4) != 0 or 20 + jlen > len(raw): raise ValueError("Invalid GLB JSON chunk")
    gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    if gltf.get("asset", {}).get("version") != "2.0":
        raise ValueError(f"Unsupported glTF version: {gltf.get('asset', {}).get('version')!r}")
    boff = 20 + jlen
    if boff + 8 > len(raw): raise ValueError("Missing GLB BIN chunk")
    blen, btype = struct.unpack("<II", raw[boff : boff + 8])
    if btype != 0x004E4942 or (blen % 4) != 0 or boff + 8 + blen != len(raw): raise ValueError("Invalid GLB BIN chunk")
    bdata = raw[boff + 8 : boff + 8 + blen]
    for idx, bv in enumerate(gltf.get("bufferViews", [])):
        off, length = int(bv.get("byteOffset", 0)), int(bv.get("byteLength", 0))
        if off < 0 or length < 0 or off + length > len(bdata):
            raise ValueError(f"bufferView[{idx}] out of BIN bounds ({off}+{length} > {len(bdata)})")
    return gltf, bdata


def read_accessor(gltf: dict[str, Any], bdata: bytes, acc_idx: int) -> list[tuple[float, ...]]:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    ctype, atype, count = int(acc["componentType"]), str(acc["type"]), int(acc["count"])
    if ctype not in COMP_FMT or atype not in TYPE_CNT:
        raise ValueError(f"Unsupported accessor[{acc_idx}] format ({ctype}, {atype})")
    fmt_c, csize, norm_div = COMP_FMT[ctype]
    ncomp = TYPE_CNT[atype]
    elem_sz = csize * ncomp
    stride = int(bv.get("byteStride") or elem_sz)
    base = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    if count > 0 and base + (count - 1) * stride + elem_sz > len(bdata):
        raise ValueError(f"accessor[{acc_idx}] exceeds BIN buffer")
    norm = bool(acc.get("normalized", False)) and ctype != 5126
    unpacker = struct.Struct(f"<{ncomp}{fmt_c}")
    out: list[tuple[float, ...]] = []
    for i in range(count):
        vals = unpacker.unpack_from(bdata, base + i * stride)
        out.append(tuple(max(v / norm_div, -1.0) for v in vals) if norm else tuple(float(v) for v in vals))
    return out


def _record(checks: list[dict[str, Any]], errors: list[str], warnings: list[str],
            group: str, name: str, ok: bool, detail: str, warn_only: bool = False) -> None:
    checks.append({"group": group, "name": name, "status": "pass" if ok else ("warn" if warn_only else "fail"), "detail": detail})
    if not ok: (warnings if warn_only else errors).append(f"[{group}:{name}] {detail}")


def _check_geometry(gltf: dict[str, Any], bdata: bytes, checks: list[dict[str, Any]],
                    errors: list[str], warnings: list[str], metrics: dict[str, Any]) -> None:
    meshes = gltf.get("meshes", [])
    if not meshes:
        _record(checks, errors, warnings, "geometry", "meshes_present", False, "No meshes in GLB"); return
    min_v, max_v = [math.inf, math.inf, math.inf], [-math.inf, -math.inf, -math.inf]
    total_verts = total_tris = non_finite = degen_tris = 0
    edge_counts: dict[tuple[tuple[int, int, int], tuple[int, int, int]], int] = {}
    for m_idx, mesh in enumerate(meshes):
        for p_idx, prim in enumerate(mesh.get("primitives", [])):
            pos_idx = prim.get("attributes", {}).get("POSITION")
            if pos_idx is None:
                _record(checks, errors, warnings, "geometry", "position_attr", False, f"mesh[{m_idx}].prim[{p_idx}] missing POSITION"); continue
            verts = read_accessor(gltf, bdata, pos_idx)
            total_verts += len(verts)
            for v in verts:
                if not all(math.isfinite(c) for c in v): non_finite += 1; continue
                for a in range(3):
                    min_v[a] = min(min_v[a], v[a]); max_v[a] = max(max_v[a], v[a])
            indices = [int(x[0]) for x in read_accessor(gltf, bdata, prim["indices"])] if "indices" in prim else list(range(len(verts)))
            for i in range(0, len(indices) - 2, 3):
                ia, ib, ic = indices[i], indices[i + 1], indices[i + 2]
                if max(ia, ib, ic) >= len(verts) or min(ia, ib, ic) < 0: degen_tris += 1; continue
                a, b, c = verts[ia], verts[ib], verts[ic]
                if not all(math.isfinite(x) for x in (*a, *b, *c)): continue
                total_tris += 1
                ab, ac = (b[0] - a[0], b[1] - a[1], b[2] - a[2]), (c[0] - a[0], c[1] - a[1], c[2] - a[2])
                cx, cy, cz = ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2], ab[0] * ac[1] - ab[1] * ac[0]
                if (cx * cx + cy * cy + cz * cz) <= 1e-24: degen_tris += 1; continue
                qa, qb, qc = (tuple(round(x * 10000) for x in p) for p in (a, b, c))
                for u, w in ((qa, qb), (qb, qc), (qc, qa)):
                    ek = (u, w) if u < w else (w, u)
                    edge_counts[ek] = edge_counts.get(ek, 0) + 1

    boundary_edges = sum(1 for c in edge_counts.values() if c == 1)
    non_manifold_edges = sum(1 for c in edge_counts.values() if c > 2)
    is_watertight = total_tris > 0 and boundary_edges == 0 and non_manifold_edges == 0
    width = (max_v[0] - min_v[0]) if math.isfinite(min_v[0]) else 0.0
    height = (max_v[1] - min_v[1]) if math.isfinite(min_v[1]) else 0.0
    min_y = min_v[1] if math.isfinite(min_v[1]) else math.nan
    x_asym = abs(min_v[0] + max_v[0]) if math.isfinite(min_v[0]) else math.inf

    metrics["geometry"] = {
        "vertices": total_verts, "triangles": total_tris, "non_finite_vertices": non_finite,
        "degenerate_triangles": degen_tris, "min_y_m": round(min_y, 5) if math.isfinite(min_y) else None,
        "width_m": round(width, 5), "height_m": round(height, 5),
        "x_symmetry_offset_m": round(x_asym, 5) if math.isfinite(x_asym) else None,
        "boundary_edges": boundary_edges, "non_manifold_edges": non_manifold_edges, "is_watertight": is_watertight,
    }
    _record(checks, errors, warnings, "geometry", "finite_vertices", non_finite == 0 and total_verts > 0, f"vertices={total_verts}, non_finite={non_finite}")
    _record(checks, errors, warnings, "geometry", "non_degenerate_triangles", degen_tris == 0 and total_tris > 0, f"triangles={total_tris}, degenerate={degen_tris}")
    _record(checks, errors, warnings, "geometry", "ground_contact", math.isfinite(min_y) and abs(min_y) <= 0.03, f"min_y={min_y:.4f}m (limit |min_y|<=0.03m)")
    _record(checks, errors, warnings, "geometry", "bilateral_x_symmetry", width > 0.0 and x_asym <= 0.08 * width, f"|min_x+max_x|={x_asym:.4f}m vs 8% width={0.08 * width:.4f}m")
    _record(checks, errors, warnings, "geometry", "metric_scale", 0.05 <= height <= 6.0, f"height={height:.4f}m (expected [0.05, 6.0]m)")
    _record(checks, errors, warnings, "geometry", "manifold_watertight", is_watertight, f"watertight={is_watertight}, boundary={boundary_edges}, non_manifold={non_manifold_edges}", warn_only=True)


def _bone_matches(node_name: str, req: str) -> bool:
    n = node_name.strip().lower()
    return n == req or n.startswith(f"{req}_") or n.startswith(f"{req}.") or n.endswith(f"_{req}")


def _check_skeleton(gltf: dict[str, Any], bdata: bytes, family: str, checks: list[dict[str, Any]],
                    errors: list[str], warnings: list[str], metrics: dict[str, Any]) -> None:
    skins, nodes = gltf.get("skins", []), gltf.get("nodes", [])
    _record(checks, errors, warnings, "skeleton", "skins_present", bool(skins), f"skins={len(skins)}")
    joint_names = [str(nodes[j].get("name", "")) for j in (skins[0].get("joints", []) if skins else []) if 0 <= j < len(nodes)]
    req_bones = FAMILIES[family]
    missing_bones = [req for req in req_bones if not any(_bone_matches(jn, req) for jn in joint_names)]
    _record(checks, errors, warnings, "skeleton", "canonical_bones", len(missing_bones) == 0, f"matched={len(req_bones) - len(missing_bones)}/{len(req_bones)}, missing={missing_bones}")

    has_jw, bad_weights, checked_verts = True, 0, 0
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "JOINTS_0" not in attrs or "WEIGHTS_0" not in attrs: has_jw = False; continue
            j_acc, w_acc = read_accessor(gltf, bdata, attrs["JOINTS_0"]), read_accessor(gltf, bdata, attrs["WEIGHTS_0"])
            if len(j_acc) != len(w_acc): has_jw = False
            for w in w_acc:
                checked_verts += 1
                if not all(math.isfinite(x) and x >= -1e-4 for x in w) or abs(sum(w) - 1.0) > 0.02: bad_weights += 1
    _record(checks, errors, warnings, "skeleton", "joints_weights_present", has_jw and checked_verts > 0, f"present={has_jw}, skinned_vertices={checked_verts}")
    _record(checks, errors, warnings, "skeleton", "weights_normalized", has_jw and checked_verts > 0 and bad_weights == 0, f"bad_weight_vertices={bad_weights}/{checked_verts} (tol=0.02)")

    rig_contract = gltf.get("extras", {}).get("plumb_rig_contract") or (skins[0].get("extras", {}).get("plumb_rig_contract") if skins else None)
    if rig_contract is None:
        rig_contract = next((nd["extras"]["plumb_rig_contract"] for nd in nodes if isinstance(nd.get("extras"), dict) and "plumb_rig_contract" in nd["extras"]), None)
    limits = rig_contract.get("joint_limits_deg") if isinstance(rig_contract, dict) else None
    valid_limits = isinstance(limits, dict) and bool(limits) and all(
        isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, (int, float)) and math.isfinite(x) for x in v) and v[0] <= v[1]
        for v in limits.values()
    )
    _record(checks, errors, warnings, "skeleton", "plumb_rig_contract", valid_limits, f"joint_limits_deg_entries={len(limits) if isinstance(limits, dict) else 0}")
    metrics["skeleton"] = {"skins": len(skins), "joints": len(joint_names), "missing_bones": missing_bones, "bad_weight_vertices": bad_weights, "joint_limits_count": len(limits) if isinstance(limits, dict) else 0}


def _check_soft_tissue(gltf: dict[str, Any], bdata: bytes, checks: list[dict[str, Any]],
                       errors: list[str], warnings: list[str], metrics: dict[str, Any]) -> None:
    has_color, out_of_range, color_verts, morph_count, morph_names = True, 0, 0, 0, []
    for mesh in gltf.get("meshes", []):
        if isinstance(tnames := mesh.get("extras", {}).get("targetNames"), list): morph_names.extend(str(t) for t in tnames)
        for prim in mesh.get("primitives", []):
            morph_count += len(prim.get("targets", []))
            c_idx = prim.get("attributes", {}).get("COLOR_0")
            if c_idx is None: has_color = False; continue
            for col in read_accessor(gltf, bdata, c_idx):
                color_verts += 1
                if len(col) < 3 or any(not math.isfinite(ch) or ch < -1e-4 or ch > 1.0001 for ch in col[:3]): out_of_range += 1
    _record(checks, errors, warnings, "soft_tissue", "color_0_present", has_color and color_verts > 0, f"present={has_color}, vertices={color_verts}")
    _record(checks, errors, warnings, "soft_tissue", "color_0_channels_unit", has_color and color_verts > 0 and out_of_range == 0, f"out_of_range={out_of_range}/{color_verts} (R=muscle,G=jiggle,B=piloerection)")
    _record(checks, errors, warnings, "soft_tissue", "morph_targets_report", morph_count > 0, f"morph_targets={morph_count}, names={morph_names}", warn_only=True)
    metrics["soft_tissue"] = {"color_0_vertices": color_verts, "color_0_out_of_range": out_of_range, "morph_target_count": morph_count, "morph_target_names": morph_names}


def _check_materials(gltf: dict[str, Any], bdata: bytes, checks: list[dict[str, Any]],
                     errors: list[str], warnings: list[str], metrics: dict[str, Any]) -> None:
    has_uv, uv_verts, uv_oob = True, 0, 0
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            uv_idx = prim.get("attributes", {}).get("TEXCOORD_0")
            if uv_idx is None: has_uv = False; continue
            for uv in read_accessor(gltf, bdata, uv_idx):
                uv_verts += 1
                if any(not math.isfinite(c) or c < -1e-4 or c > 1.0001 for c in uv): uv_oob += 1
    _record(checks, errors, warnings, "materials", "texcoord_0_unit", has_uv and uv_verts > 0 and uv_oob == 0, f"present={has_uv}, uv_verts={uv_verts}, out_of_range={uv_oob}")

    mats, texs, imgs, bvs = gltf.get("materials", []), gltf.get("textures", []), gltf.get("images", []), gltf.get("bufferViews", [])
    _record(checks, errors, warnings, "materials", "materials_present", bool(mats), f"materials={len(mats)}")
    missing_tex: list[str] = []
    empty_imgs: list[str] = []
    phys = None
    if mats:
        mat0 = mats[0]
        pbr = mat0.get("pbrMetallicRoughness", {})
        for slot, ref in (("baseColorTexture", pbr.get("baseColorTexture")), ("metallicRoughnessTexture", pbr.get("metallicRoughnessTexture")), ("normalTexture", mat0.get("normalTexture"))):
            if not isinstance(ref, dict) or "index" not in ref: missing_tex.append(slot); continue
            t_idx = int(ref["index"])
            if not (0 <= t_idx < len(texs)) or "source" not in texs[t_idx]: missing_tex.append(slot); continue
            s_idx = int(texs[t_idx]["source"])
            if not (0 <= s_idx < len(imgs)): missing_tex.append(slot); continue
            img = imgs[s_idx]
            if "bufferView" in img:
                bv = bvs[int(img["bufferView"])]
                off, length = int(bv.get("byteOffset", 0)), int(bv.get("byteLength", 0))
                chunk = bdata[off : off + length]
                if length <= 8 or not any(chunk.startswith(m) for m in IMAGE_MAGICS): empty_imgs.append(slot)
            elif not img.get("uri"): empty_imgs.append(slot)
        phys = mat0.get("extras", {}).get("bob_material_physical")
    if phys is None: phys = gltf.get("extras", {}).get("bob_material_physical")
    _record(checks, errors, warnings, "materials", "pbr_textures_complete", bool(mats) and not missing_tex and not empty_imgs, f"missing={missing_tex}, invalid_or_empty_buffers={empty_imgs}")
    phys_ok = (isinstance(phys, dict) and all(k in phys for k in REQUIRED_PHYSICAL)
               and isinstance(phys.get("friction"), (int, float)) and 0.0 <= phys["friction"] <= 2.0
               and isinstance(phys.get("density_kg_m3"), (int, float)) and phys["density_kg_m3"] > 0.0
               and isinstance(phys.get("elasticity"), (int, float)) and 0.0 <= phys["elasticity"] <= 1.0
               and isinstance(phys.get("acoustic"), str) and bool(phys["acoustic"].strip()))
    _record(checks, errors, warnings, "materials", "bob_material_physical", phys_ok, f"present={isinstance(phys, dict)}, keys={sorted(phys.keys()) if isinstance(phys, dict) else []}")
    metrics["materials"] = {"uv_vertices": uv_verts, "uv_out_of_range": uv_oob, "missing_textures": missing_tex, "invalid_image_buffers": empty_imgs, "has_physical_profile": phys_ok}


def _check_mat_pipe(recipe_path: Path, checks: list[dict[str, Any]],
                    errors: list[str], warnings: list[str], metrics: dict[str, Any]) -> None:
    import mat_pipe  # noqa: E402
    if not recipe_path.is_file():
        _record(checks, errors, warnings, "mat_pipe", "file_exists", False, f"Missing recipe: {recipe_path}"); return
    size_b = recipe_path.stat().st_size
    _record(checks, errors, warnings, "mat_pipe", "size_limit", size_b <= 1024, f"size={size_b}B (limit <=1024B)")
    try:
        rec = mat_pipe.parse_mat_pipe(recipe_path.read_text(encoding="utf-8"))
        contract = mat_pipe.validate_recipe(rec)
    except Exception as exc:
        _record(checks, errors, warnings, "mat_pipe", "parse_validate", False, str(exc))
        metrics["mat_pipe"] = {"size_bytes": size_b, "valid": False}; return
    arches = [rec.base["archetype"], *([rec.overlay["archetype"]] if rec.overlay else []), *([z["archetype"] for z in rec.zones["items"]] if rec.zones else [])]
    unknown = [a for a in arches if a not in mat_pipe.ARCHETYPES]
    _record(checks, errors, warnings, "mat_pipe", "archetypes_registered", len(unknown) == 0 and len(mat_pipe.ARCHETYPES) == 31, f"checked={len(arches)}, unknown={unknown}, registry={len(mat_pipe.ARCHETYPES)}")
    metrics["mat_pipe"] = {"name": contract["name"], "size_bytes": size_b, "zone_count": len(rec.zones["items"]) if rec.zones else 0, "valid": len(unknown) == 0}


def validate_fauna_asset(glb_path: Path, family: str, mat_pipe_path: Path | None = None, strict: bool = False) -> dict[str, Any]:
    if family not in FAMILIES: raise ValueError(f"Unsupported family {family!r}; expected one of {sorted(FAMILIES)}")
    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    warnings: list[str] = []
    metrics: dict[str, Any] = {}
    try:
        gltf, bdata = parse_glb(glb_path)
        _record(checks, errors, warnings, "geometry", "glb_container", True, f"glTF 2.0 valid ({glb_path.stat().st_size}B)")
    except Exception as exc:
        _record(checks, errors, warnings, "geometry", "glb_container", False, str(exc))
        return {"schema": "plumb.fauna_asset.v1", "pass": False, "family": family, "checks": checks, "errors": errors, "warnings": warnings, "metrics": metrics}
    _check_geometry(gltf, bdata, checks, errors, warnings, metrics)
    _check_skeleton(gltf, bdata, family, checks, errors, warnings, metrics)
    _check_soft_tissue(gltf, bdata, checks, errors, warnings, metrics)
    _check_materials(gltf, bdata, checks, errors, warnings, metrics)
    if mat_pipe_path is not None: _check_mat_pipe(mat_pipe_path, checks, errors, warnings, metrics)
    passed = len(errors) == 0 and (not strict or len(warnings) == 0)
    return {"schema": "plumb.fauna_asset.v1", "pass": passed, "family": family, "checks": checks, "errors": errors, "warnings": warnings, "metrics": metrics}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate plumb.fauna_asset.v1 GLB + .mat.pipe contract")
    ap.add_argument("asset", type=Path, help="Path to fauna .glb asset")
    ap.add_argument("--family", required=True, choices=tuple(FAMILIES.keys()))
    ap.add_argument("--mat-pipe", dest="mat_pipe", type=Path, default=None)
    ap.add_argument("--strict", action="store_true", help="Fail on warnings as well as errors")
    ap.add_argument("--json", action="store_true", help="Emit structured JSON verdict")
    args = ap.parse_args(argv)
    verdict = validate_fauna_asset(args.asset, args.family, mat_pipe_path=args.mat_pipe, strict=args.strict)
    print(json.dumps(verdict, indent=2 if not args.json else None))
    return 0 if verdict["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
