#!/usr/bin/env python3
"""Export animated Rooster & Hen GLBs and bake real Slang PBR textures via mat_cook.py (MIT)."""
from __future__ import annotations

import argparse
import json
import math
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
MAT_PIPE_DIR = ROOT / "research" / "surface-poc" / "mat_pipe"
if str(MAT_PIPE_DIR) not in sys.path:
    sys.path.insert(0, str(MAT_PIPE_DIR))

import mat_cook  # noqa: E402

CASE_209 = ROOT / "bench" / "cases" / "209_chicken_animations_showcase.pipe"

# Real Slang archetypes from research/surface-poc/materials/ cooked via mat_cook.py on Metal GPU.
ROOSTER_ZONES: dict[str, dict[str, Any]] = {
    "crista_barbela": {"archetype": "organic_skin_pores", "tint": "#a81816", "scale": 1.4, "rough_bias": -0.04, "seed": 421, "res": 512, "normal_scale": 1.15, "double_sided": False, "uv_scale": 2.4, "sheen": (0.28, [0.88, 0.20, 0.16])},
    "bico_corneo": {"archetype": "avian_beak_horn", "tint": "#b8904a", "scale": 1.4, "rough_bias": -0.06, "seed": 422, "res": 512, "normal_scale": 1.0, "double_sided": False, "uv_scale": 2.2},
    "pata_podoteca": {"archetype": "avian_podotheca", "tint": "#b58838", "scale": 1.3, "rough_bias": 0.0, "seed": 423, "res": 1024, "normal_scale": 1.35, "double_sided": False, "uv_scale": 2.4},
    "garra_espora": {"archetype": "avian_beak_horn", "tint": "#4a3826", "scale": 1.5, "rough_bias": -0.02, "seed": 424, "res": 512, "normal_scale": 1.0, "double_sided": False, "uv_scale": 8.0},
    "pescoco_hackles": {"archetype": "avian_hackle_saddle", "tint": "#d47620", "scale": 0.95, "rough_bias": -0.02, "seed": 425, "res": 1024, "normal_scale": 0.42, "double_sided": True, "uv_scale": 0.55, "grade": ((1.02, 0.72, 0.36), 1.02), "sheen": (0.32, [0.92, 0.58, 0.22])},
    "corpo_peito": {"archetype": "feather_layered", "tint": "#5c1f0e", "scale": 1.65, "rough_bias": 0.0, "seed": 426, "res": 1024, "normal_scale": 0.90, "double_sided": True, "uv_scale": 6.8, "grade": ((0.76, 0.56, 0.44), 1.12), "sheen": (0.26, [0.46, 0.20, 0.10])},
    "asa_voo": {"archetype": "avian_flight_tail_feather", "tint": "#5c1c0d", "scale": 1.15, "rough_bias": -0.03, "seed": 427, "res": 1024, "normal_scale": 1.15, "double_sided": True, "uv_scale": 1.6, "grade": ((0.60, 0.40, 0.30), 1.20), "sheen": (0.28, [0.62, 0.24, 0.12])},
    "asa_barra": {"archetype": "avian_flight_tail_feather", "tint": "#082026", "scale": 1.15, "rough_bias": -0.10, "seed": 428, "res": 1024, "normal_scale": 1.15, "double_sided": True, "uv_scale": 1.6, "grade": ((0.08, 0.18, 0.22), 1.45), "sheen": (0.30, [0.08, 0.42, 0.46])},
    "cauda_foice": {"archetype": "avian_flight_tail_feather", "tint": "#051410", "scale": 1.05, "rough_bias": -0.12, "seed": 429, "res": 1024, "normal_scale": 1.10, "double_sided": True, "uv_scale": 3.2, "grade": ((0.05, 0.09, 0.08), 1.55), "sheen": (0.28, [0.06, 0.42, 0.28])},
}

HEN_ZONES: dict[str, dict[str, Any]] = {
    "hen_crista_barbela": {"archetype": "organic_skin_pores", "tint": "#a8221e", "scale": 1.4, "rough_bias": -0.02, "seed": 521, "res": 512, "normal_scale": 1.15, "double_sided": False, "uv_scale": 2.4, "sheen": (0.24, [0.85, 0.22, 0.18])},
    "hen_bico_corneo": {"archetype": "avian_beak_horn", "tint": "#b28c4e", "scale": 1.4, "rough_bias": -0.05, "seed": 522, "res": 512, "normal_scale": 1.0, "double_sided": False, "uv_scale": 2.2},
    "hen_pata_podoteca": {"archetype": "avian_podotheca", "tint": "#b58b3a", "scale": 1.3, "rough_bias": 0.0, "seed": 523, "res": 1024, "normal_scale": 1.35, "double_sided": False, "uv_scale": 2.4},
    "hen_garra": {"archetype": "avian_beak_horn", "tint": "#4a3828", "scale": 1.5, "rough_bias": -0.02, "seed": 524, "res": 512, "normal_scale": 1.0, "double_sided": False, "uv_scale": 8.0},
    "hen_pescoco_hackles": {"archetype": "feather_layered", "tint": "#a85e2a", "scale": 1.25, "rough_bias": 0.04, "seed": 525, "res": 1024, "normal_scale": 0.55, "double_sided": True, "uv_scale": 4.8, "grade": ((0.90, 0.72, 0.54), 1.05), "sheen": (0.22, [0.84, 0.54, 0.28])},
    "hen_corpo_peito": {"archetype": "feather_layered", "tint": "#8a4822", "scale": 1.35, "rough_bias": 0.05, "seed": 526, "res": 1024, "normal_scale": 0.55, "double_sided": True, "uv_scale": 5.4, "grade": ((0.84, 0.66, 0.50), 1.06), "sheen": (0.18, [0.76, 0.44, 0.22])},
    "hen_asa_voo": {"archetype": "avian_flight_tail_feather", "tint": "#763a1a", "scale": 1.15, "rough_bias": 0.02, "seed": 527, "res": 1024, "normal_scale": 1.05, "double_sided": True, "uv_scale": 1.6, "grade": ((0.76, 0.56, 0.42), 1.12), "sheen": (0.20, [0.70, 0.38, 0.18])},
    "hen_cauda": {"archetype": "avian_flight_tail_feather", "tint": "#3e2010", "scale": 1.05, "rough_bias": 0.02, "seed": 528, "res": 1024, "normal_scale": 1.10, "double_sided": True, "uv_scale": 1.8, "grade": ((0.52, 0.38, 0.28), 1.18), "sheen": (0.18, [0.46, 0.26, 0.14])},
}


ZONE_7_MAP: dict[str, str] = {
    "crista_barbela": "crista_barbela_rosto_pele", "hen_crista_barbela": "crista_barbela_rosto_pele",
    "bico_corneo": "bico_unhas_esporas", "hen_bico_corneo": "bico_unhas_esporas",
    "garra_espora": "bico_unhas_esporas", "hen_garra": "bico_unhas_esporas",
    "pescoco_hackles": "pescoco_hackles_sela", "hen_pescoco_hackles": "pescoco_hackles_sela",
    "corpo_peito": "corpo_peito_dorso_coxa", "hen_corpo_peito": "corpo_peito_dorso_coxa",
    "asa_voo": "asa_voo_coberteiras", "asa_barra": "asa_voo_coberteiras", "hen_asa_voo": "asa_voo_coberteiras",
    "cauda_foice": "cauda_foices", "hen_cauda": "cauda_foices",
    "pata_podoteca": "pata_podoteca", "hen_pata_podoteca": "pata_podoteca",
}


def split_body_prims(doc: dict[str, Any], blob: bytearray, prim: dict[str, Any], sex: str, zmap: dict[str, int], add_view: Any) -> list[dict[str, Any]]:
    """Split glTF Y-up body into Zone 1 (bare face), Zone 3 (neck hackles + rear saddle), Zone 4 (torso/breast/thigh)."""
    if "indices" not in prim:
        return [prim]
    pos = read_vec_accessor(doc, blob, prim["attributes"]["POSITION"], 3)
    acc = doc["accessors"][prim["indices"]]
    bv = doc["bufferViews"][acc["bufferView"]]
    idxs = struct.unpack_from(f"<{acc['count']}{ {5121:'B',5123:'H',5125:'I'}[acc['componentType']] }", blob, bv.get("byteOffset", 0) + acc.get("byteOffset", 0))
    ys, zs = [p[1] for p in pos], [p[2] for p in pos]
    y0, dy, z0, dz = min(ys), max(max(ys) - min(ys), 1e-4), min(zs), max(max(zs) - min(zs), 1e-4)
    p = "hen_" if sex == "hen" else ""
    bk: dict[str, list[int]] = {f"{p}crista_barbela": [], f"{p}pescoco_hackles": [], f"{p}corpo_peito": []}
    for i in range(0, len(idxs), 3):
        i0, i1, i2 = idxs[i], idxs[i + 1], idxs[i + 2]
        yn = ((pos[i0][1] + pos[i1][1] + pos[i2][1]) / 3.0 - y0) / dy  # 0=bottom thighs, 1=crown (glTF +Y up)
        zn = ((pos[i0][2] + pos[i1][2] + pos[i2][2]) / 3.0 - z0) / dz  # 0=rear tail, 1=front beak (glTF +Z front)
        if yn > 0.80 and yn < 0.94 and zn > 0.86:
            k = f"{p}crista_barbela"
        elif (yn > 0.54 and zn > 0.44) or (yn > 0.44 and zn < 0.34):
            k = f"{p}pescoco_hackles"
        else:
            k = f"{p}corpo_peito"
        bk[k].extend((i0, i1, i2))
    out: list[dict[str, Any]] = []
    for zn_k, tids in bk.items():
        if not tids:
            continue
        u32 = max(tids) > 65535
        bv_i = add_view(struct.pack(f"<{len(tids)}{'I' if u32 else 'H'}", *tids), 34963)
        doc["accessors"].append({"bufferView": bv_i, "componentType": 5125 if u32 else 5123, "count": len(tids), "type": "SCALAR"})
        out.append({"attributes": dict(prim["attributes"]), "indices": len(doc["accessors"]) - 1, "material": zmap[zn_k]})
    return out or [prim]


def mesh_to_zone(mesh_name: str, sex: str) -> str | None:
    """Map Bob avian mesh name to its cooked Slang PBR zone (None = preserve original)."""
    n = mesh_name.lower()
    if "head_eyes" in n:
        return None
    p = "hen_" if sex == "hen" else ""
    if "comb" in n or "eyelid" in n:
        return f"{p}crista_barbela"
    if "beak" in n:
        return f"{p}bico_corneo"
    if "claw" in n or "crease" in n:
        return f"{p}garra" if sex == "hen" else "garra_espora"
    if "leg_" in n:
        return f"{p}pata_podoteca"
    if "neck_head" in n or (sex == "rooster" and "plumage_body" in n):
        return f"{p}pescoco_hackles"
    if "tail" in n:
        return "hen_cauda" if sex == "hen" else "cauda_foice"
    if "wing_el" in n and sex == "rooster":
        return "asa_barra"
    if "wing" in n:
        return f"{p}asa_voo"
    return f"{p}corpo_peito"


def _pad4(buf: bytearray, pad_byte: int = 0) -> None:
    if (rem := len(buf) % 4):
        buf.extend(bytes([pad_byte]) * (4 - rem))


def parse_glb(path: Path) -> tuple[dict[str, Any], bytearray]:
    raw = path.read_bytes()
    magic, ver, _ = struct.unpack_from("<4sII", raw, 0)
    if magic != b"glTF" or ver != 2: raise ValueError(f"Not glTF 2.0: {path}")
    jlen, jtype = struct.unpack_from("<II", raw, 12)
    if jtype != 0x4E4F534A: raise ValueError("Missing JSON chunk")
    doc = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    blen, btype = struct.unpack_from("<II", raw, 20 + jlen)
    if btype != 0x004E4942: raise ValueError("Missing BIN chunk")
    return doc, bytearray(raw[28 + jlen : 28 + jlen + blen])


def write_glb(path: Path, doc: dict[str, Any], bin_buf: bytearray) -> None:
    _pad4(bin_buf, 0); doc["buffers"][0]["byteLength"] = len(bin_buf)
    jb = bytearray(json.dumps(doc, separators=(",", ":")).encode("utf-8")); _pad4(jb, 0x20)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(jb) + len(bin_buf)) + struct.pack("<II", len(jb), 0x4E4F534A) + bytes(jb) + struct.pack("<II", len(bin_buf), 0x004E4942) + bytes(bin_buf))


def read_vec_accessor(doc: dict[str, Any], blob: bytearray, acc_idx: int, ncomp: int) -> list[tuple[float, ...]]:
    acc = doc["accessors"][acc_idx]
    bv = doc["bufferViews"][acc["bufferView"]]
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride", ncomp * 4)
    fmt = f"<{ncomp}f"
    return [struct.unpack_from(fmt, blob, off + i * stride) for i in range(acc["count"])]


def scale_existing_uv(doc: dict[str, Any], blob: bytearray, acc_idx: int, uv_scale: float) -> bytes:
    uvs = read_vec_accessor(doc, blob, acc_idx, 2)
    buf = bytearray(len(uvs) * 8)
    for i, (u, v) in enumerate(uvs):
        struct.pack_into("<2f", buf, i * 8, u * uv_scale, v * uv_scale)
    return bytes(buf)


def compute_smooth_uv(positions: list[tuple[float, ...]], uv_scale: float) -> bytes:
    buf = bytearray(len(positions) * 8)
    for i, (px, py, pz) in enumerate(positions):
        struct.pack_into("<2f", buf, i * 8, (px + py) * uv_scale, pz * uv_scale)
    return bytes(buf)


def compute_rooster_body_vcol(positions: list[tuple[float, ...]]) -> bytes:
    """Smooth glTF Y-up anatomical vertex tint: dark charcoal-chestnut breast/belly -> mahogany back -> copper-gold neck."""
    ys, zs = [p[1] for p in positions], [p[2] for p in positions]
    y0, dy, z0, dz = min(ys), max(max(ys) - min(ys), 1e-4), min(zs), max(max(zs) - min(zs), 1e-4)
    buf = bytearray(len(positions) * 12)
    for i, (_, py, pz) in enumerate(positions):
        yn, zn = (py - y0) / dy, (pz - z0) / dz
        t_low = max(0.0, min(1.0, (0.50 - yn) / 0.28))
        t_neck = max(0.0, min(1.0, (yn - 0.54) / 0.22)) * max(0.0, min(1.0, (zn - 0.42) / 0.24))
        r = (0.80 * (1.0 - t_low) + 0.14 * t_low) * (1.0 - t_neck) + 1.30 * t_neck
        g = (0.50 * (1.0 - t_low) + 0.10 * t_low) * (1.0 - t_neck) + 0.86 * t_neck
        b = (0.36 * (1.0 - t_low) + 0.09 * t_low) * (1.0 - t_neck) + 0.38 * t_neck
        struct.pack_into("<3f", buf, i * 12, min(r, 1.35), min(g, 1.15), min(b, 1.0))
    return bytes(buf)


def _decode_png_rgba(png: bytes) -> tuple[int, int, bytearray]:
    if png[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Invalid PNG signature")
    pos, w, h, ct, idat = 8, 0, 0, 6, bytearray()
    while pos < len(png):
        clen, ctype = struct.unpack_from(">I4s", png, pos)
        cdata = png[pos + 8 : pos + 8 + clen]
        pos += 12 + clen
        if ctype == b"IHDR":
            w, h, bd, ct = struct.unpack_from(">IIBB", cdata, 0)
            if bd != 8 or ct not in (2, 6):
                raise ValueError(f"Unsupported PNG bd={bd} ct={ct}")
        elif ctype == b"IDAT":
            idat.extend(cdata)
        elif ctype == b"IEND":
            break
    bpp, raw = (4 if ct == 6 else 3), zlib.decompress(bytes(idat))
    stride = w * bpp
    recon = bytearray(h * stride)
    for y in range(h):
        ft = raw[y * (stride + 1)]
        row = raw[y * (stride + 1) + 1 : (y + 1) * (stride + 1)]
        ro = y * stride
        for x in range(stride):
            a = recon[ro + x - bpp] if x >= bpp else 0
            b = recon[ro - stride + x] if y > 0 else 0
            c = recon[ro - stride + x - bpp] if (x >= bpp and y > 0) else 0
            v = row[x]
            if ft == 1:
                v = (v + a) & 0xFF
            elif ft == 2:
                v = (v + b) & 0xFF
            elif ft == 3:
                v = (v + ((a + b) >> 1)) & 0xFF
            elif ft == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                v = (v + (a if (pa <= pb and pa <= pc) else (b if pb <= pc else c))) & 0xFF
            recon[ro + x] = v
    if ct == 6:
        return w, h, recon
    rgba = bytearray(w * h * 4)
    for i in range(w * h):
        rgba[i * 4 : i * 4 + 3] = recon[i * 3 : i * 3 + 3]
        rgba[i * 4 + 3] = 255
    return w, h, rgba


def _encode_png_rgba(w: int, h: int, rgba: bytes | bytearray) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        raw.extend(rgba[y * w * 4 : (y + 1) * w * 4])
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")


def grade_albedo_png(png: bytes, mul_rgb: tuple[float, float, float], gamma: float = 1.0) -> bytes:
    """Apply subtle biological color/value grading to Slang-cooked albedo PNG while preserving barb detail."""
    w, h, rgba = _decode_png_rgba(png)
    luts = [bytes(min(255, int(round(((i / 255.0) ** gamma) * m * 255.0))) for i in range(256)) for m in mul_rgb]
    lr, lg, lb = luts
    for i in range(0, len(rgba), 4):
        rgba[i] = lr[rgba[i]]
        rgba[i + 1] = lg[rgba[i + 1]]
        rgba[i + 2] = lb[rgba[i + 2]]
    return _encode_png_rgba(w, h, rgba)


def composite_alpha_card(cooked_albedo_png: bytes, orig_rgba_png: bytes) -> bytes:
    """Map a single clean soft feather patch from Slang albedo onto an alpha-cutout card (0 sand/carpet aliasing)."""
    ow, oh, orig = _decode_png_rgba(orig_rgba_png)
    cw, ch, cooked = _decode_png_rgba(cooked_albedo_png)
    # Crop a 1/4 single-feather patch (center-upper vane) instead of cramming 20 mini-feathers into one card
    x0, y0, pw, ph = cw // 4, ch // 4, max(cw // 4, 1), max(ch // 4, 1)
    out = bytearray(ow * oh * 4)
    for y in range(oh):
        sy = y0 + (y * ph) // oh
        for x in range(ow):
            sx = x0 + (x * pw) // ow
            di, si = (y * ow + x) * 4, (sy * cw + sx) * 4
            # Blend 65% Slang feather barbs + 35% smooth warm card tint for silky hen plumage
            out[di] = min(255, int(cooked[si] * 0.65 + orig[di] * 0.55))
            out[di + 1] = min(255, int(cooked[si + 1] * 0.65 + orig[di + 1] * 0.55))
            out[di + 2] = min(255, int(cooked[si + 2] * 0.65 + orig[di + 2] * 0.55))
            out[di + 3] = orig[di + 3]
    return _encode_png_rgba(ow, oh, out)


def cook_zone_textures(zone_name: str, cfg: dict[str, Any], work_dir: Path) -> dict[str, bytes]:
    recipe_txt = (
        f'material("{zone_name}")\n'
        f'|> base("{cfg["archetype"]}", tint={cfg["tint"]}, scale={cfg["scale"]}, '
        f'rough_bias={cfg["rough_bias"]}, seed={cfg["seed"]})\n'
        f'|> weather(wetness=0.04, puddle=0.0, porosity=0.28)\n'
        f'|> physical(friction=0.45, density_kg_m3=420.0, elasticity=0.45, '
        f'flammability=0.25, acoustic="feather", bend_stiffness=0.35, stretch_resistance=0.70)\n'
    )
    rpath = work_dir / f"{zone_name}.mat.pipe"
    rpath.write_text(recipe_txt, encoding="utf-8")
    out_dir = work_dir / f"cook_{zone_name}"
    prof = mat_cook.cook_recipe(rpath, out_dir, res=cfg["res"], bc7=False, glb=False, showcase=False)
    print(f"  cooked {zone_name:20s} ({cfg['archetype']:25s}) {cfg['res']}px bake={prof['timing_ms']['bake_ms']:.2f}ms")
    maps = {k: (out_dir / f"{k}.png").read_bytes() for k in ("albedo", "normal", "orm")}
    if "grade" in cfg:
        mul_rgb, gamma = cfg["grade"]
        maps["albedo"] = grade_albedo_png(maps["albedo"], mul_rgb, gamma)
    return maps


def inject_cooked_materials(in_glb: Path, out_glb: Path, sex: str, work_dir: Path) -> None:
    doc, blob = parse_glb(in_glb)
    zones = HEN_ZONES if sex == "hen" else ROOSTER_ZONES

    def add_view(data: bytes, target: int | None = None) -> int:
        _pad4(blob, 0)
        off = len(blob)
        blob.extend(data)
        bv: dict[str, Any] = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target is not None:
            bv["target"] = target
        doc.setdefault("bufferViews", []).append(bv)
        return len(doc["bufferViews"]) - 1

    def add_png_texture(png_bytes: bytes, name: str, sampler_idx: int) -> int:
        bv_idx = add_view(png_bytes)
        doc.setdefault("images", []).append({"name": name, "mimeType": "image/png", "bufferView": bv_idx})
        doc.setdefault("textures", []).append({"sampler": sampler_idx, "source": len(doc["images"]) - 1})
        return len(doc["textures"]) - 1

    doc.setdefault("samplers", []).append({"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497})
    repeat_sampler = len(doc["samplers"]) - 1

    cooked_maps: dict[str, dict[str, bytes]] = {}
    zone_tex_ids: dict[str, dict[str, int]] = {}
    for zname, zcfg in zones.items():
        cooked_maps[zname] = cook_zone_textures(zname, zcfg, work_dir)
        zone_tex_ids[zname] = {k: add_png_texture(cooked_maps[zname][k], f"{zname}_{k}", repeat_sampler) for k in ("albedo", "normal", "orm")}

    zone_mat_idx: dict[str, int] = {}
    uses_sheen = False
    for zname, zcfg in zones.items():
        tids = zone_tex_ids[zname]
        mat: dict[str, Any] = {
            "name": zname,
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "baseColorTexture": {"index": tids["albedo"]},
                "metallicRoughnessTexture": {"index": tids["orm"]},
                "metallicFactor": 1.0, "roughnessFactor": 1.0,
            },
            "normalTexture": {"index": tids["normal"], "scale": zcfg["normal_scale"]},
            "occlusionTexture": {"index": tids["orm"], "strength": 0.85},
            "doubleSided": bool(zcfg["double_sided"]),
            "extras": {"bob_shader": zcfg["archetype"], "bob_mat_cook_zone": zname, "bob_material_zone": ZONE_7_MAP[zname]},
        }
        if "sheen" in zcfg:
            uses_sheen = True
            rough_s, col_s = zcfg["sheen"]
            mat["extensions"] = {"KHR_materials_sheen": {"sheenColorFactor": col_s, "sheenRoughnessFactor": rough_s}}
        doc["materials"].append(mat)
        zone_mat_idx[zname] = len(doc["materials"]) - 1

    if uses_sheen:
        exts = doc.setdefault("extensionsUsed", [])
        if "KHR_materials_sheen" not in exts:
            exts.append("KHR_materials_sheen")

    alpha_mat_cache: dict[tuple[str, int], int] = {}
    for mesh in doc.get("meshes", []):
        mname = mesh.get("name", "")
        zname = mesh_to_zone(mname, sex)
        if zname is None:
            continue
        zcfg = zones[zname]
        force_opaque = "wing" in mname.lower()

        new_prims: list[dict[str, Any]] = []
        for prim in mesh.get("primitives", []):
            attrs = prim["attributes"]
            orig_mat_idx = prim.get("material", 0)
            orig_mat = doc["materials"][orig_mat_idx] if orig_mat_idx < len(doc["materials"]) else {}
            is_alpha_mask = (orig_mat.get("alphaMode") == "MASK") and not force_opaque
            attrs.pop("COLOR_0", None)
            if not is_alpha_mask:
                if "TEXCOORD_0" in attrs:
                    uv_bytes, count = scale_existing_uv(doc, blob, attrs["TEXCOORD_0"], zcfg["uv_scale"]), doc["accessors"][attrs["TEXCOORD_0"]]["count"]
                else:
                    pos = read_vec_accessor(doc, blob, attrs["POSITION"], 3)
                    uv_bytes, count = compute_smooth_uv(pos, zcfg["uv_scale"]), len(pos)
                doc["accessors"].append({"bufferView": add_view(uv_bytes, 34962), "componentType": 5126, "count": count, "type": "VEC2"})
                attrs["TEXCOORD_0"] = len(doc["accessors"]) - 1
                if mname == "body":
                    if sex == "rooster":
                        pos = read_vec_accessor(doc, blob, attrs["POSITION"], 3)
                        doc["accessors"].append({"bufferView": add_view(compute_rooster_body_vcol(pos), 34962), "componentType": 5126, "count": len(pos), "type": "VEC3"})
                        attrs["COLOR_0"] = len(doc["accessors"]) - 1
                    new_prims.extend(split_body_prims(doc, blob, prim, sex, zone_mat_idx, add_view))
                else:
                    prim["material"] = zone_mat_idx[zname]
                    new_prims.append(prim)
            else:
                key = (zname, orig_mat_idx)
                if key not in alpha_mat_cache:
                    orig_bct = orig_mat.get("pbrMetallicRoughness", {}).get("baseColorTexture", {})
                    if "index" in orig_bct:
                        orig_bv = doc["bufferViews"][doc["images"][doc["textures"][orig_bct["index"]]["source"]]["bufferView"]]
                        off = orig_bv.get("byteOffset", 0)
                        alb_tid = add_png_texture(composite_alpha_card(cooked_maps[zname]["albedo"], bytes(blob[off : off + orig_bv["byteLength"]])), f"{zname}_cutout_albedo", repeat_sampler)
                    else:
                        alb_tid = zone_tex_ids[zname]["albedo"]
                    tids = zone_tex_ids[zname]
                    doc["materials"].append({
                        "name": f"{zname}_cards", "alphaMode": "MASK", "alphaCutoff": orig_mat.get("alphaCutoff", 0.42), "doubleSided": True,
                        "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "baseColorTexture": {"index": alb_tid}, "metallicRoughnessTexture": {"index": tids["orm"]}, "metallicFactor": 1.0, "roughnessFactor": 1.0},
                        "normalTexture": {"index": tids["normal"], "scale": 0.35}, "occlusionTexture": {"index": tids["orm"], "strength": 0.60},
                        "extras": {"bob_shader": zcfg["archetype"], "bob_mat_cook_zone": zname, "bob_material_zone": ZONE_7_MAP[zname]},
                    })
                    alpha_mat_cache[key] = len(doc["materials"]) - 1
                prim["material"] = alpha_mat_cache[key]
                new_prims.append(prim)
        mesh["primitives"] = new_prims

    write_glb(out_glb, doc, blob)
    vdoc, vblob = parse_glb(out_glb)
    for bv in vdoc["bufferViews"]:
        if bv.get("byteOffset", 0) + bv["byteLength"] > len(vblob):
            raise RuntimeError(f"Corrupt bufferView in {out_glb}")
    for m in vdoc["meshes"]:
        for pr in m["primitives"]:
            if "TEXCOORD_0" not in pr["attributes"]:
                raise RuntimeError(f"Missing TEXCOORD_0 on mesh {m.get('name')} in {out_glb}")
    print(f"WROTE {out_glb} ({out_glb.stat().st_size / 1e6:.2f} MB) | meshes={len(vdoc['meshes'])} mats={len(vdoc['materials'])} textures={len(vdoc['textures'])} anims={len(vdoc.get('animations', []))}")


def export_and_cook(bob_bin: Path, sex: str, out_glb: Path, fps: int = 8) -> None:
    with tempfile.TemporaryDirectory(prefix=f"bob-cook-{sex}-") as td:
        tdir = Path(td)
        raw_glb = tdir / f"{sex}_raw.glb"
        cmd = [str(bob_bin), "eval", "--scene", "--fps", str(fps), "--set", f"hen={'1' if sex == 'hen' else '0'}", "--out", str(raw_glb), str(CASE_209)]
        print(f"Exporting raw {sex} GLB via Bob...")
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300)
        if r.returncode != 0:
            raise RuntimeError(f"Bob export failed ({sex}):\n{r.stderr}\n{r.stdout}")
        inject_cooked_materials(raw_glb, out_glb, sex, tdir)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export & cook real Slang PBR Rooster/Hen GLBs")
    ap.add_argument("--bob", type=Path, default=ROOT / "target" / "bob-metal")
    ap.add_argument("--sex", choices=("rooster", "hen", "both"), default="both")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--fps", type=int, default=8)
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for sex in (("rooster", "hen") if args.sex == "both" else (args.sex,)):
        export_and_cook(args.bob.resolve(), sex, args.out_dir / f"{sex}_pr111.glb", fps=args.fps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
