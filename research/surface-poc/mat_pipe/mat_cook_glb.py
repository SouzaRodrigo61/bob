#!/usr/bin/env python3
"""Bob glTF 2.0 KHR Optical Material GLB Exporter & Validator (MIT)."""
from __future__ import annotations

import json, math, struct
from pathlib import Path
from typing import Any


def _pad4(buf: bytearray, pad_byte: int = 0) -> None:
    if (rem := len(buf) % 4):
        buf.extend(bytes([pad_byte]) * (4 - rem))


def _hex_to_linear_rgb(hex_str: str) -> list[float]:
    v = int(hex_str.lstrip("#"), 16)
    def s2l(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return [round(s2l(((v >> s) & 0xFF) / 255.0), 4) for s in (16, 8, 0)]


def _build_uv_sphere(lat: int = 24, lon: int = 32, r: float = 0.5) -> tuple[bytes, bytes, bytes, bytes, bytes, list[float], list[float], int, int]:
    pos, nrm, tan, uv, idx = bytearray(), bytearray(), bytearray(), bytearray(), bytearray()
    pmin, pmax = [1e9, 1e9, 1e9], [-1e9, -1e9, -1e9]
    for j in range(lat + 1):
        v = j / lat
        st, ct = math.sin(v * math.pi), math.cos(v * math.pi)
        for i in range(lon + 1):
            u = i / lon
            sp, cp = math.sin(u * 2.0 * math.pi), math.cos(u * 2.0 * math.pi)
            nx, ny, nz = st * cp, ct, st * sp
            px, py, pz = nx * r, ny * r, nz * r
            pmin = [min(pmin[0], px), min(pmin[1], py), min(pmin[2], pz)]
            pmax = [max(pmax[0], px), max(pmax[1], py), max(pmax[2], pz)]
            pos += struct.pack("<3f", px, py, pz)
            nrm += struct.pack("<3f", nx, ny, nz)
            tan += struct.pack("<4f", -sp, 0.0, cp, 1.0)
            uv += struct.pack("<2f", u, v)
    s = lon + 1
    for j in range(lat):
        for i in range(lon):
            a, b, c, d = j * s + i, (j + 1) * s + i, (j + 1) * s + i + 1, j * s + i + 1
            idx += struct.pack("<6H", a, b, d, b, c, d)
    return bytes(pos), bytes(nrm), bytes(tan), bytes(uv), bytes(idx), pmin, pmax, (lat + 1) * (lon + 1), lat * lon * 6


def build_khr_material_extensions(
    optics: dict[str, Any],
    aniso_tex_idx: int | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Single source of truth for glTF 2.0 KHR_{anisotropy,sheen,iridescence,clearcoat} extensions."""
    mat_ext: dict[str, Any] = {}
    ext_used: list[str] = []

    aniso_val = float(optics.get("anisotropy", 0.0))
    if aniso_val > 1e-4:
        aniso_obj: dict[str, Any] = {
            "anisotropyStrength": round(aniso_val, 4),
            "anisotropyRotation": round(math.radians(float(optics.get("anisotropy_rotation_deg", 0.0))), 4),
        }
        if aniso_tex_idx is not None:
            aniso_obj["anisotropyTexture"] = {"index": aniso_tex_idx}
        mat_ext["KHR_materials_anisotropy"] = aniso_obj
        ext_used.append("KHR_materials_anisotropy")

    sheen_hex = str(optics.get("sheen_color", "#000000")).lower()
    if sheen_hex != "#000000":
        mat_ext["KHR_materials_sheen"] = {
            "sheenColorFactor": _hex_to_linear_rgb(sheen_hex),
            "sheenRoughnessFactor": round(float(optics.get("sheen_roughness", 0.5)), 4),
        }
        ext_used.append("KHR_materials_sheen")

    irid_val = float(optics.get("iridescence", 0.0))
    if irid_val > 1e-4:
        mat_ext["KHR_materials_iridescence"] = {
            "iridescenceFactor": round(irid_val, 4),
            "iridescenceIor": round(float(optics.get("iridescence_ior", 1.3)), 4),
            "iridescenceThicknessMinimum": 100.0,
            "iridescenceThicknessMaximum": round(float(optics.get("iridescence_thickness_nm", 400.0)), 2),
        }
        ext_used.append("KHR_materials_iridescence")

    cc_val = float(optics.get("clearcoat", 0.0))
    if cc_val > 1e-4:
        mat_ext["KHR_materials_clearcoat"] = {
            "clearcoatFactor": round(cc_val, 4),
            "clearcoatRoughnessFactor": round(float(optics.get("clearcoat_roughness", 0.2)), 4),
        }
        ext_used.append("KHR_materials_clearcoat")
    return mat_ext, ext_used


def export_material_glb(
    out_glb: Path,
    contract: dict[str, Any],
    albedo_png: Path,
    normal_png: Path,
    orm_png: Path,
    anisotropy_png: Path | None = None,
) -> Path:
    pos_b, nrm_b, tan_b, uv_b, idx_b, pmin, pmax, vc, ic = _build_uv_sphere()
    bin_buf, views = bytearray(), []

    def add_view(data: bytes, target: int | None = None) -> int:
        _pad4(bin_buf)
        off = len(bin_buf)
        bin_buf.extend(data)
        bv: dict[str, Any] = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target is not None:
            bv["target"] = target
        views.append(bv)
        return len(views) - 1

    bv_pos = add_view(pos_b, 34962)
    bv_nrm = add_view(nrm_b, 34962)
    bv_tan = add_view(tan_b, 34962)
    bv_uv = add_view(uv_b, 34962)
    bv_idx = add_view(idx_b, 34963)
    bv_alb = add_view(albedo_png.read_bytes())
    bv_nim = add_view(normal_png.read_bytes())
    bv_orm = add_view(orm_png.read_bytes())

    images: list[dict[str, Any]] = [
        {"name": "albedo", "mimeType": "image/png", "bufferView": bv_alb},
        {"name": "normal", "mimeType": "image/png", "bufferView": bv_nim},
        {"name": "orm", "mimeType": "image/png", "bufferView": bv_orm},
    ]
    textures: list[dict[str, Any]] = [
        {"sampler": 0, "source": 0},
        {"sampler": 0, "source": 1},
        {"sampler": 0, "source": 2},
    ]

    optics = contract.get("optics") or {}
    aniso_tex_idx: int | None = None
    if float(optics.get("anisotropy", 0.0)) > 1e-4 and anisotropy_png is not None and anisotropy_png.is_file():
        bv_aniso = add_view(anisotropy_png.read_bytes())
        aniso_img_idx = len(images)
        images.append({"name": "anisotropy", "mimeType": "image/png", "bufferView": bv_aniso})
        aniso_tex_idx = len(textures)
        textures.append({"sampler": 0, "source": aniso_img_idx})
    mat_ext, ext_used = build_khr_material_extensions(optics, aniso_tex_idx)

    _pad4(bin_buf)

    mat_obj: dict[str, Any] = {
        "name": contract["name"],
        "pbrMetallicRoughness": {
            "baseColorTexture": {"index": 0},
            "metallicRoughnessTexture": {"index": 2},
            "metallicFactor": 1.0,
            "roughnessFactor": 1.0,
        },
        "normalTexture": {"index": 1, "scale": 1.0},
        "occlusionTexture": {"index": 2, "strength": 1.0},
        "extras": {
            "bob_material_physical": contract["physical"],
            "bob_material_optics": optics,
            "bob_material_name": contract["name"],
            "bob_zones": contract.get("zones"),
        },
    }
    if mat_ext:
        mat_obj["extensions"] = mat_ext

    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "bob-mat-cook/2.0"},
        "scene": 0,
        "scenes": [{"name": contract["name"], "nodes": [0]}],
        "nodes": [{"name": f"{contract['name']}_sphere", "mesh": 0}],
        "meshes": [{"name": f"{contract['name']}_mesh", "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TANGENT": 2, "TEXCOORD_0": 3}, "indices": 4, "material": 0}]}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
        "images": images,
        "textures": textures,
        "materials": [mat_obj],
        "accessors": [
            {"bufferView": bv_pos, "componentType": 5126, "count": vc, "type": "VEC3", "min": pmin, "max": pmax},
            {"bufferView": bv_nrm, "componentType": 5126, "count": vc, "type": "VEC3"},
            {"bufferView": bv_tan, "componentType": 5126, "count": vc, "type": "VEC4"},
            {"bufferView": bv_uv, "componentType": 5126, "count": vc, "type": "VEC2"},
            {"bufferView": bv_idx, "componentType": 5123, "count": ic, "type": "SCALAR"},
        ],
        "bufferViews": views,
        "buffers": [{"byteLength": len(bin_buf)}],
    }
    if ext_used:
        gltf["extensionsUsed"] = ext_used

    jb = bytearray(json.dumps(gltf, separators=(",", ":")).encode("utf-8"))
    _pad4(jb, 0x20)
    out_glb.write_bytes(
        struct.pack("<4sII", b"glTF", 2, 28 + len(jb) + len(bin_buf))
        + struct.pack("<II", len(jb), 0x4E4F534A)
        + bytes(jb)
        + struct.pack("<II", len(bin_buf), 0x004E4942)
        + bytes(bin_buf)
    )
    return out_glb


def validate_glb(glb_path: Path) -> dict[str, Any]:
    raw = glb_path.read_bytes()
    if len(raw) < 28:
        raise ValueError("GLB too small")
    magic, ver, tlen = struct.unpack("<4sII", raw[:12])
    if magic != b"glTF" or ver != 2 or tlen != len(raw):
        raise ValueError("Invalid GLB header")
    jlen, jtype = struct.unpack("<II", raw[12:20])
    if jtype != 0x4E4F534A or (jlen % 4) != 0:
        raise ValueError("Invalid GLB JSON chunk")
    gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    boff = 20 + jlen
    blen, btype = struct.unpack("<II", raw[boff : boff + 8])
    if btype != 0x004E4942 or (blen % 4) != 0 or boff + 8 + blen != len(raw) or gltf.get("asset", {}).get("version") != "2.0":
        raise ValueError("Invalid GLB BIN/version")
    bdata = raw[boff + 8 : boff + 8 + blen]
    for bv in gltf["bufferViews"]:
        if bv["byteOffset"] + bv["byteLength"] > len(bdata):
            raise ValueError("bufferView out of BIN bounds")
    for img in gltf["images"]:
        bv = gltf["bufferViews"][img["bufferView"]]
        if bdata[bv["byteOffset"] : bv["byteOffset"] + 8] != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"Bad PNG: {img.get('name')}")
    mat0 = gltf["materials"][0]
    if "bob_material_physical" not in mat0.get("extras", {}):
        raise ValueError("Missing extras.bob_material_physical")
    mat_ext = mat0.get("extensions", {})
    ext_used = set(gltf.get("extensionsUsed", []))
    for ename in mat_ext:
        if ename not in ext_used:
            raise ValueError(f"Extension {ename} used on material but missing from extensionsUsed")
    if "KHR_materials_anisotropy" in mat_ext and "anisotropyTexture" in mat_ext["KHR_materials_anisotropy"]:
        tidx = mat_ext["KHR_materials_anisotropy"]["anisotropyTexture"]["index"]
        if not (0 <= tidx < len(gltf["textures"])):
            raise ValueError("Invalid anisotropyTexture index")
    return gltf
