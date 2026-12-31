#!/usr/bin/env python3
"""Anti-Massinha Cycles PBR Shaders, 3D Geometric Eyeballs & glTF KHR Extension Patcher."""
from __future__ import annotations

import json
import math
import struct
import zlib
from pathlib import Path

import bpy
import numpy as np


def _write_iris_png_512(out_path: Path) -> Path:
    """Generate a razor-sharp 512x512 fibrous amber-orange iris + jet-black pupil PNG."""
    res = 512
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    # UV sphere front pole mapped around (u=0.5, v=0.5)
    dx = (xx / res - 0.5) * 2.0
    dy = (yy / res - 0.5) * 2.0
    r = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)

    # Radial stromal fibers + subtle concentric collarette ring
    fibers = (
        0.55 * np.sin(ang * 48.0 + 2.2 * np.sin(r * 14.0))
        + 0.30 * np.sin(ang * 97.0 - r * 18.0)
        + 0.15 * np.cos(ang * 23.0 + 1.1)
    )
    fibers = np.clip(0.5 + 0.42 * fibers, 0.0, 1.0)
    collarette = np.exp(-(((r - 0.40) / 0.08) ** 2))
    limbal = np.clip((r - 0.72) / 0.20, 0.0, 1.0)
    pupil = 1.0 - np.clip((r - 0.30) / 0.045, 0.0, 1.0)

    # Rich deep amber-orange iris (1:1 with heritage_rooster_ref photo!)
    iris_r = np.clip((0.76 + 0.20 * fibers + 0.14 * collarette) * (1.0 - 0.72 * limbal), 0.0, 1.0)
    iris_g = np.clip((0.30 + 0.16 * fibers + 0.12 * collarette) * (1.0 - 0.80 * limbal), 0.0, 1.0)
    iris_b = np.clip((0.03 + 0.03 * fibers) * (1.0 - 0.85 * limbal), 0.0, 1.0)

    # Dark sclera beyond iris rim (r > 0.94)
    sclera = np.clip((r - 0.92) / 0.06, 0.0, 1.0)
    col_r = iris_r * (1.0 - pupil) * (1.0 - sclera) + 0.06 * sclera
    col_g = iris_g * (1.0 - pupil) * (1.0 - sclera) + 0.03 * sclera
    col_b = iris_b * (1.0 - pupil) * (1.0 - sclera) + 0.02 * sclera

    rgba = np.stack([col_r, col_g, col_b, np.ones_like(col_r)], axis=-1)
    u8 = np.clip(np.rint(rgba * 255.0), 0, 255).astype(np.uint8)
    raw_rows = np.concatenate([np.zeros((res, 1), dtype=np.uint8), u8.reshape((res, res * 4))], axis=1)
    comp = zlib.compress(raw_rows.tobytes(), level=6)

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", res, res, 8, 6, 0, 0, 0)
    out_path.write_bytes(b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", comp) + _chunk(b"IEND", b""))
    return out_path


def add_3d_eyeballs(rooster_obj: bpy.types.Object, tex_dir: Path) -> list[bpy.types.Object]:
    """Create 2 geometric 3D eyeballs nestled into the left & right orbits (ONLY glossy surface!)."""
    iris_png = _write_iris_png_512(tex_dir / "eye_iris_512.png")
    mat = bpy.data.materials.new(name="Mat_Rooster_Eye_3D")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    tex = nt.nodes.new("ShaderNodeTexImage")
    img = bpy.data.images.load(str(iris_png), check_existing=False)
    img.colorspace_settings.name = "sRGB"
    tex.image = img
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.04
    bsdf.inputs["IOR"].default_value = 1.45
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 1.0
        bsdf.inputs["Coat Roughness"].default_value = 0.02
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    eyes: list[bpy.types.Object] = []
    # Exact 3D orbital centers on the normalized 45K rooster skull (right = -Y, left = +Y)
    specs = (
        ("Rooster_Eye_R", (0.515, -0.086, 1.394), -1.0),
        ("Rooster_Eye_L", (0.515, +0.010, 1.394), +1.0),
    )
    for name, loc, y_sign in specs:
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=0.0155, location=loc)
        eye = bpy.context.active_object
        eye.name = name
        eye.data.name = f"{name}_Mesh"
        eye.data.polygons.foreach_set("use_smooth", [True] * len(eye.data.polygons))
        # Planar frontal UV projection facing outward along y_sign so iris faces outward cleanly!
        me = eye.data
        uv_layer = me.uv_layers.active
        for poly in me.polygons:
            for li in poly.loop_indices:
                v = me.vertices[me.loops[li].vertex_index].co
                # Front hemisphere faces y_sign; map X,Z onto [0,1]x[0,1] centered at (0.5, 0.5)
                if v.y * y_sign > -0.002:
                    u = 0.5 + (v.x / 0.0155) * 0.48
                    w = 0.5 + (v.z / 0.0155) * 0.48
                else:
                    u, w = 0.02, 0.02  # dark back sclera
                uv_layer.data[li].uv = (max(0.0, min(1.0, u)), max(0.0, min(1.0, w)))
        eye.data.materials.clear()
        eye.data.materials.append(mat)
        eye.parent = rooster_obj
        eyes.append(eye)
    return eyes


def build_cycles_pbr_material(
    name: str,
    tex_dir: Path,
    mode: str = "plumage",
) -> bpy.types.Material:
    """Build anti-massinha Cycles Principled BSDF (ZERO porcelain specular, Clearcoat=0 on feathers)."""
    mat = bpy.data.materials.new(name=name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    def _load_tex(fname: str, colorspace: str) -> bpy.types.Node:
        node = nt.nodes.new("ShaderNodeTexImage")
        img = bpy.data.images.load(str(tex_dir / fname), check_existing=True)
        img.colorspace_settings.name = colorspace
        node.image = img
        return node

    t_alb = _load_tex("albedo_2k.png", "sRGB")
    t_nrm = _load_tex("normal_2k.png", "Non-Color")
    t_orm = _load_tex("orm_2k.png", "Non-Color")
    t_ani = _load_tex("anisotropy_2k.png", "Non-Color")
    t_opt = _load_tex("optics_mask_2k.png", "Non-Color")

    sep_orm = nt.nodes.new("ShaderNodeSeparateColor")
    sep_ani = nt.nodes.new("ShaderNodeSeparateColor")
    sep_opt = nt.nodes.new("ShaderNodeSeparateColor")
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.inputs["Strength"].default_value = 1.0

    nt.links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(t_nrm.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(t_orm.outputs["Color"], sep_orm.inputs["Color"])
    nt.links.new(sep_orm.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(sep_orm.outputs["Blue"], bsdf.inputs["Metallic"])

    nt.links.new(t_ani.outputs["Color"], sep_ani.inputs["Color"])
    nt.links.new(t_opt.outputs["Color"], sep_opt.inputs["Color"])

    # Kill porcelain/glazed clay Fresnel reflection!
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.24

    if "Anisotropic" in bsdf.inputs:
        nt.links.new(sep_ani.outputs["Blue"], bsdf.inputs["Anisotropic"])
        bsdf.inputs["Anisotropic Rotation"].default_value = 0.25

    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.25
        bsdf.inputs["Sheen Roughness"].default_value = 0.62
        if "Sheen Tint" in bsdf.inputs:
            nt.links.new(t_alb.outputs["Color"], bsdf.inputs["Sheen Tint"])

    if "Coat Weight" in bsdf.inputs:
        # Clearcoat = 0.0 on ALL feathers & comb; only subtle 0.12 on beak via optics_mask.G
        nt.links.new(sep_opt.outputs["Green"], bsdf.inputs["Coat Weight"])
        bsdf.inputs["Coat Roughness"].default_value = 0.28

    if "Subsurface Weight" in bsdf.inputs:
        mul_sss = nt.nodes.new("ShaderNodeMath")
        mul_sss.operation = "MULTIPLY"
        mul_sss.inputs[1].default_value = 0.16
        nt.links.new(sep_opt.outputs["Blue"], mul_sss.inputs[0])
        nt.links.new(mul_sss.outputs["Value"], bsdf.inputs["Subsurface Weight"])
        bsdf.inputs["Subsurface Scale"].default_value = 0.010
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.20, 0.12)

    # Subtle matte-silky emerald/petrol grazing iridescence on tail & wing bar (NO wet piche shine!)
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.22
    iramp = nt.nodes.new("ShaderNodeValToRGB")
    iramp.color_ramp.elements[0].position = 0.18
    iramp.color_ramp.elements[0].color = (0.015, 0.06, 0.05, 1.0)
    e1 = iramp.color_ramp.elements.new(0.56)
    e1.color = (0.035, 0.28, 0.20, 1.0)
    iramp.color_ramp.elements[1].position = 0.88
    iramp.color_ramp.elements[1].color = (0.04, 0.18, 0.30, 1.0)
    gloss = nt.nodes.new("ShaderNodeBsdfGlossy")
    gloss.inputs["Roughness"].default_value = 0.50
    nt.links.new(lw.outputs["Facing"], iramp.inputs["Fac"])
    nt.links.new(iramp.outputs["Color"], gloss.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], gloss.inputs["Normal"])

    mul_f = nt.nodes.new("ShaderNodeMath")
    mul_f.operation = "MULTIPLY"
    nt.links.new(sep_opt.outputs["Red"], mul_f.inputs[0])
    nt.links.new(lw.outputs["Facing"], mul_f.inputs[1])
    mul_ir = nt.nodes.new("ShaderNodeMath")
    mul_ir.operation = "MULTIPLY"
    mul_ir.inputs[1].default_value = 0.18
    nt.links.new(mul_f.outputs["Value"], mul_ir.inputs[0])

    mix_s = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(mul_ir.outputs["Value"], mix_s.inputs["Fac"])
    nt.links.new(bsdf.outputs["BSDF"], mix_s.inputs[1])
    nt.links.new(gloss.outputs["BSDF"], mix_s.inputs[2])
    nt.links.new(mix_s.outputs["Shader"], out.inputs["Surface"])
    return mat


def assign_anatomical_material_slots(obj: bpy.types.Object, tex_dir: Path) -> None:
    """Assign clean material slots sharing the single 4K UV atlas (0 seam artifacts)."""
    m_plumage = build_cycles_pbr_material("Mat_Rooster_Plumage", tex_dir, mode="plumage")
    m_irid = build_cycles_pbr_material("Mat_Rooster_Tail_WingBar", tex_dir, mode="irid")
    m_skin = build_cycles_pbr_material("Mat_Rooster_Skin_Beak_Legs", tex_dir, mode="skin_horn")

    me = obj.data
    me.materials.clear()
    for m in (m_plumage, m_irid, m_skin):
        me.materials.append(m)

    for p in me.polygons:
        c = p.center
        x, y, z = c.x, c.y, c.z
        dy_h = abs(y - (-0.038))
        if (
            z < 0.36
            or (z > 1.430 and x > 0.33)
            or (x > 0.468 and 1.19 < z < 1.425 and dy_h < 0.092)
        ):
            p.material_index = 2
        elif (x < -0.15 and z > 0.52) or (
            abs(y - (-0.022)) > 0.14 and -0.14 < x < 0.20 and 0.675 < (z - 0.22 * (x - 0.04)) < 0.775
        ):
            p.material_index = 1
        else:
            p.material_index = 0
    me.update()


def patch_glb_khr_extensions(glb_path: Path) -> list[str]:
    """Ensure KHR_materials_{anisotropy,sheen,iridescence,clearcoat} are declared in GLB."""
    raw = glb_path.read_bytes()
    magic, version, _ = struct.unpack("<III", raw[:12])
    if magic != 0x46546C67:
        raise RuntimeError("Invalid GLB magic")
    j_len, j_type = struct.unpack("<II", raw[12:20])
    gltf = json.loads(raw[20 : 20 + j_len].decode("utf-8"))
    bin_chunk = raw[20 + j_len :]

    ext_used = set(gltf.get("extensionsUsed", []))
    for mat in gltf.get("materials", []):
        mname = mat.get("name", "")
        exts = mat.setdefault("extensions", {})
        if "Plumage" in mname:
            exts["KHR_materials_anisotropy"] = {"anisotropyStrength": 0.70, "anisotropyRotation": 0.4}
            exts["KHR_materials_sheen"] = {"sheenColorFactor": [0.45, 0.35, 0.24], "sheenRoughnessFactor": 0.62}
            ext_used.update(["KHR_materials_anisotropy", "KHR_materials_sheen"])
        elif "Tail_WingBar" in mname:
            exts["KHR_materials_anisotropy"] = {"anisotropyStrength": 0.75, "anisotropyRotation": 0.4}
            exts["KHR_materials_sheen"] = {"sheenColorFactor": [0.16, 0.38, 0.32], "sheenRoughnessFactor": 0.50}
            exts["KHR_materials_iridescence"] = {
                "iridescenceFactor": 0.65,
                "iridescenceIor": 1.54,
                "iridescenceThicknessMinimum": 240.0,
                "iridescenceThicknessMaximum": 510.0,
            }
            ext_used.update(["KHR_materials_anisotropy", "KHR_materials_sheen", "KHR_materials_iridescence"])
        elif "Eye_3D" in mname:
            exts["KHR_materials_clearcoat"] = {"clearcoatFactor": 1.0, "clearcoatRoughnessFactor": 0.02}
            ext_used.add("KHR_materials_clearcoat")
        elif "Skin_Beak_Legs" in mname:
            exts["KHR_materials_sheen"] = {"sheenColorFactor": [0.42, 0.14, 0.12], "sheenRoughnessFactor": 0.64}
            ext_used.add("KHR_materials_sheen")

    gltf["extensionsUsed"] = sorted(ext_used)
    j_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    pad = (4 - (len(j_bytes) % 4)) % 4
    j_bytes += b" " * pad
    total_len = 12 + 8 + len(j_bytes) + len(bin_chunk)
    out = struct.pack("<III", magic, version, total_len) + struct.pack("<II", len(j_bytes), j_type) + j_bytes + bin_chunk
    glb_path.write_bytes(out)
    return gltf["extensionsUsed"]
