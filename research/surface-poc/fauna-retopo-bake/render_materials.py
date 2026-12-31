#!/usr/bin/env python3
"""Cycles PBR optical shader builder and glTF 2.0 KHR extension patcher for 435K Rooster."""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import bpy


def build_cycles_pbr_material(
    name: str,
    tex_dir: Path,
    mode: str = "plumage",
) -> bpy.types.Material:
    """Build Cycles Principled BSDF sharing the single 2K PBR lookdev atlas with optical layers."""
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

    if "Anisotropic" in bsdf.inputs:
        nt.links.new(sep_ani.outputs["Blue"], bsdf.inputs["Anisotropic"])
        bsdf.inputs["Anisotropic Rotation"].default_value = 0.25

    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.14
        bsdf.inputs["Sheen Roughness"].default_value = 0.55
        if "Sheen Tint" in bsdf.inputs:
            nt.links.new(t_alb.outputs["Color"], bsdf.inputs["Sheen Tint"])

    if "Coat Weight" in bsdf.inputs:
        nt.links.new(sep_opt.outputs["Green"], bsdf.inputs["Coat Weight"])
        bsdf.inputs["Coat Roughness"].default_value = 0.04 if mode == "eye" else 0.24

    if "Subsurface Weight" in bsdf.inputs:
        mul_sss = nt.nodes.new("ShaderNodeMath")
        mul_sss.operation = "MULTIPLY"
        mul_sss.inputs[1].default_value = 0.22
        nt.links.new(sep_opt.outputs["Blue"], mul_sss.inputs[0])
        nt.links.new(mul_sss.outputs["Value"], bsdf.inputs["Subsurface Weight"])
        bsdf.inputs["Subsurface Scale"].default_value = 0.012
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.20, 0.12)

    # Smooth texture-gated grazing iridescence (black face-on, emerald/petrol at grazing!)
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.28
    iramp = nt.nodes.new("ShaderNodeValToRGB")
    iramp.color_ramp.elements[0].position = 0.12
    iramp.color_ramp.elements[0].color = (0.015, 0.07, 0.06, 1.0)
    e1 = iramp.color_ramp.elements.new(0.54)
    e1.color = (0.04, 0.34, 0.24, 1.0)
    iramp.color_ramp.elements[1].position = 0.88
    iramp.color_ramp.elements[1].color = (0.05, 0.22, 0.36, 1.0)
    gloss = nt.nodes.new("ShaderNodeBsdfGlossy")
    gloss.inputs["Roughness"].default_value = 0.44
    nt.links.new(lw.outputs["Facing"], iramp.inputs["Fac"])
    nt.links.new(iramp.outputs["Color"], gloss.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], gloss.inputs["Normal"])

    mul_f = nt.nodes.new("ShaderNodeMath")
    mul_f.operation = "MULTIPLY"
    nt.links.new(sep_opt.outputs["Red"], mul_f.inputs[0])
    nt.links.new(lw.outputs["Facing"], mul_f.inputs[1])
    mul_ir = nt.nodes.new("ShaderNodeMath")
    mul_ir.operation = "MULTIPLY"
    mul_ir.inputs[1].default_value = 0.28
    nt.links.new(mul_f.outputs["Value"], mul_ir.inputs[0])

    mix_s = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(mul_ir.outputs["Value"], mix_s.inputs["Fac"])
    nt.links.new(bsdf.outputs["BSDF"], mix_s.inputs[1])
    nt.links.new(gloss.outputs["BSDF"], mix_s.inputs[2])
    nt.links.new(mix_s.outputs["Shader"], out.inputs["Surface"])
    return mat


def assign_anatomical_material_slots(obj: bpy.types.Object, tex_dir: Path) -> None:
    """Assign 4 clean material slots sharing the single 2K UV atlas (0 seam artifacts)."""
    m_plumage = build_cycles_pbr_material("Mat_Rooster_Plumage", tex_dir, mode="plumage")
    m_irid = build_cycles_pbr_material("Mat_Rooster_Tail_WingBar", tex_dir, mode="irid")
    m_eye = build_cycles_pbr_material("Mat_Rooster_Eye_Cornea", tex_dir, mode="eye")
    m_skin = build_cycles_pbr_material("Mat_Rooster_Skin_Beak_Legs", tex_dir, mode="skin_horn")

    me = obj.data
    me.materials.clear()
    for m in (m_plumage, m_irid, m_eye, m_skin):
        me.materials.append(m)

    for p in me.polygons:
        c = p.center
        x, y, z = c.x, c.y, c.z
        dy_h = abs(y - (-0.038))
        d_eye = math.hypot((x - 0.516) / 0.021, (z - 1.394) / 0.019)
        on_side = (y < -0.058) or (y > -0.018)
        if d_eye < 1.05 and on_side and x < 0.555:
            p.material_index = 2
        elif (
            z < 0.36
            or (z > 1.430 and x > 0.33)
            or (x > 0.468 and 1.19 < z < 1.425 and dy_h < 0.092)
        ):
            p.material_index = 3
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
            exts["KHR_materials_anisotropy"] = {"anisotropyStrength": 0.72, "anisotropyRotation": 0.4}
            exts["KHR_materials_sheen"] = {"sheenColorFactor": [0.42, 0.34, 0.24], "sheenRoughnessFactor": 0.55}
            ext_used.update(["KHR_materials_anisotropy", "KHR_materials_sheen"])
        elif "Tail_WingBar" in mname:
            exts["KHR_materials_anisotropy"] = {"anisotropyStrength": 0.85, "anisotropyRotation": 0.4}
            exts["KHR_materials_sheen"] = {"sheenColorFactor": [0.18, 0.42, 0.36], "sheenRoughnessFactor": 0.42}
            exts["KHR_materials_iridescence"] = {
                "iridescenceFactor": 0.85,
                "iridescenceIor": 1.58,
                "iridescenceThicknessMinimum": 240.0,
                "iridescenceThicknessMaximum": 520.0,
            }
            ext_used.update(["KHR_materials_anisotropy", "KHR_materials_sheen", "KHR_materials_iridescence"])
        elif "Eye_Cornea" in mname:
            exts["KHR_materials_clearcoat"] = {"clearcoatFactor": 1.0, "clearcoatRoughnessFactor": 0.03}
            ext_used.add("KHR_materials_clearcoat")
        elif "Skin_Beak_Legs" in mname:
            exts["KHR_materials_clearcoat"] = {"clearcoatFactor": 0.22, "clearcoatRoughnessFactor": 0.26}
            exts["KHR_materials_sheen"] = {"sheenColorFactor": [0.45, 0.16, 0.14], "sheenRoughnessFactor": 0.58}
            ext_used.update(["KHR_materials_clearcoat", "KHR_materials_sheen"])

    gltf["extensionsUsed"] = sorted(ext_used)
    j_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    pad = (4 - (len(j_bytes) % 4)) % 4
    j_bytes += b" " * pad
    total_len = 12 + 8 + len(j_bytes) + len(bin_chunk)
    out = struct.pack("<III", magic, version, total_len) + struct.pack("<II", len(j_bytes), j_type) + j_bytes + bin_chunk
    glb_path.write_bytes(out)
    return gltf["extensionsUsed"]
