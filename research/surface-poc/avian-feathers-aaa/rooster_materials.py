#!/usr/bin/env python3
"""PBR Materials for the 3-Layer AAA Avian Feathers pipeline (Blender 5.3 Cycles)."""
from __future__ import annotations

from pathlib import Path
import bpy


def _load_tex(path: Path, colorspace: str = "Non-Color") -> bpy.types.Image:
    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = colorspace
    return img


def _set_input(node, name: str, val) -> None:
    if name in node.inputs:
        node.inputs[name].default_value = val


def build_layer1_materials() -> dict[str, bpy.types.Material]:
    """Create Layer 1 continuous PBR materials (0 cards on chest/belly/thighs)."""
    mats: dict[str, bpy.types.Material] = {}

    # 1. Body / Chest / Belly / Thighs: deep charcoal-velvet closed contour feathers +
    #    warm bronze upper-chest sheen + painted russet-copper crown/cheek micro-feathers
    m = bpy.data.materials.new("Mat_Layer1_Body_Velvet")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])

    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (48.0, 48.0, 28.0)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.feature = "F1"
    vor.inputs["Randomness"].default_value = 0.58
    nt.links.new(mp.outputs["Vector"], vor.inputs["Vector"])

    nse = nt.nodes.new("ShaderNodeTexNoise")
    nse.inputs["Scale"].default_value = 210.0
    nse.inputs["Detail"].default_value = 8.0
    nt.links.new(tc.outputs["Object"], nse.inputs["Vector"])

    ramp_z = nt.nodes.new("ShaderNodeValToRGB")
    cr = ramp_z.color_ramp
    cr.elements[0].position, cr.elements[0].color = 0.14, (0.006, 0.0055, 0.0055, 1.0)
    cr.elements[1].position, cr.elements[1].color = 0.27, (0.014, 0.012, 0.011, 1.0)
    e2 = cr.elements.new(0.32)
    e2.color = (0.085, 0.032, 0.010, 1.0)  # warm bronze upper chest
    e3 = cr.elements.new(0.385)
    e3.color = (0.24, 0.062, 0.012, 1.0)  # deep burnt-copper crown/cheeks
    nt.links.new(sep.outputs["Z"], ramp_z.inputs["Fac"])

    mix_c = nt.nodes.new("ShaderNodeMix")
    mix_c.data_type, mix_c.blend_type = "RGBA", "MULTIPLY"
    mix_c.inputs["Factor"].default_value = 0.42
    nt.links.new(ramp_z.outputs["Color"], mix_c.inputs["A"])
    vr = nt.nodes.new("ShaderNodeValToRGB")
    vr.color_ramp.elements[0].position, vr.color_ramp.elements[0].color = 0.0, (0.58, 0.58, 0.58, 1.0)
    vr.color_ramp.elements[1].position, vr.color_ramp.elements[1].color = 0.85, (1.0, 1.0, 1.0, 1.0)
    nt.links.new(vor.outputs["Distance"], vr.inputs["Fac"])
    nt.links.new(vr.outputs["Color"], mix_c.inputs["B"])
    nt.links.new(mix_c.outputs["Result"], bsdf.inputs["Base Color"])

    math_b = nt.nodes.new("ShaderNodeMath")
    math_b.operation = "MULTIPLY_ADD"
    math_b.inputs[1].default_value = 0.72
    nt.links.new(vor.outputs["Distance"], math_b.inputs[0])
    nt.links.new(nse.outputs["Fac"], math_b.inputs[2])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.30
    bump.inputs["Distance"].default_value = 0.0022
    nt.links.new(math_b.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    _set_input(bsdf, "Roughness", 0.68)
    _set_input(bsdf, "Specular IOR Level", 0.20)
    _set_input(bsdf, "Sheen Weight", 0.22)
    _set_input(bsdf, "Sheen Roughness", 0.55)
    _set_input(bsdf, "Sheen Tint", (0.12, 0.07, 0.035, 1.0))
    _set_input(bsdf, "Anisotropic", 0.35)
    mats["body"] = m

    # 2. Vascular Comb & Wattles (fine pebbled crimson skin + realistic SSS)
    mc = bpy.data.materials.new("Mat_Comb_Wattles")
    mc.use_nodes = True
    nt = mc.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    _set_input(bsdf, "Base Color", (0.50, 0.018, 0.022, 1.0))
    _set_input(bsdf, "Roughness", 0.38)
    _set_input(bsdf, "Subsurface Weight", 0.36)
    _set_input(bsdf, "Subsurface Scale", 0.005)
    _set_input(bsdf, "Subsurface Radius", (1.0, 0.16, 0.09))
    _set_input(bsdf, "Coat Weight", 0.18)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    v1 = nt.nodes.new("ShaderNodeTexVoronoi")
    v1.inputs["Scale"].default_value = 420.0
    nt.links.new(tc.outputs["Object"], v1.inputs["Vector"])
    bp = nt.nodes.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.18
    bp.inputs["Distance"].default_value = 0.0006
    nt.links.new(v1.outputs["Distance"], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], bsdf.inputs["Normal"])
    mats["comb"] = mc

    # 3. Beak Horn
    mb = bpy.data.materials.new("Mat_Beak_Horn")
    mb.use_nodes = True
    bsdf = mb.node_tree.nodes["Principled BSDF"]
    _set_input(bsdf, "Base Color", (0.46, 0.33, 0.18, 1.0))
    _set_input(bsdf, "Roughness", 0.30)
    _set_input(bsdf, "Coat Weight", 0.25)
    mats["beak"] = mb

    # 4. Amber Eye with dark black pupil center via LayerWeight Facing
    me = bpy.data.materials.new("Mat_Eye_Amber")
    me.use_nodes = True
    nt = me.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.35
    er = nt.nodes.new("ShaderNodeValToRGB")
    er.color_ramp.elements[0].position, er.color_ramp.elements[0].color = 0.0, (0.004, 0.004, 0.004, 1.0)
    er.color_ramp.elements[1].position, er.color_ramp.elements[1].color = 0.26, (0.58, 0.19, 0.015, 1.0)
    e_out = er.color_ramp.elements.new(0.75)
    e_out.color = (0.14, 0.035, 0.008, 1.0)
    nt.links.new(lw.outputs["Facing"], er.inputs["Fac"])
    nt.links.new(er.outputs["Color"], bsdf.inputs["Base Color"])
    _set_input(bsdf, "Roughness", 0.03)
    _set_input(bsdf, "Coat Weight", 1.0)
    _set_input(bsdf, "Coat Roughness", 0.02)
    mats["eye"] = me

    # 5. Avian Podotheca (straw-beige scaled shanks + dark creases + claws)
    mpod = bpy.data.materials.new("Mat_Avian_Podotheca")
    mpod.use_nodes = True
    nt = mpod.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    _set_input(bsdf, "Base Color", (0.50, 0.34, 0.15, 1.0))
    _set_input(bsdf, "Roughness", 0.54)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    v2 = nt.nodes.new("ShaderNodeTexVoronoi")
    v2.inputs["Scale"].default_value = 110.0
    nt.links.new(tc.outputs["Object"], v2.inputs["Vector"])
    bp = nt.nodes.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.25
    bp.inputs["Distance"].default_value = 0.0009
    nt.links.new(v2.outputs["Distance"], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], bsdf.inputs["Normal"])
    mats["podotheca"] = mpod

    m_crease = bpy.data.materials.new("Mat_Podotheca_Crease")
    m_crease.use_nodes = True
    _set_input(m_crease.node_tree.nodes["Principled BSDF"], "Base Color", (0.20, 0.12, 0.055, 1.0))
    _set_input(m_crease.node_tree.nodes["Principled BSDF"], "Roughness", 0.68)
    mats["podotheca_crease"] = m_crease

    m_claw = bpy.data.materials.new("Mat_Claw_Horn")
    m_claw.use_nodes = True
    _set_input(m_claw.node_tree.nodes["Principled BSDF"], "Base Color", (0.34, 0.25, 0.14, 1.0))
    _set_input(m_claw.node_tree.nodes["Principled BSDF"], "Roughness", 0.34)
    mats["claw"] = m_claw
    return mats


def build_atlas_feather_materials(atlas_dir: Path) -> dict[str, bpy.types.Material]:
    """Create Layer 2 & Layer 3 PBR materials wired to all 5 2K Atlas maps."""
    img_alb = _load_tex(atlas_dir / "feather_clump_albedo.png", "sRGB")
    img_nrm = _load_tex(atlas_dir / "feather_clump_normal.png", "Non-Color")
    img_alp = _load_tex(atlas_dir / "feather_clump_alpha.png", "Non-Color")
    img_ao = _load_tex(atlas_dir / "feather_clump_ao.png", "Non-Color")
    img_thk = _load_tex(atlas_dir / "feather_clump_thickness.png", "Non-Color")

    def make_feather_mat(
        name: str, rough: float, aniso: float, coat: float, sss_str: float,
        iridescent: bool = False, trans_boost: float = 0.22, sat_boost: float = 1.0, val_scale: float = 1.0,
    ) -> bpy.types.Material:
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

        t_alb, t_nrm, t_alp, t_ao, t_thk = (nt.nodes.new("ShaderNodeTexImage") for _ in range(5))
        t_alb.image, t_nrm.image, t_alp.image, t_ao.image, t_thk.image = img_alb, img_nrm, img_alp, img_ao, img_thk

        hsv = nt.nodes.new("ShaderNodeHueSaturation")
        hsv.inputs["Saturation"].default_value = sat_boost
        hsv.inputs["Value"].default_value = val_scale
        nt.links.new(t_alb.outputs["Color"], hsv.inputs["Color"])

        mix_ao = nt.nodes.new("ShaderNodeMix")
        mix_ao.data_type, mix_ao.blend_type = "RGBA", "MULTIPLY"
        mix_ao.inputs["Factor"].default_value = 0.88
        nt.links.new(hsv.outputs["Color"], mix_ao.inputs["A"])
        nt.links.new(t_ao.outputs["Color"], mix_ao.inputs["B"])
        base_out = mix_ao.outputs["Result"]

        if iridescent:
            # Deep obsidian-velvet base + subtle emerald/petrol view-dependent iridescence (0 gray washout!)
            lw = nt.nodes.new("ShaderNodeLayerWeight")
            lw.inputs["Blend"].default_value = 0.32
            ramp = nt.nodes.new("ShaderNodeValToRGB")
            cr = ramp.color_ramp
            cr.elements[0].position, cr.elements[0].color = 0.12, (0.004, 0.006, 0.007, 1.0)
            cr.elements[1].position, cr.elements[1].color = 0.56, (0.012, 0.095, 0.062, 1.0)
            e_rim = cr.elements.new(0.86)
            e_rim.color = (0.010, 0.068, 0.115, 1.0)
            nt.links.new(lw.outputs["Facing"], ramp.inputs["Fac"])
            mix_ir = nt.nodes.new("ShaderNodeMix")
            mix_ir.data_type, mix_ir.blend_type = "RGBA", "ADD"
            mix_ir.inputs["Factor"].default_value = 0.45
            nt.links.new(base_out, mix_ir.inputs["A"])
            nt.links.new(ramp.outputs["Color"], mix_ir.inputs["B"])
            base_out = mix_ir.outputs["Result"]
            nt.links.new(ramp.outputs["Color"], bsdf.inputs["Coat Tint"])

        nt.links.new(base_out, bsdf.inputs["Base Color"])
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = 1.35 if iridescent else 0.92
        nt.links.new(t_nrm.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
        nt.links.new(t_alp.outputs["Color"], bsdf.inputs["Alpha"])

        inv_thk = nt.nodes.new("ShaderNodeMapRange")
        inv_thk.inputs["To Min"].default_value = sss_str
        inv_thk.inputs["To Max"].default_value = 0.02
        nt.links.new(t_thk.outputs["Color"], inv_thk.inputs["Value"])
        nt.links.new(inv_thk.outputs["Result"], bsdf.inputs["Subsurface Weight"])

        _set_input(bsdf, "Roughness", rough)
        _set_input(bsdf, "Specular IOR Level", 0.28 if iridescent else 0.42)
        _set_input(bsdf, "Anisotropic", aniso)
        _set_input(bsdf, "Coat Weight", coat)
        _set_input(bsdf, "Coat Roughness", 0.32 if iridescent else 0.24)
        _set_input(bsdf, "Sheen Weight", 0.16)
        _set_input(bsdf, "Sheen Tint", (0.04, 0.18, 0.12, 1.0) if iridescent else (0.95, 0.55, 0.18, 1.0))
        _set_input(bsdf, "Subsurface Scale", 0.007)
        _set_input(bsdf, "Subsurface Radius", (1.0, 0.45, 0.12))

        tr = nt.nodes.new("ShaderNodeBsdfTranslucent")
        nt.links.new(hsv.outputs["Color"], tr.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], tr.inputs["Normal"])
        m_tr = nt.nodes.new("ShaderNodeMath")
        m_tr.operation = "MULTIPLY"
        m_tr.inputs[1].default_value = trans_boost
        nt.links.new(inv_thk.outputs["Result"], m_tr.inputs[0])
        mix_sh = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(m_tr.outputs["Value"], mix_sh.inputs["Fac"])
        nt.links.new(bsdf.outputs["BSDF"], mix_sh.inputs[1])
        nt.links.new(tr.outputs["BSDF"], mix_sh.inputs[2])
        tp = nt.nodes.new("ShaderNodeBsdfTransparent")
        mix_al = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(t_alp.outputs["Color"], mix_al.inputs["Fac"])
        nt.links.new(tp.outputs["BSDF"], mix_al.inputs[1])
        nt.links.new(mix_sh.outputs["Shader"], mix_al.inputs[2])
        nt.links.new(mix_al.outputs["Shader"], out.inputs["Surface"])
        return mat

    return {
        "hackle": make_feather_mat("Mat_Atlas_Hackles_Silky", 0.36, 0.68, 0.10, 0.78, False, 0.48, 1.26, 0.76),
        "saddle": make_feather_mat("Mat_Atlas_Saddle_Silky", 0.38, 0.64, 0.10, 0.74, False, 0.46, 1.28, 0.70),
        "wing_bow": make_feather_mat("Mat_Atlas_WingBow", 0.40, 0.46, 0.16, 0.32, False, 0.16, 1.20, 0.72),
        "wing_bar": make_feather_mat("Mat_Atlas_WingBar_Teal", 0.32, 0.56, 0.24, 0.22, True, 0.10, 1.15, 0.68),
        "flight": make_feather_mat("Mat_Atlas_Flight_Primary", 0.44, 0.38, 0.08, 0.28, False, 0.16, 1.18, 0.76),
        "sickle": make_feather_mat("Mat_Atlas_Tail_Iridescent", 0.36, 0.62, 0.14, 0.34, True, 0.20, 1.25, 0.42),
    }


def assign_all_materials(
    base_meshes: dict[str, bpy.types.Object],
    l2_objs: dict[str, bpy.types.Object],
    l3_objs: dict[str, bpy.types.Object],
    atlas_dir: Path,
) -> None:
    l1, lat = build_layer1_materials(), build_atlas_feather_materials(atlas_dir)

    def set_mat(obj: bpy.types.Object, mat: bpy.types.Material) -> None:
        obj.data.materials.clear()
        obj.data.materials.append(mat)

    for name, obj in base_meshes.items():
        if name in ("body", "wing_core_l", "wing_core_r", "tail_core"):
            set_mat(obj, l1["body"])
        elif name in ("head_comb_wattles", "head_eyelids"):
            set_mat(obj, l1["comb"])
        elif name.startswith("head_beak"):
            set_mat(obj, l1["beak"])
        elif name == "head_eyes":
            set_mat(obj, l1["eye"])
        elif "claws" in name:
            set_mat(obj, l1["claw"])
        elif "creases" in name:
            set_mat(obj, l1["podotheca_crease"])
        elif name.startswith("leg_"):
            set_mat(obj, l1["podotheca"])

    set_mat(l2_objs["layer2_neck_hackles"], lat["hackle"])
    set_mat(l2_objs["layer2_saddle"], lat["saddle"])
    set_mat(l2_objs["layer2_wing_bow"], lat["wing_bow"])
    set_mat(l2_objs["layer2_wing_bar"], lat["wing_bar"])
    set_mat(l3_objs["layer3_wing_flight"], lat["flight"])
    set_mat(l3_objs["layer3_tail_sickles"], lat["sickle"])
