#!/usr/bin/env python3
"""Headless Blender 5.3 generator for canonical avian PBR GLB (plumb.fauna_asset.v1).

Usage:
  /opt/homebrew/bin/blender --background --factory-startup \
    --python research/fauna-base/build_avian_base.py -- \
    --variant rooster --res 512 --out /tmp/bob-runs/avian/rooster_pr111.glb
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import sys
from pathlib import Path
from typing import Any

import bpy

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from avian_materials import (
    ZONE_IDS,
    build_khr_extensions_for_mat,
    cook_avian_zone_maps,
    get_gltf_base_color_factors,
    get_normal_strength,
)
from avian_mesh import MAT_NAMES, PartSpec, build_all_avian_parts
from avian_rig import JOINT_LIMITS_DEG, add_morph_targets, assign_anatomical_weights, build_animations, build_armature

PHYSICAL_PROFILE: dict[str, object] = {
    "friction": 0.42,
    "density_kg_m3": 320.0,
    "elasticity": 0.56,
    "acoustic": "organic_feathered_avian",
}


def _load_packed_img(name: str, path: Path, colorspace: str) -> bpy.types.Image:
    img = bpy.data.images.load(str(path))
    img.name = name
    img.colorspace_settings.name = colorspace
    img.pack()
    return img


def build_materials(cooked: dict[str, dict[str, Any]], variant: str) -> list[bpy.types.Material]:
    """Create the 7 canonical PBR materials wired directly to mat_cook.py baked maps."""
    mats: list[bpy.types.Material] = []
    for name in MAT_NAMES:
        c = cooked[name]
        mat = bpy.data.materials.new(name=name)
        mat["bob_material_zone"] = ZONE_IDS[name]
        mat["bob_material_physical"] = c["physical"]
        nt = mat.node_tree
        bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")

        tex_alb = nt.nodes.new("ShaderNodeTexImage")
        tex_alb.image = _load_packed_img(f"{variant}_{name}_albedo", c["albedo"], "sRGB")
        nt.links.new(tex_alb.outputs["Color"], bsdf.inputs["Base Color"])

        tex_orm = nt.nodes.new("ShaderNodeTexImage")
        tex_orm.image = _load_packed_img(f"{variant}_{name}_orm", c["orm"], "Non-Color")
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(tex_orm.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

        tex_nrm = nt.nodes.new("ShaderNodeTexImage")
        tex_nrm.image = _load_packed_img(f"{variant}_{name}_normal", c["normal"], "Non-Color")
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = get_normal_strength(name)
        nt.links.new(tex_nrm.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
        mats.append(mat)
    return mats


def _assign_part_uvs(parts: list[PartSpec], variant: str = "rooster") -> None:
    """Assign anatomical full-[0.01, 0.99] UV0 per material zone obeying plumb-material-binding."""
    neck_cy = -0.118 if variant == "hen" else -0.138
    for p in parts:
        mesh = p.obj.data
        uv_layer = mesh.uv_layers.new(name="UVMap")
        xs = [v.co.x for v in mesh.vertices]
        ys = [v.co.y for v in mesh.vertices]
        zs = [v.co.z for v in mesh.vertices]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        min_z, max_z = min(zs), max(zs)
        dx = max(max_x - min_x, 1e-5)
        dy = max(max_y - min_y, 1e-5)
        dz = max(max_z - min_z, 1e-5)
        cx, cy, cz = 0.5 * (min_x + max_x), 0.5 * (min_y + max_y), 0.5 * (min_z + max_z)

        # For leaning tarsus, compute top & bottom centerline Y so U=0.5 stays strictly on front!
        y_top = sum(v.co.y for v in mesh.vertices if v.co.z > max_z - 0.15 * dz) / max(1, sum(1 for v in mesh.vertices if v.co.z > max_z - 0.15 * dz))
        y_bot = sum(v.co.y for v in mesh.vertices if v.co.z < min_z + 0.15 * dz) / max(1, sum(1 for v in mesh.vertices if v.co.z < min_z + 0.15 * dz))

        hackle_zs = [mesh.vertices[vi].co.z for poly in mesh.polygons if poly.material_index == 2 for vi in poly.vertices]
        h_zmin = min(hackle_zs) if hackle_zs else min_z
        h_dz = max((max(hackle_zs) - h_zmin) if hackle_zs else dz, 1e-5)

        for poly in mesh.polygons:
            m_idx = poly.material_index if p.preserve_face_mats else p.mat_idx
            poly.material_index = m_idx
            for li in poly.loop_indices:
                co = mesh.vertices[mesh.loops[li].vertex_index].co
                if p.uv_mode == "cyl_leg":
                    # Cylindrical UV following leaning tarsus axis: U=0.5 strictly front (-Y) scutes, V=0 knee -> 1 ankle
                    zf = max(0.0, min(1.0, (co.z - min_z) / dz))
                    cy_local = y_bot + (y_top - y_bot) * zf
                    ang = math.atan2(co.x - cx, -(co.y - cy_local))
                    u_loc = 0.5 + ang / (2.0 * math.pi)
                    v_loc = 1.0 - zf
                elif p.uv_mode == "toe":
                    # Toe UV: U=0.5 dorsal top (transverse scutes), V runs along toe length base -> claw
                    u_loc = 0.5 + 0.25 * ((co.x - cx) / max(dx, 1e-4) if dy >= dx else (co.y - cy) / max(dy, 1e-4))
                    v_loc = (co.y - min_y) / dy if dy >= dx else (co.x - min_x) / dx
                elif p.uv_mode == "eye":
                    # Spherical-frontal eye UV: sharp black pupil + radiant amber-orange iris centered outward along +/-X
                    u_loc = 0.5 + (co.y - cy) / max(dy, 1e-4)
                    v_loc = 0.5 + (co.z - cz) / max(dz, 1e-4)
                elif p.uv_mode == "tube" and m_idx == 2:
                    if co.y < -0.02:
                        # Neck hackles: V flipped (0=shoulder -> 1=head in Blender -> 0=head -> 1=shoulder in glTF!)
                        # so ALL hackle tips cascade DOWNWARD from head to shoulders!
                        ang = math.atan2(co.x, -(co.y - neck_cy))
                        u_loc = 0.5 + ang / (2.0 * math.pi)
                        v_loc = (co.z - h_zmin) / h_dz
                    else:
                        # Rear saddle mantle: V cascades smoothly backward & downward over tail base
                        u_loc = 0.5 + (co.x / max(dx, 1e-4))
                        v_loc = 1.0 - (co.y - 0.02) / max(max_y - 0.02, 1e-4)
                elif p.uv_mode == "tube":
                    ang = math.atan2(co.x, co.z - cz)
                    u_loc = 0.5 + ang / (2.0 * math.pi)
                    v_loc = (co.y - min_y) / dy
                elif p.uv_mode == "wing":
                    u_loc = (co.z - min_z) / dz
                    v_loc = (co.y - min_y) / dy
                elif p.uv_mode == "feather":
                    u_loc = (co.x - min_x) / dx if dx >= dz else (co.z - min_z) / dz
                    v_loc = (co.y - min_y) / dy
                elif m_idx == 1:
                    u_loc = (co.x - min_x) / dx
                    v_loc = 1.0 - (co.y - min_y) / dy
                else:
                    u_loc = (co.y - min_y) / dy
                    v_loc = (co.z - min_z) / dz
                u_c = 0.008 + max(0.0, min(1.0, u_loc)) * 0.984
                v_c = 0.008 + max(0.0, min(1.0, v_loc)) * 0.984
                uv_layer.data[li].uv = (u_c, v_c)


def _paint_color_0(mesh_obj: bpy.types.Object, variant: str = "rooster") -> None:
    """Write COLOR_0 (R=muscle, G=jiggle, B=piloerection, A=1.0) in [0, 1]."""
    mesh = mesh_obj.data
    col_attr = mesh.color_attributes.new(name="COLOR_0", type="FLOAT_COLOR", domain="POINT")
    mesh.color_attributes.active_color_index = 0
    v_mat = [3] * len(mesh.vertices)
    for poly in mesh.polygons:
        for vi in poly.vertices:
            v_mat[vi] = poly.material_index

    z_cmb, z_wat = (0.382, 0.352) if variant == "hen" else (0.450, 0.408)
    z_bel, z_bak = (0.18, 0.23) if variant == "hen" else (0.21, 0.27)
    for i, v in enumerate(mesh.vertices):
        m = v_mat[i]
        co = v.co
        r_mus = g_jig = b_pil = 0.0
        if m == 0:
            g_jig = 0.92 if (co.z > z_cmb or co.z < z_wat) else 0.35
        elif m == 2:
            r_mus, b_pil = 0.35, 0.90
        elif m == 3:
            r_mus = 0.85 if (co.y < -0.02 or co.z < z_bel + 0.01) else 0.45
            g_jig = 0.55 if co.z < z_bel else 0.15
            b_pil = 0.50 if co.z > z_bak else 0.15
        elif m == 4:
            r_mus = 0.70 if co.y < 0.02 else 0.25
            b_pil = 0.40
        elif m == 5:
            b_pil, g_jig = 0.85, 0.30
        elif m == 6:
            r_mus = 0.20
        col_attr.data[i].color = (r_mus, g_jig, b_pil, 1.0)


def _join_parts(parts: list[PartSpec], variant: str = "rooster") -> tuple[bpy.types.Object, list[str]]:
    """Join all watertight shells into one SkinnedMesh while tracking per-vertex rig group."""
    vert_groups: list[str] = []
    for p in parts:
        vert_groups.extend([p.rig_group] * len(p.obj.data.vertices))
    bpy.ops.object.select_all(action="DESELECT")
    for p in parts:
        p.obj.select_set(True)
    bpy.context.view_layer.objects.active = parts[0].obj
    bpy.ops.object.join()
    joined = bpy.context.view_layer.objects.active
    label = "AvianHen" if variant == "hen" else "AvianRooster"
    joined.name = label
    joined.data.name = f"{label}Mesh"
    min_z = min(v.co.z for v in joined.data.vertices)
    if abs(min_z) > 1e-6:
        for v in joined.data.vertices:
            v.co.z -= min_z
    joined.data.update()
    return joined, vert_groups


def _patch_glb_contract(glb_path: Path, variant: str, cooked: dict[str, dict[str, Any]]) -> None:
    """Embed plumb_rig_contract, bob_material_physical, Horizon AO occlusionTexture, anisotropyTexture, and 4 KHR extensions."""
    raw = glb_path.read_bytes()
    magic, version, _ = struct.unpack("<4sII", raw[:12])
    jlen, jtype = struct.unpack("<II", raw[12:20])
    gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    boff = 20 + jlen
    blen, btype = struct.unpack("<II", raw[boff : boff + 8])
    bin_buf = bytearray(raw[boff + 8 : boff + 8 + blen])

    gltf.setdefault("extras", {})["plumb_rig_contract"] = {
        "schema": "plumb.rig_contract.v1",
        "family": "avian",
        "joint_limits_deg": JOINT_LIMITS_DEG,
    }
    gltf["extras"]["bob_material_physical"] = PHYSICAL_PROFILE

    bcf_map = get_gltf_base_color_factors(variant)
    used_exts: set[str] = set(gltf.get("extensionsUsed", []))
    views = gltf.setdefault("bufferViews", [])
    images = gltf.setdefault("images", [])
    textures = gltf.setdefault("textures", [])
    sampler_idx = 0 if gltf.get("samplers") else None

    for mat in gltf.get("materials", []):
        mname = str(mat.get("name", ""))
        extras = mat.setdefault("extras", {})
        if mname in ZONE_IDS:
            extras["bob_material_zone"] = ZONE_IDS[mname]
        c_info = cooked.get(mname)
        extras["bob_material_physical"] = c_info["physical"] if c_info else PHYSICAL_PROFILE
        if c_info and c_info.get("optics"):
            extras["bob_material_optics"] = c_info["optics"]
        pbr = mat.setdefault("pbrMetallicRoughness", {})
        if mname in bcf_map:
            pbr["baseColorFactor"] = bcf_map[mname]
        mr_tex = pbr.get("metallicRoughnessTexture")
        if isinstance(mr_tex, dict) and "index" in mr_tex:
            mat["occlusionTexture"] = {"index": mr_tex["index"], "strength": 1.0}

        aniso_tex_idx: int | None = None
        aniso_path = c_info.get("anisotropy") if c_info else None
        if isinstance(aniso_path, Path) and aniso_path.is_file() and float((c_info.get("optics") or {}).get("anisotropy", 0.0)) > 1e-4:
            if (rem := len(bin_buf) % 4):
                bin_buf.extend(b"\x00" * (4 - rem))
            a_bytes = aniso_path.read_bytes()
            bv_idx = len(views)
            views.append({"buffer": 0, "byteOffset": len(bin_buf), "byteLength": len(a_bytes)})
            bin_buf.extend(a_bytes)
            img_idx = len(images)
            images.append({"name": f"{variant}_{mname}_anisotropy", "mimeType": "image/png", "bufferView": bv_idx})
            aniso_tex_idx = len(textures)
            tex_obj: dict[str, Any] = {"source": img_idx}
            if sampler_idx is not None:
                tex_obj["sampler"] = sampler_idx
            textures.append(tex_obj)

        mat_exts = build_khr_extensions_for_mat(mname, (c_info.get("optics") if c_info else None) or {}, aniso_tex_idx)
        if mat_exts:
            exts = mat.setdefault("extensions", {})
            for ek, ev in mat_exts.items():
                exts[ek] = ev
                used_exts.add(ek)

    if (rem := len(bin_buf) % 4):
        bin_buf.extend(b"\x00" * (4 - rem))
    gltf["buffers"][0]["byteLength"] = len(bin_buf)
    if used_exts:
        gltf["extensionsUsed"] = sorted(used_exts)

    jbytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    pad = (4 - (len(jbytes) % 4)) % 4
    jbytes += b" " * pad
    total_len = 12 + 8 + len(jbytes) + 8 + len(bin_buf)
    out = (
        struct.pack("<4sII", magic, version, total_len)
        + struct.pack("<II", len(jbytes), jtype)
        + jbytes
        + struct.pack("<II", len(bin_buf), btype)
        + bytes(bin_buf)
    )
    glb_path.write_bytes(out)


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="Build canonical avian PBR GLB in Blender 5.3")
    ap.add_argument("--variant", choices=("rooster", "hen"), default="rooster", help="Avian variant to generate")
    ap.add_argument("--res", type=int, default=512, choices=(256, 512, 1024), help="Cooked PBR texture resolution")
    ap.add_argument("--out", type=Path, required=True, help="Output .glb path")
    ap.add_argument("--blend", type=Path, default=None, help="Optional .blend debug output")
    args = ap.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cook_tmp = args.out.parent / f"_gate2_cook_{args.variant}"
    cooked = cook_avian_zone_maps(args.variant, cook_tmp, res=args.res)

    mats = build_materials(cooked, variant=args.variant)
    parts = build_all_avian_parts(mats, variant=args.variant)
    _assign_part_uvs(parts, variant=args.variant)
    mesh_obj, vert_groups = _join_parts(parts, variant=args.variant)
    _paint_color_0(mesh_obj, variant=args.variant)
    add_morph_targets(mesh_obj, variant=args.variant)
    arm_obj = build_armature(variant=args.variant)
    assign_anatomical_weights(mesh_obj, arm_obj, vert_groups, variant=args.variant)
    build_animations(arm_obj)

    if args.blend is not None:
        args.blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(args.blend))

    bpy.ops.export_scene.gltf(
        filepath=str(args.out),
        export_format="GLB",
        export_yup=True,
        export_apply=False,
        export_skins=True,
        export_morph=True,
        export_animations=True,
        export_animation_mode="NLA_TRACKS",
        export_nla_strips=True,
        export_extras=True,
        export_vertex_color="ACTIVE",
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
    )
    _patch_glb_contract(args.out, args.variant, cooked)
    shutil.rmtree(cook_tmp, ignore_errors=True)
    print(f"[build_avian_base:{args.variant}] exported {args.out} ({args.out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
