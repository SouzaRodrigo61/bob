#!/usr/bin/env python3
"""Headless Blender 5.3 generator for canonical avian 2K-Atlas PBR GLB (plumb.fauna_asset.v1).

Usage:
  /opt/homebrew/bin/blender --background --factory-startup \
    --python research/fauna-base/build_avian_base.py -- \
    --variant rooster --res 512 --atlas-res 2048 --out /tmp/bob-runs/avian/rooster_pr111.glb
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
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
MAT_PIPE_DIR = REPO_ROOT / "research" / "surface-poc" / "mat_pipe"
for _p in (str(SCRIPT_DIR), str(MAT_PIPE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from avian_materials import cook_avian_zone_maps, get_gltf_base_color_factors, get_normal_strength
from avian_mesh import PartSpec, build_all_avian_parts
from avian_rig import JOINT_LIMITS_DEG, add_morph_targets, assign_anatomical_weights, build_animations, build_armature
from mat_cook_atlas import bake_avian_atlas
from mat_cook_glb import _pad4, build_khr_material_extensions

PHYSICAL_PROFILE: dict[str, object] = {
    "friction": 0.42,
    "density_kg_m3": 320.0,
    "elasticity": 0.56,
    "acoustic": "organic_feathered_avian",
}

ATLAS_MAT_NAMES = ("corpo_atlas_2k", "cauda_iridescente", "olho_cornea")


def _load_packed_img(name: str, path: Path, colorspace: str) -> bpy.types.Image:
    img = bpy.data.images.load(str(path), check_existing=False)
    img.name = name
    img.colorspace_settings.name = colorspace
    img.pack()
    return img


def _part_slot_and_atlas_id(part_name: str) -> tuple[int, int]:
    """Map part name -> (material_slot 0..2, atlas_part_id 0..5)."""
    if part_name.startswith(("AvianTailBase", "AvianRectrix_", "AvianSickle_", "AvianCovert_")):
        return 1, -1  # cauda_iridescente
    if part_name.startswith("AvianEye_"):
        return 2, -1  # olho_cornea
    if part_name == "AvianBody":
        return 0, 0
    if part_name.startswith(("AvianComb", "AvianWattle_", "AvianEarlobe_", "AvianEyelid_")):
        return 0, 1
    if part_name.startswith(("AvianBeak", "AvianClaw_", "AvianSpur_")):
        return 0, 2
    if part_name.startswith(("AvianWing_", "AvianPrimary_")):
        return 0, 3
    if part_name.startswith("AvianTarsus_"):
        return 0, 4
    return 0, 5  # AvianToe_*


def _assign_analytical_atlas_uvs(p: PartSpec, variant: str) -> None:
    """Assign 100% analytical, zero-pinch, zero-seam-on-chest/face/back UVs into dedicated 2K Atlas tiles."""
    mesh = p.obj.data
    uv_layer = mesh.uv_layers.active or mesh.uv_layers.new(name="UVMap")
    uv_data = uv_layer.data
    is_hen = variant == "hen"
    xs = [v.co.x for v in mesh.vertices]
    ys = [v.co.y for v in mesh.vertices]
    zs = [v.co.z for v in mesh.vertices]
    min_x, max_x, min_y, max_y, min_z, max_z = min(xs), max(xs), min(ys), max(ys), min(zs), max(zs)
    dx, dy, dz = max(max_x - min_x, 1e-4), max(max_y - min_y, 1e-4), max(max_z - min_z, 1e-4)
    cx, cy, cz = 0.5 * (min_x + max_x), 0.5 * (min_y + max_y), 0.5 * (min_z + max_z)

    if p.name == "AvianBody":
        # 4 clean non-overlapping orthographic islands: Front Chest+Neck+Face, L/R Flanks+Thighs, Back+Saddle+Nape, Underside Belly
        # ZERO vertical seam on chest/face, ZERO horizontal clamp line, 1:1 side-view aspect ratio on thighs!
        collar_z, neck_cy = (0.260, -0.118) if is_hen else (0.298, -0.138)
        belly_z_lo = 0.165 if is_hen else 0.198
        for poly in mesh.polygons:
            c, n = poly.center, poly.normal
            if c.z >= collar_z:
                is_front = (c.y < neck_cy)
                u0, u1, v0, v1 = (0.012, 0.292, 0.420, 0.985) if is_front else (0.308, 0.588, 0.420, 0.985)
                mode = "front" if is_front else "back"
            elif n.y < -0.35 and c.y < -0.020:
                u0, u1, v0, v1, mode = 0.012, 0.292, 0.420, 0.985, "front"
            elif abs(n.x) >= abs(n.z) and abs(c.x) > 0.018:
                u0, u1 = (0.012, 0.146) if c.x >= 0.0 else (0.158, 0.292)
                v0, v1, mode = 0.015, 0.400, "side"
            elif n.z >= 0.0:
                u0, u1, v0, v1, mode = 0.308, 0.588, 0.420, 0.985, "back"
            else:
                u0, u1, v0, v1, mode = 0.308, 0.588, 0.015, 0.400, "bottom"
            for li in poly.loop_indices:
                co = mesh.vertices[mesh.loops[li].vertex_index].co
                if mode == "front":
                    ul = 0.5 + (co.x / max(max_x, 1e-4)) * 0.46
                    vl = (co.z - belly_z_lo) / max(max_z - belly_z_lo, 1e-4)
                elif mode == "side":
                    ul = (co.y - min_y) / dy
                    vl = (co.z - min_z) / max(collar_z - min_z, 1e-4)
                elif mode == "back":
                    ul = (co.x - min_x) / dx
                    vl = 0.55 * ((co.z - min_z) / dz) + 0.45 * (1.0 - (co.y - min_y) / dy)
                else:
                    ul = (co.x - min_x) / dx
                    vl = (co.y - min_y) / dy
                uv_data[li].uv = (u0 + max(0.0, min(1.0, ul)) * (u1 - u0), v0 + max(0.0, min(1.0, vl)) * (v1 - v0))
        return

    slot, aid = _part_slot_and_atlas_id(p.name)
    if slot == 2:
        for poly in mesh.polygons:
            for li in poly.loop_indices:
                co = mesh.vertices[mesh.loops[li].vertex_index].co
                u = 0.01 + max(0.0, min(1.0, 0.5 + (co.y - cy) / dy)) * 0.98
                v = 0.01 + max(0.0, min(1.0, 0.5 + (co.z - cz) / dz)) * 0.98
                uv_data[li].uv = (u, v)
        return
    if slot == 1:
        for poly in mesh.polygons:
            for li in poly.loop_indices:
                co = mesh.vertices[mesh.loops[li].vertex_index].co
                u = (co.x - min_x) / dx if dx >= dz else (co.z - min_z) / dz
                v = (co.y - min_y) / dy
                uv_data[li].uv = (0.01 + max(0.0, min(1.0, u)) * 0.98, 0.01 + max(0.0, min(1.0, v)) * 0.98)
        return

    # Dedicated high-texel Atlas tiles for Wings (aid=3), Tarsus (aid=4), Toes (aid=5), Head Skin/Beak (aid=1,2)
    is_left = ("_L" in p.name)
    if aid == 3:
        u0, u1, v0, v1 = (0.605, 0.988, 0.765, 0.985) if is_left else (0.605, 0.988, 0.530, 0.750)
        for poly in mesh.polygons:
            for li in poly.loop_indices:
                co = mesh.vertices[mesh.loops[li].vertex_index].co
                uv_data[li].uv = (u0 + max(0.0, min(1.0, (co.y - min_y) / dy)) * (u1 - u0), v0 + max(0.0, min(1.0, (co.z - min_z) / dz)) * (v1 - v0))
        return
    if aid == 4:
        y_top = sum(v.co.y for v in mesh.vertices if v.co.z > max_z - 0.15 * dz) / max(1, sum(1 for v in mesh.vertices if v.co.z > max_z - 0.15 * dz))
        y_bot = sum(v.co.y for v in mesh.vertices if v.co.z < min_z + 0.15 * dz) / max(1, sum(1 for v in mesh.vertices if v.co.z < min_z + 0.15 * dz))
        u0, u1, v0, v1 = (0.605, 0.790, 0.345, 0.515) if is_left else (0.802, 0.988, 0.345, 0.515)
        for poly in mesh.polygons:
            is_pos_x = (poly.center.x >= cx)
            for li in poly.loop_indices:
                co = mesh.vertices[mesh.loops[li].vertex_index].co
                zf = max(0.0, min(1.0, (co.z - min_z) / dz))
                ang = math.atan2(co.x - cx, -(co.y - (y_bot + (y_top - y_bot) * zf)))
                ang += (2.0 * math.pi if (is_pos_x and ang < -2.2) else (-2.0 * math.pi if ((not is_pos_x) and ang > 2.2) else 0.0))
                uv_data[li].uv = (u0 + max(0.0, min(1.0, 0.5 + ang / (2.0 * math.pi))) * (u1 - u0), v0 + zf * (v1 - v0))
        return
    if aid == 5:
        u0, u1, v0, v1 = (0.605, 0.790, 0.235, 0.332) if is_left else (0.802, 0.988, 0.235, 0.332)
        for poly in mesh.polygons:
            for li in poly.loop_indices:
                co = mesh.vertices[mesh.loops[li].vertex_index].co
                ul = (co.y - min_y) / dy if dy >= dx else (co.x - min_x) / dx
                uv_data[li].uv = (u0 + max(0.0, min(1.0, ul)) * (u1 - u0), v0 + max(0.0, min(1.0, (co.z - min_z) / dz)) * (v1 - v0))
        return
    u0, u1, v0, v1 = ((0.605, 0.790, 0.115, 0.222) if "Comb" in p.name else (0.605, 0.790, 0.015, 0.105)) if aid == 1 else ((0.802, 0.988, 0.115, 0.222) if "Beak" in p.name else (0.802, 0.988, 0.015, 0.105))
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            co = mesh.vertices[mesh.loops[li].vertex_index].co
            uv_data[li].uv = (u0 + max(0.0, min(1.0, (co.y - min_y) / dy)) * (u1 - u0), v0 + max(0.0, min(1.0, (co.z - min_z) / dz)) * (v1 - v0))


def _build_3_materials(
    atlas_maps: dict[str, Path],
    cooked: dict[str, dict[str, Any]],
    variant: str,
) -> list[bpy.types.Material]:
    """Wire the 3 clean PBR materials: corpo_atlas_2k + cauda_iridescente + olho_cornea."""
    specs = [
        ("corpo_atlas_2k", "corpo_peito_dorso_coxa", atlas_maps["albedo"], atlas_maps["normal"], atlas_maps["orm"], 0.85, PHYSICAL_PROFILE),
        ("cauda_iridescente", "cauda_foices", cooked["cauda_foice"]["albedo"], cooked["cauda_foice"]["normal"], cooked["cauda_foice"]["orm"], get_normal_strength("cauda_foice"), cooked["cauda_foice"]["physical"]),
        ("olho_cornea", "bico_unhas_esporas", cooked["olho_cornea"]["albedo"], cooked["olho_cornea"]["normal"], cooked["olho_cornea"]["orm"], 0.25, cooked["olho_cornea"]["physical"]),
    ]
    mats: list[bpy.types.Material] = []
    for name, zid, alb_p, nrm_p, orm_p, n_str, phys in specs:
        mat = bpy.data.materials.new(name=name)
        mat["bob_material_zone"] = zid
        mat["bob_material_physical"] = phys
        nt = mat.node_tree
        bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")

        t_alb = nt.nodes.new("ShaderNodeTexImage")
        t_alb.image = _load_packed_img(f"{variant}_{name}_albedo", alb_p, "sRGB")
        nt.links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])

        t_orm = nt.nodes.new("ShaderNodeTexImage")
        t_orm.image = _load_packed_img(f"{variant}_{name}_orm", orm_p, "Non-Color")
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(t_orm.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

        t_nrm = nt.nodes.new("ShaderNodeTexImage")
        t_nrm.image = _load_packed_img(f"{variant}_{name}_normal", nrm_p, "Non-Color")
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = n_str
        nt.links.new(t_nrm.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
        mats.append(mat)
    return mats


def _join_and_pack_atlas(parts: list[PartSpec], variant: str) -> tuple[bpy.types.Object, list[str], np.ndarray]:
    """Join all parts, pack all slot-0 UVs into 1 non-overlapping 2K atlas, and track per-poly atlas part ID."""
    vert_groups: list[str] = []
    poly_atlas_ids: list[int] = []

    # Prepare 3 placeholder materials so join preserves exact slot indices 0, 1, 2
    placeholders = [bpy.data.materials.new(name=f"_ph_{n}") for n in ATLAS_MAT_NAMES]
    for p in parts:
        slot, aid = _part_slot_and_atlas_id(p.name)
        p.obj.data.materials.clear()
        for m in placeholders:
            p.obj.data.materials.append(m)
        for poly in p.obj.data.polygons:
            poly.material_index = slot
        vert_groups.extend([p.rig_group] * len(p.obj.data.vertices))
        poly_atlas_ids.extend([aid] * len(p.obj.data.polygons))

    bpy.ops.object.select_all(action="DESELECT")
    for p in parts:
        p.obj.select_set(True)
    bpy.context.view_layer.objects.active = parts[0].obj
    bpy.ops.object.join()
    joined = bpy.context.view_layer.objects.active
    label = "AvianHen" if variant == "hen" else "AvianRooster"
    joined.name = label
    joined.data.name = f"{label}Mesh"

    # Ground exact min Z to 0.000m BEFORE baking 3D atlas positions
    min_z = min(v.co.z for v in joined.data.vertices)
    if abs(min_z) > 1e-6:
        for v in joined.data.vertices:
            v.co.z -= min_z
    joined.data.update()

    for d in joined.data.uv_layers.active.data:
        d.uv.x = max(0.005, min(0.995, d.uv.x))
        d.uv.y = max(0.005, min(0.995, d.uv.y))

    for ph in placeholders:
        bpy.data.materials.remove(ph)
    return joined, vert_groups, np.array(poly_atlas_ids, dtype=np.int16)


def _extract_atlas_triangles(mesh_obj: bpy.types.Object, poly_atlas_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract triangulated UV, 3D pos, and atlas part ID for all slot-0 triangles."""
    mesh = mesh_obj.data
    mesh.calc_loop_triangles()
    uv_data = mesh.uv_layers.active.data
    verts = mesh.vertices
    tris = [lt for lt in mesh.loop_triangles if poly_atlas_ids[lt.polygon_index] >= 0]
    n = len(tris)
    tri_uv = np.empty((n, 3, 2), dtype=np.float32)
    tri_pos = np.empty((n, 3, 3), dtype=np.float32)
    tri_part = np.empty((n,), dtype=np.int16)
    for i, lt in enumerate(tris):
        tri_part[i] = poly_atlas_ids[lt.polygon_index]
        for k in range(3):
            li = lt.loops[k]
            vi = lt.vertices[k]
            uv = uv_data[li].uv
            co = verts[vi].co
            tri_uv[i, k, 0], tri_uv[i, k, 1] = uv.x, uv.y
            tri_pos[i, k, 0], tri_pos[i, k, 1], tri_pos[i, k, 2] = co.x, co.y, co.z
    return tri_uv, tri_pos, tri_part


def _paint_color_0(mesh_obj: bpy.types.Object, variant: str = "rooster") -> None:
    """Write COLOR_0 (R=muscle, G=jiggle, B=piloerection, A=1.0) in [0, 1]."""
    mesh = mesh_obj.data
    col_attr = mesh.color_attributes.new(name="COLOR_0", type="FLOAT_COLOR", domain="POINT")
    mesh.color_attributes.active_color_index = 0
    z_col = 0.256 if variant == "hen" else 0.294
    z_cmb = 0.380 if variant == "hen" else 0.448
    for i, v in enumerate(mesh.vertices):
        co = v.co
        r_mus = 0.75 if (co.z < z_col and co.z > 0.11) else 0.30
        g_jig = 0.90 if (co.z > z_cmb or (co.y < -0.145 and co.z < z_cmb - 0.04)) else 0.20
        b_pil = 0.85 if (co.z >= z_col or co.y > 0.10) else 0.35
        col_attr.data[i].color = (r_mus, g_jig, b_pil, 1.0)


def _patch_glb_contract(glb_path: Path, variant: str, cooked: dict[str, dict[str, Any]]) -> None:
    """Embed plumb_rig_contract, bob_material_physical, Horizon AO occlusionTexture, anisotropyTexture, and KHR optics."""
    raw = glb_path.read_bytes()
    if len(raw) < 28:
        raise ValueError(f"Invalid GLB (too small: {len(raw)} bytes)")
    magic, version, total_declared = struct.unpack("<4sII", raw[:12])
    if magic != b"glTF" or version != 2 or total_declared != len(raw):
        raise ValueError(f"Invalid GLB header: magic={magic!r}, version={version}, len={total_declared}/{len(raw)}")
    jlen, jtype = struct.unpack("<II", raw[12:20])
    if jtype != 0x4E4F534A or (jlen % 4) != 0 or 20 + jlen + 8 > len(raw):
        raise ValueError("Invalid GLB JSON chunk")
    gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    boff = 20 + jlen
    blen, btype = struct.unpack("<II", raw[boff : boff + 8])
    if btype != 0x004E4942 or (blen % 4) != 0 or boff + 8 + blen != len(raw):
        raise ValueError("Invalid GLB BIN chunk")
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
        pbr = mat.setdefault("pbrMetallicRoughness", {})
        mr_tex = pbr.get("metallicRoughnessTexture")
        if isinstance(mr_tex, dict) and "index" in mr_tex:
            mat["occlusionTexture"] = {"index": mr_tex["index"], "strength": 1.0}

        if mname == "corpo_atlas_2k":
            extras["bob_material_zone"] = "corpo_peito_dorso_coxa"
            extras["bob_material_physical"] = PHYSICAL_PROFILE
            body_opt = {"sheen_color": "#645850" if variant == "rooster" else "#726256", "sheen_roughness": 0.80}
            mat_exts, ex_names = build_khr_material_extensions(body_opt)
            mat.setdefault("extensions", {}).update(mat_exts)
            used_exts.update(ex_names)
        elif mname == "cauda_iridescente":
            c_info = cooked["cauda_foice"]
            extras["bob_material_zone"] = "cauda_foices"
            extras["bob_material_physical"] = c_info["physical"]
            pbr["baseColorFactor"] = bcf_map["cauda_foice"]
            aniso_tex_idx: int | None = None
            aniso_p = c_info.get("anisotropy")
            if isinstance(aniso_p, Path) and aniso_p.is_file():
                _pad4(bin_buf)
                a_bytes = aniso_p.read_bytes()
                bv_idx = len(views)
                views.append({"buffer": 0, "byteOffset": len(bin_buf), "byteLength": len(a_bytes)})
                bin_buf.extend(a_bytes)
                img_idx = len(images)
                images.append({"name": f"{variant}_cauda_anisotropy", "mimeType": "image/png", "bufferView": bv_idx})
                aniso_tex_idx = len(textures)
                textures.append({"source": img_idx, **({"sampler": sampler_idx} if sampler_idx is not None else {})})
            mat_exts, ex_names = build_khr_material_extensions(c_info.get("optics") or {}, aniso_tex_idx)
            mat.setdefault("extensions", {}).update(mat_exts)
            used_exts.update(ex_names)
        elif mname == "olho_cornea":
            c_info = cooked["olho_cornea"]
            extras["bob_material_zone"] = "bico_unhas_esporas"
            extras["bob_material_physical"] = c_info["physical"]
            mat_exts, ex_names = build_khr_material_extensions(c_info.get("optics") or {})
            mat.setdefault("extensions", {}).update(mat_exts)
            used_exts.update(ex_names)

    _pad4(bin_buf)
    gltf["buffers"][0]["byteLength"] = len(bin_buf)
    if used_exts:
        gltf["extensionsUsed"] = sorted(used_exts)

    jbytes = bytearray(json.dumps(gltf, separators=(",", ":")).encode("utf-8"))
    _pad4(jbytes, 0x20)
    total_len = 12 + 8 + len(jbytes) + 8 + len(bin_buf)
    glb_path.write_bytes(
        struct.pack("<4sII", magic, version, total_len) + struct.pack("<II", len(jbytes), jtype) + bytes(jbytes)
        + struct.pack("<II", len(bin_buf), btype) + bytes(bin_buf)
    )


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="Build canonical avian 2K-Atlas PBR GLB in Blender 5.3")
    ap.add_argument("--variant", choices=("rooster", "hen"), default="rooster")
    ap.add_argument("--res", type=int, default=512, choices=(256, 512, 1024))
    ap.add_argument("--atlas-res", type=int, default=2048, choices=(1024, 2048))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--blend", type=Path, default=None)
    args = ap.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cook_tmp = args.out.parent / f"_atlas_cook_{args.variant}"
    try:
        cooked = cook_avian_zone_maps(args.variant, cook_tmp, res=args.res)

        dummy_mats = [bpy.data.materials.new(name=f"_tmp_{i}") for i in range(8)]
        parts = build_all_avian_parts(dummy_mats, variant=args.variant)
        for p in parts:
            _assign_analytical_atlas_uvs(p, variant=args.variant)
        mesh_obj, vert_groups, poly_atlas_ids = _join_and_pack_atlas(parts, variant=args.variant)
        for dm in dummy_mats:
            bpy.data.materials.remove(dm)

        tri_uv, tri_pos, tri_part = _extract_atlas_triangles(mesh_obj, poly_atlas_ids)
        atlas_maps = bake_avian_atlas(tri_uv, tri_pos, tri_part, cooked, args.variant, cook_tmp / "atlas", res=args.atlas_res)

        mats = _build_3_materials(atlas_maps, cooked, variant=args.variant)
        saved_idx = [poly.material_index for poly in mesh_obj.data.polygons]
        mesh_obj.data.materials.clear()
        for m in mats:
            mesh_obj.data.materials.append(m)
        mesh_obj.data.polygons.foreach_set("material_index", saved_idx)

        _paint_color_0(mesh_obj, variant=args.variant)
        add_morph_targets(mesh_obj, variant=args.variant)
        arm_obj = build_armature(variant=args.variant)
        assign_anatomical_weights(mesh_obj, arm_obj, vert_groups, variant=args.variant)
        build_animations(arm_obj)

        if args.blend is not None:
            args.blend.parent.mkdir(parents=True, exist_ok=True)
            bpy.ops.wm.save_as_mainfile(filepath=str(args.blend))

        bpy.ops.export_scene.gltf(
            filepath=str(args.out), export_format="GLB", export_yup=True, export_apply=False,
            export_skins=True, export_morph=True, export_animations=True, export_animation_mode="NLA_TRACKS",
            export_nla_strips=True, export_extras=True, export_vertex_color="ACTIVE",
            export_texcoords=True, export_normals=True, export_materials="EXPORT",
        )
        _patch_glb_contract(args.out, args.variant, cooked)
    finally:
        shutil.rmtree(cook_tmp, ignore_errors=True)
    print(f"[build_avian_base:{args.variant}] exported 2K-atlas GLB {args.out} ({args.out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
