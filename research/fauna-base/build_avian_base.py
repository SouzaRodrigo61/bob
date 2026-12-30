#!/usr/bin/env python3
"""Headless Blender 5.3 generator for canonical avian base mesh (plumb.fauna_asset.v1).

Usage:
  /opt/homebrew/bin/blender --background --factory-startup \
    --python research/fauna-base/build_avian_base.py -- \
    --out /tmp/bob-runs/avian/rooster_base.glb
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import zlib
from pathlib import Path

import bpy
from mathutils import Vector

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from avian_mesh import MAT_NAMES, UV_TILES, PartSpec, build_all_avian_parts
from avian_rig import JOINT_LIMITS_DEG, add_morph_targets, assign_anatomical_weights, build_animations, build_armature

# Map our 7 canonical material slot names to viewer3d-pr111 ZONE_DEFS + neutral Gate-1 clay/tint colors
MATERIAL_DEFS: tuple[tuple[str, str, tuple[float, float, float]], ...] = (
    ("crista_barbela",  "crista_barbela_rosto_pele", (0.76, 0.72, 0.72)),
    ("bico_corneo",     "bico_unhas_esporas",        (0.75, 0.74, 0.70)),
    ("pescoco_hackles", "pescoco_hackles_sela",      (0.74, 0.73, 0.71)),
    ("corpo_peito",     "corpo_peito_dorso_coxa",    (0.72, 0.72, 0.72)),
    ("asa_voo",         "asa_voo_coberteiras",       (0.70, 0.72, 0.71)),
    ("cauda_foice",     "cauda_foices",              (0.71, 0.70, 0.73)),
    ("pata_podoteca",   "pata_podoteca",             (0.74, 0.72, 0.69)),
)

PHYSICAL_PROFILE: dict[str, object] = {
    "friction": 0.62,
    "density_kg_m3": 940.0,
    "elasticity": 0.18,
    "acoustic": "organic_feathered_avian",
}


def _make_png_bytes(rgba: tuple[int, int, int, int], size: int = 8) -> bytes:
    """Create a minimal valid RGBA PNG in pure Python stdlib (no external deps)."""
    raw = b"".join(b"\x00" + bytes(rgba) * size for _ in range(size))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw, level=6))
        + _chunk(b"IEND", b"")
    )


def _load_packed_png(name: str, rgba: tuple[int, int, int, int], colorspace: str, tmp_dir: Path) -> bpy.types.Image:
    p = tmp_dir / f"{name}.png"
    p.write_bytes(_make_png_bytes(rgba))
    img = bpy.data.images.load(str(p))
    img.name = name
    img.colorspace_settings.name = colorspace
    img.pack()
    return img


def build_materials(tmp_dir: Path) -> list[bpy.types.Material]:
    """Create the 7 canonical material slots with neutral flat Gate-1 PBR textures."""
    normal_img = _load_packed_png("gate1_flat_normal", (128, 128, 255, 255), "Non-Color", tmp_dir)
    orm_img = _load_packed_png("gate1_neutral_orm", (255, 204, 0, 255), "Non-Color", tmp_dir)
    mats: list[bpy.types.Material] = []
    for name, zone_id, rgb in MATERIAL_DEFS:
        mat = bpy.data.materials.new(name=name)
        mat["bob_material_zone"] = zone_id
        mat["bob_material_physical"] = PHYSICAL_PROFILE
        nt = mat.node_tree
        bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        alb_img = _load_packed_png(
            f"gate1_alb_{name}",
            (int(rgb[0] * 255), int(rgb[1] * 255), int(rgb[2] * 255), 255),
            "sRGB",
            tmp_dir,
        )
        tex_alb = nt.nodes.new("ShaderNodeTexImage")
        tex_alb.image = alb_img
        nt.links.new(tex_alb.outputs["Color"], bsdf.inputs["Base Color"])

        tex_orm = nt.nodes.new("ShaderNodeTexImage")
        tex_orm.image = orm_img
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(tex_orm.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

        tex_nrm = nt.nodes.new("ShaderNodeTexImage")
        tex_nrm.image = normal_img
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(tex_nrm.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
        mats.append(mat)
    return mats


def _classify_body_face_material(center: Vector) -> int:
    """Assign exact anatomical material zones on the continuous body+neck+head mesh."""
    # Bare facial eye-ring ONLY around recessed eye sockets (never crown or nape!)
    if center.y < -0.138 and center.y > -0.174 and 0.418 <= center.z <= 0.444 and abs(center.x) > 0.015:
        return 0  # crista_barbela (bare facial eye-ring)
    # Clean smooth U-collar for crown, nape, full neck hackles down to shoulders + rear saddle
    collar_z = 0.302 - 0.012 * max(0.0, (-center.y - 0.10) / 0.06)
    if center.z >= collar_z:
        return 2  # pescoco_hackles
    if center.y >= 0.048 and center.z >= 0.278:
        return 2  # pescoco_hackles (saddle cape)
    return 3  # corpo_peito


def _assign_part_materials_and_uvs(parts: list[PartSpec], mats: list[bpy.types.Material]) -> None:
    """Assign 7-zone materials and non-overlapping zonal UV0 in [0, 1] (cylindrical UV on legs)."""
    for p in parts:
        mesh = p.obj.data
        for m in mats:
            mesh.materials.append(m)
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
        cx, cy = 0.5 * (min_x + max_x), 0.5 * (min_y + max_y)

        for poly in mesh.polygons:
            m_idx = _classify_body_face_material(poly.center) if p.name == "AvianBody" else p.mat_idx
            poly.material_index = m_idx
            u0, v0, u1, v1 = UV_TILES[m_idx]
            for li in poly.loop_indices:
                co = mesh.vertices[mesh.loops[li].vertex_index].co
                if p.uv_mode == "cyl_leg":
                    # Cylindrical UV: U=0.5 at front (-Y), V=0.95 knee -> 0.05 toes
                    ang = math.atan2(co.x - cx, -(co.y - cy))  # 0 at front (-Y)
                    u_loc = 0.5 + ang / (2.0 * math.pi)
                    v_loc = (co.z - min_z) / dz
                elif p.uv_mode == "tube":
                    ang = math.atan2(co.x, co.z - 0.25)
                    u_loc = 0.5 + ang / (2.0 * math.pi)
                    v_loc = (co.y - min_y) / dy
                elif p.uv_mode in ("wing", "feather"):
                    u_loc = (co.y - min_y) / dy
                    v_loc = (co.z - min_z) / dz
                else:
                    u_loc = (co.x - min_x) / dx
                    v_loc = (co.z - min_z) / dz
                u_clamped = max(0.0, min(1.0, u_loc))
                v_clamped = max(0.0, min(1.0, v_loc))
                uv_layer.data[li].uv = (u0 + u_clamped * (u1 - u0), v0 + v_clamped * (v1 - v0))


def _paint_color_0(mesh_obj: bpy.types.Object) -> None:
    """Write COLOR_0 (R=muscle, G=jiggle, B=piloerection, A=1.0) in [0, 1]."""
    mesh = mesh_obj.data
    col_attr = mesh.color_attributes.new(name="COLOR_0", type="FLOAT_COLOR", domain="POINT")
    mesh.color_attributes.active_color_index = 0
    # Determine primary material per vertex
    v_mat = [3] * len(mesh.vertices)
    for poly in mesh.polygons:
        for vi in poly.vertices:
            v_mat[vi] = poly.material_index

    for i, v in enumerate(mesh.vertices):
        m = v_mat[i]
        co = v.co
        r_mus = 0.0
        g_jig = 0.0
        b_pil = 0.0
        if m == 0:  # crista_barbela: high soft-tissue jiggle
            g_jig = 0.92 if (co.z > 0.455 or co.z < 0.402) else 0.35
        elif m == 2:  # pescoco_hackles: strong piloerection
            r_mus = 0.35
            b_pil = 0.90
        elif m == 3:  # corpo_peito: pectoral/thigh muscle + soft belly jiggle
            r_mus = 0.85 if (co.y < -0.02 or co.z < 0.22) else 0.45
            g_jig = 0.55 if co.z < 0.21 else 0.15
            b_pil = 0.50 if co.z > 0.27 else 0.15
        elif m == 4:  # asa_voo: wing shoulder muscle + covert piloerection
            r_mus = 0.70 if co.y < 0.02 else 0.25
            b_pil = 0.40
        elif m == 5:  # cauda_foice: tail flare piloerection
            b_pil = 0.85
            g_jig = 0.30
        elif m == 6:  # pata_podoteca: rigid scaled leg
            r_mus = 0.20
        col_attr.data[i].color = (r_mus, g_jig, b_pil, 1.0)


def _join_parts(parts: list[PartSpec]) -> tuple[bpy.types.Object, list[str]]:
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
    joined.name = "AvianRooster"
    joined.data.name = "AvianRoosterMesh"
    # Ground exact min Z to 0.000m (feet resting on ground)
    min_z = min(v.co.z for v in joined.data.vertices)
    if abs(min_z) > 1e-6:
        for v in joined.data.vertices:
            v.co.z -= min_z
    joined.data.update()
    return joined, vert_groups


def _patch_glb_contract(glb_path: Path) -> None:
    """Guarantee plumb_rig_contract, bob_material_physical, and bob_material_zone in GLB JSON."""
    raw = glb_path.read_bytes()
    magic, version, _ = struct.unpack("<4sII", raw[:12])
    jlen, jtype = struct.unpack("<II", raw[12:20])
    gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    bin_chunk = raw[20 + jlen :]

    gltf.setdefault("extras", {})["plumb_rig_contract"] = {
        "schema": "plumb.rig_contract.v1",
        "family": "avian",
        "joint_limits_deg": JOINT_LIMITS_DEG,
    }
    gltf["extras"]["bob_material_physical"] = PHYSICAL_PROFILE
    zone_map = {name: zid for name, zid, _ in MATERIAL_DEFS}
    for mat in gltf.get("materials", []):
        mname = str(mat.get("name", ""))
        extras = mat.setdefault("extras", {})
        if mname in zone_map:
            extras["bob_material_zone"] = zone_map[mname]
        extras["bob_material_physical"] = PHYSICAL_PROFILE

    jbytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    pad = (4 - (len(jbytes) % 4)) % 4
    jbytes += b" " * pad
    total_len = 12 + 8 + len(jbytes) + len(bin_chunk)
    out = struct.pack("<4sII", magic, version, total_len) + struct.pack("<II", len(jbytes), jtype) + jbytes + bin_chunk
    glb_path.write_bytes(out)


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="Build canonical avian base GLB in Blender 5.3")
    ap.add_argument("--out", type=Path, required=True, help="Output .glb path")
    ap.add_argument("--blend", type=Path, default=None, help="Optional .blend debug output")
    args = ap.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tex_tmp = args.out.parent / "_gate1_tex_tmp"
    tex_tmp.mkdir(parents=True, exist_ok=True)

    mats = build_materials(tex_tmp)
    parts = build_all_avian_parts()
    _assign_part_materials_and_uvs(parts, mats)
    mesh_obj, vert_groups = _join_parts(parts)
    _paint_color_0(mesh_obj)
    add_morph_targets(mesh_obj)
    arm_obj = build_armature()
    assign_anatomical_weights(mesh_obj, arm_obj, vert_groups)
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
    _patch_glb_contract(args.out)

    # Cleanup temporary texture PNGs (already packed inside GLB)
    for f in tex_tmp.glob("*.png"):
        f.unlink(missing_ok=True)
    tex_tmp.rmdir()
    print(f"[build_avian_base] exported {args.out} ({args.out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
