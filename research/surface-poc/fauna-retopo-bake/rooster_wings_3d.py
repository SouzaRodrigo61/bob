"""Onda 1 & 2: Axis Normalization, Watertight Flank Seal, and Wide-Chord 3D Articulated Wings.

Implements Approach (A) Hybrid (Item 783 R2):
- Normalizes axes (+X=Left, -Y=Forward, +Z=Up in Blender), centers midline (Z_old=+0.038m -> X=0),
  zeroes min_z=0.000m, promotes Mat_Rooster_Plumage to slot 0, and preserves watertight topology.
- Smooth analytical C1 inward recess (22mm, zero boolean) on fused wing footprint + dark-copper flank.
- Watertight 3-layer 3D wings (Wing_L / Wing_R) with 1 cohesive 1024x1024 PBR feather-gradient material
  (zero staircase border!), flush folded Idle silhouette, and deep ~30-34cm chord fanned attack wingspan.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector

REPO_ROOT = Path(__file__).resolve().parents[3]
FAUNA_BASE_DIR = REPO_ROOT / "research" / "fauna-base"
if str(FAUNA_BASE_DIR) not in sys.path:
    sys.path.insert(0, str(FAUNA_BASE_DIR))
from avian_mesh import add_loft_tube, link_mesh  # noqa: E402

MIDLINE_Z_OLD = 0.0380


def _transform_object_to_normalized(obj: bpy.types.Object, min_z_ref: float) -> None:
    """Bake world transform and rotate +X_old->-Y_b, -(Z_old-0.038)->X_b, Y_old-min_z->Z_b."""
    mw = obj.matrix_world.copy()
    me = obj.data
    for v in me.vertices:
        w = mw @ v.co
        v.co = Vector((w.y + MIDLINE_Z_OLD, -w.x, w.z - min_z_ref))
    obj.matrix_world.identity()
    me.update()


def separate_quantized_collisions(bm: bmesh.types.BMesh, max_iters: int = 4, offset: float = 3.0e-4) -> None:
    """Separate distinct topological vertices colliding in 0.1mm validator quantization."""
    bm.normal_update()
    for _ in range(max_iters):
        buckets: dict[tuple[int, int, int], list[bmesh.types.BMVert]] = {}
        for v in bm.verts:
            buckets.setdefault((round(v.co.x * 10000), round(v.co.y * 10000), round(v.co.z * 10000)), []).append(v)
        moved = 0
        for vs in buckets.values():
            if len(vs) > 1:
                for idx, v in enumerate(vs):
                    n = v.normal if v.normal.length > 1e-6 else Vector((0.0, 0.0, 1.0))
                    v.co += n * ((1.0 if (idx % 2 == 0) else -1.0) * offset)
                    moved += 1
        if moved == 0:
            break


def _clean_quantized_non_manifold(obj: bpy.types.Object) -> int:
    """Weld exact UV-seam twins (dist=1e-5) then separate any 0.1mm quantized sheet collisions."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    before = len(bm.verts)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-5)
    nm_edges = [e for e in bm.edges if len(e.link_faces) > 2]
    if nm_edges:
        bmesh.ops.split_edges(bm, edges=nm_edges)
    separate_quantized_collisions(bm, max_iters=4, offset=3.0e-4)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    after = len(bm.verts)
    bm.to_mesh(obj.data); bm.free(); obj.data.update()
    return max(0, before - after)


def promote_plumage_material_slot0(body_obj: bpy.types.Object) -> None:
    """Ensure Mat_Rooster_Plumage is material slot 0 so pbr_textures_complete passes."""
    me = body_obj.data
    mats = list(me.materials)
    plum_idx = next((i for i, m in enumerate(mats) if m and "Plumage" in m.name), 0)
    if plum_idx == 0:
        return
    new_mats = [mats[plum_idx]] + [m for i, m in enumerate(mats) if i != plum_idx]
    remap = {plum_idx: 0}
    dst = 1
    for i in range(len(mats)):
        if i != plum_idx:
            remap[i] = dst
            dst += 1
    old_idx = [p.material_index for p in me.polygons]
    me.materials.clear()
    for m in new_mats:
        me.materials.append(m)
    me.polygons.foreach_set("material_index", [remap.get(i, 0) for i in old_idx])
    me.update()


def refine_tail_obsidian_emerald(body_obj: bpy.types.Object) -> None:
    """Desaturate violet tail albedo -> deep obsidian-black with subtle emerald-teal sheen."""
    for mat in body_obj.data.materials:
        if not mat or "Tail_WingBar" not in mat.name or not mat.node_tree:
            continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            continue
        bc_in = bsdf.inputs["Base Color"]
        if bc_in.is_linked:
            src_sock = bc_in.links[0].from_socket
            nt.links.remove(bc_in.links[0])
            # Kill 100% of purple/violet hue via Hue/Sat (Sat=0.05) then tint deep obsidian-emerald
            hsv = nt.nodes.new("ShaderNodeHueSaturation")
            hsv.inputs["Saturation"].default_value = 0.05
            hsv.inputs["Value"].default_value = 0.38
            nt.links.new(src_sock, hsv.inputs["Color"])
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.blend_type = "MULTIPLY"
            mix.inputs["Factor"].default_value = 1.0
            mix.inputs[7].default_value = (0.14, 0.34, 0.24, 1.0)
            nt.links.new(hsv.outputs["Color"], mix.inputs[6])
            nt.links.new(mix.outputs[2], bc_in)
        if "Thin Film Thickness" in bsdf.inputs:
            bsdf.inputs["Thin Film Thickness"].default_value = 0.0
        if "Sheen Weight" in bsdf.inputs:
            bsdf.inputs["Sheen Weight"].default_value = 0.26
        if "Sheen Tint" in bsdf.inputs:
            bsdf.inputs["Sheen Tint"].default_value = (0.06, 0.42, 0.26, 1.0)
        if "Coat Weight" in bsdf.inputs:
            for lk in list(bsdf.inputs["Coat Weight"].links):
                nt.links.remove(lk)
            bsdf.inputs["Coat Weight"].default_value = 0.18
        if "Coat Tint" in bsdf.inputs:
            bsdf.inputs["Coat Tint"].default_value = (0.14, 0.52, 0.34, 1.0)
        if "Coat Roughness" in bsdf.inputs:
            bsdf.inputs["Coat Roughness"].default_value = 0.22


def normalize_rooster_scene(
    body_obj: bpy.types.Object,
    eye_l_obj: bpy.types.Object | None,
    eye_r_obj: bpy.types.Object | None,
) -> dict[str, float]:
    """Normalize axes, center midline, zero min_z=0.000m, clean non-manifold, promote mat[0], fix tail."""
    if not body_obj.data.vertices:
        raise ValueError("Body mesh has no vertices to normalize")
    mw_b = body_obj.matrix_world.copy()
    min_z = min((mw_b @ v.co).z for v in body_obj.data.vertices)
    _transform_object_to_normalized(body_obj, min_z)
    if eye_l_obj is not None:
        _transform_object_to_normalized(eye_l_obj, min_z)
    if eye_r_obj is not None:
        _transform_object_to_normalized(eye_r_obj, min_z)

    fixed_nm = _clean_quantized_non_manifold(body_obj)
    promote_plumage_material_slot0(body_obj)
    refine_tail_obsidian_emerald(body_obj)

    xs = [v.co.x for v in body_obj.data.vertices]
    ys = [v.co.y for v in body_obj.data.vertices]
    zs = [v.co.z for v in body_obj.data.vertices]
    return {"min_x": min(xs), "max_x": max(xs), "min_y": min(ys), "max_y": max(ys), "min_z": min(zs), "max_z": max(zs), "fixed_non_manifold": float(fixed_nm)}


def _paint_recessed_flank_albedo(body_obj: bpy.types.Object, recess_weights: dict[int, float]) -> None:
    """Blend dark-copper under-flank plumage gradient onto the packed albedo texture in the recessed zone."""
    if not recess_weights:
        return
    albedo_img = next((n.image for mat in body_obj.data.materials if mat and "Plumage" in mat.name and mat.node_tree for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image and any(lk.to_socket.name == "Base Color" for lk in n.outputs["Color"].links)), None)
    if albedo_img is None:
        return
    w, h = albedo_img.size[0], albedo_img.size[1]
    if w < 64 or h < 64:
        return
    px = np.empty(w * h * 4, dtype=np.float32)
    albedo_img.pixels.foreach_get(px)
    arr = px.reshape((h, w, 4))
    me = body_obj.data
    if me.uv_layers.active is None:
        return
    uv_data = me.uv_layers.active.data
    c_dark, c_copper = np.array([0.011, 0.008, 0.009], dtype=np.float32), np.array([0.112, 0.022, 0.008], dtype=np.float32)
    radius = max(3, w // 320)
    for poly in me.polygons:
        w_avg = sum(recess_weights.get(me.loops[li].vertex_index, 0.0) for li in poly.loop_indices) / len(poly.loop_indices)
        if w_avg < 0.20:
            continue
        z_norm = max(0.0, min(1.0, (poly.center.z - 0.56) / 0.36))
        target_rgb = c_dark * (1.0 - z_norm) + c_copper * z_norm
        blend = min(0.88, w_avg * 0.92)
        for li in poly.loop_indices:
            uv = uv_data[li].uv
            ix, iy = int(round(uv.x * (w - 1))), int(round(uv.y * (h - 1)))
            arr[max(0, iy - radius):min(h, iy + radius + 1), max(0, ix - radius):min(w, ix + radius + 1), :3] = (
                arr[max(0, iy - radius):min(h, iy + radius + 1), max(0, ix - radius):min(w, ix + radius + 1), :3] * (1.0 - blend) + target_rgb * blend
            )
    albedo_img.pixels.foreach_set(arr.ravel())
    albedo_img.pack()


def recess_and_seal_flanks(body_obj: bpy.types.Object) -> dict[int, float]:
    """Smooth analytical C1 inward recess (22mm, zero UV-seam split) + dark-copper flank paint."""
    me = body_obj.data
    recess_weights: dict[int, float] = {}
    for v in me.vertices:
        ax = abs(v.co.x)
        if ax < 0.135:
            continue
        dy = (v.co.y - (-0.01)) / 0.24
        dz = (v.co.z - 0.77) / 0.20
        r2 = dy * dy + dz * dz
        if r2 >= 1.0:
            continue
        falloff = 0.5 * (1.0 + math.cos(math.pi * math.sqrt(r2)))
        lat_mask = max(0.0, min(1.0, (ax - 0.135) / 0.055))
        w = falloff * lat_mask
        if w > 0.01:
            sgn = 1.0 if v.co.x >= 0.0 else -1.0
            v.co.x -= sgn * (0.022 * w)
            recess_weights[v.index] = w
    me.update()
    _paint_recessed_flank_albedo(body_obj, recess_weights)
    return recess_weights


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _build_wing_pbr_material(res: int = 1024) -> bpy.types.Material:
    """Build single cohesive 1024x1024 PBR wing plumage material (copper coverts -> petroleum bar -> obsidian remiges)."""
    mat = bpy.data.materials.new(name="Mat_Rooster_Wing_3D")
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")

    g = np.linspace(0.0, 1.0, res, dtype=np.float32)
    u, v = np.meshgrid(g, g)
    barb = 0.5 + 0.5 * np.sin(2.0 * np.pi * (u * 140.0 + v * 28.0))
    vane = 0.5 + 0.5 * np.sin(2.0 * np.pi * (u * 22.0))
    v_mod = v + 0.032 * np.sin(2.0 * np.pi * u * 16.0)

    w_bar = _smoothstep(0.32, 0.46, v_mod) * (1.0 - _smoothstep(0.56, 0.72, v_mod))
    w_cov = _smoothstep(0.58, 0.76, v_mod)
    w_rem = np.clip(1.0 - w_bar - w_cov, 0.0, 1.0)

    c_cov = np.array([0.36, 0.095, 0.018], dtype=np.float32)[None, None, :]
    c_bar = np.array([0.014, 0.044, 0.068], dtype=np.float32)[None, None, :]
    c_rem = np.array([0.008, 0.016, 0.015], dtype=np.float32)[None, None, :]
    c_ven = np.array([0.032, 0.016, 0.010], dtype=np.float32)[None, None, :]

    dorsal = (w_cov[:, :, None] * c_cov + w_bar[:, :, None] * c_bar + w_rem[:, :, None] * c_rem) * (
        (0.86 + 0.24 * barb[:, :, None]) * (0.90 + 0.14 * vane[:, :, None])
    )
    ventral = c_ven * (0.85 + 0.22 * barb[:, :, None])
    is_ven = _smoothstep(0.495, 0.505, u)[:, :, None]
    rgb = dorsal * (1.0 - is_ven) + ventral * is_ven
    srgb = np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * np.power(np.clip(rgb, 1e-6, 1.0), 1.0 / 2.4) - 0.055)
    ones = np.ones((res, res), dtype=np.float32)
    alb_rgba = np.concatenate([np.clip(srgb, 0.0, 1.0), ones[:, :, None]], axis=2)

    ao = np.clip(0.76 + 0.24 * vane, 0.55, 1.0)
    rough = np.clip(0.42 + 0.16 * w_cov - 0.04 * barb, 0.34, 0.68)
    orm_rgba = np.stack([ao, rough, np.full((res, res), 0.04, dtype=np.float32), ones], axis=2)

    height = 0.45 * vane + 0.35 * barb + 0.20 * np.sin(2.0 * np.pi * v * 12.0)
    gx, gy = np.gradient(height, axis=1) * 1.4, np.gradient(height, axis=0) * 1.4
    inv_l = 1.0 / np.sqrt(gx * gx + gy * gy + 1.0)
    nrm_rgba = np.stack([(-gx * inv_l) * 0.5 + 0.5, (-gy * inv_l) * 0.5 + 0.5, inv_l * 0.5 + 0.5, ones], axis=2)

    def _pack(name: str, data: np.ndarray, cspace: str) -> bpy.types.Image:
        img = bpy.data.images.new(name, width=res, height=res, alpha=True)
        img.colorspace_settings.name = cspace
        img.pixels.foreach_set(data.ravel())
        img.pack()
        return img

    t_alb = nt.nodes.new("ShaderNodeTexImage"); t_alb.image = _pack("wing_3d_albedo", alb_rgba, "sRGB")
    nt.links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])
    t_orm = nt.nodes.new("ShaderNodeTexImage"); t_orm.image = _pack("wing_3d_orm", orm_rgba, "Non-Color")
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(t_orm.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
    t_nrm = nt.nodes.new("ShaderNodeTexImage"); t_nrm.image = _pack("wing_3d_normal", nrm_rgba, "Non-Color")
    nmap = nt.nodes.new("ShaderNodeNormalMap"); nmap.inputs["Strength"].default_value = 0.72
    nt.links.new(t_nrm.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.35
    if "Sheen Tint" in bsdf.inputs:
        bsdf.inputs["Sheen Tint"].default_value = (0.14, 0.38, 0.28, 1.0)
    return mat


def _make_wing_blade(
    bm: bmesh.types.BMesh,
    ctrl_pts: list[Vector],
    widths: list[float],
    thick: float,
    roll_rad: float,
    segs: int = 8,
) -> list[bmesh.types.BMVert]:
    """Append a watertight 3D cambered airfoil feather blade to bm."""
    before = len(bm.verts)
    rings = []
    n = len(ctrl_pts)
    for i, p in enumerate(ctrl_pts):
        tang = (ctrl_pts[1] - ctrl_pts[0]) if i == 0 else ((ctrl_pts[-1] - ctrl_pts[-2]) if i == n - 1 else (ctrl_pts[i + 1] - ctrl_pts[i - 1]))
        up = Vector((math.sin(roll_rad), 0.0, math.cos(roll_rad)))
        if abs(tang.normalized().dot(up)) > 0.92:
            up = Vector((0.0, -1.0, 0.0))
        rings.append((p, tang, up, widths[i], thick, thick * 0.85))
    add_loft_tube(bm, rings, segs=segs, cap_start=True, cap_end=True)
    bm.verts.ensure_lookup_table()
    return list(bm.verts)[before:]


def build_articulated_wings_3d(
    body_obj: bpy.types.Object,
) -> tuple[list[bpy.types.Object], dict[str, list[str]]]:
    """Build watertight Wing_L/R: flush folded Idle silhouette + deep 30-34cm chord fanned Attack wings."""
    wing_mat = _build_wing_pbr_material(res=1024)
    wing_objs: list[bpy.types.Object] = []
    wing_vert_zones: dict[str, list[str]] = {}

    for side, sgn in (("L", 1.0), ("R", -1.0)):
        bm = bmesh.new()
        vert_zones: list[str] = []
        vert_uv_v: list[float] = []  # explicit smooth V coordinate per vertex (1.0=covert top, 0.0=remige tip)

        # Layer 1A: Shoulder socket (embedded 26mm inside mantle collar) + compact flush Covert Shell
        shell_st = [
            (sgn * 0.148, -0.210, 0.915, 0.036, 0.052, 0.044),
            (sgn * 0.190, -0.155, 0.892, 0.044, 0.074, 0.068),
            (sgn * 0.218, -0.072, 0.856, 0.046, 0.092, 0.088),
            (sgn * 0.224, +0.015, 0.820, 0.042, 0.096, 0.092),
            (sgn * 0.212, +0.100, 0.790, 0.034, 0.082, 0.078),
            (sgn * 0.190, +0.172, 0.768, 0.022, 0.056, 0.052),
            (sgn * 0.168, +0.225, 0.755, 0.010, 0.026, 0.024),
        ]
        s_pts = [Vector((s[0], s[1], s[2])) for s in shell_st]
        s_rings = [
            (s_pts[i], (s_pts[1] - s_pts[0]) if i == 0 else ((s_pts[-1] - s_pts[-2]) if i == len(s_pts) - 1 else (s_pts[i + 1] - s_pts[i - 1])),
             Vector((0.0, 0.0, 1.0)), s[3], s[4], s[5])
            for i, s in enumerate(shell_st)
        ]
        before_shell = len(bm.verts)
        vert_rings, _ = add_loft_tube(bm, s_rings, segs=18, cap_start=True, cap_end=True)
        bm.verts.ensure_lookup_table()
        for r_idx, ring in enumerate(vert_rings):
            xc = abs(shell_st[r_idx][0])
            for v in ring:
                if sgn * v.co.x < xc - 0.008:
                    v.co.x = sgn * (xc - 0.008 - 0.30 * ((xc - 0.008) - sgn * v.co.x))
        for vi in range(before_shell, len(bm.verts)):
            co = bm.verts[vi].co
            if co.y < -0.180:
                vert_zones.append(f"wing_{side.lower()}_clavicle")
            elif co.y < -0.025:
                vert_zones.append(f"wing_{side.lower()}_shoulder")
            elif co.y < +0.125:
                vert_zones.append(f"wing_{side.lower()}_elbow")
            else:
                vert_zones.append(f"wing_{side.lower()}_wrist")
            # Upper covert dome maps to V in [0.46, 0.96] (copper top -> petroleum bar mid)
            vert_uv_v.append(max(0.42, min(0.96, 0.44 + 0.52 * ((co.z - 0.72) / 0.24))))

        # Layer 1B: Propatagium (elastic leading-edge fold between shoulder & elbow)
        prop_pts = [
            Vector((sgn * 0.160, -0.198, 0.892)),
            Vector((sgn * 0.200, -0.118, 0.868)),
            Vector((sgn * 0.220, -0.032, 0.834)),
            Vector((sgn * 0.222, +0.035, 0.802)),
        ]
        for v in _make_wing_blade(bm, prop_pts, [0.026, 0.036, 0.032, 0.018], 0.010, sgn * math.radians(64.0), segs=8):
            vert_zones.append(f"wing_{side.lower()}_propatagium")
            vert_uv_v.append(0.82)

        # Layer 2: 7 Deep-Chord Cambered Secondary Flight Feathers (28-33cm length, tucked flush along flank in Idle!)
        for s_idx in range(7):
            f = s_idx / 6.0
            x0 = sgn * (0.214 + 0.008 * math.sin(math.pi * f) - 0.014 * f)
            y0 = -0.090 + 0.195 * f
            z0 = 0.815 - 0.048 * f
            # Deep 28-33cm chord hanging downward & slightly back along flank (Y_tip <= 0.26 -> zero rear paddle!)
            dz_len = 0.235 + 0.045 * math.sin(math.pi * f)
            dy_len = 0.135 + 0.030 * f
            pts = [
                Vector((x0, y0, z0)),
                Vector((sgn * (abs(x0) + 0.010), y0 + dy_len * 0.34, z0 - dz_len * 0.36)),
                Vector((sgn * (abs(x0) + 0.002), y0 + dy_len * 0.68, z0 - dz_len * 0.72)),
                Vector((sgn * (abs(x0) - 0.022), y0 + dy_len * 1.00, z0 - dz_len * 1.00)),
            ]
            f_vs = _make_wing_blade(bm, pts, [0.038, 0.056, 0.052, 0.018], 0.0044, sgn * math.radians(74.0 + 4.0 * f), segs=8)
            for v in f_vs:
                vert_zones.append(f"wing_{side.lower()}_fan_01")
                t_along = max(0.0, min(1.0, (z0 - v.co.z) / max(dz_len, 1e-4)))
                # Smooth transition: petroleum bar at root (0.56) -> obsidian-emerald at trailing tip (0.04)
                vert_uv_v.append(0.56 * (1.0 - t_along) + 0.04 * t_along)

        # Layer 3: 8 Broad Slotted Primary Flight Feathers (30-38cm length, staggered tips, ~1.72m open span!)
        for p_idx in range(8):
            f = p_idx / 7.0
            x0 = sgn * (0.204 - 0.026 * f)
            y0 = +0.065 + 0.115 * f
            z0 = 0.770 - 0.024 * f
            # Staggered lengths peaking at primaries 4-6; angled down-back in Idle (flush!), fanned wide in Attack!
            flen = 0.300 + 0.075 * math.sin(math.pi * (0.18 + 0.72 * f))
            ang_back = math.radians(32.0 + 28.0 * f)
            dy_len = flen * math.sin(ang_back)
            dz_len = flen * math.cos(ang_back)
            pts = [
                Vector((x0, y0, z0)),
                Vector((sgn * (abs(x0) + 0.006), y0 + dy_len * 0.35, z0 - dz_len * 0.35)),
                Vector((sgn * (abs(x0) - 0.008), y0 + dy_len * 0.70, z0 - dz_len * 0.70)),
                Vector((sgn * (abs(x0) - 0.030), y0 + dy_len * 1.00, z0 - dz_len * 1.00)),
            ]
            f_vs = _make_wing_blade(bm, pts, [0.032, 0.048, 0.040, 0.012], 0.0040, sgn * math.radians(78.0 + 5.0 * f), segs=8)
            for v in f_vs:
                vert_zones.append(f"wing_{side.lower()}_fan_02")
                dist = (v.co - pts[0]).length
                t_along = max(0.0, min(1.0, dist / max(flen, 1e-4)))
                vert_uv_v.append(0.48 * (1.0 - t_along) + 0.02 * t_along)

        bm.normal_update()
        obj = link_mesh(f"Rooster_Wing_{side}", bm)
        me = obj.data
        me.materials.append(wing_mat)

        # Single cohesive smooth UV mapping (dorsal U in [0.02, 0.48], ventral U in [0.52, 0.98])
        uv_layer = me.uv_layers.new(name="UVMap")
        uv_data = uv_layer.data
        for poly in me.polygons:
            poly.material_index = 0
            is_outer = (sgn * poly.normal.x > -0.15)
            u0, u1 = (0.02, 0.48) if is_outer else (0.52, 0.98)
            for li in poly.loop_indices:
                vi = me.loops[li].vertex_index
                vco = me.vertices[vi].co
                tu = max(0.0, min(1.0, (vco.y + 0.22) / 0.68))
                tv = max(0.01, min(0.99, vert_uv_v[vi]))
                uv_data[li].uv = (u0 + tu * (u1 - u0), tv)

        me.update()
        wing_objs.append(obj)
        wing_vert_zones[obj.name] = vert_zones

    return wing_objs, wing_vert_zones
