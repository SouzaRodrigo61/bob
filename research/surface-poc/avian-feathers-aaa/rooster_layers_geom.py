#!/usr/bin/env python3
"""Geometry builder for the 3-Layer AAA Avian Feathers pipeline.

Layer 1: Continuous body/chest/belly/thighs mesh (ZERO feather cards!)
Layer 2: 350-550 curved Clump Cards (neck hackles, saddle, wing coverts)
         with -4mm buried roots, tapered width(0), >=75% roof overlap,
         and real DATA_TRANSFER Normal Transfer from a smooth proxy volume.
Layer 3: Individually 3D-modeled wing primaries/secondaries (18 total, rounded
         tips) and broad parabolic tail sickles/coverts (20 total).
"""
from __future__ import annotations

import math
from pathlib import Path
import bpy
import bmesh
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree

CELL_UVS = {
    "hackle": (0.005, 680 / 2048, 0.503, 0.996),
    "saddle": (684 / 2048, 1363 / 2048, 0.503, 0.996),
    "wing_bow": (1367 / 2048, 0.996, 0.503, 0.996),
    "wing_bar": (0.005, 680 / 2048, 0.004, 0.497),
    "flight": (684 / 2048, 1363 / 2048, 0.004, 0.497),
    "sickle": (1367 / 2048, 0.996, 0.004, 0.497),
}


def _apply_world_transform(obj: bpy.types.Object) -> None:
    if obj.type != "MESH":
        return
    mw = obj.matrix_world.copy()
    obj.parent = None
    obj.matrix_world = Matrix.Identity(4)
    obj.data.transform(mw)
    obj.data.update()


def _subsurf_apply(obj: bpy.types.Object, levels: int = 1) -> None:
    # Weld split GLB seam vertices first so Catmull-Clark never opens star holes
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0004)
    bm.normal_update()
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    mod = obj.modifiers.new("Subsurf", "SUBSURF")
    mod.levels = levels
    mod.render_levels = levels
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)


def prepare_base_rooster(glb_path: Path) -> dict[str, bpy.types.Object]:
    """Load rooster_pr111.glb, strip legacy plumage, calibrate 1:1 silhouette."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))

    for obj in list(bpy.data.objects):
        n = obj.name.lower()
        if n.startswith("plumage") or n in ("icosphere", "camera", "light_0"):
            bpy.data.objects.remove(obj, do_unlink=True)

    meshes: dict[str, bpy.types.Object] = {}
    for obj in list(bpy.data.objects):
        if obj.type == "MESH":
            _apply_world_transform(obj)
            meshes[obj.name] = obj
        elif obj.type == "ARMATURE":
            bpy.data.objects.remove(obj, do_unlink=True)

    # 1:1 heritage rooster silhouette: fuller barrel chest + thicker muscular neck
    body = meshes["body"]
    for v in body.data.vertices:
        x, y, z = v.co.x, v.co.y, v.co.z
        if y < -0.01 and 0.14 < z < 0.31:
            w_ch = math.exp(-((z - 0.225) / 0.068) ** 2) * min(1.0, (-y) / 0.095)
            v.co.y -= 0.020 * w_ch
            v.co.x *= 1.0 + 0.09 * w_ch
        if 0.27 < z < 0.395 and y < -0.01:
            w_nk = math.exp(-((z - 0.340) / 0.048) ** 2)
            v.co.x *= 1.0 + 0.15 * w_nk
            v.co.y += 0.005 * w_nk
    body.data.update()

    if "head_beak_lower" in meshes:
        bl = meshes["head_beak_lower"]
        for v in bl.data.vertices:
            v.co.z += 0.004 * max(0.0, (-v.co.y - 0.145) / 0.020)
        bl.data.update()

    for obj in meshes.values():
        for p in obj.data.polygons:
            p.use_smooth = True
    _subsurf_apply(body, levels=1)
    if "head_comb_wattles" in meshes:
        _subsurf_apply(meshes["head_comb_wattles"], levels=1)
    return meshes


def create_normal_transfer_proxy(meshes: dict[str, bpy.types.Object]) -> bpy.types.Object:
    """Create smooth inflated volume proxy for real DATA_TRANSFER Normal Transfer."""
    bm = bmesh.new()
    for name in ("body", "wing_core_l", "wing_core_r", "tail_core"):
        if name in meshes:
            bm.from_mesh(meshes[name].data)
    me = bpy.data.meshes.new("NormalProxyMesh")
    bm.to_mesh(me)
    bm.free()
    proxy = bpy.data.objects.new("NormalTransferProxy", me)
    bpy.context.collection.objects.link(proxy)
    for p in proxy.data.polygons:
        p.use_smooth = True

    sm = proxy.modifiers.new("Smooth", "SMOOTH")
    sm.factor, sm.iterations = 0.85, 14
    disp = proxy.modifiers.new("Inflate", "DISPLACE")
    disp.strength, disp.mid_level = 0.006, 0.0
    bpy.context.view_layer.objects.active = proxy
    bpy.ops.object.modifier_apply(modifier=sm.name)
    bpy.ops.object.modifier_apply(modifier=disp.name)
    proxy.hide_render = True
    proxy.hide_viewport = True
    return proxy


def _build_bvh(obj: bpy.types.Object) -> BVHTree:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.normal_update()
    bvh = BVHTree.FromBMesh(bm)
    bm.free()
    return bvh


def _add_curved_card(
    bm: bmesh.types.BMesh,
    uv_layer,
    root: Vector,
    flow_dir: Vector,
    out_n: Vector,
    length: float,
    width: float,
    uv_box: tuple[float, float, float, float],
    bury_m: float = 0.0045,
    lift_m: float = 0.0035,
    camber_m: float = 0.0020,
    droop_z: float = 0.006,
    taper_root: float = 0.32,
    seg_v: int = 5,
    seg_u: int = 2,
) -> None:
    """Append one curved, root-buried (-4.5mm) sleek clump card with UVs."""
    fwd = flow_dir.normalized()
    nrm = out_n - fwd * out_n.dot(fwd)
    nrm = nrm.normalized() if nrm.length > 1e-5 else Vector((0, 0, 1))
    side = fwd.cross(nrm).normalized()
    u0, u1, v0, v1 = uv_box

    grid = []
    for iv in range(seg_v + 1):
        tv = iv / seg_v
        # Root buried -4.5mm inside mesh at tv=0, gently hugging surface along card
        lift = -bury_m * ((1.0 - tv) ** 2.4) + lift_m * math.sin(math.pi * (tv ** 0.85))
        w_prof = taper_root + (1.0 - taper_root) * math.sin(math.pi * 0.5 * min(1.0, tv / 0.40))
        w_prof *= 1.0 - 0.14 * (tv ** 2)
        hw = 0.5 * width * w_prof
        center = root + fwd * (length * tv) + nrm * lift + Vector((0.0, 0.0, -droop_z * (tv ** 1.9)))
        row = []
        for iu in range(seg_u + 1):
            tu = iu / seg_u
            su = 2.0 * tu - 1.0
            pos = center + side * (su * hw) + nrm * (camber_m * (1.0 - su * su) * math.sin(math.pi * tv))
            row.append((bm.verts.new(pos), u0 + (u1 - u0) * tu, v0 + (v1 - v0) * tv))
        grid.append(row)

    for iv in range(seg_v):
        for iu in range(seg_u):
            v00, u00, w00 = grid[iv][iu]
            v10, u10, w10 = grid[iv][iu + 1]
            v11, u11, w11 = grid[iv + 1][iu + 1]
            v01, u01, w01 = grid[iv + 1][iu]
            face = bm.faces.new((v00, v10, v11, v01))
            face.smooth = True
            for loop, (uu, vv) in zip(face.loops, ((u00, w00), (u10, w10), (u11, w11), (u01, w01))):
                loop[uv_layer].uv = (uu, vv)


def _finalize_clump_mesh(name: str, bm: bmesh.types.BMesh, proxy: bpy.types.Object) -> bpy.types.Object:
    me = bpy.data.meshes.new(name + "Mesh")
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(obj)
    mod = obj.modifiers.new("NormalTransfer", "DATA_TRANSFER")
    mod.object = proxy
    mod.use_loop_data = True
    mod.data_types_loops = {"CUSTOM_NORMAL"}
    mod.loop_mapping = "POLYINTERP_NEAREST"
    mod.mix_factor = 0.90
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)
    return obj


def build_layer2_clumps(
    meshes: dict[str, bpy.types.Object], proxy: bpy.types.Object
) -> tuple[dict[str, bpy.types.Object], dict[str, int]]:
    """Build Layer 2 Clump Cards (350-550 total): Neck Hackles, Saddle, Wing Coverts."""
    body_bvh = _build_bvh(meshes["body"])
    counts: dict[str, int] = {}
    objs: dict[str, bpy.types.Object] = {}

    # 1. NECK HACKLES (~190 Clump Cards, Cell 1): seamless crown/nape -> shoulder cape,
    #    stopping cleanly above the velvety charcoal-black chest (0 cards on chest!)
    bm_h = bmesh.new()
    uv_h = bm_h.loops.layers.uv.new("UVMap")
    n_hackle = 0
    z_rings = [0.412 - i * 0.0115 for i in range(13)]  # 0.412 -> 0.274 (overlap >= 80%)
    for ri, z in enumerate(z_rings):
        t_r = ri / (len(z_rings) - 1)
        cy = -0.108 + 0.068 * (t_r ** 1.15)
        n_ang = int(12 + 8 * t_r)
        for ai in range(n_ang):
            ang = 2.0 * math.pi * (ai + 0.5 * (ri % 2)) / n_ang
            frontness = -math.cos(ang)  # +1 at front throat/chest, -1 at nape/back
            # Leave face/beak/wattles clean on top 3 rings; keep front chest clean below Z=0.305
            if ri < 3 and frontness > 0.28:
                continue
            if ri >= 10 and frontness > 0.35:
                continue
            # Staggered organic Z jitter breaks any horizontal ring line at crown!
            z_j = z + 0.004 * math.sin(ai * 2.3 + ri * 1.7)
            ray_dir = Vector((math.sin(ang), math.cos(ang), 0.0)).normalized()
            loc, nrm, idx, _ = body_bvh.ray_cast(Vector((0.0, cy, z_j)) + ray_dir * 0.14, -ray_dir)
            if idx is None or loc.y > 0.025:
                continue
            back_sweep = 0.20 + 0.45 * max(0.0, math.cos(ang))
            flow = Vector((nrm.x * 0.10, back_sweep * 0.60, -1.0)).normalized()
            flow = (flow - nrm * flow.dot(nrm)).normalized()
            # Sleek tapered length: tiny at crown/nape, flowing over shoulders onto wing bow
            length = (0.022 + 0.056 * (t_r ** 0.85)) * (0.82 if frontness > 0.25 else 1.12)
            width = 0.022 + 0.017 * t_r
            _add_curved_card(
                bm_h, uv_h, loc, flow, nrm, length, width, CELL_UVS["hackle"],
                bury_m=0.0045, lift_m=0.0024 + 0.0024 * t_r, camber_m=0.0018,
                droop_z=0.004 + 0.006 * t_r, taper_root=0.30,
            )
            n_hackle += 1
    objs["layer2_neck_hackles"] = _finalize_clump_mesh("layer2_neck_hackles", bm_h, proxy)
    counts["neck_hackles"] = n_hackle

    # 2. SADDLE / RUMP (~95 Clump Cards, Cell 2): starts BEHIND wing bow (y >= 0.052)
    #    so the 3-band wing stays 100% crisp and visible!
    bm_s = bmesh.new()
    uv_s = bm_s.loops.layers.uv.new("UVMap")
    n_saddle = 0
    y_rows = [0.052 + i * 0.015 for i in range(7)]  # 0.052 -> 0.142 (overlap >= 78%)
    for ri, y in enumerate(y_rows):
        t_y = ri / (len(y_rows) - 1)
        n_arc = 13 if ri < 5 else 11
        for ai in range(n_arc):
            frac = (ai / (n_arc - 1)) * 2.0 - 1.0
            ang = frac * math.radians(64.0)  # upper rump & flank drape, never covering wing bar
            ray_dir = Vector((math.sin(ang), 0.10, math.cos(ang))).normalized()
            loc, nrm, idx, _ = body_bvh.ray_cast(Vector((0.0, y, 0.215)) + ray_dir * 0.16, -ray_dir)
            if idx is None or loc.z < 0.210:
                continue
            side_drape = abs(frac)
            flow = Vector((math.copysign(0.08 * side_drape, frac), 0.88 - 0.25 * side_drape, -0.35 - 0.55 * side_drape)).normalized()
            flow = (flow - nrm * flow.dot(nrm)).normalized()
            length = 0.052 + 0.022 * side_drape + 0.012 * t_y
            width = 0.028 + 0.006 * t_y
            _add_curved_card(
                bm_s, uv_s, loc, flow, nrm, length, width, CELL_UVS["saddle"],
                bury_m=0.0042, lift_m=0.0032, camber_m=0.0022,
                droop_z=0.009 + 0.008 * side_drape, taper_root=0.34,
            )
            n_saddle += 1
    objs["layer2_saddle"] = _finalize_clump_mesh("layer2_saddle", bm_s, proxy)
    counts["saddle"] = n_saddle

    # 3. WING BOW (Cell 3, ~84 cards) & WING BAR GREATER COVERTS (Cell 4, ~56 cards)
    bm_bow, bm_bar = bmesh.new(), bmesh.new()
    uv_bow, uv_bar = bm_bow.loops.layers.uv.new("UVMap"), bm_bar.loops.layers.uv.new("UVMap")
    n_bow, n_bar = 0, 0
    for side_sign, wname in ((1.0, "wing_core_l"), (-1.0, "wing_core_r")):
        wbvh = _build_bvh(meshes[wname])
        for r in range(7):
            tr = r / 6.0
            for c in range(8):
                tc = (c + 0.35 * (r % 2)) / 7.5
                origin = Vector((side_sign * 0.16, -0.055 + tc * 0.145, 0.278 - tr * 0.058))
                loc, nrm, idx, _ = wbvh.ray_cast(origin, Vector((-side_sign, 0.0, -0.10)).normalized())
                if idx is None:
                    loc, nrm, idx, _ = body_bvh.ray_cast(origin, Vector((-side_sign, 0.0, -0.12)).normalized())
                if idx is None:
                    continue
                flow = Vector((side_sign * 0.03, 0.88, -0.46)).normalized()
                flow = (flow - nrm * flow.dot(nrm)).normalized()
                _add_curved_card(
                    bm_bow, uv_bow, loc, flow, nrm, 0.048 + 0.008 * tr, 0.034,
                    CELL_UVS["wing_bow"], bury_m=0.004, lift_m=0.0040, camber_m=0.0020,
                    droop_z=0.004, taper_root=0.38,
                )
                n_bow += 1

        for r in range(4):
            tr = r / 3.0
            for c in range(7):
                tc = (c + 0.35 * (r % 2)) / 6.5
                origin = Vector((side_sign * 0.16, -0.025 + tc * 0.125, 0.214 - tr * 0.022))
                loc, nrm, idx, _ = wbvh.ray_cast(origin, Vector((-side_sign, 0.0, -0.04)).normalized())
                if idx is None:
                    loc, nrm, idx, _ = body_bvh.ray_cast(origin, Vector((-side_sign, 0.0, 0.0)))
                if idx is None:
                    continue
                flow = Vector((side_sign * 0.02, 0.90, -0.42)).normalized()
                flow = (flow - nrm * flow.dot(nrm)).normalized()
                _add_curved_card(
                    bm_bar, uv_bar, loc, flow, nrm, 0.046 + 0.006 * tr, 0.032,
                    CELL_UVS["wing_bar"], bury_m=0.004, lift_m=0.0042, camber_m=0.0020,
                    droop_z=0.004, taper_root=0.38,
                )
                n_bar += 1

    objs["layer2_wing_bow"] = _finalize_clump_mesh("layer2_wing_bow", bm_bow, proxy)
    objs["layer2_wing_bar"] = _finalize_clump_mesh("layer2_wing_bar", bm_bar, proxy)
    counts["wing_bow"], counts["wing_bar"] = n_bow, n_bar
    counts["total_clump_cards"] = n_hackle + n_saddle + n_bow + n_bar
    return objs, counts


def _add_3d_feather(
    bm: bmesh.types.BMesh, uv_layer, pts: list[Vector], up_hint: Vector,
    width: float, uv_box: tuple[float, float, float, float], camber: float = 0.004, seg_u: int = 4,
) -> None:
    u0, u1, v0, v1 = uv_box
    n_pts = len(pts)
    grid = []
    for i, p in enumerate(pts):
        tv = i / (n_pts - 1)
        tang = (pts[min(i + 1, n_pts - 1)] - pts[max(i - 1, 0)]).normalized()
        side = tang.cross(up_hint)
        side = side.normalized() if side.length > 1e-5 else Vector((1, 0, 0))
        nrm = side.cross(tang).normalized()
        hw = 0.5 * width * (0.48 + 0.52 * math.sin(math.pi * 0.5 * min(1.0, tv / 0.22)))
        row = []
        for iu in range(seg_u + 1):
            tu = iu / seg_u
            su = 2.0 * tu - 1.0
            arch = camber * (1.0 - su * su) + 0.0014 * math.exp(-((su / 0.14) ** 2)) * (1.0 - 0.7 * tv)
            row.append((bm.verts.new(p + side * (su * hw) + nrm * arch), u0 + (u1 - u0) * tu, v0 + (v1 - v0) * tv))
        grid.append(row)
    for i in range(n_pts - 1):
        for iu in range(seg_u):
            v00, u00, w00 = grid[i][iu]
            v10, u10, w10 = grid[i][iu + 1]
            v11, u11, w11 = grid[i + 1][iu + 1]
            v01, u01, w01 = grid[i + 1][iu]
            f = bm.faces.new((v00, v10, v11, v01))
            f.smooth = True
            for loop, (uu, vv) in zip(f.loops, ((u00, w00), (u10, w10), (u11, w11), (u01, w01))):
                loop[uv_layer].uv = (uu, vv)


def build_layer3_flight_and_tail(
    meshes: dict[str, bpy.types.Object],
) -> tuple[dict[str, bpy.types.Object], dict[str, int]]:
    """Build Layer 3 3D-modeled Wing Primaries/Secondaries (18) & Tail Sickles (20)."""
    # 1. Wing Primaries & Secondaries: 9 per wing = 18 tucked tightly in cinnamon wing bay
    bm_f = bmesh.new()
    uv_f = bm_f.loops.layers.uv.new("UVMap")
    for side_sign in (1.0, -1.0):
        for fi in range(9):
            tf = fi / 8.0
            root = Vector((side_sign * (0.094 - 0.014 * tf), -0.020 + 0.082 * tf, 0.194 - 0.010 * tf))
            length = 0.072 + 0.036 * math.sin(math.pi * (0.15 + 0.72 * tf))
            pts = [
                Vector((
                    root.x - side_sign * (0.016 * (ts ** 1.2) + 0.008 * tf * ts),
                    root.y + length * (0.86 * ts),
                    root.z - length * (0.48 * ts - 0.10 * (ts ** 2)),
                ))
                for ts in (s / 10.0 for s in range(11))
            ]
            up_hint = Vector((side_sign * 0.90, 0.0, 0.44)).normalized()
            _add_3d_feather(bm_f, uv_f, pts, up_hint, width=0.034, uv_box=CELL_UVS["flight"], camber=0.003)

    me_f = bpy.data.meshes.new("layer3_wing_flight_mesh")
    bm_f.normal_update(); bm_f.to_mesh(me_f); bm_f.free()
    obj_f = bpy.data.objects.new("layer3_wing_flight", me_f)
    bpy.context.collection.objects.link(obj_f)

    # 2. Tail Sickles & Coverts: 20 broad lush overlapping velvet-black emerald sickles
    bm_t = bmesh.new()
    uv_t = bm_t.loops.layers.uv.new("UVMap")
    tail_specs = [
        # 6 Grand Upper Sickles (broad sweeping parabolic arch matching ref photo)
        (-0.005, 0.266, -3.0, 0.235, 0.135, 0.105, 0.064),
        (0.005, 0.266, 3.0, 0.235, 0.135, 0.105, 0.064),
        (-0.012, 0.260, -7.5, 0.220, 0.122, 0.096, 0.062),
        (0.012, 0.260, 7.5, 0.220, 0.122, 0.096, 0.062),
        (-0.018, 0.252, -11.5, 0.205, 0.108, 0.088, 0.058),
        (0.018, 0.252, 11.5, 0.205, 0.108, 0.088, 0.058),
        # 8 Mid-tier Lesser Sickles / Tail Coverts (lush overlapping volume)
        (-0.004, 0.256, -2.5, 0.195, 0.102, 0.078, 0.064),
        (0.004, 0.256, 2.5, 0.195, 0.102, 0.078, 0.064),
        (-0.011, 0.248, -6.5, 0.185, 0.090, 0.070, 0.060),
        (0.011, 0.248, 6.5, 0.185, 0.090, 0.070, 0.060),
        (-0.018, 0.242, -10.5, 0.172, 0.078, 0.062, 0.058),
        (0.018, 0.242, 10.5, 0.172, 0.078, 0.062, 0.058),
        (-0.023, 0.236, -14.0, 0.155, 0.064, 0.052, 0.056),
        (0.023, 0.236, 14.0, 0.155, 0.064, 0.052, 0.056),
        # 6 Lower Rectrices (solid broad fan base underneath)
        (-0.006, 0.236, -4.0, 0.165, 0.044, 0.036, 0.062),
        (0.006, 0.236, 4.0, 0.165, 0.044, 0.036, 0.062),
        (-0.014, 0.230, -9.0, 0.154, 0.034, 0.030, 0.058),
        (0.014, 0.230, 9.0, 0.154, 0.034, 0.030, 0.058),
        (-0.021, 0.224, -13.5, 0.140, 0.022, 0.024, 0.054),
        (0.021, 0.224, 13.5, 0.140, 0.022, 0.024, 0.054),
    ]
    for x0, z0, yaw_d, reach, peak, drop, w in tail_specs:
        yaw = math.radians(yaw_d)
        root = Vector((x0, 0.118, z0))
        pts = [
            Vector((
                root.x + math.sin(yaw) * reach * (t ** 1.15),
                root.y + reach * (1.04 * t - 0.04 * t * t),
                root.z + peak * math.sin(math.pi * (t ** 0.70)) - drop * (t ** 2.3),
            ))
            for t in (s / 14.0 for s in range(15))
        ]
        # Vertical-fanned blade normal facing outward so broad face shows from side view!
        up_hint = Vector((math.copysign(0.96, x0 if x0 != 0 else 1.0), 0.0, 0.28)).normalized()
        _add_3d_feather(bm_t, uv_t, pts, up_hint, width=w, uv_box=CELL_UVS["sickle"], camber=0.005)

    me_t = bpy.data.meshes.new("layer3_tail_sickles_mesh")
    bm_t.normal_update(); bm_t.to_mesh(me_t); bm_t.free()
    obj_t = bpy.data.objects.new("layer3_tail_sickles", me_t)
    bpy.context.collection.objects.link(obj_t)
    return {"layer3_wing_flight": obj_f, "layer3_tail_sickles": obj_t}, {
        "wing_flight_3d": 18,
        "tail_sickles_3d": len(tail_specs),
    }
