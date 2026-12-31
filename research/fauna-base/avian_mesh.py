"""Core quad-flow Catmull-Clark avian body, neck, head, comb, wattles, eye, and beak (Blender 5.3)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import bmesh
import bpy
from mathutils import Vector

MAT_NAMES: tuple[str, ...] = (
    "crista_barbela",   # 0: comb, wattles, earlobes, eye-ring/facial skin
    "bico_corneo",      # 1: beak, claws, spurs
    "pescoco_hackles",  # 2: crown, nape, neck hackles, rear saddle
    "corpo_peito",      # 3: chest, belly, central back, thighs
    "asa_voo",          # 4: solid folded wing (shoulder + coverts + remiges)
    "cauda_foice",      # 5: inverted-V rectrices + arching sickles
    "pata_podoteca",    # 6: scaled tarsus + 4 toes (cylindrical UV)
    "olho_cornea",      # 7: radiant amber-orange iris + sharp black pupil + wet cornea
)

# Non-overlapping UV0 tiles per material zone inside [0, 1]^2
UV_TILES: tuple[tuple[float, float, float, float], ...] = (
    (0.02, 0.02, 0.23, 0.46),  # 0 crista_barbela
    (0.26, 0.02, 0.47, 0.46),  # 1 bico_corneo
    (0.50, 0.02, 0.73, 0.46),  # 2 pescoco_hackles
    (0.76, 0.02, 0.98, 0.46),  # 3 corpo_peito
    (0.02, 0.52, 0.34, 0.98),  # 4 asa_voo
    (0.37, 0.52, 0.67, 0.98),  # 5 cauda_foice
    (0.70, 0.52, 0.98, 0.98),  # 6 pata_podoteca (cylindrical U=0.5 front, V=knee->toe)
)


@dataclass
class PartSpec:
    """Metadata for a single watertight organic sub-shell before joining."""

    name: str
    obj: bpy.types.Object
    rig_group: str
    mat_idx: int
    subsurf: int = 2
    uv_mode: str = "box"  # "tube", "cyl_leg", "wing", "feather", "box"
    preserve_face_mats: bool = False
    extra: dict[str, float] = field(default_factory=dict)


def link_mesh(name: str, bm: bmesh.types.BMesh) -> bpy.types.Object:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def add_loft_tube(
    bm: bmesh.types.BMesh,
    rings: Sequence[tuple[Vector, Vector, Vector, float, float, float]],
    segs: int = 16,
    cap_start: bool = True,
    cap_end: bool = True,
    keel_bias: float = 0.0,
) -> tuple[list[list[bmesh.types.BMVert]], list[list[bmesh.types.BMFace]]]:
    """Loft a closed watertight quad tube along oriented elliptical cross-sections."""
    vert_rings: list[list[bmesh.types.BMVert]] = []
    for center, tangent, up_hint, rx, rz_top, rz_bot in rings:
        t = tangent.normalized()
        right = up_hint.cross(t)
        if right.length < 1e-6:
            right = Vector((1.0, 0.0, 0.0))
        else:
            right.normalize()
        up = t.cross(right).normalized()
        ring_v: list[bmesh.types.BMVert] = []
        for i in range(segs):
            ang = 2.0 * math.pi * i / segs
            ca, sa = math.cos(ang), math.sin(ang)
            rz = rz_top if sa >= 0.0 else rz_bot
            x_scale = 1.0 - keel_bias * max(0.0, -sa) * 0.25
            pt = center + right * (ca * rx * x_scale) + up * (sa * rz)
            ring_v.append(bm.verts.new(pt))
        vert_rings.append(ring_v)

    band_faces: list[list[bmesh.types.BMFace]] = []
    for r in range(len(vert_rings) - 1):
        r0, r1 = vert_rings[r], vert_rings[r + 1]
        bf: list[bmesh.types.BMFace] = []
        for i in range(segs):
            j = (i + 1) % segs
            bf.append(bm.faces.new((r0[i], r0[j], r1[j], r1[i])))
        band_faces.append(bf)

    if cap_start:
        c0 = rings[0][0] - rings[0][1].normalized() * max(0.0018, 0.30 * min(rings[0][3], rings[0][4]))
        vc = bm.verts.new(c0)
        r0 = vert_rings[0]
        for i in range(segs):
            j = (i + 1) % segs
            bm.faces.new((r0[j], r0[i], vc))
    if cap_end:
        ce = rings[-1][0] + rings[-1][1].normalized() * max(0.0018, 0.30 * min(rings[-1][3], rings[-1][4]))
        vc = bm.verts.new(ce)
        re = vert_rings[-1]
        for i in range(segs):
            j = (i + 1) % segs
            bm.faces.new((re[i], re[j], vc))
    return vert_rings, band_faces


def _body_stations(variant: str) -> list[tuple[float, float, float, float, float]]:
    if variant == "hen":
        return [
            (+0.114, 0.236, 0.022, 0.018, 0.018),
            (+0.098, 0.228, 0.044, 0.036, 0.042),
            (+0.074, 0.220, 0.064, 0.046, 0.062),
            (+0.042, 0.214, 0.078, 0.052, 0.078),
            (+0.005, 0.212, 0.084, 0.054, 0.084),
            (-0.032, 0.215, 0.084, 0.054, 0.082),
            (-0.068, 0.224, 0.078, 0.054, 0.076),
            (-0.098, 0.240, 0.066, 0.050, 0.062),
            (-0.116, 0.264, 0.052, 0.042, 0.046),
            (-0.122, 0.292, 0.041, 0.038, 0.038),
            (-0.118, 0.320, 0.033, 0.032, 0.031),
            (-0.114, 0.346, 0.026, 0.027, 0.026),
            (-0.117, 0.368, 0.024, 0.024, 0.024),
            (-0.132, 0.376, 0.021, 0.021, 0.022),
            (-0.147, 0.370, 0.017, 0.016, 0.018),
            (-0.159, 0.362, 0.011, 0.011, 0.012),
        ]
    return [
        (+0.132, 0.275, 0.022, 0.018, 0.018),
        (+0.115, 0.268, 0.044, 0.036, 0.040),
        (+0.088, 0.260, 0.064, 0.048, 0.062),
        (+0.052, 0.254, 0.078, 0.054, 0.078),
        (+0.012, 0.252, 0.084, 0.056, 0.084),
        (-0.030, 0.254, 0.086, 0.058, 0.086),
        (-0.072, 0.262, 0.082, 0.060, 0.082),
        (-0.110, 0.278, 0.072, 0.058, 0.070),
        (-0.136, 0.302, 0.058, 0.048, 0.052),
        (-0.146, 0.332, 0.046, 0.044, 0.044),
        (-0.140, 0.365, 0.036, 0.036, 0.035),
        (-0.132, 0.398, 0.029, 0.030, 0.029),
        (-0.134, 0.426, 0.027, 0.028, 0.027),
        (-0.148, 0.438, 0.024, 0.024, 0.025),
        (-0.165, 0.433, 0.019, 0.018, 0.021),
        (-0.180, 0.425, 0.013, 0.012, 0.014),
    ]


def _build_body_neck_head(variant: str) -> PartSpec:
    """Single continuous quad-flow mesh with topology-aligned pre-Subsurf zone boundaries."""
    bm = bmesh.new()
    stations = _body_stations(variant)
    pts = [Vector((0.0, s[0], s[1])) for s in stations]
    rings = []
    for i, s in enumerate(stations):
        tang = (pts[1] - pts[0]) if i == 0 else ((pts[-1] - pts[-2]) if i == len(stations) - 1 else (pts[i + 1] - pts[i - 1]))
        up = Vector((0.0, 0.0, 1.0)) if abs(tang.normalized().z) < 0.85 else Vector((0.0, 1.0, 0.0))
        rings.append((pts[i], tang, up, s[2], s[3], s[4]))

    segs = 20
    vert_rings, band_faces = add_loft_tube(bm, rings, segs=segs, keel_bias=0.35)

    # Sculpt Station 8 (hackle collar loop) into a graceful smooth U-collar draping over chest & shoulders
    collar_dip = 0.014 if variant == "rooster" else 0.011
    for i, v in enumerate(vert_rings[8]):
        ang = 2.0 * math.pi * i / segs
        sa = math.sin(ang)
        if sa < 0.0:
            v.co.z -= collar_dip * (-sa)
            v.co.y -= 0.004 * (-sa)
        else:
            v.co.y += 0.012 * sa

    eye_z_lo = 0.362 if variant == "hen" else 0.424
    eye_z_hi = 0.382 if variant == "hen" else 0.444
    for r_idx in (13, 14):
        for v in vert_rings[r_idx]:
            if abs(v.co.x) > 0.012 and eye_z_lo <= v.co.z <= eye_z_hi:
                v.co.x *= 0.88

    # Assign material indices on base quad cage BEFORE Subsurf -> Catmull-Clark smooths every zone boundary!
    for f in bm.faces:
        f.material_index = 3
    for r_idx, bf in enumerate(band_faces):
        for i, f in enumerate(bf):
            ang_mid = 2.0 * math.pi * (i + 0.5) / segs
            ca, sa = math.cos(ang_mid), math.sin(ang_mid)
            if r_idx >= 8:
                f.material_index = 2
                if r_idx == 13 and abs(ca) > 0.62 and -0.25 <= sa <= 0.42:
                    f.material_index = 0
            elif r_idx in (0, 1, 2) and sa > -0.10:
                f.material_index = 2
    for f in bm.faces:
        if len(f.verts) == 3:
            if f.calc_center_median().y < 0.0:
                f.material_index = 2
            else:
                f.material_index = 2 if f.calc_center_median().z > stations[0][1] else 3

    return PartSpec(
        "AvianBody",
        link_mesh("AvianBody", bm),
        "body",
        mat_idx=3,
        subsurf=2,
        uv_mode="tube",
        preserve_face_mats=True,
    )


def _build_comb(variant: str) -> PartSpec:
    """Organic fleshy single comb rooted deeply inside the skull crown (zero detach in Eat!)."""
    bm = bmesh.new()
    if variant == "hen":
        # Low neat 4-lobe hen comb with base buried ~10mm inside skull
        profile = [
            (-0.152, 0.365, 0.386, 0.0022),
            (-0.145, 0.368, 0.398, 0.0028),
            (-0.139, 0.369, 0.390, 0.0026),
            (-0.132, 0.370, 0.405, 0.0030),
            (-0.125, 0.369, 0.395, 0.0028),
            (-0.118, 0.368, 0.407, 0.0028),
            (-0.111, 0.366, 0.393, 0.0024),
            (-0.104, 0.366, 0.398, 0.0022),
            (-0.097, 0.368, 0.384, 0.0016),
        ]
    else:
        # Rooster: crisp serrated single comb (thin blade, deep valleys, rooted 12mm inside skull!)
        profile = [
            (-0.174, 0.428, 0.454, 0.0030),
            (-0.167, 0.431, 0.490, 0.0038),
            (-0.160, 0.433, 0.464, 0.0034),
            (-0.151, 0.434, 0.512, 0.0042),
            (-0.142, 0.434, 0.472, 0.0038),
            (-0.132, 0.432, 0.526, 0.0044),
            (-0.123, 0.430, 0.480, 0.0040),
            (-0.113, 0.428, 0.518, 0.0040),
            (-0.104, 0.426, 0.474, 0.0035),
            (-0.094, 0.427, 0.498, 0.0032),
            (-0.084, 0.432, 0.460, 0.0022),
        ]
    pts = [Vector((0.0, p[0], 0.5 * (p[1] + p[2]))) for p in profile]
    rings = [
        (pts[i], (pts[1] - pts[0]) if i == 0 else ((pts[-1] - pts[-2]) if i == len(pts) - 1 else (pts[i + 1] - pts[i - 1])),
         Vector((0.0, 0.0, 1.0)), p[3], max(0.005, 0.5 * (p[2] - p[1])), max(0.005, 0.5 * (p[2] - p[1])))
        for i, p in enumerate(profile)
    ]
    add_loft_tube(bm, rings, segs=10)
    return PartSpec("AvianComb", link_mesh("AvianComb", bm), "head", mat_idx=0, subsurf=2, uv_mode="box")


def _build_wattles_and_earlobes(variant: str) -> list[PartSpec]:
    """Thin teardrop wattles deeply rooted inside lower mandible/chin + earlobes + smooth eyelids + eyes."""
    parts: list[PartSpec] = []
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        bm = bmesh.new()
        if variant == "hen":
            w_st = [
                (sgn * 0.0042, -0.148, 0.364, 0.0022, 0.0046),
                (sgn * 0.0050, -0.149, 0.355, 0.0025, 0.0066),
                (sgn * 0.0056, -0.147, 0.345, 0.0026, 0.0078),
                (sgn * 0.0055, -0.145, 0.337, 0.0024, 0.0066),
                (sgn * 0.0046, -0.143, 0.332, 0.0017, 0.0040),
            ]
            ear_c = Vector((sgn * 0.0175, -0.116, 0.358))
            ear_s = (0.0024, 0.0054, 0.0068)
            eye_c = Vector((sgn * 0.0156, -0.136, 0.370))
            eye_r = 0.0060
            lid_ry, lid_rz, lid_min = 0.0070, 0.0062, 0.0012
        else:
            w_st = [
                (sgn * 0.0050, -0.166, 0.427, 0.0028, 0.0060),
                (sgn * 0.0062, -0.167, 0.415, 0.0031, 0.0090),
                (sgn * 0.0072, -0.165, 0.399, 0.0033, 0.0114),
                (sgn * 0.0074, -0.162, 0.383, 0.0030, 0.0108),
                (sgn * 0.0062, -0.159, 0.371, 0.0022, 0.0066),
            ]
            ear_c = Vector((sgn * 0.0195, -0.132, 0.418))
            ear_s = (0.0030, 0.0068, 0.0084)
            eye_c = Vector((sgn * 0.0176, -0.155, 0.432))
            eye_r = 0.0068
            lid_ry, lid_rz, lid_min = 0.0078, 0.0068, 0.0014

        pts = [Vector((w[0], w[1], w[2])) for w in w_st]
        rings = [
            (pts[i], (pts[1] - pts[0]) if i == 0 else ((pts[-1] - pts[-2]) if i == len(pts) - 1 else (pts[i + 1] - pts[i - 1])),
             Vector((0.0, -1.0, 0.0)), w[3], w[4], w[4])
            for i, w in enumerate(w_st)
        ]
        add_loft_tube(bm, rings, segs=12)
        parts.append(PartSpec(f"AvianWattle_{side}", link_mesh(f"AvianWattle_{side}", bm), "head", mat_idx=0, subsurf=2))

        bm_e = bmesh.new()
        bmesh.ops.create_icosphere(bm_e, subdivisions=2, radius=1.0)
        for v in bm_e.verts:
            v.co = Vector((ear_c.x + sgn * v.co.x * ear_s[0], ear_c.y + v.co.y * ear_s[1], ear_c.z + v.co.z * ear_s[2]))
        parts.append(PartSpec(f"AvianEarlobe_{side}", link_mesh(f"AvianEarlobe_{side}", bm_e), "head", mat_idx=0, subsurf=1))

        bm_lid = bmesh.new()
        n_maj, n_min = 16, 8
        lid_rings = []
        for i in range(n_maj):
            a = 2.0 * math.pi * i / n_maj
            rz = lid_rz if math.sin(a) >= 0.0 else lid_rz * 0.92
            min_r = lid_min if math.sin(a) >= 0.0 else lid_min * 0.80
            nrm = Vector((sgn * 0.14, -math.cos(a), math.sin(a))).normalized()
            c_pt = eye_c + Vector((-sgn * 0.0008, -math.cos(a) * lid_ry, math.sin(a) * rz))
            lid_rings.append([
                bm_lid.verts.new(c_pt + (Vector((sgn, 0.0, 0.0)) * math.sin(2.0 * math.pi * j / n_min) + nrm * math.cos(2.0 * math.pi * j / n_min)) * min_r)
                for j in range(n_min)
            ])
        for i in range(n_maj):
            ni = (i + 1) % n_maj
            for j in range(n_min):
                nj = (j + 1) % n_min
                bm_lid.faces.new((lid_rings[i][j], lid_rings[ni][j], lid_rings[ni][nj], lid_rings[i][nj]))
        parts.append(PartSpec(f"AvianEyelid_{side}", link_mesh(f"AvianEyelid_{side}", bm_lid), "head", mat_idx=0, subsurf=1))

        bm_eye = bmesh.new()
        bmesh.ops.create_icosphere(bm_eye, subdivisions=2, radius=eye_r)
        for v in bm_eye.verts:
            v.co += eye_c
        parts.append(PartSpec(f"AvianEye_{side}", link_mesh(f"AvianEye_{side}", bm_eye), "head", mat_idx=7, subsurf=1, uv_mode="eye"))
    return parts


def _build_beak(variant: str) -> list[PartSpec]:
    """Stout curved galliform upper maxilla + tightly closed lower mandible."""
    parts: list[PartSpec] = []
    if variant == "hen":
        u_st = [
            (-0.151, 0.364, 0.0102, 0.0090, 0.0048),
            (-0.162, 0.363, 0.0086, 0.0078, 0.0040),
            (-0.173, 0.360, 0.0060, 0.0056, 0.0030),
            (-0.182, 0.356, 0.0034, 0.0032, 0.0020),
            (-0.188, 0.350, 0.0018, 0.0018, 0.0015),
        ]
        l_st = [
            (-0.150, 0.358, 0.0090, 0.0045, 0.0060),
            (-0.161, 0.358, 0.0072, 0.0038, 0.0048),
            (-0.171, 0.356, 0.0048, 0.0028, 0.0034),
            (-0.181, 0.353, 0.0024, 0.0018, 0.0020),
        ]
        nostril_z = 0.364
    else:
        u_st = [
            (-0.171, 0.427, 0.0120, 0.0105, 0.0055),
            (-0.184, 0.426, 0.0102, 0.0092, 0.0046),
            (-0.197, 0.423, 0.0072, 0.0068, 0.0034),
            (-0.207, 0.418, 0.0040, 0.0038, 0.0024),
            (-0.214, 0.411, 0.0022, 0.0022, 0.0018),
        ]
        l_st = [
            (-0.170, 0.421, 0.0105, 0.0050, 0.0068),
            (-0.183, 0.421, 0.0086, 0.0044, 0.0056),
            (-0.195, 0.419, 0.0058, 0.0034, 0.0040),
            (-0.206, 0.415, 0.0028, 0.0022, 0.0024),
        ]
        nostril_z = 0.427

    bm_u = bmesh.new()
    pts = [Vector((0.0, s[0], s[1])) for s in u_st]
    rings = [
        (pts[i], (pts[1] - pts[0]) if i == 0 else ((pts[-1] - pts[-2]) if i == len(pts) - 1 else (pts[i + 1] - pts[i - 1])),
         Vector((0.0, 0.0, 1.0)), s[2], s[3], s[4])
        for i, s in enumerate(u_st)
    ]
    vr, _ = add_loft_tube(bm_u, rings, segs=12)
    for v in vr[1]:
        if abs(v.co.x) > 0.0060 and v.co.z > nostril_z:
            v.co.x *= 0.80
    parts.append(PartSpec("AvianBeakUpper", link_mesh("AvianBeakUpper", bm_u), "head", mat_idx=1, subsurf=1))

    bm_l = bmesh.new()
    pts_l = [Vector((0.0, s[0], s[1])) for s in l_st]
    rings_l = [
        (pts_l[i], (pts_l[1] - pts_l[0]) if i == 0 else ((pts_l[-1] - pts_l[-2]) if i == len(pts_l) - 1 else (pts_l[i + 1] - pts_l[i - 1])),
         Vector((0.0, 0.0, 1.0)), s[2], s[3], s[4])
        for i, s in enumerate(l_st)
    ]
    add_loft_tube(bm_l, rings_l, segs=10)
    parts.append(PartSpec("AvianBeakLower", link_mesh("AvianBeakLower", bm_l), "head", mat_idx=1, subsurf=1))
    return parts


def _boolean_union_into(target: bpy.types.Object, cutters: list[PartSpec]) -> None:
    """Boolean-union thighs into AvianBody so ZERO loose egg caps remain inside the torso."""
    for c in cutters:
        mod = target.modifiers.new(name=f"Union_{c.name}", type="BOOLEAN")
        mod.operation = "UNION"
        mod.solver = "EXACT"
        mod.object = c.obj
        bpy.context.view_layer.objects.active = target
        bpy.ops.object.modifier_apply(modifier=mod.name)
        bpy.data.objects.remove(c.obj, do_unlink=True)
    bm = bmesh.new()
    bm.from_mesh(target.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=2.5e-4)
    bmesh.ops.dissolve_degenerate(bm, dist=2.5e-4, edges=bm.edges)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(target.data)
    bm.free()
    target.data.polygons.foreach_set("use_smooth", [True] * len(target.data.polygons))


def build_all_avian_parts(mats: list[bpy.types.Material], variant: str = "rooster") -> list[PartSpec]:
    """Generate watertight organic avian parts, fuse thighs into body, and apply Catmull-Clark Subsurf."""
    from avian_limbs import build_legs_and_feet, build_tail, build_wings

    body = _build_body_neck_head(variant)
    parts: list[PartSpec] = [
        body,
        _build_comb(variant),
        *_build_wattles_and_earlobes(variant),
        *_build_beak(variant),
        *build_wings(variant),
        *build_tail(variant),
        *build_legs_and_feet(variant),
    ]
    for p in parts:
        for m in mats:
            p.obj.data.materials.append(m)
        if not p.preserve_face_mats:
            for poly in p.obj.data.polygons:
                poly.material_index = p.mat_idx
        if p.subsurf > 0:
            mod = p.obj.modifiers.new(name="Subsurf", type="SUBSURF")
            mod.levels = p.subsurf
            mod.render_levels = p.subsurf
            bpy.context.view_layer.objects.active = p.obj
            bpy.ops.object.modifier_apply(modifier=mod.name)

    # Fuse feathered thighs into continuous body shell (eliminates loose internal egg caps!)
    thighs = [p for p in parts if p.name.startswith("AvianThigh_")]
    _boolean_union_into(body.obj, thighs)
    return [p for p in parts if not p.name.startswith("AvianThigh_")]
