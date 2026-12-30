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
    "bico_corneo",      # 1: beak, claws, spurs, glossy cornea
    "pescoco_hackles",  # 2: crown, nape, neck hackles, rear saddle
    "corpo_peito",      # 3: chest, belly, central back, thighs
    "asa_voo",          # 4: solid folded wing (shoulder + coverts + remiges)
    "cauda_foice",      # 5: inverted-V rectrices + arching sickles
    "pata_podoteca",    # 6: scaled tarsus + 4 toes (cylindrical UV)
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
) -> list[list[bmesh.types.BMVert]]:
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

    for r in range(len(vert_rings) - 1):
        r0, r1 = vert_rings[r], vert_rings[r + 1]
        for i in range(segs):
            j = (i + 1) % segs
            bm.faces.new((r0[i], r0[j], r1[j], r1[i]))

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
    return vert_rings


def _build_body_neck_head() -> PartSpec:
    """Single continuous quad-flow mesh: rump -> torso -> breast -> S-neck -> skull."""
    bm = bmesh.new()
    stations = [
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
    pts = [Vector((0.0, s[0], s[1])) for s in stations]
    rings = []
    for i, s in enumerate(stations):
        tang = (pts[1] - pts[0]) if i == 0 else ((pts[-1] - pts[-2]) if i == len(stations) - 1 else (pts[i + 1] - pts[i - 1]))
        up = Vector((0.0, 0.0, 1.0)) if abs(tang.normalized().z) < 0.85 else Vector((0.0, 1.0, 0.0))
        rings.append((pts[i], tang, up, s[2], s[3], s[4]))

    vert_rings = add_loft_tube(bm, rings, segs=18, keel_bias=0.35)
    for r_idx in (13, 14):
        for v in vert_rings[r_idx]:
            if abs(v.co.x) > 0.014 and 0.424 <= v.co.z <= 0.444:
                v.co.x *= 0.86

    return PartSpec("AvianBody", link_mesh("AvianBody", bm), "body", mat_idx=3, subsurf=2, uv_mode="tube")


def _build_comb() -> PartSpec:
    """Organic fleshy single comb with 5 varied lobes + rear blade on skull midline."""
    bm = bmesh.new()
    profile = [
        (-0.174, 0.436, 0.456, 0.0040),
        (-0.166, 0.444, 0.488, 0.0055),
        (-0.159, 0.448, 0.474, 0.0052),
        (-0.150, 0.450, 0.506, 0.0062),
        (-0.141, 0.450, 0.484, 0.0058),
        (-0.131, 0.448, 0.522, 0.0065),
        (-0.122, 0.444, 0.494, 0.0060),
        (-0.112, 0.438, 0.514, 0.0058),
        (-0.103, 0.434, 0.486, 0.0050),
        (-0.094, 0.434, 0.494, 0.0044),
        (-0.084, 0.442, 0.464, 0.0030),
    ]
    pts = [Vector((0.0, p[0], 0.5 * (p[1] + p[2]))) for p in profile]
    rings = [
        (pts[i], (pts[1] - pts[0]) if i == 0 else ((pts[-1] - pts[-2]) if i == len(pts) - 1 else (pts[i + 1] - pts[i - 1])),
         Vector((0.0, 0.0, 1.0)), p[3], max(0.005, 0.5 * (p[2] - p[1])), max(0.005, 0.5 * (p[2] - p[1])))
        for i, p in enumerate(profile)
    ]
    add_loft_tube(bm, rings, segs=10)
    return PartSpec("AvianComb", link_mesh("AvianComb", bm), "head", mat_idx=0, subsurf=2, uv_mode="box")


def _build_wattles_and_earlobes() -> list[PartSpec]:
    """2 thin pendulous wattles strictly under lower mandible + earlobes + eyelid rims + eyes."""
    parts: list[PartSpec] = []
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        # Thin fleshy pendulous wattle strictly under lower mandible / chin
        bm = bmesh.new()
        w_st = [
            (sgn * 0.0055, -0.178, 0.413, 0.0028, 0.0055),
            (sgn * 0.0075, -0.180, 0.402, 0.0030, 0.0095),
            (sgn * 0.0092, -0.179, 0.386, 0.0030, 0.0125),
            (sgn * 0.0098, -0.176, 0.371, 0.0028, 0.0110),
            (sgn * 0.0090, -0.173, 0.360, 0.0020, 0.0065),
        ]
        pts = [Vector((w[0], w[1], w[2])) for w in w_st]
        rings = [
            (pts[i], (pts[1] - pts[0]) if i == 0 else ((pts[-1] - pts[-2]) if i == len(pts) - 1 else (pts[i + 1] - pts[i - 1])),
             Vector((0.0, -1.0, 0.0)), w[3], w[4], w[4])
            for i, w in enumerate(w_st)
        ]
        add_loft_tube(bm, rings, segs=10)
        parts.append(PartSpec(f"AvianWattle_{side}", link_mesh(f"AvianWattle_{side}", bm), "head", mat_idx=0, subsurf=2))

        bm_e = bmesh.new()
        bmesh.ops.create_icosphere(bm_e, subdivisions=2, radius=1.0)
        for v in bm_e.verts:
            v.co = Vector((sgn * (0.0200 + v.co.x * 0.0032), -0.132 + v.co.y * 0.0072, 0.418 + v.co.z * 0.0090))
        parts.append(PartSpec(f"AvianEarlobe_{side}", link_mesh(f"AvianEarlobe_{side}", bm_e), "head", mat_idx=0, subsurf=1))

        # Almond-shaped sculpted eyelid rim hugging recessed eyeball
        bm_lid = bmesh.new()
        eye_c = Vector((sgn * 0.0185, -0.155, 0.432))
        n_maj, n_min = 16, 8
        lid_rings = []
        for i in range(n_maj):
            a = 2.0 * math.pi * i / n_maj
            # Slight almond stretch horizontally (Y) and fuller upper brow
            ry = 0.0086
            rz = 0.0074 if math.sin(a) >= 0.0 else 0.0068
            min_r = 0.0022 if math.sin(a) >= 0.0 else 0.0017
            nrm = Vector((sgn * 0.22, -math.cos(a), math.sin(a))).normalized()
            c_pt = eye_c + Vector((0.0, -math.cos(a) * ry, math.sin(a) * rz))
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
        bmesh.ops.create_icosphere(bm_eye, subdivisions=2, radius=0.0070)
        for v in bm_eye.verts:
            v.co += eye_c
        parts.append(PartSpec(f"AvianEye_{side}", link_mesh(f"AvianEye_{side}", bm_eye), "head", mat_idx=1, subsurf=1))
    return parts


def _build_beak() -> list[PartSpec]:
    """Stout curved galliform upper maxilla (with nostril) + tightly closed lower mandible."""
    parts: list[PartSpec] = []
    bm_u = bmesh.new()
    u_st = [
        (-0.171, 0.427, 0.0120, 0.0105, 0.0055),
        (-0.184, 0.426, 0.0102, 0.0092, 0.0046),
        (-0.197, 0.423, 0.0072, 0.0068, 0.0034),
        (-0.207, 0.418, 0.0040, 0.0038, 0.0024),
        (-0.214, 0.411, 0.0022, 0.0022, 0.0018),
    ]
    pts = [Vector((0.0, s[0], s[1])) for s in u_st]
    rings = [
        (pts[i], (pts[1] - pts[0]) if i == 0 else ((pts[-1] - pts[-2]) if i == len(pts) - 1 else (pts[i + 1] - pts[i - 1])),
         Vector((0.0, 0.0, 1.0)), s[2], s[3], s[4])
        for i, s in enumerate(u_st)
    ]
    vr = add_loft_tube(bm_u, rings, segs=12)
    for v in vr[1]:
        if abs(v.co.x) > 0.0070 and v.co.z > 0.427:
            v.co.x *= 0.80
    parts.append(PartSpec("AvianBeakUpper", link_mesh("AvianBeakUpper", bm_u), "head", mat_idx=1, subsurf=1))

    # Lower mandible seated flush/closed against upper maxilla (zero gap!)
    bm_l = bmesh.new()
    l_st = [
        (-0.170, 0.421, 0.0105, 0.0050, 0.0068),
        (-0.183, 0.421, 0.0086, 0.0044, 0.0056),
        (-0.195, 0.419, 0.0058, 0.0034, 0.0040),
        (-0.206, 0.415, 0.0028, 0.0022, 0.0024),
    ]
    pts_l = [Vector((0.0, s[0], s[1])) for s in l_st]
    rings_l = [
        (pts_l[i], (pts_l[1] - pts_l[0]) if i == 0 else ((pts_l[-1] - pts_l[-2]) if i == len(pts_l) - 1 else (pts_l[i + 1] - pts_l[i - 1])),
         Vector((0.0, 0.0, 1.0)), s[2], s[3], s[4])
        for i, s in enumerate(l_st)
    ]
    add_loft_tube(bm_l, rings_l, segs=10)
    parts.append(PartSpec("AvianBeakLower", link_mesh("AvianBeakLower", bm_l), "head", mat_idx=1, subsurf=1))
    return parts


def build_all_avian_parts() -> list[PartSpec]:
    """Generate all watertight organic avian parts and apply Catmull-Clark Subsurf."""
    from avian_limbs import build_legs_and_feet, build_tail, build_wings

    parts: list[PartSpec] = [
        _build_body_neck_head(),
        _build_comb(),
        *_build_wattles_and_earlobes(),
        *_build_beak(),
        *build_wings(),
        *build_tail(),
        *build_legs_and_feet(),
    ]
    for p in parts:
        if p.subsurf > 0:
            mod = p.obj.modifiers.new(name="Subsurf", type="SUBSURF")
            mod.levels = p.subsurf
            mod.render_levels = p.subsurf
            bpy.context.view_layer.objects.active = p.obj
            bpy.ops.object.modifier_apply(modifier=mod.name)
    return parts
