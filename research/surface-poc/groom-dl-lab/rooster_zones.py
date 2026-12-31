"""Anatomical zone segmentation & stratified surface sampling for AvianRooster."""
from __future__ import annotations

import numpy as np

ZONE_NAMES = (
    "neck_hackle",
    "breast_chest",
    "back_saddle",
    "wing_coverts",
    "thigh_flank",
    "tail_base",
)
NUM_ZONES = len(ZONE_NAMES)

EXCLUDED_GROUPS = {
    "head",
    "leg_l_shin",
    "leg_r_shin",
    "leg_l_tarsus",
    "leg_r_tarsus",
    "leg_l_toe",
    "leg_r_toe",
}

# Per-zone macro grooming parameters: (length_m, width_m, laydown_deg, curvature, shell_thickness_m)
ZONE_PARAMS = {
    0: (0.044, 0.0085, 9.0, 0.28, 0.0095),   # neck_hackle: lush cascading hackles
    1: (0.036, 0.0110, 8.0, 0.22, 0.0085),   # breast_chest: rounded full breast
    2: (0.048, 0.0105, 8.5, 0.30, 0.0105),   # back_saddle: long draping saddle
    3: (0.042, 0.0100, 6.5, 0.18, 0.0080),   # wing_coverts: sleek aerodynamic wing
    4: (0.034, 0.0095, 9.0, 0.24, 0.0075),   # thigh_flank: soft flank/drumstick
    5: (0.045, 0.0105, 10.0, 0.22, 0.0090),  # tail_base: sweeping into tail arch
}


def _normalize(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


def classify_vertex_zones(obj) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (verts_world, normals_world, zone_ids, feather_mask) for AvianRooster."""
    mesh = obj.data
    mw = np.array(obj.matrix_world, dtype=np.float64)
    rot = mw[:3, :3]

    n_verts = len(mesh.vertices)
    local_co = np.empty(n_verts * 3, dtype=np.float64)
    local_no = np.empty(n_verts * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", local_co)
    mesh.vertices.foreach_get("normal", local_no)
    verts = (local_co.reshape(-1, 3) @ rot.T) + mw[:3, 3]
    normals = _normalize(local_no.reshape(-1, 3) @ rot.T)

    # Identify vertices belonging to tail-blade or eye materials (exclude from body groom)
    excluded_mat_verts = np.zeros(n_verts, dtype=bool)
    for poly in mesh.polygons:
        if poly.material_index in (1, 2):
            for vi in poly.vertices:
                excluded_mat_verts[vi] = True

    vg_names = {vg.index: vg.name for vg in obj.vertex_groups}
    zone_ids = np.full(n_verts, -1, dtype=np.int32)
    border_weight = np.zeros(n_verts, dtype=np.float64)

    for v in mesh.vertices:
        vi = v.index
        if excluded_mat_verts[vi] or not v.groups:
            continue
        dom = max(v.groups, key=lambda g: g.weight)
        gname = vg_names.get(dom.group, "")
        if gname in EXCLUDED_GROUPS:
            continue

        x, y, z = verts[vi]
        # Keep bare face/comb/upper-neck boundary and lower-shin boundary cleanly unfeathered
        if z > 0.398 and y < -0.105:
            continue
        if z < 0.132:
            continue

        if gname in ("neck_01", "neck_02"):
            zone_ids[vi] = 0
        elif gname in ("wing_l_shoulder", "wing_l_elbow", "wing_l_wrist",
                       "wing_r_shoulder", "wing_r_elbow", "wing_r_wrist"):
            zone_ids[vi] = 3
        elif gname in ("leg_l_thigh", "leg_r_thigh"):
            zone_ids[vi] = 4
        elif gname in ("tail_01", "tail_02"):
            zone_ids[vi] = 5
        elif gname in ("spine_02", "spine_01", "pelvis"):
            if normals[vi, 2] > 0.18 and y > -0.135:
                zone_ids[vi] = 2  # back_saddle
            elif y < -0.025:
                zone_ids[vi] = 1  # breast_chest
            else:
                zone_ids[vi] = 4  # thigh_flank / lower belly
        else:
            continue

        # Smooth taper weight near head/leg borders (0..1)
        w_head = np.clip((0.398 - z) / 0.032, 0.0, 1.0) if y < -0.085 else 1.0
        w_leg = np.clip((z - 0.132) / 0.035, 0.0, 1.0)
        border_weight[vi] = min(w_head, w_leg)

    return verts, normals, zone_ids, border_weight


def anatomical_flow_target(pos: np.ndarray, normals: np.ndarray, zone_ids: np.ndarray) -> np.ndarray:
    """Compute smooth anatomical tangent flow direction at each point (projected to surface)."""
    n = len(pos)
    raw = np.zeros((n, 3), dtype=np.float64)
    x = pos[:, 0]
    y = pos[:, 1]
    z = pos[:, 2]
    sx = np.sign(x)

    # Default caudal + gentle downward flow (+Y is tail, -Y is head, +Z is up)
    raw[:, 0] = sx * 0.14
    raw[:, 1] = 0.88
    raw[:, 2] = -0.35

    m0 = zone_ids == 0  # neck_hackle: cascade downward and slightly back around neck
    if np.any(m0):
        t_neck = np.clip((z[m0] - 0.30) / 0.10, 0.0, 1.0)
        raw[m0, 0] = sx[m0] * (0.18 * (1.0 - t_neck))
        raw[m0, 1] = 0.36 + 0.25 * (1.0 - t_neck)
        raw[m0, 2] = -0.88

    m1 = zone_ids == 1  # breast_chest: wrap down and back along keel
    if np.any(m1):
        raw[m1, 0] = sx[m1] * 0.16
        raw[m1, 1] = 0.62 + 0.28 * np.clip((y[m1] + 0.18) / 0.16, 0.0, 1.0)
        raw[m1, 2] = -0.76 + 0.42 * np.clip((0.26 - z[m1]) / 0.10, 0.0, 1.0)

    m2 = zone_ids == 2  # back_saddle: sweep back and drape softly over flanks
    if np.any(m2):
        raw[m2, 0] = sx[m2] * (0.24 * np.clip(np.abs(x[m2]) / 0.06, 0.0, 1.0))
        raw[m2, 1] = 0.94
        raw[m2, 2] = -0.26 - 0.22 * np.clip(np.abs(x[m2]) / 0.07, 0.0, 1.0)

    m3 = zone_ids == 3  # wing_coverts: sleek aerodynamic sweep toward wingtip
    if np.any(m3):
        raw[m3, 0] = -sx[m3] * 0.06
        raw[m3, 1] = 0.98
        raw[m3, 2] = -0.18

    m4 = zone_ids == 4  # thigh_flank: drape down-and-back over drumstick
    if np.any(m4):
        raw[m4, 0] = sx[m4] * 0.10
        raw[m4, 1] = 0.58
        raw[m4, 2] = -0.80

    m5 = zone_ids == 5  # tail_base: rise smoothly into tail arch
    if np.any(m5):
        raw[m5, 0] = sx[m5] * 0.08
        raw[m5, 1] = 0.90
        raw[m5, 2] = 0.36

    # Project onto surface tangent plane so feathers NEVER poke straight out
    proj = raw - np.sum(raw * normals, axis=-1, keepdims=True) * normals
    norms = np.linalg.norm(proj, axis=-1, keepdims=True)
    # Fallback tangent if raw was nearly collinear with normal
    fallback = np.cross(normals, np.array([[1.0, 0.0, 0.0]]))
    bad = (norms[:, 0] < 1e-4)
    proj[bad] = fallback[bad]
    return _normalize(proj)


def sample_feathered_surface(
    obj,
    verts: np.ndarray,
    normals: np.ndarray,
    zone_ids: np.ndarray,
    border_weight: np.ndarray,
    n_samples: int,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Area-weighted stratified surface sampling over feathered triangles."""
    rng = np.random.default_rng(seed)
    mesh = obj.data

    tri_idx = []
    tri_areas = []
    tri_zones = []
    for poly in mesh.polygons:
        if poly.material_index in (1, 2):
            continue
        vs = list(poly.vertices)
        if len(vs) < 3:
            continue
        # Triangulate fan
        for k in range(1, len(vs) - 1):
            i0, i1, i2 = vs[0], vs[k], vs[k + 1]
            z0, z1, z2 = zone_ids[i0], zone_ids[i1], zone_ids[i2]
            if z0 < 0 or z1 < 0 or z2 < 0:
                continue
            bw = (border_weight[i0] + border_weight[i1] + border_weight[i2]) / 3.0
            if bw < 0.25:
                continue
            e1 = verts[i1] - verts[i0]
            e2 = verts[i2] - verts[i0]
            area = 0.5 * float(np.linalg.norm(np.cross(e1, e2)))
            if area < 1e-10:
                continue
            tri_idx.append((i0, i1, i2))
            tri_areas.append(area)
            tri_zones.append(int(z0))

    tri_idx_arr = np.array(tri_idx, dtype=np.int32)
    areas = np.array(tri_areas, dtype=np.float64)
    probs = areas / areas.sum()

    chosen = rng.choice(len(tri_idx_arr), size=n_samples, replace=True, p=probs)
    r1 = np.sqrt(rng.random(n_samples))
    r2 = rng.random(n_samples)
    b0 = (1.0 - r1)[:, None]
    b1 = (r1 * (1.0 - r2))[:, None]
    b2 = (r1 * r2)[:, None]

    i0 = tri_idx_arr[chosen, 0]
    i1 = tri_idx_arr[chosen, 1]
    i2 = tri_idx_arr[chosen, 2]

    pos = b0 * verts[i0] + b1 * verts[i1] + b2 * verts[i2]
    nrm = _normalize(b0 * normals[i0] + b1 * normals[i1] + b2 * normals[i2])
    bw = (b0[:, 0] * border_weight[i0] + b1[:, 0] * border_weight[i1] + b2[:, 0] * border_weight[i2])
    zid = np.array(tri_zones, dtype=np.int32)[chosen]
    flow = anatomical_flow_target(pos, nrm, zid)

    return {
        "pos": pos,
        "normal": nrm,
        "zone": zid,
        "border": bw,
        "flow": flow,
    }


def zone_param_arrays(zone_ids: np.ndarray, border: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (length, width, laydown_rad, curvature) arrays scaled by border taper."""
    n = len(zone_ids)
    length = np.empty(n, dtype=np.float64)
    width = np.empty(n, dtype=np.float64)
    laydown = np.empty(n, dtype=np.float64)
    curv = np.empty(n, dtype=np.float64)
    for z, (ln, wd, deg, cv, _) in ZONE_PARAMS.items():
        m = zone_ids == z
        length[m] = ln
        width[m] = wd
        laydown[m] = np.deg2rad(deg)
        curv[m] = cv
    scale = 0.45 + 0.55 * border
    return length * scale, width * scale, laydown, curv
