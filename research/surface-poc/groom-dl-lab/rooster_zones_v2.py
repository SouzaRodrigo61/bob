"""V2 7-zone anatomical classification & stratified surface sampling for Clay V2."""
from __future__ import annotations

import numpy as np

ZONE_NAMES_V2 = (
    "neck_hackle",
    "breast_chest",
    "back_upper",
    "rump_saddle",
    "wing_coverts",
    "belly_thigh_fluff",
    "tail_base",
)
NUM_ZONES_V2 = len(ZONE_NAMES_V2)

EXCLUDED_GROUPS_V2 = {
    "leg_l_shin",
    "leg_r_shin",
    "leg_l_tarsus",
    "leg_r_tarsus",
    "leg_l_toe",
    "leg_r_toe",
}

# (length_m, width_m, laydown_deg, curvature, clump_strength, area_boost)
ZONE_PARAMS_V2 = {
    0: (0.062, 0.0110, 6.0, 0.14, 0.30, 2.30),  # neck_hackle: full 360 mantle from behind eye to chest
    1: (0.036, 0.0155, 5.2, 0.10, 0.24, 2.05),  # breast_chest: dense broad rounded imbricated breast
    2: (0.046, 0.0140, 5.5, 0.10, 0.28, 1.65),  # back_upper: crisp imbricated bridge to saddle
    3: (0.072, 0.0108, 6.0, 0.20, 0.32, 2.50),  # rump_saddle: sleek waterfall over rear wing & tail base
    4: (0.036, 0.0138, 4.8, 0.09, 0.25, 1.85),  # wing_coverts: super compact tight imbricated flank
    5: (0.029, 0.0155, 5.5, 0.10, 0.20, 1.65),  # belly_thigh_fluff: plump soft down over belly & thigh
    6: (0.048, 0.0140, 6.5, 0.14, 0.28, 1.30),  # tail_base: smooth sweep into tail arch
}


def normalize_vec(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def classify_zones_v2(obj) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Classify vertices into 7 V2 anatomical zones on the 1:1 deformed mesh."""
    mesh = obj.data
    mw = np.array(obj.matrix_world, dtype=np.float64)
    rot = mw[:3, :3]

    n_verts = len(mesh.vertices)
    local_co = np.empty(n_verts * 3, dtype=np.float64)
    local_no = np.empty(n_verts * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", local_co)
    mesh.vertices.foreach_get("normal", local_no)
    verts = (local_co.reshape(-1, 3) @ rot.T) + mw[:3, 3]
    normals = normalize_vec(local_no.reshape(-1, 3) @ rot.T)

    excluded_mat = np.zeros(n_verts, dtype=bool)
    for poly in mesh.polygons:
        if poly.material_index in (1, 2):
            for vi in poly.vertices:
                excluded_mat[vi] = True

    vg_names = {vg.index: vg.name for vg in obj.vertex_groups}
    zone_ids = np.full(n_verts, -1, dtype=np.int32)
    border_w = np.zeros(n_verts, dtype=np.float64)

    for v in mesh.vertices:
        vi = v.index
        if excluded_mat[vi] or not v.groups:
            continue
        dom = max(v.groups, key=lambda g: g.weight)
        gname = vg_names.get(dom.group, "")
        if gname in EXCLUDED_GROUPS_V2:
            continue

        x, y, z = verts[vi]
        if z < 0.092:
            continue

        if gname == "head":
            if z > 0.415:
                continue
            if z > 0.365 and y < -0.152:
                continue
            if z > 0.345 and y < -0.162:
                continue
            zone_ids[vi] = 0
            w_face = np.clip((y - (-0.152)) / 0.022, 0.0, 1.0) if z > 0.360 else 1.0
            w_top = np.clip((0.415 - z) / 0.024, 0.0, 1.0)
            border_w[vi] = min(w_face, w_top) * 0.72 + 0.22
            continue

        if gname in ("neck_01", "neck_02"):
            if z > 0.368 and y < -0.156:
                continue
            zone_ids[vi] = 0
        elif gname in ("wing_l_shoulder", "wing_l_elbow", "wing_l_wrist",
                       "wing_r_shoulder", "wing_r_elbow", "wing_r_wrist"):
            zone_ids[vi] = 4
        elif gname in ("leg_l_thigh", "leg_r_thigh"):
            zone_ids[vi] = 5
        elif gname in ("tail_01", "tail_02"):
            zone_ids[vi] = 6
        elif gname in ("spine_02", "spine_01", "pelvis"):
            if y > -0.005 and z > 0.195 and normals[vi, 2] > -0.22:
                zone_ids[vi] = 3
            elif normals[vi, 2] > 0.14 and y > -0.140:
                zone_ids[vi] = 2
            elif y < -0.020 and z > 0.145:
                zone_ids[vi] = 1
            else:
                zone_ids[vi] = 5
        else:
            continue

        w_face = np.clip((y - (-0.152)) / 0.022, 0.0, 1.0) if z > 0.362 else 1.0
        w_leg = np.clip((z - 0.092) / 0.025, 0.0, 1.0)
        border_w[vi] = min(w_face, w_leg)

    return verts, normals, zone_ids, border_w


def anatomical_flow_v2(pos: np.ndarray, normals: np.ndarray, zone_ids: np.ndarray) -> np.ndarray:
    """Compute smooth C-infinity anatomical tangent flow with zero shoulder tuft."""
    n = len(pos)
    raw = np.zeros((n, 3), dtype=np.float64)
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    sx = np.sign(x)

    raw[:, 0] = sx * 0.08
    raw[:, 1] = 0.88
    raw[:, 2] = -0.35

    m0 = zone_ids == 0
    if np.any(m0):
        t_back = np.clip((y[m0] + 0.145) / 0.085, 0.0, 1.0)
        raw[m0, 0] = sx[m0] * (0.12 * (1.0 - 0.25 * t_back))
        raw[m0, 1] = 0.26 + 0.48 * t_back
        raw[m0, 2] = -0.92 + 0.22 * t_back

    m1 = zone_ids == 1
    if np.any(m1):
        raw[m1, 0] = sx[m1] * 0.10
        raw[m1, 1] = 0.62 + 0.28 * np.clip((y[m1] + 0.20) / 0.18, 0.0, 1.0)
        raw[m1, 2] = -0.76 + 0.44 * np.clip((0.22 - z[m1]) / 0.10, 0.0, 1.0)

    m2 = zone_ids == 2
    if np.any(m2):
        raw[m2, 0] = sx[m2] * 0.12
        raw[m2, 1] = 0.96
        raw[m2, 2] = -0.22

    m3 = zone_ids == 3
    if np.any(m3):
        lat = np.clip(np.abs(x[m3]) / 0.065, 0.0, 1.0)
        raw[m3, 0] = sx[m3] * (0.20 * lat)
        raw[m3, 1] = 0.74 - 0.14 * lat
        raw[m3, 2] = -0.62 - 0.20 * lat

    m4 = zone_ids == 4
    if np.any(m4):
        raw[m4, 0] = -sx[m4] * 0.14
        raw[m4, 1] = 0.96
        raw[m4, 2] = -0.22

    m5 = zone_ids == 5
    if np.any(m5):
        raw[m5, 0] = sx[m5] * 0.04
        raw[m5, 1] = 0.56
        raw[m5, 2] = -0.82

    m6 = zone_ids == 6
    if np.any(m6):
        raw[m6, 0] = sx[m6] * 0.06
        raw[m6, 1] = 0.92
        raw[m6, 2] = 0.30

    proj = raw - np.sum(raw * normals, axis=-1, keepdims=True) * normals
    norms = np.linalg.norm(proj, axis=-1, keepdims=True)
    fallback = np.cross(normals, np.array([[1.0, 0.0, 0.0]]))
    bad = norms[:, 0] < 1e-4
    proj[bad] = fallback[bad]
    return normalize_vec(proj)


def sample_surface_v2(
    obj,
    verts: np.ndarray,
    normals: np.ndarray,
    zone_ids: np.ndarray,
    border_w: np.ndarray,
    n_samples: int,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Zone-boosted area-weighted stratified surface sampling."""
    rng = np.random.default_rng(seed)
    mesh = obj.data

    tri_idx, tri_w, tri_z = [], [], []
    for poly in mesh.polygons:
        if poly.material_index in (1, 2):
            continue
        vs = list(poly.vertices)
        for k in range(1, len(vs) - 1):
            i0, i1, i2 = vs[0], vs[k], vs[k + 1]
            z0, z1, z2 = zone_ids[i0], zone_ids[i1], zone_ids[i2]
            if z0 < 0 or z1 < 0 or z2 < 0:
                continue
            bw = (border_w[i0] + border_w[i1] + border_w[i2]) / 3.0
            if bw < 0.16:
                continue
            area = 0.5 * float(np.linalg.norm(np.cross(verts[i1] - verts[i0], verts[i2] - verts[i0])))
            if area < 1e-10:
                continue
            boost = ZONE_PARAMS_V2[int(z0)][5]
            tri_idx.append((i0, i1, i2))
            tri_w.append(area * boost)
            tri_z.append(int(z0))

    tri_arr = np.array(tri_idx, dtype=np.int32)
    probs = np.array(tri_w, dtype=np.float64)
    probs /= probs.sum()

    chosen = rng.choice(len(tri_arr), size=n_samples, replace=True, p=probs)
    r1 = np.sqrt(rng.random(n_samples))
    r2 = rng.random(n_samples)
    b0 = (1.0 - r1)[:, None]
    b1 = (r1 * (1.0 - r2))[:, None]
    b2 = (r1 * r2)[:, None]

    i0, i1, i2 = tri_arr[chosen, 0], tri_arr[chosen, 1], tri_arr[chosen, 2]
    pos = b0 * verts[i0] + b1 * verts[i1] + b2 * verts[i2]
    nrm = normalize_vec(b0 * normals[i0] + b1 * normals[i1] + b2 * normals[i2])
    bw = b0[:, 0] * border_w[i0] + b1[:, 0] * border_w[i1] + b2[:, 0] * border_w[i2]
    zid = np.array(tri_z, dtype=np.int32)[chosen]
    flow = anatomical_flow_v2(pos, nrm, zid)
    return {"pos": pos, "normal": nrm, "zone": zid, "border": bw, "flow": flow}


def zone_arrays_v2(zone_ids: np.ndarray, border: np.ndarray, pos: np.ndarray):
    """Return per-sample (length, width, laydown_rad, curvature, clump_strength)."""
    n = len(zone_ids)
    length = np.empty(n, dtype=np.float64)
    width = np.empty(n, dtype=np.float64)
    laydown = np.empty(n, dtype=np.float64)
    curv = np.empty(n, dtype=np.float64)
    clump = np.empty(n, dtype=np.float64)
    for z, (ln, wd, deg, cv, cl, _) in ZONE_PARAMS_V2.items():
        m = zone_ids == z
        length[m] = ln
        width[m] = wd
        laydown[m] = np.deg2rad(deg)
        curv[m] = cv
        clump[m] = cl

    m_neck = zone_ids == 0
    if np.any(m_neck):
        t_collar = np.clip((0.410 - pos[m_neck, 2]) / 0.145, 0.0, 1.0)
        length[m_neck] *= 0.32 + 0.78 * t_collar
        width[m_neck] *= 0.65 + 0.38 * t_collar
        laydown[m_neck] *= 0.55 + 0.45 * t_collar

    m_sad = zone_ids == 3
    if np.any(m_sad):
        t_sad = np.clip((pos[m_sad, 1] + 0.005) / 0.105, 0.0, 1.0)
        length[m_sad] *= 0.80 + 0.34 * t_sad

    scale = 0.55 + 0.45 * border
    return length * scale, width * (0.72 + 0.28 * border), laydown, curv, clump
