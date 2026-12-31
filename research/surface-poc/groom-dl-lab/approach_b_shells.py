"""Approach B: Multi-Shell Volumetric Fur/Feather Layers (GSM / Shell Maps style).

14 concentric shells extruded smoothly along the rooster base mesh normals over
feathered zones, tangentially combed along the anatomical flow field, and sculpted
via a volumetric imbricated feather-tuft density field (0 loose cards).
"""
from __future__ import annotations

import time
import numpy as np

from rooster_zones import ZONE_PARAMS, anatomical_flow_target


def _normalize(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def _volumetric_plume_density(pos: np.ndarray, flow: np.ndarray, normals: np.ndarray, zone_ids: np.ndarray) -> np.ndarray:
    """Evaluate a deterministic 3D imbricated volumetric feather-scallop density in [0, 1].

    Each feather tuft has a wide base (shell 0) that narrows smoothly toward its tip (shell N),
    producing continuous volumetric layered plumage strata in pure Clay with zero loose cards.
    """
    # Build local tangent frame aligned with anatomical flow
    side = _normalize(np.cross(normals, flow))
    # Project coordinates into local combed coordinates (u along flow, v across flow)
    # Use smooth cylindrical-like harmonics in world space oriented by flow/side
    u_coord = np.sum(pos * flow, axis=-1)
    v_coord = np.sum(pos * side, axis=-1)

    # Zone-dependent tuft spacing (tighter on neck/breast, broader on saddle/wings)
    freq_u = np.where(zone_ids == 0, 105.0, np.where(zone_ids == 2, 75.0, 90.0))
    freq_v = np.where(zone_ids == 0, 150.0, np.where(zone_ids == 2, 115.0, 130.0))

    # Brick/imbricated row stagger (every other row shifted by 0.5 along v)
    row_id = np.floor(u_coord * freq_u)
    stagger = 0.5 * (np.abs(row_id) % 2.0)

    fu = (u_coord * freq_u) - row_id          # [0, 1) along feather length
    fv = ((v_coord * freq_v) + stagger) % 1.0 # [0, 1) across feather width

    # Teardrop/lanceolate cross-section: widest near root (fu=0.2), tapering to tip (fu=1.0)
    center_dist = np.abs(fv - 0.5) * 2.0
    width_at_u = np.clip(np.sin(np.pi * np.power(np.clip(fu, 0.0, 1.0), 0.68)), 0.0, 1.0)
    tuft_profile = np.clip(1.0 - (center_dist / np.maximum(width_at_u, 0.08)) ** 1.6, 0.0, 1.0)

    # Multi-scale macro undulation so shells form lush organic overlapping waves
    macro_wave = 0.5 + 0.5 * np.sin(pos[:, 1] * 42.0 + pos[:, 2] * 28.0) * np.cos(pos[:, 0] * 55.0)
    density = 0.72 * tuft_profile + 0.28 * macro_wave
    return np.clip(density, 0.0, 1.0)


def generate_approach_b_shells(
    obj,
    verts_w: np.ndarray,
    normals_w: np.ndarray,
    zone_ids: np.ndarray,
    border_w: np.ndarray,
    n_shells: int = 14,
) -> dict:
    """Generate Approach B (GSM-style 14-layer Multi-Shell Volumetric Groom)."""
    t0 = time.perf_counter()
    mesh = obj.data

    # Extract feathered triangles from base mesh
    tri_list = []
    for poly in mesh.polygons:
        if poly.material_index in (1, 2):
            continue
        vs = list(poly.vertices)
        if len(vs) < 3:
            continue
        for k in range(1, len(vs) - 1):
            i0, i1, i2 = vs[0], vs[k], vs[k + 1]
            if zone_ids[i0] >= 0 and zone_ids[i1] >= 0 and zone_ids[i2] >= 0:
                if (border_w[i0] + border_w[i1] + border_w[i2]) / 3.0 >= 0.12:
                    tri_list.append((i0, i1, i2))

    tris = np.array(tri_list, dtype=np.int32)
    # Compact vertex subset used by feathered zones
    used_verts, inv_map = np.unique(tris.reshape(-1), return_inverse=True)
    sub_tris = inv_map.reshape(-1, 3)

    v_base = verts_w[used_verts]
    n_base = normals_w[used_verts]
    z_base = zone_ids[used_verts]
    b_base = border_w[used_verts]
    flow_base = anatomical_flow_target(v_base, n_base, z_base)

    # Per-vertex volumetric thickness & tangential comb travel
    thick = np.zeros(len(used_verts), dtype=np.float64)
    for z, (_, _, _, _, sh_thick) in ZONE_PARAMS.items():
        thick[z_base == z] = sh_thick
    thick *= (0.15 + 0.85 * b_base)
    comb_len = thick * 1.65

    # Compute volumetric density on triangle centroids for shell-pruned stratification
    tri_centers = (v_base[sub_tris[:, 0]] + v_base[sub_tris[:, 1]] + v_base[sub_tris[:, 2]]) / 3.0
    tri_normals = _normalize(n_base[sub_tris[:, 0]] + n_base[sub_tris[:, 1]] + n_base[sub_tris[:, 2]])
    tri_flow = _normalize(flow_base[sub_tris[:, 0]] + flow_base[sub_tris[:, 1]] + flow_base[sub_tris[:, 2]])
    tri_zones = z_base[sub_tris[:, 0]]
    tri_density = _volumetric_plume_density(tri_centers, tri_flow, tri_normals, tri_zones)

    # Also compute vertex-level density for subtle volumetric surface relief on every shell
    v_density = _volumetric_plume_density(v_base, flow_base, n_base, z_base)

    all_verts = []
    all_faces = []
    all_normals = []
    v_offset = 0

    for s in range(1, n_shells + 1):
        h = s / float(n_shells)  # (0, 1]
        # Volumetric shell extrusion along normal + progressive tangential combing + slight gravity drape
        h_relief = h * (0.72 + 0.42 * v_density)
        disp_n = n_base * (thick[:, None] * h_relief[:, None])
        disp_t = flow_base * (comb_len[:, None] * (h ** 1.45))
        disp_g = np.array([[0.0, 0.0, -1.0]]) * (thick[:, None] * 0.35 * (h ** 2))
        v_shell = v_base + disp_n + disp_t + disp_g

        # Keep triangles whose volumetric density exceeds the shell's threshold (strata tapering)
        threshold = 0.08 + 0.78 * (h ** 1.08)
        keep_mask = tri_density >= threshold
        kept_tris = sub_tris[keep_mask]
        if len(kept_tris) == 0:
            continue

        # Remap only active vertices for this shell to keep mesh lean
        active_v, local_inv = np.unique(kept_tris.reshape(-1), return_inverse=True)
        local_tris = local_inv.reshape(-1, 3) + v_offset

        all_verts.append(v_shell[active_v])
        all_normals.append(n_base[active_v])
        all_faces.append(local_tris)
        v_offset += len(active_v)

    v_out = np.concatenate(all_verts, axis=0)
    f_out = np.concatenate(all_faces, axis=0)
    n_out = np.concatenate(all_normals, axis=0)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "name": "Approach B — Multi-Shell Volumetric (GSM)",
        "verts": v_out,
        "faces": f_out,
        "normals": n_out,
        "metrics": {
            "n_shells": n_shells,
            "loose_cards": 0,
            "vertex_count": int(len(v_out)),
            "face_count": int(len(f_out)),
            "generation_ms": round(dt_ms, 2),
        },
    }
