"""Approach A: Guide-Curve + Hierarchical Clump Interpolation (IPHG / Perm style).

~320 continuous anatomical guide curves combed over the rooster base mesh,
with barycentric k=3 nearest-guide interpolation, progressive root->tip
clump_factor, and 80% surface normal blending to eliminate chaotic spikes.
"""
from __future__ import annotations

import time
import numpy as np

from rooster_zones import sample_feathered_surface, zone_param_arrays


def _normalize(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def build_cambered_plumes(
    roots: np.ndarray,
    surf_normals: np.ndarray,
    centerlines: np.ndarray,
    widths: np.ndarray,
    normal_blend: float = 0.80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build smooth 3D cambered clay feather plumes from (N, S, 3) centerlines.

    Each plume has S longitudinal rings x 3 cross-section vertices (left, ridge, right),
    forming a convex-cambered sculptural leaf/feather blade with 80% surface normal blending.
    """
    n_plumes, n_seg, _ = centerlines.shape
    t_vals = np.linspace(0.0, 1.0, n_seg)
    # Tapered organic feather silhouette profile (narrow root, full mid-body, rounded tip)
    profile = np.sin(np.pi * np.power(t_vals, 0.72)) * (1.0 - 0.15 * t_vals)
    profile[0] = 0.30
    profile[-1] = 0.08
    # Subtle central camber ridge height for raking-light readability in pure Clay
    camber = 0.16 * profile

    # Longitudinal tangents along each plume
    tangents = np.zeros_like(centerlines)
    tangents[:, :-1, :] = centerlines[:, 1:, :] - centerlines[:, :-1, :]
    tangents[:, -1, :] = tangents[:, -2, :]
    tangents = _normalize(tangents)

    # Local binormal (width axis) orthogonal to tangent and surface normal
    nrm_exp = surf_normals[:, None, :]
    side = np.cross(nrm_exp, tangents)
    side = _normalize(side)
    up = _normalize(np.cross(tangents, side))

    half_w = 0.5 * widths[:, None, None] * profile[None, :, None]
    ridge_h = widths[:, None, None] * camber[None, :, None]

    # 3 vertices per ring: left, center ridge, right
    v_left = centerlines - side * half_w
    v_mid = centerlines + up * ridge_h
    v_right = centerlines + side * half_w

    # Shape: (N, S, 3, 3) -> (N * S * 3, 3)
    verts = np.stack([v_left, v_mid, v_right], axis=2).reshape(-1, 3)

    # Blended custom split normals (80% base surface normal + 20% local cambered normal)
    n_left = _normalize(up - 0.35 * side)
    n_mid = up
    n_right = _normalize(up + 0.35 * side)
    local_n = np.stack([n_left, n_mid, n_right], axis=2)
    base_n = np.broadcast_to(surf_normals[:, None, None, :], local_n.shape)
    blended_n = _normalize(normal_blend * base_n + (1.0 - normal_blend) * local_n).reshape(-1, 3)

    # Quad faces: 2 quads per segment (left-mid, mid-right), CCW outward (+up) winding
    p_idx = np.arange(n_plumes, dtype=np.int32)[:, None] * (n_seg * 3)
    s_idx = np.arange(n_seg - 1, dtype=np.int32)[None, :] * 3
    base = (p_idx + s_idx).reshape(-1)

    q1 = np.stack([base, base + 3, base + 4, base + 1], axis=1)
    q2 = np.stack([base + 1, base + 4, base + 5, base + 2], axis=1)
    faces = np.concatenate([q1, q2], axis=0)
    return verts, faces, blended_n


def _build_guide_curves(
    pos: np.ndarray,
    normals: np.ndarray,
    flow: np.ndarray,
    length: np.ndarray,
    laydown: np.ndarray,
    curv: np.ndarray,
    n_seg: int = 6,
) -> np.ndarray:
    """Construct smooth surface-hugging guide curves (G, S, 3) in local offset coordinates."""
    t = np.linspace(0.0, 1.0, n_seg)[None, :, None]  # (1, S, 1)
    # Tangent progression + gentle arch that lifts slightly at mid-feather and settles back down
    along = length[:, None, None] * t
    lift = (
        length[:, None, None]
        * np.sin(laydown[:, None, None])
        * (t * (1.0 - 0.55 * t) - 0.30 * curv[:, None, None] * (t ** 2))
    )
    # Subtle gravity drape along -Z proportional to t^2
    gravity = np.array([[[0.0, 0.0, -1.0]]]) * (length[:, None, None] * 0.22 * curv[:, None, None] * (t ** 2))
    offsets = flow[:, None, :] * along + normals[:, None, :] * lift + gravity
    return pos[:, None, :] + offsets, offsets


def generate_approach_a_guides(
    obj,
    verts_w: np.ndarray,
    normals_w: np.ndarray,
    zone_ids: np.ndarray,
    border_w: np.ndarray,
    n_guides: int = 320,
    n_children: int = 7200,
    k_neighbors: int = 3,
    clump_strength: float = 0.52,
    normal_blend: float = 0.80,
) -> dict:
    """Generate Approach A (IPHG/Perm Guide-Curve + Hierarchical Clump Interpolation)."""
    t0 = time.perf_counter()

    # 1. Sample 320 anatomical guides
    g_data = sample_feathered_surface(obj, verts_w, normals_w, zone_ids, border_w, n_guides, seed=101)
    g_len, g_wid, g_lay, g_curv = zone_param_arrays(g_data["zone"], g_data["border"])
    g_curves, g_offsets = _build_guide_curves(
        g_data["pos"], g_data["normal"], g_data["flow"], g_len, g_lay, g_curv, n_seg=6
    )

    # 2. Sample child plume roots
    c_data = sample_feathered_surface(obj, verts_w, normals_w, zone_ids, border_w, n_children, seed=202)
    c_pos = c_data["pos"]
    c_nrm = c_data["normal"]
    c_len, c_wid, _, _ = zone_param_arrays(c_data["zone"], c_data["border"])

    # 3. Barycentric k-NN (k=3) guide interpolation in 3D + normal compatibility
    # Pairwise distance (N_children, N_guides): 5200 x 320 is ~1.6M floats, instant in NumPy!
    diff = c_pos[:, None, :] - g_data["pos"][None, :, :]
    dist2 = np.sum(diff * diff, axis=-1)
    # Penalize guides on opposite sides of the body (normal dot < 0.25)
    ndot = c_nrm @ g_data["normal"].T
    dist2 = np.where(ndot > 0.25, dist2, dist2 + 10.0)

    nn_idx = np.argpartition(dist2, k_neighbors, axis=1)[:, :k_neighbors]
    rows = np.arange(n_children)[:, None]
    nn_d2 = dist2[rows, nn_idx]
    order = np.argsort(nn_d2, axis=1)
    nn_idx = nn_idx[rows, order]
    nn_d = np.sqrt(np.maximum(nn_d2[rows, order], 1e-10))

    # Smooth inverse-distance barycentric weights
    w = 1.0 / (nn_d + 0.006)
    w /= w.sum(axis=1, keepdims=True)  # (N, k)

    # Interpolate guide curve offsets across k=3 nearest guides
    interp_offsets = np.einsum("nk,nksd->nsd", w, g_offsets[nn_idx])
    child_curves = c_pos[:, None, :] + interp_offsets

    # 4. Progressive root->tip clumping toward primary guide (nn_idx[:, 0])
    primary_curves = g_curves[nn_idx[:, 0]]
    t_seg = np.linspace(0.0, 1.0, child_curves.shape[1])[None, :, None]
    clump_t = clump_strength * np.power(t_seg, 1.65)
    # Keep root anchored on skin; pull mid-to-tip smoothly toward clump leader
    final_curves = (1.0 - clump_t) * child_curves + clump_t * primary_curves
    # Subtle micro-elevation so clumps sit cleanly on skin without z-fighting
    final_curves += c_nrm[:, None, :] * (0.0012 * (1.0 - 0.5 * t_seg))

    v_out, f_out, n_out = build_cambered_plumes(
        c_pos, c_nrm, final_curves, c_wid * 1.25, normal_blend=normal_blend
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "name": "Approach A — Guide-Clump (IPHG/Perm)",
        "verts": v_out,
        "faces": f_out,
        "normals": n_out,
        "metrics": {
            "n_guides": n_guides,
            "n_plumes": n_children,
            "k_neighbors": k_neighbors,
            "clump_strength": clump_strength,
            "normal_blend": normal_blend,
            "vertex_count": int(len(v_out)),
            "face_count": int(len(f_out)),
            "generation_ms": round(dt_ms, 2),
        },
    }
