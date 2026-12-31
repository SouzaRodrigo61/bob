"""Hybrid A+C Groom (Master Guide-Clump + SIREN Micro-MLP <=256KB CC0) for Clay V2.

Combines:
  - Approach A: 360 anatomical Master Guides on the 1:1 silhouette mesh
  - Approach C: SIREN Micro-MLP (~58K params, <=256 KB CC0 .npz) predicting
    the C-infinity continuous field of (flow, laydown, curvature, length, clump)
  - BVH surface-glide pass + 80% Surface Normal Blending.
"""
from __future__ import annotations

import os
import time
import bpy
import mathutils
from mathutils.bvhtree import BVHTree
import numpy as np

from approach_c_neural_mlp import SirenMicroMLP
from rooster_zones_v2 import (
    NUM_ZONES_V2,
    classify_zones_v2,
    normalize_vec as _normalize,
    sample_surface_v2,
    zone_arrays_v2,
)


def build_imbricated_plumes(
    surf_normals: np.ndarray,
    centerlines: np.ndarray,
    widths: np.ndarray,
    zone_ids: np.ndarray,
    normal_blend: float = 0.80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build smooth 3D cambered clay plumes with zone-aware rounded vs lanceolate tips."""
    n_plumes, n_seg, _ = centerlines.shape
    t = np.linspace(0.0, 1.0, n_seg)

    prof_round = np.sin(np.pi * np.power(t, 0.62)) * (1.0 - 0.10 * t)
    prof_round[0] = 0.42
    prof_round[-1] = 0.12
    prof_lance = np.sin(np.pi * np.power(t, 0.78)) * (1.0 - 0.18 * t)
    prof_lance[0] = 0.36
    prof_lance[-1] = 0.06

    is_lance = (zone_ids == 0) | (zone_ids == 3)
    profile = np.where(is_lance[:, None], prof_lance[None, :], prof_round[None, :])
    camber = 0.15 * profile

    tangents = np.zeros_like(centerlines)
    tangents[:, :-1, :] = centerlines[:, 1:, :] - centerlines[:, :-1, :]
    tangents[:, -1, :] = tangents[:, -2, :]
    tangents = _normalize(tangents)

    nrm_exp = surf_normals[:, None, :]
    side = _normalize(np.cross(nrm_exp, tangents))
    up = _normalize(np.cross(tangents, side))
    flip = np.sum(up * nrm_exp, axis=-1, keepdims=True) < 0.0
    side = np.where(flip, -side, side)
    up = np.where(flip, -up, up)

    half_w = 0.5 * widths[:, None, None] * profile[:, :, None]
    ridge_h = widths[:, None, None] * camber[:, :, None]

    v_left = centerlines - side * half_w
    v_mid = centerlines + up * ridge_h
    v_right = centerlines + side * half_w
    verts = np.stack([v_left, v_mid, v_right], axis=2).reshape(-1, 3)

    n_left = _normalize(up - 0.32 * side)
    n_mid = up
    n_right = _normalize(up + 0.32 * side)
    local_n = np.stack([n_left, n_mid, n_right], axis=2)
    base_n = np.broadcast_to(surf_normals[:, None, None, :], local_n.shape)
    blended_n = _normalize(normal_blend * base_n + (1.0 - normal_blend) * local_n).reshape(-1, 3)

    p_idx = np.arange(n_plumes, dtype=np.int32)[:, None] * (n_seg * 3)
    s_idx = np.arange(n_seg - 1, dtype=np.int32)[None, :] * 3
    base = (p_idx + s_idx).reshape(-1)
    q1 = np.stack([base, base + 3, base + 4, base + 1], axis=1)
    q2 = np.stack([base + 1, base + 4, base + 5, base + 2], axis=1)
    faces = np.concatenate([q1, q2], axis=0)
    return verts, faces, blended_n


def encode_features_v2(pos: np.ndarray, normals: np.ndarray, zone_ids: np.ndarray) -> np.ndarray:
    """Fourier L=4 pos encoding (24) + normal (3) + 7-zone one-hot (7) = 34 dims."""
    p = (pos - np.array([0.0, 0.00, 0.24])) / 0.25
    feats = []
    for k in range(4):
        freq = (2.0 ** k) * np.pi
        feats.append(np.sin(freq * p))
        feats.append(np.cos(freq * p))
    onehot = np.zeros((len(pos), NUM_ZONES_V2), dtype=np.float32)
    onehot[np.arange(len(pos)), np.clip(zone_ids, 0, NUM_ZONES_V2 - 1)] = 1.0
    return np.concatenate(feats + [normals, onehot], axis=-1).astype(np.float32)


def _build_surface_hugging_curves(pos, nrm, flow, length, laydown, curv, n_seg: int = 8):
    """Build crisp imbricated shingle-arch curves (arches up at mid-body, settles flush at tip)."""
    t = np.linspace(0.0, 1.0, n_seg)[None, :, None]
    along = length[:, None, None] * t
    shingle = np.sin(np.pi * np.power(t, 0.78))
    lift = 0.0014 + 0.0008 * t + length[:, None, None] * np.sin(laydown[:, None, None]) * (0.72 * shingle + 0.18 * t)

    grav_dir = np.array([[0.0, 0.0, -1.0]], dtype=np.float64)
    g_dot_n = np.sum(grav_dir * nrm, axis=-1, keepdims=True)
    grav_safe = grav_dir - np.minimum(g_dot_n, 0.0) * nrm
    gravity = grav_safe[:, None, :] * (length[:, None, None] * 0.12 * curv[:, None, None] * (t ** 2.0))

    offsets = flow[:, None, :] * along + nrm[:, None, :] * lift + gravity
    return pos[:, None, :] + offsets, offsets


def _apply_bvh_surface_glide(obj, final_curves: np.ndarray, nrm: np.ndarray, zone_ids: np.ndarray) -> None:
    """Keep every plume segment smoothly gliding outside the base mesh via BVHTree."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    bvh = BVHTree.FromObject(obj, depsgraph)
    n_plumes, n_seg, _ = final_curves.shape
    t_vals = np.linspace(0.0, 1.0, n_seg)
    is_cascade = (zone_ids == 0) | (zone_ids == 3)
    shingle_t = np.sin(np.pi * np.power(t_vals, 0.75))
    min_clear_body = 0.0014 + 0.0024 * shingle_t + 0.0006 * t_vals
    min_clear_casc = 0.0020 + 0.0036 * shingle_t + 0.0012 * t_vals

    for pi in range(n_plumes):
        mc = min_clear_casc if is_cascade[pi] else min_clear_body
        rn = nrm[pi]
        for si in range(1, n_seg):
            pt = final_curves[pi, si]
            loc, sn, _, _ = bvh.find_nearest(mathutils.Vector((float(pt[0]), float(pt[1]), float(pt[2]))))
            if loc is not None and (sn.x * rn[0] + sn.y * rn[1] + sn.z * rn[2]) > 0.15:
                signed_d = (pt[0] - loc.x) * sn.x + (pt[1] - loc.y) * sn.y + (pt[2] - loc.z) * sn.z
                req = float(mc[si])
                if signed_d < req:
                    push = req - signed_d
                    final_curves[pi, si, 0] += sn.x * push
                    final_curves[pi, si, 1] += sn.y * push
                    final_curves[pi, si, 2] += sn.z * push
                elif signed_d > req + 0.0085 and not is_cascade[pi]:
                    pull = (signed_d - (req + 0.0085)) * 0.75
                    final_curves[pi, si, 0] -= sn.x * pull
                    final_curves[pi, si, 1] -= sn.y * pull
                    final_curves[pi, si, 2] -= sn.z * pull


def generate_hybrid_ac_groom(
    obj,
    verts_w: np.ndarray,
    normals_w: np.ndarray,
    zone_ids: np.ndarray,
    border_w: np.ndarray,
    weights_out_path: str,
    n_guides: int = 360,
    n_train: int = 3600,
    n_plumes: int = 10800,
    epochs: int = 160,
    batch_size: int = 512,
    normal_blend: float = 0.80,
) -> dict:
    """Train SIREN Micro-MLP on 360 Master Guides & synthesize Hybrid A+C body groom."""
    t0 = time.perf_counter()

    g_data = sample_surface_v2(obj, verts_w, normals_w, zone_ids, border_w, n_guides, seed=101)
    g_len, _, g_lay, g_curv, _ = zone_arrays_v2(g_data["zone"], g_data["border"], g_data["pos"])
    g_curves, _ = _build_surface_hugging_curves(
        g_data["pos"], g_data["normal"], g_data["flow"], g_len, g_lay, g_curv, n_seg=8
    )

    tr = sample_surface_v2(obj, verts_w, normals_w, zone_ids, border_w, n_train, seed=303)
    tr_len, _, tr_lay, tr_curv, tr_clump = zone_arrays_v2(tr["zone"], tr["border"], tr["pos"])
    X_train = encode_features_v2(tr["pos"], tr["normal"], tr["zone"])
    Y_train = np.column_stack([
        tr["flow"], tr_lay * 4.0, tr_curv * 2.0, tr_len * 14.0, tr_clump * 2.0,
    ]).astype(np.float32)

    mlp = SirenMicroMLP(in_dim=X_train.shape[1], hidden=160, out_dim=7, w0=1.8, seed=11)
    rng = np.random.default_rng(77)
    loss_hist = []

    t_tr0 = time.perf_counter()
    for ep in range(epochs):
        perm = rng.permutation(n_train)
        lr = 2.8e-3 * (0.5 * (1.0 + np.cos(np.pi * ep / epochs))) + 1e-4
        ep_loss, nb = 0.0, 0
        for s in range(0, n_train, batch_size):
            idx = perm[s : s + batch_size]
            ep_loss += mlp.train_step(X_train[idx], Y_train[idx], lr=lr)
            nb += 1
        loss_hist.append(round(ep_loss / max(nb, 1), 6))
    train_s = time.perf_counter() - t_tr0

    os.makedirs(os.path.dirname(weights_out_path), exist_ok=True)
    weight_bytes = mlp.save_weights(weights_out_path)

    inf = sample_surface_v2(obj, verts_w, normals_w, zone_ids, border_w, n_plumes, seed=404)
    _, inf_wid, _, _, _ = zone_arrays_v2(inf["zone"], inf["border"], inf["pos"])
    X_inf = encode_features_v2(inf["pos"], inf["normal"], inf["zone"])

    _ = mlp.infer(X_inf)
    t_inf0 = time.perf_counter()
    for _ in range(5):
        pred = mlp.infer(X_inf)
    infer_ms = ((time.perf_counter() - t_inf0) / 5.0) * 1000.0

    nrm = inf["normal"]
    raw_flow = pred[:, :3].astype(np.float64)
    tan_flow = _normalize(raw_flow - np.sum(raw_flow * nrm, axis=-1, keepdims=True) * nrm)
    laydown = np.clip(pred[:, 3].astype(np.float64) / 4.0, np.deg2rad(3.5), np.deg2rad(12.0))
    curv = np.clip(pred[:, 4].astype(np.float64) / 2.0, 0.08, 0.36)
    length = np.clip(pred[:, 5].astype(np.float64) / 14.0, 0.018, 0.095)
    clump_pred = np.clip(pred[:, 6].astype(np.float64) / 2.0, 0.18, 0.42)

    neural_curves, _ = _build_surface_hugging_curves(inf["pos"], nrm, tan_flow, length, laydown, curv, n_seg=8)

    diff = inf["pos"][:, None, :] - g_data["pos"][None, :, :]
    dist2 = np.sum(diff * diff, axis=-1)
    ndot = nrm @ g_data["normal"].T
    same_zone = (inf["zone"][:, None] == g_data["zone"][None, :])
    dist2 = np.where((ndot > 0.35) & same_zone, dist2, dist2 + 10.0)
    nearest_g = np.argmin(dist2, axis=1)

    t_seg = np.linspace(0.0, 1.0, 8)[None, :, None]
    d_near = np.sqrt(np.maximum(dist2[np.arange(n_plumes), nearest_g], 1e-10))
    prox = np.exp(-((d_near / 0.030) ** 2))[:, None, None]
    clump_w = (clump_pred[:, None, None] * prox) * np.power(t_seg, 2.0)
    final_curves = (1.0 - clump_w) * neural_curves + clump_w * g_curves[nearest_g]

    _apply_bvh_surface_glide(obj, final_curves, nrm, inf["zone"])
    v_out, f_out, n_out = build_imbricated_plumes(
        nrm, final_curves, inf_wid * 1.18, inf["zone"], normal_blend=normal_blend
    )
    total_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "verts": v_out,
        "faces": f_out,
        "normals": n_out,
        "loss_history": loss_hist,
        "metrics": {
            "n_guides": n_guides,
            "n_plumes": n_plumes,
            "param_count": mlp.param_count,
            "weight_size_kb": round(weight_bytes / 1024.0, 2),
            "weights_file": os.path.basename(weights_out_path),
            "train_time_s": round(train_s, 3),
            "initial_mse_loss": loss_hist[0],
            "final_mse_loss": loss_hist[-1],
            "inference_ms_per_frame": round(infer_ms, 2),
            "total_gen_ms": round(total_ms, 2),
            "normal_blend": normal_blend,
            "vertex_count": int(len(v_out)),
            "face_count": int(len(f_out)),
        },
    }
