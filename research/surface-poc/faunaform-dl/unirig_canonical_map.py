"""Geometric quadruped/ungulate canonical bone mapper & plumb.fauna_asset.v1 metadata.

Maps arbitrary UniRig 30-bone trees (horse, wolf, lion, deer, etc.) purely from
bone topology and 3D joint positions to canonical plumb.fauna_asset.v1 names,
normalizes orientation (+Z forward in glTF, X=0 symmetry, min_y=0.000m), and
provides ungulate joint_limits_deg and .mat.pipe physical profiles.

License: MIT / Apache-2.0.
"""

from __future__ import annotations

from math import isfinite
from pathlib import Path
import re
from typing import Dict, List, Sequence, Tuple

import numpy as np

from unirig_skin_cleaner import build_vertex_adjacency, classify_bone_topology, _laplacian_smooth

SPINE_PARTS = ("01_lumbar", "02_thoracic", "03_withers")
NECK_PARTS = ("01_cervical_base", "02_cervical_mid")
TAIL_PARTS = ("01_dock", "02_mid", "03_tip")
FRONT_LEG_PARTS = ("scapula", "humerus", "radius", "metacarpus", "hoof")
BACK_LEG_PARTS = ("femur", "tibia", "metatarsus", "pastern", "hoof")

COLOR_0_CHANNELS: Dict[str, str] = {
    "R": "muscle_bulge",
    "G": "soft_tissue_jiggle",
    "B": "coat_piloerection",
}

UNGULATE_JOINT_LIMITS_DEG: Dict[str, List[float]] = {
    "root_pelvis": [-20.0, 20.0],
    "spine_01_lumbar": [-18.0, 18.0],
    "spine_02_thoracic": [-18.0, 18.0],
    "spine_03_withers": [-15.0, 15.0],
    "neck_01_cervical_base": [-45.0, 55.0],
    "neck_02_cervical_mid": [-35.0, 45.0],
    "head_cranium": [-30.0, 35.0],
    "tail_01_dock": [-50.0, 75.0],
    "tail_02_mid": [-45.0, 60.0],
    "tail_03_tip": [-45.0, 60.0],
    "front_leg_l_scapula": [-30.0, 30.0],
    "front_leg_l_humerus": [-75.0, 55.0],
    "front_leg_l_radius": [-5.0, 115.0],
    "front_leg_l_metacarpus": [-45.0, 45.0],
    "front_leg_l_hoof": [-25.0, 25.0],
    "front_leg_r_scapula": [-30.0, 30.0],
    "front_leg_r_humerus": [-75.0, 55.0],
    "front_leg_r_radius": [-5.0, 115.0],
    "front_leg_r_metacarpus": [-45.0, 45.0],
    "front_leg_r_hoof": [-25.0, 25.0],
    "back_leg_l_femur": [-55.0, 65.0],
    "back_leg_l_tibia": [-15.0, 95.0],
    "back_leg_l_metatarsus": [-55.0, 45.0],
    "back_leg_l_pastern": [-45.0, 45.0],
    "back_leg_l_hoof": [-25.0, 25.0],
    "back_leg_r_femur": [-55.0, 65.0],
    "back_leg_r_tibia": [-15.0, 95.0],
    "back_leg_r_metatarsus": [-55.0, 45.0],
    "back_leg_r_pastern": [-45.0, 45.0],
    "back_leg_r_hoof": [-25.0, 25.0],
}


def build_plumb_rig_contract(bone_names: Sequence[str]) -> Dict[str, object]:
    """Return canonical plumb.rig_contract.v1 dict for extras.plumb_rig_contract."""
    limits = {
        nm: list(UNGULATE_JOINT_LIMITS_DEG.get(nm, [-35.0, 35.0]))
        for nm in bone_names
    }
    return {
        "schema_version": "plumb.rig_contract.v1",
        "family": "ungulate",
        "nomenclature": "anatomical_quadruped_v1",
        "color_0_channels": dict(COLOR_0_CHANNELS),
        "joint_limits_deg": limits,
    }


def map_quadruped_canonical_bones(
    parents: Sequence[int],
    bone_heads: np.ndarray,
    bone_tails: np.ndarray,
) -> Tuple[List[str], np.ndarray]:
    """Geometrically map any quadruped bone tree to canonical ungulate names.

    Returns (canonical_names, forward_dir_xy) where forward_dir_xy is a unit
    3D vector in the Blender XY plane pointing from pelvis_hub to chest_hub.
    """
    n = len(parents)
    heads = np.asarray(bone_heads, dtype=np.float64)
    tails = np.asarray(bone_tails, dtype=np.float64)
    mids = 0.5 * (heads + tails)
    children: List[List[int]] = [[] for _ in range(n)]
    for i, p in enumerate(parents):
        if 0 <= p < n and p != i:
            children[p].append(i)

    is_trunk, limb_depth, branch_id = classify_bone_topology(parents)
    trunk_idx = [i for i in range(n) if is_trunk[i]]
    hubs = [i for i in trunk_idx if len(children[i]) >= 2]
    if len(hubs) < 2:
        raise ValueError(f"Expected >=2 trunk hubs for quadruped, found {len(hubs)}")

    # Root-closest hub is pelvis_hub; furthest trunk hub is chest_hub
    root_i = next((i for i in range(n) if parents[i] < 0 or parents[i] == i), trunk_idx[0])
    pelvis_hub = root_i if root_i in hubs else hubs[0]
    chest_hub = max(hubs, key=lambda h: float(np.linalg.norm(mids[h] - mids[pelvis_hub])))

    fwd = mids[chest_hub] - mids[pelvis_hub]
    fwd[2] = 0.0
    fnorm = float(np.linalg.norm(fwd))
    fwd = fwd / fnorm if fnorm > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    left = np.cross(np.array([0.0, 0.0, 1.0], dtype=np.float64), fwd)

    names = [f"bone_{i}" for i in range(n)]
    # Order trunk bones from pelvis to chest with anatomical spine names
    trunk_sorted = sorted(trunk_idx, key=lambda i: float(np.dot(mids[i] - mids[pelvis_hub], fwd)))
    names[pelvis_hub] = "root_pelvis"
    sp_k = 0
    for ti in trunk_sorted:
        if ti != pelvis_hub:
            part = SPINE_PARTS[sp_k] if sp_k < len(SPINE_PARTS) else f"{sp_k + 1:02d}_segment"
            names[ti] = f"spine_{part}"
            sp_k += 1

    # Group branches by their parent trunk hub
    branches: Dict[int, List[int]] = {}
    for i in range(n):
        if branch_id[i] >= 0:
            branches.setdefault(int(branch_id[i]), []).append(i)
    for b_list in branches.values():
        b_list.sort(key=lambda idx: int(limb_depth[idx]))

    front_branches: List[List[int]] = []
    back_branches: List[List[int]] = []
    for b_list in branches.values():
        p_hub = parents[b_list[0]]
        if p_hub == chest_hub or np.linalg.norm(heads[b_list[0]] - mids[chest_hub]) < np.linalg.norm(
            heads[b_list[0]] - mids[pelvis_hub]
        ):
            front_branches.append(b_list)
        else:
            back_branches.append(b_list)

    # Chest branches: highest tip Z is neck/head; remaining 2 are front legs L/R
    if front_branches:
        neck_chain = max(front_branches, key=lambda bl: float(max(tails[bl[-1], 2], heads[bl[0], 2])))
        if len(neck_chain) == 1:
            names[neck_chain[0]] = "head_cranium"
        else:
            for k, bi in enumerate(neck_chain[:-1]):
                part = NECK_PARTS[k] if k < len(NECK_PARTS) else f"{k + 1:02d}_cervical"
                names[bi] = f"neck_{part}"
            names[neck_chain[-1]] = "head_cranium"
        f_legs = [bl for bl in front_branches if bl is not neck_chain]
        f_legs.sort(key=lambda bl: float(np.mean(np.dot(mids[bl] - mids[chest_hub], left))), reverse=True)
        for side, bl in zip(("l", "r"), f_legs):
            for k, bi in enumerate(bl):
                part = FRONT_LEG_PARTS[k] if k < len(FRONT_LEG_PARTS) else f"ext_{k + 1:02d}"
                names[bi] = f"front_leg_{side}_{part}"

    # Pelvis branches: highest/most-rearward tip is tail; remaining 2 are back legs L/R
    if back_branches:
        tail_chain = max(
            back_branches,
            key=lambda bl: float(tails[bl[-1], 2] - 0.5 * np.dot(tails[bl[-1]] - mids[pelvis_hub], fwd)),
        )
        for k, bi in enumerate(tail_chain):
            part = TAIL_PARTS[k] if k < len(TAIL_PARTS) else f"{k + 1:02d}_caudal"
            names[bi] = f"tail_{part}"
        b_legs = [bl for bl in back_branches if bl is not tail_chain]
        b_legs.sort(key=lambda bl: float(np.mean(np.dot(mids[bl] - mids[pelvis_hub], left))), reverse=True)
        for side, bl in zip(("l", "r"), b_legs):
            for k, bi in enumerate(bl):
                part = BACK_LEG_PARTS[k] if k < len(BACK_LEG_PARTS) else f"ext_{k + 1:02d}"
                names[bi] = f"back_leg_{side}_{part}"

    return names, fwd


def parse_mat_pipe_physical(mat_pipe_path: Path | None) -> Dict[str, object]:
    """Extract bob_material_physical dict from a .mat.pipe file (or ungulate default)."""
    default: Dict[str, object] = {
        "friction": 0.48, "density_kg_m3": 380.0, "elasticity": 0.50, "acoustic": "fur",
    }
    if mat_pipe_path is None or not mat_pipe_path.is_file():
        return default
    text = mat_pipe_path.read_text(encoding="utf-8")
    m = re.search(r"physical\(([^)]+)\)", text)
    if not m:
        return default
    out = dict(default)
    for key in ("friction", "density_kg_m3", "elasticity"):
        km = re.search(rf"{key}\s*=\s*([0-9.+-]+)", m.group(1))
        if km:
            try:
                val = float(km.group(1))
            except ValueError:
                continue
            if isfinite(val):
                out[key] = val
    am = re.search(r'acoustic\s*=\s*"([^"]+)"', m.group(1))
    if am:
        out["acoustic"] = am.group(1)
    return out


def normalize_blender_asset_pose(arm, mesh, forward_dir_xy: np.ndarray) -> Tuple[float, float]:
    """Orient asset to +Z forward in glTF (-Y in Blender), center X=0, ground min_z=0."""
    import bpy
    from math import atan2
    from mathutils import Matrix, Vector

    # Target forward in Blender is (0, -1, 0) so glTF export maps -Y -> +Z
    yaw = atan2(float(-forward_dir_xy[0]), float(-forward_dir_xy[1]))
    rot_z = Matrix.Rotation(yaw, 4, "Z")
    mesh.data.transform(rot_z)
    arm.data.transform(rot_z)

    if not mesh.data.vertices:
        return 0.0, 0.0
    xs = [v.co.x for v in mesh.data.vertices]
    zs = [v.co.z for v in mesh.data.vertices]
    dx = -0.5 * (min(xs) + max(xs))
    dz = -min(zs)
    shift = Matrix.Translation(Vector((dx, 0.0, dz)))
    mesh.data.transform(shift)
    arm.data.transform(shift)
    mesh.data.update()
    bpy.context.view_layer.update()
    return float(min(v.co.z for v in mesh.data.vertices)), float(abs(min(v.co.x for v in mesh.data.vertices) + max(v.co.x for v in mesh.data.vertices)))


def build_uv0_and_breathe_shapekey(mesh, clean_w: np.ndarray, bone_names: Sequence[str]) -> None:
    """Write unit [0, 1] UV0 projection and Basis + breathe_chest shape keys."""
    if not mesh.data.vertices:
        return
    uv_layer = mesh.data.uv_layers.active or mesh.data.uv_layers.new(name="UVMap")
    coords = np.array([tuple(v.co) for v in mesh.data.vertices], dtype=np.float32)
    mn, mx = coords.min(axis=0), coords.max(axis=0)
    span = np.maximum(mx - mn, 1e-6)
    # Deterministic normalized planar/side UV in [0.01, 0.99]
    u = np.clip(0.01 + 0.98 * (coords[:, 1] - mn[1]) / span[1], 0.0, 1.0)
    v = np.clip(0.01 + 0.98 * (coords[:, 2] - mn[2]) / span[2], 0.0, 1.0)
    loop_vi = np.empty(len(mesh.data.loops), dtype=np.int32)
    mesh.data.loops.foreach_get("vertex_index", loop_vi)
    uvs = np.empty(len(loop_vi) * 2, dtype=np.float32)
    uvs[0::2], uvs[1::2] = u[loop_vi], v[loop_vi]
    uv_layer.data.foreach_set("uv", uvs)

    # Basis + breathe_chest shape keys for plumb.fauna_asset.v1 soft_tissue
    if mesh.data.shape_keys is None:
        mesh.shape_key_add(name="Basis", from_mix=False)
    sk = mesh.shape_key_add(name="breathe_chest", from_mix=False)
    chest_cols = [i for i, nm in enumerate(bone_names) if nm.startswith("spine_")]
    chest_w = np.sum(clean_w[:, chest_cols], axis=1) if chest_cols else np.zeros(len(coords), np.float32)
    nrms = np.array([tuple(vert.normal) for vert in mesh.data.vertices], dtype=np.float32)
    displaced = coords + (0.012 * chest_w[:, None]) * nrms
    sk.data.foreach_set("co", displaced.ravel())


def compute_soft_tissue_color0(
    weights: np.ndarray, normals: np.ndarray, edges: np.ndarray, parents: Sequence[int]
) -> np.ndarray:
    """Compute plumb.fauna_asset.v1 COLOR_0 (R=muscle, G=jiggle, B=piloerection, A=1)."""
    w = np.nan_to_num(np.asarray(weights, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    nrm = np.nan_to_num(np.asarray(normals, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if w.ndim != 2 or w.shape[0] == 0:
        return np.zeros((0, 4), dtype=np.float32)
    n_bones = w.shape[1]
    if n_bones == 0:
        out = np.zeros((w.shape[0], 4), dtype=np.float32)
        out[:, 3] = 1.0
        return out
    is_trunk, limb_depth, branch_id = classify_bone_topology(parents)
    children_cnt = np.zeros(n_bones, dtype=np.int32)
    for i, p in enumerate(parents):
        if 0 <= p < n_bones and p != i:
            children_cnt[p] += 1
    is_hub = children_cnt >= 2
    r = np.clip(0.85 * np.sum(w[:, limb_depth == 1], axis=1) + 0.45 * np.sum(w[:, limb_depth == 2], axis=1) + 0.35 * np.sum(w[:, is_hub], axis=1), 0.0, 1.0)
    short_branch = np.zeros(n_bones, dtype=bool)
    for bid in range((int(np.max(branch_id)) if n_bones > 0 else -1) + 1):
        b_idx = np.flatnonzero(branch_id == bid)
        if 0 < len(b_idx) <= 3:
            short_branch[b_idx] = True
    up_mask = np.clip((nrm[:, 2] - 0.15) / 0.85, 0.0, 1.0)
    g = np.clip(0.90 * np.sum(w[:, short_branch & (limb_depth >= 2)], axis=1) + 0.45 * np.sum(w[:, short_branch & (limb_depth == 1)], axis=1) * up_mask, 0.0, 1.0)
    b = np.clip((np.sum(w[:, is_trunk], axis=1) + 0.65 * np.sum(w[:, short_branch], axis=1)) * up_mask, 0.0, 1.0)
    src, dst, inv_deg = build_vertex_adjacency(w.shape[0], edges)
    rgb = np.clip(_laplacian_smooth(np.stack([r, g, b], axis=1).astype(np.float32), src, dst, inv_deg, 4, 0.5), 0.0, 1.0)
    return np.concatenate([rgb, np.ones((w.shape[0], 1), dtype=np.float32)], axis=1)
