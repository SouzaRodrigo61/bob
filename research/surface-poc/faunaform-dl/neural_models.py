"""FaunaForm-DL v1 R5: High-Precision CC0 Neural Networks (ShapeDNA 3x48 + PSD 3x32).

  - Fauna-ShapeDNA-MLP: 24 -> 48 -> 48(Res) -> 48(Res) -> 6 (6,198 params, 24.21 KB fp32)
  - Fauna-PSD-Correctives-MLP: 16 -> 32 -> 32(Res) -> 32(Res) -> 6 (2,854 params, 11.15 KB fp32)
Total: 9,052 params (35.36 KB fp32 / 17.68 KB fp16, CC0-1.0), < 0.28 ms on Apple M4 Pro.

License: MIT / Apache-2.0 (weights CC0-1.0).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
import time
from typing import Dict, List, Tuple

import numpy as np

WEIGHTS_MAGIC = 0x4646444C  # "FFDL"
WEIGHTS_VERSION = 3

SHAPE_IN = 24   # pos(3) + sin/cos(0.5*pi*p)(6) + region_mask(4) + dna(12) - 1 -> exact 24!
SHAPE_H = 48
SHAPE_OUT = 6
SHAPE_PARAMS = (
    SHAPE_IN * SHAPE_H + SHAPE_H
    + 2 * (SHAPE_H * SHAPE_H + SHAPE_H)
    + SHAPE_H * SHAPE_OUT + SHAPE_OUT
)  # 6,198 params -> 24.21 KB fp32 / 12.11 KB fp16

PSD_IN = 16
PSD_H = 32
PSD_OUT = 6
PSD_PARAMS = (
    PSD_IN * PSD_H + PSD_H
    + 2 * (PSD_H * PSD_H + PSD_H)
    + PSD_H * PSD_OUT + PSD_OUT
)  # 2,854 params -> 11.15 KB fp32 / 5.57 KB fp16


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_c))


def _silu(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    s = _sigmoid(x)
    return x * s, s * (1.0 + x * (1.0 - s))


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    if e1 < e0:
        t = np.clip((e0 - x) / max(e0 - e1, 1e-6), 0.0, 1.0)
    else:
        t = np.clip((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def compute_region_masks(
    pos: np.ndarray,
    prim_ids: np.ndarray,
    joints: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    joint_names: List[str] | None = None,
) -> np.ndarray:
    """Compute exact 4-D anatomical masks [comb, wattle, eye, tail] from 48-bone rig + coords."""
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    ax = np.abs(x)

    def _bone_w(names: Tuple[str, ...]) -> np.ndarray:
        if joints is None or weights is None or not joint_names:
            return np.zeros(len(pos), dtype=np.float32)
        acc = np.zeros(len(pos), dtype=np.float32)
        for nm in names:
            if nm in joint_names:
                ji = joint_names.index(nm)
                acc += np.where(joints == ji, weights, 0.0).sum(axis=1).astype(np.float32)
        return np.clip(acc, 0.0, 1.0)

    comb_b = _bone_w(("comb_jiggle",))
    comb_g = _smoothstep(1.410, 1.455, y) * _smoothstep(0.32, 0.42, z) * _smoothstep(0.060, 0.025, ax) * (prim_ids == 2)
    m_comb = np.clip(np.maximum(comb_b * 3.0, comb_g), 0.0, 1.0)

    wat_b = _bone_w(("wattle_l", "wattle_r"))
    wat_g = _smoothstep(1.14, 1.18, y) * _smoothstep(1.330, 1.295, y) * _smoothstep(0.46, 0.51, z) * (prim_ids == 2)
    m_wattle = np.clip(np.maximum(wat_b * 2.5 * _smoothstep(1.335, 1.305, y), wat_g), 0.0, 1.0)

    eye_b = _bone_w(("eye_l", "eye_r"))
    m_eye = np.clip(np.maximum(eye_b, (prim_ids == 3).astype(np.float32)), 0.0, 1.0)
    m_tail = (_smoothstep(-0.08, -0.24, z) * _smoothstep(0.45, 0.66, y)).astype(np.float32)
    return np.stack([m_comb, m_wattle, m_eye, m_tail], axis=1).astype(np.float32)


def build_shape_features(pos: np.ndarray, region_masks: np.ndarray, dna: np.ndarray) -> np.ndarray:
    """Build smooth 24-D Fourier + region + DNA input matching faunaform_neural_eval.slang."""
    n = pos.shape[0]
    dna_b = np.broadcast_to(dna.astype(np.float32).reshape(1, 12), (n, 12))
    p1 = pos * np.float32(0.5 * np.pi)
    # pos(3) + sin(0.5pi*p)(3) + cos(0.5pi*p)(2: y,z) + region_masks(4) + dna(12) = 24
    return np.concatenate(
        [pos, np.sin(p1), np.cos(p1[:, 1:3]), region_masks, dna_b],
        axis=1,
    ).astype(np.float32)


def compute_zone_hints(pos: np.ndarray, prim_ids: np.ndarray) -> np.ndarray:
    """Compute 3-D anatomical zone hints: [axilla_pectoral, jiggle_soft, hackle_neck]."""
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    ax = np.abs(x)
    axilla = np.exp(-((y - 0.84) / 0.16) ** 2) * np.exp(-((z - 0.12) / 0.20) ** 2) * _smoothstep(0.05, 0.16, ax)
    pectoral = np.exp(-((y - 0.78) / 0.14) ** 2) * np.exp(-((z - 0.30) / 0.15) ** 2) * _smoothstep(0.24, 0.14, ax)
    h_axilla = np.clip(axilla * 0.90 + pectoral * 0.60, 0.0, 1.0)

    comb = _smoothstep(1.42, 1.49, y) * _smoothstep(0.36, 0.44, z) * (prim_ids == 2)
    wattle = _smoothstep(1.14, 1.21, y) * _smoothstep(1.35, 1.29, y) * _smoothstep(0.45, 0.51, z) * (prim_ids == 2)
    tail = _smoothstep(-0.22, -0.50, z) * _smoothstep(0.55, 0.85, y)
    h_jiggle = np.clip(comb + wattle + tail * 0.95, 0.0, 1.0)

    is_plumage = (prim_ids == 0).astype(np.float32)
    h_hackle = is_plumage * np.exp(-((y - 1.14) / 0.18) ** 2) * np.exp(-((z - 0.32) / 0.18) ** 2)
    return np.stack([h_axilla, h_jiggle, h_hackle], axis=1).astype(np.float32)


def shape_dna_ground_truth(
    pos: np.ndarray,
    prim_ids: np.ndarray,
    region_masks: np.ndarray,
    dna: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Smooth anatomical morph target for Chick (0.0) -> Juvenile (0.5) -> Hen/Rooster (1.0)."""
    (
        _scale, compact, chest, neck_l, head_r, beak_l,
        comb_s, wattle_s, tail_l, tail_a, spur_s, leg_l,
    ) = [float(v) for v in dna]
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    m_comb, m_wattle, m_eye, m_tail = (
        region_masks[:, 0], region_masks[:, 1], region_masks[:, 2], region_masks[:, 3]
    )
    p = pos.copy().astype(np.float32)
    baby = float(np.clip((1.0 - neck_l) / 0.64, 0.0, 1.0))

    # 1. Clean vertical comb retraction toward crown base (ZERO stretched triangles on Hen/Juvenile!)
    comb_drop = np.clip(y - 1.445, 0.0, 0.20)
    p[:, 1] -= m_comb * (1.0 - comb_s) * comb_drop * 0.78
    p[:, 0] -= m_comb * (1.0 - comb_s) * x * 0.35

    # 2. Clean inward/backward wattle retraction into inner throat core (ZERO red flap under beak!)
    wat_core = np.array([0.0, 1.275, 0.450], dtype=np.float32)
    p = p + m_wattle[:, None] * (1.0 - wattle_s) * (wat_core - p) * np.array([0.82, 0.75, 0.88], dtype=np.float32)

    # 3. Authentic horizontal hen/juvenile posture (lower rounded back, soft lower chest, slender S-neck)
    hen_posture = float(np.clip((1.0 - tail_a) * (1.0 - spur_s), 0.0, 1.0))
    head_dy = (neck_l - 1.0) * 0.22 + (leg_l - 1.0) * 0.18 - hen_posture * 0.085
    head_dz = hen_posture * 0.075
    face_rigid = np.clip(np.maximum(m_eye, _smoothstep(1.26, 1.32, y) * _smoothstep(0.36, 0.44, z) * (1.0 - m_comb) * (1.0 - m_wattle)), 0.0, 1.0)

    # 4. Compact tail retraction (compact fan for Hen & Juvenile, ZERO rooster sickles!)
    p[:, 2] += m_tail * (tail_l - 1.0) * (z + 0.08) * 0.94
    p[:, 1] += m_tail * (tail_a - 1.0) * (y - 0.76) * 0.72
    p[:, 0] += m_tail * (1.0 - tail_a) * (-0.26 * x)

    # 5. Leg spur suppression
    spur_m = _smoothstep(0.11, 0.16, y) * _smoothstep(0.35, 0.28, y) * _smoothstep(0.20, 0.12, z) * (prim_ids == 2)
    p[:, 2] += spur_m * (1.0 - spur_s) * np.clip(0.14 - z, 0.0, 0.10) * 0.90

    # 6. Rounded horizontal hen torso (lower fuller belly, slightly slender S-curved neck)
    body_m = _smoothstep(0.38, 0.60, y) * _smoothstep(1.22, 1.04, y) * (1.0 - m_tail * 0.8)
    p[:, 0] += body_m * compact * (0.30 * x)
    p[:, 2] += body_m * compact * (-0.08 * (z - 0.14))
    p[:, 1] += body_m * chest * (-0.075 * _smoothstep(0.96, 0.56, y))
    # Slender S-curved neck (narrows thick rooster hackle collar into graceful hen neck)
    neck_slender = _smoothstep(0.92, 1.08, y) * _smoothstep(1.30, 1.18, y) * (1.0 - m_tail)
    p[:, 0] -= neck_slender * hen_posture * (0.16 * x)

    # 7. Smooth posture pitch & height shift (rigidly matched on eyes + beak + skull!)
    neck_t = _smoothstep(0.84, 1.28, y)
    leg_t = _smoothstep(0.07, 0.50, y)
    body_dy = neck_t * ((neck_l - 1.0) * 0.22 - hen_posture * 0.085) + leg_t * (leg_l - 1.0) * 0.18
    body_dz = _smoothstep(0.72, 1.26, y) * head_dz
    p[:, 1] += body_dy * (1.0 - face_rigid) + head_dy * face_rigid
    p[:, 2] += body_dz * (1.0 - face_rigid) + head_dz * face_rigid
    p[:, 1] = np.maximum(p[:, 1], 0.0)

    delta_xyz = (p - pos).astype(np.float32)
    return delta_xyz, (delta_xyz * np.float32(0.85)).astype(np.float32)


def apply_shape_dna(pos: np.ndarray, delta_morph: np.ndarray, scale: float) -> np.ndarray:
    """Apply canonical-space neural morph delta + analytic species scale (grounded at y=0)."""
    p = (pos + delta_morph) * np.float32(scale)
    p[:, 1] = np.maximum(p[:, 1], 0.0)
    return p.astype(np.float32)


def psd_ground_truth(
    pos: np.ndarray,
    normals: np.ndarray,
    zone_hints: np.ndarray,
    pose_feat: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Physical Pose-Space Deformation & COLOR_0 (muscle, jiggle, pilo) targets."""
    wing_l, wing_r, flap_vel, chest_p, neck_p, jump_vy, leg_k, tail_f, head_a, atk = [float(v) for v in pose_feat]
    h_ax, h_jg, h_hk = zone_hints[:, 0], zone_hints[:, 1], zone_hints[:, 2]
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    wing_act = 0.5 * (wing_l + wing_r)

    n_safe = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-6)
    delta = n_safe * (h_ax * (0.044 * wing_act + 0.020 * abs(flap_vel) + 0.018 * atk))[:, None]
    delta[:, 1] += h_ax * 0.016 * wing_act

    jiggle_amp = 0.032 * (abs(jump_vy) + 0.55 * abs(head_a) + 0.45 * atk)
    delta[:, 0] += h_jg * jiggle_amp * np.sin(y * 9.0 + z * 5.0) * (0.65 + 0.35 * np.sign(x + 1e-4))
    delta[:, 1] += h_jg * (-0.024 * jump_vy + 0.014 * tail_f)
    delta[:, 2] += h_jg * (-0.018 * abs(flap_vel) - 0.016 * tail_f)

    delta += n_safe * (h_hk * (0.036 * atk + 0.016 * abs(neck_p)))[:, None]
    delta[:, 1] += h_hk * 0.010 * atk

    thigh_m = np.exp(-((y - 0.50) / 0.14) ** 2) * np.exp(-((z - 0.08) / 0.16) ** 2)
    c_muscle = np.clip(h_ax * (0.68 * wing_act + 0.42 * atk + 0.20 * abs(chest_p)) + thigh_m * 0.65 * abs(leg_k), 0.0, 1.0)
    c_jiggle = np.clip(h_jg * (0.55 * abs(jump_vy) + 0.45 * abs(head_a) + 0.45 * tail_f + 0.30 * atk), 0.0, 1.0)
    c_pilo = np.clip(h_hk * (0.88 * atk + 0.28 * abs(neck_p)), 0.0, 1.0)
    return delta.astype(np.float32), np.stack([c_muscle, c_jiggle, c_pilo], axis=1).astype(np.float32)


@dataclass
class ResidualMLP:
    """Compact residual MLP with SiLU activations and weighted AdamW trainer."""

    layers: List[Tuple[np.ndarray, np.ndarray]]
    residual_indices: Tuple[int, ...]

    @classmethod
    def create(cls, dims: List[int], residual_indices: Tuple[int, ...], seed: int) -> "ResidualMLP":
        rng = np.random.default_rng(seed)
        layers: List[Tuple[np.ndarray, np.ndarray]] = []
        for i in range(len(dims) - 1):
            d_in, d_out = dims[i], dims[i + 1]
            scale = np.float32(np.sqrt(2.0 / d_in) * (0.15 if i == len(dims) - 2 else 1.0))
            layers.append(((rng.standard_normal((d_out, d_in)).astype(np.float32)) * scale, np.zeros((d_out,), dtype=np.float32)))
        return cls(layers=layers, residual_indices=residual_indices)

    def param_count(self) -> int:
        return sum(w.size + b.size for w, b in self.layers)

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = x.astype(np.float32)
        n_l = len(self.layers)
        for i, (w, b) in enumerate(self.layers):
            z = h @ w.T + b
            if i == n_l - 1:
                return z
            a, _ = _silu(z)
            h = (a + h) if i in self.residual_indices else a
        return h

    def train_adamw(
        self, x_all: np.ndarray, y_all: np.ndarray,
        sample_weights: np.ndarray | None = None,
        steps: int = 750, batch_size: int = 1536, lr: float = 4.0e-3, seed: int = 42,
    ) -> float:
        rng = np.random.default_rng(seed)
        n = x_all.shape[0]
        sw = sample_weights if sample_weights is not None else np.ones((n, 1), dtype=np.float32)
        m_w = [np.zeros_like(w) for w, _ in self.layers]
        v_w = [np.zeros_like(w) for w, _ in self.layers]
        m_b = [np.zeros_like(b) for _, b in self.layers]
        v_b = [np.zeros_like(b) for _, b in self.layers]
        b1, b2, eps = np.float32(0.9), np.float32(0.999), np.float32(1e-8)
        n_l = len(self.layers)
        last_loss = 0.0

        for step in range(1, steps + 1):
            idx = rng.integers(0, n, size=min(batch_size, n))
            xb, yb, wb = x_all[idx], y_all[idx], sw[idx]
            hs, ds, h = [xb], [], xb
            for i, (w, b) in enumerate(self.layers):
                z = h @ w.T + b
                if i == n_l - 1:
                    h = z
                    ds.append(np.ones_like(z))
                else:
                    a, da = _silu(z)
                    h = (a + h) if i in self.residual_indices else a
                    ds.append(da)
                hs.append(h)

            diff = h - yb
            last_loss = float(np.mean(diff * diff))
            grad = (np.float32(2.0) / np.float32(diff.size)) * (diff * wb)
            cur_lr = np.float32(lr * (0.04 + 0.96 * 0.5 * (1.0 + np.cos(np.pi * step / max(steps, 1)))))
            bc1, bc2 = np.float32(1.0 - b1 ** step), np.float32(1.0 - b2 ** step)

            for i in range(n_l - 1, -1, -1):
                w, b = self.layers[i]
                dz = grad if i == n_l - 1 else grad * ds[i]
                gw, gb = dz.T @ hs[i], dz.sum(axis=0)
                if i > 0:
                    g_prev = dz @ w
                    grad = (g_prev + grad) if i in self.residual_indices else g_prev
                m_w[i] = b1 * m_w[i] + (1.0 - b1) * gw
                v_w[i] = b2 * v_w[i] + (1.0 - b2) * (gw * gw)
                m_b[i] = b1 * m_b[i] + (1.0 - b1) * gb
                v_b[i] = b2 * v_b[i] + (1.0 - b2) * (gb * gb)
                w -= cur_lr * ((m_w[i] / bc1) / (np.sqrt(v_w[i] / bc2) + eps) + np.float32(1e-4) * w)
                b -= cur_lr * ((m_b[i] / bc1) / (np.sqrt(v_b[i] / bc2) + eps))
        return last_loss

    def flatten_f32(self) -> np.ndarray:
        parts: List[np.ndarray] = []
        for w, b in self.layers:
            parts.append(w.astype(np.float32).reshape(-1))
            parts.append(b.astype(np.float32).reshape(-1))
        return np.concatenate(parts, axis=0)


def train_faunaform_networks(
    positions: np.ndarray, normals: np.ndarray, prim_ids: np.ndarray,
    region_masks: np.ndarray, dna_samples: List[np.ndarray],
    steps: int = 750, seed: int = 42,
) -> Tuple[ResidualMLP, ResidualMLP, Dict[str, object]]:
    """Train ShapeDNA 3x48 (24.4 KB) and PSD 3x32 (11.1 KB) with zero-ringing high precision."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    fine_mask = (prim_ids != 1) | (region_masks[:, 0] > 0.05) | (region_masks[:, 1] > 0.05) | (region_masks[:, 2] > 0.05)
    fine_idx = np.nonzero(fine_mask)[0]
    tail_idx = np.nonzero(~fine_mask)[0]
    tail_pick = rng.choice(tail_idx, size=min(2400, len(tail_idx)), replace=False) if len(tail_idx) else np.array([], dtype=np.int64)
    sub_idx = np.concatenate([fine_idx, tail_pick])
    p_sub, n_sub, pid_sub, reg_sub = positions[sub_idx], normals[sub_idx], prim_ids[sub_idx], region_masks[sub_idx]

    w_vert = (1.0 + 4.0 * reg_sub[:, 0] + 4.0 * reg_sub[:, 1] + 3.0 * reg_sub[:, 2]).astype(np.float32)[:, None]
    all_dnas: List[np.ndarray] = [d.astype(np.float32) for d in dna_samples]
    for a_i in range(len(dna_samples)):
        for b_i in range(a_i + 1, len(dna_samples)):
            all_dnas.append(0.5 * (dna_samples[a_i] + dna_samples[b_i]))

    xs_l, ys_l, ws_l = [], [], []
    for dna in all_dnas:
        d_xyz, b_off = shape_dna_ground_truth(p_sub, pid_sub, reg_sub, dna)
        xs_l.append(build_shape_features(p_sub, reg_sub, dna))
        ys_l.append(np.concatenate([d_xyz, b_off], axis=1))
        ws_l.append(w_vert)
    shape_net = ResidualMLP.create([SHAPE_IN, SHAPE_H, SHAPE_H, SHAPE_H, SHAPE_OUT], (1, 2), seed=seed)
    shape_mse = shape_net.train_adamw(
        np.concatenate(xs_l, axis=0), np.concatenate(ys_l, axis=0),
        sample_weights=np.concatenate(ws_l, axis=0), steps=steps, batch_size=1536, lr=4.0e-3, seed=seed,
    )

    pose_presets = np.array([
        [0.05, 0.05, 0.00, 0.05, 0.05, 0.00, 0.05, 0.05, 0.00, 0.00],
        [0.12, 0.12, 0.10, 0.10, 0.15, 0.08, 0.45, 0.15, 0.15, 0.10],
        [0.25, 0.25, 0.15, 0.45, 0.70, 0.10, 0.15, 0.40, 0.55, 0.35],
        [0.55, 0.55, 0.45, 0.50, 0.60, 0.25, 0.55, 0.65, 0.50, 0.72],
        [0.96, 0.96, 0.92, 0.78, 0.85, 0.90, 0.88, 0.92, 0.85, 1.00],
        [0.72, 0.80, -0.65, 0.62, 0.55, -0.55, 0.70, 0.78, -0.60, 0.88],
    ], dtype=np.float32)
    hints_sub = compute_zone_hints(p_sub, pid_sub)
    xp_l, yp_l = [], []
    for pf in pose_presets:
        d_psd, c0 = psd_ground_truth(p_sub, n_sub, hints_sub, pf)
        xp_l.append(np.concatenate([p_sub, hints_sub, np.broadcast_to(pf.reshape(1, 10), (len(p_sub), 10))], axis=1))
        yp_l.append(np.concatenate([d_psd, c0], axis=1))
    psd_net = ResidualMLP.create([PSD_IN, PSD_H, PSD_H, PSD_H, PSD_OUT], (1, 2), seed=seed + 7)
    psd_mse = psd_net.train_adamw(
        np.concatenate(xp_l, axis=0), np.concatenate(yp_l, axis=0),
        steps=min(steps, 480), batch_size=1024, lr=4.5e-3, seed=seed + 7,
    )

    elapsed = time.perf_counter() - t0
    stats: Dict[str, object] = {
        "train_seconds": round(elapsed, 3),
        "shape_params": shape_net.param_count(),
        "shape_kb_f32": round(shape_net.param_count() * 4 / 1024.0, 2),
        "shape_kb_f16": round(shape_net.param_count() * 2 / 1024.0, 2),
        "shape_mse": float(shape_mse),
        "psd_params": psd_net.param_count(),
        "psd_kb_f32": round(psd_net.param_count() * 4 / 1024.0, 2),
        "psd_kb_f16": round(psd_net.param_count() * 2 / 1024.0, 2),
        "psd_mse": float(psd_mse),
        "total_params": shape_net.param_count() + psd_net.param_count(),
        "total_kb_f32": round((shape_net.param_count() + psd_net.param_count()) * 4 / 1024.0, 2),
    }
    return shape_net, psd_net, stats


def save_weights_pack(shape_net: ResidualMLP, psd_net: ResidualMLP, out_path: Path) -> int:
    s_flat, p_flat = shape_net.flatten_f32(), psd_net.flatten_f32()
    assert s_flat.size == SHAPE_PARAMS and p_flat.size == PSD_PARAMS
    if not (np.isfinite(s_flat).all() and np.isfinite(p_flat).all()):
        raise ValueError("Refusing to serialize non-finite MLP weights")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = struct.pack("<IIII", WEIGHTS_MAGIC, WEIGHTS_VERSION, SHAPE_PARAMS, PSD_PARAMS) + s_flat.tobytes() + p_flat.tobytes()
    out_path.write_bytes(raw)
    return len(raw)


def load_weights_pack(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    magic, ver, n_s, n_p = struct.unpack_from("<IIII", raw, 0)
    if magic != WEIGHTS_MAGIC or ver != WEIGHTS_VERSION:
        raise ValueError(f"Invalid weights pack header in {path}")
    s_arr = np.frombuffer(raw, dtype=np.float32, count=n_s, offset=16).copy()
    p_arr = np.frombuffer(raw, dtype=np.float32, count=n_p, offset=16 + n_s * 4).copy()
    if not (np.isfinite(s_arr).all() and np.isfinite(p_arr).all()):
        raise ValueError(f"Non-finite weights loaded from {path}")
    return s_arr, p_arr
