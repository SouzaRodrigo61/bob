"""FaunaForm-DL v1: Compact CC0 Neural Networks (ShapeDNA-MLP + PSD-Correctives-MLP).

Architecture sized for register-resident Slang GPU execution (< 0.30 ms @ 22K verts
on Apple M4 Pro) while preserving full anatomical morphological expressiveness:
  - Fauna-ShapeDNA-MLP: 27 -> 32 -> 32 (Res) -> 32 (Res) -> 6 (3,206 params, 12.5 KB fp32)
  - Fauna-PSD-Correctives-MLP: 16 -> 32 -> 32 (Res) -> 32 (Res) -> 6 (2,854 params, 11.1 KB fp32)
Total: 6,060 params (23.7 KB fp32 / 11.8 KB fp16, CC0-1.0).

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
WEIGHTS_VERSION = 2

SHAPE_IN = 27
SHAPE_H = 32
SHAPE_OUT = 6
SHAPE_PARAMS = (
    SHAPE_IN * SHAPE_H + SHAPE_H
    + SHAPE_H * SHAPE_H + SHAPE_H
    + SHAPE_H * SHAPE_H + SHAPE_H
    + SHAPE_H * SHAPE_OUT + SHAPE_OUT
)  # 3,206 params -> 12.5 KB fp32 / 6.3 KB fp16

PSD_IN = 16
PSD_H = 32
PSD_OUT = 6
PSD_PARAMS = (
    PSD_IN * PSD_H + PSD_H
    + PSD_H * PSD_H + PSD_H
    + PSD_H * PSD_H + PSD_H
    + PSD_H * PSD_OUT + PSD_OUT
)  # 2,854 params -> 11.1 KB fp32 / 5.6 KB fp16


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


def build_shape_features(pos: np.ndarray, dna: np.ndarray) -> np.ndarray:
    """Build 27-D Fourier + DNA input features matching faunaform_neural_eval.slang."""
    n = pos.shape[0]
    dna_b = np.broadcast_to(dna.astype(np.float32).reshape(1, 12), (n, 12))
    p1 = pos * np.float32(np.pi)
    p2 = pos * np.float32(2.0 * np.pi)
    return np.concatenate(
        [pos, np.sin(p1), np.cos(p1), np.sin(p2), np.cos(p2), dna_b],
        axis=1,
    ).astype(np.float32)


def compute_zone_hints(pos: np.ndarray, prim_ids: np.ndarray) -> np.ndarray:
    """Compute 3-D anatomical zone hints: [axilla_pectoral, jiggle_soft, hackle_neck]."""
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    ax = np.abs(x)
    # Axilla & pectoral region around wing roots
    axilla = (
        np.exp(-((y - 0.84) / 0.16) ** 2)
        * np.exp(-((z - 0.12) / 0.20) ** 2)
        * _smoothstep(0.05, 0.16, ax)
    )
    pectoral = (
        np.exp(-((y - 0.78) / 0.14) ** 2)
        * np.exp(-((z - 0.30) / 0.15) ** 2)
        * (1.0 - _smoothstep(0.14, 0.24, ax))
    )
    h_axilla = np.clip(axilla * 0.90 + pectoral * 0.60, 0.0, 1.0)

    # Soft jiggle tissues: comb, wattles, sickle tail
    comb = _smoothstep(1.40, 1.49, y) * _smoothstep(0.36, 0.44, z) * (prim_ids == 2)
    wattle = (
        _smoothstep(1.14, 1.21, y)
        * (1.0 - _smoothstep(1.29, 1.35, y))
        * _smoothstep(0.44, 0.50, z)
        * (prim_ids == 2)
    )
    tail = _smoothstep(-0.22, -0.50, z) * _smoothstep(0.55, 0.85, y)
    h_jiggle = np.clip(comb + wattle + tail * 0.95, 0.0, 1.0)

    # Neck & mantle hackle feathers (prim 0)
    is_plumage = (prim_ids == 0).astype(np.float32)
    h_hackle = (
        is_plumage
        * np.exp(-((y - 1.14) / 0.18) ** 2)
        * np.exp(-((z - 0.32) / 0.18) ** 2)
    )
    return np.stack([h_axilla, h_jiggle, h_hackle], axis=1).astype(np.float32)


def shape_dna_ground_truth(
    pos: np.ndarray, prim_ids: np.ndarray, dna: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Anatomical canonical-space morphological delta (BEFORE analytic dna[0] global scale).

    Keeping global scale analytic in Slang & Python lets the compact MLP dedicate 100% of
    its capacity to fine anatomical differentiation (comb, wattles, beak, head allometry,
    compact body, rounded hen/chick tail, spur removal) with zero head folding!
    """
    (
        _scale, compact, chest, neck_l, head_r, beak_l,
        comb_s, wattle_s, tail_l, tail_a, spur_s, leg_l,
    ) = [float(v) for v in dna]
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    p = pos.copy().astype(np.float32)

    # 1. Comb retraction cleanly into crown (y > 1.43, z > 0.36, prim 2)
    comb_m = _smoothstep(1.42, 1.48, y) * _smoothstep(0.35, 0.43, z) * (prim_ids == 2)
    comb_anchor = np.array([0.0, 1.43, 0.46], dtype=np.float32)
    p += comb_m[:, None] * (comb_s - 1.0) * (p - comb_anchor) * np.array([0.40, 0.90, 0.45], dtype=np.float32)

    # 2. Wattle retraction cleanly into throat (y in 1.14..1.31, z > 0.45, prim 2)
    wattle_m = (
        _smoothstep(1.13, 1.20, y)
        * (1.0 - _smoothstep(1.28, 1.34, y))
        * _smoothstep(0.45, 0.51, z)
        * (prim_ids == 2)
    )
    wattle_anchor = np.array([0.0, 1.31, 0.48], dtype=np.float32)
    p += wattle_m[:, None] * (wattle_s - 1.0) * (p - wattle_anchor) * np.array([0.55, 0.85, 0.55], dtype=np.float32)

    # 3. Beak shortening (z > 0.55, y in 1.30..1.42)
    beak_m = _smoothstep(0.54, 0.59, z) * _smoothstep(1.29, 1.33, y) * (1.0 - _smoothstep(1.41, 1.46, y))
    p[:, 2] += beak_m * (beak_l - 1.0) * (z - 0.54) * 0.70

    # 4. Tail length & sickle arch reduction (compact retracted hen/chick tail, no long sickles!)
    tail_m = _smoothstep(-0.08, -0.24, z) * _smoothstep(0.45, 0.66, y)
    p[:, 2] += tail_m * (tail_l - 1.0) * (z + 0.08) * 0.96
    p[:, 1] += tail_m * (tail_a - 1.0) * (y - 0.78) * 0.68
    p[:, 0] += tail_m * (1.0 - tail_a) * (-0.22 * x)

    # 5. Leg spur suppression (y in 0.12..0.34, z < 0.14, prim 2)
    spur_m = (
        _smoothstep(0.10, 0.16, y)
        * (1.0 - _smoothstep(0.28, 0.36, y))
        * (1.0 - _smoothstep(0.12, 0.20, z))
        * (prim_ids == 2)
    )
    p[:, 2] += spur_m * (1.0 - spur_s) * np.clip(0.14 - z, 0.0, 0.10) * 0.85

    # 6. Body compactness & plump rounded chest/belly (hen & chubby round chick ball)
    body_m = _smoothstep(0.38, 0.62, y) * (1.0 - _smoothstep(1.08, 1.26, y)) * (1.0 - tail_m * 0.75)
    p[:, 0] += body_m * compact * (0.34 * x)
    p[:, 2] += body_m * compact * (-0.14 * (z - 0.14))
    p[:, 1] += body_m * chest * (-0.065 * (1.0 - _smoothstep(0.62, 0.96, y)))

    # 7. Head + neck coherent allometry (smooth slender hen neck, plump round chick head — zero fold!)
    head_m = _smoothstep(1.22, 1.34, y) * _smoothstep(0.26, 0.40, z)
    head_ctr = np.array([0.0, 1.37, 0.47], dtype=np.float32)
    p += head_m[:, None] * (head_r - 1.0) * (p - head_ctr) * 0.42

    # Smooth linear neck compression across full neck span (never crushes jaw into chest!)
    neck_t = np.clip((y - 0.88) / 0.52, 0.0, 1.0)
    p[:, 1] += neck_t * (neck_l - 1.0) * 0.22

    # 8. Leg length adjustment (feet anchored at y = 0)
    upper_m = _smoothstep(0.08, 0.54, y)
    p[:, 1] += upper_m * (leg_l - 1.0) * 0.14
    p[:, 1] = np.maximum(p[:, 1], 0.0)

    delta_xyz = (p - pos).astype(np.float32)
    bone_off = (delta_xyz * np.float32(0.85)).astype(np.float32)
    return delta_xyz, bone_off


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
    wing_l, wing_r, flap_vel, chest_p, neck_p, jump_vy, leg_k, tail_f, head_a, atk = [
        float(v) for v in pose_feat
    ]
    h_ax, h_jg, h_hk = zone_hints[:, 0], zone_hints[:, 1], zone_hints[:, 2]
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    wing_act = 0.5 * (wing_l + wing_r)

    n_safe = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-6)
    bulge_amp = h_ax * (0.044 * wing_act + 0.020 * abs(flap_vel) + 0.018 * atk)
    delta = n_safe * bulge_amp[:, None]
    delta[:, 1] += h_ax * 0.016 * wing_act

    jiggle_amp = 0.032 * (abs(jump_vy) + 0.55 * abs(head_a) + 0.45 * atk)
    comb_side = np.sign(x + 1e-4)
    delta[:, 0] += h_jg * jiggle_amp * np.sin(y * 9.0 + z * 5.0) * (0.65 + 0.35 * comb_side)
    delta[:, 1] += h_jg * (-0.024 * jump_vy + 0.014 * tail_f)
    delta[:, 2] += h_jg * (-0.018 * abs(flap_vel) - 0.016 * tail_f)

    pilo_amp = h_hk * (0.036 * atk + 0.016 * abs(neck_p))
    delta += n_safe * pilo_amp[:, None]
    delta[:, 1] += h_hk * 0.010 * atk

    thigh_m = np.exp(-((y - 0.50) / 0.14) ** 2) * np.exp(-((z - 0.08) / 0.16) ** 2)
    c_muscle = np.clip(h_ax * (0.68 * wing_act + 0.42 * atk + 0.20 * abs(chest_p)) + thigh_m * 0.65 * abs(leg_k), 0.0, 1.0)
    c_jiggle = np.clip(h_jg * (0.55 * abs(jump_vy) + 0.45 * abs(head_a) + 0.45 * tail_f + 0.30 * atk), 0.0, 1.0)
    c_pilo = np.clip(h_hk * (0.88 * atk + 0.28 * abs(neck_p)), 0.0, 1.0)
    color0 = np.stack([c_muscle, c_jiggle, c_pilo], axis=1).astype(np.float32)
    return delta.astype(np.float32), color0


@dataclass
class ResidualMLP:
    """Compact residual MLP with SiLU activations and AdamW NumPy trainer."""

    layers: List[Tuple[np.ndarray, np.ndarray]]
    residual_indices: Tuple[int, ...]

    @classmethod
    def create(cls, dims: List[int], residual_indices: Tuple[int, ...], seed: int) -> "ResidualMLP":
        rng = np.random.default_rng(seed)
        layers: List[Tuple[np.ndarray, np.ndarray]] = []
        for i in range(len(dims) - 1):
            d_in, d_out = dims[i], dims[i + 1]
            scale = np.float32(np.sqrt(2.0 / d_in) * (0.25 if i == len(dims) - 2 else 1.0))
            w = (rng.standard_normal((d_out, d_in)).astype(np.float32)) * scale
            b = np.zeros((d_out,), dtype=np.float32)
            layers.append((w, b))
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
        self,
        x_all: np.ndarray,
        y_all: np.ndarray,
        steps: int = 320,
        batch_size: int = 1024,
        lr: float = 5e-3,
        seed: int = 42,
    ) -> float:
        rng = np.random.default_rng(seed)
        n = x_all.shape[0]
        m_w = [np.zeros_like(w) for w, _ in self.layers]
        v_w = [np.zeros_like(w) for w, _ in self.layers]
        m_b = [np.zeros_like(b) for _, b in self.layers]
        v_b = [np.zeros_like(b) for _, b in self.layers]
        b1, b2, eps = np.float32(0.9), np.float32(0.999), np.float32(1e-8)
        n_l = len(self.layers)
        last_loss = 0.0

        for step in range(1, steps + 1):
            idx = rng.integers(0, n, size=min(batch_size, n))
            xb, yb = x_all[idx], y_all[idx]

            hs = [xb]
            ds: List[np.ndarray] = []
            h = xb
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
            grad = (np.float32(2.0) / np.float32(diff.size)) * diff

            cur_lr = np.float32(lr * (0.10 + 0.90 * 0.5 * (1.0 + np.cos(np.pi * step / max(steps, 1)))))
            bc1 = np.float32(1.0 - b1 ** step)
            bc2 = np.float32(1.0 - b2 ** step)

            for i in range(n_l - 1, -1, -1):
                w, b = self.layers[i]
                h_in = hs[i]
                dz = grad if i == n_l - 1 else grad * ds[i]
                gw = dz.T @ h_in
                gb = dz.sum(axis=0)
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
    positions: np.ndarray,
    normals: np.ndarray,
    prim_ids: np.ndarray,
    dna_samples: List[np.ndarray],
    steps: int = 320,
    seed: int = 42,
) -> Tuple[ResidualMLP, ResidualMLP, Dict[str, object]]:
    """Train both ShapeDNA-MLP (<150 KB) and PSD-Correctives-MLP (<250 KB) in seconds."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    n_verts = len(positions)
    sub_n = min(4096, n_verts)
    sub_idx = rng.choice(n_verts, size=sub_n, replace=False)
    p_sub = positions[sub_idx]
    n_sub = normals[sub_idx]
    pid_sub = prim_ids[sub_idx]

    all_dnas: List[np.ndarray] = [d.astype(np.float32) for d in dna_samples]
    for a_i in range(len(dna_samples)):
        for b_i in range(a_i + 1, len(dna_samples)):
            all_dnas.append(0.5 * (dna_samples[a_i] + dna_samples[b_i]))

    xs_l, ys_l = [], []
    for dna in all_dnas:
        d_xyz, b_off = shape_dna_ground_truth(p_sub, pid_sub, dna)
        xs_l.append(build_shape_features(p_sub, dna))
        ys_l.append(np.concatenate([d_xyz, b_off], axis=1))
    x_shape = np.concatenate(xs_l, axis=0)
    y_shape = np.concatenate(ys_l, axis=0)

    shape_net = ResidualMLP.create([SHAPE_IN, SHAPE_H, SHAPE_H, SHAPE_H, SHAPE_OUT], (1, 2), seed=seed)
    shape_mse = shape_net.train_adamw(x_shape, y_shape, steps=steps, batch_size=1024, lr=5.0e-3, seed=seed)

    pose_presets = np.array(
        [
            [0.05, 0.05, 0.00, 0.05, 0.05, 0.00, 0.05, 0.05, 0.00, 0.00],
            [0.12, 0.12, 0.10, 0.10, 0.15, 0.08, 0.45, 0.15, 0.15, 0.10],
            [0.25, 0.25, 0.15, 0.45, 0.70, 0.10, 0.15, 0.40, 0.55, 0.35],
            [0.55, 0.55, 0.45, 0.50, 0.60, 0.25, 0.55, 0.65, 0.50, 0.72],
            [0.96, 0.96, 0.92, 0.78, 0.85, 0.90, 0.88, 0.92, 0.85, 1.00],
            [0.72, 0.80, -0.65, 0.62, 0.55, -0.55, 0.70, 0.78, -0.60, 0.88],
        ],
        dtype=np.float32,
    )
    hints_sub = compute_zone_hints(p_sub, pid_sub)
    xp_l, yp_l = [], []
    for pf in pose_presets:
        d_psd, c0 = psd_ground_truth(p_sub, n_sub, hints_sub, pf)
        pf_b = np.broadcast_to(pf.reshape(1, 10), (sub_n, 10))
        xp_l.append(np.concatenate([p_sub, hints_sub, pf_b], axis=1))
        yp_l.append(np.concatenate([d_psd, c0], axis=1))
    x_psd = np.concatenate(xp_l, axis=0)
    y_psd = np.concatenate(yp_l, axis=0)

    psd_net = ResidualMLP.create([PSD_IN, PSD_H, PSD_H, PSD_H, PSD_OUT], (1, 2), seed=seed + 7)
    psd_mse = psd_net.train_adamw(x_psd, y_psd, steps=steps, batch_size=1024, lr=5.0e-3, seed=seed + 7)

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
    """Save both networks into a compact flat fp32 binary pack for Slang GPU."""
    s_flat = shape_net.flatten_f32()
    p_flat = psd_net.flatten_f32()
    assert s_flat.size == SHAPE_PARAMS, f"Shape params mismatch: {s_flat.size}"
    assert p_flat.size == PSD_PARAMS, f"PSD params mismatch: {p_flat.size}"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<IIII", WEIGHTS_MAGIC, WEIGHTS_VERSION, SHAPE_PARAMS, PSD_PARAMS)
    raw = header + s_flat.tobytes() + p_flat.tobytes()
    out_path.write_bytes(raw)
    return len(raw)


def load_weights_pack(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load flat fp32 weight arrays (shape_weights, psd_weights) from binary pack."""
    raw = path.read_bytes()
    magic, ver, n_s, n_p = struct.unpack_from("<IIII", raw, 0)
    if magic != WEIGHTS_MAGIC or ver != WEIGHTS_VERSION:
        raise ValueError(f"Invalid weights pack header in {path}")
    s_arr = np.frombuffer(raw, dtype=np.float32, count=n_s, offset=16).copy()
    p_arr = np.frombuffer(raw, dtype=np.float32, count=n_p, offset=16 + n_s * 4).copy()
    return s_arr, p_arr
