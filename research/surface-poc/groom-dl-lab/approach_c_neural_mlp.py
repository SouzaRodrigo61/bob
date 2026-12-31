"""Approach C: Neural Continuous Flow-Field + Micro-MLP Groom (NeuralFur / NeDO-style).

Pure-NumPy SIREN / Fourier-Feature Micro-MLP (~58K params, < 256 KB CC0 weights)
trained in seconds on (pos_3d, normal_3d, zone_id) to predict a C-infinity smooth
vector field of (tangent_flow, laydown_angle, clump_curvature, length) + fluid wind.
"""
from __future__ import annotations

import os
import time
import numpy as np

from approach_a_guides import build_cambered_plumes
from rooster_zones import NUM_ZONES, sample_feathered_surface, zone_param_arrays


def _normalize(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def encode_features(pos: np.ndarray, normals: np.ndarray, zone_ids: np.ndarray) -> np.ndarray:
    """Fourier positional encoding (L=4) on normalized pos_3d + normal_3d + zone one-hot -> 33 dims."""
    # Center & scale rooster bounding box roughly to [-1, 1]
    p = (pos - np.array([0.0, 0.02, 0.26])) / 0.25
    feats = []
    for k in range(4):
        freq = (2.0 ** k) * np.pi
        feats.append(np.sin(freq * p))
        feats.append(np.cos(freq * p))
    onehot = np.zeros((len(pos), NUM_ZONES), dtype=np.float32)
    onehot[np.arange(len(pos)), np.clip(zone_ids, 0, NUM_ZONES - 1)] = 1.0
    x = np.concatenate(feats + [normals, onehot], axis=-1).astype(np.float32)
    return x


class SirenMicroMLP:
    """3-hidden-layer SIREN Micro-MLP (33 -> 160 -> 160 -> 160 -> 6 = 57,926 params, ~226 KB)."""

    def __init__(self, in_dim: int = 33, hidden: int = 160, out_dim: int = 6, w0: float = 1.8, seed: int = 7):
        rng = np.random.default_rng(seed)
        self.w0 = float(w0)
        dims = [in_dim, hidden, hidden, hidden, out_dim]
        self.W: list[np.ndarray] = []
        self.b: list[np.ndarray] = []
        for i in range(len(dims) - 1):
            fan_in, fan_out = dims[i], dims[i + 1]
            if i == 0:
                bound = 1.0 / fan_in
            elif i < len(dims) - 2:
                bound = np.sqrt(6.0 / fan_in) / self.w0
            else:
                bound = np.sqrt(6.0 / fan_in) * 0.25
            self.W.append(rng.uniform(-bound, bound, size=(fan_in, fan_out)).astype(np.float32))
            self.b.append(np.zeros((1, fan_out), dtype=np.float32))

        # Adam state
        self.mW = [np.zeros_like(w) for w in self.W]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]
        self.vb = [np.zeros_like(b) for b in self.b]
        self.step = 0

    @property
    def param_count(self) -> int:
        return sum(w.size + b.size for w, b in zip(self.W, self.b))

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
        cache = []
        h = x
        for i in range(len(self.W) - 1):
            z = (h @ self.W[i] + self.b[i]) * self.w0
            h_next = np.sin(z)
            cache.append((h, z))
            h = h_next
        out = h @ self.W[-1] + self.b[-1]
        cache.append((h, out))
        return out, cache

    def infer(self, x: np.ndarray) -> np.ndarray:
        h = x
        for i in range(len(self.W) - 1):
            h = np.sin((h @ self.W[i] + self.b[i]) * self.w0)
        return h @ self.W[-1] + self.b[-1]

    def train_step(self, x: np.ndarray, y: np.ndarray, lr: float = 2.5e-3) -> float:
        pred, cache = self.forward(x)
        diff = pred - y
        loss = float(np.mean(diff * diff))
        grad = (2.0 / diff.size) * diff

        self.step += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - b1 ** self.step
        bc2 = 1.0 - b2 ** self.step

        # Output layer backprop
        h_last, _ = cache[-1]
        gW = h_last.T @ grad
        gb = np.sum(grad, axis=0, keepdims=True)
        grad_h = grad @ self.W[-1].T
        self._adam_update(len(self.W) - 1, gW, gb, lr, b1, b2, eps, bc1, bc2)

        # Hidden SIREN layers backprop
        for i in range(len(self.W) - 2, -1, -1):
            h_prev, z = cache[i]
            dz = grad_h * np.cos(z) * self.w0
            gW = h_prev.T @ dz
            gb = np.sum(dz, axis=0, keepdims=True)
            if i > 0:
                grad_h = dz @ self.W[i].T
            self._adam_update(i, gW, gb, lr, b1, b2, eps, bc1, bc2)

        return loss

    def _adam_update(self, idx, gW, gb, lr, b1, b2, eps, bc1, bc2):
        self.mW[idx] = b1 * self.mW[idx] + (1.0 - b1) * gW
        self.vW[idx] = b2 * self.vW[idx] + (1.0 - b2) * (gW * gW)
        self.mb[idx] = b1 * self.mb[idx] + (1.0 - b1) * gb
        self.vb[idx] = b2 * self.vb[idx] + (1.0 - b2) * (gb * gb)
        mW_hat = self.mW[idx] / bc1
        vW_hat = self.vW[idx] / bc2
        mb_hat = self.mb[idx] / bc1
        vb_hat = self.vb[idx] / bc2
        self.W[idx] -= lr * mW_hat / (np.sqrt(vW_hat) + eps)
        self.b[idx] -= lr * mb_hat / (np.sqrt(vb_hat) + eps)

    def save_weights(self, path: str) -> int:
        payload = {}
        for i, (w, b) in enumerate(zip(self.W, self.b)):
            payload[f"W{i}"] = w.astype(np.float32)
            payload[f"b{i}"] = b.astype(np.float32)
        np.savez(path, **payload)
        return os.path.getsize(path)


def _wind_curl_field(pos: np.ndarray, phase: float = 0.7) -> np.ndarray:
    """C-infinity gentle laminar breeze across the rooster plumage."""
    wx = 0.0022 * np.sin(pos[:, 1] * 14.0 + pos[:, 2] * 9.0 + phase)
    wy = 0.0030 * np.cos(pos[:, 2] * 11.0 - phase)
    wz = -0.0014 * np.sin(pos[:, 1] * 12.0 + pos[:, 0] * 15.0)
    return np.stack([wx, wy, wz], axis=-1)


def generate_approach_c_neural_mlp(
    obj,
    verts_w: np.ndarray,
    normals_w: np.ndarray,
    zone_ids: np.ndarray,
    border_w: np.ndarray,
    weights_out_path: str,
    n_train: int = 3600,
    n_plumes: int = 7200,
    epochs: int = 160,
    batch_size: int = 512,
    normal_blend: float = 0.80,
) -> dict:
    """Train SIREN Micro-MLP and synthesize Approach C continuous neural groom."""
    # 1. Build training set from smooth anatomical flow targets
    tr = sample_feathered_surface(obj, verts_w, normals_w, zone_ids, border_w, n_train, seed=303)
    tr_len, _, tr_lay, tr_curv = zone_param_arrays(tr["zone"], tr["border"])
    X_train = encode_features(tr["pos"], tr["normal"], tr["zone"])
    # Targets: [flow_x, flow_y, flow_z, laydown_scaled, curvature_scaled, length_scaled]
    Y_train = np.column_stack([
        tr["flow"],
        tr_lay * 4.0,       # ~0.5..0.7
        tr_curv * 2.0,      # ~0.36..0.60
        tr_len * 20.0,      # ~0.4..0.96
    ]).astype(np.float32)

    mlp = SirenMicroMLP(in_dim=X_train.shape[1], hidden=160, out_dim=6, w0=1.8, seed=7)
    rng = np.random.default_rng(77)
    loss_history = []

    t_train0 = time.perf_counter()
    for ep in range(epochs):
        perm = rng.permutation(n_train)
        lr = 2.8e-3 * (0.5 * (1.0 + np.cos(np.pi * ep / epochs))) + 1e-4
        ep_loss = 0.0
        n_batches = 0
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            ep_loss += mlp.train_step(X_train[idx], Y_train[idx], lr=lr)
            n_batches += 1
        loss_history.append(round(ep_loss / max(n_batches, 1), 6))
    train_sec = time.perf_counter() - t_train0

    os.makedirs(os.path.dirname(weights_out_path), exist_ok=True)
    weight_bytes = mlp.save_weights(weights_out_path)

    # 2. Sample inference roots & measure pure forward-pass inference ms/frame
    inf = sample_feathered_surface(obj, verts_w, normals_w, zone_ids, border_w, n_plumes, seed=404)
    _, inf_wid, _, _ = zone_param_arrays(inf["zone"], inf["border"])
    X_inf = encode_features(inf["pos"], inf["normal"], inf["zone"])

    # Warmup + timed inference (average of 5 passes for accurate ms/frame)
    _ = mlp.infer(X_inf)
    t_inf0 = time.perf_counter()
    for _ in range(5):
        pred = mlp.infer(X_inf)
    infer_ms = ((time.perf_counter() - t_inf0) / 5.0) * 1000.0

    # 3. Decode continuous C-infinity neural field predictions
    t_geo0 = time.perf_counter()
    raw_flow = pred[:, :3].astype(np.float64)
    nrm = inf["normal"]
    # Project predicted flow onto surface tangent plane
    tan_flow = raw_flow - np.sum(raw_flow * nrm, axis=-1, keepdims=True) * nrm
    tan_flow = _normalize(tan_flow)

    laydown = np.clip(pred[:, 3].astype(np.float64) / 4.0, np.deg2rad(4.0), np.deg2rad(14.0))
    curv = np.clip(pred[:, 4].astype(np.float64) / 2.0, 0.12, 0.40)
    length = np.clip(pred[:, 5].astype(np.float64) / 20.0, 0.016, 0.056)

    # Synthesize C-infinity continuous flowing plume centerlines + fluid wind curl
    n_seg = 6
    t = np.linspace(0.0, 1.0, n_seg)[None, :, None]
    along = length[:, None, None] * t
    lift = (
        length[:, None, None]
        * np.sin(laydown[:, None, None])
        * (t * (1.0 - 0.58 * t) - 0.28 * curv[:, None, None] * (t ** 2))
    )
    gravity = np.array([[[0.0, 0.0, -1.0]]]) * (length[:, None, None] * 0.20 * curv[:, None, None] * (t ** 2))
    wind = _wind_curl_field(inf["pos"])[:, None, :] * (t ** 1.8)
    skin_bias = nrm[:, None, :] * (0.0012 * (1.0 - 0.5 * t))

    curves = inf["pos"][:, None, :] + tan_flow[:, None, :] * along + nrm[:, None, :] * lift + gravity + wind + skin_bias
    v_out, f_out, n_out = build_cambered_plumes(
        inf["pos"], nrm, curves, inf_wid * 1.28, normal_blend=normal_blend
    )
    geo_ms = (time.perf_counter() - t_geo0) * 1000.0

    return {
        "name": "Approach C — Neural Flow-Field Micro-MLP",
        "verts": v_out,
        "faces": f_out,
        "normals": n_out,
        "loss_history": loss_history,
        "metrics": {
            "param_count": mlp.param_count,
            "weight_size_kb": round(weight_bytes / 1024.0, 2),
            "train_time_s": round(train_sec, 3),
            "final_mse_loss": loss_history[-1],
            "initial_mse_loss": loss_history[0],
            "inference_ms_per_frame": round(infer_ms, 2),
            "geometry_synth_ms": round(geo_ms, 2),
            "n_plumes": n_plumes,
            "normal_blend": normal_blend,
            "vertex_count": int(len(v_out)),
            "face_count": int(len(f_out)),
        },
    }
