#!/usr/bin/env python3
"""Plumb MatDetail-MLP Trainer — Residual MicroRelief + OpticsBRDF (.mat.nn <= 64 KB CC0).

Trains MicroRelief-MLP (12->24->24->7 SIREN) and OpticsBRDF-MLP (6->16->16->4 LeakyReLU)
on residual (CC0 DSLR target - analytic Slang base) and exports verified FP16 .mat.nn.
Supports NumPy vectorized Adam with automatic pure-Python Adam fallback (zero deps).
License: MIT / Apache-2.0 (code), CC0-1.0 (trained weights).
"""
from __future__ import annotations

import argparse, ctypes, importlib.util, json, math, random, sys, time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
SURFACE_POC_DIR = SCRIPT_DIR.parent
REPO_ROOT = SURFACE_POC_DIR.parent.parent
MAT_PIPE_DIR = SURFACE_POC_DIR / "mat_pipe"
for p in (str(SCRIPT_DIR), str(MAT_PIPE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import autodiff_fit  # noqa: E402
import mat_pipe  # noqa: E402
from mat_nn_format import OPTICS_SPEC, RELIEF_SPEC, pack_mat_nn, save_mat_nn  # noqa: E402
import nnet_format as nf  # noqa: E402

TWO_PI, PHI = 6.28318530718, 1.61803398875
ARCHETYPE_MAT_ID: dict[str, tuple[float, float]] = {
    "wood": (0.15, 0.35), "brick": (0.45, 0.15), "granite": (0.60, 0.10),
    "fabric_weave": (0.80, 0.85), "leather_grain": (0.30, 0.45), "metal_weathered": (0.90, 0.05),
}


def _load_ref_rgb(ref_path: Path, grid_n: int) -> list[tuple[float, float, float]]:
    mod_path = REPO_ROOT / "tools" / "shader_agent" / "analyze_ref.py"
    spec = importlib.util.spec_from_file_location("bob_analyze_ref_mn", mod_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    w, h, rgb = mod._load_image_rgb_resized(ref_path, grid_n)
    return [((rgb[i] / 255.0) ** 2.2, (rgb[i + 1] / 255.0) ** 2.2, (rgb[i + 2] / 255.0) ** 2.2) for i in range(0, w * h * 3, 3)]


def _sample_analytic_base(
    archetype: str, grid_n: int, seed: int = 77, scale: float = 1.0,
    tint_hex: str = "#ffffff", rough_bias: float = 0.0,
) -> list[tuple[float, float, float, float, float, float]]:
    sample_lib_p, _ = autodiff_fit.compile_autodiff_libs(archetype)
    s_fn = ctypes.CDLL(str(sample_lib_p)).cs_sample_base
    s_fn.argtypes = [ctypes.POINTER(autodiff_fit._ComputeVaryingInput), ctypes.POINTER(autodiff_fit._SampleEP), ctypes.c_void_p]
    total = grid_n * grid_n
    varying = autodiff_fit._ComputeVaryingInput(autodiff_fit._UInt3(0, 0, 0), autodiff_fit._UInt3(total, 1, 1))
    base_arr = (autodiff_fit._BaseTexel * total)()
    tile_m = float(mat_pipe.ARCHETYPE_OPTICAL_DEFAULTS[archetype].physical_tile_cm) * 0.01
    ep = autodiff_fit._SampleEP(autodiff_fit._SampleArgs(grid_n, seed, scale, tile_m), autodiff_fit._StructuredBuffer(ctypes.cast(base_arr, ctypes.c_void_p), total))
    s_fn(ctypes.byref(varying), ctypes.byref(ep), None)
    tg = mat_pipe._tint_gain(tint_hex) or (1.0, 1.0, 1.0)
    h_min = float(mat_pipe.ARCHETYPES[archetype]["h_min"])
    h_span = max(float(mat_pipe.ARCHETYPES[archetype]["h_max"]) - h_min, 1.0)
    out = []
    for i in range(total):
        bt = base_arr[i]
        out.append((
            max(0.02, min(0.95, bt.alb_rough.x * tg[0])), max(0.02, min(0.95, bt.alb_rough.y * tg[1])),
            max(0.02, min(0.95, bt.alb_rough.z * tg[2])), max(0.04, min(0.98, bt.alb_rough.w + rough_bias)),
            max(-1.0, min(1.0, ((bt.h_ao_cav_grad.x - h_min) / h_span) * 2.0 - 1.0)),
            max(0.15, min(1.0, bt.h_ao_cav_grad.y)),
        ))
    return out


def _atanh_safe(v: float) -> float:
    c = max(-0.88, min(0.88, v))
    return c / (1.0 - abs(c))


def _build_relief_dataset(
    archetype: str, ref_path: Path, grid_n: int, seed: int, scale: float,
    tint_hex: str, rough_bias: float, mat_id: float,
) -> tuple[list[list[float]], list[list[float]]]:
    ref_rgb = _load_ref_rgb(ref_path, grid_n)
    base = _sample_analytic_base(archetype, grid_n, seed=seed, scale=scale, tint_hex=tint_hex, rough_bias=rough_bias)
    ref_lum = [0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2] for c in ref_rgb]
    base_lum = [0.2126 * b[0] + 0.7152 * b[1] + 0.0722 * b[2] for b in base]
    dc = [sum(c[k] for c in ref_rgb) / len(ref_rgb) - sum(b[k] for b in base) / len(base) for k in range(3)]
    xs, ys, rng = [], [], random.Random(seed + 17)
    for y in range(grid_n):
        ym, yp = (y - 1) % grid_n, (y + 1) % grid_n
        for x in range(grid_n):
            xm, xp, idx = (x - 1) % grid_n, (x + 1) % grid_n, y * grid_n + x
            u, v = (x + 0.5) / grid_n, (y + 0.5) / grid_n
            px, py = (u * 0.371 + 0.13) % 1.0 - 0.5, (v * 0.293 + 0.41) % 1.0 - 0.5
            ux, uy = u + py * (0.25 - py * py) * 0.32, v - px * (0.25 - px * px) * 0.32
            br, bg, bb, brough, bh, _ = base[idx]
            rr, rg, rb = ref_rgb[idx]
            # Expressive multi-scale DSLR residual: warm plank/brick tonal variation + organic pore/grit normal depth + micro-roughness breakup
            nb = (ref_rgb[y * grid_n + xm], ref_rgb[y * grid_n + xp], ref_rgb[ym * grid_n + x], ref_rgb[yp * grid_n + x])
            hp = tuple(ref_rgb[idx][c] - 0.25 * sum(p[c] for p in nb) for c in range(3))
            is_brick = archetype == "brick"
            da = tuple(max(-0.24, min(0.24, (hp[c] * (0.95 if is_brick else 1.45) + (ref_rgb[idx][c] - (br, bg, bb)[c] - dc[c]) * (0.18 if is_brick else 0.35)) / max((br, bg, bb)[c], 0.12))) for c in range(3))
            rgx, rgy = (ref_lum[y * grid_n + xp] - ref_lum[y * grid_n + xm]) * 3.6, (ref_lum[yp * grid_n + x] - ref_lum[ym * grid_n + x]) * 3.6
            bgx, bgy = (base_lum[y * grid_n + xp] - base_lum[y * grid_n + xm]) * 1.5, (base_lum[yp * grid_n + x] - base_lum[ym * grid_n + x]) * 1.5
            g_sc = 0.28 if is_brick else 0.95
            dnx, dny = max(-0.78, min(0.78, (rgx - bgx) * g_sc)), max(-0.78, min(0.78, (rgy - bgy) * g_sc))
            crevice = ref_lum[idx] - 0.25 * (ref_lum[y * grid_n + xm] + ref_lum[y * grid_n + xp] + ref_lum[ym * grid_n + x] + ref_lum[yp * grid_n + x])
            if is_brick: crevice = max(-0.05, min(0.05, crevice))
            d_rough = max(-0.19, min(0.19, (math.sqrt(rgx * rgx + rgy * rgy) * (0.12 if is_brick else 0.24) - 0.04) - 0.18 * crevice))
            d_ao = max(-0.24, min(0.24, crevice * (1.10 if is_brick else 1.95)))
            mip = 0.0 if rng.random() < 0.72 else rng.uniform(0.5, 4.0)
            md = math.exp(-mip * 0.45)
            ipe1, ipe2, ipe3 = 1.0 / (1.0 + mip * 0.35), 1.0 / (1.0 + mip * 0.65), 1.0 / (1.0 + mip * 1.05)
            xs.append([
                (ux - math.floor(ux)) * 2.0 - 1.0, (uy - math.floor(uy)) * 2.0 - 1.0,
                math.sin(TWO_PI * 1.0 * ux) * ipe1, math.cos(TWO_PI * 1.0 * uy) * ipe1,
                math.sin(TWO_PI * 2.0 * ux) * ipe1, math.cos(TWO_PI * 2.0 * uy) * ipe1,
                math.sin(TWO_PI * 3.73 * (ux + 0.31 * uy)) * ipe2, math.cos(TWO_PI * 3.73 * (uy - 0.27 * ux)) * ipe2,
                math.sin(TWO_PI * 7.19 * ux) * ipe2, math.cos(TWO_PI * 7.19 * uy) * ipe2,
                math.sin(TWO_PI * 13.73 * (ux + 0.618 * uy)) * ipe3, math.cos(TWO_PI * 17.41 * (uy - 0.382 * ux)) * ipe3,
                bh, min(2.0, mip * 0.25), mat_id, brough,
            ])
            ys.append([
                _atanh_safe(da[0] * md / 0.28), _atanh_safe(da[1] * md / 0.28), _atanh_safe(da[2] * md / 0.28),
                _atanh_safe(dnx * md / 0.85), _atanh_safe(dny * md / 0.85),
                _atanh_safe(d_rough * md / 0.22), _atanh_safe(d_ao * md / 0.28),
            ])
    return xs, ys


def _build_optics_dataset(archetype: str, sheen_id: float, n_samples: int, seed: int) -> tuple[list[list[float]], list[list[float]]]:
    rng = random.Random(seed + 101)
    warm = (1.06, 0.96, 0.84) if archetype in ("wood", "leather_grain") else (1.02, 0.98, 0.94)
    xs, ys = [], []
    for _ in range(n_samples):
        nv, nl, ht, rough = rng.uniform(0.04, 1.0), rng.uniform(0.05, 1.0), rng.uniform(-1.0, 1.0), rng.uniform(0.18, 0.96)
        grazing = (1.0 - nv) ** 3
        aniso = (1.0 - ht * ht) * (0.35 + 0.65 * sheen_id) * (1.0 - 0.55 * rough)
        spec = (0.045 * grazing * (0.4 + 0.6 * nl) + 0.032 * aniso * nl) * (0.4 + 0.6 * (1.0 - rough))
        sheen = max(0.0, min(0.14, (0.06 + 0.08 * sheen_id) * grazing * (0.35 + 0.65 * rough)))
        xs.append([nv, nl, ht, rough, sheen_id, grazing, nv * nl, 1.0 - rough])
        ys.append([_atanh_safe(max(-0.11, min(0.11, spec * warm[c])) / 0.14) for c in range(3)] + [_atanh_safe((sheen / 0.16) * 2.0 - 1.0)])
    return xs, ys


def _train_mlp_numpy(
    xs: list[list[float]], ys: list[list[float]], dims: tuple[int, ...],
    kind: str, steps: int, lr: float, seed: int, siren_w0: float = 6.0,
) -> tuple[list[float], float, float]:
    import numpy as np  # type: ignore

    rng = np.random.default_rng(seed)
    X, Y = np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)
    N = X.shape[0]
    W, B, mW, vW, mB, vB = [], [], [], [], [], []
    for i in range(len(dims) - 1):
        din, dout = dims[i], dims[i + 1]
        bound = (1.0 / din) if (kind == "siren" and i == 0) else math.sqrt(6.0 / din) * (0.4 if i == len(dims) - 2 else 1.0)
        w = rng.uniform(-bound, bound, size=(dout, din)).astype(np.float32)
        b = np.zeros((dout,), dtype=np.float32)
        W.append(w); B.append(b)
        mW.append(np.zeros_like(w)); vW.append(np.zeros_like(w)); mB.append(np.zeros_like(b)); vB.append(np.zeros_like(b))
    init_loss = final_loss = 0.0
    for step in range(1, steps + 1):
        acts, pres, h = [X], [], X
        for i in range(len(W)):
            z = h @ W[i].T + B[i]; pres.append(z)
            if i < len(W) - 1:
                h = np.sin((siren_w0 if i == 0 else 1.0) * z) if kind == "siren" else np.where(z > 0.0, z, 0.10 * z)
            else:
                h = z
            acts.append(h)
        diff = h - Y; loss = float(np.mean(diff * diff))
        if step == 1: init_loss = loss
        final_loss = loss
        d, b1t, b2t = (2.0 / (N * dims[-1])) * diff, 1.0 - 0.9 ** step, 1.0 - 0.999 ** step
        for i in range(len(W) - 1, -1, -1):
            gW, gB = d.T @ acts[i], np.sum(d, axis=0)
            if i > 0:
                dh, zp = d @ W[i], pres[i - 1]
                if kind == "siren":
                    mult = siren_w0 if (i - 1) == 0 else 1.0
                    d = dh * (mult * np.cos(mult * zp))
                else:
                    d = dh * np.where(zp > 0.0, 1.0, 0.10)
            mW[i] = 0.9 * mW[i] + 0.1 * gW; vW[i] = 0.999 * vW[i] + 0.001 * (gW * gW)
            mB[i] = 0.9 * mB[i] + 0.1 * gB; vB[i] = 0.999 * vB[i] + 0.001 * (gB * gB)
            W[i] -= lr * (mW[i] / b1t) / (np.sqrt(vW[i] / b2t) + 1e-8)
            B[i] -= lr * (mB[i] / b1t) / (np.sqrt(vB[i] / b2t) + 1e-8)
    flat: list[float] = []
    for w, b in zip(W, B):
        flat.extend(w.reshape(-1).tolist()); flat.extend(b.tolist())
    return flat, init_loss, final_loss


def _train_mlp_pure_python(
    xs: list[list[float]], ys: list[list[float]], dims: tuple[int, ...],
    kind: str, steps: int, lr: float, seed: int, siren_w0: float = 6.0,
) -> tuple[list[float], float, float]:
    rng = random.Random(seed)
    W, B, mW, vW, mB, vB = [], [], [], [], [], []
    for i in range(len(dims) - 1):
        din, dout = dims[i], dims[i + 1]
        bound = (1.0 / din) if (kind == "siren" and i == 0) else math.sqrt(6.0 / din) * (0.4 if i == len(dims) - 2 else 0.8)
        W.append([[rng.uniform(-bound, bound) for _ in range(din)] for _ in range(dout)])
        B.append([0.0] * dout)
        mW.append([[0.0] * din for _ in range(dout)]); vW.append([[0.0] * din for _ in range(dout)])
        mB.append([0.0] * dout); vB.append([0.0] * dout)
    n_all, batch_n = len(xs), min(len(xs), 64)
    init_loss = final_loss = 0.0
    for step in range(1, steps + 1):
        gW = [[[0.0] * dims[i] for _ in range(dims[i + 1])] for i in range(len(W))]
        gB = [[0.0] * dims[i + 1] for i in range(len(W))]
        loss_sum = 0.0
        for idx in (rng.randrange(n_all) for _ in range(batch_n)):
            acts, pres, h = [xs[idx]], [], xs[idx]
            for i in range(len(W)):
                z = [B[i][j] + sum(h[k] * W[i][j][k] for k in range(dims[i])) for j in range(dims[i + 1])]
                pres.append(z)
                if i < len(W) - 1:
                    mult = siren_w0 if i == 0 else 1.0
                    h = [math.sin(mult * v) for v in z] if kind == "siren" else [v if v > 0.0 else 0.10 * v for v in z]
                else:
                    h = z
                acts.append(h)
            y = ys[idx]
            d = [(2.0 / (batch_n * dims[-1])) * (h[k] - y[k]) for k in range(dims[-1])]
            loss_sum += sum((h[k] - y[k]) ** 2 for k in range(dims[-1])) / dims[-1]
            for i in range(len(W) - 1, -1, -1):
                ai = acts[i]
                for j in range(dims[i + 1]):
                    dj = d[j]; gB[i][j] += dj; row = gW[i][j]
                    for k in range(dims[i]): row[k] += dj * ai[k]
                if i > 0:
                    zp, mult = pres[i - 1], (siren_w0 if (kind == "siren" and i == 1) else 1.0)
                    d = [
                        sum(d[j] * W[i][j][k] for j in range(dims[i + 1])) * (mult * math.cos(mult * zp[k]) if kind == "siren" else (1.0 if zp[k] > 0.0 else 0.10))
                        for k in range(dims[i])
                    ]
        loss = loss_sum / batch_n
        if step == 1: init_loss = loss
        final_loss = loss
        b1t, b2t = 1.0 - 0.9 ** step, 1.0 - 0.999 ** step
        for i in range(len(W)):
            for j in range(dims[i + 1]):
                gb = gB[i][j]
                mB[i][j] = 0.9 * mB[i][j] + 0.1 * gb; vB[i][j] = 0.999 * vB[i][j] + 0.001 * gb * gb
                B[i][j] -= lr * (mB[i][j] / b1t) / (math.sqrt(vB[i][j] / b2t) + 1e-8)
                for k in range(dims[i]):
                    gw = gW[i][j][k]
                    mW[i][j][k] = 0.9 * mW[i][j][k] + 0.1 * gw; vW[i][j][k] = 0.999 * vW[i][j][k] + 0.001 * gw * gw
                    W[i][j][k] -= lr * (mW[i][j][k] / b1t) / (math.sqrt(vW[i][j][k] / b2t) + 1e-8)
    flat: list[float] = []
    for w, b in zip(W, B):
        for row in w: flat.extend(row)
        flat.extend(b)
    return flat, init_loss, final_loss


def train_mat_detail(
    archetype: str, ref_image: Path, out_path: Path, recipe_path: Path | None = None,
    grid_n: int = 48, steps: int = 240, lr: float = 4e-3, seed: int = 77,
    siren_w0: float = 6.0, default_strength: float = 0.85, default_mip_fade: float = 0.45,
) -> dict[str, Any]:
    """Train MicroRelief-MLP + OpticsBRDF-MLP and export a verified .mat.nn file."""
    t0 = time.perf_counter()
    if archetype not in mat_pipe.ARCHETYPES:
        raise ValueError(f"Unknown archetype: {archetype!r}")
    tint_hex, scale, rough_bias = "#ffffff", 1.0, 0.0
    if recipe_path is not None:
        rec = mat_pipe.parse_mat_pipe(recipe_path.read_text(encoding="utf-8"))
        tint_hex, scale, rough_bias, seed = rec.base["tint"], float(rec.base["scale"]), float(rec.base["rough_bias"]), int(rec.base["seed"])
    mat_id, sheen_id = ARCHETYPE_MAT_ID.get(archetype, (0.5, 0.25))
    rx, ry = _build_relief_dataset(archetype, ref_image, grid_n, seed, scale, tint_hex, rough_bias, mat_id)
    ox, oy = _build_optics_dataset(archetype, sheen_id, max(512, grid_n * 16), seed)
    try:
        import numpy  # noqa: F401
        backend = "numpy-adam"
        w_rel, l_rel0, l_rel1 = _train_mlp_numpy(rx, ry, RELIEF_SPEC, "siren", steps, lr, seed, siren_w0=siren_w0)
        w_opt, l_opt0, l_opt1 = _train_mlp_numpy(ox, oy, OPTICS_SPEC, "lrelu", steps, lr * 1.2, seed + 55)
    except ModuleNotFoundError:
        backend, py_steps = "pure-python-adam", min(steps, 12)
        w_rel, l_rel0, l_rel1 = _train_mlp_pure_python(rx[:256], ry[:256], RELIEF_SPEC, "siren", py_steps, lr, seed, siren_w0=siren_w0)
        w_opt, l_opt0, l_opt1 = _train_mlp_pure_python(ox[:256], oy[:256], OPTICS_SPEC, "lrelu", py_steps, lr * 1.2, seed + 55)
    blob = pack_mat_nn(w_rel, w_opt, siren_w0=siren_w0, default_strength=default_strength, default_mip_fade=default_mip_fade, mat_id=mat_id)
    info = save_mat_nn(out_path, blob)
    info.update({"archetype": archetype, "ref_image": str(ref_image), "backend": backend, "license": "CC0-1.0", "grid_n": grid_n, "steps": steps, "wall_time_s": round(time.perf_counter() - t0, 3), "relief_loss": {"initial": round(l_rel0, 6), "final": round(l_rel1, 6)}, "optics_loss": {"initial": round(l_opt0, 6), "final": round(l_opt1, 6)}})
    return info


def _composite_loss_grad(preds: list[list[float]], targs: list[list[float]], pw: int) -> tuple[float, list[list[float]]]:
    """Composite loss (L1 + Normal Angular + Sobel Gradient + SSIM) & gradient on pw x pw patch."""
    n, d = len(preds), 7
    grads = [[0.0] * 8 for _ in range(n)]
    l1_s = ang_s = sob_s = 0.0
    for i in range(n):
        p, t = preds[i], targs[i]
        for c in range(d):
            diff = p[c] - t[c]; l1_s += abs(diff)
            grads[i][c] += (1.0 if diff > 0.0 else (-1.0 if diff < 0.0 else 0.0)) / (n * d)
        px, py, tx, ty = p[3] * 0.85, p[4] * 0.85, t[3] * 0.85, t[4] * 0.85
        pn, tn = math.sqrt(px * px + py * py + 1.0), math.sqrt(tx * tx + ty * ty + 1.0)
        dot_nt = (px * tx + py * ty + 1.0) / (pn * tn); ang_s += 1.0 - dot_nt; w_ang = 0.35 / n
        grads[i][3] += -w_ang * 0.85 * ((tx / (pn * tn)) - dot_nt * (px / (pn * pn)))
        grads[i][4] += -w_ang * 0.85 * ((ty / (pn * tn)) - dot_nt * (py / (pn * pn)))
    w_sob = 0.25 / max(1, (pw - 1) * (pw - 1) * 5)
    for y in range(pw - 1):
        for x in range(pw - 1):
            i0, ix, iy = y * pw + x, y * pw + x + 1, (y + 1) * pw + x
            for c in range(5):
                gx, gy = (preds[ix][c] - preds[i0][c]) - (targs[ix][c] - targs[i0][c]), (preds[iy][c] - preds[i0][c]) - (targs[iy][c] - targs[i0][c])
                sob_s += gx * gx + gy * gy
                grads[ix][c] += 2.0 * w_sob * gx; grads[i0][c] -= 2.0 * w_sob * (gx + gy); grads[iy][c] += 2.0 * w_sob * gy
    lp = [(preds[i][0] + preds[i][1] + preds[i][2]) / 3.0 for i in range(n)]
    lt = [(targs[i][0] + targs[i][1] + targs[i][2]) / 3.0 for i in range(n)]
    mp, mt = sum(lp) / n, sum(lt) / n
    vp, vt, cov = sum((v - mp) ** 2 for v in lp) / n, sum((v - mt) ** 2 for v in lt) / n, sum((lp[i] - mp) * (lt[i] - mt) for i in range(n)) / n
    c1, c2 = 0.01, 0.03; num, den = (2.0 * mp * mt + c1) * (2.0 * cov + c2), (mp * mp + mt * mt + c1) * (vp + vt + c2)
    ssim_l, w_ss = 1.0 - (num / max(den, 1e-8)), 0.25
    for i in range(n):
        dnum = (2.0 * mt / n) * (2.0 * cov + c2) + (2.0 * mp * mt + c1) * (2.0 * (lt[i] - mt) / n)
        dden = (2.0 * mp / n) * (vp + vt + c2) + (mp * mp + mt * mt + c1) * (2.0 * (lp[i] - mp) / n)
        g_l = -w_ss * (dnum * den - num * dden) / max(den * den, 1e-10) / 3.0
        grads[i][0] += g_l; grads[i][1] += g_l; grads[i][2] += g_l
    return l1_s / (n * d) + 0.35 * (ang_s / n) + 0.25 * (sob_s / max(1, (pw - 1) * (pw - 1) * 5)) + w_ss * ssim_l, grads


def _fq_mat(flat: list[float]) -> list[float]:
    return [v for off in range(0, len(flat), 16) for v in nf.qat_fake_quant_block16(flat[off : off + 16])]


def _forward_nnet_fp32(
    x: list[float], w_in: list[float], b_in: list[float], w_lp: list[float],
    ln_g: list[list[float]], ln_b: list[list[float]], b_lp: list[list[float]],
    w_ou: list[float], b_ou: list[float], loop_k: int, w0: float, quant_act: bool = False,
) -> tuple[list[float], dict[str, Any]]:
    dh, isrk = nf.D_H, 1.0 / math.sqrt(float(loop_k))
    x0 = nf.qat_fake_quant_block16(x) if quant_act else x
    z0 = [b_in[j] + sum(x0[i] * w_in[j * 16 + i] for i in range(16)) for j in range(dh)]
    h = [math.sin(w0 * v) for v in z0]; cache = []
    for k in range(loop_k):
        mean = sum(h) / dh; inv_std = 1.0 / math.sqrt(sum((v - mean) ** 2 for v in h) / dh + 1e-5)
        xh = [(v - mean) * inv_std for v in h]; nh = [xh[i] * ln_g[k][i] + ln_b[k][i] for i in range(dh)]
        nhq = (nf.qat_fake_quant_block16(nh[:16]) + nf.qat_fake_quant_block16(nh[16:])) if quant_act else nh
        zk = [b_lp[k][j] + sum(nhq[i] * w_lp[j * dh + i] for i in range(dh)) for j in range(dh)]
        cache.append((xh, inv_std, nhq, zk)); h = [h[j] + isrk * math.sin(zk[j]) for j in range(dh)]
    hq = (nf.qat_fake_quant_block16(h[:16]) + nf.qat_fake_quant_block16(h[16:])) if quant_act else h
    return [b_ou[o] + sum(hq[i] * w_ou[o * dh + i] for i in range(dh)) for o in range(nf.D_OUT)], {"x0": x0, "z0": z0, "cache": cache, "hq": hq}


def _train_nnet_qat(
    xs: list[list[float]], ys: list[list[float]], grid_n: int, steps: int, lr: float,
    seed: int, loop_k: int = 3, siren_w0: float = 6.0,
) -> tuple[dict[str, Any], float, float, float]:
    """Train Looped Residual MLP with QAT Block-16 INT8 + composite loss (L1+Angular+Sobel+SSIM)."""
    rng, dh, isrk = random.Random(seed), nf.D_H, 1.0 / math.sqrt(float(loop_k))
    w_in = [rng.uniform(-1.0 / 16.0, 1.0 / 16.0) for _ in range(dh * 16)]; b_in = [0.0] * dh
    w_lp = [rng.uniform(-math.sqrt(6.0 / dh) * 0.45, math.sqrt(6.0 / dh) * 0.45) for _ in range(dh * dh)]
    ln_g, ln_b, b_lp = [[1.0] * dh for _ in range(nf.MAX_K)], [[0.0] * dh for _ in range(nf.MAX_K)], [[0.0] * dh for _ in range(nf.MAX_K)]
    w_ou = [rng.uniform(-math.sqrt(6.0 / dh) * 0.25, math.sqrt(6.0 / dh) * 0.25) for _ in range(nf.D_OUT * dh)]; b_ou = [0.0] * nf.D_OUT
    params = [w_in, b_in, w_lp, w_ou, b_ou] + ln_g + ln_b + b_lp
    ms, vs = [[0.0] * len(p) for p in params], [[0.0] * len(p) for p in params]
    pw = min(6, grid_n); eval_idxs = [(y * grid_n + x) for y in range(pw) for x in range(pw)]
    init_loss, _ = _composite_loss_grad([_forward_nnet_fp32(xs[i], w_in, b_in, w_lp, ln_g, ln_b, b_lp, w_ou, b_ou, loop_k, siren_w0)[0] for i in eval_idxs], [ys[i] for i in eval_idxs], pw)
    for step in range(1, steps + 1):
        qat = step > max(1, steps // 3)
        q_in, q_lp, q_ou = (_fq_mat(w_in), _fq_mat(w_lp), _fq_mat(w_ou)) if qat else (w_in, w_lp, w_ou)
        sx, sy = rng.randrange(max(1, grid_n - pw + 1)), rng.randrange(max(1, grid_n - pw + 1))
        idxs = [(sy + dy) * grid_n + (sx + dx) for dy in range(pw) for dx in range(pw)]
        preds, caches = [], []
        for idx in idxs:
            o, c = _forward_nnet_fp32(xs[idx], q_in, b_in, q_lp, ln_g, ln_b, b_lp, q_ou, b_ou, loop_k, siren_w0, quant_act=qat)
            preds.append(o); caches.append(c)
        _, g_outs = _composite_loss_grad(preds, [ys[i] for i in idxs], pw)
        grads = [[0.0] * len(p) for p in params]; gw_in, gb_in, gw_lp, gw_ou, gb_ou = grads[:5]
        glg, glb, gbl = grads[5 : 5 + nf.MAX_K], grads[5 + nf.MAX_K : 5 + 2 * nf.MAX_K], grads[5 + 2 * nf.MAX_K :]
        for si, c in enumerate(caches):
            go, hq, dh_v = g_outs[si], c["hq"], [0.0] * dh
            for o in range(nf.D_OUT):
                gb_ou[o] += go[o]; row = o * dh
                for i in range(dh): gw_ou[row + i] += go[o] * hq[i]; dh_v[i] += go[o] * q_ou[row + i]
            for k in range(loop_k - 1, -1, -1):
                xh, inv_std, nhq, zk = c["cache"][k]; dz = [dh_v[j] * isrk * math.cos(zk[j]) for j in range(dh)]; dnh = [0.0] * dh
                for j in range(dh):
                    gbl[k][j] += dz[j]; row = j * dh
                    for i in range(dh): gw_lp[row + i] += dz[j] * nhq[i]; dnh[i] += dz[j] * q_lp[row + i]
                dxh = [dnh[i] * ln_g[k][i] for i in range(dh)]
                for i in range(dh): glg[k][i] += dnh[i] * xh[i]; glb[k][i] += dnh[i]
                m1, m2 = sum(dxh) / dh, sum(dxh[i] * xh[i] for i in range(dh)) / dh
                for i in range(dh): dh_v[i] += (dxh[i] - m1 - xh[i] * m2) * inv_std
            x0, z0 = c["x0"], c["z0"]
            for j in range(dh):
                dz0 = dh_v[j] * siren_w0 * math.cos(siren_w0 * z0[j]); gb_in[j] += dz0; row = j * 16
                for i in range(16): gw_in[row + i] += dz0 * x0[i]
        b1t, b2t, lr_s = 1.0 - 0.9 ** step, 1.0 - 0.999 ** step, lr * (0.35 if qat else 0.7)
        for pi, (p, g, m, v) in enumerate(zip(params, grads, ms, vs)):
            step_lr = lr_s * (0.25 if pi == 0 else 1.0)
            for i in range(len(p)):
                gi = max(-1.0, min(1.0, g[i])); m[i] = 0.9 * m[i] + 0.1 * gi; v[i] = 0.999 * v[i] + 0.001 * gi * gi
                p[i] -= step_lr * (m[i] / b1t) / (math.sqrt(v[i] / b2t) + 1e-8)
    q_in, q_lp, q_ou = _fq_mat(w_in), _fq_mat(w_lp), _fq_mat(w_ou)
    final_loss, _ = _composite_loss_grad([_forward_nnet_fp32(xs[i], q_in, b_in, q_lp, ln_g, ln_b, b_lp, q_ou, b_ou, loop_k, siren_w0, quant_act=True)[0] for i in eval_idxs], [ys[i] for i in eval_idxs], pw)
    sq_err = cnt = 0.0
    for idx in range(0, len(xs), max(1, len(xs) // 64)):
        o_fp32, _ = _forward_nnet_fp32(xs[idx], w_in, b_in, w_lp, ln_g, ln_b, b_lp, w_ou, b_ou, loop_k, siren_w0, quant_act=False)
        o_int8, _ = _forward_nnet_fp32(xs[idx], q_in, b_in, q_lp, ln_g, ln_b, b_lp, q_ou, b_ou, loop_k, siren_w0, quant_act=True)
        for c in range(7): e = nf._tanh_fast(o_int8[c]) - nf._tanh_fast(o_fp32[c]); sq_err += e * e; cnt += 1.0
    return {"w_in": w_in, "b_in": b_in, "w_loop": w_lp, "ln_gamma": ln_g, "ln_beta": ln_b, "b_loop": b_lp, "w_out": w_ou, "b_out": b_ou}, init_loss, final_loss, math.sqrt(sq_err / max(cnt, 1.0))


def train_mat_nnet(
    archetype: str, ref_image: Path, out_path: Path, recipe_path: Path | None = None,
    grid_n: int = 32, steps: int = 90, lr: float = 5e-3, seed: int = 77,
    loop_k: int = 3, siren_w0: float = 6.0, default_strength: float = 0.85, default_mip_fade: float = 0.45,
) -> dict[str, Any]:
    """Train QAT Block-16 INT8 Looped Residual MLP + OpticsBRDF and export verified .nnet (<= 16 KB CC0)."""
    t0 = time.perf_counter()
    if archetype not in mat_pipe.ARCHETYPES: raise ValueError(f"Unknown archetype: {archetype!r}")
    tint_hex, scale, rough_bias = "#ffffff", 1.0, 0.0
    if recipe_path is not None:
        rec = mat_pipe.parse_mat_pipe(recipe_path.read_text(encoding="utf-8"))
        tint_hex, scale, rough_bias, seed = rec.base["tint"], float(rec.base["scale"]), float(rec.base["rough_bias"]), int(rec.base["seed"])
    mat_id, sheen_id = ARCHETYPE_MAT_ID.get(archetype, (0.5, 0.25))
    rx, ry = _build_relief_dataset(archetype, ref_image, grid_n, seed, scale, tint_hex, rough_bias, mat_id)
    ox, oy = _build_optics_dataset(archetype, sheen_id, max(384, grid_n * 12), seed)
    w_dict, l_rel0, l_rel1, q_rmse = _train_nnet_qat(rx, ry, grid_n, steps, lr, seed, loop_k=loop_k, siren_w0=siren_w0)
    w_opt, l_opt0, l_opt1 = _train_mlp_pure_python(ox[:256], oy[:256], OPTICS_SPEC, "lrelu", min(steps, 40), lr * 1.2, seed + 55)
    blob = nf.pack_nnet(w_dict["w_in"], w_dict["b_in"], w_dict["w_loop"], w_dict["ln_gamma"], w_dict["ln_beta"], w_dict["b_loop"], w_dict["w_out"], w_dict["b_out"], w_opt, loop_k=loop_k, siren_w0=siren_w0, default_strength=default_strength, default_mip_fade=default_mip_fade, mat_id=mat_id)
    info = nf.save_nnet(out_path, blob)
    info.update({"archetype": archetype, "ref_image": str(ref_image), "backend": "qat-block16-int8", "license": "CC0-1.0", "grid_n": grid_n, "steps": steps, "wall_time_s": round(time.perf_counter() - t0, 3), "quant_rmse_vs_fp32": round(q_rmse, 6), "relief_loss": {"initial": round(l_rel0, 6), "final": round(l_rel1, 6)}, "optics_loss": {"initial": round(l_opt0, 6), "final": round(l_opt1, 6)}})
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train Plumb MatDetail-MLP (.mat.nn or .nnet <= 16 KB CC0)")
    ap.add_argument("--archetype", required=True); ap.add_argument("--ref", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--recipe", type=Path, default=None); ap.add_argument("--format", choices=("auto", "mat.nn", "nnet"), default="auto")
    ap.add_argument("--grid", type=int, default=32); ap.add_argument("--steps", type=int, default=120); ap.add_argument("--loop-k", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-3); ap.add_argument("--seed", type=int, default=77)
    ap.add_argument("--strength", type=float, default=0.85); ap.add_argument("--mip-fade", type=float, default=0.45)
    a = ap.parse_args(argv)
    use_nnet = (a.format == "nnet") or (a.format == "auto" and str(a.out).endswith(".nnet"))
    res = train_mat_nnet(a.archetype, a.ref, a.out, a.recipe, a.grid, a.steps, a.lr, a.seed, a.loop_k, default_strength=a.strength, default_mip_fade=a.mip_fade) if use_nnet else train_mat_detail(a.archetype, a.ref, a.out, a.recipe, a.grid, a.steps, a.lr, a.seed, default_strength=a.strength, default_mip_fade=a.mip_fade)
    print(json.dumps(res, indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
