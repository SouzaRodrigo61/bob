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
    info.update({
        "archetype": archetype, "ref_image": str(ref_image), "backend": backend, "license": "CC0-1.0",
        "grid_n": grid_n, "steps": steps, "wall_time_s": round(time.perf_counter() - t0, 3),
        "relief_loss": {"initial": round(l_rel0, 6), "final": round(l_rel1, 6)},
        "optics_loss": {"initial": round(l_opt0, 6), "final": round(l_opt1, 6)},
    })
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train Plumb MatDetail-MLP (.mat.nn <= 64 KB CC0)")
    ap.add_argument("--archetype", required=True); ap.add_argument("--ref", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path); ap.add_argument("--recipe", type=Path, default=None)
    ap.add_argument("--grid", type=int, default=48); ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--lr", type=float, default=4e-3); ap.add_argument("--seed", type=int, default=77)
    ap.add_argument("--strength", type=float, default=0.85); ap.add_argument("--mip-fade", type=float, default=0.45)
    a = ap.parse_args(argv)
    print(json.dumps(train_mat_detail(a.archetype, a.ref, a.out, a.recipe, a.grid, a.steps, a.lr, a.seed, default_strength=a.strength, default_mip_fade=a.mip_fade), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
