#!/usr/bin/env python3
"""Flat float32 dataset builder & C++23 mat_nnet_train runner (MIT / CC0 weights).

Zero Python/PyTorch/NumPy neural training loops: prepares flat binary .bin datasets
from Slang analytic base + CC0 macro reference photo and invokes bare-metal C++23
mat_nnet_train.cpp (clang++ -O3 -std=c++23 -Wall -Wextra, 0 warnings, 0 deps).
"""
from __future__ import annotations

import ctypes, hashlib, importlib.util, json, math, os, random, struct, subprocess, sys, tempfile
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
SURFACE_POC_DIR = SCRIPT_DIR.parent
REPO_ROOT = SURFACE_POC_DIR.parent.parent
MAT_PIPE_DIR = SURFACE_POC_DIR / "mat_pipe"
CPP_TRAINER_SRC = SCRIPT_DIR / "mat_nnet_train.cpp"
TRAINER_CACHE_DIR = Path("/tmp/bob-runs/onda6a-cpp23-nnet")

for p in (str(SCRIPT_DIR), str(MAT_PIPE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import autodiff_fit  # noqa: E402
import mat_pipe  # noqa: E402
import nnet_format as nf  # noqa: E402

DATASET_MAGIC = 0x444E4E42  # "BNND"
TWO_PI = 6.28318530718
ARCHETYPE_MAT_ID: dict[str, tuple[float, float]] = {
    "wood": (0.15, 0.35), "brick": (0.45, 0.15), "granite": (0.60, 0.10),
    "fabric_weave": (0.80, 0.85), "leather_grain": (0.30, 0.45), "metal_weathered": (0.90, 0.05),
}


def compile_cpp23_trainer(out_bin: Path | None = None) -> Path:
    """Compile mat_nnet_train.cpp with clang++ -O3 -std=c++23 -Wall -Wextra (0 warnings)."""
    TRAINER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    bin_path = out_bin or (TRAINER_CACHE_DIR / "mat_nnet_train")
    hash_path = bin_path.with_suffix(".sha256")
    want_h = hashlib.sha256(CPP_TRAINER_SRC.read_bytes()).hexdigest()
    if bin_path.is_file() and hash_path.is_file() and hash_path.read_text(encoding="utf-8").strip() == want_h:
        return bin_path
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = bin_path.with_suffix(f".tmp.{os.getpid()}")
    cmd = ["clang++", "-O3", "-std=c++23", "-Wall", "-Wextra", str(CPP_TRAINER_SRC), "-o", str(tmp)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if r.returncode != 0 or r.stderr.strip():
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"C++23 trainer compile error/warning:\n{r.stderr}\n{r.stdout}")
    tmp.replace(bin_path)
    hash_path.write_text(want_h + "\n", encoding="utf-8")
    return bin_path


def _load_ref_rgb(ref_path: Path, grid_n: int) -> list[tuple[float, float, float]]:
    mod_path = REPO_ROOT / "tools" / "shader_agent" / "analyze_ref.py"
    spec = importlib.util.spec_from_file_location("bob_analyze_ref_nnet", mod_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    w, h, rgb = mod._load_image_rgb_resized(ref_path, grid_n)
    return [((rgb[i] / 255.0) ** 2.2, (rgb[i + 1] / 255.0) ** 2.2, (rgb[i + 2] / 255.0) ** 2.2) for i in range(0, w * h * 3, 3)]


def _sample_analytic_base(
    archetype: str, grid_n: int, seed: int, scale: float, tint_hex: str, rough_bias: float,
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


def write_training_dataset(
    out_bin: Path, archetype: str, ref_path: Path, grid_n: int = 32, seed: int = 77,
    scale: float = 1.0, tint_hex: str = "#ffffff", rough_bias: float = 0.0,
    loop_k: int = 3, siren_w0: float = 6.0,
) -> Path:
    """Serialize flat float32 .bin dataset for mat_nnet_train.cpp."""
    mat_id, sheen_id = ARCHETYPE_MAT_ID.get(archetype, (0.5, 0.25))
    ref_rgb = _load_ref_rgb(ref_path, grid_n)
    base = _sample_analytic_base(archetype, grid_n, seed, scale, tint_hex, rough_bias)
    ref_lum = [0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2] for c in ref_rgb]
    base_lum = [0.2126 * b[0] + 0.7152 * b[1] + 0.0722 * b[2] for b in base]
    dc = [sum(c[k] for c in ref_rgb) / len(ref_rgb) - sum(b[k] for b in base) / len(base) for k in range(3)]
    rx, ry, rng = [], [], random.Random(seed + 17)
    is_brick = archetype == "brick"
    for y in range(grid_n):
        ym, yp = (y - 1) % grid_n, (y + 1) % grid_n
        for x in range(grid_n):
            xm, xp, idx = (x - 1) % grid_n, (x + 1) % grid_n, y * grid_n + x
            u, v = (x + 0.5) / grid_n, (y + 0.5) / grid_n
            px, py = (u * 0.371 + 0.13) % 1.0 - 0.5, (v * 0.293 + 0.41) % 1.0 - 0.5
            ux, uy = u + py * (0.25 - py * py) * 0.32, v - px * (0.25 - px * px) * 0.32
            br, bg, bb, brough, bh, _ = base[idx]
            nb = (ref_rgb[y * grid_n + xm], ref_rgb[y * grid_n + xp], ref_rgb[ym * grid_n + x], ref_rgb[yp * grid_n + x])
            hp = tuple(ref_rgb[idx][c] - 0.25 * sum(p[c] for p in nb) for c in range(3))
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
            rx.extend([
                (ux - math.floor(ux)) * 2.0 - 1.0, (uy - math.floor(uy)) * 2.0 - 1.0,
                math.sin(TWO_PI * 1.0 * ux) * ipe1, math.cos(TWO_PI * 1.0 * uy) * ipe1,
                math.sin(TWO_PI * 2.0 * ux) * ipe1, math.cos(TWO_PI * 2.0 * uy) * ipe1,
                math.sin(TWO_PI * 3.73 * (ux + 0.31 * uy)) * ipe2, math.cos(TWO_PI * 3.73 * (uy - 0.27 * ux)) * ipe2,
                math.sin(TWO_PI * 7.19 * ux) * ipe2, math.cos(TWO_PI * 7.19 * uy) * ipe2,
                math.sin(TWO_PI * 13.73 * (ux + 0.618 * uy)) * ipe3, math.cos(TWO_PI * 17.41 * (uy - 0.382 * ux)) * ipe3,
                bh, min(2.0, mip * 0.25), mat_id, brough,
            ])
            ry.extend([
                _atanh_safe(da[0] * md / 0.28), _atanh_safe(da[1] * md / 0.28), _atanh_safe(da[2] * md / 0.28),
                _atanh_safe(dnx * md / 0.85), _atanh_safe(dny * md / 0.85),
                _atanh_safe(d_rough * md / 0.22), _atanh_safe(d_ao * md / 0.28),
            ])
    n_opt, rng_o = max(256, grid_n * 12), random.Random(seed + 101)
    warm = (1.06, 0.96, 0.84) if archetype in ("wood", "leather_grain") else (1.02, 0.98, 0.94)
    ox, oy = [], []
    for _ in range(n_opt):
        nv, nl, ht, rough = rng_o.uniform(0.04, 1.0), rng_o.uniform(0.05, 1.0), rng_o.uniform(-1.0, 1.0), rng_o.uniform(0.18, 0.96)
        grazing = (1.0 - nv) ** 3
        aniso = (1.0 - ht * ht) * (0.35 + 0.65 * sheen_id) * (1.0 - 0.55 * rough)
        spec = (0.045 * grazing * (0.4 + 0.6 * nl) + 0.032 * aniso * nl) * (0.4 + 0.6 * (1.0 - rough))
        sheen = max(0.0, min(0.14, (0.06 + 0.08 * sheen_id) * grazing * (0.35 + 0.65 * rough)))
        ox.extend([nv, nl, ht, rough, sheen_id, grazing, nv * nl, 1.0 - rough])
        oy.extend([_atanh_safe(max(-0.11, min(0.11, spec * warm[c])) / 0.14) for c in range(3)] + [_atanh_safe((sheen / 0.16) * 2.0 - 1.0)])
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    hdr = struct.pack("<6I2f", DATASET_MAGIC, 1, grid_n, n_opt, loop_k, 0, float(siren_w0), float(mat_id))
    body = struct.pack(f"<{len(rx)}f", *rx) + struct.pack(f"<{len(ry)}f", *ry) + struct.pack(f"<{len(ox)}f", *ox) + struct.pack(f"<{len(oy)}f", *oy)
    out_bin.write_bytes(hdr + body)
    return out_bin


def train_mat_nnet(
    archetype: str, ref_image: Path, out_path: Path, recipe_path: Path | None = None,
    grid_n: int = 32, steps: int = 160, lr: float = 4e-3, seed: int = 77,
    loop_k: int = 3, siren_w0: float = 6.0, default_strength: float = 0.85, default_mip_fade: float = 0.45,
) -> dict[str, Any]:
    """Build flat .bin dataset and run bare-metal C++23 mat_nnet_train to export .nnet."""
    if archetype not in mat_pipe.ARCHETYPES:
        raise ValueError(f"Unknown archetype: {archetype!r}")
    tint_hex, scale, rough_bias = "#ffffff", 1.0, 0.0
    if recipe_path is not None:
        rec = mat_pipe.parse_mat_pipe(recipe_path.read_text(encoding="utf-8"))
        tint_hex, scale, rough_bias, seed = rec.base["tint"], float(rec.base["scale"]), float(rec.base["rough_bias"]), int(rec.base["seed"])
    trainer = compile_cpp23_trainer()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="bob-nnet-ds-") as td:
        ds_bin = write_training_dataset(Path(td) / "ds.bin", archetype, ref_image, grid_n, seed, scale, tint_hex, rough_bias, loop_k, siren_w0)
        cmd = [
            str(trainer), "--dataset", str(ds_bin), "--out", str(out_path),
            "--steps", str(steps), "--lr", f"{lr:.6f}", "--seed", str(seed),
            "--loop-k", str(loop_k), "--strength", f"{default_strength:.4f}", "--mip-fade", f"{default_mip_fade:.4f}",
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if r.returncode != 0:
            raise RuntimeError(f"mat_nnet_train failed:\n{r.stderr}\n{r.stdout}")
        metrics = json.loads(r.stdout.strip())
    nf.load_nnet(out_path)
    metrics.update({"archetype": archetype, "ref_image": str(ref_image), "backend": "cpp23-bare-metal", "license": "CC0-1.0", "grid_n": grid_n})
    return metrics
