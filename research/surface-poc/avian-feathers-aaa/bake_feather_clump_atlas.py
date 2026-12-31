#!/usr/bin/env python3
"""2K AAA Avian Feather & Clump Atlas Baker (5 PBR Maps + Preview).

Generates a 2048x2048 6-cell feather & clump atlas with 2x2 analytical SSAA:
  Cell 1 (top-left):     7 silky neck hackles (burnt copper-gold, mahogany root)
  Cell 2 (top-mid):      6 cascading saddle feathers (fluid copper-amber)
  Cell 3 (top-right):    5 wing-bow coverts (rich mahogany-copper, rounded)
  Cell 4 (bottom-left):  4 greater wing-bar coverts (deep iridescent petrol-teal)
  Cell 5 (bottom-mid):   1 primary/secondary flight feather (broad rounded tip)
  Cell 6 (bottom-right): 1 long tail sickle (velvet black + emerald micro-barbs)

Run via: blender --background --python bake_feather_clump_atlas.py -- --out-dir <dir>
"""
from __future__ import annotations

import argparse
import struct
import sys
import zlib
from pathlib import Path
import numpy as np

ATLAS_W, ATLAS_H = 2048, 2048
COL_BOUNDS = [(0, 682), (682, 1365), (1365, 2048)]
ROW_BOUNDS = [(0, 1024), (1024, 2048)]


def write_png(path: Path, arr: np.ndarray) -> None:
    """Write uint8 HxW (gray) or HxWx3 (RGB) or HxWx4 (RGBA) PNG without PIL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = arr.shape[:2]
    ctype = 0 if arr.ndim == 2 else (2 if arr.shape[2] == 3 else 6)
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
    png += chunk(b"IDAT", zlib.compress(raw, level=6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def _hash1(x: np.ndarray, seed: float) -> np.ndarray:
    s = np.sin(x * 127.1 + seed * 311.7) * 43758.5453
    return s - np.floor(s)


def _smoothstep(e0, e1, x: np.ndarray) -> np.ndarray:
    d = e1 - e0
    safe = np.where(np.abs(d) < 1e-6, 1e-6, d)
    t = np.clip((x - e0) / safe, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _vane_half_width(v: np.ndarray, mode: str) -> np.ndarray:
    """Anatomical width envelope w(v) for v in [0, 1] (0=root, 1=tip)."""
    vc = np.clip(v, 0.0, 1.0)
    if mode == "hackle":
        return np.power(np.sin(np.pi * np.power(vc, 0.56)), 0.82) * (1.0 - 0.24 * vc)
    if mode == "saddle":
        return np.power(np.sin(np.pi * np.power(vc, 0.62)), 0.76) * (1.0 - 0.14 * vc)
    if mode == "covert":
        base = np.power(np.sin(np.pi * np.power(vc, 0.72)), 0.50)
        tip = np.sqrt(np.clip(1.0 - np.power(np.maximum(0.0, (vc - 0.66) / 0.34), 2.2), 0.0, 1.0))
        return np.where(vc > 0.66, base * 0.30 + tip * 0.70, base)
    if mode == "flight":
        rise = _smoothstep(0.02, 0.20, vc)
        body = 0.86 + 0.14 * np.sin(np.pi * np.clip((vc - 0.15) / 0.68, 0.0, 1.0))
        tip = np.sqrt(np.clip(1.0 - np.power(np.maximum(0.0, (vc - 0.75) / 0.25), 2.0), 0.0, 1.0))
        return rise * np.where(vc > 0.75, body * tip, body)
    rise = _smoothstep(0.02, 0.16, vc)
    body = 0.88 + 0.12 * np.sin(np.pi * np.clip((vc - 0.12) / 0.74, 0.0, 1.0))
    tip = np.sqrt(np.clip(1.0 - np.power(np.maximum(0.0, (vc - 0.77) / 0.23), 1.9), 0.0, 1.0))
    return rise * np.where(vc > 0.77, body * tip, body)


def render_feather_into_cell(
    buf: dict[str, np.ndarray],
    xg: np.ndarray,
    yg: np.ndarray,
    spec: dict,
    rng: np.random.Generator,
) -> None:
    """Composite one anatomically detailed feather onto high-res cell buffers."""
    rx, ry = spec["root"]
    length = spec["length"]
    ang = np.deg2rad(spec["angle"])
    ca, sa = np.cos(ang), np.sin(ang)

    dx0, dy0 = xg - rx, yg - ry
    lx = (dx0 * ca + dy0 * sa) / length
    v = (-dx0 * sa + dy0 * ca) / length
    in_v = (v >= -0.02) & (v <= 1.05) & (np.abs(lx) <= 0.65)
    if not np.any(in_v):
        return

    curve = spec.get("curve", 0.0)
    scurve = spec.get("scurve", 0.0)
    cx = curve * (v ** 2) + scurve * np.sin(np.pi * np.clip(v, 0.0, 1.0)) * v
    dx = lx - cx

    mode = spec["mode"]
    env = _vane_half_width(v, mode)
    half_w = np.where(dx < 0.0, spec["width_l"], spec["width_r"]) * env + 1e-5
    u = dx / half_w
    au = np.abs(u)

    # Barbs sweeping upward from rachis
    barb_count = spec["barb_count"]
    sweep = spec["sweep"] * (1.0 - 0.38 * np.clip(v, 0.0, 1.0))
    s_barb = v - sweep * np.power(np.clip(au, 0.0, 1.4), 0.85)
    side_seed = np.where(dx < 0.0, spec["seed"] + 1.37, spec["seed"] + 7.91)

    barb_coord = s_barb * barb_count
    barb_id = np.floor(barb_coord)
    barb_frac = barb_coord - barb_id

    b_rand = _hash1(barb_id, side_seed)
    b_rand2 = _hash1(barb_id + 13.0, side_seed + 3.1)
    is_silky = mode in ("hackle", "saddle")

    # Microscopic fibrous edge + silky barb separation on hackles/saddles
    edge_limit = 1.0 - spec["wisp"] * (0.12 + 0.88 * b_rand)
    if is_silky:
        edge_limit -= 0.18 * _smoothstep(0.55, 1.0, v) * b_rand2

    # Natural barb splits (V-notches)
    split_cut = np.zeros_like(v)
    for _ in range(spec.get("splits", 5)):
        sv = rng.uniform(0.18, 0.90)
        sside = rng.choice([-1.0, 1.0])
        swidth = rng.uniform(0.007, 0.020)
        sdepth = rng.uniform(0.25, 0.68 if is_silky else 0.30)
        notch = np.clip(1.0 - np.abs(s_barb - sv) / swidth, 0.0, 1.0)
        pen = _smoothstep(1.0 - sdepth, 1.0, au)
        split_cut = np.maximum(split_cut, np.where(dx * sside > 0.0, notch * pen, 0.0))

    downy = _smoothstep(0.18, 0.03, v)
    silky_fringe = _smoothstep(0.38, 0.95, au) * (0.45 + 0.55 * _smoothstep(0.35, 0.95, v)) if is_silky else _smoothstep(0.68, 1.0, au) * 0.55
    sep = np.clip(0.12 + 0.78 * silky_fringe + 0.45 * downy, 0.0, 0.94)
    barb_ridge = np.sin(np.pi * barb_frac)
    barb_solid = _smoothstep(0.14 * sep, 0.52 * sep + 0.08, barb_ridge)

    edge_soft = 0.065 if is_silky else 0.030
    vane_mask = _smoothstep(edge_limit + edge_soft, edge_limit - edge_soft, au)
    vane_mask *= _smoothstep(0.0, 0.04, v) * _smoothstep(1.02, 0.94, v)
    vane_mask *= 1.0 - 0.95 * _smoothstep(0.14, 0.52, split_cut)
    alpha_vane = vane_mask * (1.0 - sep * (0.82 if is_silky else 0.55) * (1.0 - barb_solid))

    # 3D Rachis (central shaft)
    r_rachis = spec["rachis_w"] * np.power(np.clip(1.0 - 0.85 * v, 0.04, 1.0), 0.78)
    rachis_u = np.abs(dx) / np.maximum(r_rachis, 1e-5)
    rachis_mask = _smoothstep(1.15, 0.82, rachis_u) * _smoothstep(-0.01, 0.03, v) * _smoothstep(0.98, 0.88, v)
    rachis_h = np.sqrt(np.clip(1.0 - np.minimum(rachis_u, 1.0) ** 2, 0.0, 1.0)) * (1.0 - 0.65 * np.clip(v, 0.0, 1.0))

    alpha = np.clip(np.maximum(alpha_vane, rachis_mask), 0.0, 1.0)
    if not np.any(in_v & (alpha > 0.004)):
        return

    # Heightfield: smooth dome + barb ridges + 3D rachis
    dome = 0.30 * np.clip(1.0 - au * au, 0.0, 1.0)
    barb_h = 0.11 * np.power(np.clip(barb_ridge, 0.0, 1.0), 0.75) * (0.65 + 0.35 * b_rand)
    height = spec["z_layer"] + dome + barb_h + 0.56 * rachis_h

    # Multi-stop PBR Albedo + per-barb luminescence + subtle melanin banding
    c_root = np.array(spec["c_root"], dtype=np.float32)
    c_mid = np.array(spec["c_mid"], dtype=np.float32)
    c_tip = np.array(spec["c_tip"], dtype=np.float32)
    c_rachis = np.array(spec["c_rachis"], dtype=np.float32)

    t1 = _smoothstep(0.06, 0.50, v)[..., None]
    t2 = _smoothstep(0.46, 0.92, v)[..., None]
    col = (c_root * (1.0 - t1) + c_mid * t1) * (1.0 - t2) + c_tip * t2

    if "c_sheen" in spec:
        c_sheen = np.array(spec["c_sheen"], dtype=np.float32)
        band = np.exp(-((v - spec.get("sheen_v", 0.58)) / 0.25) ** 2) * (0.30 + 0.70 * _smoothstep(0.15, 0.88, au))
        col = col * (1.0 - band[..., None] * 0.65) + c_sheen * (band[..., None] * 0.65)

    # Subtle transverse melanin growth bars + per-barb shimmer
    melanin = 0.95 + 0.05 * np.sin(v * 42.0 + spec["seed"])
    b_jit = (melanin * (0.85 + 0.30 * b_rand - 0.09 * (1.0 - barb_ridge)))[..., None]
    col = col * b_jit
    rm = rachis_mask[..., None]
    col = np.clip(col * (1.0 - rm) + (c_rachis * (0.72 + 0.35 * rachis_h[..., None])) * rm, 0.0, 1.0)

    # AO & Thickness
    ao_local = np.clip(
        (0.62 + 0.38 * _smoothstep(0.0, 0.30, v)) * (0.80 + 0.20 * barb_ridge), 0.12, 1.0
    )
    thick_local = np.clip(
        0.08 + 0.54 * (1.0 - 0.76 * np.clip(au, 0.0, 1.0)) * (1.0 - 0.35 * np.clip(v, 0.0, 1.0)) + 0.55 * rachis_mask,
        0.03, 1.0,
    )

    # Soft inter-feather overlap shadow onto underlying feathers
    sy = max(1, int(buf["alpha"].shape[0] * 0.010))
    sx = max(1, int(buf["alpha"].shape[1] * 0.008))
    shad = np.roll(np.roll(alpha, sy, axis=0), sx, axis=1)
    shad[:sy, :] = 0.0
    shad[:, :sx] = 0.0
    buf["ao"] *= 1.0 - 0.56 * shad * buf["alpha"]

    # Painter's over-composite
    a, ia, a_prev = alpha, 1.0 - alpha, buf["alpha"]
    a_out = a + a_prev * ia
    safe = np.maximum(a_out, 1e-5)
    buf["albedo"] = (col * a[..., None] + buf["albedo"] * (a_prev * ia)[..., None]) / safe[..., None]
    buf["height"] = np.where(a > 0.25, np.maximum(buf["height"], height), buf["height"] * ia + height * a)
    buf["ao"] = (ao_local * a + buf["ao"] * a_prev * ia) / safe
    buf["thick"] = np.clip(thick_local * a + buf["thick"] * (0.65 * ia), 0.0, 1.0)
    buf["alpha"] = a_out


def build_cell_specs() -> list[list[dict]]:
    """Define the 6 anatomical atlas cells (root at y=0, tip at y=1)."""
    c1 = [dict(root=(rx, ry), length=ln, angle=ang, curve=crv, scurve=sc, width_l=0.092, width_r=0.092,
               mode="hackle", barb_count=175, sweep=0.40, wisp=0.34, splits=11, rachis_w=0.007, z_layer=z,
               seed=10.0 + i * 3.7, c_root=(0.14, 0.030, 0.008), c_mid=(0.54, 0.17, 0.022),
               c_tip=(0.88, 0.45, 0.070), c_sheen=(0.96, 0.62, 0.14), sheen_v=0.74, c_rachis=(0.64, 0.26, 0.045))
          for i, (rx, ry, ang, ln, crv, sc, z) in enumerate([
              (0.24, 0.02, 4.2, 0.78, -0.04, 0.015, 0.10), (0.76, 0.03, -4.0, 0.76, 0.04, -0.015, 0.12),
              (0.35, 0.06, 2.4, 0.85, -0.025, 0.012, 0.22), (0.66, 0.05, -2.5, 0.86, 0.025, -0.012, 0.25),
              (0.45, 0.03, 1.0, 0.93, -0.015, 0.010, 0.36), (0.57, 0.07, -1.2, 0.89, 0.018, -0.010, 0.40),
              (0.50, 0.02, 0.3, 0.96, 0.008, 0.014, 0.52)])]
    c2 = [dict(root=(rx, ry), length=ln, angle=ang, curve=crv, scurve=0.016, width_l=0.108, width_r=0.108,
               mode="saddle", barb_count=170, sweep=0.38, wisp=0.32, splits=10, rachis_w=0.0075, z_layer=z,
               seed=40.0 + i * 4.1, c_root=(0.17, 0.036, 0.010), c_mid=(0.56, 0.155, 0.018),
               c_tip=(0.84, 0.35, 0.042), c_sheen=(0.94, 0.50, 0.085), sheen_v=0.70, c_rachis=(0.60, 0.20, 0.035))
          for i, (rx, ry, ang, ln, crv, z) in enumerate([
              (0.26, 0.02, 3.8, 0.79, -0.06, 0.10), (0.73, 0.04, -3.2, 0.77, -0.03, 0.14),
              (0.38, 0.06, 2.0, 0.87, -0.05, 0.26), (0.62, 0.03, -1.8, 0.90, -0.04, 0.32),
              (0.47, 0.08, 0.6, 0.88, -0.045, 0.44), (0.54, 0.02, -0.5, 0.95, -0.04, 0.54)])]
    c3 = [dict(root=(rx, ry), length=ln, angle=ang, curve=crv, width_l=0.178, width_r=0.178,
               mode="covert", barb_count=145, sweep=0.26, wisp=0.075, splits=3, rachis_w=0.009, z_layer=z,
               seed=70.0 + i * 5.3, c_root=(0.07, 0.014, 0.008), c_mid=(0.30, 0.058, 0.015),
               c_tip=(0.46, 0.118, 0.025), c_sheen=(0.56, 0.165, 0.036), sheen_v=0.64, c_rachis=(0.22, 0.048, 0.014))
          for i, (rx, ry, ang, ln, crv, z) in enumerate([
              (0.30, 0.03, 7.0, 0.72, -0.02, 0.10), (0.70, 0.05, -7.0, 0.71, 0.02, 0.14),
              (0.40, 0.11, 3.5, 0.78, -0.015, 0.28), (0.61, 0.09, -3.5, 0.80, 0.015, 0.34),
              (0.50, 0.14, 0.4, 0.81, 0.008, 0.48)])]
    c4 = [dict(root=(rx, ry), length=ln, angle=ang, curve=crv, width_l=0.195, width_r=0.195,
               mode="covert", barb_count=150, sweep=0.25, wisp=0.065, splits=3, rachis_w=0.010, z_layer=z,
               seed=105.0 + i * 4.9, c_root=(0.012, 0.016, 0.022), c_mid=(0.026, 0.075, 0.120),
               c_tip=(0.018, 0.045, 0.068), c_sheen=(0.048, 0.185, 0.235), sheen_v=0.58, c_rachis=(0.018, 0.022, 0.028))
          for i, (rx, ry, ang, ln, crv, z) in enumerate([
              (0.31, 0.03, 6.0, 0.78, -0.02, 0.10), (0.69, 0.05, -6.0, 0.77, 0.02, 0.16),
              (0.43, 0.10, 2.2, 0.83, -0.012, 0.32), (0.58, 0.08, -2.0, 0.86, 0.012, 0.48)])]
    c5 = [dict(root=(0.50, 0.04), length=0.92, angle=2.0, curve=-0.045, scurve=0.015, width_l=0.165, width_r=0.265,
               mode="flight", barb_count=195, sweep=0.27, wisp=0.050, splits=4, rachis_w=0.013, z_layer=0.30,
               seed=140.0, c_root=(0.13, 0.048, 0.020), c_mid=(0.35, 0.130, 0.038), c_tip=(0.22, 0.078, 0.026),
               c_sheen=(0.46, 0.195, 0.058), sheen_v=0.52, c_rachis=(0.48, 0.34, 0.20))]
    c6 = [dict(root=(0.52, 0.03), length=0.94, angle=3.5, curve=-0.095, scurve=0.012, width_l=0.175, width_r=0.225,
               mode="sickle", barb_count=205, sweep=0.30, wisp=0.085, splits=5, rachis_w=0.012, z_layer=0.30,
               seed=180.0, c_root=(0.012, 0.014, 0.016), c_mid=(0.015, 0.038, 0.036), c_tip=(0.010, 0.020, 0.022),
               c_sheen=(0.028, 0.125, 0.098), sheen_v=0.56, c_rachis=(0.022, 0.026, 0.028))]
    return [c1, c2, c3, c4, c5, c6]


def dilate_rgb(rgb: np.ndarray, alpha: np.ndarray, iters: int = 16) -> np.ndarray:
    """16px RGB dilation outside alpha=0 to eliminate mip/bilinear white fringes."""
    out, valid = rgb.copy(), alpha > 0.04
    for _ in range(iters):
        acc = np.zeros_like(out)
        cnt = np.zeros(valid.shape, dtype=np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                sv = np.roll(np.roll(valid, dy, axis=0), dx, axis=1)
                acc += np.roll(np.roll(out, dy, axis=0), dx, axis=1) * sv[..., None]
                cnt += sv
        fill = (~valid) & (cnt > 0)
        out[fill] = acc[fill] / cnt[fill, None]
        valid = valid | fill
    return out


def height_to_normal(height: np.ndarray, alpha: np.ndarray, strength: float = 10.5) -> np.ndarray:
    """Compute tangent-space normal map from 2K heightfield (OpenGL +Y up)."""
    gx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5 * strength
    gy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5 * strength
    nx, ny, nz = -gx, gy, np.ones_like(height)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    m = np.clip(alpha * 2.5, 0.0, 1.0)
    return np.stack([nx * inv * m * 0.5 + 0.5, ny * inv * m * 0.5 + 0.5, (nz * inv * m + 1.0 - m) * 0.5 + 0.5], axis=-1)


def _draw_label_bar(img: np.ndarray, text: str, x0: int, y0: int, w: int) -> None:
    GLYPHS = (
        "A25755 B65656 C34443 D65556 E74647 F74644 G34553 H55755 I72227 K55655 "
        "L44447 M57555 N65555 O25552 P65644 R65655 S34216 T72222 U55557 V55552 "
        "W55575 X55255 Y55222 075557 126227 261247 361216 634757 (24442 )21112 "
        "+02720 -00700 /11244"
    )
    font = {tok[0]: [int(c) for c in tok[1:]] for tok in GLYPHS.split()}
    img[y0 : y0 + 28, x0 : x0 + w] = (18, 20, 24)
    cx, sc = x0 + 12, 3
    for ch in text.upper():
        for r, bits in enumerate(font.get(ch, [0, 0, 0, 0, 0])):
            for c in range(3):
                if (bits >> (2 - c)) & 1 and cx + c * sc + sc < x0 + w:
                    img[y0 + 6 + r * sc : y0 + 6 + (r + 1) * sc, cx + c * sc : cx + (c + 1) * sc] = (238, 240, 242)
        cx += 4 * sc


def _box_resize(src: np.ndarray, tw: int, th: int) -> np.ndarray:
    """Anti-aliased 4x4 area-averaged resize to avoid moire on high-freq barbs."""
    arr = src if src.ndim == 3 else np.repeat(src[..., None], 3, axis=-1)
    # 4x4 pre-average via 2048 -> 512 first, then bilinear sample to (th, tw)
    h, w, c = arr.shape
    a = arr.reshape(h // 4, 4, w // 4, 4, c).mean(axis=(1, 3))
    ys = np.linspace(0, a.shape[0] - 1.001, th)
    xs = np.linspace(0, a.shape[1] - 1.001, tw)
    y0, x0 = ys.astype(np.int32), xs.astype(np.int32)
    fy, fx = (ys - y0)[:, None, None], (xs - x0)[None, :, None]
    out = (
        a[y0[:, None], x0[None, :]] * (1 - fy) * (1 - fx)
        + a[y0[:, None] + 1, x0[None, :]] * fy * (1 - fx)
        + a[y0[:, None], x0[None, :] + 1] * (1 - fy) * fx
        + a[y0[:, None] + 1, x0[None, :] + 1] * fy * fx
    )
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def make_preview_plate(
    albedo_vis: np.ndarray, normal_u8: np.ndarray, alpha_u8: np.ndarray, thick_u8: np.ndarray, out_path: Path
) -> None:
    """Build 1280x960 4-panel preview (Albedo | Normal | Alpha | Thickness)."""
    plate = np.full((960, 1280, 3), 24, dtype=np.uint8)
    tw, th = 620, 442
    for data, title, x0, y0 in [
        (albedo_vis, "ALBEDO 2K (ALPHA MASKED + 16PX DILATED)", 12, 8),
        (normal_u8, "NORMAL 2K (3D RACHIS + BARB RIDGES)", 648, 8),
        (alpha_u8, "ALPHA 2K (FINE BARB TIPS + SPLITS)", 12, 488),
        (thick_u8, "THICKNESS 2K (SSS BACKLIT MAP)", 648, 488),
    ]:
        _draw_label_bar(plate, title, x0, y0, tw)
        plate[y0 + 28 : y0 + 28 + th, x0 : x0 + tw] = _box_resize(data, tw, th)
    write_png(out_path, plate)


def bake_atlas(out_dir: Path, preview_path: Path | None = None) -> dict[str, Path]:
    """Bake all 5 2048x2048 PBR maps and optional 1280x960 preview plate."""
    albedo = np.zeros((ATLAS_H, ATLAS_W, 3), dtype=np.float32)
    alpha = np.zeros((ATLAS_H, ATLAS_W), dtype=np.float32)
    height = np.zeros((ATLAS_H, ATLAS_W), dtype=np.float32)
    ao = np.ones((ATLAS_H, ATLAS_W), dtype=np.float32)
    thick = np.zeros((ATLAS_H, ATLAS_W), dtype=np.float32)

    ss = 2
    for idx, feathers in enumerate(build_cell_specs()):
        x0, x1 = COL_BOUNDS[idx % 3]
        y0, y1 = ROW_BOUNDS[idx // 3]
        cw, ch = x1 - x0, y1 - y0
        xs = np.linspace(0.0, 1.0, cw * ss, dtype=np.float32)
        ys = np.linspace(1.0, 0.0, ch * ss, dtype=np.float32)
        xg, yg = np.meshgrid(xs, ys)
        buf = {
            "albedo": np.zeros((ch * ss, cw * ss, 3), dtype=np.float32),
            "alpha": np.zeros((ch * ss, cw * ss), dtype=np.float32),
            "height": np.zeros((ch * ss, cw * ss), dtype=np.float32),
            "ao": np.ones((ch * ss, cw * ss), dtype=np.float32),
            "thick": np.zeros((ch * ss, cw * ss), dtype=np.float32),
        }
        rng = np.random.default_rng(1000 + idx * 97)
        for fspec in feathers:
            render_feather_into_cell(buf, xg, yg, fspec, rng)

        def ds(a: np.ndarray) -> np.ndarray:
            return a.reshape(ch, ss, cw, ss, 3).mean(axis=(1, 3)) if a.ndim == 3 else a.reshape(ch, ss, cw, ss).mean(axis=(1, 3))

        albedo[y0:y1, x0:x1], alpha[y0:y1, x0:x1] = ds(buf["albedo"]), ds(buf["alpha"])
        height[y0:y1, x0:x1], ao[y0:y1, x0:x1], thick[y0:y1, x0:x1] = ds(buf["height"]), ds(buf["ao"]), ds(buf["thick"])

    albedo_dil = dilate_rgb(albedo, alpha, iters=16)
    normal = height_to_normal(height, alpha, strength=10.5)
    to_u8 = lambda x: np.clip(x * 255.0 + 0.5, 0, 255).astype(np.uint8)
    albedo_srgb = np.where(
        albedo_dil <= 0.0031308, albedo_dil * 12.92, 1.055 * np.power(np.clip(albedo_dil, 1e-6, 1.0), 1.0 / 2.4) - 0.055
    )
    albedo_u8, normal_u8, alpha_u8, ao_u8, thick_u8 = map(to_u8, (albedo_srgb, normal, alpha, ao, thick))

    paths = {
        "albedo": out_dir / "feather_clump_albedo.png",
        "normal": out_dir / "feather_clump_normal.png",
        "alpha": out_dir / "feather_clump_alpha.png",
        "ao": out_dir / "feather_clump_ao.png",
        "thickness": out_dir / "feather_clump_thickness.png",
    }
    for k, arr in [("albedo", albedo_u8), ("normal", normal_u8), ("alpha", alpha_u8), ("ao", ao_u8), ("thickness", thick_u8)]:
        write_png(paths[k], arr)

    if preview_path is not None:
        bg = np.array([28, 30, 34], dtype=np.float32)
        vis = albedo_u8.astype(np.float32) * alpha[..., None] + bg * (1.0 - alpha[..., None])
        make_preview_plate(to_u8(vis / 255.0), normal_u8, alpha_u8, thick_u8, preview_path)
    return paths


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    p = argparse.ArgumentParser(description="Bake 2K AAA Avian Feather Clump Atlas")
    p.add_argument("--out-dir", required=True, help="Output directory for 5 atlas PNGs")
    p.add_argument("--preview", default="", help="Optional path for 1280x960 preview PNG")
    args = p.parse_args(argv)
    paths = bake_atlas(Path(args.out_dir), Path(args.preview) if args.preview else None)
    print(f"Baked 2K Feather Clump Atlas ({ATLAS_W}x{ATLAS_H}) -> {args.out_dir}")
    for k, v in paths.items():
        print(f"  {k}: {v.name} ({v.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
