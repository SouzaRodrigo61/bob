#!/usr/bin/env python3
"""Step 4: 2K Photorealistic PBR Lookdev Composer (Real 435K Bakes + mat_cook.py Archetypes).

Combines real 3D cage-baked maps from the 435K sculpt (baked_normal_2k, baked_ao_2k,
baked_curvature_2k, baked_geom_2k.npz) with Metal-cooked PBR archetypes from mat_cook.py
(organic_skin_pores, avian_beak_horn, avian_podotheca, avian_hackle_saddle, feather_layered,
avian_flight_tail_feather) to produce seamless 2048x2048 PBR maps with 16px island dilation:
  - albedo_2k.png          (sRGB 1:1 color-matched to heritage_rooster_ref photo)
  - normal_2k.png          (RNM blend of real 435K tangent normal + micro-detail normal)
  - orm_2k.png             (R=real baked AO * micro-AO, G=calibrated roughness, B=metallic)
  - anisotropy_2k.png      (glTF KHR_materials_anisotropy map)
  - optics_mask_2k.png     (R=iridescence, G=clearcoat, B=sss_skin, A=sheen)
  - baked_zone_mask_2k.png (clean anatomical zone visualization)
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import time
import zlib
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
from lookdev_zones import (  # noqa: E402
    compute_archetype_uvs,
    compute_zone_rgb_preview,
    compute_zone_weights,
    smoothstep,
)
from feather_micro_4k import (  # noqa: E402
    eval_contour_plumage,
    eval_lanceolated_feathers,
    eval_podotheca_scutes,
    eval_wing_and_tail_vanes,
)


def _read_png_rgba(path: Path) -> np.ndarray:
    """Read 8-bit PNG as [H, W, 4] float32 in [0, 1] via pure stdlib or Blender/PIL."""
    try:
        from PIL import Image

        im = Image.open(path).convert("RGBA")
        return np.asarray(im, dtype=np.float32) / 255.0
    except ImportError:
        import bpy

        img = bpy.data.images.load(str(path), check_existing=False)
        w, h = img.size[0], img.size[1]
        px = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
        bpy.data.images.remove(img)
        return px.reshape((h, w, 4))[::-1].copy()


def _write_png_rgba8(path: Path, arr: np.ndarray) -> None:
    """Write [H, W, 4] float32 [0,1] (row 0 = top) to 8-bit RGBA PNG via stdlib zlib."""
    u8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
    h, w, _ = u8.shape
    raw_rows = np.concatenate([np.zeros((h, 1), dtype=np.uint8), u8.reshape((h, w * 4))], axis=1)
    comp = zlib.compress(raw_rows.tobytes(), level=6)

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", comp) + _chunk(b"IEND", b""))


def _srgb_to_lin(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _lin_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * (np.maximum(c, 1e-8) ** (1.0 / 2.4)) - 0.055).astype(np.float32)


def _sample_tile(tex: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Periodic bilinear sample of [H, W, C] texture at flat (u, v)."""
    h, w = tex.shape[0], tex.shape[1]
    uf = np.mod(u, 1.0) * w - 0.5
    vf = np.mod(v, 1.0) * h - 0.5
    x0 = np.floor(uf).astype(np.int32)
    y0 = np.floor(vf).astype(np.int32)
    fx = (uf - x0).astype(np.float32)[:, None]
    fy = (vf - y0).astype(np.float32)[:, None]
    x0 = np.mod(x0, w)
    y0 = np.mod(y0, h)
    x1 = (x0 + 1) % w
    y1 = (y0 + 1) % h
    return (
        (tex[y0, x0] * (1.0 - fx) + tex[y0, x1] * fx) * (1.0 - fy)
        + (tex[y1, x0] * (1.0 - fx) + tex[y1, x1] * fx) * fy
    )


def _rnm_blend(base_nrm: np.ndarray, detail_nrm: np.ndarray, strength: np.ndarray) -> np.ndarray:
    """Reoriented Normal Mapping (RNM) preserving 100% of 435K baked relief + micro-detail."""
    t = base_nrm * 2.0 - 1.0
    t[:, 2] = np.maximum(t[:, 2], 0.05) + 1.0
    u = detail_nrm * 2.0 - 1.0
    u[:, 0] *= -strength
    u[:, 1] *= -strength
    u[:, 2] = np.sqrt(np.clip(1.0 - u[:, 0] ** 2 - u[:, 1] ** 2, 0.04, 1.0))
    dot_tu = np.einsum("ij,ij->i", t, u)
    r = t * (dot_tu / np.maximum(t[:, 2], 1e-5))[:, None] - u
    r[:, 2] = np.maximum(r[:, 2], 0.05)
    r /= np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-6)
    return r * 0.5 + 0.5


def _dilate_islands(img: np.ndarray, mask: np.ndarray, iters: int = 16) -> np.ndarray:
    """Non-wrapping 16px UV island gutter dilation (zero toroidal wrap)."""
    out = img.copy()
    valid = mask.copy()
    for _ in range(iters):
        acc = np.zeros_like(out)
        cnt = np.zeros(valid.shape, dtype=np.float32)
        for sr, dr, sc, dc in (
            (slice(0, -1), slice(1, None), slice(None), slice(None)),
            (slice(1, None), slice(0, -1), slice(None), slice(None)),
            (slice(None), slice(None), slice(0, -1), slice(1, None)),
            (slice(None), slice(None), slice(1, None), slice(0, -1)),
        ):
            sv = valid[sr, sc]
            acc[dr, dc] += out[sr, sc] * sv[:, :, None]
            cnt[dr, dc] += sv.astype(np.float32)
        fill = (~valid) & (cnt > 0.0)
        if not np.any(fill):
            break
        out[fill] = acc[fill] / cnt[fill, None]
        valid[fill] = True
    return out


def _col(hex_str: str) -> np.ndarray:
    v = int(hex_str.lstrip("#"), 16)
    srgb = np.array([(v >> 16) & 255, (v >> 8) & 255, v & 255], dtype=np.float32) / 255.0
    return _srgb_to_lin(srgb)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser(description="Compose 2K PBR lookdev from 435K bakes + mat_cook archetypes")
    ap.add_argument("--baked-dir", required=True, help="Directory with baked_*_2k.png & baked_geom_2k.npz")
    ap.add_argument("--cooked-dir", required=True, help="Directory with mat_cook.py cooked fauna archetypes")
    ap.add_argument("--out-dir", required=True, help="Output directory for final 2K PBR lookdev textures")
    args = ap.parse_args(argv)

    t0 = time.time()
    baked_dir = Path(args.baked_dir).resolve()
    cooked_dir = Path(args.cooked_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load real 435K baked maps
    b_nrm = _read_png_rgba(baked_dir / "baked_normal_2k.png")[:, :, :3]
    b_ao = _read_png_rgba(baked_dir / "baked_ao_2k.png")[:, :, 0]
    b_curv = _read_png_rgba(baked_dir / "baked_curvature_2k.png")[:, :, 0]
    geom = np.load(baked_dir / "baked_geom_2k.npz")
    pos_2d = geom["pos"]
    wnrm_2d = geom["wnrm"]
    mask_2d = geom["mask"].astype(bool)
    res = pos_2d.shape[0]

    # Load 6 cooked mat_cook.py archetypes
    arch_map = {
        "skin": "galo_crista_papilas",
        "beak": "galo_bico_espora",
        "leg": "galo_pata_podoteca",
        "hackle": "galo_adulto_hackle",
        "body": "ave_penugem_variantes",
        "tail": "galo_cauda_iridescente",
    }
    archs: dict[str, dict[str, np.ndarray]] = {}
    for k, folder in arch_map.items():
        d = cooked_dir / folder
        archs[k] = {
            "alb": _srgb_to_lin(_read_png_rgba(d / "albedo.png")[:, :, :3]),
            "nrm": _read_png_rgba(d / "normal.png")[:, :, :3],
            "orm": _read_png_rgba(d / "orm.png")[:, :, :3],
        }

    # Evaluate only valid UV island texels (fast vectorized NumPy!)
    pos = pos_2d[mask_2d]
    wnrm = wnrm_2d[mask_2d]
    ao = b_ao[mask_2d]
    curv = b_curv[mask_2d]
    base_nrm = b_nrm[mask_2d]
    n = pos.shape[0]

    w = compute_zone_weights(pos, wnrm, curv)
    uvs = compute_archetype_uvs(pos)

    # Sample micro-textures per zone from real mat_cook.py cooked archetypes
    def _samp(arch_k: str, uv_k: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        u, v = uvs[uv_k]
        a = archs[arch_k]
        return _sample_tile(a["alb"], u, v), _sample_tile(a["nrm"], u, v), _sample_tile(a["orm"], u, v)

    alb_sk, nrm_sk, orm_sk = _samp("skin", "skin")
    alb_bk, nrm_bk, orm_bk = _samp("beak", "beak")
    alb_lg, nrm_lg, orm_lg = _samp("leg", "leg")
    alb_hk, nrm_hk, orm_hk = _samp("hackle", "hackle")
    alb_sd, nrm_sd, orm_sd = _samp("hackle", "saddle")
    alb_bd, nrm_bd, orm_bd = _samp("body", "body")
    alb_wg, nrm_wg, orm_wg = _samp("tail", "wing")
    alb_tl, nrm_tl, orm_tl = _samp("tail", "tail")

    # Micro luminance modulation (preserves real cooked feather/pore/scale pattern without tint drift)
    def _luma(rgb: np.ndarray) -> np.ndarray:
        l = 0.2126 * rgb[:, 0] + 0.7152 * rgb[:, 1] + 0.0722 * rgb[:, 2]
        m = float(np.mean(l)) + 1e-5
        return np.clip(l / m, 0.55, 1.45)[:, None]

    x, z = pos[:, 0], pos[:, 2]
    curv_hi = np.clip((curv - 0.5) * 2.0, -1.0, 1.0)[:, None]  # [-1 concave, +1 convex]

    # Evaluate 4K procedural micro-barbules, rachis & podotheca scutes in 3D anatomical UVs
    hk_l, hk_nx, hk_ny, hk_ao = eval_lanceolated_feathers(*uvs["hackle"])
    sd_l, sd_nx, sd_ny, sd_ao = eval_lanceolated_feathers(*uvs["saddle"])
    bd_l, bd_nx, bd_ny, bd_ao = eval_contour_plumage(*uvs["body"])
    wg_l, wg_nx, wg_ny, wg_ao = eval_wing_and_tail_vanes(*uvs["wing"], freq_u=11.0, freq_v=3.8)
    tl_l, tl_nx, tl_ny, tl_ao = eval_wing_and_tail_vanes(*uvs["tail"], freq_u=14.0, freq_v=2.6)
    lg_l, lg_nx, lg_ny, lg_ao = eval_podotheca_scutes(*uvs["leg"])

    # --- 1:1 Photorealistic Linear Albedo per Zone (4K anti-massinha micro-barbules!) ---
    # Body / Breast / Belly / Thighs: velvety matte charcoal-black + soft overlapping contour feathers
    c_body_base = _col("#0a0a0d") * (0.74 + 0.36 * bd_l[:, None]) * (0.86 + 0.18 * _luma(alb_bd))
    c_body_bronze = _col("#382010") * (0.72 + 0.42 * bd_l[:, None]) * (0.84 + 0.24 * _luma(alb_bd))
    c_body = c_body_base * (1.0 - 0.52 * w["chest_bronze"][:, None]) + c_body_bronze * (0.52 * w["chest_bronze"][:, None])
    c_body *= (0.86 + 0.20 * curv_hi)

    # Neck Hackles: hundreds of crisp lanceolated burnt golden-copper strands with dark mahogany roots
    t_hackle_gold = smoothstep(1.36, 0.96, z)[:, None] * (0.52 + 0.48 * smoothstep(0.46, 0.14, x)[:, None])
    c_hk_deep = _col("#5c1603")
    c_hk_gold = _col("#df7d12")
    c_hackle = (c_hk_deep * (1.0 - t_hackle_gold) + c_hk_gold * t_hackle_gold) * (0.60 + 0.52 * hk_l[:, None])
    c_hackle *= (0.84 + 0.24 * _luma(alb_hk)) * (0.88 + 0.20 * curv_hi)

    # Saddle: fiery burnt copper-mahogany lanceolated strands draping over rear flank
    t_sad_tip = smoothstep(0.96, 0.72, z)[:, None]
    c_saddle = (_col("#581503") * (1.0 - t_sad_tip) + _col("#d6670e") * t_sad_tip) * (0.62 + 0.50 * sd_l[:, None])
    c_saddle *= (0.84 + 0.24 * _luma(alb_sd)) * (0.88 + 0.20 * curv_hi)

    # Wing: crisp overlapping feathers — mahogany bow -> dark petrol-blue bar -> cinnamon primaries
    c_wbow = _col("#461205") * (0.68 + 0.44 * wg_l[:, None]) * (0.84 + 0.24 * _luma(alb_wg)) * (0.88 + 0.20 * curv_hi)
    c_wbar = _col("#091d2e") * (0.68 + 0.46 * wg_l[:, None]) * (0.84 + 0.24 * _luma(alb_wg)) * (0.90 + 0.24 * curv_hi)
    c_wprim = _col("#72310f") * (0.68 + 0.44 * wg_l[:, None]) * (0.84 + 0.24 * _luma(alb_wg)) * (0.88 + 0.20 * curv_hi)

    # Tail Sickles: velvety obsidian-black with crisp 4K diagonal barbules & subtle emerald ridge tint
    c_tail = (_col("#050809") + _col("#0a2621") * np.clip(curv_hi * 0.45 + 0.35 * tl_l[:, None], 0.0, 1.0))
    c_tail *= (0.72 + 0.38 * tl_l[:, None]) * (0.88 + 0.18 * _luma(alb_tl))

    # Comb, Wattles & Facial Mask: deep vascular crimson + crisp 4K organic_skin_pores papillae
    c_skin = (_col("#981016") * (0.74 + 0.36 * _luma(alb_sk))) * (0.86 + 0.26 * curv_hi)
    c_ear = _col("#c4847e") * (0.85 + 0.20 * _luma(alb_sk))
    c_skin = c_skin * (1.0 - 0.58 * w["ear"][:, None]) + c_ear * (0.58 * w["ear"][:, None])

    # Beak: razor-sharp dark horn base -> clean pale ivory tip with longitudinal keratin striae
    t_beak = smoothstep(0.558, 0.625, x)[:, None]
    beak_striae = (0.92 + 0.16 * np.sin(uvs["beak"][0] * 18.0))[:, None]
    c_beak = (_col("#36281c") * (1.0 - t_beak) + _col("#e2d0ac") * t_beak) * beak_striae * (0.88 + 0.18 * _luma(alb_bk))

    # Eye socket under-mesh: dark fleshy eyelid ring (real 3D geometric eyeballs sit inside!)
    c_eye = _col("#461214") * (0.85 + 0.20 * curv_hi)

    # Legs: warm golden-straw podotheca scutes + dusty crevices + dark horn claws & pale horn spurs
    dirt_f = np.clip((1.0 - ao) * 0.58 + (1.0 - lg_ao) * 0.45 + (1.0 - smoothstep(0.0, 0.075, z)) * 0.30, 0.0, 0.72)[:, None]
    c_leg_clean = _col("#c8984a") * (0.72 + 0.40 * lg_l[:, None]) * (0.84 + 0.24 * _luma(alb_lg))
    c_leg = c_leg_clean * (1.0 - dirt_f) + _col("#4e3a25") * dirt_f
    c_horn = _col("#5a4d3c") * (1.0 - 0.55 * smoothstep(0.07, 0.15, z)[:, None]) + _col("#d2c29e") * (0.55 * smoothstep(0.07, 0.15, z)[:, None])
    c_leg = c_leg * (1.0 - w["horn_foot"][:, None]) + c_horn * w["horn_foot"][:, None]

    # Blend all linear albedos by normalized zone weights (guarantees exact sum = 1.0, zero band seams!)
    w_sum = np.maximum(
        w["body"] + w["hackle"] + w["saddle"] + w["wing_bow"] + w["wing_bar"]
        + w["wing_prim"] + w["tail"] + w["skin"] + w["beak"] + w["eye"] + w["legs"],
        1e-6,
    )[:, None]
    alb_lin = (
        w["body"][:, None] * c_body
        + w["hackle"][:, None] * c_hackle
        + w["saddle"][:, None] * c_saddle
        + w["wing_bow"][:, None] * c_wbow
        + w["wing_bar"][:, None] * c_wbar
        + w["wing_prim"][:, None] * c_wprim
        + w["tail"][:, None] * c_tail
        + w["skin"][:, None] * c_skin
        + w["beak"][:, None] * c_beak
        + w["eye"][:, None] * c_eye
        + w["legs"][:, None] * c_leg
    ) / w_sum
    # Apply subtle baked AO darkening in deep crevices so 435K folds pop naturally
    alb_lin = np.clip(alb_lin * (0.58 + 0.42 * ao[:, None]), 0.0, 1.0)

    # --- 4K Micro-Barbule + mat_cook Normal Blend -> RNM onto Real 435K Baked Normal ---
    w_wing_all = w["wing_bow"] + w["wing_bar"] + w["wing_prim"]
    micro_nrm = (
        w["body"][:, None] * nrm_bd
        + w["hackle"][:, None] * nrm_hk
        + w["saddle"][:, None] * nrm_sd
        + w_wing_all[:, None] * nrm_wg
        + w["tail"][:, None] * nrm_tl
        + w["skin"][:, None] * nrm_sk
        + w["beak"][:, None] * nrm_bk
        + w["eye"][:, None] * np.array([[0.5, 0.5, 1.0]], dtype=np.float32)
        + w["legs"][:, None] * nrm_lg
    ) / w_sum
    micro_str = (
        w["body"] * 0.30
        + w["hackle"] * 0.24
        + w["saddle"] * 0.24
        + w_wing_all * 0.28
        + w["tail"] * 0.26
        + w["skin"] * 0.55
        + w["beak"] * 0.22
        + w["eye"] * 0.0
        + w["legs"] * 0.42
    ) / w_sum[:, 0]
    nrm_mid = _rnm_blend(base_nrm, micro_nrm, micro_str)

    # Layer razor-sharp 4K procedural feather barbules, rachis & podotheca scute normal on top!
    p_nx = (
        w["body"] * bd_nx * 0.36
        + w["hackle"] * hk_nx * 0.62
        + w["saddle"] * sd_nx * 0.60
        + w_wing_all * wg_nx * 0.58
        + w["tail"] * tl_nx * 0.64
        + w["legs"] * lg_nx * 0.68
    ) / w_sum[:, 0]
    p_ny = (
        w["body"] * bd_ny * 0.36
        + w["hackle"] * hk_ny * 0.62
        + w["saddle"] * sd_ny * 0.60
        + w_wing_all * wg_ny * 0.58
        + w["tail"] * tl_ny * 0.64
        + w["legs"] * lg_ny * 0.68
    ) / w_sum[:, 0]
    p_nz = np.sqrt(np.clip(1.0 - p_nx * p_nx - p_ny * p_ny, 0.08, 1.0))
    proc_nrm = np.column_stack([p_nx * 0.5 + 0.5, p_ny * 0.5 + 0.5, p_nz * 0.5 + 0.5])
    final_nrm = _rnm_blend(nrm_mid, proc_nrm, np.ones(n, dtype=np.float32))

    # --- Calibrated Anti-Massinha Roughness & AO (ZERO porcelain/varnish!) ---
    micro_ao = (
        w["body"] * orm_bd[:, 0] * bd_ao
        + w["hackle"] * orm_hk[:, 0] * hk_ao
        + w["saddle"] * orm_sd[:, 0] * sd_ao
        + w_wing_all * orm_wg[:, 0] * wg_ao
        + w["tail"] * orm_tl[:, 0] * tl_ao
        + w["skin"] * orm_sk[:, 0]
        + w["beak"] * orm_bk[:, 0]
        + w["eye"] * 1.0
        + w["legs"] * orm_lg[:, 0] * lg_ao
    ) / w_sum[:, 0]
    final_ao = np.clip(ao * (0.65 + 0.35 * micro_ao), 0.05, 1.0)

    def _r_rng(orm: np.ndarray, lo: float, hi: float) -> np.ndarray:
        return lo + np.clip(orm[:, 1], 0.0, 1.0) * (hi - lo)

    rough = (
        w["body"] * _r_rng(orm_bd, 0.78, 0.90)
        + w["hackle"] * _r_rng(orm_hk, 0.58, 0.74)
        + w["saddle"] * _r_rng(orm_sd, 0.58, 0.74)
        + w["wing_bow"] * _r_rng(orm_wg, 0.60, 0.74)
        + w["wing_bar"] * _r_rng(orm_wg, 0.54, 0.68)
        + w["wing_prim"] * _r_rng(orm_wg, 0.62, 0.76)
        + w["tail"] * _r_rng(orm_tl, 0.48, 0.62)
        + w["skin"] * _r_rng(orm_sk, 0.48, 0.62)
        + w["beak"] * _r_rng(orm_bk, 0.36, 0.48)
        + w["eye"] * 0.55
        + w["legs"] * _r_rng(orm_lg, 0.62, 0.78)
    ) / w_sum[:, 0]
    metallic = np.zeros(n, dtype=np.float32)

    # --- Anisotropy & Optical Masks (Clearcoat=0 on ALL feathers & comb; ONLY beak subtle 0.12!) ---
    aniso_str = np.clip(
        w["hackle"] * 0.70 + w["saddle"] * 0.68 + w["tail"] * 0.75 + w_wing_all * 0.55 + w["body"] * 0.25,
        0.0,
        1.0,
    )
    irid_m = np.clip(w["tail"] * 0.85 + w["wing_bar"] * 0.65, 0.0, 1.0)
    coat_m = np.clip(w["beak"] * 0.12, 0.0, 1.0)
    sss_m = np.clip(w["skin"] * 0.80, 0.0, 1.0)
    sheen_m = np.clip(w["body"] * 0.80 + w["hackle"] * 0.85 + w["saddle"] * 0.85 + w_wing_all * 0.75 + w["tail"] * 0.55, 0.0, 1.0)

    # Scatter back into [res, res, 4] buffers + apply 16px non-wrapping island dilation
    def _pack_and_save(rgb_or_rgba: np.ndarray, out_name: str, default_bg: tuple[float, float, float, float]) -> None:
        buf = np.empty((res, res, 4), dtype=np.float32)
        buf[:, :] = default_bg
        if rgb_or_rgba.shape[1] == 3:
            buf[mask_2d, :3] = rgb_or_rgba
            buf[mask_2d, 3] = 1.0
        else:
            buf[mask_2d] = rgb_or_rgba
        dil = _dilate_islands(buf, mask_2d, iters=16)
        if rgb_or_rgba.shape[1] == 3:
            dil[:, :, 3] = 1.0
        _write_png_rgba8(out_dir / out_name, dil)

    _pack_and_save(_lin_to_srgb(alb_lin), "albedo_2k.png", (0.05, 0.05, 0.05, 1.0))
    _pack_and_save(final_nrm, "normal_2k.png", (0.5, 0.5, 1.0, 1.0))
    _pack_and_save(np.column_stack([final_ao, rough, metallic]), "orm_2k.png", (1.0, 0.7, 0.0, 1.0))
    _pack_and_save(
        np.column_stack([np.full(n, 1.0, dtype=np.float32), np.full(n, 0.5, dtype=np.float32), aniso_str]),
        "anisotropy_2k.png",
        (1.0, 0.5, 0.0, 1.0),
    )
    _pack_and_save(np.column_stack([irid_m, coat_m, sss_m, sheen_m]), "optics_mask_2k.png", (0.0, 0.0, 0.0, 0.0))
    zone_rgb = compute_zone_rgb_preview(w)
    _pack_and_save(zone_rgb, "baked_zone_mask_2k.png", (0.0, 0.0, 0.0, 1.0))
    # Also copy baked_zone_mask_2k.png into baked_dir so all 4 baked maps live together
    _pack_and_save(zone_rgb, "../baked/baked_zone_mask_2k.png", (0.0, 0.0, 0.0, 1.0))

    report = {
        "resolution": res,
        "valid_texels": int(n),
        "timing_s": round(time.time() - t0, 2),
        "mean_roughness": round(float(rough.mean()), 4),
        "mean_ao": round(float(final_ao.mean()), 4),
        "outputs": {
            "albedo": str(out_dir / "albedo_2k.png"),
            "normal": str(out_dir / "normal_2k.png"),
            "orm": str(out_dir / "orm_2k.png"),
            "anisotropy": str(out_dir / "anisotropy_2k.png"),
            "optics_mask": str(out_dir / "optics_mask_2k.png"),
            "zone_mask": str(out_dir / "baked_zone_mask_2k.png"),
        },
    }
    print("LOOKDEV_2K_REPORT:", json.dumps(report, indent=2))
    (out_dir / "lookdev_2k_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
