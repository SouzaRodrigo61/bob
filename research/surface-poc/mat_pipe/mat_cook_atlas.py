#!/usr/bin/env python3
"""Mesh-Aware 3D-to-UV 2K Atlas Baker with Organic Height-Blend (MIT, Pure NumPy + stdlib PNG).

Reuses real Metal-cooked PBR textures (albedo, normal, orm with Horizon AO, height) from mat_cook.py v2
and bakes a single seamless 2048x2048 atlas with 16px island dilation, feather-by-feather height_blend
across anatomical zone boundaries, and per-zone anti-plastic optical roughness masks.
"""
from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np


def _read_png_via_bpy(path: Path) -> np.ndarray:
    """Load any PNG (8-bit RGBA or 16-bit Grayscale) as float32 [H, W, 4] in [0, 1], row 0 = top."""
    import bpy

    img = bpy.data.images.load(str(path), check_existing=False)
    w, h = img.size[0], img.size[1]
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    # Blender stores pixels bottom-to-top; flip vertically so row 0 == top (glTF V=0)
    return px.reshape((h, w, 4))[::-1].copy()


def write_png_rgba8(path: Path, arr: np.ndarray) -> None:
    """Write [H, W, 4] uint8 RGBA array (row 0 = top) to PNG via stdlib zlib."""
    h, w, _ = arr.shape
    raw_rows = np.concatenate([np.zeros((h, 1), dtype=np.uint8), arr.reshape((h, w * 4))], axis=1)
    comp = zlib.compress(raw_rows.tobytes(), level=6)

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", comp) + _chunk(b"IEND", b""))


def _apply_linear_gain(srgb_rgba: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """Apply melanin albedo gain in linear light (sRGB -> linear -> * gain -> sRGB)."""
    c = np.clip(srgb_rgba[:, :3], 0.0, 1.0)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    lin_g = np.clip(lin * gain[..., :3], 0.0, 1.0)
    srgb = np.where(lin_g <= 0.0031308, lin_g * 12.92, 1.055 * (np.maximum(lin_g, 1e-8) ** (1.0 / 2.4)) - 0.055)
    out = np.empty_like(srgb_rgba)
    out[:, :3] = np.clip(srgb, 0.0, 1.0)
    out[:, 3] = 1.0
    return out


def _renorm_tangent(nrm_rgba: np.ndarray) -> np.ndarray:
    """Renormalize blended tangent-space normal vectors to unit length."""
    v = nrm_rgba[:, :3] * 2.0 - 1.0
    v[:, 2] = np.maximum(v[:, 2], 0.05)
    inv_l = 1.0 / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
    out = np.empty_like(nrm_rgba)
    out[:, :3] = (v * inv_l) * 0.5 + 0.5
    out[:, 3] = 1.0
    return out


def _sample_tile(tex: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Bilinear periodic sample of [H, W, C] texture at flat (u, v) arrays."""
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
    c00 = tex[y0, x0]
    c10 = tex[y0, x1]
    c01 = tex[y1, x0]
    c11 = tex[y1, x1]
    return (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + (c01 * (1.0 - fx) + c11 * fx) * fy


def _rasterize_gbuffer(
    tri_uv: np.ndarray,
    tri_pos: np.ndarray,
    tri_part: np.ndarray,
    res: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize UV triangles into [res, res, 3] pos_buf, [res, res] part_buf, and [res, res] mask."""
    pos_buf = np.zeros((res, res, 3), dtype=np.float32)
    part_buf = np.full((res, res), -1, dtype=np.int16)
    mask = np.zeros((res, res), dtype=bool)

    # Convert Blender UV (v=0 bottom) -> image pixel space (row=0 top -> glTF V=0)
    uv_px = np.empty_like(tri_uv)
    uv_px[:, :, 0] = tri_uv[:, :, 0] * res
    uv_px[:, :, 1] = (1.0 - tri_uv[:, :, 1]) * res

    n_tri = tri_uv.shape[0]
    for t in range(n_tri):
        x0, y0 = uv_px[t, 0, 0], uv_px[t, 0, 1]
        x1, y1 = uv_px[t, 1, 0], uv_px[t, 1, 1]
        x2, y2 = uv_px[t, 2, 0], uv_px[t, 2, 1]
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area) < 1e-5:
            continue
        inv_a = 1.0 / area
        bx0 = max(0, int(math.floor(min(x0, x1, x2))))
        bx1 = min(res - 1, int(math.ceil(max(x0, x1, x2))))
        by0 = max(0, int(math.floor(min(y0, y1, y2))))
        by1 = min(res - 1, int(math.ceil(max(y0, y1, y2))))
        if bx0 > bx1 or by0 > by1:
            continue

        xs = np.arange(bx0, bx1 + 1, dtype=np.float32) + 0.5
        ys = np.arange(by0, by1 + 1, dtype=np.float32) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        w0 = ((x1 - gx) * (y2 - gy) - (x2 - gx) * (y1 - gy)) * inv_a
        w1 = ((x2 - gx) * (y0 - gy) - (x0 - gx) * (y2 - gy)) * inv_a
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
        if not np.any(inside):
            continue
        sub_mask = mask[by0 : by1 + 1, bx0 : bx1 + 1]
        write = inside & (~sub_mask)
        if not np.any(write):
            continue
        iy, ix = np.nonzero(write)
        wa, wb, wc = w0[iy, ix, None], w1[iy, ix, None], w2[iy, ix, None]
        p = tri_pos[t]
        pos_buf[by0 + iy, bx0 + ix] = wa * p[0] + wb * p[1] + wc * p[2]
        part_buf[by0 + iy, bx0 + ix] = tri_part[t]
        mask[by0 + iy, bx0 + ix] = True
    return pos_buf, part_buf, mask


def _dilate_islands(img: np.ndarray, mask: np.ndarray, iters: int = 16) -> np.ndarray:
    """Non-wrapping 16px UV island gutter dilation (slice shifts, ZERO toroidal edge bleed!)."""
    out = img.copy()
    valid = mask.copy()
    for _ in range(iters):
        acc = np.zeros_like(out)
        cnt = np.zeros(valid.shape, dtype=np.float32)
        # 4-neighbor non-wrapping slice shifts (never wraps 0 <-> W-1 or 0 <-> H-1)
        for src_r, dst_r, src_c, dst_c in (
            (slice(0, -1), slice(1, None), slice(None), slice(None)),
            (slice(1, None), slice(0, -1), slice(None), slice(None)),
            (slice(None), slice(None), slice(0, -1), slice(1, None)),
            (slice(None), slice(None), slice(1, None), slice(0, -1)),
        ):
            sv = valid[src_r, src_c]
            acc[dst_r, dst_c] += out[src_r, src_c] * sv[:, :, None]
            cnt[dst_r, dst_c] += sv.astype(np.float32)
        fill = (~valid) & (cnt > 0.0)
        if not np.any(fill):
            break
        out[fill] = acc[fill] / cnt[fill, None]
        valid[fill] = True
    return out


def _scale_normal(nrm_rgba: np.ndarray, strength: float) -> np.ndarray:
    """Attenuate tangent-space normal map XY around 0.5 without washing Z."""
    out = nrm_rgba.copy()
    nx = (out[:, 0] - 0.5) * 2.0 * strength
    ny = (out[:, 1] - 0.5) * 2.0 * strength
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.04, 1.0))
    out[:, 0] = nx * 0.5 + 0.5
    out[:, 1] = ny * 0.5 + 0.5
    out[:, 2] = nz * 0.5 + 0.5
    out[:, 3] = 1.0
    return out


def _remap_roughness(orm_rgba: np.ndarray, r_lo: float, r_hi: float) -> np.ndarray:
    """Remap ORM green channel (roughness) into physically calibrated matte/velvet range."""
    out = orm_rgba.copy()
    r = np.clip(out[:, 1], 0.0, 1.0)
    out[:, 1] = r_lo + r * (r_hi - r_lo)
    out[:, 2] = 0.0  # 100% dielectric organic tissue
    out[:, 3] = 1.0
    return out


def bake_avian_atlas(
    tri_uv: np.ndarray,
    tri_pos: np.ndarray,
    tri_part: np.ndarray,
    cooked: dict[str, dict[str, Any]],
    variant: str,
    out_dir: Path,
    res: int = 2048,
) -> dict[str, Path]:
    """Bake a seamless 2048x2048 PBR Atlas (albedo, normal, orm) from 3D mesh positions + mat_cook v2 maps."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pos_buf, part_buf, mask = _rasterize_gbuffer(tri_uv, tri_pos, tri_part, res)

    # Load cooked 512x512 zone textures (albedo, normal, orm, height) from mat_cook.py v2
    z_names = ("crista_barbela", "bico_corneo", "pescoco_hackles", "corpo_peito", "asa_voo", "pata_podoteca")
    maps: dict[str, dict[str, np.ndarray]] = {}
    for zn in z_names:
        c = cooked[zn]
        h_path = c["albedo"].parent / "height.png"
        maps[zn] = {
            "alb": _read_png_via_bpy(c["albedo"]),
            "nrm": _read_png_via_bpy(c["normal"]),
            "orm": _read_png_via_bpy(c["orm"]),
            "hgt": _read_png_via_bpy(h_path)[:, :, 0:1] if h_path.is_file() else np.full((512, 512, 1), 0.5, dtype=np.float32),
        }

    is_hen = variant == "hen"
    alb_buf = np.zeros((res, res, 4), dtype=np.float32)
    nrm_buf = np.zeros((res, res, 4), dtype=np.float32)
    nrm_buf[:, :, 0] = 0.5
    nrm_buf[:, :, 1] = 0.5
    nrm_buf[:, :, 2] = 1.0
    nrm_buf[:, :, 3] = 1.0
    orm_buf = np.zeros((res, res, 4), dtype=np.float32)
    orm_buf[:, :, 0] = 1.0
    orm_buf[:, :, 1] = 0.80
    orm_buf[:, :, 3] = 1.0

    # Melanin albedo tint multipliers (linear space applied on sRGB-like cooked maps via smooth gain)
    gain_body = np.array([0.28, 0.25, 0.24, 1.0] if not is_hen else [0.90, 0.83, 0.75, 1.0], dtype=np.float32)
    gain_hackle = np.array([0.92, 0.62, 0.34, 1.0] if not is_hen else [0.92, 0.80, 0.68, 1.0], dtype=np.float32)
    gain_wing = np.array([0.52, 0.28, 0.21, 1.0] if not is_hen else [0.86, 0.77, 0.68, 1.0], dtype=np.float32)
    gain_skin = np.array([0.95, 0.74, 0.74, 1.0] if not is_hen else [0.92, 0.78, 0.78, 1.0], dtype=np.float32)
    gain_beak = np.array([0.92, 0.86, 0.76, 1.0], dtype=np.float32)
    gain_leg = np.array([0.94, 0.84, 0.62, 1.0], dtype=np.float32)

    # -------------------------------------------------------------------------
    # Part 0: Continuous AvianBody (SEAMLESS chest + height_blend hackles <-> chest <-> saddle <-> face!)
    # -------------------------------------------------------------------------
    m0 = mask & (part_buf == 0)
    if np.any(m0):
        p = pos_buf[m0]
        px, py, pz = p[:, 0], p[:, 1], p[:, 2]
        neck_cy = -0.118 if is_hen else -0.138
        z_col0 = 0.256 if is_hen else 0.294
        z_h_lo, z_h_hi = (0.238, 0.382) if is_hen else (0.274, 0.448)
        eye_y, eye_z = (-0.136, 0.370) if is_hen else (-0.155, 0.432)
        sad_z = 0.232 if is_hen else 0.270

        # 1. Body plumage UV: conformal arc-length across chest/flanks + diagonal chest->belly->rump (ZERO stretch/seam!)
        u_body = 0.5 + np.arcsin(np.clip(px / 0.095, -0.98, 0.98)) / math.pi
        v_body = (py - 0.85 * pz + 0.38) / 0.34
        b_alb = _apply_linear_gain(_sample_tile(maps["corpo_peito"]["alb"], u_body, v_body), gain_body)
        b_nrm = _scale_normal(_sample_tile(maps["corpo_peito"]["nrm"], u_body, v_body), 0.42)
        b_orm = _remap_roughness(_sample_tile(maps["corpo_peito"]["orm"], u_body, v_body), 0.74, 0.90)
        b_hgt = _sample_tile(maps["corpo_peito"]["hgt"], u_body, v_body)[:, 0]

        # 1b. Thigh / drumstick vertical cylindrical UV along thigh->shin bone (ZERO horizontal stripes!)
        th_z_top = 0.195 if is_hen else 0.232
        th_h = 0.095 if is_hen else 0.114
        in_th_box = (pz < th_z_top + 0.018) & (np.abs(px) > 0.014) & (py > -0.045) & (py < 0.080)
        if np.any(in_th_box):
            cx_th = np.where(px >= 0.0, 0.045 if is_hen else 0.047, -0.045 if is_hen else -0.047)
            zf_th = np.clip((th_z_top - pz) / th_h, 0.0, 1.0)
            cy_th = 0.008 + 0.016 * zf_th
            u_th = 0.5 + np.arctan2(px - cx_th, -(py - cy_th)) / (2.0 * math.pi)
            v_th = np.clip((th_z_top + 0.018 - pz) / 0.19, 0.0, 1.0)
            t_alb = _apply_linear_gain(_sample_tile(maps["corpo_peito"]["alb"], u_th, v_th), gain_body)
            t_nrm = _scale_normal(_sample_tile(maps["corpo_peito"]["nrm"], u_th, v_th), 0.42)
            t_orm = _remap_roughness(_sample_tile(maps["corpo_peito"]["orm"], u_th, v_th), 0.74, 0.90)
            t_hgt = _sample_tile(maps["corpo_peito"]["hgt"], u_th, v_th)[:, 0]
            # Smooth height_blend at hip/flank crease
            m_th_z = np.clip((th_z_top + 0.012 - pz) / 0.036, 0.0, 1.0)
            m_th_x = np.clip((np.abs(px) - 0.018) / 0.018, 0.0, 1.0)
            m_th_y = np.clip((py + 0.040) / 0.025, 0.0, 1.0) * np.clip((0.075 - py) / 0.025, 0.0, 1.0)
            m_th = m_th_z * m_th_x * m_th_y
            w_th = np.clip(m_th + (t_hgt - b_hgt) * 0.35 * (4.0 * m_th * (1.0 - m_th)), 0.0, 1.0)
            b_alb = b_alb * (1.0 - w_th[:, None]) + t_alb * w_th[:, None]
            b_nrm = _renorm_tangent(b_nrm * (1.0 - w_th[:, None]) + t_nrm * w_th[:, None])
            b_orm = b_orm * (1.0 - w_th[:, None]) + t_orm * w_th[:, None]
            b_hgt = b_hgt * (1.0 - w_th) + t_hgt * w_th

        # 2. Neck hackles UV: branch cut ONLY at back of nape; V=0 head -> V=1 shoulder (tips cascade DOWNWARD!)
        u_neck = 0.5 + np.arctan2(px, -(py - neck_cy)) / (2.0 * math.pi)
        v_neck = 1.0 - np.clip((pz - z_h_lo) / (z_h_hi - z_h_lo), 0.0, 1.0)
        h_alb = _apply_linear_gain(_sample_tile(maps["pescoco_hackles"]["alb"], u_neck, v_neck), gain_hackle)
        h_nrm = _scale_normal(_sample_tile(maps["pescoco_hackles"]["nrm"], u_neck, v_neck), 0.54)
        h_orm = _remap_roughness(_sample_tile(maps["pescoco_hackles"]["orm"], u_neck, v_neck), 0.56, 0.76)
        h_hgt = _sample_tile(maps["pescoco_hackles"]["hgt"], u_neck, v_neck)[:, 0]

        # 2b. Crown / feathered face micro-feathers (2.6x smaller than body, radiating backward from beak/eye!)
        beak_y, beak_z = (-0.165, 0.362) if is_hen else (-0.188, 0.425)
        z_head_lo = 0.348 if is_hen else 0.408
        w_crown = np.clip((pz - z_head_lo) / 0.026, 0.0, 1.0)
        if np.any(w_crown > 0.01):
            rad_d = np.hypot(py - beak_y, pz - beak_z)
            u_cr = u_neck * 2.6
            v_cr = rad_d * 22.0
            c_alb = _apply_linear_gain(_sample_tile(maps["pescoco_hackles"]["alb"], u_cr, v_cr), gain_hackle * np.array([0.96, 0.90, 0.86, 1.0], dtype=np.float32))
            c_nrm = _scale_normal(_sample_tile(maps["pescoco_hackles"]["nrm"], u_cr, v_cr), 0.45)
            c_orm = _remap_roughness(_sample_tile(maps["pescoco_hackles"]["orm"], u_cr, v_cr), 0.62, 0.82)
            h_alb = h_alb * (1.0 - w_crown[:, None]) + c_alb * w_crown[:, None]
            h_nrm = _renorm_tangent(h_nrm * (1.0 - w_crown[:, None]) + c_nrm * w_crown[:, None])
            h_orm = h_orm * (1.0 - w_crown[:, None]) + c_orm * w_crown[:, None]

        # Smooth anatomical hackle U-collar draping down over upper chest & sweeping over shoulders
        chest_dip = 0.022 * np.exp(-((px / 0.062) ** 2)) * np.clip((-py - 0.05) / 0.09, 0.0, 1.0)
        z_collar = z_col0 - chest_dip
        # Smooth C1 height-blend: perturbation vanishes cleanly at 0 and 1 (ZERO straight horizontal cutoff line!)
        strand_wave = 0.5 * np.sin(u_neck * 46.0 * math.pi) + 0.35 * np.sin(u_neck * 94.0 * math.pi + 1.3)
        m_neck_raw = np.clip((pz - (z_collar - 0.036)) / 0.068, 0.0, 1.0)
        env = 4.0 * m_neck_raw * (1.0 - m_neck_raw)
        hb_neck = m_neck_raw + ((h_hgt - b_hgt) * 0.46 + strand_wave * 0.08) * env
        w_neck = np.clip((hb_neck - 0.5) / 0.14 + 0.5, 0.0, 1.0)
        w_neck = np.where(m_neck_raw <= 1e-4, 0.0, np.where(m_neck_raw >= 1.0 - 1e-4, 1.0, w_neck))

        alb = b_alb * (1.0 - w_neck[:, None]) + h_alb * w_neck[:, None]
        nrm = _renorm_tangent(b_nrm * (1.0 - w_neck[:, None]) + h_nrm * w_neck[:, None])
        orm = b_orm * (1.0 - w_neck[:, None]) + h_orm * w_neck[:, None]

        # 3. Rear saddle mantle (organic height_blend over lower back & rump, ZERO orange rectangle!)
        if not is_hen:
            u_sad = 0.5 + px / 0.14
            v_sad = np.clip((py - 0.01) / 0.13, 0.0, 1.0)
            s_alb = _apply_linear_gain(_sample_tile(maps["pescoco_hackles"]["alb"], u_sad, v_sad), gain_hackle * np.array([0.85, 0.78, 0.74, 1.0], dtype=np.float32))
            s_nrm = _scale_normal(_sample_tile(maps["pescoco_hackles"]["nrm"], u_sad, v_sad), 0.52)
            s_orm = _remap_roughness(_sample_tile(maps["pescoco_hackles"]["orm"], u_sad, v_sad), 0.58, 0.78)
            s_hgt = _sample_tile(maps["pescoco_hackles"]["hgt"], u_sad, v_sad)[:, 0]
            sad_y = np.clip((py - 0.020) / 0.055, 0.0, 1.0)
            sad_z_m = np.clip((pz - (sad_z - 0.016)) / 0.032, 0.0, 1.0)
            sad_x = np.clip(1.0 - (np.abs(px) / 0.068) ** 2, 0.0, 1.0)
            m_sad = sad_y * sad_z_m * sad_x
            hb_sad = m_sad + (s_hgt - b_hgt) * 0.36
            w_sad = np.clip((hb_sad - 0.48) / 0.16 + 0.5, 0.0, 1.0) * (m_sad > 0.02)
            alb = alb * (1.0 - w_sad[:, None]) + s_alb * w_sad[:, None]
            nrm = _renorm_tangent(nrm * (1.0 - w_sad[:, None]) + s_nrm * w_sad[:, None])
            orm = orm * (1.0 - w_sad[:, None]) + s_orm * w_sad[:, None]

        # 4. Tight soft facial eye-ring ONLY around eye sockets
        eye_d = np.hypot((py - eye_y) / 0.014, (pz - eye_z) / 0.011)
        w_eye = np.clip(1.0 - (eye_d - 0.65) / 0.35, 0.0, 1.0) * (np.abs(px) > 0.012)
        if np.any(w_eye > 0.01):
            u_f = (py + 0.18) * 14.0
            v_f = (pz - 0.34) * 14.0
            f_alb = _apply_linear_gain(_sample_tile(maps["crista_barbela"]["alb"], u_f, v_f), gain_skin)
            f_nrm = _scale_normal(_sample_tile(maps["crista_barbela"]["nrm"], u_f, v_f), 0.65)
            f_orm = _remap_roughness(_sample_tile(maps["crista_barbela"]["orm"], u_f, v_f), 0.46, 0.68)
            alb = alb * (1.0 - w_eye[:, None]) + f_alb * w_eye[:, None]
            nrm = _renorm_tangent(nrm * (1.0 - w_eye[:, None]) + f_nrm * w_eye[:, None])
            orm = orm * (1.0 - w_eye[:, None]) + f_orm * w_eye[:, None]

        alb_buf[m0], nrm_buf[m0], orm_buf[m0] = alb, nrm, orm

    # Part 1: Comb, Wattles, Earlobes, Eyelids (organic_skin_pores)
    m1 = mask & (part_buf == 1)
    if np.any(m1):
        p = pos_buf[m1]
        u, v = (p[:, 1] + 0.22) * 11.0, (p[:, 2] - 0.32) * 11.0
        alb_buf[m1] = _apply_linear_gain(_sample_tile(maps["crista_barbela"]["alb"], u, v), gain_skin)
        nrm_buf[m1] = _scale_normal(_sample_tile(maps["crista_barbela"]["nrm"], u, v), 0.72)
        orm_buf[m1] = _remap_roughness(_sample_tile(maps["crista_barbela"]["orm"], u, v), 0.44, 0.64)

    # Part 2: Beak, Claws, Spurs (avian_beak_horn)
    m2 = mask & (part_buf == 2)
    if np.any(m2):
        p = pos_buf[m2]
        u, v = p[:, 0] * 18.0 + 0.5, (p[:, 1] + 0.22) * 16.0
        alb_buf[m2] = _apply_linear_gain(_sample_tile(maps["bico_corneo"]["alb"], u, v), gain_beak)
        nrm_buf[m2] = _scale_normal(_sample_tile(maps["bico_corneo"]["nrm"], u, v), 0.55)
        orm_buf[m2] = _remap_roughness(_sample_tile(maps["bico_corneo"]["orm"], u, v), 0.34, 0.56)

    # Part 3: Wings & Primaries (coverts mahogany shoulder -> dark petrol-blue bar -> russet primaries!)
    m3 = mask & (part_buf == 3)
    if np.any(m3):
        p = pos_buf[m3]
        z_w0 = 0.185 if is_hen else 0.220
        u, v = np.clip((p[:, 2] - z_w0) / 0.11, 0.0, 1.0), np.clip((p[:, 1] + 0.10) / 0.26, 0.0, 1.0)
        w_alb_raw = _sample_tile(maps["asa_voo"]["alb"], u, v)
        w_hgt = _sample_tile(maps["asa_voo"]["hgt"], u, v)[:, 0]
        if not is_hen:
            g_cov = np.array([0.56, 0.26, 0.16, 1.0], dtype=np.float32)
            g_bar = np.array([0.14, 0.26, 0.34, 1.0], dtype=np.float32)
            g_pri = np.array([0.58, 0.34, 0.18, 1.0], dtype=np.float32)
            bar_m = np.exp(-(((u - 0.34) / 0.15) ** 2)) * np.clip((v - 0.15) / 0.25, 0.0, 1.0) * np.clip((0.88 - v) / 0.22, 0.0, 1.0)
            bar_w = np.clip((bar_m + (w_hgt - 0.5) * 0.28 - 0.42) / 0.22 + 0.5, 0.0, 1.0)
            pri_w = np.clip((0.26 - u + (w_hgt - 0.5) * 0.18) / 0.16, 0.0, 1.0)
            w_gain = g_cov[None, :] * (1.0 - bar_w[:, None]) + g_bar[None, :] * bar_w[:, None]
            w_gain = w_gain * (1.0 - pri_w[:, None]) + g_pri[None, :] * pri_w[:, None]
            alb_buf[m3] = _apply_linear_gain(w_alb_raw, w_gain)
        else:
            pri_w = np.clip((0.26 - u) / 0.20, 0.0, 1.0)
            g_hen_pri = np.array([0.66, 0.54, 0.44, 1.0], dtype=np.float32)
            w_gain = gain_wing[None, :] * (1.0 - pri_w[:, None]) + g_hen_pri[None, :] * pri_w[:, None]
            alb_buf[m3] = _apply_linear_gain(w_alb_raw, w_gain)
        nrm_buf[m3] = _scale_normal(_sample_tile(maps["asa_voo"]["nrm"], u, v), 0.50)
        orm_buf[m3] = _remap_roughness(_sample_tile(maps["asa_voo"]["orm"], u, v), 0.62, 0.82)

    # Part 4: Tarsus (avian_podotheca cylindrical U=0.5 strictly front scutes!)
    m4 = mask & (part_buf == 4)
    if np.any(m4):
        p = pos_buf[m4]
        h_leg = 0.104 if is_hen else 0.122
        cx_s = np.where(p[:, 0] >= 0.0, 0.043 if is_hen else 0.045, -0.043 if is_hen else -0.045)
        zf = np.clip((p[:, 2] - 0.004) / h_leg, 0.0, 1.0)
        cy_loc = -0.004 + (0.026 if not is_hen else 0.023) * zf
        u = 0.5 + np.arctan2(p[:, 0] - cx_s, -(p[:, 1] - cy_loc)) / (2.0 * math.pi)
        v = 1.0 - zf
        alb_buf[m4] = _apply_linear_gain(_sample_tile(maps["pata_podoteca"]["alb"], u, v), gain_leg)
        nrm_buf[m4] = _scale_normal(_sample_tile(maps["pata_podoteca"]["nrm"], u, v), 0.80)
        orm_buf[m4] = _remap_roughness(_sample_tile(maps["pata_podoteca"]["orm"], u, v), 0.48, 0.76)

    # Part 5: Toes (transverse dorsal scutes along toe length!)
    m5 = mask & (part_buf == 5)
    if np.any(m5):
        p = pos_buf[m5]
        cx_s = np.where(p[:, 0] >= 0.0, 0.042 if is_hen else 0.044, -0.042 if is_hen else -0.044)
        dist = np.hypot(p[:, 0] - cx_s, p[:, 1] + 0.003)
        u, v = np.full_like(dist, 0.5) + 0.12 * np.sin(p[:, 0] * 120.0), np.clip(dist / 0.065, 0.0, 1.0)
        alb_buf[m5] = _apply_linear_gain(_sample_tile(maps["pata_podoteca"]["alb"], u, v), gain_leg)
        nrm_buf[m5] = _scale_normal(_sample_tile(maps["pata_podoteca"]["nrm"], u, v), 0.75)
        orm_buf[m5] = _remap_roughness(_sample_tile(maps["pata_podoteca"]["orm"], u, v), 0.50, 0.78)

    # 16px non-wrapping UV island gutter dilation
    alb_buf = _dilate_islands(alb_buf, mask, iters=16)
    nrm_buf = _dilate_islands(nrm_buf, mask, iters=16)
    orm_buf = _dilate_islands(orm_buf, mask, iters=16)

    alb_p = out_dir / f"{variant}_atlas_albedo.png"
    nrm_p = out_dir / f"{variant}_atlas_normal.png"
    orm_p = out_dir / f"{variant}_atlas_orm.png"
    write_png_rgba8(alb_p, np.clip(alb_buf * 255.0 + 0.5, 0, 255).astype(np.uint8))
    write_png_rgba8(nrm_p, np.clip(nrm_buf * 255.0 + 0.5, 0, 255).astype(np.uint8))
    write_png_rgba8(orm_p, np.clip(orm_buf * 255.0 + 0.5, 0, 255).astype(np.uint8))
    return {"albedo": alb_p, "normal": nrm_p, "orm": orm_p}
