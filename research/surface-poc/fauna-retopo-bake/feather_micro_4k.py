#!/usr/bin/env python3
"""High-Frequency 4K Micro-Barbule, Rachis & Podotheca Synthesizer (Pure Vectorized NumPy).

Layers ultra-sharp anatomical micro-relief (feather shafts, diagonal barbules, scalloped feather
tips, overlapping wing vanes, and horizontal avian tarsal scutes) on top of real 435K baked maps
and mat_cook.py archetypes — eliminating the smooth "massinha / clay" look in 4K macro close-ups.
"""
from __future__ import annotations

import math
import numpy as np


def _hash2(ix: np.ndarray, iy: np.ndarray) -> np.ndarray:
    """Fast deterministic [0, 1] hash for 2D integer cell coordinates."""
    n = (ix.astype(np.int64) * 374761393 + iy.astype(np.int64) * 668265263) & 0x7FFFFFFF
    n = (n ^ (n >> 13)) * 1274126177
    return ((n ^ (n >> 16)) & 0xFFFF).astype(np.float32) / 65535.0


def eval_lanceolated_feathers(
    u: np.ndarray, v: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sharp lanceolated neck hackle & saddle feathers with crisp rachis + diagonal barbules.

    Returns: (albedo_luma, nx, ny, ao_mod) all float32 [N].
    """
    # Distinct lanceolated feather columns legible at both full-body AND 4K macro distance
    su = u * 11.5
    sv = v * 3.8
    row = np.floor(sv)
    su_s = su + (np.mod(row, 2.0) * 0.5)
    col = np.floor(su_s)
    fu = su_s - col - 0.5
    fv = sv - row

    h_cell = _hash2(col, row)
    fu_bent = fu + 0.09 * np.sin(fv * math.pi + h_cell * 6.283)

    # Pointed lanceolated envelope: wide at root, tapers to sharp tip at fv=1
    half_w = 0.47 * (1.0 - 0.74 * (fv ** 1.40))
    dist_c = np.abs(fu_bent)
    inside = np.clip((half_w - dist_c) / 0.075, 0.0, 1.0)

    # Crisp central rachis + diagonal ±38 deg barbule micro-grooves
    rachis = np.exp(-((dist_c / 0.050) ** 2)) * (1.0 - 0.25 * fv)
    barb_phase = (fv * 48.0 - dist_c * 28.0 + h_cell * 6.283) * (2.0 * math.pi)
    barbs = 0.5 + 0.5 * np.sin(barb_phase)
    barbs_fine = 0.5 + 0.5 * np.sin(barb_phase * 2.1 + 0.7)

    # Dramatic strand contrast: dark mahogany shadow troughs between feathers, luminous golden rim
    edge_rim = np.exp(-(((dist_c - half_w * 0.78) / 0.10) ** 2)) * inside
    albedo_luma = (
        0.34
        + 0.46 * inside
        + 0.32 * edge_rim
        + 0.20 * rachis
        + 0.16 * (barbs - 0.5) * inside
        + 0.12 * (h_cell - 0.5)
    )
    # Normal derivatives: strong cross-strand curvature + diagonal barbule ridges
    nx = np.clip(-np.sign(fu_bent) * (0.55 * inside + 0.45 * np.cos(barb_phase) * 0.35), -1.0, 1.0)
    ny = np.clip(-0.35 * (barbs_fine - 0.5) * inside - 0.25 * (1.0 - inside), -1.0, 1.0)
    ao_mod = np.clip(0.52 + 0.48 * inside * (0.85 + 0.15 * barbs), 0.35, 1.0)
    return albedo_luma.astype(np.float32), nx.astype(np.float32), ny.astype(np.float32), ao_mod.astype(np.float32)


def eval_contour_plumage(
    u: np.ndarray, v: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Soft overlapping rounded breast/belly/thigh contour feathers with fine radial barbules."""
    su = u * 11.0
    sv = v * 9.5
    row = np.floor(sv)
    su_s = su + (np.mod(row, 2.0) * 0.5)
    col = np.floor(su_s)
    fu = su_s - col - 0.5
    fv = sv - row
    h_cell = _hash2(col, row)

    # Rounded imbricated scallop shape (NOT square!)
    r_tip = np.hypot(fu * 1.15, np.maximum(fv - 0.35, 0.0) * 1.35)
    scallop = np.clip((0.56 - r_tip) / 0.12, 0.0, 1.0)
    edge_band = np.exp(-(((r_tip - 0.48) / 0.08) ** 2))

    # Fine soft radial barbules
    barb_ang = np.arctan2(fu, fv + 0.25)
    barbs = 0.5 + 0.5 * np.sin(barb_ang * 36.0 + fv * 28.0 + h_cell * 6.28)
    albedo_luma = 0.72 + 0.24 * scallop + 0.16 * edge_band + 0.10 * (barbs - 0.5) + 0.08 * (h_cell - 0.5)
    nx = np.clip(-fu * 0.85 * scallop + 0.22 * np.cos(barb_ang * 36.0), -1.0, 1.0)
    ny = np.clip(-(fv - 0.5) * 0.65 * scallop - 0.30 * edge_band, -1.0, 1.0)
    ao_mod = np.clip(0.68 + 0.32 * scallop, 0.50, 1.0)
    return albedo_luma.astype(np.float32), nx.astype(np.float32), ny.astype(np.float32), ao_mod.astype(np.float32)


def eval_wing_and_tail_vanes(
    u: np.ndarray, v: np.ndarray, freq_u: float = 10.0, freq_v: float = 3.2
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Crisp overlapping flight/covert/sickle feather vanes with sharp rachis & angled barbules."""
    su = u * freq_u
    sv = v * freq_v
    row = np.floor(sv)
    su_s = su + np.mod(row, 2.0) * 0.5
    col = np.floor(su_s)
    fu = su_s - col - 0.5
    fv = sv - row
    h_cell = _hash2(col, row)

    dist_c = np.abs(fu)
    vane = np.clip((0.46 - dist_c) / 0.06, 0.0, 1.0)
    rachis = np.exp(-((dist_c / 0.045) ** 2))
    # Sharp diagonal herringbone barbules radiating from central rachis
    barb_p = (fv * 68.0 - dist_c * 34.0 + h_cell * 6.28) * (2.0 * math.pi)
    barbs = 0.5 + 0.5 * np.sin(barb_p)
    barbs_d = np.cos(barb_p)

    albedo_luma = 0.68 + 0.28 * vane + 0.16 * rachis + 0.14 * (barbs - 0.5) * vane + 0.06 * (h_cell - 0.5)
    nx = np.clip(-np.sign(fu) * (0.48 * rachis + 0.38 * barbs_d * vane), -1.0, 1.0)
    ny = np.clip(0.42 * barbs_d * vane - 0.25 * (1.0 - vane), -1.0, 1.0)
    ao_mod = np.clip(0.58 + 0.42 * vane * (0.88 + 0.12 * barbs), 0.40, 1.0)
    return albedo_luma.astype(np.float32), nx.astype(np.float32), ny.astype(np.float32), ao_mod.astype(np.float32)


def eval_podotheca_scutes(
    u: np.ndarray, v: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Organic horizontal overlapping avian tarsal scutes (rounded shield scales, not bricks)."""
    # Gentle organic warp so scale rows follow natural leg curvature
    su = u * 3.6 + 0.14 * np.sin(v * 9.5)
    sv = v * 6.0 + 0.12 * np.sin(u * 14.0)
    row = np.floor(sv)
    su_s = su + np.mod(row, 2.0) * 0.5
    col = np.floor(su_s)
    fu = su_s - col - 0.5
    fv = sv - row
    h_cell = _hash2(col, row)

    # Rounded shield-shaped scute (elliptical bevel, NOT rectangular brick!)
    r_scute = np.sqrt((fu / 0.48) ** 2 + ((fv - 0.5) / 0.48) ** 2)
    plate = np.clip((1.05 - r_scute) / 0.18, 0.0, 1.0)
    lip = np.exp(-(((fv - 0.14) / 0.10) ** 2)) * np.clip((0.46 - np.abs(fu)) / 0.10, 0.0, 1.0)

    albedo_luma = 0.64 + 0.34 * plate + 0.14 * lip + 0.10 * (h_cell - 0.5)
    nx = np.clip(-fu * 0.72 * plate, -1.0, 1.0)
    ny = np.clip((0.5 - fv) * 0.60 * plate - 0.72 * lip, -1.0, 1.0)
    ao_mod = np.clip(0.48 + 0.52 * plate, 0.35, 1.0)
    return albedo_luma.astype(np.float32), nx.astype(np.float32), ny.astype(np.float32), ao_mod.astype(np.float32)
