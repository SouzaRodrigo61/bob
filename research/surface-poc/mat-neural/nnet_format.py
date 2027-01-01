#!/usr/bin/env python3
"""Plumb .nnet Binary Format — Block-16 INT8 Quantizer, QAT Helper & CPU Evaluator (MIT / CC0).

Little-endian 2,848 B (2.78 KB << 16 KB CC0, -71.9% weight size vs FP32):
  Header (64 B = 16 u32/f32): magic("NNET"), ver(1), flags(3), crc32, d_in(16), d_h(32),
    d_out(8), loop_k(2..3), num_blocks(112), optics_off(684), aux_off(520), total_words(712),
    siren_w0, default_strength, default_mip_fade, mat_id.
  Payload (2,784 B):
    [16..463]  112 Block-16 INT8 weights (1,792 B)
    [464..519] 112 Block-16 FP16 scales (224 B -> 18 B / 16 weights = -71.875% vs FP32)
    [520..683] Aux FP16 (b_in[32], 3x(ln_gamma, ln_beta, b_loop), b_out[8] = 328 FP16)
    [684..711] OpticsBRDF-MLP FP16 (8->4->4 LeakyReLU, 56 FP16 = 112 B)
"""
from __future__ import annotations

import math, struct, zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

NNET_MAGIC, NNET_MAGIC_U32, NNET_VERSION = b"NNET", 0x54454E4E, 1
NNET_FLAG_BLOCK16_INT8, NNET_FLAG_LOOPED_PRE_LN = 1, 2
NNET_FLAGS_DEFAULT = NNET_FLAG_BLOCK16_INT8 | NNET_FLAG_LOOPED_PRE_LN
NNET_HEADER_BYTES, NNET_MAX_BUNDLE_BYTES = 64, 16384

D_IN, D_H, D_OUT, MAX_K, BLOCK_SIZE = 16, 32, 8, 3, 16
BLOCKS_IN, BLOCKS_LOOP, BLOCKS_OUT = (D_H * D_IN) // 16, (D_H * D_H) // 16, (D_OUT * D_H) // 16
NUM_BLOCKS = BLOCKS_IN + BLOCKS_LOOP + BLOCKS_OUT  # 112
TOTAL_WEIGHTS = NUM_BLOCKS * BLOCK_SIZE            # 1,792
AUX_FP16_COUNT = D_H + MAX_K * (3 * D_H) + D_OUT   # 328
OPTICS_PARAMS = 56
W_WORDS, SCALE_WORDS, AUX_WORDS, OPTICS_WORDS = NUM_BLOCKS * 4, NUM_BLOCKS // 2, AUX_FP16_COUNT // 2, OPTICS_PARAMS // 2
SCALE_WORD_OFF = 16 + W_WORDS                      # 464
AUX_WORD_OFF = SCALE_WORD_OFF + SCALE_WORDS        # 520
OPTICS_WORD_OFF = AUX_WORD_OFF + AUX_WORDS         # 684
TOTAL_WORDS = OPTICS_WORD_OFF + OPTICS_WORDS       # 712
BUNDLE_BYTES = TOTAL_WORDS * 4                     # 2,848 B


@dataclass
class NnetBundle:
    version: int; flags: int; crc32: int; loop_k: int
    siren_w0: float; default_strength: float; default_mip_fade: float; mat_id: float
    q_blocks: list[list[int]]; scales: list[float]
    b_in: list[float]; ln_gamma: list[list[float]]; ln_beta: list[list[float]]
    b_loop: list[list[float]]; b_out: list[float]; optics_weights: list[float]

    @property
    def total_params(self) -> int:
        return TOTAL_WEIGHTS + AUX_FP16_COUNT + OPTICS_PARAMS


def _f16_round(v: float) -> float:
    if not math.isfinite(v):
        return 0.0
    return struct.unpack("<e", struct.pack("<e", max(-65000.0, min(65000.0, float(v)))))[0]


def quantize_block16_int8(values: list[float]) -> tuple[list[int], float]:
    """Quantize 16 floats to symmetric INT8 [-127, 127] with 1 FP16 scale."""
    if len(values) != BLOCK_SIZE:
        raise ValueError(f"Expected {BLOCK_SIZE} values, got {len(values)}")
    clean = [0.0 if not math.isfinite(v) else float(v) for v in values]
    amax = max(max(abs(v) for v in clean), 1e-6)
    scale = _f16_round(amax / 127.0)
    if scale <= 0.0:
        scale = _f16_round(1e-5)
    inv_s = 1.0 / scale
    return [max(-127, min(127, int(round(v * inv_s)))) for v in clean], scale


def qat_fake_quant_block16(values: list[float]) -> list[float]:
    """QAT Straight-Through Estimator helper: quantize+dequantize in Block-16 INT8."""
    q, scale = quantize_block16_int8(values)
    return [qi * scale for qi in q]


def _pack_matrix_blocks(mat_flat: list[float], expected_len: int) -> tuple[list[list[int]], list[float]]:
    if len(mat_flat) != expected_len:
        raise ValueError(f"Expected {expected_len} weights, got {len(mat_flat)}")
    qb, sc = [], []
    for off in range(0, expected_len, BLOCK_SIZE):
        q, s = quantize_block16_int8(mat_flat[off : off + BLOCK_SIZE])
        qb.append(q); sc.append(s)
    return qb, sc


def pack_nnet(
    w_in: list[float], b_in: list[float], w_loop: list[float],
    ln_gamma: list[list[float]], ln_beta: list[list[float]], b_loop: list[list[float]],
    w_out: list[float], b_out: list[float], optics_weights: list[float],
    loop_k: int = 3, siren_w0: float = 6.0, default_strength: float = 0.85,
    default_mip_fade: float = 0.45, mat_id: float = 0.0,
) -> bytes:
    """Quantize and pack a Looped Residual MLP + OpticsBRDF into a 2,848 B .nnet blob."""
    if not (2 <= loop_k <= MAX_K): raise ValueError(f"loop_k must be in 2..{MAX_K}, got {loop_k}")
    if len(b_in) != D_H or len(b_out) != D_OUT or len(optics_weights) != OPTICS_PARAMS:
        raise ValueError("Invalid bias or optics weight dimensions")
    if len(ln_gamma) != MAX_K or len(ln_beta) != MAX_K or len(b_loop) != MAX_K:
        raise ValueError(f"Expected {MAX_K} loop LN/bias slots")
    q_in, s_in = _pack_matrix_blocks(w_in, D_H * D_IN)
    q_lp, s_lp = _pack_matrix_blocks(w_loop, D_H * D_H)
    q_ou, s_ou = _pack_matrix_blocks(w_out, D_OUT * D_H)
    w_bytes = b"".join(struct.pack("<16b", *blk) for blk in (q_in + q_lp + q_ou))
    s_bytes = struct.pack(f"<{NUM_BLOCKS}e", *(s_in + s_lp + s_ou))
    aux_vals = [_f16_round(v) for v in b_in]
    for k in range(MAX_K):
        aux_vals.extend(_f16_round(v) for v in ln_gamma[k])
        aux_vals.extend(_f16_round(v) for v in ln_beta[k])
        aux_vals.extend(_f16_round(v) for v in b_loop[k])
    aux_vals.extend(_f16_round(v) for v in b_out)
    payload = w_bytes + s_bytes + struct.pack(f"<{AUX_FP16_COUNT}e", *aux_vals) + struct.pack(f"<{OPTICS_PARAMS}e", *(_f16_round(v) for v in optics_weights))
    hdr_tail = struct.pack(
        "<8I4f", D_IN, D_H, D_OUT, loop_k, NUM_BLOCKS, OPTICS_WORD_OFF, AUX_WORD_OFF, TOTAL_WORDS,
        float(siren_w0), float(default_strength), float(default_mip_fade), float(mat_id),
    )
    crc = zlib.crc32(hdr_tail + payload) & 0xFFFFFFFF
    blob = struct.pack("<4I", NNET_MAGIC_U32, NNET_VERSION, NNET_FLAGS_DEFAULT, crc) + hdr_tail + payload
    if len(blob) != BUNDLE_BYTES or len(blob) > NNET_MAX_BUNDLE_BYTES:
        raise ValueError(f"Invalid .nnet size: {len(blob)} B")
    return blob


def unpack_nnet(data: bytes) -> NnetBundle:
    """Unpack and verify a .nnet binary blob (magic, version, CRC32, dimensions)."""
    if len(data) != BUNDLE_BYTES or len(data) > NNET_MAX_BUNDLE_BYTES:
        raise ValueError(f"Invalid .nnet size: {len(data)} B (expected {BUNDLE_BYTES} B)")
    magic, ver, flags, stored_crc = struct.unpack_from("<4I", data, 0)
    if magic != NNET_MAGIC_U32: raise ValueError(f"Invalid .nnet magic: 0x{magic:08x}")
    if ver != NNET_VERSION: raise ValueError(f"Unsupported .nnet version: {ver}")
    if (flags & NNET_FLAG_BLOCK16_INT8) == 0: raise ValueError(f"Expected Block-16 INT8 flag, got {flags}")
    if (calc_crc := zlib.crc32(data[16:]) & 0xFFFFFFFF) != stored_crc:
        raise ValueError(f".nnet CRC32 mismatch: stored=0x{stored_crc:08x}, calc=0x{calc_crc:08x}")
    d_in, d_h, d_out, loop_k, n_blk, opt_off, aux_off, tot_w, w0, strg, mfade, mid = struct.unpack_from("<8I4f", data, 16)
    if (d_in, d_h, d_out, n_blk, opt_off, aux_off, tot_w) != (D_IN, D_H, D_OUT, NUM_BLOCKS, OPTICS_WORD_OFF, AUX_WORD_OFF, TOTAL_WORDS):
        raise ValueError("Unsupported .nnet layout dimensions")
    if not (2 <= loop_k <= MAX_K): raise ValueError(f"Invalid loop_k: {loop_k}")
    q_blocks = [list(struct.unpack_from("<16b", data, NNET_HEADER_BYTES + b * 16)) for b in range(NUM_BLOCKS)]
    scales = list(struct.unpack_from(f"<{NUM_BLOCKS}e", data, SCALE_WORD_OFF * 4))
    aux = list(struct.unpack_from(f"<{AUX_FP16_COUNT}e", data, AUX_WORD_OFF * 4))
    b_in = aux[:D_H]
    ln_gamma, ln_beta, b_loop = [], [], []
    for k in range(MAX_K):
        base = D_H + k * (3 * D_H)
        ln_gamma.append(aux[base : base + D_H]); ln_beta.append(aux[base + D_H : base + 2 * D_H]); b_loop.append(aux[base + 2 * D_H : base + 3 * D_H])
    b_out = aux[D_H + MAX_K * 3 * D_H : D_H + MAX_K * 3 * D_H + D_OUT]
    optics = list(struct.unpack_from(f"<{OPTICS_PARAMS}e", data, OPTICS_WORD_OFF * 4))
    return NnetBundle(ver, flags, stored_crc, loop_k, w0, strg, mfade, mid, q_blocks, scales, b_in, ln_gamma, ln_beta, b_loop, b_out, optics)


def load_nnet(path: Path) -> NnetBundle:
    return unpack_nnet(path.read_bytes())


def save_nnet(path: Path, blob: bytes) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(blob)
    b = unpack_nnet(blob); fp32_b, b16_b = TOTAL_WEIGHTS * 4, NUM_BLOCKS * 18
    return {
        "path": str(path), "bytes": len(blob), "kb": round(len(blob) / 1024.0, 2), "budget_kb": 16.0,
        "crc32": f"0x{b.crc32:08x}", "loop_k": b.loop_k, "total_params": b.total_params,
        "block16_weight_bytes": b16_b, "fp32_weight_bytes": fp32_b,
        "compression_vs_fp32_pct": round((1.0 - b16_b / fp32_b) * 100.0, 2),
    }


def _tanh_fast(x: float) -> float:
    return x / (1.0 + abs(x))


def _quant_act16(x: list[float]) -> tuple[list[int], float]:
    amax = max(max(abs(v) for v in x), 1e-6)
    return [max(-127, min(127, int(round(v * (127.0 / amax))))) for v in x], amax / 127.0


def _dp4a_block(qx: list[int], sx: float, qw: list[int], sw: float) -> float:
    return float(sum(qx[i] * qw[i] for i in range(16))) * (sx * sw)


def eval_nnet_micro_relief_cpu(
    bundle: NnetBundle, uv_m: tuple[float, float], base_height: float,
    mip_lod: float, mat_id: float, base_rough: float = 0.5, strength: float = 1.0, mip_fade: float = 0.45,
) -> dict[str, Any]:
    """Deterministic CPU reference matching nnet_int8_decoder.slang dp4a math."""
    att = max(0.0, min(1.0, strength)) * math.exp(-max(mip_lod, 0.0) * max(mip_fade, 0.0))
    if att <= 1e-4:
        return {"delta_albedo": (0.0, 0.0, 0.0), "delta_normal_xy": (0.0, 0.0), "delta_roughness": 0.0, "delta_ao": 0.0}
    ml = max(mip_lod, 0.0)
    ipe1, ipe2, ipe3 = 1.0 / (1.0 + ml * 0.35), 1.0 / (1.0 + ml * 0.65), 1.0 / (1.0 + ml * 1.05)
    px, py = (uv_m[0] * 0.371 + 0.13) % 1.0 - 0.5, (uv_m[1] * 0.293 + 0.41) % 1.0 - 0.5
    ux, uy, two_pi = uv_m[0] + py * (0.25 - py * py) * 0.32, uv_m[1] - px * (0.25 - px * px) * 0.32, 6.28318530718
    inp = [
        (ux - math.floor(ux)) * 2.0 - 1.0, (uy - math.floor(uy)) * 2.0 - 1.0,
        math.sin(two_pi * 1.0 * ux) * ipe1, math.cos(two_pi * 1.0 * uy) * ipe1,
        math.sin(two_pi * 2.0 * ux) * ipe1, math.cos(two_pi * 2.0 * uy) * ipe1,
        math.sin(two_pi * 3.73 * (ux + 0.31 * uy)) * ipe2, math.cos(two_pi * 3.73 * (uy - 0.27 * ux)) * ipe2,
        math.sin(two_pi * 7.19 * ux) * ipe2, math.cos(two_pi * 7.19 * uy) * ipe2,
        math.sin(two_pi * 13.73 * (ux + 0.618 * uy)) * ipe3, math.cos(two_pi * 17.41 * (uy - 0.382 * ux)) * ipe3,
        max(-1.0, min(1.0, base_height)), max(0.0, min(2.0, mip_lod * 0.25)),
        max(0.0, min(1.0, mat_id)), max(0.0, min(1.0, base_rough)),
    ]
    qin, sx_in = _quant_act16(inp)
    w0, inv_sqrt_k = max(bundle.siren_w0, 1.0), 1.0 / math.sqrt(float(bundle.loop_k))
    h = [math.sin(w0 * (bundle.b_in[j] + _dp4a_block(qin, sx_in, bundle.q_blocks[j], bundle.scales[j]))) for j in range(D_H)]
    for k in range(bundle.loop_k):
        mean = sum(h) / D_H
        inv_std = 1.0 / math.sqrt(sum((v - mean) ** 2 for v in h) / D_H + 1e-5)
        nh = [(h[i] - mean) * inv_std * bundle.ln_gamma[k][i] + bundle.ln_beta[k][i] for i in range(D_H)]
        q0, s0 = _quant_act16(nh[:16]); q1, s1 = _quant_act16(nh[16:])
        h = [
            h[j] + inv_sqrt_k * math.sin(
                bundle.b_loop[k][j]
                + _dp4a_block(q0, s0, bundle.q_blocks[BLOCKS_IN + j * 2], bundle.scales[BLOCKS_IN + j * 2])
                + _dp4a_block(q1, s1, bundle.q_blocks[BLOCKS_IN + j * 2 + 1], bundle.scales[BLOCKS_IN + j * 2 + 1])
            ) for j in range(D_H)
        ]
    qh0, sh0 = _quant_act16(h[:16]); qh1, sh1 = _quant_act16(h[16:])
    outv = [
        bundle.b_out[o]
        + _dp4a_block(qh0, sh0, bundle.q_blocks[BLOCKS_IN + BLOCKS_LOOP + o * 2], bundle.scales[BLOCKS_IN + BLOCKS_LOOP + o * 2])
        + _dp4a_block(qh1, sh1, bundle.q_blocks[BLOCKS_IN + BLOCKS_LOOP + o * 2 + 1], bundle.scales[BLOCKS_IN + BLOCKS_LOOP + o * 2 + 1])
        for o in range(D_OUT)
    ]
    return {
        "delta_albedo": tuple(_tanh_fast(outv[c]) * 0.28 * att for c in range(3)),
        "delta_normal_xy": (_tanh_fast(outv[3]) * 0.85 * att, _tanh_fast(outv[4]) * 0.85 * att),
        "delta_roughness": _tanh_fast(outv[5]) * 0.22 * att, "delta_ao": _tanh_fast(outv[6]) * 0.28 * att,
    }


def eval_nnet_optics_cpu(
    bundle: NnetBundle, ndotv: float, ndotl: float, hdott: float,
    base_rough: float, sheen_id: float = 0.0, strength: float = 1.0,
) -> dict[str, Any]:
    """Reference CPU forward pass matching nnet_eval_optics in Slang."""
    if strength <= 1e-4:
        return {"delta_spec": (0.0, 0.0, 0.0), "delta_sheen": 0.0}
    nv, nl, r = max(0.0, min(1.0, ndotv)), max(0.0, min(1.0, ndotl)), max(0.04, min(0.99, base_rough))
    grazing = (1.0 - nv) ** 3
    inp = [nv, nl, max(-1.0, min(1.0, hdott)), r, max(0.0, min(1.0, sheen_id)), grazing, nv * nl, 1.0 - r]
    w = bundle.optics_weights
    h = [max(z, 0.10 * z) for z in (w[32 + j] + sum(inp[i] * w[j * 8 + i] for i in range(8)) for j in range(4))]
    ov = [w[52 + j] + sum(h[i] * w[36 + j * 4 + i] for i in range(4)) for j in range(4)]
    g_scale = max(0.0, min(1.0, strength)) * (0.25 + 0.75 * grazing)
    return {
        "delta_spec": tuple(_tanh_fast(ov[c]) * 0.14 * g_scale for c in range(3)),
        "delta_sheen": max(0.0, min(1.0, _tanh_fast(ov[3]) * 0.5 + 0.5)) * 0.16 * g_scale,
    }
