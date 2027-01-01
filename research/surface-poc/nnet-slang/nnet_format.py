#!/usr/bin/env python3
"""Bob .nnet Binary Format v1 — Block-16 INT8 + FP16 Scale Quantizer & Codec.

MIT / Apache-2.0. Zero external dependencies (pure Python stdlib).
Layout (little-endian, 4-byte aligned for GPU StructuredBuffer<uint> + groupshared):
  Header (64 B = 16 uint32):
    [0]  magic = 0x54454E4E ("NNET")
    [1]  version = 1
    [2]  flags (bit0=BLOCK16_INT8, bit1=HAS_HASHGRID, bit2=LOOPED_RESIDUAL)
    [3]  crc32 (IEEE CRC32 of bytes [16:])
    [4]  in_dim        (multiple of 16, e.g. 32)
    [5]  hidden_dim    (multiple of 16, e.g. 32 or 64)
    [6]  out_dim       (multiple of 4,  e.g. 8)
    [7]  loop_k        (1..4, residual scale 1/sqrt(K))
    [8]  hash_levels   (0 or 1..8)
    [9]  hash_entries  (multiple of 16, e.g. 512)
    [10] hash_feat     (e.g. 2)
    [11] hash_base_res (e.g. 16)
    [12] payload_bytes
    [13] hash_u32_offset (uint32 offset from file start)
    [14] mlp_u32_offset  (uint32 offset from file start)
    [15] reserved (0)

  Block-16 INT8 Tensor (rows x cols, cols % 16 == 0):
    num_blocks = (rows * cols) // 16
    [0 .. num_blocks*4 - 1] u32: packed int8x4 (4 u32 = 16 int8 per block)
    [next ceil(num_blocks/2)] u32: packed fp16 scales (2 fp16 per u32)
    Exact size for 64x64: 256 * 16 + 256 * 2 = 4,608 B (-71.875% vs 16,384 B FP32).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

NNET_MAGIC = b"NNET"
NNET_MAGIC_U32 = 0x54454E4E
NNET_VERSION = 1
NNET_HEADER_BYTES = 64
NNET_HEADER_U32 = 16
NNET_BLOCK_SIZE = 16
NNET_MAX_BYTES = 65536

FLAG_BLOCK16_INT8 = 1 << 0
FLAG_HAS_HASHGRID = 1 << 1
FLAG_LOOPED_RESIDUAL = 1 << 2


@dataclass
class Block16Tensor:
    rows: int
    cols: int
    q_u32: list[int]      # num_blocks * 4 uint32 (each packs 4 signed int8)
    scales_f16: list[float]  # num_blocks fp16-rounded scales

    @property
    def num_blocks(self) -> int:
        return (self.rows * self.cols) // NNET_BLOCK_SIZE

    @property
    def byte_size(self) -> int:
        return len(self.q_u32) * 4 + ((len(self.scales_f16) + 1) // 2) * 4


@dataclass
class NNetModel:
    in_dim: int
    hidden_dim: int
    out_dim: int
    loop_k: int
    hash_levels: int
    hash_entries: int
    hash_feat: int
    hash_base_res: int
    hash_table: Block16Tensor | None
    w_in: Block16Tensor
    b_in: list[float]
    ln_gamma: list[float]
    ln_beta: list[float]
    w_loop: Block16Tensor
    b_loop: list[float]
    w_out: Block16Tensor
    b_out: list[float]
    crc32: int = 0


def _round_f16(v: float) -> float:
    if not math.isfinite(v):
        raise ValueError(f"Non-finite value encountered: {v}")
    clamped = max(-65504.0, min(65504.0, float(v)))
    return struct.unpack("<e", struct.pack("<e", clamped))[0]


def _pack_f16_u32(vals: Sequence[float]) -> list[int]:
    n = len(vals)
    padded = [_round_f16(v) for v in vals] + ([0.0] if (n & 1) else [])
    raw = struct.pack(f"<{len(padded)}e", *padded)
    return list(struct.unpack(f"<{len(padded) // 2}I", raw))


def _unpack_f16_u32(words: Sequence[int], count: int) -> list[float]:
    raw = struct.pack(f"<{len(words)}I", *words)
    vals = list(struct.unpack(f"<{len(words) * 2}e", raw))[:count]
    for v in vals:
        if not math.isfinite(v):
            raise ValueError(f"Non-finite FP16 value in .nnet payload: {v}")
    return vals


def pack_i8x4(b0: int, b1: int, b2: int, b3: int) -> int:
    return (
        (b0 & 0xFF)
        | ((b1 & 0xFF) << 8)
        | ((b2 & 0xFF) << 16)
        | ((b3 & 0xFF) << 24)
    )


def unpack_i8x4(word: int) -> tuple[int, int, int, int]:
    out = []
    for shift in (0, 8, 16, 24):
        v = (word >> shift) & 0xFF
        out.append(v - 256 if v >= 128 else v)
    return (out[0], out[1], out[2], out[3])


def quantize_block16_int8(weights: Sequence[float], rows: int, cols: int) -> Block16Tensor:
    """Quantize a row-major FP32 matrix into Block-16 symmetric INT8 + FP16 scale."""
    total = rows * cols
    if len(weights) != total:
        raise ValueError(f"Expected {total} weights for ({rows}x{cols}), got {len(weights)}")
    if total == 0 or (total % NNET_BLOCK_SIZE) != 0:
        raise ValueError(f"Tensor size {total} must be a positive multiple of {NNET_BLOCK_SIZE}")
    for idx, w in enumerate(weights):
        if not math.isfinite(w):
            raise ValueError(f"Non-finite weight at index {idx}: {w}")

    q_u32: list[int] = []
    scales: list[float] = []
    for off in range(0, total, NNET_BLOCK_SIZE):
        blk = weights[off : off + NNET_BLOCK_SIZE]
        max_abs = max(abs(x) for x in blk)
        scale = _round_f16(max_abs / 127.0) if max_abs > 1e-12 else 0.0
        scales.append(scale)
        if scale > 0.0:
            inv = 1.0 / scale
            qs = [max(-127, min(127, int(round(x * inv)))) for x in blk]
        else:
            qs = [0] * NNET_BLOCK_SIZE
        for g in range(0, NNET_BLOCK_SIZE, 4):
            q_u32.append(pack_i8x4(qs[g], qs[g + 1], qs[g + 2], qs[g + 3]))
    return Block16Tensor(rows=rows, cols=cols, q_u32=q_u32, scales_f16=scales)


def dequantize_block16_int8(tensor: Block16Tensor) -> list[float]:
    """Dequantize a Block-16 INT8 tensor back to FP32 list."""
    out: list[float] = []
    for b_idx, scale in enumerate(tensor.scales_f16):
        if not math.isfinite(scale):
            raise ValueError(f"Non-finite block scale at block {b_idx}")
        base = b_idx * 4
        for g in range(4):
            i0, i1, i2, i3 = unpack_i8x4(tensor.q_u32[base + g])
            out.extend((i0 * scale, i1 * scale, i2 * scale, i3 * scale))
    return out


def block16_exact_bytes(rows: int, cols: int) -> int:
    num_blocks = (rows * cols) // NNET_BLOCK_SIZE
    return num_blocks * 16 + ((num_blocks + 1) // 2) * 4


def measure_quant_rmse(weights: Sequence[float], rows: int, cols: int) -> dict[str, Any]:
    """Quantize and measure exact RMSE, max error, NaN/Inf count, and VRAM savings."""
    q = quantize_block16_int8(weights, rows, cols)
    deq = dequantize_block16_int8(q)
    n = len(weights)
    sq_err = 0.0
    max_err = 0.0
    non_finite = 0
    for a, b in zip(weights, deq):
        if not math.isfinite(b):
            non_finite += 1
            continue
        d = abs(a - b)
        sq_err += d * d
        if d > max_err:
            max_err = d
    rmse = math.sqrt(sq_err / max(n, 1))
    fp32_b = n * 4
    int8_b = q.byte_size
    return {
        "rows": rows,
        "cols": cols,
        "num_blocks": q.num_blocks,
        "fp32_bytes": fp32_b,
        "block16_int8_bytes": int8_b,
        "vram_saving_pct": round((1.0 - int8_b / fp32_b) * 100.0, 2),
        "rmse": rmse,
        "max_abs_err": max_err,
        "nan_inf_count": non_finite,
    }


def _serialize_block16(t: Block16Tensor) -> list[int]:
    return list(t.q_u32) + _pack_f16_u32(t.scales_f16)


def _deserialize_block16(words: Sequence[int], pos: int, rows: int, cols: int) -> tuple[Block16Tensor, int]:
    num_blocks = (rows * cols) // NNET_BLOCK_SIZE
    q_words = num_blocks * 4
    s_words = (num_blocks + 1) // 2
    end = pos + q_words + s_words
    if end > len(words):
        raise ValueError(f"Truncated .nnet tensor ({rows}x{cols}): need u32[{pos}:{end}], have {len(words)}")
    q_u32 = list(words[pos : pos + q_words])
    scales = _unpack_f16_u32(words[pos + q_words : end], num_blocks)
    return Block16Tensor(rows=rows, cols=cols, q_u32=q_u32, scales_f16=scales), end


def pack_nnet(model: NNetModel) -> bytes:
    """Serialize NNetModel into verified .nnet v1 binary bytes."""
    if model.in_dim <= 0 or (model.in_dim % 16) != 0:
        raise ValueError(f"in_dim must be positive multiple of 16, got {model.in_dim}")
    if model.hidden_dim <= 0 or (model.hidden_dim % 16) != 0:
        raise ValueError(f"hidden_dim must be positive multiple of 16, got {model.hidden_dim}")
    if model.out_dim <= 0 or (model.out_dim % 4) != 0:
        raise ValueError(f"out_dim must be positive multiple of 4, got {model.out_dim}")
    if not (1 <= model.loop_k <= 4):
        raise ValueError(f"loop_k must be in [1, 4], got {model.loop_k}")
    if len(model.b_in) != model.hidden_dim or len(model.ln_gamma) != model.hidden_dim or len(model.ln_beta) != model.hidden_dim:
        raise ValueError("b_in / ln_gamma / ln_beta length mismatch with hidden_dim")
    if len(model.b_loop) != model.hidden_dim or len(model.b_out) != model.out_dim:
        raise ValueError("b_loop / b_out length mismatch")

    flags = FLAG_BLOCK16_INT8 | FLAG_LOOPED_RESIDUAL
    payload_u32: list[int] = []
    hash_u32_offset = NNET_HEADER_U32
    if model.hash_table is not None and model.hash_levels > 0:
        flags |= FLAG_HAS_HASHGRID
        payload_u32.extend(_serialize_block16(model.hash_table))
    mlp_u32_offset = NNET_HEADER_U32 + len(payload_u32)

    payload_u32.extend(_serialize_block16(model.w_in))
    payload_u32.extend(_pack_f16_u32(model.b_in))
    payload_u32.extend(_pack_f16_u32(model.ln_gamma))
    payload_u32.extend(_pack_f16_u32(model.ln_beta))
    payload_u32.extend(_serialize_block16(model.w_loop))
    payload_u32.extend(_pack_f16_u32(model.b_loop))
    payload_u32.extend(_serialize_block16(model.w_out))
    payload_u32.extend(_pack_f16_u32(model.b_out))

    payload_bytes = len(payload_u32) * 4
    payload_raw = struct.pack(f"<{len(payload_u32)}I", *payload_u32)
    hdr_tail = struct.pack(
        "<12I",
        model.in_dim, model.hidden_dim, model.out_dim, model.loop_k,
        model.hash_levels, model.hash_entries, model.hash_feat, model.hash_base_res,
        payload_bytes, hash_u32_offset, mlp_u32_offset, 0,
    )
    crc = zlib.crc32(hdr_tail + payload_raw) & 0xFFFFFFFF
    blob = struct.pack("<4I", NNET_MAGIC_U32, NNET_VERSION, flags, crc) + hdr_tail + payload_raw
    if len(blob) > NNET_MAX_BYTES:
        raise ValueError(f".nnet exceeds {NNET_MAX_BYTES} B budget: {len(blob)} B")
    model.crc32 = crc
    return blob


def unpack_nnet(data: bytes) -> NNetModel:
    """Strictly validate and deserialize a .nnet v1 binary blob."""
    if len(data) < NNET_HEADER_BYTES or len(data) > NNET_MAX_BYTES or (len(data) % 4) != 0:
        raise ValueError(f"Invalid .nnet size: {len(data)} bytes")
    magic, version, flags, stored_crc = struct.unpack_from("<4I", data, 0)
    if magic != NNET_MAGIC_U32:
        raise ValueError(f"Invalid .nnet magic: 0x{magic:08x} (expected 0x{NNET_MAGIC_U32:08x})")
    if version != NNET_VERSION:
        raise ValueError(f"Unsupported .nnet version: {version}")
    if (flags & FLAG_BLOCK16_INT8) == 0:
        raise ValueError(f"Missing BLOCK16_INT8 flag: 0x{flags:x}")
    calc_crc = zlib.crc32(data[16:]) & 0xFFFFFFFF
    if calc_crc != stored_crc:
        raise ValueError(f".nnet CRC32 mismatch: stored=0x{stored_crc:08x}, calc=0x{calc_crc:08x}")

    (
        in_dim, hidden_dim, out_dim, loop_k,
        hash_levels, hash_entries, hash_feat, hash_base_res,
        payload_bytes, hash_u32_off, mlp_u32_off, reserved,
    ) = struct.unpack_from("<12I", data, 16)
    if reserved != 0:
        raise ValueError(f"Non-zero reserved header field: {reserved}")
    if in_dim == 0 or (in_dim % 16) != 0 or hidden_dim == 0 or (hidden_dim % 16) != 0:
        raise ValueError(f"Invalid dims: in={in_dim}, hidden={hidden_dim}")
    if out_dim == 0 or (out_dim % 4) != 0 or not (1 <= loop_k <= 4):
        raise ValueError(f"Invalid out_dim/loop_k: out={out_dim}, k={loop_k}")
    if payload_bytes != len(data) - NNET_HEADER_BYTES:
        raise ValueError(f"payload_bytes mismatch: header={payload_bytes}, actual={len(data) - NNET_HEADER_BYTES}")

    words = struct.unpack(f"<{len(data) // 4}I", data)
    pos = NNET_HEADER_U32
    hash_table: Block16Tensor | None = None
    if flags & FLAG_HAS_HASHGRID:
        if pos != hash_u32_off:
            raise ValueError(f"hash_u32_offset mismatch: {hash_u32_off} vs {pos}")
        if hash_levels == 0 or hash_entries == 0 or (hash_entries % 16) != 0 or hash_feat == 0:
            raise ValueError(f"Invalid hashgrid config: L={hash_levels}, T={hash_entries}, F={hash_feat}")
        hash_table, pos = _deserialize_block16(words, pos, hash_levels * hash_entries, hash_feat)
    if pos != mlp_u32_off:
        raise ValueError(f"mlp_u32_offset mismatch: {mlp_u32_off} vs {pos}")

    w_in, pos = _deserialize_block16(words, pos, hidden_dim, in_dim)
    b_in = _unpack_f16_u32(words[pos : pos + hidden_dim // 2], hidden_dim); pos += hidden_dim // 2
    ln_gamma = _unpack_f16_u32(words[pos : pos + hidden_dim // 2], hidden_dim); pos += hidden_dim // 2
    ln_beta = _unpack_f16_u32(words[pos : pos + hidden_dim // 2], hidden_dim); pos += hidden_dim // 2
    w_loop, pos = _deserialize_block16(words, pos, hidden_dim, hidden_dim)
    b_loop = _unpack_f16_u32(words[pos : pos + hidden_dim // 2], hidden_dim); pos += hidden_dim // 2
    w_out, pos = _deserialize_block16(words, pos, out_dim, hidden_dim)
    b_out = _unpack_f16_u32(words[pos : pos + out_dim // 2], out_dim); pos += out_dim // 2
    if pos != len(words):
        raise ValueError(f"Trailing bytes in .nnet: consumed {pos} u32 of {len(words)}")

    return NNetModel(
        in_dim=in_dim, hidden_dim=hidden_dim, out_dim=out_dim, loop_k=loop_k,
        hash_levels=hash_levels, hash_entries=hash_entries, hash_feat=hash_feat, hash_base_res=hash_base_res,
        hash_table=hash_table, w_in=w_in, b_in=b_in, ln_gamma=ln_gamma, ln_beta=ln_beta,
        w_loop=w_loop, b_loop=b_loop, w_out=w_out, b_out=b_out, crc32=stored_crc,
    )


def save_nnet(path: Path, model: NNetModel) -> dict[str, Any]:
    blob = pack_nnet(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)
    unpack_nnet(blob)  # round-trip verify
    return {
        "path": str(path),
        "bytes": len(blob),
        "kb": round(len(blob) / 1024.0, 2),
        "crc32": f"0x{model.crc32:08x}",
    }


def load_nnet(path: Path) -> NNetModel:
    return unpack_nnet(path.read_bytes())


def _dot4add_i8packed(a: int, b: int, acc: int) -> int:
    a0, a1, a2, a3 = unpack_i8x4(a)
    b0, b1, b2, b3 = unpack_i8x4(b)
    return acc + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3


def _quantize_act_block16(x: Sequence[float]) -> tuple[list[int], list[float]]:
    n_blk = len(x) // 16
    packs: list[int] = []
    scales: list[float] = []
    for b in range(n_blk):
        seg = x[b * 16 : (b + 1) * 16]
        amax = max(abs(v) for v in seg)
        sc = max(amax / 127.0, 1e-6)
        inv = 1.0 / sc
        scales.append(sc)
        qs = [max(-127, min(127, int(round(v * inv)))) for v in seg]
        for g in range(0, 16, 4):
            packs.append(pack_i8x4(qs[g], qs[g + 1], qs[g + 2], qs[g + 3]))
    return packs, scales


def _matvec_dp4a(w: Block16Tensor, x: Sequence[float], bias: Sequence[float]) -> list[float]:
    apacks, ascales = _quantize_act_block16(x)
    bpr = w.cols // 16
    out = [0.0] * w.rows
    for r in range(w.rows):
        s = bias[r]
        for b in range(bpr):
            wb = r * bpr + b
            wbase = wb * 4
            abase = b * 4
            acc = 0
            for g in range(4):
                acc = _dot4add_i8packed(apacks[abase + g], w.q_u32[wbase + g], acc)
            s += float(acc) * (ascales[b] * w.scales_f16[wb])
        out[r] = s
    return out


def _silu(x: float) -> float:
    return x / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


def _layernorm(h: Sequence[float], gamma: Sequence[float], beta: Sequence[float]) -> list[float]:
    n = len(h)
    mean = sum(h) / n
    var = sum((v - mean) ** 2 for v in h) / n
    inv = 1.0 / math.sqrt(var + 1e-5)
    return [((v - mean) * inv) * g + b for v, g, b in zip(h, gamma, beta)]


def eval_mlp_dp4a_cpu(model: NNetModel, x_in: Sequence[float]) -> list[float]:
    """Reference CPU forward pass matching nnet_decoder.slang (dp4a + Pre-LN + 1/sqrt(K))."""
    h = [_silu(v) for v in _matvec_dp4a(model.w_in, x_in, model.b_in)]
    res_scale = 1.0 / math.sqrt(float(model.loop_k))
    for _ in range(model.loop_k):
        hn = _layernorm(h, model.ln_gamma, model.ln_beta)
        dh = [_silu(v) for v in _matvec_dp4a(model.w_loop, hn, model.b_loop)]
        h = [a + res_scale * b for a, b in zip(h, dh)]
    return _matvec_dp4a(model.w_out, h, model.b_out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Bob .nnet Block-16 INT8 format utility")
    ap.add_argument("--self-test", action="store_true", help="Run 64x64 Block-16 INT8 RMSE & size proof")
    ap.add_argument("--inspect", type=Path, default=None, help="Inspect and verify a .nnet file")
    args = ap.parse_args()
    if args.inspect is not None:
        m = load_nnet(args.inspect)
        print(json.dumps({
            "path": str(args.inspect),
            "bytes": args.inspect.stat().st_size,
            "in_dim": m.in_dim, "hidden_dim": m.hidden_dim, "out_dim": m.out_dim,
            "loop_k": m.loop_k, "hash_levels": m.hash_levels, "crc32": f"0x{m.crc32:08x}",
        }, indent=2))
        return
    rng = random.Random(42)
    w64 = [rng.gauss(0.0, 0.25) for _ in range(64 * 64)]
    rep = measure_quant_rmse(w64, 64, 64)
    print(json.dumps(rep, indent=2))
    assert rep["block16_int8_bytes"] == 4608, rep
    assert rep["rmse"] <= 0.01 and rep["nan_inf_count"] == 0, rep


if __name__ == "__main__":
    main()
