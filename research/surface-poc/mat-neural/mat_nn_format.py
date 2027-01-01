#!/usr/bin/env python3
"""Plumb .mat.nn Binary Format & CPU Reference Evaluator (MIT / CC0 weights).

Direct binary map of MatDetail-MLP (little-endian, 15,648 B = 15.28 KB << 64 KB CC0):
  Header (64 B = 16 uint32/float32): magic("MTNN"), version(1), flags(1=FP16), crc32,
  relief(16,56,7,7735), optics(8,4,4,56), siren_w0, def_strength, def_mip_fade, mat_id.
  Payload (15,584 B = 7,792 FP16):
    [0..7734]    MicroRelief-MLP (16->56->56->56->7 SIREN, 7,735 FP16 = 15.11 KB)
    [7735]       0.0 (even-alignment pad)
    [7736..7791] OpticsBRDF-MLP  (8->4->4 LeakyReLU, 56 FP16 = 112 B)
"""
from __future__ import annotations

import math, struct, zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MN_MAGIC, MN_MAGIC_U32, MN_VERSION, MN_FLAG_FP16 = b"MTNN", 0x4E4E544D, 1, 1
MN_HEADER_BYTES, MN_MAX_BUNDLE_BYTES = 64, 65536
RELIEF_SPEC, OPTICS_SPEC = (16, 56, 56, 56, 7), (8, 4, 4)


def count_mlp_params(dims: tuple[int, ...]) -> int:
    return sum(dims[i] * dims[i + 1] + dims[i + 1] for i in range(len(dims) - 1))


RELIEF_PARAMS, OPTICS_PARAMS = count_mlp_params(RELIEF_SPEC), count_mlp_params(OPTICS_SPEC)  # 7735, 56
OPTICS_OFFSET = 7736  # even-aligned after 7,735 relief weights
TOTAL_PARAMS = RELIEF_PARAMS + OPTICS_PARAMS  # 7,791
PAYLOAD_FP16_SLOTS = 7792                     # 3,896 uint32 = 15,584 B
PAYLOAD_BYTES = PAYLOAD_FP16_SLOTS * 2        # 15,584 B
BUNDLE_BYTES = MN_HEADER_BYTES + PAYLOAD_BYTES  # 15,648 B (15.28 KB)


@dataclass
class MatNNBundle:
    version: int; flags: int; crc32: int
    siren_w0: float; default_strength: float; default_mip_fade: float; mat_id: float
    relief_weights: list[float]; optics_weights: list[float]

    @property
    def total_params(self) -> int:
        return len(self.relief_weights) + len(self.optics_weights)


def _clamp_f16(v: float) -> float:
    return 0.0 if not math.isfinite(v) else max(-65000.0, min(65000.0, float(v)))


def pack_mat_nn(
    relief_weights: list[float], optics_weights: list[float],
    siren_w0: float = 6.0, default_strength: float = 0.85,
    default_mip_fade: float = 0.45, mat_id: float = 0.0,
) -> bytes:
    """Pack MicroRelief-MLP + OpticsBRDF-MLP FP16 weights into a 15,648 B .mat.nn blob."""
    if len(relief_weights) != RELIEF_PARAMS:
        raise ValueError(f"Expected {RELIEF_PARAMS} relief weights, got {len(relief_weights)}")
    if len(optics_weights) != OPTICS_PARAMS:
        raise ValueError(f"Expected {OPTICS_PARAMS} optics weights, got {len(optics_weights)}")
    slots = [_clamp_f16(w) for w in relief_weights] + [0.0] + [_clamp_f16(w) for w in optics_weights]
    payload = struct.pack(f"<{PAYLOAD_FP16_SLOTS}e", *slots)
    hdr_tail = struct.pack(
        "<8I4f",
        RELIEF_SPEC[0], RELIEF_SPEC[1], RELIEF_SPEC[-1], RELIEF_PARAMS,
        OPTICS_SPEC[0], OPTICS_SPEC[1], OPTICS_SPEC[-1], OPTICS_PARAMS,
        float(siren_w0), float(default_strength), float(default_mip_fade), float(mat_id),
    )
    crc = zlib.crc32(hdr_tail + payload) & 0xFFFFFFFF
    blob = struct.pack("<4I", MN_MAGIC_U32, MN_VERSION, MN_FLAG_FP16, crc) + hdr_tail + payload
    if len(blob) > MN_MAX_BUNDLE_BYTES:
        raise ValueError(f".mat.nn bundle exceeds 64 KB limit: {len(blob)} bytes")
    return blob


def unpack_mat_nn(data: bytes) -> MatNNBundle:
    """Unpack and verify a .mat.nn binary blob (magic, version, CRC32, size)."""
    if len(data) != BUNDLE_BYTES or len(data) > MN_MAX_BUNDLE_BYTES:
        raise ValueError(f"Invalid .mat.nn size: {len(data)} bytes (expected {BUNDLE_BYTES})")
    magic_u32, ver, flags, stored_crc = struct.unpack_from("<4I", data, 0)
    if magic_u32 != MN_MAGIC_U32: raise ValueError(f"Invalid .mat.nn magic: 0x{magic_u32:08x}")
    if ver != MN_VERSION: raise ValueError(f"Unsupported .mat.nn version: {ver}")
    if (flags & MN_FLAG_FP16) == 0: raise ValueError(f"Expected FP16 flag, got {flags}")
    if (calc_crc := zlib.crc32(data[16:]) & 0xFFFFFFFF) != stored_crc:
        raise ValueError(f".mat.nn CRC32 mismatch: stored=0x{stored_crc:08x}, calc=0x{calc_crc:08x}")
    r_in, r_h, r_out, r_cnt, o_in, o_h, o_out, o_cnt, w0, strg, mfade, mid = struct.unpack_from("<8I4f", data, 16)
    if (r_in, r_h, r_out, r_cnt) != (RELIEF_SPEC[0], RELIEF_SPEC[1], RELIEF_SPEC[-1], RELIEF_PARAMS):
        raise ValueError(f"Unsupported MicroRelief-MLP dims: {(r_in, r_h, r_out, r_cnt)}")
    if (o_in, o_h, o_out, o_cnt) != (OPTICS_SPEC[0], OPTICS_SPEC[1], OPTICS_SPEC[-1], OPTICS_PARAMS):
        raise ValueError(f"Unsupported OpticsBRDF-MLP dims: {(o_in, o_h, o_out, o_cnt)}")
    slots = list(struct.unpack_from(f"<{PAYLOAD_FP16_SLOTS}e", data, MN_HEADER_BYTES))
    return MatNNBundle(ver, flags, stored_crc, w0, strg, mfade, mid, slots[:r_cnt], slots[OPTICS_OFFSET : OPTICS_OFFSET + o_cnt])


def load_mat_nn(path: Path) -> MatNNBundle:
    return unpack_mat_nn(path.read_bytes())


def save_mat_nn(path: Path, bundle_bytes: bytes) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bundle_bytes)
    b = unpack_mat_nn(bundle_bytes)
    return {
        "path": str(path), "bytes": len(bundle_bytes), "kb": round(len(bundle_bytes) / 1024.0, 2),
        "budget_kb": 64.0, "crc32": f"0x{b.crc32:08x}", "total_params": b.total_params,
        "relief_bytes": RELIEF_PARAMS * 2, "optics_bytes": OPTICS_PARAMS * 2,
    }


def _tanh_fast(x: float) -> float:
    return x / (1.0 + abs(x))


def _lin(w: list[float], x: list[float], off: int, din: int, dout: int) -> tuple[list[float], int]:
    boff = off + dout * din
    return [w[boff + j] + sum(x[i] * w[off + j * din + i] for i in range(din)) for j in range(dout)], boff + dout


def eval_micro_relief_cpu(
    bundle: MatNNBundle, uv_m: tuple[float, float], base_height: float,
    mip_lod: float, mat_id: float, base_rough: float = 0.5, strength: float = 1.0, mip_fade: float = 0.45,
) -> dict[str, Any]:
    """Reference CPU forward pass matching mn_eval_micro_relief_mlp in Slang."""
    att = max(0.0, min(1.0, strength)) * math.exp(-max(mip_lod, 0.0) * max(mip_fade, 0.0))
    if att <= 1e-4:
        return {"delta_albedo": (0.0, 0.0, 0.0), "delta_normal_xy": (0.0, 0.0), "delta_roughness": 0.0, "delta_ao": 0.0}
    ipe1 = 1.0 / (1.0 + max(mip_lod, 0.0) * 0.35)
    ipe2 = 1.0 / (1.0 + max(mip_lod, 0.0) * 0.65)
    ipe3 = 1.0 / (1.0 + max(mip_lod, 0.0) * 1.05)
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
    w0 = max(bundle.siren_w0, 1.0)
    z0, off = _lin(bundle.relief_weights, inp, 0, 16, 56)
    z1, off = _lin(bundle.relief_weights, [math.sin(w0 * v) for v in z0], off, 56, 56)
    z2, off = _lin(bundle.relief_weights, [math.sin(v) for v in z1], off, 56, 56)
    outv, _ = _lin(bundle.relief_weights, [math.sin(v) for v in z2], off, 56, 7)
    return {
        "delta_albedo": tuple(_tanh_fast(outv[c]) * 0.28 * att for c in range(3)),
        "delta_normal_xy": (_tanh_fast(outv[3]) * 0.85 * att, _tanh_fast(outv[4]) * 0.85 * att),
        "delta_roughness": _tanh_fast(outv[5]) * 0.22 * att,
        "delta_ao": _tanh_fast(outv[6]) * 0.28 * att,
    }


def eval_optics_brdf_cpu(
    bundle: MatNNBundle, ndotv: float, ndotl: float, hdott: float,
    base_rough: float, sheen_id: float = 0.0, strength: float = 1.0,
) -> dict[str, Any]:
    """Reference CPU forward pass matching mn_eval_optics_brdf_cb in Slang."""
    if strength <= 1e-4:
        return {"delta_spec": (0.0, 0.0, 0.0), "delta_sheen": 0.0}
    nv, nl, r = max(0.0, min(1.0, ndotv)), max(0.0, min(1.0, ndotl)), max(0.04, min(0.99, base_rough))
    grazing = (1.0 - nv) ** 3
    inp = [nv, nl, max(-1.0, min(1.0, hdott)), r, max(0.0, min(1.0, sheen_id)), grazing, nv * nl, 1.0 - r]
    z0, off = _lin(bundle.optics_weights, inp, 0, 8, 4)
    outv, _ = _lin(bundle.optics_weights, [v if v > 0.0 else 0.10 * v for v in z0], off, 4, 4)
    g_scale = max(0.0, min(1.0, strength)) * (0.25 + 0.75 * grazing)
    return {
        "delta_spec": tuple(_tanh_fast(outv[c]) * 0.14 * g_scale for c in range(3)),
        "delta_sheen": max(0.0, min(1.0, _tanh_fast(outv[3]) * 0.5 + 0.5)) * 0.16 * g_scale,
    }
