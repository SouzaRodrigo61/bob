#!/usr/bin/env python3
"""Unit & portability test suite for Bob .nnet Block-16 INT8 + Slang dp4a pilot.

MIT / Apache-2.0. Pure Python stdlib + slangc CLI checks.
"""
from __future__ import annotations

import math
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from nnet_format import (  # noqa: E402
    NNET_MAGIC_U32,
    NNetModel,
    block16_exact_bytes,
    dequantize_block16_int8,
    eval_mlp_dp4a_cpu,
    measure_quant_rmse,
    pack_nnet,
    quantize_block16_int8,
    unpack_nnet,
)


class TestNNetBlock16Format(unittest.TestCase):
    def test_block16_64x64_size_and_rmse(self) -> None:
        rng = random.Random(123)
        w = [rng.gauss(0.0, 0.25) for _ in range(64 * 64)]
        rep = measure_quant_rmse(w, 64, 64)
        self.assertEqual(block16_exact_bytes(64, 64), 4608)
        self.assertEqual(rep["block16_int8_bytes"], 4608)
        self.assertEqual(rep["fp32_bytes"], 16384)
        self.assertAlmostEqual(rep["vram_saving_pct"], 71.88, places=2)
        self.assertLessEqual(rep["rmse"], 0.01)
        self.assertEqual(rep["nan_inf_count"], 0)

    def test_pack_unpack_roundtrip_and_strict_validation(self) -> None:
        rng = random.Random(7)
        ht = [rng.uniform(-0.1, 0.1) for _ in range(4 * 512 * 2)]
        wi = [rng.gauss(0.0, 0.2) for _ in range(32 * 16)]
        wl = [rng.gauss(0.0, 0.15) for _ in range(32 * 32)]
        wo = [rng.gauss(0.0, 0.15) for _ in range(8 * 32)]
        model = NNetModel(
            in_dim=16, hidden_dim=32, out_dim=8, loop_k=2,
            hash_levels=4, hash_entries=512, hash_feat=2, hash_base_res=16,
            hash_table=quantize_block16_int8(ht, 4 * 512, 2),
            w_in=quantize_block16_int8(wi, 32, 16), b_in=[0.01] * 32,
            ln_gamma=[1.0] * 32, ln_beta=[0.0] * 32,
            w_loop=quantize_block16_int8(wl, 32, 32), b_loop=[-0.01] * 32,
            w_out=quantize_block16_int8(wo, 8, 32), b_out=[0.0] * 8,
        )
        blob = pack_nnet(model)
        self.assertLess(len(blob), 16384)
        self.assertEqual(len(blob), 6960)

        decoded = unpack_nnet(blob)
        self.assertEqual(decoded.in_dim, 16)
        self.assertEqual(decoded.hidden_dim, 32)
        self.assertEqual(decoded.out_dim, 8)
        self.assertEqual(decoded.loop_k, 2)
        self.assertEqual(decoded.crc32, model.crc32)
        self.assertEqual(decoded.w_loop.q_u32, model.w_loop.q_u32)

        # Reject bad magic
        bad_magic = struct.pack("<I", 0xDEADBEEF) + blob[4:]
        with self.assertRaises(ValueError):
            unpack_nnet(bad_magic)

        # Reject bad CRC32
        corrupted = bytearray(blob)
        corrupted[-1] ^= 0xFF
        with self.assertRaises(ValueError):
            unpack_nnet(bytes(corrupted))

        # Reject truncated
        with self.assertRaises(ValueError):
            unpack_nnet(blob[:40])

        # Reject non-finite weights
        with self.assertRaises(ValueError):
            quantize_block16_int8([float("nan")] + [0.0] * 15, 1, 16)
        with self.assertRaises(ValueError):
            quantize_block16_int8([float("inf")] + [0.0] * 15, 1, 16)

    def test_cpu_dp4a_eval_finite_and_accurate(self) -> None:
        rng = random.Random(99)
        wi = [rng.gauss(0.0, 0.2) for _ in range(32 * 16)]
        wl = [rng.gauss(0.0, 0.15) for _ in range(32 * 32)]
        wo = [rng.gauss(0.0, 0.15) for _ in range(8 * 32)]
        model = NNetModel(
            in_dim=16, hidden_dim=32, out_dim=8, loop_k=2,
            hash_levels=0, hash_entries=0, hash_feat=0, hash_base_res=16,
            hash_table=None,
            w_in=quantize_block16_int8(wi, 32, 16), b_in=[0.0] * 32,
            ln_gamma=[1.0] * 32, ln_beta=[0.0] * 32,
            w_loop=quantize_block16_int8(wl, 32, 32), b_loop=[0.0] * 32,
            w_out=quantize_block16_int8(wo, 8, 32), b_out=[0.0] * 8,
        )
        x = [math.sin(i * 0.7) for i in range(16)]
        y_q = eval_mlp_dp4a_cpu(model, x)
        self.assertEqual(len(y_q), 8)
        self.assertTrue(all(math.isfinite(v) for v in y_q))

        # Compare against dequantized FP32 forward pass
        wi_d = dequantize_block16_int8(model.w_in)
        wl_d = dequantize_block16_int8(model.w_loop)
        wo_d = dequantize_block16_int8(model.w_out)

        def silu(v: float) -> float:
            return v / (1.0 + math.exp(-max(-20.0, min(20.0, v))))

        h = [silu(sum(wi_d[r * 16 + c] * x[c] for c in range(16))) for r in range(32)]
        rs = 1.0 / math.sqrt(2.0)
        for _ in range(2):
            m = sum(h) / 32.0
            inv = 1.0 / math.sqrt(sum((v - m) ** 2 for v in h) / 32.0 + 1e-5)
            hn = [(v - m) * inv for v in h]
            h = [h[r] + rs * silu(sum(wl_d[r * 32 + c] * hn[c] for c in range(32))) for r in range(32)]
        y_f = [sum(wo_d[r * 32 + c] * h[c] for c in range(32)) for r in range(8)]
        rmse = math.sqrt(sum((a - b) ** 2 for a, b in zip(y_q, y_f)) / 8.0)
        self.assertLessEqual(rmse, 0.02)


class TestSlangPortabilityAndHygiene(unittest.TestCase):
    def test_zero_ifdef_in_nnet_decoder(self) -> None:
        src = (SCRIPT_DIR / "nnet_decoder.slang").read_text(encoding="utf-8")
        bad = re.findall(r"^\s*#\s*(?:if|ifdef|ifndef|elif|endif)\b.*$", src, flags=re.MULTILINE)
        self.assertEqual(bad, [], f"Forbidden preprocessor #if found in nnet_decoder.slang: {bad}")
        self.assertIn("dot4add_i8packed", src)
        self.assertIn("groupshared", src)
        self.assertIn("GroupMemoryBarrierWithGroupSync", src)

    def test_slangc_multi_target_compilation(self) -> None:
        slangc = shutil.which("slangc")
        if slangc is None:
            self.skipTest("slangc not on PATH")
        decoder = SCRIPT_DIR / "nnet_decoder.slang"
        with tempfile.TemporaryDirectory(prefix="nnet_slang_test_") as td:
            out_dir = Path(td)
            targets = [
                ([slangc, str(decoder), "-target", "metal", "-capability", "metallib_3_2", "-o", str(out_dir / "dec.metal")], out_dir / "dec.metal"),
                ([slangc, str(decoder), "-target", "hlsl", "-profile", "sm_6_6", "-entry", "cs_nnet_eval_int8_dp4a", "-stage", "compute", "-o", str(out_dir / "dec.hlsl")], out_dir / "dec.hlsl"),
                ([slangc, str(decoder), "-target", "spirv", "-o", str(out_dir / "dec.spv")], out_dir / "dec.spv"),
            ]
            for cmd, out_path in targets:
                res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                self.assertEqual(res.returncode, 0, f"Command failed: {' '.join(cmd)}\n{res.stderr}")
                self.assertTrue(out_path.exists() and out_path.stat().st_size > 0)
            hlsl_txt = (out_dir / "dec.hlsl").read_text(encoding="utf-8")
            self.assertIn("dot4add_i8packed", hlsl_txt)

    def test_hygiene_loc_no_hardcoded_users_no_binaries(self) -> None:
        for p in sorted(SCRIPT_DIR.iterdir()):
            if not p.is_file():
                continue
            self.assertNotIn(p.suffix.lower(), {".png", ".jpg", ".nnet", ".bin", ".metallib", ".air", ".spv"})
            txt = p.read_text(encoding="utf-8")
            lines = txt.splitlines()
            self.assertLessEqual(len(lines), 450, f"{p.name} exceeds 450 LOC ({len(lines)})")
            forbidden = "/" + "Users/"
            self.assertNotIn(forbidden, txt, f"Hardcoded home path in {p.name}")
        pipe_file = SCRIPT_DIR / "granite_basalt_nnet.mat.pipe"
        self.assertTrue(pipe_file.exists())
        self.assertLess(pipe_file.stat().st_size, 1024)


if __name__ == "__main__":
    unittest.main(verbosity=2)
