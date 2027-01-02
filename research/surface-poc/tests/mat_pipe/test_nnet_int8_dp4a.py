#!/usr/bin/env python3
"""Test suite for Plumb .nnet Block-16 INT8 + groupshared + dp4a + Slang 0-#if runtime."""
from __future__ import annotations

import ctypes
import math
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
SURFACE_POC_DIR = TESTS_DIR.parent.parent
MAT_NEURAL_DIR = SURFACE_POC_DIR / "mat-neural"
MAT_PIPE_DIR = SURFACE_POC_DIR / "mat_pipe"
SLANG_FILE = MAT_NEURAL_DIR / "nnet_int8_decoder.slang"

for p in (str(MAT_NEURAL_DIR), str(MAT_PIPE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import mat_pipe  # noqa: E402
import nnet_format as nf  # noqa: E402
import mat_nnet_dataset as mnd  # noqa: E402


class _UInt3(ctypes.Structure):
    _fields_ = [("x", ctypes.c_uint32), ("y", ctypes.c_uint32), ("z", ctypes.c_uint32)]


class _ComputeVaryingInput(ctypes.Structure):
    _fields_ = [("startGroupID", _UInt3), ("endGroupID", _UInt3)]


class _Float4(ctypes.Structure):
    _fields_ = [("x", ctypes.c_float), ("y", ctypes.c_float), ("z", ctypes.c_float), ("w", ctypes.c_float)]


class _StructuredBuffer(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("count", ctypes.c_size_t)]


class _EvalArgs(ctypes.Structure):
    _fields_ = [
        ("count", ctypes.c_uint32), ("strength", ctypes.c_float), ("mip_fade", ctypes.c_float),
        ("mat_id", ctypes.c_float), ("sheen_id", ctypes.c_float),
        ("_p0", ctypes.c_float), ("_p1", ctypes.c_float), ("_p2", ctypes.c_float),
    ]


class _Query(ctypes.Structure):
    _fields_ = [("uv_h_mip", _Float4), ("nv_nl_ht_r", _Float4)]


class _Result(ctypes.Structure):
    _fields_ = [("delta_alb_rough", _Float4), ("delta_nxy_ao_sh", _Float4), ("delta_spec_pad", _Float4)]


class _EvalEP(ctypes.Structure):
    _fields_ = [
        ("args", ctypes.c_void_p),
        ("nn_buf", _StructuredBuffer),
        ("queries", _StructuredBuffer),
        ("results", _StructuredBuffer),
    ]


def _find_slangc() -> str:
    return shutil.which("slangc") or str(Path.home() / ".local" / "bin" / "slangc")


class TestNnetInt8Dp4a(unittest.TestCase):
    def test_zero_preprocessor_conditionals_and_hygiene(self) -> None:
        src = SLANG_FILE.read_text(encoding="utf-8")
        self.assertIsNone(
            re.search(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b", src, re.MULTILINE),
            "nnet_int8_decoder.slang must contain ZERO #if/#ifdef/#ifndef/#elif directives",
        )
        self.assertIn("groupshared", src)
        self.assertIn("GroupMemoryBarrierWithGroupSync", src)
        self.assertIn("dot4add_i8packed", src)
        self.assertLessEqual(len(src.splitlines()), 320)
        self.assertLessEqual(len((MAT_NEURAL_DIR / "nnet_format.py").read_text(encoding="utf-8").splitlines()), 280)
        for f in (MAT_NEURAL_DIR / "mat_nnet_train.cpp", MAT_NEURAL_DIR / "mat_nnet_dataset.py", MAT_PIPE_DIR / "mat_pipe.py", MAT_PIPE_DIR / "mat_cook.py"):
            self.assertLessEqual(len(f.read_text(encoding="utf-8").splitlines()), 450, f"{f.name} > 450 LOC")
        self.assertEqual(list(MAT_NEURAL_DIR.rglob("*.png")), [])

    def test_block16_int8_pack_unpack_and_crc32(self) -> None:
        w_in = [0.05 * math.sin(i * 0.7) for i in range(nf.D_H * nf.D_IN)]
        b_in = [0.01 * math.cos(i) for i in range(nf.D_H)]
        w_lp = [0.04 * math.sin(i * 0.3) for i in range(nf.D_H * nf.D_H)]
        ln_g = [[1.0] * nf.D_H for _ in range(nf.MAX_K)]
        ln_b = [[0.0] * nf.D_H for _ in range(nf.MAX_K)]
        b_lp = [[0.0] * nf.D_H for _ in range(nf.MAX_K)]
        w_ou = [0.03 * math.cos(i * 0.5) for i in range(nf.D_OUT * nf.D_H)]
        b_ou = [0.0] * nf.D_OUT
        opt = [0.04 * math.sin(i * 0.9) for i in range(nf.OPTICS_PARAMS)]
        blob = nf.pack_nnet(w_in, b_in, w_lp, ln_g, ln_b, b_lp, w_ou, b_ou, opt, loop_k=3, mat_id=0.15)
        self.assertEqual(len(blob), nf.BUNDLE_BYTES)
        self.assertLessEqual(len(blob), nf.NNET_MAX_BUNDLE_BYTES)
        # Exact Block-16 compression: 18 B / 64 B -> 71.875% reduction vs FP32
        self.assertAlmostEqual((1.0 - (nf.NUM_BLOCKS * 18) / (nf.TOTAL_WEIGHTS * 4)) * 100.0, 71.875, places=3)
        b = nf.unpack_nnet(blob)
        self.assertEqual(b.version, nf.NNET_VERSION)
        self.assertEqual(b.loop_k, 3)
        self.assertAlmostEqual(b.mat_id, 0.15, places=4)
        # Corrupt byte -> CRC32 error
        bad = bytearray(blob)
        bad[-12] ^= 0xFF
        with self.assertRaises(ValueError):
            nf.unpack_nnet(bytes(bad))
        with self.assertRaises(ValueError):
            nf.unpack_nnet(b"XXXX" + blob[4:])

    def test_pilot_nnet_weights_valid_and_under_16kb(self) -> None:
        for fname in ("wood_oak_detail.nnet", "brick_wall_detail.nnet"):
            p = MAT_NEURAL_DIR / "weights" / fname
            self.assertTrue(p.is_file(), f"Missing pilot .nnet bundle: {p}")
            self.assertLessEqual(p.stat().st_size, 16384, f"{fname} exceeds 16 KB")
            b = nf.load_nnet(p)
            self.assertIn(b.loop_k, (2, 3))
            all_f = b.scales + b.b_in + b.b_out + b.optics_weights + [v for row in (b.ln_gamma + b.ln_beta + b.b_loop) for v in row]
            self.assertTrue(all(math.isfinite(v) for v in all_f), f"NaN/Inf in {fname}")

    def test_slang_targets_and_cpu_dp4a_parity(self) -> None:
        slangc = _find_slangc()
        self.assertTrue(Path(slangc).is_file(), f"slangc not found: {slangc}")
        with tempfile.TemporaryDirectory(prefix="bob-nnet-test-") as td:
            tdir = Path(td)
            ext = ".dll" if platform.system() == "Windows" else ".dylib"
            targets = [
                ("metal", ["-capability", "metallib_3_2"], "cs_nnet_eval", tdir / "out.metal"),
                ("hlsl", ["-profile", "sm_6_6"], "cs_nnet_eval", tdir / "out.hlsl"),
                ("spirv", ["-profile", "spirv_1_5"], "cs_nnet_eval", tdir / "out.spv"),
                ("shader-sharedlib", [], "cs_nnet_eval_cpu", tdir / f"out{ext}"),
            ]
            for tgt, extra, entry, outp in targets:
                r = subprocess.run(
                    [slangc, str(SLANG_FILE), "-target", tgt, *extra, "-entry", entry, "-stage", "compute", "-o", str(outp)],
                    capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(r.returncode, 0, f"slangc {tgt} failed:\n{r.stderr}")
                self.assertGreater(outp.stat().st_size, 0)
            if platform.system() == "Darwin":
                air = tdir / "out.air"
                r = subprocess.run(
                    ["xcrun", "-sdk", "macosx", "metal", "-std=metal3.2", "-O2", "-c", str(tdir / "out.metal"), "-o", str(air)],
                    capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(r.returncode, 0, f"Metal 3.2 AIR failed:\n{r.stderr}")
                self.assertGreater(air.stat().st_size, 0)

            # Deterministic CPU sharedlib parity vs Python nnet_format dp4a evaluator
            blob = (MAT_NEURAL_DIR / "weights" / "wood_oak_detail.nnet").read_bytes()
            bundle = nf.unpack_nnet(blob)
            cb_buf = (ctypes.c_uint32 * (len(blob) // 4)).from_buffer_copy(blob)
            qs = (_Query * 3)(
                _Query(_Float4(0.25, 0.35, 0.1, 0.0), _Float4(0.35, 0.65, 0.2, 0.55)),
                _Query(_Float4(0.25, 0.35, 0.1, 4.0), _Float4(0.35, 0.65, 0.2, 0.55)),
                _Query(_Float4(1.25, 1.35, 0.1, 0.0), _Float4(0.35, 0.65, 0.2, 0.55)),
            )
            rs = (_Result * 3)()
            args = _EvalArgs(3, 0.85, 0.45, 0.15, 0.35, 0.0, 0.0, 0.0)
            ep = _EvalEP(
                ctypes.cast(ctypes.byref(args), ctypes.c_void_p),
                _StructuredBuffer(ctypes.cast(cb_buf, ctypes.c_void_p), len(blob) // 4),
                _StructuredBuffer(ctypes.cast(qs, ctypes.c_void_p), 3),
                _StructuredBuffer(ctypes.cast(rs, ctypes.c_void_p), 3),
            )
            fn = ctypes.CDLL(str(tdir / f"out{ext}")).cs_nnet_eval_cpu
            fn.argtypes = [ctypes.POINTER(_ComputeVaryingInput), ctypes.POINTER(_EvalEP), ctypes.c_void_p]
            varying = _ComputeVaryingInput(_UInt3(0, 0, 0), _UInt3(1, 1, 1))
            fn(ctypes.byref(varying), ctypes.byref(ep), None)

            ref0 = nf.eval_nnet_micro_relief_cpu(bundle, (0.25, 0.35), 0.1, 0.0, 0.15, 0.55, 0.85, 0.45)
            op0 = nf.eval_nnet_optics_cpu(bundle, 0.35, 0.65, 0.2, 0.55, 0.35, 0.85)
            self.assertAlmostEqual(rs[0].delta_alb_rough.x, ref0["delta_albedo"][0], delta=2e-3)
            self.assertAlmostEqual(rs[0].delta_nxy_ao_sh.x, ref0["delta_normal_xy"][0], delta=2e-3)
            self.assertAlmostEqual(rs[0].delta_nxy_ao_sh.w, op0["delta_sheen"], delta=2e-3)
            n0 = abs(rs[0].delta_alb_rough.x) + abs(rs[0].delta_nxy_ao_sh.x) + abs(rs[0].delta_nxy_ao_sh.z)
            n1 = abs(rs[1].delta_alb_rough.x) + abs(rs[1].delta_nxy_ao_sh.x) + abs(rs[1].delta_nxy_ao_sh.z)
            self.assertLess(n1, n0 * 0.35, "mip_lod=4.0 must attenuate micro-relief residual")
            diff_np = abs(rs[0].delta_alb_rough.x - rs[2].delta_alb_rough.x) + abs(rs[0].delta_nxy_ao_sh.x - rs[2].delta_nxy_ao_sh.x)
            self.assertGreater(diff_np, 1e-4, "Looped Residual MLP must break unit-tile periodicity")

    def test_mat_pipe_accepts_nnet_and_trainer_qat_rmse(self) -> None:
        recipe_txt = (
            'material("oak_nnet_pilot")\n'
            '  |> base("wood", tint=#af7a52, scale=1.000, rough_bias=0.009, seed=77)\n'
            '  |> neural_detail(weights="mat-neural/weights/wood_oak_detail.nnet", strength=0.85, mip_fade=0.45)\n'
        )
        self.assertLess(len(recipe_txt.encode("utf-8")), 1024)
        c = mat_pipe.validate_recipe(mat_pipe.parse_mat_pipe(recipe_txt))
        self.assertEqual(c["neural_detail"]["weights"], "mat-neural/weights/wood_oak_detail.nnet")
        ref = Path.home() / ".cache" / "bob-refs" / "patterns" / "ref_wood_oak_macro.jpg"
        if ref.is_file():
            with tempfile.TemporaryDirectory(prefix="bob-nnet-train-") as td:
                outp = Path(td) / "smoke.nnet"
                info = mnd.train_mat_nnet("wood", ref, outp, grid_n=16, steps=20, seed=11, loop_k=2)
                self.assertTrue(outp.is_file())
                self.assertLessEqual(info["bytes"], 16384)
                self.assertLessEqual(info["quant_rmse_vs_fp32"], 0.01)


if __name__ == "__main__":
    unittest.main()
