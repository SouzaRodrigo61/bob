#!/usr/bin/env python3
"""Test suite for Plumb MatDetail-MLP (Degrau 2: .slang + .mat.nn + mat_pipe)."""
from __future__ import annotations

import ctypes
import math
import platform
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
CATALOG_DIR = MAT_PIPE_DIR / "catalog"
SLANG_FILE = MAT_NEURAL_DIR / "mat_neural_residual.slang"

for p in (str(MAT_NEURAL_DIR), str(MAT_PIPE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import mat_nn_format as mnf  # noqa: E402
import mat_pipe  # noqa: E402
import train_mat_detail as tmd  # noqa: E402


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


class TestMatNeuralResidual(unittest.TestCase):
    def test_mat_nn_pack_unpack_and_crc32(self) -> None:
        rw = [0.05 * math.sin(i * 0.7) for i in range(mnf.RELIEF_PARAMS)]
        ow = [0.04 * math.cos(i * 0.9) for i in range(mnf.OPTICS_PARAMS)]
        blob = mnf.pack_mat_nn(rw, ow, siren_w0=6.0, default_strength=0.85, default_mip_fade=0.45, mat_id=0.15)
        self.assertEqual(len(blob), mnf.BUNDLE_BYTES)
        self.assertLessEqual(len(blob), mnf.MN_MAX_BUNDLE_BYTES)
        b = mnf.unpack_mat_nn(blob)
        self.assertEqual(b.version, mnf.MN_VERSION)
        self.assertEqual(b.total_params, mnf.TOTAL_PARAMS)
        self.assertAlmostEqual(b.siren_w0, 6.0, places=4)
        self.assertAlmostEqual(b.mat_id, 0.15, places=4)
        # Corrupt byte -> CRC32 failure
        bad = bytearray(blob)
        bad[-10] ^= 0xFF
        with self.assertRaises(ValueError):
            mnf.unpack_mat_nn(bytes(bad))
        # Bad magic -> failure
        bad_m = b"XXXX" + blob[4:]
        with self.assertRaises(ValueError):
            mnf.unpack_mat_nn(bad_m)

    def test_pilot_weights_exist_valid_and_under_64kb(self) -> None:
        for fname in ("wood_oak_detail.mat.nn", "brick_wall_detail.mat.nn"):
            p = MAT_NEURAL_DIR / "weights" / fname
            self.assertTrue(p.is_file(), f"Missing pilot bundle: {p}")
            sz = p.stat().st_size
            self.assertLessEqual(sz, 65536, f"{fname} exceeds 64 KB: {sz} B")
            b = mnf.load_mat_nn(p)
            self.assertEqual(b.total_params, mnf.TOTAL_PARAMS)
            self.assertTrue(all(math.isfinite(w) for w in b.relief_weights + b.optics_weights))

    def test_slang_5_targets_and_cpu_parity(self) -> None:
        slangc = _find_slangc()
        self.assertTrue(Path(slangc).is_file(), f"slangc not found: {slangc}")
        with tempfile.TemporaryDirectory(prefix="bob-mat-nn-test-") as td:
            tdir = Path(td)
            ext = ".dll" if platform.system() == "Windows" else ".dylib"
            targets = [
                ("metal", [], tdir / "out.metal"),
                ("spirv", ["-profile", "spirv_1_5"], tdir / "out.spv"),
                ("hlsl", ["-profile", "sm_6_0"], tdir / "out.hlsl"),
                ("shader-sharedlib", [], tdir / f"out{ext}"),
            ]
            for tgt, extra, outp in targets:
                r = subprocess.run(
                    [slangc, str(SLANG_FILE), "-target", tgt, *extra, "-entry", "cs_mat_neural_eval", "-stage", "compute", "-o", str(outp)],
                    capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(r.returncode, 0, f"slangc {tgt} failed:\n{r.stderr}")
                self.assertGreater(outp.stat().st_size, 0)
            if platform.system() == "Darwin":
                air = tdir / "out.air"
                r = subprocess.run(
                    ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(tdir / "out.metal"), "-o", str(air)],
                    capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(r.returncode, 0, f"Metal AIR failed:\n{r.stderr}")
                self.assertGreater(air.stat().st_size, 0)

            # Verify CPU sharedlib matches mat_nn_format CPU evaluator + mip attenuation + non-periodicity
            wood_path = MAT_NEURAL_DIR / "weights" / "wood_oak_detail.mat.nn"
            blob = wood_path.read_bytes()
            bundle = mnf.unpack_mat_nn(blob)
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
            fn = ctypes.CDLL(str(tdir / f"out{ext}")).cs_mat_neural_eval
            fn.argtypes = [ctypes.POINTER(_ComputeVaryingInput), ctypes.POINTER(_EvalEP), ctypes.c_void_p]
            varying = _ComputeVaryingInput(_UInt3(0, 0, 0), _UInt3(1, 1, 1))
            fn(ctypes.byref(varying), ctypes.byref(ep), None)

            ref0 = mnf.eval_micro_relief_cpu(bundle, (0.25, 0.35), 0.1, 0.0, 0.15, 0.55, 0.85, 0.45)
            op0 = mnf.eval_optics_brdf_cpu(bundle, 0.35, 0.65, 0.2, 0.55, 0.35, 0.85)
            self.assertAlmostEqual(rs[0].delta_alb_rough.x, ref0["delta_albedo"][0], delta=2e-3)
            self.assertAlmostEqual(rs[0].delta_nxy_ao_sh.x, ref0["delta_normal_xy"][0], delta=2e-3)
            self.assertAlmostEqual(rs[0].delta_nxy_ao_sh.w, op0["delta_sheen"], delta=2e-3)
            # Mip attenuation: lod=4 must have strictly smaller residual norm than lod=0
            n0 = abs(rs[0].delta_alb_rough.x) + abs(rs[0].delta_nxy_ao_sh.x) + abs(rs[0].delta_nxy_ao_sh.z)
            n1 = abs(rs[1].delta_alb_rough.x) + abs(rs[1].delta_nxy_ao_sh.x) + abs(rs[1].delta_nxy_ao_sh.z)
            self.assertLess(n1, n0 * 0.35, "mip_lod=4.0 must attenuate micro-relief residual")
            # Non-periodicity: uv=(1.25, 1.35) must differ from uv=(0.25, 0.35)
            diff_np = abs(rs[0].delta_alb_rough.x - rs[2].delta_alb_rough.x) + abs(rs[0].delta_nxy_ao_sh.x - rs[2].delta_nxy_ao_sh.x)
            self.assertGreater(diff_np, 1e-4, "MicroRelief-MLP must break unit-tile periodicity")

    def test_mat_pipe_neural_detail_and_backwards_compat(self) -> None:
        # Catalog .mat.pipe recipes remain valid: non-neural stay None (>= 50), neural point to existing .mat.nn
        catalog_files = sorted(CATALOG_DIR.rglob("*.mat.pipe"))
        self.assertGreaterEqual(len(catalog_files), 60)
        none_count = 0
        for f in catalog_files:
            c = mat_pipe.validate_recipe(mat_pipe.parse_mat_pipe(f.read_text(encoding="utf-8")))
            nd = c["neural_detail"]
            if nd is None:
                none_count += 1
            else:
                wpath = Path(nd["weights"])
                if not wpath.is_absolute():
                    wpath = (SURFACE_POC_DIR / wpath).resolve()
                self.assertTrue(wpath.is_file(), f"Missing .mat.nn weight referenced by {f.name}: {wpath}")
                self.assertLessEqual(wpath.stat().st_size, 65536)
        self.assertGreaterEqual(none_count, 50)

        # New neural_detail directive parses, validates, and stays < 1 KB
        recipe_txt = (
            'material("oak_neural_pilot")\n'
            '  |> base("wood", tint=#af7a52, scale=1.000, rough_bias=0.009, seed=77)\n'
            '  |> neural_detail(weights="mat-neural/weights/wood_oak_detail.mat.nn", strength=0.85, mip_fade=0.45)\n'
        )
        self.assertLess(len(recipe_txt.encode("utf-8")), 1024)
        c = mat_pipe.validate_recipe(mat_pipe.parse_mat_pipe(recipe_txt))
        self.assertIsNotNone(c["neural_detail"])
        self.assertEqual(c["neural_detail"]["weights"], "mat-neural/weights/wood_oak_detail.mat.nn")
        self.assertAlmostEqual(c["neural_detail"]["strength"], 0.85, places=4)
        # Invalid weights extension rejected
        bad_txt = 'material("bad")\n  |> base("wood")\n  |> neural_detail(weights="foo.png", strength=0.5)\n'
        with self.assertRaises(ValueError):
            mat_pipe.validate_recipe(mat_pipe.parse_mat_pipe(bad_txt))

    def test_trainer_smoke_and_hygiene(self) -> None:
        ref = Path.home() / ".cache" / "bob-refs" / "patterns" / "ref_wood_oak_macro.jpg"
        if ref.is_file():
            with tempfile.TemporaryDirectory(prefix="bob-mat-nn-train-") as td:
                outp = Path(td) / "smoke.mat.nn"
                info = tmd.train_mat_detail("wood", ref, outp, grid_n=16, steps=25, seed=11)
                self.assertTrue(outp.is_file())
                self.assertLessEqual(info["bytes"], 65536)
                self.assertLess(info["optics_loss"]["final"], info["optics_loss"]["initial"])
        # Zero PNGs in mat-neural/ and all files <= 450 LOC
        self.assertEqual(list(MAT_NEURAL_DIR.rglob("*.png")), [])
        for f in (*MAT_NEURAL_DIR.glob("*.py"), *MAT_NEURAL_DIR.glob("*.slang"), MAT_PIPE_DIR / "mat_pipe.py", MAT_PIPE_DIR / "mat_cook.py"):
            loc = len(f.read_text(encoding="utf-8").splitlines())
            self.assertLessEqual(loc, 450, f"{f.name} exceeds 450 LOC ({loc})")


if __name__ == "__main__":
    unittest.main()
