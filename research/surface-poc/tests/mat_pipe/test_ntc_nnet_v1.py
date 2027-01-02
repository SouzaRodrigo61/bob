#!/usr/bin/env python3
"""Test suite for NTC .nnet v1 (4-level Block-16 INT8 Pyramid + 16->32->32->8 Residual MLP)."""
from __future__ import annotations

import ctypes, json, math, platform, re, shutil, struct, subprocess, sys, tempfile, unittest, zlib
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
SURFACE_POC_DIR = TESTS_DIR.parent.parent
MAT_NEURAL_DIR = SURFACE_POC_DIR / "mat-neural"
MAT_PIPE_DIR = SURFACE_POC_DIR / "mat_pipe"
SLANG_FILE = MAT_NEURAL_DIR / "nnet_ntc_v1_decoder.slang"
TRAIN_CPP = MAT_NEURAL_DIR / "mat_ntc_train.cpp"
PILOT_NNET = MAT_NEURAL_DIR / "weights" / "forest_floor_leaf_litter_ntc.nnet"
PILOT_RECIPE = MAT_PIPE_DIR / "catalog" / "biomes" / "solo_floresta_outono.mat.pipe"
DIRT_GRAVEL_NNET = MAT_NEURAL_DIR / "weights" / "dirt_gravel_ntc.nnet"
DIRT_GRAVEL_RECIPE = MAT_PIPE_DIR / "catalog" / "biomes" / "estrada_cascalho_seca.mat.pipe"
DRY_SAND_NNET = MAT_NEURAL_DIR / "weights" / "dry_sand_dune_ntc.nnet"
DRY_SAND_RECIPE = MAT_PIPE_DIR / "catalog" / "biomes" / "duna_areia_deserto.mat.pipe"
ALPINE_SNOW_NNET = MAT_NEURAL_DIR / "weights" / "alpine_snow_ntc.nnet"
ALPINE_SNOW_RECIPE = MAT_PIPE_DIR / "catalog" / "biomes" / "neve_alpina_pegadas.mat.pipe"
MOSS_GROUNDCOVER_NNET = MAT_NEURAL_DIR / "weights" / "moss_groundcover_ntc.nnet"
MOSS_GROUNDCOVER_RECIPE = MAT_PIPE_DIR / "catalog" / "biomes" / "tapete_musgo_floresta.mat.pipe"
NTC_ASSETS = [
    (PILOT_NNET, PILOT_RECIPE),
    (DIRT_GRAVEL_NNET, DIRT_GRAVEL_RECIPE),
    (DRY_SAND_NNET, DRY_SAND_RECIPE),
    (ALPINE_SNOW_NNET, ALPINE_SNOW_RECIPE),
    (MOSS_GROUNDCOVER_NNET, MOSS_GROUNDCOVER_RECIPE),
]

if str(MAT_PIPE_DIR) not in sys.path:
    sys.path.insert(0, str(MAT_PIPE_DIR))
import mat_pipe  # noqa: E402


class _UInt3(ctypes.Structure):
    _fields_ = [("x", ctypes.c_uint32), ("y", ctypes.c_uint32), ("z", ctypes.c_uint32)]
class _ComputeVaryingInput(ctypes.Structure):
    _fields_ = [("startGroupID", _UInt3), ("endGroupID", _UInt3)]
class _Float2(ctypes.Structure):
    _fields_ = [("x", ctypes.c_float), ("y", ctypes.c_float)]
class _Float4(ctypes.Structure):
    _fields_ = [("x", ctypes.c_float), ("y", ctypes.c_float), ("z", ctypes.c_float), ("w", ctypes.c_float)]
class _UInt4(ctypes.Structure):
    _fields_ = [("x", ctypes.c_uint32), ("y", ctypes.c_uint32), ("z", ctypes.c_uint32), ("w", ctypes.c_uint32)]
class _StructuredBuffer(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("count", ctypes.c_size_t)]
class _NtcDecodeParams(ctypes.Structure):
    _fields_ = [
        ("tileUvRect", _Float4), ("tileDims", _UInt4), ("pyrGrids", _UInt4),
        ("pyrQWordOffsets", _UInt4), ("pyrSWordOffsets", _UInt4),
        ("mlpQWordOffsets", _UInt4), ("mlpSWordOffsets", _UInt4), ("mlpExtraOffsets", _UInt4),
    ]
class _CpuEP(ctypes.Structure):
    _fields_ = [
        ("params", ctypes.c_void_p), ("ntcBlob", _StructuredBuffer), ("queries", _StructuredBuffer),
        ("outAlbedoRough", _StructuredBuffer), ("outNormalHeight", _StructuredBuffer), ("outAo", _StructuredBuffer),
    ]


def _find_slangc() -> str:
    return shutil.which("slangc") or str(Path.home() / ".local" / "bin" / "slangc")


def _parse_nnet_v1_header(blob: bytes) -> dict:
    if len(blob) < 64 or blob[:4] != b"ANET":
        raise ValueError("Invalid ANET magic")
    vals = struct.unpack_from("<15I", blob, 4)
    hdr = {
        "version": vals[0], "num_levels": vals[1],
        "pyr_grid": list(vals[2:6]), "pyr_channels": list(vals[6:10]),
        "dec_in": vals[10], "dec_hidden": vals[11], "dec_out": vals[12],
        "block_size": vals[13], "total_bytes": vals[14],
    }
    cur = 0
    pq, ps = [], []
    def push_b16(nel: int) -> tuple[int, int]:
        nonlocal cur
        qw = cur // 4; cur += nel; sw = cur // 4; cur += (nel // 16) * 2
        return qw, sw
    for g, c in zip(hdr["pyr_grid"], hdr["pyr_channels"]):
        q, s = push_b16(g * g * c); pq.append(q); ps.append(s)
    qw1, sw1 = push_b16(hdr["dec_hidden"] * hdr["dec_in"])
    qw2, sw2 = push_b16(hdr["dec_hidden"] * hdr["dec_hidden"])
    qw3, sw3 = push_b16(hdr["dec_out"] * hdr["dec_hidden"])
    b1 = cur // 4; cur += hdr["dec_hidden"] * 2
    b2 = cur // 4; cur += hdr["dec_hidden"] * 2
    b3 = cur // 4; cur += hdr["dec_out"] * 2
    hdr["layout"] = {
        "pyr_q": pq, "pyr_s": ps, "mlp_q": [qw1, qw2, qw3, b1], "mlp_s": [sw1, sw2, sw3, b2],
        "b3": b3, "payload_bytes": cur,
    }
    return hdr


def _fp16_to_f32(h: int) -> float:
    return struct.unpack("<e", struct.pack("<H", h))[0]


def _decode_cpu_ref(blob: bytes, u: float, v: float) -> tuple[list[float], list[float], float]:
    hdr = _parse_nnet_v1_header(blob)
    pay = blob[64:]; lay = hdr["layout"]
    def fetch_el(qw: int, sw: int, idx: int) -> float:
        q = struct.unpack_from("<b", pay, qw * 4 + idx)[0]
        s = _fp16_to_f32(struct.unpack_from("<H", pay, sw * 4 + (idx >> 4) * 2)[0])
        return q * s
    z: list[float] = []
    for l in range(4):
        g, c = hdr["pyr_grid"][l], hdr["pyr_channels"][l]
        fx = min(max(u * g - 0.5, 0.0), g - 1.0); fy = min(max(v * g - 0.5, 0.0), g - 1.0)
        x0, y0 = min(int(math.floor(fx)), g - 1), min(int(math.floor(fy)), g - 1)
        x1, y1 = min(x0 + 1, g - 1), min(y0 + 1, g - 1)
        wx, wy = fx - x0, fy - y0
        ws = [(1 - wx) * (1 - wy), wx * (1 - wy), (1 - wx) * wy, wx * wy]
        idxs = [(y0 * g + x0) * c, (y0 * g + x1) * c, (y1 * g + x0) * c, (y1 * g + x1) * c]
        for ch in range(c):
            z.append(sum(w * fetch_el(lay["pyr_q"][l], lay["pyr_s"][l], bi + ch) for w, bi in zip(ws, idxs)))
    def deq_mat(qw: int, sw: int, n: int) -> list[float]:
        return [fetch_el(qw, sw, i) for i in range(n)]
    def deq_vec(wo: int, n: int) -> list[float]:
        return [_fp16_to_f32(struct.unpack_from("<H", pay, wo * 4 + i * 2)[0]) for i in range(n)]
    w1, w2, w3 = deq_mat(lay["mlp_q"][0], lay["mlp_s"][0], 512), deq_mat(lay["mlp_q"][1], lay["mlp_s"][1], 1024), deq_mat(lay["mlp_q"][2], lay["mlp_s"][2], 256)
    b1, b2, b3 = deq_vec(lay["mlp_q"][3], 32), deq_vec(lay["mlp_s"][3], 32), deq_vec(lay["b3"], 8)
    sig = lambda x: 1.0 / (1.0 + math.exp(-x))
    silu = lambda x: x * sig(x)
    h1 = [silu(b1[o] + sum(w1[o * 16 + k] * z[k] for k in range(16))) for o in range(32)]
    h2 = [h1[o] + silu(b2[o] + sum(w2[o * 32 + k] * h1[k] for k in range(32))) for o in range(32)]
    raw = [b3[o] + sum(w3[o * 32 + k] * h2[k] for k in range(32)) for o in range(8)]
    alb = [0.92 * sig(raw[c]) for c in range(3)]
    nx, ny = 0.96 * math.tanh(raw[3]), 0.96 * math.tanh(raw[4])
    nz = math.sqrt(max(1e-4, 1.0 - nx * nx - ny * ny))
    inv_l = 1.0 / math.sqrt(nx * nx + ny * ny + nz * nz)
    return alb + [0.04 + 0.96 * sig(raw[5])], [nx * inv_l, ny * inv_l, nz * inv_l, sig(raw[6])], sig(raw[7])


class TestNtcNnetV1(unittest.TestCase):
    def test_zero_if_and_code_hygiene(self) -> None:
        src = SLANG_FILE.read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b", src, re.MULTILINE))
        self.assertIn("groupshared", src)
        self.assertIn("GroupMemoryBarrierWithGroupSync", src)
        self.assertLessEqual(len(src.splitlines()), 350)
        self.assertLessEqual(len(TRAIN_CPP.read_text(encoding="utf-8").splitlines()), 450)
        self.assertLessEqual(len((MAT_PIPE_DIR / "mat_pipe.py").read_text(encoding="utf-8").splitlines()), 450)
        self.assertLessEqual(len((MAT_PIPE_DIR / "mat_cook.py").read_text(encoding="utf-8").splitlines()), 450)
        for _, recipe in NTC_ASSETS:
            self.assertLess(recipe.stat().st_size, 1024)
        self.assertEqual(list(MAT_NEURAL_DIR.rglob("*.png")), [])

    def test_pilot_nnet_v1_header_size_finite_and_crc32(self) -> None:
        for nnet_path, recipe_path in NTC_ASSETS:
            with self.subTest(asset=nnet_path.name):
                self.assertTrue(nnet_path.is_file(), f"Missing {nnet_path}")
                blob = nnet_path.read_bytes()
                self.assertLessEqual(len(blob), 250 * 1024)
                hdr = _parse_nnet_v1_header(blob)
                self.assertEqual(hdr["version"], 1)
                self.assertEqual(hdr["num_levels"], 4)
                self.assertEqual(hdr["pyr_channels"], [2, 4, 4, 6])
                self.assertEqual((hdr["dec_in"], hdr["dec_hidden"], hdr["dec_out"], hdr["block_size"]), (16, 32, 8, 16))
                self.assertEqual(hdr["total_bytes"], len(blob))
                self.assertEqual(64 + hdr["layout"]["payload_bytes"], len(blob))
                self.assertGreater(zlib.crc32(blob) & 0xFFFFFFFF, 0)
                c = mat_pipe.validate_recipe(mat_pipe.parse_mat_pipe(recipe_path.read_text(encoding="utf-8")))
                self.assertEqual(c["ntc_material"]["format"], "anet_ntc_v1")

    def test_five_target_slangc_and_cpu_sharedlib_parity(self) -> None:
        slangc = _find_slangc()
        self.assertTrue(Path(slangc).is_file())
        with tempfile.TemporaryDirectory(prefix="bob-ntc-v1-") as td:
            tdir = Path(td); ext = ".dll" if platform.system() == "Windows" else ".dylib"
            targets = [
                ("metal", ["-capability", "metallib_3_2"], "cs_ntc_decode_tile", tdir / "out.metal"),
                ("hlsl", ["-profile", "sm_6_6"], "cs_ntc_decode_tile", tdir / "out.hlsl"),
                ("spirv", ["-profile", "spirv_1_5"], "cs_ntc_decode_tile", tdir / "out.spv"),
                ("shader-sharedlib", [], "cs_ntc_eval_cpu", tdir / f"out{ext}"),
            ]
            for tgt, extra, entry, outp in targets:
                r = subprocess.run([slangc, str(SLANG_FILE), "-target", tgt, *extra, "-entry", entry, "-stage", "compute", "-o", str(outp)], capture_output=True, text=True, timeout=30)
                self.assertEqual(r.returncode, 0, f"slangc {tgt} failed:\n{r.stderr}")
                self.assertGreater(outp.stat().st_size, 0)
            if platform.system() == "Darwin":
                r = subprocess.run(["xcrun", "-sdk", "macosx", "metal", "-std=metal3.2", "-O2", "-c", str(tdir / "out.metal"), "-o", str(tdir / "out.air")], capture_output=True, text=True, timeout=30)
                self.assertEqual(r.returncode, 0, f"Metal 3.2 AIR failed:\n{r.stderr}")

            fn = ctypes.CDLL(str(tdir / f"out{ext}")).cs_ntc_eval_cpu
            fn.argtypes = [ctypes.POINTER(_ComputeVaryingInput), ctypes.POINTER(_CpuEP), ctypes.c_void_p]
            uvs = [(0.13, 0.27), (0.50, 0.50), (0.87, 0.71)]
            q_arr = (_Float2 * len(uvs))(*(_Float2(u, v) for u, v in uvs))
            for nnet_path, _ in NTC_ASSETS:
                blob = nnet_path.read_bytes(); hdr = _parse_nnet_v1_header(blob); lay = hdr["layout"]
                pay_words = (ctypes.c_uint32 * (len(blob[64:]) // 4)).from_buffer_copy(blob[64:])
                o_ar, o_nh, o_ao = (_Float4 * len(uvs))(), (_Float4 * len(uvs))(), (ctypes.c_float * len(uvs))()
                params = _NtcDecodeParams(
                    _Float4(0, 0, 1, 1), _UInt4(16, 16, 0, 0), _UInt4(*hdr["pyr_grid"]),
                    _UInt4(*lay["pyr_q"]), _UInt4(*lay["pyr_s"]), _UInt4(*lay["mlp_q"]), _UInt4(*lay["mlp_s"]),
                    _UInt4(lay["b3"], len(uvs), 0, 0),
                )
                ep = _CpuEP(
                    ctypes.cast(ctypes.byref(params), ctypes.c_void_p),
                    _StructuredBuffer(ctypes.cast(pay_words, ctypes.c_void_p), len(pay_words)),
                    _StructuredBuffer(ctypes.cast(q_arr, ctypes.c_void_p), len(uvs)),
                    _StructuredBuffer(ctypes.cast(o_ar, ctypes.c_void_p), len(uvs)),
                    _StructuredBuffer(ctypes.cast(o_nh, ctypes.c_void_p), len(uvs)),
                    _StructuredBuffer(ctypes.cast(o_ao, ctypes.c_void_p), len(uvs)),
                )
                fn(ctypes.byref(_ComputeVaryingInput(_UInt3(0, 0, 0), _UInt3(len(uvs), 1, 1))), ctypes.byref(ep), None)
                for i, (u, v) in enumerate(uvs):
                    ref_ar, ref_nh, ref_ao = _decode_cpu_ref(blob, u, v)
                    vals = [o_ar[i].x, o_ar[i].y, o_ar[i].z, o_ar[i].w, o_nh[i].x, o_nh[i].y, o_nh[i].z, o_nh[i].w, o_ao[i]]
                    self.assertTrue(all(math.isfinite(x) for x in vals))
                    self.assertAlmostEqual(o_ar[i].x, ref_ar[0], delta=1e-3)
                    self.assertAlmostEqual(o_ar[i].w, ref_ar[3], delta=1e-3)
                    self.assertAlmostEqual(o_nh[i].x, ref_nh[0], delta=1e-3)
                    self.assertAlmostEqual(o_ao[i], ref_ao, delta=1e-3)

    def test_cpp23_zero_warning_build_and_psnr_ge_34db(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bob-ntc-train-") as td:
            tdir = Path(td); exe = tdir / "mat_ntc_train"
            r = subprocess.run(["clang++", "-O3", "-std=c++23", "-Wall", "-Wextra", "-Werror", str(TRAIN_CPP), "-o", str(exe)], capture_output=True, text=True, timeout=30)
            self.assertEqual(r.returncode, 0, f"C++23 build failed:\n{r.stderr}")
            W = H = 64; pbr = tdir / "synth.pbr8"; buf = bytearray(struct.pack("<4I", 0x38524250, W, H, 8))
            for y in range(H):
                for x in range(W):
                    u, v = (x + 0.5) / W, (y + 0.5) / H
                    s = 0.5 + 0.25 * math.sin(6.283 * u) * math.cos(6.283 * v)
                    buf += struct.pack("<8f", 0.12 + 0.18 * s, 0.09 + 0.12 * s, 0.06 + 0.08 * s, 0.15 * math.cos(6.283 * u), 0.15 * math.sin(6.283 * v), 0.85, s, 0.65 + 0.25 * s)
            pbr.write_bytes(buf); out_nnet = tdir / "synth.nnet"
            tr = subprocess.run([str(exe), "--input", str(pbr), "--out", str(out_nnet), "--steps", "300", "--batch", "512", "--g0", "32"], capture_output=True, text=True, timeout=60)
            self.assertEqual(tr.returncode, 0, tr.stderr)
            m = json.loads(tr.stdout)
            self.assertEqual(m["nan_inf"], 0)
            self.assertGreaterEqual(m["psnr_mean_db"], 34.0)
            self.assertLessEqual(m["bytes"], 250 * 1024)


if __name__ == "__main__":
    unittest.main()
