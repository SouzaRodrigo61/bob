"""R02 Terrain Procedural PBR Materials regression & contract test suite.

Verifies:
1. `stdlib/materials/r02_terrain_pbr.pipe` emits 0 top-level parts (pure `def` macros).
2. All 5 R02 materials (`r02_dirt_road`, `r02_olive_meadow`, `r02_stratified_granite`,
   `r02_dry_crater`, `r02_alpine_snow_rock`) render distinctly and deterministically
   (same seed -> byte-identical GLB + PNG; different seed -> distinct output).
3. `bump=0` vs `bump=1` raking-light normal relief delta across all 5 materials.
4. `207_r02_materials_showcase.pipe` evaluates cleanly (`z0=0`), renders non-flat,
   and exports `--compact` GLB with `check_glb == 0`, RGB `ct=2` normal maps, and
   grayscale `ct=0` roughness maps.
5. Strict Green Zone invariant: zero modifications under `src/`.
"""
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

from check_glb import check as check_glb

ROOT = Path(__file__).resolve().parents[1]
BOB = Path(os.environ.get("BOB", ROOT / "target" / "bob-metal")).resolve()
STDLIB = ROOT / "stdlib" / "materials" / "r02_terrain_pbr.pipe"
CASE_207 = Path(__file__).resolve().parent / "cases" / "207_r02_materials_showcase.pipe"

sys.path.insert(0, str(ROOT / "tools" / "foliage"))
from bake_impostor import read_png_rgba

R02_MATERIALS = [
    ("r02_dirt_road", 201),
    ("r02_olive_meadow", 202),
    ("r02_stratified_granite", 203),
    ("r02_dry_crater", 204),
    ("r02_alpine_snow_rock", 205),
]


def parse_glb(raw: bytes):
    jlen = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    off = 20 + jlen
    blen = struct.unpack_from("<I", raw, off)[0]
    bin_ = raw[off + 8 : off + 8 + blen]
    return doc, bin_


def png_ihdr(data: bytes):
    assert data.startswith(b"\x89PNG\r\n\x1a\n"), "not a PNG"
    w, h, bd, ct = struct.unpack_from(">IIBB", data, 16)
    return w, h, bd, ct


def rgb_bytes(png_path: Path):
    w, h, rgba = read_png_rgba(png_path.read_bytes())
    rgb = bytearray(w * h * 3)
    rgb[0::3] = rgba[0::4]
    rgb[1::3] = rgba[1::4]
    rgb[2::3] = rgba[2::4]
    return w, h, bytes(rgb)


def mae_rgb(a: bytes, b: bytes) -> float:
    return sum(abs(x - y) for x, y in zip(a, b)) / max(1, len(a))


def mean_std_luma(rgb: bytes):
    vals = [0.2126 * rgb[i] + 0.7152 * rgb[i + 1] + 0.0722 * rgb[i + 2] for i in range(0, len(rgb), 3)]
    mean = sum(vals) / max(1, len(vals))
    std = math.sqrt(sum((v - mean) ** 2 for v in vals) / max(1, len(vals)))
    return mean, std


class R02MaterialsTests(unittest.TestCase):
    def run_bob(self, *args, script=None, cwd=None):
        return subprocess.run(
            [str(BOB), *args],
            input=script,
            text=True,
            capture_output=True,
            cwd=cwd or ROOT,
            timeout=120,
        )

    def test_stdlib_zero_parts(self):
        self.assertTrue(STDLIB.is_file(), f"missing {STDLIB}")
        r = self.run_bob("eval", "--json", "-", script='include("stdlib/materials/r02_terrain_pbr.pipe")\n')
        self.assertEqual(r.returncode, 0, r.stderr or r.stdout)
        rep = json.loads(r.stdout)
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["parts"], {}, "stdlib/materials/r02_terrain_pbr.pipe must emit 0 top-level parts")

    def test_five_materials_distinct_and_deterministic(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            renders = {}
            for name, seed in R02_MATERIALS:
                sc = (
                    'include("stdlib/materials/r02_terrain_pbr.pipe")\n'
                    f'p = plane(2.0, 2.0) | {name}(res=128, seed={seed})\n'
                    'world(color=(0.08, 0.09, 0.11))\n'
                    'sun((-0.88, -0.32, -0.34), strength=4.2)\n'
                    'camera((0.0, -0.25, 2.6), (0.0, 0.0, 0.0), fov=34)\n'
                    'render(size=(96, 96), spp=4, ground=false, denoise=false, bloom=0)\n'
                )
                g1, p1 = tmp / f"{name}_1.glb", tmp / f"{name}_1.png"
                g2, p2 = tmp / f"{name}_2.glb", tmp / f"{name}_2.png"
                r1 = self.run_bob("eval", "--compact", "--out", str(g1), "--render", str(p1), "-", script=sc)
                r2 = self.run_bob("eval", "--compact", "--out", str(g2), "--render", str(p2), "-", script=sc)
                self.assertEqual(r1.returncode, 0, f"{name}: {r1.stderr or r1.stdout}")
                self.assertEqual(r2.returncode, 0, f"{name}: {r2.stderr or r2.stdout}")
                self.assertEqual(g1.read_bytes(), g2.read_bytes(), f"{name}: GLB not deterministic")
                self.assertEqual(p1.read_bytes(), p2.read_bytes(), f"{name}: PNG not deterministic")
                renders[name] = p1.read_bytes()

                # Seed variance check on granite
                if name == "r02_stratified_granite":
                    sc3 = sc.replace(f"seed={seed}", f"seed={seed + 77}")
                    g3 = tmp / f"{name}_3.glb"
                    r3 = self.run_bob("eval", "--compact", "--out", str(g3), "-", script=sc3)
                    self.assertEqual(r3.returncode, 0, r3.stderr or r3.stdout)
                    self.assertNotEqual(g1.read_bytes(), g3.read_bytes(), f"{name}: seed did not vary output")

            self.assertEqual(len(set(renders.values())), 5, "all 5 R02 materials must render distinctly")

    def test_bump_zero_vs_one_raking_relief_all_five(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            for name, seed in R02_MATERIALS:
                def render_bump(bval: float, tag: str):
                    sc = (
                        'include("stdlib/materials/r02_terrain_pbr.pipe")\n'
                        f'p = plane(2.0, 2.0) | {name}(res=128, seed={seed}, pom=0.0, bump={bval})\n'
                        'world(color=(0.04, 0.04, 0.05))\n'
                        'sun((-0.92, -0.25, -0.28), strength=4.8)\n'
                        'camera((0.0, -0.20, 2.5), (0.0, 0.0, 0.0), fov=34)\n'
                        'render(size=(96, 96), spp=8, ground=false, denoise=false, bloom=0)\n'
                    )
                    out = tmp / f"{name}_{tag}.png"
                    r = self.run_bob("eval", "--gpu", "--render", str(out), "-", script=sc)
                    self.assertEqual(r.returncode, 0, f"{name} ({tag}): {r.stderr or r.stdout}")
                    return rgb_bytes(out)[2]

                img0 = render_bump(0.0, "b0")
                img1 = render_bump(1.0, "b1")
                delta = mae_rgb(img0, img1)
                self.assertGreater(delta, 4.0, f"{name}: bump=0 vs bump=1 relief delta too small (MAE={delta:.2f})")

    def test_showcase_207_compact_glb_and_render(self):
        self.assertTrue(CASE_207.is_file(), f"missing {CASE_207}")
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            out_glb = tmp / "207_r02_showcase.glb"
            out_png = tmp / "207_r02_showcase.png"
            r = self.run_bob(
                "eval", "--scene", "--compact", "--full",
                "--out", str(out_glb),
                "--render", str(out_png), "--size", "160x120", "--spp", "4",
                str(CASE_207),
            )
            self.assertEqual(r.returncode, 0, r.stderr or r.stdout)
            rep = json.loads(r.stdout)
            self.assertTrue(rep["ok"], "207 showcase eval ok=false")
            parts = rep["parts"]
            for req in ("meadow_terrain", "dirt_road_bed", "granite_outcrop", "dry_crater_basin", "alpine_snow_crag"):
                self.assertIn(req, parts, f"missing required part {req}")
                self.assertTrue(parts[req]["watertight"], f"{req} not watertight")
            min_z = min(p["bbox_min"][2] for p in parts.values())
            self.assertAlmostEqual(min_z, 0.0, delta=0.05, msg=f"scene min_z={min_z} too far from 0")

            errs, _ = check_glb(str(out_glb))
            self.assertEqual(errs, [], f"207 compact GLB errors: {errs}")
            doc, bin_ = parse_glb(out_glb.read_bytes())
            self.assertGreaterEqual(len(doc.get("materials", [])), 5, "expected at least 5 PBR materials in GLB")

            # Verify every textured material has clean RGB normal (ct=2) and grayscale MR (ct=0)
            tex_mats = 0
            for mat in doc["materials"]:
                pbr = mat.get("pbrMetallicRoughness", {})
                if "normalTexture" in mat and "metallicRoughnessTexture" in pbr:
                    tex_mats += 1
                    nrm_bv = doc["bufferViews"][doc["images"][doc["textures"][mat["normalTexture"]["index"]]["source"]]["bufferView"]]
                    nrm_png = bin_[nrm_bv.get("byteOffset", 0) : nrm_bv.get("byteOffset", 0) + nrm_bv["byteLength"]]
                    self.assertEqual(png_ihdr(nrm_png)[2:], (8, 2), "GLB normal PNG must be 8-bit RGB ct=2")

                    mr_bv = doc["bufferViews"][doc["images"][doc["textures"][pbr["metallicRoughnessTexture"]["index"]]["source"]]["bufferView"]]
                    mr_png = bin_[mr_bv.get("byteOffset", 0) : mr_bv.get("byteOffset", 0) + mr_bv["byteLength"]]
                    self.assertEqual(png_ihdr(mr_png)[2:], (8, 0), "GLB MR PNG must be 8-bit grayscale ct=0")
            self.assertGreaterEqual(tex_mats, 5, "expected >=5 PBR textured materials in 207 GLB")

            _, _, rgb = rgb_bytes(out_png)
            _, std = mean_std_luma(rgb)
            self.assertGreater(std, 12.0, f"207 showcase render looks flat (std={std:.2f})")

    def test_zero_changes_in_src(self):
        r = subprocess.run(
            ["git", "diff", "--name-only", "HEAD", "--", "src/"],
            text=True, capture_output=True, cwd=ROOT, timeout=30,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "", f"src/ must have zero uncommitted edits: {r.stdout}")
        r2 = subprocess.run(
            ["git", "diff", "--name-only", "origin/main", "--", "src/"],
            text=True, capture_output=True, cwd=ROOT, timeout=30,
        )
        if r2.returncode == 0:
            self.assertEqual(r2.stdout.strip(), "", f"src/ must have zero branch diff vs origin/main: {r2.stdout}")


if __name__ == "__main__":
    unittest.main()
