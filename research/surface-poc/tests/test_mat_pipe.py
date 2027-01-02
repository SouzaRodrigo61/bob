#!/usr/bin/env python3
"""Automated validation suite for Bob .mat.pipe Industrial Compiler & Bekker-Wong Physics (MIT)."""
from __future__ import annotations

import json, shutil, struct, subprocess, sys, unittest, zlib
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
SURFACE_POC_DIR = TESTS_DIR.parent
MAT_PIPE_DIR = SURFACE_POC_DIR / "mat_pipe"
CATALOG_DIR = MAT_PIPE_DIR / "catalog"
DEFORM_SLANG = MAT_PIPE_DIR / "deform_stamp.slang"
MAT_PIPE_PY = MAT_PIPE_DIR / "mat_pipe.py"

sys.path.insert(0, str(MAT_PIPE_DIR))
import mat_cook  # noqa: E402
import mat_pipe  # noqa: E402


def _find_slangc() -> str:
    found = shutil.which("slangc")
    if found:
        return found
    local = Path.home() / ".local" / "bin" / "slangc"
    if local.is_file():
        return str(local)
    raise RuntimeError("slangc not found on PATH or ~/.local/bin/slangc")


def _decode_png_rgb(png_path: Path) -> tuple[int, int, int, bytes]:
    data = png_path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG header: {png_path}"
    pos, idat, w, h, ct = 8, bytearray(), 0, 0, 0
    while pos + 8 <= len(data):
        ln = struct.unpack(">I", data[pos : pos + 4])[0]; ty = data[pos + 4 : pos + 8]; ch = data[pos + 8 : pos + 8 + ln]; pos += 12 + ln
        if ty == b"IHDR": w, h, _, ct = struct.unpack(">IIBB", ch[:10])
        elif ty == b"IDAT": idat.extend(ch)
        elif ty == b"IEND": break
    raw = zlib.decompress(bytes(idat)); bpp = 4 if ct == 6 else 3; stride = w * bpp; out = bytearray(h * stride)
    for y in range(h):
        ft = raw[y * (stride + 1)]; row = raw[y * (stride + 1) + 1 : (y + 1) * (stride + 1)]; base = y * stride
        for i in range(stride):
            a = out[base + i - bpp] if i >= bpp else 0; b = out[base - stride + i] if y > 0 else 0; c = out[base - stride + i - bpp] if (y > 0 and i >= bpp) else 0
            if ft == 0: v = row[i]
            elif ft == 1: v = (row[i] + a) & 255
            elif ft == 2: v = (row[i] + b) & 255
            elif ft == 3: v = (row[i] + ((a + b) >> 1)) & 255
            else: pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c); v = (row[i] + (a if (pa <= pb and pa <= pc) else (b if pb <= pc else c))) & 255
            out[base + i] = v
    return w, h, bpp, bytes(out)


def _png_is_non_black(png_path: Path) -> bool:
    _, _, _, px = _decode_png_rgb(png_path)
    sample = px[::97]
    return (sum(sample) / max(len(sample), 1)) > 12.0


def _load_contract(rel_path: str) -> dict:
    return mat_pipe.validate_recipe(
        mat_pipe.parse_mat_pipe((CATALOG_DIR / rel_path).read_text(encoding="utf-8"))
    )


class TestMatPipeCatalogAndBekkerWong(unittest.TestCase):
    def test_catalog_structure_and_file_sizes(self) -> None:
        expected = {"biomes": 18, "rooms": 12, "wearables": 8, "fauna": 20, "world": 5}
        total = 0
        for sub, count in expected.items():
            d = CATALOG_DIR / sub
            self.assertTrue(d.is_dir(), f"Missing catalog subdir: {d}")
            files = sorted(d.glob("*.mat.pipe"))
            self.assertEqual(len(files), count, f"{sub} expected {count} recipes, got {len(files)}")
            self.assertLessEqual(len(list(d.iterdir())), 25, f"{sub} exceeds MAX_FILES_PER_DIR=25")
            for f in files:
                self.assertLess(f.stat().st_size, 1024, f"{f.name} exceeds 1 KB")
            total += len(files)
        self.assertEqual(total, 63)

    def test_all_31_archetypes_registered_and_resolved(self) -> None:
        materials_dir = SURFACE_POC_DIR / "materials"
        slang_files = sorted(materials_dir.glob("*.slang")) + sorted((materials_dir / "avian").glob("*.slang"))
        self.assertEqual(len(slang_files), 31, f"Expected 31 .slang archetypes on disk, found {len(slang_files)}")
        self.assertEqual(len(mat_pipe.ARCHETYPES), 31, f"Expected 31 registered archetypes, got {len(mat_pipe.ARCHETYPES)}")
        self.assertEqual(set(mat_pipe.ARCHETYPES.keys()), set(mat_pipe.ARCHETYPE_PHYSICAL_DEFAULTS.keys()))
        self.assertEqual(set(mat_pipe.ARCHETYPES.keys()), set(mat_pipe.ARCHETYPE_OPTICAL_DEFAULTS.keys()))

        resolved_paths: set[Path] = set()
        for arch in mat_pipe.ARCHETYPES:
            slang_path = mat_pipe.resolve_archetype_slang(arch)
            self.assertTrue(slang_path.is_file(), f"Archetype {arch!r} resolved to missing file: {slang_path}")
            resolved_paths.add(slang_path.resolve())
        disk_paths = {p.resolve() for p in slang_files}
        self.assertEqual(resolved_paths, disk_paths, "Registered ARCHETYPES must match 100% of materials/*.slang + materials/avian/*.slang")

    def test_all_56_recipes_parse_validate_physical_and_emit(self) -> None:
        files = sorted(CATALOG_DIR.rglob("*.mat.pipe"))
        self.assertEqual(len(files), 63)
        seen: set[str] = set()
        covered_archetypes: set[str] = set()
        for f in files:
            rec = mat_pipe.parse_mat_pipe(f.read_text(encoding="utf-8"))
            self.assertNotIn(rec.name, seen)
            seen.add(rec.name)
            covered_archetypes.add(rec.base["archetype"])
            if rec.overlay:
                covered_archetypes.add(rec.overlay["archetype"])
            if rec.zones:
                for z in rec.zones["items"]:
                    covered_archetypes.add(z["archetype"])
            contract = mat_pipe.validate_recipe(rec)
            self.assertEqual(contract["schema"], "bob.material_dynamic_contract.v1")
            self.assertIn(contract["deform"]["regime"], ("rigid", "elastic", "granular", "cohesive"))
            self.assertGreater(contract["deform"]["yield_stress_kpa"], 0.0)
            self.assertGreater(contract["deform"]["stiffness_kpa"], 0.0)
            self.assertGreaterEqual(contract["deform"]["angle_of_repose_deg"], 20.0)
            phys = contract["physical"]
            self.assertTrue(0.0 <= phys["friction"] <= 2.0, f"{f.name}: invalid friction")
            self.assertTrue(0.0 < phys["density_kg_m3"] <= 25000.0, f"{f.name}: invalid density")
            self.assertTrue(0.0 <= phys["elasticity"] <= 1.0, f"{f.name}: invalid elasticity")
            self.assertTrue(0.0 <= phys["flammability"] <= 1.0, f"{f.name}: invalid flammability")
            self.assertIn(phys["acoustic"], mat_pipe.VALID_ACOUSTIC, f"{f.name}: invalid acoustic")
            self.assertTrue(0.0 <= phys["bend_stiffness"] <= 1.0, f"{f.name}: invalid bend_stiffness")
            self.assertTrue(0.0 <= phys["stretch_resistance"] <= 1.0, f"{f.name}: invalid stretch_resistance")
            opt = contract["optics"]
            self.assertTrue(0.0 <= opt["anisotropy"] <= 1.0 and 0.0 < opt["physical_tile_cm"] <= 5000.0, f"{f.name}: invalid optics")
            wrapper = mat_pipe.emit_slang_wrapper(rec, contract)
            self.assertIn("evalMatPipeRecipe", wrapper)
            self.assertLessEqual(len(wrapper.splitlines()), 160 if rec.zones else 85)
        self.assertEqual(len(covered_archetypes), 31, f"Missing catalog coverage for: {sorted(set(mat_pipe.ARCHETYPES) - covered_archetypes)}")

    def test_physical_profile_defaults_and_validation(self) -> None:
        # Legacy recipe without physical() still validates with archetype physical defaults
        granite = _load_contract("rooms/bancada_granito_polido.mat.pipe")
        self.assertAlmostEqual(granite["physical"]["density_kg_m3"], 2700.0, places=1)
        self.assertEqual(granite["physical"]["flammability"], 0.0)
        # Explicit physical() fields in new fauna & world recipes
        ice = _load_contract("world/gelo_glacial_fraturado.mat.pipe")
        thatch = _load_contract("world/telhado_sape_medieval.mat.pipe")
        hackle = _load_contract("fauna/galo_adulto_hackle.mat.pipe")
        self.assertLess(ice["physical"]["friction"], 0.1)
        self.assertGreater(thatch["physical"]["flammability"], 0.8)
        self.assertEqual(hackle["physical"]["acoustic"], "feather")
        self.assertGreater(hackle["physical"]["stretch_resistance"], 0.5)
        # Reject invalid physical() values
        for bad in ('material("bad_fric") |> base("granite") |> physical(friction=3.5)', 'material("bad_dens") |> base("granite") |> physical(density_kg_m3=-10.0)', 'material("bad_acou") |> base("granite") |> physical(acoustic="plasma")', 'material("bad_key") |> base("granite") |> physical(unknown_field=0.5)'):
            with self.assertRaises(ValueError): mat_pipe.validate_recipe(mat_pipe.parse_mat_pipe(bad))

    def test_optics_dsl_and_all_31_archetype_defaults(self) -> None:
        self.assertEqual(len(mat_pipe.ARCHETYPE_OPTICAL_DEFAULTS), 31)
        for arch, prof in mat_pipe.ARCHETYPE_OPTICAL_DEFAULTS.items():
            d = prof.to_dict()
            self.assertTrue(0.0 <= d["anisotropy"] <= 1.0 and 0.0 <= d["anisotropy_rotation_deg"] <= 360.0, arch)
            self.assertTrue(0.0 <= d["horizon_ao_strength"] <= 1.5 and d["physical_tile_cm"] > 0.0, arch)
        # Physically grounded archetype defaults
        self.assertGreaterEqual(mat_pipe.ARCHETYPE_OPTICAL_DEFAULTS["avian_hackle_saddle"].anisotropy, 0.75)
        self.assertGreater(mat_pipe.ARCHETYPE_OPTICAL_DEFAULTS["avian_flight_tail_feather"].iridescence, 0.5)
        self.assertNotEqual(mat_pipe.ARCHETYPE_OPTICAL_DEFAULTS["down_plumage"].sheen_color, "#000000")
        self.assertGreater(mat_pipe.ARCHETYPE_OPTICAL_DEFAULTS["fish_scales"].iridescence, 0.6)
        self.assertGreater(mat_pipe.ARCHETYPE_OPTICAL_DEFAULTS["fish_scales"].clearcoat, 0.5)
        self.assertGreater(mat_pipe.ARCHETYPE_OPTICAL_DEFAULTS["organic_skin_pores"].clearcoat, 0.2)
        self.assertGreater(mat_pipe.ARCHETYPE_OPTICAL_DEFAULTS["crystal_ice_fracture"].clearcoat, 0.7)
        for arch in ("granite", "brick", "wood", "metal_weathered"):
            self.assertEqual(mat_pipe.ARCHETYPE_OPTICAL_DEFAULTS[arch].sheen_color, "#000000", arch)
        # Explicit optics(...) and physical_tile_cm(...) parsing
        src = 'material("opt_test") |> base("granite") |> optics(anisotropy=0.65, anisotropy_rotation_deg=45.0, sheen_color=#d0a080, sheen_roughness=0.4, iridescence=0.5, iridescence_ior=1.6, iridescence_thickness_nm=450.0, clearcoat=0.3, clearcoat_roughness=0.2, horizon_ao_strength=1.2) |> physical_tile_cm(35.0)'
        c = mat_pipe.validate_recipe(mat_pipe.parse_mat_pipe(src))
        self.assertAlmostEqual(c["optics"]["anisotropy"], 0.65, places=4)
        self.assertEqual(c["optics"]["sheen_color"], "#d0a080")
        self.assertAlmostEqual(c["optics"]["physical_tile_cm"], 35.0, places=2)
        for bad in ('material("bo1") |> base("granite") |> optics(anisotropy=1.5)', 'material("bo2") |> base("granite") |> optics(iridescence_ior=0.8)', 'material("bo3") |> base("granite") |> optics(horizon_ao_strength=2.0)', 'material("bo4") |> base("granite") |> optics(unknown_opt=0.2)', 'material("bo5") |> base("granite") |> physical_tile_cm(-5.0)'):
            with self.assertRaises(ValueError): mat_pipe.validate_recipe(mat_pipe.parse_mat_pipe(bad))

    def test_r2_rigid_zero_sinkage_under_110kg(self) -> None:
        """(a) 110 kg warrior on granite/ceramic/brick MUST sink 0.0 mm exact."""
        for rel in ("biomes/paredao_basalto_escuro.mat.pipe", "rooms/bancada_granito_polido.mat.pipe", "rooms/sala_porcelanato_acetinado.mat.pipe", "rooms/loft_tijolinho_aparente.mat.pipe"):
            c = _load_contract(rel); self.assertEqual(c["deform"]["regime"], "rigid", rel)
            sink_110, rim_110 = mat_pipe.compute_sinkage_mm(c, 110.0, 220.0, 1.35); sink_wheel, _ = mat_pipe.compute_sinkage_mm(c, 400.0, 65.0, 1.15)
            self.assertEqual((sink_110, rim_110, sink_wheel), (0.0, 0.0, 0.0), rel)

    def test_r2_heavy_sinks_more_than_light(self) -> None:
        """(b) 110 kg sinks strictly deeper than 30 kg on snow, sand, and mud."""
        for rel in ("biomes/neve_alpina_pegadas.mat.pipe", "biomes/duna_areia_pegadas.mat.pipe", "biomes/trilha_carroca_umida.mat.pipe"):
            c = _load_contract(rel)
            s30, r30 = mat_pipe.compute_sinkage_mm(c, 30.0, 220.0, 1.35); s110, r110 = mat_pipe.compute_sinkage_mm(c, 110.0, 220.0, 1.35)
            self.assertGreater(s110, s30, f"{rel}: 110kg ({s110}mm) must exceed 30kg ({s30}mm)")
            self.assertGreater(r110, r30, f"{rel}: rim 110kg ({r110}mm) must exceed 30kg ({r30}mm)")

    def test_r2_wet_soil_sinks_more_than_dry_soil(self) -> None:
        """(c) Wet porous soil sinks strictly deeper than dry soil under identical load."""
        dry_src = (
            'material("soil_dry") |> base("dirt_gravel") |> weather(wetness=0.0, puddle=0.0, porosity=0.84) '
            '|> deform(regime="cohesive", yield_stress_kpa=38.0, stiffness_kpa=95.0, plasticity=0.85, max_indent_mm=60.0, rim_volume_ratio=0.35, recovery_rate=0.02, compact_darken=0.72)'
        )
        wet_src = dry_src.replace('material("soil_dry")', 'material("soil_wet")').replace("wetness=0.0", "wetness=0.75")
        c_dry = mat_pipe.validate_recipe(mat_pipe.parse_mat_pipe(dry_src))
        c_wet = mat_pipe.validate_recipe(mat_pipe.parse_mat_pipe(wet_src))
        s_dry, _ = mat_pipe.compute_sinkage_mm(c_dry, 110.0, 220.0, 1.35)
        s_wet, _ = mat_pipe.compute_sinkage_mm(c_wet, 110.0, 220.0, 1.35)
        self.assertGreater(s_wet, s_dry * 1.5, f"wet ({s_wet}mm) should be >1.5x dry ({s_dry}mm)")

    def test_r2_elastic_moss_vs_plastic_mud_and_wetness_dust(self) -> None:
        """(d) Elastic moss recovery_rate > 0.5 vs plastic mud < 0.05; wetness suppresses dust."""
        moss = _load_contract("biomes/rocha_granito_musgo.mat.pipe")
        mud = _load_contract("biomes/trilha_carroca_umida.mat.pipe")
        sand = _load_contract("biomes/duna_areia_pegadas.mat.pipe")
        self.assertEqual(moss["deform"]["regime"], "elastic")
        self.assertGreater(moss["deform"]["recovery_rate"], 0.5)
        self.assertEqual(mud["deform"]["regime"], "cohesive")
        self.assertLess(mud["deform"]["recovery_rate"], 0.05)
        self.assertGreater(sand["particles"]["effective_loose"], mud["particles"]["effective_loose"])

    def test_r3_angle_of_repose_temporal_recovery_and_foliage_recipes(self) -> None:
        """R3: sand < snow < mud angle of repose; age_s recovery; Foliage recipes valid."""
        sand = _load_contract("biomes/duna_areia_pegadas.mat.pipe")
        snow = _load_contract("biomes/neve_alpina_pegadas.mat.pipe")
        mud = _load_contract("biomes/trilha_carroca_umida.mat.pipe")
        log = _load_contract("biomes/fallen_log_mossy.mat.pipe")
        boulder = _load_contract("biomes/forest_boulder_lichen.mat.pipe")

        self.assertLess(sand["deform"]["angle_of_repose_deg"], snow["deform"]["angle_of_repose_deg"])
        self.assertLess(snow["deform"]["angle_of_repose_deg"], mud["deform"]["angle_of_repose_deg"])
        self.assertEqual(log["base"]["archetype"], "tree_bark")
        self.assertEqual(log["overlay"]["archetype"], "moss_groundcover")
        self.assertEqual(boulder["base"]["archetype"], "granite")
        self.assertEqual(boulder["deform"]["regime"], "rigid")

        # Temporal recovery via age_s: elastic moss rebounds rapidly, cohesive mud persists
        log_t0, _ = mat_pipe.compute_sinkage_mm(log, 110.0, 220.0, 1.35, age_s=0.0)
        log_t10, _ = mat_pipe.compute_sinkage_mm(log, 110.0, 220.0, 1.35, age_s=10.0)
        mud_t0, _ = mat_pipe.compute_sinkage_mm(mud, 110.0, 220.0, 1.35, age_s=0.0)
        mud_t10, _ = mat_pipe.compute_sinkage_mm(mud, 110.0, 220.0, 1.35, age_s=10.0)
        self.assertLess(log_t10 / max(log_t0, 1e-6), 0.25)
        self.assertGreater(mud_t10 / max(mud_t0, 1e-6), 0.90)

    def test_r4_realistic_depths_and_sand_wind_exposure(self) -> None:
        """R4: Realistic world-scale depths + 3 environment-driven sand recipes."""
        mud = _load_contract("biomes/trilha_carroca_umida.mat.pipe")
        snow = _load_contract("biomes/neve_alpina_pegadas.mat.pipe")
        desert = _load_contract("biomes/duna_areia_deserto.mat.pipe")
        beach = _load_contract("biomes/areia_praia_umida.mat.pipe")
        pile = _load_contract("biomes/monte_areia_solta.mat.pipe")

        mud_boot, _ = mat_pipe.compute_sinkage_mm(mud, 110.0, 220.0, 1.35)
        mud_wheel, _ = mat_pipe.compute_sinkage_mm(mud, 400.0, 65.0, 1.15)
        snow_30, _ = mat_pipe.compute_sinkage_mm(snow, 30.0, 220.0, 1.35)
        snow_110, _ = mat_pipe.compute_sinkage_mm(snow, 110.0, 220.0, 1.35)
        sand_110, _ = mat_pipe.compute_sinkage_mm(desert, 110.0, 220.0, 1.35)

        self.assertTrue(12.0 <= mud_boot <= 18.0, f"mud boot={mud_boot}mm")
        self.assertTrue(18.0 <= mud_wheel <= 26.0, f"mud wheel={mud_wheel}mm")
        self.assertTrue(5.0 <= snow_30 <= 8.0, f"snow 30kg={snow_30}mm")
        self.assertTrue(22.0 <= snow_110 <= 32.0, f"snow 110kg={snow_110}mm")
        self.assertTrue(14.0 <= sand_110 <= 22.0, f"sand 110kg={sand_110}mm")

        self.assertAlmostEqual(desert["env"]["wind_exposure"], 0.95, places=2)
        self.assertAlmostEqual(beach["env"]["wind_exposure"], 0.10, places=2)
        self.assertAlmostEqual(pile["env"]["wind_exposure"], 0.0, places=2)
        self.assertIn("ds_apply_wind_exposure_sand", mat_pipe.emit_slang_wrapper(mat_pipe.parse_mat_pipe((CATALOG_DIR / "biomes/monte_areia_solta.mat.pipe").read_text(encoding="utf-8")), pile))

    def test_r5_photoreal_footprints_and_contact_stamp_abi(self) -> None:
        """R5: Directional fractured clods (no uniform donut), suction tear, 2048px micro-grain & 48B ContactStamp ABI."""
        src = DEFORM_SLANG.read_text(encoding="utf-8")
        for token in ("struct ContactStamp {", "float3 world_pos;", "uint   sole_type;", "float  mass_kg;", "float  contact_area_cm2;", "float  impact_factor;", "float  heading;", "float  age_s;", "float  _pad0;", "float  _pad1;", "float  _pad2;", "void ds_eval_contact_buffer(inout MaterialEvalOut m, float3 world_pos, DeformParams p, StructuredBuffer<ContactStamp> stamps, uint stamp_count, float tile_m)"):
            self.assertIn(token, src, f"Missing ABI token: {token}")
        for token in ("ds_rim_clods", "ds_micro_grain", "suction_tear", "heel_push", "toe_push", "perim_teeth"):
            self.assertIn(token, src, f"Missing photoreal footprint token: {token}")

    def test_cloth_wearables_and_invalid_rejection(self) -> None:
        checks = {"tunica_linho_leve": (0.25, 170.0, None), "capa_la_pesada": (0.45, 380.0, 0.75), "veludo_real_bordo": (0.30, 310.0, 0.92), "cota_couro_batido": (0.82, 880.0, None), "bota_couro_envelhecido": (0.88, 950.0, None), "manto_seda_fluida": (0.08, 65.0, None), "penugem_base_aveludada": (0.15, 90.0, 0.95), "tecido_saco_rustico": (0.55, 420.0, None)}
        for name, (bend, gsm, fuzz) in checks.items():
            c = _load_contract(f"wearables/{name}.mat.pipe")
            self.assertTrue(c["cloth"]["active"], name); self.assertAlmostEqual(c["cloth"]["bend_stiffness"], bend, places=4); self.assertAlmostEqual(c["cloth"]["density_gsm"], gsm, places=2)
            if fuzz is not None: self.assertAlmostEqual(c["cloth"]["fuzz_sheen"], fuzz, places=4)
        for bad in ('material("bad_arch") |> base("unknown_mat")', 'material("bad_regime") |> base("granite") |> deform(regime="plasma", yield_stress_kpa=10.0, stiffness_kpa=20.0)', 'material("bad_cloth") |> base("fabric_weave") |> cloth(bend_stiffness=0.5, density_gsm=0.0)'):
            with self.assertRaises(ValueError): mat_pipe.validate_recipe(mat_pipe.parse_mat_pipe(bad))


class TestDeformStampAndRenderSpeed(unittest.TestCase):
    def test_deform_stamp_compiles_metal_spirv_hlsl(self) -> None:
        slangc = _find_slangc()
        tmp = Path("/tmp/bob-runs/test-mat-pipe-slang")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)
        try:
            for label, flags in (
                ("metal", ["-target", "metal", "-o", str(tmp / "ds.metal")]),
                ("spirv", ["-target", "spirv", "-o", str(tmp / "ds.spv")]),
                ("hlsl", ["-target", "hlsl", "-profile", "cs_6_0", "-o", str(tmp / "ds.hlsl")]),
            ):
                r = subprocess.run([slangc, str(DEFORM_SLANG), "-I", str(SURFACE_POC_DIR), "-entry", "evalDeformStampBatch", *flags], capture_output=True, text=True, timeout=30)
                self.assertEqual(r.returncode, 0, f"slangc {label} failed:\n{r.stderr}\n{r.stdout}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_new_fauna_and_world_recipes_slangc_compile(self) -> None:
        slangc = _find_slangc()
        tmp = Path("/tmp/bob-runs/test-mat-pipe-new-archetypes")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)
        probe_recipes = ("fauna/galo_adulto_hackle.mat.pipe", "fauna/galo_cauda_iridescente.mat.pipe", "fauna/galinha_asa_barrada.mat.pipe", "fauna/pintinho_penugem_natal.mat.pipe", "fauna/ave_penugem_variantes.mat.pipe", "fauna/galo_crista_papilas.mat.pipe", "fauna/galo_pata_podoteca.mat.pipe", "fauna/galo_bico_espora.mat.pipe", "fauna/lobo_pelagem_dupla.mat.pipe", "fauna/onca_felino_curto.mat.pipe", "fauna/ovelha_la_cacheada.mat.pipe", "fauna/truta_escamas_molhadas.mat.pipe", "fauna/reptil_escamas_quilhadas.mat.pipe", "world/telhado_terracota_medieval.mat.pipe", "world/gelo_glacial_fraturado.mat.pipe", "world/folha_floresta_nervurada.mat.pipe", "world/ferro_forjado_oxidado.mat.pipe")
        try:
            for rel in probe_recipes:
                rec = mat_pipe.parse_mat_pipe((CATALOG_DIR / rel).read_text(encoding="utf-8"))
                contract = mat_pipe.validate_recipe(rec)
                wrapper_path = tmp / f"{rec.name}.wrapper.slang"
                mat_pipe.write_wrapper_files(rec, contract, wrapper_path)
                harness_path = tmp / f"{rec.name}.probe.slang"
                harness_path.write_text(
                    f'#include "{wrapper_path.name}"\n'
                    "RWStructuredBuffer<float4> gOut;\n"
                    '[shader("compute")][numthreads(1,1,1)]\n'
                    "void probeMain(uint3 tid : SV_DispatchThreadID) {\n"
                    "    MaterialEcoTraits eco = { 0.0f, 0.0f, 0.0f, 0.0f, 0.9f, 42u };\n"
                    "    MaterialEvalOut m = evalMatPipeRecipe(float2(0.5f, 0.5f), eco);\n"
                    "    gOut[tid.x] = float4(m.albedo, m.height_mm);\n"
                    "}\n",
                    encoding="utf-8",
                )
                r = subprocess.run([slangc, str(harness_path), "-I", str(SURFACE_POC_DIR), "-I", str(tmp), "-entry", "probeMain", "-target", "metal", "-o", str(tmp / f"{rec.name}.metal")], capture_output=True, text=True, timeout=30)
                self.assertEqual(r.returncode, 0, f"slangc failed for {rel}:\n{r.stderr}\n{r.stdout}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_render_speed_under_3s_and_non_black(self) -> None:
        tmp = Path("/tmp/bob-runs/test-mat-pipe-render")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)
        try:
            for rel in ("biomes/neve_alpina_pegadas.mat.pipe", "biomes/paredao_basalto_escuro.mat.pipe"):
                rec_path = CATALOG_DIR / rel
                res = mat_pipe.render_recipe(rec_path, tmp / rec_path.stem, skip_vps=True)
                self.assertLess(res["total_wall_time_s"], 3.0)
                closeup = Path(res["renders"]["closeup"])
                self.assertTrue(closeup.is_file() and _png_is_non_black(closeup))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_multizone_dsl_codegen_and_zero_new_slang(self) -> None:
        # Zero new .slang files in mat_pipe/ (only deform_stamp.slang)
        self.assertEqual([p.name for p in sorted(MAT_PIPE_DIR.rglob("*.slang"))], ["deform_stamp.slang"])
        galo_path = CATALOG_DIR / "fauna/galo_adulto_completo.mat.pipe"
        self.assertLess(galo_path.stat().st_size, 1024)
        rec = mat_pipe.parse_mat_pipe(galo_path.read_text(encoding="utf-8"))
        contract = mat_pipe.validate_recipe(rec)
        self.assertIsNotNone(contract["zones"])
        names = [z["name"] for z in contract["zones"]["items"]]
        self.assertEqual(names, ["crista_barbela", "rosto_penugem", "bico_corneo", "pescoco_hackles", "corpo_asa_cauda", "pata_podoteca"])
        self.assertAlmostEqual(contract["zones"]["transition_width"], 0.065, places=4)
        self.assertAlmostEqual(contract["zones"]["organic_noise_amp"], 0.042, places=4)
        wrapper = mat_pipe.emit_slang_wrapper(rec, contract)
        self.assertIn("evalMatPipeZone", wrapper)
        self.assertIn("mk_fbm_tile", wrapper)
        for bad in (
            'material("z1") |> base("granite") |> zones(transition_width=0.9, zone("a", "granite"), zone("b", "wood"))',
            'material("z2") |> base("granite") |> zones(zone("only_one", "granite"))',
            'material("z3") |> base("granite") |> zones(zone("a", "unknown_arch"), zone("b", "wood"))',
        ):
            with self.assertRaises(ValueError):
                mat_pipe.validate_recipe(mat_pipe.parse_mat_pipe(bad))

    def test_unified_cooker_multizone_pbr_bc7_glb_and_showcase(self) -> None:
        tmp = Path("/tmp/bob-runs/test-mat-cook-e2e")
        shutil.rmtree(tmp, ignore_errors=True)
        try:
            galo_path = CATALOG_DIR / "fauna/galo_adulto_completo.mat.pipe"
            prof = mat_cook.cook_recipe(galo_path, tmp, res=512, bc7=True, glb=True, showcase=True)
            self.assertEqual(prof["material"], "galo_adulto_completo")
            self.assertEqual(prof["resolution"], 512)
            self.assertLess(prof["timing_ms"]["total_ms"], 15000.0)
            self.assertTrue((tmp / "physical_profile.json").is_file())
            self.assertIn("optics", prof)
            self.assertGreaterEqual(prof["optics"]["anisotropy"], 0.75)
            for k in ("albedo", "normal", "orm", "height", "anisotropy"):
                p = Path(prof["maps"][k])
                self.assertTrue(p.is_file() and p.stat().st_size > 1000, f"Missing/empty map: {k}")
            self.assertTrue(_png_is_non_black(Path(prof["maps"]["albedo"])))
            self.assertTrue(_png_is_non_black(Path(prof["maps"]["normal"])))
            # Verify Horizon AO contrast (root AO < 0.45, peak AO > 0.85) and anisotropy.png
            _, _, bpp_o, orm_px = _decode_png_rgb(Path(prof["maps"]["orm"]))
            ao_vals = sorted(orm_px[i] / 255.0 for i in range(0, len(orm_px), bpp_o * 16))
            self.assertLess(ao_vals[len(ao_vals) // 20], 0.45, f"Root AO p05 too high: {ao_vals[len(ao_vals)//20]:.3f}")
            self.assertGreater(ao_vals[len(ao_vals) * 19 // 20], 0.85, f"Peak AO p95 too low: {ao_vals[len(ao_vals)*19//20]:.3f}")
            _, _, bpp_a, an_px = _decode_png_rgb(Path(prof["maps"]["anisotropy"]))
            an_b = [an_px[i + 2] / 255.0 for i in range(0, len(an_px), bpp_a * 16)]
            self.assertGreater(sum(an_b) / len(an_b), 0.35, "Anisotropy B channel strength too low")
            for k in ("closeup", "silhouette_edge"):
                sp = Path(prof["showcase"][k])
                self.assertTrue(sp.is_file() and _png_is_non_black(sp), f"Showcase {k} invalid")
            expected_bc7 = (512 // 4) * (512 // 4) * 16
            self.assertEqual(prof["bc7"]["bytes_each"], expected_bc7)
            self.assertEqual(Path(prof["bc7"]["albedo_rough"]).stat().st_size, expected_bc7)
            self.assertEqual(Path(prof["bc7"]["normal_ao"]).stat().st_size, expected_bc7)
            glb_p = Path(prof["glb"])
            self.assertTrue(glb_p.is_file())
            gltf = mat_cook.validate_glb(glb_p)
            self.assertEqual(gltf["asset"]["version"], "2.0")
            self.assertEqual(gltf["materials"][0]["extras"]["bob_material_physical"]["acoustic"], "feather")
            self.assertEqual(len(gltf["materials"][0]["extras"]["bob_zones"]["items"]), 6)
            ext_used = set(gltf.get("extensionsUsed", []))
            mat_ext = gltf["materials"][0].get("extensions", {})
            for ename in ("KHR_materials_anisotropy", "KHR_materials_sheen", "KHR_materials_iridescence", "KHR_materials_clearcoat"):
                self.assertIn(ename, ext_used, f"Missing {ename} in extensionsUsed")
                self.assertIn(ename, mat_ext, f"Missing {ename} in material.extensions")
            self.assertIn("anisotropyTexture", mat_ext["KHR_materials_anisotropy"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_wave_c_six_fauna_and_world_explicit_optics_glb_and_horizon_ao(self) -> None:
        """All 6 multi-zone fauna + key world recipes declare explicit optics() + physical_tile_cm < 1 KB and cook valid KHR GLBs with strong Horizon AO."""
        fauna_specs = {
            "galo_adulto_completo.mat.pipe": ({"anisotropy": 0.82, "sheen_color": "#d99a5b", "sheen_roughness": 0.52, "iridescence": 0.45, "iridescence_ior": 1.42, "iridescence_thickness_nm": 480.0, "clearcoat": 0.18, "horizon_ao_strength": 1.25, "physical_tile_cm": 8.0}, {"KHR_materials_anisotropy", "KHR_materials_sheen", "KHR_materials_iridescence", "KHR_materials_clearcoat"}),
            "carnivoro_felino_completo.mat.pipe": ({"anisotropy": 0.45, "sheen_color": "#e8c896", "sheen_roughness": 0.62, "horizon_ao_strength": 0.95, "physical_tile_cm": 10.0}, {"KHR_materials_anisotropy", "KHR_materials_sheen"}),
            "carnivoro_lobo_completo.mat.pipe": ({"anisotropy": 0.62, "sheen_color": "#c8bfb4", "sheen_roughness": 0.72, "horizon_ao_strength": 1.20, "physical_tile_cm": 12.0}, {"KHR_materials_anisotropy", "KHR_materials_sheen"}),
            "ungulado_cavalo_completo.mat.pipe": ({"anisotropy": 0.78, "sheen_color": "#c49468", "sheen_roughness": 0.44, "clearcoat": 0.15, "horizon_ao_strength": 0.90, "physical_tile_cm": 12.0}, {"KHR_materials_anisotropy", "KHR_materials_sheen", "KHR_materials_clearcoat"}),
            "reptil_completo.mat.pipe": ({"anisotropy": 0.25, "clearcoat": 0.22, "clearcoat_roughness": 0.35, "horizon_ao_strength": 1.15, "physical_tile_cm": 8.0}, {"KHR_materials_anisotropy", "KHR_materials_clearcoat"}),
            "peixe_completo.mat.pipe": ({"anisotropy": 0.55, "iridescence": 0.85, "iridescence_ior": 1.48, "iridescence_thickness_nm": 520.0, "clearcoat": 0.88, "clearcoat_roughness": 0.10, "horizon_ao_strength": 0.85, "physical_tile_cm": 6.0}, {"KHR_materials_anisotropy", "KHR_materials_iridescence", "KHR_materials_clearcoat"}),
        }
        tmp = Path("/tmp/bob-runs/test-wave-c-six-fauna"); shutil.rmtree(tmp, ignore_errors=True)
        try:
            for fname, (exp_opt, req_exts) in fauna_specs.items():
                fpath = CATALOG_DIR / "fauna" / fname; self.assertLess(fpath.stat().st_size, 1024, fname)
                rec = mat_pipe.parse_mat_pipe(fpath.read_text(encoding="utf-8"))
                self.assertIn("physical_tile_cm", rec.optics, fname); self.assertGreater(len(rec.optics), 1, fname)
                c = mat_pipe.validate_recipe(rec)
                for k, v in exp_opt.items():
                    (self.assertEqual if isinstance(v, str) else self.assertAlmostEqual)(c["optics"][k], v)
                prof = mat_cook.cook_recipe(fpath, tmp / rec.name, res=256, bc7=False, glb=True, showcase=False)
                gltf = mat_cook.validate_glb(Path(prof["glb"]))
                self.assertTrue(req_exts.issubset(set(gltf.get("extensionsUsed", []))), fname)
                self.assertTrue(req_exts.issubset(gltf["materials"][0].get("extensions", {}).keys()), fname)
                _, _, bpp_o, orm_px = _decode_png_rgb(Path(prof["maps"]["orm"]))
                ao = sorted(orm_px[i] / 255.0 for i in range(0, len(orm_px), bpp_o * 8))
                self.assertLess(ao[len(ao) // 20], 0.50, fname); self.assertGreater(ao[len(ao) * 19 // 20], 0.85, fname)
                if fname == "ungulado_cavalo_completo.mat.pipe": self.assertIn("evalFurShortCoat", mat_pipe.emit_slang_wrapper(rec, c))
                if fname == "peixe_completo.mat.pipe": self.assertIn("evalOrganicSkinPoresMode", mat_pipe.emit_slang_wrapper(rec, c))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        for fname, exp_opt in (("telhado_terracota_medieval.mat.pipe", {"horizon_ao_strength": 1.20, "physical_tile_cm": 110.0}), ("gelo_glacial_fraturado.mat.pipe", {"iridescence": 0.32, "clearcoat": 0.90, "physical_tile_cm": 90.0}), ("folha_floresta_nervurada.mat.pipe", {"sheen_color": "#7ea654", "clearcoat": 0.34, "physical_tile_cm": 18.0})):
            fpath = CATALOG_DIR / "world" / fname; self.assertLess(fpath.stat().st_size, 1024, fname)
            rec = mat_pipe.parse_mat_pipe(fpath.read_text(encoding="utf-8")); self.assertIn("physical_tile_cm", rec.optics, fname)
            c = mat_pipe.validate_recipe(rec)
            for k, v in exp_opt.items():
                (self.assertEqual if isinstance(v, str) else self.assertAlmostEqual)(c["optics"][k], v)


if __name__ == "__main__":
    unittest.main(verbosity=2)
