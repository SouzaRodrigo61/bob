use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use foil_core::diagnostics::{self, DEGENERATE, FLIPPED, STRETCHED};
use foil_core::mesh::{format_uv_obj, parse_obj_str};
use foil_core::tools::{run_tools, Operation, ToolMesh, ToolRequest};
use foil_core::{optimize_uvs, pack_uvs, MeshInput, UnwrapConfig, UvOutput};
use serde::Serialize;

struct LoadedMesh {
    input: MeshInput,
    materials: Vec<u32>,
    material_names: Vec<String>,
    normals: Option<Vec<[f32; 3]>>,
}

#[derive(Debug, Serialize)]
struct DiagnoseReport {
    island_count: usize,
    flipped_tris: usize,
    overlap_count: usize,
    degenerate_tris: usize,
    stretched_tris: usize,
    mean_stretch: f64,
    p95_stretch: f64,
    packing_efficiency: f64,
    runtime_ms: f64,
    face_count: usize,
    vertex_count: usize,
    protected_edges_count: usize,
    udim_tiles: usize,
    preset: String,
    front: String,
    symmetry: String,
    optimized: bool,
}

fn load_obj(path: &Path) -> Result<LoadedMesh, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("Read OBJ {}: {e}", path.display()))?;
    let input = parse_obj_str(&text)?;
    let (mut mat_map, mut material_names, mut cur_mat) = (HashMap::new(), Vec::new(), None);
    let mut materials = Vec::with_capacity(input.faces.len());
    for line in text.lines().map(str::trim) {
        if let Some(name) = line.strip_prefix("usemtl ") {
            let key = name.trim().to_string();
            let id = *mat_map.entry(key.clone()).or_insert_with(|| {
                let id = material_names.len() as u32;
                material_names.push(key);
                id
            });
            cur_mat = Some(id);
        } else if let Some(rest) = line.strip_prefix("f ") {
            let n = rest.split_whitespace().count();
            for _ in 1..n.saturating_sub(1) { materials.push(cur_mat.unwrap_or(0)); }
        }
    }
    if mat_map.is_empty() { materials.clear(); }
    Ok(LoadedMesh { input, materials, material_names, normals: None })
}

fn read_glb_slice<'a>(g: &serde_json::Value, bin: &'a [u8], acc_idx: usize) -> Result<(&'a [u8], usize, usize, u64), String> {
    let acc = g["accessors"].get(acc_idx).ok_or("Missing accessor")?;
    let bv = g["bufferViews"].get(acc["bufferView"].as_u64().ok_or("Missing bufferView")? as usize).ok_or("Bad bufferView")?;
    let bv_off = bv["byteOffset"].as_u64().unwrap_or(0) as usize;
    let acc_off = acc["byteOffset"].as_u64().unwrap_or(0) as usize;
    let off = bv_off.checked_add(acc_off).ok_or("GLB bufferView offset overflow")?;
    let count = acc["count"].as_u64().ok_or("Missing count")? as usize;
    let comp = acc["componentType"].as_u64().ok_or("Missing componentType")?;
    let sz = match (acc["type"].as_str().unwrap_or(""), comp) {
        ("VEC3", 5126) => 12, ("SCALAR", 5125) => 4, ("SCALAR", 5123) => 2, ("SCALAR", 5121) => 1,
        (t, c) => return Err(format!("Unsupported accessor {t}/{c}")),
    };
    let stride = bv["byteStride"].as_u64().map(|s| s as usize).unwrap_or(sz);
    let end = if count == 0 {
        off
    } else {
        let span = (count - 1).checked_mul(stride).and_then(|s| s.checked_add(sz)).ok_or("GLB bufferView length overflow")?;
        off.checked_add(span).ok_or("GLB bufferView end overflow")?
    };
    let slice = bin.get(off..end).ok_or("GLB bufferView out of bounds")?;
    Ok((slice, count, stride, comp))
}

fn load_glb(path: &Path) -> Result<LoadedMesh, String> {
    let bytes = fs::read(path).map_err(|e| format!("Read GLB {}: {e}", path.display()))?;
    if bytes.len() < 20 || bytes.get(0..4) != Some(b"glTF") { return Err("Invalid GLB header".into()); }
    let jlen = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let jend = 20usize.checked_add(jlen).ok_or("GLB JSON chunk length overflow")?;
    let jslice = bytes.get(20..jend).ok_or("Truncated GLB JSON chunk")?;
    let g: serde_json::Value = serde_json::from_slice(jslice).map_err(|e| e.to_string())?;
    let b_data = jend.checked_add(8).ok_or("GLB BIN chunk header overflow")?;
    let b_hdr = bytes.get(jend..b_data).ok_or("Missing or truncated GLB BIN chunk header")?;
    let blen = u32::from_le_bytes(b_hdr[0..4].try_into().unwrap()) as usize;
    let bend = b_data.checked_add(blen).ok_or("GLB BIN chunk length overflow")?;
    let bin = bytes.get(b_data..bend).ok_or("Truncated GLB BIN chunk")?;
    let (mut positions, mut normals_all, mut faces, mut materials) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut has_normals, mut seen_mats) = (true, HashSet::new());
    let material_names: Vec<String> = g["materials"].as_array().map(|a| {
        a.iter().enumerate().map(|(i, m)| m["name"].as_str().map(String::from).unwrap_or_else(|| format!("mat_{i}"))).collect()
    }).unwrap_or_default();
    for mesh in g["meshes"].as_array().ok_or("GLB has no meshes")? {
        for prim in mesh["primitives"].as_array().ok_or("GLB has no primitives")? {
            let base = positions.len();
            let (pbuf, pcnt, pstr, _) = read_glb_slice(&g, bin, prim["attributes"]["POSITION"].as_u64().ok_or("No POSITION")? as usize)?;
            for i in 0..pcnt {
                let s = &pbuf[i * pstr..];
                positions.push([0, 4, 8].map(|o| f32::from_le_bytes(s[o..o + 4].try_into().unwrap()) as f64));
            }
            if let Some(n_acc) = prim["attributes"]["NORMAL"].as_u64() {
                let (nbuf, ncnt, nstr, _) = read_glb_slice(&g, bin, n_acc as usize)?;
                for i in 0..ncnt {
                    let s = &nbuf[i * nstr..];
                    normals_all.push([0, 4, 8].map(|o| f32::from_le_bytes(s[o..o + 4].try_into().unwrap())));
                }
            } else { has_normals = false; }
            let mat_id = prim["material"].as_u64().unwrap_or(0) as u32;
            if prim.get("material").is_some() { seen_mats.insert(mat_id); }
            let idx: Vec<usize> = if let Some(i_acc) = prim["indices"].as_u64() {
                let (ibuf, icnt, istr, comp) = read_glb_slice(&g, bin, i_acc as usize)?;
                (0..icnt).map(|i| {
                    let s = &ibuf[i * istr..];
                    base + match comp {
                        5125 => u32::from_le_bytes(s[0..4].try_into().unwrap()) as usize,
                        5123 => u16::from_le_bytes(s[0..2].try_into().unwrap()) as usize,
                        _ => s[0] as usize,
                    }
                }).collect()
            } else { (0..pcnt).map(|i| base + i).collect() };
            for &tri in idx.as_chunks::<3>().0 { faces.push(tri); materials.push(mat_id); }
        }
    }
    if seen_mats.len() <= 1 && material_names.is_empty() { materials.clear(); }
    let normals = (has_normals && normals_all.len() == positions.len()).then_some(normals_all);
    Ok(LoadedMesh { input: MeshInput { positions, faces, forced_seams: vec![], face_groups: vec![] }, materials, material_names, normals })
}

fn write_glb(path: &Path, uv: &UvOutput, normals: Option<&[[f32; 3]]>, mats: &[u32], mat_names: &[String]) -> Result<(), String> {
    let mut groups: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for fi in 0..uv.face_positions.len() { groups.entry(mats.get(fi).copied().unwrap_or(0)).or_default().push(fi); }
    let (mut bin, mut views, mut accs, mut prims, mut gltf_mats) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let push = |bin: &mut Vec<u8>, views: &mut Vec<serde_json::Value>, data: &[u8], target: u32| -> usize {
        while !bin.len().is_multiple_of(4) { bin.push(0); }
        let off = bin.len();
        bin.extend_from_slice(data);
        views.push(serde_json::json!({"buffer": 0, "byteOffset": off, "byteLength": data.len(), "target": target}));
        views.len() - 1
    };
    for (mat_id, f_indices) in &groups {
        let mut vmap: HashMap<(usize, usize), u32> = HashMap::new();
        let (mut pos_b, mut nrm_b, mut uv_b, mut idx_b) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut pmin, mut pmax) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for &fi in f_indices {
            for c in 0..3 {
                let (pi, ti) = (uv.face_positions[fi][c], uv.face_uvs[fi][c]);
                let vid = *vmap.entry((pi, ti)).or_insert_with(|| {
                    let id = (pos_b.len() / 12) as u32;
                    let p = uv.positions[pi].map(|x| x as f32);
                    for a in 0..3 { pmin[a] = pmin[a].min(p[a]); pmax[a] = pmax[a].max(p[a]); pos_b.extend_from_slice(&p[a].to_le_bytes()); }
                    if let Some(n) = normals { for x in n[pi] { nrm_b.extend_from_slice(&x.to_le_bytes()); } }
                    for x in uv.uvs[ti].map(|x| x as f32) { uv_b.extend_from_slice(&x.to_le_bytes()); }
                    id
                });
                idx_b.extend_from_slice(&vid.to_le_bytes());
            }
        }
        let (vcnt, icnt) = (pos_b.len() / 12, idx_b.len() / 4);
        let (pv, pa) = (push(&mut bin, &mut views, &pos_b, 34962), accs.len());
        accs.push(serde_json::json!({"bufferView": pv, "componentType": 5126, "count": vcnt, "type": "VEC3", "min": pmin, "max": pmax}));
        let (tv, ta) = (push(&mut bin, &mut views, &uv_b, 34962), accs.len());
        accs.push(serde_json::json!({"bufferView": tv, "componentType": 5126, "count": vcnt, "type": "VEC2"}));
        let mut attrs = serde_json::json!({"POSITION": pa, "TEXCOORD_0": ta});
        if normals.is_some() {
            let (nv, na) = (push(&mut bin, &mut views, &nrm_b, 34962), accs.len());
            accs.push(serde_json::json!({"bufferView": nv, "componentType": 5126, "count": vcnt, "type": "VEC3"}));
            attrs["NORMAL"] = serde_json::json!(na);
        }
        let (iv, ia) = (push(&mut bin, &mut views, &idx_b, 34963), accs.len());
        accs.push(serde_json::json!({"bufferView": iv, "componentType": 5125, "count": icnt, "type": "SCALAR"}));
        let m_name = mat_names.get(*mat_id as usize).cloned().unwrap_or_else(|| format!("mat_{mat_id}"));
        prims.push(serde_json::json!({"attributes": attrs, "indices": ia, "material": gltf_mats.len()}));
        gltf_mats.push(serde_json::json!({"name": m_name}));
    }
    while !bin.len().is_multiple_of(4) { bin.push(0); }
    let gltf = serde_json::json!({
        "asset": {"version": "2.0", "generator": "plumb-uv-foil"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"name": "unwrapped", "primitives": prims}],
        "materials": gltf_mats, "accessors": accs, "bufferViews": views, "buffers": [{"byteLength": bin.len()}]
    });
    let mut jb = serde_json::to_vec(&gltf).map_err(|e| e.to_string())?;
    while !jb.len().is_multiple_of(4) { jb.push(b' '); }
    let total = 28 + jb.len() + bin.len();
    let mut out = Vec::with_capacity(total);
    for chunk in [b"glTF".as_slice(), &2u32.to_le_bytes(), &(total as u32).to_le_bytes(), &(jb.len() as u32).to_le_bytes(), b"JSON", &jb, &(bin.len() as u32).to_le_bytes(), b"BIN\0", &bin] {
        out.extend_from_slice(chunk);
    }
    fs::write(path, out).map_err(|e| format!("Write GLB {}: {e}", path.display()))
}

fn build_protected_edges(mesh: &MeshInput, spec: &str, front: &str, materials: &[u32]) -> Result<Vec<[usize; 2]>, String> {
    let p = Path::new(spec);
    if p.exists() {
        let text = fs::read_to_string(p).map_err(|e| e.to_string())?;
        if let Ok(edges) = serde_json::from_str::<Vec<[usize; 2]>>(&text) { return Ok(edges); }
        return Ok(text.lines().filter_map(|l| {
            let mut it = l.split_whitespace();
            Some([it.next()?.parse().ok()?, it.next()?.parse().ok()?])
        }).collect());
    }
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for v in &mesh.positions { for a in 0..3 { lo[a] = lo[a].min(v[a]); hi[a] = hi[a].max(v[a]); } }
    let ext = [0, 1, 2].map(|a| (hi[a] - lo[a]).max(1e-6));
    let fdir = match front.trim_start_matches('+') {
        "-x" => [-1.0, 0.0, 0.0], "x" => [1.0, 0.0, 0.0], "-y" => [0.0, -1.0, 0.0],
        "y" => [0.0, 1.0, 0.0], "-z" => [0.0, 0.0, -1.0], _ => [0.0, 0.0, 1.0],
    };
    let zones: Vec<&str> = spec.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
    const VALID_ZONES: &[&str] = &["face", "chest", "bust", "glute", "front-hero"];
    if zones.is_empty() {
        return Err(format!("Empty --protected-regions spec. Valid regions: {} (or an edge-list file path)", VALID_ZONES.join(", ")));
    }
    for &z in &zones {
        if !VALID_ZONES.contains(&z) {
            return Err(format!("Unknown --protected-regions token '{z}'. Valid regions: {} (or an edge-list file path)", VALID_ZONES.join(", ")));
        }
    }
    let in_zone = |c: [f64; 3], n: [f64; 3]| -> bool {
        let h = (c[1] - lo[1]) / ext[1];
        let x_n = ((c[0] - 0.5 * (lo[0] + hi[0])) / (0.5 * ext[0])).abs();
        let dot = n[0] * fdir[0] + n[1] * fdir[1] + n[2] * fdir[2];
        zones.iter().any(|&z| match z {
            "face" => (0.94..=0.97).contains(&h) && x_n < 0.18 && dot > 0.88,
            "chest" | "bust" => (0.70..=0.80).contains(&h) && x_n < 0.32 && dot > 0.75,
            "glute" => (0.48..=0.54).contains(&h) && (0.05..=0.28).contains(&x_n) && dot < -0.82,
            "front-hero" => ((0.94..=0.97).contains(&h) && x_n < 0.18 && dot > 0.88)
                || ((0.70..=0.80).contains(&h) && x_n < 0.32 && dot > 0.75),
            _ => false,
        })
    };
    let mut edge_faces: HashMap<[usize; 2], Vec<usize>> = HashMap::new();
    let mut face_ok = vec![false; mesh.faces.len()];
    let mut face_nrm = vec![[0.0; 3]; mesh.faces.len()];
    for (fi, f) in mesh.faces.iter().enumerate() {
        let [p0, p1, p2] = f.map(|i| mesh.positions[i]);
        let c = [0, 1, 2].map(|a| (p0[a] + p1[a] + p2[a]) / 3.0);
        let (u, v) = ([0, 1, 2].map(|a| p1[a] - p0[a]), [0, 1, 2].map(|a| p2[a] - p0[a]));
        let cr = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        let len = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt().max(1e-12);
        face_nrm[fi] = [cr[0] / len, cr[1] / len, cr[2] / len];
        face_ok[fi] = in_zone(c, face_nrm[fi]);
        for k in 0..3 { let (a, b) = (f[k], f[(k + 1) % 3]); edge_faces.entry([a.min(b), a.max(b)]).or_default().push(fi); }
    }
    let bnd_verts: HashSet<usize> = edge_faces.iter().filter(|(_, fs)| fs.len() != 2).flat_map(|(e, _)| *e).collect();
    Ok(edge_faces.into_iter().filter_map(|(e, fs)| {
        let same_mat = materials.is_empty() || fs.windows(2).all(|w| materials[w[0]] == materials[w[1]]);
        let smooth = fs.len() == 2 && !bnd_verts.contains(&e[0]) && !bnd_verts.contains(&e[1]) && {
            let (a, b) = (face_nrm[fs[0]], face_nrm[fs[1]]);
            a[0] * b[0] + a[1] * b[1] + a[2] * b[2] > 0.96
        };
        (smooth && face_ok[fs[0]] && face_ok[fs[1]] && same_mat).then_some(e)
    }).collect())
}

fn pack_udim_by_material(uv: &UvOutput, mats: &[u32], config: &UnwrapConfig) -> Result<(UvOutput, usize), String> {
    let mut by_mat: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (fi, &m) in mats.iter().enumerate() { by_mat.entry(m).or_default().push(fi); }
    if by_mat.len() <= 1 { return Ok((uv.clone(), 1)); }
    let mut out = UvOutput { positions: uv.positions.clone(), face_positions: uv.face_positions.clone(), uvs: vec![], face_uvs: vec![[0; 3]; uv.face_positions.len()] };
    let tiles = by_mat.len();
    for (tile_idx, (_, fis)) in by_mat.into_iter().enumerate() {
        let sub = UvOutput { positions: uv.positions.clone(), uvs: uv.uvs.clone(), face_positions: fis.iter().map(|&i| uv.face_positions[i]).collect(), face_uvs: fis.iter().map(|&i| uv.face_uvs[i]).collect() };
        let (packed, _) = pack_uvs(&sub, config)?;
        let base = out.uvs.len();
        out.uvs.extend(packed.uvs.into_iter().map(|[u, v]| [u + tile_idx as f64, v]));
        for (&g_fi, l_fuv) in fis.iter().zip(packed.face_uvs) { out.face_uvs[g_fi] = l_fuv.map(|i| base + i); }
    }
    Ok((out, tiles))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (mut input_p, mut output_p, mut diag_p) = (None::<PathBuf>, None::<PathBuf>, None::<PathBuf>);
    let (mut preset, mut front, mut symmetry) = ("balanced".to_string(), "auto".to_string(), "none".to_string());
    let (mut protected_spec, mut split_by_mat, mut optimize, mut diagnose_flag) = (None::<String>, false, false, false);
    let mut config = UnwrapConfig::default();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--input" | "-i" => { i += 1; input_p = args.get(i).map(PathBuf::from); }
            "--output" | "-o" => { i += 1; output_p = args.get(i).map(PathBuf::from); }
            "--preset" => { i += 1; if let Some(v) = args.get(i) { preset = v.clone(); } }
            "--front" => { i += 1; if let Some(v) = args.get(i) { front = v.clone(); } }
            "--symmetry" => { i += 1; if let Some(v) = args.get(i) { symmetry = v.clone(); } }
            "--protected-regions" => { i += 1; protected_spec = args.get(i).cloned(); }
            "--split-by-material" => { split_by_mat = true; }
            "--optimize" => { optimize = true; }
            "--diagnose" => {
                diagnose_flag = true;
                if args.get(i + 1).is_some_and(|v| !v.starts_with('-')) { i += 1; diag_p = Some(PathBuf::from(&args[i])); }
            }
            "--res" => {
                i += 1;
                let v = args.get(i).unwrap_or_else(|| { eprintln!("Missing value for --res"); std::process::exit(2); });
                config.resolution = v.parse().unwrap_or_else(|e| { eprintln!("Invalid value for --res '{v}': {e}"); std::process::exit(2); });
            }
            "--margin-px" => {
                i += 1;
                let v = args.get(i).unwrap_or_else(|| { eprintln!("Missing value for --margin-px"); std::process::exit(2); });
                config.margin_px = v.parse().unwrap_or_else(|e| { eprintln!("Invalid value for --margin-px '{v}': {e}"); std::process::exit(2); });
            }
            "--sd-limit" => {
                i += 1;
                let v = args.get(i).unwrap_or_else(|| { eprintln!("Missing value for --sd-limit"); std::process::exit(2); });
                config.sd_limit = v.parse().unwrap_or_else(|e| { eprintln!("Invalid value for --sd-limit '{v}': {e}"); std::process::exit(2); });
            }
            "--no-weld" => { config.weld_positions = false; }
            other => { eprintln!("Unknown argument: {other}"); std::process::exit(2); }
        }
        i += 1;
    }
    let in_path = input_p.unwrap_or_else(|| { eprintln!("Missing --input <obj|glb>"); std::process::exit(2); });
    let loaded = match in_path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase().as_str() {
        "glb" => load_glb(&in_path), _ => load_obj(&in_path),
    }.unwrap_or_else(|e| { eprintln!("Load failed: {e}"); std::process::exit(1); });

    let t0 = Instant::now();
    let norm_front = front.strip_prefix('+').unwrap_or(&front).to_string();
    let mut norm_sym = if symmetry == "none" { "off".to_string() } else { symmetry.clone() };
    let mats_active = if split_by_mat { loaded.materials.clone() } else { Vec::new() };
    let protected_edges = match &protected_spec {
        Some(spec) => build_protected_edges(&loaded.input, spec, &norm_front, &mats_active)
            .unwrap_or_else(|e| { eprintln!("Protected regions error: {e}"); std::process::exit(1); }),
        None => Vec::new(),
    };
    if !protected_edges.is_empty() && norm_sym != "off" {
        eprintln!("Note: foil-core disables symmetry when explicit --protected-regions edges are locked.");
        norm_sym = "off".into();
    }
    let mut tm = ToolMesh::new(loaded.input.clone());
    tm.materials = mats_active.clone();
    tm.protected_edges = protected_edges.clone();
    let mut req = ToolRequest::new(Operation::Unwrap, vec![tm]);
    req.resolution = config.resolution;
    req.margin_px = config.margin_px;
    req.weld_positions = config.weld_positions;
    req.preset = preset.clone();
    req.front = norm_front;
    req.symmetry = norm_sym.clone();

    let res = run_tools(req).unwrap_or_else(|e| { eprintln!("Unwrap failed: {e}"); std::process::exit(1); });
    let mut uv_out = UvOutput { positions: loaded.input.positions.clone(), face_positions: loaded.input.faces.clone(), uvs: res.meshes[0].uvs.clone(), face_uvs: res.meshes[0].face_uvs.clone() };
    if optimize {
        uv_out = optimize_uvs(&uv_out, &config).unwrap_or_else(|e| { eprintln!("Optimize failed: {e}"); std::process::exit(1); }).0;
    }
    let udim_tiles = if split_by_mat && !mats_active.is_empty() {
        let (packed, tiles) = pack_udim_by_material(&uv_out, &mats_active, &config)
            .unwrap_or_else(|e| { eprintln!("UDIM pack failed: {e}"); std::process::exit(1); });
        uv_out = packed;
        tiles
    } else { 1 };
    let runtime_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if let Some(out_path) = output_p {
        if let Some(p) = out_path.parent() { let _ = fs::create_dir_all(p); }
        let ext = out_path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
        let w = if ext == "glb" {
            write_glb(&out_path, &uv_out, loaded.normals.as_deref(), &loaded.materials, &loaded.material_names)
        } else {
            fs::write(&out_path, format_uv_obj(&uv_out)).map_err(|e| e.to_string())
        };
        if let Err(e) = w { eprintln!("Write failed: {e}"); std::process::exit(1); }
    }
    if diagnose_flag {
        let corner_uvs: Vec<[f64; 2]> = uv_out.face_uvs.iter().flat_map(|f| f.map(|k| uv_out.uvs[k])).collect();
        let diag = diagnostics::diagnose(&loaded.input, &corner_uvs, config.resolution, config.margin_px, 16.0, 2.0, config.weld_positions)
            .unwrap_or_else(|e| { eprintln!("Diagnose failed: {e}"); std::process::exit(1); });
        let mut stretches: Vec<f64> = diag.faces.iter().filter(|f| f.stretch > 0.0).map(|f| f.stretch).collect();
        stretches.sort_by(f64::total_cmp);
        let mean_stretch = if stretches.is_empty() { 0.0 } else { stretches.iter().sum::<f64>() / stretches.len() as f64 };
        let p95_stretch = if stretches.is_empty() { 0.0 } else { stretches[(stretches.len() - 1) * 95 / 100] };
        let uv_area: f64 = uv_out.face_uvs.iter().map(|f| {
            let [a, b, c] = f.map(|k| uv_out.uvs[k]);
            0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs()
        }).sum();
        let report = DiagnoseReport {
            island_count: diag.island_count, flipped_tris: diag.faces.iter().filter(|f| f.flags & FLIPPED != 0).count(),
            overlap_count: diag.overlap_pairs, degenerate_tris: diag.faces.iter().filter(|f| f.flags & DEGENERATE != 0).count(),
            stretched_tris: diag.faces.iter().filter(|f| f.flags & STRETCHED != 0).count(),
            mean_stretch, p95_stretch, packing_efficiency: uv_area / udim_tiles as f64, runtime_ms,
            face_count: loaded.input.faces.len(), vertex_count: loaded.input.positions.len(),
            protected_edges_count: protected_edges.len(), udim_tiles, preset, front, symmetry: norm_sym, optimized: optimize,
        };
        let json = serde_json::to_string_pretty(&report).unwrap();
        if let Some(dp) = diag_p {
            if let Some(p) = dp.parent() { let _ = fs::create_dir_all(p); }
            fs::write(&dp, &json).unwrap_or_else(|e| { eprintln!("Write diagnose failed: {e}"); std::process::exit(1); });
        } else { println!("{json}"); }
    }
}
