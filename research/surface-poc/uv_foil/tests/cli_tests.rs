use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_plumb-uv-foil"))
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("plumb-uv-foil-test-{name}-{}", std::process::id()));
    let _ = fs::create_dir_all(&dir);
    dir
}

/// Watertight X-symmetric box split cleanly along the X=0 center plane.
fn x_symmetric_box_obj() -> String {
    // 12 vertices: left (x=-1), center (x=0), right (x=+1) for y in {0,1}, z in {0,1}
    // Each face is split at x=0 so no triangle straddles the symmetry plane.
    "\
v -1 0 0
v  0 0 0
v  1 0 0
v -1 1 0
v  0 1 0
v  1 1 0
v -1 0 1
v  0 0 1
v  1 0 1
v -1 1 1
v  0 1 1
v  1 1 1
usemtl Body
f 1 5 2
f 1 4 5
f 3 2 5
f 3 5 6
f 7 8 11
f 7 11 10
f 9 11 8
f 9 12 11
f 1 7 10
f 1 10 4
f 3 12 9
f 3 6 12
usemtl Head
f 4 11 5
f 4 10 11
f 6 5 11
f 6 11 12
f 1 2 8
f 1 8 7
f 3 8 2
f 3 9 8
"
    .to_string()
}

#[test]
fn test_obj_unwrap_presets_and_optimize() {
    let dir = temp_dir("presets");
    let inp = dir.join("box.obj");
    fs::write(&inp, x_symmetric_box_obj()).unwrap();

    for preset in ["balanced", "fewer-islands", "low-stretch", "compact"] {
        let out = dir.join(format!("out_{preset}.obj"));
        let diag = dir.join(format!("diag_{preset}.json"));
        let status = Command::new(bin())
            .args([
                "--input", inp.to_str().unwrap(),
                "--output", out.to_str().unwrap(),
                "--preset", preset,
                "--front", "+z",
                "--optimize",
                "--diagnose", diag.to_str().unwrap(),
            ])
            .status()
            .unwrap();
        assert!(status.success(), "preset {preset} failed");
        let rep: serde_json::Value = serde_json::from_str(&fs::read_to_string(&diag).unwrap()).unwrap();
        assert_eq!(rep["flipped_tris"], 0, "flipped tris in {preset}");
        assert_eq!(rep["overlap_count"], 0, "overlaps in {preset}");
        assert!(rep["island_count"].as_u64().unwrap() >= 1);
        assert!(rep["mean_stretch"].as_f64().unwrap() >= 1.0);
        assert!(rep["packing_efficiency"].as_f64().unwrap() > 0.0);
        assert!(fs::read_to_string(&out).unwrap().contains("vt "));
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_x_symmetry_unwrap() {
    let dir = temp_dir("sym");
    let inp = dir.join("sym.obj");
    let out = dir.join("sym_out.glb");
    let diag = dir.join("sym_diag.json");
    fs::write(&inp, x_symmetric_box_obj()).unwrap();

    let status = Command::new(bin())
        .args([
            "--input", inp.to_str().unwrap(),
            "--output", out.to_str().unwrap(),
            "--preset", "balanced",
            "--front", "+z",
            "--symmetry", "x",
            "--diagnose", diag.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success(), "symmetry x unwrap failed");
    let rep: serde_json::Value = serde_json::from_str(&fs::read_to_string(&diag).unwrap()).unwrap();
    assert_eq!(rep["flipped_tris"], 0);
    assert_eq!(rep["overlap_count"], 0);
    assert_eq!(rep["symmetry"], "x");
    let glb_bytes = fs::read(&out).unwrap();
    assert_eq!(&glb_bytes[0..4], b"glTF");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_split_by_material_udim_and_glb_roundtrip() {
    let dir = temp_dir("udim");
    let inp = dir.join("mat.obj");
    let mid_glb = dir.join("mat.glb");
    let out_glb = dir.join("mat_udim.glb");
    let diag = dir.join("udim_diag.json");
    fs::write(&inp, x_symmetric_box_obj()).unwrap();

    // First convert OBJ -> GLB with 2 materials preserved
    assert!(Command::new(bin())
        .args(["--input", inp.to_str().unwrap(), "--output", mid_glb.to_str().unwrap()])
        .status()
        .unwrap()
        .success());

    // Now unwrap GLB -> GLB with --split-by-material (UDIM 1001 Body / 1002 Head)
    let status = Command::new(bin())
        .args([
            "--input", mid_glb.to_str().unwrap(),
            "--output", out_glb.to_str().unwrap(),
            "--preset", "balanced",
            "--front", "-y",
            "--split-by-material",
            "--optimize",
            "--diagnose", diag.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success(), "GLB UDIM unwrap failed");
    let rep: serde_json::Value = serde_json::from_str(&fs::read_to_string(&diag).unwrap()).unwrap();
    assert_eq!(rep["udim_tiles"], 2);
    assert_eq!(rep["flipped_tris"], 0);
    assert_eq!(rep["overlap_count"], 0);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_protected_edges_file() {
    let dir = temp_dir("protected");
    let inp = dir.join("box.obj");
    let edges = dir.join("edges.json");
    let diag = dir.join("prot_diag.json");
    fs::write(&inp, x_symmetric_box_obj()).unwrap();
    // Protect edge between vertex 0 and vertex 4 (1-indexed: 1 and 5, shared by faces 1 2 5 & 1 5 4)
    fs::write(&edges, "[[0, 4]]").unwrap();

    let status = Command::new(bin())
        .args([
            "--input", inp.to_str().unwrap(),
            "--front", "+z",
            "--protected-regions", edges.to_str().unwrap(),
            "--diagnose", diag.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success(), "protected edge unwrap failed");
    let rep: serde_json::Value = serde_json::from_str(&fs::read_to_string(&diag).unwrap()).unwrap();
    assert_eq!(rep["protected_edges_count"], 1);
    assert_eq!(rep["flipped_tris"], 0);
    assert_eq!(rep["overlap_count"], 0);
    let _ = fs::remove_dir_all(&dir);
}
