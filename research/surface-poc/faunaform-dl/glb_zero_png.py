"""GLB loader, 48-bone LBS pose evaluator, and Zero-PNG GLB exporter.

Reads the canonical Avian LOD0 22K mother GLB (--source-glb), evaluates NLA
animation clips (including attack_jump_flap), and exports Zero-PNG GLBs that
preserve all 48 joints, 5 NLA clips, and neural vertex attributes with ZERO
embedded PNG images or textures.

License: MIT / Apache-2.0.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import struct
from typing import Dict, List, Tuple

import numpy as np

from fauna_pipe import FaunaRecipe

_COMP_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_TYPE_COUNT = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


@dataclass
class MotherMesh:
    gltf: Dict[str, object]
    blob: bytes
    positions: np.ndarray       # (V, 3) float32
    normals: np.ndarray         # (V, 3) float32
    uvs: np.ndarray             # (V, 2) float32
    joints: np.ndarray          # (V, 4) uint16
    weights: np.ndarray         # (V, 4) float32
    prim_ids: np.ndarray        # (V,) uint32  (0..4 material slot)
    indices: np.ndarray         # (I,) uint32  global vertex indices
    prim_ranges: List[Tuple[int, int]]  # (start_v, count_v) per primitive
    joint_names: List[str]
    joint_nodes: List[int]
    inv_bind_mats: np.ndarray   # (48, 4, 4) float32
    clip_names: List[str]


def _read_accessor(gltf: Dict[str, object], blob: bytes, acc_idx: int) -> np.ndarray:
    accessors = gltf["accessors"]  # type: ignore[index]
    buffer_views = gltf["bufferViews"]  # type: ignore[index]
    if not (0 <= acc_idx < len(accessors)):
        raise ValueError(f"Accessor index out of range: {acc_idx}")
    acc = accessors[acc_idx]
    bv_idx = int(acc["bufferView"])
    if not (0 <= bv_idx < len(buffer_views)):
        raise ValueError(f"BufferView index out of range: {bv_idx}")
    bv = buffer_views[bv_idx]
    bv_off = int(bv.get("byteOffset", 0))
    acc_off = int(acc.get("byteOffset", 0))
    off = bv_off + acc_off
    dtype = _COMP_DTYPE[int(acc["componentType"])]
    nc = _TYPE_COUNT[str(acc["type"])]
    count = int(acc["count"])
    stride = int(bv.get("byteStride", 0))
    item_bytes = np.dtype(dtype).itemsize * nc
    needed = (count * stride) if (stride and stride != item_bytes) else (count * item_bytes)
    if bv_off < 0 or acc_off < 0 or count < 0 or off + needed > len(blob):
        raise ValueError(f"Accessor {acc_idx} exceeds GLB binary buffer bounds")
    if stride and stride != item_bytes:
        raw = np.frombuffer(blob, dtype=np.uint8, count=count * stride, offset=off)
        raw = raw.reshape(count, stride)[:, :item_bytes]
        arr = np.frombuffer(raw.tobytes(), dtype=dtype).reshape(count, nc)
    else:
        arr = np.frombuffer(blob, dtype=dtype, count=count * nc, offset=off).reshape(count, nc)
    return arr.copy()


def load_mother_glb(path: Path) -> MotherMesh:
    """Load the 22K Avian LOD0 mother GLB with strict header, chunk, and float validation."""
    data = path.read_bytes()
    if len(data) < 28:
        raise ValueError(f"GLB file too small ({len(data)} bytes): {path}")
    magic, ver, total = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67 or ver != 2 or total != len(data):
        raise ValueError(f"Invalid GLB header (magic={magic:#x}, ver={ver}, len={total} vs {len(data)})")
    jlen, jtype = struct.unpack_from("<II", data, 12)
    if jtype != 0x4E4F534A or 20 + jlen > len(data):
        raise ValueError("Invalid or out-of-bounds JSON chunk in GLB")
    gltf = json.loads(data[20 : 20 + jlen].decode("utf-8"))
    boff = 20 + jlen
    if boff + 8 > len(data):
        raise ValueError("Missing BIN chunk header in GLB")
    blen, btype = struct.unpack_from("<II", data, boff)
    if btype != 0x004E4942 or boff + 8 + blen > len(data):
        raise ValueError("Invalid or out-of-bounds BIN chunk in GLB")
    blob = data[boff + 8 : boff + 8 + blen]

    pos_l, nrm_l, uv_l, jnt_l, wgt_l, pid_l, idx_l = [], [], [], [], [], [], []
    prim_ranges: List[Tuple[int, int]] = []
    v_off = 0
    for pi, pr in enumerate(gltf["meshes"][0]["primitives"]):
        attrs = pr["attributes"]
        p = _read_accessor(gltf, blob, attrs["POSITION"]).astype(np.float32)
        n = _read_accessor(gltf, blob, attrs["NORMAL"]).astype(np.float32)
        uv = _read_accessor(gltf, blob, attrs["TEXCOORD_0"]).astype(np.float32)
        j = _read_accessor(gltf, blob, attrs["JOINTS_0"]).astype(np.uint16)
        w = _read_accessor(gltf, blob, attrs["WEIGHTS_0"]).astype(np.float32)
        if not (np.isfinite(p).all() and np.isfinite(n).all() and np.isfinite(uv).all() and np.isfinite(w).all()):
            raise ValueError(f"Non-finite vertex attribute in primitive {pi}")
        w_sum = np.maximum(w.sum(axis=1, keepdims=True), 1e-6)
        w = w / w_sum
        ind = _read_accessor(gltf, blob, pr["indices"]).reshape(-1).astype(np.uint32) + v_off

        pos_l.append(p)
        nrm_l.append(n)
        uv_l.append(uv)
        jnt_l.append(j)
        wgt_l.append(w)
        pid_l.append(np.full(len(p), pi, dtype=np.uint32))
        idx_l.append(ind)
        prim_ranges.append((v_off, len(p)))
        v_off += len(p)

    skin = gltf["skins"][0]
    joint_nodes = [int(i) for i in skin["joints"]]
    joint_names = [str(gltf["nodes"][ni].get("name", f"j_{ni}")) for ni in joint_nodes]
    ibm_raw = _read_accessor(gltf, blob, skin["inverseBindMatrices"]).astype(np.float32)
    if not np.isfinite(ibm_raw).all():
        raise ValueError("Non-finite inverseBindMatrices in GLB")
    # glTF matrices are column-major -> transpose to row-major (48, 4, 4)
    inv_bind_mats = ibm_raw.reshape(-1, 4, 4).transpose(0, 2, 1).copy()
    clip_names = [str(a.get("name", f"clip_{i}")) for i, a in enumerate(gltf.get("animations", []))]

    return MotherMesh(
        gltf=gltf,
        blob=blob,
        positions=np.concatenate(pos_l, axis=0),
        normals=np.concatenate(nrm_l, axis=0),
        uvs=np.concatenate(uv_l, axis=0),
        joints=np.concatenate(jnt_l, axis=0),
        weights=np.concatenate(wgt_l, axis=0),
        prim_ids=np.concatenate(pid_l, axis=0),
        indices=np.concatenate(idx_l, axis=0),
        prim_ranges=prim_ranges,
        joint_names=joint_names,
        joint_nodes=joint_nodes,
        inv_bind_mats=inv_bind_mats,
        clip_names=clip_names,
    )


def _quat_to_mat4(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q / max(float(np.linalg.norm(q)), 1e-8)
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = 1 - 2 * (y * y + z * z)
    m[0, 1] = 2 * (x * y - z * w)
    m[0, 2] = 2 * (x * z + y * w)
    m[1, 0] = 2 * (x * y + z * w)
    m[1, 1] = 1 - 2 * (x * x + z * z)
    m[1, 2] = 2 * (y * z - x * w)
    m[2, 0] = 2 * (x * z - y * w)
    m[2, 1] = 2 * (y * z + x * w)
    m[2, 2] = 1 - 2 * (x * x + y * y)
    return m


def _trs_to_mat4(t: np.ndarray, r: np.ndarray, s: np.ndarray) -> np.ndarray:
    m = _quat_to_mat4(r)
    m[:3, 0] *= s[0]
    m[:3, 1] *= s[1]
    m[:3, 2] *= s[2]
    m[:3, 3] = t
    return m


def evaluate_clip_skin_matrices(mesh: MotherMesh, clip_name: str, phase01: float) -> np.ndarray:
    """Evaluate 48 bone skinning matrices (row-major float32 [48,4,4]) for a clip at phase in [0,1]."""
    nodes = mesh.gltf["nodes"]  # type: ignore[index]
    n_nodes = len(nodes)
    trans = [np.array(n.get("translation", [0.0, 0.0, 0.0]), dtype=np.float32) for n in nodes]
    rots = [np.array(n.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float32) for n in nodes]
    scales = [np.array(n.get("scale", [1.0, 1.0, 1.0]), dtype=np.float32) for n in nodes]

    anims = mesh.gltf.get("animations", [])  # type: ignore[union-attr]
    anim = next((a for a in anims if a.get("name") == clip_name), None)
    if anim is not None:
        max_t = 0.0
        for s in anim["samplers"]:
            ts = _read_accessor(mesh.gltf, mesh.blob, s["input"]).reshape(-1)
            if len(ts):
                max_t = max(max_t, float(ts[-1]))
        t_eval = float(np.clip(phase01, 0.0, 1.0)) * max_t
        for ch in anim["channels"]:
            tgt = ch["target"]
            ni = int(tgt["node"])
            path = str(tgt["path"])
            smp = anim["samplers"][int(ch["sampler"])]
            ts = _read_accessor(mesh.gltf, mesh.blob, smp["input"]).reshape(-1)
            vals = _read_accessor(mesh.gltf, mesh.blob, smp["output"])
            if len(ts) == 0:
                continue
            i1 = int(np.searchsorted(ts, t_eval, side="right"))
            if i1 <= 0:
                v = vals[0]
            elif i1 >= len(ts):
                v = vals[-1]
            else:
                i0 = i1 - 1
                alpha = float((t_eval - ts[i0]) / max(float(ts[i1] - ts[i0]), 1e-6))
                if path == "rotation":
                    q0, q1 = vals[i0], vals[i1]
                    if float(np.dot(q0, q1)) < 0.0:
                        q1 = -q1
                    v = (1.0 - alpha) * q0 + alpha * q1
                    v = v / max(float(np.linalg.norm(v)), 1e-8)
                else:
                    v = (1.0 - alpha) * vals[i0] + alpha * vals[i1]
            if path == "translation":
                trans[ni] = v.astype(np.float32)
            elif path == "rotation":
                rots[ni] = v.astype(np.float32)
            elif path == "scale":
                scales[ni] = v.astype(np.float32)

    parent = [-1] * n_nodes
    for pi, n in enumerate(nodes):
        for ci in n.get("children", []):
            parent[int(ci)] = pi

    world: List[np.ndarray | None] = [None] * n_nodes

    def get_world(i: int) -> np.ndarray:
        if world[i] is not None:
            return world[i]  # type: ignore[return-value]
        loc = _trs_to_mat4(trans[i], rots[i], scales[i])
        world[i] = loc if parent[i] < 0 else (get_world(parent[i]) @ loc)
        return world[i]  # type: ignore[return-value]

    skin_mats = np.zeros((len(mesh.joint_nodes), 4, 4), dtype=np.float32)
    for ji, ni in enumerate(mesh.joint_nodes):
        skin_mats[ji] = get_world(ni) @ mesh.inv_bind_mats[ji]
    return skin_mats


def recompute_vertex_normals(positions: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Area-weighted smooth vertex normals."""
    tris = indices.reshape(-1, 3)
    v0, v1, v2 = positions[tris[:, 0]], positions[tris[:, 1]], positions[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    acc = np.zeros_like(positions, dtype=np.float32)
    np.add.at(acc, tris[:, 0], fn)
    np.add.at(acc, tris[:, 1], fn)
    np.add.at(acc, tris[:, 2], fn)
    ln = np.linalg.norm(acc, axis=1, keepdims=True)
    return np.where(ln > 1e-8, acc / np.maximum(ln, 1e-8), np.array([0.0, 1.0, 0.0], dtype=np.float32))


def export_zero_png_glb(
    mesh: MotherMesh,
    deformed_positions: np.ndarray,
    deformed_normals: np.ndarray,
    color0_rgba_u8: np.ndarray,
    recipe: FaunaRecipe,
    out_path: Path,
) -> Dict[str, object]:
    """Export a ZERO-PNG GLB preserving 48 bones, 5 NLA clips, and .pipe metadata."""
    new_gltf = json.loads(json.dumps(mesh.gltf))
    # Strip ALL images, textures, and samplers (100% ZERO-PNG law!)
    img_bvs = {int(img["bufferView"]) for img in new_gltf.get("images", []) if "bufferView" in img}
    new_gltf.pop("images", None)
    new_gltf.pop("textures", None)
    new_gltf.pop("samplers", None)

    for mat in new_gltf.get("materials", []):
        pbr = mat.setdefault("pbrMetallicRoughness", {})
        pbr.pop("baseColorTexture", None)
        pbr.pop("metallicRoughnessTexture", None)
        pbr["baseColorFactor"] = [recipe.mat_tint[0], recipe.mat_tint[1], recipe.mat_tint[2], 1.0]
        pbr["metallicFactor"] = 0.0
        pbr["roughnessFactor"] = float(np.clip(0.45 + recipe.mat_rough_bias, 0.15, 0.92))
        mat.pop("normalTexture", None)
        mat.pop("occlusionTexture", None)
        mat.pop("emissiveTexture", None)
        mat["extras"] = {
            "fauna_pipe": f"recipes/{recipe.species}.fauna.pipe",
            "mat_pipe": recipe.material_recipe,
            "shader_backend": "slang_procedural_zero_png",
            "zero_png": True,
        }

    # Rebuild compact binary buffer excluding image bufferViews, updating POS/NRM/COLOR_0
    old_bvs = new_gltf["bufferViews"]
    pos_bvs: Dict[int, np.ndarray] = {}
    nrm_bvs: Dict[int, np.ndarray] = {}
    col_bvs: Dict[int, np.ndarray] = {}

    for pi, pr in enumerate(new_gltf["meshes"][0]["primitives"]):
        s_v, cnt_v = mesh.prim_ranges[pi]
        p_slice = deformed_positions[s_v : s_v + cnt_v].astype(np.float32)
        n_slice = deformed_normals[s_v : s_v + cnt_v].astype(np.float32)
        c_slice = color0_rgba_u8[s_v : s_v + cnt_v].astype(np.uint8)

        pa = new_gltf["accessors"][pr["attributes"]["POSITION"]]
        na = new_gltf["accessors"][pr["attributes"]["NORMAL"]]
        ca = new_gltf["accessors"][pr["attributes"]["COLOR_0"]]
        pa["min"] = [float(x) for x in p_slice.min(axis=0)]
        pa["max"] = [float(x) for x in p_slice.max(axis=0)]
        pos_bvs[int(pa["bufferView"])] = p_slice
        nrm_bvs[int(na["bufferView"])] = n_slice
        col_bvs[int(ca["bufferView"])] = c_slice

    new_bvs: List[Dict[str, object]] = []
    old_to_new_bv: Dict[int, int] = {}
    chunks: List[bytes] = []
    cur_off = 0

    for old_i, bv in enumerate(old_bvs):
        if old_i in img_bvs:
            continue
        if old_i in pos_bvs:
            raw = pos_bvs[old_i].tobytes()
        elif old_i in nrm_bvs:
            raw = nrm_bvs[old_i].tobytes()
        elif old_i in col_bvs:
            raw = col_bvs[old_i].tobytes()
        else:
            o0 = int(bv.get("byteOffset", 0))
            ln = int(bv["byteLength"])
            raw = mesh.blob[o0 : o0 + ln]
        pad = (4 - (len(raw) % 4)) % 4
        nbv = dict(bv)
        nbv["byteOffset"] = cur_off
        nbv["byteLength"] = len(raw)
        old_to_new_bv[old_i] = len(new_bvs)
        new_bvs.append(nbv)
        chunks.append(raw + b"\x00" * pad)
        cur_off += len(raw) + pad

    new_gltf["bufferViews"] = new_bvs
    for acc in new_gltf["accessors"]:
        if "bufferView" in acc:
            acc["bufferView"] = old_to_new_bv[int(acc["bufferView"])]
        if "sparse" in acc:
            sp = acc["sparse"]
            sp["indices"]["bufferView"] = old_to_new_bv[int(sp["indices"]["bufferView"])]
            sp["values"]["bufferView"] = old_to_new_bv[int(sp["values"]["bufferView"])]
    new_gltf["buffers"] = [{"byteLength": cur_off}]
    new_gltf.setdefault("asset", {})["extras"] = {
        "faunaform_dl": "v1",
        "species": recipe.species,
        "dna": list(recipe.dna),
        "material_recipe": recipe.material_recipe,
        "zero_png": True,
    }

    jbytes = json.dumps(new_gltf, separators=(",", ":")).encode("utf-8")
    jpad = (4 - (len(jbytes) % 4)) % 4
    jbytes += b" " * jpad
    bbytes = b"".join(chunks)
    total_len = 12 + 8 + len(jbytes) + 8 + len(bbytes)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total_len))
        f.write(struct.pack("<II", len(jbytes), 0x4E4F534A))
        f.write(jbytes)
        f.write(struct.pack("<II", len(bbytes), 0x004E4942))
        f.write(bbytes)

    return {
        "path": str(out_path),
        "bytes": total_len,
        "mb": round(total_len / (1024.0 * 1024.0), 3),
        "images": len(new_gltf.get("images", [])),
        "textures": len(new_gltf.get("textures", [])),
        "joints": len(new_gltf["skins"][0]["joints"]),
        "clips": len(new_gltf.get("animations", [])),
        "verts": int(len(deformed_positions)),
    }
