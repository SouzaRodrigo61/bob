#!/usr/bin/env python3
"""Plumb Groom Engine Core v2 — Declarative Deformer Stack (Medusa Nodes Architecture).

3-block pipeline:
  1. GeneratorBlock  — root/guide placement strategy over UV/surface mesh.
  2. DeformerStack   — ordered, reorderable pure operators:
                       Guide, Parting, Clump, Noise, Curl, Children, Trim, LocalDynamics.
  3. VisualizerBlock — primitive mode selection + `freeze: bool` deterministic SHA-256 cache.

Zero species-specific logic lives in this file. License: MIT / Apache-2.0.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from groom_plugin_api import (
    MODE_NAME_TO_ID,
    MODE_VOLUMETRIC_SHELLS,
    StrandPrimitive,
    TractPrimitive,
)

VALID_DEFORMER_OPS = frozenset({
    "Guide", "Parting", "Clump", "Noise", "Curl", "Children", "Trim", "LocalDynamics",
})
Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class GeneratorBlock:
    kind: str = "poisson_disk"
    r_min: float = 0.012
    density: float = 1.0
    seed: int = 42
    params: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class DeformerOp:
    op: str
    params: tuple[tuple[str, Any], ...] = ()
    enabled: bool = True

    def param(self, key: str, default: Any) -> Any:
        for k, v in self.params:
            if k == key:
                return v
        return default

    def to_dict(self) -> dict[str, Any]:
        return {"op": self.op, "enabled": self.enabled, "params": dict(self.params)}


@dataclass(frozen=True)
class VisualizerBlock:
    mode: int = MODE_VOLUMETRIC_SHELLS
    freeze: bool = False


@dataclass(frozen=True)
class DeformerPipelineSpec:
    generator: GeneratorBlock = field(default_factory=GeneratorBlock)
    deformers: tuple[DeformerOp, ...] = ()
    visualizer: VisualizerBlock = field(default_factory=VisualizerBlock)

    def with_deformers(self, ops: Sequence[DeformerOp]) -> DeformerPipelineSpec:
        return DeformerPipelineSpec(self.generator, tuple(ops), self.visualizer)

    def with_freeze(self, freeze: bool) -> DeformerPipelineSpec:
        return DeformerPipelineSpec(self.generator, self.deformers, VisualizerBlock(self.visualizer.mode, freeze))


@dataclass
class DeformerEvalResult:
    primitives: list[Any]
    cache_hash: str
    cache_hit: bool
    applied_ops: list[str]
    local_dynamics_params: dict[str, float]


class DeformerCache:
    """Deterministic SHA-256 cache for frozen Visualizer blocks."""

    def __init__(self) -> None:
        self._store: dict[str, tuple[list[Any], list[str], dict[str, float]]] = {}
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> tuple[list[Any], list[str], dict[str, float]] | None:
        entry = self._store.get(key)
        if entry is None:
            self.misses += 1
            return None
        self.hits += 1
        return copy.deepcopy(entry[0]), list(entry[1]), dict(entry[2])

    def put(self, key: str, prims: list[Any], ops: list[str], dyn: dict[str, float]) -> None:
        self._store[key] = (copy.deepcopy(prims), list(ops), dict(dyn))

    def clear(self) -> None:
        self._store.clear()
        self.hits = self.misses = 0


_GLOBAL_CACHE = DeformerCache()


def _hash01(idx: int, salt: int) -> float:
    x = ((idx * 747796405 + salt * 2891336453) ^ 0x5BF03635) & 0xFFFFFFFF
    x = (((x >> 16) ^ x) * 0x45D9F3B) & 0xFFFFFFFF
    return ((x >> 16) ^ x) / 4294967296.0


def _vadd(a: Vec3, b: Vec3) -> Vec3: return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
def _vsub(a: Vec3, b: Vec3) -> Vec3: return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def _vmul(a: Vec3, s: float) -> Vec3: return (a[0] * s, a[1] * s, a[2] * s)
def _vlerp(a: Vec3, b: Vec3, t: float) -> Vec3: return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)
def _vcross(a: Vec3, b: Vec3) -> Vec3: return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
def _vdist2(a: Vec3, b: Vec3) -> float: return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2


def _vnorm(a: Vec3, fb: Vec3 = (0.0, 1.0, 0.0)) -> Vec3:
    l = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    return (a[0] / l, a[1] / l, a[2] / l) if l > 1e-8 else fb


def _parse_kv_args(arg_str: str) -> tuple[tuple[str, Any], ...]:
    pairs: list[tuple[str, Any]] = []
    for tok in re.split(r",\s*(?=[a-zA-Z_][a-zA-Z0-9_]*\s*=)", arg_str.strip()):
        if "=" not in tok:
            continue
        k, v = [p.strip() for p in tok.split("=", 1)]
        if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
            pairs.append((k, v[1:-1]))
        elif v.lower() in ("true", "false"):
            pairs.append((k, v.lower() == "true"))
        else:
            try:
                pairs.append((k, int(v) if re.fullmatch(r"[-+]?\d+", v) else float(v)))
            except ValueError:
                pairs.append((k, v))
    return tuple(pairs)


def parse_deformer_pipeline(text: str, default_mode: int = MODE_VOLUMETRIC_SHELLS) -> DeformerPipelineSpec:
    """Parse declarative generator, deformer_stack, and visualizer blocks from `.groom.pipe`."""
    gen = GeneratorBlock()
    m_gen = re.search(r'\bgenerator\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\(([^)]*)\)', text)
    if m_gen:
        kvs = dict(_parse_kv_args(m_gen.group(2)))
        gen = GeneratorBlock(
            kind=m_gen.group(1),
            r_min=float(kvs.get("r_min", 0.012)),
            density=float(kvs.get("density", 1.0)),
            seed=int(kvs.get("seed", 42)),
            params=tuple((k, float(v)) for k, v in kvs.items() if isinstance(v, (int, float))),
        )

    ops: list[DeformerOp] = []
    m_stack = re.search(r'\bdeformer_stack\s*=\s*\[([^\]]*)\]', text, re.DOTALL)
    if m_stack:
        for m_op in re.finditer(r'([A-Za-z_][A-Za-z0-9_]*)\(([^)]*)\)', m_stack.group(1)):
            op_name = m_op.group(1)
            if op_name not in VALID_DEFORMER_OPS:
                raise ValueError(f"Unknown deformer op '{op_name}' in .groom.pipe")
            ops.append(DeformerOp(op=op_name, params=_parse_kv_args(m_op.group(2))))

    m_mode = re.search(r'\bmode\s*=\s*"([^"]+)"', text)
    mode = MODE_NAME_TO_ID.get(m_mode.group(1).lower(), default_mode) if m_mode else default_mode
    m_freeze = re.search(r'\bfreeze\s*=\s*(true|false)', text, re.IGNORECASE)
    freeze = m_freeze.group(1).lower() == "true" if m_freeze else False
    return DeformerPipelineSpec(gen, tuple(ops), VisualizerBlock(mode=mode, freeze=freeze))


def compute_pipeline_hash(primitives: Sequence[Any], spec: DeformerPipelineSpec) -> str:
    """Compute a deterministic SHA-256 digest of inputs + 3-block pipeline spec."""
    h = hashlib.sha256()
    payload = {
        "gen": {"kind": spec.generator.kind, "r_min": spec.generator.r_min, "density": spec.generator.density, "seed": spec.generator.seed},
        "ops": [op.to_dict() for op in spec.deformers],
        "vis": {"mode": spec.visualizer.mode, "freeze": spec.visualizer.freeze},
        "n": len(primitives),
    }
    h.update(json.dumps(payload, sort_keys=True).encode("utf-8"))
    for p in primitives:
        if isinstance(p, StrandPrimitive):
            vals = (*p.p0, p.r0, *p.p1, p.r1, *p.p2, p.r2, *p.p3, p.r3, *p.root_nrm, p.flex, *p.tint, p.clump_phase)
        elif isinstance(p, TractPrimitive):
            vals = (float(p.layer_id), *p.root, p.length, *p.direction, p.width, *p.body_nrm, p.arch, *p.tint, p.irid_strength, p.flex)
        else:
            vals = ()
        h.update(",".join(f"{v:.6f}" for v in vals).encode("ascii"))
    return h.hexdigest()


def _op_guide(prims: list[Any], op: DeformerOp, guides: Sequence[Any] | None) -> list[Any]:
    strength = max(0.0, min(1.0, float(op.param("strength", 0.5))))
    k = max(1, int(op.param("k", 3)))
    if not prims or strength <= 1e-6:
        return prims
    ref = list(guides) if guides else prims
    out: list[Any] = []
    for p in prims:
        if isinstance(p, StrandPrimitive):
            dists = sorted(((_vdist2(p.p0, g.p0), g) for g in ref if isinstance(g, StrandPrimitive)), key=lambda x: x[0])[:k]
            wsum, dp1, dp2, dp3 = 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
            for d2, g in dists:
                w = 1.0 / (math.sqrt(d2) + 1e-4)
                wsum += w
                dp1 = _vadd(dp1, _vmul(_vsub(g.p1, g.p0), w))
                dp2 = _vadd(dp2, _vmul(_vsub(g.p2, g.p0), w))
                dp3 = _vadd(dp3, _vmul(_vsub(g.p3, g.p0), w))
            q = copy.copy(p)
            if wsum > 0.0:
                inv = 1.0 / wsum
                q.p1 = _vlerp(p.p1, _vadd(p.p0, _vmul(dp1, inv)), strength)
                q.p2 = _vlerp(p.p2, _vadd(p.p0, _vmul(dp2, inv)), strength)
                q.p3 = _vlerp(p.p3, _vadd(p.p0, _vmul(dp3, inv)), strength)
            out.append(q)
        elif isinstance(p, TractPrimitive):
            dists = sorted(((_vdist2(p.root, g.root), g) for g in ref if isinstance(g, TractPrimitive)), key=lambda x: x[0])[:k]
            acc = (0.0, 0.0, 0.0)
            for d2, g in dists:
                acc = _vadd(acc, _vmul(g.direction, 1.0 / (math.sqrt(d2) + 1e-4)))
            q = copy.copy(p)
            q.direction = _vnorm(_vlerp(p.direction, _vnorm(acc, p.direction), strength), p.direction)
            out.append(q)
    return out


def _op_parting(prims: list[Any], op: DeformerOp) -> list[Any]:
    axis_idx = {"x": 0, "y": 1, "z": 2}.get(str(op.param("axis", "x")).lower(), 0)
    offset, spread = float(op.param("offset", 0.0)), float(op.param("spread", 0.025))
    falloff = max(1e-4, float(op.param("falloff", 0.08)))
    out: list[Any] = []
    for p in prims:
        rp = p.p0 if isinstance(p, StrandPrimitive) else p.root
        coord = rp[axis_idx] - offset
        side = 1.0 if coord >= 0.0 else -1.0
        w = math.exp(-abs(coord) / falloff)
        shift = [0.0, 0.0, 0.0]
        shift[axis_idx] = side * spread * w
        sv = (shift[0], shift[1], shift[2])
        q = copy.copy(p)
        if isinstance(p, StrandPrimitive):
            q.p1, q.p2, q.p3 = _vadd(p.p1, _vmul(sv, 0.45)), _vadd(p.p2, _vmul(sv, 0.85)), _vadd(p.p3, sv)
        elif isinstance(p, TractPrimitive):
            q.direction = _vnorm(_vadd(p.direction, _vmul(sv, 4.0)), p.direction)
        out.append(q)
    return out


def _op_clump(prims: list[Any], op: DeformerOp) -> list[Any]:
    strength = max(0.0, min(1.0, float(op.param("clump_strength", 0.65))))
    radius = max(1e-4, float(op.param("clump_radius", 0.045)))
    root_hold = max(0.0, min(1.0, float(op.param("root_hold", 0.25))))
    if not prims or strength <= 1e-6:
        return prims
    centers: list[Any] = []
    r2 = radius * radius
    for p in prims:
        rp = p.p0 if isinstance(p, StrandPrimitive) else p.root
        if all(_vdist2(rp, c.p0 if isinstance(c, StrandPrimitive) else c.root) >= r2 for c in centers):
            centers.append(p)
    out: list[Any] = []
    for p in prims:
        rp = p.p0 if isinstance(p, StrandPrimitive) else p.root
        nearest = min(centers, key=lambda c: _vdist2(rp, c.p0 if isinstance(c, StrandPrimitive) else c.root))
        q = copy.copy(p)
        if isinstance(p, StrandPrimitive) and isinstance(nearest, StrandPrimitive):
            q.p1 = _vlerp(p.p1, nearest.p1, strength * (1.0 - root_hold) * 0.35)
            q.p2 = _vlerp(p.p2, nearest.p2, strength * 0.70)
            q.p3 = _vlerp(p.p3, nearest.p3, strength)
            q.clump_phase = nearest.clump_phase
        elif isinstance(p, TractPrimitive) and isinstance(nearest, TractPrimitive):
            q.direction = _vnorm(_vlerp(p.direction, nearest.direction, strength * 0.65), p.direction)
        out.append(q)
    return out


def _op_noise(prims: list[Any], op: DeformerOp) -> list[Any]:
    freq, amp, seed = float(op.param("freq", 18.0)), float(op.param("amp", 0.008)), int(op.param("seed", 13))
    out: list[Any] = []
    for idx, p in enumerate(prims):
        q = copy.copy(p)
        if isinstance(p, StrandPrimitive):
            def _nv(pt: Vec3, s: float) -> Vec3:
                return (
                    math.sin(pt[0] * freq + pt[1] * freq * 0.7 + seed + idx * 0.13) * amp * s,
                    math.cos(pt[1] * freq + pt[2] * freq * 0.8 + seed * 1.7 + idx * 0.19) * amp * s * 0.5,
                    math.sin(pt[2] * freq - pt[0] * freq * 0.9 + seed * 2.3 + idx * 0.23) * amp * s,
                )
            q.p1, q.p2, q.p3 = _vadd(p.p1, _nv(p.p1, 0.25)), _vadd(p.p2, _nv(p.p2, 0.65)), _vadd(p.p3, _nv(p.p3, 1.0))
        elif isinstance(p, TractPrimitive):
            nx = math.sin(p.root[0] * freq + seed + idx * 0.17) * amp * 4.0
            nz = math.cos(p.root[2] * freq + seed * 1.9 + idx * 0.29) * amp * 4.0
            q.direction = _vnorm(_vadd(p.direction, (nx, 0.0, nz)), p.direction)
        out.append(q)
    return out


def _op_curl(prims: list[Any], op: DeformerOp) -> list[Any]:
    freq, amp, phase = float(op.param("freq", 2.5)), float(op.param("amp", 0.012)), float(op.param("phase", 0.0))
    out: list[Any] = []
    for idx, p in enumerate(prims):
        q = copy.copy(p)
        if isinstance(p, StrandPrimitive):
            spine = _vnorm(_vsub(p.p3, p.p0), (0.0, -1.0, 0.0))
            b1 = _vnorm(_vcross(p.root_nrm, spine), (1.0, 0.0, 0.0))
            b2 = _vnorm(_vcross(spine, b1), (0.0, 0.0, 1.0))
            ph = phase + p.clump_phase * 6.28318 + idx * 0.07
            def _cv(t: float) -> Vec3:
                ang = ph + t * freq * 6.28318
                w = amp * (t * t)
                return _vadd(_vmul(b1, math.cos(ang) * w), _vmul(b2, math.sin(ang) * w))
            q.p1, q.p2, q.p3 = _vadd(p.p1, _cv(0.33)), _vadd(p.p2, _cv(0.67)), _vadd(p.p3, _cv(1.0))
        elif isinstance(p, TractPrimitive):
            q.arch = p.arch + amp * 12.0 * math.sin(phase + idx * 0.31)
        out.append(q)
    return out


def _op_children(prims: list[Any], op: DeformerOp) -> list[Any]:
    count = max(1, int(op.param("count", 4)))
    radius, jitter, seed = float(op.param("radius", 0.012)), float(op.param("jitter", 0.008)), int(op.param("seed", 71))
    if count <= 1:
        return prims
    out: list[Any] = []
    for p_idx, p in enumerate(prims):
        if isinstance(p, StrandPrimitive):
            n = _vnorm(p.root_nrm)
            t1 = _vnorm(_vcross(n, (1.0, 0.0, 0.0) if abs(n[0]) < 0.85 else (0.0, 1.0, 0.0)))
            t2 = _vnorm(_vcross(n, t1))
            for k in range(count):
                cid = p_idx * count + k
                ang, rad = _hash01(cid, seed + 11) * 6.28318, radius * math.sqrt(_hash01(cid, seed + 23))
                off = _vadd(_vmul(t1, math.cos(ang) * rad), _vmul(t2, math.sin(ang) * rad))
                tip_j = _vadd(_vmul(t1, (_hash01(cid, seed + 37) - 0.5) * 2.0 * jitter), _vmul(t2, (_hash01(cid, seed + 43) - 0.5) * 2.0 * jitter))
                ms = 0.88 + 0.24 * _hash01(cid, seed + 59)
                out.append(StrandPrimitive(
                    p0=_vadd(p.p0, off), r0=p.r0 * 0.90,
                    p1=_vadd(p.p1, _vmul(off, 0.85)), r1=p.r1 * 0.90,
                    p2=_vadd(p.p2, _vadd(_vmul(off, 0.65), _vmul(tip_j, 0.5))), r2=p.r2 * 0.88,
                    p3=_vadd(p.p3, _vadd(_vmul(off, 0.45), tip_j)), r3=p.r3 * 0.85,
                    root_nrm=p.root_nrm, flex=p.flex,
                    tint=(min(1.0, p.tint[0] * ms), min(1.0, p.tint[1] * ms), min(1.0, p.tint[2] * ms)),
                    clump_phase=p.clump_phase,
                ))
        elif isinstance(p, TractPrimitive):
            out.append(p)
    return out


def _op_trim(prims: list[Any], op: DeformerOp) -> list[Any]:
    min_s = max(0.1, float(op.param("min_scale", 0.72)))
    max_s = max(min_s, float(op.param("max_scale", 1.0)))
    axis_idx = {"x": 0, "y": 1, "z": 2}.get(str(op.param("zone_axis", "y")).lower(), 1)
    threshold, softness = float(op.param("threshold", 0.0)), max(1e-4, float(op.param("softness", 0.15)))
    out: list[Any] = []
    for p in prims:
        rp = p.p0 if isinstance(p, StrandPrimitive) else p.root
        t = max(0.0, min(1.0, (rp[axis_idx] - threshold) / softness))
        scale = min_s + (max_s - min_s) * (t * t * (3.0 - 2.0 * t))
        q = copy.copy(p)
        if isinstance(p, StrandPrimitive):
            q.p1 = _vadd(p.p0, _vmul(_vsub(p.p1, p.p0), scale))
            q.p2 = _vadd(p.p0, _vmul(_vsub(p.p2, p.p0), scale))
            q.p3 = _vadd(p.p0, _vmul(_vsub(p.p3, p.p0), scale))
        elif isinstance(p, TractPrimitive):
            q.length = p.length * scale
        out.append(q)
    return out


def _op_local_dynamics(prims: list[Any], op: DeformerOp, dyn_out: dict[str, float]) -> list[Any]:
    flex = max(0.0, min(1.0, float(op.param("flex", 0.55))))
    stiffness = max(0.0, min(1.0, float(op.param("stiffness", 0.45))))
    damping = max(0.0, min(1.0, float(op.param("damping", 0.30))))
    wind_scale = max(0.0, float(op.param("wind_scale", 1.0)))
    dyn_out.update({"flex": flex, "stiffness": stiffness, "damping": damping, "wind_scale": wind_scale})
    eff_flex = max(0.02, min(1.0, flex * (1.0 - 0.5 * stiffness)))
    out: list[Any] = []
    for p in prims:
        q = copy.copy(p)
        q.flex = eff_flex
        out.append(q)
    return out


def evaluate_deformer_stack(
    primitives: Sequence[Any],
    spec: DeformerPipelineSpec,
    guides: Sequence[Any] | None = None,
    cache: DeformerCache | None = None,
) -> DeformerEvalResult:
    """Execute the ordered DeformerStack with optional deterministic `freeze` caching."""
    c = cache if cache is not None else _GLOBAL_CACHE
    digest = compute_pipeline_hash(primitives, spec)
    if spec.visualizer.freeze:
        hit = c.get(digest)
        if hit is not None:
            return DeformerEvalResult(hit[0], digest, True, hit[1], hit[2])

    cur = copy.deepcopy(list(primitives))
    applied: list[str] = []
    dyn_params = {"flex": 0.5, "stiffness": 0.5, "damping": 0.3, "wind_scale": 1.0}
    handlers = {
        "Guide": lambda pr, o: _op_guide(pr, o, guides),
        "Parting": _op_parting,
        "Clump": _op_clump,
        "Noise": _op_noise,
        "Curl": _op_curl,
        "Children": _op_children,
        "Trim": _op_trim,
        "LocalDynamics": lambda pr, o: _op_local_dynamics(pr, o, dyn_params),
    }
    for op in spec.deformers:
        if not op.enabled:
            continue
        if op.op not in handlers:
            raise ValueError(f"Unsupported deformer op: {op.op}")
        cur = handlers[op.op](cur, op)
        applied.append(op.op)

    if spec.visualizer.freeze:
        c.put(digest, cur, applied, dyn_params)
    return DeformerEvalResult(cur, digest, False, applied, dyn_params)
