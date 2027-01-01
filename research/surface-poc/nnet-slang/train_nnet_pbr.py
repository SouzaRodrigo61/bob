#!/usr/bin/env python3
"""Train HashGrid + 32x32 K=2 Looped Residual Neural PBR Pilot -> .nnet Block-16 INT8.

MIT / Apache-2.0. Runs on Apple Silicon PyTorch MPS (or CPU fallback) in seconds.
Uses Composite Loss (L1 + Normal Angular + Sobel Gradient) + Block-16 INT8 QAT (STE).
Outputs .nnet (< 8 KB), .fp32.bin, .fp16.bin and train_report.json into --out-dir (/tmp).
Zero PNGs or binaries committed to git.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from nnet_format import (  # noqa: E402
    NNetModel,
    quantize_block16_int8,
    save_nnet,
)

TWO_PI = 6.28318530718
HASH_LEVELS = 4
HASH_ENTRIES = 512
HASH_FEAT = 2
HASH_BASE_RES = 16


def fake_quant_block16_ste(w: torch.Tensor) -> torch.Tensor:
    """Block-16 symmetric INT8 + FP16-scale fake quantization with STE."""
    orig_shape = w.shape
    flat = w.reshape(-1, 16)
    amax = flat.abs().amax(dim=1, keepdim=True)
    scale = torch.clamp(amax / 127.0, min=1e-6).to(torch.float16).to(w.dtype)
    q = torch.clamp(torch.round(flat / scale), -127.0, 127.0)
    deq = (q * scale).reshape(orig_shape)
    return w + (deq - w).detach()


def build_oak_pbr_teacher(grid_n: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate procedural high-frequency weathered oak residual PBR target (zero PNGs).

    Returns:
      uv: (grid_n, grid_n, 2) in [0, 1]
      target: (grid_n, grid_n, 8) -> [da_r, da_g, da_b, dnx, dny, drough, dao, dh]
    """
    lin = (torch.arange(grid_n, device=device, dtype=torch.float32) + 0.5) / float(grid_n)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    uv = torch.stack([xx, yy], dim=-1)

    # Organic medullary rays, ring-porous oak vessels, cellulose fiber micro-grain & plank warmth
    warp_x = 0.018 * torch.sin(TWO_PI * (3.0 * yy + 0.4 * xx)) + 0.009 * torch.cos(TWO_PI * 7.19 * yy)
    warp_y = 0.012 * torch.cos(TWO_PI * (2.0 * xx - 0.3 * yy))
    ux, uy = xx + warp_x, yy + warp_y

    # Fine longitudinal oak fibers + growth ring modulation
    rings = torch.sin(TWO_PI * (6.0 * uy + 1.4 * torch.sin(TWO_PI * 2.0 * ux)))
    fibers = (
        0.55 * torch.sin(TWO_PI * (28.0 * uy + 2.2 * ux))
        + 0.30 * torch.cos(TWO_PI * (52.0 * uy - 1.7 * ux))
        + 0.15 * torch.sin(TWO_PI * (96.0 * uy + 3.1 * ux))
    )
    # Cross-grain oak medullary rays (subtle golden flecks)
    rays = torch.exp(-((torch.sin(TWO_PI * 9.0 * ux) * 3.5) ** 2)) * (
        0.5 + 0.5 * torch.sin(TWO_PI * 14.0 * uy + 1.1)
    )
    # Ring-porous earlywood vessel pits
    pore_wave = torch.sin(TWO_PI * 18.0 * ux) * torch.sin(TWO_PI * 44.0 * uy + 0.7 * rings)
    pores = torch.clamp(pore_wave - 0.62, min=0.0) * 2.6

    # Bounded physical residual targets (matching nn_pack_pbr_out scales)
    dh = torch.clamp(0.14 * fibers + 0.10 * rings - 0.28 * pores + 0.06 * rays, -0.32, 0.32)

    # Spatial derivatives for normal target
    gx = torch.roll(dh, -1, dims=1) - torch.roll(dh, 1, dims=1)
    gy = torch.roll(dh, -1, dims=0) - torch.roll(dh, 1, dims=0)
    dnx = torch.clamp(-gx * 3.2, -0.78, 0.78)
    dny = torch.clamp(-gy * 3.2, -0.78, 0.78)

    # Warm amber/chestnut tonal residual + bleached dry crests + dark pore crevices
    da_r = torch.clamp(0.10 * rays + 0.07 * fibers - 0.16 * pores + 0.05 * rings, -0.26, 0.26)
    da_g = torch.clamp(0.08 * rays + 0.05 * fibers - 0.15 * pores + 0.03 * rings, -0.26, 0.26)
    da_b = torch.clamp(0.04 * rays + 0.03 * fibers - 0.12 * pores - 0.02 * rings, -0.26, 0.26)

    drough = torch.clamp(0.11 * pores - 0.07 * rays + 0.05 * fibers.abs(), -0.20, 0.20)
    dao = torch.clamp(-0.22 * pores + 0.06 * fibers, -0.25, 0.25)

    target = torch.stack([da_r, da_g, da_b, dnx, dny, drough, dao, dh], dim=-1)
    return uv, target


def spatial_hash_np(cx: np.ndarray, cy: np.ndarray, level: int) -> np.ndarray:
    hx = cx.astype(np.uint32) * np.uint32(1)
    hy = cy.astype(np.uint32) * np.uint32(2654435761)
    hl = np.uint32(level + 1) * np.uint32(805459861)
    return (hx ^ hy ^ hl) & np.uint32(HASH_ENTRIES - 1)


def precompute_hash_indices(uv_np: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute bilinear corner indices (N, 4, 4) and weights (N, 4, 4) for HashGrid."""
    n = uv_np.shape[0]
    idx_all = np.zeros((n, HASH_LEVELS, 4), dtype=np.int64)
    w_all = np.zeros((n, HASH_LEVELS, 4), dtype=np.float32)
    res = float(HASH_BASE_RES)
    for lvl in range(HASH_LEVELS):
        p = uv_np * res
        c0 = np.floor(p).astype(np.int32)
        f = (p - c0).astype(np.float32)
        fx, fy = f[:, 0], f[:, 1]
        base = lvl * HASH_ENTRIES
        idx_all[:, lvl, 0] = base + spatial_hash_np(c0[:, 0], c0[:, 1], lvl)
        idx_all[:, lvl, 1] = base + spatial_hash_np(c0[:, 0] + 1, c0[:, 1], lvl)
        idx_all[:, lvl, 2] = base + spatial_hash_np(c0[:, 0], c0[:, 1] + 1, lvl)
        idx_all[:, lvl, 3] = base + spatial_hash_np(c0[:, 0] + 1, c0[:, 1] + 1, lvl)
        w_all[:, lvl, 0] = (1.0 - fx) * (1.0 - fy)
        w_all[:, lvl, 1] = fx * (1.0 - fy)
        w_all[:, lvl, 2] = (1.0 - fx) * fy
        w_all[:, lvl, 3] = fx * fy
        res *= 2.0
    return torch.from_numpy(idx_all), torch.from_numpy(w_all)


def build_fourier_features(uv: torch.Tensor) -> torch.Tensor:
    """Exact match to nn_fill_fourier8 in nnet_decoder.slang (8 channels)."""
    px = torch.frac(uv[:, 0] * 0.371 + 0.13) - 0.5
    py = torch.frac(uv[:, 1] * 0.293 + 0.41) - 0.5
    wx = px * (0.25 - px * px) * 0.28
    wy = py * (0.25 - py * py) * 0.28
    ux = uv[:, 0] + wy
    uy = uv[:, 1] - wx
    cols = [
        torch.frac(ux) * 2.0 - 1.0,
        torch.frac(uy) * 2.0 - 1.0,
        torch.sin(TWO_PI * 2.0 * ux),
        torch.cos(TWO_PI * 2.0 * uy),
        torch.sin(TWO_PI * 7.19 * (ux + 0.31 * uy)),
        torch.cos(TWO_PI * 7.19 * (uy - 0.27 * ux)),
        uv[:, 0] * 2.0 - 1.0,
        uv[:, 1] * 2.0 - 1.0,
    ]
    return torch.stack(cols, dim=-1)


class NeuralPbrLoopedMLP(nn.Module):
    """Exact PyTorch mirror of nnet_decoder.slang (HashGrid + 16->32 K=2 Pre-LN)."""

    def __init__(self, loop_k: int = 2) -> None:
        super().__init__()
        self.loop_k = loop_k
        self.hash_table = nn.Parameter(torch.empty(HASH_LEVELS * HASH_ENTRIES, HASH_FEAT).uniform_(-0.08, 0.08))
        self.w_in = nn.Parameter(torch.empty(32, 16))
        self.b_in = nn.Parameter(torch.zeros(32))
        self.ln_gamma = nn.Parameter(torch.ones(32))
        self.ln_beta = nn.Parameter(torch.zeros(32))
        self.w_loop = nn.Parameter(torch.empty(32, 32))
        self.b_loop = nn.Parameter(torch.zeros(32))
        self.w_out = nn.Parameter(torch.empty(8, 32))
        self.b_out = nn.Parameter(torch.zeros(8))
        nn.init.kaiming_uniform_(self.w_in, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.w_loop, a=math.sqrt(5))
        nn.init.xavier_uniform_(self.w_out, gain=0.5)

    def forward(self, h_idx: torch.Tensor, h_w: torch.Tensor, fourier: torch.Tensor, qat: bool = False) -> torch.Tensor:
        ht = fake_quant_block16_ste(self.hash_table) if qat else self.hash_table
        gathered = ht[h_idx]  # (N, 4, 4, 2)
        hfeat = (gathered * h_w.unsqueeze(-1)).sum(dim=2).reshape(-1, HASH_LEVELS * HASH_FEAT)
        x = torch.cat([hfeat, fourier], dim=-1)

        wi = fake_quant_block16_ste(self.w_in) if qat else self.w_in
        wl = fake_quant_block16_ste(self.w_loop) if qat else self.w_loop
        wo = fake_quant_block16_ste(self.w_out) if qat else self.w_out

        h = F.silu(F.linear(fake_quant_block16_ste(x) if qat else x, wi, self.b_in))
        res_scale = 1.0 / math.sqrt(float(self.loop_k))
        for _ in range(self.loop_k):
            mean = h.mean(dim=-1, keepdim=True)
            var = ((h - mean) ** 2).mean(dim=-1, keepdim=True)
            hn = ((h - mean) * torch.rsqrt(var + 1e-5)) * self.ln_gamma + self.ln_beta
            dh = F.silu(F.linear(fake_quant_block16_ste(hn) if qat else hn, wl, self.b_loop))
            h = h + res_scale * dh
        out = F.linear(fake_quant_block16_ste(h) if qat else h, wo, self.b_out)
        # Match nn_pack_pbr_out tanh_fast + physical channel bounds
        t = out / (1.0 + out.abs())
        scales = torch.tensor([0.30, 0.30, 0.30, 0.85, 0.85, 0.24, 0.28, 0.35], device=out.device, dtype=out.dtype)
        return t * scales


def composite_pbr_loss(pred: torch.Tensor, target: torch.Tensor, grid_n: int) -> tuple[torch.Tensor, dict[str, float]]:
    """Composite Loss = L1 + Normal Angular Loss + 2D Sobel Gradient Loss."""
    l1 = F.l1_loss(pred, target)

    # Normal angular loss on reconstructed tangent-space normals
    n_pred = F.normalize(torch.cat([pred[:, 3:5], torch.ones_like(pred[:, 3:4])], dim=-1), dim=-1)
    n_tgt = F.normalize(torch.cat([target[:, 3:5], torch.ones_like(target[:, 3:4])], dim=-1), dim=-1)
    normal_ang = (1.0 - (n_pred * n_tgt).sum(dim=-1).clamp(-1.0, 1.0)).mean()

    # 2D Sobel gradient loss on albedo + height + normal channels
    p2d = pred.reshape(grid_n, grid_n, 8).permute(2, 0, 1).unsqueeze(0)
    t2d = target.reshape(grid_n, grid_n, 8).permute(2, 0, 1).unsqueeze(0)
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=pred.device).view(1, 1, 3, 3)
    ky = kx.transpose(2, 3)
    kx = kx.repeat(8, 1, 1, 1)
    ky = ky.repeat(8, 1, 1, 1)
    gx_p, gy_p = F.conv2d(p2d, kx, padding=1, groups=8), F.conv2d(p2d, ky, padding=1, groups=8)
    gx_t, gy_t = F.conv2d(t2d, kx, padding=1, groups=8), F.conv2d(t2d, ky, padding=1, groups=8)
    sobel = F.l1_loss(gx_p, gx_t) + F.l1_loss(gy_p, gy_t)

    total = l1 + 1.5 * normal_ang + 0.35 * sobel
    return total, {"l1": float(l1.item()), "normal_ang": float(normal_ang.item()), "sobel": float(sobel.item())}


def export_baselines_and_nnet(model: NeuralPbrLoopedMLP, out_dir: Path, name: str) -> dict[str, object]:
    """Export .nnet (Block-16 INT8), .fp32.bin, and .fp16.bin."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        ht = model.hash_table.detach().cpu().numpy().astype(np.float32).reshape(-1)
        wi = model.w_in.detach().cpu().numpy().astype(np.float32).reshape(-1)
        bi = model.b_in.detach().cpu().numpy().astype(np.float32).reshape(-1)
        lg = model.ln_gamma.detach().cpu().numpy().astype(np.float32).reshape(-1)
        lb = model.ln_beta.detach().cpu().numpy().astype(np.float32).reshape(-1)
        wl = model.w_loop.detach().cpu().numpy().astype(np.float32).reshape(-1)
        bl = model.b_loop.detach().cpu().numpy().astype(np.float32).reshape(-1)
        wo = model.w_out.detach().cpu().numpy().astype(np.float32).reshape(-1)
        bo = model.b_out.detach().cpu().numpy().astype(np.float32).reshape(-1)

    flat_fp32 = np.concatenate([ht, wi, bi, lg, lb, wl, bl, wo, bo]).astype(np.float32)
    fp32_path = out_dir / f"{name}.fp32.bin"
    fp16_path = out_dir / f"{name}.fp16.bin"
    fp32_path.write_bytes(flat_fp32.tobytes())
    fp16_path.write_bytes(flat_fp32.astype(np.float16).tobytes())

    nnet_obj = NNetModel(
        in_dim=16, hidden_dim=32, out_dim=8, loop_k=model.loop_k,
        hash_levels=HASH_LEVELS, hash_entries=HASH_ENTRIES, hash_feat=HASH_FEAT, hash_base_res=HASH_BASE_RES,
        hash_table=quantize_block16_int8(ht.tolist(), HASH_LEVELS * HASH_ENTRIES, HASH_FEAT),
        w_in=quantize_block16_int8(wi.tolist(), 32, 16), b_in=bi.tolist(),
        ln_gamma=lg.tolist(), ln_beta=lb.tolist(),
        w_loop=quantize_block16_int8(wl.tolist(), 32, 32), b_loop=bl.tolist(),
        w_out=quantize_block16_int8(wo.tolist(), 8, 32), b_out=bo.tolist(),
    )
    nnet_info = save_nnet(out_dir / f"{name}.nnet", nnet_obj)
    return {
        "nnet": nnet_info,
        "fp32_path": str(fp32_path),
        "fp32_bytes": fp32_path.stat().st_size,
        "fp16_path": str(fp16_path),
        "fp16_bytes": fp16_path.stat().st_size,
        "vram_saving_vs_fp32_pct": round((1.0 - nnet_info["bytes"] / fp32_path.stat().st_size) * 100.0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train .nnet Block-16 INT8 PBR material pilot")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/bob-runs/nnet-slang"))
    ap.add_argument("--name", default="oak_pilot_k2")
    ap.add_argument("--grid", type=int, default=128)
    ap.add_argument("--steps", type=int, default=320)
    ap.add_argument("--loop-k", type=int, default=2)
    ap.add_argument("--seed", type=int, default=77)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    t0 = time.perf_counter()
    uv2d, tgt2d = build_oak_pbr_teacher(args.grid, device)
    uv_flat = uv2d.reshape(-1, 2)
    tgt_flat = tgt2d.reshape(-1, 8)
    h_idx, h_w = precompute_hash_indices(uv_flat.detach().cpu().numpy())
    h_idx, h_w = h_idx.to(device), h_w.to(device)
    fourier = build_fourier_features(uv_flat)

    model = NeuralPbrLoopedMLP(loop_k=args.loop_k).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=8e-4)

    init_loss = 0.0
    final_parts: dict[str, float] = {}
    qat_start = int(args.steps * 0.40)
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        pred = model(h_idx, h_w, fourier, qat=(step >= qat_start))
        loss, parts = composite_pbr_loss(pred, tgt_flat, args.grid)
        if step == 1:
            init_loss = float(loss.item())
        loss.backward()
        opt.step()
        sched.step()
        final_parts = parts

    with torch.no_grad():
        pred_fp32 = model(h_idx, h_w, fourier, qat=False)
        pred_qat = model(h_idx, h_w, fourier, qat=True)
        fp32_vs_qat_rmse = float(torch.sqrt(torch.mean((pred_fp32 - pred_qat) ** 2)).item())
        pred_vs_tgt_rmse = float(torch.sqrt(torch.mean((pred_qat - tgt_flat) ** 2)).item())
        nan_inf = int((~torch.isfinite(pred_qat)).sum().item())

    export_info = export_baselines_and_nnet(model, args.out_dir, args.name)
    elapsed_s = time.perf_counter() - t0

    report = {
        "device": str(device),
        "grid": args.grid,
        "steps": args.steps,
        "loop_k": args.loop_k,
        "elapsed_s": round(elapsed_s, 3),
        "init_loss": round(init_loss, 5),
        "final_loss_parts": {k: round(v, 5) for k, v in final_parts.items()},
        "fp32_vs_qat_rmse": round(fp32_vs_qat_rmse, 6),
        "pred_vs_tgt_rmse": round(pred_vs_tgt_rmse, 6),
        "nan_inf_count": nan_inf,
        "export": export_info,
    }
    (args.out_dir / f"{args.name}_train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    assert export_info["nnet"]["bytes"] < 16384, f".nnet >= 16 KB: {export_info['nnet']['bytes']}"
    assert fp32_vs_qat_rmse <= 0.01 and nan_inf == 0, report


if __name__ == "__main__":
    main()
