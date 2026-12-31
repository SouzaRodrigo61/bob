"""Compose 3-way Clay comparison boards, MLP loss curve overlay, and benchmark JSON."""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont


REPO_AUDIT = [
    {
        "repo": "Vanessik/NeuralFur",
        "venue": "3DV 2026",
        "license_exact": "CC BY-NC-SA 4.0 (README.md; no root LICENSE file)",
        "bob_license_compatible": False,
        "license_blocker": "Non-Commercial + ShareAlike + SMALify-neuralfur submodule",
        "gpu_cuda_deps": ["CUDA 11.8", "pytorch3d", "simple-knn", "GaussianHaircut", "NeuS"],
        "mac_m4_mps_cpu": False,
        "win_rtx3060ti_cuda": True,
        "notes": "Multi-view animal fur reconstruction; requires NVIDIA CUDA 11.8 + external Google Drive preprocessed SDF/NeuS dataset.",
    },
    {
        "repo": "facebookresearch/iphg",
        "venue": "SIGGRAPH",
        "license_exact": "CC BY-NC 4.0 (root LICENSE: Attribution-NonCommercial 4.0 International)",
        "bob_license_compatible": False,
        "license_blocker": "Non-Commercial (CC BY-NC 4.0)",
        "gpu_cuda_deps": ["CUDA 11.8", "pytorch-cuda=11.8", "nvdiffrast", "faiss-gpu", "warp-lang"],
        "mac_m4_mps_cpu": False,
        "win_rtx3060ti_cuda": True,
        "notes": "Inverse procedural hair grooming; tested on Ubuntu 22.04 RTX 4090, hard NVIDIA CUDA requirement.",
    },
    {
        "repo": "SAFE-Hair/Code",
        "venue": "NeurIPS 2026",
        "license_exact": "Apache-2.0 (SAFE-Hair/pyproject.toml; no root LICENSE file)",
        "bob_license_compatible": True,
        "license_blocker": None,
        "gpu_cuda_deps": ["Pure PyTorch >= 2.2 (no nvdiffrast / pytorch3d / custom CUDA kernels)"],
        "mac_m4_mps_cpu": True,
        "win_rtx3060ti_cuda": True,
        "notes": "Permissive Apache-2.0 and Mac MPS/CPU portable; pretrained HuggingFace weights are human single-view hair (not avian/animal).",
    },
    {
        "repo": "c-he/perm",
        "venue": "ICLR 2025",
        "license_exact": "MIT License (root LICENSE, Copyright 2024 Chengan He)",
        "bob_license_compatible": True,
        "license_blocker": None,
        "gpu_cuda_deps": ["CUDA 11.3", "nvdiffrast@v0.3.0", "torch-cluster+cu113", "pyembree"],
        "mac_m4_mps_cpu": False,
        "win_rtx3060ti_cuda": True,
        "notes": "MIT-licensed parametric multi-style strand PCA/guide architecture; full repo needs NVIDIA CUDA for nvdiffrast/torch-cluster, though guide-interpolation math is CPU/Metal portable.",
    },
    {
        "repo": "XiaokunSun/StrandHead",
        "venue": "ICCV 2025",
        "license_exact": "MIT License (root LICENSE, Copyright 2024 Xiaokun Sun)",
        "bob_license_compatible": False,
        "license_blocker": "Depends on smplx==0.1.28 (non-commercial, violates Bob 0 SMPL/SMPL-X rule)",
        "gpu_cuda_deps": ["CUDA 11.7", "nvdiffrast", "tiny-cuda-nn", "pytorch3d", "xformers", "bitsandbytes"],
        "mac_m4_mps_cpu": False,
        "win_rtx3060ti_cuda": False,
        "notes": "Tested on NVIDIA A6000 (48 GB) with DeepFloyd/SDS; RTX 3060 Ti 8 GB VRAM insufficient for full SDS pipeline.",
    },
    {
        "repo": "computational-imaging/GSM",
        "venue": "CVPR 2024",
        "license_exact": "No LICENSE file (All Rights Reserved by default)",
        "bob_license_compatible": False,
        "license_blocker": "Unlicensed + FLAME and smplx non-commercial submodules",
        "gpu_cuda_deps": ["CUDA 11.7", "pytorch=1.13.0+cu117", "batch-diff-gaussian-rasterization", "smplx", "FLAME"],
        "mac_m4_mps_cpu": False,
        "win_rtx3060ti_cuda": True,
        "notes": "Gaussian Shell Maps for 3D human GANs; hard CUDA + SMPL-X/FLAME dependency, but the multi-shell volumetric concept is clean-room portable.",
    },
]


def _load_font(size: int):
    for p in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
    ):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def compose_3way(tiles: list[str], labels: list[str], title: str, out_path: str) -> None:
    """Stitch 3 (426x900) Clay renders into a 1280x960 clinical comparison board."""
    W, H = 1280, 960
    header_h = 60
    canvas = Image.new("RGB", (W, H), (24, 26, 30))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(22)
    f_label = _load_font(17)

    draw.text((20, 17), title, fill=(235, 238, 242), font=f_title)

    x_positions = [0, 427, 854]
    for i, (tpath, lbl) in enumerate(zip(tiles, labels)):
        im = Image.open(tpath).convert("RGB").resize((426, H - header_h), Image.Resampling.LANCZOS)
        x0 = x_positions[i]
        canvas.paste(im, (x0, header_h))
        # Subtle divider line
        if i > 0:
            draw.line([(x0 - 1, header_h), (x0 - 1, H)], fill=(58, 62, 70), width=2)
        # Bottom label pill
        draw.rectangle([x0 + 10, H - 44, x0 + 416, H - 10], fill=(18, 20, 24))
        draw.text((x0 + 20, H - 36), lbl, fill=(230, 235, 242), font=f_label)

    canvas.save(out_path)


def compose_approach_c_with_curve(raw_img: str, metrics_c: dict, loss_hist: list[float], out_path: str) -> None:
    """Overlay compact SIREN Micro-MLP loss curve + telemetry card onto clay_approach_c_neural_mlp.png."""
    base = Image.open(raw_img).convert("RGB")
    tmp_plot = "/tmp/bob-runs/dl-groom-lab/mlp_loss_inset.png"

    fig, ax = plt.subplots(figsize=(3.5, 2.0), dpi=120)
    fig.patch.set_facecolor("#14161a")
    ax.set_facecolor("#1b1e24")
    epochs = list(range(1, len(loss_hist) + 1))
    ax.plot(epochs, loss_hist, color="#7dd3fc", linewidth=1.8)
    ax.set_yscale("log")
    ax.set_title(
        f"SIREN Micro-MLP ({metrics_c['param_count']:,} params | {metrics_c['weight_size_kb']:.1f} KB CC0)",
        color="#e5e7eb", fontsize=8.5, pad=5,
    )
    ax.set_xlabel("Epoch", color="#9ca3af", fontsize=7.5)
    ax.set_ylabel("MSE (log)", color="#9ca3af", fontsize=7.5)
    ax.tick_params(colors="#9ca3af", labelsize=7)
    ax.grid(True, color="#2e333d", linestyle="--", linewidth=0.5)
    for sp in ax.spines.values():
        sp.set_color("#374151")
    info_txt = (
        f"Train: {metrics_c['train_time_s']:.2f}s | Infer: {metrics_c['inference_ms_per_frame']:.2f} ms/f\n"
        f"Loss: {metrics_c['initial_mse_loss']:.4f} -> {metrics_c['final_mse_loss']:.5f}"
    )
    ax.text(
        0.97, 0.92, info_txt, transform=ax.transAxes, ha="right", va="top",
        color="#d1fae5", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#111827", edgecolor="#374151", alpha=0.9),
    )
    fig.tight_layout(pad=0.6)
    fig.savefig(tmp_plot, facecolor=fig.get_facecolor())
    plt.close(fig)

    inset = Image.open(tmp_plot).convert("RGB")
    base.paste(inset, (base.width - inset.width - 18, base.height - inset.height - 18))
    base.save(out_path)


def main() -> None:
    tmp_dir = "/tmp/bob-runs/dl-groom-lab"
    with open(os.path.join(tmp_dir, "raw_metrics.json")) as f:
        raw = json.load(f)

    out_dir = raw["out_dir"]
    ma, mb, mc = raw["approach_a"], raw["approach_b"], raw["approach_c"]

    compose_3way(
        [os.path.join(tmp_dir, f"side_{k}.png") for k in ("a", "b", "c")],
        [
            f"A: IPHG/Perm Guides ({ma['n_guides']}g / {ma['n_plumes']}p)",
            f"B: GSM Multi-Shell ({mb['n_shells']} shells / 0 cards)",
            f"C: Neural Flow-MLP ({mc['param_count']//1000}K / {mc['inference_ms_per_frame']:.1f}ms)",
        ],
        "DL Groom Lab — Pure Clay (#b8b8b8, 0 Texture) | Side View 3-Way Comparison",
        os.path.join(out_dir, "clay_compare_side_3way.png"),
    )

    compose_3way(
        [os.path.join(tmp_dir, f"macro_{k}.png") for k in ("a", "b", "c")],
        [
            f"A: Guide-Clump (k={ma['k_neighbors']}, blend={int(ma['normal_blend']*100)}%)",
            f"B: Multi-Shell Volumetric ({mb['face_count']//1000}K tris)",
            f"C: SIREN C-inf Field ({mc['weight_size_kb']:.0f}KB CC0)",
        ],
        "DL Groom Lab — Pure Clay Raking-Light | Macro Head / Neck / Wing",
        os.path.join(out_dir, "clay_compare_macro_neck_wing_3way.png"),
    )

    compose_approach_c_with_curve(
        os.path.join(tmp_dir, "clay_approach_c_raw.png"),
        mc,
        raw["approach_c_loss_history"],
        os.path.join(out_dir, "clay_approach_c_neural_mlp.png"),
    )

    summary = {
        "mission": "DL & Neural Groom Lab — Pure Clay Macro Form Validation (0 Texture)",
        "base_mesh": raw["base_mesh"],
        "official_repos_audit": REPO_AUDIT,
        "clay_benchmark": {
            "approach_a_iphg_perm_guides": ma,
            "approach_b_gsm_multi_shell": mb,
            "approach_c_neural_flow_mlp": mc,
        },
        "render_times_s": raw["render_times_s"],
        "outputs": [
            "clay_compare_side_3way.png",
            "clay_compare_macro_neck_wing_3way.png",
            "clay_approach_a_guides.png",
            "clay_approach_b_shells.png",
            "clay_approach_c_neural_mlp.png",
            "clay_benchmark_summary.json",
        ],
    }
    summary_path = os.path.join(out_dir, "clay_benchmark_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[DL-Groom] Composed all 5 PNGs + {summary_path}")


if __name__ == "__main__":
    main()
