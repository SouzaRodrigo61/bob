# DL & Neural Groom Lab (Pure Clay Macro Form Benchmark)

Isolated research benchmark comparing 3 neural/procedural grooming paradigms in **100% textureless neutral Clay (`#b8b8b8`)** under studio raking-light on the PR #116 rooster (`AvianRooster`), evaluating macro silhouette, volume, drape, flow, and spike elimination.

## Official Repository Audit (Verified from GitHub `LICENSE`, `pyproject.toml`, `environment.yml`, `README.md`)

| Repo | Exact License | Bob Compatible? | GPU / CUDA Requirements | Mac M4 Pro (MPS/CPU) | Win RTX 3060 Ti (CUDA) |
| --- | --- | --- | --- | --- | --- |
| `Vanessik/NeuralFur` | CC BY-NC-SA 4.0 (`README.md`) | No (NC + SA + SMALify) | CUDA 11.8, `pytorch3d`, `simple-knn`, `GaussianHaircut` | No | Yes |
| `facebookresearch/iphg` | CC BY-NC 4.0 (`LICENSE`) | No (NC) | CUDA 11.8, `nvdiffrast`, `faiss-gpu`, `warp-lang` | No | Yes |
| `SAFE-Hair/Code` | Apache-2.0 (`pyproject.toml`) | Yes | Pure PyTorch >= 2.2 (no custom CUDA kernels) | Yes | Yes |
| `c-he/perm` | MIT (`LICENSE`) | Yes | CUDA 11.3, `nvdiffrast`, `torch-cluster`, `pyembree` | No (CUDA ops) | Yes |
| `XiaokunSun/StrandHead` | MIT (`LICENSE`) | No (`smplx==0.1.28`) | CUDA 11.7, `nvdiffrast`, `tiny-cuda-nn`, `pytorch3d`, A6000 | No | No (VRAM) |
| `computational-imaging/GSM` | None / All Rights Reserved | No (unlicensed + SMPL-X/FLAME) | CUDA 11.7, `batch-diff-gaussian-rasterization` | No | Yes |

## Run Locally
```bash
blender --background --python research/surface-poc/groom-dl-lab/render_clay_lab.py -- <out_dir>
/opt/homebrew/bin/python3.11 research/surface-poc/groom-dl-lab/compose_panels.py
```
