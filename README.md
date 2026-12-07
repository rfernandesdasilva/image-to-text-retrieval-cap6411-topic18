# Hardware-Guided Optimization of On-Device Image–Text Retrieval for LPCVC 2026 Track 1

CAP 6411 Computer Vision Systems (Fall 2026), Group 15, Topic 18.  
Rafael Fernandes da Silva, Erick Castillo, Carl Augustin (University of Central Florida).

## Overview

This repository contains the code, deterministic data split definitions, experiment records (Experiments 001–050, including raw Qualcomm AI Hub Samsung Galaxy S22 QNN profiles), and CVPR LaTeX final report for our study on efficient on-device image–text retrieval under LPCVC 2026 Track 1 constraints (combined image + text latency < 35 ms on Samsung Galaxy S22, ranked by fractional Recall@10).

## Main Results

| Model (Exp. ID) | S22 Latency (img + txt) | Peak Mem img/txt (MiB) | ONNX img/txt (MiB) | Params img/txt (M) | GFLOPs img/txt | RefCOCOg val (1,500) | Grouped val (1,200) | Sample (56) | Test Fold (300) |
|---|---|---|---|---|---|---|---|---|---|
| CLIP ViT-B/16, QuickGELU (043/044) | 13.72 ms (10.95 + 2.77) | 219 / 165 | 329 / 242 | 86.2 / 63.4 | 33.7 / 5.8 | 63.94 | 40.23 | 86.89 | 31.73 |
| CLIP ViT-B/16 QG + norm (043/044) | 13.84 ms (11.07 + 2.77) | 219 / 165 | 329 / 242 | 86.2 / 63.4 | 33.7 / 5.8 | 65.72 | 41.76 | 87.28 | 33.80 |
| MobileCLIP2-B+QuickGELU FT (025/037) | 15.39 ms (12.60 + 2.80) | 169 / 163 | 330 / 242 | 86.4 / 63.4 | 34.0 / 5.8 | 87.34 | 68.10 | 90.74 (3-seed: 91.71±0.85) | 57.72 (3-seed: 57.18±0.49) |
| MobileCLIP2-B+QG 10-blk + KD (036/037) | 13.38 ms (10.59 + 2.78) | 124 / 157 | 275 / 242 | 72.2 / 63.4 | 28.4 / 5.8 | 85.28 | 65.75 | 91.19 | 57.07 |
| **MobileCLIP2-B+QG@192 + KD (045/049)** | **12.16 ms** (9.37 + 2.79) | 173 / 162 | 329 / 242 | 86.3 / 63.4 | 25.0 / 5.8 | **87.31** | **68.68** | **91.77** | **58.80** |
| **MobileCLIP2-S0+QG FT (034/039)** | **8.58 ms** (5.85 + 2.72) | 166 / 161 | 43 / 242 | 11.4 / 63.4 | 4.8 / 5.8 | 81.89 | 61.89 | 90.67 (dev 90.89) | 53.68 |

## Setup

```bash
conda create -p ./.venv python=3.11 -y          # or python -m venv .venv
.venv/python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
.venv/python -m pip install -r requirements.txt
```

The commands below use `.venv/python`, which is where `conda create -p` puts Python on Windows. With a plain `python -m venv .venv`, use `.venv/Scripts/python` on Windows or `.venv/bin/python` on macOS/Linux instead.

### Build Datasets
All evaluation splits use pinned HuggingFace revisions and assert zero image overlap with `splits/reserved_coco_train2014_ids.txt`:
```bash
.venv/python -m gdown --folder https://drive.google.com/drive/folders/1tTwrehwLtVtMOTjD5beYDC3lcWIfzS5D -O data/lpcvc_sample
.venv/python scripts/build_val_set.py              # RefCOCOg-LPCVC validation (5 x 300 images)
.venv/python scripts/build_train_set.py            # RefCOCO/+/g train (15,905 images, 65,306 unique captions)
.venv/python scripts/build_coco_captions_set.py    # COCO Captions control (same 15,905 images)
.venv/python scripts/build_grouped_val_set.py      # Grouped multi-instance validation (4 x 300 images)
.venv/python scripts/build_test_set.py             # Held-out test fold (300 images, 1,490 captions)
```

For on-device Samsung Galaxy S22 profiling via Qualcomm AI Hub, configure your API token once:
```powershell
& .\scripts\configure_aihub.ps1
```
On macOS/Linux (or any shell), run `qai-hub configure --api_token <your token>` instead.

## Reproducing the Main Numbers

### 1. Train Final Models (or Fetch Checkpoints)
Checkpoints can be downloaded via `scripts/fetch_checkpoints.py` (SHA-256 verified) or trained from scratch on a single 16 GB GPU (~7–9 min per model):
```bash
# Fine-tune MobileCLIP2-B with QuickGELU in place (Exp 025; --seed 1 / --seed 2 for Exps 028/032)
.venv/python scripts/train.py --exp ft-b-gelusig --student mobileclip2-b --flags gelusig --eval-data refcocog grouped sample

# Recovery fine-tuning + embedding distillation at 192 px (Exp 045, Pareto winner)
.venv/python scripts/train.py --exp kd-b-gelusig-192 --student mobileclip2-b --flags gelusig --res 192 \
  --init checkpoints/025_ft-b-gelusig/model.pt \
  --emb-teacher "mobileclip2-b+gelusig#checkpoints/025_ft-b-gelusig/model.pt" --beta 8 --eval-data refcocog grouped sample

# 10-block depth-pruned B + embedding distillation (Exp 036)
.venv/python scripts/train.py --exp kd-b-gelusig-prune10 --student mobileclip2-b --flags gelusig drop5x10 \
  --init checkpoints/025_ft-b-gelusig/model.pt \
  --emb-teacher "mobileclip2-b+gelusig#checkpoints/025_ft-b-gelusig/model.pt" --beta 8 --eval-data refcocog grouped sample

# Fine-tune MobileCLIP2-S0 with QuickGELU in place (Exp 034, speed entry)
.venv/python scripts/train.py --exp ft-s0-gelusig --student mobileclip2-s0 --flags gelusig --chunk 128 --eval-data refcocog grouped sample
```

### 2. Evaluate Locally (FP32) and on Galaxy S22 (QNN)
```bash
# Validation and held-out LPCVC sample (FP32)
.venv/python scripts/eval_local.py --exp compare-final --data refcocog grouped sample --no-timing \
  --models clip-b16-qgelu clip-b16-qgelu-norm \
    "mobileclip2-b+gelusig#checkpoints/025_ft-b-gelusig/model.pt" \
    "mobileclip2-b+gelusig@192#checkpoints/045_kd-b-gelusig-192/model.pt" \
    "mobileclip2-b+gelusig+drop5x10#checkpoints/036_kd-b-gelusig-prune10/model.pt" \
    "mobileclip2-s0+gelusig#checkpoints/034_ft-s0-gelusig/model.pt"

# Held-out test fold (--final required)
.venv/python scripts/eval_local.py --final --data test --exp test-fold-repro --no-timing \
  --models clip-b16-qgelu clip-b16-qgelu-norm \
    "mobileclip2-b+gelusig#checkpoints/025_ft-b-gelusig/model.pt" \
    "mobileclip2-b+gelusig@192#checkpoints/045_kd-b-gelusig-192/model.pt" \
    "mobileclip2-b+gelusig+drop5x10#checkpoints/036_kd-b-gelusig-prune10/model.pt" \
    "mobileclip2-s0+gelusig#checkpoints/034_ft-s0-gelusig/model.pt"

# On-device Samsung Galaxy S22 QNN profiling and fidelity check
.venv/python scripts/aihub_run.py --exp s22-final --profile-runs 3 \
  --models clip-b16-qgelu "mobileclip2-b+gelusig@192#checkpoints/045_kd-b-gelusig-192/model.pt" \
    "mobileclip2-s0+gelusig#checkpoints/034_ft-s0-gelusig/model.pt"

# Regenerate all report figures from saved experiment outputs
.venv/python scripts/build_report_figures.py
```

## Directory Layout

```
lpcvc/          data loading, official Recall@10 metrics, model wrappers/flags, teachers, experiment logging
scripts/        dataset builders, training, local eval, ONNX export, AI Hub profiling/PTQ, figure generation
splits/         deterministic validation/test/calibration/train image lists and reserved COCO IDs
experiments/    INDEX.md + numbered folders 001..050 (manifests, logs, results, raw S22 profiles)
report/         CVPR LaTeX final report (main.tex, cvpr.sty, references.bib, figures/*.pdf)
```

## Credits
Built on the official LPCVC 2026 Track 1 Sample Solution (`lpcvai/26LPCVC_Track1_Sample_Solution`), MobileCLIP2 via OpenCLIP (`apple/ml-mobileclip`, Faghri et al. 2025), CLIP (Radford et al. 2021), TinyCLIP (Wu et al. 2023), and CLIP-KD (Yang et al. 2024).
