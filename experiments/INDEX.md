# Experiment index

In the order they were run. Each folder has a README (question, how to reproduce, results, conclusions), `manifest.json` (exact command, commit, versions) and `log.txt`.

| ID | Date | Experiment | Status | Headline | Commit |
|---|---|---|---|---|---|
| [001](001_local-screen-sample/README.md) | 2026-11-17 | Baseline reproduction and compact-model screen on the LPCVC sample | ok | best on sample: mobileclip2-s2 89.45 | `17823c1` |
| [002](002_local-screen-refcocog/README.md) | 2026-11-17 | Model screen on the RefCOCOg-LPCVC validation set (5x300) | ok | best on refcocog: mobileclip2-b 71.31 | `17823c1` |
| [003](003_s22-smoke-test/README.md) | 2026-11-17 | AI Hub pipeline smoke test on the S22 | ok | best valid by RefCOCOg: mobileclip2-s0 (10.1 ms) | `17823c1` |
| [004](004_s22-profile-candidates/README.md) | 2026-11-17 | S22 latency and on-device accuracy of all candidate models | ok | best valid by RefCOCOg: mobileclip2-b (17.7 ms) | `a65b584` |
| [005](005_local-screen-large/README.md) | 2026-11-17 | Local accuracy of the larger MobileCLIP2 models (S3, S4) | ok | best on refcocog: mobileclip2-s3 72.11 | `4ff115d` |
| [006](006_s22-profile-large/README.md) | 2026-11-17 | S22 latency of the larger MobileCLIP2 models (S3, S4) | ok | best valid by RefCOCOg: mobileclip2-s3 (28.4 ms) | `4ff115d` |
| [007](007_s22-int8-ptq/README.md) | 2026-11-17 | INT8 post-training quantization of MobileCLIP2-B and S0 on the S22 | failed | failed (zip download bug); quantize jobs reused by 008 | `ed5e0df` |
| [008](008_s22-int8-ptq-rerun/README.md) | 2026-11-17 | INT8 post-training quantization of MobileCLIP2-B and S0 on the S22 (rerun of 007) | partial | default AI Hub PTQ fails: w8a8 destroys accuracy; most INT8 graphs fail on S22; B img w8a8 only 5% faster | `f29ec23` |
| [009](009_teacher-screen/README.md) | 2026-11-17 | Teacher screening (zero-shot, local) | ok | best teacher on refcocog: mobileclip2-l14+vit-h14-378-dfn5b+pe-core-l14-336 74.19 | `b5607aa` |
| [010](010_ft-b-contrastive/README.md) | 2026-11-17 | Fine-tune MobileCLIP2-B, contrastive only (control) | ok | mobileclip2-b refcocog: 71.38 -> 87.34 (+15.96) | `b5607aa` |
| [011](011_s22-finetuned-b/README.md) | 2026-11-17 | Fine-tuned MobileCLIP2-B on the Galaxy S22 | ok | best valid by RefCOCOg: mobileclip2-b#checkpoints/010_ft-b-contrastive/model.pt (17.7 ms) | `b5607aa` |
| [012](012_distill-b-pecore/README.md) | 2026-11-17 | Fine-tune MobileCLIP2-B with distillation from PE-Core-L/14-336 (alpha 0.5) | ok | mobileclip2-b refcocog: 71.38 -> 81.74 (+10.36) | `b5607aa` |
| [013](013_ft-b-crosssource/README.md) | 2026-11-17 | Fine-tune MobileCLIP2-B on RefCOCO/RefCOCO+ only (cross-source ablation) | ok | mobileclip2-b refcocog: 71.38 -> 84.36 (+12.98) | `b5607aa` |
| [014](014_wiseft-b/README.md) | 2026-11-17 | WiSE-FT weight blending of fine-tuned B | ok | best on refcocog: mobileclip2-b#checkpoints/010_ft-b-contrastive/model.pt 87.28 | `b5607aa` |
| [015](015_ft-s0-contrastive/README.md) | 2026-11-17 | Fine-tune MobileCLIP2-S0, contrastive (same recipe as 010) | ok | mobileclip2-s0 refcocog: 69.21 -> 82.24 (+13.03) | `b5607aa` |
| [016](016_s22-finetuned-s0/README.md) | 2026-11-17 | Fine-tuned MobileCLIP2-S0 on the Galaxy S22 | ok | best valid by RefCOCOg: mobileclip2-s0#checkpoints/015_ft-s0-contrastive/model.pt (10.1 ms) | `23a60bc` |
| [017](017_ft-s3-contrastive/README.md) | 2026-11-17 | Fine-tune MobileCLIP2-S3, contrastive (same recipe as 010) | ok | mobileclip2-s3 refcocog: 72.08 -> 87.95 (+15.87) | `5fceb28` |
| [018](018_s22-finetuned-s3/README.md) | 2026-11-17 | Fine-tuned MobileCLIP2-S3 on the Galaxy S22 | ok | best valid by RefCOCOg: mobileclip2-s3#checkpoints/017_ft-s3-contrastive/model.pt (28.4 ms) | `5fceb28` |
| [019](019_compare-finetuned/README.md) | 2026-11-17 | Fine-tuned students head to head (FP32) | ok | best on refcocog: mobileclip2-s3#checkpoints/017_ft-s3-contrastive/model.pt 88.01 | `5fceb28` |
| [020](020_ft-b-cococaptions/README.md) | 2026-11-18 | Fine-tune MobileCLIP2-B on COCO Captions (caption-type control) | ok | mobileclip2-b refcocog: 71.38 -> 75.69 (+4.31) | `3c2fa78` |
| [021](021_grouped-val-screen/README.md) | 2026-11-18 | All models on the grouped (LPCVC-like) validation folds | ok | best on grouped: mobileclip2-b#checkpoints/010_ft-b-contrastive/model.pt 68.13 | `58cc436` |
| [022](022_s22-quant-finite-mask/README.md) | 2026-11-18 | B text encoder PTQ with a finite causal mask | ok | no quantized encoder ran on the S22 (see per-encoder errors); accuracy from onnxruntime only | `f3d9f6f` |
| [023](023_s22-gelu-variants/README.md) | 2026-11-18 | GELU approximations on the S22 (fine-tuned B) | ok | best valid by RefCOCOg: mobileclip2-b#checkpoints/010_ft-b-contrastive/model.pt (17.7 ms) | `f3d9f6f` |
| [024](024_gelu-mask-accuracy/README.md) | 2026-11-18 | Finite mask and GELU approximations: FP32 accuracy of fine-tuned B (no retraining) | ok | best on refcocog: mobileclip2-b#checkpoints/010_ft-b-contrastive/model.pt 87.28 | `f3d9f6f` |
| [025](025_ft-b-gelusig/README.md) | 2026-11-29 | Fine-tune MobileCLIP2-B with QuickGELU in place (010 recipe) | ok | mobileclip2-b+gelusig refcocog: 71.34 -> 87.33 (+15.99) | `81cdcf8` |
| [026](026_s22-ft-b-gelusig/README.md) | 2026-11-29 | QuickGELU-trained B on the S22 | ok | best valid by RefCOCOg: mobileclip2-b+gelusig#checkpoints/025_ft-b-gelusig/model.pt (15.4 ms) | `81cdcf8` |
| [027](027_compare-gelusig-ft/README.md) | 2026-11-29 | QuickGELU-trained B vs erf B vs baseline (FP32, paired) | ok | best on refcocog: mobileclip2-b+gelusig#checkpoints/025_ft-b-gelusig/model.pt 87.34 | `81cdcf8` |
| [028](028_ft-b-gelusig-seed1/README.md) | 2026-11-29 | Seed replicate 1: B fine-tuned with QuickGELU (025 recipe) | ok | mobileclip2-b+gelusig refcocog: 71.34 -> 87.28 (+15.93) | `81cdcf8` |
| [029](029_block-importance-b/README.md) | 2026-11-29 | Block importance of QuickGELU-trained B: drop one image block, no retraining | ok | best on refcocog: mobileclip2-b+gelusig#checkpoints/025_ft-b-gelusig/model.pt 87.34 | `81cdcf8` |
| [030](030_resolution-finetuned/README.md) | 2026-11-29 | Lower input resolution on the fine-tuned models (no retraining) | ok | best on refcocog: mobileclip2-b+gelusig#checkpoints/025_ft-b-gelusig/model.pt 87.34 | `81cdcf8` |
| [031](031_s22-b-192/README.md) | 2026-11-29 | QuickGELU-trained B at 192 px on the S22 | ok | best valid by RefCOCOg: mobileclip2-b+gelusig@192#checkpoints/025_ft-b-gelusig/model.pt (12.1 ms) | `81cdcf8` |
| [032](032_ft-b-gelusig-seed2/README.md) | 2026-11-29 | Seed replicate 2: B fine-tuned with QuickGELU (025 recipe) | ok | mobileclip2-b+gelusig refcocog: 71.34 -> 86.84 (+15.50) | `81cdcf8` |
| [033](033_ft-b-gelusig-prune10/README.md) | 2026-11-29 | Depth-pruned B: 12 -> 10 image blocks (drop 5x10), fine-tuned from 025 | ok | mobileclip2-b+gelusig+drop5x10 refcocog: 70.34 -> 83.61 (+13.27) | `81cdcf8` |
| [034](034_ft-s0-gelusig/README.md) | 2026-11-30 | Fine-tune MobileCLIP2-S0 with QuickGELU in place (015 recipe) | ok | mobileclip2-s0+gelusig refcocog: 68.04 -> 81.92 (+13.88) | `81cdcf8` |
| [035](035_ft-b-gelusig-prune8/README.md) | 2026-11-29 | Depth-pruned B: 12 -> 8 image blocks (drop 3x5x6x10), fine-tuned from 025 | ok | mobileclip2-b+gelusig+drop3x5x6x10 refcocog: 16.78 -> 76.06 (+59.28) | `81cdcf8` |
| [036](036_kd-b-gelusig-prune10/README.md) | 2026-11-29 | Depth-pruned B (10 blocks, drop 5x10) distilled from 025: embedding matching + contrastive | ok | mobileclip2-b+gelusig+drop5x10 refcocog: 70.34 -> 85.29 (+14.94) | `81cdcf8` |
| [037](037_s22-b-pruned/README.md) | 2026-11-30 | Depth-pruned and distilled QuickGELU B on the S22 | ok | best valid by RefCOCOg: mobileclip2-b+gelusig#checkpoints/025_ft-b-gelusig/model.pt (15.4 ms) | `81cdcf8` |
| [038](038_compare-kd-pruned/README.md) | 2026-11-30 | Distilled vs plain depth-pruned B vs full QuickGELU B (FP32) | ok | best on refcocog: mobileclip2-b+gelusig#checkpoints/025_ft-b-gelusig/model.pt 87.34 | `81cdcf8` |
| [039](039_s22-s0-gelusig/README.md) | 2026-11-30 | QuickGELU-trained S0 on the S22 | ok | best valid by RefCOCOg: mobileclip2-s0#checkpoints/015_ft-s0-contrastive/model.pt (10.0 ms) | `81cdcf8` |
| [040](040_compare-seeds-b-gelusig/README.md) | 2026-11-30 | Seed variance of QuickGELU B vs the official baseline (FP32) | ok | best on refcocog: mobileclip2-b+gelusig#checkpoints/025_ft-b-gelusig/model.pt 87.34 | `81cdcf8` |
| [041](041_compare-s0-gelusig/README.md) | 2026-11-30 | QuickGELU-trained S0 vs fine-tuned S0 (FP32) | ok | best on refcocog: mobileclip2-s0#checkpoints/015_ft-s0-contrastive/model.pt 82.26 | `81cdcf8` |
| [042](042_test-fold-final/README.md) | 2026-11-30 | Held-out test fold, scored once (final models) | ok | best on test: mobileclip2-b+gelusig#checkpoints/025_ft-b-gelusig/model.pt 57.72 | `81cdcf8` |
| [043](043_compare-true-baseline/README.md) | 2026-12-06 | True QuickGELU CLIP baseline vs erf CLIP and final models (FP32) | ok | best on refcocog: mobileclip2-b+gelusig#checkpoints/025_ft-b-gelusig/model.pt 87.34 | `81cdcf8` |
| [044](044_s22-clip-quickgelu-baseline/README.md) | 2026-12-06 | True official OpenAI CLIP (QuickGELU) baseline on S22 | ok | best valid by RefCOCOg: mobileclip2-b+gelusig#checkpoints/025_ft-b-gelusig/model.pt (15.4 ms) | `81cdcf8` |
| [045](045_kd-b-gelusig-192/README.md) | 2026-12-06 | Recovery fine-tuning and embedding distillation of QuickGELU B at 192 px | ok | mobileclip2-b+gelusig@192 refcocog: 86.39 -> 87.42 (+1.03) | `81cdcf8` |
| [046](046_compare-192-kd/README.md) | 2026-12-06 | Distilled 192-px QuickGELU B vs full 224-px B, untrained 192-px, pruned+KD, and baseline (FP32) | ok | best on refcocog: mobileclip2-b+gelusig#checkpoints/025_ft-b-gelusig/model.pt 87.34 | `81cdcf8` |
| [047](047_ft-b-gelusig-catbatch/README.md) | 2026-12-06 | Category-grouped hard-negative batching on QuickGELU B (025 recipe) | ok | mobileclip2-b+gelusig refcocog: 71.34 -> 86.15 (+14.81) | `81cdcf8` |
| [048](048_compare-catbatch/README.md) | 2026-12-06 | Category-grouped hard-negative batching vs uniform random batching (FP32) | ok | best on refcocog: mobileclip2-b+gelusig#checkpoints/025_ft-b-gelusig/model.pt 87.34 | `81cdcf8` |
| [049](049_s22-b-192-kd/README.md) | 2026-12-06 | Recovery-distilled QuickGELU B at 192 px on the S22 | ok | best valid by RefCOCOg: mobileclip2-b+gelusig@192#checkpoints/045_kd-b-gelusig-192/model.pt (12.2 ms) | `81cdcf8` |
| [050](050_test-fold-addendum/README.md) | 2026-12-06 | Held-out test fold addendum: true QuickGELU baseline and distilled 192-px model | ok | best on test: mobileclip2-b+gelusig@192#checkpoints/045_kd-b-gelusig-192/model.pt 58.80 | `81cdcf8` |
