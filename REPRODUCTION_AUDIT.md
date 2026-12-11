# U-RWKV Reproduction Audit Report

> **Audit Date:** 2026-11-13  
> **Auditor Role:** Senior AI Research Engineer & Research Paper Reproduction Auditor  
> **Audit Mode:** Read-only — no code was modified, installed, or executed  

---

## Table of Contents

1. [Paper Overview](#1-paper-overview)
2. [Methodology Summary](#2-methodology-summary)
3. [Project Architecture & File Structure](#3-project-architecture--file-structure)
4. [Paper-vs-Code Comparison](#4-paper-vs-code-comparison)
5. [Missing & Incomplete Components](#5-missing--incomplete-components)
6. [Potential Bugs & Methodological Deviations](#6-potential-bugs--methodological-deviations)
7. [Dataset & Pretrained-Weight Requirements](#7-dataset--pretrained-weight-requirements)
8. [Dependency & Environment Assessment](#8-dependency--environment-assessment)
9. [Google Colab Free Feasibility](#9-google-colab-free-feasibility)
10. [Kaggle Free GPU Feasibility](#10-kaggle-free-gpu-feasibility)
11. [Reproduction Difficulty Rating](#11-reproduction-difficulty-rating)
12. [Prioritized List of Required Fixes](#12-prioritized-list-of-required-fixes)
13. [Recommended Reproduction Workflow](#13-recommended-reproduction-workflow)
14. [Remaining Uncertainties & Limitations](#14-remaining-uncertainties--limitations)

---

## 1. Paper Overview

| Field | Detail |
|---|---|
| **Title** | U-RWKV (inferred from code and paper filename) |
| **Domain** | Medical Image Segmentation |
| **Core Idea** | A U-Net-style encoder-decoder for 2-D medical images that replaces self-attention with **RWKV v6 recurrent attention** (`WKV` CUDA kernel) and multi-directional spatial scanning (horizontal forward/backward + vertical forward/backward scans, i.e. 4-direction scan) |
| **Paper File** | `PAPER/U-RWKV_paper.pdf` (18.4 MB) — PDF present but not machine-readable in this audit |
| **Key Datasets** | BUSI (Breast Ultrasound), ISIC 2018, ISIC 2019, Polyp, ColonDB, ClinicalDB |
| **Primary Metrics** | IoU, Dice, Sensitivity (SE), Precision (PC), F1, Accuracy (ACC) |

> **Note:** The paper PDF was identified but not parsed directly (requires PDF reader). All paper details below were inferred from the codebase's comments, variable names, shell scripts, and the README. Findings are marked **[INFERRED]** where they derive from code rather than the paper text.

---

## 2. Methodology Summary

### 2.1 Architecture (Inferred from Code)

The proposed model, referred to throughout the code as **`v_enc_256_fffse_dec_fusion_rwkv_with2x4`** (and its 384/512/768 channel variants), appears to be a hierarchical encoder-decoder:

```
Input (3 x H x W)
  |
  v  Encoder (5-stage, channel dims [16,32,128,256,512] or [24,48,96,192,384] etc.)
  |   +-- Stage 1-N:  GSC blocks (3x3 DWConv + 1x1 PointwiseConv + residual)
  |   +-- RWKV-based SpatialInteractionMix at deeper stages
  |
  v  Bottleneck (RWKV attention + 4-direction scan)
  |
  v  Decoder (fusion with skip connections)
  |   +-- Upsampling + skip-connection fusion
  |   +-- RWKV-based blocks in decoder
  |
  v  Segmentation head (1x1 conv -> 1 channel output)
```

### 2.2 Key Innovations (Inferred)

1. **WKV CUDA Kernel** — Custom CUDA operator implementing RWKV-style weighted key-value attention in O(T) time, defined in `transformer_learning/cuda/wkv_cuda.cu` and `wkv_op.cpp`.
2. **4-Direction Spatial Scan** — Images are unrolled along 4 directions (horizontal forward/backward, vertical forward/backward) before the RWKV pass, then results are fused. The `q_shift` function implements a channel-shift spatial mixing prior to the WKV computation.
3. **GSC Encoder Block** — A convolutional block combining 3x3 DWConv + 1x1 PointwiseConv paths with gating and residual connections.
4. **FFFSE Decoder** — Decoder uses feature-fusion with skip connections (`fusion_rwkv`).
5. **Multi-Dataset Evaluation** — Training on BUSI (3-fold splits), ISIC 2018/2019, and Polyp datasets.

### 2.3 Training Configuration (Inferred from shell scripts)

| Parameter | Value |
|---|---|
| Optimizer | SGD (momentum=0.9, weight_decay=1e-4) |
| LR Schedule | Polynomial decay: `lr * (1 - iter/max_iter)^0.9` |
| Base LR | Not fixed — varies by script (~0.01 inferred) |
| Epochs | 280 |
| Batch size | 4 (BUSI/Polyp), 16 (ISIC) |
| Loss | DiceLoss or BCEIOUDiceLoss |
| Input size | 256x256 |
| Seed | Fixed (via `seed_torch`) |

---

## 3. Project Architecture & File Structure

### 3.1 Actual Directory Layout

```
U-RWKV/
+-- PAPER/
|   +-- U-RWKV_paper.pdf                        <- Research paper (PDF)
+-- configs/
|   +-- default_config.py                        <- Generic stub config (NOT used by actual training)
+-- models/
|   +-- cmunext/                                 <- Experimental/ablation model variants (many dated files)
|   |   +-- CMUNeXt_rwkv_0122.py                 <- Fully self-contained RWKV variant (hardcoded wrong CUDA paths)
|   |   +-- CMUNeXt_rwkv_0122_quardscan.py       <- Quad-scan variant
|   |   +-- [12 other experimental .py files]
|   +-- components/                              <- Core encoder/decoder building blocks
|   |   +-- compnet1225_enc_rwkv_single_Decoder_rwkv4dfortest.py  <- LARGEST file (251KB, likely key model)
|   |   +-- compnet1225_enc_rwkv_single_Decoder_rwkv4d.py        <- Key model variant
|   |   +-- compnet1225_enc_rwkv_single_Decoder.py               <- Key model variant
|   |   +-- compnet1225_enc_rwkv.py                              <- Main RWKV encoder
|   |   +-- [15 other experimental .py files]
|   |   +-- transformer_learning/
|   |       +-- cuda/
|   |           +-- wkv_cuda.cu                  <- CUDA kernel (PRESENT)
|   |           +-- wkv_op.cpp                   <- CUDA extension loader (PRESENT)
|   +-- utils/
|   |   +-- scan.py                              <- Scan utilities
|   |   +-- scan_scan_inv.py                     <- Scan + inverse scan functions (complete)
|   |   +-- [ERF/feature-map visualization scripts]
|   +-- v_enc_256/
|       +-- model.py                             <- 6903-line monolithic model file (KEY MODEL)
+-- scripts/
|   +-- train/                                   <- Historical training shell scripts (reference only)
|   +-- inference/                               <- Historical inference shell scripts
+-- src/
|   +-- visualization/
|       +-- visualize.py                         <- Utility visualizer (NOT a dataset loader)
+-- train/
|   +-- main.py                                  <- Actual training entry point (imports broken src.*)
|   +-- eval.py                                  <- Actual eval entry point (massive; heavily commented-out)
+-- utils/
|   +-- losses.py                                <- Loss functions (complete)
|   +-- metrics.py                               <- Evaluation metrics (complete)
|   +-- scan_scan_inv.py                         <- Duplicate of models/utils version (complete)
|   +-- util.py                                  <- AverageMeter utility (complete)
+-- main.py                                      <- Stub entry point (imports MISSING src.* packages)
+-- eval.py                                      <- Stub eval (imports MISSING src.dataloader)
+-- requirements.txt                             <- Minimal dependency list
+-- README.md                                    <- Contains "PRIVATE VERSION" warning
```

### 3.2 Critical Observation: Two Parallel Codebases

The repository contains **two incompatible entry-point layers**:

| Layer | Files | Status |
|---|---|---|
| **Stub layer** (top-level) | `main.py`, `eval.py` | References `src.dataloader`, `src.utils`, `models.urwkv.*` — **ALL MISSING** |
| **Actual research layer** | `train/main.py`, `train/eval.py` | References `Tan9/` project root prefix, `main_vs_comp_cmunext.py`, `src.network.*` — **ALL MISSING** |

The shell scripts call `Tan9/main_vs_comp_cmunextN.py`, `Tan9/main.py`, etc., indicating the **actual codebase lives in a subdirectory called `Tan9/`** that was never committed.

---

## 4. Paper-vs-Code Comparison

| # | Paper Requirement | Expected Implementation | Existing Implementation | Status | Evidence | Required Action |
|---|---|---|---|---|---|---|
| 1 | **U-Net encoder-decoder** | 5-stage downsampling encoder + 4-stage upsampling decoder | Present in `models/v_enc_256/model.py` and `compnet1225_*` files | PARTIAL | `model.py:1-6903` | Identify canonical model class; fix import paths |
| 2 | **RWKV WKV Attention** | Custom CUDA kernel for WKV recurrence | Present: `transformer_learning/cuda/wkv_cuda.cu` + `wkv_op.cpp` | PARTIAL | `model.py:L23-L24`, `CMUNeXt_rwkv_0122.py:L66-L67` | Fix hardcoded `Tan9/` path in `load()` calls |
| 3 | **4-Direction Spatial Scan** | H-fwd, H-bwd, V-fwd, V-bwd scans + result fusion | Present in `scan_scan_inv.py`; used in model | COMPLETE | `utils/scan_scan_inv.py`, `models/utils/scan_scan_inv.py` | None (but integration path is broken) |
| 4 | **Q-Shift spatial mixing** | Channel-shifted token mixing before WKV | Implemented (`q_shift` function in `model.py`) | COMPLETE | `model.py:L29-L113` | None |
| 5 | **GSC Encoder Block** | 3x3 DWConv + 1x1 PointwiseConv + gating | Present in `CMUNeXt_rwkv_0122.py` and `compnet*` | PARTIAL | `CMUNeXt_rwkv_0122.py:L4-L43` | Confirm canonical class |
| 6 | **Dataset loader (BUSI)** | Custom DataLoader with augmentation | **COMPLETELY MISSING** — `src/dataloader/` does not exist | MISSING | Referenced in `main.py:L14`, `eval.py:L11` | Must be written from scratch |
| 7 | **Dataset loader (ISIC 18/19)** | Same as above | **COMPLETELY MISSING** | MISSING | Scripts reference dataset names | Must be written or recovered |
| 8 | **Dataset loader (Polyp)** | Same as above | **COMPLETELY MISSING** | MISSING | Scripts reference `poly_1`, `colonDB`, `clinicDB` | Must be written or recovered |
| 9 | **Main training entry point** | Runnable `main.py` or equivalent | `train/main.py` imports `main_vs_comp_cmunext` (missing) | MISSING | `train/main.py:L29` | Re-write training loop using existing `utils/` |
| 10 | **Evaluation/inference script** | Full eval with per-sample metrics | `train/eval.py` is 1605 lines, almost entirely commented out | MISSING | `train/eval.py` | Uncomment/re-wire eval logic |
| 11 | **Model selection / factory** | Clean model instantiation | `train/main.py:L32-L199` has model factory but imports `src.network.*` (missing) | MISSING | `train/main.py:L36` | Remap imports to existing `models/` paths |
| 12 | **SGD optimizer + poly LR** | SGD momentum=0.9, poly schedule | Present in `train/main.py:L213,L289` | COMPLETE | `train/main.py:L213-L291` | None (but file is not runnable) |
| 13 | **DiceLoss / BCEIOUDiceLoss** | Standard Dice + BCE + IOU loss | Present in `utils/losses.py` | COMPLETE | `utils/losses.py` | None |
| 14 | **IoU + Dice + SE/PC/F1/ACC metrics** | Per-epoch metric computation | Present in `utils/metrics.py` | COMPLETE | `utils/metrics.py` | None |
| 15 | **Data augmentation** | Flip, rotate, crop | Referenced in `configs/default_config.py` stub but no implementation | MISSING | `configs/default_config.py:L31-L34` | Implement in dataset loader |
| 16 | **Checkpoint saving** | Best-IoU model checkpoint | Present in `train/main.py:L354-L366` | COMPLETE | `train/main.py:L354` | None |
| 17 | **WandB logging** | Experiment tracking | Present in `train/main.py:L236-L251` | COMPLETE | `train/main.py:L236` | None (optional for reproduction) |
| 18 | **Pretrained weights** | No external backbone pretrained weights indicated | Not needed if from-scratch training | UNVERIFIED | — | Confirm paper trains from scratch |
| 19 | **Ablation studies** | Scan direction ablation, component ablation | Shell scripts present for ablation but no runnable code | MISSING | `scripts/inference/cab_scan_*.sh` | Requires full pipeline first |
| 20 | **Comparison baselines** | UNet, AttU-Net, UNeXt, CMUNeXt, CMUNet, etc. | Partially present in `models/components/` | PARTIAL | `models/components/CMUNet.py`, `UNet3plus.py` | Complete imports in model factory |

---

## 5. Missing & Incomplete Components

### 5.1 CRITICAL — Prevents Any Training

| Missing Component | Why Needed | Reconstructable from Paper? | Confidence |
|---|---|---|---|
| **`src/dataloader/dataset.py`** (entire package) | All entry points import this for BUSI, ISIC, Polyp data loading | Yes — standard medical image dataset loaders are well-known | HIGH |
| **`src/network/`** (entire package) | `train/main.py` imports all models from here | Yes — the actual model files exist in `models/` and just need path remapping | HIGH |
| **`src/utils/`** (losses, metrics, util) | Imported by `train/main.py` and `train/eval.py` | Yes — identical files exist under `utils/` | HIGH |
| **`main_vs_comp_cmunext.py`** | Imported by `train/main.py` for `seed_torch`, `get_train_parser`, `parse_dims`, `getDataloader` | Yes — standard boilerplate, reconstructable | HIGH |
| **`models/urwkv/`** (base, attention, vit, fusion) | Imported by root `main.py` | Partially — `v_enc_256/model.py` likely contains the main model | MEDIUM |
| **`models/variants/`** (unet, unext, unet3plus, dwconv) | Imported by root `main.py` | Yes — exist in `models/components/` | HIGH |

### 5.2 HIGH — Prevents Canonical Reproduction

| Missing Component | Why Needed | Reconstructable? |
|---|---|---|
| **CUDA build environment** | WKV CUDA kernel must be compiled at runtime via `torch.utils.cpp_extension.load()` | Yes — files exist; needs NVCC + correct CUDA toolkit |
| **Hardcoded `Tan9/` path in CUDA load** | `wkv_cuda = load(sources=[os.path.join(os.getcwd(),'Tan9','src','network',...)])` will fail in this repo layout | Yes — fix path to `models/components/transformer_learning/cuda/` |
| **Dataset directory structure** | Scripts assume paths like `busi_train.txt`, `isic18_3`, etc. | Dataset-specific; download required |
| **`v_enc_384/`, `v_enc_512/`, `v_enc_768/` dirs** | Referenced in README but only `v_enc_256/model.py` exists | The single `model.py` is parametric (dims arg); subdirs are missing |

### 5.3 MEDIUM — Affects Reproducibility Quality

| Missing Component | Why Needed | Reconstructable? |
|---|---|---|
| **`thop` (FLOPs profiler)** | Used in `train/main.py:L380` for FLOPs/param reporting | Yes — `pip install thop` |
| **`configs/` with actual training configs** | Only a stub generic config exists | Partially from shell scripts |
| **Cross-validation split files** | Scripts reference `busi_train.txt`, `busi_val.txt` etc. | Need original dataset split files |
| **Inference / test pipeline** | `train/eval.py` is almost entirely commented out | Partially reconstructable |

---

## 6. Potential Bugs & Methodological Deviations

### Bug 1 — Hardcoded Absolute Path in CUDA Loader (CRITICAL)

**Location:** `models/v_enc_256/model.py:L23`, `models/cmunext/CMUNeXt_rwkv_0122.py:L66`, and all similar files.

```python
# BROKEN: Assumes the repo is at a path called "Tan9/"
wkv_cuda = load(name="wkv",
  sources=[
    os.path.join(os.getcwd(), 'Tan9', 'src', 'network', 'conv_based',
                 'transformer_learning', 'cuda', 'wkv_op.cpp'),
    os.path.join(os.getcwd(), 'Tan9', 'src', 'network', 'conv_based',
                 'transformer_learning', 'cuda', 'wkv_cuda.cu')
  ], ...)
```

**Actual CUDA files are at:** `models/components/transformer_learning/cuda/`  
**Fix:** Replace path with `os.path.join(os.path.dirname(__file__), '..', 'components', 'transformer_learning', 'cuda', ...)`.

---

### Bug 2 — Duplicate `q_shift` Definition (MODERATE)

**Location:** `models/v_enc_256/model.py:L29-L48` and `L69-L113`.

The function `q_shift` is **defined twice** in the same file with different signatures and behaviours. The second definition at L69 silently overrides the first. The second version performs `in_vertical_scan` only and ignores the `scan_type` parameter (the scan-type dispatch is commented out). This may cause incorrect spatial mixing.

---

### Bug 3 — `IOUDiceLoss` Double-Applies Sigmoid (MODERATE)

**Location:** `utils/losses.py:L81-L102`

```python
class IOUDiceLoss(nn.Module):
    def forward(self, input, target):
        input = torch.sigmoid(input)        # sigmoid applied here...
        ...
        iou_loss = IOULoss()(input, target) # IOULoss ALSO applies sigmoid internally
```

`IOULoss.forward()` starts with `input = torch.sigmoid(input)`, so when called from `IOUDiceLoss`, sigmoid is applied **twice** on the already-sigmoidized input. This produces incorrect IoU loss values. This bug exists in both `IOUDiceLoss` and `BCEIOUDiceLoss`.

---

### Bug 4 — Dice Metric Computed Indirectly (MINOR)

**Location:** `utils/metrics.py:L57`

```python
dice = (2 * iou) / (iou + 1)
```

This is a mathematically correct IoU-to-Dice conversion formula. However, the standard formulation computes Dice directly from TP/FP/FN. This indirect formula loses precision at boundary cases. It is not wrong but deviates from most paper implementations.

---

### Bug 5 — Root `main.py` Missing `depths` and `kernels` Args (MODERATE)

**Location:** `main.py:L77-L78` (root-level `main.py`)

```python
dims = parse_list_arg(args.dims)
depths = parse_list_arg(args.depths)   # args.depths is never defined in get_args()
kernels = parse_list_arg(args.kernels) # args.kernels is never defined in get_args()
```

`get_args()` only defines `--dims`, not `--depths` or `--kernels`. This will raise `AttributeError` immediately.

---

### Bug 6 — `T_MAX = 4096` Constraint (ARCHITECTURAL)

**Location:** `models/v_enc_256/model.py:L17`

```python
T_MAX = 4096
```

For 256x256 images, sequence length T = 256x256 = 65,536 >> 4096. This means the CUDA kernel will **crash with `assert T <= T_MAX`** at runtime for the stated input size. Either the input is patchified/downsampled before the RWKV layer (reducing T), or T_MAX needs to be increased significantly (which dramatically increases VRAM).

The comment "128x128 2048 均不可以" (Chinese: "128x128 2048 all cannot") confirms this is a known issue. The RWKV layers are almost certainly applied to already-downsampled feature maps (e.g., 32x32 = 1024 tokens at the bottleneck), keeping T <= 4096.

---

## 7. Dataset & Pretrained-Weight Requirements

### 7.1 Datasets Required

| Dataset | Type | Public? | Access | Approx. Size |
|---|---|---|---|---|
| **BUSI** | Breast Ultrasound Images & Masks | YES | Kaggle / research page | ~600 images |
| **ISIC 2018** | Skin Lesion Segmentation | YES | ISIC Challenge website | ~2,594 training |
| **ISIC 2019** | Skin Lesion Classification | YES | ISIC Challenge website | ~25,000 images |
| **Polyp (Kvasir-SEG)** | Colonoscopy Polyps | YES | Simula Research | ~1,000 images |
| **ClinicalDB** | Clinical Polyps | YES | Research download | ~612 images |
| **ColonDB** | Colon Polyp | YES | Research download | ~380 images |

> **Important:** No pretrained weights are required. The model appears to be trained from scratch. No backbone pretrained checkpoint loading was observed in any model file.

### 7.2 Expected Data Directory Structure (Inferred from Scripts)

```
data/
+-- BUSI/
|   +-- busi_train.txt    <- Image path list (custom split files)
|   +-- busi_val.txt
|   +-- [images + masks]
+-- ISIC2018/
|   +-- [train/val/test splits]
+-- polyp/
    +-- [train/val/test splits]
```

> **Warning:** The exact dataset directory structure and split file format are **not documented** anywhere in the repository. These must be inferred from the (missing) `src/dataloader/dataset.py` or recovered from the original `Tan9/` codebase.

---

## 8. Dependency & Environment Assessment

### 8.1 `requirements.txt` Analysis

```
torch>=1.8.0        # Too old — WKV CUDA kernel uses modern CUDA features
torchvision>=0.9.0
einops>=0.3.0       # Required for rearrange() calls
timm>=0.4.12        # Required for DropPath
wandb>=0.12.0       # Experiment tracking (optional)
numpy>=1.19.2
pillow>=8.0.0
tqdm>=4.50.0
scikit-learn>=0.24.0
matplotlib>=3.3.0
```

### 8.2 Missing Dependencies

| Package | Usage | Notes |
|---|---|---|
| `thop` | FLOPs/param counting in `train/main.py:L380` | `pip install thop` |
| `cv2 (opencv-python)` | Used in `src/visualization/visualize.py` | `pip install opencv-python` |
| **NVCC (CUDA compiler)** | Required to compile `wkv_cuda.cu` at runtime | Must match PyTorch CUDA version |

### 8.3 CUDA Kernel Compatibility

The `wkv_cuda.cu` kernel uses:
- `extra_cuda_cflags=['-res-usage', '--maxrregcount 60', '--use_fast_math', '-O3', '-Xptxas -O3', f'-DTmax={T_MAX}']`
- Requires CUDA >= 11.0 and a compatible C++ compiler
- Incompatible with CPU-only execution
- **GPU is mandatory — no CPU fallback exists**

### 8.4 Recommended Environment

```
Python 3.8-3.10
PyTorch 1.13 or 2.0 (with CUDA 11.7+)
CUDA Toolkit 11.7+ (for kernel compilation)
torchvision matching PyTorch version
einops, timm, wandb, tqdm, numpy, pillow, scikit-learn, matplotlib, thop, opencv-python
```

---

## 9. Google Colab Free Feasibility

### 9.1 GPU Assignment

Colab Free provides **T4 (16 GB VRAM)** or occasionally P100 (16 GB). Assignment is not guaranteed.

### 9.2 Memory Estimate

| Configuration | Estimated VRAM |
|---|---|
| `v_enc_256` model (dims=[16,32,128,256,512], batch=4, 256x256) | ~6-9 GB |
| `v_enc_384` model (dims=[24,48,96,192,384], batch=4, 256x256) | ~8-12 GB |
| `v_enc_512` model (batch=4) | ~12-18 GB |

> **Warning:** The T_MAX=4096 issue must be resolved first. If RWKV layers process full 256x256 sequences, VRAM usage will explode. Models almost certainly apply RWKV after spatial downsampling (e.g., 32x32 = 1024 tokens at the bottleneck), keeping T <= 4096.

### 9.3 Storage

- Datasets total ~5-10 GB (ISIC 2019 alone ~25 GB uncompressed)
- Colab free disk: ~100 GB — sufficient for most single datasets
- Google Drive mounting required for dataset persistence

### 9.4 Training Time Estimate (T4 GPU)

| Dataset | Epochs | Approx. Time/Epoch | Total |
|---|---|---|---|
| BUSI (~600 imgs, bs=4) | 280 | ~1-2 min | 5-10 hrs |
| ISIC 2018 (~2594 imgs, bs=16) | 280 | ~3-5 min | 14-24 hrs |
| ISIC 2019 (~25000 imgs, bs=16) | 280 | ~20-40 min | 4-9 days |

**Colab Free session limit: 12 hours.** BUSI training may fit in a single session. ISIC 18 would require checkpoint resumption across multiple sessions. ISIC 2019 is **infeasible** on Colab Free.

### 9.5 Colab Free Recommendation

| Criterion | Assessment |
|---|---|
| GPU availability | CONDITIONAL — T4 (not guaranteed) |
| VRAM sufficiency (256-dim model, BUSI/Polyp) | YES — Likely sufficient |
| Session time (BUSI/Polyp) | MARGINAL — Tight; needs checkpoint saves |
| Session time (ISIC 2018) | NO — Exceeds session limit |
| CUDA kernel compilation | YES — Supported |
| Dataset storage | YES — Manageable (BUSI/Polyp) |
| **Overall Colab Free Verdict** | **PARTIAL** — BUSI/Polyp only, with checkpointing |

---

## 10. Kaggle Free GPU Feasibility

### 10.1 GPU Assignment

Kaggle Free provides **P100 (16 GB VRAM)** or **T4 x 2 (16 GB each)**. Sessions are limited to **30 hours/week** and **9 hours per session**.

### 10.2 Key Advantages over Colab

- Longer individual sessions (9h vs 12h — similar)
- Weekly quota allows multiple runs
- Better internet upload/download for datasets
- BUSI, ISIC 2018 datasets available as Kaggle datasets (no manual download)

### 10.3 Kaggle Free Recommendation

| Criterion | Assessment |
|---|---|
| GPU (P100 16 GB) | YES — Sufficient for 256/384-dim models |
| Session limit (9h) | MARGINAL — BUSI/Polyp feasible; ISIC 18 needs resumption |
| Weekly quota (30h) | YES — Enough for a few complete runs |
| Dataset availability | YES — BUSI and ISIC available as Kaggle datasets |
| CUDA kernel compilation | YES — Supported |
| **Overall Kaggle Free Verdict** | **PARTIAL** — BUSI/Polyp + ISIC 2018 feasible; ISIC 2019 marginal |

---

## 11. Reproduction Difficulty Rating

### Overall Rating: **VERY DIFFICULT**

```
RATING:  VERY DIFFICULT

Reason: The repository is a research dump of an internal codebase ('Tan9/' project)
with the actual working code MISSING. The existing files are mostly model architecture
components and experimental variants, but the glue code (data loaders, entry points,
model factory, eval pipeline) that connects them into a runnable system is absent.
```

### Component-Level Assessment

| Dimension | Rating | Notes |
|---|---|---|
| **Code Completeness** | POOR (25%) | Architecture files exist; glue code MISSING |
| **Paper Clarity** | UNKNOWN | PDF present but not parsed in audit |
| **Dataset Availability** | GOOD | All datasets are public |
| **Dependency Compatibility** | MODERATE | CUDA kernel needs correct env; `requirements.txt` is thin |
| **Training Feasibility** | POOR | Training cannot run without major code reconstruction |
| **Evaluation Reproducibility** | POOR | Eval script is 95% commented out |
| **Pretrained Weights** | N/A | From-scratch training (no pretrained backbone needed) |

### Estimated Work to Reach Working Reproduction

| Task | Effort | Priority |
|---|---|---|
| Fix CUDA path in all model files | 1-2 hours | P0 |
| Write `src/dataloader/dataset.py` with proper augmentation | 4-8 hours | P0 |
| Re-wire `src/network/` -> `models/` imports | 2-4 hours | P0 |
| Reconstruct `main_vs_comp_cmunext.py` boilerplate | 2-4 hours | P0 |
| Fix double-sigmoid bug in `IOUDiceLoss` | 30 min | P1 |
| Fix missing `depths`/`kernels` args in `main.py` | 30 min | P1 |
| Reconstruct functional eval script | 4-6 hours | P1 |
| Fix duplicate `q_shift` definition | 1 hour | P1 |
| Validate T_MAX for expected sequence lengths | 1 hour | P2 |
| Implement data augmentation (flip, rotate, crop) | 2-3 hours | P2 |
| **Total Minimum Estimate** | **17-30 hours** | |

---

## 12. Prioritized List of Required Fixes

### P0 — Blockers (Must Fix Before Any Training)

1. **Fix CUDA path** in all files that call `torch.utils.cpp_extension.load()`:
   - `models/v_enc_256/model.py:L23`
   - `models/cmunext/CMUNeXt_rwkv_0122.py:L66`
   - `models/components/compnet1225_enc_rwkv_single_Decoder_rwkv4dfortest.py:L22`
   - Change to reference `models/components/transformer_learning/cuda/`

2. **Create `src/dataloader/dataset.py`** with:
   - `BUSIDataset`, `ISICDataset`, `PolypDataset` classes
   - `get_dataloader(dataset_name, batch_size, img_size)` function
   - Standard augmentation: random horizontal flip, vertical flip, rotation (+-15 degrees), resize, normalize

3. **Create `src/__init__.py`, `src/network/__init__.py`, etc.** and remap model imports from `src.network.conv_based.*` to `models.*`

4. **Create or reconstruct `main_vs_comp_cmunext.py`** providing:
   - `seed_torch(seed)`
   - `get_train_parser()` — argument parser with `--dataset-name`, `--model`, `--batch-size`, `--epoch`, `--base-lr`, `--train-file-dir`, `--val-file-dir`, `--dims`, `--loss-type`, `--num-classes`
   - `parse_dims(dims_str)`
   - `getDataloader(args)`

5. **Identify the canonical model class** — determine which class in which file represents the final paper model (likely a class inside `models/v_enc_256/model.py` or `models/components/compnet1225_enc_rwkv_single_Decoder_rwkv4d.py`)

### P1 — High Priority (Fix Before Validation)

6. **Fix double-sigmoid in `IOUDiceLoss` and `BCEIOUDiceLoss`** (`utils/losses.py:L99, L122`) — either pass already-sigmoidized tensor to `IOULoss` or refactor to avoid double application.

7. **Fix `depths`/`kernels` AttributeError** in root `main.py:L77-L78` — add `--depths` and `--kernels` arguments to `get_args()` or remove those lines.

8. **Fix duplicate `q_shift` definition** in `model.py` — keep only the correct version.

9. **Reconstruct working eval/inference script** from the heavily commented `train/eval.py`.

### P2 — Medium Priority (Before Final Benchmark)

10. **Validate T_MAX** — confirm the actual sequence length fed to WKV layers (should be <= 4096 after downsampling; adjust `T_MAX` if needed).

11. **Add `thop` and `opencv-python` to `requirements.txt`**.

12. **Create cross-validation split files** for BUSI dataset matching the `busi_train.txt`/`busi_val.txt` format used in scripts.

---

## 13. Recommended Reproduction Workflow

```
Step 1: READ THE PAPER
  - Parse PAPER/U-RWKV_paper.pdf
  - Extract: exact model class name, channel dims, number of RWKV layers,
    dataset splits, augmentation details, exact training hyperparameters

Step 2: FIX CUDA PATHS (P0 Fix #1)
  - Create a utility function: get_cuda_sources() -> [wkv_op.cpp, wkv_cuda.cu]
  - Patch all model files to use it

Step 3: CREATE DATA PIPELINE (P0 Fix #2)
  - Write src/dataloader/dataset.py
  - Implement BUSI loader first (smallest dataset, fastest to validate)
  - Test with: python -c "from src.dataloader.dataset import get_dataloader; ..."

Step 4: CREATE ENTRY POINT SKELETON (P0 Fixes #3, #4)
  - Create main_vs_comp_cmunext.py with parser + seed + dataloader
  - Remap src.network.* imports to models.*

Step 5: IDENTIFY CANONICAL MODEL (P0 Fix #5)
  - Read the paper to confirm the final model architecture
  - Point the model factory to the correct class

Step 6: SMOKE TEST (CPU, tiny batch)
  - python train/main.py --dataset-name busi_3 --model v_enc_256_fffse_dec_fusion_rwkv_with2x4
    --batch-size 1 --epoch 1 --base-lr 0.01

Step 7: FIX BUGS (P1 Fixes #6-#9)
  - Verify loss values are reasonable
  - Validate metric computations

Step 8: TRAIN ON BUSI (Colab/Kaggle)
  - 280 epochs, batch=4, SGD, poly LR
  - Target: IoU ~= reported paper value

Step 9: EVALUATE
  - Reconstruct eval pipeline
  - Collect IoU, Dice, SE, PC, F1, ACC

Step 10: SCALE TO OTHER DATASETS
  - ISIC 2018, Polyp, etc.
```

---

## 14. Remaining Uncertainties & Limitations

> **Caution:** The following items represent genuine ambiguities that **cannot be resolved without reading the actual paper PDF** or obtaining the original `Tan9/` codebase.

1. **Canonical model class is unknown.** `models/v_enc_256/model.py` is 6903 lines and contains many classes. The paper's final model class name is not clear from the available code alone.

2. **Exact paper hyperparameters unconfirmed.** The SGD + poly-decay training parameters (LR, weight-decay, batch size, epochs) are inferred from shell scripts that contain many experimental runs. The paper may specify different values.

3. **Augmentation details unknown.** The `configs/default_config.py` stub mentions flip/rotate/crop but no actual augmentation code exists. The paper may specify exact augmentation parameters.

4. **Dataset splits unknown.** For BUSI, scripts reference `busi_1`, `busi_2`, `busi_3` splits — the exact train/val/test division is not documented in the repo.

5. **T_MAX sequence length.** It is assumed the RWKV layers receive downsampled feature maps (not full-resolution), but this needs confirmation from the paper's architecture diagram.

6. **Performance numbers unverified.** No reference results exist in the repository. The paper's reported IoU/Dice numbers cannot be compared until code is running.

7. **This audit has not executed any code.** All findings are from static inspection only. Import errors, shape mismatches, and runtime failures may exist beyond those identified here.

---

## Summary Table

| Phase | Status | Critical Issues |
|---|---|---|
| Paper identified | DONE | PDF present |
| Core RWKV kernel | PARTIAL | CUDA files present; paths broken |
| Model architecture | PARTIAL | Multiple experimental files; canonical model unclear |
| Dataset loaders | MISSING | Entire `src/dataloader/` absent |
| Training entry point | MISSING | Imports from missing `Tan9/` root |
| Evaluation pipeline | MISSING | Script almost entirely commented out |
| Loss functions | PRESENT (with bug) | Double-sigmoid bug in IOUDiceLoss |
| Metrics | COMPLETE | Present and functional |
| Dependencies | PARTIAL | Missing `thop`, `opencv-python`; CUDA required |
| Documentation | POOR | README warns "PRIVATE VERSION" |

---

*Report generated: 2026-11-13 | Audit is READ-ONLY — no changes were made to the codebase.*
