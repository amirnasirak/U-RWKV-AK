# PAPER_SPECIFICATION.md
## U-RWKV: Complete Paper Specification for Reproduction

> **Source Tagging Convention**
> - `[PAPER]` — directly extracted from the PDF (all 11 pages)
> - `[CODE]` — observed from repository inspection
> - `[ASSUMPTION]` — inferred where paper/code are ambiguous; clearly flagged

---

## 1. Citation

```
[PAPER]
Title:   U-RWKV: Lightweight medical image segmentation with direction-adaptive RWKV
Authors: Hongbo Ye, Fenghe Tang, Peiang Zhao, Zhen Huang, Dexin Zhao,
         Minghao Bian, S. Kevin Zhou
Institution: University of Science and Technology of China (USTC) / MIRACLE Center
Venue:   MICCAI 2024 proceedings (style)
```

---

## 2. Abstract Summary

`[PAPER]` U-RWKV proposes a lightweight U-shaped encoder-decoder for medical image segmentation based on the RWKV language model backbone. The key limitation addressed is that existing CNN-based models lack global receptive fields, while Transformer-based models have quadratic computational complexity with respect to image resolution. RWKV offers linear complexity while retaining global context. The paper introduces:

1. **DARM** (Direction-Adaptive RWKV Module) — extends 1-D RWKV to 2-D images via QuadScan (four directional scans) and Dual-RWKV (bidirectional processing).
2. **SASE** (Stage-Adaptive Squeeze-and-Excitation Module) — a stage-aware feature extraction block that uses different channel expansion strategies at shallow vs. deep stages.
3. The resulting **U-RWKV** model achieves competitive or superior DSC on BUSI, Kvasir, ClinicDB, ISIC 2017, and ISIC 2018 datasets with only **2.97M parameters** and **7.28 GFLOPs**.

---

## 3. Research Contributions

`[PAPER]` Three explicit contributions from Section 1 (Introduction):

1. **DARM**: A direction-adaptive RWKV module that applies 4-direction scanning (left-right, right-left, top-bottom, bottom-top) and bidirectional (dual) RWKV processing to capture global spatial dependencies in 2D medical images.
2. **SASE**: A stage-adaptive squeeze-and-excitation module that adapts its channel expansion ratio and convolution strategy according to whether it is operating at a shallow or deep encoder stage.
3. **U-RWKV**: A complete U-shaped segmentation architecture combining SASE encoders, a DARM bottleneck, and a channel-fusion decoder, achieving state-of-the-art lightweight performance on 5 benchmarks.

---

## 4. Architecture Overview

`[PAPER]` U-RWKV follows a standard encoder-decoder (U-Net-like) design:

```
Input (3 × H × W)
    │
    ▼
[Stem Conv]  Conv2d(3→C₁, k=3) + BN + GELU
    │
    ├──[E1] SASE(shallow) ──────────────────────────────────────► skip₁
    │
    ├──[E2] SASE(shallow) ──────────────────────────────────────► skip₂
    │
    ├──[E3] SASE(shallow) ──────────────────────────────────────► skip₃
    │
    ├──[E4] SASE(shallow) ──────────────────────────────────────► skip₄
    │
    ├──[E5] SASE(deep)
    │
    ▼
[DARM Bottleneck]  LoRABlock_f_plus_rev (8 RWKV layers)
    │
    ├──[D4] UpsampleConv + concat(skip₄) + ChannelFusionConv
    ├──[D3] UpsampleConv + concat(skip₃) + ChannelFusionConv
    ├──[D2] UpsampleConv + concat(skip₂) + ChannelFusionConv
    ├──[D1] UpsampleConv + concat(skip₁) + ChannelFusionConv
    │
    ▼
[Seg Head]  Conv2d(C₁→num_classes, k=1)
    │
    ▼
Output (num_classes × H × W)
```

`[PAPER]` Default input resolution: **256 × 256** pixels.  
`[PAPER]` Default output classes: **1** (binary segmentation).

---

## 5. Model Variants and Channel Dimensions

`[PAPER]` The paper reports two model variants:

| Variant   | Params | FLOPs  | Avg DSC |
|-----------|--------|--------|---------|
| U-RWKV   | 2.97M  | 7.28G  | 82.27   |
| U-RWKV-s | 0.46M  | 1.02G  | 80.06   |

`[CODE]` From `models/v_enc_256/model.py`, the channel dimensions (`dims`) for each variant:

| Variant code  | dims                        | Likely paper name |
|---------------|-----------------------------|-------------------|
| `256`         | `[16, 32, 128, 160, 256]`   | **U-RWKV** (base) |
| `384`         | `[24, 48, 96, 192, 384]`    | —                 |
| `512`         | `[32, 64, 128, 256, 512]`   | —                 |
| `768`         | `[48, 96, 192, 384, 768]`   | —                 |

> `[ASSUMPTION]` The variant with `dims=[16,32,128,160,256]` (the "256" factory function) is assumed to correspond to the 2.97M-parameter U-RWKV base model, as it is the one called with `v_enc_256_fffse_dec_fusion_rwkv_with2x4`. The U-RWKV-s variant's dims are not directly identified in the code; it is likely a smaller configuration or a different model entry point.

---

## 6. SASE — Stage-Adaptive Squeeze-and-Excitation Module

`[PAPER]` SASE adapts its channel-mixing strategy to the encoder stage depth.

### 6.1 Shallow Stage SASE

`[PAPER]` Used at encoder stages E1–E4 (lower resolution is not yet reached):

- **DWConv**: Depthwise convolution (3×3 kernel) + BatchNorm
- **Residual connection** around DWConv output
- **Pointwise expand**: Conv1×1, expand channels by **SERatio = 4** (inverted bottleneck)
- **Pointwise contract**: Conv1×1, contract back to original channel count
- Also outputs a 2× max-pooled feature map (`p`) for the next encoder stage input

`[PAPER]` Shallow SASE equation (implicit):
```
h = DWConv(x) + x            # residual depthwise conv
y = PW_contract(GELU(PW_expand(h)))   # inverted bottleneck, expand ratio = 4
p = MaxPool2d(2×2)(y)        # for next stage
```

### 6.2 Deep Stage SASE

`[PAPER]` Used at encoder stage E5 (deepest stage before DARM):

- **SERatio = 1/4**: channels are **reduced** (compressed) first
- **Channel split**: split into **8 groups**
- **DWConv cascade**: each group passes through cascaded depthwise convolutions
- **Concat + expand**: groups are concatenated, then channels are doubled

`[PAPER]` Deep SASE equation (implicit):
```
h = PW_reduce(x)              # reduce by 1/4
groups = split(h, 8)          # split into 8 channel groups
h_i = DWConv_cascade(groups[i]) for each i
h = concat(h_0, ..., h_7)
y = PW_expand(h)              # double channels
```

---

## 7. DARM — Direction-Adaptive RWKV Module

### 7.1 QuadScan

`[PAPER]` DARM applies four spatial scanning directions to convert 2D feature maps to 1D sequences for RWKV processing:

| Direction | Scan name            | Code function              |
|-----------|----------------------|---------------------------|
| θ₁        | Left → Right         | `horizontal_forward_scan`  |
| θ₂        | Right → Left         | `horizontal_backward_scan` |
| θ₃        | Top → Bottom         | `vertical_forward_scan`    |
| θ₄        | Bottom → Top         | `vertical_backward_scan`   |

### 7.2 Algorithm 1 — DARM Forward Pass

`[PAPER]` Verbatim from Algorithm 1 (Section 2.3):

```
Input:  Feature map E ∈ R^(C × H × W)
Output: Feature map D_pre ∈ R^(C × H × W)

Step 1: For each of 4 scan directions θᵢ ∈ {θ₁, θ₂, θ₃, θ₄}:
        Apply scan to get sequence s = θᵢ(E)
        Apply spatial mix: sₒᵤₜ = spa(s) via Bi-WKV (Eq. 1)

Step 2: Apply inverse scan θᵢ⁻¹ to each sₒᵤₜ
        Pixel-wise average across 4 directions → E'

Step 3: D_pre = cha(Flatten(E'))
        [Channel mix applied after spatial mix and averaging]
```

### 7.3 Bi-WKV — Spatial Mixing (Equation 1)

`[PAPER]` The bidirectional WKV attention formula (Eq. 1):

$$
\text{spa}_t = \text{wkv}_t = \frac{\sum_{i \neq t} e^{-|t-i|/(T-1) \cdot w} \cdot k_i v_i + e^{u + k_t} \cdot v_t}{\sum_{i \neq t} e^{-|t-i|/(T-1) \cdot w} \cdot k_i + e^{u + k_t}}
$$

Where:
- `t` = current token index
- `T` = total sequence length (H×W for the given scan)
- `w` = per-channel decay weight (learnable)
- `k`, `v` = key and value projections of the input sequence
- `u` = bonus term for current token (learnable)

### 7.4 VRWKV Process (Equation 2)

`[PAPER]` The complete Vision-RWKV processing pipeline (Eq. 2):

```
VRWKV(X) = cha(Flatten(spa(Vision2Seq(X))))
```

Where:
- `Vision2Seq(X)`: reshape 2D feature to 1D sequence (via scan)
- `spa(·)`: spatial mixing via WKV (Eq. 1)
- `Flatten(·)`: flatten result
- `cha(·)`: channel mixing (MLP/FFN on channel dimension)

### 7.5 DARM Formula (Equation 3)

`[PAPER]` The dual (bidirectional) DARM output (Eq. 3):

```
D_pre = cha(Flatten(Θ⁻¹(spa(s)))) + cha(Flatten(Θ⁻¹(spa(s←))))
```

Where:
- `s` = forward-scanned sequence `θᵢ(E)`
- `s←` = the same input but scanned in reverse / transposed direction
- `Θ⁻¹` = inverse scan operator
- The two terms are **summed** (not concatenated)

This is the **Dual-RWKV** mechanism: the same spatial mix is applied to both the forward and transposed versions of the scan, with their outputs summed.

### 7.6 Channel Mixing (cha)

`[PAPER]`/`[CODE]` The channel mixing function `cha(·)` is a standard RWKV channel-mix (FFN-like MLP on the channel dimension), implemented as `SpectralMixer` in the code.

---

## 8. Decoder

`[PAPER]`/`[CODE]` The decoder uses a channel-fusion block at each upsampling step:

```
D_prev → UpsampleConv(2×) → concat with skip connection → ChannelFusionConv
```

`[CODE]` `ChannelFusionConv` implementation:
- Groups=2 Conv(3×3) + GELU + BN
- Pointwise expand ×4 (1×1) + GELU + BN
- Pointwise contract (1×1) + GELU + BN

---

## 9. Datasets

`[PAPER]` All datasets use a **70/30 train/validation split** unless stated otherwise.

### 9.1 BUSI (Breast Ultrasound Images)

| Field             | Value                              |
|-------------------|------------------------------------|
| Task              | Breast lesion segmentation         |
| Total images      | 780 (600 patients)                 |
| Classes           | Benign, Malignant, Normal          |
| Split             | 70% train / 30% val               |
| Input resolution  | 256×256 `[ASSUMPTION]`            |

### 9.2 Kvasir-SEG

| Field             | Value                              |
|-------------------|------------------------------------|
| Task              | Polyp segmentation                 |
| Total images      | 1000                               |
| Split             | 70% train / 30% val               |

### 9.3 ClinicDB

| Field             | Value                              |
|-------------------|------------------------------------|
| Task              | Colonoscopy polyp segmentation     |
| Total images      | 612                                |
| Split             | 70% train / 30% val               |

### 9.4 ISIC 2017

| Field             | Value                              |
|-------------------|------------------------------------|
| Task              | Skin lesion segmentation           |
| Split             | 70% train / 30% val               |

### 9.5 ISIC 2018

| Field             | Value                              |
|-------------------|------------------------------------|
| Task              | Skin lesion segmentation           |
| Split             | 70% train / 30% val               |

### 9.6 Synapse Multi-organ (Table 2 only)

| Field             | Value                              |
|-------------------|------------------------------------|
| Task              | Multi-organ CT segmentation        |
| Split             | Paper follows standard Synapse split `[ASSUMPTION]` |

---

## 10. Preprocessing and Augmentation

`[PAPER]` The paper states it "follows settings from CMUNeXt [22] and CMU-Net [25]". Exact augmentation details are not explicitly listed in the U-RWKV paper.

`[ASSUMPTION]` Based on CMUNeXt standard practice:
- Random horizontal flip
- Random vertical flip
- Random rotation (±90°)
- Resize to 256×256
- Normalization: mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5] `[ASSUMPTION]`

> **⚠ AMBIGUITY:** The exact augmentation parameters are not specified in the U-RWKV paper. CMUNeXt's augmentation must be referenced externally.

---

## 11. Training Configuration

`[PAPER]`

| Hyperparameter         | Value                              |
|------------------------|------------------------------------|
| Epochs                 | 280                                |
| GPU                    | Single NVIDIA GeForce RTX 3090     |
| RWKV initialization    | Pretrained Vision-RWKV weights [9] |
| Optimizer              | Follows CMUNeXt settings `[ASSUMPTION: AdamW]` |
| Learning rate          | Follows CMUNeXt settings `[ASSUMPTION: 1e-4]` |
| Batch size             | Follows CMUNeXt settings `[ASSUMPTION: 16]` |
| Loss function          | BCE + IoU + Dice `[CODE]`          |
| Mixed precision        | Not stated `[ASSUMPTION: fp32]`    |
| Scheduler              | Not stated `[ASSUMPTION: cosine or step]` |

> **⚠ CRITICAL:** "The RWKV model is initialized with weights from [9]" — Vision-RWKV pretrained weights are **required**. Reference [9] = Duan et al., arXiv:2403.02308 (Vision-RWKV). These weights must be downloaded from the Vision-RWKV repository before training.

---

## 12. Loss Functions

`[CODE]` From `utils/losses.py`:

- **`IOULoss`**: Binary IoU loss
- **`DiceLoss`**: Dice loss (with sigmoid)
- **`BCELoss`**: Binary cross-entropy
- **`IOUDiceLoss`**: IoU + Dice combination
- **`BCEIOUDiceLoss`**: BCE + IoU + Dice combination (used in training script)

> **⚠ BUG FOUND:** `IOUDiceLoss` and `BCEIOUDiceLoss` apply `torch.sigmoid()` on the input before passing to `IOULoss`, which applies `torch.sigmoid()` again internally. This double-sigmoid is a confirmed bug (see `MODEL_VERIFICATION.md`).

---

## 13. Evaluation Metrics

`[PAPER]`

| Metric | Full name                 | Formula                             |
|--------|---------------------------|-------------------------------------|
| DSC    | Dice Similarity Coefficient | `2×|P∩G| / (|P|+|G|)`             |
| IoU    | Intersection over Union   | `|P∩G| / |P∪G|`                    |
| HD95   | 95th percentile Hausdorff distance | Used only for Synapse dataset |

---

## 14. Baselines and Comparison Methods

`[PAPER]` Table 1 comparisons (5-dataset benchmark):

| Model          | Params | FLOPs  | Avg   | BUSI  | Kvasir | Clinic | ISIC'17 | ISIC'18 |
|----------------|--------|--------|-------|-------|--------|--------|---------|---------|
| U-Net          | 31.0M  | 54.7G  | 79.46 | 72.03 | 86.13  | 89.06  | 87.80   | 82.26   |
| Attention U-Net| 34.9M  | 66.6G  | 79.80 | 76.21 | 86.60  | 88.73  | 87.52   | 79.93   |
| TransUNet      | 93.0M  | 24.6G  | 77.89 | 78.81 | 83.39  | 83.35  | 86.75   | 77.15   |
| Swin-UNet      | 27.2M  | 5.9G   | 78.21 | 72.42 | 85.10  | 86.55  | 87.13   | 79.83   |
| CMU-Net        | 49.9M  | 90.4G  | 81.95 | 82.46 | 87.38  | 90.14  | 89.72   | 80.07   |
| CMUNeXt-S      | 2.98M  | 2.0G   | 80.19 | 79.79 | 86.07  | 89.23  | 89.54   | 85.52   |
| CMUNeXt        | 29.5M  | 20.9G  | 82.14 | 81.21 | 87.39  | 90.37  | 90.72   | 85.00   |
| **U-RWKV-s**  | **0.46M** | **1.02G** | **80.06** | **79.77** | **86.15** | **87.98** | **89.41** | **86.94** |
| **U-RWKV**    | **2.97M** | **7.28G** | **82.27** | **82.34** | **88.17** | **90.58** | **90.13** | **87.26** |

---

## 15. Synapse Results (Table 2)

`[PAPER]`

| Model       | Params | FLOPs | DSC↑  | HD95↓ |
|-------------|--------|-------|-------|-------|
| TransUNet   | 93.0M  | 24.6G | 77.48 | 31.69 |
| Swin-UNet   | 27.2M  | 5.9G  | 79.13 | 21.55 |
| CMUNeXt     | 29.5M  | 20.9G | 80.57 | 26.34 |
| **U-RWKV** | **2.97M** | **7.28G** | **80.64** | **26.61** |

---

## 16. Ablation Study Results (Table 3)

`[PAPER]` IoU scores on BUSI / Kvasir / ISIC'17 (Avg):

| Configuration          | BUSI  | Kvasir | ISIC'17 | Avg   |
|------------------------|-------|--------|---------|-------|
| Full U-RWKV            | 71.01 | 79.58  | 82.27   | 77.62 |
| w/o DARM               | 66.73 | 76.55  | 81.62   | 74.97 |
| w/o SASE               | 68.57 | 75.78  | 81.53   | 75.29 |
| w/o DualRWKV           | 70.30 | 77.31  | 82.42   | 76.68 |

`[PAPER]` Conclusion: Both DARM and SASE contribute meaningfully; DualRWKV adds ~0.94 IoU points on average.

---

## 17. Effective Receptive Field Analysis

`[PAPER]` U-RWKV achieves a **high-contribution ratio of 0.992** at the 0.99 threshold, compared to 0.568 for U-Net, demonstrating the global receptive field advantage of the RWKV-based architecture.

---

## 18. Pretrained Weights Requirement

`[PAPER]` Section 3.1 states:

> "The RWKV model is initialized with weights from [9]."

Reference [9] = **Duan et al., "Vision-RWKV: Efficient and Scalable Visual Perception with RWKV-Like Architectures," arXiv:2403.02308, 2024.**

- Repository: https://github.com/OpenGVLab/Vision-RWKV
- These pretrained RWKV weights must be downloaded and loaded before training.
- The checkpoint format and loading mechanism must be verified against the actual Vision-RWKV release.
- **This is a critical blocker for reproduction.**

---

## 19. Summary of Ambiguities

| # | Ambiguity | Impact | Source |
|---|-----------|--------|--------|
| 1 | Exact optimizer (type, LR, weight decay) | High | Paper defers to CMUNeXt |
| 2 | Exact batch size | Medium | Paper defers to CMUNeXt |
| 3 | Exact augmentation parameters | Medium | Paper defers to CMUNeXt |
| 4 | U-RWKV-s model dims (not found in code) | High | Not identified in code |
| 5 | Exact Vision-RWKV pretrained weight file + loading key | Critical | Not documented in repo |
| 6 | LR scheduler type and schedule | Medium | Not stated |
| 7 | Synapse dataset split (custom or standard) | Medium | Assumed standard |
| 8 | Exact normalization values | Low | Standard assumption |

---

*Document version: 1.0 | Generated from full PDF extraction + code audit | Date: 2025*
