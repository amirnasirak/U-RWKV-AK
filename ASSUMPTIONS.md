# ASSUMPTIONS.md
## U-RWKV Reproduction Assumptions Register

This document tracks all working assumptions made during the reproduction of the U-RWKV research paper (*"U-RWKV: Lightweight medical image segmentation with direction-adaptive RWKV"*, Ye et al., MICCAI 2024), distinguishing explicit paper specifications, verified repository code, assumptions, and repairs.

---

### Classification Taxonomy
- `[PAPER]`: Directly stated in the research paper.
- `[CODE]`: Directly observed in the authentic repository source.
- `[ASSUMPTION]`: Inferred where paper or code is silent or ambiguous.
- `[REPAIR]`: Technical correction applied to an identified, demonstrable code defect.

---

## Registered Items

| ID | Category | Status | Component | Description & Justification |
| :--- | :--- | :--- | :--- | :--- |
| **ASM-001** | `[PAPER]` / `[CODE]` | Active | Canonical Model | `v_enc_256_fffse_dec_fusion_rwkv_with2x4` in `models/v_enc_256/model.py` (inner class `VEncSym`) corresponds to the 2.97M param / 7.28 GFLOPs base model reported in Table 1. |
| **ASM-002** | `[PAPER]` | Active | Input Resolution | Default input shape is `(B, 3, 256, 256)` and binary segmentation output is `(B, 1, 256, 256)`. |
| **ASM-003** | `[PAPER]` | Active | Training Schedule | 280 epochs on an NVIDIA GPU (RTX 3090 in paper). 70/30 train/val deterministic split on BUSI, Kvasir, ClinicDB, ISIC 2017/2018. |
| **ASM-004** | `[PAPER]` | Active | Pretrained Weights | RWKV bottleneck is initialized with pretrained Vision-RWKV weights (`arXiv:2403.02308`). Model can also be evaluated from-scratch as a baseline (Mode B). |
| **ASM-005** | `[ASSUMPTION]` | Active | Optimizer & LR | Citing CMUNeXt settings: AdamW optimizer, initial LR $1 \times 10^{-4}$, weight decay $0.01$ (or $1 \times 10^{-2}$), cosine annealing scheduler down to $1 \times 10^{-6}$. |
| **ASM-006** | `[ASSUMPTION]` | Active | Batch Size | Default batch size of 8 or 16 for 256x256 inputs. Batch size 4/8 in shell scripts (`scripts/train/refer_pre_ablation.sh`). Standard default set to 8 for free GPU feasibility. |
| **ASM-007** | `[ASSUMPTION]` | Active | Data Augmentation | Follows CMUNeXt: Random horizontal flip (p=0.5), random vertical flip (p=0.5), random rotation (±90° or 0/90/180/270), bilinear resize to 256x256 for images, nearest neighbor for masks. Normalization: mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5] or ImageNet mean/std. |
| **ASM-008** | `[REPAIR]` | Active | CUDA Extension Path | `models/v_enc_256/model.py:23` contains hardcoded `'Tan9/src/network/...'`. Resolved dynamically relative to file location. |
| **ASM-009** | `[REPAIR]` | Active | Scan Utilities Import | `models/v_enc_256/model.py:13` imports `from .scan_scan_inv import ...`, but `scan_scan_inv.py` was missing in `models/v_enc_256/`. Restored from `models/components/scan_scan_inv.py`. |
| **ASM-010** | `[REPAIR]` | Active | `q_shift` Duplicate | Two conflicting definitions of `q_shift` in `models/v_enc_256/model.py`. The second definition disables directional branching. Consolidate into verified 2D directional shift in Phase 2. |
| **ASM-011** | `[REPAIR]` | Active | Double-Sigmoid Loss | `IOUDiceLoss` and `BCEIOUDiceLoss` in `utils/losses.py` apply sigmoid twice to logits. Standardized to receive raw logits and apply sigmoid once in Phase 2. |
| **ASM-012** | `[ASSUMPTION]` | Active | Execution Platform | Target reproduction environments are Google Colab (T4) and Kaggle (P100/T4) with CUDA. CPU-only fallback provided for testing environments without compilers. |
| **ASM-013** | `[CODE]` | Active | Parameter Count Discrepancy | Total model parameters are 3,004,450 (3.004M). 26,352 parameters belong to unused `self.pwconv` in shallow `MultiSE` stages. Active parameters are 2,978,098 (2.978M), which rounds to the paper's reported 2.97M. |
| **ASM-014** | `[CODE]` / `[ASSUMPTION]` | Active | Vision-RWKV Checkpoint Incompatibility | Public Vision-RWKV checkpoints have channel dimensions 192 (Tiny), 384 (Small), 768 (Base). The canonical U-RWKV bottleneck has dimension 256. Public checkpoints are shape-incompatible with the 256 model; canonical reproduction proceeds via Mode B (From-Scratch). |
| **ASM-015** | `[REPAIR]` | Active | Differentiable `IOULoss` | Original `IOULoss` used boolean thresholding (`input > 0.5`), yielding zero gradients; combined losses also applied sigmoid twice. Updated `IOULoss` to differentiable Soft IoU on raw logits while keeping `0.5/0.5` and `0.33/0.34/0.33` weights. |
| **ASM-016** | `[REPAIR]` / `[CODE]` | Active | WKV Reference Parity | Audited `wkv_cuda.cu` and confirmed `w` enters linearly (`k[i] - w * |t - i|`), not via `exp(w)`. Updated `wkv_reference_forward` accordingly. |
| **ASM-017** | `[CODE]` / `[ASSUMPTION]` | Active | BUSI Normal Scans | Normal BUSI scans contain no lesions (empty masks) and are excluded by default (`include_normal=False`) so they are not treated as lesion-positive segmentation examples unless explicitly enabled. |
| **ASM-018** | `[ASSUMPTION]` | Active | Image-Level vs Patient-Level Splits | Public BUSI, Kvasir-SEG, CVC-ClinicDB, and ISIC 2017/2018 releases do not ship patient IDs in filenames. `deterministic_split` uses patient-level splitting when `patient_id` is supplied via metadata CSV, and otherwise explicitly records `split_level: "image"` in the saved JSON manifest. |
| **ASM-019** | `[CODE]` / `[ASSUMPTION]` | Active | Optimizer & Scheduler | `train/main.py:213,289` uses `SGD(momentum=0.9, weight_decay=1e-4)` with per-iteration PolyLR `(1 - iter/max_iter)^0.9`. `base_lr=0.01` is assumed standard for SGD+PolyLR since `base_lr` CLI default was in missing `main_vs_comp_cmunext.py`. |
| **ASM-020** | `[ASSUMPTION]` | Active | Evaluation Threshold & HD95 Policy | Binary predictions use probability threshold `0.5`. Both-empty masks yield `DSC=1.0, IoU=1.0, HD95=0.0`; one-empty mismatch yields `DSC=0.0, IoU=0.0, HD95=sqrt(H^2+W^2)` in pixel units (`spacing=(1.0, 1.0)`). |
