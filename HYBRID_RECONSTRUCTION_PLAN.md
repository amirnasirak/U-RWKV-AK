# HYBRID_RECONSTRUCTION_PLAN.md
## U-RWKV: Hybrid Architecture Reconstruction & Execution Strategy

---

## 1. Executive Summary & Strategy Overview

The objective of the **Hybrid Reconstruction Strategy** is to achieve a faithful, 100% scientifically verifiable reproduction of the U-RWKV research paper (*"U-RWKV: Lightweight medical image segmentation with direction-adaptive RWKV"*, Ye et al., 2024) while:
1. **Preserving** the original model architecture, CUDA kernels, and 4-direction QuadScan mechanisms without simplification or degradation.
2. **Repairing** critical path resolution bugs, duplicate token shift implementations, and loss function defects.
3. **Rebuilding** the missing training and data infrastructure (`src/dataloader`, configuration managers, standard training loops) using clean, modular, and reproducible components.
4. **Enabling zero-friction execution** on free-tier GPU platforms (Google Colab Free T4 and Kaggle Notebooks P100/T4) with automatic CPU fallback when testing environments.

---

## 2. Component Categorization

### 2.1 What to PRESERVE (Untouched Core Research)
- **Canonical Model Architecture:**
  - `VEncSym` and `v_enc_256_fffse_dec_fusion_rwkv_with2x4` in `models/v_enc_256/model.py`.
  - `MultiSE` (Stage-Adaptive Squeeze-and-Excitation: shallow inverted bottleneck vs. deep split-cascade).
  - `LoRABlock_f_plus_rev` (Dual-RWKV summation mechanism).
  - `SpaBlockScan` (QuadScan 4-direction feature mapping).
  - `SpatialInteractionMix` (Bi-WKV spatial attention math).
  - `SpectralMixer` (Channel-mixing module).
  - `ChannelFusionConv` (Grouped decoder fusion block).
- **Custom CUDA Operators:**
  - `models/components/transformer_learning/cuda/wkv_cuda.cu` (raw CUDA parallel recurrence).
  - `models/components/transformer_learning/cuda/wkv_op.cpp` (torch C++ extension bindings).
- **Spatial Scanning Utilities:**
  - `utils/scan_scan_inv.py` (horizontal & vertical forward/backward scans and their exact mathematical inverses).
- **Core Utility Formulations:**
  - Evaluator metrics in `utils/metrics.py` (DSC, IoU, HD95).

### 2.2 What to REPAIR (Targeted Surgical Fixes)
1. **CUDA Path Resolution (`models/v_enc_256/model.py:22`):**
   - *Problem:* Hardcoded path `'Tan9/src/network/...'` causes `FileNotFoundError` upon `torch.utils.cpp_extension.load`.
   - *Fix:* Replace with dynamic `Path(__file__).resolve().parents[...]` pointing directly to `models/components/transformer_learning/cuda/`. Add a PyTorch fallback/simulation mode when compiling on pure CPU/Windows systems without MSVC.
2. **Duplicate & Overridden `q_shift` (`models/v_enc_256/model.py:29` and `69`):**
   - *Problem:* Second definition overrides the first and disables directional dispatch.
   - *Fix:* Consolidate into a single, clean spatial shift operator that correctly handles directional token shifts for 2D feature maps.
3. **Double Sigmoid in Losses (`utils/losses.py:99`):**
   - *Problem:* `IOUDiceLoss` and `BCEIOUDiceLoss` call `torch.sigmoid(input)` and then invoke `IOULoss` which calls `torch.sigmoid` again on the already-sigmoided probabilities.
   - *Fix:* Ensure raw logits are passed directly to numerical losses or standardize probability inputs across sub-loss terms.
4. **Argument Mismatch in Top-level Scripts:**
   - *Problem:* `main.py` expects `--depths` and `--kernels`, which `VEncSym` does not accept.
   - *Fix:* Harmonize argument parser to accept `--dims` (`[16, 32, 128, 160, 256]`) matching the canonical model.
5. **Shared LayerNorm / Scaling in `SpaBlockScan`:**
   - *Problem:* All four scan directions share the identical `self.ln1` and `self.gamma1` instances.
   - *Fix:* Verify stability and maintain exact parity with the original author's parameter definitions.

### 2.3 What to REBUILD (Missing Infrastructure)
The audit identified that the author's internal `src/` modules (`src/dataloader`, `src/network`, `src/utils`) were omitted from the git commit. The following must be reconstructed:
1. **`datasets/` & `src/dataloader/dataset.py`:**
   - Robust PyTorch dataset loaders for **BUSI** (Breast Ultrasound), **Kvasir-SEG**, **CVC-ClinicDB**, **ISIC 2017/2018**.
   - Strict 70/30 train/val deterministic splitting protocol.
2. **`datasets/augmentation.py`:**
   - CMUNeXt-aligned augmentations (Random Flip, Rotate, Resize to 256x256, Normalize).
3. **`engine/trainer.py` & `engine/evaluator.py`:**
   - Clean, decoupled training engine supporting mixed precision (`torch.cuda.amp`), checkpoint saving/resuming, and real-time metric tracking.
4. **`configs/*.yaml`:**
   - Configuration files for standard benchmarks (BUSI, Polyp, ISIC) defining epochs (280), learning rate, batch size, and loss weights.
5. **Standardized Entrypoints:**
   - `scripts/train.py`: Unified command-line training interface.
   - `scripts/evaluate.py`: Standalone evaluation & checkpoint scoring.
   - `scripts/test_environment.py`: Fast smoke test verifying CUDA compilation, shape integrity, and backward pass.

---

## 3. Target Project Directory Structure

```
U-RWKV/
├── PAPER/
│   └── U-RWKV_paper.pdf
├── PAPER_SPECIFICATION.md
├── MODEL_VERIFICATION.md
├── REPRODUCTION_AUDIT.md
├── HYBRID_RECONSTRUCTION_PLAN.md
│
├── configs/
│   ├── busi.yaml             # Config for BUSI dataset (280 epochs, dims=[16,32,128,160,256])
│   ├── kvasir.yaml           # Config for Kvasir-SEG polyp segmentation
│   └── isic.yaml             # Config for ISIC skin lesion segmentation
│
├── models/
│   ├── v_enc_256/
│   │   └── model.py          # Canonical model with repaired paths and q_shift
│   ├── components/
│   │   └── transformer_learning/
│   │       └── cuda/
│   │           ├── wkv_cuda.cu
│   │           └── wkv_op.cpp
│   └── canonical.py          # Clean import interface to instantiate U-RWKV
│
├── datasets/
│   ├── __init__.py
│   ├── busi.py               # BUSI loader & 70/30 split generator
│   ├── kvasir.py             # Kvasir & ClinicDB loaders
│   ├── isic.py               # ISIC 2017/2018 loaders
│   └── augmentation.py       # Data augmentation pipeline
│
├── engine/
│   ├── __init__.py
│   ├── trainer.py            # Complete training loop with AMP and validation
│   └── evaluator.py          # Metric computation (DSC, IoU, HD95)
│
├── utils/
│   ├── scan_scan_inv.py      # Original 4-direction scan operations
│   ├── losses.py             # Repaired loss functions (BCE + IoU + Dice)
│   ├── metrics.py            # Standard medical segmentation metrics
│   ├── checkpoint.py         # Save/load utilities and Vision-RWKV weight adapters
│   └── seed.py               # Deterministic seed configuration
│
├── scripts/
│   ├── test_environment.py   # Environment & CUDA verification script
│   ├── train.py              # CLI training entrypoint
│   └── evaluate.py           # CLI evaluation entrypoint
│
├── requirements.txt          # Minimal, pinned dependencies
└── README.md                 # Reproduction guide & documentation
```

---

## 4. Technical Risk Analysis & Mitigation

| Risk | Impact | Root Cause | Proposed Mitigation |
| :--- | :--- | :--- | :--- |
| **CUDA JIT Compilation Failure on Windows / Colab** | Critical | Missing MSVC on Windows; mismatching CUDA toolkit on Linux | Implement `scripts/test_environment.py` with automatic environment diagnostics. Provide a pure PyTorch CPU/CUDA fallback for local debugging without a C++ compiler. |
| **Vision-RWKV Pretrained Weights Absence** | High | Paper states RWKV is initialized with Vision-RWKV weights; repo has no weight downloader | Provide weight mapping utility to load official Vision-RWKV `.pth` checkpoints, alongside a documented option for training from scratch to evaluate the delta. |
| **Double-Sigmoid Loss Gradient Degradation** | High | Probability passed into sigmoid function twice | Refactor `utils/losses.py` to accept raw logits and compute stable `binary_cross_entropy_with_logits` and soft Dice/IoU. |
| **OOM on Free GPU Tier** | Medium | Batch size too large for 12GB/16GB VRAM | Base model is extremely compact (2.97M params, ~2.5GB VRAM at batch size 8). Provide gradient accumulation if larger batch sizes are desired. |
| **Discrepancy in Augmentation** | Medium | CMUNeXt exact hyperparams not in paper text | Adopt standard CMUNeXt albumentations pipeline (horizontal/vertical flip, affine, resize 256x256). |

---

## 5. Free GPU Feasibility & Execution Blueprint

### 5.1 Google Colab Free Tier (NVIDIA T4 15GB / 16GB)
- **Feasibility:** **HIGH**
- **VRAM Requirements:**
  - Model Parameters: 2.97M (~12 MB in fp32)
  - Optimizer States (AdamW): ~24 MB
  - Activations ($B=8$, $H=W=256$, with DARM): ~2.5 GB peak VRAM.
  - With PyTorch AMP (`torch.cuda.amp` fp16): < 2.0 GB VRAM.
- **Runtime Limits:**
  - 280 epochs on BUSI (~550 training images) at $B=8$: ~68 steps per epoch.
  - Estimated throughput: ~15 epochs / minute. Full 280-epoch training completes in **under 25–35 minutes**, easily within the 12-hour timeout.

### 5.2 Kaggle Notebooks Free Tier (NVIDIA P100 or T4 16GB)
- **Feasibility:** **VERY HIGH**
- **Advantages:** Kaggle provides 30 hours/week of GPU runtime with pre-installed PyTorch and CUDA toolkits, plus seamless one-click mounting of BUSI and Kvasir public datasets.
- **Execution Blueprint:**
  - Run `scripts/test_environment.py` in the initial cell.
  - Clone or mount dataset directly to `/kaggle/input/`.
  - Execute `python scripts/train.py --config configs/busi.yaml --device cuda`.

---

## 6. Pretrained Weights Strategy (Vision-RWKV)

`[PAPER]` Section 3.1 states: *"The RWKV model is initialized with weights from [9]"* (Vision-RWKV, Duan et al., 2024).

1. **Weight Origin:** Official repository `https://github.com/OpenGVLab/Vision-RWKV` (checkpoint: `VRWKV-T` or `VRWKV-S`).
2. **Weight Key Mapping:**
   - Vision-RWKV uses `blocks.{i}.att.*` and `blocks.{i}.ffn.*`.
   - U-RWKV maps these weights into `VEncSym.bx4rwkv` (`LoRABlock_f_plus_rev`).
3. **Reproduction Strategy:**
   - **Protocol A (Faithful):** Download pretrained `vrwkv_tiny` weights and remap tensors into the DARM bottleneck.
   - **Protocol B (From Scratch Baseline):** Train U-RWKV from scratch with He normal initialization to establish the lower bound and assess sensitivity to pretraining.

---

## 7. Prioritized Implementation Sequence

### Phase 1: Environment & Kernel Stability (P0)
- **Step 1.1:** Create `scripts/test_environment.py` to inspect CUDA compiler, PyTorch version, and GPU architecture.
- **Step 1.2:** Repair the dynamic CUDA path resolution in `models/v_enc_256/model.py`.
- **Step 1.3:** Create a clean model entry point `models/canonical.py` that cleanly imports `v_enc_256_fffse_dec_fusion_rwkv_with2x4`.
- **Step 1.4:** Verify forward and backward pass with dummy tensor `(2, 3, 256, 256)`.

### Phase 2: Loss Function & Utility Repairs (P1)
- **Step 2.1:** Refactor `utils/losses.py` to fix the double-sigmoid bug.
- **Step 2.2:** Consolidate `q_shift` in `models/v_enc_256/model.py` to guarantee correct directional token shifts.
- **Step 2.3:** Implement `utils/seed.py` for deterministic multi-GPU/single-GPU execution.

### Phase 3: Data Loaders & Augmentation (P1)
- **Step 3.1:** Implement `datasets/busi.py` with automatic 70/30 patient-level or image-level splits.
- **Step 3.2:** Implement `datasets/kvasir.py` and `datasets/isic.py`.
- **Step 3.3:** Build `datasets/augmentation.py` with standard resize (256x256), flip, and normalization.

### Phase 4: Training & Evaluation Engine (P2)
- **Step 4.1:** Build `engine/trainer.py` with AMP fp16, cosine LR scheduler, and periodic checkpointing.
- **Step 4.2:** Build `engine/evaluator.py` for validation DSC, IoU, and HD95 metrics.
- **Step 4.3:** Create `configs/busi.yaml` with the canonical hyperparameters.
- **Step 4.4:** Create `scripts/train.py` and `scripts/evaluate.py`.

### Phase 5: Verification & End-to-End Smoke Test (P2)
- **Step 5.1:** Run 1 epoch on synthetic/sample data to verify zero tensor-shape mismatches and gradient propagation.
- **Step 5.2:** Prepare Colab / Kaggle reproduction notebook template.

---

## 8. Remaining Uncertainties & Assumptions

1. **Pretrained Vision-RWKV Checkpoint Variant:** Whether `VRWKV-T` (Tiny) or a custom checkpoint was used for the 2.97M base model.
2. **Exact Train/Val Split Seed:** BUSI 70/30 split can vary by ~1-2% DSC depending on random seed; a 5-fold cross-validation or fixed-seed split is recommended.
3. **Exact Learning Rate Schedule:** Paper cites CMUNeXt; CMUNeXt employs Cosine Annealing with initial LR $1 \times 10^{-4}$ and minimum LR $1 \times 10^{-6}$.

---

## 9. Conclusion & Awaiting User Approval

All audit and planning phases are complete:
- `PAPER_SPECIFICATION.md` has extracted and documented all paper equations, results, and settings.
- `MODEL_VERIFICATION.md` has verified the canonical model, identified the 3 primary bugs, and mapped the tensor flow.
- `HYBRID_RECONSTRUCTION_PLAN.md` has laid out the exact surgical repair and rebuild process.

**Execution is halted per instructions. No source code has been altered or deleted. Awaiting user approval to proceed to Phase 1 implementation.**
