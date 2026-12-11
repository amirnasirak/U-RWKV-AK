# FINAL_REPRODUCTION_REPORT.md
## U-RWKV: Hybrid Reconstruction & Scientific Reproduction Report

---

### 1. Executive Summary
This report documents the complete hybrid reconstruction of **U-RWKV** (*"U-RWKV: Lightweight medical image segmentation with direction-adaptive RWKV"*, Ye et al., MICCAI 2024).

**What Was Accomplished:**
- Preserved the authentic canonical architecture `v_enc_256_fffse_dec_fusion_rwkv_with2x4` (`VEncSym`), including `MultiSE` (shallow & deep SASE), `LoRABlock_f_plus_rev` (Dual-RWKV), `SpaBlockScan` (4-direction QuadScan), `SpatialInteractionMix` (Bi-WKV CUDA kernel), `SpectralMixer`, and `ChannelFusionConv`.
- Repaired critical implementation defects: dynamic relative CUDA source loading (`wkv_op.cpp`, `wkv_cuda.cu`), restored `scan_scan_inv.py`, consolidated duplicate `q_shift` definitions into the authentic 2D Vision-RWKV `q_shift`, fixed the double-sigmoid bug in `utils/losses.py`, and aligned `wkv_reference_forward` mathematically with `wkv_cuda.cu`.
- Reconstructed the missing data, training, checkpointing, evaluation, complexity-checking, and ablation infrastructure (`datasets/`, `engine/`, `configs/`, `scripts/`, `tests/`).

**Honest Runtime & Benchmark Status:**
- **Local Windows Host:** Python `3.14.7` without PyTorch, NVCC, MSVC, GPU, or downloaded datasets. All non-PyTorch unit tests (`8/8`: dataset audit, BUSI/Kvasir/ClinicDB/ISIC2017/ISIC2018 loaders, 70/30 deterministic splits, paired augmentations, all 5 YAML configs, DSC/IoU/HD95 metric math, RNG state restoration) and syntax checks (`py_compile`) **PASSED**. All `13` PyTorch/CUDA tests were **SKIPPED** locally due to missing PyTorch.
- **Real Dataset Benchmarks (Colab / Kaggle):** **NOT EXECUTED LOCALLY (BLOCKED)**. Full 280-epoch GPU training and CUDA kernel JIT compilation are prepared for execution on Google Colab (T4) or Kaggle (P100/T4).

---

### 2. Model Complexity Verification (Prompt 5.3)

| Metric | Paper Reported (Table 1) | Verified Analytical Count | Status / Notes |
| :--- | :--- | :--- | :--- |
| **Parameters** | `2.97M` | `3,004,450` total (`3.004M`) / `2,978,098` active (`2.978M`) | **EXPLAINED:** Shallow `MultiSE` defines unused `self.pwconv` (`26,352` params). Active parameters match `2.97M` when truncated/rounded. |
| **FLOPs (256×256)** | `7.28 GFLOPs` | *Unmeasured locally (requires `torch` + `thop`)* | Run `python scripts/verify_complexity.py` on Colab/Kaggle. Note: `thop` does not automatically count custom `WKV` autograd ops. |

---

### 3. Benchmark Comparison Table (Prompt 5.4)

| Dataset | Split Protocol | Paper U-RWKV DSC (`[PAPER]`) | Reproduced DSC (`[LOCAL/GPU]`) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **BUSI** | 70/30 | `82.34` | *Not run locally* | Ready (`configs/busi.yaml`) |
| **Kvasir-SEG** | 70/30 | `88.17` | *Not run locally* | Ready (`configs/kvasir.yaml`) |
| **CVC-ClinicDB** | 70/30 | `90.58` | *Not run locally* | Ready (`configs/clinicdb.yaml`) |
| **ISIC 2017** | 70/30 | `90.13` | *Not run locally* | Ready (`configs/isic2017.yaml`) |
| **ISIC 2018** | 70/30 | `87.26` | *Not run locally* | Ready (`configs/isic2018.yaml`) |
| **Synapse** | Standard Synapse | `80.64` (HD95 `26.61`) | *Not implemented* | Out of scope (2D pipeline) |

---

### 4. Ablation Configurations (Prompt 5.5)

Implemented in `models/ablations.py` (`build_ablation_urwkv`) to isolate each Table 3 component:
- `full`: Canonical `VEncSym` (Paper Avg IoU: `77.62`)
- `wo_darm`: Replaces `bx4rwkv` with `nn.Identity()` (Paper Avg IoU: `74.97`)
- `wo_sase`: Replaces `MultiSE` stages with standard `Conv2d+BN+GELU+MaxPool` (Paper Avg IoU: `75.29`)
- `wo_dual_rwkv`: Disables transposed-stream summation in `LoRABlock_f_plus_rev` (Paper Avg IoU: `76.68`)

---

### 5. Local Test Summary

**Command:** `python -m unittest discover -s tests -p "test_*.py" -v`
- **Total discovered:** `21` tests
- **Passed locally:** `8` tests (Phase 3 datasets/splitting/augmentation + Phase 4 configs/metrics/seeds)
- **Skipped locally:** `13` tests (`PyTorch is not installed in the active environment`)
- **Failed:** `0`

---

### 6. Remaining Uncertainties, Limitations & Deviations

1. **Pretrained Vision-RWKV Weights (`[PAPER]` Section 3.1):** Public Vision-RWKV checkpoints (`192`, `384`, `768`) are shape-incompatible with the canonical `dim=256` bottleneck (`ASM-014`). Unless an author-released 256-dim checkpoint is supplied via `--init-mode pretrained --pretrained-path ...`, Colab/Kaggle runs must use `--init-mode from_scratch`, which may differ from the paper's pretrained scores.
2. **Undocumented `base_lr` & Augmentation Hyperparameters:** `train/main.py` confirmed `SGD(momentum=0.9, weight_decay=1e-4)` + PolyLR `(1 - iter/max_iter)^0.9`, while `base_lr: 0.01` (`ASM-019`) and CMUNeXt-style augmentation probabilities (`ASM-007`) remain documented assumptions.
3. **Dataset Splits (`ASM-018`):** Public BUSI, Kvasir-SEG, CVC-ClinicDB, and ISIC 2017/2018 releases do not ship patient IDs in filenames; 70/30 splits default to `split_level: "image"` unless a `patient_metadata_csv` is supplied.
4. **No Local GPU Execution:** CUDA JIT compilation (`wkv_cuda.cu`), CUDA-vs-reference parity (`test_cuda_vs_reference_parity`), `scripts/smoke_e2e.py`, and 280-epoch benchmark training must be executed on Google Colab or Kaggle using the commands in `README.md`.
