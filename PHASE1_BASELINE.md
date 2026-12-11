# PHASE1_BASELINE.md
## Phase 1 Baseline & Repository Reconnaissance Report

---

### 1. Executive Summary
This document establishes the verified baseline of the U-RWKV repository prior to applying any source code modifications. Every defect and requirement identified during previous audit stages was re-evaluated against the live repository files.

---

### 2. Canonical Model Identification & Dependencies

#### 2.1 Canonical Model Entry Point
- **File:** `models/v_enc_256/model.py`
- **Factory Function:** `v_enc_256_fffse_dec_fusion_rwkv_with2x4(dims=[16, 32, 128, 160, 256])` (Line 4277)
- **Instantiated Class:** `VEncSym` (defined inside factory at Line 4468, returned at Line 4536)
- **Target Paper Metric:** 2.97M parameters, 7.28 GFLOPs (matches Table 1 base model)
- **Input Spec:** Tensor `(B, 3, 256, 256)`
- **Output Spec:** Tensor `(B, 1, 256, 256)` (raw logits for binary segmentation)

#### 2.2 Core Component Mapping
```
models/v_enc_256/model.py
├── Stem Conv (Conv2d 3->16, k=3, s=1, p=1 + BN + GELU)
├── E1-E4: MultiSE (shallow=True) [Inverted bottleneck, SERatio=4]
├── E5: MultiSE (deep=True) [Channel split 8 groups + cascaded DWConv]
├── Bottleneck: LoRABlock_f_plus_rev (8 layers of DARM)
│     └── LoRABlock
│           ├── SpaBlockScan (QuadScan 4-direction scan + Bi-WKV)
│           │     ├── scan functions (horizontal/vertical forward/backward)
│           │     └── SpatialInteractionMix (Bi-WKV spatial attention)
│           │           └── RUN_CUDA (wkv autograd function)
│           └── SpectralMixer (Channel mix cha(·))
└── D1-D4: Decoder
      ├── UpsampleConv (Upsample 2x + Conv2d + BN + GELU)
      ├── Concat with skip connections
      └── ChannelFusionConv (Grouped Conv2d groups=2 + PWConvs)
```

---

### 3. Verification of Identified Defects in Current Checkout

| Problem Identified in Audit | Verification in Current Checkout | File & Line | Status |
| :--- | :--- | :--- | :--- |
| **Hardcoded CUDA Source Path** | `os.path.join(os.getcwd(), 'Tan9', 'src', 'network', 'conv_based', 'transformer_learning', 'cuda', ...)` | `models/v_enc_256/model.py:23-24` | **CONFIRMED DEFECT** |
| **Broken Relative Import of Scan Utils** | `from .scan_scan_inv import ...` fails because `scan_scan_inv.py` is missing in `models/v_enc_256/` | `models/v_enc_256/model.py:13-14` | **CONFIRMED DEFECT** |
| **Duplicate `q_shift` Definitions** | Definition 1 (L29-48) is overridden by Definition 2 (L69-113); Definition 2 has directional branching commented out | `models/v_enc_256/model.py:29-113` | **CONFIRMED DEFECT** |
| **Missing `src/` Modules** | Repository lacks `src/dataloader/`, `src/network/`, `src/utils/` (referenced by `train/eval.py`) | Root `src/` directory | **CONFIRMED DEFECT** |
| **Double-Sigmoid in Loss Functions** | `IOUDiceLoss` applies `sigmoid(input)` then calls `IOULoss` which applies `sigmoid` again | `utils/losses.py:99` | **CONFIRMED DEFECT** |
| **Root `main.py` Argument Mismatch** | `main.py` expects `--depths` and `--kernels`, which `VEncSym` rejects | `main.py:214` | **CONFIRMED DEFECT** |

---

### 4. CUDA Operator Analysis
- **Source Files:**
  - `models/components/transformer_learning/cuda/wkv_cuda.cu` (13,595 bytes)
  - `models/components/transformer_learning/cuda/wkv_op.cpp` (1,224 bytes)
- **Compilation Requirements:**
  - `T_MAX = 4096`
  - Extra CFLAGS: `['-res-usage', '--maxrregcount 60', '--use_fast_math', '-O3', '-Xptxas -O3', f'-DTmax={T_MAX}']`
  - Function signatures: `forward(B, T, C, w, u, k, v, y)` and `backward(B, T, C, w, u, k, v, gy, gw, gu, gk, gv)`
- **Compilation Trigger:** Currently compiles at module import time via `torch.utils.cpp_extension.load`. If CUDA/MSVC is absent or paths are invalid, the entire module fails to import.

---

### 5. Dependency Map

```
models/v_enc_256/model.py
   │
   ├── torch, torch.nn, torch.nn.functional
   ├── torchvision.models
   ├── timm.models.layers (DropPath)
   ├── einops (rearrange)
   │
   ├── [FAILED IMPORT] .scan_scan_inv (must resolve to utils/scan_scan_inv.py)
   │
   └── [FAILED LOAD] wkv_cuda via load()
         ├── models/components/transformer_learning/cuda/wkv_op.cpp
         └── models/components/transformer_learning/cuda/wkv_cuda.cu
```

---

### 6. Baseline Conclusion
The architectural core in `models/v_enc_256/model.py` is genuine and intact, but completely unimportable in its current state due to import and compilation path errors. 

Prompt 1.2 through Prompt 1.6 will resolve these issues systematically without altering the research architecture.
