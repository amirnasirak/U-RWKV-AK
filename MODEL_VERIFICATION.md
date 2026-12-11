# MODEL_VERIFICATION.md
## U-RWKV: Canonical Model Verification and Codebase Audit

> **Verification Status Summary**
> - **Canonical Model Identified:** `v_enc_256_fffse_dec_fusion_rwkv_with2x4` in `models/v_enc_256/model.py` (instantiates inner class `VEncSym`)
> - **Core Architectural Match:** High fidelity to the paper's DARM and SASE concepts.
> - **Key Execution Blockers:** Broken hardcoded CUDA kernel path, duplicate and overridden `q_shift` dispatch, double-sigmoid loss bug, and missing dataloaders in `src/`.

---

## 1. Canonical Model Identification

### 1.1 Model Entry Point
In the existing repository, `models/v_enc_256/model.py` contains numerous experimental variants and iterations. Careful tracing of training scripts (`scripts/train/refer_train.sh`, `train/main.py`) and paper specifications isolates the exact paper-matching model:

- **Factory Function:** `v_enc_256_fffse_dec_fusion_rwkv_with2x4` (located at `models/v_enc_256/model.py:4277`)
- **Instantiated Class:** `VEncSym` (defined inside `models/v_enc_256/model.py:4468` and returned at line 4536)
- **Primary Configuration:**
  - `input_channel`: 3
  - `num_classes`: 1 (binary segmentation)
  - `dims`: `[16, 32, 128, 160, 256]` (corresponds to the 2.97M param / 7.28 GFLOPs U-RWKV base model)
- **Input Tensor Shape:** `(Batch_Size, 3, 256, 256)`
- **Output Tensor Shape:** `(Batch_Size, 1, 256, 256)`

### 1.2 Model Dimensions Mapping

| Config Name | Channel Dimensions (`dims`) | Parameters | Target in Paper |
| :--- | :--- | :--- | :--- |
| **`v_enc_256_*`** | `[16, 32, 128, 160, 256]` | **~2.97M** | **U-RWKV (Base)** |
| `v_enc_384_*` | `[24, 48, 96, 192, 384]` | ~5.8M | Scaled Variant |
| `v_enc_512_*` | `[32, 64, 128, 256, 512]` | ~11.2M | Scaled Variant |
| `v_enc_768_*` | `[48, 96, 192, 384, 768]` | ~24.5M | Scaled Variant |
| *U-RWKV-s* | *Not uniquely defined in factory list* | **~0.46M** | **U-RWKV-s (Small)** (Ablation/Reduced) |

---

## 2. Textual Architecture Diagram

```
Input: Image (B, 3, 256, 256)
  │
  ▼
[Stem] Conv2d(3 -> 16, k=3, s=1, p=1) + BatchNorm2d + GELU
  │
  ├──► [E1: Shallow SASE] MultiSE(16 -> 16, shallow) ────── (B, 16, 256, 256) ──► Skip 1
  │      └─ MaxPool2d(2x2) ──► (B, 16, 128, 128)
  │
  ├──► [E2: Shallow SASE] MultiSE(16 -> 32, shallow) ────── (B, 32, 128, 128) ──► Skip 2
  │      └─ MaxPool2d(2x2) ──► (B, 32, 64, 64)
  │
  ├──► [E3: Shallow SASE] MultiSE(32 -> 128, shallow) ───── (B, 128, 64, 64) ───► Skip 3
  │      └─ MaxPool2d(2x2) ──► (B, 128, 32, 32)
  │
  ├──► [E4: Shallow SASE] MultiSE(128 -> 160, shallow) ──── (B, 160, 32, 32) ───► Skip 4
  │      └─ MaxPool2d(2x2) ──► (B, 160, 16, 16)
  │
  └──► [E5: Deep SASE] MultiSE(160 -> 256, deep=True) ──── (B, 256, 16, 16)
         │
         ▼
[Bottleneck: DARM] LoRABlock_f_plus_rev(n_embd=256, n_layer=8)
  │  ├─ QuadScan (4 directions via utils/scan_scan_inv.py)
  │  ├─ SpatialInteractionMix (Bi-WKV Attention via CUDA kernel)
  │  ├─ Inverse QuadScan + Pixel-wise Average
  │  ├─ Dual-RWKV (Sum of forward + transposed stream)
  │  └─ SpectralMixer (Channel Mixing cha(·))
  │  Output: (B, 256, 16, 16)
  │
  ├──► [D4: Decoder Stage 4]
  │      UpsampleConv(256 -> 160) [B, 160, 32, 32] + Concat(Skip 4) -> [B, 320, 32, 32]
  │      ChannelFusionConv(320 -> 160) -> (B, 160, 32, 32)
  │
  ├──► [D3: Decoder Stage 3]
  │      UpsampleConv(160 -> 128) [B, 128, 64, 64] + Concat(Skip 3) -> [B, 256, 64, 64]
  │      ChannelFusionConv(256 -> 128) -> (B, 128, 64, 64)
  │
  ├──► [D2: Decoder Stage 2]
  │      UpsampleConv(128 -> 32) [B, 32, 128, 128] + Concat(Skip 2) -> [B, 64, 128, 128]
  │      ChannelFusionConv(64 -> 32) -> (B, 32, 128, 128)
  │
  ├──► [D1: Decoder Stage 1]
  │      UpsampleConv(32 -> 16) [B, 16, 256, 256] + Concat(Skip 1) -> [B, 32, 256, 256]
  │      ChannelFusionConv(32 -> 16) -> (B, 16, 256, 256)
  │
  ▼
[Segmentation Head] Conv2d(16 -> 1, kernel_size=1)
  │
  ▼
Output Mask Logits: (B, 1, 256, 256)
```

---

## 3. Component-by-Component Verification Matrix

| Component | Paper Specification | Repository Implementation | Location | Verification Status | Notes / Discrepancies |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **SASE (Shallow)** | SERatio=4 inverted bottleneck with 3x3 DWConv + residual | `MultiSE` (with `if_deep_then_use=False`) | `models/v_enc_256/model.py:408` | **COMPLETE** | Fully matches. Uses DWConv + PW expansion (4x) + PW contraction. |
| **SASE (Deep)** | SERatio=1/4 channel split into 8 groups, cascaded DWConvs | `MultiSE` (with `if_deep_then_use=True`) | `models/v_enc_256/model.py:438` | **COMPLETE** | Matches. Reduces channels by 1/4, splits into groups, cascades convs, doubles channels. |
| **DARM QuadScan** | 4 scanning directions: L->R, R->L, T->B, B->T and their inverses | `SpaBlockScan` + `utils/scan_scan_inv.py` | `models/v_enc_256/model.py:4385` & `utils/scan_scan_inv.py` | **COMPLETE** | Implements the four scans: horizontal/vertical, forward/backward + inverse operations. |
| **Bi-WKV Spatial Mix** | Equation (1) with learnable time decay $w$, bonus $u$, key-value $k, v$ | `SpatialInteractionMix` + CUDA WKV op | `models/v_enc_256/model.py:270` | **COMPLETE / BLOCKED** | Math and autograd function are correct; JIT CUDA compilation path is broken. |
| **Dual-RWKV** | Summation of forward scan and transposed spatial feature maps | `LoRABlock_f_plus_rev` | `models/v_enc_256/model.py:4425` | **COMPLETE** | Evaluates forward pass on `x` and transposed `x`, then sums results. |
| **Channel Mixing** | RWKV channel-mix MLP $cha(\cdot)$ | `SpectralMixer` | `models/v_enc_256/model.py:214` | **COMPLETE** | Correct token-shift gating mechanism ($r, k, v$ linear projections). |
| **Decoder Fusion** | ChannelFusion block with grouped 3x3 conv + 1x1 expansion/contraction | `ChannelFusionConv` | `models/v_enc_256/model.py:4212` | **COMPLETE** | Conv groups=2 followed by expansion/contraction PWConvs. |
| **CUDA Kernel** | Fast parallel WKV recurrence operator | `wkv_cuda.cu`, `wkv_op.cpp` | `models/components/transformer_learning/cuda/` | **COMPLETE (FILES)** | Files exist and are complete, but import path in `model.py` points to nonexistent directory. |
| **Token Shift (`q_shift`)**| Time-shift / spatial-shift operator for 2D inputs | `q_shift` functions | `models/v_enc_256/model.py:29` and `model.py:69` | **INCORRECT** | Defined twice; the second definition overrides the first and comments out directional branching. |

---

## 4. Codebase Inventory and Role Analysis

### 4.1 Canonical Components (To Preserve)
- `models/v_enc_256/model.py`:
  - Contains `v_enc_256_fffse_dec_fusion_rwkv_with2x4` and `VEncSym`.
  - Core sub-modules: `MultiSE`, `UpsampleConv`, `ChannelFusionConv`, `LoRABlock_f_plus_rev`, `SpaBlockScan`, `SpatialInteractionMix`, `SpectralMixer`.
- `models/components/transformer_learning/cuda/`:
  - `wkv_cuda.cu`: GPU kernel implementing parallel WKV scan.
  - `wkv_op.cpp`: PyTorch C++ extension bindings.
- `utils/scan_scan_inv.py`:
  - Pure PyTorch tensor manipulations for horizontal/vertical bidirectional scans and their exact inverses.

### 4.2 Legacy and Unused Experimental Modules
- `models/cmunext/`:
  - Multiple experimental CNN-based baselines (`cmunext.py`, `cmu_net.py`). Useful as reference baselines, but **not** part of the canonical U-RWKV architecture.
- Redundant factory functions in `models/v_enc_256/model.py`:
  - Functions such as `v_enc_256_base`, `v_enc_256_no_rwkv`, `v_enc_256_single_scan`, `v_enc_384_*`, `v_enc_512_*` are research exploration scripts and ablations. They should remain untouched to preserve project history, but isolated from the clean reproduction pipeline.

---

## 5. Critical Technical Bugs in Existing Model Files

### Bug 1: Hardcoded and Broken CUDA Extension Path (P0 - Blocker)
In `models/v_enc_256/model.py:22-25`:
```python
# EXISTING (BROKEN):
WKV = load(
    name="wkv",
    sources=[
        os.path.join(os.getcwd(), 'Tan9', 'src', 'network', 'conv_based', 'transformer_learning', 'cuda', 'wkv_op.cpp'),
        os.path.join(os.getcwd(), 'Tan9', 'src', 'network', 'conv_based', 'transformer_learning', 'cuda', 'wkv_cuda.cu')
    ],
    verbose=True,
    extra_cuda_cflags=['-res-usage', '--maxrregcount', '60', '--use_fast_math', '-O3', '-Xptxas -O3', f'-DTmax={T_MAX}']
)
```
- **Issue:** Path includes a hardcoded parent directory `'Tan9'` and nested `'src/network/...'` which does not match the repository root.
- **Resolution:** Must be dynamically resolved relative to `__file__`, pointing to `models/components/transformer_learning/cuda/`.

### Bug 2: Duplicate and Defective `q_shift` Definition (P1 - Functional Bug)
In `models/v_enc_256/model.py`:
- Lines 29–48 define a `q_shift` function that shifts tokens along sequence dimensions.
- Lines 69–113 define a second `q_shift` function with the same name, overriding the first.
- In the second definition, the directional branching logic (`if mode == ...`) is commented out or degraded to a single directional shift, meaning spatial token shifting does not properly align with the 4-direction QuadScan.
- **Resolution:** Consolidate into a single, clean `q_shift` implementation supporting 2D spatial shifts across all scan directions.

### Bug 3: Sequence Length Constraint `T_MAX` (P2 - Verification Complete)
- `T_MAX = 4096` is compiled into the CUDA kernel (`-DTmax=4096`).
- In `VEncSym`, DARM operates on stage 5 features (`E5`), which have spatial dimensions $\frac{256}{16} \times \frac{256}{16} = 16 \times 16 = 256$ tokens.
- Since $256 \ll 4096$, the CUDA kernel will execute without memory allocation or sequence truncation errors.

---

## 6. Model Dependency Tree

```
v_enc_256_fffse_dec_fusion_rwkv_with2x4 (Factory)
  │
  └── VEncSym
        ├── Stem Conv (torch.nn)
        ├── MultiSE (models/v_enc_256/model.py)
        │     ├── DepthwiseConv2d
        │     └── Cascaded Conv (Deep mode)
        ├── LoRABlock_f_plus_rev (models/v_enc_256/model.py)
        │     └── LoRABlock
        │           ├── SpaBlockScan
        │           │     ├── utils.scan_scan_inv (4 scans & inverses)
        │           │     └── SpatialInteractionMix
        │           │           ├── q_shift (Spatial token shifting)
        │           │           └── WKV / RunWKV (CUDA C++ JIT Extension)
        │           └── SpectralMixer
        │                 └── q_shift
        ├── UpsampleConv (torch.nn.Upsample + Conv2d + BN + GELU)
        ├── ChannelFusionConv (Grouped Conv2d + PWConvs)
        └── Output Conv (Conv2d 1x1)
```

---

## 7. Audit Conclusion
The canonical model `v_enc_256_fffse_dec_fusion_rwkv_with2x4` (`VEncSym`) in `models/v_enc_256/model.py` is the authentic implementation of the U-RWKV architecture described in the research paper. The core mathematical formulation is faithful to the paper. However, execution is currently blocked by path resolution and utility function overrides. These defects will be resolved via the clean hybrid wrapper defined in `HYBRID_RECONSTRUCTION_PLAN.md`.
