# U-RWKV: Lightweight Medical Image Segmentation with Direction-Adaptive RWKV

Faithful hybrid reconstruction of **U-RWKV** (*Ye et al., MICCAI 2024*) preserving the canonical `VEncSym` (`v_enc_256_fffse_dec_fusion_rwkv_with2x4`) architecture, DARM (QuadScan + Dual-RWKV + Bi-WKV CUDA kernel), and SASE (shallow/deep stage-adaptive modules).

---

## 1. Repository Structure

- `models/v_enc_256/model.py` — Canonical `VEncSym` model with dynamic CUDA kernel loading and CPU reference fallback
- `models/canonical.py` — Public model builder (`build_canonical_urwkv`) and Vision-RWKV weight adapter
- `models/ablations.py` — Paper Table 3 ablation builders (`full`, `wo_darm`, `wo_sase`, `wo_dual_rwkv`)
- `models/components/transformer_learning/cuda/` — Original `wkv_cuda.cu` and `wkv_op.cpp`
- `datasets/` — Audit, 70/30 deterministic splitting, paired augmentations, and loaders for BUSI, Kvasir-SEG, CVC-ClinicDB, ISIC 2017, ISIC 2018
- `engine/` — `Trainer` (AMP, grad accumulation, SGD+PolyLR / AdamW+Cosine) and `Evaluator` (DSC, IoU, HD95)
- `configs/` — Dataset & model YAML configurations (`busi.yaml`, `kvasir.yaml`, `clinicdb.yaml`, `isic2017.yaml`, `isic2018.yaml`)
- `scripts/` — CLI entrypoints (`test_environment.py`, `validate_dataset.py`, `smoke_e2e.py`, `verify_complexity.py`, `train.py`, `evaluate.py`)
- `tests/` — Unit, mathematical parity, dataset integrity, and regression test suites

---

## 2. Installation

### Local / Linux GPU
```bash
pip install -r requirements.txt
python scripts/test_environment.py
```

### Google Colab (Free T4 GPU)
```python
!git clone <your-repo-url> U-RWKV && cd U-RWKV
!pip install -q einops timm thop pyyaml
!python scripts/test_environment.py
!python scripts/smoke_e2e.py
```

### Kaggle Notebooks (Free P100 / T4 GPU)
```python
!cd /kaggle/working && git clone <your-repo-url> U-RWKV
%cd /kaggle/working/U-RWKV
!pip install -q einops timm thop pyyaml
!python scripts/test_environment.py
!python scripts/smoke_e2e.py
```

---

## 3. Dataset Preparation

Download and place datasets under `data/` (or pass `--data-root /kaggle/input/...`):

- **BUSI:** `data/BUSI/{benign,malignant,normal}/` (normal scans excluded by default)
- **Kvasir-SEG:** `data/Kvasir-SEG/{images,masks}/`
- **CVC-ClinicDB:** `data/CVC-ClinicDB/{Original,Ground Truth}/`
- **ISIC 2017:** `data/ISIC2017/ISIC-2017_Training_Data/` & `ISIC-2017_Training_Part1_GroundTruth/`
- **ISIC 2018:** `data/ISIC2018/ISIC2018_Task1-2_Training_Input/` & `ISIC2018_Task1_Training_GroundTruth/`

Validate dataset integrity and generate a deterministic 70/30 split manifest:
```bash
python scripts/validate_dataset.py --dataset busi --root data/BUSI --manifest-out checkpoints/busi/split_manifest.json
```

---

## 4. Pretrained Weights vs. From-Scratch

The paper (Section 3.1) states RWKV is initialized from Vision-RWKV (*Duan et al., arXiv:2403.02308*). Public Vision-RWKV releases provide `embed_dims` `{192, 384, 768}`, which are shape-incompatible with the canonical `dim=256` bottleneck. `models/canonical.py` keeps both modes strictly separated:
- **Mode B (From-Scratch, default):** `--init-mode from_scratch`
- **Mode A (Official Pretrained):** `--init-mode pretrained --pretrained-path <path_to_256dim_ckpt.pth>`

---

## 5. Training, Evaluation & Verification Commands

```bash
# Train on BUSI (280 epochs, 70/30 split, SGD + PolyLR)
python scripts/train.py --config configs/busi.yaml --data-root data/BUSI

# Resume training from checkpoint
python scripts/train.py --config configs/busi.yaml --resume checkpoints/busi/last_model.pth

# Evaluate trained checkpoint (DSC, IoU, HD95)
python scripts/evaluate.py --checkpoint checkpoints/busi/best_model.pth --config configs/busi.yaml --output-json eval_busi.json

# Verify parameter count and FLOPs
python scripts/verify_complexity.py

# Run all test suites
python -m unittest discover -s tests -p "test_*.py" -v
```
