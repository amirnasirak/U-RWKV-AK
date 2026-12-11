#!/usr/bin/env python3
"""
Phase 5.1: End-to-End Synthetic Smoke Test
Exercises the complete pipeline on temporary synthetic BUSI-formatted data:
  - Dataset discovery, audit, and 70/30 deterministic split
  - Canonical U-RWKV construction (from_scratch)
  - Forward pass, BCEIOUDiceLoss, backward pass, SGD+PolyLR step
  - Validation (DSC, IoU)
  - Checkpoint save & resume for a second epoch without resetting optimizer/scheduler

NOTE: Synthetic-data results are strictly for software verification and NEVER
represent scientific benchmark performance.
"""

import sys
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _create_synthetic_busi(root: Path, n_per_class: int = 4) -> None:
    rng = np.random.default_rng(42)
    for cat in ("benign", "malignant"):
        for i in range(1, n_per_class + 1):
            img_arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
            msk_arr = np.zeros((64, 64), dtype=np.uint8)
            msk_arr[16:48, 16:48] = 255
            (root / cat).mkdir(parents=True, exist_ok=True)
            Image.fromarray(img_arr, mode="RGB").save(root / cat / f"{cat} ({i}).png")
            Image.fromarray(msk_arr, mode="L").save(root / cat / f"{cat} ({i})_mask.png")


def main():
    try:
        import torch  # noqa: F401
    except ImportError:
        print("[SKIP] PyTorch is not installed locally. Run `python scripts/smoke_e2e.py` on Colab/Kaggle.")
        return 0

    from engine.trainer import Trainer
    from utils.config import load_config

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        data_root = tmp_path / "BUSI"
        ckpt_dir = tmp_path / "checkpoints"
        _create_synthetic_busi(data_root, n_per_class=4)

        cfg = load_config(str(_REPO_ROOT / "configs" / "busi.yaml"))
        cfg["dataset"]["root_dir"] = str(data_root)
        cfg["training"]["epochs"] = 1
        cfg["training"]["batch_size"] = 2
        cfg["training"]["num_workers"] = 0
        cfg["training"]["checkpoint_dir"] = str(ckpt_dir)

        print("[1/2] Running Epoch 1 on synthetic BUSI...")
        trainer1 = Trainer(cfg=cfg)
        res1 = trainer1.fit()
        assert res1["epochs_completed"] == 1
        assert (ckpt_dir / "best_model.pth").is_file()
        assert (ckpt_dir / "last_model.pth").is_file()

        print("[2/2] Resuming from last_model.pth for Epoch 2...")
        cfg["training"]["epochs"] = 2
        trainer2 = Trainer(cfg=cfg, resume_path=str(ckpt_dir / "last_model.pth"))
        assert trainer2.start_epoch == 1
        res2 = trainer2.fit()
        assert res2["epochs_completed"] == 1

    print("[PASS] End-to-end synthetic smoke test completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
