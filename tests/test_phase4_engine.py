#!/usr/bin/env python3
"""
Phase 4: Training & Evaluation Infrastructure Test Suite
Tests:
  1. All 5 YAML config files (BUSI, Kvasir, ClinicDB, ISIC2017, ISIC2018)
  2. Evaluation metrics (DSC, IoU, HD95) including empty-mask edge cases (runs locally)
  3. Deterministic seed utilities (runs locally)
  4. Trainer 1-epoch + checkpoint save/resume smoke test (runs when PyTorch is installed)
"""

import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engine.evaluator import compute_binary_metrics_np, compute_hd95_np
from utils.config import load_config
from utils.seed import get_rng_states, set_rng_states, set_seed

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class TestPhase4ConfigsAndMetrics(unittest.TestCase):
    def test_all_five_yaml_configs_load_cleanly(self):
        expected = {
            "busi": ("configs/busi.yaml", 4),
            "kvasir": ("configs/kvasir.yaml", 4),
            "clinicdb": ("configs/clinicdb.yaml", 4),
            "isic2017": ("configs/isic2017.yaml", 16),
            "isic2018": ("configs/isic2018.yaml", 16),
        }
        for ds_name, (rel_path, exp_bs) in expected.items():
            cfg = load_config(str(_REPO_ROOT / rel_path))
            self.assertEqual(cfg["dataset"]["name"], ds_name)
            self.assertEqual(cfg["dataset"]["val_ratio"], 0.30)
            self.assertEqual(cfg["model"]["dims"], [16, 32, 128, 160, 256])
            self.assertEqual(cfg["model"]["num_classes"], 1)
            self.assertEqual(cfg["training"]["epochs"], 280)
            self.assertEqual(cfg["training"]["batch_size"], exp_bs)
            self.assertEqual(cfg["training"]["optimizer"], "sgd")
            self.assertEqual(cfg["training"]["scheduler"], "poly")

    def test_evaluator_metrics_and_empty_mask_policies(self):
        # Exact match
        gt = np.zeros((32, 32), dtype=np.float32)
        gt[8:24, 8:24] = 1.0
        pred_exact = np.where(gt > 0.5, 0.9, 0.1).astype(np.float32)
        m = compute_binary_metrics_np(pred_exact, gt, threshold=0.5, compute_hd95=True)
        self.assertAlmostEqual(m["dsc"], 1.0, places=6)
        self.assertAlmostEqual(m["iou"], 1.0, places=6)
        self.assertAlmostEqual(m["hd95"], 0.0, places=6)

        # Shifted by 3 pixels in X -> HD95 = 3.0 px
        pred_shift = np.zeros((32, 32), dtype=np.float32)
        pred_shift[8:24, 11:27] = 0.9
        hd = compute_hd95_np(pred_shift > 0.5, gt > 0.5)
        self.assertAlmostEqual(hd, 3.0, places=5)

        # Both empty -> DSC=1, IoU=1, HD95=0
        empty = np.zeros((32, 32), dtype=np.float32)
        m_both_empty = compute_binary_metrics_np(empty, empty, threshold=0.5, compute_hd95=True)
        self.assertEqual(m_both_empty["dsc"], 1.0)
        self.assertEqual(m_both_empty["iou"], 1.0)
        self.assertEqual(m_both_empty["hd95"], 0.0)

        # One empty -> DSC=0, IoU=0, HD95=diagonal
        m_one_empty = compute_binary_metrics_np(empty, gt, threshold=0.5, compute_hd95=True)
        self.assertEqual(m_one_empty["dsc"], 0.0)
        self.assertEqual(m_one_empty["iou"], 0.0)
        self.assertAlmostEqual(m_one_empty["hd95"], float(np.hypot(32, 32)), places=5)

    def test_seed_and_rng_state_restoration(self):
        set_seed(1234)
        a1 = np.random.rand(4)
        state = get_rng_states()
        a2 = np.random.rand(4)
        set_rng_states(state)
        a3 = np.random.rand(4)
        self.assertTrue(np.allclose(a2, a3))
        self.assertFalse(np.allclose(a1, a2))


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in the active environment.")
class TestPhase4TrainerSmoke(unittest.TestCase):
    def test_trainer_fit_and_resume(self):
        from torch.utils.data import DataLoader, Dataset
        from engine.trainer import Trainer

        class SyntheticSegDataset(Dataset):
            def __init__(self, n=4):
                self.n = n
            def __len__(self):
                return self.n
            def __getitem__(self, idx):
                img = torch.randn(3, 256, 256)
                msk = (torch.rand(1, 256, 256) > 0.5).float()
                return {"image": img, "mask": msk, "image_path": f"syn_{idx}.png"}

        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_config(str(_REPO_ROOT / "configs" / "busi.yaml"))
            cfg["training"]["epochs"] = 1
            cfg["training"]["batch_size"] = 2
            cfg["training"]["checkpoint_dir"] = tmp
            cfg["training"]["amp"] = False

            tr_loader = DataLoader(SyntheticSegDataset(4), batch_size=2)
            va_loader = DataLoader(SyntheticSegDataset(2), batch_size=2)

            trainer = Trainer(cfg=cfg, device="cpu", train_loader=tr_loader, val_loader=va_loader)
            res = trainer.fit()
            self.assertEqual(res["epochs_completed"], 1)
            self.assertTrue((Path(tmp) / "best_model.pth").is_file())
            self.assertTrue((Path(tmp) / "last_model.pth").is_file())

            # Resume for epoch 2
            cfg["training"]["epochs"] = 2
            trainer2 = Trainer(
                cfg=cfg,
                device="cpu",
                resume_path=str(Path(tmp) / "last_model.pth"),
                train_loader=tr_loader,
                val_loader=va_loader,
            )
            self.assertEqual(trainer2.start_epoch, 1)
            res2 = trainer2.fit()
            self.assertEqual(res2["epochs_completed"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
