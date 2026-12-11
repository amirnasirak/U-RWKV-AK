#!/usr/bin/env python3
"""
Phase 5 Reproducibility & Ablation Test Suite
"""

import sys
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in the active environment.")
class TestPhase5AblationsAndE2E(unittest.TestCase):
    def test_ablation_variants_forward_pass(self):
        from models.ablations import build_ablation_urwkv
        x = torch.randn(1, 3, 256, 256)
        for variant in ("full", "wo_darm", "wo_sase", "wo_dual_rwkv"):
            model = build_ablation_urwkv(ablation=variant)
            model.eval()
            with torch.no_grad():
                y = model(x)
            self.assertEqual(y.shape, (1, 1, 256, 256))
            self.assertTrue(torch.isfinite(y).all())

    def test_e2e_synthetic_smoke(self):
        from scripts.smoke_e2e import main as smoke_main
        self.assertEqual(smoke_main(), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
