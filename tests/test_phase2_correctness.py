#!/usr/bin/env python3
"""
Phase 2: Model Correctness and Mathematical Verification Test Suite
Covers:
  1. q_shift unit tests (modes, shapes, boundary conditions, gradients)
  2. Loss function contract tests (no double-sigmoid, finite gradients, empty masks)
  3. QuadScan & Inverse QuadScan round-trip tests
  4. WKV reference forward/backward & CUDA parity (when CUDA is available)
  5. Architecture regression tests (Shallow/Deep SASE, DARM, Decoder, Full Model)
"""

import sys
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in the active environment.")
class TestQShift(unittest.TestCase):
    def setUp(self):
        from models.v_enc_256.model import q_shift
        self.q_shift = q_shift

    def test_shift_zero_is_identity(self):
        x = torch.randn(2, 16, 32)
        y = self.q_shift(x, shift_pixel=0)
        self.assertTrue(torch.allclose(x, y))

    def test_square_inferred_resolution_and_quarters(self):
        B, H, W, C = 1, 4, 4, 8
        x_2d = torch.arange(B * C * H * W, dtype=torch.float32).reshape(B, C, H, W)
        x_seq = x_2d.flatten(2).transpose(1, 2)  # (B, N, C)
        y_seq = self.q_shift(x_seq, shift_pixel=1, gamma=0.25)
        self.assertEqual(y_seq.shape, x_seq.shape)

        y_2d = y_seq.transpose(1, 2).reshape(B, C, H, W)
        # Quarter 0 (ch 0:2): shifted right (+W)
        self.assertTrue(torch.allclose(y_2d[:, 0:2, :, 1:], x_2d[:, 0:2, :, :-1]))
        self.assertTrue(torch.all(y_2d[:, 0:2, :, 0] == 0))
        # Quarter 1 (ch 2:4): shifted left (-W)
        self.assertTrue(torch.allclose(y_2d[:, 2:4, :, :-1], x_2d[:, 2:4, :, 1:]))
        self.assertTrue(torch.all(y_2d[:, 2:4, :, -1] == 0))
        # Quarter 2 (ch 4:6): shifted down (+H)
        self.assertTrue(torch.allclose(y_2d[:, 4:6, 1:, :], x_2d[:, 4:6, :-1, :]))
        self.assertTrue(torch.all(y_2d[:, 4:6, 0, :] == 0))
        # Quarter 3 (ch 6:8): shifted up (-H)
        self.assertTrue(torch.allclose(y_2d[:, 6:8, :-1, :], x_2d[:, 6:8, 1:, :]))
        self.assertTrue(torch.all(y_2d[:, 6:8, -1, :] == 0))

    def test_nonsquare_explicit_resolution(self):
        x = torch.randn(2, 12, 16, requires_grad=True)
        y = self.q_shift(x, shift_pixel=1, gamma=0.25, resolution=(3, 4))
        self.assertEqual(y.shape, (2, 12, 16))
        y.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_boundary_shift_exceeds_dim(self):
        x = torch.randn(1, 4, 8)
        y = self.q_shift(x, shift_pixel=5, gamma=0.25, resolution=(2, 2))
        self.assertEqual(y.shape, (1, 4, 8))
        self.assertTrue(torch.all(y == 0))


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in the active environment.")
class TestLosses(unittest.TestCase):
    def setUp(self):
        from utils.losses import (
            DiceLoss, BCEDiceLoss, IOULoss,
            BCEIOULoss, IOUDiceLoss, BCEIOUDiceLoss
        )
        self.losses = [
            DiceLoss(), BCEDiceLoss(), IOULoss(),
            BCEIOULoss(), IOUDiceLoss(), BCEIOUDiceLoss()
        ]

    def test_no_double_sigmoid_on_negative_logits(self):
        from utils.losses import IOULoss, IOUDiceLoss, BCEIOUDiceLoss
        # Strongly negative logits (~prob 4.5e-5) with all-zero target should yield near-zero IoU loss
        logits = torch.full((2, 1, 8, 8), -10.0, requires_grad=True)
        target = torch.zeros((2, 1, 8, 8))
        for loss_fn in [IOULoss(), IOUDiceLoss(), BCEIOUDiceLoss()]:
            val = loss_fn(logits, target)
            self.assertLess(val.item(), 0.05, f"{type(loss_fn).__name__} failed negative-logit contract: {val.item()}")

    def test_finite_gradients_and_empty_masks(self):
        for target_val in [0.0, 1.0]:
            for loss_fn in self.losses:
                logits = torch.randn(2, 1, 16, 16, requires_grad=True)
                target = torch.full((2, 1, 16, 16), target_val)
                loss = loss_fn(logits, target)
                self.assertTrue(torch.isfinite(loss), f"{type(loss_fn).__name__} returned non-finite loss")
                loss.backward()
                self.assertIsNotNone(logits.grad, f"{type(loss_fn).__name__} produced None grad")
                self.assertTrue(torch.isfinite(logits.grad).all(), f"{type(loss_fn).__name__} non-finite grad")


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in the active environment.")
class TestQuadScan(unittest.TestCase):
    def test_four_direction_round_trip(self):
        from models.v_enc_256.scan_scan_inv import (
            horizontal_forward_scan, horizontal_forward_scan_inv,
            horizontal_backward_scan, horizontal_backward_scan_inv,
            vertical_forward_scan, vertical_forward_scan_inv,
            vertical_backward_scan, vertical_backward_scan_inv,
        )
        x = torch.randn(2, 16, 8, 12)
        pairs = [
            (horizontal_forward_scan, horizontal_forward_scan_inv),
            (horizontal_backward_scan, horizontal_backward_scan_inv),
            (vertical_forward_scan, vertical_forward_scan_inv),
            (vertical_backward_scan, vertical_backward_scan_inv),
        ]
        for scan_fn, inv_fn in pairs:
            seq = scan_fn(x)
            self.assertEqual(seq.shape, (2, 8 * 12, 16))
            rec = inv_fn(seq, x.shape)
            self.assertEqual(rec.shape, x.shape)
            self.assertTrue(torch.allclose(x, rec))


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in the active environment.")
class TestWKVParity(unittest.TestCase):
    def test_reference_forward_backward(self):
        from models.v_enc_256.model import wkv_reference_forward
        B, T, C = 2, 32, 16
        w = torch.randn(C, requires_grad=True)
        u = torch.randn(C, requires_grad=True)
        k = torch.randn(B, T, C, requires_grad=True)
        v = torch.randn(B, T, C, requires_grad=True)
        y = wkv_reference_forward(B, T, C, w, u, k, v)
        self.assertEqual(y.shape, (B, T, C))
        self.assertTrue(torch.isfinite(y).all())
        y.sum().backward()
        for t in [w, u, k, v]:
            self.assertTrue(torch.isfinite(t.grad).all())

    def test_cuda_vs_reference_parity(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA device not available on this host.")
        from models.v_enc_256.model import wkv_reference_forward, WKV
        B, T, C = 2, 64, 32
        w = (torch.randn(C, device="cuda") / T).detach().requires_grad_(True)
        u = (torch.randn(C, device="cuda") / T).detach().requires_grad_(True)
        k = torch.randn(B, T, C, device="cuda", requires_grad=True)
        v = torch.randn(B, T, C, device="cuda", requires_grad=True)

        y_ref = wkv_reference_forward(B, T, C, w, u, k, v)
        y_cuda = WKV.apply(B, T, C, w, u, k, v)
        self.assertTrue(torch.allclose(y_ref, y_cuda, atol=1e-4, rtol=1e-3))


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in the active environment.")
class TestArchitectureRegression(unittest.TestCase):
    def test_canonical_model_forward_backward_and_params(self):
        from models.canonical import build_canonical_urwkv, count_parameters
        model = build_canonical_urwkv(
            in_channels=3,
            num_classes=1,
            dims=[16, 32, 128, 160, 256],
            img_size=256,
            init_mode="from_scratch",
        )
        total_params, _ = count_parameters(model)
        self.assertEqual(total_params, 3_004_450)

        x = torch.randn(2, 3, 256, 256, requires_grad=True)
        out = model(x)
        self.assertEqual(out.shape, (2, 1, 256, 256))
        self.assertTrue(torch.isfinite(out).all())
        out.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
