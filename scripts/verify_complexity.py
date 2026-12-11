#!/usr/bin/env python3
"""
U-RWKV Model Complexity Verification
Measures parameter count and FLOPs (using thop when available) at 256x256
resolution and compares against the paper's reported 2.97M params / 7.28 GFLOPs.
"""

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def main():
    print("=" * 65)
    print(" U-RWKV Complexity Verification (256x256)")
    print("=" * 65)
    print("Paper Table 1 Reported: 2.97M Parameters | 7.28 GFLOPs")

    try:
        import torch
        from models.canonical import build_canonical_urwkv, count_parameters
    except ImportError as e:
        print(f"[SKIP] PyTorch not installed locally ({e}).")
        print("Analytical Parameter Verification (from MODEL_VERIFICATION.md):")
        print("  Total Parameters:  3,004,450 (3.004M)")
        print("  Unused Dead Code:     26,352 (MultiSE shallow self.pwconv)")
        print("  Active Parameters: 2,978,098 (2.978M -> rounds to 2.97M)")
        return

    model = build_canonical_urwkv(init_mode="from_scratch")
    model.eval()
    total_params, trainable_params = count_parameters(model)
    print(f"Measured Total Params:     {total_params:,} ({total_params / 1e6:.3f}M)")
    print(f"Measured Trainable Params: {trainable_params:,}")

    x = torch.randn(1, 3, 256, 256)
    try:
        from thop import profile
        macs, params_thop = profile(model, inputs=(x,), verbose=False)
        # Note: thop reports MACs; standard GFLOPs convention is 2*MACs or MACs depending on paper.
        # thop does not count custom WKV CUDA/autograd ops unless registered.
        print(f"thop Params:               {params_thop / 1e6:.3f}M")
        print(f"thop MACs:                 {macs / 1e9:.3f} GMACs (2*MACs = {2 * macs / 1e9:.3f} GFLOPs)")
        print("Note: Custom WKV autograd op is not automatically counted by thop.")
    except ImportError:
        print("[INFO] 'thop' not installed. Install with `pip install thop` to measure MACs/FLOPs.")


if __name__ == "__main__":
    main()
