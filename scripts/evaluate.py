#!/usr/bin/env python3
"""
U-RWKV Evaluation CLI
Evaluates a trained U-RWKV checkpoint on the validation split and reports
dataset-level and per-image DSC, IoU, and HD95.

Example:
  python scripts/evaluate.py --checkpoint checkpoints/busi/best_model.pth --config configs/busi.yaml
"""

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engine.evaluator import Evaluator
from engine.trainer import build_dataloaders, build_loss_fn
from models.canonical import build_canonical_urwkv
from utils.checkpoint import load_checkpoint
from utils.config import load_config


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained U-RWKV checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained checkpoint (.pth)")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu")
    parser.add_argument("--threshold", type=float, default=0.5, help="Binary segmentation threshold")
    parser.add_argument("--no-hd95", action="store_true", help="Disable HD95 computation")
    parser.add_argument("--output-json", type=str, default=None, help="Optional path to save evaluation JSON")
    args = parser.parse_args()

    import torch

    cfg = load_config(args.config)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    _, val_loader, split_id = build_dataloaders(cfg)
    m_cfg = cfg["model"]
    model = build_canonical_urwkv(
        in_channels=int(m_cfg.get("in_channels", 3)),
        num_classes=int(m_cfg.get("num_classes", 1)),
        dims=list(m_cfg.get("dims", [16, 32, 128, 160, 256])),
        img_size=int(m_cfg.get("img_size", 256)),
        init_mode="from_scratch",
    ).to(device)

    ckpt_meta = load_checkpoint(args.checkpoint, model=model, map_location=device, restore_rng=False)
    criterion = build_loss_fn(str(cfg["training"].get("loss_type", "bce_iou_dice"))).to(device)

    evaluator = Evaluator(threshold=args.threshold, compute_hd95=not args.no_hd95)
    results = evaluator.evaluate(model, val_loader, device=device, criterion=criterion)
    results["split_identifier"] = split_id
    results["checkpoint_epoch"] = ckpt_meta["epoch"]

    print(
        f"Evaluation Complete (Epoch {ckpt_meta['epoch']}, N={results['num_samples']}): "
        f"DSC={results['dsc']:.4f}±{results['dsc_std']:.4f}, "
        f"IoU={results['iou']:.4f}±{results['iou_std']:.4f}"
        + (f", HD95={results['hd95']:.2f}px" if "hd95" in results else "")
    )

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Saved evaluation report to {out_path}")


if __name__ == "__main__":
    main()
