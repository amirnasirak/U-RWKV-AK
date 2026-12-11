#!/usr/bin/env python3
"""
U-RWKV Training CLI
Examples:
  python scripts/train.py --config configs/busi.yaml
  python scripts/train.py --config configs/busi.yaml --init-mode pretrained --pretrained-path weights/vrwkv.pth
  python scripts/train.py --config configs/busi.yaml --resume checkpoints/busi/last_model.pth
"""

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engine.trainer import Trainer
from utils.config import load_config


def main():
    parser = argparse.ArgumentParser(description="Train canonical U-RWKV model.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--init-mode", type=str, default=None, choices=["from_scratch", "pretrained"])
    parser.add_argument("--pretrained-path", type=str, default=None, help="Official Vision-RWKV checkpoint path")
    parser.add_argument("--resume", type=str, default=None, help="Experiment checkpoint path to resume training")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu (auto-detected if omitted)")
    parser.add_argument("--epochs", type=int, default=None, help="Override configured epoch count")
    parser.add_argument("--batch-size", type=int, default=None, help="Override configured batch size")
    parser.add_argument("--data-root", type=str, default=None, help="Override dataset root_dir")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.init_mode is not None:
        cfg["model"]["init_mode"] = args.init_mode
    if args.pretrained_path is not None:
        cfg["model"]["pretrained_path"] = args.pretrained_path
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size
    if args.data_root is not None:
        cfg["dataset"]["root_dir"] = args.data_root

    trainer = Trainer(cfg=cfg, device=args.device, resume_path=args.resume)
    result = trainer.fit()
    print(f"Training finished. Best Val DSC: {result['best_dsc']:.4f}")


if __name__ == "__main__":
    main()
