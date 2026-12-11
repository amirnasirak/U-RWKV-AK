"""
U-RWKV Training Engine
Supports canonical model construction, dataset/DataLoader setup, SGD+PolyLR
(verified from train/main.py) and AdamW+Cosine, mixed precision (AMP),
gradient accumulation, checkpoint saving/resuming, and validation evaluation.
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from datasets import (
    BUSIDataset,
    ClinicDBDataset,
    ISICDataset,
    KvasirSEGDataset,
    PairedSegmentationTransform,
    deterministic_split,
    discover_busi_samples,
    discover_clinicdb_samples,
    discover_isic_samples,
    discover_kvasir_samples,
    load_manifest,
    save_manifest,
)
from engine.evaluator import Evaluator
from utils.checkpoint import load_checkpoint, save_checkpoint
from utils.seed import set_seed


def build_loss_fn(loss_type: str):
    from utils.losses import (
        BCEDiceLoss,
        BCEIOUDiceLoss,
        BCEIOULoss,
        DiceLoss,
        IOUDiceLoss,
        IOULoss,
    )
    mapping = {
        "dice": DiceLoss,
        "iou": IOULoss,
        "bce_dice": BCEDiceLoss,
        "bce_iou": BCEIOULoss,
        "iou_dice": IOUDiceLoss,
        "bce_iou_dice": BCEIOUDiceLoss,
    }
    key = loss_type.lower()
    if key not in mapping:
        raise ValueError(f"Unsupported loss_type '{loss_type}'. Choose from {list(mapping.keys())}.")
    return mapping[key]()


def build_optimizer(model, cfg_train: Dict[str, Any]):
    import torch.optim as optim

    opt_name = str(cfg_train.get("optimizer", "sgd")).lower()
    lr = float(cfg_train.get("lr", 0.01))
    weight_decay = float(cfg_train.get("weight_decay", 1e-4))
    if opt_name == "sgd":
        momentum = float(cfg_train.get("momentum", 0.9))
        return optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    elif opt_name == "adamw":
        return optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer '{opt_name}'. Choose 'sgd' or 'adamw'.")


def build_scheduler(optimizer, cfg_train: Dict[str, Any], steps_per_epoch: int):
    import torch.optim as optim

    sched_name = str(cfg_train.get("scheduler", "poly")).lower()
    epochs = int(cfg_train.get("epochs", 280))
    if sched_name == "poly":
        max_iters = max(1, epochs * steps_per_epoch)
        scheduler = optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda step: max(0.0, (1.0 - min(step, max_iters) / max_iters)) ** 0.9,
        )
        return scheduler, "step"
    elif sched_name == "cosine":
        min_lr = float(cfg_train.get("min_lr", 1e-6))
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=min_lr)
        return scheduler, "epoch"
    elif sched_name == "none":
        return None, "none"
    else:
        raise ValueError(f"Unsupported scheduler '{sched_name}'. Choose 'poly', 'cosine', or 'none'.")


def build_dataloaders(cfg: Dict[str, Any]) -> Tuple[Any, Any, str]:
    from torch.utils.data import DataLoader

    ds_cfg = cfg["dataset"]
    aug_cfg = cfg.get("augmentation", {})
    tr_cfg = cfg["training"]

    name = str(ds_cfg["name"]).lower()
    img_size = int(ds_cfg.get("img_size", 256))
    seed = int(tr_cfg.get("seed", 42))
    val_ratio = float(ds_cfg.get("val_ratio", 0.30))
    manifest_path = ds_cfg.get("manifest_path")

    ds_cls_map = {
        "busi": BUSIDataset,
        "kvasir": KvasirSEGDataset,
        "clinicdb": ClinicDBDataset,
        "isic2017": ISICDataset,
        "isic2018": ISICDataset,
    }
    if name not in ds_cls_map:
        raise ValueError(f"Unsupported dataset '{name}'. Choose from {list(ds_cls_map.keys())}.")
    ds_cls = ds_cls_map[name]

    if manifest_path:
        manifest = load_manifest(manifest_path)
        split_id = str(manifest_path)
    else:
        root_dir = ds_cfg["root_dir"]
        if name == "busi":
            samples = discover_busi_samples(
                root_dir,
                include_normal=bool(ds_cfg.get("include_normal", False)),
                patient_metadata_csv=ds_cfg.get("patient_metadata_csv"),
            )
        elif name == "kvasir":
            samples = discover_kvasir_samples(root_dir)
        elif name == "clinicdb":
            samples = discover_clinicdb_samples(root_dir)
        else:
            samples = discover_isic_samples(root_dir, version=name)

        manifest = deterministic_split(samples, val_ratio=val_ratio, seed=seed, dataset_name=name)
        ckpt_dir = Path(tr_cfg.get("checkpoint_dir", f"checkpoints/{name}"))
        saved_manifest = save_manifest(manifest, str(ckpt_dir / "split_manifest.json"))
        split_id = f"{name}:{manifest['split_level']}:seed{seed}:{saved_manifest.name}"

    mean = tuple(aug_cfg.get("mean", [0.485, 0.456, 0.406]))
    std = tuple(aug_cfg.get("std", [0.229, 0.224, 0.225]))

    train_tf = PairedSegmentationTransform(
        img_size=img_size,
        is_train=True,
        hflip_prob=float(aug_cfg.get("hflip_prob", 0.5)),
        vflip_prob=float(aug_cfg.get("vflip_prob", 0.5)),
        rotate_prob=float(aug_cfg.get("rotate_prob", 0.5)),
        rotate_degrees=float(aug_cfg.get("rotate_degrees", 90.0)),
        mean=mean,
        std=std,
        seed=seed,
        return_tensors=True,
    )
    val_tf = PairedSegmentationTransform(
        img_size=img_size,
        is_train=False,
        mean=mean,
        std=std,
        return_tensors=True,
    )

    train_ds = ds_cls(manifest["train"], transform=train_tf)
    val_ds = ds_cls(manifest["val"], transform=val_tf)

    batch_size = int(tr_cfg.get("batch_size", 4))
    num_workers = int(tr_cfg.get("num_workers", 2))
    pin_mem = num_workers > 0

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=False,
    )
    return train_loader, val_loader, split_id


class Trainer:
    def __init__(
        self,
        cfg: Dict[str, Any],
        device: Optional[str] = None,
        resume_path: Optional[str] = None,
        train_loader=None,
        val_loader=None,
        split_identifier: str = "custom",
    ):
        import torch
        from models.canonical import build_canonical_urwkv

        self.cfg = cfg
        self.tr_cfg = cfg["training"]
        self.m_cfg = cfg["model"]

        set_seed(int(self.tr_cfg.get("seed", 42)))

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.use_amp = bool(self.tr_cfg.get("amp", True)) and self.device.startswith("cuda") and torch.cuda.is_available()
        self.grad_accum_steps = max(1, int(self.tr_cfg.get("grad_accum_steps", 1)))
        self.epochs = int(self.tr_cfg.get("epochs", 280))
        self.checkpoint_dir = Path(self.tr_cfg.get("checkpoint_dir", "checkpoints/default"))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.save_interval = int(self.tr_cfg.get("save_interval", 20))
        self.init_mode = str(self.m_cfg.get("init_mode", "from_scratch"))

        # DataLoaders
        if train_loader is not None and val_loader is not None:
            self.train_loader = train_loader
            self.val_loader = val_loader
            self.split_identifier = split_identifier
        else:
            self.train_loader, self.val_loader, self.split_identifier = build_dataloaders(cfg)

        # Canonical model
        self.model = build_canonical_urwkv(
            in_channels=int(self.m_cfg.get("in_channels", 3)),
            num_classes=int(self.m_cfg.get("num_classes", 1)),
            dims=list(self.m_cfg.get("dims", [16, 32, 128, 160, 256])),
            img_size=int(self.m_cfg.get("img_size", 256)),
            init_mode=self.init_mode,
            pretrained_path=self.m_cfg.get("pretrained_path"),
        ).to(self.device)

        self.criterion = build_loss_fn(str(self.tr_cfg.get("loss_type", "bce_iou_dice"))).to(self.device)
        self.optimizer = build_optimizer(self.model, self.tr_cfg)
        self.scheduler, self.sched_step_mode = build_scheduler(
            self.optimizer,
            self.tr_cfg,
            steps_per_epoch=max(1, len(self.train_loader) // self.grad_accum_steps),
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp) if hasattr(torch, "amp") else None
        self.evaluator = Evaluator(
            threshold=float(self.tr_cfg.get("eval_threshold", 0.5)),
            compute_hd95=False,
        )

        self.start_epoch = 0
        self.best_dsc = 0.0
        self.history = []

        if resume_path is not None:
            ckpt_info = load_checkpoint(
                resume_path,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                scaler=self.scaler,
                map_location=self.device,
                restore_rng=True,
            )
            self.start_epoch = ckpt_info["epoch"] + 1
            self.best_dsc = ckpt_info["best_score"]

    def train_one_epoch(self, epoch: int) -> Dict[str, float]:
        import torch

        self.model.train()
        total_loss = 0.0
        n_batches = 0
        self.optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(self.train_loader):
            images = batch["image"].to(self.device)
            masks = batch["mask"].to(self.device)

            if self.use_amp:
                with torch.amp.autocast("cuda", enabled=True):
                    logits = self.model(images)
                    loss = self.criterion(logits, masks) / self.grad_accum_steps
                self.scaler.scale(loss).backward()
            else:
                logits = self.model(images)
                loss = self.criterion(logits, masks) / self.grad_accum_steps
                loss.backward()

            total_loss += float(loss.item()) * self.grad_accum_steps
            n_batches += 1

            is_step = ((step + 1) % self.grad_accum_steps == 0) or ((step + 1) == len(self.train_loader))
            if is_step:
                if self.use_amp:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                if self.scheduler is not None and self.sched_step_mode == "step":
                    self.scheduler.step()

        if self.scheduler is not None and self.sched_step_mode == "epoch":
            self.scheduler.step()

        return {
            "train_loss": total_loss / max(1, n_batches),
            "lr": float(self.optimizer.param_groups[0]["lr"]),
        }

    def fit(self) -> Dict[str, Any]:
        for epoch in range(self.start_epoch, self.epochs):
            t0 = time.time()
            train_stats = self.train_one_epoch(epoch)
            val_stats = self.evaluator.evaluate(
                self.model, self.val_loader, device=self.device, criterion=self.criterion
            )
            elapsed = time.time() - t0

            record = {
                "epoch": epoch,
                "train_loss": train_stats["train_loss"],
                "val_loss": val_stats.get("val_loss", 0.0),
                "val_dsc": val_stats["dsc"],
                "val_iou": val_stats["iou"],
                "lr": train_stats["lr"],
                "time_sec": round(elapsed, 2),
            }
            self.history.append(record)
            print(
                f"Epoch [{epoch + 1}/{self.epochs}] "
                f"Train Loss: {record['train_loss']:.4f} | "
                f"Val Loss: {record['val_loss']:.4f} | "
                f"Val DSC: {record['val_dsc']:.4f} | "
                f"Val IoU: {record['val_iou']:.4f} | "
                f"LR: {record['lr']:.6f} ({record['time_sec']}s)"
            )

            if record["val_dsc"] >= self.best_dsc:
                self.best_dsc = record["val_dsc"]
                save_checkpoint(
                    str(self.checkpoint_dir / "best_model.pth"),
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    scaler=self.scaler,
                    epoch=epoch,
                    best_score=self.best_dsc,
                    config=self.cfg,
                    init_mode=self.init_mode,
                    split_identifier=self.split_identifier,
                )

            save_checkpoint(
                str(self.checkpoint_dir / "last_model.pth"),
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                scaler=self.scaler,
                epoch=epoch,
                best_score=self.best_dsc,
                config=self.cfg,
                init_mode=self.init_mode,
                split_identifier=self.split_identifier,
            )

            if self.save_interval > 0 and ((epoch + 1) % self.save_interval == 0):
                save_checkpoint(
                    str(self.checkpoint_dir / f"epoch_{epoch + 1:03d}.pth"),
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    scaler=self.scaler,
                    epoch=epoch,
                    best_score=self.best_dsc,
                    config=self.cfg,
                    init_mode=self.init_mode,
                    split_identifier=self.split_identifier,
                )

        with open(self.checkpoint_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)

        return {
            "best_dsc": self.best_dsc,
            "epochs_completed": len(self.history),
            "history": self.history,
        }
