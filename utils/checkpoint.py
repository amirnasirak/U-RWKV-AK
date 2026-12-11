"""
Experiment Checkpoint Management
Saves and restores complete training state (model, optimizer, scheduler, scaler,
epoch, best score, RNG states, config, init_mode, split_identifier).
Strictly separated from Vision-RWKV pretrained initialization loading.
"""

from pathlib import Path
from typing import Any, Dict, Optional
from utils.seed import get_rng_states, set_rng_states


def save_checkpoint(
    path: str,
    model,
    optimizer=None,
    scheduler=None,
    scaler=None,
    epoch: int = 0,
    best_score: float = 0.0,
    config: Optional[Dict[str, Any]] = None,
    init_mode: str = "from_scratch",
    split_identifier: Optional[str] = None,
) -> Path:
    import torch

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint_type": "experiment_resume",
        "epoch": epoch,
        "best_score": float(best_score),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "rng_states": get_rng_states(),
        "config": config,
        "init_mode": init_mode,
        "split_identifier": split_identifier,
    }
    torch.save(payload, str(out))
    return out


def load_checkpoint(
    path: str,
    model,
    optimizer=None,
    scheduler=None,
    scaler=None,
    map_location: str = "cpu",
    restore_rng: bool = True,
) -> Dict[str, Any]:
    import torch

    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    payload = torch.load(str(ckpt_path), map_location=map_location, weights_only=False)
    if "model_state_dict" not in payload:
        raise ValueError(
            f"File '{path}' is not an experiment checkpoint (missing 'model_state_dict'). "
            f"Use models.canonical.load_vision_rwkv_weights for pretrained Vision-RWKV weights."
        )

    model.load_state_dict(payload["model_state_dict"], strict=True)
    if optimizer is not None and payload.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and payload.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    if scaler is not None and payload.get("scaler_state_dict") is not None:
        scaler.load_state_dict(payload["scaler_state_dict"])
    if restore_rng and payload.get("rng_states") is not None:
        set_rng_states(payload["rng_states"])

    return {
        "epoch": int(payload.get("epoch", 0)),
        "best_score": float(payload.get("best_score", 0.0)),
        "config": payload.get("config"),
        "init_mode": payload.get("init_mode"),
        "split_identifier": payload.get("split_identifier"),
    }
