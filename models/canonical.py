"""
Canonical Model Interface for U-RWKV
Authoritative entry point for constructing and configuring the authentic U-RWKV model.

Paper: U-RWKV: Lightweight Medical Image Segmentation with Direction-Adaptive RWKV (MICCAI 2024)
Canonical Variant: U-RWKV Base (2.97M Parameters, 7.28 GFLOPs at 256x256 resolution)
"""

import os
import sys
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any

# Ensure repository root is on sys.path
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Import the authentic factory function from the original author's model file
try:
    from models.v_enc_256.model import v_enc_256_fffse_dec_fusion_rwkv_with2x4
except ImportError as e:
    raise ImportError(
        f"Failed to import canonical U-RWKV model from models.v_enc_256.model: {e}\n"
        f"Ensure PyTorch and required dependencies are installed."
    ) from e

# Paper-specified canonical defaults
CANONICAL_DIMS: List[int] = [16, 32, 128, 160, 256]
CANONICAL_IN_CHANNELS: int = 3
CANONICAL_NUM_CLASSES: int = 1
CANONICAL_RESOLUTION: Tuple[int, int] = (256, 256)
CANONICAL_RWKV_LAYERS: int = 8
CANONICAL_EXPECTED_PARAMS: int = 2_970_000  # ~2.97M parameters per paper Table 1


def validate_canonical_config(
    in_channels: int,
    num_classes: int,
    dims: List[int],
    img_size: int = 256
) -> None:
    """
    Validates model configuration against U-RWKV mathematical and architectural requirements.
    """
    if not isinstance(in_channels, int) or in_channels <= 0:
        raise ValueError(f"in_channels must be a positive integer, got {in_channels}")
    if not isinstance(num_classes, int) or num_classes <= 0:
        raise ValueError(f"num_classes must be a positive integer, got {num_classes}")
    if not isinstance(dims, (list, tuple)) or len(dims) != 5:
        raise ValueError(
            f"dims must be a list/tuple of exactly 5 channel dimensions for the 5 encoder stages, got {dims}"
        )
    for i, d in enumerate(dims):
        if not isinstance(d, int) or d <= 0:
            raise ValueError(f"Stage {i} channel dimension must be a positive integer, got {d}")
    
    # Check that deepest stage is divisible by 16 for RWKV CUDA kernel channel split
    if dims[-1] % 16 != 0:
        raise ValueError(
            f"Deepest dimension dims[-1]={dims[-1]} must be divisible by 16 "
            f"to satisfy WKV CUDA kernel block dimension constraints."
        )

    # Resolution check (5 stages downsample 4 times by factor of 2: 2^4 = 16)
    if img_size % 16 != 0:
        raise ValueError(
            f"Input resolution {img_size} must be divisible by 16 (stride 16 at stage 5)."
        )


def count_parameters(model) -> Tuple[int, int]:
    """
    Returns (total_params, trainable_params).
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def load_vision_rwkv_weights(
    model,
    checkpoint_path: str,
    strict: bool = False
) -> Dict[str, Any]:
    """
    Mode A: Official pretrained initialization adapter.
    Loads and maps official Vision-RWKV weights (Duan et al., arXiv:2403.02308) into U-RWKV.
    Reports matched, missing, unexpected, and shape-incompatible keys.
    """
    import torch
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Vision-RWKV checkpoint not found at: {checkpoint_path}")

    state_dict = torch.load(str(ckpt_path), map_location='cpu')
    if "model" in state_dict:
        state_dict = state_dict["model"]
    elif "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]

    model_dict = model.state_dict()
    matched_keys = []
    missing_keys = []
    unexpected_keys = []
    shape_mismatch_keys = []

    # Filter and remap
    remapped_dict = {}
    for k, v in state_dict.items():
        # Vision-RWKV typically uses 'blocks.{i}.att.*' and 'blocks.{i}.ffn.*'
        # In U-RWKV bottleneck, it's 'bx4rwkv.*'
        target_k = None
        if k in model_dict:
            target_k = k
        elif f"bx4rwkv.{k}" in model_dict:
            target_k = f"bx4rwkv.{k}"

        if target_k:
            if model_dict[target_k].shape == v.shape:
                remapped_dict[target_k] = v
                matched_keys.append(target_k)
            else:
                shape_mismatch_keys.append((target_k, tuple(model_dict[target_k].shape), tuple(v.shape)))
        else:
            unexpected_keys.append(k)

    for k in model_dict.keys():
        if k not in remapped_dict:
            missing_keys.append(k)

    # Load matched parameters
    model.load_state_dict(remapped_dict, strict=False)

    report = {
        "checkpoint_path": str(checkpoint_path),
        "total_checkpoint_keys": len(state_dict),
        "matched_keys_count": len(matched_keys),
        "missing_keys_count": len(missing_keys),
        "unexpected_keys_count": len(unexpected_keys),
        "shape_mismatch_count": len(shape_mismatch_keys),
        "matched_keys": matched_keys,
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
        "shape_mismatches": shape_mismatch_keys,
    }

    if strict and (len(missing_keys) > 0 or len(shape_mismatch_keys) > 0):
        raise RuntimeError(
            f"Strict loading failed: {len(missing_keys)} missing keys, "
            f"{len(shape_mismatch_keys)} shape mismatches."
        )

    return report


def build_canonical_urwkv(
    in_channels: int = CANONICAL_IN_CHANNELS,
    num_classes: int = CANONICAL_NUM_CLASSES,
    dims: Optional[List[int]] = None,
    img_size: int = 256,
    init_mode: str = "from_scratch",
    pretrained_path: Optional[str] = None,
    strict_pretrained: bool = False
):
    """
    Constructs the authentic canonical U-RWKV model.

    Args:
        in_channels: Number of input image channels (default 3 for RGB).
        num_classes: Number of target segmentation classes (default 1 for binary mask).
        dims: Channel dimensions for 5 stages (default [16, 32, 128, 160, 256] -> 2.97M base model).
        img_size: Input spatial resolution (default 256).
        init_mode: "from_scratch" (Mode B) or "pretrained" (Mode A).
        pretrained_path: Path to official Vision-RWKV checkpoint file if init_mode="pretrained".
        strict_pretrained: Whether to fail if any weights do not match.

    Returns:
        Instantiated U-RWKV model (VEncSym).
    """
    if dims is None:
        dims = list(CANONICAL_DIMS)

    # 1. Validate configuration
    validate_canonical_config(in_channels, num_classes, dims, img_size)

    # 2. Instantiate using authentic factory function (preserves exact research architecture)
    model = v_enc_256_fffse_dec_fusion_rwkv_with2x4(
        dims=dims,
        input_channel=in_channels,
        num_classes=num_classes
    )

    # 3. Apply initialization strategy
    if init_mode == "from_scratch":
        # Mode B: Authentic author initialization (fancy decay/time-mix, Kaiming convs)
        # Model __init__ has already applied authentic parameter initialization.
        pass
    elif init_mode == "pretrained":
        # Mode A: Vision-RWKV official pretrained weights
        if not pretrained_path:
            raise ValueError(
                "init_mode='pretrained' requested, but pretrained_path is not specified. "
                "Download official Vision-RWKV checkpoint and pass its path."
            )
        load_vision_rwkv_weights(model, pretrained_path, strict=strict_pretrained)
    else:
        raise ValueError(f"Unknown init_mode '{init_mode}'. Choose 'from_scratch' or 'pretrained'.")

    return model
