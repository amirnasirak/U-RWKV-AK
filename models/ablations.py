"""
U-RWKV Paper Ablation Configurations (Table 3)
Preserves all other architectural settings to isolate each component:
  - full:         Complete canonical U-RWKV (VEncSym)
  - wo_darm:      Removes DARM bottleneck (replaces bx4rwkv with Identity)
  - wo_sase:      Replaces SASE (MultiSE) encoder stages with standard Conv+BN+GELU+MaxPool
  - wo_dual_rwkv: Removes Dual-RWKV summation in LoRABlock_f_plus_rev (forward stream only)
"""

from typing import List, Optional
from models.canonical import build_canonical_urwkv, CANONICAL_DIMS


def build_ablation_urwkv(
    ablation: str = "full",
    in_channels: int = 3,
    num_classes: int = 1,
    dims: Optional[List[int]] = None,
    img_size: int = 256,
    init_mode: str = "from_scratch",
    pretrained_path: Optional[str] = None,
):
    import torch.nn as nn

    if dims is None:
        dims = list(CANONICAL_DIMS)

    model = build_canonical_urwkv(
        in_channels=in_channels,
        num_classes=num_classes,
        dims=dims,
        img_size=img_size,
        init_mode=init_mode,
        pretrained_path=pretrained_path,
    )

    if ablation == "full":
        return model

    elif ablation == "wo_darm":
        model.bx4rwkv = nn.Identity()
        return model

    elif ablation == "wo_dual_rwkv":
        # Preserve LoRABlock weights/structure, disable transposed-stream summation
        orig_block = model.bx4rwkv

        class _SingleStreamLoRA(nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, x):
                return super(type(self.inner), self.inner).forward(x)

        model.bx4rwkv = _SingleStreamLoRA(orig_block)
        return model

    elif ablation == "wo_sase":
        class _PlainConvStage(nn.Module):
            def __init__(self, cin: int, cout: int):
                super().__init__()
                self.block = nn.Sequential(
                    nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=True),
                    nn.BatchNorm2d(cout),
                    nn.GELU(),
                )
                self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

            def forward(self, x):
                y = self.block(x)
                return y, self.pool(y)

        model.e1 = _PlainConvStage(dims[0], dims[0])
        model.e2 = _PlainConvStage(dims[0], dims[1])
        model.e3 = _PlainConvStage(dims[1], dims[2])
        model.e4 = _PlainConvStage(dims[2], dims[3])
        model.e5 = _PlainConvStage(dims[3], dims[4])
        return model

    else:
        raise ValueError(
            f"Unknown ablation '{ablation}'. Choose from 'full', 'wo_darm', 'wo_sase', 'wo_dual_rwkv'."
        )
