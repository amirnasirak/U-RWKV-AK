import torch
import torch.nn as nn
import torch.nn.functional as F


# __all__ = ['BCEDiceLoss']
__all__ = ['DiceLoss','BCEDiceLoss', 'IOULoss', 'BCEIOULoss',  'IOUDiceLoss', 'BCEIOUDiceLoss']  # 添加新的 Loss 类

class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, input, target):
        probs = torch.sigmoid(input)
        num = target.size(0)
        probs = probs.view(num, -1)
        target = target.view(num, -1).float()
        intersection = (probs * target).sum(1)
        dice = (2. * intersection + self.smooth) / (probs.sum(1) + target.sum(1) + self.smooth)
        return 1.0 - dice.sum() / num


class BCEDiceLoss(nn.Module):
    def __init__(self, smooth=1e-5):
        super().__init__()
        self.dice = DiceLoss(smooth=smooth)

    def forward(self, input, target):
        bce = F.binary_cross_entropy_with_logits(input, target.float())
        dice = self.dice(input, target)
        return 0.5 * bce + 0.5 * dice


class IOULoss(nn.Module):
    """Differentiable Soft IoU (Jaccard) loss expecting raw logits."""
    def __init__(self, smooth=1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, input, target):
        probs = torch.sigmoid(input)
        num = target.size(0)
        probs = probs.view(num, -1)
        target = target.view(num, -1).float()
        intersection = (probs * target).sum(1)
        union = probs.sum(1) + target.sum(1) - intersection
        iou = (intersection + self.smooth) / (union + self.smooth)
        return 1.0 - iou.sum() / num


class BCEIOULoss(nn.Module):
    def __init__(self, smooth=1e-5):
        super().__init__()
        self.iou = IOULoss(smooth=smooth)

    def forward(self, input, target):
        bce = F.binary_cross_entropy_with_logits(input, target.float())
        iou_loss = self.iou(input, target)
        return 0.5 * bce + 0.5 * iou_loss


class IOUDiceLoss(nn.Module):
    def __init__(self, smooth=1e-5):
        super().__init__()
        self.dice = DiceLoss(smooth=smooth)
        self.iou = IOULoss(smooth=smooth)

    def forward(self, input, target):
        # Both sub-losses receive raw logits and apply sigmoid exactly once.
        dice = self.dice(input, target)
        iou_loss = self.iou(input, target)
        return 0.5 * dice + 0.5 * iou_loss


class BCEIOUDiceLoss(nn.Module):
    def __init__(self, smooth=1e-5):
        super().__init__()
        self.dice = DiceLoss(smooth=smooth)
        self.iou = IOULoss(smooth=smooth)

    def forward(self, input, target):
        # BCE uses logits directly; Dice and IoU apply sigmoid exactly once.
        bce = F.binary_cross_entropy_with_logits(input, target.float())
        dice = self.dice(input, target)
        iou_loss = self.iou(input, target)
        return 0.33 * bce + 0.34 * dice + 0.33 * iou_loss



def compute_kl_loss(p, q):
    p_loss = F.kl_div(F.log_softmax(p, dim=-1),
                      F.softmax(q, dim=-1), reduction='none')
    q_loss = F.kl_div(F.log_softmax(q, dim=-1),
                      F.softmax(p, dim=-1), reduction='none')

    p_loss = p_loss.mean()
    q_loss = q_loss.mean()

    loss = (p_loss + q_loss) / 2
    return loss
