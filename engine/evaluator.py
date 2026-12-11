"""
Evaluation Engine for U-RWKV Medical Image Segmentation
Computes Dice Similarity Coefficient (DSC), Intersection over Union (IoU),
and 95th percentile Hausdorff Distance (HD95) per image and aggregated over datasets.

Contract & Conventions:
  - Binary segmentation threshold: 0.5 on sigmoid probabilities.
  - Empty-mask policy:
      * Both pred and gt empty -> DSC = 1.0, IoU = 1.0, HD95 = 0.0
      * Exactly one empty      -> DSC = 0.0, IoU = 0.0, HD95 = sqrt(H^2 + W^2) (image diagonal)
  - HD95 units: pixel units assuming isotropic spacing (1.0, 1.0) px when physical
    spacing metadata is not provided (standard for 2D benchmarks BUSI/Kvasir/ClinicDB/ISIC).
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np


def _extract_surface_coords(mask: np.ndarray) -> np.ndarray:
    """Extracts 4-connected foreground boundary coordinates (N, 2) from a 2D boolean mask."""
    H, W = mask.shape
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    interior = (
        padded[1:-1, 1:-1]
        & padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    surface = mask & (~interior)
    coords = np.argwhere(surface)
    if len(coords) == 0:
        coords = np.argwhere(mask)
    return coords.astype(np.float64)


def compute_hd95_np(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    spacing: Tuple[float, float] = (1.0, 1.0),
) -> float:
    """
    Computes symmetric 95th-percentile Hausdorff Distance (HD95) in pixel/spacing units.
    """
    pred_b = pred_mask.astype(bool)
    gt_b = gt_mask.astype(bool)
    H, W = pred_b.shape

    pred_any = bool(pred_b.any())
    gt_any = bool(gt_b.any())
    if not pred_any and not gt_any:
        return 0.0
    if not pred_any or not gt_any:
        return float(np.hypot(H * spacing[0], W * spacing[1]))

    p_coords = _extract_surface_coords(pred_b) * np.array(spacing, dtype=np.float64)
    g_coords = _extract_surface_coords(gt_b) * np.array(spacing, dtype=np.float64)

    # Chunked pairwise Euclidean distance to bound memory on large surfaces
    def _directed_min_dists(a: np.ndarray, b: np.ndarray, chunk: int = 1024) -> np.ndarray:
        mins = []
        for i in range(0, len(a), chunk):
            diff = a[i:i + chunk, None, :] - b[None, :, :]
            d2 = np.sum(diff * diff, axis=-1)
            mins.append(np.sqrt(np.min(d2, axis=1)))
        return np.concatenate(mins, axis=0)

    d_pg = _directed_min_dists(p_coords, g_coords)
    d_gp = _directed_min_dists(g_coords, p_coords)
    all_dists = np.concatenate([d_pg, d_gp], axis=0)
    return float(np.percentile(all_dists, 95))


def compute_binary_metrics_np(
    pred_probs: np.ndarray,
    gt_mask: np.ndarray,
    threshold: float = 0.5,
    compute_hd95: bool = True,
    spacing: Tuple[float, float] = (1.0, 1.0),
) -> Dict[str, float]:
    """
    Computes DSC, IoU, and optionally HD95 for a single 2D image (H, W).
    """
    pred_bin = pred_probs > threshold
    gt_bin = gt_mask > 0.5

    pred_sum = int(pred_bin.sum())
    gt_sum = int(gt_bin.sum())

    if pred_sum == 0 and gt_sum == 0:
        dsc = 1.0
        iou = 1.0
    elif pred_sum == 0 or gt_sum == 0:
        dsc = 0.0
        iou = 0.0
    else:
        intersection = float(np.logical_and(pred_bin, gt_bin).sum())
        union = float(np.logical_or(pred_bin, gt_bin).sum())
        dsc = (2.0 * intersection) / (pred_sum + gt_sum)
        iou = intersection / union

    result = {"dsc": float(dsc), "iou": float(iou)}
    if compute_hd95:
        result["hd95"] = compute_hd95_np(pred_bin, gt_bin, spacing=spacing)
    return result


class Evaluator:
    def __init__(
        self,
        threshold: float = 0.5,
        compute_hd95: bool = True,
        spacing: Tuple[float, float] = (1.0, 1.0),
    ):
        self.threshold = threshold
        self.compute_hd95 = compute_hd95
        self.spacing = spacing

    def evaluate(self, model, dataloader, device: str = "cpu", criterion=None) -> Dict[str, Any]:
        import torch

        model.eval()
        per_image: List[Dict[str, Any]] = []
        total_loss = 0.0
        n_batches = 0

        with torch.no_grad():
            for batch in dataloader:
                images = batch["image"].to(device)
                masks = batch["mask"].to(device)
                logits = model(images)

                if criterion is not None:
                    loss = criterion(logits, masks)
                    total_loss += float(loss.item())
                    n_batches += 1

                probs = torch.sigmoid(logits).detach().cpu().numpy()
                gts = masks.detach().cpu().numpy()
                paths = batch.get("image_path", [f"sample_{i}" for i in range(len(probs))])

                for i in range(probs.shape[0]):
                    m = compute_binary_metrics_np(
                        probs[i, 0],
                        gts[i, 0],
                        threshold=self.threshold,
                        compute_hd95=self.compute_hd95,
                        spacing=self.spacing,
                    )
                    m["image_path"] = str(paths[i])
                    per_image.append(m)

        if not per_image:
            raise RuntimeError("Evaluator received an empty dataloader.")

        summary: Dict[str, Any] = {
            "num_samples": len(per_image),
            "threshold": self.threshold,
            "dsc": float(np.mean([x["dsc"] for x in per_image])),
            "dsc_std": float(np.std([x["dsc"] for x in per_image])),
            "iou": float(np.mean([x["iou"] for x in per_image])),
            "iou_std": float(np.std([x["iou"] for x in per_image])),
            "per_image": per_image,
        }
        if self.compute_hd95:
            summary["hd95"] = float(np.mean([x["hd95"] for x in per_image]))
            summary["hd95_std"] = float(np.std([x["hd95"] for x in per_image]))
        if criterion is not None and n_batches > 0:
            summary["val_loss"] = total_loss / n_batches
        return summary
