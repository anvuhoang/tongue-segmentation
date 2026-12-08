"""Region and boundary segmentation metrics for SDG evaluation."""
from typing import Dict, Iterable, List

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def _extract_surface(mask: np.ndarray) -> np.ndarray:
    """Return 1-pixel boundary of a 2D boolean mask."""
    if not mask.any():
        return mask
    eroded = binary_erosion(mask, structure=np.ones((3, 3), dtype=bool), border_value=0)
    return mask ^ eroded


def compute_hd95(pred: np.ndarray, target: np.ndarray) -> float:
    """Compute 95th-percentile Hausdorff Distance (in pixels) between two 2D binary masks."""
    pred_b = pred.astype(bool)
    tgt_b = target.astype(bool)

    if not pred_b.any() and not tgt_b.any():
        return 0.0
    if not pred_b.any() or not tgt_b.any():
        # Penalize empty prediction/target by image diagonal
        h, w = pred_b.shape
        return float(np.hypot(h, w))

    s_pred = _extract_surface(pred_b)
    s_tgt = _extract_surface(tgt_b)

    dt_tgt = distance_transform_edt(~s_tgt)
    dt_pred = distance_transform_edt(~s_pred)

    d_pred_to_tgt = dt_tgt[s_pred]
    d_tgt_to_pred = dt_pred[s_tgt]
    all_dists = np.concatenate([d_pred_to_tgt, d_tgt_to_pred])
    return float(np.percentile(all_dists, 95))


def compute_sample_metrics(pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    """Compute Dice, IoU, and HD95 for a single 2D binary prediction and target."""
    p = pred.astype(bool)
    t = target.astype(bool)

    tp = float(np.logical_and(p, t).sum())
    ps = float(p.sum())
    ts = float(t.sum())

    dice = (2.0 * tp) / (ps + ts) if (ps + ts) > 0 else 1.0
    union = ps + ts - tp
    iou = tp / union if union > 0 else 1.0
    hd95 = compute_hd95(p, t)

    return {"dice": dice, "iou": iou, "hd95": hd95}


def summarize_metrics(records: Iterable[Dict[str, float]]) -> Dict[str, float]:
    """Aggregate per-image metrics into mean, std, and 5th-percentile Dice."""
    rows: List[Dict[str, float]] = list(records)
    if not rows:
        return {"dice_mean": 0.0, "dice_std": 0.0, "dice_p5": 0.0, "iou_mean": 0.0, "hd95_mean": 0.0}

    dices = np.array([r["dice"] for r in rows], dtype=np.float64)
    ious = np.array([r["iou"] for r in rows], dtype=np.float64)
    hd95s = np.array([r["hd95"] for r in rows], dtype=np.float64)

    return {
        "dice_mean": float(dices.mean()),
        "dice_std": float(dices.std()),
        "dice_p5": float(np.percentile(dices, 5)),
        "iou_mean": float(ious.mean()),
        "hd95_mean": float(hd95s.mean()),
        "n_samples": len(rows),
    }
