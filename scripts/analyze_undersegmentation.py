"""Where does a model miss tongue pixels? (follow-up to analyze_per_image_failures.py)

For every SM-test (target) and BioHit-test (control) image, with ground-truth label noise filtered out
(GT mask touching the image border or covering >40% of the frame), it measures the missed pixels
(false negatives):
  - how far they are from the GT boundary (relative to the tongue size) -> thin rim vs large region
  - which side of the tongue they are on (top / bottom / left / right of the GT bounding box)
  - overall shrink factor (pred area / GT area)
Output is numbers only (CSV + printed table). No image is written, so no faces leave the machine.

Reads the checkpoints written by run_domain_shift_diagnostic.py; never trains or overwrites them.

Usage (Colab):
    python scripts/analyze_undersegmentation.py --models segformer sdgsam2 \
        --data-root /content/data \
        --ckpt-dir /content/drive/MyDrive/tongue-results/checkpoints \
        --out-dir /content/drive/MyDrive/tongue-results/perimage
"""
import argparse
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import distance_transform_edt
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_per_image_failures import load_model, predict
from src.data.sdg_dataset import SDGTongueDataset


def is_label_suspect(gt: np.ndarray) -> bool:
    """GT touches the image border or covers more than 40% of the frame (heuristic, see label audit)."""
    h, w = gt.shape
    ys, xs = np.where(gt)
    if len(ys) == 0:
        return True
    touches = ys.min() == 0 or xs.min() == 0 or ys.max() == h - 1 or xs.max() == w - 1
    return bool(touches or gt.mean() > 0.4)


def miss_geometry(pred: np.ndarray, gt: np.ndarray) -> Optional[Dict[str, float]]:
    """Describe the false-negative region (GT pixels the model did not predict)."""
    fn = gt & ~pred
    n_fn, n_gt = int(fn.sum()), int(gt.sum())
    if n_gt == 0:
        return None
    out = {"fn_frac_of_gt": n_fn / n_gt, "pred_over_gt_area": float(pred.sum()) / n_gt}
    if n_fn == 0:
        out.update({"fn_rim_frac": np.nan, "fn_dist_rel": np.nan,
                    "fn_top": np.nan, "fn_bottom": np.nan, "fn_left": np.nan, "fn_right": np.nan})
        return out

    # distance of every pixel inside GT to the GT boundary (pixels)
    dist_in = distance_transform_edt(gt)
    eq_radius = np.sqrt(n_gt / np.pi)  # tongue size scale
    d_fn = dist_in[fn]
    out["fn_dist_rel"] = float(np.median(d_fn) / eq_radius)  # median depth of missed pixels / tongue radius
    out["fn_rim_frac"] = float((d_fn <= 0.10 * eq_radius).mean())  # share of misses in the outer 10% rim

    ys, xs = np.where(gt)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    fy, fx = np.where(fn)
    cy, cx = (y0 + y1) / 2.0, (x0 + x1) / 2.0
    out["fn_top"] = float((fy < cy).mean())
    out["fn_bottom"] = float((fy >= cy).mean())
    out["fn_left"] = float((fx < cx).mean())
    out["fn_right"] = float((fx >= cx).mean())
    return out


def run_model(name: str, model, data_root: str, dataset: str, device) -> pd.DataFrame:
    size = 1024 if name == "sdgsam2" else 512
    ds = SDGTongueDataset(data_root, dataset, "test", size, letterbox=True, augment=False)
    rows = []
    for i in tqdm(range(len(ds)), desc=f"[{name}|{dataset}]", leave=False):
        item = ds[i]
        gt = item["mask"][0].numpy() > 0.5
        if is_label_suspect(gt):
            continue
        pred = predict(name, model, item["image"].unsqueeze(0).to(device), device).astype(bool)
        geo = miss_geometry(pred, gt)
        if geo is not None:
            rows.append({"model": name, "dataset": dataset, "stem": ds.samples[i][0].stem, **geo})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["segformer", "sdgsam2"], choices=["unet", "segformer", "sdgsam2"])
    ap.add_argument("--data-root", default="/content/data")
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--out-dir", default="outputs/metrics/perimage")
    ap.add_argument("--sam2-ckpt", default="checkpoints/sam2.1_hiera_small.pt")
    ap.add_argument("--sam2-cfg", default="configs/sam2.1/sam2.1_hiera_s.yaml")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for name in args.models:
        model = load_model(name, Path(args.ckpt_dir) / f"diag_{name}_biohit_seed0.pt", args, device)
        for dataset in ("sm", "biohit"):
            frames.append(run_model(name, model, args.data_root, dataset, device))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df = pd.concat(frames, ignore_index=True)
    df.to_csv(out_dir / "undersegmentation_per_image.csv", index=False)

    cols = ["pred_over_gt_area", "fn_frac_of_gt", "fn_dist_rel", "fn_rim_frac", "fn_top", "fn_bottom", "fn_left", "fn_right"]
    summary = df.groupby(["model", "dataset"])[cols].median().round(3)
    summary.insert(0, "n_images", df.groupby(["model", "dataset"]).size())
    summary.to_csv(out_dir / "undersegmentation_summary.csv")
    print("\nMedian over images (label-suspect GT removed):")
    print(summary.to_string())
    print(
        "\nHow to read: fn_dist_rel ~0.05 and fn_rim_frac ~1  -> misses are a thin rim all around (boundary shrink / "
        "looser GT convention).\nfn_dist_rel large (>0.2) or one side dominant (fn_top/bottom/left/right near 1) -> "
        "whole regions of the tongue are missed (e.g. tip, root, or one side)."
    )


if __name__ == "__main__":
    main()
