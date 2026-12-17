"""Fairness check: how much of the SegFormer vs SDGSAM2 gap on SM-Tongue is just post-processing?

Until now only SDGSAM2 got 'keep largest connected component'. Here every model is evaluated on the SAME
test images under the SAME set of post-processing modes:
    raw          : threshold 0.5 only
    lcc          : largest connected component
    fill         : fill enclosed holes
    lcc+fill     : largest component, then fill enclosed holes
    lcc+hull     : convex hull of the largest component (upper bound of a 'tongue is one convex blob' prior)
Reported on SM test (all images, and with label-suspect GT removed) and on BioHit test.
No training. Reads the checkpoints written by run_domain_shift_diagnostic.py; never overwrites them.
Only numbers are written (no images).

Usage (Colab):
    python scripts/eval_postprocess_fairness.py --models segformer sdgsam2 \
        --data-root /content/data \
        --ckpt-dir /content/drive/MyDrive/tongue-results/checkpoints \
        --out-dir /content/drive/MyDrive/tongue-results/perimage
"""
import argparse
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import binary_fill_holes
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_per_image_failures import load_model, predict
from scripts.analyze_undersegmentation import is_label_suspect
from scripts.run_phase2_sdg import keep_largest_cc
from src.data.sdg_dataset import SDGTongueDataset

try:
    from skimage.morphology import convex_hull_image
except ImportError:  # the hull mode is skipped when scikit-image is missing
    convex_hull_image = None

MODES = ["raw", "lcc", "fill", "lcc+fill", "lcc+hull"]


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    s = float(pred.sum() + gt.sum())
    return 1.0 if s == 0 else 2.0 * float((pred & gt).sum()) / s


def apply_modes(raw: np.ndarray) -> Dict[str, np.ndarray]:
    raw = raw.astype(bool)
    lcc = keep_largest_cc(raw).astype(bool) if raw.any() else raw
    out = {"raw": raw, "lcc": lcc, "fill": binary_fill_holes(raw), "lcc+fill": binary_fill_holes(lcc)}
    if convex_hull_image is not None:
        out["lcc+hull"] = convex_hull_image(lcc) if lcc.any() else lcc
    return out


def evaluate(name: str, model, data_root: str, dataset: str, device) -> pd.DataFrame:
    size = 1024 if name == "sdgsam2" else 512
    ds = SDGTongueDataset(data_root, dataset, "test", size, letterbox=True, augment=False)
    rows = []
    for i in tqdm(range(len(ds)), desc=f"[{name}|{dataset}]", leave=False):
        item = ds[i]
        gt = item["mask"][0].numpy() > 0.5
        raw = predict(name, model, item["image"].unsqueeze(0).to(device), device, lcc=False)
        row = {"model": name, "dataset": dataset, "stem": ds.samples[i][0].stem, "suspect": is_label_suspect(gt)}
        for mode, m in apply_modes(raw).items():
            row[mode] = dice(m, gt)
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    modes = [m for m in MODES if m in df.columns]
    for (model, dataset), g in df.groupby(["model", "dataset"]):
        for subset, part in (("all", g), ("clean", g[~g.suspect])):
            for mode in modes:
                v = part[mode].to_numpy()
                rows.append({"model": model, "dataset": dataset, "subset": subset, "mode": mode,
                             "n": len(v), "dice_mean": v.mean(), "dice_median": np.median(v),
                             "dice_p5": np.percentile(v, 5)})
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
    if convex_hull_image is None:
        print("WARNING: scikit-image not found, 'lcc+hull' mode skipped (pip install scikit-image)")

    frames = []
    for name in args.models:
        model = load_model(name, Path(args.ckpt_dir) / f"diag_{name}_biohit_seed0.pt", args, device)
        for dataset in ("sm", "biohit"):
            frames.append(evaluate(name, model, args.data_root, dataset, device))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df = pd.concat(frames, ignore_index=True)
    df.to_csv(out_dir / "postprocess_fairness_per_image.csv", index=False)
    summ = summarize(df)
    summ.to_csv(out_dir / "postprocess_fairness_summary.csv", index=False)

    pd.set_option("display.width", 200)
    for dataset in ("sm", "biohit"):
        for subset in ("all", "clean"):
            t = summ[(summ.dataset == dataset) & (summ.subset == subset)]
            if t.empty:
                continue
            piv = t.pivot(index="model", columns="mode", values="dice_mean")[[m for m in MODES if m in set(t["mode"])]]
            print(f"\nMean Dice | {dataset} test | {subset} (n={int(t['n'].iloc[0])})")
            print(piv.round(4).to_string())
    print("\nSanity: 'raw' for segformer should be ~0.872 and 'lcc' for sdgsam2 ~0.953 on SM (all images).")


if __name__ == "__main__":
    main()
