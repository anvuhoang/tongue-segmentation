"""Is the missed tongue root on SM a shadow problem? Test-time brightening probe (no training).

Hypothesis (from diagnose_boundary_errors.py + private overlays): on SM the BioHit-trained SDGSAM2 stops where
the light stops; the shadowed root of the tongue under the upper lip / teeth is real tongue but is predicted as
background. If that is right, lifting the shadows at test time should move the predicted root boundary up
(less FN in the top half) without making the model leak into the mouth (FP) on BioHit / Expert.

Variants (all applied to the [0,1] image before the unchanged model):
  base      : no change
  gamma0.6  : x ** 0.6 (lifts dark pixels globally)
  clahe     : CLAHE on the L channel of Lab (local contrast)
  shadowlift: divide luminance by a heavily blurred luminance (retinex-like, local illumination flattening)

Outputs: shadow_probe_per_image.csv, shadow_probe_summary.csv (dataset x subset x variant).

Example (Colab):
    python -u scripts/probe_shadow_brighten.py --data-root /content/data \\
        --ckpt-dir /content/drive/MyDrive/tongue-results/checkpoints \\
        --out-dir /content/drive/MyDrive/tongue-results/shadow_probe
"""
import argparse
import sys
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_per_image_failures import load_model
from scripts.analyze_undersegmentation import is_label_suspect
from scripts.diagnose_boundary_errors import dice, predict_prob
from scripts.run_phase2_sdg import keep_largest_cc
from src.evaluation.metrics import compute_sample_metrics
from src.data.sdg_dataset import SDGTongueDataset

VARIANTS = ["base", "gamma0.6", "clahe", "shadowlift"]


def apply_variant(img: np.ndarray, name: str) -> np.ndarray:
    """img: HxWx3 float32 in [0,1]. Returns the same shape/range."""
    if name == "base":
        return img
    if name == "gamma0.6":
        return np.power(img, 0.6).astype(np.float32)
    u8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    if name == "clahe":
        lab = cv2.cvtColor(u8, cv2.COLOR_RGB2LAB)
        lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0
    if name == "shadowlift":
        lum = img.mean(axis=2)
        valid = lum > 0.02  # ignore letterbox padding when estimating illumination
        illum = cv2.GaussianBlur(lum, (0, 0), sigmaX=60)
        w = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), sigmaX=60)
        illum = illum / np.maximum(w, 1e-3)
        target = float(lum[valid].mean()) if valid.any() else 0.5
        gain = np.clip(np.sqrt(target / np.maximum(illum, 1e-3)), 1.0, 3.0)  # only brighten, half strength (sqrt)
        out = np.clip(img * gain[..., None], 0, 1)
        out[~valid] = img[~valid]
        return out.astype(np.float32)
    raise ValueError(name)


def top_half_frac(region: np.ndarray, gt: np.ndarray) -> float:
    """Pixels of `region` in the top (root-side) half of the GT box, as a fraction of the GT area."""
    if gt.sum() == 0:
        return float("nan")
    ys = np.where(gt)[0]
    cy = (ys.min() + ys.max()) / 2.0
    return float(region[: int(cy)].sum()) / float(gt.sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["sm", "biohit", "expert"])
    ap.add_argument("--data-root", default="/content/data")
    ap.add_argument("--ckpt-dir", default=None, help="Folder with diag_sdgsam2_biohit_seed0.pt (read only)")
    ap.add_argument("--ckpt-file", default=None, help="Explicit checkpoint, e.g. .../ckpt_base/base_rerun_biohit_seed1.pt (overrides --ckpt-dir)")
    ap.add_argument("--out-dir", default="outputs/metrics/shadow_probe")
    ap.add_argument("--variants", nargs="+", default=VARIANTS)
    ap.add_argument("--expert-max", type=int, default=300, help="Expert is big; first N images are enough here")
    ap.add_argument("--max-images", type=int, default=None, help="smoke test only")
    ap.add_argument("--sam2-ckpt", default="checkpoints/sam2.1_hiera_small.pt")
    ap.add_argument("--sam2-cfg", default="configs/sam2.1/sam2.1_hiera_s.yaml")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.ckpt_file:
        ckpt_path = Path(args.ckpt_file)
    elif args.ckpt_dir:
        ckpt_path = Path(args.ckpt_dir) / "diag_sdgsam2_biohit_seed0.pt"
    else:
        ap.error("give --ckpt-file or --ckpt-dir")
    model = load_model("sdgsam2", ckpt_path, args, device)

    rows: List[Dict] = []
    for dataset in args.datasets:
        ds = SDGTongueDataset(args.data_root, dataset, "test", 1024, letterbox=True, augment=False)
        n = len(ds)
        if dataset == "expert":
            n = min(n, args.expert_max)
        if args.max_images is not None:
            n = min(n, args.max_images)
        for i in tqdm(range(n), desc=f"[shadow|{dataset}]"):
            item = ds[i]
            gt = item["mask"][0].numpy() > 0.5
            img = item["image"].permute(1, 2, 0).numpy()
            n_gt = max(int(gt.sum()), 1)
            suspect = is_label_suspect(gt)
            for v in args.variants:
                x = torch.from_numpy(apply_variant(img, v)).permute(2, 0, 1)[None].to(device)
                pred = keep_largest_cc(predict_prob(model, x) > 0.5)
                met = compute_sample_metrics(pred, gt)
                fp, fn = pred & ~gt, gt & ~pred
                rows.append({"dataset": dataset, "stem": item["stem"], "variant": v, "label_suspect": suspect,
                             "dice": met["dice"], "hd95": met["hd95"], "area_ratio": float(pred.sum()) / n_gt,
                             "fp_frac": float(fp.sum()) / n_gt, "fn_frac": float(fn.sum()) / n_gt,
                             "fn_top": top_half_frac(fn, gt), "fp_top": top_half_frac(fp, gt)})

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "shadow_probe_per_image.csv", index=False)

    # clean = not label-suspect and the *base* prediction is not catastrophic (same images for every variant)
    base = df[df.variant == "base"].set_index(["dataset", "stem"])
    ok = (~base.label_suspect) & (base.dice >= 0.5)
    df["clean"] = [bool(ok.get((d, s), False)) for d, s in zip(df.dataset, df.stem)]
    base_dice = base.dice.to_dict()
    df["delta"] = [r.dice - base_dice[(r.dataset, r.stem)] for r in df.itertuples()]

    parts = []
    for (d, subset), g0 in [((d, "all"), df[df.dataset == d]) for d in df.dataset.unique()] + \
                            [((d, "clean"), df[(df.dataset == d) & df.clean]) for d in df.dataset.unique()]:
        for v in args.variants:
            g = g0[g0.variant == v]
            parts.append({"dataset": d, "subset": subset, "variant": v, "n": len(g), "dice": g.dice.mean(),
                          "hd95": g.hd95.mean(), "area_ratio_median": g.area_ratio.median(),
                          "fn_frac": g.fn_frac.mean(), "fp_frac": g.fp_frac.mean(), "fn_top": g.fn_top.mean(),
                          "fp_top": g.fp_top.mean(), "share_better": float((g.delta > 0.005).mean()),
                          "share_worse": float((g.delta < -0.005).mean()), "worst_delta": g.delta.min()})
    summary = pd.DataFrame(parts)
    summary.to_csv(out_dir / "shadow_probe_summary.csv", index=False)

    for (d, subset), g in summary.groupby(["dataset", "subset"], sort=False):
        print(f"\n=== {d} [{subset}] n={int(g.n.iloc[0])}")
        print(f"  {'variant':<11} {'Dice':>7} {'HD95':>6} {'area':>6} {'FN':>6} {'FN_top':>7} {'FP':>6} "
              f"{'FP_top':>7} {'better':>7} {'worse':>6} {'worst_d':>7}")
        for r in g.itertuples():
            print(f"  {r.variant:<11} {r.dice:7.4f} {r.hd95:6.1f} {r.area_ratio_median:6.3f} {r.fn_frac:6.3f} "
                  f"{r.fn_top:7.3f} {r.fp_frac:6.3f} {r.fp_top:7.3f} {r.share_better:7.2f} {r.share_worse:6.2f} "
                  f"{r.worst_delta:+7.3f}")

    print(
        "\nHow to read:\n"
        "  SM FN_top drops clearly vs base (and Dice up)      -> shadow hypothesis confirmed: build the\n"
        "                                                        spatial illumination augmentation (training).\n"
        "  SM FN_top unchanged                                -> the model is not just 'afraid of dark'; rethink.\n"
        "  BioHit/Expert FP or FP_top rises a lot             -> brightening makes it leak into the mouth; the\n"
        "                                                        training-time version must keep the label exact."
    )


if __name__ == "__main__":
    main()
