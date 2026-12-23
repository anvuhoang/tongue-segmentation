"""Qualitative figure: images where the predicted box fails and the GT box rescues the same SDGSAM2 weights.

For each requested SM-Tongue test stem, one row (columns left to right):
  image | GT mask | prediction with the model's own box | prediction with the GT box
Boxes are drawn on the image columns (red = predicted box, green = GT box). Each panel is cropped around
the union of the two boxes (plus a margin) so that little beyond the tongue is shown (the SM images contain faces;
check the output before it leaves your machine).

Inference only (a few images). Example (Colab):
    python -u scripts/export_qualitative_box_failures.py --data-root /content/data \\
        --ckpt-file /content/drive/MyDrive/tongue-results/ckpt_base/base_rerun_biohit_seed2.pt \\
        --stems 000839 001029 001139 001968 \\
        --out /content/drive/MyDrive/tongue-results/qualitative_box_failures
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_per_image_failures import load_model
from scripts.diagnose_boundary_errors import predict_prob
from scripts.diagnose_prompt_bottleneck import BoxOverride
from scripts.run_phase2_sdg import keep_largest_cc
from src.data.sdg_dataset import SDGTongueDataset
from src.evaluation.metrics import compute_sample_metrics


def overlay(img: np.ndarray, mask: np.ndarray, color) -> np.ndarray:
    out = img.copy()
    c = np.array(color, dtype=np.float32)
    out[mask] = 0.55 * out[mask] + 0.45 * c
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/content/data")
    ap.add_argument("--dataset", default="sm")
    ap.add_argument("--ckpt-file", required=True)
    ap.add_argument("--stems", nargs="+", default=["000839", "001029", "001139", "001968"])
    ap.add_argument("--margin", type=float, default=0.15, help="crop margin as a fraction of the box union size")
    ap.add_argument("--out", default="outputs/qualitative_box_failures")
    ap.add_argument("--sam2-ckpt", default="checkpoints/sam2.1_hiera_small.pt")
    ap.add_argument("--sam2-cfg", default="configs/sam2.1/sam2.1_hiera_s.yaml")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model("sdgsam2", Path(args.ckpt_file), args, device)
    wrap = BoxOverride(model.auto_prompt)
    model.auto_prompt = wrap

    ds = SDGTongueDataset(args.data_root, args.dataset, "test", 1024, letterbox=True, augment=False)
    index = {ds.samples[i][0].stem: i for i in range(len(ds))}
    missing = [s for s in args.stems if s not in index]
    if missing:
        raise SystemExit(f"stems not in {args.dataset} test split: {missing}")

    fig, axes = plt.subplots(len(args.stems), 4, figsize=(12, 3.0 * len(args.stems)))
    axes = np.atleast_2d(axes)
    titles = ["Image + boxes", "Ground truth", "Own box", "GT box"]
    for r, stem in enumerate(args.stems):
        item = ds[index[stem]]
        gt = item["mask"][0].numpy() > 0.5
        size = gt.shape[0]
        x = item["image"][None].to(device)
        img = item["image"].permute(1, 2, 0).numpy()
        gt_box = (item["bbox"].float() / float(size))[None]
        wrap.gt_box = gt_box

        with torch.no_grad():
            wrap.mode = "pred"
            pred = keep_largest_cc(predict_prob(model, x) > 0.5)
            pbox = wrap.last_pred[0].cpu().numpy()
            wrap.mode = "gt"
            pred_gt = keep_largest_cc(predict_prob(model, x) > 0.5)
        d_pred = compute_sample_metrics(pred, gt)["dice"]
        d_gt = compute_sample_metrics(pred_gt, gt)["dice"]
        gbox = gt_box[0].numpy()

        allb = np.stack([pbox, gbox])
        x1, y1 = allb[:, 0].min() * size, allb[:, 1].min() * size
        x2, y2 = allb[:, 2].max() * size, allb[:, 3].max() * size
        mw, mh = (x2 - x1) * args.margin, (y2 - y1) * args.margin
        cx1, cy1 = int(max(x1 - mw, 0)), int(max(y1 - mh, 0))
        cx2, cy2 = int(min(x2 + mw, size)), int(min(y2 + mh, size))

        panels = [img, overlay(img, gt, (0.0, 0.8, 0.0)),
                  overlay(img, pred, (1.0, 0.1, 0.1)), overlay(img, pred_gt, (0.1, 0.4, 1.0))]
        for c, panel in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(np.clip(panel, 0, 1)[cy1:cy2, cx1:cx2])
            ax.set_xticks([])
            ax.set_yticks([])
            if c in (0, 2):
                ax.add_patch(Rectangle((pbox[0] * size - cx1, pbox[1] * size - cy1), (pbox[2] - pbox[0]) * size,
                                       (pbox[3] - pbox[1]) * size, fill=False, ec="red", lw=2))
            if c in (0, 3):
                ax.add_patch(Rectangle((gbox[0] * size - cx1, gbox[1] * size - cy1), (gbox[2] - gbox[0]) * size,
                                       (gbox[3] - gbox[1]) * size, fill=False, ec="lime", lw=2))
            if r == 0:
                ax.set_title(titles[c], fontsize=12)
        axes[r, 2].set_xlabel(f"Dice {d_pred:.3f}", fontsize=11, color="red")
        axes[r, 3].set_xlabel(f"Dice {d_gt:.3f}", fontsize=11, color="navy")
        axes[r, 0].set_ylabel(stem, fontsize=11)
        print(f"{stem}: own box Dice={d_pred:.4f} | GT box Dice={d_gt:.4f}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(out) + ".png", dpi=200)
    fig.savefig(str(out) + ".pdf")
    print("saved", str(out) + ".png")


if __name__ == "__main__":
    main()
