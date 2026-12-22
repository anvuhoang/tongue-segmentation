"""Can the catastrophic wrong-box failures be repaired at test time, without labels? (no training; checkpoint read only)

Finding (seed 1, SM): GT box lifts Dice 0.9345 -> 0.9777, almost all from ~13-24 images whose predicted box is far
off the tongue. Question: is the AutoPromptHead's *coarse mask* (same head, other output) still right on those images?
If yes, a box taken from the coarse mask (or chosen by agreement between the two boxes) repairs them with no labels.

Variants (only the box given to the SAM2 prompt encoder changes):
  pred          : box from the box MLP (normal model)
  coarse        : tight box around the largest connected component of the coarse mask (logit > 0)
  coarse_pad5   : same, enlarged 5 % per side
  agree         : pred box if IoU(pred box, coarse box) >= --agree-thr, else coarse_pad5 (label-free selector)
  gt            : oracle (diagnosis only)

Also logged per image: IoU between the two boxes (agree_iou) and the coarse mask's own Dice vs GT.
Outputs in --out-dir: box_source_per_image.csv, box_source_summary.csv.

Example (Colab):
    python -u scripts/probe_box_source.py --data-root /content/data --datasets sm \\
        --ckpt-file /content/drive/MyDrive/tongue-results/ckpt_base/base_rerun_biohit_seed1.pt \\
        --out-dir /content/drive/MyDrive/tongue-results/box_source_seed1
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import ndimage
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_per_image_failures import load_model
from scripts.analyze_undersegmentation import is_label_suspect
from scripts.diagnose_boundary_errors import predict_prob
from scripts.run_phase2_sdg import keep_largest_cc
from src.data.sdg_dataset import SDGTongueDataset
from src.evaluation.metrics import compute_sample_metrics

VARIANTS = ["pred", "coarse", "coarse_pad5", "agree", "gt"]


def coarse_box(logits: torch.Tensor):
    """logits [1,1,h,w] -> normalised [x1,y1,x2,y2] of the largest CC of logits>0, or None if empty."""
    m = (logits[0, 0] > 0).cpu().numpy()
    lab, n = ndimage.label(m)
    if n == 0:
        return None
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    m = lab == (int(np.argmax(sizes)) + 1)
    ys, xs = np.where(m)
    h, w = m.shape
    return torch.tensor([xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h], dtype=torch.float32)


def box_iou(a: torch.Tensor, b: torch.Tensor) -> float:
    iw = max(min(a[2], b[2]) - max(a[0], b[0]), 0.0)
    ih = max(min(a[3], b[3]) - max(a[1], b[1]), 0.0)
    inter = float(iw * ih)
    union = float((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / max(union, 1e-6)


def pad(b: torch.Tensor, p: float) -> torch.Tensor:
    w, h = b[2] - b[0], b[3] - b[1]
    return torch.stack([b[0] - p * w, b[1] - p * h, b[2] + p * w, b[3] + p * h])


class BoxSource(nn.Module):
    def __init__(self, inner: nn.Module, agree_thr: float) -> None:
        super().__init__()
        self.inner = inner
        self.agree_thr = agree_thr
        self.mode = "pred"
        self.gt_box = None
        self.last_pred = None
        self.last_coarse = None
        self.last_logits = None

    def forward(self, image_embed):
        coarse, boxes = self.inner(image_embed)
        self.last_pred = boxes[0].detach().cpu().clone()
        self.last_logits = coarse.detach()
        cb = coarse_box(coarse.detach())
        self.last_coarse = cb
        b = self.last_pred
        if self.mode == "gt":
            b = self.gt_box[0].cpu()
        elif cb is not None:
            if self.mode == "coarse":
                b = cb
            elif self.mode == "coarse_pad5":
                b = pad(cb, 0.05)
            elif self.mode == "agree" and box_iou(self.last_pred, cb) < self.agree_thr:
                b = pad(cb, 0.05)
        b = b.clamp(0.0, 1.0)[None].to(boxes.device).expand_as(boxes)
        return coarse, b


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["sm"])
    ap.add_argument("--data-root", default="/content/data")
    ap.add_argument("--ckpt-file", required=True)
    ap.add_argument("--out-dir", default="outputs/metrics/box_source")
    ap.add_argument("--agree-thr", type=float, default=0.5)
    ap.add_argument("--expert-max", type=int, default=300)
    ap.add_argument("--max-images", type=int, default=None, help="smoke test only")
    ap.add_argument("--sam2-ckpt", default="checkpoints/sam2.1_hiera_small.pt")
    ap.add_argument("--sam2-cfg", default="configs/sam2.1/sam2.1_hiera_s.yaml")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_model("sdgsam2", Path(args.ckpt_file), args, device)
    wrap = BoxSource(model.auto_prompt, args.agree_thr)
    model.auto_prompt = wrap

    rows = []
    for dataset in args.datasets:
        ds = SDGTongueDataset(args.data_root, dataset, "test", 1024, letterbox=True, augment=False)
        n = len(ds)
        if dataset == "expert":
            n = min(n, args.expert_max)
        if args.max_images is not None:
            n = min(n, args.max_images)
        for i in tqdm(range(n), desc=f"[box-source|{dataset}]"):
            item = ds[i]
            gt = item["mask"][0].numpy() > 0.5
            x = item["image"][None].to(device)
            wrap.gt_box = (item["bbox"].float() / float(gt.shape[0]))[None]
            suspect = is_label_suspect(gt)
            n_gt = max(int(gt.sum()), 1)
            extra = None
            for v in VARIANTS:
                wrap.mode = v
                pred = keep_largest_cc(predict_prob(model, x) > 0.5)
                if extra is None:  # same image for all variants: coarse info is identical
                    cb = wrap.last_coarse
                    cm = torch.nn.functional.interpolate(wrap.last_logits, size=gt.shape, mode="bilinear",
                                                         align_corners=False)[0, 0].cpu().numpy() > 0
                    extra = {"agree_iou": box_iou(wrap.last_pred, cb) if cb is not None else 0.0,
                             "coarse_dice": compute_sample_metrics(cm, gt)["dice"]}
                met = compute_sample_metrics(pred, gt)
                rows.append({"dataset": dataset, "stem": item["stem"], "variant": v, "label_suspect": suspect,
                             "dice": met["dice"], "hd95": met["hd95"], "area_ratio": float(pred.sum()) / n_gt, **extra})

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "box_source_per_image.csv", index=False)
    base = df[df.variant == "pred"].set_index(["dataset", "stem"])
    fail = set(base.index[base.dice < 0.5])
    df["fail"] = [(d, s) in fail for d, s in zip(df.dataset, df.stem)]
    parts = []
    for d in df.dataset.unique():
        for name, sel in (("all", slice(None)), ("pred_fail(<0.5)", True), ("others", False)):
            g = df[df.dataset == d]
            if name != "all":
                g = g[g.fail == sel]
            s = g.groupby("variant", sort=False).agg(n=("dice", "size"), dice=("dice", "mean"), p5=("dice", lambda v: v.quantile(0.05)),
                                                    hd95=("hd95", "mean"), coarse_dice=("coarse_dice", "mean")).reset_index()
            s.insert(0, "subset", name)
            s.insert(0, "dataset", d)
            parts.append(s)
    summary = pd.concat(parts, ignore_index=True)
    summary.to_csv(out_dir / "box_source_summary.csv", index=False)

    print()
    for (d, sub), g in summary.groupby(["dataset", "subset"], sort=False):
        print(f"=== {d} [{sub}] n={int(g.n.iloc[0])}   (coarse mask alone: Dice {g.coarse_dice.iloc[0]:.4f})")
        for r in g.itertuples():
            print(f"  {r.variant:<12} Dice {r.dice:.4f}  p5 {r.p5:.4f}  HD95 {r.hd95:6.1f}")
    b = df[df.variant == "pred"]
    print("\nagree_iou (pred box vs coarse box), mean:  pred-failures "
          f"{b[b.fail].agree_iou.mean():.3f}   others {b[~b.fail].agree_iou.mean():.3f}   (label-free selector works if these differ)")
    print("\nHow to read: coarse/agree >> pred on the pred-fail group and ~= pred on others -> label-free box repair works.\n"
          "coarse_dice low on pred-fail -> the coarse mask is wrong there too; stop, the fix must be at training time.")


if __name__ == "__main__":
    main()
