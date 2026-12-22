"""Is the prompt-free gap a *prompt* problem? (no training; BioHit-trained SDGSAM2 checkpoint, read only)

Facts so far (BioHit -> SM): box = whole image 0.917, box from AutoPromptHead 0.957, GT box 0.985 (SAM2+LoRA).
This script tests, with the *same* SDGSAM2 weights, where the 0.957 -> 0.985 gap sits:

  variants (only the box handed to the SAM2 prompt encoder changes; weights and image are untouched):
    pred      : box from the AutoPromptHead (the normal model)
    gt        : ground-truth box (oracle, diagnosis only)
    pad5/10/20: predicted box enlarged by 5/10/20 % of its width/height on every side
    gt_top    : predicted box, but only the TOP edge replaced by the GT top edge (is the root clipped?)

  per image: Dice, HD95, FN in the top half, signed box-edge errors (pred - GT, in GT box size units;
  dt > 0 means the predicted top edge is BELOW the true one = root clipped), share of GT pixels that lie
  outside the predicted box, and the contour-spectrum error per order (bias / spread, as in
  diagnose_boundary_errors.py) so the error can be read in the two-spectra language: low orders (centre, extent,
  coarse shape) vs high orders (boundary detail).

Outputs: prompt_diag_per_image.csv, prompt_diag_summary.csv, prompt_diag_box.csv.
Example (Colab):
    python -u scripts/diagnose_prompt_bottleneck.py --data-root /content/data \\
        --ckpt-dir /content/drive/MyDrive/tongue-results/checkpoints \\
        --out-dir /content/drive/MyDrive/tongue-results/prompt_diag
"""
import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_per_image_failures import load_model
from scripts.analyze_undersegmentation import is_label_suspect
from scripts.diagnose_boundary_errors import K, polar, predict_prob
from scripts.run_phase2_sdg import keep_largest_cc
from src.data.sdg_dataset import SDGTongueDataset
from src.evaluation.metrics import compute_sample_metrics

VARIANTS = ["pred", "gt", "pad5", "pad10", "pad20", "gt_top"]
PAD = {"pad5": 0.05, "pad10": 0.10, "pad20": 0.20}


class BoxOverride(nn.Module):
    """Wraps the AutoPromptHead: same coarse mask, but the box can be replaced / enlarged."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner
        self.mode = "pred"
        self.gt_box = None  # [1, 4] normalised x1 y1 x2 y2
        self.last_pred = None

    def forward(self, image_embed):
        coarse, boxes = self.inner(image_embed)
        self.last_pred = boxes.detach().clone()
        b = boxes
        if self.mode == "gt":
            b = self.gt_box.to(boxes.device).expand_as(boxes)
        elif self.mode in PAD:
            w = (boxes[:, 2] - boxes[:, 0]).clamp(min=1e-4)
            h = (boxes[:, 3] - boxes[:, 1]).clamp(min=1e-4)
            p = PAD[self.mode]
            b = torch.stack([boxes[:, 0] - p * w, boxes[:, 1] - p * h, boxes[:, 2] + p * w, boxes[:, 3] + p * h], -1)
        elif self.mode == "gt_top":
            b = boxes.clone()
            b[:, 1] = self.gt_box.to(boxes.device)[:, 1]
        return coarse, b.clamp(0.0, 1.0)


def fn_top_frac(fn: np.ndarray, gt: np.ndarray) -> float:
    if gt.sum() == 0:
        return float("nan")
    ys = np.where(gt)[0]
    cy = (ys.min() + ys.max()) / 2.0
    return float(fn[: int(cy)].sum()) / float(gt.sum())


def box_stats(pred_box: np.ndarray, gt_box: np.ndarray, gt: np.ndarray, size: int) -> Dict[str, float]:
    """pred_box / gt_box: normalised [x1, y1, x2, y2]."""
    gw, gh = max(gt_box[2] - gt_box[0], 1e-4), max(gt_box[3] - gt_box[1], 1e-4)
    ix1, iy1 = max(pred_box[0], gt_box[0]), max(pred_box[1], gt_box[1])
    ix2, iy2 = min(pred_box[2], gt_box[2]), min(pred_box[3], gt_box[3])
    inter = max(ix2 - ix1, 0) * max(iy2 - iy1, 0)
    union = (pred_box[2] - pred_box[0]) * (pred_box[3] - pred_box[1]) + gw * gh - inter
    x1, y1, x2, y2 = [int(round(v * size)) for v in pred_box]
    inside = np.zeros_like(gt)
    inside[max(y1, 0): max(y2, 0), max(x1, 0): max(x2, 0)] = True
    out = gt & ~inside
    n = max(int(gt.sum()), 1)
    top_out = gt[: max(y1, 0)].sum()  # GT pixels above the predicted top edge
    return {"box_iou": float(inter / max(union, 1e-6)),
            "d_left": float((pred_box[0] - gt_box[0]) / gw), "d_top": float((pred_box[1] - gt_box[1]) / gh),
            "d_right": float((pred_box[2] - gt_box[2]) / gw), "d_bottom": float((pred_box[3] - gt_box[3]) / gh),
            "gt_outside_box": float(out.sum()) / n, "gt_above_top": float(top_out) / n}


def order_vectors(dc: np.ndarray) -> Dict[int, np.ndarray]:
    """dc [N, 2K+1] = [a0, alpha_1..K, beta_1..K] -> {order: [N, 1 or 2]}."""
    vecs = {0: dc[:, :1]}
    for o in range(1, K + 1):
        vecs[o] = dc[:, [o, K + o]]
    return vecs


def summarise(df: pd.DataFrame, dcs: Dict[str, np.ndarray], variants: List[str]) -> pd.DataFrame:
    rows = []
    for v in variants:
        g = df[df.variant == v]
        if g.empty:
            continue
        r = {"variant": v, "n": len(g), "dice": g.dice.mean(), "dice_p5": g.dice.quantile(0.05),
             "hd95": g.hd95.mean(), "fn_top": g.fn_top.mean(), "area_ratio_median": g.area_ratio.median()}
        dc = dcs[v][g["_pos"].to_numpy()]
        for o, vec in order_vectors(dc).items():
            r[f"o{o}_bias"] = float(np.linalg.norm(vec.mean(0)))
            r[f"o{o}_spread"] = float(np.linalg.norm(vec, axis=1).mean())
        rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["sm", "biohit", "expert"])
    ap.add_argument("--data-root", default="/content/data")
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--ckpt-file", default=None, help="explicit checkpoint (overrides --ckpt-dir), e.g. .../ckpt_base/base_rerun_biohit_seed1.pt")
    ap.add_argument("--out-dir", default="outputs/metrics/prompt_diag")
    ap.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    ap.add_argument("--expert-max", type=int, default=300)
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
    wrap = BoxOverride(model.auto_prompt)
    model.auto_prompt = wrap
    variants = list(args.variants)
    if "pred" not in variants:
        variants = ["pred"] + variants

    rows, box_rows = [], []
    dcs: Dict[str, Dict[str, List[np.ndarray]]] = {v: {} for v in variants}
    for dataset in args.datasets:
        ds = SDGTongueDataset(args.data_root, dataset, "test", 1024, letterbox=True, augment=False)
        n = len(ds)
        if dataset == "expert":
            n = min(n, args.expert_max)
        if args.max_images is not None:
            n = min(n, args.max_images)
        for v in variants:
            dcs[v][dataset] = []
        for i in tqdm(range(n), desc=f"[prompt|{dataset}]"):
            item = ds[i]
            gt = item["mask"][0].numpy() > 0.5
            x = item["image"][None].to(device)
            size = gt.shape[0]
            gt_box = (item["bbox"].float() / float(size))[None]
            wrap.gt_box = gt_box
            suspect = is_label_suspect(gt)
            n_gt = max(int(gt.sum()), 1)
            for v in variants:
                wrap.mode = v
                pred = keep_largest_cc(predict_prob(model, x) > 0.5)
                if v == "pred":
                    bs = box_stats(wrap.last_pred[0].cpu().numpy(), gt_box[0].numpy(), gt, size)
                    box_rows.append({"dataset": dataset, "stem": item["stem"], "label_suspect": suspect, **bs})
                met = compute_sample_metrics(pred, gt)
                rows.append({"dataset": dataset, "stem": item["stem"], "variant": v, "label_suspect": suspect,
                             "dice": met["dice"], "hd95": met["hd95"], "area_ratio": float(pred.sum()) / n_gt,
                             "fn_top": fn_top_frac(gt & ~pred, gt)})
                pol = polar(pred, gt, device)
                a0 = max(float(pol["c_gt"][0]), 1e-3)
                dcs[v][dataset].append((pol["c_pred"] - pol["c_gt"]) / a0)

    df = pd.DataFrame(rows)
    df["_pos"] = df.groupby(["dataset", "variant"]).cumcount()
    df.to_csv(out_dir / "prompt_diag_per_image.csv", index=False)
    bdf = pd.DataFrame(box_rows)
    bdf.to_csv(out_dir / "prompt_diag_box.csv", index=False)

    base = df[df.variant == "pred"].set_index(["dataset", "stem"])
    clean_keys = set(base.index[(~base.label_suspect) & (base.dice >= 0.5)])
    df["clean"] = [(d, s) in clean_keys for d, s in zip(df.dataset, df.stem)]
    parts = []
    for d in df.dataset.unique():
        for subset in ("all", "clean"):
            g = df[(df.dataset == d) & ((df.clean) if subset == "clean" else True)]
            dc_d = {v: np.stack(dcs[v][d]) for v in variants}
            s = summarise(g, dc_d, variants)
            s.insert(0, "subset", subset)
            s.insert(0, "dataset", d)
            parts.append(s)
    summary = pd.concat(parts, ignore_index=True)
    summary.to_csv(out_dir / "prompt_diag_summary.csv", index=False)

    print()
    for (d, subset), g in summary.groupby(["dataset", "subset"], sort=False):
        print(f"=== {d} [{subset}] n={int(g.n.iloc[0])}")
        print(f"  {'variant':<8} {'Dice':>7} {'p5':>7} {'HD95':>6} {'FN_top':>7} {'area':>6} | "
              "bias/spread by contour order: " + "  ".join(f"o{o}" for o in range(5)))
        for r in g.itertuples():
            orders = "  ".join(f"{getattr(r, f'o{o}_bias'):.3f}/{getattr(r, f'o{o}_spread'):.3f}" for o in range(5))
            print(f"  {r.variant:<8} {r.dice:7.4f} {r.dice_p5:7.4f} {r.hd95:6.1f} {r.fn_top:7.3f} "
                  f"{r.area_ratio_median:6.3f} | {orders}")
    print("\n=== predicted box vs GT box (pred - GT, in GT-box size; d_top > 0: predicted top is BELOW the true top)")
    for d, g in bdf.groupby("dataset", sort=False):
        c = g[~g.label_suspect]
        print(f"  {d:<7} n={len(g):4d}  IoU={g.box_iou.mean():.3f}  d_left={c.d_left.mean():+.3f}  d_top={c.d_top.mean():+.3f}  "
              f"d_right={c.d_right.mean():+.3f}  d_bottom={c.d_bottom.mean():+.3f}  "
              f"GT outside box={c.gt_outside_box.mean():.4f}  GT above top edge={c.gt_above_top.mean():.4f}  "
              f"share(outside>1%)={(c.gt_outside_box > 0.01).mean():.2f}")
    # does the clipped share predict the Dice loss? (pred variant, clean images)
    m = bdf.merge(base.reset_index()[["dataset", "stem", "dice"]], on=["dataset", "stem"])
    m = m[~m.label_suspect]
    for d, g in m.groupby("dataset", sort=False):
        if len(g) > 5:
            print(f"  corr(GT outside box, 1-Dice) on {d}: {np.corrcoef(g.gt_outside_box, 1 - g.dice)[0, 1]:+.3f}")

    print(
        "\nHow to read:\n"
        "  gt >> pred in Dice (SM ~0.985 vs ~0.957)   -> the box is the bottleneck, not the segmenter.\n"
        "  gt_top ~ gt                                -> the TOP edge (the shadowed root) explains the gap.\n"
        "  pad10/pad20 > pred                         -> cheap fix: a recall-biased box (loss / margin).\n"
        "  d_top clearly > 0 and GT-above-top > 0     -> the predicted box clips the root.\n"
        "  o1-o3 bias shrinks with the GT box         -> the low-order contour error IS the prompt error.\n"
        "  gt ~ pred                                  -> the bottleneck is not the box; stop this direction."
    )


if __name__ == "__main__":
    main()
