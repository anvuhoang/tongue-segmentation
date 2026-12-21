"""What kind of error does SDGSAM2 make on SM-Tongue? Decides the next mechanism (no training).

For every test image of each dataset (BioHit = source control, SM / Expert = targets), using the BioHit-trained
SDGSAM2 checkpoint (diag_sdgsam2_biohit_seed0.pt, read only):

  1. over / under segmentation: pred area / GT area, false-positive and false-negative pixels as a share of GT,
     and where they lie (top / bottom half of the GT box: root vs tip side);
  2. polar error by direction: from the GT centroid, the outermost radius of pred and GT along 64 rays,
     signed error dr = (r_pred - r_gt) / mean r_gt, averaged over 8 sectors (right, down-right, down = tip, ...);
  3. contour spectrum bias: Fourier coefficients (orders 0..8) of r(theta) for pred and GT, difference / a0_gt.
     A bias that has the same sign on most images is systematic (fixable label-free); random sign is not;
  4. threshold sweep 0.2..0.8: Dice of one global threshold per dataset, and the per-image oracle threshold;
  5. GT shape statistics per dataset (area share, box aspect h/w): a different annotation protocol shows here
     even without a model;
  6. overlays of the worst images (optional, --overlays N): crop around the tongue, everything outside the
     dilated GT|pred region is blurred, green = GT, red = prediction.

Label-suspect GT (touches the border or covers > 40% of the frame) is flagged and reported separately.

PRIVACY: overlays may still show lips / skin. They are written to --out-dir only (put it on your private Drive).
Never commit or upload them; describe what you see in words.

Outputs: boundary_diag_per_image.csv, boundary_diag_summary.csv, boundary_polar_<dataset>.npy (+ overlays/).

Example (Colab):
    python -u scripts/diagnose_boundary_errors.py --data-root /content/data \\
        --ckpt-dir /content/drive/MyDrive/tongue-results/checkpoints \\
        --out-dir /content/drive/MyDrive/tongue-results/boundary_diag --overlays 15
"""
import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter
from scipy import ndimage
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_per_image_failures import load_model
from scripts.analyze_undersegmentation import is_label_suspect
from scripts.run_phase2_sdg import keep_largest_cc
from src.data.sdg_dataset import SDGTongueDataset
from src.evaluation.metrics import compute_sample_metrics
from src.models.spectral_shape import mask_centroid, mask_polar_radius, radius_to_coeffs

THRESHOLDS = [0.2, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8]
SECTORS = ["right", "down_right", "down_tip", "down_left", "left", "up_left", "up_root", "up_right"]
N_ANGLES = 64
K = 8


def dice(p: np.ndarray, t: np.ndarray) -> float:
    s = p.sum() + t.sum()
    return 1.0 if s == 0 else float(2.0 * (p & t).sum() / s)


@torch.no_grad()
def predict_prob(model, x: torch.Tensor) -> np.ndarray:
    with torch.amp.autocast("cuda", enabled=x.device.type == "cuda"):
        logits = model(x)["logits"]
    if logits.shape[-2:] != x.shape[-2:]:
        logits = F.interpolate(logits.float(), size=x.shape[-2:], mode="bilinear", align_corners=False)
    return torch.sigmoid(logits.float())[0, 0].cpu().numpy()


@torch.no_grad()
def polar(pred: np.ndarray, gt: np.ndarray, device) -> Dict[str, np.ndarray]:
    """Radii of pred and GT along the same rays from the GT centroid, plus their Fourier coefficients."""
    m = torch.from_numpy(np.stack([gt, pred]).astype(np.float32))[:, None].to(device)
    center = mask_centroid(m[:1]).repeat(2, 1)
    r = mask_polar_radius(m, center, N_ANGLES)  # [2, N]: GT, pred
    c = radius_to_coeffs(r, K)  # [2, 2K+1]
    return {"r_gt": r[0].cpu().numpy(), "r_pred": r[1].cpu().numpy(), "c_gt": c[0].cpu().numpy(),
            "c_pred": c[1].cpu().numpy()}


def half_split(region: np.ndarray, gt: np.ndarray) -> float:
    """Share of `region` pixels in the top (root-side) half of the GT box; nan if empty."""
    if region.sum() == 0 or gt.sum() == 0:
        return float("nan")
    ys = np.where(gt)[0]
    cy = (ys.min() + ys.max()) / 2.0
    return float((np.where(region)[0] < cy).mean())


def save_overlay(img: np.ndarray, gt: np.ndarray, pred: np.ndarray, path: Path) -> None:
    """Crop around GT|pred, blur everything outside the dilated union, draw contours (green GT, red pred)."""
    union = gt | pred
    if union.sum() == 0:
        return
    h, w = gt.shape
    ys, xs = np.where(union)
    pad = int(0.12 * max(ys.max() - ys.min(), xs.max() - xs.min())) + 8
    y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + pad)
    x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + pad)
    rgb = (img * 255).astype(np.uint8)
    blurred = np.asarray(Image.fromarray(rgb).filter(ImageFilter.GaussianBlur(25)))
    keep = ndimage.binary_dilation(union, iterations=max(4, pad // 3))
    out = np.where(keep[..., None], rgb, blurred).copy()
    for m, color in ((gt, (0, 255, 0)), (pred, (255, 0, 0))):
        edge = m ^ ndimage.binary_erosion(m, iterations=2)
        out[edge] = color
    crop = Image.fromarray(out[y0:y1, x0:x1])
    crop.thumbnail((512, 512))
    crop.save(path)


def summarise(df: pd.DataFrame, polar_dr: Dict[str, np.ndarray], polar_dc: Dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for d, g in df.groupby("dataset", sort=False):
        for subset, h in (("all", g), ("clean", g[~g.label_suspect & (g.dice_t50 >= 0.5)])):
            r = {"dataset": d, "subset": subset, "n": len(h), "dice": h.dice_t50.mean(),
                 "hd95": h.hd95.mean(), "area_ratio_median": h.area_ratio.median(),
                 "fp_frac_mean": h.fp_frac.mean(), "fn_frac_mean": h.fn_frac.mean(),
                 "share_under(area<0.97)": (h.area_ratio < 0.97).mean(),
                 "share_over(area>1.03)": (h.area_ratio > 1.03).mean(),
                 "fn_in_top_half": h.fn_top.mean(), "fp_in_top_half": h.fp_top.mean(),
                 "gt_area_frac": h.gt_area_frac.mean(), "gt_aspect_hw": h.gt_aspect_hw.median(),
                 "pred_aspect_hw": h.pred_aspect_hw.median()}
            for t in THRESHOLDS:
                r[f"dice_t{int(t * 100)}"] = h[f"dice_t{int(t * 100)}"].mean()
            r["dice_oracle_thr"] = h[[f"dice_t{int(t * 100)}" for t in THRESHOLDS]].max(axis=1).mean()
            idx = h.index.to_numpy()
            dr, dc = polar_dr[d][idx], polar_dc[d][idx]
            # roll by half a sector so sector j is centred on j*45 deg (0 = right, 90 = down/tip; y points down)
            sec = np.roll(dr, dr.shape[1] // 16, axis=1).reshape(len(dr), 8, -1).mean(axis=-1)  # [n, 8 sectors]
            for j, s in enumerate(SECTORS):
                r[f"dr_{s}"] = sec[:, j].mean()
                r[f"dr_{s}_neg_share"] = (sec[:, j] < 0).mean()
            for o in range(K + 1):
                # bias = |mean difference vector|, spread = mean |difference|; bias/spread near 1 -> systematic
                vec = dc[:, [0]] if o == 0 else dc[:, [o, K + o]]
                r[f"dcoef_o{o}_bias"] = float(np.linalg.norm(vec.mean(axis=0)))
                r[f"dcoef_o{o}_spread"] = float(np.linalg.norm(vec, axis=1).mean())
            r["d_a0_signed"] = float(dc[:, 0].mean())
            rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["sm", "biohit", "expert"])
    ap.add_argument("--data-root", default="/content/data")
    ap.add_argument("--ckpt-dir", required=True, help="Folder with diag_sdgsam2_biohit_seed0.pt (read only)")
    ap.add_argument("--out-dir", default="outputs/metrics/boundary_diag")
    ap.add_argument("--overlays", type=int, default=0, help="Save the N worst images per target dataset (private!)")
    ap.add_argument("--overlay-stems", nargs="+", default=None,
                    help="Only save private overlays for these image stems (skips the statistics)")
    ap.add_argument("--max-images",type=int, default=None, help="smoke test only")
    ap.add_argument("--sam2-ckpt", default="checkpoints/sam2.1_hiera_small.pt")
    ap.add_argument("--sam2-cfg", default="configs/sam2.1/sam2.1_hiera_s.yaml")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_model("sdgsam2", Path(args.ckpt_dir) / "diag_sdgsam2_biohit_seed0.pt", args, device)

    if args.overlay_stems:
        # quick mode: only private overlays for the named images, no statistics
        ov = out_dir / "overlays_private"
        ov.mkdir(exist_ok=True)
        wanted = set(args.overlay_stems)
        for dataset in args.datasets:
            ds = SDGTongueDataset(args.data_root, dataset, "test", 1024, letterbox=True, augment=False)
            for i, (img_path, _) in enumerate(ds.samples):
                if img_path.stem not in wanted:
                    continue
                item = ds[i]
                gt = item["mask"][0].numpy() > 0.5
                pred = keep_largest_cc(predict_prob(model, item["image"][None].to(device)) > 0.5)
                img = item["image"].permute(1, 2, 0).numpy()
                save_overlay(img, gt, pred, ov / f"{dataset}_{item['stem']}_dice{dice(pred, gt):.2f}.png")
                print("saved", dataset, item["stem"])
        print(f"\nOverlays (PRIVATE, do not commit/upload): {ov}")
        return

    rows: List[Dict] = []
    polar_dr: Dict[str, np.ndarray] = {}
    polar_dc: Dict[str, np.ndarray] = {}
    for dataset in args.datasets:
        ds = SDGTongueDataset(args.data_root, dataset, "test", 1024, letterbox=True, augment=False)
        n = len(ds) if args.max_images is None else min(len(ds), args.max_images)
        drs, dcs = [], []
        for i in tqdm(range(n), desc=f"[boundary|{dataset}]"):
            item = ds[i]
            gt = item["mask"][0].numpy() > 0.5
            prob = predict_prob(model, item["image"][None].to(device))
            pred = keep_largest_cc(prob > 0.5)
            met = compute_sample_metrics(pred, gt)
            n_gt = max(int(gt.sum()), 1)
            fp, fn = pred & ~gt, gt & ~pred
            row = {"dataset": dataset, "stem": item["stem"], "label_suspect": is_label_suspect(gt),
                   "dice_t50": met["dice"], "hd95": met["hd95"], "area_ratio": float(pred.sum()) / n_gt,
                   "fp_frac": float(fp.sum()) / n_gt, "fn_frac": float(fn.sum()) / n_gt,
                   "fp_top": half_split(fp, gt), "fn_top": half_split(fn, gt), "gt_area_frac": float(gt.mean())}
            for name, m in (("gt", gt), ("pred", pred)):
                if m.sum():
                    ys, xs = np.where(m)
                    row[f"{name}_aspect_hw"] = (ys.max() - ys.min() + 1) / (xs.max() - xs.min() + 1)
                else:
                    row[f"{name}_aspect_hw"] = float("nan")
            for t in THRESHOLDS:
                p = prob > t
                row[f"dice_t{int(t * 100)}"] = dice(keep_largest_cc(p) if p.any() else p, gt)
            pol = polar(pred, gt, device)
            a0 = max(float(pol["c_gt"][0]), 1e-3)
            drs.append((pol["r_pred"] - pol["r_gt"]) / a0)
            dcs.append((pol["c_pred"] - pol["c_gt"]) / a0)
            rows.append(row)
        polar_dr[dataset], polar_dc[dataset] = np.stack(drs), np.stack(dcs)
        np.save(out_dir / f"boundary_polar_{dataset}.npy", polar_dr[dataset])

    df = pd.DataFrame(rows)
    # per-dataset polar arrays are indexed by position inside the dataset
    df["_pos"] = df.groupby("dataset").cumcount()
    df.to_csv(out_dir / "boundary_diag_per_image.csv", index=False)
    parts = []
    for d in df.dataset.unique():
        g = df[df.dataset == d].set_index("_pos", drop=False)  # index = row of the polar arrays
        parts.append(summarise(g, polar_dr, polar_dc))
    summary = pd.concat(parts, ignore_index=True)
    summary.to_csv(out_dir / "boundary_diag_summary.csv", index=False)

    pd.set_option("display.width", 200)
    for _, r in summary.iterrows():
        print(f"\n=== {r.dataset} [{r.subset}] n={r.n}  Dice={r.dice:.4f}  HD95={r.hd95:.1f}")
        print(f"  area pred/GT median={r.area_ratio_median:.3f}  under(<0.97)={r['share_under(area<0.97)']:.2f}  "
              f"over(>1.03)={r['share_over(area>1.03)']:.2f}  FP={r.fp_frac_mean:.3f}  FN={r.fn_frac_mean:.3f}")
        print(f"  FN in top(root) half={r.fn_in_top_half:.2f}  FP in top half={r.fp_in_top_half:.2f}  "
              f"GT area={r.gt_area_frac:.3f}  aspect h/w GT={r.gt_aspect_hw:.3f} pred={r.pred_aspect_hw:.3f}")
        print("  threshold sweep: " + "  ".join(f"{t:.2f}:{r[f'dice_t{int(t * 100)}']:.4f}" for t in THRESHOLDS)
              + f"  | per-image oracle {r.dice_oracle_thr:.4f}")
        print("  polar dr (mean, share<0): " + "  ".join(
            f"{s}={r[f'dr_{s}']:+.3f}({r[f'dr_{s}_neg_share']:.2f})" for s in SECTORS))
        print(f"  radius a0 signed (pred-GT)/a0 = {r.d_a0_signed:+.3f};  spectrum bias/spread by order: " + "  ".join(
            f"o{o}={r[f'dcoef_o{o}_bias']:.3f}/{r[f'dcoef_o{o}_spread']:.3f}" for o in range(K + 1)))

    if args.overlays > 0:
        ov = out_dir / "overlays_private"
        ov.mkdir(exist_ok=True)
        for dataset in args.datasets:
            if dataset == "biohit":
                continue
            ds = SDGTongueDataset(args.data_root, dataset, "test", 1024, letterbox=True, augment=False)
            worst = df[df.dataset == dataset].nsmallest(args.overlays, "dice_t50")
            for _, w in worst.iterrows():
                item = ds[int(w["_pos"])]
                gt = item["mask"][0].numpy() > 0.5
                pred = keep_largest_cc(predict_prob(model, item["image"][None].to(device)) > 0.5)
                img = item["image"].permute(1, 2, 0).numpy()
                save_overlay(img, gt, pred, ov / f"{dataset}_{w['stem']}_dice{w['dice_t50']:.2f}.png")
        print(f"\nOverlays (PRIVATE, do not commit/upload): {ov}")

    print(
        "\nHow to read:\n"
        "  area median < 1 and FN >> FP           -> systematic under-segmentation (annotation protocol / boundary).\n"
        "  dr in one sector negative on most imgs -> the model always misses the same side (e.g. up_root, down_tip).\n"
        "  order bias/spread close to 1 (and big) -> systematic shape bias: label-free spectral calibration can fix it.\n"
        "  best global threshold >> Dice at 0.50  -> stability-based threshold selection is worth building.\n"
        "  GT aspect/area differs between domains  -> annotation protocol shift, not a style problem.\n"
        "  clean subset >> all                     -> the gap is mostly catastrophic or label-suspect images."
    )


if __name__ == "__main__":
    main()
