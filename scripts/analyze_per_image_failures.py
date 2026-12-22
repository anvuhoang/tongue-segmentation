"""Step 1 of the domain-gap diagnostic: per-image failure analysis (no training, no augmentation).

Loads BioHit-trained checkpoints (saved by run_domain_shift_diagnostic.py), evaluates every image of
SM-Tongue test (target) and BioHit test (in-domain control), and records per image:
  Dice / IoU / HD95 / precision / recall / predicted-vs-GT area, plus natural image features
  (brightness, contrast, saturation, sharpness, tongue colour/area/position/edge contact,
  GT-boundary contrast).
Then it reports Spearman correlations between Dice and each feature, compares the worst 10% of images
with the rest, and compares feature distributions between BioHit test and SM test.

Nothing is trained or written to the checkpoint folder. Only CSV files are written (no images,
so no faces are exported).

Usage (Colab):
    python scripts/analyze_per_image_failures.py \
        --models segformer sdgsam2 \
        --data-root /content/data \
        --ckpt-dir /content/drive/MyDrive/tongue-results/checkpoints \
        --out-dir /content/drive/MyDrive/tongue-results/perimage
"""
import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import spearmanr
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_phase1_baselines import build_segformer
from scripts.run_phase2_sdg import build_sam2_lora, keep_largest_cc
from src.data.sdg_dataset import SDGTongueDataset
from src.evaluation.metrics import compute_sample_metrics
from src.models.sdg_sam2 import SDGSAM2
from src.models.unet import UNet

FEATURE_SIZE = 512  # features are always computed at 512 so they are comparable across models/datasets

FEATURE_COLS = [
    "img_brightness", "img_contrast", "img_saturation", "img_sharpness",
    "tongue_brightness", "tongue_saturation", "tongue_redness",
    "tongue_vs_bg_contrast", "boundary_contrast",
    "tongue_area_ratio", "bbox_aspect", "centroid_x", "centroid_y",
    "touches_edge", "gt_components",
]


# --------------------------------------------------------------------------- features
def _valid_box(orig_w: int, orig_h: int, size: int):
    """Region of the letterboxed image that contains real pixels (no zero padding)."""
    scale = size / max(orig_w, orig_h)
    nw, nh = max(1, int(round(orig_w * scale))), max(1, int(round(orig_h * scale)))
    left, top = (size - nw) // 2, (size - nh) // 2
    return top, top + nh, left, left + nw


def _laplacian_var(gray: torch.Tensor) -> float:
    k = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=gray.dtype).view(1, 1, 3, 3)
    return float(F.conv2d(gray.view(1, 1, *gray.shape), k).var())


def _count_components(mask: np.ndarray) -> int:
    from scipy.ndimage import label
    return int(label(mask)[1])


def compute_features(img: torch.Tensor, mask: torch.Tensor, orig_size) -> Dict[str, float]:
    """img [3,S,S] in [0,1], mask [1,S,S] in {0,1}, both letterboxed. Padding is cropped away."""
    t, b, l, r = _valid_box(orig_size[0], orig_size[1], img.shape[-1])
    img = img[:, t:b, l:r]
    m = mask[0, t:b, l:r] > 0.5
    h, w = m.shape

    gray = 0.299 * img[0] + 0.587 * img[1] + 0.114 * img[2]
    mx, mn = img.max(0).values, img.min(0).values
    sat = (mx - mn) / mx.clamp(min=1e-6)

    feats = {
        "img_brightness": float(gray.mean()),
        "img_contrast": float(gray.std()),
        "img_saturation": float(sat.mean()),
        "img_sharpness": _laplacian_var(gray),
    }

    area = int(m.sum())
    if area == 0:
        feats.update({k: float("nan") for k in FEATURE_COLS if k not in feats})
        return feats

    bg = ~m
    tongue_rgb = img[:, m]
    feats["tongue_brightness"] = float(gray[m].mean())
    feats["tongue_saturation"] = float(sat[m].mean())
    feats["tongue_redness"] = float(tongue_rgb[0].mean() / tongue_rgb.sum(0).mean().clamp(min=1e-6) * 3.0)
    feats["tongue_vs_bg_contrast"] = float(abs(gray[m].mean() - gray[bg].mean())) if bg.any() else float("nan")

    # contrast across the GT boundary: gradient magnitude on boundary pixels
    gy = (gray[1:, :] - gray[:-1, :]).abs()[:, :-1]
    gx = (gray[:, 1:] - gray[:, :-1]).abs()[:-1, :]
    grad = gx + gy
    mm = m[:-1, :-1].numpy()
    er = torch.from_numpy(
        F.max_pool2d((~m).float().view(1, 1, h, w), 3, 1, 1).view(h, w).numpy() > 0
    )  # dilated background
    boundary = (m & er)[:-1, :-1]
    feats["boundary_contrast"] = float(grad[boundary].mean()) if boundary.any() else float("nan")

    ys, xs = np.where(mm)
    feats["tongue_area_ratio"] = area / float(h * w)
    feats["bbox_aspect"] = (xs.max() - xs.min() + 1) / float(ys.max() - ys.min() + 1)
    feats["centroid_x"] = float(xs.mean()) / w
    feats["centroid_y"] = float(ys.mean()) / h
    feats["touches_edge"] = float(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())
    feats["gt_components"] = float(_count_components(m.numpy()))
    return feats


# --------------------------------------------------------------------------- models
def load_model(name: str, ckpt_path: Path, args, device):
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if name == "unet":
        model = UNet(3, 1).to(device)
    elif name == "segformer":
        model = build_segformer(device).to(device)
    else:
        sam2_lora = build_sam2_lora(args.sam2_ckpt, args.sam2_cfg, 8, device)
        model = SDGSAM2(sam2_lora, use_freq=True, use_auto_prompt=True, use_boundary=True).to(device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state, strict=True)  # strict: fail loudly if architecture differs
    model.eval()
    return model


@torch.no_grad()
def predict(name: str, model, x: torch.Tensor, device, lcc: Optional[bool] = None) -> np.ndarray:
    """lcc=None keeps the historical behaviour (largest connected component for sdgsam2 only)."""
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    size = x.shape[-1]
    with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
        if name == "unet":
            logits = model(x)
        elif name == "segformer":
            logits = F.interpolate(model((x - mean) / std).logits, size=(size, size), mode="bilinear", align_corners=False)
        else:
            logits = model(x)["logits"]
            if logits.shape[-2:] != (size, size):
                logits = F.interpolate(logits, size=(size, size), mode="bilinear", align_corners=False)
    pred = (torch.sigmoid(logits.float()) > 0.5).cpu().numpy()[0, 0]
    use_lcc = (name == "sdgsam2") if lcc is None else lcc
    return keep_largest_cc(pred) if use_lcc else pred


def evaluate(name: str, model, data_root: str, dataset: str, device) -> pd.DataFrame:
    img_size = 1024 if name == "sdgsam2" else 512
    hd_scale = 0.5 if name == "sdgsam2" else 1.0  # report HD95 at 512 scale for every model
    ds = SDGTongueDataset(data_root, dataset, "test", img_size, letterbox=True, augment=False)
    ds_feat = SDGTongueDataset(data_root, dataset, "test", FEATURE_SIZE, letterbox=True, augment=False)

    rows: List[Dict] = []
    for i in tqdm(range(len(ds)), desc=f"[{name}|{dataset}] {len(ds)} imgs", leave=True, mininterval=2.0):
        item = ds[i]
        img_path = ds.samples[i][0]
        pred = predict(name, model, item["image"].unsqueeze(0).to(device), device)
        tgt = item["mask"][0].numpy() > 0.5

        met = compute_sample_metrics(pred, tgt)
        tp = float(np.logical_and(pred, tgt).sum())
        ps, ts = float(pred.sum()), float(tgt.sum())

        with Image.open(img_path) as im:
            orig_size = im.size
        fi = ds_feat[i]
        feats = compute_features(fi["image"], fi["mask"], orig_size)

        rows.append({
            "model": name, "dataset": dataset, "stem": img_path.stem,
            "dice": met["dice"], "iou": met["iou"], "hd95": met["hd95"] * hd_scale,
            "precision": tp / ps if ps > 0 else float("nan"),
            "recall": tp / ts if ts > 0 else float("nan"),
            "pred_over_gt_area": ps / ts if ts > 0 else float("nan"),
            **feats,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- analysis
def report(df: pd.DataFrame, out_dir: Path) -> None:
    summary_rows = []
    for name, g in df.groupby("model"):
        sm = g[g.dataset == "sm"]
        bio = g[g.dataset == "biohit"]
        print(f"\n{'=' * 70}\n{name}: sanity check (compare with earlier raw run)\n{'=' * 70}")
        for label, part in (("BioHit test", bio), ("SM test", sm)):
            print(f"{label:12s} n={len(part):4d}  Dice={part.dice.mean():.4f}  p5={part.dice.quantile(0.05):.4f}  "
                  f"median={part.dice.median():.4f}  HD95@512={part.hd95.mean():.2f}")

        # 1. Spearman: Dice vs each feature on SM test
        print(f"\n-- {name}: Spearman(Dice, feature) on SM test (|rho| sorted) --")
        corr = []
        for c in FEATURE_COLS:
            ok = sm[[c, "dice"]].dropna()
            if len(ok) > 10 and ok[c].nunique() > 1:
                rho, p = spearmanr(ok[c], ok["dice"])
                corr.append((c, rho, p))
        for c, rho, p in sorted(corr, key=lambda t: -abs(t[1])):
            print(f"  {c:24s} rho={rho:+.3f}  p={p:.2g}")
            summary_rows.append({"model": name, "analysis": "spearman_dice_vs_feature", "feature": c,
                                 "value": rho, "p": p})

        # 2. worst 10% vs the rest
        thr = sm.dice.quantile(0.10)
        worst, rest = sm[sm.dice <= thr], sm[sm.dice > thr]
        print(f"\n-- {name}: worst 10% of SM test (Dice <= {thr:.3f}, n={len(worst)}) vs rest, medians --")
        print(f"  {'feature':24s} {'worst10%':>10s} {'rest':>10s}")
        for c in FEATURE_COLS + ["precision", "recall", "pred_over_gt_area"]:
            wv, rv = worst[c].median(), rest[c].median()
            print(f"  {c:24s} {wv:10.4f} {rv:10.4f}")
            summary_rows.append({"model": name, "analysis": "worst10_vs_rest_median", "feature": c,
                                 "value": wv, "p": rv})

        # 3. dataset shift in the features themselves
        print(f"\n-- {name}: feature medians BioHit test vs SM test --")
        for c in FEATURE_COLS:
            print(f"  {c:24s} BioHit={bio[c].median():9.4f}  SM={sm[c].median():9.4f}")
            summary_rows.append({"model": name, "analysis": "feature_median_biohit_vs_sm", "feature": c,
                                 "value": bio[c].median(), "p": sm[c].median()})

        # 4. failure type
        print(f"\n-- {name}: failure type on SM test --")
        print(f"  precision<0.8 (over-segmentation): {(sm.precision < 0.8).mean():.1%}   "
              f"recall<0.8 (under-segmentation): {(sm.recall < 0.8).mean():.1%}   "
              f"Dice<0.5: {(sm.dice < 0.5).mean():.1%}")

        # worst 20 stems (names only, no images exported)
        w20 = sm.nsmallest(20, "dice")[["stem", "dice", "precision", "recall", "pred_over_gt_area"]]
        w20.to_csv(out_dir / f"worst20_sm_{name}.csv", index=False)
        print(f"\n  Worst 20 SM images: see {out_dir / f'worst20_sm_{name}.csv'} (open them locally, blur faces before sharing)")

    pd.DataFrame(summary_rows).to_csv(out_dir / "perimage_summary.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["segformer", "sdgsam2"], choices=["unet", "segformer", "sdgsam2"])
    ap.add_argument("--data-root", default="/content/data")
    ap.add_argument("--ckpt-dir", required=True, help="Folder with diag_{model}_biohit_seed0.pt (read only)")
    ap.add_argument("--out-dir", default="outputs/metrics/perimage")
    ap.add_argument("--sam2-ckpt", default="checkpoints/sam2.1_hiera_small.pt")
    ap.add_argument("--sam2-cfg", default="configs/sam2.1/sam2.1_hiera_s.yaml")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device} | out: {out_dir}")

    frames = []
    for mi, name in enumerate(args.models, 1):
        print(f"[{mi}/{len(args.models)}] loading {name} ...", flush=True)
        model = load_model(name, Path(args.ckpt_dir) / f"diag_{name}_biohit_seed0.pt", args, device)
        for di, dataset in enumerate(("sm", "biohit"), 1):
            print(f"  dataset {di}/2: {dataset}", flush=True)
            frames.append(evaluate(name, model, args.data_root, dataset, device))
            print(f"  done {name}|{dataset}: mean Dice={frames[-1].dice.mean():.4f}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df = pd.concat(frames, ignore_index=True)
    csv_path = out_dir / "perimage_metrics.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved per-image table: {csv_path}")
    report(df, out_dir)


if __name__ == "__main__":
    main()
