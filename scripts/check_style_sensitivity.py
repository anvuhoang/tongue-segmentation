"""Does style-induced prediction disagreement point at the model's errors? (no training)

Gate check for the "style-sensitivity" mechanism. For every test image we create K
style variants by swapping the low-frequency FFT amplitude with reference images
(phase, i.e. geometry, is kept), run the frozen BioHit-trained checkpoint on the
original and on every variant, and measure:

  * pixel level : does the disagreement map (std of probabilities across variants)
                  rank error pixels (pred XOR GT) above correct pixels? -> AUROC,
                  plus how many error pixels fall in the "flipped" region.
                  Computed inside a band around pred U GT so the huge, trivially
                  correct background does not inflate the score.
  * image level : Spearman(mean disagreement, 1 - Dice) across images.
  * validity    : correlation between original and variant images, so we know the
                  variants are style changes and not destroyed images.

Predictions are thresholded at 0.5 without largest-connected-component for every
model, so probabilities and errors come from the same map.

Output (stems only, no images): style_sensitivity_per_image.csv,
style_sensitivity_summary.csv.

Example (Colab):
    python scripts/check_style_sensitivity.py --models sdgsam2 segformer \
        --data-root /content/data \
        --ckpt-dir /content/drive/MyDrive/tongue-results/checkpoints \
        --out-dir /content/drive/MyDrive/tongue-results/perimage
"""
import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation
from scipy.stats import spearmanr
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_per_image_failures import load_model
from scripts.analyze_undersegmentation import is_label_suspect
from src.data.sdg_dataset import SDGTongueDataset

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- style variants
def amplitude_swap(x: torch.Tensor, refs: torch.Tensor, lam: float, low_freq_ratio: float = 0.15) -> torch.Tensor:
    """x [3,H,W], refs [K,3,H,W] in [0,1] -> [K,3,H,W].

    Same operation as training-time fft_amplitude_mix, but with a fixed strength and an
    explicit reference so the variants are reproducible.
    """
    _, h, w = x.shape
    fx = torch.fft.fftshift(torch.fft.fft2(x.float()), dim=(-2, -1))
    fr = torch.fft.fftshift(torch.fft.fft2(refs.float()), dim=(-2, -1))
    amp_x, pha_x = fx.abs(), fx.angle()
    amp_r = fr.abs()

    cy, cx = h // 2, w // 2
    rh, rw = max(1, int(h * low_freq_ratio * 0.5)), max(1, int(w * low_freq_ratio * 0.5))
    mask = torch.zeros((1, 1, h, w), device=x.device)
    mask[..., cy - rh: cy + rh, cx - rw: cx + rw] = 1.0

    amp_mix = amp_x.unsqueeze(0) * (1 - lam * mask) + amp_r * (lam * mask)
    out = torch.fft.ifft2(torch.fft.ifftshift(torch.polar(amp_mix, pha_x.unsqueeze(0).expand_as(amp_mix)), dim=(-2, -1))).real
    return out.clamp(0, 1)


def build_ref_pool(data_root: str, specs: List[str], size: int, n: int, seed: int) -> torch.Tensor:
    """specs like ['biohit:train', 'sm:val'] -> [n,3,size,size] sampled with a fixed seed."""
    rng = np.random.default_rng(seed)
    per = max(1, n // len(specs))
    imgs = []
    for spec in specs:
        name, split = spec.split(":")
        ds = SDGTongueDataset(data_root, name, split, size, letterbox=True, augment=False)
        for i in rng.choice(len(ds), size=min(per, len(ds)), replace=False):
            imgs.append(ds[int(i)]["image"])
    return torch.stack(imgs)


# --------------------------------------------------------------------------- inference
@torch.no_grad()
def predict_probs(name: str, model, x: torch.Tensor, device, chunk: int) -> torch.Tensor:
    """x [N,3,S,S] in [0,1] -> probabilities [N,S,S] on CPU (no LCC)."""
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    size = x.shape[-1]
    outs = []
    for i in range(0, x.shape[0], chunk):
        xb = x[i: i + chunk].to(device)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            if name == "segformer":
                logits = model((xb - mean) / std).logits
            elif name == "unet":
                logits = model(xb)
            else:
                logits = model(xb)["logits"]
        logits = F.interpolate(logits.float(), size=(size, size), mode="bilinear", align_corners=False)
        outs.append(torch.sigmoid(logits)[:, 0].cpu())
    return torch.cat(outs)


# --------------------------------------------------------------------------- metrics
def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Rank-based AUROC (Mann-Whitney), ties averaged. NaN if one class is missing."""
    pos, neg = labels.sum(), (~labels).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    order = scores.argsort(kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    # average ranks over ties
    _, first, counts = np.unique(sorted_scores, return_index=True, return_counts=True)
    avg = first + (counts - 1) / 2.0 + 1.0
    ranks[order] = np.repeat(avg, counts)
    return float((ranks[labels].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * np.logical_and(a, b).sum() / s


def analyse_image(p0: np.ndarray, pv: np.ndarray, gt: np.ndarray, band_px: int,
                  max_pix: int, rng: np.random.Generator) -> Dict[str, float]:
    """p0 [H,W] original probs, pv [K,H,W] variant probs, gt [H,W] bool."""
    pred = p0 > 0.5
    err = pred ^ gt
    allp = np.concatenate([p0[None], pv], 0)
    disagree = allp.std(0)                                   # continuous map
    flipped = ((pv > 0.5) != pred[None]).any(0)             # any variant changes the label

    band = binary_dilation(pred | gt, iterations=band_px)
    s, l = disagree[band], err[band]
    if s.size > max_pix:
        idx = rng.choice(s.size, max_pix, replace=False)
        s, l = s[idx], l[idx]

    n_err = int(err.sum())
    return {
        "dice": dice(pred, gt),
        "dice_variants_mean": float(np.mean([dice(v > 0.5, gt) for v in pv])),
        "err_frac_of_band": float(err[band].mean()),
        "auroc_band": auroc(s, l),
        "err_in_flipped": float((err & flipped).sum() / n_err) if n_err else float("nan"),
        "flipped_is_err": float((err & flipped).sum() / flipped.sum()) if flipped.any() else float("nan"),
        "flipped_frac_of_band": float(flipped[band].mean()),
        "mean_disagree_band": float(disagree[band].mean()),
    }


def image_corr(a: torch.Tensor, b: torch.Tensor) -> float:
    ga, gb = a.mean(0).flatten().numpy(), b.mean(0).flatten().numpy()
    return float(np.corrcoef(ga, gb)[0, 1])


# --------------------------------------------------------------------------- main loop
def run(name: str, model, args, device) -> pd.DataFrame:
    size = 1024 if name == "sdgsam2" else 512
    refs_all = build_ref_pool(args.data_root, args.ref_pool, size, args.pool_size, args.seed)
    rng = np.random.default_rng(args.seed)
    rows = []
    for dataset in args.datasets:
        ds = SDGTongueDataset(args.data_root, dataset, "test", size, letterbox=True, augment=False)
        for i in tqdm(range(len(ds)), desc=f"[{name}|{dataset}]", leave=False):
            item = ds[i]
            x = item["image"]
            gt = item["mask"][0].numpy() > 0.5
            ref_idx = rng.choice(len(refs_all), size=args.k, replace=False)
            variants = amplitude_swap(x, refs_all[ref_idx], args.lam)
            probs = predict_probs(name, model, torch.cat([x[None], variants]), device, args.chunk).numpy()
            res = analyse_image(probs[0], probs[1:], gt, args.band_px, args.max_pix, rng)
            res["img_corr"] = float(np.mean([image_corr(x, v) for v in variants]))
            rows.append({"model": name, "dataset": dataset, "stem": ds.samples[i][0].stem,
                         "label_suspect": is_label_suspect(gt), **res})
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (m, d), g in df.groupby(["model", "dataset"]):
        for subset, gg in [("all", g), ("clean", g[~g["label_suspect"]])]:
            rho, p = spearmanr(gg["mean_disagree_band"], 1 - gg["dice"], nan_policy="omit")
            out.append({
                "model": m, "dataset": d, "subset": subset, "n": len(gg),
                "dice": gg["dice"].mean(), "dice_variants": gg["dice_variants_mean"].mean(),
                "img_corr": gg["img_corr"].mean(),
                "auroc_band_median": gg["auroc_band"].median(),
                "err_in_flipped_median": gg["err_in_flipped"].median(),
                "flipped_is_err_median": gg["flipped_is_err"].median(),
                "flipped_frac_of_band": gg["flipped_frac_of_band"].mean(),
                "spearman_disagree_vs_err": rho, "spearman_p": p,
            })
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["sdgsam2", "segformer"], choices=["unet", "segformer", "sdgsam2"])
    ap.add_argument("--datasets", nargs="+", default=["sm", "biohit"])
    ap.add_argument("--data-root", default="/content/data")
    ap.add_argument("--ckpt-dir", required=True, help="Folder with diag_{model}_biohit_seed0.pt (read only)")
    ap.add_argument("--out-dir", default="outputs/metrics/perimage")
    ap.add_argument("--ref-pool", nargs="+", default=["biohit:train", "sm:val"],
                    help="Style references; never the test split.")
    ap.add_argument("--pool-size", type=int, default=64)
    ap.add_argument("--k", type=int, default=8, help="Style variants per image")
    ap.add_argument("--lam", type=float, default=0.35, help="Amplitude mix strength (training used up to 0.35)")
    ap.add_argument("--band-px", type=int, default=15, help="Band around pred U GT, in pixels of the model resolution")
    ap.add_argument("--max-pix", type=int, default=200_000)
    ap.add_argument("--chunk", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sam2-ckpt", default="checkpoints/sam2.1_hiera_small.pt")
    ap.add_argument("--sam2-cfg", default="configs/sam2.1/sam2.1_hiera_s.yaml")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for name in args.models:
        model = load_model(name, Path(args.ckpt_dir) / f"diag_{name}_biohit_seed0.pt", args, device)
        frames.append(run(name, model, args, device))
        del model
        torch.cuda.empty_cache()

    df = pd.concat(frames, ignore_index=True)
    df.to_csv(out_dir / "style_sensitivity_per_image.csv", index=False)
    summ = summarise(df)
    summ.to_csv(out_dir / "style_sensitivity_summary.csv", index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print("\n" + summ.round(3).to_string(index=False))
    print(
        "\nHow to read (rules of thumb, not established thresholds):\n"
        "  img_corr                 should stay high (>~0.9); lower means variants distort the image.\n"
        "  auroc_band_median        0.5 = disagreement is random w.r.t. errors; >~0.8 = it points at errors.\n"
        "  err_in_flipped_median    share of error pixels that at least one variant flips.\n"
        "  spearman_disagree_vs_err >0 and significant = images with more disagreement have lower Dice.\n"
        "  Compare sm vs biohit: the signal matters on sm (shifted target), biohit is the control."
    )


if __name__ == "__main__":
    main()
