"""Pilot for "hard-view mining by the contour spectrum" (test only, seed-0 base checkpoint, no training).

Question: do image-spectrum perturbations make the CONTOUR spectrum of the prediction move, and does that
movement (label-free) point at the perturbations that really hurt Dice?  If yes, a min-max training rule
("raise the image-spectrum perturbation until the contour spectrum moves, then train to make it not move")
has something to learn from.  If both stay ~0 on source images, nothing in this family of perturbations
creates errors to learn from, and the idea is dead before any training.

Perturbation families (all keep the label valid):
  mix      : the training perturbation (low-freq amplitude mixed with another image, lam = 0.35)
  gain<g>  : low-freq amplitude gain (g<1 darkens large regions, g>1 brightens)
  shadow   : smooth multiplicative dark blob (4 fixed placements x 3 depths) = a local shadow
Reported per dataset x perturbation: mean contour-spectrum disagreement vs the clean prediction, mean dDice,
share of images with dDice < -0.02, Spearman(disagreement, -dDice). For shadow also the "min-max pick":
among the 4 placements, the one with the largest disagreement (no labels) vs random vs the true worst.

Example (Colab; first a smoke test):
    python -u scripts/probe_perturb_spectrum.py --ckpt-dir /content/drive/MyDrive/tongue-results/checkpoints \\
        --datasets biohit --max-images 10 --out-dir /content/drive/MyDrive/tongue-results/perturb_smoke
    python -u scripts/probe_perturb_spectrum.py --ckpt-dir /content/drive/MyDrive/tongue-results/checkpoints \\
        --datasets biohit sm expert --stride 4 --out-dir /content/drive/MyDrive/tongue-results/perturb_probe
"""
import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_per_image_failures import load_model
from scripts.analyze_undersegmentation import is_label_suspect
from scripts.run_phase2_sdg import keep_largest_cc
from src.data.sdg_dataset import SDGTongueDataset
from src.models.spectral_consensus import low_freq_amplitude, swap_low_amplitude
from src.models.spectral_consistency import _spectrum_consistency

PLACEMENTS = {"bottom": (0.5, 0.78), "left": (0.22, 0.5), "right": (0.78, 0.5), "top": (0.5, 0.25)}
DEPTHS = [0.3, 0.5, 0.7]
GAINS = [1.0 / 3.0, 0.5, 2.0, 3.0]


def fft_lowfreq_gain(x: torch.Tensor, gain: float, sigma: float = 0.01) -> torch.Tensor:
    """Scale FFT amplitude by 1 + (gain - 1) * Gaussian_lowpass(f); phase untouched. x [1, 3, H, W] in [0, 1]."""
    _, _, h, w = x.shape
    fy = torch.fft.fftfreq(h, device=x.device).view(h, 1)
    fx = torch.fft.fftfreq(w, device=x.device).view(1, w)
    g = torch.exp(-(fy ** 2 + fx ** 2) / (2.0 * sigma ** 2))
    f = torch.fft.fft2(x.float(), dim=(-2, -1))
    amp = torch.abs(f) * (1.0 + (gain - 1.0) * g)
    out = torch.fft.ifft2(torch.polar(amp, torch.angle(f)), dim=(-2, -1)).real
    return out.clamp(0.0, 1.0)


def local_shadow(x: torch.Tensor, cx: float, cy: float, depth: float, sigma: float = 0.22) -> torch.Tensor:
    """Multiply by 1 - depth * exp(-d^2 / 2 sigma^2) (centre (cx, cy), image-width units)."""
    _, _, h, w = x.shape
    yy = (torch.arange(h, device=x.device, dtype=torch.float32) + 0.5) / h
    xx = (torch.arange(w, device=x.device, dtype=torch.float32) + 0.5) / w
    d2 = (xx.view(1, -1) - cx) ** 2 + (yy.view(-1, 1) - cy) ** 2
    m = 1.0 - depth * torch.exp(-d2 / (2.0 * sigma ** 2))
    return (x.float() * m.view(1, 1, h, w)).clamp(0.0, 1.0)


def soft_probs(model, x: torch.Tensor, use_amp: bool) -> torch.Tensor:
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
        logits = model(x)["logits"]
    if logits.shape[-2:] != x.shape[-2:]:
        logits = torch.nn.functional.interpolate(logits.float(), size=x.shape[-2:], mode="bilinear", align_corners=False)
    return torch.sigmoid(logits.float())


def dice_of(probs: torch.Tensor, gt: np.ndarray) -> float:
    pred = keep_largest_cc((probs[0, 0] > 0.5).cpu().numpy())
    inter = float((pred & gt).sum())
    return 2.0 * inter / max(float(pred.sum() + gt.sum()), 1.0)


def disagreement(p: torch.Tensor, ref: torch.Tensor, k_low: int, k_high: int, w_high: float, n_angles: int) -> float:
    with torch.no_grad():
        return float(_spectrum_consistency(p, ref, k_low, n_angles) + w_high * _spectrum_consistency(p, ref, k_high, n_angles))


def spearman(a, b) -> float:
    a, b = pd.Series(a).rank(), pd.Series(b).rank()
    return float(a.corr(b)) if len(a) > 2 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["biohit", "sm"])
    ap.add_argument("--data-root", default="/content/data")
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--out-dir", default="outputs/metrics/perturb_probe")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--expert-max", type=int, default=300)
    ap.add_argument("--k-low", type=int, default=4)
    ap.add_argument("--k-high", type=int, default=16)
    ap.add_argument("--w-high", type=float, default=0.5)
    ap.add_argument("--n-angles", type=int, default=64)
    ap.add_argument("--sam2-ckpt", default="checkpoints/sam2.1_hiera_small.pt")
    ap.add_argument("--sam2-cfg", default="configs/sam2.1/sam2.1_hiera_s.yaml")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_model("sdgsam2", Path(args.ckpt_dir) / "diag_sdgsam2_biohit_seed0.pt", args, device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    rows: List[Dict] = []
    for dataset in args.datasets:
        ds = SDGTongueDataset(args.data_root, dataset, "test", 1024, letterbox=True, augment=False)
        n = min(len(ds), args.expert_max) if dataset == "expert" else len(ds)
        idxs = list(range(0, n, max(1, args.stride)))
        if args.max_images is not None:
            idxs = idxs[: args.max_images]
        # amplitude windows of the images in this subset: the "mix" perturbation borrows the next image's amplitude
        amps = {}
        for j in idxs:
            amps[j] = low_freq_amplitude(ds[j]["image"][None].to(device), 0.15)[0]
        for pos, i in enumerate(tqdm(idxs, desc=f"[perturb|{dataset}]")):
            item = ds[i]
            gt = item["mask"][0].numpy() > 0.5
            x = item["image"][None].to(device)
            suspect = is_label_suspect(gt)
            p0 = soft_probs(model, x, use_amp)
            d0 = dice_of(p0, gt)

            def add(family, strength, placement, xv):
                pv = soft_probs(model, xv, use_amp)
                rows.append({"dataset": dataset, "stem": item["stem"], "label_suspect": suspect, "family": family,
                             "strength": strength, "placement": placement, "dice_clean": d0, "dice_pert": dice_of(pv, gt),
                             "disagree": disagreement(pv, p0, args.k_low, args.k_high, args.w_high, args.n_angles)})

            ref_amp = amps[idxs[(pos + 1) % len(idxs)]]
            add("mix", 0.35, "-", swap_low_amplitude(x, ref_amp, 0.35, 0.15))
            for g in GAINS:
                add("gain", round(g, 3), "-", fft_lowfreq_gain(x, g))
            for depth in DEPTHS:
                for name, (cx, cy) in PLACEMENTS.items():
                    add("shadow", depth, name, local_shadow(x, cx, cy, depth))

    df = pd.DataFrame(rows)
    df["d_dice"] = df.dice_pert - df.dice_clean
    df.to_csv(out_dir / "perturb_probe_per_image.csv", index=False)
    clean = df[(~df.label_suspect) & (df.dice_clean >= 0.5)]

    parts = []
    for (d, fam, s), g in clean.groupby(["dataset", "family", "strength"], sort=False):
        parts.append({"dataset": d, "family": fam, "strength": s, "n": len(g), "disagree_mean": g.disagree.mean(),
                      "d_dice_mean": g.d_dice.mean(), "share_worse_0.02": float((g.d_dice < -0.02).mean()),
                      "spearman_disagree_vs_loss": spearman(g.disagree, -g.d_dice)})
    summ = pd.DataFrame(parts)
    summ.to_csv(out_dir / "perturb_probe_summary.csv", index=False)

    picks = []
    for (d, depth), g in clean[clean.family == "shadow"].groupby(["dataset", "strength"], sort=False):
        per_img = []
        for _, gi in g.groupby("stem"):
            per_img.append({"pick": gi.loc[gi.disagree.idxmax(), "d_dice"], "random": gi.d_dice.mean(), "worst": gi.d_dice.min()})
        t = pd.DataFrame(per_img)
        picks.append({"dataset": d, "depth": depth, "n": len(t), "dDice_random_placement": t.random.mean(),
                      "dDice_max_disagree_placement": t.pick.mean(), "dDice_true_worst": t.worst.mean()})
    picks = pd.DataFrame(picks)
    picks.to_csv(out_dir / "perturb_probe_minmax_pick.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n=== per perturbation (clean images only) ===")
    print(summ.round(4).to_string(index=False))
    print("\n=== shadow: does the label-free disagreement find the harmful placement? ===")
    print(picks.round(4).to_string(index=False))
    print(
        "\nHow to read (seed-0 base checkpoint, no training):\n"
        "  disagree_mean ~0 and d_dice_mean ~0 on BioHit for every row -> nothing here creates errors on the source\n"
        "                                                                  domain; the min-max idea has nothing to learn from.\n"
        "  disagree_mean clearly > 0 AND d_dice_mean < 0               -> there are perturbations the model is not\n"
        "                                                                  invariant to; a min-max rule can train on them.\n"
        "  spearman_disagree_vs_loss > ~0.4                            -> the contour spectrum is a usable label-free\n"
        "                                                                  signal for which view is harmful.\n"
        "  dDice_max_disagree_placement clearly closer to dDice_true_worst than to dDice_random_placement\n"
        "                                                              -> the spectrum can pick hard views without labels.\n"
        "  Compare sm and expert rows with biohit: a shift-like perturbation should move SM's spectrum more."
    )


if __name__ == "__main__":
    main()
