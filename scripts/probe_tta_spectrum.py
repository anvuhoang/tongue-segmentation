"""Test-time adaptation driven by contour-spectrum consistency across image-spectrum views (probe, seed-0 ckpt).

Idea (two spectra, one mechanism, only at test time):
  image spectrum  : for every test image make a few views by changing its low-frequency FFT amplitude
                    (global brightness + smooth shading) and, optionally, the shadow-lift view;
  contour spectrum: the polar-radius Fourier coefficients of the predicted mask (orders <= k_low, <= k_high).
  Loss            : spectrum of each view's soft mask vs. the (detached) mean over views. Few Adam steps on the
                    LoRA weights only, then predict the ORIGINAL image; weights are reset before the next image.

Why test time: on BioHit the consistency loss is ~0 (see the --spec-cons / spectral-aux logs), so training with it
learns nothing. On shadowed target images the views should disagree, so the loss is not ~0 and gives a gradient.
`loss0` in the CSV (consistency loss before any update) checks exactly that: it should be larger on SM than on BioHit.

Variants reported (Dice after keep-largest-CC, same images for all):
  base        : no adaptation, original image
  shadowlift  : no adaptation, shadow-lifted image (the existing +0.006 baseline)
  tta<k>      : k adaptation steps, predict original image
  tta<k>+sl   : k adaptation steps, predict shadow-lifted image (does TTA add on top of shadowlift?)

Example (Colab, smoke test first, then SM only, then all):
    python -u scripts/probe_tta_spectrum.py --ckpt-dir /content/drive/MyDrive/tongue-results/checkpoints \\
        --datasets sm --max-images 20 --out-dir /content/drive/MyDrive/tongue-results/tta_smoke
    python -u scripts/probe_tta_spectrum.py --ckpt-dir /content/drive/MyDrive/tongue-results/checkpoints \\
        --datasets sm biohit expert --out-dir /content/drive/MyDrive/tongue-results/tta_probe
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
from scripts.probe_shadow_brighten import apply_variant
from scripts.run_phase2_sdg import keep_largest_cc
from src.data.sdg_dataset import SDGTongueDataset
from src.evaluation.metrics import compute_sample_metrics
from src.models.spectral_consistency import _spectrum_consistency

VIEW_CHOICES = ["fftup", "fftdown", "shadowlift"]


def fft_lowfreq_gain(x: torch.Tensor, gain: float, sigma: float) -> torch.Tensor:
    """Scale the FFT amplitude by 1 + (gain - 1) * G(f), G = Gaussian low-pass (G(0) = 1), phase untouched.

    x [1, 3, H, W] in [0, 1]. gain > 1 lifts DC and smooth shading (brighter), gain < 1 darkens.
    sigma is in cycles/pixel (0.01 -> structures wider than ~100 px).
    """
    _, _, h, w = x.shape
    fy = torch.fft.fftfreq(h, device=x.device).view(h, 1)
    fx = torch.fft.fftfreq(w, device=x.device).view(1, w)
    g = torch.exp(-(fy ** 2 + fx ** 2) / (2.0 * sigma ** 2))
    f = torch.fft.fft2(x.float(), dim=(-2, -1))
    amp, ph = torch.abs(f), torch.angle(f)
    amp = amp * (1.0 + (gain - 1.0) * g)
    out = torch.fft.ifft2(torch.polar(amp, ph), dim=(-2, -1)).real
    return out.clamp(0.0, 1.0)


def make_views(img_np: np.ndarray, x: torch.Tensor, names: List[str], gain: float, sigma: float) -> List[torch.Tensor]:
    """Original first, then one tensor [1, 3, H, W] per requested view."""
    views = [x]
    for n in names:
        if n == "fftup":
            views.append(fft_lowfreq_gain(x, gain, sigma))
        elif n == "fftdown":
            views.append(fft_lowfreq_gain(x, 1.0 / gain, sigma))
        elif n == "shadowlift":
            views.append(shadowlift_tensor(img_np, x.device))
    return views


def shadowlift_tensor(img_np: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(apply_variant(img_np, "shadowlift")).permute(2, 0, 1)[None].to(device)


@torch.no_grad()
def predict_mask(model, x: torch.Tensor) -> np.ndarray:
    with torch.amp.autocast("cuda", enabled=x.device.type == "cuda"):
        logits = model(x)["logits"]
    if logits.shape[-2:] != x.shape[-2:]:
        logits = torch.nn.functional.interpolate(logits.float(), size=x.shape[-2:], mode="bilinear", align_corners=False)
    return keep_largest_cc((torch.sigmoid(logits.float())[0, 0] > 0.5).cpu().numpy())


def soft_probs(model, x: torch.Tensor, use_amp: bool) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=use_amp):
        logits = model(x)["logits"]
    if logits.shape[-2:] != x.shape[-2:]:
        logits = torch.nn.functional.interpolate(logits.float(), size=x.shape[-2:], mode="bilinear", align_corners=False)
    return torch.sigmoid(logits.float())


def select_params(model, which: str) -> List[torch.nn.Parameter]:
    for p in model.parameters():
        p.requires_grad = False
    chosen = []
    for name, p in model.named_parameters():
        use = ("lora_" in name) if which == "lora" else ("lora_" in name or "sam_mask_decoder" in name)
        if use:
            p.requires_grad = True
            chosen.append(p)
    if not chosen:
        raise RuntimeError(f"no parameters matched --adapt {which}")
    return chosen


def consistency_loss(probs: torch.Tensor, ref: torch.Tensor, k_low: int, k_high: int, w_high: float, n_angles: int):
    return _spectrum_consistency(probs, ref, k_low, n_angles) + w_high * _spectrum_consistency(probs, ref, k_high, n_angles)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["sm"])
    ap.add_argument("--data-root", default="/content/data")
    ap.add_argument("--ckpt-dir", required=True, help="Folder with diag_sdgsam2_biohit_seed0.pt (read only)")
    ap.add_argument("--out-dir", default="outputs/metrics/tta_probe")
    ap.add_argument("--views", nargs="+", default=VIEW_CHOICES, choices=VIEW_CHOICES)
    ap.add_argument("--gain", type=float, default=1.5, help="fftup multiplies low-freq amplitude by this, fftdown by 1/this")
    ap.add_argument("--fft-sigma", type=float, default=0.01, help="low-pass width in cycles/pixel")
    ap.add_argument("--adapt", default="lora", choices=["lora", "lora+decoder"])
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--eval-steps", nargs="+", type=int, default=[1, 2, 3], help="evaluate after these many updates")
    ap.add_argument("--k-low", type=int, default=4)
    ap.add_argument("--k-high", type=int, default=16)
    ap.add_argument("--w-high", type=float, default=0.5)
    ap.add_argument("--n-angles", type=int, default=64)
    ap.add_argument("--expert-max", type=int, default=300)
    ap.add_argument("--stride", type=int, default=1, help="use every N-th image (fast pilot)")
    ap.add_argument("--max-images", type=int, default=None, help="smoke test only")
    ap.add_argument("--sam2-ckpt", default="checkpoints/sam2.1_hiera_small.pt")
    ap.add_argument("--sam2-cfg", default="configs/sam2.1/sam2.1_hiera_s.yaml")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_model("sdgsam2", Path(args.ckpt_dir) / "diag_sdgsam2_biohit_seed0.pt", args, device)
    model.eval()  # BatchNorm keeps running stats; only the chosen weights move
    params = select_params(model, args.adapt)
    init = [p.detach().clone() for p in params]
    max_steps = max(args.eval_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    print(f"[tta] adapting {sum(p.numel() for p in params):,} parameters ({args.adapt}), "
          f"views={['orig'] + args.views}, steps<= {max_steps}, lr={args.lr}")

    rows: List[Dict] = []

    def record(ds_name, stem, variant, pred, gt, suspect, n_gt, loss0):
        met = compute_sample_metrics(pred, gt)
        rows.append({"dataset": ds_name, "stem": stem, "variant": variant, "label_suspect": suspect,
                     "dice": met["dice"], "hd95": met["hd95"], "area_ratio": float(pred.sum()) / n_gt,
                     "loss0": loss0})

    for dataset in args.datasets:
        ds = SDGTongueDataset(args.data_root, dataset, "test", 1024, letterbox=True, augment=False)
        n = len(ds)
        if dataset == "expert":
            n = min(n, args.expert_max)
        idxs = list(range(0, n, max(1, args.stride)))
        if args.max_images is not None:
            idxs = idxs[: args.max_images]
        for i in tqdm(idxs, desc=f"[tta|{dataset}]"):
            item = ds[i]
            gt = item["mask"][0].numpy() > 0.5
            img_np = item["image"].permute(1, 2, 0).numpy()
            x = item["image"][None].to(device)
            n_gt = max(int(gt.sum()), 1)
            suspect = is_label_suspect(gt)
            x_sl = shadowlift_tensor(img_np, device)
            views = make_views(img_np, x, args.views, args.gain, args.fft_sigma)

            opt = torch.optim.Adam(params, lr=args.lr)
            loss0 = float("nan")
            for step in range(max_steps + 1):
                # ---- evaluate (before any update for step 0) ----
                if step == 0 or step in args.eval_steps:
                    tag = "" if step == 0 else str(step)
                    if step == 0:
                        # loss before any update, measured the same way as the training loss
                        with torch.no_grad():
                            pv = [soft_probs(model, v, use_amp) for v in views]
                            ref = torch.stack(pv).mean(0)
                            loss0 = float(np.mean([consistency_loss(p, ref, args.k_low, args.k_high, args.w_high,
                                                                    args.n_angles).item() for p in pv]))
                        record(dataset, item["stem"], "base", predict_mask(model, x), gt, suspect, n_gt, loss0)
                        record(dataset, item["stem"], "shadowlift", predict_mask(model, x_sl), gt, suspect, n_gt, loss0)
                    else:
                        record(dataset, item["stem"], f"tta{tag}", predict_mask(model, x), gt, suspect, n_gt, loss0)
                        record(dataset, item["stem"], f"tta{tag}+sl", predict_mask(model, x_sl), gt, suspect, n_gt, loss0)
                if step == max_steps:
                    break
                # ---- one adaptation step ----
                with torch.no_grad():
                    ref = torch.stack([soft_probs(model, v, use_amp) for v in views]).mean(0)
                opt.zero_grad(set_to_none=True)
                did_backward = False
                for v in views:
                    probs = soft_probs(model, v, use_amp)
                    loss = consistency_loss(probs, ref, args.k_low, args.k_high, args.w_high, args.n_angles) / len(views)
                    if torch.isfinite(loss):
                        scaler.scale(loss).backward()
                        did_backward = True
                if did_backward:
                    scaler.step(opt)
                    scaler.update()

            with torch.no_grad():  # reset before the next image
                for p, p0 in zip(params, init):
                    p.copy_(p0)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "tta_probe_per_image.csv", index=False)

    base = df[df.variant == "base"].set_index(["dataset", "stem"])
    ok = (~base.label_suspect) & (base.dice >= 0.5)
    df["clean"] = [bool(ok.get((d, s), False)) for d, s in zip(df.dataset, df.stem)]
    base_dice = base.dice.to_dict()
    df["delta"] = [r.dice - base_dice[(r.dataset, r.stem)] for r in df.itertuples()]

    order = ["base", "shadowlift"] + [f"tta{k}" for k in sorted(args.eval_steps)] + \
            [f"tta{k}+sl" for k in sorted(args.eval_steps)]
    parts = []
    for d in df.dataset.unique():
        for subset, g0 in (("all", df[df.dataset == d]), ("clean", df[(df.dataset == d) & df.clean])):
            for v in order:
                g = g0[g0.variant == v]
                if len(g) == 0:
                    continue
                parts.append({"dataset": d, "subset": subset, "variant": v, "n": len(g), "dice": g.dice.mean(),
                              "hd95": g.hd95.mean(), "share_better": float((g.delta > 0.005).mean()),
                              "share_worse": float((g.delta < -0.005).mean()), "worst_delta": g.delta.min(),
                              "loss0_mean": g.loss0.mean()})
    summary = pd.DataFrame(parts)
    summary.to_csv(out_dir / "tta_probe_summary.csv", index=False)

    for (d, subset), g in summary.groupby(["dataset", "subset"], sort=False):
        print(f"\n=== {d} [{subset}] n={int(g.n.iloc[0])}  mean loss0={g.loss0_mean.iloc[0]:.5f}")
        print(f"  {'variant':<12} {'Dice':>7} {'dDice':>8} {'HD95':>6} {'better':>7} {'worse':>6} {'worst_d':>8}")
        b = float(g[g.variant == "base"].dice.iloc[0])
        for r in g.itertuples():
            print(f"  {r.variant:<12} {r.dice:7.4f} {r.dice - b:+8.4f} {r.hd95:6.1f} {r.share_better:7.2f} "
                  f"{r.share_worse:6.2f} {r.worst_delta:+8.3f}")

    print(
        "\nHow to read (seed 0 only; noise between seeds is ~0.004):\n"
        "  loss0 on SM clearly > loss0 on BioHit      -> the 'views disagree only on the shifted domain' idea holds.\n"
        "  SM tta<k> >= shadowlift (+0.006) and Expert/BioHit not lower by > 0.002 -> worth 3 seeds.\n"
        "  tta<k> ~ base                              -> the loss gives no useful gradient; the idea is dead.\n"
        "  tta<k> falls with k                        -> drift; lower --lr or use fewer steps, else drop it.\n"
        "  tta<k>+sl > shadowlift                     -> TTA adds on top of the simple lift."
    )


if __name__ == "__main__":
    main()
