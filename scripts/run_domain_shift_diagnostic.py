"""Clean Color-Shift Diagnostic on BioHit -> SM-Tongue (3 modes: raw, color_stats, color_fft_narrow).

Saves trained checkpoints and per-image metrics so we never need to retrain, and
logs pixel correlation with original SM images to verify zero image distortion.

Usage on Colab Pro:
    python scripts/run_domain_shift_diagnostic.py --models segformer sdgsam2 --data-root /content/data
"""
import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_qualitative_and_stats import train_model_512, train_sdgsam2
from scripts.run_phase2_sdg import keep_largest_cc
from src.data.sdg_dataset import SPLITS_DIR, _index_stems, letterbox_pair, resolve_dataset_dirs
from src.evaluation.metrics import compute_sample_metrics, summarize_metrics


def compute_biohit_refs(
    data_root: str, img_size: int, low_freq_ratio: float = 0.03
) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor], torch.Tensor]:
    """Compute BioHit train channel mean/std and sample low-freq FFT amplitudes."""
    img_dir, _ = resolve_dataset_dirs(Path(data_root), "biohit")
    img_map = _index_stems(img_dir)
    stems = (SPLITS_DIR / "biohit_train.txt").read_text(encoding="utf-8").split()

    ch_means, ch_stds, sample_amps = [], [], []
    for idx, s in enumerate(stems):
        im = Image.open(img_map[s]).convert("RGB")
        im_lb, _ = letterbox_pair(im, Image.new("L", im.size, 0), img_size)
        arr = np.asarray(im_lb, dtype=np.float32) / 255.0
        t = torch.from_numpy(arr).permute(2, 0, 1)  # [3, H, W]
        ch_means.append(t.mean(dim=(1, 2)))
        ch_stds.append(t.std(dim=(1, 2)))
        if idx < 30:  # keep 30 representative BioHit amplitude spectra (not dataset mean)
            fft = torch.fft.fftshift(torch.fft.fft2(t, dim=(-2, -1)), dim=(-2, -1))
            sample_amps.append(torch.abs(fft))

    ref_mean = torch.stack(ch_means).mean(dim=0).view(3, 1, 1)
    ref_std = torch.stack(ch_stds).mean(dim=0).view(3, 1, 1)

    cy, cx = img_size // 2, img_size // 2
    rh = max(1, int(img_size * low_freq_ratio * 0.5))
    rw = max(1, int(img_size * low_freq_ratio * 0.5))
    lf_mask = torch.zeros((1, img_size, img_size), dtype=torch.float32)
    lf_mask[:, cy - rh : cy + rh, cx - rw : cx + rw] = 1.0
    return ref_mean, ref_std, sample_amps, lf_mask


def apply_color_stats(x: torch.Tensor, ref_mean: torch.Tensor, ref_std: torch.Tensor) -> torch.Tensor:
    """Match per-channel mean and std of x to BioHit train statistics."""
    mu = x.mean(dim=(1, 2), keepdim=True)
    sig = x.std(dim=(1, 2), keepdim=True).clamp(min=1e-5)
    return ((x - mu) / sig * ref_std + ref_mean).clamp(0.0, 1.0)


def apply_fft_narrow(x: torch.Tensor, ref_amp: torch.Tensor, lf_mask: torch.Tensor) -> torch.Tensor:
    """Replace only the narrowest 3% center low-frequency FFT amplitude with a sample BioHit spectrum."""
    fft = torch.fft.fftshift(torch.fft.fft2(x, dim=(-2, -1)), dim=(-2, -1))
    amp = torch.abs(fft)
    phase = torch.angle(fft)
    new_amp = amp * (1.0 - lf_mask) + ref_amp * lf_mask
    fft_new = torch.polar(new_amp, phase)
    return torch.fft.ifft2(torch.fft.ifftshift(fft_new, dim=(-2, -1)), dim=(-2, -1)).real.clamp(0.0, 1.0)


@torch.no_grad()
def evaluate_mode(
    model_name: str,
    model,
    data_root: str,
    mode: str,
    img_size: int,
    ref_mean: torch.Tensor,
    ref_std: torch.Tensor,
    sample_amps: List[torch.Tensor],
    lf_mask: torch.Tensor,
    device: torch.device,
) -> Tuple[Dict[str, float], float]:
    img_dir, mask_dir = resolve_dataset_dirs(Path(data_root), "sm")
    img_map = _index_stems(img_dir)
    mask_map = _index_stems(mask_dir)
    stems = (SPLITS_DIR / "sm_test.txt").read_text(encoding="utf-8").split()

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    hd_scale = 0.5 if model_name == "sdgsam2" else 1.0
    use_amp = device.type == "cuda"

    model.eval()
    records, corrs = [], []
    for idx, stem in enumerate(tqdm(stems, desc=f"[{model_name}|{mode}]", leave=False)):
        im = Image.open(img_map[stem]).convert("RGB")
        mask = Image.open(mask_map[stem]).convert("L")
        im_lb, mask_lb = letterbox_pair(im, mask, img_size)
        x_orig = torch.from_numpy(np.asarray(im_lb, dtype=np.float32) / 255.0).permute(2, 0, 1)

        if mode == "color_stats":
            x = apply_color_stats(x_orig, ref_mean, ref_std)
        elif mode == "color_fft_narrow":
            x = apply_fft_narrow(x_orig, sample_amps[idx % len(sample_amps)], lf_mask)
        else:
            x = x_orig

        c1 = x_orig.flatten() - x_orig.mean()
        c2 = x.flatten() - x.mean()
        corrs.append(float((c1 * c2).sum() / (c1.norm() * c2.norm() + 1e-8)))

        xb = x.unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", enabled=use_amp):
            if model_name == "unet":
                logits = model(xb)
            elif model_name == "segformer":
                logits = F.interpolate(
                    model((xb - mean) / std).logits,
                    size=(img_size, img_size),
                    mode="bilinear",
                    align_corners=False,
                )
            else:
                logits = model(xb)["logits"]

        pred = (torch.sigmoid(logits.float()) > 0.5).cpu().numpy()[0, 0]
        if model_name == "sdgsam2":
            pred = keep_largest_cc(pred)
        tgt = np.asarray(mask_lb, dtype=np.uint8) > 127

        m = compute_sample_metrics(pred, tgt)
        m["hd95"] *= hd_scale
        records.append(m)

    return summarize_metrics(records), float(np.mean(corrs))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["segformer", "sdgsam2"], choices=["unet", "segformer", "sdgsam2"])
    ap.add_argument("--data-root", default="/content/data")
    ap.add_argument("--sam2-ckpt", default="checkpoints/sam2.1_hiera_small.pt")
    ap.add_argument("--sam2-cfg", default="configs/sam2.1/sam2.1_hiera_s.yaml")
    ap.add_argument("--ckpt-dir", default="outputs/checkpoints")
    ap.add_argument("--out-csv", default="outputs/metrics/diagnostic_sm_color_clean.csv")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    modes = ["raw", "color_stats", "color_fft_narrow"]
    all_rows: List[Dict] = []

    refs_512 = compute_biohit_refs(args.data_root, 512, low_freq_ratio=0.03)
    refs_1024 = compute_biohit_refs(args.data_root, 1024, low_freq_ratio=0.03)

    for mname in args.models:
        if mname == "unet":
            model = train_model_512("unet", args.data_root, 20, 4, device)
            img_size, refs = 512, refs_512
        elif mname == "segformer":
            model = train_model_512("segformer", args.data_root, 25, 8, device)
            img_size, refs = 512, refs_512
        else:
            model = train_sdgsam2(args.data_root, args.sam2_ckpt, args.sam2_cfg, 20, device)
            img_size, refs = 1024, refs_1024

        torch.save(model.state_dict(), ckpt_dir / f"diag_{mname}_biohit_seed0.pt")

        for mode in modes:
            stats, mean_corr = evaluate_mode(mname, model, args.data_root, mode, img_size, *refs, device)
            row = {"model": mname, "mode": mode, "img_corr": round(mean_corr, 4), **stats}
            all_rows.append(row)
            print(
                f"{mname:10s} | {mode:16s} | corr={mean_corr:.3f} | "
                f"Dice={stats['dice_mean']:.4f} | p5={stats['dice_p5']:.4f} | HD95@512={stats['hd95_mean']:.2f}"
            )

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"Saved clean color diagnostic results to {out_path}")


if __name__ == "__main__":
    main()
