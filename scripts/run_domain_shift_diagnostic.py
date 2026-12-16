"""Diagnostic experiment to decouple Color/Frequency shift vs Layout/Framing shift
on BioHit -> SM-Tongue (4 test modes: raw, color, layout, both).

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
from PIL import Image, ImageOps
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_qualitative_and_stats import train_model_512, train_sdgsam2
from scripts.run_phase2_sdg import keep_largest_cc
from src.data.sdg_dataset import SPLITS_DIR, _index_stems, letterbox_pair, resolve_dataset_dirs
from src.evaluation.metrics import compute_sample_metrics, summarize_metrics


def compute_biohit_lowfreq_amp(
    data_root: str, img_size: int, low_freq_ratio: float = 0.15
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute average low-frequency FFT amplitude and mask from BioHit train images."""
    img_dir, _ = resolve_dataset_dirs(Path(data_root), "biohit")
    img_map = _index_stems(img_dir)
    stems = (SPLITS_DIR / "biohit_train.txt").read_text(encoding="utf-8").split()

    amp_sum = None
    for s in stems:
        im = Image.open(img_map[s]).convert("RGB")
        # Dummy mask just to reuse exact letterbox geometry
        im_lb, _ = letterbox_pair(im, Image.new("L", im.size, 0), img_size)
        arr = np.asarray(im_lb, dtype=np.float32) / 255.0
        t = torch.from_numpy(arr).permute(2, 0, 1)
        fft = torch.fft.fftshift(torch.fft.fft2(t, dim=(-2, -1)), dim=(-2, -1))
        amp = torch.abs(fft)
        amp_sum = amp if amp_sum is None else (amp_sum + amp)

    mean_amp = amp_sum / float(len(stems))
    cy, cx = img_size // 2, img_size // 2
    rh = max(1, int(img_size * low_freq_ratio * 0.5))
    rw = max(1, int(img_size * low_freq_ratio * 0.5))
    lf_mask = torch.zeros((1, img_size, img_size), dtype=mean_amp.dtype)
    lf_mask[:, cy - rh : cy + rh, cx - rw : cx + rw] = 1.0
    return mean_amp, lf_mask


def apply_color_align(img_tensor: torch.Tensor, ref_amp: torch.Tensor, lf_mask: torch.Tensor) -> torch.Tensor:
    """Replace low-frequency FFT amplitude with BioHit mean amplitude while preserving phase."""
    fft = torch.fft.fftshift(torch.fft.fft2(img_tensor, dim=(-2, -1)), dim=(-2, -1))
    amp = torch.abs(fft)
    phase = torch.angle(fft)
    new_amp = amp * (1.0 - lf_mask) + ref_amp * lf_mask
    fft_new = torch.polar(new_amp, phase)
    out = torch.fft.ifft2(torch.fft.ifftshift(fft_new, dim=(-2, -1)), dim=(-2, -1)).real
    return out.clamp(0.0, 1.0)


def apply_layout_align(
    im: Image.Image, mask: Image.Image, target_fg_ratio: float = 0.22
) -> Tuple[Image.Image, Image.Image]:
    """Crop/pad image & mask centered on tongue so foreground occupies ~22% (BioHit median)."""
    m_np = np.asarray(mask, dtype=np.uint8) > 127
    ys, xs = np.where(m_np)
    if len(xs) == 0:
        return im, mask

    fg_area = float(len(xs))
    side = int(round(np.sqrt(fg_area / target_fg_ratio)))
    side = max(side, int(max(ys.max() - ys.min(), xs.max() - xs.min()) * 1.15))

    cy, cx = float(ys.mean()), float(xs.mean())
    half = side // 2
    x1, y1 = int(round(cx)) - half, int(round(cy)) - half
    x2, y2 = x1 + side, y1 + side

    w, h = im.size
    pad_l = max(0, -x1)
    pad_t = max(0, -y1)
    pad_r = max(0, x2 - w)
    pad_b = max(0, y2 - h)

    if pad_l or pad_t or pad_r or pad_b:
        im = ImageOps.expand(im, (pad_l, pad_t, pad_r, pad_b), fill=0)
        mask = ImageOps.expand(mask, (pad_l, pad_t, pad_r, pad_b), fill=0)
        x1 += pad_l
        x2 += pad_l
        y1 += pad_t
        y2 += pad_t

    return im.crop((x1, y1, x2, y2)), mask.crop((x1, y1, x2, y2))


@torch.no_grad()
def evaluate_mode(
    model_name: str,
    model,
    data_root: str,
    mode: str,
    img_size: int,
    ref_amp: torch.Tensor,
    lf_mask: torch.Tensor,
    device: torch.device,
) -> Dict[str, float]:
    img_dir, mask_dir = resolve_dataset_dirs(Path(data_root), "sm")
    img_map = _index_stems(img_dir)
    mask_map = _index_stems(mask_dir)
    stems = (SPLITS_DIR / "sm_test.txt").read_text(encoding="utf-8").split()

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    hd_scale = 0.5 if model_name == "sdgsam2" else 1.0
    use_amp = device.type == "cuda"

    model.eval()
    records = []
    for stem in tqdm(stems, desc=f"[{model_name}|{mode}]", leave=False):
        im = Image.open(img_map[stem]).convert("RGB")
        mask = Image.open(mask_map[stem]).convert("L")

        if mode in {"layout", "both"}:
            im, mask = apply_layout_align(im, mask, target_fg_ratio=0.22)

        im_lb, mask_lb = letterbox_pair(im, mask, img_size)
        x = torch.from_numpy(np.asarray(im_lb, dtype=np.float32) / 255.0).permute(2, 0, 1)
        if mode in {"color", "both"}:
            x = apply_color_align(x, ref_amp, lf_mask)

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

    return summarize_metrics(records)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["segformer", "sdgsam2"], choices=["unet", "segformer", "sdgsam2"])
    ap.add_argument("--data-root", default="/content/data")
    ap.add_argument("--sam2-ckpt", default="checkpoints/sam2.1_hiera_small.pt")
    ap.add_argument("--sam2-cfg", default="configs/sam2.1/sam2.1_hiera_s.yaml")
    ap.add_argument("--out-csv", default="outputs/metrics/diagnostic_sm_4modes.csv")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modes = ["raw", "color", "layout", "both"]
    all_rows: List[Dict] = []

    amp_512, mask_512 = compute_biohit_lowfreq_amp(args.data_root, 512)
    amp_1024, mask_1024 = compute_biohit_lowfreq_amp(args.data_root, 1024)

    for mname in args.models:
        if mname == "unet":
            model = train_model_512("unet", args.data_root, 20, 4, device)
            img_size, ref_amp, lf_mask = 512, amp_512, mask_512
        elif mname == "segformer":
            model = train_model_512("segformer", args.data_root, 25, 8, device)
            img_size, ref_amp, lf_mask = 512, amp_512, mask_512
        else:
            model = train_sdgsam2(args.data_root, args.sam2_ckpt, args.sam2_cfg, 20, device)
            img_size, ref_amp, lf_mask = 1024, amp_1024, mask_1024

        for mode in modes:
            stats = evaluate_mode(mname, model, args.data_root, mode, img_size, ref_amp, lf_mask, device)
            row = {"model": mname, "mode": mode, **stats}
            all_rows.append(row)
            print(
                f"{mname:10s} | {mode:6s} | "
                f"Dice={stats['dice_mean']:.4f} | p5={stats['dice_p5']:.4f} | "
                f"IoU={stats['iou_mean']:.4f} | HD95@512={stats['hd95_mean']:.2f}"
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
    print(f"Saved diagnostic results to {out_path}")


if __name__ == "__main__":
    main()
