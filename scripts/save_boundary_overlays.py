"""Save overlays to see HOW SegFormer under-segments SM-Tongue (look at the upper boundary of the tongue).

Picks SM-test images where SegFormer is precise but misses part of the tongue
(precision >= 0.97 and Dice in [dice_lo, dice_hi]), label-suspect GT excluded. For every pick it saves a crop of the
mouth/tongue region with three contours:
    green = ground truth, red = SegFormer, blue = SDGSAM2
plus one contact sheet. A few BioHit images are saved as a control.

PRIVACY: these images contain faces. They are written to --out-dir only (put it on your private Drive).
Do NOT commit them or upload them. Describe what you see in words instead.

Reads checkpoints written by run_domain_shift_diagnostic.py; never trains or overwrites them.

Usage (Colab):
    python scripts/save_boundary_overlays.py \
        --data-root /content/data \
        --ckpt-dir /content/drive/MyDrive/tongue-results/checkpoints \
        --out-dir /content/drive/MyDrive/tongue-results/overlays_private
"""
import argparse
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, binary_erosion

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_per_image_failures import load_model, predict
from scripts.analyze_undersegmentation import is_label_suspect
from src.data.sdg_dataset import SDGTongueDataset

GREEN, RED, BLUE = (0, 255, 0), (255, 0, 0), (0, 128, 255)


def contour(mask: np.ndarray) -> np.ndarray:
    """2-pixel wide boundary of a binary mask."""
    edge = mask & ~binary_erosion(mask, iterations=1)
    return binary_dilation(edge, iterations=1)


def draw_overlay(img: np.ndarray, gt: np.ndarray, preds: List[Tuple[np.ndarray, Tuple[int, int, int]]],
                 label: str, margin: float = 0.25, out_size: int = 512) -> Image.Image:
    """img uint8 [H,W,3]; gt/preds bool [H,W]. Crops around the GT bounding box and draws contours."""
    canvas = img.copy()
    for mask, color in [(gt, GREEN)] + preds:
        canvas[contour(mask)] = color
    ys, xs = np.where(gt)
    h, w = gt.shape
    pad_y, pad_x = int((ys.max() - ys.min()) * margin) + 8, int((xs.max() - xs.min()) * margin) + 8
    y0, y1 = max(0, ys.min() - pad_y), min(h, ys.max() + pad_y)
    x0, x1 = max(0, xs.min() - pad_x), min(w, xs.max() + pad_x)
    crop = Image.fromarray(canvas[y0:y1, x0:x1])
    scale = out_size / max(crop.size)
    crop = crop.resize((max(1, int(crop.width * scale)), max(1, int(crop.height * scale))), Image.NEAREST)
    ImageDraw.Draw(crop).text((4, 4), label, fill=(255, 255, 0))
    return crop


def to_512(mask: np.ndarray) -> np.ndarray:
    if mask.shape[0] == 512:
        return mask
    return np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize((512, 512), Image.NEAREST)) > 127


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/content/data")
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-sm", type=int, default=12)
    ap.add_argument("--n-biohit", type=int, default=4)
    ap.add_argument("--dice-lo", type=float, default=0.75)
    ap.add_argument("--dice-hi", type=float, default=0.92)
    ap.add_argument("--sam2-ckpt", default="checkpoints/sam2.1_hiera_small.pt")
    ap.add_argument("--sam2-cfg", default="configs/sam2.1/sam2.1_hiera_s.yaml")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "README_PRIVATE.txt").write_text(
        "These images contain faces. Keep private. Do not commit or upload.\n"
        "green = ground truth, red = SegFormer, blue = SDGSAM2.\n", encoding="utf-8")

    seg = load_model("segformer", Path(args.ckpt_dir) / "diag_segformer_biohit_seed0.pt", args, device)
    sdg = load_model("sdgsam2", Path(args.ckpt_dir) / "diag_sdgsam2_biohit_seed0.pt", args, device)

    def run(dataset: str, n_pick: int, select: bool):
        ds512 = SDGTongueDataset(args.data_root, dataset, "test", 512, letterbox=True, augment=False)
        ds1024 = SDGTongueDataset(args.data_root, dataset, "test", 1024, letterbox=True, augment=False)
        cand = []
        for i in range(len(ds512)):
            item = ds512[i]
            gt = item["mask"][0].numpy() > 0.5
            if is_label_suspect(gt):
                continue
            pred = predict("segformer", seg, item["image"].unsqueeze(0).to(device), device).astype(bool)
            tp = float((pred & gt).sum())
            dice = 2 * tp / max(1.0, float(pred.sum() + gt.sum()))
            prec = tp / max(1.0, float(pred.sum()))
            if (not select) or (prec >= 0.97 and args.dice_lo <= dice <= args.dice_hi):
                cand.append((dice, i, pred))
        cand.sort(key=lambda t: t[0])
        if not cand:
            print(f"[{dataset}] no candidates")
            return []
        idx = np.unique(np.linspace(0, len(cand) - 1, min(n_pick, len(cand))).round().astype(int))
        tiles = []
        for k in idx:  # evenly spread over the Dice range, deterministic
            dice, i, pred = cand[k]
            item, item_hr = ds512[i], ds1024[i]
            img = (item["image"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            gt = item["mask"][0].numpy() > 0.5
            pred_sdg = to_512(predict("sdgsam2", sdg, item_hr["image"].unsqueeze(0).to(device), device).astype(bool))
            stem = ds512.samples[i][0].stem
            tile = draw_overlay(img, gt, [(pred, RED), (pred_sdg, BLUE)], f"{dataset} {stem} segformer Dice={dice:.2f}")
            tile.save(out_dir / f"{dataset}_{stem}.png")
            tiles.append(tile.resize((256, 256)))
        return tiles

    for dataset, n, select in (("sm", args.n_sm, True), ("biohit", args.n_biohit, False)):
        tiles = run(dataset, n, select)
        if tiles:
            cols = 4
            rows = (len(tiles) + cols - 1) // cols
            sheet = Image.new("RGB", (256 * cols, 256 * rows))
            for j, t in enumerate(tiles):
                sheet.paste(t, ((j % cols) * 256, (j // cols) * 256))
            sheet.save(out_dir / f"contact_sheet_{dataset}.png")
            print(f"[{dataset}] saved {len(tiles)} overlays + contact_sheet_{dataset}.png in {out_dir}")


if __name__ == "__main__":
    main()
