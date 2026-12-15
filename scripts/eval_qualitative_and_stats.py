"""Run 1-seed BioHit -> SM-Tongue comparison to compute per-image Wilcoxon p-values
and export privacy-safe (tightly cropped around tongue/mouth) qualitative figures.

Usage on Colab Pro:
    python scripts/eval_qualitative_and_stats.py --data-root /content/data
"""
import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import wilcoxon
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_phase1_baselines import build_segformer, dice_bce_loss
from scripts.run_phase2_sdg import build_sam2_lora, keep_largest_cc
from src.data.sdg_dataset import SDGTongueDataset
from src.evaluation.metrics import compute_sample_metrics
from src.losses.boundary_loss import BoundaryAwareLoss
from src.models.sdg_sam2 import SDGSAM2
from src.models.unet import UNet
from src.utils.repro import seed_everything


def train_model_512(model_name: str, data_root: str, epochs: int, batch_size: int, device: torch.device):
    seed_everything(0, deterministic=True)
    model = UNet(3, 1).to(device) if model_name == "unet" else build_segformer(device)
    train_ds = SDGTongueDataset(data_root, "biohit", "train", 512, letterbox=True, augment=True)
    val_ds = SDGTongueDataset(data_root, "biohit", "val", 512, letterbox=True, augment=False)
    tr_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    va_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    best_val, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        for batch in tqdm(tr_loader, desc=f"[{model_name}] ep {ep}/{epochs}", leave=False):
            x = batch["image"].to(device)
            y = batch["mask"].to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x) if model_name == "unet" else F.interpolate(
                    model((x - mean) / std).logits, size=x.shape[-2:], mode="bilinear", align_corners=False
                )
                loss = dice_bce_loss(logits, y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

        model.eval()
        dices = []
        with torch.no_grad():
            for batch in va_loader:
                x = batch["image"].to(device)
                y = (batch["mask"] > 0.5).cpu().numpy()
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(x) if model_name == "unet" else F.interpolate(
                        model((x - mean) / std).logits, size=x.shape[-2:], mode="bilinear", align_corners=False
                    )
                p = (torch.sigmoid(logits.float()) > 0.5).cpu().numpy()
                for pi, yi in zip(p[:, 0], y[:, 0]):
                    tp = float(np.logical_and(pi, yi).sum())
                    den = float(pi.sum() + yi.sum())
                    dices.append((2.0 * tp) / den if den > 0 else 1.0)
        v = float(np.mean(dices))
        if v > best_val:
            best_val = v
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: t.to(device) for k, t in best_state.items()})
    return model


def train_sdgsam2(data_root: str, sam2_ckpt: str, sam2_cfg: str, epochs: int, device: torch.device):
    seed_everything(0, deterministic=True)
    sam2_lora = build_sam2_lora(sam2_ckpt, sam2_cfg, 8, device)
    model = SDGSAM2(sam2_lora, use_freq=True, use_auto_prompt=True, use_boundary=True).to(device)
    crit = BoundaryAwareLoss(rim_weight=2.0, edge_weight=0.5)

    train_ds = SDGTongueDataset(data_root, "biohit", "train", 1024, letterbox=True, augment=True)
    val_ds = SDGTongueDataset(data_root, "biohit", "val", 1024, letterbox=True, augment=False)
    tr_loader = DataLoader(train_ds, batch_size=2, shuffle=True, num_workers=2, pin_memory=True)
    va_loader = DataLoader(val_ds, batch_size=2, shuffle=False, num_workers=2, pin_memory=True)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-4)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        for batch in tqdm(tr_loader, desc=f"[sdgsam2] ep {ep}/{epochs}", leave=False):
            x = batch["image"].to(device)
            y = batch["mask"].to(device)
            gt_box = batch["bbox"].to(device) / 1024.0
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(x)
                loss = crit(out["logits"], y) + 2.0 * F.smooth_l1_loss(out["pred_boxes_norm"], gt_box) + 0.5 * F.binary_cross_entropy_with_logits(out["coarse_logits"], y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

        model.eval()
        dices = []
        with torch.no_grad():
            for batch in va_loader:
                x = batch["image"].to(device)
                y = (batch["mask"] > 0.5).cpu().numpy()
                with torch.amp.autocast("cuda", enabled=use_amp):
                    out = model(x)
                p = (torch.sigmoid(out["logits"].float()) > 0.5).cpu().numpy()
                for pi, yi in zip(p[:, 0], y[:, 0]):
                    tp = float(np.logical_and(pi, yi).sum())
                    den = float(pi.sum() + yi.sum())
                    dices.append((2.0 * tp) / den if den > 0 else 1.0)
        v = float(np.mean(dices))
        if v > best_val:
            best_val = v
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: t.to(device) for k, t in best_state.items()})
    return model


@torch.no_grad()
def predict_all_sm(model_name: str, model, data_root: str, device: torch.device) -> List[Dict]:
    img_size = 1024 if model_name == "sdgsam2" else 512
    hd_scale = 0.5 if model_name == "sdgsam2" else 1.0
    ds = SDGTongueDataset(data_root, "sm", "test", img_size, letterbox=True, augment=False)
    loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=2, pin_memory=True)

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    use_amp = device.type == "cuda"
    model.eval()

    rows = []
    for batch in tqdm(loader, desc=f"eval {model_name}", leave=False):
        x = batch["image"].to(device)
        with torch.amp.autocast("cuda", enabled=use_amp):
            if model_name == "unet":
                logits = model(x)
            elif model_name == "segformer":
                logits = F.interpolate(model((x - mean) / std).logits, size=(512, 512), mode="bilinear", align_corners=False)
            else:
                logits = model(x)["logits"]

        probs = torch.sigmoid(logits.float())
        if img_size != 512:
            probs = F.interpolate(probs, size=(512, 512), mode="bilinear", align_corners=False)
            gt_resized = F.interpolate(batch["mask"].float(), size=(512, 512), mode="nearest")
            img_resized = F.interpolate(batch["image"].float(), size=(512, 512), mode="bilinear", align_corners=False)
        else:
            gt_resized = batch["mask"].float()
            img_resized = batch["image"].float()

        preds = (probs > 0.5).cpu().numpy()
        gts = (gt_resized > 0.5).cpu().numpy()
        imgs = img_resized.cpu().numpy()

        for stem, im, p, t in zip(batch["stem"], imgs, preds[:, 0], gts[:, 0]):
            if model_name == "sdgsam2":
                p = keep_largest_cc(p)
            m = compute_sample_metrics(p, t)
            rows.append({"stem": stem, "dice": m["dice"], "hd95": m["hd95"] * (1.0 if img_size == 512 else 1.0), "img": im, "pred": p, "gt": t})
    return rows


def tight_tongue_crop(img: np.ndarray, gt: np.ndarray, pad: int = 35):
    """Tightly crop around GT tongue region to protect facial privacy in SM-Tongue."""
    ys, xs = np.where(gt > 0)
    h, w = gt.shape
    y1, y2 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad)
    x1, x2 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad)
    return img[:, y1:y2, x1:x2], (y1, y2, x1, x2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/content/data")
    ap.add_argument("--sam2-ckpt", default="checkpoints/sam2.1_hiera_small.pt")
    ap.add_argument("--sam2-cfg", default="configs/sam2.1/sam2.1_hiera_s.yaml")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    unet = train_model_512("unet", args.data_root, 20, 4, device)
    r_unet = predict_all_sm("unet", unet, args.data_root, device)
    del unet; torch.cuda.empty_cache()

    segf = train_model_512("segformer", args.data_root, 25, 8, device)
    r_segf = predict_all_sm("segformer", segf, args.data_root, device)
    del segf; torch.cuda.empty_cache()

    sdg = train_sdgsam2(args.data_root, args.sam2_ckpt, args.sam2_cfg, 20, device)
    r_sdg = predict_all_sm("sdgsam2", sdg, args.data_root, device)
    del sdg; torch.cuda.empty_cache()

    # Save per-image CSV and compute Wilcoxon p-values (n=409)
    out_csv = Path("outputs/metrics/per_image_sm_seed0.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["stem", "unet_dice", "unet_hd95", "segf_dice", "segf_hd95", "sdg_dice", "sdg_hd95"])
        for u, s, o in zip(r_unet, r_segf, r_sdg):
            w.writerow([o["stem"], u["dice"], u["hd95"], s["dice"], s["hd95"], o["dice"], o["hd95"]])

    u_d = np.array([r["dice"] for r in r_unet])
    s_d = np.array([r["dice"] for r in r_segf])
    o_d = np.array([r["dice"] for r in r_sdg])
    u_h = np.array([r["hd95"] for r in r_unet])
    s_h = np.array([r["hd95"] for r in r_segf])
    o_h = np.array([r["hd95"] for r in r_sdg])

    print("\n=== Wilcoxon Signed-Rank Test on SM-Tongue (n=409) ===")
    print(f"SDGSAM2 vs U-Net     | Dice p={wilcoxon(o_d, u_d).pvalue:.2e} | HD95 p={wilcoxon(o_h, u_h).pvalue:.2e}")
    print(f"SDGSAM2 vs SegFormer | Dice p={wilcoxon(o_d, s_d).pvalue:.2e} | HD95 p={wilcoxon(o_h, s_h).pvalue:.2e}")

    # Pick 5 illustrative cases where SDGSAM2 beats SegFormer most clearly
    gaps = o_d - s_d
    top_idx = np.argsort(gaps)[::-1][:5]

    fig, axes = plt.subplots(len(top_idx), 5, figsize=(14, 2.8 * len(top_idx)))
    col_titles = ["Input (Cropped)", "Ground Truth", "U-Net", "SegFormer", "SDGSAM2 (Ours)"]
    for row_i, idx in enumerate(top_idx):
        im_c, (y1, y2, x1, x2) = tight_tongue_crop(r_sdg[idx]["img"], r_sdg[idx]["gt"])
        im_vis = np.transpose(im_c, (1, 2, 0))
        panels = [
            None,
            r_sdg[idx]["gt"][y1:y2, x1:x2],
            r_unet[idx]["pred"][y1:y2, x1:x2],
            r_segf[idx]["pred"][y1:y2, x1:x2],
            r_sdg[idx]["pred"][y1:y2, x1:x2],
        ]
        scores = [
            "",
            "GT",
            f"Dice {r_unet[idx]['dice']:.3f}",
            f"Dice {r_segf[idx]['dice']:.3f}",
            f"Dice {r_sdg[idx]['dice']:.3f}",
        ]
        for col_j in range(5):
            ax = axes[row_i, col_j]
            ax.imshow(im_vis)
            if panels[col_j] is not None:
                ax.contour(panels[col_j], levels=[0.5], colors=["lime" if col_j == 1 else "cyan"], linewidths=1.8)
                ax.text(5, 16, scores[col_j], color="yellow", fontsize=8, bbox=dict(facecolor="black", alpha=0.55, pad=1.5))
            if row_i == 0:
                ax.set_title(col_titles[col_j], fontsize=10, fontweight="bold")
            ax.axis("off")

    fig_path = Path("outputs/figures/qualitative_sm_comparison.png")
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
    print(f"Saved privacy-safe qualitative figure to {fig_path}")


if __name__ == "__main__":
    main()
