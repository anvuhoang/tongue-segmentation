"""Phase 2 Prompt-Free SDG training, evaluation, and ablation runner.

Unlike Phase 1's oracle SAM2 check, this script NEVER uses GT bounding boxes at
validation or test time. AutoPromptHead predicts the box/coarse prior directly.

Examples:
    # Full SDGSAM2 (BioHit -> all targets, 3 seeds)
    python scripts/run_phase2_sdg.py --source biohit --targets biohit sm expert --seeds 0 1 2 --data-root /content/data

    # Ablation: disable boundary refinement
    python scripts/run_phase2_sdg.py --source biohit --no-boundary --tag no_boundary --data-root /content/data
"""
import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.ndimage import label as cc_label
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.sdg_dataset import SDGTongueDataset
from src.evaluation.metrics import compute_sample_metrics, summarize_metrics
from src.losses.boundary_loss import BoundaryAwareLoss
from src.models.sdg_sam2 import SDGSAM2, spatial_illumination_aug
from src.models.spectral_mining import mine_views
from src.models.spectral_consensus import ConsensusSDGSAM2, consensus_losses
from src.models.spectral_consistency import hierarchical_spectral_consistency
from src.models.spectral_shape import SpectralAuxSDGSAM2, SpectralSDGSAM2, spectral_losses
from src.utils.repro import seed_everything


def build_sam2_lora(checkpoint: str, config: str, rank: int, device: torch.device):
    try:
        from sam2.build_sam import build_sam2  # type: ignore[import-not-found]
        from peft import LoraConfig, get_peft_model  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Install sam2 and peft: pip install peft git+https://github.com/facebookresearch/sam2.git"
        ) from exc

    sam2_model = build_sam2(config, checkpoint, device=device)
    for p in sam2_model.parameters():
        p.requires_grad = False

    # rank <= 0 means a fully frozen image encoder (no LoRA); decoder and heads still train.
    if rank > 0:
        lora_cfg = LoraConfig(
            r=rank,
            lora_alpha=rank * 2,
            target_modules=["qkv", "proj"],
            lora_dropout=0.05,
            bias="none",
        )
        sam2_model.image_encoder = get_peft_model(sam2_model.image_encoder, lora_cfg)
    for p in sam2_model.sam_mask_decoder.parameters():
        p.requires_grad = True
    return sam2_model


def keep_largest_cc(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest connected foreground component to remove stray specks."""
    labeled, num_features = cc_label(mask)
    if num_features <= 1:
        return mask
    counts = np.bincount(labeled.ravel())
    counts[0] = 0  # ignore background
    largest_id = int(counts.argmax())
    return labeled == largest_id


@torch.no_grad()
def evaluate_prompt_free(
    model: SDGSAM2,
    loader: DataLoader,
    device: torch.device,
    fast_val: bool = False,
    keep_lcc: bool = True,
) -> Dict[str, float]:
    """Evaluate strictly without GT boxes (100% prompt-free)."""
    model.eval()
    records = []
    use_amp = device.type == "cuda"
    for batch in loader:
        images = batch["image"].to(device)
        with torch.amp.autocast("cuda", enabled=use_amp):
            out = model(images)
        preds = (torch.sigmoid(out["logits"].float()) > 0.5).cpu().numpy()
        targets = (batch["mask"] > 0.5).cpu().numpy()
        for p, t in zip(preds[:, 0], targets[:, 0]):
            if fast_val:
                tp = float(np.logical_and(p, t).sum())
                denom = float(p.sum() + t.sum())
                records.append({"dice": (2.0 * tp) / denom if denom > 0 else 1.0, "iou": 0.0, "hd95": 0.0})
            else:
                if keep_lcc:
                    p = keep_largest_cc(p)
                records.append(compute_sample_metrics(p, t))
    return summarize_metrics(records)


def train_and_eval_seed(args, seed: int, device: torch.device) -> List[Dict]:
    seed_everything(seed, deterministic=True)
    img_size = 1024

    sam2_lora = build_sam2_lora(args.sam2_ckpt, args.sam2_cfg, args.lora_rank, device)
    if args.spectral_consensus:
        model = ConsensusSDGSAM2(
            sam2_lora,
            use_freq=not args.no_freq,
            use_boundary=not args.no_boundary,
            dual_view=not args.no_spec_consistency,
            k=args.spec_k,
            k_low=args.spec_k_low,
            n_angles=args.spec_angles,
            img_size=img_size,
            test_views=args.test_views,
            prompt_drop=args.prompt_drop,
            prompt_noise=(0.0, 0.0, 0.0) if args.no_prompt_noise else (0.03, 0.10, 0.02),
        ).to(device)
        # Pass 2 reads the contour as a dense mask prompt: let SAM2 learn that input.
        for p in sam2_lora.sam_prompt_encoder.mask_downscaling.parameters():
            p.requires_grad = True
    elif args.spectral_aux:
        model = SpectralAuxSDGSAM2(
            sam2_lora,
            use_freq=not args.no_freq,
            use_boundary=not args.no_boundary,
            dual_view=not args.no_spec_consistency,
            k=args.spec_k,
            k_low=args.spec_k_low,
        ).to(device)
    elif args.spectral:
        model = SpectralSDGSAM2(
            sam2_lora,
            use_freq=not args.no_freq,
            use_boundary=not args.no_boundary,
            dual_view=not args.no_spec_consistency,
            use_mask_prompt=not args.no_mask_prompt,
            use_contour_refine=not args.no_contour_refine,
            k=args.spec_k,
            k_low=args.spec_k_low,
            n_angles=args.spec_angles,
        ).to(device)
        if not args.no_mask_prompt:
            # Let SAM2 learn to read the contour-derived dense prompt (small conv stack).
            for p in sam2_lora.sam_prompt_encoder.mask_downscaling.parameters():
                p.requires_grad = True
    else:
        model = SDGSAM2(
            sam2_lora,
            use_freq=not args.no_freq,
            use_auto_prompt=not args.no_auto_prompt,
            use_boundary=not args.no_boundary,
        ).to(device)

    seg_criterion = BoundaryAwareLoss(
        rim_weight=0.0 if args.no_boundary else args.rim_weight,
        edge_weight=0.0 if args.no_boundary else args.edge_weight,
    )

    n_max = args.max_samples
    train_ds = SDGTongueDataset(
        args.data_root, args.source, "train", img_size, letterbox=True, augment=True, max_samples=n_max
    )
    val_ds = SDGTongueDataset(
        args.data_root, args.source, "val", img_size, letterbox=True, augment=False, max_samples=n_max
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    if args.init_ckpt:
        # cheap pilot: continue from an already trained checkpoint instead of training from scratch
        state = torch.load(args.init_ckpt, map_location=device)
        model.load_state_dict(state, strict=True)
        print(f"[init] loaded {args.init_ckpt}")
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    accum = max(1, args.accum_steps)
    best_val = -1.0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        log_sums: Dict[str, float] = {}
        n_iters = len(train_loader)
        pbar = tqdm(train_loader, desc=f"[sdg-{args.tag}|seed={seed}] ep {epoch}/{args.epochs}", leave=False)
        for it, batch in enumerate(pbar):
            images = batch["image"].to(device)
            targets = batch["mask"].to(device)
            gt_boxes_norm = batch["bbox"].to(device) / float(img_size)
            images_clean = images
            if args.illum_aug:
                # local style: smooth random shading, mask unchanged (FFT amplitude mix still runs inside the model)
                images = spatial_illumination_aug(images, p=args.illum_p, max_dark=args.illum_max_dark)
            spec_on = (args.spec_cons or args.spec_mine != "none") and epoch > args.spec_cons_warmup
            if spec_on:
                # teacher view: same model, clean image, no FFT mix (eval mode), no gradient
                model.eval()
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
                    out_ref = model(images_clean)
                    if args.spec_mine != "none":
                        # the student sees the hardest (or a random, for the control) of k perturbed views; the label is
                        # unchanged because darkening / brightening / shadows move no geometry
                        images, mine_stats = mine_views(model, images_clean, out_ref, mode=args.spec_mine,
                                                        k=args.mine_k, k_low=args.spec_k_low, k_high=args.spec_k,
                                                        n_angles=args.spec_angles)
                model.train()

            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(images)
                if args.spectral_consensus:
                    n_views = int(out["n_views"])
                    tgt_v = targets.repeat(n_views, 1, 1, 1)
                    box_v = gt_boxes_norm.repeat(n_views, 1)
                    loss = seg_criterion(out["logits"], tgt_v)
                    loss = loss + args.pass1_weight * seg_criterion(out["logits1"], tgt_v)
                    loss = loss + args.box_weight * F.smooth_l1_loss(out["pred_boxes_norm"], box_v)
                    loss = loss + 0.5 * F.binary_cross_entropy_with_logits(out["coarse_logits"], tgt_v)
                    with torch.amp.autocast("cuda", enabled=False):
                        spec = consensus_losses(
                            out, k=args.spec_k, k_low=args.spec_k_low,
                            coef_weight=args.coef_weight, cons_weight=args.cons_weight,
                        )
                    loss = loss + spec["total"]
                elif args.spectral or args.spectral_aux:
                    n_views = int(out["n_views"])
                    tgt_v = targets.repeat(n_views, 1, 1, 1)
                    box_v = gt_boxes_norm.repeat(n_views, 1)
                    loss = seg_criterion(out["logits"], tgt_v)
                    loss = loss + 0.5 * F.binary_cross_entropy_with_logits(out["coarse_logits"], tgt_v)
                    with torch.amp.autocast("cuda", enabled=False):
                        spec = spectral_losses(
                            out,
                            tgt_v,
                            box_v,
                            n_angles=args.spec_angles,
                            k=args.spec_k,
                            k_low=args.spec_k_low,
                            coef_weight=args.coef_weight,
                            region_weight=args.region_weight,
                            box_weight=args.box_weight,
                            cons_weight=args.cons_weight,
                            measure_at_gt_center=args.spectral_aux,
                        )
                    loss = loss + spec["total"]
                else:
                    loss = seg_criterion(out["logits"], targets)

                if not (args.spectral or args.spectral_aux or args.spectral_consensus) and not args.no_auto_prompt:
                    box_loss = F.smooth_l1_loss(out["pred_boxes_norm"], gt_boxes_norm)
                    coarse_loss = F.binary_cross_entropy_with_logits(out["coarse_logits"], targets)
                    loss = loss + args.box_weight * box_loss + 0.5 * coarse_loss
                if spec_on:
                    with torch.amp.autocast("cuda", enabled=False):
                        sc = hierarchical_spectral_consistency(
                            out, out_ref, levels=args.spec_cons_levels,
                            k_low=args.spec_k_low, k_high=args.spec_k, n_angles=args.spec_angles,
                        )
                    loss = loss + args.spec_cons_weight * sc["total"]

            # accum == 1 reproduces the original zero_grad -> backward -> step order exactly.
            if it % accum == 0:
                optimizer.zero_grad()
            scaler.scale(loss / accum).backward()
            if (it + 1) % accum == 0 or (it + 1) == n_iters:
                scaler.step(optimizer)
                scaler.update()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

            log_sums["loss"] = log_sums.get("loss", 0.0) + loss.item()
            if spec_on and args.spec_mine != "none":
                for key, val in mine_stats.items():
                    log_sums[key] = log_sums.get(key, 0.0) + val
            if spec_on:
                for key in ("box", "low", "high"):
                    log_sums["sc_" + key] = log_sums.get("sc_" + key, 0.0) + float(sc[key].detach())
            if args.spectral_consensus:
                for key in ("cons1", "cons2"):
                    log_sums[key] = log_sums.get(key, 0.0) + float(spec[key])
            elif args.spectral or args.spectral_aux:
                for key in ("coef", "region", "box", "cons", "center"):
                    log_sums[key] = log_sums.get(key, 0.0) + float(spec[key])

        if args.spectral_consensus:
            model.test_views = args.val_views
        val_stats = evaluate_prompt_free(model, val_loader, device, fast_val=True)
        log_txt = " ".join(f"{k}={v / max(1, n_iters):.4f}" for k, v in log_sums.items())
        print(f"[{args.tag}|seed={seed}] epoch {epoch}/{args.epochs} | {log_txt} | val_dice={val_stats['dice_mean']:.4f}")
        if val_stats["dice_mean"] > best_val:
            best_val = val_stats["dice_mean"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        if args.save_ckpt_dir:
            ckpt_dir = Path(args.save_ckpt_dir)
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save(best_state, ckpt_dir / f"{args.tag}_{args.source}_seed{seed}.pt")
    if args.spectral_consensus:
        model.test_views = args.test_views

    results = []
    for tgt in args.targets:
        test_ds = SDGTongueDataset(
            args.data_root, tgt, "test", img_size, letterbox=True, augment=False, max_samples=n_max
        )
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
        stats = evaluate_prompt_free(model, test_loader, device, keep_lcc=not args.no_lcc)
        row = {"model": f"sdg_sam2_{args.tag}", "source": args.source, "target": tgt, "seed": seed, **stats}
        results.append(row)
        print(
            f"seed={seed} | {args.source} -> {tgt:6s} | "
            f"Dice={stats['dice_mean']:.4f} (p5={stats['dice_p5']:.4f}) | "
            f"IoU={stats['iou_mean']:.4f} | HD95={stats['hd95_mean']:.2f}"
        )
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="biohit", choices=["biohit", "sm", "expert"])
    ap.add_argument("--targets", nargs="+", default=["biohit", "sm", "expert"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--data-root", default="/content/data")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--rim-weight", type=float, default=2.0)
    ap.add_argument("--edge-weight", type=float, default=0.5)
    ap.add_argument("--box-weight", type=float, default=2.0)
    ap.add_argument("--no-freq", action="store_true")
    ap.add_argument("--no-auto-prompt", action="store_true")
    ap.add_argument("--no-boundary", action="store_true")
    ap.add_argument("--no-lcc", action="store_true")
    ap.add_argument("--accum-steps", type=int, default=1,
                    help="gradient accumulation; use --batch-size 2 --accum-steps 2 if batch 4 runs out of memory")
    ap.add_argument("--max-samples", type=int, default=None,
                    help="smoke test only: cap train/val/test images per split (never for reported results)")
    # Spectral Shape Prompting (off by default; the flags below only matter with --spectral)
    ap.add_argument("--spectral", action="store_true", help="use SpectralSDGSAM2 (contour-spectrum prompting)")
    ap.add_argument("--spectral-aux", action="store_true",
                    help="version B: SDGSAM2 prompts unchanged, contour spectrum only as an auxiliary (SDF + losses)")
    ap.add_argument("--spectral-consensus", action="store_true",
                    help="version C: box pass, contour spectrum measured on SAM2 masks across style views, "
                         "median consensus re-prompts a second SAM2 pass")
    ap.add_argument("--test-views", type=int, default=8, help="version C: style views at test time (0 = clean only)")
    ap.add_argument("--val-views", type=int, default=2, help="version C: style views for per-epoch validation")
    ap.add_argument("--pass1-weight", type=float, default=0.5, help="version C: segmentation loss weight on pass 1")
    ap.add_argument("--prompt-drop", type=float, default=0.1, help="version C: chance to drop the mask prompt in training")
    ap.add_argument("--no-prompt-noise", action="store_true", help="version C ablation: no prompt corruption")
    ap.add_argument("--save-ckpt-dir", default=None, help="save the best state of every seed here")
    ap.add_argument("--no-spec-consistency", action="store_true", help="ablation: single FFT view, no invariance loss")
    ap.add_argument("--no-mask-prompt", action="store_true", help="ablation: box prompt only")
    ap.add_argument("--no-contour-refine", action="store_true", help="ablation: low-order contour only")
    ap.add_argument("--spec-k", type=int, default=16)
    ap.add_argument("--spec-k-low", type=int, default=4)
    ap.add_argument("--spec-angles", type=int, default=64)
    ap.add_argument("--coef-weight", type=float, default=5.0)
    ap.add_argument("--region-weight", type=float, default=1.0)
    ap.add_argument("--cons-weight", type=float, default=1.0)
    ap.add_argument("--illum-aug", action="store_true",
                    help="spatial illumination augmentation (smooth random shading, labels unchanged) in training")
    ap.add_argument("--illum-p", type=float, default=0.8, help="chance to shade each training image")
    ap.add_argument("--illum-max-dark", type=float, default=1.6, help="max log-darkening of the shadow (1.6 = x0.2)")
    ap.add_argument("--spec-cons", action="store_true",
                    help="two-spectra: contour-spectrum consistency between clean and perturbed views (train only)")
    ap.add_argument("--spec-cons-levels", nargs="+", default=["box", "low", "high"], choices=["box", "low", "high"],
                    help="box = AutoPromptHead box, low = coarse mask orders<=spec-k-low, high = final mask orders<=spec-k")
    ap.add_argument("--spec-mine", choices=["none", "mined", "random"], default="none",
                    help="two-spectra hard-view mining: train on the perturbed view (dark / bright / shadow) with the largest "
                         "contour-spectrum disagreement (mined) or on a random one from the same pool (random control); "
                         "uses the --spec-cons consistency loss as well")
    ap.add_argument("--init-ckpt", default=None,
                    help="start from this state_dict (e.g. the base seed-0 checkpoint) -> short fine-tuning pilots")
    ap.add_argument("--mine-k", type=int, default=4, help="candidate views per image for --spec-mine")
    ap.add_argument("--spec-cons-weight", type=float, default=1.0)
    ap.add_argument("--spec-cons-warmup", type=int, default=2, help="epochs before the consistency is switched on")
    ap.add_argument("--tag", default="full")
    ap.add_argument("--sam2-ckpt", default="checkpoints/sam2.1_hiera_small.pt")
    ap.add_argument("--sam2-cfg", default="configs/sam2.1/sam2.1_hiera_s.yaml")
    ap.add_argument("--out-csv", default=None)
    args = ap.parse_args()
    if sum([args.spectral, args.spectral_aux, args.spectral_consensus]) > 1:
        ap.error("--spectral, --spectral-aux and --spectral-consensus are mutually exclusive")
    if args.spectral and args.tag == "full":
        args.tag = "spectral"  # never overwrite the original full-model CSV by accident
    if (args.spec_cons or args.spec_mine != "none") and (args.spectral or args.spectral_aux or args.spectral_consensus):
        ap.error("--spec-cons / --spec-mine work on the base SDGSAM2 model only")
    if args.spec_mine != "none" and args.illum_aug:
        ap.error("--spec-mine replaces --illum-aug (do not combine them)")
    if (args.spec_cons or args.spec_mine != "none") and args.no_auto_prompt and set(args.spec_cons_levels) & {"box", "low"}:
        ap.error("--spec-cons levels box/low need the AutoPromptHead")
    if args.tag == "full" and args.spec_mine != "none":
        args.tag = f"mine_{args.spec_mine}"
    if args.tag == "full" and (args.illum_aug or args.spec_cons):
        lv = "".join(l[0] for l in args.spec_cons_levels)  # e.g. 'blh'
        args.tag = ("illum" if args.illum_aug else "fft") + (f"_spec{lv}" if args.spec_cons else "")
    if args.spectral_aux and args.tag == "full":
        args.tag = "spectral_aux"
    if args.spectral_consensus and args.tag == "full":
        args.tag = "consensus"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_rows: List[Dict] = []
    for seed in args.seeds:
        all_rows.extend(train_and_eval_seed(args, seed, device))

    out_path = Path(args.out_csv or f"outputs/metrics/phase2_sdg_{args.tag}_{args.source}.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"Saved results to {out_path}")

    print("\n=== Multi-seed Summary (Prompt-Free) ===")
    for tgt in args.targets:
        sub = [r for r in all_rows if r["target"] == tgt]
        d = np.array([r["dice_mean"] for r in sub])
        h = np.array([r["hd95_mean"] for r in sub])
        p5 = np.array([r["dice_p5"] for r in sub])
        print(
            f"{args.source} -> {tgt:6s} | "
            f"Dice: {d.mean():.4f} ± {d.std():.4f} | "
            f"p5: {p5.mean():.4f} | HD95: {h.mean():.2f} ± {h.std():.2f}"
        )


if __name__ == "__main__":
    main()
