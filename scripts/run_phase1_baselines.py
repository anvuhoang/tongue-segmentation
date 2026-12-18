"""Phase 1 SDG baseline & ceiling check runner (multi-seed, deterministic).

Supports:
  - sam2_zeroshot : Zero-shot SAM2 with GT bounding box prompt (ceiling check)
  - sam2_lora     : Fine-tune SAM2 mask decoder + LoRA on image encoder on 1 source
  - segformer     : Pretrained SegFormer (mit-b2) fine-tuned on 1 source
  - unet          : Baseline U-Net trained from scratch on 1 source

Example:
    python scripts/run_phase1_baselines.py --model sam2_zeroshot --data-root /content/data
    python scripts/run_phase1_baselines.py --model segformer --source biohit --targets biohit sm expert --seeds 0 1 2
"""
import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.sdg_dataset import SDGTongueDataset
from src.evaluation.metrics import compute_sample_metrics, summarize_metrics
from src.losses.boundary_loss import BoundaryAwareLoss
from src.models.sdg_sam2 import fft_amplitude_mix
from src.models.unet import UNet
from src.utils.repro import seed_everything


def dice_bce_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    dice_loss = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
    return bce + dice_loss.mean()


def build_deeplabv3(device: torch.device):
    from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights, deeplabv3_resnet50

    model = deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.DEFAULT)
    model.classifier[-1] = torch.nn.Conv2d(256, 1, kernel_size=1)
    model.aux_classifier = None
    return model.to(device)


class MixStyleHook:
    """MixStyle (Zhou et al., ICLR 2021) applied to 4D feature maps during training."""

    def __init__(self, p: float = 0.5, alpha: float = 0.1, eps: float = 1e-6) -> None:
        self.p = p
        self.alpha = alpha
        self.eps = eps
        self.beta = torch.distributions.Beta(alpha, alpha)

    def __call__(self, module, inp, out):
        x = out[0] if isinstance(out, tuple) else out
        if not module.training or x.dim() != 4 or x.size(0) < 2 or torch.rand(1).item() > self.p:
            return out

        b = x.size(0)
        mu = x.mean(dim=(2, 3), keepdim=True)
        var = x.var(dim=(2, 3), unbiased=False, keepdim=True)
        sig = (var + self.eps).sqrt()
        x_normed = (x - mu) / sig

        lam = self.beta.sample((b, 1, 1, 1)).to(x.device, dtype=x.dtype)
        perm = torch.randperm(b, device=x.device)
        mu2, sig2 = mu[perm], sig[perm]
        mu_mix = mu * lam + mu2 * (1.0 - lam)
        sig_mix = sig * lam + sig2 * (1.0 - lam)
        x_mix = x_normed * sig_mix + mu_mix
        return (x_mix, *out[1:]) if isinstance(out, tuple) else x_mix


def build_segformer(device: torch.device, use_mixstyle: bool = False):
    try:
        from transformers import SegformerForSemanticSegmentation  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError("Install transformers: pip install transformers") from exc

    model = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/mit-b2",
        num_labels=1,
        ignore_mismatched_sizes=True,
    )
    if use_mixstyle:
        # Hook into the first two hierarchical stages of MiT-B2
        for idx in (0, 1):
            model.segformer.encoder.block[idx][-1].register_forward_hook(MixStyleHook(p=0.5, alpha=0.1))
    return model.to(device)


def build_mobilesam_lora(checkpoint: str, rank: int, device: torch.device):
    try:
        from mobile_sam import sam_model_registry  # type: ignore[import-not-found]
        from peft import LoraConfig, get_peft_model  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Install MobileSAM & peft: pip install peft git+https://github.com/ChaoningZhang/MobileSAM.git"
        ) from exc

    model = sam_model_registry["vit_t"](checkpoint=checkpoint).to(device)
    for p in model.parameters():
        p.requires_grad = False

    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=rank * 2,
        target_modules=["qkv", "proj"],
        lora_dropout=0.05,
        bias="none",
    )
    model.image_encoder = get_peft_model(model.image_encoder, lora_cfg)
    for p in model.mask_decoder.parameters():
        p.requires_grad = True
    return model


def forward_mobilesam_prompt_free(model, images: torch.Tensor) -> torch.Tensor:
    """Prompt-free MobileSAM forward using full-image box (no GT box at test time)."""
    mean = torch.tensor([0.485, 0.456, 0.406], device=images.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=images.device).view(1, 3, 1, 1)
    x = (images - mean) / std
    image_embed = model.image_encoder(x)

    b, _, h, w = images.shape
    full_box = torch.tensor([[0.0, 0.0, float(w - 1), float(h - 1)]], device=images.device)
    logits_list = []
    for i in range(b):
        sparse_emb, dense_emb = model.prompt_encoder(
            points=None,
            boxes=full_box.unsqueeze(0),
            masks=None,
        )
        low_res_masks, _ = model.mask_decoder(
            image_embeddings=image_embed[i : i + 1],
            image_pe=model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_emb,
            dense_prompt_embeddings=dense_emb,
            multimask_output=False,
        )
        upscaled = F.interpolate(low_res_masks, size=(h, w), mode="bilinear", align_corners=False)
        logits_list.append(upscaled)
    return torch.cat(logits_list, dim=0)


def build_sam2(checkpoint: str, config: str, device: torch.device):
    try:
        from sam2.build_sam import build_sam2 as _build_sam2  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Install SAM2: pip install git+https://github.com/facebookresearch/sam2.git"
        ) from exc
    return _build_sam2(config, checkpoint, device=device)


def forward_sam2_box(sam2_model, images: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """Run SAM2 image encoder + prompt encoder (box) + mask decoder for a batch."""
    # Normalize to ImageNet stats expected by SAM2
    mean = torch.tensor([0.485, 0.456, 0.406], device=images.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=images.device).view(1, 3, 1, 1)
    x = (images - mean) / std

    backbone_out = sam2_model.forward_image(x)
    _, vision_feats, _, feat_sizes = sam2_model._prepare_backbone_features(backbone_out)
    if sam2_model.directly_add_no_mem_embed:
        vision_feats[-1] = vision_feats[-1] + sam2_model.no_mem_embed

    feats = [
        feat.permute(1, 2, 0).view(images.shape[0], -1, *feat_size)
        for feat, feat_size in zip(vision_feats[::-1], feat_sizes[::-1])
    ][::-1]
    image_embed = feats[-1]
    high_res_feats = feats[:-1]

    logits_list = []
    for i in range(images.shape[0]):
        sparse_emb, dense_emb = sam2_model.sam_prompt_encoder(
            points=None,
            boxes=boxes[i : i + 1].unsqueeze(1),
            masks=None,
        )
        low_res_masks, _, _, _ = sam2_model.sam_mask_decoder(
            image_embeddings=image_embed[i : i + 1],
            image_pe=sam2_model.sam_prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_emb,
            dense_prompt_embeddings=dense_emb,
            multimask_output=False,
            repeat_image=False,
            high_res_features=[f[i : i + 1] for f in high_res_feats],
        )
        upscaled = F.interpolate(
            low_res_masks,
            size=images.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        logits_list.append(upscaled)
    return torch.cat(logits_list, dim=0)


def apply_lora_to_sam2(sam2_model, rank: int = 8):
    try:
        from peft import LoraConfig, get_peft_model  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError("Install peft: pip install peft") from exc

    for p in sam2_model.parameters():
        p.requires_grad = False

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


def predict_logits(model_name: str, model, batch: Dict, device: torch.device) -> torch.Tensor:
    images = batch["image"].to(device)
    if model_name == "unet":
        return model(images)
    if model_name == "deeplabv3":
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        return model((images - mean) / std)["out"]
    if model_name in {"segformer", "segformer_mixstyle"}:
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        out = model((images - mean) / std).logits
        return F.interpolate(out, size=images.shape[-2:], mode="bilinear", align_corners=False)
    if model_name == "mobilesam":
        return forward_mobilesam_prompt_free(model, images)
    if model_name in {"sam2_zeroshot", "sam2_lora"}:
        boxes = batch["bbox"].to(device)
        return forward_sam2_box(model, images, boxes)
    raise ValueError(f"Unsupported model: {model_name}")


@torch.no_grad()
def evaluate_loader(
    model_name: str, model, loader: DataLoader, device: torch.device, fast_val: bool = False
) -> Dict[str, float]:
    model.eval()
    records = []
    use_amp = device.type == "cuda"
    for batch in loader:
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = predict_logits(model_name, model, batch, device)
        preds = (torch.sigmoid(logits.float()) > 0.5).cpu().numpy()
        targets = (batch["mask"] > 0.5).cpu().numpy()
        for p, t in zip(preds[:, 0], targets[:, 0]):
            if fast_val:
                tp = float(np.logical_and(p, t).sum())
                denom = float(p.sum() + t.sum())
                records.append({"dice": (2.0 * tp) / denom if denom > 0 else 1.0, "iou": 0.0, "hd95": 0.0})
            else:
                records.append(compute_sample_metrics(p, t))
    return summarize_metrics(records)


def run_single_seed(args, seed: int, device: torch.device) -> List[Dict]:
    seed_everything(seed, deterministic=True)
    img_size = 1024 if (args.model.startswith("sam2") or args.model == "mobilesam") else args.image_size

    if args.model == "unet":
        model = UNet(3, 1).to(device)
    elif args.model == "deeplabv3":
        model = build_deeplabv3(device)
    elif args.model == "segformer":
        model = build_segformer(device, use_mixstyle=False)
    elif args.model == "segformer_mixstyle":
        model = build_segformer(device, use_mixstyle=True)
    elif args.model == "mobilesam":
        model = build_mobilesam_lora(args.mobilesam_ckpt, args.lora_rank, device)
    elif args.model == "sam2_zeroshot":
        model = build_sam2(args.sam2_ckpt, args.sam2_cfg, device)
    elif args.model == "sam2_lora":
        model = apply_lora_to_sam2(build_sam2(args.sam2_ckpt, args.sam2_cfg, device), rank=args.lora_rank)
    else:
        raise ValueError(args.model)

    if args.model != "sam2_zeroshot":
        train_ds = SDGTongueDataset(args.data_root, args.source, "train", img_size, letterbox=True, augment=True)
        val_ds = SDGTongueDataset(args.data_root, args.source, "val", img_size, letterbox=True, augment=False)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
        use_amp = device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        # Optional controls that give a baseline the same training recipe as SDGSAM2.
        seg_loss = BoundaryAwareLoss(rim_weight=2.0, edge_weight=0.5) if args.boundary_loss else dice_bce_loss

        best_val = -1.0
        best_state = None
        for epoch in range(1, args.epochs + 1):
            model.train()
            pbar = tqdm(train_loader, desc=f"[{args.model}{args.tag}|seed={seed}] ep {epoch}/{args.epochs}", leave=False)
            for batch in pbar:
                targets = batch["mask"].to(device)
                if args.fft_mix:
                    batch["image"] = fft_amplitude_mix(batch["image"].to(device))
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = predict_logits(args.model, model, batch, device)
                    loss = seg_loss(logits, targets)
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                pbar.set_postfix(loss=f"{loss.item():.4f}")

            val_stats = evaluate_loader(args.model, model, val_loader, device, fast_val=True)
            if val_stats["dice_mean"] > best_val:
                best_val = val_stats["dice_mean"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    results = []
    for tgt in args.targets:
        test_ds = SDGTongueDataset(args.data_root, tgt, "test", img_size, letterbox=True, augment=False)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
        stats = evaluate_loader(args.model, model, test_loader, device)
        row = {"model": f"{args.model}{args.tag}", "source": args.source, "target": tgt, "seed": seed, **stats}
        results.append(row)
        print(
            f"seed={seed} | {args.source} -> {tgt:6s} | "
            f"Dice={stats['dice_mean']:.4f} (p5={stats['dice_p5']:.4f}) | "
            f"IoU={stats['iou_mean']:.4f} | HD95={stats['hd95_mean']:.2f}"
        )
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model",
        required=True,
        choices=[
            "unet",
            "deeplabv3",
            "segformer",
            "segformer_mixstyle",
            "mobilesam",
            "sam2_zeroshot",
            "sam2_lora",
        ],
    )
    ap.add_argument("--source", default="biohit", choices=["biohit", "sm", "expert"])
    ap.add_argument("--targets", nargs="+", default=["biohit", "sm", "expert"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--data-root", default="/content/data")
    ap.add_argument("--image-size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--sam2-ckpt", default="checkpoints/sam2.1_hiera_small.pt")
    ap.add_argument("--sam2-cfg", default="configs/sam2.1/sam2.1_hiera_s.yaml")
    ap.add_argument("--mobilesam-ckpt", default="checkpoints/mobile_sam.pt")
    ap.add_argument("--out-csv", default=None)
    ap.add_argument("--fft-mix", action="store_true", help="Apply SDGSAM2's FFT amplitude mix at train time.")
    ap.add_argument("--boundary-loss", action="store_true", help="Use SDGSAM2's BoundaryAwareLoss instead of Dice+BCE.")
    ap.add_argument("--tag", default="", help="Suffix for the model name and default CSV, e.g. _1024.")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_rows: List[Dict] = []
    seeds = [0] if args.model == "sam2_zeroshot" else args.seeds
    for seed in seeds:
        all_rows.extend(run_single_seed(args, seed, device))

    out_path = Path(args.out_csv or f"outputs/metrics/phase1_{args.model}{args.tag}_{args.source}.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"Saved results to {out_path}")

    # Print multi-seed summary per target
    print("\n=== Multi-seed Summary ===")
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
