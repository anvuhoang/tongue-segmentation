
"""
Controlled Domain-Shift Diagnostic: BioHit -> SM-Tongue

Modes:
    raw          : Original SM-Tongue images.
    color        : Hue and saturation perturbation.
    illumination : Brightness and contrast perturbation.
    frequency    : Symmetric radial frequency attenuation.
    geometry     : Affine transformation applied to image and mask.

Models:
    unet
    segformer
    sdgsam2

The models are trained on BioHit only.
SM-Tongue test images are used only for evaluation.

Outputs:
    outputs/checkpoints/diag_{model}_biohit_seed0.pt
    outputs/metrics/diagnostic_sm_controlled.csv

Usage:
    python scripts/run_domain_shift_diagnostic.py \
        --models segformer sdgsam2 \
        --data-root YOUR_DATA_ROOT
"""

import argparse
import csv
import sys
import math

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image
from tqdm import tqdm
import torchvision.transforms.functional as TF

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_qualitative_and_stats import (
    train_model_512,
    train_sdgsam2,
)

from scripts.run_phase2_sdg import keep_largest_cc

from src.data.sdg_dataset import (
    SPLITS_DIR,
    _index_stems,
    letterbox_pair,
    resolve_dataset_dirs,
)

from src.evaluation.metrics import (
    compute_sample_metrics,
    summarize_metrics,
)


# ============================================================
# 1. CONTROLLED IMAGE TRANSFORMATIONS
# ============================================================

def apply_color_shift(
    x: torch.Tensor,
    hue: float = 0.04,
    saturation: float = 0.80,
) -> torch.Tensor:
    """
    Modify chromatic appearance while preserving geometry.

    Args:
        x: RGB image [3, H, W], range [0, 1].
        hue: Hue rotation factor.
        saturation: Saturation multiplier.

    Returns:
        Transformed RGB image.
    """

    x = TF.adjust_hue(x, hue_factor=hue)
    x = TF.adjust_saturation(
        x,
        saturation_factor=saturation,
    )

    return x.clamp(0.0, 1.0)


def apply_illumination_shift(
    x: torch.Tensor,
    brightness: float = 0.85,
    contrast: float = 0.90,
) -> torch.Tensor:
    """
    Modify brightness and contrast.

    Args:
        x: RGB image [3, H, W], range [0, 1].

    Returns:
        Transformed RGB image.
    """

    x = TF.adjust_brightness(
        x,
        brightness_factor=brightness,
    )

    x = TF.adjust_contrast(
        x,
        contrast_factor=contrast,
    )

    return x.clamp(0.0, 1.0)


def apply_frequency_shift(
    x: torch.Tensor,
    strength: float = 0.50,
    center: float = 0.10,
    bandwidth: float = 0.025,
) -> torch.Tensor:
    """
    Attenuate a symmetric radial frequency band.

    This implementation does not borrow Fourier amplitudes
    from another image.

    Args:
        x: RGB image [3, H, W].
        strength: Attenuation strength, between 0 and 1.
        center: Center frequency in cycles/pixel.
        bandwidth: Gaussian bandwidth.

    Returns:
        Filtered RGB image.
    """

    _, h, w = x.shape

    fy = torch.fft.fftfreq(
        h,
        device=x.device,
    )

    fx = torch.fft.fftfreq(
        w,
        device=x.device,
    )

    yy, xx = torch.meshgrid(
        fy,
        fx,
        indexing="ij",
    )

    radius = torch.sqrt(
        xx ** 2 + yy ** 2
    )

    band = torch.exp(
        -0.5 * (
            (radius - center) / bandwidth
        ) ** 2
    )

    transfer = (
        1.0 - strength * band
    )

    fft = torch.fft.fft2(
        x,
        dim=(-2, -1),
    )

    filtered_fft = (
        fft * transfer.unsqueeze(0)
    )

    result = torch.fft.ifft2(
        filtered_fft,
        dim=(-2, -1),
    ).real

    return result.clamp(0.0, 1.0)


def apply_geometry_shift(
    x: torch.Tensor,
    mask: torch.Tensor,
    angle: float = 5.0,
    translate_x: float = 0.03,
    translate_y: float = 0.0,
    scale: float = 0.95,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply identical affine transformation to image and mask.

    Image:
        Bilinear interpolation.

    Mask:
        Nearest-neighbor interpolation.

    Args:
        x: RGB image [3, H, W].
        mask: Binary mask [H, W].
        angle: Rotation in degrees.
        translate_x: Horizontal translation in normalized coordinates.
        translate_y: Vertical translation in normalized coordinates.
        scale: Isotropic scaling factor.

    Returns:
        Transformed image and binary mask.
    """

    radians = math.radians(angle)

    cos_a = math.cos(radians) * scale
    sin_a = math.sin(radians) * scale

    theta = torch.tensor(
        [
            [
                [cos_a, -sin_a, translate_x],
                [sin_a, cos_a, translate_y],
            ]
        ],
        dtype=x.dtype,
        device=x.device,
    )

    xb = x.unsqueeze(0)

    mb = (
        mask.float()
        .unsqueeze(0)
        .unsqueeze(0)
    )

    grid = F.affine_grid(
        theta,
        xb.size(),
        align_corners=False,
    )

    transformed_x = F.grid_sample(
        xb,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )

    transformed_mask = F.grid_sample(
        mb,
        grid,
        mode="nearest",
        padding_mode="zeros",
        align_corners=False,
    )

    transformed_x = transformed_x.squeeze(0)
    transformed_mask = (
        transformed_mask.squeeze(0).squeeze(0) > 0.5
    )

    return (
        transformed_x.clamp(0.0, 1.0),
        transformed_mask,
    )


# ============================================================
# 2. MODEL INFERENCE
# ============================================================

def get_model_logits(
    model_name: str,
    model,
    xb: torch.Tensor,
    img_size: int,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """
    Return segmentation logits for each supported architecture.
    """

    if model_name == "unet":

        logits = model(xb)

    elif model_name == "segformer":

        outputs = model(
            (xb - mean) / std
        )

        logits = F.interpolate(
            outputs.logits,
            size=(img_size, img_size),
            mode="bilinear",
            align_corners=False,
        )

    elif model_name == "sdgsam2":

        outputs = model(xb)

        logits = outputs["logits"]

        if logits.shape[-2:] != (img_size, img_size):
            logits = F.interpolate(
                logits,
                size=(img_size, img_size),
                mode="bilinear",
                align_corners=False,
            )

    else:
        raise ValueError(
            f"Unsupported model: {model_name}"
        )

    return logits


# ============================================================
# 3. EVALUATION
# ============================================================

@torch.no_grad()
def evaluate_mode(
    model_name: str,
    model,
    data_root: str,
    mode: str,
    img_size: int,
    device: torch.device,
) -> Tuple[Dict[str, float], float]:

    img_dir, mask_dir = resolve_dataset_dirs(
        Path(data_root),
        "sm",
    )

    img_map = _index_stems(img_dir)
    mask_map = _index_stems(mask_dir)

    stems = (
        SPLITS_DIR / "sm_test.txt"
    ).read_text(
        encoding="utf-8"
    ).split()

    mean = torch.tensor(
        [0.485, 0.456, 0.406],
        device=device,
    ).view(1, 3, 1, 1)

    std = torch.tensor(
        [0.229, 0.224, 0.225],
        device=device,
    ).view(1, 3, 1, 1)

    hd_scale = (
        0.5 if model_name == "sdgsam2" else 1.0
    )

    use_amp = device.type == "cuda"

    model.eval()

    records = []
    corrs = []

    for stem in tqdm(
        stems,
        desc=f"[{model_name}|{mode}]",
        leave=False,
    ):

        # ----------------------------------------------------
        # Load image and mask
        # ----------------------------------------------------

        im = Image.open(
            img_map[stem]
        ).convert("RGB")

        mask = Image.open(
            mask_map[stem]
        ).convert("L")

        im_lb, mask_lb = letterbox_pair(
            im,
            mask,
            img_size,
        )

        x_orig = torch.from_numpy(
            np.asarray(
                im_lb,
                dtype=np.float32,
            ) / 255.0
        ).permute(2, 0, 1)

        target = torch.from_numpy(
            np.asarray(
                mask_lb,
                dtype=np.uint8,
            ) > 127
        )

        # ----------------------------------------------------
        # Apply transformation
        # ----------------------------------------------------

        if mode == "color":

            x = apply_color_shift(
                x_orig.clone()
            )

        elif mode == "illumination":

            x = apply_illumination_shift(
                x_orig.clone()
            )

        elif mode == "frequency":

            x = apply_frequency_shift(
                x_orig.clone()
            )

        elif mode == "geometry":

            x, target = apply_geometry_shift(
                x_orig.clone(),
                target,
            )

        elif mode == "raw":

            x = x_orig.clone()

        else:

            raise ValueError(
                f"Unknown mode: {mode}"
            )

        # ----------------------------------------------------
        # Image correlation
        # ----------------------------------------------------

        a = (
            x_orig.flatten()
            - x_orig.mean()
        )

        b = (
            x.flatten()
            - x.mean()
        )

        corr = (
            (a * b).sum()
            / (a.norm() * b.norm() + 1e-8)
        )

        corrs.append(
            float(corr)
        )

        # ----------------------------------------------------
        # Inference
        # ----------------------------------------------------

        xb = x.unsqueeze(0).to(device)

        with torch.amp.autocast(
            "cuda",
            enabled=use_amp,
        ):

            logits = get_model_logits(
                model_name=model_name,
                model=model,
                xb=xb,
                img_size=img_size,
                mean=mean,
                std=std,
            )

        pred = (
            torch.sigmoid(logits.float()) > 0.5
        ).cpu().numpy()[0, 0]

        # ----------------------------------------------------
        # Post-processing
        # ----------------------------------------------------

        if model_name == "sdgsam2":

            pred = keep_largest_cc(
                pred
            )

        tgt = target.cpu().numpy().astype(bool)

        # ----------------------------------------------------
        # Metrics
        # ----------------------------------------------------

        metrics = compute_sample_metrics(
            pred,
            tgt,
        )

        metrics["hd95"] *= hd_scale

        records.append(
            metrics
        )

    return (
        summarize_metrics(records),
        float(np.mean(corrs)),
    )


# ============================================================
# 4. TRAIN AND RUN DIAGNOSTIC
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--models",
        nargs="+",
        default=["segformer", "sdgsam2"],
        choices=[
            "unet",
            "segformer",
            "sdgsam2",
        ],
    )

    parser.add_argument(
        "--data-root",
        default="/content/data",
    )

    parser.add_argument(
        "--sam2-ckpt",
        default="checkpoints/sam2.1_hiera_small.pt",
    )

    parser.add_argument(
        "--sam2-cfg",
        default="configs/sam2.1/sam2.1_hiera_s.yaml",
    )

    parser.add_argument(
        "--ckpt-dir",
        default="outputs/checkpoints",
    )

    parser.add_argument(
        "--out-csv",
        default="outputs/metrics/diagnostic_sm_controlled.csv",
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    # --------------------------------------------------------
    # Output directories
    # --------------------------------------------------------

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Diagnostic modes
    # --------------------------------------------------------

    modes = [
        "raw",
        "color",
        "illumination",
        "frequency",
        "geometry",
    ]

    all_rows: List[Dict] = []

    # --------------------------------------------------------
    # Train each model on BioHit
    # --------------------------------------------------------

    for model_name in args.models:

        print("\n" + "=" * 70)
        print(f"Training model: {model_name}")
        print("=" * 70)

        if model_name == "unet":

            model = train_model_512(
                "unet",
                args.data_root,
                20,
                4,
                device,
            )

            img_size = 512

        elif model_name == "segformer":

            model = train_model_512(
                "segformer",
                args.data_root,
                25,
                8,
                device,
            )

            img_size = 512

        elif model_name == "sdgsam2":

            model = train_sdgsam2(
                args.data_root,
                args.sam2_ckpt,
                args.sam2_cfg,
                20,
                device,
            )

            img_size = 1024

        else:

            raise ValueError(
                f"Unsupported model: {model_name}"
            )

        # ----------------------------------------------------
        # Save checkpoint
        # ----------------------------------------------------

        checkpoint_path = (
            ckpt_dir
            / f"diag_{model_name}_biohit_seed0.pt"
        )

        torch.save(
            model.state_dict(),
            checkpoint_path,
        )

        print(
            f"Saved checkpoint: {checkpoint_path}"
        )

        # ----------------------------------------------------
        # Evaluate all diagnostic modes
        # ----------------------------------------------------

        for mode in modes:

            stats, mean_corr = evaluate_mode(
                model_name=model_name,
                model=model,
                data_root=args.data_root,
                mode=mode,
                img_size=img_size,
                device=device,
            )

            row = {
                "model": model_name,
                "mode": mode,
                "img_corr": round(
                    mean_corr,
                    4,
                ),
                **stats,
            }

            all_rows.append(row)

            print(
                f"{model_name:10s} | "
                f"{mode:14s} | "
                f"corr={mean_corr:.4f} | "
                f"Dice={stats['dice_mean']:.4f} | "
                f"std={stats['dice_std']:.4f} | "
                f"p5={stats['dice_p5']:.4f} | "
                f"IoU={stats['iou_mean']:.4f} | "
                f"HD95={stats['hd95_mean']:.2f}"
            )

        # ----------------------------------------------------
        # Cleanup
        # ----------------------------------------------------

        del model

        if device.type == "cuda":

            torch.cuda.empty_cache()

    # --------------------------------------------------------
    # Save CSV
    # --------------------------------------------------------

    if not all_rows:

        raise RuntimeError(
            "No evaluation results were generated."
        )

    with out_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                all_rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(all_rows)

    print("\n" + "=" * 70)
    print("DIAGNOSTIC COMPLETED")
    print("=" * 70)

    print(
        f"Results saved to: {out_path}"
    )


if __name__ == "__main__":
    main()
