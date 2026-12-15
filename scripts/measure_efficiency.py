"""Measure Params (M), FLOPs (G), Peak VRAM (GB), and Inference Latency (ms/img) for Table III.

Usage on Colab Pro:
    python scripts/measure_efficiency.py --models unet deeplabv3 segformer sdgsam2
"""
import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_phase1_baselines import (
    build_deeplabv3,
    build_mobilesam_lora,
    build_segformer,
    forward_mobilesam_prompt_free,
)
from scripts.run_phase2_sdg import build_sam2_lora
from src.models.sdg_sam2 import SDGSAM2
from src.models.unet import UNet


def measure_one(
    name: str,
    model: torch.nn.Module,
    forward_fn: Callable[[torch.Tensor], torch.Tensor],
    img_size: int,
    device: torch.device,
    warmup: int = 10,
    iters: int = 50,
) -> Dict[str, object]:
    model.eval()
    total_params_m = sum(p.numel() for p in model.parameters()) / 1e6
    trainable_params_m = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6

    x = torch.rand(1, 3, img_size, img_size, device=device)

    # FLOPs via built-in PyTorch FlopCounterMode
    flops_g = float("nan")
    try:
        from torch.utils.flop_counter import FlopCounterMode

        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            _ = forward_fn(x)
        flops_g = fc.get_total_flops() / 1e9
    except Exception:
        pass

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad():
        for _ in range(warmup):
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                _ = forward_fn(x)
        if device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(iters):
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                _ = forward_fn(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / iters

    vram_gb = (
        torch.cuda.max_memory_allocated(device) / (1024**3)
        if device.type == "cuda"
        else 0.0
    )

    return {
        "model": name,
        "resolution": f"{img_size}x{img_size}",
        "total_params_m": round(total_params_m, 2),
        "trainable_params_m": round(trainable_params_m, 2),
        "flops_g": round(flops_g, 2) if flops_g == flops_g else "N/A",
        "vram_gb": round(vram_gb, 3),
        "latency_ms": round(elapsed_ms, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models",
        nargs="+",
        default=["unet", "deeplabv3", "segformer", "sdgsam2"],
        choices=["unet", "deeplabv3", "segformer", "mobilesam", "sdgsam2"],
    )
    ap.add_argument("--sam2-ckpt", default="checkpoints/sam2.1_hiera_small.pt")
    ap.add_argument("--sam2-cfg", default="configs/sam2.1/sam2.1_hiera_s.yaml")
    ap.add_argument("--mobilesam-ckpt", default="checkpoints/mobile_sam.pt")
    ap.add_argument("--out-csv", default="outputs/metrics/table3_efficiency.csv")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: List[Dict[str, object]] = []

    for name in args.models:
        if name == "unet":
            m = UNet(3, 1).to(device)
            row = measure_one("U-Net", m, lambda x: m(x), 512, device)
        elif name == "deeplabv3":
            m = build_deeplabv3(device)
            row = measure_one("DeepLabV3+", m, lambda x: m(x)["out"], 512, device)
        elif name == "segformer":
            m = build_segformer(device)
            row = measure_one("SegFormer (mit-b2)", m, lambda x: m(x).logits, 512, device)
        elif name == "mobilesam":
            m = build_mobilesam_lora(args.mobilesam_ckpt, 8, device)
            row = measure_one("MobileSAM", m, lambda x: forward_mobilesam_prompt_free(m, x), 1024, device)
        elif name == "sdgsam2":
            sam2_lora = build_sam2_lora(args.sam2_ckpt, args.sam2_cfg, 8, device)
            m = SDGSAM2(sam2_lora, use_freq=True, use_auto_prompt=True, use_boundary=True).to(device)
            row = measure_one("SDGSAM2 (Ours)", m, lambda x: m(x)["logits"], 1024, device)
        else:
            continue

        rows.append(row)
        print(
            f"{row['model']:20s} | {row['resolution']} | "
            f"Params={row['total_params_m']}M (train={row['trainable_params_m']}M) | "
            f"FLOPs={row['flops_g']}G | VRAM={row['vram_gb']}GB | {row['latency_ms']} ms/img"
        )
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved efficiency table to {out_path}")


if __name__ == "__main__":
    main()
