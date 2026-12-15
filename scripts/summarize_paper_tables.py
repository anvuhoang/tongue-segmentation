"""Aggregate all phase1/phase2 CSV metrics into unified paper tables (normalized HD95 @512).

Usage:
    python scripts/summarize_paper_tables.py
"""
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

METRICS_DIR = Path("outputs/metrics")


def load_csvs(patterns: List[str]) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for pat in patterns:
        for p in sorted(METRICS_DIR.glob(pat)):
            with p.open("r", newline="", encoding="utf-8") as f:
                rows.extend(csv.DictReader(f))
    return rows


def summarize_target(rows: List[Dict[str, str]], target: str, hd_scale: float) -> Tuple[str, str, str, str]:
    sub = [r for r in rows if r["target"] == target]
    if not sub:
        return ("—", "—", "—", "—")
    d = np.array([float(r["dice_mean"]) for r in sub])
    iou = np.array([float(r["iou_mean"]) for r in sub])
    p5 = np.array([float(r["dice_p5"]) for r in sub])
    hd = np.array([float(r["hd95_mean"]) * hd_scale for r in sub])
    if len(sub) == 1:
        return (f"{d[0]:.4f}", f"{iou[0]:.4f}", f"{p5[0]:.4f}", f"{hd[0]:.2f}")
    return (
        f"{d.mean():.4f} ± {d.std():.4f}",
        f"{iou.mean():.4f} ± {iou.std():.4f}",
        f"{p5.mean():.4f} ± {p5.std():.4f}",
        f"{hd.mean():.2f} ± {hd.std():.2f}",
    )


def main() -> None:
    models_biohit = [
        ("U-Net", ["phase1_unet_biohit.csv"], 1.0),
        ("DeepLabV3+", ["phase1_deeplabv3_biohit.csv"], 1.0),
        ("SegFormer (mit-b2)", ["phase1_segformer_biohit.csv"], 1.0),
        ("MobileSAM", ["phase1_mobilesam_biohit.csv"], 0.5),
        ("SegFormer + MixStyle", ["phase1_segformer_mixstyle_biohit.csv"], 1.0),
        ("SDGSAM2 (Ours)", ["phase2_sdg_v2_biohit.csv", "phase2_sdg_v2_s12_biohit.csv"], 0.5),
    ]

    print("=== TABLE I-A: Train BioHit -> Test SM-Tongue & Expert (HD95 @512) ===")
    for label, pats, sc in models_biohit:
        rows = load_csvs(pats)
        sm_d, _, sm_p5, sm_hd = summarize_target(rows, "sm", sc)
        ex_d, _, _, ex_hd = summarize_target(rows, "expert", sc)
        print(f"{label:22s} | SM Dice={sm_d:16s} | SM p5={sm_p5:16s} | SM HD95={sm_hd:14s} | Exp Dice={ex_d:16s} | Exp HD95={ex_hd}")

    models_sm = [
        ("U-Net", ["phase1_unet_sm.csv"], 1.0),
        ("DeepLabV3+", ["phase1_deeplabv3_sm.csv"], 1.0),
        ("SegFormer (mit-b2)", ["phase1_segformer_sm.csv"], 1.0),
        ("MobileSAM", ["phase1_mobilesam_sm.csv"], 0.5),
        ("SegFormer + MixStyle", ["phase1_segformer_mixstyle_sm.csv"], 1.0),
        ("SDGSAM2 (Ours)", ["phase2_sdg_v2_sm.csv", "phase2_sdg_v2_s0_sm.csv", "phase2_sdg_v2_s12_sm.csv"], 0.5),
    ]

    print("\n=== TABLE I-B: Train SM-Tongue -> Test BioHit (HD95 @512) ===")
    for label, pats, sc in models_sm:
        rows = load_csvs(pats)
        bh_d, _, bh_p5, bh_hd = summarize_target(rows, "biohit", sc)
        print(f"{label:22s} | BioHit Dice={bh_d:16s} | BioHit p5={bh_p5:16s} | BioHit HD95={bh_hd}")

    ablation = [
        ("w/o Frequency", ["phase2_sdg_v2_no_freq_biohit.csv"], 0.5),
        ("w/o AutoPrompt", ["phase2_sdg_v2_no_autoprompt_biohit.csv"], 0.5),
        ("w/o Boundary", ["phase2_sdg_v2_no_boundary_biohit.csv"], 0.5),
        ("SDGSAM2 Full", ["phase2_sdg_v2_biohit.csv", "phase2_sdg_v2_s12_biohit.csv"], 0.5),
    ]

    print("\n=== TABLE II: Ablation on BioHit -> SM-Tongue (HD95 @512) ===")
    for label, pats, sc in ablation:
        rows = load_csvs(pats)
        sm_d, _, sm_p5, sm_hd = summarize_target(rows, "sm", sc)
        print(f"{label:22s} | SM Dice={sm_d:16s} | SM p5={sm_p5:16s} | SM HD95={sm_hd}")


if __name__ == "__main__":
    main()
