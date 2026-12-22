"""Do the SDGSAM2 catastrophic SM failures also fail for a box-free baseline? (CPU only, reads CSVs.)

Inputs
  --baseline-csv : perimage_metrics.csv from analyze_per_image_failures.py (needs columns model, dataset, stem, dice)
  --baseline-name: which `model` rows to use (default segformer)
  --diag-csv     : prompt_diag_per_image.csv from diagnose_prompt_bottleneck.py (variants pred / gt)
                   give several, one per SDGSAM2 checkpoint

For every SDGSAM2 checkpoint, images with pred Dice < --fail-thr are "SDG failures". We report
  * how the baseline does on those images versus on all other images,
  * the baseline's overall rate of Dice < fail-thr,
  * how many SDG failures are rescued by the GT box (so the failure is a box problem, not a hard image).
If the baseline is fine on the SDG failures but SDGSAM2 with the GT box is also fine, the failure comes from the
predicted box and not from the image. If the baseline fails on them too, the image is hard for everyone.

Usage:
    python scripts/compare_failures_vs_baseline.py \
        --baseline-csv /content/drive/MyDrive/tongue-results/perimage/perimage_metrics.csv \
        --diag-csv /content/drive/MyDrive/tongue-results/prompt_diag_seed0/prompt_diag_per_image.csv \
                   /content/drive/MyDrive/tongue-results/prompt_diag_seed2/prompt_diag_per_image.csv \
        --out-csv /content/drive/MyDrive/tongue-results/failures_vs_baseline.csv
"""
import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-csv", required=True)
    ap.add_argument("--baseline-name", default="segformer")
    ap.add_argument("--diag-csv", nargs="+", required=True)
    ap.add_argument("--fail-thr", type=float, default=0.5)
    ap.add_argument("--out-csv", default=None)
    args = ap.parse_args()

    base = pd.read_csv(args.baseline_csv, dtype={"stem": str})
    base = base[(base.model == args.baseline_name) & (base.dataset == "sm")].set_index("stem").dice
    print(f"{args.baseline_name} on SM: n={len(base)} mean Dice={base.mean():.4f} "
          f"rate(Dice<{args.fail_thr})={(base < args.fail_thr).mean():.1%}")

    rows = []
    for path in args.diag_csv:
        d = pd.read_csv(path, dtype={"stem": str})
        d = d[d.dataset == "sm"]
        pred = d[d.variant == "pred"].set_index("stem")
        gt = d[d.variant == "gt"].set_index("stem").dice
        common = pred.index.intersection(base.index)
        pred, gt, b = pred.loc[common], gt.loc[common], base.loc[common]
        fail = pred.dice < args.fail_thr
        sus = pred.label_suspect.astype(bool)
        for label, sel in (("all failures", fail), ("failures, label not suspect", fail & ~sus)):
            n = int(sel.sum())
            if n == 0:
                continue
            r = {
                "checkpoint": Path(path).parent.name, "group": label, "n": n,
                "sdg_pred_dice": pred.dice[sel].mean(),
                "sdg_gtbox_dice": gt[sel].mean(),
                "rescued_by_gt_box(>=0.9)": int((gt[sel] >= 0.9).sum()),
                f"{args.baseline_name}_dice": b[sel].mean(),
                f"{args.baseline_name}_fail_rate": float((b[sel] < args.fail_thr).mean()),
                f"{args.baseline_name}_dice_on_other_images": b[~fail].mean(),
            }
            rows.append(r)
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 250, "display.max_columns", 20)
    print()
    print(out.round(4).to_string(index=False))
    print("\nHow to read: baseline_fail_rate close to the overall rate -> these images are not special for the baseline,"
          "\nso the SDGSAM2 failure is caused by its predicted box (and the GT box rescues it).")
    if args.out_csv:
        out.to_csv(args.out_csv, index=False)


if __name__ == "__main__":
    main()
