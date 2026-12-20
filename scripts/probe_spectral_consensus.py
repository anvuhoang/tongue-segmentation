"""Version C gate check without training: does spectral-shape consensus help a trained SDGSAM2?

Loads the BioHit-trained SDGSAM2 checkpoint (diag_sdgsam2_biohit_seed0.pt, written by
run_domain_shift_diagnostic.py; read only). For every test image:

  1. pass 1 (plain SDGSAM2 decoder) on the clean image and on V style views (low-frequency FFT amplitude
     swapped with SOURCE training images only, phase kept);
  2. measure the contour spectrum of every pass-1 mask, take the per-coefficient median (consensus) and the
     spread across views (shape uncertainty);
  3. compare, all with largest-connected-component like the paper:
       base      SDGSAM2 output (pass 1 + boundary head)
       shape4    consensus contour, orders <= 4, rasterised
       shape16   consensus contour, orders <= 16, rasterised
       p2_self   pass 2: box + clean-view contour (no consensus) as mask prompt, + boundary head
       p2_cons   pass 2: box + consensus contour as mask prompt, + boundary head
       gate_qXX  p2_cons only where uncertainty > the XX-th percentile of BioHit-test uncertainty, else base
                 (BioHit uncertainties are tiny, so this gate fires on almost every target image)
       gate_aXX  same with an absolute threshold XX/100 (label-free, fixed before seeing target data)
       gate_tXX  same with the XX-th percentile of the SAME dataset's uncertainty (transductive, label-free)
     diagnostics (where does shape16 lose Dice?):
       p1        pass-1 mask without boundary head
       shape16_gt     GT contour (needs labels; ceiling of the contour code itself)
       shape16_self   clean-view pass-1 contour, no consensus
       shape16_final  contour measured on the final SDGSAM2 mask (after boundary head)
     test-time shape vote (no re-prompting; every candidate is a real SDGSAM2 output):
       tta_mean       mean probability of the full SDGSAM2 output over clean + V style views
       medoid         the view whose final-mask contour is closest to the per-coefficient median
       medoid_aXX/tXX medoid only where uncertainty is high (absolute / per-dataset percentile), else base

The mask prompt path of SAM2 was never fine-tuned in this checkpoint (pretrained weights only), so pass 2 here
is a lower bound for the trained version C.

Output (no images): spectral_consensus_per_image.csv, spectral_consensus_summary.csv.

Example (Colab):
    python scripts/probe_spectral_consensus.py --data-root /content/data \\
        --ckpt-dir /content/drive/MyDrive/tongue-results/checkpoints \\
        --out-dir /content/drive/MyDrive/tongue-results/consensus_probe
"""
import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_per_image_failures import load_model
from scripts.check_style_sensitivity import amplitude_swap, auroc, build_ref_pool
from scripts.run_phase2_sdg import keep_largest_cc
from src.data.sdg_dataset import SDGTongueDataset
from src.evaluation.metrics import compute_sample_metrics
from src.models.sdg_sam2 import _image_edge_map
from src.models.spectral_consensus import ConsensusSDGSAM2, measure_spectrum
from src.models.spectral_shape import (
    SpectralSDGSAM2,
    angle_grid,
    coeffs_to_radius,
    polar_signed_distance,
    truncate_coeffs,
)

VARIANTS = ["base", "p1", "shape4", "shape16", "shape16_self", "shape16_final", "shape16_gt", "p2_self", "p2_cons",
            "tta_mean", "medoid"]


class Probe:
    """Reuses the SDGSAM2 modules (sam2, auto_prompt, boundary_head) piece by piece."""

    def __init__(self, model, k: int, k_low: int, n_angles: int, tau: float = 2.0 / 256.0) -> None:
        self.m = model
        self.sam2 = model.sam2  # attributes the borrowed helper methods expect
        self.k, self.k_low, self.n_angles, self.tau = k, k_low, n_angles, tau

    _encode = SpectralSDGSAM2._encode
    _decode = ConsensusSDGSAM2._decode
    _boxes_px = ConsensusSDGSAM2._boxes_px

    def pass1(self, x: torch.Tensor):
        h, w = x.shape[-2:]
        embed, hr = self._encode(x)
        _, boxes = self.m.auto_prompt(embed)
        low = self._decode(embed, hr, self._boxes_px(boxes, h, w))
        return embed, hr, boxes, low

    def spectrum(self, low: torch.Tensor):
        with torch.amp.autocast("cuda", enabled=False):
            return measure_spectrum(torch.sigmoid(low.float()), self.n_angles, self.k)

    def finish(self, low: torch.Tensor, hr, x: torch.Tensor) -> torch.Tensor:
        logits = F.interpolate(low, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.m.boundary_head(logits, hr[0], _image_edge_map(x))

    def pass2(self, embed, hr, boxes, x, center, coeffs) -> torch.Tensor:
        h, w = x.shape[-2:]
        size = self.sam2.sam_prompt_encoder.mask_input_size[0]
        with torch.amp.autocast("cuda", enabled=False):
            sdf = polar_signed_distance(center, truncate_coeffs(coeffs, self.k_low), size)
            prompt = torch.logit(torch.sigmoid(sdf / self.tau).clamp(1e-4, 1 - 1e-4))
        low = self._decode(embed, hr, self._boxes_px(boxes, h, w), prompt)
        return self.finish(low, hr, x)


def raster(center: torch.Tensor, coeffs: torch.Tensor, size: int) -> np.ndarray:
    with torch.amp.autocast("cuda", enabled=False):
        return (polar_signed_distance(center, coeffs, size)[0, 0] > 0).cpu().numpy()


@torch.no_grad()
def run_image(probe: Probe, x: torch.Tensor, refs: torch.Tensor, lam: float, gt: torch.Tensor) -> Dict:
    """x [1,3,S,S] on device; refs [V,3,S,S] on CPU."""
    size = x.shape[-1]
    embed, hr, boxes, low1 = probe.pass1(x)
    c0, k0 = probe.spectrum(low1)
    centers, coeffs = [c0], [k0]
    base_logits = probe.finish(low1, hr, x)
    finals = [torch.sigmoid(base_logits.float())]  # full SDGSAM2 output of every view (clean first)
    for v in amplitude_swap(x[0].cpu(), refs, lam):
        xv = v[None].to(x.device)
        _, hr_v, _, low_v = probe.pass1(xv)
        cv, kv = probe.spectrum(low_v)
        centers.append(cv)
        coeffs.append(kv)
        finals.append(torch.sigmoid(probe.finish(low_v, hr_v, xv).float()))
    ct, kt = torch.stack(centers), torch.stack(coeffs)  # [V+1, 1, ...]
    cc, kc = ct.median(dim=0).values, kt.median(dim=0).values

    theta = angle_grid(probe.n_angles, x.device)
    r = torch.stack([coeffs_to_radius(truncate_coeffs(k, probe.k_low), theta) for k in kt])
    shift = (ct - cc.unsqueeze(0)).norm(dim=-1).mean(dim=0)
    unc = float(((r.std(dim=0, correction=0).mean(dim=-1) + shift) / kc[:, 0].clamp(min=1e-3))[0])

    preds = {
        "base": base_logits,
        "p2_self": probe.pass2(embed, hr, boxes, x, c0, k0),
        "p2_cons": probe.pass2(embed, hr, boxes, x, cc, kc),
    }
    masks = {k: (torch.sigmoid(v.float()) > 0.5)[0, 0].cpu().numpy() for k, v in preds.items()}
    masks["shape4"] = raster(cc, truncate_coeffs(kc, probe.k_low), size)
    masks["shape16"] = raster(cc, kc, size)
    masks["shape16_self"] = raster(c0, k0, size)
    p1 = F.interpolate(low1.float(), size=x.shape[-2:], mode="bilinear", align_corners=False)
    masks["p1"] = (p1 > 0)[0, 0].cpu().numpy()
    low_res = low1.shape[-1]
    final = F.interpolate(torch.sigmoid(preds["base"].float()), size=(low_res, low_res), mode="area")
    cf, kf = probe.spectrum(torch.logit(final.clamp(1e-4, 1 - 1e-4)))
    masks["shape16_final"] = raster(cf, kf, size)
    g = F.interpolate(gt.float().to(x.device)[None, None], size=(low_res, low_res), mode="area")
    cg, kg = probe.spectrum(torch.logit(g.clamp(1e-4, 1 - 1e-4)))
    masks["shape16_gt"] = raster(cg, kg, size)

    # Test-time shape vote: no re-prompting, pick the view whose FINAL mask contour is closest to the median.
    fin = torch.cat(finals)  # [V+1, 1, S, S]
    masks["tta_mean"] = (fin.mean(dim=0) > 0.5)[0].cpu().numpy()
    small = F.interpolate(fin, size=(low_res, low_res), mode="area")
    cv_all, kv_all = probe.spectrum(torch.logit(small.clamp(1e-4, 1 - 1e-4)))  # [V+1, 2], [V+1, 2K+1]
    c_med, k_med = cv_all.median(dim=0).values, kv_all.median(dim=0).values
    r_all = coeffs_to_radius(kv_all, theta)  # [V+1, N]
    r_med = coeffs_to_radius(k_med[None], theta)
    dist = (r_all - r_med).abs().mean(dim=-1) + (cv_all - c_med[None]).norm(dim=-1)
    pick = int(dist.argmin())
    masks["medoid"] = (fin[pick, 0] > 0.5).cpu().numpy()
    return {"masks": masks, "uncertainty": unc, "medoid_view": pick}


def summarise(df: pd.DataFrame, gates: List[str]) -> pd.DataFrame:
    rows = []
    for d, g in df.groupby("dataset"):
        rho, p = spearmanr(g["uncertainty"], 1 - g["dice_base"])
        fail = (g["dice_base"] < 0.9).to_numpy()
        row = {"dataset": d, "n": len(g), "n_fail_base(<0.9)": int(fail.sum()),
               "spearman_unc_vs_err": rho, "spearman_p": p,
               "auroc_unc_fail": auroc(g["uncertainty"].to_numpy(), fail)}
        for v in gates:
            row[f"frac_used_{v}"] = g[f"used_{v}"].mean()
        for v in VARIANTS + gates:
            row[f"dice_{v}"] = g[f"dice_{v}"].mean()
            row[f"p5_{v}"] = np.percentile(g[f"dice_{v}"], 5)
            row[f"hd95_{v}"] = g[f"hd95_{v}"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["sm", "biohit", "expert"])
    ap.add_argument("--data-root", default="/content/data")
    ap.add_argument("--ckpt-dir", required=True, help="Folder with diag_sdgsam2_biohit_seed0.pt (read only)")
    ap.add_argument("--out-dir", default="outputs/metrics/consensus_probe")
    ap.add_argument("--ref-pool", nargs="+", default=["biohit:train"], help="Style references: source train only")
    ap.add_argument("--pool-size", type=int, default=64)
    ap.add_argument("--views", type=int, default=8)
    ap.add_argument("--lam", type=float, default=0.35)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--k-low", type=int, default=4)
    ap.add_argument("--angles", type=int, default=64)
    ap.add_argument("--gate-quantiles", nargs="+", type=float, default=[50, 75, 90])
    ap.add_argument("--gate-abs", nargs="+", type=float, default=[0.02, 0.05, 0.1])
    ap.add_argument("--gate-target-quantiles", nargs="+", type=float, default=[75, 90])
    ap.add_argument("--max-images", type=int, default=None, help="smoke test only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sam2-ckpt", default="checkpoints/sam2.1_hiera_small.pt")
    ap.add_argument("--sam2-cfg", default="configs/sam2.1/sam2.1_hiera_s.yaml")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_model("sdgsam2", Path(args.ckpt_dir) / "diag_sdgsam2_biohit_seed0.pt", args, device)
    probe = Probe(model, args.k, args.k_low, args.angles)

    size = 1024
    refs_all = build_ref_pool(args.data_root, args.ref_pool, size, args.pool_size, args.seed)
    rng = np.random.default_rng(args.seed)
    rows = []
    for dataset in args.datasets:
        ds = SDGTongueDataset(args.data_root, dataset, "test", size, letterbox=True, augment=False)
        n = len(ds) if args.max_images is None else min(len(ds), args.max_images)
        for i in tqdm(range(n), desc=f"[consensus|{dataset}]"):
            item = ds[i]
            gt = item["mask"][0].numpy() > 0.5
            refs = refs_all[rng.choice(len(refs_all), size=args.views, replace=False)]
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                res = run_image(probe, item["image"][None].to(device), refs, args.lam, item["mask"][0])
            row = {"dataset": dataset, "stem": ds.samples[i][0].stem, "uncertainty": res["uncertainty"],
                   "medoid_view": res["medoid_view"]}
            for name, m in res["masks"].items():
                met = compute_sample_metrics(keep_largest_cc(m), gt)
                row[f"dice_{name}"] = met["dice"]
                row[f"hd95_{name}"] = met["hd95"]
            rows.append(row)

    df = pd.DataFrame(rows)
    # Gate thresholds come from the source domain only (BioHit test uncertainty), never from the target.
    src = df[df["dataset"] == "biohit"]["uncertainty"]
    ref_unc = src if len(src) else df["uncertainty"]
    gates = []

    def add_gate(name: str, thr, target: str = "p2_cons") -> None:
        use = df["uncertainty"] > thr
        for m in ("dice", "hd95"):
            df[f"{m}_{name}"] = np.where(use, df[f"{m}_{target}"], df[f"{m}_base"])
        df[f"used_{name}"] = use
        gates.append(name)

    for q in args.gate_quantiles:
        add_gate(f"gate_q{int(q)}", float(np.percentile(ref_unc, q)))
    for a in args.gate_abs:
        add_gate(f"gate_a{int(round(a * 100)):02d}", a)
    for q in args.gate_target_quantiles:
        add_gate(f"gate_t{int(q)}", df.groupby("dataset")["uncertainty"].transform(lambda u: np.percentile(u, q)))
    for a in args.gate_abs:
        add_gate(f"medoid_a{int(round(a * 100)):02d}", a, "medoid")
    for q in args.gate_target_quantiles:
        add_gate(f"medoid_t{int(q)}", df.groupby("dataset")["uncertainty"].transform(lambda u: np.percentile(u, q)),
                 "medoid")

    df.to_csv(out_dir / "spectral_consensus_per_image.csv", index=False)
    summ = summarise(df, gates)
    summ.to_csv(out_dir / "spectral_consensus_summary.csv", index=False)

    pd.set_option("display.width", 220)
    for d, g in summ.groupby("dataset"):
        r = g.iloc[0]
        print(f"\n=== {d} (n={int(r['n'])}, base failures<0.9: {int(r['n_fail_base(<0.9)'])}) ===")
        print(f"uncertainty vs error: spearman={r['spearman_unc_vs_err']:.3f} (p={r['spearman_p']:.2g}), "
              f"AUROC for failures={r['auroc_unc_fail']:.3f}")
        for v in VARIANTS + gates:
            used = f"  used={g.iloc[0].get('frac_used_' + v, float('nan')):.2f}" if v in gates else ""
            print(f"  {v:14s} Dice={r[f'dice_{v}']:.4f}  p5={r[f'p5_{v}']:.4f}  HD95={r[f'hd95_{v}']:.2f}{used}")
    print(
        "\nHow to read:\n"
        "  p2_cons > base (esp. p5 on sm)       -> consensus re-prompting helps even untrained: build version C.\n"
        "  p2_cons > p2_self                    -> the gain comes from the style consensus, not just re-prompting.\n"
        "  AUROC for failures >~0.75            -> uncertainty finds bad images (gating / paper section).\n"
        "  shape4/shape16 close to base         -> the measured contour itself is a faithful shape code.\n"
        "  shape16_gt ~ GT, shape16_final ~ base -> contour code is fine; loss comes from pass 1 / consensus.\n"
        "  shape16_self vs shape16              -> cost (or gain) of the style consensus itself.\n"
        "  medoid > base and > tta_mean (p5 sm) -> test-time shape vote works: no retraining needed.\n"
        "  medoid_aXX / medoid_tXX              -> same vote, only on high-uncertainty images."
    )


if __name__ == "__main__":
    main()
