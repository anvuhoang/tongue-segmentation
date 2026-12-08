"""Test: are Tongue-Expert masks reproducible by SAM from a box prompt?

For N random images per dataset: box = bbox of GT mask (exact, and padded by 5% per side),
SAM ViT-B (box prompt, single mask) -> Dice vs GT mask. If masks were produced by SAM from a
tight box, Dice should be near 1 and clearly higher than for hand-drawn masks.
Needs `segment_anything` on PYTHONPATH and weights at C:/tongue-data/models/sam_vit_b_01ec64.pth.
"""
import csv, random, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
from segment_anything import sam_model_registry, SamPredictor
sys.path.insert(0, "research")
from audit_datasets import LAYOUT, list_files

N, ROOT = 60, Path("C:/tongue-data")
sam = sam_model_registry["vit_b"](checkpoint=str(ROOT/"models/sam_vit_b_01ec64.pth")).to("cuda").eval()
pred = SamPredictor(sam)

def dice(a, b):
    return 2*(a & b).sum() / max(a.sum() + b.sum(), 1)

rows = []
for name, (idir, mdir) in LAYOUT.items():
    imgs, masks = list_files(ROOT/name/idir), list_files(ROOT/name/mdir)
    stems = sorted(set(imgs) & set(masks)); random.Random(0).shuffle(stems)
    for s in stems[:N]:
        im = np.asarray(Image.open(imgs[s]).convert("RGB")); gt = np.asarray(Image.open(masks[s]).convert("L")) > 127
        ys, xs = np.nonzero(gt)
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        H, W = gt.shape
        with torch.no_grad():
            pred.set_image(im)
            out = {}
            for tag, pad in (("exact", 0.0), ("pad5", 0.05)):
                dx, dy = pad*(x1-x0), pad*(y1-y0)
                box = np.array([max(x0-dx, 0), max(y0-dy, 0), min(x1+dx, W-1), min(y1+dy, H-1)])
                m, _, _ = pred.predict(box=box, multimask_output=False)
                out[tag] = float(dice(m[0], gt))
        rows.append(dict(dataset=name, stem=s, **out))
    d = [r for r in rows if r["dataset"] == name]
    for tag in ("exact", "pad5"):
        v = np.array([r[tag] for r in d])
        print(f"{name:7s} {tag:5s} n={len(v)} mean={v.mean():.4f} median={np.median(v):.4f} p10={np.percentile(v,10):.4f} min={v.min():.4f}", flush=True)
with open("research/outputs/mask_provenance_sam.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
