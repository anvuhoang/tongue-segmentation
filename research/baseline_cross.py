"""Cross-dataset baseline: train U-Net on one dataset, evaluate on test split of all three.
Images/masks resized to 256x256 (aspect ratio NOT preserved; same for all datasets). Masks binarized at 127.
Run:  python -I research/baseline_cross.py   (from repo root)
"""
import csv, json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
sys.path.insert(0, "."); sys.path.insert(0, "research")
from audit_datasets import LAYOUT, list_files
from src.models.unet import UNet

S, ROOT, CACHE = 256, Path("C:/tongue-data"), Path("C:/tongue-data/cache"); CACHE.mkdir(exist_ok=True)
EPOCHS, BS, LR, SEED = 15, 16, 1e-3, 0
TRAIN_CAP = 210  # equal training budget for every source dataset (= BioHit train size)
dev = "cuda"

def load(name, split):
    f = CACHE / f"{name}_{split}_{S}.npz"
    if f.exists():
        d = np.load(f); return d["x"], d["y"]
    idir, mdir = LAYOUT[name]
    imgs, masks = list_files(ROOT/name/idir), list_files(ROOT/name/mdir)
    stems = Path(f"research/splits/{name}_{split}.txt").read_text().split()
    x = np.stack([np.asarray(Image.open(imgs[s]).convert("RGB").resize((S, S), Image.BILINEAR)) for s in stems])
    y = np.stack([np.asarray(Image.open(masks[s]).convert("L").resize((S, S), Image.NEAREST)) > 127 for s in stems])
    np.savez(f, x=x, y=y); return x, y

def tt(x, y):
    return torch.from_numpy(x).permute(0, 3, 1, 2), torch.from_numpy(y.astype(np.float32))[:, None]

@torch.no_grad()
def evaluate(model, x, y):
    model.eval(); dice, iou = [], []
    for i in range(0, len(x), 32):
        xb = x[i:i+32].to(dev).float()/255; yb = y[i:i+32].to(dev)
        p = (model(xb) > 0).float()
        inter = (p*yb).sum((1, 2, 3)); ps, ys = p.sum((1, 2, 3)), yb.sum((1, 2, 3))
        dice += (2*inter/(ps+ys).clamp(min=1)).tolist(); iou += (inter/(ps+ys-inter).clamp(min=1)).tolist()
    return np.array(dice), np.array(iou)

def train(name):
    torch.manual_seed(SEED); np.random.seed(SEED)
    xtr, ytr = tt(*[a[:TRAIN_CAP] for a in load(name, "train")]); xva, yva = tt(*load(name, "val"))
    model = UNet(3, 1).to(dev); opt = torch.optim.Adam(model.parameters(), LR)
    best, best_state = -1, None
    for ep in range(EPOCHS):
        model.train(); perm = torch.randperm(len(xtr))
        for i in range(0, len(perm) - BS + 1, BS):
            idx = perm[i:i+BS]; xb = xtr[idx].to(dev).float()/255; yb = ytr[idx].to(dev)
            if np.random.rand() < .5: xb, yb = xb.flip(3), yb.flip(3)  # only augmentation: h-flip
            lo = model(xb); pr = torch.sigmoid(lo)
            dl = 1 - (2*(pr*yb).sum((1, 2, 3)) + 1)/(pr.sum((1, 2, 3)) + yb.sum((1, 2, 3)) + 1)
            loss = F.binary_cross_entropy_with_logits(lo, yb) + dl.mean()
            opt.zero_grad(); loss.backward(); opt.step()
        v = evaluate(model, xva, yva)[0].mean()
        if v > best: best, best_state = v, {k: t.clone() for k, t in model.state_dict().items()}
    model.load_state_dict(best_state); return model, best

rows = []
for tr in LAYOUT:
    t0 = time.time(); model, bv = train(tr); print(f"train={tr} best_val_dice={bv:.4f} ({time.time()-t0:.0f}s)", flush=True)
    for te in LAYOUT:
        d, i = evaluate(model, *tt(*load(te, "test")))
        rows.append(dict(train=tr, test=te, n=len(d), dice=d.mean(), dice_std=d.std(), iou=i.mean(), dice_p5=np.percentile(d, 5), dice_min=d.min()))
        print(rows[-1], flush=True)
out = Path("research/outputs/baseline_cross_unet.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)

