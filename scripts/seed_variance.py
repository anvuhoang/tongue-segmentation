"""How much does BioHit->{BioHit, Tongue-Expert, SM-Tongue} Dice vary between training runs?

Same procedure as research/baseline_cross.py (U-Net from scratch, 210 BioHit images, 15 epochs,
BCE+Dice, Adam 1e-3, h-flip), repeated for several seeds. Two checkpoints are evaluated per run:
  best_val = epoch with best Dice on BioHit val (what baseline_cross.py used)
  last     = final epoch (what pilot_g6.py used)
Run list [0, 0, 1, 2, 3, 4]: the repeated seed 0 shows how much differs even with the SAME seed
(GPU nondeterminism); seeds 0-4 show seed-to-seed spread.

Run from repo root:  python -u research/seed_variance.py
Needs the cached arrays in C:/tongue-data/cache (created by baseline_cross.py).
"""
import csv, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, ".")
from src.models.unet import UNet

S, CACHE, dev = 256, Path("C:/tongue-data/cache"), "cuda"
EPOCHS, BS, LR = 15, 16, 1e-3
RUNS = [0, 0, 1, 2, 3, 4]
TESTS = ["biohit", "expert", "sm"]

def load(name, split):
    d = np.load(CACHE / f"{name}_{split}_{S}.npz"); return d["x"], d["y"]

def tt(x, y):
    return torch.from_numpy(x).permute(0, 3, 1, 2), torch.from_numpy(y.astype(np.float32))[:, None]

@torch.no_grad()
def dice(model, x, y):
    model.eval(); r = []
    for i in range(0, len(x), 32):
        p = (model(x[i:i+32].to(dev).float()/255) > 0).float(); yb = y[i:i+32].to(dev)
        inter = (p*yb).sum((1, 2, 3)); r += (2*inter/(p.sum((1, 2, 3)) + yb.sum((1, 2, 3))).clamp(min=1)).tolist()
    return float(np.mean(r))

xtr, ytr = tt(*load("biohit", "train")); xva, yva = tt(*load("biohit", "val"))
tests = {n: tt(*load(n, "test")) for n in TESTS}
rows = []

for run, seed in enumerate(RUNS):
    t0 = time.time()
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
    model = UNet(3, 1).to(dev); opt = torch.optim.Adam(model.parameters(), LR)
    best, best_ep, best_state = -1, -1, None
    for ep in range(EPOCHS):
        model.train(); perm = torch.randperm(len(xtr))
        for i in range(0, len(perm) - BS + 1, BS):
            idx = perm[i:i+BS]; xb = xtr[idx].to(dev).float()/255; yb = ytr[idx].to(dev)
            if np.random.rand() < .5: xb, yb = xb.flip(3), yb.flip(3)
            lo = model(xb); pr = torch.sigmoid(lo)
            dl = 1 - (2*(pr*yb).sum((1, 2, 3)) + 1)/(pr.sum((1, 2, 3)) + yb.sum((1, 2, 3)) + 1)
            loss = F.binary_cross_entropy_with_logits(lo, yb) + dl.mean()
            opt.zero_grad(); loss.backward(); opt.step()
        v = dice(model, xva, yva)
        if v > best: best, best_ep, best_state = v, ep + 1, {k: t.clone() for k, t in model.state_dict().items()}
    last_state = {k: t.clone() for k, t in model.state_dict().items()}
    row = dict(run=run, seed=seed, best_val_dice=best, best_epoch=best_ep)
    for tag, st in (("best_val", best_state), ("last", last_state)):
        model.load_state_dict(st)
        for n in TESTS: row[f"{tag}_{n}"] = dice(model, *tests[n])
    rows.append(row)
    print(f"run {run} seed {seed} ({time.time()-t0:.0f}s) best_epoch={best_ep} | " +
          " | ".join(f"{k}={row[k]:.4f}" for k in row if k.startswith(("best_val_", "last_")) and k != "best_val_dice"), flush=True)

with open("research/outputs/seed_variance.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)

print("\n=== SUMMARY (distinct seeds 0-4, first occurrence of each) ===")
seen, distinct = set(), []
for r in rows:
    if r["seed"] not in seen: seen.add(r["seed"]); distinct.append(r)
for k in rows[0]:
    if k.startswith(("best_val_", "last_")) and k != "best_val_dice":
        v = np.array([r[k] for r in distinct])
        print(f"{k:20s} mean={v.mean():.4f} std={v.std(ddof=1):.4f} min={v.min():.4f} max={v.max():.4f}")
a, b = rows[0], rows[1]
print("\nSAME seed 0 repeated: difference in SM Dice (best_val / last): "
      f"{abs(a['best_val_sm']-b['best_val_sm']):.4f} / {abs(a['last_sm']-b['last_sm']):.4f}")
print("ALL DONE")
