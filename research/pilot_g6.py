"""PILOT (not a result for the paper): can SAM-guided pseudo-labels adapt a BioHit-trained U-Net to SM-Tongue
WITHOUT using any SM-Tongue masks for training or model selection?

PRE-REGISTERED DECISION RULE (written before running):
  keep G6 if  Dice(SM test, SAM pseudo-label variant)  >=  Dice(SM test, no adaptation) + 0.10
         AND  it beats the self-training variant (U-Net's own masks as labels) -> SAM adds something.
  otherwise drop G6 / switch to G7. 1 seed, so this is a direction signal only.
SM true masks are used ONLY for (a) final test scoring and (b) diagnosing pseudo-label quality.

Needs segment_anything on PYTHONPATH and weights at C:/tongue-data/models/sam_vit_b_01ec64.pth.
Run from repo root:  python research/pilot_g6.py
"""
import csv, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from scipy import ndimage
sys.path.insert(0, "."); sys.path.insert(0, "research")
from audit_datasets import LAYOUT, list_files
from src.models.unet import UNet
from segment_anything import sam_model_registry, SamPredictor

S, ROOT, CACHE, dev = 256, Path("C:/tongue-data"), Path("C:/tongue-data/cache"), "cuda"
N_PL, N_FT, EPOCHS_SRC, EPOCHS_FT, BS, FILTER_IOU = 600, 420, 15, 8, 16, 0.6
out = []

def load(name, split):
    d = np.load(CACHE / f"{name}_{split}_{S}.npz"); return d["x"], d["y"]

def tt(x, y):
    return torch.from_numpy(x).permute(0, 3, 1, 2), torch.from_numpy(y.astype(np.float32))[:, None]

@torch.no_grad()
def predict(model, x):
    model.eval(); r = []
    for i in range(0, len(x), 32):
        r.append((model(x[i:i+32].to(dev).float()/255) > 0).cpu())
    return torch.cat(r)

def dice_iou(p, y):
    p, y = p.float(), y.float(); inter = (p*y).sum((1, 2, 3)); ps, ys = p.sum((1, 2, 3)), y.sum((1, 2, 3))
    return (2*inter/(ps+ys).clamp(min=1)).numpy(), (inter/(ps+ys-inter).clamp(min=1)).numpy()

def fit(model, x, y, epochs, lr, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr)
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(x))
        for i in range(0, len(perm) - BS + 1, BS):
            idx = perm[i:i+BS]; xb = x[idx].to(dev).float()/255; yb = y[idx].to(dev)
            if rng.random() < .5: xb, yb = xb.flip(3), yb.flip(3)
            lo = model(xb); pr = torch.sigmoid(lo)
            dl = 1 - (2*(pr*yb).sum((1, 2, 3)) + 1)/(pr.sum((1, 2, 3)) + yb.sum((1, 2, 3)) + 1)
            loss = F.binary_cross_entropy_with_logits(lo, yb) + dl.mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return model

def largest_bbox(m):
    lab, n = ndimage.label(m)
    if n == 0: return None
    k = 1 + int(np.argmax(ndimage.sum(m, lab, range(1, n+1)))); ys, xs = np.nonzero(lab == k)
    return np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=float)

def report(tag, model, extra=None):
    d, i = dice_iou(predict(model, xte), yte); db, _ = dice_iou(predict(model, xbte), ybte)
    row = dict(variant=tag, sm_test_dice=d.mean(), sm_test_iou=i.mean(), sm_test_dice_p5=np.percentile(d, 5),
               biohit_test_dice=db.mean(), **(extra or {}))
    out.append(row); print(row, flush=True)

t0 = time.time()
xtr_b, ytr_b = tt(*load("biohit", "train")); xbte, ybte = tt(*load("biohit", "test"))
xte, yte = tt(*load("sm", "test"))
xsm, ysm_true = load("sm", "train"); xsm_t = torch.from_numpy(xsm[:N_PL]).permute(0, 3, 1, 2)

# 0. source model, no adaptation
src = fit(UNet(3, 1).to(dev), xtr_b, ytr_b, EPOCHS_SRC, 1e-3, 0)
report("0_no_adaptation", src); src_state = {k: v.clone() for k, v in src.state_dict().items()}
print(f"source trained ({time.time()-t0:.0f}s)", flush=True)

# 1. pseudo-labels on SM train subset (SM true masks NOT used here)
unet_m = predict(src, xsm_t)  # (N,1,256,256) bool
idir, _ = LAYOUT["sm"]; imgs = list_files(ROOT/"sm"/idir)
stems = Path("research/splits/sm_train.txt").read_text().split()[:N_PL]
sam = sam_model_registry["vit_b"](checkpoint=str(ROOT/"models/sam_vit_b_01ec64.pth")).to(dev).eval(); pred = SamPredictor(sam)
sam_m, agree, ok = np.zeros((N_PL, S, S), bool), np.zeros(N_PL), np.zeros(N_PL, bool)
for i, s in enumerate(stems):
    um = unet_m[i, 0].numpy(); box = largest_bbox(um)
    if box is None: continue
    im = np.asarray(Image.open(imgs[s]).convert("RGB")); sc = im.shape[1] / S
    with torch.no_grad():
        pred.set_image(im); m, _, _ = pred.predict(box=box*sc, multimask_output=False)
    m = np.asarray(Image.fromarray(m[0].astype(np.uint8)*255).resize((S, S), Image.NEAREST)) > 127
    sam_m[i] = m; ok[i] = True; inter = (m & um).sum(); agree[i] = inter / max((m | um).sum(), 1)
print(f"pseudo-labels done ({time.time()-t0:.0f}s); nonempty={ok.sum()}", flush=True)

true_m = ysm_true[:N_PL]
def pl_quality(m, sel):
    a, b = torch.from_numpy(m[sel])[:, None], torch.from_numpy(true_m[sel])[:, None]
    return float(dice_iou(a, b)[0].mean()), int(sel.sum())
sel_all = ok.copy(); sel_f = ok & (agree >= FILTER_IOU)
q = {"unet_own": pl_quality(unet_m[:, 0].numpy(), sel_all), "sam_all": pl_quality(sam_m, sel_all), "sam_filtered": pl_quality(sam_m, sel_f)}
print("pseudo-label Dice vs TRUE masks (diagnostic only):", q, flush=True)

def adapt(tag, masks, sel):
    idx = np.nonzero(sel)[0][:N_FT]
    x = torch.cat([xtr_b, xsm_t[idx]]); y = torch.cat([ytr_b, torch.from_numpy(masks[idx].astype(np.float32))[:, None]])
    m = UNet(3, 1).to(dev); m.load_state_dict(src_state)
    fit(m, x, y, EPOCHS_FT, 3e-4, 0)  # last epoch, no target-label model selection
    report(tag, m, dict(n_pseudo=len(idx), pl_dice_vs_true=pl_quality(masks, np.isin(np.arange(N_PL), idx))[0]))
    print(f"{tag} done ({time.time()-t0:.0f}s)", flush=True)

adapt("1_self_training_unet_masks", unet_m[:, 0].numpy(), sel_all)
adapt("2_sam_pseudo_unfiltered", sam_m, sel_all)
adapt("3_sam_pseudo_filtered", sam_m, sel_f)

# control: same fine-tuning on BioHit only (rules out 'just trained longer')
m = UNet(3, 1).to(dev); m.load_state_dict(src_state); fit(m, xtr_b, ytr_b, EPOCHS_FT, 3e-4, 0); report("4_control_biohit_only_finetune", m)

with open("research/outputs/pilot_g6.csv", "w", newline="") as f:
    keys = sorted({k for r in out for k in r}, key=lambda k: (k != "variant", k))
    w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(out)
print(f"ALL DONE ({time.time()-t0:.0f}s)", flush=True)
